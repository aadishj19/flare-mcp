"""find_observations: list the TESS light curves of one star, without downloading any."""

import json
import math
import os
import tempfile
from datetime import datetime, timedelta, timezone
from importlib import metadata
from pathlib import Path

from flare_mcp import __version__
from flare_mcp.config import load_config
from flare_mcp.validation import CADENCES_S, MAX_SECTOR, validate_target

MISSION = "TESS"
ANALYSABLE_AUTHOR = "SPOC"
MATCH_RADIUS_ARCSEC = 1.0
# Catalogue rows that do not stand for a separate real star.
_REJECTED_DISPOSITIONS = {"DUPLICATE", "ARTIFACT", "SPLIT"}
# The fields of one stored row and their exact types (bool is not accepted as int).
_ROW_FIELDS = {"sector": int, "cadence_s": int, "year": int, "author": str, "product": str}
# Upper bounds for a cached row's numbers, so a corrupt file cannot pass absurd values on.
_ROW_LIMITS = {"sector": MAX_SECTOR, "cadence_s": 100_000, "year": 9999}
_MAX_SKIPPED_ROWS = 100_000
_ASK_FOR_TIC = "Pass the TIC id instead, for example target='TIC 441420236'."


class NameNotResolved(Exception):
    """A star name does not lead to exactly one TIC star."""


class ArchiveError(RuntimeError):
    """MAST could not be reached or gave an answer that could not be read."""


def _set_matplotlib_dir() -> None:
    """Keep matplotlib's config and font cache inside FLARE_MCP_HOME, unless the user chose a folder.

    lightkurve and astroquery import matplotlib, which otherwise writes under ~/.config and
    ~/.cache. Must run before their first import. If the folder cannot be made, matplotlib
    is left to its own default.
    """
    if os.environ.get("MPLCONFIGDIR"):  # matplotlib also treats an empty value as unset
        return
    folder = load_config().home / "matplotlib"
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except OSError:
        return
    os.environ["MPLCONFIGDIR"] = str(folder)


def resolve_tic(name: str) -> int:
    """Resolve a star name to one TIC id with the MAST TIC catalogue.

    MAST turns the name into a position. The name is accepted only if exactly one TIC star
    (ignoring rows the catalogue marks as duplicates, artefacts or splits) lies within
    MATCH_RADIUS_ARCSEC of it. Anything else is refused rather than guessed.
    """
    _set_matplotlib_dir()
    from astroquery.exceptions import RemoteServiceError, ResolverError
    from astroquery.exceptions import TimeoutError as QueryTimeout
    from astroquery.mast import Catalogs

    # Only exception class names go into messages: library text can carry local paths.
    try:
        rows = Catalogs.query_object(name, catalog="TIC", radius=MATCH_RADIUS_ARCSEC / 3600)
        # Only stars count. The TIC also lists EXTENDED objects (galaxies), column objType.
        ids = sorted(
            {
                int(row["ID"])
                for row in rows
                if str(row["objType"]).strip() == "STAR"
                and str(row["disposition"]).strip() not in _REJECTED_DISPOSITIONS
            }
        )
    except ResolverError as exc:
        raise NameNotResolved(f"The MAST name resolver does not know the name {name!r}. {_ASK_FOR_TIC}") from exc
    except (OSError, QueryTimeout, RemoteServiceError) as exc:  # requests errors are OSErrors too
        raise ArchiveError(
            f"The MAST name resolver could not be reached ({type(exc).__name__}). Try again later."
        ) from exc
    except Exception as exc:
        raise ArchiveError(
            f"The MAST name resolver gave an answer that could not be read ({type(exc).__name__}). Try again later."
        ) from exc
    if len(ids) != 1:
        found = ", ".join(f"TIC {i}" for i in ids) if ids else "none"
        raise NameNotResolved(
            f"The name {name!r} does not match exactly one star. A search for TIC stars within "
            f"{MATCH_RADIUS_ARCSEC:g} arcsec of the position MAST gives for it found {found}. {_ASK_FOR_TIC}"
        )
    return ids[0]


def _number(value: object) -> float | None:
    """A finite number from a table cell, or None for a masked or non-numeric cell."""
    import numpy as np

    if np.ma.is_masked(value):  # float() would give nan here too, but with a warning
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _whole(value: object) -> int | None:
    number = _number(value)
    return None if number is None else int(round(number))


def search_mast(tic_id: int) -> list[dict]:
    """All TESS light-curve products lightkurve finds for ``TIC <tic_id>``, as plain rows with
    their ``target_name``. Not yet checked: sector, cadence or year is None where the archive
    gave no usable number."""
    _set_matplotlib_dir()
    import lightkurve as lk

    # lightkurve memoises search_lightcurve for the life of the process, so a repeated search
    # would never reach MAST. The undecorated function (functools __wrapped__) always does.
    search = getattr(lk.search_lightcurve, "__wrapped__", lk.search_lightcurve)
    try:
        table = search(f"TIC {tic_id}", mission=MISSION).table
        return [
            {
                "target_name": str(row["target_name"]).strip(),
                "sector": _whole(row["sequence_number"]),
                "cadence_s": _whole(row["exptime"]),
                "author": str(row["author"]),
                "year": _whole(row["year"]),
                "product": str(row["productFilename"]),
            }
            for row in table
        ]
    except Exception as exc:  # network, service and table errors come in many types
        raise ArchiveError(
            f"The MAST archive search for TIC {tic_id} failed ({type(exc).__name__}). Try again later."
        ) from exc


def _classify(row: dict) -> tuple[bool, str]:
    cadence, author = row["cadence_s"], row["author"]
    if author == ANALYSABLE_AUTHOR and cadence in CADENCES_S:
        return True, f"SPOC {cadence} s light curve"
    if author == ANALYSABLE_AUTHOR:
        return False, f"SPOC at {cadence} s cadence, only 20 s and 120 s are supported"
    if "_ffi_" in row["product"] or author in ("TESS-SPOC", "QLP"):
        return False, f"full-frame-image light curve from {author}"
    return False, f"{author} light curve, not SPOC"


def _is_tic(target_name: str, tic_id: int) -> bool:
    return target_name.isascii() and target_name.isdigit() and int(target_name) == tic_id


def _count(n: int, noun: str) -> str:
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"


def _cache_path(home: Path, tic_id: int) -> Path:
    return home / "mast" / "searches" / f"tic{tic_id}.json"


def _utf8(text: object) -> bool:
    """True for text that can be sent to the client. JSON can hold lone surrogates that cannot."""
    if not isinstance(text, str):
        return False
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _valid_row(row: object) -> bool:
    return (
        isinstance(row, dict)
        and row.keys() == _ROW_FIELDS.keys()
        and all(type(row[key]) is kind for key, kind in _ROW_FIELDS.items())
        and all(1 <= row[key] <= high for key, high in _ROW_LIMITS.items())
        and _utf8(row["author"])
        and _utf8(row["product"])
    )


def _read_cache(path: Path, tic_id: int, max_age: timedelta, now: datetime) -> dict | None:
    """The cached search for ``tic_id`` if it is younger than ``max_age`` and has exactly the
    expected shape. Anything else counts as no cache."""
    try:
        cached = json.loads(path.read_text())
        if not isinstance(cached, dict):
            return None
        if not _utf8(cached["searched_at"]):
            return None
        age = now - datetime.fromisoformat(cached["searched_at"])
        usable = (
            timedelta(0) <= age < max_age
            and type(cached["tic_id"]) is int
            and cached["tic_id"] == tic_id
            and _utf8(cached["lightkurve_version"])
            and type(cached["skipped_rows"]) is int
            and 0 <= cached["skipped_rows"] <= _MAX_SKIPPED_ROWS
            and isinstance(cached["rows"], list)
            and len(cached["rows"]) > 0  # an empty answer is never cached, see find_observations
            and all(_valid_row(row) for row in cached["rows"])
        )
    except (OSError, ValueError, KeyError, TypeError, RecursionError):
        return None
    return cached if usable else None


def _write_atomic(path: Path, data: dict) -> None:
    """Write JSON to a temporary file and rename it into place, so no partial file is ever seen."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as handle:
            json.dump(data, handle, indent=1)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def find_observations(target: str) -> dict:
    """List the TESS light curves of one star and mark which ones version 1 can analyse."""
    config = load_config()
    parsed = validate_target(target)
    warnings: list[str] = []
    if isinstance(parsed, int):
        tic_id = parsed
        cleaned_target = f"TIC {tic_id}"
    else:
        cleaned_target = parsed
        tic_id = resolve_tic(parsed)
        warnings.append(
            f"{parsed!r} was matched by position only. MAST turned the name into sky coordinates, "
            f"and TIC {tic_id} is the only catalogue star within {MATCH_RADIUS_ARCSEC:g} arcsec of them. "
            "For a cluster or a multiple system this can be one arbitrary member, so give the TIC id "
            "directly for those."
        )

    now = datetime.now(timezone.utc)
    cache_file = _cache_path(config.home, tic_id)
    cached = _read_cache(cache_file, tic_id, timedelta(days=config.search_cache_days), now)
    from_cache = cached is not None
    if cached is None:
        # lightkurve 2.6.0 already matches target_name exactly for "TIC <n>". This filter is a
        # guard in case that changes, so a neighbour's light curves can never be listed. It comes
        # first, so that a neighbour's incomplete row is not counted as skipped for this star.
        mine = [r for r in search_mast(tic_id) if _is_tic(r.pop("target_name"), tic_id)]
        # The same check as for cached rows, so whatever is written reads back as a cache hit.
        rows = [r for r in mine if _valid_row(r)]
        skipped = len(mine) - len(rows)
        cached = {
            "tic_id": tic_id,
            "searched_at": now.isoformat(timespec="seconds"),
            "lightkurve_version": metadata.version("lightkurve"),
            "skipped_rows": skipped,
            "rows": rows,
        }
        # lightkurve turns some archive errors into an empty answer, so an empty answer is
        # not trusted for days: it is not cached.
        if config.search_cache_days > 0 and rows:
            try:
                _write_atomic(cache_file, cached)
            except OSError:
                warnings.append(
                    "The search could not be saved in the local cache, so the next call will search MAST again."
                )

    if cached["skipped_rows"] and cached["rows"]:
        warnings.append(
            f"Left out {_count(cached['skipped_rows'], 'row')} of the archive answer because the sector, "
            "cadence or year was missing or not usable."
        )

    observations = []
    for row in cached["rows"]:
        analysable, reason = _classify(row)
        observations.append({**row, "analysable": analysable, "reason": reason})
    observations.sort(key=lambda r: (r["sector"], not r["analysable"], r["cadence_s"], r["author"], r["product"]))

    usable = [r for r in observations if r["analysable"]]
    n_sectors = len({r["sector"] for r in observations})
    usable_sectors = ", ".join(str(s) for s in sorted({r["sector"] for r in usable}))
    summary = (
        f"TIC {tic_id}: {_count(len(observations), 'TESS light curve')} in {_count(n_sectors, 'sector')}, "
        f"{len(usable)} of them can be analysed (SPOC 20 s or 120 s)."
    )
    if usable:
        summary += f" Sectors with an analysable light curve: {usable_sectors}."
    elif observations:
        warnings.append("None of these light curves can be analysed: only SPOC 20 s and 120 s light curves are.")
    elif cached["skipped_rows"]:
        summary = (
            f"MAST returned {_count(cached['skipped_rows'], 'TESS light curve')} for TIC {tic_id}, but none "
            "had a usable sector, cadence and year."
        )
        warnings.append("This answer is not cached, so the next call will search MAST again.")
    else:
        summary = f"MAST returned no TESS light curves for TIC {tic_id}."
        warnings.append(
            "An empty answer is not cached. It can also mean that the TIC id does not exist or that "
            "the archive answered incompletely."
        )

    return {
        "summary": summary,
        "observations": observations,
        "files": [],
        "provenance": {
            "target": cleaned_target,
            "tic_id": tic_id,
            "mission": MISSION,
            "lightkurve_version": cached["lightkurve_version"],
            "searched_at": cached["searched_at"],
            "from_cache": from_cache,
            "flare_mcp_version": __version__,
        },
        "warnings": warnings,
    }
