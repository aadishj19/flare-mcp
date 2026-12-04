"""Run ids, job ids, library versions and the provenance record."""

import hashlib
import json
import math
from importlib import metadata
from pathlib import Path

from flare_mcp import __version__
from flare_mcp.config import AFINO_COMMIT, ALTAIPONY_COMMIT
from flare_mcp.validation import ID_LENGTH

# Libraries whose behavior can change a result. AltaiPony and AFINO are identified by
# their git commit, because AltaiPony master still reports the version of its PyPI release.
_PINNED_COMMITS = {"altaipony": ALTAIPONY_COMMIT, "afino": AFINO_COMMIT}
# celerite2 does AltaiPony's Gaussian-process detrending; pandas and emcee are used inside it.
# astroquery resolves star names, which decides the star a result belongs to.
_VERSIONED = ("lightkurve", "astropy", "numpy", "scipy", "celerite2", "pandas", "emcee", "astroquery")
_MAX_INT_BITS = 256  # far above any real setting, far below Python's 4300-digit print limit


def _installed_commit(dist: str) -> str | None:
    """The git commit pip/uv recorded at install time (PEP 610 direct_url.json), if any."""
    try:
        text = metadata.distribution(dist).read_text("direct_url.json")
        return json.loads(text)["vcs_info"]["commit_id"] if text else None
    # ValueError covers bad JSON and undecodable bytes; OSError an unreadable file.
    except (metadata.PackageNotFoundError, KeyError, TypeError, ValueError, OSError):
        return None


def _installed_version(dist: str) -> str | None:
    try:
        return metadata.version(dist)
    except metadata.PackageNotFoundError:
        return None


def library_versions() -> dict[str, dict[str, str | bool | None]]:
    """Versions of the libraries that shape results, with git commits where they matter.

    ``commit_verified`` says whether the commit was read from the installed package. It is part
    of every id, so a build whose commit could not be checked never shares ids with a checked one.
    """
    libraries: dict[str, dict[str, str | bool | None]] = {}
    for dist, pinned in _PINNED_COMMITS.items():
        entry: dict[str, str | bool | None] = {"version": _installed_version(dist)}
        commit = _installed_commit(dist)
        if commit:
            entry["commit"] = commit
            entry["commit_verified"] = True
        else:
            entry["commit"] = pinned
            entry["commit_verified"] = False
            entry["note"] = "installed commit could not be read; this is the pinned commit"
        libraries[dist] = entry
    for dist in _VERSIONED:
        libraries[dist] = {"version": _installed_version(dist)}
    return libraries


def _canonical(value: object, where: str = "value") -> object:
    """Reduce a value to plain JSON types so equal requests hash equally.

    A float with no fractional part becomes an int (20.0 and 20 give the same id). Anything
    else that is not None, bool, int, float, str, list, tuple or a dict with string keys is
    refused, numpy scalars included, rather than hashed through some string form.
    """
    kind = type(value)
    if kind is int and value.bit_length() > _MAX_INT_BITS:
        raise TypeError(f"{where} is an integer too large to go into an id")
    if value is None or kind in (bool, int, str):
        return value
    if kind is float:
        if not math.isfinite(value):
            raise TypeError(f"{where} is {value!r}; only finite numbers can go into an id")
        # Above 2**53 a float no longer stands for one exact integer, so it is left as it is.
        return int(value) if value.is_integer() and abs(value) < 2**53 else value
    if isinstance(value, (list, tuple)):
        return [_canonical(item, f"{where}[{i}]") for i, item in enumerate(value)]
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            if type(key) is not str:
                raise TypeError(f"{where} has a key of type {type(key).__name__}; only text keys can go into an id")
            out[key] = _canonical(item, f"{where}[{key!r}]")
        return out
    raise TypeError(f"{where} has type {kind.__name__}, which cannot go into an id")


def _require_dict(value: object, name: str) -> dict:
    if not isinstance(value, dict):
        raise TypeError(f"{name} must be a dict to go into an id, got {type(value).__name__}")
    return value


def _hashed_libraries(libraries: object) -> dict:
    # The free-text note is a remark for the reader. commit_verified stays in and is hashed.
    return {
        name: {k: v for k, v in entry.items() if k != "note"} if isinstance(entry, dict) else entry
        for name, entry in _require_dict(libraries, "libraries").items()
    }


def _digest(payload: dict) -> str:
    try:
        canonical = json.dumps(
            _canonical(payload), sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
        )
    except RecursionError:
        raise TypeError("the input to an id is nested too deeply") from None
    return hashlib.sha256(canonical.encode()).hexdigest()[:ID_LENGTH]


def run_id(
    *,
    mission: str,
    tic_id: int,
    sector: int,
    cadence: int,
    parameters: dict,
    libraries: dict | None = None,
    project_version: str = __version__,
) -> str:
    """Id of one detection result. Any change of input, setting or library gives a new id."""
    return _digest(
        {
            "kind": "run",
            "mission": mission,
            "tic_id": tic_id,
            "sector": sector,
            "cadence": cadence,
            "parameters": _require_dict(parameters, "parameters"),
            "libraries": _hashed_libraries(library_versions() if libraries is None else libraries),
            "flare_mcp": project_version,
        }
    )


def job_id(
    tool: str,
    args: dict,
    *,
    libraries: dict | None = None,
    project_version: str = __version__,
) -> str:
    """Id of one tool request. Library and project versions are included so that an
    upgrade never hands back a job finished by older code."""
    return _digest(
        {
            "kind": "job",
            "tool": tool,
            "args": _require_dict(args, "args"),
            "libraries": _hashed_libraries(library_versions() if libraries is None else libraries),
            "flare_mcp": project_version,
        }
    )


def qpp_run_id(
    *,
    detection_run_id: str,
    flare: int,
    tstart: float,
    tstop: float,
    data_checksum: str,
    procedure: dict,
    seeds: list,
    libraries: dict | None = None,
    project_version: str = __version__,
) -> str:
    """Id of one test_qpp result: the detection run, the flare and the times used for it, the
    data file, every procedure setting, the seeds, and the library and project versions."""
    return _digest(
        {
            "kind": "qpp",
            "detection_run_id": detection_run_id,
            "flare": flare,
            "tstart": tstart,
            "tstop": tstop,
            "data_checksum": data_checksum,
            "procedure": _require_dict(procedure, "procedure"),
            "seeds": seeds,
            "libraries": _hashed_libraries(library_versions() if libraries is None else libraries),
            "flare_mcp": project_version,
        }
    )


def completeness_run_id(
    *,
    detection_run_id: str,
    data_checksum: str,
    rounds: int,
    procedure: dict,
    libraries: dict | None = None,
    project_version: str = __version__,
) -> str:
    """Id of one estimate_completeness result: the detection run, the data file, the number of
    rounds, every procedure setting, and the library and project versions. The number of worker
    processes is not in it: the rounds give the same numbers however many run side by side."""
    return _digest(
        {
            "kind": "completeness",
            "detection_run_id": detection_run_id,
            "data_checksum": data_checksum,
            "rounds": rounds,
            "procedure": _require_dict(procedure, "procedure"),
            "libraries": _hashed_libraries(library_versions() if libraries is None else libraries),
            "flare_mcp": project_version,
        }
    )


def rank_run_id(
    *,
    targets: list,
    cadence: int,
    min_ed: float,
    sectors: list | None,
    parameters: dict,
    rounds: int,
    procedure: dict,
    completeness_procedure: dict,
    libraries: dict | None = None,
    project_version: str = __version__,
) -> str:
    """Id of one rank_flare_rates result: the targets as stored, the cadence, the size floor, the
    sectors asked for, the detection settings, the number of injection rounds, every setting of
    the ranking and of the injection test, and the library and project versions. The number of
    worker processes is not in it."""
    return _digest(
        {
            "kind": "ranking",
            "targets": targets,
            "cadence": cadence,
            "min_ed": min_ed,
            "sectors": sectors,
            "parameters": _require_dict(parameters, "parameters"),
            "rounds": rounds,
            "procedure": _require_dict(procedure, "procedure"),
            "completeness_procedure": _require_dict(completeness_procedure, "completeness_procedure"),
            "libraries": _hashed_libraries(library_versions() if libraries is None else libraries),
            "flare_mcp": project_version,
        }
    )


def survey_run_id(
    *,
    targets: list,
    cadence: int,
    sectors: list | None,
    parameters: dict,
    qpp_flares: int,
    seeds: int | None,
    procedure: dict,
    qpp_procedure: dict,
    libraries: dict | None = None,
    project_version: str = __version__,
) -> str:
    """Id of one survey_flares result: the targets as stored and in their order, the cadence, the
    sectors asked for, the detection settings, the number of flares per star-sector tested for QPP,
    the seeds per window of those tests, every setting of the survey and of the QPP test, and the
    library and project versions. The caller passes None for the seeds of a survey without QPP
    tests, so that a change of the seed setting does not change its id."""
    return _digest(
        {
            "kind": "survey",
            "targets": targets,
            "cadence": cadence,
            "sectors": sectors,
            "parameters": _require_dict(parameters, "parameters"),
            "qpp_flares": qpp_flares,
            "seeds": seeds,
            "procedure": _require_dict(procedure, "procedure"),
            "qpp_procedure": _require_dict(qpp_procedure, "qpp_procedure"),
            "libraries": _hashed_libraries(library_versions() if libraries is None else libraries),
            "flare_mcp": project_version,
        }
    )


def home_relative(path: Path, home: Path) -> str:
    """Path as stored in provenance: relative to FLARE_MCP_HOME, so it holds no username."""
    return Path(path).resolve().relative_to(Path(home).resolve()).as_posix()


def build_record(
    *,
    tic_id: int,
    mission: str,
    sector: int,
    cadence: int,
    parameters: dict,
    seed: int | None = None,
    libraries: dict | None = None,
) -> dict:
    """Provenance of one run. The data file name and checksum are filled in after download."""
    return {
        "tic_id": tic_id,
        "mission": mission,
        "sector": sector,
        "cadence_s": cadence,
        "parameters": parameters,
        "seed": seed,
        "libraries": library_versions() if libraries is None else libraries,
        "flare_mcp_version": __version__,
        "data_file": None,
        "data_checksum": None,
    }
