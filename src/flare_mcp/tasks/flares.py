"""detect_flares: find flares in one TESS SPOC light curve with AltaiPony.

Server side: ``prepare`` checks the request, resolves the star and computes the run id and the
job id; ``find_run`` returns a finished run that is still valid; ``submit`` starts the job;
``job_outcome`` reports a job together with its run. Worker side: ``run`` finds and downloads
the light curve, runs the detection (detectors/altaipony.py) and writes the run folder, which
appears under its final name only when complete.

A finished run is reused only while every file it lists is there and the data file it was
computed from is on disk with the checksum the run recorded. If the data file has gone or
changed (the archive re-released it and it was downloaded again), the run is computed again
and replaces the old one.

The run id depends only on the star, sector, cadence, settings and library versions. The job
id also includes the star name when the request named the star, so the warning about how the
name was matched goes with every answer about that job.
"""

import csv
import gzip
import json
import re
from collections.abc import Callable
from pathlib import Path

from flare_mcp import derived, store
from flare_mcp.config import Config, detection_defaults, load_config
from flare_mcp.detectors import altaipony
from flare_mcp.executor import Executor, JobView, TaskError, read_job, set_stage
from flare_mcp.executor import submit as submit_job
from flare_mcp.provenance import build_record, job_id, library_versions, run_id
from flare_mcp.tasks import observations
from flare_mcp.validation import (
    CADENCES_S,
    MAX_SECTOR,
    MAX_TIC_DIGITS,
    InvalidInput,
    validate_cadence,
    validate_method,
    validate_run_id,
    validate_sector,
    validate_target,
    validate_threshold,
)

MISSION = "TESS"
TASK = "detect_flares"
MAX_TOP_FLARES = 10
MAX_CLOSEUPS = 5
# docs/verification.md: a cosmic ray is an upward spike of one or two cadences, and the short
# detections it discusses span "three cadences or fewer". The same count is used at both
# cadences, the more cautious reading for 2 minutes, where the document gives no number.
SHORT_CADENCES = 3

NEIGHBOR_WARNING = (
    "A flare from a neighboring star in the same photometric aperture is not ruled out: flare-mcp "
    "does not check which star in the aperture flared."
)
LONG_FLARE_WARNING = (
    "Equivalent durations of long flares are underestimated, because the detrending removes part of the "
    "flare. In an injection test on one star at 2-minute cadence, about 94% of the injected flux survived "
    "for the shortest flares and only about 57% for the longest, which had a full width at half maximum "
    "of 20 to 60 minutes. This was not measured at 20-second cadence."
)
FILE_NAMES = {
    "flares": "flares.csv",
    "columns": "flares_columns.txt",
    "lightcurve": "lightcurve_detrended.csv.gz",
    "provenance": "provenance.json",
    "result": "result.json",
}
RESULT_KEYS = {
    "summary", "flares_total", "flare_columns", "top_flares", "files", "provenance", "warnings", "notes",
    "derived_by_flare_mcp",
}
LIST_AT_MOST = 10  # flare numbers or figure names listed in one warning
_PARAM_KEYS = {"mission", "tic_id", "sector", "cadence", "parameters", "target_name", "run_id"}
_FILE_RE = re.compile(r"runs/([0-9a-f]{16})/([a-z0-9_]+\.(?:csv|csv\.gz|txt|json|pdf|png))")
_CHECKSUM_RE = re.compile(r"sha256:([0-9a-f]{64})")


# ---- server side ----


def prepare(
    target: object, sector: object, cadence: object, method: object, n1: object, n2: object, n3: object
) -> dict:
    """Check the request and compute its ids. Resolving a star name queries MAST."""
    parsed = validate_target(target)
    sector = validate_sector(sector)
    cadence = validate_cadence(cadence)
    validate_method(method)
    thresholds = [validate_threshold(value, name) for value, name in ((n1, "n1"), (n2, "n2"), (n3, "n3"))]
    parameters = altaipony.effective_parameters(cadence, *thresholds)
    tic_id = parsed if isinstance(parsed, int) else observations.resolve_tic(parsed)
    return build_params(tic_id, sector, cadence, parameters, None if isinstance(parsed, int) else parsed)


def build_params(tic_id: int, sector: int, cadence: int, parameters: dict, target_name: str | None = None) -> dict:
    """The params and job id of a request whose values are already checked and whose star is
    resolved, as prepare() builds them. rank_flare_rates uses it too, so its detections get the
    same run ids as a detect_flares call."""
    libraries = library_versions()
    rid = run_id(
        mission=MISSION, tic_id=tic_id, sector=sector, cadence=cadence, parameters=parameters, libraries=libraries
    )
    params = {
        "mission": MISSION,
        "tic_id": tic_id,
        "sector": sector,
        "cadence": cadence,
        "parameters": parameters,
        "target_name": target_name,
        "run_id": rid,
    }
    return {"params": params, "job_id": job_id(TASK, params, libraries=libraries)}


def request_warnings(params: dict | None) -> list[str]:
    """Warnings that belong to the request rather than the run: how a star name was matched."""
    if params and params.get("target_name"):
        return [observations.position_match_warning(params["target_name"], params["tic_id"])]
    return []


def _data_path(home: Path, provenance: dict) -> Path | None:
    name = provenance.get("data_file")
    if not isinstance(name, str) or not name.startswith("mast/tess/"):
        return None
    try:
        return store.data_file(home, name.removeprefix("mast/tess/"))
    except ValueError:
        return None


def is_current(result: dict, home: Path) -> bool:
    """True while every file of the result is there and the data file it was computed from is on
    disk with the recorded checksum."""
    if not all((home / name).is_file() for name in result["files"]):
        return False
    path = _data_path(home, result["provenance"])
    match = _CHECKSUM_RE.fullmatch(result["provenance"]["data_checksum"])
    try:
        return path is not None and match is not None and store.sha256_file(path) == match.group(1)
    except OSError:
        return False


def made_with_installed_libraries(result: dict, rid: str) -> bool:
    """True if ``rid`` is the run id that the run's own request gives under the libraries and
    flare-mcp version installed now: the check checked_params applies to a detect_flares job,
    so a run get_job would treat as out of date is out of date here too."""
    prov = result["provenance"]
    request = {
        "mission": prov["mission"],
        "tic_id": prov["tic_id"],
        "sector": prov["sector"],
        "cadence": prov["cadence_s"],
        "parameters": prov["parameters"],
        "target_name": None,  # not part of the run id
        "run_id": rid,
    }
    try:
        checked_params(request)
    except TaskError:
        return False
    return True


def _read_run(home: Path, rid: str) -> dict | None:
    result = store.read_json(store.run_dir(home, rid) / FILE_NAMES["result"])
    if valid_result(result, rid) and is_current(result, home):
        return result
    return None


def find_run(home: Path, rid: str) -> dict | None:
    """The finished run ``rid`` if its result file is valid and current (see is_current). When
    none is found, it is looked for once more under the swap lock, in case a stale run was
    being replaced at that moment."""
    found = _read_run(home, rid)
    if found is None:
        with store.file_lock(store.swap_lock(home, rid), shared=True):
            found = _read_run(home, rid)
    return found


class RunGone(InvalidInput):
    """The detection run is missing, damaged or out of date (error code run_gone)."""


class DataChanged(InvalidInput):
    """The detection run is there, but its light-curve file no longer has the recorded checksum
    (error code data_changed)."""


def current_run(home: Path, rid: str, tool: str) -> dict:
    """The detection run ``rid``, if it is valid, its files and data file are intact, and it is the
    run detect_flares would give now (the same check get_job applies to a detection job). For a
    tool that works on a detection run: the messages tell the user to call detect_flares again,
    then ``tool``."""
    again = f"Call detect_flares again, then {tool} with the run id it returns."
    detection = find_run(home, rid)
    if detection is None:
        stored = store.read_json(store.run_dir(home, rid) / FILE_NAMES["result"])
        if valid_result(stored, rid) and all((home / f).is_file() for f in stored["files"]):
            raise DataChanged(
                f"The light-curve file of detect_flares run {rid} changed or is gone since the run was made, so "
                f"its flare times may no longer fit it. {again}"
            )
        raise RunGone(f"There is no current detect_flares run with id {rid}. {again}")
    if not made_with_installed_libraries(detection, rid):
        raise RunGone(
            f"detect_flares run {rid} was made with other library versions than the ones installed now, so it is "
            f"out of date. {again}"
        )
    return detection


def submit(
    executor: Executor, config: Config, prepared: dict, may_claim: Callable[[], bool] | None = None
) -> JobView:
    """Start the job, or find it. A done job whose run is gone or stale is started again.
    ``may_claim()`` is asked under the jobs lock right before a new job would be claimed; when it
    says no, nothing is claimed."""
    rid = prepared["params"]["run_id"]
    return submit_job(
        executor,
        config,
        TASK,
        prepared["job_id"],
        prepared["params"],
        done_is_stale=lambda: find_run(config.home, rid) is None,
        may_claim=may_claim,
    )


def job_params(home: Path, job: str) -> dict | None:
    """The checked parameters of a detect_flares job, or None."""
    payload = store.read_json(store.job_dir(home, job) / "params.json")
    if not isinstance(payload, dict) or payload.get("task") != TASK:
        return None
    try:
        return checked_params(payload.get("params"))
    except TaskError:
        return None


def params_problem(home: Path, job: str) -> str | None:
    """As qpp.params_problem. Always None: a detect_flares job needs no other run, so there is
    nothing to call before calling detect_flares again."""
    return None


def job_outcome(home: Path, job: str) -> tuple[JobView | None, dict | None, dict | None]:
    """(state, parameters, result) of a job; (None, None, None) if there is no such job.

    The result is the job's run, read with the same checks as a repeated detect_flares call.
    If that run exists and is current, the job counts as done whatever its own status says
    (its time limit can fire after the run was placed but before the status was written).
    """
    view = read_job(home, job)
    if view is None:
        return None, None, None
    params = job_params(home, job)
    result = find_run(home, params["run_id"]) if params else None
    if result is not None:
        view = JobView("done", started_mono=view.started_mono)
    return view, params, result


# ---- checking a result read back from disk ----


def _text(value: object, limit: int = 4000) -> bool:
    if not isinstance(value, str) or len(value) > limit:
        return False
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _num(value: object, none: bool = True) -> bool:
    if value is None:
        return none
    return type(value) in (int, float) and value == value and abs(value) != float("inf")


def _int(value: object, low: int = 0) -> bool:
    return type(value) is int and low <= value < 2**53


def _scalar(value: object) -> bool:
    return value is None or type(value) is bool or _num(value) or _text(value, 200)


_INT_COLUMNS = ("istart", "istop", "cstart", "cstop")


def _valid_row(row: object) -> bool:
    if not isinstance(row, dict) or not {"flare", *altaipony.CORE_COLUMNS, "derived_by_flare_mcp"} <= set(row):
        return False
    may_be_missing = ("ampl_rec", "ed_rec", "ed_rec_err")
    core_ok = all(
        _int(row[key]) if key in _INT_COLUMNS else _num(row[key], key in may_be_missing)
        for key in altaipony.CORE_COLUMNS
    )
    others_ok = all(_text(k, 100) and _scalar(v) for k, v in row.items() if k not in ("flare", "derived_by_flare_mcp"))
    mine = row["derived_by_flare_mcp"]
    return (
        _int(row["flare"], 1)
        and core_ok
        and others_ok
        and isinstance(mine, dict)
        and set(mine) == set(derived.DEFINITIONS)
        and _num(mine["tpeak"])
        and _num(mine["peak_snr"])
        and _int(mine["n_cadences"], 1)
    )


_STEP_KEYS = {"step", "library", "call", "arguments", "cadences_out", "defaults_in_effect", "diagnostic"}


def _valid_step(step: object) -> bool:
    return (
        isinstance(step, dict)
        and set(step) == _STEP_KEYS
        and all(_text(step[key], 200) for key in ("step", "library", "call"))
        and isinstance(step["arguments"], dict)
        and all(_text(key, 100) for key in step["arguments"])
        and _int(step["cadences_out"])
        and isinstance(step["defaults_in_effect"], dict)
        and all(_text(k, 200) and isinstance(v, dict) for k, v in step["defaults_in_effect"].items())
        and type(step["diagnostic"]) is bool
    )


def _valid_library(name: object, entry: object) -> bool:
    return (
        _text(name, 100)
        and isinstance(entry, dict)
        and all(
            _text(key, 100) and (value is None or type(value) is bool or _text(value, 200))
            for key, value in entry.items()
        )
    )


def _valid_provenance(prov: object, rid: str) -> bool:
    return (
        isinstance(prov, dict)
        and prov.get("run_id") == rid
        and prov.get("mission") == MISSION
        and _int(prov.get("tic_id"), 1)
        and len(str(prov["tic_id"])) <= MAX_TIC_DIGITS
        and _int(prov.get("sector"), 1)
        and prov["sector"] <= MAX_SECTOR
        and prov.get("cadence_s") in CADENCES_S
        and type(prov["cadence_s"]) is int
        and isinstance(prov.get("parameters"), dict)
        and isinstance(prov.get("libraries"), dict)
        and all(_valid_library(name, entry) for name, entry in prov["libraries"].items())
        and isinstance(prov.get("steps"), list)
        and 0 < len(prov["steps"]) <= 20
        and all(_valid_step(step) for step in prov["steps"])
        and _text(prov.get("flare_mcp_version"), 100)
        and _text(prov.get("data_file"), 200)
        and _text(prov.get("data_checksum"), 100)
        and _CHECKSUM_RE.fullmatch(prov["data_checksum"]) is not None
    )


def valid_result(result: object, rid: str) -> bool:
    """True if ``result`` has exactly the shape run() writes, for run ``rid``. Anything else read
    back from disk is treated as missing, never served. flares_total is the number of rows of
    flares.csv, and top_flares holds the largest of them, up to MAX_TOP_FLARES: a result stored
    before flares_total existed has another shape, so it is not served and is computed again."""
    try:
        validate_run_id(rid)
        if not isinstance(result, dict) or set(result) != RESULT_KEYS:
            return False
        files_ok = isinstance(result["files"], list) and all(
            isinstance(f, str) and (m := _FILE_RE.fullmatch(f)) is not None and m.group(1) == rid
            for f in result["files"]
        )
        texts_ok = all(
            isinstance(result[key], list) and all(_text(w) for w in result[key]) for key in ("warnings", "notes")
        )
        columns = result["flare_columns"]
        columns_ok = (
            isinstance(columns, list)
            and all(_text(c, 100) for c in columns)
            and set(altaipony.CORE_COLUMNS) <= set(columns)
        )
        ok = (
            _text(result["summary"])
            and _int(result["flares_total"])
            and columns_ok
            and isinstance(result["top_flares"], list)
            and len(result["top_flares"]) == min(result["flares_total"], MAX_TOP_FLARES)
            and all(_valid_row(row) and set(row) == {"flare", *columns, "derived_by_flare_mcp"}
                    for row in result["top_flares"])
            and files_ok
            and _valid_provenance(result["provenance"], rid)
            and texts_ok
            and result["derived_by_flare_mcp"] == derived.DEFINITIONS
        )
        # Every string, nested ones included, must be sendable: strict JSON, valid UTF-8.
        return bool(ok) and bool(json.dumps(result, allow_nan=False, ensure_ascii=False).encode("utf-8"))
    except (ValueError, TypeError, RecursionError, KeyError):  # UnicodeEncodeError is a ValueError
        return False


# ---- worker side ----


def _search(tic_id: int, sector: int):
    """The MAST product table for one star and sector. Network."""
    store.set_matplotlib_dir()
    import lightkurve as lk

    # Not the memoized search: see observations.search_mast.
    search = getattr(lk.search_lightcurve, "__wrapped__", lk.search_lightcurve)
    return search(f"TIC {tic_id}", mission=MISSION, sector=sector).table


def _download(rows, folder: Path) -> Path:
    """Download the one product in ``rows`` into ``folder`` and return the file. Network."""
    from astroquery.mast import Observations

    manifest = Observations.download_products(rows, mrp_only=False, download_dir=str(folder))
    if manifest is None or len(manifest) != 1 or str(manifest["Status"][0]) != "COMPLETE":
        raise TaskError("download_incomplete", "download")
    return Path(str(manifest["Local Path"][0]))


def _find_product(tic_id: int, sector: int, cadence: int) -> tuple[str, object]:
    set_stage("search")
    try:
        table = _search(tic_id, sector)
        picks = [
            i
            for i, row in enumerate(table)
            if str(row["author"]) == "SPOC"
            and observations._whole(row["exptime"]) == cadence
            and observations._whole(row["sequence_number"]) == sector
            and observations._is_tic(str(row["target_name"]).strip(), tic_id)
        ]
    except Exception as exc:  # network, service and table errors come in many types
        raise TaskError("search_failed", "search", type(exc).__name__) from exc
    if not picks:
        raise TaskError("no_product", "search")
    if len(picks) > 1:
        raise TaskError("several_products", "search")
    product = str(table[picks[0]]["productFilename"])
    match = store.PRODUCT_RE.fullmatch(product)
    if (
        match is None
        or int(match.group(1)) != sector
        or int(match.group(2)) != tic_id
        or product.endswith("_fast-lc.fits") != (cadence == 20)
    ):
        raise TaskError("bad_product_name", "search")
    return product, table[picks[0] : picks[0] + 1]


def _fetch(rows, product: str, folder: Path) -> Path:
    try:
        path = _download(rows, folder)
    except TaskError:
        raise
    except Exception as exc:
        raise TaskError("download_failed", "download", type(exc).__name__) from exc
    if path.name != product or not path.resolve().is_relative_to(folder.resolve()) or not path.is_file():
        raise TaskError("download_incomplete", "download")
    return path


def checked_params(params: object) -> dict:
    """The job's parameters, accepted only if they are exactly what prepare() builds, with the
    same checks prepare() applies (a threshold of 3.0 is not 3), so that nothing else in a
    params file can reach a library call."""
    try:
        if not isinstance(params, dict) or set(params) != _PARAM_KEYS:
            raise ValueError
        cadence = validate_cadence(params["cadence"])
        sector = validate_sector(params["sector"])
        tic_id = params["tic_id"]
        if not (_int(tic_id, 1) and len(str(tic_id)) <= MAX_TIC_DIGITS):
            raise ValueError
        name = params["target_name"]
        if name is not None and validate_target(name) != name:
            raise ValueError
        find = params["parameters"]["find_flares"]
        n1, n2, n3 = (validate_threshold(find[key], key.lower()) for key in ("N1", "N2", "N3"))
        n2 = None if n2 == detection_defaults(cadence)["N2"] else n2
        parameters = altaipony.effective_parameters(cadence, n1, n2, n3)
        canonical = {
            "mission": MISSION,
            "tic_id": tic_id,
            "sector": sector,
            "cadence": cadence,
            "parameters": parameters,
            "target_name": name,
            "run_id": run_id(mission=MISSION, tic_id=tic_id, sector=sector, cadence=cadence, parameters=parameters),
        }
        if json.dumps(params, sort_keys=True) != json.dumps(canonical, sort_keys=True):
            raise ValueError
    except (KeyError, TypeError, ValueError) as exc:  # InvalidInput is a ValueError
        raise TaskError("params_invalid", "params") from exc
    return params


def _columns_note(rid: str, columns: list[str]) -> str:
    lines = [
        f"Columns of flares.csv, run {rid}. Row n of the table is flare n.",
        "",
        "From AltaiPony's flare table (FlareLightCurve.find_flares), every column, unchanged and in",
        f"AltaiPony's order: {', '.join(columns)}.",
        "tstart, tstop: first and last cadence of the flare, BTJD (BJD - 2457000)",
        "dur: tstop - tstart in days",
        "ampl_rec: amplitude relative to the iterative median, over cadences istart to istop - 1",
        "ed_rec, ed_rec_err: equivalent duration and its uncertainty in seconds",
        "istart, istop: index of the first and last cadence in the cleaned light curve",
        "cstart, cstop: TESS cadence numbers of the first and last cadence",
        "An empty cell is a value AltaiPony gave as masked or not finite.",
        "",
        "Derived by flare-mcp, not by a library (columns starting with derived_):",
    ]
    for name, definition in derived.DEFINITIONS.items():
        lines += [f"derived_{name}: {definition['words']}", f"    = {definition['expression']}"]
    lines += ["", f"Inputs: {derived.INPUTS}", ""]
    return "\n".join(lines)


def _write_tables(build: Path, columns: list[str], rows: list[dict], flc: object) -> None:
    with open(build / FILE_NAMES["flares"], "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([*columns, *(f"derived_{name}" for name in derived.DEFINITIONS)])
        for row in rows:
            mine = row["derived_by_flare_mcp"]
            writer.writerow([*(row[c] for c in columns), *(mine[n] for n in derived.DEFINITIONS)])
    names = ("time", "flux", "flux_err", "quality", "cadenceno", "gp_model", "detrended_flux", "detrended_flux_err",
             "it_med")
    arrays = [derived.column(flc, name) for name in names]
    with gzip.open(build / FILE_NAMES["lightcurve"], "wt", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(names)
        writer.writerows(zip(*(a.tolist() for a in arrays)))


def _listed(items: list, singular: str, plural: str) -> str:
    """'flare 3' or 'flares 1, 2 and 3', with at most LIST_AT_MOST named and the rest counted."""
    shown = [str(i) for i in items[:LIST_AT_MOST]]
    if len(items) > LIST_AT_MOST:
        return f"{plural} {', '.join(shown)} and {len(items) - LIST_AT_MOST} more"
    if len(shown) == 1:
        return f"{singular} {shown[0]}"
    return f"{plural} {', '.join(shown[:-1])} and {shown[-1]}"


def _plots(build: Path, rid: str, flc: object, rows: list[dict], top: list[dict], raw: object, bitmask: int):
    """Draw the overview and the close-ups. Returns the files written and the warnings (one
    warning naming every figure that could not be drawn)."""
    import numpy as np

    from flare_mcp import plots

    column = derived.column
    warnings: list[str] = []
    failed: list[str] = []
    marks = [{"tstart": r["tstart"], "tstop": r["tstop"], "tpeak": r["derived_by_flare_mcp"]["tpeak"]} for r in rows]
    written = plots.attempt(
        failed,
        "the overview",
        build / "overview",
        lambda: plots.overview(
            build / "overview",
            time=column(flc, "time"),
            flux=column(flc, "flux"),
            model=column(flc, "gp_model"),
            detrended=column(flc, "detrended_flux"),
            median=column(flc, "it_med"),
            flares=marks,
            description=f"flare-mcp run {rid}: light curve and detected flares",
        ),
    )
    raw_time = column(raw, "time")
    kept = np.isin(raw_time, column(flc, "time"))
    for row in top[:MAX_CLOSEUPS]:
        stem = build / f"closeup_flare{row['flare']}"
        written += plots.attempt(
            failed,
            f"the close-up of flare {row['flare']}",
            stem,
            lambda row=row, stem=stem: plots.closeup(
                stem,
                time=raw_time,
                pdcsap=column(raw, "pdcsap_flux"),
                sap=column(raw, "sap_flux"),
                background=column(raw, "sap_bkg"),
                quality=np.nan_to_num(column(raw, "quality")),
                kept=kept,
                quality_bitmask=bitmask,
                tstart=row["tstart"],
                tstop=row["tstop"],
                description=f"flare-mcp run {rid}: flare {row['flare']} with raw flux, background and quality flags",
            ),
        )
    if failed:
        names = ", ".join(failed[:LIST_AT_MOST])
        if len(failed) > LIST_AT_MOST:
            names += f" and {len(failed) - LIST_AT_MOST} more"
        warnings.append(f"These plots could not be drawn, so they are missing from the files: {names}.")
    return written, warnings


def _count(n: int, noun: str) -> str:
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"


def _detect(home: Path, folder: Path, tic_id: int, sector: int, cadence: int, parameters: dict):
    """Find, download and run the detection on a private link to the downloaded file, taken in
    the same hold of the download lock as the download (store.snapshot_download). Returns the
    product name, the private file and AltaiPony's output.

    A shared download is removed only under its download lock, and only if it is still bad there
    (store.discard_download): another job may have just replaced it with a good copy. A file
    lightkurve cannot read is removed and fetched once more. A file whose header names another
    star or sector (WrongStar) is removed and the job fails: the archive would send the same file
    again at once, and the next call downloads afresh. If another job has already put a good file
    in its place, the detection runs once more on that file, which is never downloaded here. A
    read that failed because the machine did (a full disk, no memory left) fails the job and keeps
    the file, and so does a disk error while the file is checked under the lock.

    The private file is removed on every exception; on success run() removes it after the build.
    A worker killed outright (its time limit, or a kill from outside) leaves it in the job folder
    until that job is started again. It is normally a hard link, which store.disk_use_bytes counts
    once together with the download; it takes its full size when the download has since been
    removed or replaced, or where hard links are impossible and it is a copy."""
    product, rows = _find_product(tic_id, sector, cadence)
    path = store.data_file(home, product)
    wrong = None  # the first pass's WrongStar, when another job had already replaced the file
    for attempt in range(2):
        set_stage("download")
        if wrong is None:
            mine = store.snapshot_download(path, lambda partial: _fetch(rows, product, partial), folder)
        else:
            try:
                mine = store.snapshot_existing(path, folder)
            except store.DownloadMissing:
                raise wrong from None  # removed again in between: the first answer stands
        try:
            flc, steps = altaipony.detect(mine, parameters, expect=(tic_id, sector))
            return product, mine, flc, steps
        except altaipony.WrongStar as exc:
            mine.unlink(missing_ok=True)
            removed = store.discard_download(path, lambda p: altaipony.holds_other_star(p, tic_id, sector))
            if removed or attempt:
                raise
            wrong = exc
        except altaipony.Unreadable as exc:
            mine.unlink(missing_ok=True)
            if attempt or altaipony.machine_stopped(exc):
                raise
            store.discard_download(path, altaipony.unreadable)
        except BaseException:
            mine.unlink(missing_ok=True)
            raise
    raise AssertionError("unreachable")


def run(params: dict, folder: Path) -> dict:
    """Worker task: detect flares and write runs/<run id>/. Returns the result.

    The whole computation holds the run lock (store.building_run), so two jobs for the same run
    (a request by name and one by TIC id) compute it once: the second finds the first's run
    under the lock and returns it. The lock spans the download too, so no run can appear
    between the download and the build that this check would miss."""
    set_stage("params")
    params = checked_params(params)
    home = load_config().home
    rid = params["run_id"]
    existing = find_run(home, rid)
    if existing is not None:
        return existing
    with store.building_run(home, rid, current=lambda: find_run(home, rid)) as (build, existing):
        if existing is not None:
            return existing
        mine = None
        try:
            product, mine, flc, steps = _detect(
                home, folder, params["tic_id"], params["sector"], params["cadence"], params["parameters"]
            )
            return _build(home, build, params, product, mine, flc, steps)
        finally:
            if mine is not None:
                mine.unlink(missing_ok=True)


def _build(home: Path, build: Path, params: dict, product: str, path: Path, flc: object, steps: list) -> dict:
    """Write the run into ``build`` from AltaiPony's output and the private data file ``path``."""
    tic_id, sector, cadence, rid = params["tic_id"], params["sector"], params["cadence"], params["run_id"]
    parameters = params["parameters"]
    checksum = store.sha256_file(path)
    set_stage("flare table")
    columns, table = altaipony.flare_table(flc)
    mine = derived.per_flare(flc, table)
    flare_rows = [
        {"flare": i + 1, **row, "derived_by_flare_mcp": extra} for i, (row, extra) in enumerate(zip(table, mine))
    ]
    top = sorted(flare_rows, key=lambda r: (r["ed_rec"] is None, -(r["ed_rec"] or 0.0), r["flare"]))[:MAX_TOP_FLARES]
    raw, raw_step = altaipony.read_unmasked(path)

    warnings = [NEIGHBOR_WARNING]
    short = [r["flare"] for r in flare_rows if r["derived_by_flare_mcp"]["n_cadences"] <= SHORT_CADENCES]
    if short:
        warnings.append(
            f"{_count(len(short), 'detection')} span {SHORT_CADENCES} cadences or fewer "
            f"({_listed(short, 'flare', 'flares')}). A cosmic ray is an upward spike of one or two cadences, so a "
            "detection this short can be a cosmic ray or noise and not a flare. Check it in the light curve "
            "before using it."
        )
    if flare_rows:
        warnings.append(LONG_FLARE_WARNING)
    notes = [altaipony.N2_NOTE] if parameters["find_flares"]["max_window"] is not None else []

    provenance = build_record(tic_id=tic_id, mission=MISSION, sector=sector, cadence=cadence, parameters=parameters)
    provenance.update(
        {
            "data_file": f"mast/tess/{product}",
            "data_checksum": f"sha256:{checksum}",
            "steps": [*steps, raw_step],
            "run_id": rid,
            "derived_by_flare_mcp": derived.DEFINITIONS,
        }
    )
    summary = (
        f"AltaiPony found {_count(len(flare_rows), 'flare')} in TIC {tic_id}, sector {sector}, {cadence} s cadence, "
        f"in the {steps[-1]['cadences_out']} cadences left after cleaning."
    )
    if flare_rows:
        summary += f" The {len(top)} with the largest equivalent duration are listed."
    summary += f" Run id {rid}."

    set_stage("write run")
    _write_tables(build, columns, flare_rows, flc)
    (build / FILE_NAMES["columns"]).write_text(_columns_note(rid, columns))
    set_stage("plots")
    figures, plot_warnings = _plots(build, rid, flc, flare_rows, top, raw, parameters["clean"]["quality_bitmask"])
    set_stage("write run")
    names = [FILE_NAMES[k] for k in ("flares", "columns", "lightcurve")] + [p.name for p in figures]
    names += [FILE_NAMES["provenance"], FILE_NAMES["result"]]
    result = {
        "summary": summary,
        "flares_total": len(flare_rows),
        "flare_columns": columns,
        "top_flares": top,
        "files": [f"runs/{rid}/{name}" for name in names],
        "provenance": provenance,
        "warnings": warnings + plot_warnings,
        "notes": notes,
        "derived_by_flare_mcp": derived.DEFINITIONS,
    }
    if not valid_result(result, rid):
        raise RuntimeError("the result does not have the shape valid_result expects")
    store.write_atomic(build / FILE_NAMES["provenance"], provenance)
    store.write_atomic(build / FILE_NAMES["result"], result)
    return result
