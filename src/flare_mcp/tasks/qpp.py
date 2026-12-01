"""test_qpp: test one flare of a finished 20 s detect_flares run for a stationary QPP with AFINO.

Server side: ``prepare`` checks the request against the detection run (it must be current and
at 20 s; the flare must be one of its rows) and computes the QPP run id and the job id;
``find_run`` returns a finished QPP result that is still valid; ``submit`` starts the job;
``job_outcome`` reports a job with its result. Worker side: ``run`` reads the detection run's
data file again with lightkurve, cuts the four windows, fits every usable window with every seed
through AFINO (detectors/afino.py), applies the declared procedure (qpp_procedure.py) and
writes the result folder. ``analyze`` is the core both the task and the remote check use.
"""

import csv
import json
import math
import re
from pathlib import Path

from flare_mcp import qpp_procedure as procedure
from flare_mcp import store
from flare_mcp.config import Config, allowed_range, load_config
from flare_mcp.detectors import afino
from flare_mcp.executor import Executor, JobView, TaskError, read_job, set_stage
from flare_mcp.executor import submit as submit_job
from flare_mcp.provenance import build_record, job_id, library_versions, qpp_run_id
from flare_mcp.tasks import flares
from flare_mcp.validation import (
    InvalidInput,
    validate_flare_number,
    validate_run_id,
    validate_seeds,
)

TASK = "test_qpp"
# Wall time of one round of fits (each worker process doing one fit: the three models of one
# window and seed), each fit with one linear-algebra thread, measured on a 16-core machine for
# windows of 281 to 701 cadences (the published flares' windows hold 22 to 613): 20 fits took
# 11.3 to 11.9 s on 1 worker (0.6 s per fit), 7.0 to 7.3 s on 2, 4.6 to 4.8 s on 4 and 3.8 to
# 4.1 s on 8 (1.3 to 1.4 s per round, the start of the fit processes included). A whole job on
# each of the two published flares (read, 20 fits on 8 workers, plots) took 5 s. 1.5 s per round
# covers all of these; OVERHEAD_S is for reading the light curve and the plots.
SECONDS_PER_FIT = 1.5
OVERHEAD_S = 5
NEIGHBOR_WARNING = (
    "A flare from a neighboring star in the same photometric aperture is not ruled out, and neither is an "
    "oscillation from it: flare-mcp does not check which star in the aperture flared."
)
FILE_NAMES = {"fits": "qpp_fits.csv", "provenance": "provenance.json", "result": "result.json"}
RESULT_KEYS = {
    "summary", "verdict", "reported_window", "period_s", "period_width_s", "windows", "fits", "declaration",
    "caveat", "warnings", "files", "provenance",
}
_PARAM_KEYS = {
    "detection_run_id", "flare", "tstart", "tstop", "tic_id", "sector", "data_file", "data_checksum", "seeds",
    "procedure", "qpp_run_id",
}
_FILE_RE = re.compile(r"runs/([0-9a-f]{16})/([a-z0-9_]+\.(?:csv|json|pdf|png))")
_CHECKSUM_RE = re.compile(r"sha256:([0-9a-f]{64})")
_FIT_COLUMNS = (
    "tau", "seed", "passes", "period_s", "period_width_s", "dbic_0_minus_1", "dbic_2_minus_1", "bic_m0",
    "bic_m1", "bic_m2", "rchi2_m0", "rchi2_m1", "rchi2_m2", "probability_m0", "probability_m1", "probability_m2",
    "m1_lowest", "resolvable", "f_min_hz", "f_max_hz", "n_frequencies", "on_limit", "error",
)


def expected_run_time_s(seeds: int, workers: int) -> float:
    """A rough estimate of how long the job takes: 4 windows times ``seeds`` AFINO fits, ``workers``
    at a time, about SECONDS_PER_FIT per round, plus OVERHEAD_S (see SECONDS_PER_FIT)."""
    fits = len(procedure.TAUS) * seeds
    return math.ceil(fits / max(1, min(workers, fits))) * SECONDS_PER_FIT + OVERHEAD_S


# ---- the flare row of a detection run ----


def _flare_row(home: Path, detection_run_id: str, flare: int) -> tuple[float, float, int]:
    """AltaiPony's tstart and tstop of row ``flare`` of the run's flares.csv, and the number of
    rows. A file that cannot be read gives InvalidInput."""
    path = store.run_dir(home, detection_run_id) / flares.FILE_NAMES["flares"]
    try:
        with open(path, newline="") as handle:
            rows = list(csv.reader(handle))
        header, body = rows[0], rows[1:]
        start, stop = header.index("tstart"), header.index("tstop")
    except (OSError, ValueError, IndexError, csv.Error, UnicodeDecodeError) as exc:
        raise InvalidInput(
            f"The flare table of run {detection_run_id} cannot be read. Call detect_flares again."
        ) from exc
    if not body:
        raise InvalidInput(f"detect_flares run {detection_run_id} found no flares, so there is no flare to test.")
    if flare > len(body):
        raise InvalidInput(f"flare must be between 1 and {len(body)} for run {detection_run_id}, got {flare}")
    try:
        tstart, tstop = float(body[flare - 1][start]), float(body[flare - 1][stop])
    except (ValueError, IndexError) as exc:
        raise InvalidInput(f"Row {flare} of the flare table of run {detection_run_id} cannot be read.") from exc
    if not (math.isfinite(tstart) and math.isfinite(tstop) and tstop >= tstart):
        raise InvalidInput(f"Row {flare} of the flare table of run {detection_run_id} has no usable start and stop.")
    return tstart, tstop, len(body)


class RunGone(InvalidInput):
    """The detection run is missing, damaged or out of date (error code run_gone)."""


class DataChanged(InvalidInput):
    """The detection run is there, but its light-curve file no longer has the recorded checksum
    (error code data_changed)."""


_AGAIN = "Call detect_flares again, then test_qpp with the run id it returns."


def _current_detection(home: Path, detection_run_id: str) -> dict:
    """The detection run, if it is valid, its files and data file are intact, and it is the run
    detect_flares would give now (the same check get_job applies to a detection job)."""
    detection = flares.find_run(home, detection_run_id)
    if detection is None:
        stored = store.read_json(store.run_dir(home, detection_run_id) / flares.FILE_NAMES["result"])
        if flares.valid_result(stored, detection_run_id) and all((home / f).is_file() for f in stored["files"]):
            raise DataChanged(
                f"The light-curve file of detect_flares run {detection_run_id} changed or is gone since the run "
                f"was made, so its flare times may no longer fit it. {_AGAIN}"
            )
        raise RunGone(f"There is no current detect_flares run with id {detection_run_id}. {_AGAIN}")
    if not flares.made_with_installed_libraries(detection, detection_run_id):
        raise RunGone(
            f"detect_flares run {detection_run_id} was made with other library versions than the ones installed "
            f"now, so it is out of date. {_AGAIN}"
        )
    return detection


def _build_params(home: Path, detection_run_id: str, flare: int, seeds: int) -> dict:
    prov = _current_detection(home, detection_run_id)["provenance"]
    if prov["cadence_s"] != procedure.CADENCE_S:
        raise InvalidInput(
            f"test_qpp needs a 20 s detect_flares run, and run {detection_run_id} is at {prov['cadence_s']} s. At "
            "2-minute cadence the shortest period AFINO can resolve is 240 s (twice the cadence), which leaves "
            "almost none of the periods its bump model searches (up to about 300 s). Call detect_flares with "
            "cadence=20."
        )
    tstart, tstop, _ = _flare_row(home, detection_run_id, flare)
    seed_list = list(range(1, seeds + 1))
    params = {
        "detection_run_id": detection_run_id,
        "flare": flare,
        "tstart": tstart,
        "tstop": tstop,
        "tic_id": prov["tic_id"],
        "sector": prov["sector"],
        "data_file": prov["data_file"],
        "data_checksum": prov["data_checksum"],
        "seeds": seed_list,
        "procedure": procedure.PROCEDURE,
    }
    params["qpp_run_id"] = qpp_run_id(
        detection_run_id=detection_run_id,
        flare=flare,
        tstart=tstart,
        tstop=tstop,
        data_checksum=prov["data_checksum"],
        procedure=procedure.PROCEDURE,
        seeds=seed_list,
    )
    return params


# ---- server side ----


def prepare(run_id: object, flare: object, seeds: object) -> dict:
    """Check the request and compute its ids. Reads only local files."""
    config = load_config()
    rid = validate_run_id(run_id)
    number = validate_flare_number(flare)
    count = validate_seeds(seeds, config.qpp_seeds_max) or config.qpp_seeds_default
    params = _build_params(config.home, rid, number, count)
    return {"params": params, "job_id": job_id(TASK, params, libraries=library_versions())}


def _read_run(home: Path, qrid: str, with_failures: bool) -> dict | None:
    result = store.read_json(store.run_dir(home, qrid) / FILE_NAMES["result"])
    if valid_result(result, qrid) and is_current(result, home) and (with_failures or not has_failures(result)):
        return result
    return None


def has_failures(result: dict) -> bool:
    """True if any fit of the result raised. Such a result is shown to the job that made it but
    never reused: a repeated request computes it again."""
    return any(fit.get("error") for fit in result["fits"]) or any(w["failures"] for w in result["windows"])


def find_run(home: Path, qrid: str, with_failures: bool = False) -> dict | None:
    """The finished QPP result ``qrid`` if it is valid and current, and (unless ``with_failures``)
    no fit of it raised; looked for once more under the swap lock when missing, as for a
    detection run."""
    found = _read_run(home, qrid, with_failures)
    if found is None:
        with store.file_lock(store.swap_lock(home, qrid), shared=True):
            found = _read_run(home, qrid, with_failures)
    return found


def is_current(result: dict, home: Path) -> bool:
    """Every listed file is there and the data file has the checksum the result recorded."""
    if not all((home / name).is_file() for name in result["files"]):
        return False
    prov = result["provenance"]
    match = _CHECKSUM_RE.fullmatch(prov["data_checksum"])
    try:
        path = store.data_file(home, prov["data_file"].removeprefix("mast/tess/"))
        return match is not None and store.sha256_file(path) == match.group(1)
    except (OSError, ValueError):
        return False


def submit(executor: Executor, config: Config, prepared: dict) -> JobView:
    qrid = prepared["params"]["qpp_run_id"]
    return submit_job(
        executor,
        config,
        TASK,
        prepared["job_id"],
        prepared["params"],
        done_is_stale=lambda: find_run(config.home, qrid) is None,
    )


def _job_params(home: Path, job: str) -> tuple[dict | None, str | None]:
    """The checked parameters of a test_qpp job, or None and the error code that says why not."""
    payload = store.read_json(store.job_dir(home, job) / "params.json")
    if not isinstance(payload, dict) or payload.get("task") != TASK:
        return None, "params_invalid"
    try:
        return checked_params(payload.get("params"), home), None
    except TaskError as exc:
        return None, exc.code


def job_params(home: Path, job: str) -> dict | None:
    return _job_params(home, job)[0]


def params_problem(home: Path, job: str) -> str | None:
    """Why the job's parameters cannot be used now: run_gone or data_changed when the detection
    run or its data file is gone or changed, params_invalid otherwise, None when they can."""
    return _job_params(home, job)[1]


def job_outcome(home: Path, job: str) -> tuple[JobView | None, dict | None, dict | None]:
    """(state, parameters, result) of a test_qpp job, as flares.job_outcome. A result in which some
    fits failed is shown only to a job whose own status is done: not while the job runs again to
    replace it, and not when that new run failed, died or timed out (the job then reports why)."""
    view = read_job(home, job)
    if view is None:
        return None, None, None
    params = job_params(home, job)
    result = find_run(home, params["qpp_run_id"], with_failures=view.state == "done") if params else None
    if result is not None:
        view = JobView("done", started_mono=view.started_mono)
    return view, params, result


def request_warnings(params: dict | None) -> list[str]:
    return []


# ---- checking what is read back ----


def checked_params(params: object, home: Path) -> dict:
    """The job's parameters, accepted only if they are exactly what prepare() builds from the
    detection run as it is now, so nothing else in a params file reaches a library call. A
    detection run that is gone or out of date gives run_gone, a changed data file data_changed.

    The number of seeds is checked against the hard range of the setting, not the configured
    maximum: that one limits new requests, and a job made under a higher one stays readable."""
    try:
        if not isinstance(params, dict) or set(params) != _PARAM_KEYS:
            raise ValueError
        rid = validate_run_id(params["detection_run_id"])
        number = validate_flare_number(params["flare"])
        seeds = params["seeds"]
        if not (isinstance(seeds, list) and seeds and len(seeds) <= allowed_range("qpp_seeds_max")[1]):
            raise ValueError
        canonical = _build_params(home, rid, number, len(seeds))
        if json.dumps(params, sort_keys=True) != json.dumps(canonical, sort_keys=True):
            raise ValueError
    except RunGone as exc:
        raise TaskError("run_gone", "params") from exc
    except DataChanged as exc:
        raise TaskError("data_changed", "params") from exc
    except (KeyError, TypeError, ValueError) as exc:  # InvalidInput is a ValueError
        raise TaskError("params_invalid", "params") from exc
    return params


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
    return type(value) in (int, float) and math.isfinite(value)


_WINDOW_NUMBERS = (
    "start_btjd", "end_btjd", "period_s", "period_width_s", "dbic_0_minus_1_min", "dbic_0_minus_1_max",
    "dbic_2_minus_1_min", "dbic_2_minus_1_max", "probability_m1_min", "probability_m1_max",
)


def _valid_window(row: object) -> bool:
    return (
        isinstance(row, dict)
        and row.get("tau") in procedure.TAUS
        and row.get("verdict") in procedure.VERDICTS
        and all(_num(row.get(k), k not in ("start_btjd", "end_btjd")) for k in _WINDOW_NUMBERS)
        and all(type(row.get(k)) is int and row[k] >= 0 for k in ("n_points", "n_gaps", "seeds_fitted",
                                                                    "seeds_passing"))
        and (row.get("reason") is None or _text(row["reason"], 200))
        and isinstance(row.get("failures"), list)
        and all(_text(f, 100) for f in row["failures"])
    )


def _valid_fit(row: object) -> bool:
    return (
        isinstance(row, dict)
        and row.get("tau") in procedure.TAUS
        and type(row.get("seed")) is int
        and type(row.get("passes")) is bool
        and all(_num(v) or type(v) in (bool, str, list) for v in row.values())
    )


def valid_result(result: object, qrid: str) -> bool:
    """True if ``result`` has exactly the shape run() writes, for QPP run ``qrid``."""
    try:
        validate_run_id(qrid)
        if not isinstance(result, dict) or set(result) != RESULT_KEYS:
            return False
        prov = result["provenance"]
        ok = (
            _text(result["summary"])
            and result["verdict"] in procedure.VERDICTS
            and (result["reported_window"] is None or result["reported_window"] in procedure.TAUS)
            and _num(result["period_s"])
            and _num(result["period_width_s"])
            and isinstance(result["windows"], list)
            and len(result["windows"]) == len(procedure.TAUS)
            and all(_valid_window(w) for w in result["windows"])
            and isinstance(result["fits"], list)
            and all(_valid_fit(f) for f in result["fits"])
            and result["declaration"] == procedure.DECLARATION
            and result["caveat"] == procedure.CAVEAT
            and isinstance(result["warnings"], list)
            and all(_text(w) for w in result["warnings"])
            and isinstance(result["files"], list)
            and all(isinstance(f, str) and (m := _FILE_RE.fullmatch(f)) and m.group(1) == qrid for f in result["files"])
            and isinstance(prov, dict)
            and prov.get("run_id") == qrid
            and _text(prov.get("data_file"), 200)
            and _CHECKSUM_RE.fullmatch(prov.get("data_checksum", "")) is not None
            and isinstance(prov.get("steps"), list)
            and isinstance(prov.get("libraries"), dict)
            and type(prov.get("detection_run_id")) is str
            and type(prov.get("flare")) is int
        )
        return bool(ok) and bool(json.dumps(result, allow_nan=False, ensure_ascii=False).encode("utf-8"))
    except (ValueError, TypeError, RecursionError, KeyError, AttributeError):
        return False


# ---- the analysis ----


def _fit_task(times_s: object, flux: object, seed: int) -> tuple:
    """One fit as it is handed to _fit_one: the flux as its raw bytes and its dtype string (byte
    order included), so a fit process rebuilds exactly the array that was read. Pickling the
    array itself would give a fit process the native byte order instead."""
    import numpy as np

    array = np.asarray(flux)
    return times_s, np.ascontiguousarray(array).tobytes(), array.dtype.str, seed


def _fit_one(task: tuple) -> dict:
    import numpy as np

    times_s, raw, dtype, seed = task
    flux = np.frombuffer(raw, dtype=np.dtype(dtype)).copy()  # the array as read, writable
    record: dict = {"calls": []}
    try:
        return {**afino.fit(times_s, flux, seed, threads=procedure.FIT_THREADS, record=record), **record}
    except (MemoryError, OSError):
        raise  # the machine or the data folder, not this fit: the job fails and says so
    except Exception as exc:  # one fit's failure is recorded, never hidden; only the class name is kept
        return {"seed": seed, "error": type(exc).__name__, **record}


# Imported once by the fork server, so each fit process starts with AFINO and numpy loaded.
_PRELOAD = ["flare_mcp.tasks.qpp", "afino.afino_main_analysis3", "afino.afino_series"]
_WATCH_S = 0.25


def _follow_parent(worker: int, worker_start: int | None) -> None:
    """Initializer of every fit process: a thread that ends the process as soon as the worker
    that asked for the fits is gone (or its fork server, the process's own parent, is)."""
    import os
    import threading
    import time

    from flare_mcp.executor import pid_alive

    parent = os.getppid()

    def watch() -> None:
        while os.getppid() == parent and pid_alive(worker, worker_start):
            time.sleep(_WATCH_S)
        os._exit(1)

    threading.Thread(target=watch, daemon=True).start()


def _run_fits(tasks: list[tuple], workers: int) -> list[dict]:
    """Every fit, in the order of ``tasks``. Each fit seeds numpy itself, so running them in
    separate processes gives the same numbers as running them one after the other.

    The fit processes come from a fork server, a fresh process that holds none of the worker's
    open files (the run lock among them) and none of its threads, and each one ends itself when
    the worker is gone, so a worker killed alone leaves nothing behind that could keep the run
    lock or go on computing."""
    if workers <= 1 or len(tasks) <= 1:
        return [_fit_one(t) for t in tasks]
    import multiprocessing
    import os
    from concurrent.futures import ProcessPoolExecutor

    from flare_mcp.executor import process_start

    context = multiprocessing.get_context("forkserver")
    context.set_forkserver_preload(_PRELOAD)
    with ProcessPoolExecutor(
        max_workers=min(workers, len(tasks)),
        mp_context=context,
        initializer=_follow_parent,
        initargs=(os.getpid(), process_start(os.getpid())),
    ) as pool:
        return list(pool.map(_fit_one, tasks))


def analyze(time_btjd: object, flux: object, tstart: float, tstop: float, seeds: list[int], workers: int) -> dict:
    """The procedure for one flare on one light curve (times in BTJD, raw PDCSAP flux): the
    windows, the data checks, every AFINO fit and the declared verdicts."""
    wins = procedure.windows(tstart, tstop)
    set_stage("qpp windows")
    checks = [procedure.cut(time_btjd, flux, w) for w in wins]
    tasks, where = [], []
    for i, check in enumerate(checks):
        if check["reason"] is None:
            for seed in seeds:
                tasks.append(_fit_task(check["times_s"], check["flux"], seed))
                where.append(i)
    set_stage("AFINO main_analysis")
    fits = _run_fits(tasks, workers)
    set_stage("verdict")
    by_window = [[] for _ in wins]
    raw = [[] for _ in wins]
    for i, fit in zip(where, fits):
        by_window[i].append(procedure.evaluate(fit, afino.LIMITS, afino.PARAM_NAMES))
        raw[i].append(fit)
    rows = [procedure.summarize_window(w, c, e) for w, c, e in zip(wins, checks, by_window)]
    verdict, reported = procedure.flare_verdict(rows)
    chosen = rows[reported] if reported is not None else None
    return {
        "verdict": verdict,
        "reported_window": reported,
        "period_s": chosen["period_s"] if chosen else None,
        "period_width_s": chosen["period_width_s"] if chosen else None,
        "windows": rows,
        "fits": [{"tau": wins[i]["tau"], **e} for i, evaluations in enumerate(by_window) for e in evaluations],
        "checks": checks,
        "raw_fits": raw,
    }


# ---- worker side ----


def _fits_csv(path: Path, fits: list[dict]) -> None:
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(_FIT_COLUMNS)
        for fit in fits:
            writer.writerow(["; ".join(fit[c]) if c == "on_limit" and fit.get(c) else fit.get(c) for c in _FIT_COLUMNS])


def _plots(build: Path, qrid: str, lc_time, lc_flux, analysis: dict) -> tuple[list[Path], list[str]]:
    from flare_mcp import plots

    failed: list[str] = []
    reported = analysis["reported_window"]
    written = plots.attempt(
        failed,
        "the window plot",
        build / "qpp_windows",
        lambda: plots.qpp_windows(
            build / "qpp_windows",
            time=lc_time,
            flux=lc_flux,
            windows=analysis["windows"],
            description=f"flare-mcp QPP run {qrid}: the flare and its four windows",
            preview=reported is None,
        ),
    )
    for row, check, fits in zip(analysis["windows"], analysis["checks"], analysis["raw_fits"]):
        first = next((f for f in fits if not f.get("error")), None)
        if check["reason"] is not None or first is None:
            continue
        stem = build / f"qpp_spectrum_window{row['tau']}"
        written += plots.attempt(
            failed,
            f"the spectrum of window {row['tau']}",
            stem,
            lambda stem=stem, check=check, first=first, row=row: plots.qpp_spectrum(
                stem,
                spectrum=afino.spectrum(check["times_s"], check["flux"], first["models"]),
                tau=row["tau"],
                seed=first["seed"],
                description=f"flare-mcp QPP run {qrid}: AFINO spectrum of window {row['tau']}, seed {first['seed']}",
                preview=row["tau"] == reported,
            ),
        )
    warnings = []
    if failed:
        warnings.append(f"These plots could not be drawn, so they are missing from the files: {', '.join(failed)}.")
    return written, warnings


def _thread_pools(analysis: dict) -> list[dict]:
    """The linear-algebra thread pools in effect at the end of the fits (library, version and
    thread count), each different one once, as the fits recorded them in their own processes."""
    seen = {
        json.dumps(pool, sort_keys=True)
        for window in analysis["raw_fits"]
        for fit in window
        for pool in fit.get("thread_pools", [])
    }
    return [json.loads(pool) for pool in sorted(seen)]


def _summary(params: dict, analysis: dict) -> str:
    verdict = analysis["verdict"]
    text = (f"test_qpp on flare {params['flare']} of run {params['detection_run_id']} (TIC {params['tic_id']}): "
            f"{verdict}")
    if analysis["reported_window"] is not None:
        text += f" in window {analysis['reported_window']}"
        if analysis["period_s"] is not None:
            text += (f", period {analysis['period_s']:.4g} s, width of the spectral peak "
                     f"{analysis['period_width_s']:.3g} s")
    return text + f", with {len(params['seeds'])} seeds per window. Run id {params['qpp_run_id']}."


def run(params: dict, folder: Path) -> dict:
    """Worker task: test one flare and write runs/<QPP run id>/. Returns the result."""
    set_stage("params")
    home = load_config().home
    params = checked_params(params, home)
    qrid = params["qpp_run_id"]
    existing = find_run(home, qrid)
    if existing is not None:
        return existing
    with store.building_run(home, qrid, current=lambda: find_run(home, qrid)) as (build, existing):
        if existing is not None:
            return existing
        set_stage("read run")
        path = store.data_file(home, params["data_file"].removeprefix("mast/tess/"))
        # A snapshot of the detection run's own file, under its download lock; never a download.
        # The file gone since checked_params looked is the same case as a changed file. Every
        # OSError (a missing or unwritable job folder, a full disk) is the data folder's, and
        # reaches the worker, which reports it as such.
        try:
            mine = store.snapshot_existing(path, folder)
        except store.DownloadMissing as exc:
            raise TaskError("data_changed", "read run") from exc
        try:
            # checked_params found the shared file intact, but another job can replace it before the
            # snapshot is taken; this check is on the very bytes that are read.
            if "sha256:" + store.sha256_file(mine) != params["data_checksum"]:
                raise TaskError("data_changed", "read run")
            lc, steps = afino.read(mine)
            return _build(home, build, params, lc, steps)
        finally:
            mine.unlink(missing_ok=True)  # on every exception, and on success after the build


def _build(home: Path, build: Path, params: dict, lc: object, steps: list) -> dict:
    import numpy as np

    qrid = params["qpp_run_id"]
    time = np.asarray(lc.time.value, dtype=float)
    flux = np.ma.filled(np.ma.asarray(lc.flux.value), np.nan)  # in the dtype read: AFINO gets it unconverted
    analysis = analyze(time, flux, params["tstart"], params["tstop"], params["seeds"], load_config().worker_processes)
    set_stage("write run")
    _fits_csv(build / FILE_NAMES["fits"], analysis["fits"])
    set_stage("plots")
    figures, plot_warnings = _plots(build, qrid, time, flux, analysis)
    # Every call some fit entered, from the record each fit keeps even when it raises.
    made = {call for window in analysis["raw_fits"] for fit in window for call in fit.get("calls", [])}
    set_stage("write run")
    warnings = [NEIGHBOR_WARNING]
    skipped = [r for r in analysis["windows"] if r["reason"] is not None]
    if skipped:
        warnings.append(
            "Not fitted (insufficient_data): "
            + "; ".join(f"window {r['tau']}, {r['reason']}" for r in skipped)
            + "."
        )
    failures = sorted({f for r in analysis["windows"] for f in r["failures"]})
    if failures:
        warnings.append(f"Some AFINO fits failed ({', '.join(failures)}); they count as not passing.")
    low_probability = procedure.fit_probability_warning(analysis["windows"], analysis["reported_window"])
    if low_probability:
        warnings.append(low_probability)
    provenance = build_record(
        tic_id=params["tic_id"],
        mission=flares.MISSION,
        sector=params["sector"],
        cadence=int(procedure.CADENCE_S),
        parameters={"procedure": procedure.PROCEDURE, "seeds": params["seeds"]},
        seed=None,
    )
    provenance.update(
        {
            "run_id": qrid,
            "detection_run_id": params["detection_run_id"],
            "flare": params["flare"],
            "flare_tstart_btjd": params["tstart"],
            "flare_tstop_btjd": params["tstop"],
            "seeds": params["seeds"],
            "data_file": params["data_file"],
            "data_checksum": params["data_checksum"],
            "steps": [*steps, *afino.fit_steps(procedure.FIT_THREADS, made)],  # only the calls made
            "fit_thread_pools": _thread_pools(analysis),
            "declaration": procedure.DECLARATION,
            "fits": analysis["fits"],
        }
    )
    names = [FILE_NAMES["fits"], *(p.name for p in figures), FILE_NAMES["provenance"], FILE_NAMES["result"]]
    result = {
        "summary": _summary(params, analysis),
        "verdict": analysis["verdict"],
        "reported_window": analysis["reported_window"],
        "period_s": analysis["period_s"],
        "period_width_s": analysis["period_width_s"],
        "windows": analysis["windows"],
        "fits": analysis["fits"],
        "declaration": procedure.DECLARATION,
        "caveat": procedure.CAVEAT,
        "warnings": warnings + plot_warnings,
        "files": [f"runs/{qrid}/{name}" for name in names],
        "provenance": provenance,
    }
    if not valid_result(result, qrid):
        raise RuntimeError("the result does not have the shape valid_result expects")
    store.write_atomic(build / FILE_NAMES["provenance"], provenance)
    store.write_atomic(build / FILE_NAMES["result"], result)
    return result
