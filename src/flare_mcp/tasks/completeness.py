"""estimate_completeness: how many synthetic flares the detection of a finished detect_flares run
finds again, against flare amplitude and duration.

Server side: ``prepare`` checks the request against the detection run (it must be current) and
computes the completeness run id and the job id; ``find_run`` returns a finished result that is
still valid; ``submit`` starts the job; ``job_outcome`` reports a job with its result. Worker side:
``run`` reads the detection run's data file again and runs the detection on it without injections
(it must give the run's own flare table); then it draws every round (completeness_procedure.py),
and in each round adds the round's synthetic flares to a copy of the light curve and runs the
run's detection on that copy (detectors/altaipony.py), several rounds side by side in pool
processes; it tabulates what came back and writes the result folder.

A result is reused like a detection run: while every file it lists is there and the data file has
the checksum it recorded. One in which some rounds failed is a finished result too: it says so in
a warning and is reused like any other.
"""

import csv
import json
import math
import re
from pathlib import Path

from flare_mcp import completeness_procedure as procedure
from flare_mcp import store
from flare_mcp.config import Config, allowed_range, load_config
from flare_mcp.detectors import altaipony
from flare_mcp.executor import Executor, JobView, TaskError, read_job, set_stage
from flare_mcp.executor import submit as submit_job
from flare_mcp.pool import run_in_processes
from flare_mcp.provenance import build_record, completeness_run_id, job_id, library_versions
from flare_mcp.tasks import flares
from flare_mcp.validation import InvalidInput, validate_rounds, validate_run_id

TASK = "estimate_completeness"
# Wall time of fresh builds (reading, the run without injections, the start of the pool processes,
# every round with 10 flares placed, the plot and the writes), measured on a 16-core machine that
# was partly busy with other work. TIC 140045538 sector 1 at 120 s (18,230 cadences): 4 and 12
# rounds took 24.2 and 65.6 s on 1 worker (5.2 s per round) and 15.5 and 27.5 s on 4 workers (6.0 s
# per batch of 4 rounds). AU Mic sector 27 at 20 s (100,445 cadences): 64.1 and 156.9 s on 1 worker
# (11.6 s per round) and 26.7 and 60.9 s on 4 workers (17.1 s per batch). What is left beside the
# rounds was 3.5 to 17.7 s. SECONDS_PER_BATCH is the wall time of one batch of rounds (each worker
# process doing one round) at that cadence, the larger of the two measured values; OVERHEAD_S
# covers the rest. With 1 worker the estimate is therefore high, by up to about 40% at 20 s.
SECONDS_PER_BATCH = {120: 6.0, 20: 17.0}
OVERHEAD_S = 20
NEIGHBOR_WARNING = flares.NEIGHBOR_WARNING
# A cell with fewer scored injections than this gets a warning: one flare more or less moves its
# fraction by more than 0.1.
THIN_CELL = 10
# Failed rounds listed one by one in provenance.json; the rest are counted.
FAILED_LISTED = 100
FILE_NAMES = {
    "injections": "injections.csv",
    "table": "recovery.csv",
    "provenance": "provenance.json",
    "result": "result.json",
}
FIGURE = "recovery"
RESULT_KEYS = {
    "summary", "counts", "scatter", "flux_level", "excluded_cadence_share", "table", "declaration", "caveat",
    "warnings", "files", "provenance",
}
COUNT_KEYS = ("requested", "placed", "unplaced", "scored", "recovered", "failed_rounds")
INJECTION_COLUMNS = (
    "round", "slot", "seed", "placed", "scored", "peak_time_btjd", "ampl", "ampl_over_scatter", "fwhm_d", "fwhm_min",
    "max_sampled", "ed_inj_s", "recovered", "detection_starts_after_peak", "det_tstart", "det_tstop", "det_ed_rec",
    "det_ampl_rec", "error",
)
_PARAM_KEYS = {
    "detection_run_id", "tic_id", "sector", "cadence", "parameters", "data_file", "data_checksum", "rounds",
    "procedure", "completeness_run_id",
}
_FILE_RE = re.compile(r"runs/([0-9a-f]{16})/([a-z0-9_]+\.(?:csv|json|pdf|png))")
_CHECKSUM_RE = re.compile(r"sha256:([0-9a-f]{64})")


def expected_run_time_s(rounds: int, workers: int, cadence: int) -> float:
    """A rough estimate of how long the job takes at ``cadence`` (20 or 120 s): ``rounds`` passes of
    detrending and search, ``workers`` at a time, SECONDS_PER_BATCH per batch, plus OVERHEAD_S.
    When the cadence is not known, a caller asks for both cadences and gives the range."""
    return math.ceil(rounds / max(1, min(workers, rounds))) * SECONDS_PER_BATCH[cadence] + OVERHEAD_S


# ---- the request ----


RunGone = flares.RunGone
DataChanged = flares.DataChanged


def _build_params(home: Path, detection_run_id: str, rounds: int) -> dict:
    prov = flares.current_run(home, detection_run_id, TASK)["provenance"]
    settings = procedure.procedure(prov["cadence_s"])
    params = {
        "detection_run_id": detection_run_id,
        "tic_id": prov["tic_id"],
        "sector": prov["sector"],
        "cadence": prov["cadence_s"],
        "parameters": prov["parameters"],
        "data_file": prov["data_file"],
        "data_checksum": prov["data_checksum"],
        "rounds": rounds,
        "procedure": settings,
    }
    params["completeness_run_id"] = completeness_run_id(
        detection_run_id=detection_run_id,
        data_checksum=prov["data_checksum"],
        rounds=rounds,
        procedure=settings,
    )
    return params


# ---- server side ----


def prepare(run_id: object, rounds: object) -> dict:
    """Check the request and compute its ids. Reads only local files."""
    config = load_config()
    rid = validate_run_id(run_id)
    count = validate_rounds(rounds, config.injection_rounds_max) or config.injection_rounds_default
    params = _build_params(config.home, rid, count)
    return {"params": params, "job_id": job_id(TASK, params, libraries=library_versions())}


def _read_run(home: Path, crid: str) -> dict | None:
    result = store.read_json(store.run_dir(home, crid) / FILE_NAMES["result"])
    if valid_result(result, crid) and is_current(result, home):
        return result
    return None


def find_run(home: Path, crid: str) -> dict | None:
    """The finished completeness result ``crid`` if it is valid and current; looked for once more
    under the swap lock when missing, as for a detection run. A result with failed rounds is
    returned like any other."""
    found = _read_run(home, crid)
    if found is None:
        with store.file_lock(store.swap_lock(home, crid), shared=True):
            found = _read_run(home, crid)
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
    crid = prepared["params"]["completeness_run_id"]
    return submit_job(
        executor,
        config,
        TASK,
        prepared["job_id"],
        prepared["params"],
        done_is_stale=lambda: find_run(config.home, crid) is None,
    )


def _job_params(home: Path, job: str) -> tuple[dict | None, str | None]:
    """The checked parameters of an estimate_completeness job, or None and the error code that
    says why not."""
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
    """As qpp.params_problem: run_gone or data_changed when the detection run or its data file is
    gone or changed, params_invalid otherwise, None when the parameters can be used."""
    return _job_params(home, job)[1]


def job_outcome(home: Path, job: str) -> tuple[JobView | None, dict | None, dict | None]:
    """(state, parameters, result) of an estimate_completeness job, as flares.job_outcome: a job
    whose result is there and current counts as done, whatever its own status says."""
    view = read_job(home, job)
    if view is None:
        return None, None, None
    params = job_params(home, job)
    result = find_run(home, params["completeness_run_id"]) if params else None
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

    The number of rounds is checked against the hard range of the setting, not the configured
    maximum: that one limits new requests, and a job made under a higher one stays readable."""
    try:
        if not isinstance(params, dict) or set(params) != _PARAM_KEYS:
            raise ValueError
        rid = validate_run_id(params["detection_run_id"])
        rounds = validate_rounds(params["rounds"], int(allowed_range("injection_rounds_max")[1]))
        if rounds is None:
            raise ValueError
        canonical = _build_params(home, rid, rounds)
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


def _count(value: object) -> bool:
    return type(value) is int and 0 <= value < 2**53


def _valid_table(table: object, cadence: int) -> bool:
    """Every (FWHM bin, amplitude bin) pair once, in the order tabulate() writes them, each cell
    with the keys and types it writes."""
    w_edges, a_edges = procedure.FWHM_EDGES_MIN[cadence], procedure.AMPL_EDGES
    expected = [(w_edges[w], w_edges[w + 1], a_edges[a], a_edges[a + 1])
                for w in range(len(w_edges) - 1) for a in range(len(a_edges) - 1)]
    if not isinstance(table, list) or len(table) != len(expected):
        return False
    for cell, bounds in zip(table, expected):
        if not isinstance(cell, dict) or list(cell) != list(procedure.CELL_KEYS):
            return False
        if tuple(cell[k] for k in procedure.CELL_KEYS[:4]) != bounds:
            return False
        if not all(_count(cell[k]) for k in ("injected", "recovered", "detection_starts_after_peak")):
            return False
        if cell["recovered"] > cell["injected"]:
            return False
        if not all(_num(cell[k]) for k in ("fraction", "fraction_low", "fraction_high", "ed_inj_median_s")):
            return False
    return True


def _valid_provenance(prov: object, crid: str, cadence: int, counts: dict) -> bool:
    failed = prov.get("failed_rounds") if isinstance(prov, dict) else None
    level = prov.get("flux_level") if isinstance(prov, dict) else None
    return (
        isinstance(prov, dict)
        and prov.get("run_id") == crid
        and type(prov.get("detection_run_id")) is str
        and type(prov.get("rounds")) is int
        and prov["rounds"] >= 1
        and _text(prov.get("data_file"), 200)
        and _CHECKSUM_RE.fullmatch(prov.get("data_checksum", "")) is not None
        and isinstance(prov.get("steps"), list)
        and isinstance(prov.get("libraries"), dict)
        and isinstance(prov.get("pass_thread_pools"), list)
        and isinstance(failed, dict)
        and set(failed) == {"count", "listed"}
        and failed["count"] == counts["failed_rounds"]
        and isinstance(failed["listed"], list)
        and len(failed["listed"]) == min(failed["count"], FAILED_LISTED)
        and isinstance(level, dict)
        and set(level) == {"value", "unit"}
        and _num(level["value"], False)
        and _text(level["unit"], 100)
        and prov.get("declaration") == procedure.declaration(cadence)
    )


def valid_result(result: object, crid: str) -> bool:
    """True if ``result`` has exactly the shape run() writes, for completeness run ``crid``, and its
    counts agree with each other and with the table."""
    try:
        validate_run_id(crid)
        if not isinstance(result, dict) or set(result) != RESULT_KEYS:
            return False
        prov, counts, table = result["provenance"], result["counts"], result["table"]
        cadence = prov["cadence_s"]
        if cadence not in procedure.FWHM_MIN or type(cadence) is not int:
            return False
        if not (isinstance(counts, dict) and list(counts) == list(COUNT_KEYS) and all(map(_count, counts.values()))):
            return False
        cells_ok = _valid_table(table, cadence)
        ok = (
            _text(result["summary"])
            and counts["requested"] == procedure.FLARES_PER_ROUND * prov["rounds"]
            and counts["requested"] == counts["placed"] + counts["unplaced"]
            and counts["recovered"] <= counts["scored"] <= counts["placed"]
            and cells_ok
            and sum(c["injected"] for c in table) == counts["scored"]
            and sum(c["recovered"] for c in table) == counts["recovered"]
            and _num(result["scatter"], False)
            and result["scatter"] > 0
            and _num(result["flux_level"], False)
            and result["flux_level"] > 0
            and _num(result["excluded_cadence_share"], False)
            and 0 <= result["excluded_cadence_share"] <= 1
            and result["declaration"] == procedure.declaration(cadence)
            and result["caveat"] == procedure.CAVEAT
            and isinstance(result["warnings"], list)
            and all(_text(w) for w in result["warnings"])
            and isinstance(result["files"], list)
            and all(isinstance(f, str) and (m := _FILE_RE.fullmatch(f)) and m.group(1) == crid for f in result["files"])
            and _valid_provenance(prov, crid, cadence, counts)
        )
        return bool(ok) and bool(json.dumps(result, allow_nan=False, ensure_ascii=False).encode("utf-8"))
    except (ValueError, TypeError, RecursionError, KeyError, AttributeError):
        return False


# ---- the passes ----

# The prepared light curve and what every pass needs, in this process: set by _load in a pool
# process, and by _run_passes in the worker for the rounds that run there.
_LOADED: dict | None = None


def _load(path: str, parameters: dict, level: float, periods: list, cadence: int) -> None:
    """Initializer of every pool process: read and clean the snapshot once, as the worker did.
    Everything comes through the arguments; a pool process never reads the configuration."""
    global _LOADED
    flc, _ = altaipony.prepare(Path(path), parameters)
    _LOADED = {"flc": flc, "parameters": parameters, "level": level, "periods": periods, "cadence": cadence}


def _limited_search(flc: object, parameters: dict) -> tuple[object, list[dict], list[dict]]:
    """altaipony.search on ``flc`` (which it changes: the caller passes its own copy) with the
    linear-algebra library limited to PASS_THREADS threads, so a pass gives the same numbers on
    any machine and passes can run side by side. Returns the light curve after find_flares, the
    record of the calls and the thread pools as threadpoolctl reports them inside the limit. The
    limit is here and not in search(), so detect_flares keeps its own thread setting."""
    from threadpoolctl import threadpool_limits

    from flare_mcp.detectors.afino import thread_pools

    with threadpool_limits(limits=procedure.PASS_THREADS):
        found, steps = altaipony.search(flc, parameters)
        pools = thread_pools()
    return found, steps, pools


def _pass(task: tuple) -> dict:
    """One round: its placed flares added to a copy of the light curve, detrending and search on
    that copy, and the matching, all in this process. Returns {round, rows, thread_pools, calls,
    error}: per placed flare its slot, ed_inj_s, max_sampled, and once scored whether it was
    recovered, the late-start flag and the matched detection's values.

    A failure of the round's library calls is recorded in ``error`` ({stage, class}) and leaves the
    round's flares unscored. A MemoryError or OSError is the machine's or the data folder's, not
    this round's: it is raised so the job fails. That is decided here, because the cause of a
    TaskError is lost when it is sent back from a pool process."""
    round_, placed = task
    loaded = _LOADED
    calls: list[str] = []
    out = {"round": round_, "rows": [], "thread_pools": [], "calls": calls, "error": None}
    set_stage("injection rounds")
    try:
        injected, made = altaipony.inject(loaded["flc"], placed, loaded["level"], loaded["periods"], calls)
        out["rows"] = [{"slot": flare["slot"], **values} for flare, values in zip(placed, made)]
        calls.append(altaipony.THREAD_LIMIT)
        found, _, pools = _limited_search(injected, loaded["parameters"])
        out["thread_pools"] = pools
        calls.append(altaipony.MATCH_FLARES)
        matched = altaipony.match([flare["peak_time"] for flare in placed], found)
        detections = [(row["tstart"], row["tstop"]) for row in altaipony.flare_table(found)[1]]
        scored = []
        for flare, hit in zip(placed, matched):
            # Only a scored miss can start late; a recovered flare is False by definition.
            late = not hit["recovered"] and procedure.late_start(flare["peak_time"], detections, loaded["cadence"])
            scored.append(
                {
                    "recovered": hit["recovered"],
                    "detection_starts_after_peak": late,
                    "det_tstart": hit["tstart"],
                    "det_tstop": hit["tstop"],
                    "det_ed_rec": hit["ed_rec"],
                    "det_ampl_rec": hit["ampl_rec"],
                }
            )
        for row, extra in zip(out["rows"], scored):
            row.update(extra)
    except TaskError as exc:  # from search(), which wraps every exception with the original as cause
        if isinstance(exc.__cause__, (MemoryError, OSError)):
            raise
        out["error"] = {"stage": exc.stage or "injection rounds", "class": exc.cls or type(exc).__name__}
    except (MemoryError, OSError):
        raise
    except Exception as exc:  # one round's failure is recorded, never hidden; only the class name is kept
        out["error"] = {"stage": "injection rounds", "class": type(exc).__name__}
    if out["error"] is not None:
        for row in out["rows"]:  # nothing of a failed round is scored, whatever it got to
            for key in ("recovered", "detection_starts_after_peak", "det_tstart", "det_tstop", "det_ed_rec",
                        "det_ampl_rec"):
                row.pop(key, None)
    return out


# Imported once by the fork server, so each pool process starts with these loaded. The fork server
# keeps the list of whoever started it first in this process, so nothing relies on it.
_PRELOAD = [
    "flare_mcp.tasks.completeness", "flare_mcp.detectors.altaipony", "altaipony.flarelc", "altaipony.detrending",
    "altaipony.fakeflares", "lightkurve", "threadpoolctl",
]


def _run_passes(tasks: list[tuple], workers: int, path: Path, flc: object, parameters: dict, level: float,
                periods: list, cadence: int) -> list[dict]:
    """Every pass, in the order of ``tasks``, in pool processes from pool.run_in_processes, which
    read the snapshot at ``path`` themselves (it must stay on disk until they are done). With one
    worker or one task the passes run here, on the light curve already read."""
    global _LOADED
    _LOADED = {"flc": flc, "parameters": parameters, "level": level, "periods": periods, "cadence": cadence}
    initargs = (str(path), parameters, level, periods, cadence)
    try:
        return run_in_processes(_pass, tasks, workers, _PRELOAD, initializer=_load, initargs=initargs)
    finally:
        _LOADED = None


# ---- worker side ----


def _check_baseline(home: Path, detection_run_id: str, found: list[tuple]) -> None:
    """The (tstart, tstop) pairs of the detection run again without injections must be the rows of
    the run's flares.csv, in count, order and exact value. Otherwise the counts and the first row
    that differs go to the log and the job fails with baseline_differs."""
    path = store.run_dir(home, detection_run_id) / flares.FILE_NAMES["flares"]
    try:
        with open(path, newline="") as handle:
            rows = list(csv.reader(handle))
        header, body = rows[0], rows[1:]
        start, stop = header.index("tstart"), header.index("tstop")
        stored = [(float(row[start]), float(row[stop])) for row in body]
    except (OSError, ValueError, IndexError, csv.Error, UnicodeDecodeError) as exc:
        print(f"estimate_completeness: flares.csv of detect_flares run {detection_run_id} cannot be read "
              f"({type(exc).__name__}); the detection without injections found {len(found)} flares.", flush=True)
        raise TaskError("baseline_differs", "read run") from exc
    if stored == found:
        return
    first = next(i for i in range(max(len(stored), len(found)))
                 if i >= len(stored) or i >= len(found) or stored[i] != found[i])
    print(
        f"estimate_completeness: the detection without injections found {len(found)} flares and flares.csv of "
        f"detect_flares run {detection_run_id} holds {len(stored)}. First row that differs: row {first + 1}, "
        f"(tstart, tstop) = {found[first] if first < len(found) else None!r} here and "
        f"{stored[first] if first < len(stored) else None!r} in flares.csv.",
        flush=True,
    )
    raise TaskError("baseline_differs", "read run")


def _slot_rows(drawn: list[list[dict]], passes: list[dict]) -> list[dict]:
    """One row per slot, by round and slot, with what its round's pass found."""
    by_round = {p["round"]: p for p in passes}
    rows = []
    for slots in drawn:
        for slot in slots:
            done = by_round.get(slot["round"]) if slot["placed"] else None
            computed = next((r for r in done["rows"] if r["slot"] == slot["slot"]), {}) if done else {}
            error = done["error"] if done else None
            rows.append(
                {
                    "round": slot["round"],
                    "slot": slot["slot"],
                    "seed": slot["seed"],
                    "placed": slot["placed"],
                    "scored": done is not None and error is None,
                    "peak_time_btjd": slot["peak_time"],
                    "ampl": slot["ampl"],
                    "ampl_over_scatter": slot["ampl_over_scatter"],
                    "fwhm_d": slot["fwhm_d"],
                    "fwhm_min": slot["fwhm_min"],
                    "max_sampled": computed.get("max_sampled"),
                    "ed_inj_s": computed.get("ed_inj_s"),
                    "recovered": computed.get("recovered"),
                    "detection_starts_after_peak": computed.get("detection_starts_after_peak"),
                    "det_tstart": computed.get("det_tstart"),
                    "det_tstop": computed.get("det_tstop"),
                    "det_ed_rec": computed.get("det_ed_rec"),
                    "det_ampl_rec": computed.get("det_ampl_rec"),
                    "error": f"{error['stage']}:{error['class']}" if error else None,
                }
            )
    return rows


def _write_csv(path: Path, columns: tuple, rows: list[dict]) -> None:
    """One row per dict, the columns in order; None is an empty cell, booleans True or False, and
    numbers at full precision."""
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for row in rows:
            writer.writerow([row[c] for c in columns])


def _plot(build: Path, crid: str, table: list[dict]) -> tuple[list[Path], list[str]]:
    from flare_mcp import plots

    failed: list[str] = []
    stem = build / FIGURE
    written = plots.attempt(
        failed,
        "the recovery plot",
        stem,
        lambda: plots.recovery(
            stem,
            table=table,
            description=f"flare-mcp completeness run {crid}: fraction of synthetic flares recovered",
            preview=True,
        ),
    )
    warnings = []
    if failed:
        warnings.append(f"These plots could not be drawn, so they are missing from the files: {', '.join(failed)}.")
    return written, warnings


def _thread_pools(baseline: list[dict], passes: list[dict]) -> list[dict]:
    """The linear-algebra thread pools in effect inside the thread limit (library, version and
    thread count), each different one once, from the pass without injections and every round's
    pass, as each recorded them in its own process."""
    seen = {json.dumps(pool, sort_keys=True) for pool in baseline}
    seen |= {json.dumps(pool, sort_keys=True) for p in passes for pool in p["thread_pools"]}
    return [json.loads(pool) for pool in sorted(seen)]


def _named(items: list[str]) -> str:
    """'a', 'a and b' or 'a, b and c', with at most flares.LIST_AT_MOST named and the rest counted."""
    shown = items[: flares.LIST_AT_MOST]
    if len(items) > len(shown):
        return f"{', '.join(shown)} and {len(items) - len(shown)} more"
    return shown[0] if len(shown) == 1 else f"{', '.join(shown[:-1])} and {shown[-1]}"


def _plural(n: int, noun: str) -> str:
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"


def _cell_name(cell: dict) -> str:
    return (f"FWHM {cell['fwhm_lo_min']:.3g}-{cell['fwhm_hi_min']:.3g} min with amplitude/scatter "
            f"{cell['ampl_over_scatter_lo']:g}-{cell['ampl_over_scatter_hi']:g}")


def _warnings(rows: list[dict], passes: list[dict], table: list[dict], counts: dict) -> list[str]:
    warnings = [NEIGHBOR_WARNING]
    if counts["unplaced"]:
        rounds = sorted({r["round"] for r in rows if not r["placed"]})
        warnings.append(
            f"{counts['unplaced']} of the {counts['requested']} synthetic flares could not be placed and are not in "
            f"the table: none of the {procedure.MAX_TRIES} peak times drawn for each passed the placement rules "
            f"({'round' if len(rounds) == 1 else 'rounds'} {_named([str(r) for r in rounds])})."
        )
    failed = [p for p in passes if p["error"] is not None]
    if failed:
        kinds = sorted({f"{p['error']['stage']}: {p['error']['class']}" for p in failed})
        lost = sum(1 for r in rows if r["placed"] and r["error"])
        warnings.append(
            f"{_plural(len(failed), 'round')} failed ({_named(kinds)}), so {_plural(lost, 'placed flare')} in "
            f"{'it is' if len(failed) == 1 else 'them are'} not scored "
            f"({'round' if len(failed) == 1 else 'rounds'} {_named([str(p['round']) for p in failed])})."
        )
    if not counts["scored"]:
        warnings.append("No synthetic flare was scored, so every cell of the table is empty.")
    else:
        thin = [c for c in table if c["injected"] < THIN_CELL]
        if thin:
            warnings.append(
                f"{len(thin)} of the {len(table)} cells of the table hold fewer than {THIN_CELL} scored injections, "
                f"so their fractions are uncertain: {_named([_cell_name(c) for c in thin])}."
            )
    return warnings


def run(params: dict, folder: Path) -> dict:
    """Worker task: estimate the completeness and write runs/<completeness run id>/. Returns the
    result."""
    set_stage("params")
    home = load_config().home
    params = checked_params(params, home)
    crid = params["completeness_run_id"]
    existing = find_run(home, crid)
    if existing is not None:
        return existing
    with store.building_run(home, crid, current=lambda: find_run(home, crid)) as (build, existing):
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
            flc, steps = altaipony.prepare(mine, params["parameters"])
            # The pool processes read the snapshot too, so it is removed only after the build.
            return _build(home, build, params, mine, flc, steps)
        finally:
            mine.unlink(missing_ok=True)  # on every exception, and on success after the build


def _build(home: Path, build: Path, params: dict, path: Path, flc: object, steps: list) -> dict:
    import copy

    import numpy as np

    crid, cadence, parameters = params["completeness_run_id"], params["cadence"], params["parameters"]
    # The detection run again without injections, on its own copy: detrend works in place.
    baseline, search_steps, baseline_pools = _limited_search(copy.deepcopy(flc), parameters)
    made = {altaipony.THREAD_LIMIT}
    set_stage("read run")
    # The continuous periods find_flares used, read after it returned (detrending sets other ones
    # first), as plain (lo, hi) index pairs with hi exclusive; the same in every round.
    periods = [(int(lo), int(hi)) for lo, hi in baseline.cont_windows]
    avoid = [(row["tstart"], row["tstop"]) for row in altaipony.flare_table(baseline)[1]]
    _check_baseline(home, params["detection_run_id"], avoid)
    time = np.asarray(flc.time.value, dtype=float)
    scatter = procedure.scatter(baseline.detrended_flux)
    made.add(altaipony.CLIPPED_STATS)
    level = altaipony.flux_level(flc)
    if not all(math.isfinite(v) and v > 0 for v in (scatter, level)):
        raise TaskError("no_scatter", "injection rounds")

    set_stage("injection rounds")
    # Every round is drawn here, in order, before any pass: each from its own seed, so the draws do
    # not depend on how the passes are shared between processes.
    drawn = [procedure.draw_round(r, cadence, scatter, time, periods, avoid) for r in range(params["rounds"])]
    placed_by_round = [(slots[0]["round"], [s for s in slots if s["placed"]]) for slots in drawn]
    tasks = [(r, placed) for r, placed in placed_by_round if placed]  # a round with nothing placed runs no pass
    passes = _run_passes(tasks, load_config().worker_processes, path, flc, parameters, level, periods, cadence)
    made |= {call for p in passes for call in p["calls"]}

    set_stage("recovery table")
    rows = _slot_rows(drawn, passes)
    table = procedure.tabulate(rows, cadence)
    failed = [p for p in passes if p["error"] is not None]
    placed = sum(1 for r in rows if r["placed"])
    counts = {
        "requested": len(rows),
        "placed": placed,
        "unplaced": len(rows) - placed,
        "scored": sum(1 for r in rows if r["scored"]),
        "recovered": sum(1 for r in rows if r["scored"] and r["recovered"]),
        "failed_rounds": len(failed),
    }
    seeds = {slots[0]["round"]: slots[0]["seed"] for slots in drawn}
    set_stage("write run")
    _write_csv(build / FILE_NAMES["injections"], INJECTION_COLUMNS, rows)
    _write_csv(build / FILE_NAMES["table"], procedure.CELL_KEYS, table)
    set_stage("plots")
    figures, plot_warnings = _plot(build, crid, table)
    set_stage("write run")
    declaration = procedure.declaration(cadence)
    provenance = build_record(
        tic_id=params["tic_id"],
        mission=flares.MISSION,
        sector=params["sector"],
        cadence=cadence,
        parameters={"detection": parameters, "procedure": params["procedure"]},
        seed=None,
    )
    provenance.update(
        {
            "run_id": crid,
            "detection_run_id": params["detection_run_id"],
            "rounds": params["rounds"],
            "data_file": params["data_file"],
            "data_checksum": params["data_checksum"],
            "steps": [*steps, *search_steps, *altaipony.injection_steps(made)],  # only the calls made
            "pass_thread_pools": _thread_pools(baseline_pools, passes),
            "failed_rounds": {
                "count": len(failed),
                "listed": [
                    {"round": p["round"], "seed": seeds[p["round"]], "stage": p["error"]["stage"],
                     "class": p["error"]["class"]}
                    for p in failed[:FAILED_LISTED]
                ],
            },
            "flux_level": {"value": level, "unit": str(flc.flux.unit)},
            "declaration": declaration,
        }
    )
    names = [FILE_NAMES["injections"], FILE_NAMES["table"], *(p.name for p in figures), FILE_NAMES["provenance"],
             FILE_NAMES["result"]]
    result = {
        "summary": (
            f"estimate_completeness on detect_flares run {params['detection_run_id']} (TIC {params['tic_id']}, sector "
            f"{params['sector']}, {cadence} s): {_plural(params['rounds'], 'round')}, {counts['placed']} of "
            f"{counts['requested']} "
            f"synthetic flares placed and {counts['scored']} scored. The table gives the fraction recovered by FWHM "
            f"and amplitude over scatter. Run id {crid}."
        ),
        "counts": counts,
        "scatter": scatter,
        "flux_level": level,
        "excluded_cadence_share": procedure.excluded_share(time, avoid),
        "table": table,
        "declaration": declaration,
        "caveat": procedure.CAVEAT,
        "warnings": _warnings(rows, passes, table, counts) + plot_warnings,
        "files": [f"runs/{crid}/{name}" for name in names],
        "provenance": provenance,
    }
    if not valid_result(result, crid):
        raise RuntimeError("the result does not have the shape valid_result expects")
    store.write_atomic(build / FILE_NAMES["provenance"], provenance)
    store.write_atomic(build / FILE_NAMES["result"], result)
    return result
