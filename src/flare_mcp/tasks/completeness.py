"""estimate_completeness: how many synthetic flares the detection of a finished detect_flares run
finds again, against flare amplitude and duration.

Server side: ``prepare`` checks the request against the detection run (it must be current) and
computes the completeness run id and the job id; ``find_run`` returns a finished result that is
still valid; ``submit`` starts the job; ``job_outcome`` reports a job with its result. Worker side:
``run`` reads the detection run's data file again and runs the detection on it without injections
(it must give the flare start and stop times of the run's own flare table); then it draws every
round (completeness_procedure.py), and in each round adds the round's synthetic flares to a copy
of the light curve and runs the run's detection on that copy (detectors/altaipony.py), several
rounds side by side in pool processes; it tabulates what came back and writes the result folder.

A result is reused like a detection run: while every file it lists is there and the data file has
the checksum it recorded. One in which some rounds failed is a finished result too: it says so in
a warning and is reused like any other.
"""

import csv
import itertools
import json
import math
import re
from collections.abc import Iterator
from pathlib import Path

from flare_mcp import completeness_procedure as procedure
from flare_mcp import store
from flare_mcp.config import Config, allowed_range, load_config
from flare_mcp.detectors import altaipony
from flare_mcp.executor import _CLASS_RE, Executor, JobView, TaskError, read_job, set_stage
from flare_mcp.executor import submit as submit_job
from flare_mcp.pool import run_in_processes
from flare_mcp.provenance import build_record, completeness_run_id, job_id, library_versions
from flare_mcp.tasks import flares
from flare_mcp.validation import MAX_SECTOR, MAX_TIC_DIGITS, InvalidInput, validate_rounds, validate_run_id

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
# Kinds of failure (stage and class) named in the failed-rounds warning; the rest are counted. Three,
# not flares.LIST_AT_MOST: with class names of up to 80 characters, ten kinds would take the reply
# past 6000 characters. provenance.json lists the failed rounds with their stage and class.
KINDS_NAMED = 3
# Bounds on the text of a stored result, so that its reply stays under 6000 characters. At most,
# run() writes a summary of 271 characters (an 11-digit TIC id, sector 999, 10000 rounds) and five
# warnings (the neighbor one, unplaced flares, failed rounds, thin cells or an empty table, the plot)
# of about 1330 characters together, the longest about 500: failed rounds with three 80-character
# class names and four-digit round numbers. The rest of the largest reply takes about 4230
# characters of structured data (test_completeness_protocol builds it).
SUMMARY_MAX = 320
WARNINGS_MAX = 5
WARNING_MAX = 600
WARNINGS_TOTAL_MAX = 1400
# Bounds on what the reply shows from provenance.json, for the same reason. The library versions and
# flare-mcp's own are checked as for a detection run, not here: a local build's version can be long,
# and the reply cuts each one it prints (server._completeness_compact). The arguments of a step:
# run() records at most 5 (find_flares), each a number, None or a short word, and 8 steps with
# arguments.
ARGUMENTS_MAX = 6
ARGUMENT_TEXT_MAX = 40
STEPS_WITH_ARGUMENTS_MAX = 10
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
FIGURE_FILES = ("recovery.pdf", "recovery.png", "recovery_preview.png")  # what plots.recovery writes
_PARAM_KEYS = {
    "detection_run_id", "tic_id", "sector", "cadence", "parameters", "data_file", "data_checksum", "rounds",
    "procedure", "completeness_run_id",
}
# The keys of provenance.json: build_record's, then the ones _build adds.
_PROV_KEYS = {
    "tic_id", "mission", "sector", "cadence_s", "parameters", "seed", "libraries", "flare_mcp_version", "data_file",
    "data_checksum", "run_id", "detection_run_id", "rounds", "steps", "pass_thread_pools", "failed_rounds",
    "flux_level", "declaration",
}
# The record of an injection step (altaipony.injection_steps); a detection step has flares' 7 keys.
_INJECTION_STEP_KEYS = {"step", "library", "call", "arguments", "defaults_in_effect"}
_FAILED_KEYS = {"round", "seed", "stage", "class"}
# The stages a failed round can record (_pass): the two of altaipony.search, and "injection rounds"
# for everything else in a pass.
PASS_STAGES = ("injection rounds", "FlareLightCurve.detrend", "FlareLightCurve.find_flares")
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


def build_params(home: Path, detection_run_id: str, rounds: int) -> dict:
    """The params of a request for the detection run ``detection_run_id``, which must be current
    (else RunGone or DataChanged), with ``rounds`` already checked. rank_flare_rates uses it too."""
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
    params = build_params(config.home, rid, count)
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
        canonical = build_params(home, rid, rounds)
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


_FRACTIONS = ("fraction", "fraction_low", "fraction_high")
# astropy computes the interval apart from the fraction, so at 0 or 1 recovered an end can lie past
# the fraction by a rounding error (1.4e-17 and 2.2e-16 seen); the plot clamps those error bars at
# zero, and the check allows them.
_ROUNDOFF = 1e-12


def _valid_cell(cell: dict) -> bool:
    """A cell as tabulate() writes it: an empty one with no fraction, interval or median, a filled
    one with fraction = recovered / injected inside its interval, inside [0, 1]."""
    injected, recovered, late = cell["injected"], cell["recovered"], cell["detection_starts_after_peak"]
    if not all(map(_count, (injected, recovered, late))) or recovered > injected:
        return False
    if not injected:
        return recovered == 0 and late == 0 and all(cell[k] is None for k in (*_FRACTIONS, "ed_inj_median_s"))
    if not (all(_num(cell[k], False) for k in _FRACTIONS) and _num(cell["ed_inj_median_s"])):
        return False
    fraction, low, high = cell["fraction"], cell["fraction_low"], cell["fraction_high"]
    return (
        fraction == recovered / injected
        and -_ROUNDOFF <= low <= fraction + _ROUNDOFF
        and fraction - _ROUNDOFF <= high <= 1 + _ROUNDOFF
        and late <= injected - recovered
    )


def _valid_table(table: object, cadence: int) -> bool:
    """Every (FWHM bin, amplitude bin) pair once, in the order tabulate() writes them, each cell
    with the keys, types and values it writes."""
    w_edges, a_edges = procedure.FWHM_EDGES_MIN[cadence], procedure.AMPL_EDGES
    expected = [(w_edges[w], w_edges[w + 1], a_edges[a], a_edges[a + 1])
                for w in range(len(w_edges) - 1) for a in range(len(a_edges) - 1)]
    if not isinstance(table, list) or len(table) != len(expected):
        return False
    for cell, bounds in zip(table, expected):
        if not isinstance(cell, dict) or list(cell) != list(procedure.CELL_KEYS):
            return False
        if tuple(cell[k] for k in procedure.CELL_KEYS[:4]) != bounds or not _valid_cell(cell):
            return False
    return True


def _short_arguments(arguments: dict) -> bool:
    """At most ARGUMENTS_MAX arguments, each named in at most ARGUMENT_TEXT_MAX characters and with a
    value whose text is short: None, a bool, an integer below 2**53, a finite float, or a string of
    at most ARGUMENT_TEXT_MAX characters. The reply shows them."""
    return len(arguments) <= ARGUMENTS_MAX and all(
        _text(key, ARGUMENT_TEXT_MAX)
        and (
            value is None
            or type(value) is bool
            or (type(value) is int and abs(value) < 2**53)
            or (type(value) is float and math.isfinite(value))
            or _text(value, ARGUMENT_TEXT_MAX)
        )
        for key, value in arguments.items()
    )


def _valid_step(step: object) -> bool:
    """A detection step as flares checks it (7 keys), or an injection step (5 keys) with the same
    checks on the keys it has; the text of an injection step is longer. Either has short arguments."""
    if not (isinstance(step, dict) and set(step) == _INJECTION_STEP_KEYS):
        return flares._valid_step(step) and _short_arguments(step["arguments"])
    return (
        _text(step["step"], 400)
        and all(_text(step[key], 200) for key in ("library", "call"))
        and isinstance(step["arguments"], dict)
        and _short_arguments(step["arguments"])
        and isinstance(step["defaults_in_effect"], dict)
        and all(_text(k, 200) and isinstance(v, dict) for k, v in step["defaults_in_effect"].items())
    )


def _valid_failed(entry: object, rounds: int) -> bool:
    return (
        isinstance(entry, dict)
        and set(entry) == _FAILED_KEYS
        and _count(entry["round"])
        and entry["round"] < rounds
        and type(entry["seed"]) is int
        and entry["seed"] == procedure.BASE_SEED + entry["round"]
        and entry["stage"] in PASS_STAGES
        and isinstance(entry["class"], str)
        and _CLASS_RE.fullmatch(entry["class"]) is not None
    )


def _valid_provenance(prov: object, crid: str, cadence: int, counts: dict, level: float) -> bool:
    if not (isinstance(prov, dict) and set(prov) == _PROV_KEYS):
        return False
    failed, flux, steps, parameters = prov["failed_rounds"], prov["flux_level"], prov["steps"], prov["parameters"]
    rounds = prov["rounds"]
    validate_run_id(prov["detection_run_id"])  # InvalidInput, a ValueError, when it is not a run id
    return (
        prov["run_id"] == crid
        and prov["mission"] == flares.MISSION
        and flares._int(prov["tic_id"], 1)
        and len(str(prov["tic_id"])) <= MAX_TIC_DIGITS
        and flares._int(prov["sector"], 1)
        and prov["sector"] <= MAX_SECTOR
        and prov["seed"] is None
        and isinstance(parameters, dict)
        and set(parameters) == {"detection", "procedure"}
        and isinstance(parameters["detection"], dict)
        and parameters["procedure"] == procedure.procedure(cadence)
        and type(rounds) is int
        and 1 <= rounds <= int(allowed_range("injection_rounds_max")[1])
        and isinstance(prov["libraries"], dict)
        and all(flares._valid_library(name, entry) for name, entry in prov["libraries"].items())
        and _text(prov["flare_mcp_version"], 100)
        and _text(prov["data_file"], 200)
        and _CHECKSUM_RE.fullmatch(prov["data_checksum"]) is not None
        and isinstance(steps, list)
        and 0 < len(steps) <= 20
        and all(_valid_step(step) for step in steps)
        and sum(1 for step in steps if step["arguments"]) <= STEPS_WITH_ARGUMENTS_MAX
        and isinstance(prov["pass_thread_pools"], list)
        and all(isinstance(pool, dict) for pool in prov["pass_thread_pools"])
        and isinstance(failed, dict)
        and set(failed) == {"count", "listed"}
        and failed["count"] == counts["failed_rounds"]
        and isinstance(failed["listed"], list)
        and len(failed["listed"]) == min(failed["count"], FAILED_LISTED)
        and all(_valid_failed(entry, rounds) for entry in failed["listed"])
        and len({entry["round"] for entry in failed["listed"]}) == len(failed["listed"])
        and isinstance(flux, dict)
        and set(flux) == {"value", "unit"}
        and flux["value"] == level
        and _text(flux["unit"], 100)
        and prov["declaration"] == procedure.declaration(cadence)
    )


def _valid_files(files: object, crid: str) -> bool:
    """The two CSV files, provenance.json and result.json once each, and either all three figure
    files or none (the plot failed), and nothing else."""
    if not isinstance(files, list):
        return False
    names = []
    for name in files:
        match = _FILE_RE.fullmatch(name) if isinstance(name, str) else None
        if match is None or match.group(1) != crid:
            return False
        names.append(match.group(2))
    always = sorted(FILE_NAMES.values())
    return sorted(names) in (always, sorted([*always, *FIGURE_FILES]))


def valid_result(result: object, crid: str) -> bool:
    """True if ``result`` has exactly the shape run() writes, for completeness run ``crid``, and its
    counts agree with each other and with the table. What it accepts, the reply can show."""
    try:
        validate_run_id(crid)
        if not isinstance(result, dict) or set(result) != RESULT_KEYS:
            return False
        prov, counts, table, warnings = result["provenance"], result["counts"], result["table"], result["warnings"]
        cadence = prov["cadence_s"]
        if cadence not in procedure.FWHM_MIN or type(cadence) is not int:
            return False
        if not (isinstance(counts, dict) and list(counts) == list(COUNT_KEYS) and all(map(_count, counts.values()))):
            return False
        cells_ok = _valid_table(table, cadence)
        ok = (
            _text(result["summary"], SUMMARY_MAX)
            and counts["requested"] == procedure.FLARES_PER_ROUND * prov["rounds"]
            and counts["requested"] == counts["placed"] + counts["unplaced"]
            and counts["recovered"] <= counts["scored"] <= counts["placed"]
            # A failed round is one with a pass, so it had at least one placed flare, and none of its
            # flares is scored; every other placed flare is.
            and counts["failed_rounds"] <= prov["rounds"]
            and counts["placed"] - counts["scored"] >= counts["failed_rounds"]
            and (counts["failed_rounds"] > 0 or counts["scored"] == counts["placed"])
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
            and isinstance(warnings, list)
            and len(warnings) <= WARNINGS_MAX
            and all(_text(w, WARNING_MAX) for w in warnings)
            and sum(map(len, warnings)) <= WARNINGS_TOTAL_MAX
            and _valid_files(result["files"], crid)
            and _valid_provenance(prov, crid, cadence, counts, result["flux_level"])
        )
        return bool(ok) and bool(json.dumps(result, allow_nan=False, ensure_ascii=False).encode("utf-8"))
    # OverflowError: math.isfinite of an integer too large for a float, which JSON can hold.
    except (ValueError, TypeError, RecursionError, KeyError, AttributeError, OverflowError):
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


# Exceptions machine_failure looks at before it gives up and answers yes, the cautious answer. A
# real chain has a handful; the bound keeps the walk short and small even if the check against
# looking at one exception twice were lost, so a chain that loops back or a group with very many
# members can never hold the worker.
CHAIN_LINKS_MAX = 1000
_DONE = object()


def machine_failure(exc: BaseException) -> list[str]:
    """The class names on the way from ``exc`` to a MemoryError or OSError anywhere in its chain, or
    an empty list (a no) when there is none. The chain is the causes, the contexts (also those that
    ``raise ... from None`` hides) and the members of an exception group, each exception followed
    once, so a chain that loops back ends. Every exception looked at counts, also one seen before,
    and past CHAIN_LINKS_MAX the answer is yes.

    An ordinary library error raised while a library was handling an OSError (for example a missing
    optional cache file) also fails the job. That is accepted because a failed job can be run again
    while a stored result is reused, and nothing in the installed libraries' detrend and search path
    does this. rank_flare_rates uses it too, to tell a failed detection from a failed machine."""
    return machine_cause(exc)[0]


def machine_cause(exc: BaseException) -> tuple[list[str], BaseException | None]:
    """machine_failure's class names, with the MemoryError or OSError they end at; None in its place
    when there is none, and when the walk gave up past CHAIN_LINKS_MAX."""
    seen: set[int] = set()
    # The exceptions still to look at, as iterators, each with the way to their parent as (class
    # name, way to its parent) pairs. An iterator takes a group's members one at a time, so a group
    # with very many of them is never copied, and the walk stops after CHAIN_LINKS_MAX of them.
    pending: list[tuple[Iterator, tuple | None]] = [(iter((exc,)), None)]
    looked = 0
    while pending:
        links, way = pending[-1]
        link = next(links, _DONE)
        if link is _DONE:
            pending.pop()
            continue
        if link is None:  # no cause or no context
            continue
        looked += 1
        if looked > CHAIN_LINKS_MAX:
            return [_class_name(type(exc).__name__), f"more than {CHAIN_LINKS_MAX} exceptions"], None
        if id(link) in seen:
            continue
        seen.add(id(link))
        way = (_class_name(type(link).__name__), way)
        if isinstance(link, (MemoryError, OSError)):
            names = []
            while way is not None:
                name, way = way
                names.append(name)
            return names[::-1], link
        members = link.exceptions if isinstance(link, BaseExceptionGroup) else ()
        # The cause is looked at first, then the context, then the members in order.
        pending.append((itertools.chain((link.__cause__, link.__context__), members), way))
    return [], None


def _class_name(name: str) -> str:
    """The class name recorded for a failed round, in the form a job's error record allows
    (executor._CLASS_RE: a letter or underscore, then letters, digits or underscores, at most 80
    characters): cut to 80 characters, and "Exception" for a name that does not fit even then."""
    cut = name[:80]
    return cut if _CLASS_RE.fullmatch(cut) else "Exception"


def _pass(task: tuple) -> dict:
    """One round: its placed flares added to a copy of the light curve, detrending and search on
    that copy, and the matching, all in this process. Returns {round, rows, thread_pools, calls,
    error}: per placed flare its slot, ed_inj_s, max_sampled, and once scored whether it was
    recovered, the late-start flag and the matched detection's values.

    A failure of the round's library calls is recorded in ``error`` ({stage, class}) and leaves the
    round's flares unscored. A MemoryError or OSError anywhere in the chain of what was raised
    (machine_failure) is the machine's or the data folder's, not this round's: the class names of
    the chain go to the job's log, and the exception is raised so the job fails. That is decided
    here, because the cause of an exception is lost when it is sent back from a pool process.
    Raised outside search(), it fails the job at the stage "injection rounds", as it does when it
    comes back from a pool process."""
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
    except Exception as exc:  # one round's failure is recorded, never hidden; only the class name is kept
        chain = machine_failure(exc)
        if chain:
            # Class names only: the text of an exception can carry local paths.
            print(f"estimate_completeness: round {round_} stopped the job: {' <- '.join(chain)}", flush=True)
            if not isinstance(exc, TaskError):  # a TaskError from search() names its own stage
                set_stage("injection rounds")
            raise
        if isinstance(exc, TaskError):  # from search(), which wraps every exception with the original as cause
            stage, cls = exc.stage, exc.cls or type(exc).__name__
        else:
            stage, cls = "injection rounds", type(exc).__name__
        out["error"] = {"stage": stage if stage in PASS_STAGES else "injection rounds", "class": _class_name(cls)}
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
    that differs go to the log and the job fails with baseline_differs; a flares.csv that is gone
    fails it with run_gone."""
    path = store.run_dir(home, detection_run_id) / flares.FILE_NAMES["flares"]
    try:
        with open(path, newline="") as handle:
            rows = list(csv.reader(handle))
        header, body = rows[0], rows[1:]
        start, stop = header.index("tstart"), header.index("tstop")
        stored = [(float(row[start]), float(row[stop])) for row in body]
    except FileNotFoundError as exc:  # checked_params found it, so the run was removed during the job
        print(f"estimate_completeness: flares.csv of detect_flares run {detection_run_id} is gone.", flush=True)
        raise TaskError("run_gone", "read run") from exc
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
    labels = [procedure.fwhm_label(lo, hi) for lo, hi in dict.fromkeys((c["fwhm_lo_min"], c["fwhm_hi_min"])
                                                                         for c in table)]
    written = plots.attempt(
        failed,
        "the recovery plot",
        stem,
        lambda: plots.recovery(
            stem,
            table=table,
            fwhm_labels=labels,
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


def _named(items: list[str], at_most: int = flares.LIST_AT_MOST) -> str:
    """'a', 'a and b' or 'a, b and c', with at most ``at_most`` named and the rest counted."""
    shown = items[:at_most]
    if len(items) > len(shown):
        return f"{', '.join(shown)} and {len(items) - len(shown)} more"
    return shown[0] if len(shown) == 1 else f"{', '.join(shown[:-1])} and {shown[-1]}"


def _plural(n: int, noun: str) -> str:
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"


def _cell_names(cells: list[dict]) -> str:
    """The cells named by FWHM bin, each bin once with its amplitude bins: 'FWHM 2-7 min with
    amplitude/scatter 1-2.3 and 2.3-5; FWHM 7-20 min with amplitude/scatter 1-2.3'."""
    groups: dict[str, list[str]] = {}
    for cell in cells:
        label = procedure.fwhm_label(cell["fwhm_lo_min"], cell["fwhm_hi_min"])
        groups.setdefault(label, []).append(f"{cell['ampl_over_scatter_lo']:g}-{cell['ampl_over_scatter_hi']:g}")
    return "; ".join(f"{label} with amplitude/scatter {_named(ranges)}" for label, ranges in groups.items())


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
            f"{_plural(len(failed), 'round')} failed ({_named(kinds, KINDS_NAMED)}), so "
            f"{'its' if len(failed) == 1 else 'their'} {_plural(lost, 'placed flare')} "
            f"{'is' if lost == 1 else 'are'} not scored "
            f"({'round' if len(failed) == 1 else 'rounds'} {_named([str(p['round']) for p in failed])})."
        )
    if not counts["scored"]:
        warnings.append("No synthetic flare was scored, so every cell of the table is empty.")
    else:
        thin = [c for c in table if c["injected"] < THIN_CELL]
        if thin:
            warnings.append(
                f"{len(thin)} of the {len(table)} cells of the table hold fewer than {THIN_CELL} scored injections, "
                f"so their fractions are uncertain: {_cell_names(thin)}."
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
    if any(cell["injected"] for cell in table):  # tabulate called astropy's interval for these cells
        made.add(altaipony.CONF_INTERVAL)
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
