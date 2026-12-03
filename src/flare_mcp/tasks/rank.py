"""rank_flare_rates: the rate of flares above an equivalent-duration floor, star by star, from a
detect_flares run and an estimate_completeness run of every star and sector.

Server side: ``prepare`` checks the request (it reads no archive) and computes the ranking id and
the job id; ``find_run`` returns a finished ranking that is still valid; ``submit`` starts the job;
``job_outcome`` reports a job with its ranking. Worker side: ``run`` finds the sectors of every
star (the roster), then runs the detection and the injection test of every star-sector pair with
the tasks of detect_flares and estimate_completeness, reads their tables, and writes the ranking
with the numbers of rank_procedure.py.

The pair runs are ordinary runs of those two tasks, with the run ids a direct request gives, so
they are shared with direct requests and between rankings. What a ranking request has done so far
(its roster and the pairs that cannot be measured) is kept in a checkpoint, rank/<ranking id>.json,
so that calling again with the same arguments goes on with what is left and asks the archive
nothing twice while its answers are younger than the search cache. The ranking itself belongs to
its request, like every other result.
"""

import builtins
import csv
import hashlib
import io
import json
import math
import re
import threading
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path

from flare_mcp import __version__, store
from flare_mcp import completeness_procedure as injection_procedure
from flare_mcp import rank_procedure as procedure
from flare_mcp.config import Config, allowed_range, load_config
from flare_mcp.detectors import altaipony
from flare_mcp.executor import Executor, JobView, TaskError, current_stage, read_job, set_stage
from flare_mcp.executor import submit as submit_job
from flare_mcp.provenance import job_id, library_versions, rank_run_id
from flare_mcp.tasks import completeness, flares, observations
from flare_mcp.validation import (
    MAX_SECTOR,
    MAX_TIC_DIGITS,
    InvalidInput,
    validate_cadence,
    validate_min_ed,
    validate_rounds,
    validate_run_id,
    validate_sectors,
    validate_target,
    validate_targets,
)

TASK = "rank_flare_rates"
# Wall time of one detect_flares run (search, download, detection, plots) on top of the injection
# test of the same star-sector, a rough figure for the estimate below.
DETECTION_S = 25
FILE_NAMES = {
    "ranking": "ranking.csv",
    "sectors": "ranking_sectors.csv",
    "provenance": "provenance.json",
    "result": "result.json",
}
FIGURE = "ranking"
FIGURE_FILES = ("ranking.pdf", "ranking.png", "ranking_preview.png")  # what plots.ranking writes
RESULT_KEYS = {
    "summary", "min_ed_s", "cadence_s", "rounds", "ranked", "not_comparable", "pairs", "pair_runs",
    "searched_at_oldest", "archive_dependent", "declaration", "caveat", "warnings", "files", "provenance",
}
RANKING_COLUMNS = (
    "rank", "target", "tic_id", "comparable", "sectors_used", "sectors_total", "flares_above", "observing_days",
    "rate_per_day", "rate_low", "rate_high", "overlaps_next", "band_injected", "band_matched", "ed_ratio_median",
    "reason",
)
SECTOR_COLUMNS = (
    "tic_id", "sector", "status", "detection_run_id", "completeness_run_id", "flares_total", "flares_above",
    "flares_without_ed", "cadences", "observing_days", "band_injected", "band_matched", "floors_tested_lo_s",
    "floors_tested_hi_s", "failed_rounds", "searched_at",
)
PAIRS_KEYS = ("total", "measured", "cannot", "passing")
# What each pair of a stored ranking rests on (is_current checks those runs), and its status.
PAIR_RUN_KEYS = (
    "tic_id", "sector", "status", "detection_run_id", "completeness_run_id", "data_checksum", "flares_sha256",
    "injections_sha256",
)
_PROV_KEYS = {
    "run_id", "targets", "cadence_s", "min_ed_s", "sectors", "rounds", "parameters", "completeness_procedure",
    "procedure", "libraries", "flare_mcp_version", "declaration", "steps",
}
_PARAM_KEYS = {
    "targets", "cadence", "min_ed", "sectors", "parameters", "rounds", "procedure", "completeness_procedure",
    "rank_run_id",
}

# Why a star-sector could not be measured. The first group is kept in the checkpoint, so a
# continued job does not try the pair again: WITH_DETECTION of them keep the finished detection
# (and the star's raw counts include it) while that run is there with its data checksum and the
# flare table it had (_held); the others no longer than their star's archive answer
# (_load_checkpoint).
SEVERAL = "more than one SPOC light curve in this sector"
BAD_NAME = "MAST gave a file name that is not this light curve"
WRONG_STAR = "the downloaded file is not this star and sector"
UNREADABLE = "the light-curve file cannot be read"
DETECTION_FAILED = "the flare search failed on this light curve"
BASELINE = "the detection did not repeat its flare table without injections"
NO_SCATTER = "no usable flux level or scatter for the injection test"
NO_CADENCES = "no cadences left after cleaning"
STORED_REASONS = (SEVERAL, BAD_NAME, WRONG_STAR, UNREADABLE, DETECTION_FAILED, BASELINE, NO_SCATTER, NO_CADENCES)
WITH_DETECTION = (BASELINE, NO_SCATTER, NO_CADENCES)
# For this job only, never in the checkpoint: the next job measures the pair again. A ranking with
# it is archive_dependent, so a stored one is made again once its archive answers expire, and
# sooner when a pair that names its runs no longer reads as a mismatch (_still).
MISMATCH = "the stored run does not match its files"
CANNOT_REASONS = (*STORED_REASONS, MISMATCH, procedure.NO_LIGHT_CURVE)
STAR_REASONS = (procedure.UNDER, procedure.NOT_TESTED, procedure.NOT_RESOLVED, *CANNOT_REASONS)
SECTOR_STATUSES = (*procedure.MEASURED_STATUSES, *CANNOT_REASONS)

# What a failed detection means for the ranking (see run()).
_CANNOT_CODES = {"several_products": SEVERAL, "bad_product_name": BAD_NAME, "wrong_star": WRONG_STAR}
_ARCHIVE_CODES = ("search_failed", "download_failed", "download_incomplete", "no_product")
_CHANGED_CODES = ("run_gone", "data_changed")

# The roster in the checkpoint: one entry per target. A pending name that was resolved keeps its
# TIC id with the time it was resolved in searched_at; a resolved name keeps the older of that
# time and the time of its sector search (_roster).
PENDING, RESOLVED = "pending", "resolved"
_STAR_ENTRY_KEYS = {"target", "tic_id", "status", "sectors", "searched_at", "skipped_rows"}
_CANNOT_ENTRY_KEYS = {"tic_id", "sector", "reason", "detection_run_id", "data_checksum", "flares_sha256"}
_POSITION_KEYS = {"done", "total", "tic_id", "sector"}
_CHECKPOINT_KEYS = {"rank_run_id", "stars", "cannot", "position"}

# Bounds on the text of a stored ranking, so its reply can stay under 6000 characters. run()
# writes a summary of at most about 260 characters (1000 stars, 10000 pairs, a long min_ed) and at
# most six warnings, one of each kind: names matched by position and merged targets are each cut
# to WARNING_MAX, and the other four (flares without ED, archive rows left out, failed injection
# rounds, a plot that failed) are under 160 characters each and under 500 together, so all six stay
# under WARNINGS_TOTAL_MAX.
SUMMARY_MAX = 320
WARNINGS_MAX = 6
WARNING_MAX = 600
WARNINGS_TOTAL_MAX = 1800
NAMES_LISTED = 10  # name -> TIC pairs in one warning, at most
TIME_TEXT_MAX = 40
# The largest rate or interval end (per day) and ed_ratio_median a stored ranking may hold. They
# only keep the reply's four significant digits finite (1.7977e308 would round to inf). The rates
# of run() stay far under: at most 2**53 - 1 flares (the largest count valid_result takes) in one
# cadence of 20 s is 3.9e19 a day, and the interval end about the same. So does the ratio of a
# measured ED to an injected one from the tables of its own tasks, though it can be large (1001 s
# measured for 0.001 s injected is 1.0e6).
RATE_MAX = 1e300
ED_RATIO_MAX = 1e300
_FILE_RE = re.compile(r"runs/([0-9a-f]{16})/([a-z0-9_]+\.(?:csv|json|pdf|png))")
_CHECKSUM_RE = re.compile(r"sha256:[0-9a-f]{64}")
_SHA_RE = re.compile(r"[0-9a-f]{64}")
_STEP_KEYS = {"step", "library", "call", "arguments", "defaults_in_effect"}
_CLASS_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,79}")  # a class name a job's error record takes


def expected_run_time_s(pairs: int, workers: int, cadence: int, rounds: int) -> float:
    """A rough upper estimate of a ranking with ``pairs`` star-sectors still to run: each one's
    detection (DETECTION_S) and injection test (completeness.expected_run_time_s). Pairs whose
    runs are stored take a few seconds."""
    return pairs * (DETECTION_S + completeness.expected_run_time_s(rounds, workers, cadence))


# ---- the request ----


def build_params(targets: list[str], cadence: int, min_ed: float, sectors: list[int] | None, rounds: int) -> dict:
    """The params of a request whose values are already checked."""
    params = {
        "targets": targets,
        "cadence": cadence,
        "min_ed": min_ed,
        "sectors": sectors,
        "parameters": altaipony.effective_parameters(cadence, None, None, None),
        "rounds": rounds,
        "procedure": procedure.procedure(),
        "completeness_procedure": injection_procedure.procedure(cadence),
    }
    params["rank_run_id"] = rank_run_id(**params)
    return params


def _pairs_limit(stars: int, sectors: list[int] | None, maximum: int) -> None:
    if sectors is not None and stars * len(sectors) > maximum:
        raise InvalidInput(
            f"{stars} stars times {len(sectors)} sectors are {stars * len(sectors)} star-sectors, more than the "
            f"{maximum} one ranking may run (FLARE_MCP_MAX_RANK_PAIRS). Pass fewer stars or sectors."
        )


def prepare(targets: object, cadence: object, min_ed: object, sectors: object) -> dict:
    """Check the request and compute its ids. Reads no archive and no file."""
    config = load_config()
    stored = validate_targets(targets, config.max_rank_stars)
    cadence = validate_cadence(cadence)
    floor = validate_min_ed(min_ed)
    wanted = validate_sectors(sectors, config.max_rank_pairs)
    _pairs_limit(len(stored), wanted, config.max_rank_pairs)
    params = build_params(stored, cadence, floor, wanted, config.injection_rounds_default)
    return {"params": params, "job_id": job_id(TASK, params, libraries=library_versions())}


def checked_params(params: object) -> dict:
    """The job's parameters, accepted only if they are exactly what prepare() builds, checked
    against the hard ranges of the settings and not the configured limits: those limit new
    requests, and a job made under higher ones stays readable."""
    try:
        if not isinstance(params, dict) or set(params) != _PARAM_KEYS:
            raise ValueError
        targets = validate_targets(params["targets"], int(allowed_range("max_rank_stars")[1]))
        cadence = validate_cadence(params["cadence"])
        if type(params["min_ed"]) is not float:
            raise ValueError
        floor = validate_min_ed(params["min_ed"])
        pairs_max = int(allowed_range("max_rank_pairs")[1])
        sectors = validate_sectors(params["sectors"], pairs_max)
        _pairs_limit(len(targets), sectors, pairs_max)
        rounds = validate_rounds(params["rounds"], int(allowed_range("injection_rounds_max")[1]))
        if rounds is None:
            raise ValueError
        canonical = build_params(targets, cadence, floor, sectors, rounds)
        if json.dumps(params, sort_keys=True) != json.dumps(canonical, sort_keys=True):
            raise ValueError
    except (KeyError, TypeError, ValueError) as exc:  # InvalidInput is a ValueError
        raise TaskError("params_invalid", "params") from exc
    return params


# ---- server side ----


def submit(executor: Executor, config: Config, prepared: dict) -> JobView:
    rid = prepared["params"]["rank_run_id"]
    return submit_job(
        executor,
        config,
        TASK,
        prepared["job_id"],
        prepared["params"],
        done_is_stale=lambda: find_run(config.home, rid) is None,
    )


def _job_params(home: Path, job: str) -> tuple[dict | None, str | None]:
    payload = store.read_json(store.job_dir(home, job) / "params.json")
    if not isinstance(payload, dict) or payload.get("task") != TASK:
        return None, "params_invalid"
    try:
        return checked_params(payload.get("params")), None
    except TaskError as exc:
        return None, exc.code


def job_params(home: Path, job: str) -> dict | None:
    """The checked parameters of a rank_flare_rates job, or None."""
    return _job_params(home, job)[0]


def params_problem(home: Path, job: str) -> str | None:
    """As qpp.params_problem. Always None for parameters that can be used: a ranking needs no run
    made before it, so there is nothing to call before calling rank_flare_rates again."""
    return None


def job_outcome(home: Path, job: str) -> tuple[JobView | None, dict | None, dict | None]:
    """(state, parameters, result) of a rank_flare_rates job, as flares.job_outcome: a job whose
    ranking is there and current counts as done, whatever its own status says. A job that is done
    itself gets its ranking also when its archive answers are older than the search cache by now
    (with FLARE_MCP_SEARCH_CACHE_DAYS 0 they are at once), so the job that made a ranking can
    always deliver it; a new rank_flare_rates call still judges their age and starts the job again."""
    view = read_job(home, job)
    if view is None:
        return None, None, None
    params = job_params(home, job)
    result = find_run(home, params["rank_run_id"]) if params else None
    if result is None and params and view.state == "done":
        result = find_run(home, params["rank_run_id"], check_age=False)
    if result is not None:
        view = JobView("done", started_mono=view.started_mono)
    return view, params, result


def request_warnings(params: dict | None) -> list[str]:
    """None: a ranking's warnings (names matched by position among them) are in its result."""
    return []


def checkpoint_position(home: Path, params: dict) -> dict | None:
    """Where the request's jobs got to, from its checkpoint: {done, total, tic_id, sector}. total
    is None until the pairs are known; tic_id and sector name the star (and pair) the last job
    worked on or stopped at, or are None. None when there is no checkpoint that is valid for this
    request."""
    saved = store.read_json(store.rank_checkpoint(home, params["rank_run_id"]))
    return dict(saved["position"]) if _valid_checkpoint(saved, params) else None


# ---- small checks ----


def _text(value: object, limit: int) -> bool:
    if not isinstance(value, str) or len(value) > limit:
        return False
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _count(value: object) -> bool:
    return type(value) is int and 0 <= value < 2**53


def _tic(value: object) -> bool:
    return type(value) is int and value >= 1 and len(str(value)) <= MAX_TIC_DIGITS


def _sector(value: object) -> bool:
    return type(value) is int and 1 <= value <= MAX_SECTOR


def _positive(value: object) -> bool:
    return type(value) is float and math.isfinite(value) and value > 0


def _run_id(value: object) -> bool:
    try:
        validate_run_id(value)
    except InvalidInput:
        return False
    return True


def _time(text: object) -> datetime | None:
    """An ISO time with its offset, as find_observations stamps a search, or None."""
    if not _text(text, TIME_TEXT_MAX):
        return None
    try:
        when = datetime.fromisoformat(text)
    except ValueError:
        return None
    return when if when.utcoffset() is not None else None


def _now(now: datetime | None) -> datetime:
    return now if now is not None else datetime.now(timezone.utc)


def _stamp(now: datetime) -> str:
    return now.isoformat(timespec="seconds")


def _fresh(text: object, now: datetime, days: float) -> bool:
    """True while the archive answer stamped ``text`` is younger than ``days``, as the search
    cache of find_observations counts it (an answer from the future is not fresh)."""
    when = _time(text)
    return when is not None and timedelta(0) <= now - when < timedelta(days=days)


def _is_name(target: str) -> bool:
    return not isinstance(validate_target(target), int)


# ---- the checkpoint ----


def _fresh_star(target: str) -> dict:
    parsed = validate_target(target)
    return {"target": target, "tic_id": parsed if isinstance(parsed, int) else None, "status": PENDING,
            "sectors": None, "searched_at": None, "skipped_rows": None}


def _new_checkpoint(params: dict) -> dict:
    return {
        "rank_run_id": params["rank_run_id"],
        "stars": [_fresh_star(target) for target in params["targets"]],
        "cannot": [],
        "position": {"done": 0, "total": None, "tic_id": None, "sector": None},
    }


def _valid_star(star: object, target: str) -> bool:
    if not isinstance(star, dict) or set(star) != _STAR_ENTRY_KEYS or star["target"] != target:
        return False
    parsed = validate_target(target)
    tic, status, sectors = star["tic_id"], star["status"], star["sectors"]
    if isinstance(parsed, int) and tic != parsed:
        return False
    if status == PENDING:
        # A name with a TIC id was resolved, at searched_at; anything else has no time stamp yet.
        resolved_name = isinstance(parsed, str) and tic is not None
        return (tic is None or _tic(tic)) and sectors is None and star["skipped_rows"] is None and (
            _time(star["searched_at"]) is not None if resolved_name else star["searched_at"] is None)
    if status == RESOLVED:
        return (
            _tic(tic)
            and isinstance(sectors, list)
            and all(_sector(s) for s in sectors)
            and all(a < b for a, b in zip(sectors, sectors[1:]))
            and _time(star["searched_at"]) is not None
            and _count(star["skipped_rows"])
        )
    return (
        status == procedure.NOT_RESOLVED
        and isinstance(parsed, str)
        and tic is None
        and sectors is None
        and _time(star["searched_at"]) is not None
        and star["skipped_rows"] is None
    )


def _valid_cannot(entry: object) -> bool:
    if not isinstance(entry, dict) or set(entry) != _CANNOT_ENTRY_KEYS:
        return False
    did, checksum, sha = entry["detection_run_id"], entry["data_checksum"], entry["flares_sha256"]
    with_detection = entry["reason"] in WITH_DETECTION
    return (
        _tic(entry["tic_id"])
        and _sector(entry["sector"])
        and entry["reason"] in STORED_REASONS
        and (_run_id(did) and isinstance(checksum, str) and _CHECKSUM_RE.fullmatch(checksum) is not None
             and isinstance(sha, str) and _SHA_RE.fullmatch(sha) is not None
             if with_detection else did is None and checksum is None and sha is None)
    )


def _valid_position(position: object) -> bool:
    return (
        isinstance(position, dict)
        and set(position) == _POSITION_KEYS
        and _count(position["done"])
        and (position["total"] is None or (_count(position["total"]) and position["done"] <= position["total"]))
        and (position["tic_id"] is None or _tic(position["tic_id"]))
        and (position["sector"] is None or _sector(position["sector"]))
    )


def _valid_checkpoint(saved: object, params: dict) -> bool:
    """True if ``saved`` has exactly the shape run() writes, for this request."""
    try:
        if not isinstance(saved, dict) or set(saved) != _CHECKPOINT_KEYS:
            return False
        stars, cannot = saved["stars"], saved["cannot"]
        targets = params["targets"]
        return bool(
            saved["rank_run_id"] == params["rank_run_id"]
            and isinstance(stars, list)
            and len(stars) == len(targets)
            and all(_valid_star(star, target) for star, target in zip(stars, targets))
            and isinstance(cannot, list)
            and all(_valid_cannot(entry) for entry in cannot)
            and len({(e["tic_id"], e["sector"]) for e in cannot}) == len(cannot)
            and _valid_position(saved["position"])
        )
    except (TypeError, ValueError, KeyError, RecursionError):  # InvalidInput is a ValueError
        return False


def _load_checkpoint(home: Path, params: dict, now: datetime, days: float) -> dict:
    """The request's checkpoint, or a new one when there is none that is valid for it. A star whose
    searched_at is older than the search cache (``days``), and every name that was not resolved,
    are pending again, keeping only a TIC id given as the target, so no archive answer is kept
    longer than the cache keeps one. searched_at is the time of the star's oldest archive answer
    (_roster): its sector search (for a merged target, that of the star it names) and, for a name,
    its resolution, which a pending name keeps alone. The "cannot" entries without a detection of a
    star that is pending again are dropped with its answer, so those pairs are run again: what MAST
    listed for them may have changed too."""
    saved = store.read_json(store.rank_checkpoint(home, params["rank_run_id"]))
    if not _valid_checkpoint(saved, params):
        return _new_checkpoint(params)
    stale_tics = set()
    for index, star in enumerate(saved["stars"]):
        # searched_at is set on a resolved star and on a pending name that was resolved.
        stale = star["status"] == procedure.NOT_RESOLVED or (
            star["searched_at"] is not None and not _fresh(star["searched_at"], now, days))
        if stale:
            stale_tics.add(star["tic_id"])
            saved["stars"][index] = _fresh_star(star["target"])
    saved["cannot"] = [entry for entry in saved["cannot"]
                       if entry["detection_run_id"] is not None or entry["tic_id"] not in stale_tics]
    return saved


def _save(home: Path, checkpoint: dict) -> None:
    store.write_atomic(store.rank_checkpoint(home, checkpoint["rank_run_id"]), checkpoint)


def _at(home: Path, checkpoint: dict, done: int, total: int | None, tic: int | None, sector: int | None) -> None:
    checkpoint["position"] = {"done": done, "total": total, "tic_id": tic, "sector": sector}
    _save(home, checkpoint)


# ---- the roster ----


def _archive(call, argument: str, timeout: float):
    """``call(argument)`` in a daemon thread, waited for at most ``timeout`` seconds: the name
    resolver has no time limit of its own. A call that does not answer in time stops the job
    (rank_archive) and is left to end by itself."""
    box: dict = {}

    def target() -> None:
        try:
            box["value"] = call(argument)
        except BaseException as exc:  # handed to the job's own thread below
            box["error"] = exc

    thread = threading.Thread(target=target, daemon=True, name="rank_flare_rates archive call")
    thread.start()
    thread.join(timeout)
    if thread.is_alive():
        raise TaskError("rank_archive", "search", "TimeoutError")
    if "error" in box:
        raise box["error"]
    return box["value"]


def _older(first: str | None, second: str) -> str:
    """The older of two archive time stamps, or ``second`` when there is no ``first``."""
    return second if first is None else min(first, second, key=_time)


def _roster(home: Path, params: dict, checkpoint: dict, timeout: float, now: datetime) -> None:
    """Every pending star resolved (a name) and given its sectors at the cadence. The checkpoint
    is written before each star's archive calls and after each star's answer. A name resolved by
    an earlier job whose sector search then failed keeps its TIC id while that is younger than the
    search cache (_load_checkpoint), so the resolver is not asked again. A resolved name's
    searched_at is the older of when it was resolved and when its sectors were searched, so its TIC
    id is not kept longer than the cache keeps an answer either."""
    set_stage("search")
    stars = checkpoint["stars"]
    for index, star in enumerate(stars):
        if star["status"] != PENDING:
            continue
        parsed = validate_target(star["target"])
        tic = parsed if isinstance(parsed, int) else star["tic_id"]
        resolved_at = star["searched_at"]  # set only on a name resolved by an earlier job (_valid_star)
        _at(home, checkpoint, 0, None, tic, None)
        try:
            if tic is None:
                try:
                    tic = _archive(observations.resolve_tic, parsed, timeout)
                except observations.NameNotResolved:
                    star.update(status=procedure.NOT_RESOLVED, tic_id=None, searched_at=_stamp(now))
                    _save(home, checkpoint)
                    continue
                resolved_at = _stamp(now)
                star.update(tic_id=tic, searched_at=resolved_at)
                _at(home, checkpoint, 0, None, tic, None)
            same = next((s for s in stars[:index] if s["status"] == RESOLVED and s["tic_id"] == tic), None)
            if same is not None:  # merged into that star; no second search
                star.update(status=RESOLVED, sectors=list(same["sectors"]),
                            searched_at=_older(resolved_at, same["searched_at"]), skipped_rows=same["skipped_rows"])
                _save(home, checkpoint)
                continue
            found = _archive(observations.find_observations, f"TIC {tic}", timeout)
        except observations.ArchiveError as exc:
            raise TaskError("rank_archive", "search", type(exc).__name__) from exc
        rows = found["observations"]
        if not rows:  # lightkurve turns some archive errors into an empty answer
            raise TaskError("no_light_curves", "search")
        searched = found["provenance"]["searched_at"]
        star.update(
            status=RESOLVED,
            sectors=sorted({r["sector"] for r in rows if r["analyzable"] and r["cadence_s"] == params["cadence"]}),
            searched_at=_older(resolved_at, searched if _time(searched) is not None else _stamp(now)),
            skipped_rows=found["provenance"]["skipped_rows"],
        )
        _save(home, checkpoint)


def _stars(checkpoint: dict) -> tuple[dict, list[dict], list[tuple]]:
    """The stars of the ranking: {tic: entry} of the first target of each TIC id, the names that
    were not resolved, and the merged targets as (target, first target, tic)."""
    first: dict[int, dict] = {}
    unresolved, merged = [], []
    for star in checkpoint["stars"]:
        if star["status"] == procedure.NOT_RESOLVED:
            unresolved.append(star)
        elif star["tic_id"] in first:
            merged.append((star["target"], first[star["tic_id"]]["target"], star["tic_id"]))
        else:
            first[star["tic_id"]] = star
    return first, unresolved, merged


def _pairs(params: dict, first: dict) -> tuple[list[tuple], set]:
    """The unique (tic, sector) pairs, sorted, and those without a light curve at the cadence."""
    pairs, missing = set(), set()
    for tic, star in first.items():
        have = set(star["sectors"])
        for sector in params["sectors"] if params["sectors"] is not None else star["sectors"]:
            pairs.add((tic, sector))
            if sector not in have:
                missing.add((tic, sector))
    return sorted(pairs), missing


# ---- one star-sector ----


class _Changed(Exception):
    """A run of the pair went or changed while it was read: the pair is done once more."""


class _Mismatch(Exception):
    """A stored table is missing, lacks a column or names one twice, has a row with too few or too
    many cells, is cut inside its last row, has a blank line or a cell over two lines, has a damaged
    cell, or disagrees with its result."""


def _digest(path: Path) -> str | None:
    try:
        return store.sha256_file(path)
    except OSError:
        return None


def _read_table(home: Path, finder, rid: str, name: str, columns: tuple) -> tuple[dict, list[dict], str]:
    """The run ``rid`` as ``finder`` returns it, the rows of its table ``name`` and the sha256 of
    the bytes read. The run is looked for before and after the read and must be the same."""
    first = finder(home, rid)
    if first is None:
        raise _Changed
    try:
        data = (store.run_dir(home, rid) / name).read_bytes()
    except FileNotFoundError as exc:
        raise _Mismatch from exc
    if finder(home, rid) != first:
        raise _Changed
    try:
        reader = csv.DictReader(io.StringIO(data.decode("utf-8"), newline=""))
        rows = list(reader)
        header = reader.fieldnames or []
    except (UnicodeDecodeError, csv.Error) as exc:
        raise _Mismatch from exc
    # A column named twice would be read from its last copy only.
    if len(set(header)) != len(header) or not set(columns) <= set(header):
        raise _Mismatch
    # csv.DictReader fills the missing cells of a short row with None and keeps extra cells under
    # the key None, so a table cut inside its last row would keep its row count with a cell cut
    # short ("80.0" read as "8"). Every row must have exactly the header's cells, and the table must
    # end with the line break csv.writer writes after every row (a cut inside the last cell).
    if any(None in row or None in row.values() for row in rows) or not data.endswith(b"\n"):
        raise _Mismatch
    # Every line is one row: csv.DictReader skips a blank line, and reads a quoted cell over several
    # lines, which no writer of these tables produces (their cells are numbers, True or False, and
    # in injections.csv an error's stage and class name).
    if reader.line_num != len(rows) + 1:
        raise _Mismatch
    return first, rows, hashlib.sha256(data).hexdigest()


def _detection(home: Path, did: str, checksum: str | None) -> dict:
    """The detection run's flare rows, cadences after cleaning, data checksum and table digest."""
    found, rows, sha = _read_table(home, flares.find_run, did, flares.FILE_NAMES["flares"],
                                   procedure.FLARE_COLUMNS_READ)
    # A table cut short or grown disagrees with the detection's own count. find_run has already
    # checked that count against the detection's top_flares.
    if len(rows) != found["flares_total"]:
        raise _Mismatch
    prov = found["provenance"]
    if checksum is not None and prov["data_checksum"] != checksum:
        raise _Changed
    # The last step is the unmasked re-read for the plots, a diagnostic.
    cleaned = [step for step in prov["steps"] if not step["diagnostic"]]
    if not cleaned:
        raise _Mismatch
    return {"run_id": did, "data_checksum": prov["data_checksum"], "sha256": sha, "rows": rows,
            "cadences": cleaned[-1]["cadences_out"]}


def _outcome(tic: int, sector: int, record: dict, detection: dict | None = None, crid: str | None = None,
             injections_sha: str | None = None, failed_rounds: int | None = None, store_reason: bool = False) -> dict:
    return {
        "tic_id": tic,
        "sector": sector,
        "record": record,
        "detection_run_id": detection["run_id"] if detection else None,
        "completeness_run_id": crid,
        "data_checksum": detection["data_checksum"] if detection else None,
        "flares_sha256": detection["sha256"] if detection else None,
        "injections_sha256": injections_sha,
        "failed_rounds": failed_rounds,
        "store": store_reason,
    }


def _with_detection(tic: int, sector: int, reason: str, detection: dict, min_ed: float) -> dict:
    """A pair that cannot be measured although its detection finished: the star's raw counts
    include the detection's flares and cadences (none when no cadence was left). A damaged cell
    in its flare table raises _Mismatch."""
    try:
        if detection["cadences"] > 0:
            record = procedure.sector_cannot(reason, detection["rows"], detection["cadences"], min_ed)
        else:
            record = procedure.sector_cannot(reason)
    except ValueError as exc:
        raise _Mismatch from exc
    return _outcome(tic, sector, record, detection, store_reason=True)


def _machine_failure(exc: TaskError, from_rounds: bool = False) -> tuple[list[str], BaseException | None]:
    """The class names on the way from ``exc`` to a MemoryError or OSError in its chain, with that
    exception (completeness.machine_cause), or ([], None) when the machine did not fail.

    ``from_rounds`` says that ``exc`` is a library_failed that came back from a pool process of the
    injection rounds, which has lost its chain: pickling keeps its class and its code, stage and cls,
    and the pool gives it the remote traceback, as text, for its cause. A round raises a
    library_failed only when the machine failed (completeness._pass records the round's own library
    failure in its output), so it is the machine whatever its cls, the class the library raised (a
    ValueError raised while handling a MemoryError, say). The names then end at that class, with no
    exception object to go with it."""
    chain, found = completeness.machine_cause(exc)
    if chain or not from_rounds:
        return chain, found
    return [type(exc).__name__, exc.cls or type(exc).__name__], None


def _machine_stop(exc: TaskError, chain: list[str], found: BaseException | None, tic: int, sector: int) -> TaskError:
    """The error that stops the job when a detection or an injection test failed because of the
    machine (_machine_failure gives ``chain`` and ``found``), not because of the light curve or the
    library. It gets the code the worker records for such an exception raised directly (worker.py):
    data_folder for an OSError, of any module, unexpected for anything else, with the class at the
    end of the chain and the stage of ``exc``. Without the exception itself (``found`` None), its
    class name is looked up among the builtins. Both texts fit a machine problem, and calling again
    is offered for both. The chain and the traceback go to the job's log; the caller raises the error
    from ``exc``."""
    print(f"rank_flare_rates: TIC {tic} sector {sector} stopped the job: {' <- '.join(chain)}", flush=True)
    traceback.print_exception(exc)
    if found is not None:
        disk = isinstance(found, OSError)
    else:
        named = getattr(builtins, chain[-1], None)
        disk = isinstance(named, type) and issubclass(named, OSError)
    cls = chain[-1] if _CLASS_RE.fullmatch(chain[-1]) else exc.cls
    return TaskError("data_folder" if disk else "unexpected", exc.stage, cls)


def _detection_cannot(exc: TaskError, tic: int, sector: int) -> str:
    """The reason a failed detection gives the pair, or the error that stops the job."""
    if exc.code in _ARCHIVE_CODES:
        raise TaskError("rank_archive", exc.stage, exc.cls) from exc
    if exc.code in _CANNOT_CODES:
        return _CANNOT_CODES[exc.code]
    if exc.code == "library_failed":
        # A MemoryError or OSError anywhere in the chain is the machine, not the file or the
        # library, whatever the stage: lightkurve.read wraps every exception as Unreadable.
        chain, found = _machine_failure(exc)
        if chain:
            raise _machine_stop(exc, chain, found, tic, sector) from exc
        # lightkurve.read: the first read failed again after flares.run downloaded the file once
        # more, or the unmasked re-read for the plots failed.
        return UNREADABLE if exc.stage == "lightkurve.read" else DETECTION_FAILED
    raise exc


def _measure(home: Path, folder: Path, params: dict, tic: int, sector: int) -> dict:
    """Run (or find) the detection and the injection test of one pair and read their tables."""
    config = load_config()
    try:
        store.check_disk(home, config.max_disk_gb)
    except store.DiskFull as exc:
        raise TaskError("disk_full", "ranking pairs") from exc
    cadence, min_ed = params["cadence"], params["min_ed"]
    detection_params = flares.build_params(tic, sector, cadence, params["parameters"])["params"]
    did = detection_params["run_id"]
    try:
        flares.run(detection_params, folder)
    except TaskError as exc:
        reason = _detection_cannot(exc, tic, sector)  # or raises what stops the job, with its own stage
        set_stage("ranking pairs")
        return _outcome(tic, sector, procedure.sector_cannot(reason), store_reason=True)
    set_stage("ranking pairs")
    try:
        injection_params = completeness.build_params(home, did, params["rounds"])
    except (completeness.RunGone, completeness.DataChanged) as exc:
        raise _Changed from exc
    checksum = injection_params["data_checksum"]
    try:
        completeness.run(injection_params, folder)
    except TaskError as exc:
        if exc.code in _CHANGED_CODES:
            raise _Changed from exc
        # A library_failed that leaves the job at the stage "injection rounds" came back from a pool
        # process of the rounds: in this process, the reads and the detection without injections
        # before the rounds, and a round, raise it from a library call that set its own stage. Those
        # before the rounds can be the library's own failure on this light curve, and stay one unless
        # their chain shows the machine.
        pooled = exc.code == "library_failed" and current_stage() == "injection rounds"
        chain, found = (_machine_failure(exc, pooled) if exc.code in ("baseline_differs", "library_failed")
                        else ([], None))
        if chain:
            raise _machine_stop(exc, chain, found, tic, sector) from exc
        if exc.code == "no_scatter":
            reason = NO_SCATTER
        elif exc.code == "baseline_differs":
            reason = BASELINE
        else:
            raise
        set_stage("ranking pairs")
        return _with_detection(tic, sector, reason, _detection(home, did, checksum), min_ed)
    set_stage("ranking pairs")
    detection = _detection(home, did, checksum)
    if detection["cadences"] <= 0:
        return _with_detection(tic, sector, NO_CADENCES, detection, min_ed)
    return _tested(home, tic, sector, detection, injection_params["completeness_run_id"], min_ed)


def _tested(home: Path, tic: int, sector: int, detection: dict, crid: str, min_ed: float) -> dict:
    """The outcome of a pair from its detection (_detection, with cadences left) and the injection
    table of the completeness run ``crid``. The table must read (_read_table), agree with the run's
    counts and have no damaged cell, else _Mismatch. It reads that table and computes nothing but the
    pair's numbers: the currency check of a mismatch repeats it (_mismatched)."""
    found, rows, sha = _read_table(home, completeness.find_run, crid, completeness.FILE_NAMES["injections"],
                                   procedure.INJECTION_COLUMNS_READ)
    counts = found["counts"]
    scored = [row for row in rows if row["scored"] == "True"]
    recovered = sum(1 for row in scored if row["recovered"] == "True")
    if (len(rows), len(scored), recovered) != (counts["requested"], counts["scored"], counts["recovered"]):
        raise _Mismatch
    try:
        record = procedure.sector_numbers(detection["rows"], rows, detection["cadences"], min_ed)
    except ValueError as exc:  # a damaged cell
        raise _Mismatch from exc
    return _outcome(tic, sector, record, detection, crid, sha, counts["failed_rounds"])


def _held(home: Path, entry: dict, params: dict) -> dict | None:
    """The outcome of a pair the checkpoint says cannot be measured, while that still holds:
    without a detection always (_load_checkpoint drops such an entry with its star's archive
    answer), and with one while it names the detection run this request gives the pair and that
    run is there with the recorded data checksum and a flare table that reads and has the recorded
    digest (a table changed or repaired since may now give another outcome). None when it no
    longer holds: the pair is then measured again."""
    tic, sector, reason, did = entry["tic_id"], entry["sector"], entry["reason"], entry["detection_run_id"]
    if did is None:
        return _outcome(tic, sector, procedure.sector_cannot(reason))
    if did != flares.build_params(tic, sector, params["cadence"], params["parameters"])["params"]["run_id"]:
        return None
    found = flares.find_run(home, did)
    if found is None or found["provenance"]["data_checksum"] != entry["data_checksum"]:
        return None
    try:
        detection = _detection(home, did, entry["data_checksum"])
        if detection["sha256"] != entry["flares_sha256"]:
            return None
        return {**_with_detection(tic, sector, reason, detection, params["min_ed"]), "store": False}
    except (_Mismatch, ValueError):
        return None


def _mismatch(home: Path, params: dict, tic: int, sector: int) -> dict:
    """A pair whose stored tables disagree with their results twice: with the detection's raw
    counts when the detection itself reads, as for any pair whose detection finished, and then
    naming the injection test this request gives the pair (completeness.build_params), whose table
    disagrees, for the currency check (_mismatched); otherwise without counts and without runs.
    Never kept in the checkpoint."""
    did = flares.build_params(tic, sector, params["cadence"], params["parameters"])["params"]["run_id"]
    try:
        detection = _detection(home, did, None)
        injection = completeness.build_params(home, did, params["rounds"])
        if injection["data_checksum"] != detection["data_checksum"]:
            raise _Changed
        outcome = _with_detection(tic, sector, MISMATCH, detection, params["min_ed"])
    except (_Mismatch, _Changed, completeness.RunGone, completeness.DataChanged):
        return _outcome(tic, sector, procedure.sector_cannot(MISMATCH))
    return {**outcome, "completeness_run_id": injection["completeness_run_id"], "store": False}


def _pair(home: Path, folder: Path, params: dict, checkpoint: dict, tic: int, sector: int) -> dict:
    """One pair, done once more when its runs changed while read (a second time stops the job), and
    a "cannot" for this job (_mismatch) when a stored table disagrees with its result twice."""
    for attempt in (0, 1):
        try:
            entry = next((e for e in checkpoint["cannot"] if (e["tic_id"], e["sector"]) == (tic, sector)), None)
            if entry is not None:
                held = _held(home, entry, params)
                if held is not None:
                    return held
                checkpoint["cannot"].remove(entry)
                _save(home, checkpoint)
            return _measure(home, folder, params, tic, sector)
        except _Changed as exc:
            if attempt:
                raise TaskError("rank_changed", "ranking pairs") from exc
        except _Mismatch:
            if attempt:
                return _mismatch(home, params, tic, sector)
    raise AssertionError("unreachable")


def _still(home: Path, entry: dict, min_ed: float) -> bool:
    """The runs a pair rests on (its pair_runs entry, _pair_run) are there and their tables have the
    digests read. A mismatch that names its runs holds only while it is still there (_mismatched)."""
    did = entry["detection_run_id"]
    if did is None:
        return True
    found = flares.find_run(home, did)
    if found is None or found["provenance"]["data_checksum"] != entry["data_checksum"]:
        return False
    if _digest(store.run_dir(home, did) / flares.FILE_NAMES["flares"]) != entry["flares_sha256"]:
        return False
    crid = entry["completeness_run_id"]
    if crid is None:
        return True
    if entry["status"] == MISMATCH:
        return _mismatched(home, entry, min_ed)
    return completeness.find_run(home, crid) is not None and _digest(
        store.run_dir(home, crid) / completeness.FILE_NAMES["injections"]) == entry["injections_sha256"]


def _mismatched(home: Path, entry: dict, min_ed: float) -> bool:
    """True while the read that made the pair of ``entry`` a mismatch still ends in one: its
    detection reads as it did (the same data checksum and flare table) and the injection table of
    its completeness run still disagrees (_tested). A run that is missing or changed, or a table that
    now agrees, is False. Nothing is run or computed: the two runs are looked up and read."""
    try:
        detection = _detection(home, entry["detection_run_id"], entry["data_checksum"])
    except (_Mismatch, _Changed):
        return False
    if detection["sha256"] != entry["flares_sha256"] or detection["cadences"] <= 0:
        return False
    try:
        _tested(home, entry["tic_id"], entry["sector"], detection, entry["completeness_run_id"], min_ed)
    except _Mismatch:
        return True
    except _Changed:
        return False
    return False


# ---- worker side ----


def run(params: dict, folder: Path, now: datetime | None = None) -> dict:
    """Worker task: rank the stars and write runs/<ranking id>/. Returns the result. ``now`` is the
    clock the archive answers are judged by (tests pass one); by default the time of the call.

    A stored ranking that is not current is removed before any work. Nothing of the new one is
    stored when the job stops; the pair runs and the checkpoint stay, and the same request goes on
    from them."""
    set_stage("params")
    params = checked_params(params)
    config = load_config()
    home, rid = config.home, params["rank_run_id"]
    clock = _now(now)
    checkpoint = _load_checkpoint(home, params, clock, config.search_cache_days)
    existing = find_run(home, rid, now)
    if existing is not None:
        return existing  # a ranking that is current is returned without writing anything
    # A stored ranking that is not current is out of date for good, though it can pass find_run
    # again while this job runs (a pair it holds as a "cannot" with a detection rests on a detection
    # that can be made again byte for byte, and its roster may have changed): it is removed before
    # any work, and the ranking is built from this job's outcomes alone.
    store.discard_run(home, rid, FILE_NAMES["result"])
    # Before any work, nothing done: until this job gets to its pairs, the position recorded is an
    # earlier job's, which get_job would show for this one.
    _at(home, checkpoint, 0, None, None, None)
    _roster(home, params, checkpoint, config.archive_timeout_s, clock)

    first, _, _ = _stars(checkpoint)
    pairs, missing = _pairs(params, first)
    if len(pairs) > config.max_rank_pairs:
        raise TaskError("too_many_pairs", "ranking pairs")
    set_stage("ranking pairs")
    outcomes = []
    for index, (tic, sector) in enumerate(pairs):
        _at(home, checkpoint, index, len(pairs), tic, sector)
        if (tic, sector) in missing:
            outcome = _outcome(tic, sector, procedure.sector_cannot(procedure.NO_LIGHT_CURVE))
        else:
            outcome = _pair(home, folder, params, checkpoint, tic, sector)
            set_stage("ranking pairs")
        if outcome.pop("store"):
            checkpoint["cannot"].append(_cannot_entry(outcome))
        outcomes.append(outcome)
    _at(home, checkpoint, len(pairs), len(pairs), None, None)

    # The runs each outcome rests on, checked once more before the ranking is written.
    for index, outcome in enumerate(outcomes):
        if _still(home, _pair_run(outcome), params["min_ed"]):
            continue
        tic, sector = outcome["tic_id"], outcome["sector"]
        _at(home, checkpoint, index, len(pairs), tic, sector)
        redo = _pair(home, folder, params, checkpoint, tic, sector)
        set_stage("ranking pairs")
        if redo.pop("store") and not any((e["tic_id"], e["sector"]) == (tic, sector) for e in checkpoint["cannot"]):
            checkpoint["cannot"].append(_cannot_entry(redo))
        if not _still(home, _pair_run(redo), params["min_ed"]):
            raise TaskError("rank_changed", "ranking pairs")
        outcomes[index] = redo
    _at(home, checkpoint, len(pairs), len(pairs), None, None)

    set_stage("ranking table")
    # No current() for building_run: a request has one job id, so no other job builds this ranking
    # meanwhile, and nothing stored is reused.
    with store.building_run(home, rid) as (build, _):
        return _build(build, params, checkpoint, outcomes)


def _cannot_entry(outcome: dict) -> dict:
    """The checkpoint entry of a pair that cannot be measured (STORED_REASONS)."""
    return {"tic_id": outcome["tic_id"], "sector": outcome["sector"], "reason": outcome["record"]["status"],
            **{key: outcome[key] for key in ("detection_run_id", "data_checksum", "flares_sha256")}}


def _pair_run(outcome: dict) -> dict:
    """What a pair of the ranking rests on and its status, as result.json lists it (PAIR_RUN_KEYS)."""
    return {key: outcome["record"]["status"] if key == "status" else outcome[key] for key in PAIR_RUN_KEYS}


# ---- the ranking ----


def _write_csv(path: Path, columns: tuple, rows: list[dict]) -> None:
    """One row per dict, the columns in order; None is an empty cell, booleans True or False, and
    numbers at full precision."""
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for row in rows:
            writer.writerow([row[c] for c in columns])


def _plural(n: int, noun: str) -> str:
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"


def _fitted(make) -> str | None:
    """make(shown) for the largest ``shown`` from NAMES_LISTED down whose text fits WARNING_MAX."""
    for shown in range(NAMES_LISTED, 0, -1):
        text = make(shown)
        if len(text) <= WARNING_MAX:
            return text
    return None


def _listed(items: list[str], shown: int) -> str:
    named = items[:shown]
    if len(items) > shown:
        return f"{', '.join(named)} and {len(items) - shown} more"
    return named[0] if len(named) == 1 else f"{', '.join(named[:-1])} and {named[-1]}"


def _warnings(checkpoint: dict, merged: list[tuple], first: dict, outcomes: list[dict]) -> list[str]:
    warnings = []
    matched = [f"'{s['target']}' -> TIC {s['tic_id']}" for s in checkpoint["stars"]
               if s["status"] == RESOLVED and _is_name(s["target"])]
    if matched:
        one = len(matched) == 1
        warnings.append(_fitted(lambda shown: (
            f"{'One name was' if one else f'{len(matched)} names were'} matched to a TIC id by position only (MAST "
            f"turned {'the name' if one else 'each name'} into sky coordinates, and one catalog star lay within "
            f"{observations.MATCH_RADIUS_ARCSEC:g} arcsec of them), which for a cluster or a multiple system can be "
            f"an arbitrary member: {_listed(matched, shown)}.")))
    if merged:
        same = [f"'{later}' as '{earlier}' (TIC {tic})" for later, earlier, tic in merged]
        warnings.append(_fitted(lambda shown: (
            f"{_plural(len(merged), 'target')} named a star already in the list and "
            f"{'is' if len(merged) == 1 else 'are'} counted once, under the first target: {_listed(same, shown)}.")))
    without = [o["record"]["flares_without_ed"] for o in outcomes if o["record"]["flares_without_ed"]]
    if without:
        one = sum(without) == 1
        warnings.append(
            f"{_plural(sum(without), 'detected flare')} in {_plural(len(without), 'star-sector')} "
            f"{'has' if one else 'have'} no measured equivalent duration (ed_rec empty or not finite) and "
            f"{'is' if one else 'are'} not counted."
        )
    skipped = [star["skipped_rows"] for star in first.values() if star["skipped_rows"]]
    if skipped:
        warnings.append(
            f"The archive answers for {_plural(len(skipped), 'star')} left out {_plural(sum(skipped), 'row')} whose "
            "sector, cadence or year was missing or not usable."
        )
    failed = [o for o in outcomes if o["failed_rounds"]]
    if failed:
        warnings.append(
            f"Injection rounds failed in {_plural(len(failed), 'star-sector')}; the failed_rounds column of "
            "ranking_sectors.csv has the counts."
        )
    return warnings


def _poisson_step() -> dict:
    from astropy.stats import poisson_conf_interval

    arguments = {"interval": procedure.INTERVAL, "sigma": procedure.SIGMA}
    return {
        "step": "the counting interval of the flares of each ranked star, divided by its observing days",
        "library": "astropy",
        "call": procedure.POISSON_INTERVAL,
        "arguments": arguments,
        "defaults_in_effect": {
            procedure.POISSON_INTERVAL: altaipony._defaults(poisson_conf_interval, ("n", *arguments)),
        },
    }


def _plot(build: Path, rid: str, ranked: list[dict], not_ranked: list[dict], min_ed: float):
    from flare_mcp import plots

    failed: list[str] = []
    stem = build / FIGURE
    written = plots.attempt(
        failed,
        "the ranking plot",
        stem,
        lambda: plots.ranking(
            stem,
            stars=ranked,
            not_ranked=[row["target"] for row in not_ranked],
            min_ed=min_ed,
            description=f"flare-mcp ranking {rid}: flare rate above min_ed per star",
            preview=True,
        ),
    )
    warnings = []
    if failed:
        warnings.append(f"These plots could not be drawn, so they are missing from the files: {', '.join(failed)}.")
    return written, warnings


def _archive_dependent(params: dict, unresolved: list[dict], outcomes: list[dict]) -> bool:
    """True when the ranking rests on an archive answer, so that it goes out of date with the
    search cache: the sectors were left out (MAST listed them), a name was not resolved, or a pair
    has no detection (no light curve listed, or a "cannot" met before a detection finished) or did
    not match its stored files. A name that was resolved does not count: its TIC id is kept like
    any other, so a ranking of named stars and named sectors stays served."""
    return (
        params["sectors"] is None
        or bool(unresolved)
        or any(o["detection_run_id"] is None or o["record"]["status"] == MISMATCH for o in outcomes)
    )


def _build(build: Path, params: dict, checkpoint: dict, outcomes: list[dict]) -> dict:
    rid, cadence, min_ed = params["rank_run_id"], params["cadence"], params["min_ed"]
    first, unresolved, merged = _stars(checkpoint)
    records: dict[int, dict] = {tic: {} for tic in first}
    for outcome in outcomes:
        records[outcome["tic_id"]][outcome["sector"]] = outcome["record"]
    stars = [{**procedure.star_numbers(records[tic], cadence), "tic_id": tic, "target": star["target"]}
             for tic, star in first.items()]
    stars += [{**procedure.star_not_resolved(), "tic_id": None, "target": star["target"]} for star in unresolved]
    rows = [{column: star[column] for column in RANKING_COLUMNS} for star in procedure.order(stars)]
    ranked = [row for row in rows if row["comparable"]]
    not_ranked = [row for row in rows if not row["comparable"]]

    sector_rows = []
    for outcome in outcomes:
        record = outcome["record"]
        floors = record["floors_tested_s"] or [None, None]
        sector_rows.append({
            **{key: record[key] for key in ("status", "flares_total", "flares_above", "flares_without_ed", "cadences",
                                            "band_injected", "band_matched")},
            **{key: outcome[key] for key in ("tic_id", "sector", "detection_run_id", "completeness_run_id",
                                             "failed_rounds")},
            "observing_days": procedure.observing_days(record["cadences"], cadence) if record["cadences"] else None,
            "floors_tested_lo_s": floors[0],
            "floors_tested_hi_s": floors[1],
            "searched_at": first[outcome["tic_id"]]["searched_at"],
        })
    set_stage("write run")
    _write_csv(build / FILE_NAMES["ranking"], RANKING_COLUMNS, rows)
    _write_csv(build / FILE_NAMES["sectors"], SECTOR_COLUMNS, sector_rows)
    set_stage("plots")
    figures, plot_warnings = _plot(build, rid, ranked, not_ranked, min_ed)
    set_stage("write run")

    measured = sum(1 for o in outcomes if o["record"]["status"] in procedure.MEASURED_STATUSES)
    pairs = {
        "total": len(outcomes),
        "measured": measured,
        "cannot": len(outcomes) - measured,
        "passing": sum(1 for o in outcomes if o["record"]["status"] == procedure.PASSES),
    }
    stamps = [star["searched_at"] for star in checkpoint["stars"] if star["searched_at"] is not None]
    provenance = {
        "run_id": rid,
        "targets": params["targets"],
        "cadence_s": cadence,
        "min_ed_s": min_ed,
        "sectors": params["sectors"],
        "rounds": params["rounds"],
        "parameters": params["parameters"],
        "completeness_procedure": params["completeness_procedure"],
        "procedure": params["procedure"],
        "libraries": library_versions(),
        "flare_mcp_version": __version__,
        "declaration": procedure.DECLARATION,
        "steps": [_poisson_step()] if ranked else [],
    }
    names = [FILE_NAMES["ranking"], FILE_NAMES["sectors"], *(p.name for p in figures), FILE_NAMES["provenance"],
             FILE_NAMES["result"]]
    result = {
        "summary": (
            f"rank_flare_rates on {_plural(len(rows), 'star')} at {cadence} s with min_ed "
            f"{procedure.floor_text(min_ed)} s: "
            f"{len(ranked)} ranked and {len(not_ranked)} not ranked. {_plural(pairs['total'], 'star-sector')}, "
            f"{pairs['measured']} measured, {pairs['passing']} passed the {procedure.MIN_FRACTION:.0%} recovery test. "
            f"Ranking id {rid}."
        ),
        "min_ed_s": min_ed,
        "cadence_s": cadence,
        "rounds": params["rounds"],
        "ranked": ranked,
        "not_comparable": not_ranked,
        "pairs": pairs,
        "pair_runs": [_pair_run(outcome) for outcome in outcomes],
        "searched_at_oldest": min(stamps, key=_time),
        "archive_dependent": _archive_dependent(params, unresolved, outcomes),
        "declaration": procedure.DECLARATION,
        "caveat": procedure.CAVEAT,
        "warnings": _warnings(checkpoint, merged, first, outcomes) + plot_warnings,
        "files": [f"runs/{rid}/{name}" for name in names],
        "provenance": provenance,
    }
    if not valid_result(result, rid):
        raise RuntimeError("the result does not have the shape valid_result expects")
    # result.json as write_atomic writes it (ASCII, valid_result checked it), which the store would
    # not read back over its limit: at the allowed maxima (1000 stars, 10000 pairs) it can be.
    if len(json.dumps(result, indent=1)) > store.MAX_JSON_BYTES:
        raise TaskError("too_many_pairs", "write run")
    store.write_atomic(build / FILE_NAMES["provenance"], provenance)
    store.write_atomic(build / FILE_NAMES["result"], result)
    return result


# ---- checking a stored ranking ----


def _valid_files(files: object, rid: str) -> bool:
    if not isinstance(files, list):
        return False
    names = []
    for name in files:
        match = _FILE_RE.fullmatch(name) if isinstance(name, str) else None
        if match is None or match.group(1) != rid:
            return False
        names.append(match.group(2))
    always = sorted(FILE_NAMES.values())
    return sorted(names) in (always, sorted([*always, *FIGURE_FILES]))


def _short_scalar(value: object) -> bool:
    return (value is None or type(value) is bool or (type(value) is int and abs(value) < 2**53)
            or (type(value) is float and math.isfinite(value)) or _text(value, 200))


def _valid_step(step: object) -> bool:
    defaults = step.get("defaults_in_effect") if isinstance(step, dict) else None
    return (
        isinstance(step, dict)
        and set(step) == _STEP_KEYS
        and step["call"] == procedure.POISSON_INTERVAL
        and step["library"] == "astropy"
        and _text(step["step"], 200)
        and step["arguments"] == {"interval": procedure.INTERVAL, "sigma": procedure.SIGMA}
        and isinstance(defaults, dict)
        and set(defaults) == {procedure.POISSON_INTERVAL}
        and isinstance(defaults[procedure.POISSON_INTERVAL], dict)
        and len(defaults[procedure.POISSON_INTERVAL]) <= 6
        and all(_text(k, 40) and _short_scalar(v) for k, v in defaults[procedure.POISSON_INTERVAL].items())
    )


def _valid_provenance(prov: object, rid: str) -> bool:
    if not isinstance(prov, dict) or set(prov) != _PROV_KEYS:
        return False
    cadence = prov["cadence_s"]
    if type(cadence) is not int or cadence not in procedure.CADENCES:
        return False
    targets = validate_targets(prov["targets"], int(allowed_range("max_rank_stars")[1]))
    sectors = validate_sectors(prov["sectors"], int(allowed_range("max_rank_pairs")[1]))
    rounds = validate_rounds(prov["rounds"], int(allowed_range("injection_rounds_max")[1]))
    return (
        prov["run_id"] == rid
        and targets == prov["targets"]
        and sectors == prov["sectors"]
        and rounds is not None
        and type(prov["min_ed_s"]) is float
        and validate_min_ed(prov["min_ed_s"]) == prov["min_ed_s"]
        and prov["parameters"] == altaipony.effective_parameters(cadence, None, None, None)
        and prov["completeness_procedure"] == injection_procedure.procedure(cadence)
        and prov["procedure"] == procedure.procedure()
        and isinstance(prov["libraries"], dict)
        and all(flares._valid_library(name, entry) for name, entry in prov["libraries"].items())
        and _text(prov["flare_mcp_version"], 100)
        and prov["declaration"] == procedure.DECLARATION
        and isinstance(prov["steps"], list)
        and len(prov["steps"]) <= 1
        and all(_valid_step(step) for step in prov["steps"])
        # Every value above is the request's: together they must give the ranking id.
        and rank_run_id(targets=targets, cadence=cadence, min_ed=prov["min_ed_s"], sectors=sectors,
                        parameters=prov["parameters"], rounds=rounds, procedure=prov["procedure"],
                        completeness_procedure=prov["completeness_procedure"], libraries=prov["libraries"],
                        project_version=prov["flare_mcp_version"]) == rid
    )


def _cadences_of(days: float, cadence: int) -> int | None:
    """The whole number of cadences that gives exactly ``days`` (rank_procedure.observing_days)."""
    count = round(days * procedure.DAY_S / cadence)
    if count <= 0 or procedure.observing_days(count, cadence) != days:
        return None
    return count


def _valid_ranked(rows: object, cadence: int, targets: list[str]) -> bool:
    """The ranked rows as order() gives them: counts and days consistent, the rate exactly the
    count over the days inside its interval, the order and ranks those of the exact rates, and
    overlaps_next what the intervals say."""
    if not isinstance(rows, list):
        return False
    stars = []
    for row in rows:
        if not isinstance(row, dict) or tuple(row) != RANKING_COLUMNS:
            return False
        flares_above, days = row["flares_above"], row["observing_days"]
        if not (_count(flares_above) and _positive(days) and row["target"] in targets and _tic(row["tic_id"])):
            return False
        parsed = validate_target(row["target"])
        cadences = _cadences_of(days, cadence)
        rate, low, high = row["rate_per_day"], row["rate_low"], row["rate_high"]
        ok = (
            (not isinstance(parsed, int) or parsed == row["tic_id"])
            and row["comparable"] is True
            and _count(row["sectors_used"]) and 1 <= row["sectors_used"] <= row["sectors_total"]
            and _count(row["sectors_total"])
            and cadences is not None
            and type(rate) is float and rate == flares_above / days
            and all(type(v) is float and math.isfinite(v) and v <= RATE_MAX for v in (rate, low, high))
            and 0 <= low <= rate < high
            and type(row["overlaps_next"]) is bool
            and _count(row["band_injected"]) and _count(row["band_matched"])
            and row["band_matched"] <= row["band_injected"]
            and row["band_injected"] >= procedure.MIN_BAND_INJECTIONS * row["sectors_used"]
            and 2 * row["band_matched"] >= row["band_injected"]
            and (row["ed_ratio_median"] is None or (_positive(row["ed_ratio_median"])
                                                    and row["ed_ratio_median"] <= ED_RATIO_MAX))
            and row["reason"] is None
            and type(row["rank"]) is int
        )
        if not ok:
            return False
        stars.append({**row, "cadences": cadences})
    expected = procedure.order([{**s, "comparable": True} for s in stars])
    return [(s["tic_id"], s["rank"], s["overlaps_next"]) for s in expected] == [
        (s["tic_id"], s["rank"], s["overlaps_next"]) for s in stars]


def _valid_not_comparable(rows: object, cadence: int, targets: list[str]) -> bool:
    if not isinstance(rows, list):
        return False
    for row in rows:
        if not isinstance(row, dict) or tuple(row) != RANKING_COLUMNS or row["target"] not in targets:
            return False
        parsed, tic = validate_target(row["target"]), row["tic_id"]
        unresolved = row["reason"] == procedure.NOT_RESOLVED
        counted = row["flares_above"] is not None
        ok = (
            (tic is None and isinstance(parsed, str) if unresolved else _tic(tic))
            and (not isinstance(parsed, int) or parsed == tic)
            and row["comparable"] is False
            and row["sectors_used"] == 0
            and _count(row["sectors_total"])
            and (row["sectors_total"] == 0 if unresolved else True)
            and row["reason"] in STAR_REASONS
            and (counted == (row["observing_days"] is not None))
            and (not counted or (_count(row["flares_above"]) and _positive(row["observing_days"])
                                 and _cadences_of(row["observing_days"], cadence) is not None))
            and all(row[k] is None for k in ("rank", "rate_per_day", "rate_low", "rate_high", "overlaps_next",
                                             "band_injected", "band_matched", "ed_ratio_median"))
        )
        if not ok:
            return False
    resolved = [row["tic_id"] for row in rows if row["tic_id"] is not None]
    if resolved != sorted(resolved):
        return False
    seen_unresolved = False
    for row in rows:  # the names that were not resolved come last
        if row["tic_id"] is None:
            seen_unresolved = True
        elif seen_unresolved:
            return False
    return True


def _plain_texts(value: object) -> bool:
    """True when every text in ``value``, keys included, is printable ASCII, as run() writes every
    one (validate_target takes ASCII names only). Its length is then the length the reply measures:
    JSON writes any other character as an escape of 6 or 12 characters."""
    if isinstance(value, str):
        return value.isascii() and value.isprintable()
    if isinstance(value, dict):
        return all(_plain_texts(key) and _plain_texts(item) for key, item in value.items())
    if isinstance(value, list):
        return all(_plain_texts(item) for item in value)
    return True


def _unescaped(text: str) -> bool:
    """True when ``text`` has no double quote and no backslash, which JSON writes as two
    characters each. run() writes neither into a summary or a warning (names are checked by
    validate_target, which takes neither); the declared procedure texts do have quotes, but those
    are compared with the constants and their length is fixed."""
    return '"' not in text and "\\" not in text


def _valid_pair_run(entry: object) -> bool:
    if not isinstance(entry, dict) or tuple(entry) != PAIR_RUN_KEYS:
        return False
    did, crid, status = entry["detection_run_id"], entry["completeness_run_id"], entry["status"]
    detected, measured = did is not None, status in procedure.MEASURED_STATUSES
    return (
        _tic(entry["tic_id"])
        and _sector(entry["sector"])
        # A measured pair has its injection test and the digest of its table. A mismatch that names
        # its detection names the injection test whose table disagreed too, without a digest
        # (_mismatched reads that table again). Any other reason has no injection test, and one that
        # comes with a detection (WITH_DETECTION) has the detection.
        and status in SECTOR_STATUSES
        and (crid is not None) == (measured or (status == MISMATCH and detected))
        and (detected or status not in WITH_DETECTION)
        and (_run_id(did) if detected else True)
        and (crid is None or (detected and _run_id(crid)))
        and (isinstance(entry["data_checksum"], str) and _CHECKSUM_RE.fullmatch(entry["data_checksum"]) is not None
             if detected else entry["data_checksum"] is None)
        and (isinstance(entry["flares_sha256"], str) and _SHA_RE.fullmatch(entry["flares_sha256"]) is not None
             if detected else entry["flares_sha256"] is None)
        and (isinstance(entry["injections_sha256"], str) and _SHA_RE.fullmatch(entry["injections_sha256"]) is not None
             if measured else entry["injections_sha256"] is None)
    )


def valid_result(result: object, rid: str) -> bool:
    """True if ``result`` has exactly the shape run() writes, for ranking ``rid``, and its numbers
    agree with each other. What it accepts, the reply can show."""
    try:
        validate_run_id(rid)
        if not isinstance(result, dict) or set(result) != RESULT_KEYS:
            return False
        prov, warnings = result["provenance"], result["warnings"]
        pairs, pair_runs = result["pairs"], result["pair_runs"]
        if not _valid_provenance(prov, rid):
            return False
        cadence, targets = prov["cadence_s"], prov["targets"]
        ranked, rest = result["ranked"], result["not_comparable"]
        if not (_valid_ranked(ranked, cadence, targets) and _valid_not_comparable(rest, cadence, targets)):
            return False
        rows = ranked + rest
        tics = [row["tic_id"] for row in rows if row["tic_id"] is not None]
        if not (isinstance(pairs, dict) and tuple(pairs) == PAIRS_KEYS and all(map(_count, pairs.values()))):
            return False
        if not (isinstance(pair_runs, list) and all(_valid_pair_run(entry) for entry in pair_runs)):
            return False
        keys = [(entry["tic_id"], entry["sector"]) for entry in pair_runs]
        ok = (
            _text(result["summary"], SUMMARY_MAX) and _unescaped(result["summary"])
            and result["min_ed_s"] == prov["min_ed_s"] and type(result["min_ed_s"]) is float
            and result["cadence_s"] == cadence and type(result["cadence_s"]) is int
            and result["rounds"] == prov["rounds"] and type(result["rounds"]) is int
            # Every star once.
            and len({row["target"] for row in rows}) == len(rows)
            and len(set(tics)) == len(tics)
            and pairs["total"] == len(pair_runs) == sum(row["sectors_total"] for row in rows)
            and pairs["measured"] == sum(1 for entry in pair_runs if entry["status"] in procedure.MEASURED_STATUSES)
            and pairs["cannot"] == pairs["total"] - pairs["measured"]
            and pairs["passing"] == sum(row["sectors_used"] for row in rows)
            and pairs["passing"] == sum(1 for entry in pair_runs if entry["status"] == procedure.PASSES)
            and pairs["passing"] <= pairs["measured"]
            and keys == sorted(set(keys))
            and {tic for tic, _ in keys} <= set(tics)
            # With sectors named, a pair is one of them.
            and (prov["sectors"] is None or {sector for _, sector in keys} <= set(prov["sectors"]))
            and _time(result["searched_at_oldest"]) is not None
            and type(result["archive_dependent"]) is bool
            # What makes a ranking archive_dependent (_archive_dependent), as far as the result shows it.
            and (result["archive_dependent"] or (
                prov["sectors"] is not None
                and len(tics) == len(rows)  # no name that was not resolved
                and all(entry["detection_run_id"] is not None for entry in pair_runs)
                and all(entry["status"] != MISMATCH for entry in pair_runs)
                and all(row["reason"] != MISMATCH for row in rows)))
            and result["declaration"] == procedure.DECLARATION
            and result["caveat"] == procedure.CAVEAT
            and isinstance(warnings, list)
            and len(warnings) <= WARNINGS_MAX
            and all(_text(w, WARNING_MAX) and _unescaped(w) for w in warnings)
            and sum(map(len, warnings)) <= WARNINGS_TOTAL_MAX
            and _valid_files(result["files"], rid)
            and (len(prov["steps"]) == 1) == bool(ranked)
            and _plain_texts(result)
        )
        return bool(ok) and bool(json.dumps(result, allow_nan=False).encode("ascii"))
    # OverflowError: math.isfinite of an integer too large for a float, which JSON can hold.
    except (ValueError, TypeError, RecursionError, KeyError, AttributeError, OverflowError):
        return False


def _pairs_current(home: Path, result: dict) -> bool:
    """Every run a pair of the ranking names is found, with the recorded data checksum and table
    digests, and a pair held as a mismatch that names its runs still reads as one (_still)."""
    for entry in result["pair_runs"]:
        if entry["detection_run_id"] is not None and not _still(home, entry, result["min_ed_s"]):
            return False
    return True


def _listed_file(path: Path) -> bool:
    """A listed file is there when it is a file with at least one byte: every file of a ranking
    has some, so an empty one is a write that did not finish."""
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def is_current(result: dict, home: Path, now: datetime | None = None, check_age: bool = True) -> bool:
    """Every listed file is there and not empty, every pair's runs are as they were read, and
    (with ``check_age``) a ranking that rests on an archive answer is younger than the search
    cache. Last, its result.json must still be ``result``: a job that finds the ranking out of date
    removes that file before it makes the runs of its pairs again, so a reader that read the file
    just before can find those runs current."""
    if not all(_listed_file(home / name) for name in result["files"]):
        return False
    if check_age and result["archive_dependent"] and not _fresh(result["searched_at_oldest"], _now(now),
                                                                load_config().search_cache_days):
        return False
    if not _pairs_current(home, result):
        return False
    rid = result["provenance"]["run_id"]
    return store.read_json(store.run_dir(home, rid) / FILE_NAMES["result"]) == result


def _read_run(home: Path, rid: str, now: datetime | None, check_age: bool) -> dict | None:
    result = store.read_json(store.run_dir(home, rid) / FILE_NAMES["result"])
    if valid_result(result, rid) and is_current(result, home, now, check_age):
        return result
    return None


def find_run(home: Path, rid: str, now: datetime | None = None, check_age: bool = True) -> dict | None:
    """The finished ranking ``rid`` if it is valid and current (is_current, judged at ``now``, by
    default the time of the call); looked for once more under the swap lock when missing, as for
    the other tasks. ``check_age`` False leaves out only the age of its archive answers, for the
    job that made it (job_outcome)."""
    found = _read_run(home, rid, now, check_age)
    if found is None:
        with store.file_lock(store.swap_lock(home, rid), shared=True):
            found = _read_run(home, rid, now, check_age)
    return found
