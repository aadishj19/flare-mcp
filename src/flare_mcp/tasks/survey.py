"""survey_flares: the flares of every star-sector of a list of up to 1000 stars, from a detect_flares
run of each, in one table, with an optional QPP test of the largest flares of each.

Server side: ``prepare`` checks the request (it reads no archive and no file) and computes the
survey id and the job id; ``find_run`` returns a finished survey that is still current; ``submit``
starts the job; ``job_outcome`` reports a job with its survey. Worker side: ``run`` holds the
survey's lock, resets a stored survey that is out of date, then ``roster`` resolves the names and
finds the sectors of every star, ``pairs`` turns the roster into the star-sectors to run, each one
without a finished row gets its detect_flares run (the run a direct request gives) and, when
qpp_flares is above 0, a test_qpp run of each of its largest flares, and the tables are written
from the rows.

What a survey request has done so far is kept in its own record, survey/<survey id>/ in the data
folder, so that calling again with the same arguments goes on with what is left:

    roster.json    every target in input order (its TIC id once resolved) and every star once,
                   with the sectors the archive listed for it; written after every star
    rows.jsonl     one line per finished star-sector, and one per finished QPP test
    position.json  where the request's last job got to, for get_job
    built.json     when tables were last built from this record (made_at) and whether they rest
                   on an archive answer, written with them

Each file is read with strict shape checks. A file, or a line, that fails them counts as absent:
that part of the work is done again, and it is never an error.
"""

import json
import math
import re
import threading
from datetime import datetime, timedelta, timezone
from itertools import groupby
from pathlib import Path

from flare_mcp import __version__, failures, qpp_procedure, rank_procedure, store
from flare_mcp import survey_procedure as procedure
from flare_mcp.config import Config, allowed_range, load_config
from flare_mcp.detectors import altaipony
from flare_mcp.executor import Executor, JobView, TaskError, read_job, set_stage
from flare_mcp.executor import submit as submit_job
from flare_mcp.provenance import job_id, library_versions, survey_run_id
from flare_mcp.tasks import flares, machine, observations, qpp, rank
from flare_mcp.validation import (
    MAX_FLARE_NUMBER,
    MAX_TIC_DIGITS,
    InvalidInput,
    validate_cadence,
    validate_qpp_flares,
    validate_run_id,
    validate_seeds,
    validate_sectors,
    validate_target,
    validate_targets,
)

TASK = "survey_flares"
_PARAM_KEYS = {
    "targets", "cadence", "sectors", "parameters", "qpp_flares", "seeds", "procedure", "qpp_procedure",
    "survey_run_id",
}
# A QPP test needs a 20 s light curve; the reason is the one test_qpp gives for a 2-minute run.
QPP_NEEDS_20S = (
    "qpp_flares above 0 needs cadence=20. At 2-minute cadence the shortest period AFINO can resolve is 240 s "
    "(twice the cadence), which leaves almost none of the periods its bump model searches (up to about 300 s). "
    "Pass cadence=20, or qpp_flares=0 for no QPP test."
)
# Wall time of one archive search of a star (find_observations, 11 to 12 s), a rough figure for
# expected_run_time_s, as rank.DETECTION_S is for a detection not stored yet.
SEARCH_S = 12

# The files of a finished survey, in runs/<survey id>/. survey_qpp.csv only when qpp_flares is
# above 0.
FILE_NAMES = {
    "sectors": "survey.csv",
    "stars": "survey_stars.csv",
    "qpp": "survey_qpp.csv",
    "provenance": "provenance.json",
    "result": "result.json",
}
RESULT_KEYS = {
    "summary", "counts", "stars", "qpp_candidates", "not_shown", "declaration", "caveat", "warnings", "files",
    "provenance", "made_at", "archive_dependent",
}
COUNT_KEYS = (
    "targets", "stars", "merged", "not_resolved", "stars_measured", "star_sectors", "measured", "not_measured",
    "flares", "short_detections", "qpp_tested", "qpp_candidates",
)
NOT_SHOWN_KEYS = ("stars", "qpp_candidates")
# The compact provenance of result.json: the number of targets, never their list (provenance.json
# has the full request).
_RESULT_PROV_KEYS = ("run_id", "targets", "cadence_s", "sectors", "qpp_flares", "seeds", "libraries",
                     "flare_mcp_version")
# provenance.json: the full request with every target, the settings, the libraries, the procedure
# texts, the oldest and newest archive answer, and the counts.
PROVENANCE_KEYS = (
    "run_id", "targets", "cadence_s", "sectors", "qpp_flares", "seeds", "parameters", "procedure", "qpp_procedure",
    "libraries", "flare_mcp_version", "declaration", "searched_at_oldest", "searched_at_newest", "counts",
)
# The rows result.json lists: the first STARS_SHOWN rows of survey_stars.csv, in input order, and
# at most QPP_SHOWN QPP candidates; not_shown counts the others.
STARS_SHOWN = 20
QPP_SHOWN = 10

# Bounds on the text of a stored survey, so that its reply can stay under 6000 characters. run()
# writes a summary of at most about 300 characters (1000 targets, 10000 star-sectors) and at most
# one warning of each kind, each a fixed sentence with its counts or a date: under 330 characters
# each and under 2000 together for the ten kinds there are.
SUMMARY_MAX = 400
WARNINGS_MAX = 10
WARNING_MAX = 400
WARNINGS_TOTAL_MAX = 2000
# The requested sectors are written as ranges ("1-13, 27"); longer than this, as their count and span.
SECTORS_TEXT_MAX = 80
_LIBRARIES_MAX = 40
_FILE_RE = re.compile(r"runs/([0-9a-f]{16})/([a-z_]+\.(?:csv|json))")

# The status of a row of rows.jsonl: measured, or why not. ROW_REASONS are the ranking's reasons,
# taken from rank.py so the texts stay the same, and the survey's own product-search reason. A
# "no SPOC light curve at this cadence" row comes from the roster alone (pairs()) and is never stored.
ROW_REASONS = (
    rank.SEVERAL, rank.BAD_NAME, rank.WRONG_STAR, rank.UNREADABLE, rank.DETECTION_FAILED, rank.MISMATCH,
    rank.NO_CADENCES, procedure.NO_PRODUCT,
)
ROW_STATUSES = (procedure.MEASURED, *ROW_REASONS)
# The status of a row of survey.csv, and of survey_stars.csv: a star with no measured sector has the
# reason of its first sector, or its own when it has none.
SECTOR_STATUSES = (*ROW_STATUSES, procedure.NO_LIGHT_CURVE)
STAR_STATUSES = (*SECTOR_STATUSES, procedure.NOT_RESOLVED, procedure.NOT_LISTED)

# What a failed detection means for the survey (_detection_cannot): a row with its reason, the
# archive (the job stops, and the same call goes on later), or the machine (machine.py).
_CANNOT_CODES = {
    "several_products": rank.SEVERAL, "bad_product_name": rank.BAD_NAME, "wrong_star": rank.WRONG_STAR,
    # The detection's own product search can disagree with the star search: in every mode a row.
    "no_product": procedure.NO_PRODUCT,
}
_ARCHIVE_CODES = ("search_failed", "download_failed", "download_incomplete")
# A star-sector whose search or download fails gets no row and the job goes on with the next one
# (run()). A star failed in a job when at least one of its star-sectors failed so. The count of stars
# failed in a row goes up by one at a star's first failed star-sector (its later ones add nothing),
# and is set back to zero only when every star-sector of a star that the job tried finished without
# such a failure; a star with a row for each of its star-sectors, so nothing tried, neither adds nor
# clears. When the count reaches this the job stops at once, so that an archive that is down costs
# at most the time-outs of the unfinished star-sectors of this many stars (each of a star's
# unfinished star-sectors is tried before the count moves on to the next star), not one per
# star-sector of the survey.
ARCHIVE_FAILURES_IN_A_ROW = 3
# The verdict of a QPP test: test_qpp's, or the reason the light curve could not be read for it.
QPP_VERDICTS = (*qpp_procedure.VERDICTS, procedure.QPP_UNREADABLE)
# test_qpp's error codes that mean the detection a QPP test was built from went or changed while the
# survey used it: the star-sector is then done once more from its detection (_pair).
_QPP_CHANGED_CODES = ("data_changed", "run_gone", "params_invalid")
# The stages at which afino.read raises library_failed: lightkurve could not read the file for the test.
_QPP_READ_STAGES = ("lightkurve.read", "LightCurve.remove_nans")

# ---- the record: survey/<survey id>/ ----

RECORD_FILES = {"roster": "roster.json", "rows": "rows.jsonl", "position": "position.json", "built": "built.json"}
# A target of the roster. A TIC id given as the target is resolved from the start, with no time. A
# name is pending until the resolver answers; then it keeps its TIC id (resolved) or has none (not
# resolved), with the time of the answer, also when the search of its star fails afterwards.
PENDING, RESOLVED, NOT_RESOLVED = "pending", "resolved", "not resolved"
# A star of the roster, once per TIC id. "searched": the archive listed the sectors; "no light curve
# listed": it listed none (an empty answer can also hide an archive problem, so it keeps its time);
# "not searched": exactly one sector is named, so the detection's own product search finds it.
SEARCHED, NOT_LISTED, NOT_SEARCHED = "searched", procedure.NOT_LISTED, "not searched"
_ROSTER_KEYS = {"survey_run_id", "targets", "stars"}
_TARGET_KEYS = {"target", "tic_id", "status", "resolved_at"}
_STAR_KEYS = {"status", "sectors", "searched_at", "skipped_rows"}

# One line of rows.jsonl per finished star-sector, and, when qpp_flares is above 0, one per finished
# QPP test (kind "qpp"), written as each test finishes. A row line has no "kind".
ROW_KEYS = (
    "tic_id", "sector", "status", "flares", "short_detections", "cadences", "largest_ed_s", "largest_amplitude",
    "detection_run_id", "data_checksum", "flares_sha256", "archive", "made_at", "qpp",
)
# The numbers of a measured row; a row that is not measured has None for each.
_ROW_NUMBERS = ("flares", "short_detections", "cadences", "largest_ed_s", "largest_amplitude")
_DETECTION_KEYS = ("detection_run_id", "data_checksum", "flares_sha256")
# The outcome of one QPP test, in a row's "qpp" list and in a "qpp" line. low_fit_probability is the
# flag test_qpp warns with when the bump model of the reported window has a low fit probability, and
# fits_failed the number of fits it records an error for (the fits qpp.has_failures looks at). A
# flare whose file could not be read for the test has the verdict QPP_UNREADABLE and no QPP run.
QPP_OUTCOME_KEYS = (
    "ed_rec", "verdict", "period_s", "period_width_s", "low_fit_probability", "fits_failed", "qpp_run_id",
)
QPP_ENTRY_KEYS = ("flare", "tstart", "tstop", *QPP_OUTCOME_KEYS)
QPP_LINE_KEYS = ("kind", "tic_id", "sector", "flare", "tstart", "tstop", "data_checksum", "flares_sha256",
                 *QPP_OUTCOME_KEYS)

# Where the request's last job got to: the phase, how many of ``total`` are done (targets in the
# roster, star-sectors in the pairs), the star (and star-sector) it works on or stopped at, and
# ``job``, the start stamp of the job that wrote it (_job_started; None outside a worker), so that
# get_job shows a position only for the job that wrote it.
PHASES = ("roster", "pairs", "table")
_POSITION_KEYS = {"phase", "done", "total", "tic_id", "sector", "job"}
# The start stamp of the job this process runs, which run() reads before anything else.
_job: list[float | None] = [None]
# When the record's tables were last built: their made_at and whether they rest on an archive
# answer (run()).
_BUILT_KEYS = {"made_at", "archive_dependent"}

# The small checks of the ranking's record, which the survey's record shares.
_count, _tic, _sector, _run_id, _time = rank._count, rank._tic, rank._sector, rank._run_id, rank._time
_text = rank._text
_CHECKSUM_RE, _SHA_RE = rank._CHECKSUM_RE, rank._SHA_RE


def expected_run_time_s(searches: int, detections: int, qpp_flares: int = 0, seeds: int | None = None,
                        workers: int = 1) -> float:
    """A rough upper estimate of a survey with ``searches`` star searches and ``detections``
    star-sectors whose detection is not stored yet: SEARCH_S each for the first and
    rank.DETECTION_S each for the second, and with ``qpp_flares`` above 0 that many QPP tests for
    each of those star-sectors, each qpp.expected_run_time_s(seeds, workers). It is an upper
    estimate for the tests too: a star-sector can have fewer flares. A star-sector whose detection
    is stored takes about a second. With one named sector there is no star search, and a name costs
    one resolution."""
    total = searches * SEARCH_S + detections * rank.DETECTION_S
    if qpp_flares:
        if seeds is None:
            raise ValueError("the seeds per window are needed for the time of the QPP tests")
        total += detections * qpp_flares * qpp.expected_run_time_s(seeds, workers)
    return total


# ---- the request ----


def build_params(targets: list[str], cadence: int, sectors: list[int] | None, qpp_flares: int,
                 seeds: int | None) -> dict:
    """The params of a request whose values are already checked. ``seeds`` is None when
    qpp_flares is 0, so that the seed setting does not change the id of a survey without QPP
    tests."""
    params = {
        "targets": targets,
        "cadence": cadence,
        "sectors": sectors,
        "parameters": altaipony.effective_parameters(cadence, None, None, None),
        "qpp_flares": qpp_flares,
        "seeds": seeds,
        "procedure": procedure.procedure(),
        "qpp_procedure": qpp_procedure.PROCEDURE,
    }
    params["survey_run_id"] = survey_run_id(**params)
    return params


def _pairs_limit(stars: int, sectors: list[int] | None, maximum: int) -> None:
    if sectors is not None and stars * len(sectors) > maximum:
        raise InvalidInput(
            f"{stars} stars times {len(sectors)} sectors are {stars * len(sectors)} star-sectors, more than the "
            f"{maximum} one survey may run (FLARE_MCP_MAX_SURVEY_PAIRS). Pass fewer stars or sectors."
        )


def _qpp_cadence(cadence: int, qpp_flares: int) -> None:
    if qpp_flares > 0 and cadence != int(qpp_procedure.CADENCE_S):
        raise InvalidInput(QPP_NEEDS_20S)


def prepare(targets: object, cadence: object, sectors: object, qpp_flares: object) -> dict:
    """Check the request and compute its ids. Reads no archive and no file."""
    config = load_config()
    stored = validate_targets(targets, config.max_survey_stars)
    cadence = validate_cadence(cadence)
    wanted = validate_sectors(sectors, config.max_survey_pairs)
    tested = validate_qpp_flares(qpp_flares, config.max_survey_qpp_flares)
    _qpp_cadence(cadence, tested)
    _pairs_limit(len(stored), wanted, config.max_survey_pairs)
    seeds = config.qpp_seeds_default if tested else None
    params = build_params(stored, cadence, wanted, tested, seeds)
    return {"params": params, "job_id": job_id(TASK, params, libraries=library_versions())}


def checked_params(params: object) -> dict:
    """The job's parameters, accepted only if they are exactly what prepare() builds, checked
    against the hard ranges of the settings and not the configured limits: those limit new
    requests, and a job made under higher ones stays readable."""
    try:
        if not isinstance(params, dict) or set(params) != _PARAM_KEYS:
            raise ValueError
        targets = validate_targets(params["targets"], int(allowed_range("max_survey_stars")[1]))
        cadence = validate_cadence(params["cadence"])
        pairs_max = int(allowed_range("max_survey_pairs")[1])
        sectors = validate_sectors(params["sectors"], pairs_max)
        _pairs_limit(len(targets), sectors, pairs_max)
        tested = validate_qpp_flares(params["qpp_flares"], int(allowed_range("max_survey_qpp_flares")[1]))
        _qpp_cadence(cadence, tested)
        seeds = params["seeds"]
        if tested:
            if validate_seeds(seeds, int(allowed_range("qpp_seeds_max")[1])) is None:
                raise ValueError
        elif seeds is not None:
            raise ValueError
        canonical = build_params(targets, cadence, sectors, tested, seeds)
        if json.dumps(params, sort_keys=True) != json.dumps(canonical, sort_keys=True):
            raise ValueError
    except (KeyError, TypeError, ValueError) as exc:  # InvalidInput is a ValueError
        raise TaskError("params_invalid", "params") from exc
    return params


def _one_sector(params: dict) -> bool:
    """True when exactly one sector is named: the star search is then skipped, and the detection's
    own product search finds the star-sector. With two or more, a search per star costs less than a
    product search for every named sector the star may not have."""
    return params["sectors"] is not None and len(params["sectors"]) == 1


# ---- server side ----


def submit(executor: Executor, config: Config, prepared: dict) -> JobView:
    rid = prepared["params"]["survey_run_id"]
    return submit_job(
        executor,
        config,
        TASK,
        prepared["job_id"],
        prepared["params"],
        done_is_stale=lambda: find_run(config.home, rid) is None,
    )


def job_params(home: Path, job: str) -> dict | None:
    """The checked parameters of a survey_flares job, or None."""
    payload = store.read_json(store.job_dir(home, job) / "params.json")
    if not isinstance(payload, dict) or payload.get("task") != TASK:
        return None
    try:
        return checked_params(payload.get("params"))
    except TaskError:
        return None


def params_problem(home: Path, job: str) -> str | None:
    """As qpp.params_problem. Always None: a survey needs no run made before it, so there is
    nothing to call before calling survey_flares again."""
    return None


def job_outcome(home: Path, job: str) -> tuple[JobView | None, dict | None, dict | None]:
    """(state, parameters, result) of a survey_flares job, as rank.job_outcome: a job whose survey
    is there and current counts as done, whatever its own status says. A job that is done itself
    gets its survey also when the survey is older than the search cache by now (with
    FLARE_MCP_SEARCH_CACHE_DAYS 0 it is at once), so the job that made a survey can always deliver
    it; a new survey_flares call still judges its age and starts the job again."""
    view = read_job(home, job)
    if view is None:
        return None, None, None
    params = job_params(home, job)
    result = find_run(home, params["survey_run_id"]) if params else None
    if result is None and params and view.state == "done":
        result = find_run(home, params["survey_run_id"], check_age=False)
    if result is not None:
        view = JobView("done", started_mono=view.started_mono)
    return view, params, result


def request_warnings(params: dict | None) -> list[str]:
    """None: a survey's warnings (names matched by position among them) are in its result."""
    return []


# ---- small checks ----


def _now(now: datetime | None) -> datetime:
    return now if now is not None else datetime.now(timezone.utc)


def _stamp(now: datetime) -> str:
    return now.isoformat(timespec="seconds")


def _finite(value: object) -> bool:
    """A finite float, as json gives back a float the survey wrote (an int is not one)."""
    return type(value) is float and math.isfinite(value)


def _path(home: Path, params: dict, name: str) -> Path:
    return store.survey_dir(home, params["survey_run_id"]) / RECORD_FILES[name]


# ---- roster.json ----


def _new_target(target: str) -> dict:
    parsed = validate_target(target)
    if isinstance(parsed, int):
        return {"target": target, "tic_id": parsed, "status": RESOLVED, "resolved_at": None}
    return {"target": target, "tic_id": None, "status": PENDING, "resolved_at": None}


def _pending_star() -> dict:
    return {"status": PENDING, "sectors": None, "searched_at": None, "skipped_rows": None}


def _new_roster(params: dict) -> dict:
    """A roster with nothing asked yet: every name pending, a star for every TIC id given."""
    targets = [_new_target(target) for target in params["targets"]]
    return {
        "survey_run_id": params["survey_run_id"],
        "targets": targets,
        "stars": {str(t["tic_id"]): _pending_star() for t in targets if t["tic_id"] is not None},
    }


def _valid_target(entry: object, target: str) -> bool:
    if not isinstance(entry, dict) or set(entry) != _TARGET_KEYS or entry["target"] != target:
        return False
    parsed = validate_target(target)
    tic, status, when = entry["tic_id"], entry["status"], entry["resolved_at"]
    if isinstance(parsed, int):
        return tic == parsed and status == RESOLVED and when is None
    if status == PENDING:
        return tic is None and when is None
    if status == RESOLVED:
        return _tic(tic) and _time(when) is not None
    return status == NOT_RESOLVED and tic is None and _time(when) is not None


def _valid_star(star: object, params: dict) -> bool:
    if not isinstance(star, dict) or set(star) != _STAR_KEYS:
        return False
    status, sectors, named = star["status"], star["sectors"], params["sectors"]
    if status == PENDING:
        return sectors is None and star["searched_at"] is None and star["skipped_rows"] is None
    if status == NOT_SEARCHED:
        return (_one_sector(params) and sectors == named and star["searched_at"] is None
                and star["skipped_rows"] is None)
    if _one_sector(params) or _time(star["searched_at"]) is None or not _count(star["skipped_rows"]):
        return False
    if status == NOT_LISTED:
        return sectors is None
    return (
        status == SEARCHED
        and isinstance(sectors, list)
        and all(_sector(s) for s in sectors)
        and all(a < b for a, b in zip(sectors, sectors[1:]))
        and (named is None or set(sectors) <= set(named))
    )


def _star_key(key: object) -> int | None:
    """The TIC id a key of "stars" stands for, written as str(tic) and nothing else, or None."""
    if not isinstance(key, str) or not key.isascii() or not key.isdigit() or len(key) > MAX_TIC_DIGITS:
        return None
    tic = int(key)
    return tic if _tic(tic) and str(tic) == key else None


def valid_roster(saved: object, params: dict) -> bool:
    """True if ``saved`` has exactly the shape roster() writes, for this request: the targets in
    input order, and a star for exactly the TIC ids the targets have so far."""
    try:
        if not isinstance(saved, dict) or set(saved) != _ROSTER_KEYS:
            return False
        targets, stars = saved["targets"], saved["stars"]
        if not (saved["survey_run_id"] == params["survey_run_id"] and isinstance(targets, list)
                and len(targets) == len(params["targets"]) and isinstance(stars, dict)):
            return False
        if not all(_valid_target(entry, target) for entry, target in zip(targets, params["targets"])):
            return False
        keys = [_star_key(key) for key in stars]
        return (
            None not in keys
            and set(keys) == {entry["tic_id"] for entry in targets if entry["tic_id"] is not None}
            and all(_valid_star(star, params) for star in stars.values())
        )
    except (TypeError, ValueError, KeyError, RecursionError):  # InvalidInput is a ValueError
        return False


def read_roster(home: Path, params: dict) -> dict | None:
    """The request's roster, or None when there is none of the right shape for it."""
    saved = store.read_json(_path(home, params, "roster"))
    return saved if valid_roster(saved, params) else None


def save_roster(home: Path, params: dict, roster: dict) -> None:
    """Write the roster, which must have the shape valid_roster() accepts."""
    if not valid_roster(roster, params):
        raise RuntimeError("the roster does not have the shape valid_roster expects")
    store.write_atomic(_path(home, params, "roster"), roster)


# ---- position.json ----


def _valid_position(position: object, params: dict) -> bool:
    if not isinstance(position, dict) or set(position) != _POSITION_KEYS:
        return False
    phase, done, total = position["phase"], position["done"], position["total"]
    tic, sector, named = position["tic_id"], position["sector"], params["sectors"]
    shape = (
        phase in PHASES
        and _count(done)
        and (total is None or (_count(total) and done <= total))
        and (tic is None or _tic(tic))
        and (sector is None or (_sector(sector) and tic is not None))
        and (sector is None or named is None or sector in named)
        and (position["job"] is None or _finite(position["job"]))
    )
    if not shape:
        return False
    if phase == "roster":  # one step per target, and no star-sector yet
        return total == len(params["targets"]) and sector is None
    # A job runs no more star-sectors than the configured limit, which is at most this.
    return total is None or total <= allowed_range("max_survey_pairs")[1]


def save_position(home: Path, params: dict, phase: str, done: int, total: int | None, tic: int | None,
                  sector: int | None) -> None:
    """Write where the job is, which get_job shows (progress), with the start stamp of this job."""
    position = {"phase": phase, "done": done, "total": total, "tic_id": tic, "sector": sector, "job": _job[0]}
    if not _valid_position(position, params):
        raise RuntimeError("the position does not have the shape progress expects")
    store.write_atomic(_path(home, params, "position"), position)


def _job_started(folder: Path) -> float | None:
    """The start stamp of the job that runs in the job folder ``folder``: started_mono of the
    status.json its worker writes there before the task starts (worker.py), which get_job reads as
    the job's started_mono. None when there is none, as for a survey run outside a worker."""
    status = store.read_json(folder / "status.json")
    stamp = status.get("started_mono") if isinstance(status, dict) else None
    return stamp if _finite(stamp) else None


def progress(home: Path, params: dict, started: float | None = None) -> dict | None:
    """Where the request's jobs got to, from position.json: {phase, done, total, tic_id, sector}.
    In the roster, done and total count targets and tic_id is the star being resolved or searched
    (None while a name is resolved); in the pairs, they count star-sectors. None when there is no
    position that fits this request, and with ``started`` (a job's started_mono) when the position
    was not written by that job: a job that stops before it writes one must not show an earlier
    job's."""
    saved = store.read_json(_path(home, params, "position"))
    try:
        if not _valid_position(saved, params) or (started is not None and saved["job"] != started):
            return None
        return {key: value for key, value in saved.items() if key != "job"}
    except (TypeError, ValueError, KeyError, RecursionError):
        return None


# ---- built.json ----


def read_built(home: Path, params: dict) -> dict | None:
    """When tables were last built from the request's record, {made_at, archive_dependent}, or None
    when no table was built from it since it was started or reset, or the file has the wrong
    shape. What each field decides is in run()."""
    saved = store.read_json(_path(home, params, "built"))
    if not (isinstance(saved, dict) and set(saved) == _BUILT_KEYS and type(saved["archive_dependent"]) is bool):
        return None
    return saved if _time(saved["made_at"]) is not None else None


# ---- rows.jsonl ----


def _valid_qpp_outcome(entry: dict) -> bool:
    period, width = entry["period_s"], entry["period_width_s"]
    if entry["verdict"] == procedure.QPP_UNREADABLE:  # no test was run: nothing but the flare's size
        return (_finite(entry["ed_rec"]) and period is None and width is None
                and entry["low_fit_probability"] is False and type(entry["fits_failed"]) is int
                and entry["fits_failed"] == 0 and entry["qpp_run_id"] is None)
    return (
        _finite(entry["ed_rec"])
        and entry["verdict"] in QPP_VERDICTS
        and (period is None or (_finite(period) and period > 0))
        and (width is None or (_finite(width) and width >= 0))
        and type(entry["low_fit_probability"]) is bool
        and _count(entry["fits_failed"])
        and _run_id(entry["qpp_run_id"])
    )


def _valid_flare_times(entry: dict) -> bool:
    return (
        type(entry["flare"]) is int
        and 1 <= entry["flare"] <= MAX_FLARE_NUMBER
        and _finite(entry["tstart"])
        and _finite(entry["tstop"])
        and entry["tstop"] >= entry["tstart"]
    )


def _valid_qpp_entry(entry: object) -> bool:
    return (isinstance(entry, dict) and set(entry) == set(QPP_ENTRY_KEYS) and _valid_flare_times(entry)
            and _valid_qpp_outcome(entry))


def _valid_detection(row: dict) -> bool:
    checksum, sha = row["data_checksum"], row["flares_sha256"]
    return (
        _run_id(row["detection_run_id"])
        and isinstance(checksum, str) and _CHECKSUM_RE.fullmatch(checksum) is not None
        and isinstance(sha, str) and _SHA_RE.fullmatch(sha) is not None
    )


def valid_row(row: object, params: dict) -> bool:
    """True if ``row`` is a row line of this request as the survey writes it (ROW_KEYS). A measured
    row has its numbers, its detection and at most qpp_flares QPP tests of distinct flares among its
    own. A row that is not measured has None for every number and no QPP test; it names its
    detection when there is one (always for no cadences left, possibly for a mismatch, else never).
    ``archive`` is true exactly when the row rests on an archive answer alone (no detection) or is
    a mismatch: those are tried again after the survey's archive answers are reset."""
    try:
        if not isinstance(row, dict) or set(row) != set(ROW_KEYS):
            return False
        status, numbers, tests = row["status"], [row[key] for key in _ROW_NUMBERS], row["qpp"]
        named = params["sectors"]
        if not (_tic(row["tic_id"]) and _sector(row["sector"]) and (named is None or row["sector"] in named)
                and status in ROW_STATUSES and _time(row["made_at"]) is not None and isinstance(tests, list)):
            return False
        detected = row["detection_run_id"] is not None
        if detected and not _valid_detection(row):
            return False
        if not detected and any(row[key] is not None for key in _DETECTION_KEYS):
            return False
        if type(row["archive"]) is not bool or row["archive"] != (not detected or status == rank.MISMATCH):
            return False
        if status != procedure.MEASURED:
            if status == rank.NO_CADENCES and not detected:
                return False
            if status not in (rank.NO_CADENCES, rank.MISMATCH) and detected:
                return False
            return all(value is None for value in numbers) and tests == []
        flares, short, cadences, ed, amplitude = numbers
        if not (detected and _count(flares) and _count(short) and short <= flares and _count(cadences)
                and cadences > 0):
            return False
        if not all(value is None or _finite(value) for value in (ed, amplitude)):
            return False
        if flares == 0 and (ed is not None or amplitude is not None):
            return False
        chosen = [entry["flare"] for entry in tests if _valid_qpp_entry(entry)]
        return (
            len(chosen) == len(tests)
            and len(tests) <= params["qpp_flares"]
            and len(set(chosen)) == len(chosen)
            and all(number <= flares for number in chosen)
        )
    except (TypeError, ValueError, KeyError, RecursionError):
        return False


def valid_qpp_line(line: object, params: dict) -> bool:
    """True if ``line`` is a "qpp" line of this request as the survey writes it (QPP_LINE_KEYS):
    the outcome of one QPP test, with the detection's checksums and the flare's row, start and stop
    it was made for. There are none in a survey without QPP tests."""
    try:
        return bool(
            isinstance(line, dict)
            and set(line) == set(QPP_LINE_KEYS)
            and line["kind"] == "qpp"
            and params["qpp_flares"] > 0
            and _tic(line["tic_id"])
            and _sector(line["sector"])
            and (params["sectors"] is None or line["sector"] in params["sectors"])
            and isinstance(line["data_checksum"], str) and _CHECKSUM_RE.fullmatch(line["data_checksum"]) is not None
            and isinstance(line["flares_sha256"], str) and _SHA_RE.fullmatch(line["flares_sha256"]) is not None
            and _valid_flare_times(line)
            and _valid_qpp_outcome(line)
        )
    except (TypeError, ValueError, KeyError, RecursionError):
        return False


def qpp_key(line: dict) -> tuple:
    """What a QPP line was made for: the star-sector, the flare's row, start and stop, and the
    detection's data checksum and flare table. A pair step reuses a line only when all of them
    match the detection it has just read."""
    return (line["tic_id"], line["sector"], line["flare"], line["tstart"], line["tstop"], line["data_checksum"],
            line["flares_sha256"])


def read_record(home: Path, params: dict) -> tuple[dict, dict]:
    """The finished work in rows.jsonl: {(tic, sector): row} and {qpp_key: QPP line}, each in the
    order of the file. A line that does not parse or has the wrong shape is skipped, and of two
    lines for the same pair (or the same QPP key) the first is kept: a later one can only come from
    a job that did not see the first. Which rows still count is decided by the roster (pairs())."""
    rows: dict[tuple, dict] = {}
    tests: dict[tuple, dict] = {}
    for text in store.read_lines(_path(home, params, "rows")):
        try:
            line = json.loads(text)
        except (ValueError, RecursionError):  # json.JSONDecodeError is a ValueError
            continue
        if isinstance(line, dict) and "kind" in line:
            if valid_qpp_line(line, params):
                tests.setdefault(qpp_key(line), line)
        elif valid_row(line, params):
            rows.setdefault((line["tic_id"], line["sector"]), line)
    return rows, tests


def _line(value: dict) -> str:
    return json.dumps(value, allow_nan=False)


def append_row(home: Path, params: dict, row: dict) -> None:
    """Add a finished star-sector to rows.jsonl. The row must have the shape valid_row() accepts."""
    if not valid_row(row, params):
        raise RuntimeError("the row does not have the shape valid_row expects")
    store.append_line(_path(home, params, "rows"), _line(row))


def append_qpp(home: Path, params: dict, line: dict) -> None:
    """Add a finished QPP test to rows.jsonl. The line must have the shape valid_qpp_line() accepts."""
    if not valid_qpp_line(line, params):
        raise RuntimeError("the QPP line does not have the shape valid_qpp_line expects")
    store.append_line(_path(home, params, "rows"), _line(line))


# ---- the roster ----


def _archive(call, argument: str, timeout: float):
    """``call(argument)`` in a daemon thread, waited for at most ``timeout`` seconds, as the
    ranking does it: the name resolver has no time limit of its own. A call that does not answer
    in time stops the job (survey_archive) and is left to end by itself."""
    box: dict = {}

    def target() -> None:
        try:
            box["value"] = call(argument)
        except BaseException as exc:  # handed to the job's own thread below
            box["error"] = exc

    thread = threading.Thread(target=target, daemon=True, name="survey_flares archive call")
    thread.start()
    thread.join(timeout)
    if thread.is_alive():
        raise TaskError("survey_archive", "survey roster", "TimeoutError")
    if "error" in box:
        raise box["error"]
    return box["value"]


def pair_count(params: dict, record: dict) -> int:
    """How many star-sectors the stars of the roster ``record`` found so far give (pairs(), both
    lists)."""
    named = params["sectors"]
    return sum(len(named) if named is not None else len(star["sectors"])
               for star in record["stars"].values() if star["status"] in (SEARCHED, NOT_SEARCHED))


def roster(home: Path, params: dict, now: datetime | None = None) -> dict:
    """Every target resolved (a name) and every star given its sectors at the cadence, and the
    roster returned. ``now`` stamps the answers of the name resolver (tests pass one); by default
    the time of each answer. Goes on from the request's roster.json when there is one of the right
    shape, so nothing that roster holds is asked of the archive again.

    Over the targets in input order: a pending name is resolved and its entry saved before
    anything else is asked; a target whose TIC id an earlier target has shares that star, which
    is searched once; a star not yet searched is searched with find_observations, unless exactly
    one sector is named (the detection's own product search then finds it). A name that is not
    resolved and a star the archive lists no light curve for are entries with their status and
    time, and the roster goes on. An archive that fails or does not answer stops the job
    (survey_archive); the next job goes on at that star. After every star the star-sectors found
    so far are counted, and more than FLARE_MCP_MAX_SURVEY_PAIRS stop the job at once."""
    set_stage("survey roster")
    config = load_config()
    timeout = config.archive_timeout_s
    record = read_roster(home, params) or _new_roster(params)
    total = len(record["targets"])
    for index, entry in enumerate(record["targets"]):
        _target(home, params, record, index, entry, now, timeout)
        if pair_count(params, record) > config.max_survey_pairs:
            raise TaskError("survey_too_many_pairs", "survey roster")
    save_position(home, params, "roster", total, total, None, None)
    return record


def _target(home: Path, params: dict, record: dict, index: int, entry: dict, now: datetime | None,
            timeout: float) -> None:
    """Resolve one target and search its star, where the roster does not have them yet. An answer
    is stamped with the clock read when it came (or ``now``)."""
    total, stars = len(record["targets"]), record["stars"]
    if entry["status"] == NOT_RESOLVED:
        return
    try:
        if entry["status"] == PENDING:
            save_position(home, params, "roster", index, total, None, None)
            try:
                tic = _archive(observations.resolve_tic, entry["target"], timeout)
            except observations.NameNotResolved:
                entry.update(status=NOT_RESOLVED, resolved_at=_stamp(_now(now)))
                save_roster(home, params, record)
                return
            entry.update(tic_id=tic, status=RESOLVED, resolved_at=_stamp(_now(now)))
            stars.setdefault(str(tic), _pending_star())  # an earlier target may have this star
            save_roster(home, params, record)
        tic = entry["tic_id"]
        star = stars[str(tic)]
        if star["status"] != PENDING:  # searched already, for this target or an earlier one
            return
        save_position(home, params, "roster", index, total, tic, None)
        if _one_sector(params):
            star.update(status=NOT_SEARCHED, sectors=list(params["sectors"]))
            save_roster(home, params, record)
            return
        found = _archive(observations.find_observations, f"TIC {tic}", timeout)
    except observations.ArchiveError as exc:
        raise _archive_failed(exc, "survey roster", type(exc).__name__, entry["tic_id"], None) from exc
    rows, prov = found["observations"], found["provenance"]
    searched = prov["searched_at"] if _time(prov["searched_at"]) is not None else _stamp(_now(now))
    if not rows:  # lightkurve turns some archive errors into an empty answer: its time is kept
        star.update(status=NOT_LISTED, searched_at=searched, skipped_rows=prov["skipped_rows"])
    else:
        named = params["sectors"]
        sectors = {r["sector"] for r in rows if r["analyzable"] and r["cadence_s"] == params["cadence"]}
        star.update(status=SEARCHED, sectors=sorted(s for s in sectors if named is None or s in named),
                    searched_at=searched, skipped_rows=prov["skipped_rows"])
    save_roster(home, params, record)


def pairs(params: dict, record: dict) -> tuple[list[tuple], list[tuple]]:
    """The star-sectors of the roster ``record``, each list sorted and each pair once: those to
    run, and those that are a "no SPOC light curve at this cadence" row made without any call (a
    named sector the roster does not list for its star, which only two or more named sectors give).
    A star with no light curve listed, or not searched yet, gives none."""
    named = params["sectors"]
    run, without = set(), set()
    for key, star in record["stars"].items():
        if star["status"] not in (SEARCHED, NOT_SEARCHED):
            continue
        listed = set(star["sectors"])
        for sector in named if named is not None else star["sectors"]:
            (run if sector in listed else without).add((int(key), sector))
    return sorted(run), sorted(without)


def star_targets(record: dict) -> tuple[dict, list[dict], list[tuple]]:
    """The stars of the roster ``record``: {tic: entry} of the first target of each TIC id, in input
    order, the names that were not resolved, and the merged targets as (target, first target, tic).
    A name not resolved yet is in none of them."""
    first: dict[int, dict] = {}
    unresolved, merged = [], []
    for entry in record["targets"]:
        if entry["status"] == NOT_RESOLVED:
            unresolved.append(entry)
        elif entry["status"] == PENDING:
            continue
        elif entry["tic_id"] in first:
            merged.append((entry["target"], first[entry["tic_id"]]["target"], entry["tic_id"]))
        else:
            first[entry["tic_id"]] = entry
    return first, unresolved, merged


def current_rows(home: Path, params: dict, to_run: list[tuple]) -> tuple[dict, dict]:
    """The finished rows of the star-sectors ``to_run`` (pairs()[0]), {(tic, sector): row}, and
    their finished QPP tests, {qpp_key: QPP line}. The roster decides which rows count: when
    rows.jsonl holds rows or QPP lines of star-sectors the roster no longer runs (after a refreshed
    roster lists other sectors), the file is rewritten without them, so a later job cannot take
    them up again. So it is, without the QPP lines of a finished star-sector that are not its row's
    tests (made for a detection that changed before the row was written): only a star-sector
    without a row can still use a QPP line."""
    rows, tests = read_record(home, params)
    wanted = set(to_run)
    kept = {pair: row for pair, row in rows.items() if pair in wanted}
    used = {(*pair, entry["flare"], entry["tstart"], entry["tstop"], row["data_checksum"], row["flares_sha256"])
            for pair, row in kept.items() for entry in row["qpp"]}
    kept_tests = {key: line for key, line in tests.items()
                  if (line["tic_id"], line["sector"]) in wanted
                  and ((line["tic_id"], line["sector"]) not in kept or key in used)}
    if len(kept) != len(rows) or len(kept_tests) != len(tests):
        store.replace_lines(_path(home, params, "rows"),
                            [_line(value) for value in [*kept.values(), *kept_tests.values()]])
    return kept, kept_tests


# ---- a stored survey that is out of date ----


def lock_path(home: Path, params: dict) -> Path:
    """The lock run() holds from before its first read of the record until it returns, so one
    worker at a time works on a survey. A request normally has one job, but an old worker can still
    be alive when a new one starts (its status could not be read, or it was exiting); the new one
    then waits here, within its own time limit."""
    return store.survey_dir(home, params["survey_run_id"]) / ".lock"


def reset_roster(home: Path, params: dict) -> None:
    """The first step of the reset of a stored survey that is out of date: the roster written anew
    with every star pending, so every star is searched again. A name that was resolved keeps its
    TIC id; a name that was not is pending again, so it is asked again. Done twice, it writes the
    same roster."""
    saved = read_roster(home, params)
    fresh = _new_roster(params)
    if saved is not None:
        for entry, old in zip(fresh["targets"], saved["targets"]):
            if entry["status"] == PENDING and old["status"] == RESOLVED:
                entry.update(old)
                fresh["stars"].setdefault(str(old["tic_id"]), _pending_star())
    save_roster(home, params, fresh)


def reset_rows(home: Path, params: dict) -> None:
    """The second step: rows.jsonl rewritten without its rows that rest on an archive answer alone
    or did not match their stored files (``archive``), which are then tried again. The measured
    rows and the QPP lines stay, and count again for the star-sectors the new roster still runs.
    Written through a temporary file and a rename (store.replace_lines), so a job killed in the
    middle leaves the old file. Done twice, it writes the same lines."""
    path = _path(home, params, "rows")
    if not path.is_file():
        return
    rows, tests = read_record(home, params)
    kept = [row for row in rows.values() if not row["archive"]]
    store.replace_lines(path, [_line(value) for value in [*kept, *tests.values()]])


def reset(home: Path, params: dict) -> None:
    """Reset a stored survey that is out of date (too old, or one of its files changed): the roster
    (reset_roster), then the rows (reset_rows), then its result.json discarded, and only then
    built.json removed, so that no table counts as built from the record any more. Each step can
    be done again; what a job killed between two of them leaves is in run()."""
    reset_roster(home, params)
    reset_rows(home, params)
    store.discard_run(home, params["survey_run_id"], FILE_NAMES["result"])
    _path(home, params, "built").unlink(missing_ok=True)


# ---- one star-sector ----


def _row(tic: int, sector: int, status: str, made_at: str, detection: dict | None = None,
         numbers: dict | None = None, tests: list[dict] | None = None) -> dict:
    """A row of rows.jsonl (ROW_KEYS): ``numbers`` (sector_numbers and cadences) and ``tests`` (its
    QPP tests, QPP_ENTRY_KEYS) only for a measured row, ``detection`` (rank.read_detection's keys
    run_id, data_checksum, sha256) when it names one."""
    row = dict.fromkeys(ROW_KEYS)
    row.update(tic_id=tic, sector=sector, status=status, made_at=made_at, qpp=tests or [],
               archive=detection is None or status == rank.MISMATCH)
    if detection is not None:
        row.update(detection_run_id=detection["run_id"], data_checksum=detection["data_checksum"],
                   flares_sha256=detection["sha256"])
    if numbers is not None:
        row.update({key: numbers[key] for key in _ROW_NUMBERS})
    return row


def _archive_failed(exc: BaseException, stage: str, cls: str | None, tic: int | None,
                    sector: int | None) -> TaskError:
    """The error that stops the job when a search, a download or the name resolver failed with
    ``exc``: survey_archive, unless a failure of the machine (a full disk, no memory left:
    failures.machine_exception) is among its causes. flares._fetch and observations wrap every
    exception of a download or a search, an OSError of the disk among them, so the machine is looked
    at first; then the job stops as for any failure of the machine (machine.stop), with the code and
    class of the exception that walk found (a connection error, itself an OSError, raised from a
    MemoryError is the MemoryError). The caller raises it from ``exc``."""
    error = TaskError("survey_archive", stage, cls)
    found = failures.machine_exception(exc)
    if found is None:
        return error
    error.__cause__ = exc
    # For the log line; the traceback machine.stop prints shows the whole chain.
    chain = [type(error).__name__, type(exc).__name__] + ([type(found).__name__] if found is not exc else [])
    return machine.stop(TASK, error, chain, found, tic, sector)


def _check_disk(home: Path) -> None:
    """disk_full when the data folder is at FLARE_MCP_MAX_DISK_GB: asked only before work that adds
    files (a detection or a QPP run not stored yet), so a stored one needs no walk over the folder."""
    try:
        store.check_disk(home, load_config().max_disk_gb)
    except store.DiskFull as exc:
        raise TaskError("disk_full", "survey pairs") from exc


def _detection_cannot(exc: TaskError, tic: int, sector: int) -> str:
    """The reason a failed detection gives the star-sector, or the error that stops the job, as
    rank._detection_cannot decides it (no_product is a row here in every mode)."""
    if exc.code in _ARCHIVE_CODES:
        raise _archive_failed(exc, exc.stage, exc.cls, tic, sector) from exc
    if exc.code in _CANNOT_CODES:
        return _CANNOT_CODES[exc.code]
    if exc.code == "library_failed":
        # A MemoryError or OSError anywhere in the chain is the machine, not the file or the
        # library, whatever the stage: lightkurve.read wraps every exception as Unreadable.
        chain, found = machine.failure(exc)
        if chain:
            raise machine.stop(TASK, exc, chain, found, tic, sector) from exc
        return rank.UNREADABLE if exc.stage == "lightkurve.read" else rank.DETECTION_FAILED
    raise exc


def _flare_times(row: dict) -> tuple[float, float]:
    """AltaiPony's tstart and tstop of a row of flares.csv, read as test_qpp reads them (float of
    the cell). A cell that is not a finite time, or a stop before the start, is a damaged table
    (rank.Mismatch), as for every other cell the survey reads."""
    try:
        tstart, tstop = float(row["tstart"]), float(row["tstop"])
    except (TypeError, ValueError) as exc:
        raise rank.Mismatch from exc
    if not (math.isfinite(tstart) and math.isfinite(tstop) and tstop >= tstart):
        raise rank.Mismatch
    return tstart, tstop


def _qpp_outcome(result: dict, qrid: str) -> dict:
    """The outcome fields of a finished test_qpp result as test_qpp reports them: its verdict, the
    period and width of its reported window (None where it reports none), the flag of its
    low-fit-probability warning, and the fits it records an error for. A period or width that
    test_qpp's result holds as a whole number (a JSON integer, which its checks accept) is written
    as a float, as the record keeps every number."""
    low = qpp_procedure.fit_probability_warning(result["windows"], result["reported_window"])
    period, width = result["period_s"], result["period_width_s"]
    return {
        "verdict": result["verdict"],
        "period_s": float(period) if type(period) is int else period,
        "period_width_s": float(width) if type(width) is int else width,
        "low_fit_probability": low is not None,
        "fits_failed": sum(1 for fit in result["fits"] if fit.get("error")),
        "qpp_run_id": qrid,
    }


def _qpp_test(home: Path, folder: Path, params: dict, tic: int, sector: int, did: str, flare: int,
              read: tuple) -> dict:
    """Row ``flare`` of detection ``did`` tested with test_qpp, the run a direct request with the
    survey's seeds gives: the outcome fields of its line (QPP_OUTCOME_KEYS but ed_rec). ``read`` is
    (tstart, tstop, data checksum) as the survey has just read them.

    rank.Changed when the detection went or changed under the survey: qpp.build_params refuses it,
    the times or data checksum it builds the test from are not ``read``, or qpp.run finds the run
    or its data changed. A library failure of the read is a failure of the machine, which stops the
    job, or else the verdict QPP_UNREADABLE without a QPP run. Every other exception (an OSError or
    MemoryError of a fit among them) goes through and stops the job. A QPP run that is not stored
    yet is made only while the data folder is under its limit (disk_full)."""
    try:
        qparams = qpp.build_params(home, did, flare, params["seeds"])
    except InvalidInput as exc:  # RunGone and DataChanged among them
        raise rank.Changed from exc
    if (qparams["tstart"], qparams["tstop"], qparams["data_checksum"]) != read:
        raise rank.Changed
    if qpp.find_run(home, qparams["qpp_run_id"]) is None:  # a QPP run to be made adds files
        _check_disk(home)
    try:
        result = qpp.run(qparams, folder)
    except TaskError as exc:
        set_stage("survey pairs")
        if exc.code in _QPP_CHANGED_CODES:
            raise rank.Changed from exc
        if exc.code != "library_failed" or exc.stage not in _QPP_READ_STAGES:
            raise
        # lightkurve.read wraps every exception, a MemoryError or OSError of the machine too.
        chain, found = machine.failure(exc)
        if chain:
            raise machine.stop(TASK, exc, chain, found, tic, sector) from exc
        return {"verdict": procedure.QPP_UNREADABLE, "period_s": None, "period_width_s": None,
                "low_fit_probability": False, "fits_failed": 0, "qpp_run_id": None}
    set_stage("survey pairs")
    return _qpp_outcome(result, qparams["qpp_run_id"])


def _qpp_tests(home: Path, folder: Path, params: dict, tic: int, sector: int, detection: dict, chosen: list[int],
               tests: dict) -> list[dict]:
    """The QPP tests of the flares ``chosen`` (procedure.largest) of a measured star-sector whose
    detection was just read (rank.read_detection), as the entries of its row (QPP_ENTRY_KEYS).

    A flare with a QPP line in ``tests`` made for this detection's data checksum and flare table and
    for this row, start and stop is taken from that line, also when some of its fits failed (a
    result qpp.find_run never reuses, so a job that keeps stopping would compute it again each
    time). Any other is tested (_qpp_test) and its line appended to the record at once and added to
    ``tests``, so a job that stops keeps every test it finished. rank.Changed, also when flares.csv
    is not the same file after the tests as before them: the row would mix two tables."""
    did, checksum, sha = detection["run_id"], detection["data_checksum"], detection["sha256"]
    entries = []
    for flare in chosen:
        row = detection["rows"][flare - 1]
        tstart, tstop = _flare_times(row)
        line = tests.get((tic, sector, flare, tstart, tstop, checksum, sha))
        if line is None:
            line = {"kind": "qpp", "tic_id": tic, "sector": sector, "flare": flare, "tstart": tstart,
                    "tstop": tstop, "data_checksum": checksum, "flares_sha256": sha,
                    "ed_rec": rank_procedure._number(row["ed_rec"], "ed_rec"),
                    **_qpp_test(home, folder, params, tic, sector, did, flare, (tstart, tstop, checksum))}
            append_qpp(home, params, line)
            tests[qpp_key(line)] = line
        entries.append({key: line[key] for key in QPP_ENTRY_KEYS})
    if rank._digest(store.run_dir(home, did) / flares.FILE_NAMES["flares"]) != sha:
        raise rank.Changed
    return entries


def _measure(home: Path, folder: Path, params: dict, tic: int, sector: int, now: datetime | None,
             tests: dict) -> dict:
    """Run (or find) the detection of one star-sector, the run a direct detect_flares request
    gives, read its flare table into a row and, when qpp_flares is above 0, test its largest flares
    for QPP (_qpp_tests, which reuses the finished tests in ``tests``). Any exception that is not a
    TaskError (an OSError of the disk, say) goes through and stops the job."""
    detection_params = flares.build_params(tic, sector, params["cadence"], params["parameters"])["params"]
    did = detection_params["run_id"]
    if flares.find_run(home, did) is None:  # a detection to be made adds files
        _check_disk(home)
    try:
        flares.run(detection_params, folder)
    except TaskError as exc:
        reason = _detection_cannot(exc, tic, sector)  # or raises what stops the job, with its own stage
        set_stage("survey pairs")
        return _row(tic, sector, reason, _stamp(_now(now)))
    set_stage("survey pairs")
    detection = rank.read_detection(home, did, None, procedure.FLARE_COLUMNS_READ)
    if detection["cadences"] <= 0:
        return _row(tic, sector, rank.NO_CADENCES, _stamp(_now(now)), detection)
    try:
        numbers = procedure.sector_numbers(detection["rows"])
        chosen = procedure.largest(detection["rows"], params["qpp_flares"])
    except ValueError as exc:  # a damaged cell
        raise rank.Mismatch from exc
    tested = _qpp_tests(home, folder, params, tic, sector, detection, chosen, tests) if chosen else []
    return _row(tic, sector, procedure.MEASURED, _stamp(_now(now)), detection,
                {**numbers, "cadences": detection["cadences"]}, tested)


def _mismatch(home: Path, params: dict, tic: int, sector: int, now: datetime | None) -> dict:
    """A star-sector whose flare table did not agree with its run twice (a damaged flares.csv, which
    no second read repairs): the ranking's MISMATCH row, without numbers. It names the detection
    when the run is there and its table can be hashed, so the table can be looked at."""
    did = flares.build_params(tic, sector, params["cadence"], params["parameters"])["params"]["run_id"]
    found = flares.find_run(home, did)
    sha = rank._digest(store.run_dir(home, did) / flares.FILE_NAMES["flares"]) if found is not None else None
    detection = None
    if sha is not None:
        detection = {"run_id": did, "data_checksum": found["provenance"]["data_checksum"], "sha256": sha}
    return _row(tic, sector, rank.MISMATCH, _stamp(_now(now)), detection)


def _pair(home: Path, folder: Path, params: dict, tic: int, sector: int, now: datetime | None,
          tests: dict) -> dict:
    """One star-sector, done once more from its detection when the detection went or changed while
    it was read or its flares were tested for QPP (a second time stops the job: survey_changed), and
    a MISMATCH row when its flare table does not agree with its run twice, so a damaged table cannot
    stop the survey for good."""
    for attempt in (0, 1):
        try:
            return _measure(home, folder, params, tic, sector, now, tests)
        except rank.Changed as exc:
            if attempt:
                raise TaskError("survey_changed", "survey pairs") from exc
        except rank.Mismatch:
            if attempt:
                return _mismatch(home, params, tic, sector, now)
    raise AssertionError("unreachable")


# ---- worker side ----


def run(params: dict, folder: Path, now: datetime | None = None) -> dict:
    """Worker task: survey the stars and write runs/<survey id>/. Returns the result. ``now`` is the
    clock the stored survey is judged by and the rows are stamped with (tests pass one); by default
    the time of each call.

    Under the survey's lock (lock_path) for the whole job: a stored survey that is current is
    returned without writing anything, and one that is not is reset (reset). So is a record whose
    tables were built (built.json) and are gone, when they would be too old by now; while they
    would still be current, they are built again from the record (with the made_at of the tables
    before them, below). Then the roster, which goes on from the record; the
    star-sectors without a finished row, each written to the record as it finishes; and the
    tables. A job that stops keeps every finished row, and the same request goes on from them.

    Every star-sector without a row is tried in every job. One whose search or download fails
    (survey_archive) gets no row and the job goes on with the next, the star's own later sectors
    among them, so that one that always fails cannot keep any other from being done. A star failed
    in this job when at least one of its star-sectors failed so. The count of stars failed in a row
    goes up by one at a star's first failed star-sector (its later ones add nothing), and is set
    back to zero only when every star-sector of a star that this job tried finished without such a
    failure: a star that finishes one sector and fails another does not clear it, and a star with
    a row for each of its star-sectors, so nothing tried, neither adds nor clears. When the count
    reaches ARCHIVE_FAILURES_IN_A_ROW the job stops at once (the archive is down). After the
    star-sectors, any such failure stops the job with survey_archive and the first star-sector
    that failed, which position.json names; no table is built.

    built.json, which this function owns, is {made_at, archive_dependent}: the made_at of the
    tables last built from the record and whether those tables rest on an archive answer. It is
    written when tables are built and removed only at the end of reset(). The rule has two parts.
    A job resets the record when result.json is there and is not current, or when built.json says
    archive_dependent and its made_at is older than the search cache. A job that builds tables
    stamps them with built.json's made_at when built.json is there and says archive_dependent, so
    that they go out of date when the tables before them would have, never later; otherwise (no
    built.json, or tables before them that rested on no archive answer) it stamps them now. So:

    - never built (no built.json, or one of another shape): no reset by age; the job goes on from
      the record and its tables are stamped now.
    - built and current: find_run returns the stored survey; nothing is written.
    - built and too old: reset, whether result.json is there or not.
    - result.json deleted while young, record untouched: no reset, nothing asked, the tables built
      again with the original made_at.
    - result.json deleted while young and the record changed too (a row deleted, or a job that
      added rows or searched again and stopped before its tables): the job adds what is missing
      and the tables keep the original made_at. A row made in this job then carries a later
      made_at than its table, and an archive answer asked in this job is judged by the older time,
      so the archive can be asked again sooner than needed, never later.
    - the tables before rested on no archive answer, and these do (a row now rests on the
      archive): there is no older time to keep, so they are stamped now.
    - killed in reset(): after reset_roster or reset_rows, result.json is there or made_at is too
      old, so the next job resets again. After the discard, built.json is there: when it is too
      old the next job resets again; when it is young (the reset was for a changed file), the
      roster has every star pending, so the next job asks the archive again before its tables,
      which keep the old made_at.
    - FLARE_MCP_SEARCH_CACHE_DAYS=0: every archive-dependent built.json is too old at once, but a
      job decides on a reset once, at its start, and the reset removes built.json, so it builds
      after one reset; job_outcome delivers its survey without judging the age.

    An unfinished survey is not judged by age: its archive answers stay while it is unfinished,
    however long that takes. When its oldest archive search is older than the search cache by the
    time its tables are built, the result says so in a warning (_old_answers)."""
    set_stage("params")
    params = checked_params(params)
    _job[0] = _job_started(folder)
    config = load_config()
    home, rid = config.home, params["survey_run_id"]
    with store.file_lock(lock_path(home, params)):
        existing = find_run(home, rid, now)
        if existing is not None:
            return existing
        built = read_built(home, params)
        too_old = built is not None and built["archive_dependent"] and not rank._fresh(
            built["made_at"], _now(now), config.search_cache_days)
        if (store.run_dir(home, rid) / FILE_NAMES["result"]).exists() or too_old:
            reset(home, params)
        # Nothing done by this job yet: the position recorded is an earlier job's until now.
        save_position(home, params, "roster", 0, len(params["targets"]), None, None)
        record = roster(home, params, now)
        to_run, _ = pairs(params, record)
        rows, tests = current_rows(home, params, to_run)
        set_stage("survey pairs")
        done = sum(1 for pair in to_run if pair in rows)
        failed, in_a_row = None, 0
        # The pairs are sorted by (tic, sector), so the star-sectors of a star come one after the other.
        for tic, star_pairs in groupby(to_run, key=lambda pair: pair[0]):
            tried, star_failed = [pair for pair in star_pairs if pair not in rows], False
            for _, sector in tried:
                save_position(home, params, "pairs", done, len(to_run), tic, sector)
                try:
                    # Its finished QPP tests are appended as they come, and the row after the last of them.
                    row = _pair(home, folder, params, tic, sector, now, tests)
                except TaskError as exc:
                    if exc.code != "survey_archive":
                        raise
                    set_stage("survey pairs")
                    failed = failed or (exc, tic, sector)
                    if not star_failed:  # a star counts once, at its first failed star-sector
                        star_failed, in_a_row = True, in_a_row + 1
                        if in_a_row >= ARCHIVE_FAILURES_IN_A_ROW:
                            break
                    continue
                append_row(home, params, row)
                rows[(tic, sector)] = row
                done += 1
            if in_a_row >= ARCHIVE_FAILURES_IN_A_ROW:
                break
            if tried and not star_failed:
                in_a_row = 0
        if failed is not None:
            exc, tic, sector = failed
            save_position(home, params, "pairs", done, len(to_run), tic, sector)
            raise exc
        set_stage("survey table")
        save_position(home, params, "table", done, len(to_run), None, None)
        built = read_built(home, params)
        made_at = built["made_at"] if built is not None and built["archive_dependent"] else _stamp(_now(now))
        # No current() for building_run: the survey's lock keeps every other job of this survey out.
        with store.building_run(home, rid) as (build, _):
            result = build_tables(build, params, record, rows, made_at, config.search_cache_days, _now(now))
            # Before the tables are put in place, so that tables are never there without it.
            store.write_atomic(_path(home, params, "built"),
                               {"made_at": made_at, "archive_dependent": result["archive_dependent"]})
        return result


# ---- the tables ----


def _sectors_text(sectors: list[int] | None) -> str:
    """The sectors asked for as ranges ("1-13, 27"), or their count and span when that is longer
    than SECTORS_TEXT_MAX."""
    if sectors is None:
        return "every sector with a SPOC light curve at the cadence"
    spans: list[list[int]] = []
    for sector in sectors:  # sorted and distinct, as prepare() stores them
        if spans and sector == spans[-1][1] + 1:
            spans[-1][1] = sector
        else:
            spans.append([sector, sector])
    text = ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in spans)
    if len(text) <= SECTORS_TEXT_MAX:
        return text
    return f"{len(sectors)} sectors from {sectors[0]} to {sectors[-1]} (provenance.json lists them)"


def _candidates(row: dict) -> int:
    """DECLARATION["qpp_candidates"]: the tested flares of a row with the verdict CANDIDATE only."""
    return sum(1 for entry in row["qpp"] if entry["verdict"] == qpp_procedure.CANDIDATE)


def _tested(row: dict) -> int:
    """DECLARATION["qpp_columns"]: the flares of a row with a test_qpp verdict, so not those whose
    file could not be read for the test."""
    return sum(1 for entry in row["qpp"] if entry["verdict"] != procedure.QPP_UNREADABLE)


def _sector_row(target: str, row: dict, cadence: int, tested: bool) -> dict:
    """A row of survey.csv (SURVEY_COLUMNS). A star-sector that is not measured has None, an empty
    cell, for every number."""
    measured = row["status"] == procedure.MEASURED
    days = rank_procedure.observing_days(row["cadences"], cadence) if measured else None
    out = {"target": target, **{key: row[key] for key in ("tic_id", "sector", "status", "flares", "short_detections")}}
    out.update(
        observing_days=days,
        flares_per_day=row["flares"] / days if measured else None,
        largest_ed_s=row["largest_ed_s"],
        largest_amplitude=row["largest_amplitude"],
        qpp_tested=_tested(row) if measured and tested else None,
        qpp_candidates=_candidates(row) if measured and tested else None,
        **{key: row[key] for key in ("detection_run_id", "data_checksum", "flares_sha256", "made_at")},
        cadences=row["cadences"],  # for the star's sums; not a column
        tests=row["qpp"],  # for survey_qpp.csv; not a column
    )
    return out


def _star_row(target: str, tic: int | None, also: list[str], sectors: list[dict], own: str, cadence: int,
              tested: bool) -> dict:
    """A row of survey_stars.csv (STAR_COLUMNS) from the star's rows of survey.csv: its numbers are
    sums over its measured sectors, empty when it has none. Its status is "measured" when it has
    one, else the reason of its first sector, else its own reason ``own``."""
    measured = [row for row in sectors if row["status"] == procedure.MEASURED]
    status = procedure.MEASURED if measured else (sectors[0]["status"] if sectors else own)
    flares_n = sum(row["flares"] for row in measured)
    days = rank_procedure.observing_days(sum(row["cadences"] for row in measured), cadence) if measured else None
    return {
        "target": target,
        "also_given_as": "; ".join(also) if also else None,
        "tic_id": tic,
        "status": status,
        "sectors_measured": len(measured),
        "sectors_not_measured": len(sectors) - len(measured),
        "flares": flares_n if measured else None,
        "observing_days": days,
        "flares_per_day": flares_n / days if measured else None,
        "qpp_tested": sum(row["qpp_tested"] for row in measured) if measured and tested else None,
        "qpp_candidates": sum(row["qpp_candidates"] for row in measured) if measured and tested else None,
    }


def _plural(n: int, noun: str) -> str:
    return rank._plural(n, noun)


def _warnings(record: dict, first: dict, unresolved: list, merged: list, sector_rows: list[dict]) -> list[str]:
    """One sentence per kind, with its count, never one per star: the reply stays short for any
    number of stars."""
    warnings = []
    names = [e for e in record["targets"] if e["status"] == RESOLVED and isinstance(validate_target(e["target"]), str)]
    if names:
        one = len(names) == 1
        warnings.append(
            f"{'One name was' if one else f'{len(names)} names were'} matched to a TIC id by position only, which "
            "for a cluster or a multiple system can be an arbitrary member (names in the declaration in "
            "provenance.json)."
        )
    if merged:
        one = len(merged) == 1
        warnings.append(
            f"{_plural(len(merged), 'target')} named a star already in the list and {'is' if one else 'are'} "
            "counted once, under the first target that named it (also_given_as in survey_stars.csv)."
        )
    if unresolved:
        one = len(unresolved) == 1
        warnings.append(
            f"{_plural(len(unresolved), 'name')} did not lead to one TIC star and {'has' if one else 'have'} no "
            f"star-sector ({procedure.NOT_RESOLVED} in survey_stars.csv)."
        )
    listed_none = [star for star in first if record["stars"][str(star)]["status"] == NOT_LISTED]
    if listed_none:
        warnings.append(
            f"The archive listed no light curve at all for {_plural(len(listed_none), 'star')} "
            f"({procedure.NOT_LISTED} in survey_stars.csv). An empty answer can also come from an archive problem; "
            "the archive is asked again once the survey is older than the search cache."
        )
    skipped = [record["stars"][str(tic)]["skipped_rows"] for tic in first]
    skipped = [n for n in skipped if n]
    if skipped:
        warnings.append(
            f"The archive answers for {_plural(len(skipped), 'star')} left out {_plural(sum(skipped), 'row')} whose "
            "sector, cadence or year was missing or not usable."
        )
    short = [row["short_detections"] for row in sector_rows if row["short_detections"]]
    if short:
        one = sum(short) == 1
        warnings.append(
            f"{_plural(sum(short), 'detection')} in {_plural(len(short), 'star-sector')} "
            f"{'spans' if one else 'span'} {procedure.SHORT_CADENCES} cadences or fewer (short_detections in "
            "survey.csv). A cosmic ray is an upward spike of one or two cadences, so a detection this short can be "
            "a cosmic ray or noise and not a flare; flares and flares_per_day include them."
        )
    not_measured = sum(1 for row in sector_rows if row["status"] != procedure.MEASURED)
    if not_measured:
        one = not_measured == 1
        warnings.append(
            f"{_plural(not_measured, 'star-sector')} could not be measured; the status column of survey.csv gives "
            f"the reason for {'it' if one else 'each'}."
        )
    tests = [entry for row in sector_rows for entry in row["tests"]]
    failed = [entry["fits_failed"] for entry in tests if entry["fits_failed"]]
    if failed:
        one = len(failed) == 1
        warnings.append(
            f"{_plural(len(failed), 'QPP test')} had AFINO fits that failed ({_plural(sum(failed), 'fit')}, "
            "fits_failed in survey_qpp.csv), which count as not passing. The survey does not compute "
            f"{'it' if one else 'them'} again; test_qpp on {'that flare' if one else 'one of those flares'} computes "
            "it again."
        )
    unread = sum(1 for entry in tests if entry["verdict"] == procedure.QPP_UNREADABLE)
    if unread:
        one = unread == 1
        warnings.append(
            f"For {_plural(unread, 'flare')} chosen for a QPP test the light-curve file could not be read, so "
            f"{'it was' if one else 'they were'} not tested; survey_qpp.csv gives {'it' if one else 'them'} that "
            f"reason as {'its' if one else 'their'} verdict."
        )
    return warnings


def _old_answers(oldest: str | None, archive_dependent: bool, cache_days: float, now: datetime) -> list[str]:
    """The warning of a survey whose oldest archive search (``oldest``: of the archive answers a
    reset asks again, so not a name's match to a TIC id, which a reset keeps and which can make
    provenance.json's searched_at_oldest older) is older than the search cache when its tables
    are built: an unfinished survey keeps its answers however long it takes (run()). None with no
    search cache or when the survey rests on no archive answer. A fixed sentence with a date (it
    states how old that search is, not how long the survey took), so its length is bounded."""
    when = _time(oldest)
    if not (archive_dependent and cache_days > 0 and when is not None
            and when <= now - timedelta(days=cache_days)):
        return []
    day = when.astimezone(timezone.utc).date().isoformat()
    return [
        f"The oldest archive search this survey rests on is from {day}, which is older than the search cache. "
        "Calling survey_flares again once the tables are older than the search cache asks the archive again."
    ]


def _archive_dependent(params: dict, rows: list[dict]) -> bool:
    """True when the survey rests on an archive answer that can change, so that it goes out of date
    with the search cache: a star search (all sectors, or two or more named), a name (resolved or
    not), or a row without a detection or that did not match its stored files (``archive``). A
    survey of TIC ids in one named sector whose rows all have their detection never does."""
    return (
        not _one_sector(params)
        or any(isinstance(validate_target(target), str) for target in params["targets"])
        or any(row["archive"] for row in rows)
    )


def build_tables(build: Path, params: dict, record: dict, rows: dict, made_at: str, cache_days: float = 0,
                 now: datetime | None = None) -> dict:
    """Write survey.csv, survey_stars.csv, survey_qpp.csv (when qpp_flares is above 0),
    provenance.json and result.json into ``build`` from the finished roster ``record`` and
    ``rows``, {(tic, sector): row} with a row for every star-sector pairs() runs, and return the
    result. Per-row data is only in the CSV files: result.json lists the first STARS_SHOWN star
    rows, the first QPP_SHOWN QPP candidates and counts, so both JSON files stay small at the most
    star-sectors a survey may run. ``cache_days`` (the search cache) and ``now`` (by default the
    time of the call) decide the warning of old archive answers (_old_answers)."""
    rid, cadence, tested = params["survey_run_id"], params["cadence"], params["qpp_flares"] > 0
    to_run, without = pairs(params, record)
    first, unresolved, merged = star_targets(record)
    per_star: dict[int, list[dict]] = {tic: [] for tic in first}
    for tic, sector in sorted([*to_run, *without]):
        if (tic, sector) in rows:
            row = rows[(tic, sector)]
        else:  # a named sector the roster does not list: no call was made for it
            row = _row(tic, sector, procedure.NO_LIGHT_CURVE, record["stars"][str(tic)]["searched_at"])
        per_star[tic].append(_sector_row(first[tic]["target"], row, cadence, tested))
    also: dict[int, list[str]] = {}
    for later, _, tic in merged:
        also.setdefault(tic, []).append(later)
    sector_rows, star_rows = [], []
    for entry in record["targets"]:  # input order; a merged target has no row of its own
        tic = entry["tic_id"]
        if entry["status"] == NOT_RESOLVED:
            star_rows.append(_star_row(entry["target"], None, [], [], procedure.NOT_RESOLVED, cadence, tested))
        elif tic in first and first[tic] is entry:
            listed_none = record["stars"][str(tic)]["status"] == NOT_LISTED
            own = procedure.NOT_LISTED if listed_none else procedure.NO_LIGHT_CURVE
            sector_rows += per_star[tic]
            star_rows.append(_star_row(entry["target"], tic, also.get(tic, []), per_star[tic], own, cadence, tested))

    set_stage("survey table")
    rank._write_csv(build / FILE_NAMES["sectors"], procedure.SURVEY_COLUMNS, sector_rows)
    rank._write_csv(build / FILE_NAMES["stars"], procedure.STAR_COLUMNS, star_rows)
    # One row per tested flare, in the order of survey.csv. Each value is test_qpp's as the survey
    # recorded it; an empty cell where it reports none.
    qpp_rows = [{"tic_id": row["tic_id"], "sector": row["sector"], **entry, "flares_sha256": row["flares_sha256"]}
                for row in sector_rows for entry in row["tests"]]
    names = [FILE_NAMES["sectors"], FILE_NAMES["stars"]]
    if tested:
        rank._write_csv(build / FILE_NAMES["qpp"], procedure.QPP_COLUMNS, qpp_rows)
        names.append(FILE_NAMES["qpp"])
    shown = [{key: row[key] for key in procedure.REPLY_QPP_COLUMNS}
             for row in qpp_rows if row["verdict"] == qpp_procedure.CANDIDATE][:QPP_SHOWN]

    measured = [row for row in sector_rows if row["status"] == procedure.MEASURED]
    counts = {
        "targets": len(params["targets"]),
        "stars": len(first),
        "merged": len(merged),
        "not_resolved": len(unresolved),
        "stars_measured": sum(1 for row in star_rows if row["status"] == procedure.MEASURED),
        "star_sectors": len(sector_rows),
        "measured": len(measured),
        "not_measured": len(sector_rows) - len(measured),
        "flares": sum(row["flares"] for row in measured),
        "short_detections": sum(row["short_detections"] for row in measured),
        "qpp_tested": sum(row["qpp_tested"] for row in measured) if tested else None,
        "qpp_candidates": sum(row["qpp_candidates"] for row in measured) if tested else None,
    }
    stored = [rows[pair] for pair in to_run]
    stamps = [entry["resolved_at"] for entry in record["targets"] if entry["resolved_at"] is not None]
    later = [star["searched_at"] for star in record["stars"].values() if star["searched_at"] is not None]
    later += [row["made_at"] for row in stored if row["detection_run_id"] is None]  # a product search's answer
    stamps += later
    # The archive answers a reset asks again: every one but a name's match to a TIC id, which
    # reset_roster keeps.
    searches = [entry["resolved_at"] for entry in record["targets"]
                if entry["status"] == NOT_RESOLVED and entry["resolved_at"] is not None] + later
    provenance = {
        "run_id": rid,
        "targets": params["targets"],
        "cadence_s": cadence,
        "sectors": params["sectors"],
        "qpp_flares": params["qpp_flares"],
        "seeds": params["seeds"],
        "parameters": params["parameters"],
        "procedure": params["procedure"],
        "qpp_procedure": params["qpp_procedure"],
        "libraries": library_versions(),
        "flare_mcp_version": __version__,
        "declaration": procedure.DECLARATION,
        "searched_at_oldest": min(stamps, key=rank._time) if stamps else None,
        "searched_at_newest": max(stamps, key=rank._time) if stamps else None,
        "counts": counts,
    }
    store.write_atomic(build / FILE_NAMES["provenance"], provenance)
    names.append(FILE_NAMES["provenance"])
    qpp_flares = params["qpp_flares"]
    archive_dependent = _archive_dependent(params, stored)
    result = {
        "summary": (
            f"survey_flares on {_plural(len(params['targets']), 'target')} ({_plural(len(first), 'star')}) at "
            f"{cadence} s: {_plural(len(sector_rows), 'star-sector')}, {len(measured)} measured and "
            f"{counts['not_measured']} not, with {_plural(counts['flares'], 'flare')} in the measured ones "
            f"({counts['short_detections']} of {procedure.SHORT_CADENCES} cadences or fewer). "
            + (f"{_plural(counts['qpp_tested'], 'flare')} tested for QPP, "
               f"{_plural(counts['qpp_candidates'], 'candidate')}. "
               if qpp_flares else "No QPP test was asked for. ")
            + f"Survey id {rid}."
        ),
        "counts": counts,
        "stars": [{key: row[key] for key in procedure.REPLY_STAR_COLUMNS} for row in star_rows[:STARS_SHOWN]],
        "qpp_candidates": shown,
        "not_shown": {"stars": max(0, len(star_rows) - STARS_SHOWN),
                      "qpp_candidates": (counts["qpp_candidates"] or 0) - len(shown)},
        "declaration": procedure.DECLARATION,
        "caveat": procedure.CAVEAT,
        "warnings": _warnings(record, first, unresolved, merged, sector_rows) + _old_answers(
            min(searches, key=rank._time) if searches else None, archive_dependent, cache_days, _now(now)),
        "files": {f"runs/{rid}/{name}": store.sha256_file(build / name) for name in names},
        "provenance": {
            "run_id": rid,
            "targets": len(params["targets"]),
            "cadence_s": cadence,
            "sectors": _sectors_text(params["sectors"]),
            "qpp_flares": qpp_flares,
            "seeds": params["seeds"],
            "libraries": provenance["libraries"],
            "flare_mcp_version": __version__,
        },
        "made_at": made_at,
        "archive_dependent": archive_dependent,
    }
    if not valid_result(result, rid):
        raise RuntimeError("the result does not have the shape valid_result expects")
    for name, value in ((FILE_NAMES["provenance"], provenance), (FILE_NAMES["result"], result)):
        # As write_atomic writes them; the store reads back nothing over its limit.
        if len(json.dumps(value, indent=1)) > store.MAX_JSON_BYTES:
            raise RuntimeError(f"{name} would be over the size the store reads back")
    store.write_atomic(build / FILE_NAMES["result"], result)
    return result


# ---- checking a stored survey ----


def _valid_counts(counts: object, qpp_flares: int) -> bool:
    if not isinstance(counts, dict) or tuple(counts) != COUNT_KEYS:
        return False
    tested, candidates = counts["qpp_tested"], counts["qpp_candidates"]
    if not all(_count(counts[key]) for key in COUNT_KEYS[:-2]):
        return False
    if qpp_flares:
        if not (_count(tested) and _count(candidates) and candidates <= tested
                and tested <= qpp_flares * counts["measured"]):
            return False
    elif (tested, candidates) != (None, None):
        return False
    return (
        1 <= counts["targets"] <= allowed_range("max_survey_stars")[1]
        and counts["targets"] == counts["stars"] + counts["merged"] + counts["not_resolved"]
        and counts["stars_measured"] <= counts["stars"]
        and counts["stars_measured"] <= counts["measured"]
        and counts["measured"] + counts["not_measured"] == counts["star_sectors"]
        and counts["star_sectors"] <= allowed_range("max_survey_pairs")[1]
        and counts["short_detections"] <= counts["flares"]
    )


def _valid_star_row(row: object, cadence: int, qpp_flares: int) -> bool:
    """A row of the result's stars (REPLY_STAR_COLUMNS) as build_tables writes it: a star's numbers
    when it has a measured sector, and then the rate exactly its flares over its observing days."""
    if not isinstance(row, dict) or tuple(row) != procedure.REPLY_STAR_COLUMNS:
        return False
    target, tic, status, measured = row["target"], row["tic_id"], row["status"], row["sectors_measured"]
    parsed = validate_target(target)  # a target as prepare() stores it; anything else raises InvalidInput
    if not (_count(measured) and status in STAR_STATUSES and (status == procedure.MEASURED) == (measured > 0)):
        return False
    if (tic is None) != (status == procedure.NOT_RESOLVED) or (tic is not None and not _tic(tic)):
        return False
    if (tic != parsed) if isinstance(parsed, int) else (parsed != target):
        return False
    numbers = (row["flares"], row["observing_days"], row["flares_per_day"], row["qpp_candidates"])
    if not measured:
        return all(value is None for value in numbers)
    flares_n, days, rate, candidates = numbers
    return (
        _count(flares_n)
        and rank._positive(days)
        and rank._cadences_of(days, cadence) is not None
        and type(rate) is float and rate == flares_n / days
        and (_count(candidates) if qpp_flares else candidates is None)
    )


def _valid_candidate(row: object) -> bool:
    """A row of the result's qpp_candidates (REPLY_QPP_COLUMNS) as build_tables writes it."""
    if not isinstance(row, dict) or tuple(row) != procedure.REPLY_QPP_COLUMNS:
        return False
    period, width = row["period_s"], row["period_width_s"]
    return (
        _tic(row["tic_id"])
        and _sector(row["sector"])
        and type(row["flare"]) is int and 1 <= row["flare"] <= MAX_FLARE_NUMBER
        and (period is None or (_finite(period) and period > 0))
        and (width is None or (_finite(width) and width >= 0))
        and type(row["low_fit_probability"]) is bool
        and _run_id(row["qpp_run_id"])
    )


def _valid_files(files: object, rid: str, qpp_flares: int) -> bool:
    """Every file of the survey but result.json, each with its sha256: survey_qpp.csv exactly when
    qpp_flares is above 0."""
    if not isinstance(files, dict):
        return False
    names = []
    for name, sha in files.items():
        match = _FILE_RE.fullmatch(name) if isinstance(name, str) else None
        if match is None or match.group(1) != rid or not (isinstance(sha, str) and _SHA_RE.fullmatch(sha)):
            return False
        names.append(match.group(2))
    keys = ("sectors", "stars", "qpp", "provenance") if qpp_flares else ("sectors", "stars", "provenance")
    return sorted(names) == sorted(FILE_NAMES[key] for key in keys)


def _valid_provenance(prov: object, rid: str) -> bool:
    """result.json's compact provenance: the number of targets, never their list."""
    if not isinstance(prov, dict) or tuple(prov) != _RESULT_PROV_KEYS:
        return False
    qpp_flares, seeds, libraries = prov["qpp_flares"], prov["seeds"], prov["libraries"]
    return (
        prov["run_id"] == rid
        and _count(prov["targets"]) and 1 <= prov["targets"] <= allowed_range("max_survey_stars")[1]
        and type(prov["cadence_s"]) is int and prov["cadence_s"] in rank_procedure.CADENCES
        and rank._text(prov["sectors"], SECTORS_TEXT_MAX)
        and type(qpp_flares) is int and 0 <= qpp_flares <= allowed_range("max_survey_qpp_flares")[1]
        and (qpp_flares == 0 or prov["cadence_s"] == int(qpp_procedure.CADENCE_S))
        and (seeds is None if qpp_flares == 0 else
             type(seeds) is int and 1 <= seeds <= allowed_range("qpp_seeds_max")[1])
        and isinstance(libraries, dict) and len(libraries) <= _LIBRARIES_MAX
        and all(flares._valid_library(name, entry) for name, entry in libraries.items())
        and rank._text(prov["flare_mcp_version"], 100)
    )


def valid_result(result: object, rid: str) -> bool:
    """True if ``result`` has exactly the shape run() writes, for survey ``rid``, with every text
    under its stated maximum and its numbers agreeing with each other. What it accepts, the reply
    can show."""
    try:
        validate_run_id(rid)
        if not isinstance(result, dict) or set(result) != RESULT_KEYS:
            return False
        prov, counts, stars, hidden = result["provenance"], result["counts"], result["stars"], result["not_shown"]
        warnings = result["warnings"]
        if not (_valid_provenance(prov, rid) and _valid_counts(counts, prov["qpp_flares"])):
            return False
        cadence, qpp_flares = prov["cadence_s"], prov["qpp_flares"]
        star_rows = counts["stars"] + counts["not_resolved"]
        if not (isinstance(stars, list) and all(_valid_star_row(row, cadence, qpp_flares) for row in stars)):
            return False
        if not (isinstance(hidden, dict) and tuple(hidden) == NOT_SHOWN_KEYS and all(map(_count, hidden.values()))):
            return False
        shown, candidates = result["qpp_candidates"], counts["qpp_candidates"] or 0
        if not (isinstance(shown, list) and all(_valid_candidate(row) for row in shown)):
            return False
        ok = (
            _text(result["summary"], SUMMARY_MAX) and rank._unescaped(result["summary"])
            and counts["targets"] == prov["targets"]
            and len(stars) == min(STARS_SHOWN, star_rows)
            and len({row["target"] for row in stars}) == len(stars)
            and hidden["stars"] == star_rows - len(stars)
            and len(shown) == min(QPP_SHOWN, candidates)
            and len({(row["tic_id"], row["sector"], row["flare"]) for row in shown}) == len(shown)
            and hidden["qpp_candidates"] == candidates - len(shown)
            and result["declaration"] == procedure.DECLARATION
            and result["caveat"] == procedure.CAVEAT
            and isinstance(warnings, list)
            and len(warnings) <= WARNINGS_MAX
            and all(_text(w, WARNING_MAX) and rank._unescaped(w) for w in warnings)
            and sum(map(len, warnings)) <= WARNINGS_TOTAL_MAX
            and _valid_files(result["files"], rid, qpp_flares)
            and _time(result["made_at"]) is not None
            and type(result["archive_dependent"]) is bool
            # A name that was not resolved is an archive answer (_archive_dependent).
            and (result["archive_dependent"] or counts["not_resolved"] == 0)
            and rank._plain_texts(result)
        )
        return bool(ok) and bool(json.dumps(result, allow_nan=False).encode("ascii"))
    # OverflowError: math.isfinite of an integer too large for a float, which JSON can hold.
    except (ValueError, TypeError, RecursionError, KeyError, AttributeError, OverflowError):
        return False


def is_current(result: dict, home: Path, now: datetime | None = None, check_age: bool = True) -> bool:
    """With ``check_age``, a survey that rests on an archive answer (archive_dependent) is younger
    than the search cache, counted from when its tables were made (made_at); every file it lists
    has the sha256 recorded for it; and last, its result.json must still be ``result``: a job that
    finds the survey out of date discards that file before it works on the survey again."""
    if check_age and result["archive_dependent"] and not rank._fresh(result["made_at"], _now(now),
                                                                    load_config().search_cache_days):
        return False
    if not all(rank._digest(home / name) == sha for name, sha in result["files"].items()):
        return False
    rid = result["provenance"]["run_id"]
    return store.read_json(store.run_dir(home, rid) / FILE_NAMES["result"]) == result


def _read_run(home: Path, rid: str, now: datetime | None, check_age: bool) -> dict | None:
    result = store.read_json(store.run_dir(home, rid) / FILE_NAMES["result"])
    if valid_result(result, rid) and is_current(result, home, now, check_age):
        return result
    return None


def find_run(home: Path, rid: str, now: datetime | None = None, check_age: bool = True) -> dict | None:
    """The finished survey ``rid`` if it is valid and current (is_current, judged at ``now``, by
    default the time of the call); looked for once more under the swap lock when missing, as for
    the other tasks. ``check_age`` False leaves out only its age, for the job that made it
    (job_outcome)."""
    found = _read_run(home, rid, now, check_age)
    if found is None:
        with store.file_lock(store.swap_lock(home, rid), shared=True):
            found = _read_run(home, rid, now, check_age)
    return found
