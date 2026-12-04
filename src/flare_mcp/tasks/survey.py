"""survey_flares: the flares of every star-sector of a list of up to 1000 stars, from a detect_flares
run of each, in one table, with an optional QPP test of the largest flares of each.

Server side: ``prepare`` checks the request (it reads no archive and no file) and computes the
survey id and the job id. Worker side: ``roster`` resolves the names and finds the sectors of every
star, and ``pairs`` turns the roster into the star-sectors to run.

What a survey request has done so far is kept in its own record, survey/<survey id>/ in the data
folder, so that calling again with the same arguments goes on with what is left:

    roster.json    every target in input order (its TIC id once resolved) and every star once,
                   with the sectors the archive listed for it; written after every star
    rows.jsonl     one line per finished star-sector, and one per finished QPP test
    position.json  where the request's last job got to, for get_job

Each file is read with strict shape checks. A file, or a line, that fails them counts as absent:
that part of the work is done again, and it is never an error.
"""

import json
import math
import threading
from datetime import datetime, timezone
from pathlib import Path

from flare_mcp import qpp_procedure, store
from flare_mcp import survey_procedure as procedure
from flare_mcp.config import allowed_range, load_config
from flare_mcp.detectors import altaipony
from flare_mcp.executor import TaskError, set_stage
from flare_mcp.provenance import job_id, library_versions, survey_run_id
from flare_mcp.tasks import observations, rank
from flare_mcp.validation import (
    MAX_FLARE_NUMBER,
    MAX_TIC_DIGITS,
    InvalidInput,
    validate_cadence,
    validate_qpp_flares,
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

# The status of a row of rows.jsonl: measured, or why not. ROW_REASONS are the ranking's reasons,
# taken from rank.py so the texts stay the same, and the survey's own product-search reason. A
# "no SPOC light curve at this cadence" row comes from the roster alone (pairs()) and is never stored.
ROW_REASONS = (
    rank.SEVERAL, rank.BAD_NAME, rank.WRONG_STAR, rank.UNREADABLE, rank.DETECTION_FAILED, rank.MISMATCH,
    rank.NO_CADENCES, procedure.NO_PRODUCT,
)
ROW_STATUSES = (procedure.MEASURED, *ROW_REASONS)
# The verdict of a QPP test: test_qpp's, or the reason the light curve could not be read for it.
QPP_VERDICTS = (*qpp_procedure.VERDICTS, rank.UNREADABLE)

# ---- the record: survey/<survey id>/ ----

RECORD_FILES = {"roster": "roster.json", "rows": "rows.jsonl", "position": "position.json"}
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
# flag test_qpp warns with when the bump model of the reported window has a low fit probability.
QPP_OUTCOME_KEYS = (
    "ed_rec", "verdict", "period_s", "period_width_s", "low_fit_probability", "fits_failed", "qpp_run_id",
)
QPP_ENTRY_KEYS = ("flare", "tstart", "tstop", *QPP_OUTCOME_KEYS)
QPP_LINE_KEYS = ("kind", "tic_id", "sector", "flare", "tstart", "tstop", "data_checksum", "flares_sha256",
                 *QPP_OUTCOME_KEYS)

# Where the request's last job got to: the phase, how many of ``total`` are done (targets in the
# roster, star-sectors in the pairs), and the star (and star-sector) it works on or stopped at.
PHASES = ("roster", "pairs", "table")
_POSITION_KEYS = {"phase", "done", "total", "tic_id", "sector"}

# The small checks of the ranking's record, which the survey's record shares.
_count, _tic, _sector, _run_id, _time = rank._count, rank._tic, rank._sector, rank._run_id, rank._time
_CHECKSUM_RE, _SHA_RE = rank._CHECKSUM_RE, rank._SHA_RE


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
    )
    if not shape:
        return False
    if phase == "roster":  # one step per target, and no star-sector yet
        return total == len(params["targets"]) and sector is None
    # A job runs no more star-sectors than the configured limit, which is at most this.
    return total is None or total <= allowed_range("max_survey_pairs")[1]


def save_position(home: Path, params: dict, phase: str, done: int, total: int | None, tic: int | None,
                  sector: int | None) -> None:
    """Write where the job is, which get_job shows (progress)."""
    position = {"phase": phase, "done": done, "total": total, "tic_id": tic, "sector": sector}
    if not _valid_position(position, params):
        raise RuntimeError("the position does not have the shape progress expects")
    store.write_atomic(_path(home, params, "position"), position)


def progress(home: Path, params: dict) -> dict | None:
    """Where the request's jobs got to, from position.json: {phase, done, total, tic_id, sector}.
    In the roster, done and total count targets and tic_id is the star being resolved or searched
    (None while a name is resolved); in the pairs, they count star-sectors. None when there is no
    position that fits this request."""
    saved = store.read_json(_path(home, params, "position"))
    try:
        return dict(saved) if _valid_position(saved, params) else None
    except (TypeError, ValueError, KeyError, RecursionError):
        return None


# ---- rows.jsonl ----


def _valid_qpp_outcome(entry: dict) -> bool:
    period, width = entry["period_s"], entry["period_width_s"]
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
    the time of the call. Goes on from the request's roster.json when there is one of the right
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
    clock, timeout = _now(now), config.archive_timeout_s
    record = read_roster(home, params) or _new_roster(params)
    total = len(record["targets"])
    for index, entry in enumerate(record["targets"]):
        _target(home, params, record, index, entry, clock, timeout)
        if pair_count(params, record) > config.max_survey_pairs:
            raise TaskError("survey_too_many_pairs", "survey roster")
    save_position(home, params, "roster", total, total, None, None)
    return record


def _target(home: Path, params: dict, record: dict, index: int, entry: dict, clock: datetime,
            timeout: float) -> None:
    """Resolve one target and search its star, where the roster does not have them yet."""
    total, stars = len(record["targets"]), record["stars"]
    if entry["status"] == NOT_RESOLVED:
        return
    try:
        if entry["status"] == PENDING:
            save_position(home, params, "roster", index, total, None, None)
            try:
                tic = _archive(observations.resolve_tic, entry["target"], timeout)
            except observations.NameNotResolved:
                entry.update(status=NOT_RESOLVED, resolved_at=_stamp(clock))
                save_roster(home, params, record)
                return
            entry.update(tic_id=tic, status=RESOLVED, resolved_at=_stamp(clock))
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
        raise TaskError("survey_archive", "survey roster", type(exc).__name__) from exc
    rows, prov = found["observations"], found["provenance"]
    searched = prov["searched_at"] if _time(prov["searched_at"]) is not None else _stamp(clock)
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
