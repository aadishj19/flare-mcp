"""Checks on every value a tool accepts. Nothing here imports MCP.

Run and job ids become folder names, so they must match the generated format exactly.
Error messages never echo more than ECHO_LENGTH characters of what was given.
"""

import re

ID_LENGTH = 16  # hex characters of the sha256 digest kept in run and job ids
MAX_NAME_LENGTH = 40
MAX_RAW_TARGET_LENGTH = 100  # before whitespace is collapsed
MAX_TIC_DIGITS = 11  # TIC 8 ids run past ten digits, for example TIC 10005000540
MAX_SECTOR = 999
ECHO_LENGTH = 60
CADENCES_S = (20, 120)
MISSIONS = ("TESS",)
METHODS = ("altaipony",)

_TIC_RE = re.compile(r"TIC ?([0-9]+)", re.IGNORECASE | re.ASCII)
_NAME_RE = re.compile(r"[A-Za-z0-9 +.'\-]+")  # ' is the plain ASCII apostrophe, as in Barnard's Star
_ID_RE = re.compile(f"[0-9a-f]{{{ID_LENGTH}}}")


class InvalidInput(ValueError):
    """A tool argument failed validation. The message says what is accepted."""


def short_repr(value: object) -> str:
    """repr() cut to ECHO_LENGTH characters, for echoing user input in an error message."""
    try:
        text = repr(value)
    except Exception:  # e.g. an int of more than 4300 digits, or a list nested too deeply
        return f"a {type(value).__name__} that cannot be shown"
    return text if len(text) <= ECHO_LENGTH else text[: ECHO_LENGTH - 3] + "..."


def got(value: object) -> str:
    """'got <value>' for an error message, but never a value that looks like a file path (a
    pasted path can carry the user name) and never the contents of a list or a dict."""
    if isinstance(value, str) and any(c in value for c in "/\\~"):
        return "the value given looks like a file path and is not shown"
    if value is not None and type(value) not in (str, int, float, bool):
        return f"got a {type(value).__name__}"
    return f"got {short_repr(value)}"


def validate_target(target: object) -> int | str:
    """Return the TIC id as an int for ``TIC <digits>``, otherwise the cleaned star name."""
    if not isinstance(target, str):
        raise InvalidInput(f"target must be text, got {type(target).__name__}")
    if len(target) > MAX_RAW_TARGET_LENGTH:
        raise InvalidInput(f"target is longer than {MAX_RAW_TARGET_LENGTH} characters")
    cleaned = " ".join(target.split())
    if not cleaned:
        raise InvalidInput("target is empty. Give a TIC id such as 'TIC 441420236' or a star name.")
    tic = _TIC_RE.fullmatch(cleaned)
    if tic:
        digits = tic.group(1)
        if len(digits) > MAX_TIC_DIGITS or int(digits) == 0:
            raise InvalidInput(f"{short_repr(cleaned)} is not a valid TIC id")
        return int(digits)
    if cleaned[:3].lower() == "tic":
        # Near misses such as 'TIC-5' or 'TIC 5.0' would otherwise go to the resolver as a name.
        raise InvalidInput(f"target is not a TIC id as written ({got(cleaned)}). Write it as 'TIC 441420236'.")
    if len(cleaned) > MAX_NAME_LENGTH:
        raise InvalidInput(f"target name is longer than {MAX_NAME_LENGTH} characters")
    if not _NAME_RE.fullmatch(cleaned) or not any(c.isalnum() for c in cleaned):
        raise InvalidInput(
            f"target is not accepted ({got(target)}). Use 'TIC <digits>' or a star name made of "
            "letters, digits, spaces and + - . '"
        )
    return cleaned


def _plain_int(value: object, name: str) -> int:
    # bool is a subclass of int, so True would otherwise pass as 1.
    if isinstance(value, bool) or not isinstance(value, int):
        raise InvalidInput(f"{name} must be an integer, {got(value)}")
    return value


def validate_sector(sector: object) -> int:
    value = _plain_int(sector, "sector")
    if not 1 <= value <= MAX_SECTOR:
        raise InvalidInput(f"sector must be between 1 and {MAX_SECTOR}, got {short_repr(value)}")
    return value


def validate_cadence(cadence: object) -> int:
    value = _plain_int(cadence, "cadence")
    if value not in CADENCES_S:
        raise InvalidInput(f"cadence must be 20 or 120 (seconds), got {short_repr(value)}")
    return value


# Bounds for the optional detection thresholds of detect_flares (AltaiPony find_flares).
# N1 and N2 are in units of the noise: below 2 almost every noise point passes, above 10 only
# the very largest flares would. N3 counts consecutive data points: 1 would accept single-point
# spikes such as cosmic rays, and it cannot exceed max_window (60 at 20 s), so 30 is the ceiling.
THRESHOLD_BOUNDS = {"n1": (2, 10), "n2": (1, 10), "n3": (2, 30)}


def validate_threshold(value: object, name: str) -> int | None:
    """None (use the default) or an integer inside THRESHOLD_BOUNDS[name]."""
    if value is None:
        return None
    low, high = THRESHOLD_BOUNDS[name]
    number = _plain_int(value, name)
    if not low <= number <= high:
        raise InvalidInput(f"{name} must be between {low} and {high}, got {short_repr(number)}")
    return number


MAX_FLARE_NUMBER = 100_000  # far above the flares one sector can hold


def validate_flare_number(value: object) -> int:
    """A flare number: the 1-based row of a run's flares.csv."""
    number = _plain_int(value, "flare")
    if not 1 <= number <= MAX_FLARE_NUMBER:
        raise InvalidInput(f"flare must be a row number of the run's flare table, from 1, got {short_repr(number)}")
    return number


def validate_seeds(value: object, maximum: int) -> int | None:
    """None (use the default) or a number of seeds from 1 to ``maximum``."""
    if value is None:
        return None
    number = _plain_int(value, "seeds")
    if not 1 <= number <= maximum:
        raise InvalidInput(f"seeds must be between 1 and {maximum}, got {short_repr(number)}")
    return number


def validate_qpp_flares(value: object, maximum: int) -> int:
    """How many flares of each star-sector a survey tests for QPP: a whole number from 0 (none)
    to ``maximum``."""
    number = _plain_int(value, "qpp_flares")
    if not 0 <= number <= maximum:
        raise InvalidInput(f"qpp_flares must be between 0 and {maximum}, got {short_repr(number)}")
    return number


def validate_rounds(value: object, maximum: int) -> int | None:
    """None (use the default) or a number of injection rounds from 1 to ``maximum``."""
    if value is None:
        return None
    number = _plain_int(value, "rounds")
    if not 1 <= number <= maximum:
        raise InvalidInput(f"rounds must be between 1 and {maximum}, got {short_repr(number)}")
    return number


def stored_target(parsed: int | str) -> str:
    """The text a checked target is stored as: 'TIC 5' for a TIC id, the cleaned name otherwise.
    validate_target gives the same value back for it, so a stored target passes the same check."""
    return f"TIC {parsed}" if isinstance(parsed, int) else parsed


def validate_targets(value: object, maximum: int) -> list[str]:
    """A list of 1 to ``maximum`` targets, each checked as validate_target does and stored as
    stored_target gives it. The same star written twice ('TIC 05' and 'tic5') is refused."""
    if not isinstance(value, list):
        raise InvalidInput(f"targets must be a list of TIC ids or star names, {got(value)}")
    if not 1 <= len(value) <= maximum:
        raise InvalidInput(f"targets must hold 1 to {maximum} stars, got {len(value)}")
    stored: list[str] = []
    for item in value:
        text = stored_target(validate_target(item))
        if text in stored:
            raise InvalidInput(f"targets name {short_repr(text)} twice. Give each star once.")
        stored.append(text)
    return stored


MIN_ED_RANGE_S = (0.001, 1_000_000)


def validate_min_ed(value: object) -> float:
    """The flare size floor of a ranking: an equivalent duration in seconds, a plain finite number
    (not a boolean, not text) from 0.001 to 1,000,000, returned as a float."""
    low, high = MIN_ED_RANGE_S
    if type(value) not in (int, float):
        raise InvalidInput(f"min_ed must be a number of seconds, {got(value)}")
    # Compared before any conversion: a float cannot hold a very large integer, and nan fails both.
    if not (low <= value <= high):
        raise InvalidInput(f"min_ed must be between {low:g} and {high:g} seconds, got {short_repr(value)}")
    return float(value)


def validate_sectors(value: object, maximum: int) -> list[int] | None:
    """None (every sector the stars have at the cadence) or a list of 1 to ``maximum`` distinct
    sectors, each checked as validate_sector does, returned sorted."""
    if value is None:
        return None
    if not isinstance(value, list):
        raise InvalidInput(f"sectors must be a list of sector numbers or left out, {got(value)}")
    if not 1 <= len(value) <= maximum:
        raise InvalidInput(f"sectors must hold 1 to {maximum} sectors, got {len(value)}")
    numbers = [validate_sector(item) for item in value]
    if len(set(numbers)) != len(numbers):
        raise InvalidInput("sectors names a sector twice. Give each sector once.")
    return sorted(numbers)


def validate_mission(mission: object) -> str:
    if mission not in MISSIONS:
        raise InvalidInput(f"mission must be one of {', '.join(MISSIONS)}, got {short_repr(mission)}")
    return mission


def validate_method(method: object) -> str:
    if method not in METHODS:
        raise InvalidInput(f"method must be one of {', '.join(METHODS)}, {got(method)}")
    return method


def _validate_id(value: object, name: str) -> str:
    if not isinstance(value, str) or not _ID_RE.fullmatch(value):
        raise InvalidInput(f"{name} must be {ID_LENGTH} lowercase hex characters, {got(value)}")
    return value


def validate_run_id(run_id: object) -> str:
    return _validate_id(run_id, "run_id")


def validate_job_id(job_id: object) -> str:
    return _validate_id(job_id, "job_id")
