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
        raise InvalidInput(f"{short_repr(cleaned)} is not a TIC id as written. Write it as 'TIC 441420236'.")
    if len(cleaned) > MAX_NAME_LENGTH:
        raise InvalidInput(f"target name is longer than {MAX_NAME_LENGTH} characters")
    if not _NAME_RE.fullmatch(cleaned) or not any(c.isalnum() for c in cleaned):
        raise InvalidInput(
            f"target {short_repr(target)} is not accepted. Use 'TIC <digits>' or a star name made of "
            "letters, digits, spaces and + - . '"
        )
    return cleaned


def _plain_int(value: object, name: str) -> int:
    # bool is a subclass of int, so True would otherwise pass as 1.
    if isinstance(value, bool) or not isinstance(value, int):
        raise InvalidInput(f"{name} must be an integer, got {short_repr(value)}")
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


def validate_mission(mission: object) -> str:
    if mission not in MISSIONS:
        raise InvalidInput(f"mission must be one of {', '.join(MISSIONS)}, got {short_repr(mission)}")
    return mission


def validate_method(method: object) -> str:
    if method not in METHODS:
        raise InvalidInput(f"method must be one of {', '.join(METHODS)}, got {short_repr(method)}")
    return method


def _validate_id(value: object, name: str) -> str:
    if not isinstance(value, str) or not _ID_RE.fullmatch(value):
        raise InvalidInput(f"{name} must be {ID_LENGTH} lowercase hex characters, got {short_repr(value)}")
    return value


def validate_run_id(run_id: object) -> str:
    return _validate_id(run_id, "run_id")


def validate_job_id(job_id: object) -> str:
    return _validate_id(job_id, "job_id")
