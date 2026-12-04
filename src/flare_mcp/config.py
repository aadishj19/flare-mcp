"""Limits, paths and frozen detection defaults.

Every limit can be overridden by an environment variable named ``FLARE_MCP_`` plus the
upper-case field name, for example ``FLARE_MCP_MAX_JOBS=4``. Values are plain ASCII numbers:
digits for whole-number limits, digits with an optional decimal point for the others. No
sign, exponent or underscore is accepted. A variable that is empty or only whitespace counts
as unset. The data folder is ``FLARE_MCP_HOME`` (default ``~/.flare-mcp``). The environment
is read each time ``load_config()`` is called, never at import time.
"""

import os
import re
from dataclasses import dataclass, fields
from pathlib import Path

from flare_mcp.validation import got, short_repr

ALTAIPONY_REPO = "https://github.com/ekaterinailin/AltaiPony"
ALTAIPONY_COMMIT = "7acd5af1210425cb935b359873f29d9303f65e4f"
AFINO_REPO = "https://github.com/aringlis/afino_release_version"
AFINO_COMMIT = "6aceac9518fc8056052807e666da9d0c8bebb010"

# Frozen in Phase 0 (docs/verification.md), keyed by cadence in seconds. gp_bin_factor goes to
# FlareLightCurve.detrend, the rest to FlareLightCurve.find_flares. Every value is written out,
# even where it equals AltaiPony's own default (minsep=3 at 2 minutes), so the record is complete.
# N3, minsep, max_window and gp_bin_factor count data points, not minutes.
_DETECTION_DEFAULTS = {
    120: {"gp_bin_factor": 10, "N1": 3, "N2": 2, "N3": 2, "max_window": None, "minsep": 3},
    20: {"gp_bin_factor": 10, "N1": 3, "N2": 2, "N3": 3, "max_window": 60, "minsep": 3},
}

_INTEGER_RE = re.compile(r"[0-9]+")
_DECIMAL_RE = re.compile(r"[0-9]+(?:\.[0-9]*)?|\.[0-9]+")


class ConfigError(ValueError):
    """An environment variable holds a value the server cannot use."""


def detection_defaults(cadence: int) -> dict:
    """A fresh copy of the frozen detection settings for a cadence of 20 or 120 seconds."""
    if type(cadence) is not int or cadence not in _DETECTION_DEFAULTS:  # type check first: [] is unhashable
        raise ValueError(f"no detection defaults for cadence {short_repr(cadence)}")
    return dict(_DETECTION_DEFAULTS[cadence])


def _default_worker_processes() -> int:
    return max(1, min(8, (os.cpu_count() or 2) // 2))


@dataclass(frozen=True)
class Config:
    home: Path
    inline_wait_s: float
    job_time_limit_s: float
    max_jobs: int
    worker_processes: int
    max_rank_stars: int
    max_rank_pairs: int
    max_survey_stars: int
    max_survey_pairs: int
    max_survey_qpp_flares: int
    injection_rounds_default: int
    injection_rounds_max: int
    qpp_seeds_default: int
    qpp_seeds_max: int
    max_disk_gb: float
    search_cache_days: float
    archive_timeout_s: float


# field name -> (type, default, lowest allowed, highest allowed)
_LIMITS: dict[str, tuple[type, float, float, float]] = {
    "inline_wait_s": (float, 20, 0, 600),
    "job_time_limit_s": (float, 60 * 60, 10, 7 * 24 * 3600),
    "max_jobs": (int, 2, 1, 64),
    "worker_processes": (int, _default_worker_processes(), 1, 256),
    "max_rank_stars": (int, 20, 1, 1000),
    "max_rank_pairs": (int, 60, 1, 10000),
    "max_survey_stars": (int, 1000, 1, 1000),
    # About twice what the default disk limit of 5 GB holds at 2-minute cadence: each star-sector
    # keeps its download (2 MB) and its detection run (about 2.5 MB, measured), so 5 GB holds about
    # 1000. A larger survey needs FLARE_MCP_MAX_DISK_GB raised as well.
    "max_survey_pairs": (int, 2000, 1, 10000),
    # The flares per star-sector a survey may test for QPP. The upper end also bounds the size of
    # a survey's record of finished work.
    "max_survey_qpp_flares": (int, 5, 0, 20),
    "injection_rounds_default": (int, 48, 1, 10000),
    "injection_rounds_max": (int, 100, 1, 10000),
    "qpp_seeds_default": (int, 5, 1, 100),
    "qpp_seeds_max": (int, 10, 1, 100),
    "max_disk_gb": (float, 5, 0.01, 100000),
    "search_cache_days": (float, 7, 0, 365),
    # One deadline for a whole find_observations call. The MAST name resolver sets no timeout
    # of its own, so a server that never answers would otherwise hold the call forever.
    "archive_timeout_s": (float, 120, 5, 3600),
}


def allowed_range(field: str) -> tuple[float, float]:
    """The lowest and highest value the setting ``field`` may ever take, whatever is configured."""
    _, _, low, high = _LIMITS[field]
    return low, high


def _env_name(field: str) -> str:
    return "FLARE_MCP_" + field.upper()


def _read_limit(field: str) -> int | float:
    kind, default, low, high = _LIMITS[field]
    raw = os.environ.get(_env_name(field))
    if raw is None or raw.strip() == "":
        return kind(default)
    text = raw.strip()
    pattern = _INTEGER_RE if kind is int else _DECIMAL_RE
    if not pattern.fullmatch(text):
        what = "a whole number written with the digits 0-9" if kind is int else "a plain decimal number"
        raise ConfigError(f"{_env_name(field)} must be {what}, {got(raw)}")
    try:
        value = kind(text)
    except ValueError:  # more digits than Python will convert, so far out of range anyway
        value = None
    if value is None or not low <= value <= high:
        raise ConfigError(f"{_env_name(field)} must be between {low:g} and {high:g}, {got(raw)}")
    return value


def _read_home() -> Path:
    raw = os.environ.get("FLARE_MCP_HOME", "").strip()
    try:
        if not raw:
            return Path.home() / ".flare-mcp"
        path = Path(raw).expanduser()
    except RuntimeError as exc:  # the home folder of the user cannot be determined
        # The value is a path by nature, so no message about it shows it.
        raise ConfigError(f"FLARE_MCP_HOME could not be expanded ({type(exc).__name__}).") from None
    if not path.is_absolute():
        raise ConfigError("FLARE_MCP_HOME must be an absolute path.")
    return path


def load_config() -> Config:
    """Build the configuration from the current environment."""
    values = {f.name: _read_limit(f.name) for f in fields(Config) if f.name != "home"}
    for name in ("injection_rounds", "qpp_seeds"):
        if values[f"{name}_default"] > values[f"{name}_max"]:
            raise ConfigError(
                f"{_env_name(name + '_default')} ({values[name + '_default']}) is larger than "
                f"{_env_name(name + '_max')} ({values[name + '_max']})"
            )
    return Config(home=_read_home(), **values)
