"""Flare detection on one SPOC light curve with lightkurve and AltaiPony.

Every science step is one call into a published library: lightkurve reads the file and
applies the quality mask, lightkurve drops cadences without flux or flux uncertainty,
AltaiPony converts, detrends and finds the flares. This module only chooses the arguments,
makes the calls and records them (``steps``): the arguments passed and, read from the
library's own signatures at run time, the defaults in effect for the arguments not passed.
It does not touch the data between the calls. The flare table is AltaiPony's own, every
column and row in AltaiPony's order; it is only turned into plain Python numbers here.
"""

import inspect
import math
from pathlib import Path

from flare_mcp.config import detection_defaults
from flare_mcp.executor import TaskError, set_stage
from flare_mcp.validation import InvalidInput

FLUX_COLUMN = "pdcsap_flux"
# The TESS quality mask, as the integer that lightkurve 2.6.0 means by quality_bitmask="default"
# (TessQualityFlags.DEFAULT_BITMASK in lightkurve 2.6.0 = 17087: attitude tweak, safe mode,
# coarse point, earth point, argabrightening, desaturation, manual exclude, impulsive outlier
# and bad calibration). The Phase 0 detection settings were scored with "default" on
# lightkurve 2.6.0 at both cadences (docs/verification.md), so this is the mask that was scored.
# It is written as an integer because 2.6.0 changed what "default" means (175 before, without
# the impulsive-outlier and argabrightening bits) and a later version could change it again.
QUALITY_BITMASK = {120: 17087, 20: 17087}
# Columns LightCurve.remove_nans is called with, in this order.
NAN_COLUMNS = ("flux", "flux_err")
_FIND_KEYS = ("N1", "N2", "N3", "max_window", "minsep")
# Columns of AltaiPony's flare table that a result must have. AltaiPony's table can hold more;
# all of them are passed on. Times are BTJD, dur is in days, ampl_rec is relative to the
# iterative median, ed_rec and ed_rec_err are in seconds.
CORE_COLUMNS = ("tstart", "tstop", "dur", "ampl_rec", "ed_rec", "ed_rec_err", "istart", "istop", "cstart", "cstop")
N2_NOTE = (
    "At 20 s cadence max_window is set (60 cadences), and with a maximum window AltaiPony's window "
    "detector does not use N2. N2=2 is passed as in the scored settings, but it has no effect."
)


class Unreadable(TaskError):
    """lightkurve could not read the light-curve file."""

    def __init__(self, cls: str):
        super().__init__("library_failed", "lightkurve.read", cls)


def effective_parameters(cadence: int, n1: int | None = None, n2: int | None = None, n3: int | None = None) -> dict:
    """Every argument the library calls get, from the frozen defaults with the overrides applied."""
    defaults = detection_defaults(cadence)
    if n2 is not None and defaults["max_window"] is not None:
        raise InvalidInput(
            f"n2 cannot be set at {cadence} s cadence. There max_window is {defaults['max_window']}, and with a "
            "maximum window AltaiPony's window detector does not use N2, so another n2 would give a new run "
            "with the same flares."
        )
    for key, value in (("N1", n1), ("N2", n2), ("N3", n3)):
        if value is not None:
            defaults[key] = value
    clean = {"quality_bitmask": QUALITY_BITMASK[cadence], "flux_column": FLUX_COLUMN, "remove_nans": list(NAN_COLUMNS)}
    return {
        "clean": clean,
        "detrend": {"gp_bin_factor": defaults["gp_bin_factor"]},
        "find_flares": {key: defaults[key] for key in _FIND_KEYS},
    }


def _plain_default(value: object) -> object:
    if value is None or type(value) in (bool, int, str):
        return value
    if type(value) is float:
        return value if math.isfinite(value) else repr(value)
    if isinstance(value, (tuple, list)):
        return [_plain_default(v) for v in value]
    return repr(value)[:200]


def _defaults(function: object, passed: object = ()) -> dict:
    """The defaults of ``function`` for every parameter not in ``passed``, read from its signature."""
    return {
        name: _plain_default(p.default)
        for name, p in inspect.signature(function).parameters.items()
        if p.default is not inspect.Parameter.empty and name not in passed
    }


def _step(what: str, library: str, call: str, arguments: dict, out: int, defaults: dict, diagnostic=False) -> dict:
    return {
        "step": what,
        "library": library,
        "call": call,
        "arguments": arguments,
        "cadences_out": out,
        "defaults_in_effect": defaults,
        "diagnostic": diagnostic,
    }


def _read(path: Path, arguments: dict) -> object:
    import lightkurve as lk

    try:
        return lk.read(str(path), **arguments)
    except Exception as exc:  # library text can carry local paths, so only the class name is kept
        raise Unreadable(type(exc).__name__) from exc


def unreadable(path: Path) -> bool:
    """True if lightkurve cannot read the file at all."""
    try:
        _read(path, {"quality_bitmask": "none", "flux_column": FLUX_COLUMN})
    except Unreadable:
        return True
    return False


def _read_defaults(arguments: dict) -> dict:
    # lightkurve.read(path, **kwargs) hands a SPOC light-curve file to this reader.
    from lightkurve.io.tess import read_tess_lightcurve

    return {"lightkurve.io.tess.read_tess_lightcurve": _defaults(read_tess_lightcurve, arguments)}


def prepare(path: Path, parameters: dict) -> tuple[object, list[dict]]:
    """Read and clean one light-curve file and convert it. Returns AltaiPony's FlareLightCurve,
    not yet detrended, and the record of every call made."""
    from altaipony.lcio import to_flare_lightcurve

    clean = parameters["clean"]
    read_args = {"quality_bitmask": clean["quality_bitmask"], "flux_column": clean["flux_column"]}
    set_stage("lightkurve.read")
    lc = _read(path, read_args)
    what = "read the file and apply the quality mask"
    steps = [_step(what, "lightkurve", "lightkurve.read", read_args, len(lc), _read_defaults(read_args))]
    stage = "LightCurve.remove_nans"
    try:
        for column in clean["remove_nans"]:
            set_stage(stage)
            lc = lc.remove_nans(column=column)
            what = f"drop cadences where {column} is NaN"
            steps.append(_step(what, "lightkurve", stage, {"column": column}, len(lc), {}))
        stage = "altaipony.lcio.to_flare_lightcurve"
        set_stage(stage)
        flc = to_flare_lightcurve(lc)
        steps.append(_step("convert to an AltaiPony light curve", "altaipony", stage, {}, len(flc), {}))
    except Exception as exc:  # library text can carry local paths, so only the class name is kept
        raise TaskError("library_failed", stage, type(exc).__name__) from exc
    return flc, steps


def search(flc: object, parameters: dict) -> tuple[object, list[dict]]:
    """Detrend ``flc`` (AltaiPony does it in place) and search it for flares. Returns AltaiPony's
    FlareLightCurve after find_flares and the record of the two calls."""
    from altaipony import altai
    from altaipony.detrending import custom_detrending
    from altaipony.flarelc import FlareLightCurve

    detrend, find = parameters["detrend"], parameters["find_flares"]
    steps: list[dict] = []
    stage = "FlareLightCurve.detrend"
    try:
        set_stage(stage)
        flc.detrend(**detrend)
        # detrend() with no func calls custom_detrending at this AltaiPony commit.
        defaults = {
            "altaipony.flarelc.FlareLightCurve.detrend": _defaults(FlareLightCurve.detrend, detrend),
            "altaipony.detrending.custom_detrending": _defaults(custom_detrending, detrend),
        }
        steps.append(_step("detrend", "altaipony", stage, dict(detrend), len(flc), defaults))
        stage = "FlareLightCurve.find_flares"
        set_stage(stage)
        flc = flc.find_flares(**find)
        inner = _defaults(altai.find_flares_in_cont_obs_period, find)
        if find["max_window"] is not None:
            inner.pop("beta_window", None)  # then AltaiPony computes it from beta_window_days instead
        defaults = {
            "altaipony.flarelc.FlareLightCurve.find_flares": _defaults(FlareLightCurve.find_flares, find),
            "altaipony.altai.find_flares": _defaults(altai.find_flares, find),
            "altaipony.altai.find_flares_in_cont_obs_period": inner,
        }
        steps.append(_step("find flares", "altaipony", stage, dict(find), len(flc), defaults))
    except Exception as exc:  # library text can carry local paths, so only the class name is kept
        raise TaskError("library_failed", stage, type(exc).__name__) from exc
    return flc, steps


def detect(path: Path, parameters: dict) -> tuple[object, list[dict]]:
    """Read, clean, detrend and search one light-curve file (prepare, then search). Returns
    AltaiPony's FlareLightCurve after find_flares and the record of every call made."""
    flc, steps = prepare(path, parameters)
    flc, found = search(flc, parameters)
    return flc, steps + found


def read_unmasked(path: Path) -> tuple[object, dict]:
    """The same file with no quality mask, for the close-up plots that show the flags, and the
    record of that call. It does not feed the detection."""
    arguments = {"quality_bitmask": "none", "flux_column": FLUX_COLUMN}
    set_stage("lightkurve.read")
    lc = _read(path, arguments)
    what = "read the file again with no quality mask, for the close-up plots only"
    return lc, _step(what, "lightkurve", "lightkurve.read", arguments, len(lc), _read_defaults(arguments), True)


def _plain(value: object) -> int | float | bool | str | None:
    """A table cell as a plain Python value: astropy units and masks are taken off, the number
    itself is not changed. A masked or non-finite cell becomes None."""
    import numpy as np

    value = getattr(value, "value", value)
    if np.ma.is_masked(value) or bool(np.any(getattr(value, "mask", False))):  # numpy or astropy mask
        return None
    value = getattr(value, "unmasked", value)
    array = np.asarray(value)
    if array.dtype.kind in "iu":
        return int(array)
    if array.dtype.kind == "b":
        return bool(array)
    if array.dtype.kind == "f":
        number = float(array)
        return number if math.isfinite(number) else None
    return str(value)


def flare_table(flc: object) -> tuple[list[str], list[dict]]:
    """AltaiPony's flare table: its column names and one dict per flare, both in its order."""
    columns = [str(c) for c in flc.flares.columns]
    rows = [{c: _plain(v) for c, v in zip(columns, values)} for values in flc.flares.itertuples(index=False)]
    return columns, rows
