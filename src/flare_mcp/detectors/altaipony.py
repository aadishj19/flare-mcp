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

from flare_mcp import failures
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


class WrongStar(TaskError):
    """The file's header does not name the TIC id and sector the file was downloaded for."""

    def __init__(self):
        super().__init__("wrong_star", "lightkurve.read")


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


def machine_stopped(exc: BaseException) -> bool:
    """True if a failed read is the machine's failure (a full disk, no memory left), found
    anywhere in the chain of ``exc``, contexts included: then the file is not to blame."""
    return failures.machine_stop(exc, context=True)


def _bytes_readable(path: Path) -> None:
    """Read the whole file with a plain open. Any OSError propagates: lightkurve drops the cause of
    a disk error and raises its own error, while this read keeps the errno."""
    with open(path, "rb") as handle:
        while handle.read(1 << 20):
            pass


def _fits_opens(path: Path) -> None:
    """Open the file once with astropy and read its primary header, as lightkurve does first to
    tell the file type. A failure of the machine there (machine_stopped, say an ENOMEM from
    astropy's memory mapping) is raised: lightkurve catches an OSError from that open and later
    raises its own error without it, so a good file would look unreadable. Any other failure is
    left for lightkurve's own read to judge."""
    from astropy.io import fits

    try:
        with fits.open(path) as hdus:
            hdus[0].header
    except Exception as exc:
        if machine_stopped(exc):
            raise


# The read the two checks below make: no quality mask, so nothing about the file is left out.
_CHECK_READ = {"quality_bitmask": "none", "flux_column": FLUX_COLUMN}


def _names(lc: object, tic_id: int, sector: int) -> bool:
    """True if the header lightkurve read names this TIC id and sector (keys in any case)."""
    meta = {key.lower(): value for key, value in lc.meta.items()}
    return meta.get("ticid") == tic_id and meta.get("sector") == sector


def unreadable(path: Path) -> bool:
    """True if lightkurve cannot read the file at all, while its bytes can be read. A disk error
    while reading the bytes (OSError), and a read or an open by astropy (_fits_opens) that failed
    because the machine did (machine_stopped), are raised instead: neither says that the file is
    bad."""
    _bytes_readable(path)
    _fits_opens(path)
    try:
        _read(path, _CHECK_READ)
    except Unreadable as exc:
        if machine_stopped(exc):
            raise
        return True
    return False


def holds_other_star(path: Path, tic_id: int, sector: int) -> bool:
    """True if the file's header does not name this TIC id and sector, or lightkurve cannot read the
    file at all (it is no good either way). Raises as unreadable does when the disk or the machine
    failed."""
    _bytes_readable(path)
    _fits_opens(path)
    try:
        lc = _read(path, _CHECK_READ)
    except Unreadable as exc:
        if machine_stopped(exc):
            raise
        return True
    return not _names(lc, tic_id, sector)


def _read_defaults(arguments: dict) -> dict:
    # lightkurve.read(path, **kwargs) hands a SPOC light-curve file to this reader.
    from lightkurve.io.tess import read_tess_lightcurve

    return {"lightkurve.io.tess.read_tess_lightcurve": _defaults(read_tess_lightcurve, arguments)}


def prepare(path: Path, parameters: dict, expect: tuple[int, int] | None = None) -> tuple[object, list[dict]]:
    """Read and clean one light-curve file and convert it. Returns AltaiPony's FlareLightCurve,
    not yet detrended, and the record of every call made.

    With ``expect`` = (TIC id, sector), a file whose header names another star or sector raises
    WrongStar as soon as it is read, before anything is computed on it."""
    from altaipony.lcio import to_flare_lightcurve

    clean = parameters["clean"]
    read_args = {"quality_bitmask": clean["quality_bitmask"], "flux_column": clean["flux_column"]}
    set_stage("lightkurve.read")
    lc = _read(path, read_args)
    if expect is not None and not _names(lc, *expect):
        raise WrongStar()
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


def detect(path: Path, parameters: dict, expect: tuple[int, int] | None = None) -> tuple[object, list[dict]]:
    """Read, clean, detrend and search one light-curve file (prepare, then search). Returns
    AltaiPony's FlareLightCurve after find_flares and the record of every call made. ``expect``
    is passed on to prepare."""
    flc, steps = prepare(path, parameters, expect)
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


# ---- injection and recovery, for estimate_completeness ----

CLIPPED_STATS = "altaipony.utils.clipped_stats"
FLARE_MODEL = "altaipony.fakeflares.flare_model"
TEMPLATE_ED = "altaipony.fakeflares.template_equivalent_duration"
MATCH_FLARES = "altaipony.fakeflares.match_flares"
THREAD_LIMIT = "threadpoolctl.threadpool_limits"
CONF_INTERVAL = "astropy.stats.binom_conf_interval"


def _raw_flux(flc: object) -> object:
    """The raw flux of ``flc`` as float64, masked values as NaN. remove_nans has dropped the cadences
    without flux, so nothing is masked in practice; the mask is honored all the same."""
    import numpy as np

    flux = flc.flux
    values = np.asarray(getattr(flux, "unmasked", flux).value, dtype=float)
    return np.where(np.asarray(getattr(flux, "mask", False)), np.nan, values)


def flux_level(flc: object) -> float:
    """The flux level the synthetic flares are scaled by: the first value (the clipped median) that
    AltaiPony's clipped_stats returns for the raw flux. FlareLightCurve.find_iterative_median would
    be AltaiPony's own choice, but before detrending it raises a unit error on SPOC light curves."""
    from altaipony.utils import clipped_stats

    return float(clipped_stats(_raw_flux(flc))[0])


def inject(
    flc: object, flares: list[dict], level: float, periods: list, calls: list | None = None
) -> tuple[object, list[dict]]:
    """A deep copy of ``flc`` with the synthetic ``flares`` (each with peak_time in BTJD days,
    fwhm_d and ampl) added to its raw flux, and per flare its ed_inj_s and max_sampled.

    The flux added is the sum of AltaiPony's flare_model templates over the whole cleaned time grid
    times ``level``. The sum flux + templates x level is computed in float64 and cast back
    explicitly to the dtype lightkurve read (a SPOC file holds big-endian float32), then written
    into the copy's own flux column, the column FlareLightCurve.detrend reads; the unit, any mask,
    flux_err and ``flc`` itself are left as they are. ed_inj_s is AltaiPony's
    template_equivalent_duration over the continuous period of ``periods`` ((lo, hi) index pairs,
    hi exclusive) that holds the peak; max_sampled is the largest template value on the grid.
    ``calls``, when given, gets the calls as they are entered, so it holds them even on a raise."""
    import copy

    import numpy as np
    from altaipony.fakeflares import flare_model, template_equivalent_duration

    from flare_mcp.completeness_procedure import MODEL

    calls = [] if calls is None else calls
    time = np.asarray(flc.time.value, dtype=float)
    added = np.zeros(time.size)
    made = []
    for flare in flares:
        peak = flare["peak_time"]
        calls.append(FLARE_MODEL)
        template = np.asarray(flare_model(MODEL, time, peak, flare["fwhm_d"], flare["ampl"]), dtype=float)
        holding = [(lo, hi) for lo, hi in periods if time[lo] <= peak <= time[hi - 1]]
        if not holding:
            raise ValueError("the peak of a synthetic flare is outside every continuous period")
        lo, hi = holding[0]
        calls.append(TEMPLATE_ED)
        ed = template_equivalent_duration(time[lo:hi], template[lo:hi])
        made.append({"ed_inj_s": float(ed), "max_sampled": float(template.max())})
        added += template
    injected = copy.deepcopy(flc)
    column = injected["flux"]
    summed = _raw_flux(flc) + added * level
    # The data under the mask, in place: the column keeps its class, unit, dtype and mask.
    getattr(column, "unmasked", column).value[:] = summed.astype(column.dtype)
    return injected, made


def match(peak_times: list[float], flc: object) -> list[dict]:
    """AltaiPony's match_flares, unchanged, of the injected peak times against the flares found in
    ``flc``: per injected flare, in order, whether it was recovered and the matched detection's
    tstart, tstop, ed_rec and ampl_rec as plain values (None when missed)."""
    import pandas as pd
    from altaipony.fakeflares import match_flares

    matched, _ = match_flares(pd.DataFrame({"peak_time": [float(p) for p in peak_times]}), flc.flares)
    keys = ("tstart", "tstop", "ed_rec", "ampl_rec")
    return [
        {"recovered": bool(row["recovered"]), **{key: _plain(row[key]) for key in keys}}
        for row in matched.to_dict("records")
    ]


def injection_steps(made: set[str]) -> list[dict]:
    """The record of the injection calls actually entered: ``made`` holds the call names noted as
    they were entered (see inject's ``calls``), in the worker and in every pass. A call no pass
    reached is left out. Detrending and search are recorded by search() itself. The last entry is
    astropy's interval of the recovery table, which the worker notes when it computes one."""
    from altaipony.fakeflares import flare_model_mendoza2022
    from altaipony.utils import clipped_stats
    from astropy.stats import binom_conf_interval

    from flare_mcp.completeness_procedure import CONFIDENCE_LEVEL, INTERVAL, MODEL, PASS_THREADS

    steps = [
        {
            "step": ("limit the linear-algebra library to this many threads around each pass of detrending and "
                     "search (the pass without injections and each round's), then restore it"),
            "library": "threadpoolctl",
            "call": THREAD_LIMIT,
            "arguments": {"limits": PASS_THREADS},
            "defaults_in_effect": {},
        },
        {
            "step": "the flux level: the clipped median of the raw flux (float64, masked values as NaN)",
            "library": "altaipony",
            "call": CLIPPED_STATS,
            "arguments": {},
            "defaults_in_effect": {CLIPPED_STATS: _defaults(clipped_stats, ("a",))},
        },
        {
            "step": ("the template of each synthetic flare at the time stamps (BTJD days), with its drawn peak time, "
                     "FWHM in days and amplitude; the templates times the flux level are added to the raw flux of a "
                     "copy, which is then detrended and searched as in the steps above"),
            "library": "altaipony",
            "call": FLARE_MODEL,
            "arguments": {"model": MODEL},
            "defaults_in_effect": {
                "altaipony.fakeflares.flare_model_mendoza2022": _defaults(
                    flare_model_mendoza2022, ("t", "tpeak", "fwhm", "ampl")
                )
            },
        },
        {
            "step": "ed_inj_s: the template summed over the continuous period that holds the peak",
            "library": "altaipony",
            "call": TEMPLATE_ED,
            "arguments": {},
            "defaults_in_effect": {},
        },
        {
            "step": "match the injected peak times to the flares found in the same pass",
            "library": "altaipony",
            "call": MATCH_FLARES,
            "arguments": {},
            "defaults_in_effect": {},
        },
        {
            "step": "the interval of the fraction recovered in each cell with a scored injection",
            "library": "astropy",
            "call": CONF_INTERVAL,
            "arguments": {"confidence_level": CONFIDENCE_LEVEL, "interval": INTERVAL},
            "defaults_in_effect": {
                CONF_INTERVAL: _defaults(binom_conf_interval, ("k", "n", "confidence_level", "interval"))
            },
        },
    ]
    return [s for s in steps if s["call"] in made]
