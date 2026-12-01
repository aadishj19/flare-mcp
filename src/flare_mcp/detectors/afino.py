"""The library calls of test_qpp: lightkurve reads the light curve, AFINO fits the spectrum.

lightkurve reads the same SPOC file the detect_flares run used, with the quality bitmask
written out as an integer, and drops cadences without flux with its own remove_nans. Nothing is
detrended or normalized here: the raw PDCSAP flux of a window goes to AFINO, whose prep_series
does its own normalization and Hann taper. AFINO's main_analysis fits its three standard models
with its own default limits; it is called with the model name only, never through
analyse_series, which prints and writes into the home folder. Everything else test_qpp does
is declared in qpp_procedure.py.
"""

import inspect
import math
from pathlib import Path

from flare_mcp.executor import TaskError, set_stage

# lightkurve's TESS "default" quality bitmask in versions 2.0 to 2.5 (attitude tweak, safe
# mode, coarse point, earth point, desaturation, manual exclude). The published QPP periods
# reproduce only with this mask (docs/verification.md), so it is set explicitly.
QUALITY_BITMASK = 175
FLUX_COLUMN = "pdcsap_flux"
# AFINO's models 0, 1 and 2, fitted in this order after one numpy.random.seed call.
MODELS = ("pow_const", "pow_const_gauss", "bpow_const")
PARAM_NAMES = {
    "pow_const": ["ln_amplitude", "index", "ln_background"],
    "pow_const_gauss": ["ln_amplitude", "index", "ln_background", "ln_bump_amplitude", "bump_center_ln_f",
                        "bump_width_ln_f"],
    "bpow_const": ["ln_amplitude", "index_below_break", "break_frequency_hz", "index_above_break",
                   "ln_background"],
}
# AFINO's limits at the pinned commit, as written in afino_model_fitting (go_plaw, go_gauss and
# go_bpow). main_analysis is called without overwrite_gauss_bounds, so these are the limits in
# effect. They are used only to say which parameters ended on a limit; a test checks them
# against AFINO's source.
LIMITS = {
    "pow_const": [(-10.0, 10.0), (-1.0, 6.0), (-20.0, 10.0)],
    "pow_const_gauss": [(-10.0, 10.0), (-1.0, 6.0), (-20.0, 10.0), (-16.0, 5.0), (-5.7, -1.5), (0.05, 0.25)],
    "bpow_const": [(None, None), (1.0, 9.0), (0.0033, 0.25), (1.0, 9.0), (None, None)],
}


def _finite(value: object) -> float | None:
    number = float(value)
    return number if math.isfinite(number) else None


def _defaults(function: object, passed: object = ()) -> dict:
    out = {}
    for name, p in inspect.signature(function).parameters.items():
        if p.default is inspect.Parameter.empty or name in passed:
            continue
        default = p.default
        out[name] = default if default is None or type(default) in (bool, int, float, str) else repr(default)
    return out


def read(path: Path) -> tuple[object, list[dict]]:
    """The light curve as lightkurve reads it with bitmask 175 and without NaN flux, and the
    record of the calls."""
    import lightkurve as lk
    from lightkurve.io.tess import read_tess_lightcurve

    arguments = {"quality_bitmask": QUALITY_BITMASK, "flux_column": FLUX_COLUMN}
    set_stage("lightkurve.read")
    try:
        lc = lk.read(str(path), **arguments)
    except Exception as exc:  # library text can carry local paths, so only the class name is kept
        raise TaskError("library_failed", "lightkurve.read", type(exc).__name__) from exc
    steps = [
        {
            "step": "read the file and apply the quality mask",
            "library": "lightkurve",
            "call": "lightkurve.read",
            "arguments": arguments,
            "cadences_out": len(lc),
            "defaults_in_effect": {
                "lightkurve.io.tess.read_tess_lightcurve": _defaults(read_tess_lightcurve, arguments)
            },
        }
    ]
    set_stage("LightCurve.remove_nans")
    try:
        lc = lc.remove_nans(column="flux")
    except Exception as exc:
        raise TaskError("library_failed", "LightCurve.remove_nans", type(exc).__name__) from exc
    steps.append(
        {
            "step": "drop cadences where flux is NaN",
            "library": "lightkurve",
            "call": "LightCurve.remove_nans",
            "arguments": {"column": "flux"},
            "cadences_out": len(lc),
            "defaults_in_effect": {},
        }
    )
    return lc, steps


MAIN_ANALYSIS = "afino.afino_main_analysis3.main_analysis"


def fit_steps(threads: int, made: set[str]) -> list[dict]:
    """The record of the calls the fits actually made: ``made`` holds the calls fit() noted (see
    its ``record``), from every fit, the failed ones included. A call no fit reached is left out,
    and main_analysis lists only the models some fit entered."""
    from afino import afino_main_analysis3 as analysis
    from afino import afino_series as series

    steps = [
        {
            "step": "limit the linear-algebra library to this many threads for the whole fit, then restore it",
            "library": "threadpoolctl",
            "call": "threadpoolctl.threadpool_limits",
            "arguments": {"limits": threads},
            "defaults_in_effect": {},
        },
        {
            "step": ("wrap the window (times in seconds from its first cadence; the raw PDCSAP flux as lightkurve "
                     "read it, its dtype and byte order included)"),
            "library": "afino",
            "call": "afino.afino_series.AfinoSeries",
            "arguments": {},
            "defaults_in_effect": {"afino.afino_series.AfinoSeries": _defaults(series.AfinoSeries.__init__)},
        },
        {
            "step": "AFINO's own preparation: (flux - mean) / mean times a Hann window, then the spectrum",
            "library": "afino",
            "call": "afino.afino_series.prep_series",
            "arguments": {},
            "defaults_in_effect": {},
        },
        {
            "step": "seed AFINO's random starting guesses",
            "library": "numpy",
            "call": "numpy.random.seed",
            "arguments": {"seed": "the seed of the fit"},
            "defaults_in_effect": {},
        },
        {
            "step": "fit each model (model 0, 1 and 2 in this order)",
            "library": "afino",
            "call": MAIN_ANALYSIS,
            "arguments": {"model": [m for m in MODELS if f"{MAIN_ANALYSIS}:{m}" in made]},
            "defaults_in_effect": {MAIN_ANALYSIS: _defaults(analysis.main_analysis, ("model",))},
        },
    ]
    return [s for s in steps if s["call"] in made or (s["call"] == MAIN_ANALYSIS and s["arguments"]["model"])]


def thread_pools() -> list[dict]:
    """The thread pools of the native libraries loaded in this process (OpenBLAS here) and their
    thread counts, as threadpoolctl reports them, without file paths."""
    from threadpoolctl import threadpool_info

    keys = ("user_api", "internal_api", "prefix", "version", "num_threads")
    return [{key: pool.get(key) for key in keys} for pool in threadpool_info()]


def fit(times_s: object, flux: object, seed: int, *, threads: int, record: dict | None = None) -> dict:
    """AFINO's three models fitted to one window with one seed: BIC, reduced chi-squared, the
    probability of a reduced chi-squared this large or larger (AFINO's key 'probability'),
    parameters and the range of frequencies fitted, all as AFINO returns them. The raw flux goes
    into AfinoSeries exactly as given (the caller passes it as lightkurve read it, dtype and byte
    order included); prep_series then does AFINO's own arithmetic on it, and main_analysis gets
    AFINO's prepared series.

    The whole fit runs with the linear-algebra libraries limited to ``threads`` threads
    (threadpoolctl, in this process, at call time), and the previous limits come back when it
    ends. ``thread_pools`` records the pools as they were at the end of the fit, so a library
    loaded during it and left unlimited would show.

    ``record``, when given, is filled as the fit goes, so it holds what happened even if the fit
    raises: "calls", the calls entered in order (main_analysis as main_analysis:<model>), and
    "flux_in", the dtype and sha256 of the raw flux bytes at the moment they enter AfinoSeries."""
    import hashlib

    import numpy as np
    from afino import afino_main_analysis3 as analysis
    from afino import afino_series as series
    from threadpoolctl import threadpool_limits

    record = {} if record is None else record
    calls = record.setdefault("calls", [])
    with threadpool_limits(limits=threads):
        calls.append("threadpoolctl.threadpool_limits")
        raw = np.asarray(flux)  # no conversion: the array itself when it is one
        record["flux_in"] = {
            "dtype": raw.dtype.str,
            "sha256": hashlib.sha256(np.ascontiguousarray(raw).tobytes()).hexdigest(),
        }
        calls.append("afino.afino_series.AfinoSeries")
        wrapped = series.AfinoSeries(np.asarray(times_s, dtype=float), flux)
        calls.append("afino.afino_series.prep_series")
        prepared = series.prep_series(wrapped)
        calls.append("numpy.random.seed")
        np.random.seed(seed)
        models = {}
        frequencies = None
        for model in MODELS:
            calls.append(f"{MAIN_ANALYSIS}:{model}")
            result = analysis.main_analysis(prepared, model=model)
            frequencies = np.asarray(result["frequencies"], dtype=float)
            models[model] = {
                "bic": _finite(result["BIC"]),
                "rchi2": _finite(result["rchi2"]),
                "probability": _finite(result["probability"]),
                "params": [_finite(v) for v in result["params"]],
            }
        pools = thread_pools()
    return {
        "seed": seed,
        "models": models,
        "f_min_hz": float(frequencies.min()),
        "f_max_hz": float(frequencies.max()),
        "n_frequencies": int(frequencies.size),
        "thread_pools": pools,
        "calls": list(calls),
        "flux_in": record["flux_in"],
    }


def spectrum(times_s: object, flux: object, models: dict) -> dict:
    """AFINO's prepared spectrum of one window and its three fitted models, for the plots. The
    flux goes in exactly as fit() passes it, so the plotted spectrum is the one fitted."""
    import numpy as np
    from afino import afino_series as series
    from afino import afino_spectral_models as spectral

    prepared = series.prep_series(series.AfinoSeries(np.asarray(times_s, dtype=float), flux))
    f = np.asarray(prepared.PowerSpectrum.frequencies.positive, dtype=float)
    return {
        "frequency_hz": f,
        "power": np.asarray(prepared.PowerSpectrum.Npower, dtype=float),
        "pow_const": spectral.pow_const(models["pow_const"]["params"], f),
        "pow_const_gauss": spectral.pow_const_gauss(models["pow_const_gauss"]["params"], f),
        "bpow_const": spectral.bpow_const(models["bpow_const"]["params"], f),
    }
