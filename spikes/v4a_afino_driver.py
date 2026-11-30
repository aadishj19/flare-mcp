"""Spike v4a: can we drive AFINO (v1.0) from Python without it writing files?

Question: can we call AFINO's model fits directly, seeded and file-free, and get
a plain JSON-serialisable result for models 0, 1 and 2?

AFINO's own entry point `afino_start.analyse_series` prints, writes a JSON save
into ~/afino_repository/saves/ (via `afino_utils.save_afino_results`) and a PDF
into ~/afino_repository/plots/ (via `create_generic_summary_plot`), and returns
nothing. So we skip it and `afino_model_comparison.model_comparison`, and call
the layer underneath them ourselves:

    AfinoSeries(times, flux)                    # afino_series
    prep_series(ts)                             # afino_series
    model_string_from_id(id)                    # afino_utils (pure lookup)
    main_analysis(ts, model=..., overwrite_gauss_bounds=...)  # afino_main_analysis3

`main_analysis` does not print or write anything (checked in the source).

Run:
    cd <repo root> && HOME=$(mktemp -d) MPLBACKEND=Agg \
        spikes/.envs/master312/bin/python -W ignore spikes/v4a_afino_driver.py
"""

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

# Importing afino.afino_series imports matplotlib.pyplot, and matplotlib's import
# writes its font cache to ~/.cache/matplotlib and creates ~/.config/matplotlib.
# That is a matplotlib side effect, not AFINO code, but it still lands in HOME.
# MPLCONFIGDIR is matplotlib's documented setting for where those go, so we point
# it at a throwaway temp folder (outside HOME) before AFINO is imported.
# No AFINO code is patched.
_MPL_TMP = tempfile.mkdtemp(prefix="v4a_mplconfig_")
os.environ["MPLCONFIGDIR"] = _MPL_TMP

import numpy as np  # noqa: E402

from afino.afino_main_analysis3 import main_analysis  # noqa: E402
from afino.afino_series import AfinoSeries, prep_series  # noqa: E402
from afino.afino_utils import model_string_from_id  # noqa: E402

HOME = Path.home()
HOME_ENTRIES_AT_START = sorted(p.name for p in HOME.iterdir())

OUT_PATH = Path(__file__).resolve().parent / "out" / "v4a_afino_driver.json"

# Copied from afino_model_fitting.go_gauss (the bounds used when
# overwrite_gauss_bounds is None). One (low, high) pair per model 1 parameter.
AFINO_DEFAULT_GAUSS_BOUNDS = [
    (-10.0, 10.0),  # ln power-law amplitude
    (-1.0, 6.0),  # power-law index
    (-20.0, 10.0),  # ln constant background
    (-16.0, 5.0),  # ln bump amplitude
    (-5.7, -1.5),  # bump centre, ln(frequency in Hz)
    (0.05, 0.25),  # bump width, in ln(frequency)
]

# Parameter meanings, read from afino_spectral_models.py.
PARAM_NAMES = {
    # pow_const: exp(a0) * (f / f[0]) ** -a1 + exp(a2). Note f is divided by the
    # lowest fitted frequency, so a0 is the power at the first bin.
    0: ["ln_amplitude", "index", "ln_background"],
    # pow_const_gauss: pow_const + exp(a3) * Normal(ln f; mean=a4, sd=a5)
    1: ["ln_amplitude", "index", "ln_background",
        "ln_bump_amplitude", "bump_centre_ln_f", "bump_width_ln_f"],
    # bpow_const: broken power law in raw f (no f[0] normalisation) + exp(a4).
    # a2 is the break frequency in Hz (not a log), bounded to (0.0033, 0.25).
    2: ["ln_amplitude", "index_below_break", "break_frequency_hz",
        "index_above_break", "ln_background"],
}


def run_afino(times_s, flux, seed, gauss_bounds=None):
    """Fit AFINO models 0, 1 and 2 to one light curve and return a plain dict.

    times_s: sample times in seconds (evenly spaced). flux: same length.
    seed: seeds np.random, which AFINO uses for its 20 random starting guesses
    per model. gauss_bounds: optional 6-pair list replacing AFINO's model 1
    bounds (all six parameters, not only the bump centre).
    """
    # Same preparation as afino_start.analyse_series.
    ts = AfinoSeries(np.asarray(times_s, dtype=float), np.asarray(flux, dtype=float))
    prepped = prep_series(ts)

    # One seed for the whole run, set right before the three fits, in the same
    # model order AFINO uses, so the random starting guesses are reproducible.
    np.random.seed(seed)

    models = {}
    freqs = None
    for model_id in (0, 1, 2):
        name = model_string_from_id(model_id)
        fit = main_analysis(prepped, model=name, overwrite_gauss_bounds=gauss_bounds)
        freqs = fit["frequencies"]
        models[f"m{model_id}"] = {
            "id": model_id,
            "name": name,
            "BIC": float(fit["BIC"]),
            "lnlike": float(fit["lnlike"]),
            "rchi2": float(fit["rchi2"]),
            "rchi2_probability": float(fit["probability"]),
            "params": dict(zip(PARAM_NAMES[model_id],
                               (float(v) for v in fit["params"]))),
        }

    bounds_used = gauss_bounds if gauss_bounds is not None else AFINO_DEFAULT_GAUSS_BOUNDS
    centre_lo, centre_hi = bounds_used[4]
    bump_f = float(np.exp(models["m1"]["params"]["bump_centre_ln_f"]))

    return {
        "seed": seed,
        "models": models,
        "frequencies_hz": {
            "min": float(freqs.min()),
            "max": float(freqs.max()),
            "n": int(len(freqs)),
        },
        "bump": {"frequency_hz": bump_f, "period_s": 1.0 / bump_f},
        # Sign convention (same as AFINO's own dBIC keys): dBIC_a_minus_b =
        # BIC(model a) - BIC(model b). Positive means model b, here the bump
        # model 1, is preferred over model a.
        "dBIC_convention": "dBIC_a_minus_b = BIC_a - BIC_b; positive favours model b (model 1)",
        "dBIC_0_minus_1": models["m0"]["BIC"] - models["m1"]["BIC"],
        "dBIC_2_minus_1": models["m2"]["BIC"] - models["m1"]["BIC"],
        "gauss_bounds_used": {
            "source": "caller" if gauss_bounds is not None else "AFINO default (go_gauss)",
            "all_params": [list(b) for b in bounds_used],
            "centre_ln_f": [centre_lo, centre_hi],
            "centre_hz": [float(np.exp(centre_lo)), float(np.exp(centre_hi))],
            "centre_period_s": [float(np.exp(-centre_hi)), float(np.exp(-centre_lo))],
        },
    }


def make_flare(with_oscillation, cadence_s=20.0, duration_s=2400.0, noise_seed=0):
    """Fast-rise exponential-decay flare, Gaussian noise, optional 60 s QPP.

    Uses its own random generator so the data does not touch np.random's global
    state, which AFINO uses.
    """
    t = np.arange(0.0, duration_s, cadence_s)  # 120 samples for 40 min at 20 s
    t_peak, rise_s, decay_s = 300.0, 60.0, 600.0
    background, peak = 100.0, 1000.0
    shape = np.where(t < t_peak,
                     np.exp(-0.5 * ((t - t_peak) / rise_s) ** 2),
                     np.exp(-(t - t_peak) / decay_s))
    flux = background + peak * shape
    if with_oscillation:
        # 60 s sinusoid starting at the peak, 10% of peak, decaying over 600 s.
        after = t >= t_peak
        osc = 0.10 * peak * np.exp(-(t - t_peak) / 600.0) * np.sin(2 * np.pi * (t - t_peak) / 60.0)
        flux = flux + np.where(after, osc, 0.0)
    rng = np.random.default_rng(noise_seed)
    flux = flux + rng.normal(0.0, 5.0, t.size)
    return t, flux


def report(label, ok, detail):
    print(f"{'PASS' if ok else 'FAIL'} ({label}) {detail}")
    return ok


def main():
    t_a, f_a = make_flare(with_oscillation=True)
    t_b, f_b = make_flare(with_oscillation=False)

    runs = {
        "A_seed1_run1": run_afino(t_a, f_a, seed=1),
        "A_seed1_run2": run_afino(t_a, f_a, seed=1),
        "A_seed2": run_afino(t_a, f_a, seed=2),
        "B_seed1": run_afino(t_b, f_b, seed=1),
    }

    # Compact table.
    print(f"{'run':<14}{'BIC m0':>10}{'BIC m1':>10}{'BIC m2':>10}"
          f"{'dBIC0-1':>9}{'dBIC2-1':>9}{'bump P(s)':>10}{'best':>6}")
    for key, r in runs.items():
        bics = {m: r["models"][m]["BIC"] for m in ("m0", "m1", "m2")}
        best = min(bics, key=bics.get)
        print(f"{key:<14}{bics['m0']:>10.2f}{bics['m1']:>10.2f}{bics['m2']:>10.2f}"
              f"{r['dBIC_0_minus_1']:>9.2f}{r['dBIC_2_minus_1']:>9.2f}"
              f"{r['bump']['period_s']:>10.2f}{best:>6}")
    print()

    a = runs["A_seed1_run1"]
    b = runs["B_seed1"]
    n = t_a.size
    dt = 20.0
    df = 1.0 / (n * dt)
    checks = []

    # (i) same seed, byte-identical serialised result.
    s1 = json.dumps(runs["A_seed1_run1"], sort_keys=True)
    s2 = json.dumps(runs["A_seed1_run2"], sort_keys=True)
    # Compare the seed-2 fit without its "seed" field, otherwise it always differs.
    a1_fit = {k: v for k, v in runs["A_seed1_run1"].items() if k != "seed"}
    a2_fit = {k: v for k, v in runs["A_seed2"].items() if k != "seed"}
    seed2_differs = json.dumps(a1_fit, sort_keys=True) != json.dumps(a2_fit, sort_keys=True)
    checks.append(report("i", s1 == s2,
                         f"same seed byte-identical JSON ({len(s1)} bytes); "
                         f"seed 2 fit (seed field excluded) differs from seed 1: {seed2_differs}"))

    # (ii) bump period within one frequency bin of 60 s.
    f_bump = a["bump"]["frequency_hz"]
    checks.append(report("ii", abs(f_bump - 1 / 60) <= df,
                         f"A bump f={f_bump:.6f} Hz (P={1 / f_bump:.2f} s), "
                         f"target 1/60={1 / 60:.6f} Hz, bin width={df:.6f} Hz, "
                         f"off by {abs(f_bump - 1 / 60) / df:.2f} bins"))

    # (iii) model 1 lowest BIC for A, not for B.
    def best_model(r):
        return min(("m0", "m1", "m2"), key=lambda m: r["models"][m]["BIC"])
    best_a, best_b = best_model(a), best_model(b)
    checks.append(report("iii", best_a == "m1" and best_b != "m1",
                         f"A best={best_a} (dBIC0-1={a['dBIC_0_minus_1']:.2f}, "
                         f"dBIC2-1={a['dBIC_2_minus_1']:.2f}); "
                         f"B best={best_b} (dBIC0-1={b['dBIC_0_minus_1']:.2f}, "
                         f"dBIC2-1={b['dBIC_2_minus_1']:.2f})"))

    # (iv) fitted frequencies = all strictly positive FFT frequencies k/(N*dt).
    # For even N, np.fft.fftfreq labels the Nyquist bin (N/2) as negative, so
    # AFINO's `frequencies > 0` keeps k = 1 .. N/2 - 1.
    k_max = (n - 1) // 2
    exp_min, exp_max, exp_n = 1 / (n * dt), k_max / (n * dt), k_max
    got = a["frequencies_hz"]
    ok_iv = (got["n"] == exp_n and np.isclose(got["min"], exp_min)
             and np.isclose(got["max"], exp_max))
    checks.append(report("iv", ok_iv,
                         f"expected n={exp_n}, {exp_min:.6f}..{exp_max:.6f} Hz "
                         f"(Nyquist {1 / (2 * dt):.6f} Hz excluded); "
                         f"got n={got['n']}, {got['min']:.6f}..{got['max']:.6f} Hz"))

    # Write the JSON now so (v) also covers this write (it must land outside HOME).
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    full = {
        "synthetic_data": {
            "cadence_s": dt, "n_samples": int(n), "duration_s": float(n * dt),
            "A": "FRED flare + decaying 60 s sinusoid (10% of peak, 600 s e-fold) + N(0,5) noise",
            "B": "same FRED flare + same noise, no oscillation",
        },
        "runs": runs,
    }
    OUT_PATH.write_text(json.dumps(full, indent=2, sort_keys=True))

    # (v) nothing created under HOME. Only meaningful if HOME started empty.
    shutil.rmtree(_MPL_TMP, ignore_errors=True)
    entries_now = sorted(p.name for p in HOME.iterdir())
    started_empty = HOME_ENTRIES_AT_START == []
    checks.append(report("v", started_empty and entries_now == [],
                         f"HOME={HOME} empty at start: {started_empty}; "
                         f"entries at end: {entries_now} "
                         f"(matplotlib cache redirected via MPLCONFIGDIR)"))

    full["checks_all_pass"] = all(checks)
    OUT_PATH.write_text(json.dumps(full, indent=2, sort_keys=True))
    print(f"\nfull results: {OUT_PATH}")
    sys.exit(0 if all(checks) else 1)


if __name__ == "__main__":
    main()
