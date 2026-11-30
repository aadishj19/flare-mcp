"""V8 spike: flare-detection completeness for the exact settings of a real run.

Question: can we measure completeness (the fraction of flares of a given size
that the detector finds) for the frozen V2 settings, by injecting synthetic
flares into the real light curve of TIC 140045538, sector 1?

Method
- Synthetic flares (AltaiPony's default shape, ``mendoza2022``) are added to
  the RAW flux, before detrending; ``flux_err`` is left alone.
- Each round's light curve goes through ``v2_common.run_altaipony`` (the same
  detrend + find_flares call as the real run) under the frozen settings and
  under a stricter setting, on identical injections.
- An injected flare is recovered if its peak time lies inside a detection's
  [tstart - 2 min, tstop + 2 min] (the V2 match rule).

We do not call AltaiPony's ``inject_fake_flares`` / ``sample_flare_recovery``:
the first overwrites ``flux_err`` with a constant and ties amplitude and
duration to one random stream; the second re-runs find_flares with default
thresholds instead of the run's thresholds.

Run (from spikes/):
    MPLBACKEND=Agg .envs/master312/bin/python -W ignore v8_completeness.py
"""

import contextlib
import copy
import json
import logging
import time
from unittest import mock

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import altaipony.altai
import altaipony.detrending
from altaipony.fakeflares import flare_model, template_equivalent_duration

import v2_common as v2

OUT = v2.ROOT / "out"
TIC, SECTOR = 140045538, 1
MODEL = "mendoza2022"  # default model name at AltaiPony 7acd5af121

N_ROUNDS = 48
N_PER_ROUND = 10
BASE_SEED = 20261130
AMP_RANGE_SCATTER = (1.0, 30.0)    # amplitude range, in units of the scatter
FWHM_RANGE_MIN = (2.0, 60.0)       # FWHM range in minutes (catalogue: 1 to 88 min)
N_AMP_BINS = 8
MIN_PER_BIN = 30

REAL_PAD_DAYS = 0.05   # keep injected peaks 72 min clear of real detections
INJ_SEP_DAYS = 1.0     # keep injected peaks 1 day apart (long flares have slow tails)
MAX_TRIES = 1000       # retries per injected peak time, then give up loudly
MIN_PER_DAY = 24 * 60

STRICT_FIND = {"N1": 4, "N3": 4}


# --------------------------------------------------------------------------
# The flare shape: true peak, true FWHM and area of mendoza2022
# --------------------------------------------------------------------------
# flare_model("mendoza2022", t, tpeak, fwhm, ampl): t, tpeak and fwhm share one
# time unit (days here, as the light curve's time is BTJD days); ampl is in
# relative flux. But the template is not normalised: its peak is ~0.95 * ampl
# and its half-maximum width is ~1.09 * fwhm. We measure both factors once on
# a fine grid so the amplitude and FWHM we draw are the TRUE peak and width.

def _shape_constants():
    x = np.linspace(-10.0, 300.0, 3_100_001)  # in units of the fwhm parameter
    y = flare_model(MODEL, x, 0.0, 1.0, 1.0)
    peak = y.max()
    above = x[y >= peak / 2]
    width = above.max() - above.min()
    area = np.trapezoid(y, x)  # integral for ampl=1, fwhm=1
    return float(peak), float(width), float(area)


PEAK_FACTOR, WIDTH_FACTOR, AREA_UNIT = _shape_constants()


def model_params(amp_rel, fwhm_days):
    """True peak / true FWHM -> (ampl, fwhm) arguments of flare_model."""
    return amp_rel / PEAK_FACTOR, fwhm_days / WIDTH_FACTOR


def analytic_ed_s(amp_rel, fwhm_days):
    """Equivalent duration (s): integral of the relative flare flux over time."""
    ampl, fwhm = model_params(amp_rel, fwhm_days)
    return AREA_UNIT * ampl * fwhm * 86400.0


def flare_flux_rel(time_days, peak_time, amp_rel, fwhm_days):
    ampl, fwhm = model_params(amp_rel, fwhm_days)
    return flare_model(MODEL, time_days, peak_time, fwhm, ampl)


# --------------------------------------------------------------------------
# Injection
# --------------------------------------------------------------------------

def _draw_peak_time(rng, t, cadence_days, real_flares, taken):
    """Uniform peak time over the light curve's span, rejected if it falls in
    a gap, near a real detection, or near another injected peak. Bounded."""
    lo_real = real_flares["tstart"].to_numpy(float) - REAL_PAD_DAYS
    hi_real = real_flares["tstop"].to_numpy(float) + REAL_PAD_DAYS
    for _ in range(MAX_TRIES):
        tp = rng.uniform(t[0], t[-1])
        i = np.searchsorted(t, tp)
        nearest = min(abs(tp - t[max(i - 1, 0)]), abs(tp - t[min(i, len(t) - 1)]))
        if nearest > cadence_days:
            continue  # inside a data gap
        if np.any((tp >= lo_real) & (tp <= hi_real)):
            continue  # inside (or right next to) a real flare
        if any(abs(tp - other) < INJ_SEP_DAYS for other in taken):
            continue  # too close to another injected flare
        return tp
    raise RuntimeError(f"No valid peak time after {MAX_TRIES} tries")


def inject(flc, rng, n, amp_range_rel, fwhm_range_days, real_flares=None):
    """Add ``n`` synthetic flares to the RAW flux of a copy of ``flc``.

    Amplitude (true peak, relative to the median flux) and FWHM (days) are
    drawn log-uniform and independently; peak times uniform over valid times.
    ``flux_err`` is not touched. Returns ``(new_flc, truth_table)``.
    """
    if real_flares is None:
        real_flares = pd.DataFrame({"tstart": [], "tstop": []})
    t = np.asarray(flc.time.value, dtype=float)
    cadence_days = float(flc.meta["cadence"]) / 86400.0

    log_amp = rng.uniform(np.log(amp_range_rel[0]), np.log(amp_range_rel[1]), n)
    log_fwhm = rng.uniform(np.log(fwhm_range_days[0]), np.log(fwhm_range_days[1]), n)
    amps, fwhms = np.exp(log_amp), np.exp(log_fwhm)
    peaks = []
    for _ in range(n):
        peaks.append(_draw_peak_time(rng, t, cadence_days, real_flares, peaks))
    peaks = np.array(peaks)

    flux = flc["flux"]
    median_flux = float(np.nanmedian(np.asarray(flux.value, dtype=float)))
    added_rel = np.zeros_like(t)
    ed_sampled = []
    for tp, a, w in zip(peaks, amps, fwhms):
        one = flare_flux_rel(t, tp, a, w)
        added_rel += one
        # ED summed over the actual cadences (loses the part in data gaps)
        ed_sampled.append(template_equivalent_duration(t, one))

    new = copy.deepcopy(flc)
    new["flux"] = flux + added_rel * median_flux * flux.unit

    truth = pd.DataFrame({
        "peak_time": peaks,
        "amp_rel": amps,
        "fwhm_days": fwhms,
        "fwhm_min": fwhms * MIN_PER_DAY,
        "ed_s": analytic_ed_s(amps, fwhms),
        "ed_sampled_s": ed_sampled,
    })
    return new, truth


# --------------------------------------------------------------------------
# Recovery
# --------------------------------------------------------------------------

def recover(flc_injected, truth, settings):
    """Run exactly ``v2_common.run_altaipony`` and flag each injected flare
    whose peak lies in a detection's [tstart - 2 min, tstop + 2 min].
    Returns ``(recovered_bool_array, detrended_flc, flares)``."""
    d, flares, _ = v2.run_altaipony(flc_injected, settings)
    tp = truth["peak_time"].to_numpy(float)
    if len(flares):
        lo = flares["tstart"].to_numpy(float) - v2.MATCH_PAD_DAYS
        hi = flares["tstop"].to_numpy(float) + v2.MATCH_PAD_DAYS
        rec = ((tp[:, None] >= lo[None, :]) & (tp[:, None] <= hi[None, :])).any(axis=1)
    else:
        rec = np.zeros(len(tp), dtype=bool)
    return rec, d, flares


@contextlib.contextmanager
def spy_on_library():
    """Temporarily wrap AltaiPony's detrend function and find_flares function
    so we can see the keyword arguments they actually receive. The wrappers
    call the real functions and are removed when the block ends."""
    with mock.patch("altaipony.detrending.custom_detrending",
                    wraps=altaipony.detrending.custom_detrending) as det, \
         mock.patch("altaipony.flarelc.find_flares",
                    wraps=altaipony.altai.find_flares) as ff:
        yield det, ff


def settings_reached(det, ff, settings):
    """True if every detrend call got settings["detrend"] and every
    find_flares call got settings["find_flares"]."""
    def ok(m, expected):
        return m.call_count >= 1 and all(
            all(k in c.kwargs and c.kwargs[k] == v for k, v in expected.items())
            for c in m.call_args_list)
    return ok(det, settings["detrend"]) and ok(ff, settings["find_flares"])


def retained_fraction(det_inj, det_base, truth, t):
    """How much of each injected flare survives detrending: the extra
    detrended flux (injected run minus un-injected run, same noise in both)
    summed over the cadences where the flare is above 5% of its peak, divided
    by the injected relative flux summed over the same cadences."""
    diff = np.asarray(det_inj, float) - np.asarray(det_base, float)
    out = []
    for row in truth.itertuples():
        m = flare_flux_rel(t, row.peak_time, row.amp_rel, row.fwhm_days)
        sel = m >= 0.05 * row.amp_rel
        out.append(diff[sel].sum() / m[sel].sum() if sel.any() else np.nan)
    return np.array(out)


# --------------------------------------------------------------------------
# Analysis helpers
# --------------------------------------------------------------------------

def crossing(centers, frac, level):
    """Amplitude above which the binned recovery fraction stays at or above
    ``level``: log-interpolated between the LAST bin below ``level`` and the
    next bin (so one lucky low bin cannot fake an early crossing).
    Returns ``(amplitude, note)``: note is "" normally, "<=" if even the first
    bin is above ``level``, "never" if the last bin is still below it."""
    below = [i for i, f in enumerate(frac) if not (np.isfinite(f) and f >= level)]
    if not below:
        return float(centers[0]), "<="
    j = below[-1]
    if j == len(frac) - 1:
        return float("nan"), "never"
    f0, f1 = frac[j], frac[j + 1]
    x0, x1 = np.log(centers[j]), np.log(centers[j + 1])
    if not np.isfinite(f0):
        return float(centers[j + 1]), "<="
    return float(np.exp(x0 + (level - f0) / (f1 - f0) * (x1 - x0))), ""


def binned(df, col, edges):
    idx = np.digitize(df["amp_scatter"], edges) - 1
    rows = []
    for b in range(len(edges) - 1):
        s = df[idx == b]
        rows.append((len(s), s[col].mean() if len(s) else np.nan))
    return np.array([r[0] for r in rows]), np.array([r[1] for r in rows])


def plot(df, edges, terciles, out_png):
    centers = np.sqrt(edges[:-1] * edges[1:])
    colors = ["#257de0", "#f47230", "#00b894"]  # categorical slots 1-3
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, col, title in [(axes[0], "rec_frozen", "Frozen settings (N1=3, N3=2)"),
                           (axes[1], "rec_strict", "Strict settings (N1=4, N3=4)")]:
        for k, (label, c) in enumerate(zip(terciles, colors)):
            sub = df[df["fwhm_tercile"] == k]
            _, frac = binned(sub, col, edges)
            ax.plot(centers, frac, "-o", color=c, lw=2, ms=6, label=f"FWHM {label}")
        for lvl in (0.5, 0.9):
            ax.axhline(lvl, color="#cccccc", lw=1, zorder=0)
        ax.set_xscale("log")
        ax.set_xticks([1, 2, 3, 5, 10, 20, 30], labels=["1", "2", "3", "5", "10", "20", "30"])
        ax.minorticks_off()
        ax.set_xlabel("Injected amplitude / point-to-point scatter")
        ax.set_title(title, fontsize=11)
        ax.set_ylim(-0.02, 1.02)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("Fraction recovered")
    axes[0].legend(frameon=False, loc="lower right", fontsize=9)
    fig.suptitle(f"V8 injection-recovery, TIC {TIC} sector {SECTOR} (same injections in both panels)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def run_round(flc, r, real_flares, amp_range_rel, fwhm_range_days, settings_list):
    seed = BASE_SEED + r
    rng = np.random.default_rng(seed)
    new, truth = inject(flc, rng, N_PER_ROUND, amp_range_rel, fwhm_range_days, real_flares)
    results = []
    for s in settings_list:
        with spy_on_library() as (det, ff):
            rec, d, _ = recover(new, truth, s)
        results.append((rec, d, settings_reached(det, ff, s)))
    return seed, new, truth, results


def main():
    t_start = time.perf_counter()
    logging.getLogger("altaipony").setLevel(logging.WARNING)  # quiet "Found N candidates"
    frozen = json.loads((OUT / "v2_frozen_settings.json").read_text())["settings"]
    strict = copy.deepcopy(frozen)
    strict["find_flares"].update(STRICT_FIND)

    flc, info = v2.load_lightcurve(TIC, SECTOR, **frozen["clean"])
    t = np.asarray(flc.time.value, float)
    d_base, real_flares, secs = v2.run_altaipony(flc, frozen)
    scatter = v2.point_to_point_scatter(d_base.detrended_flux)
    print(f"Light curve: {info['n_valid']} cadences, {info['observing_days']:.2f} days; "
          f"real detections (frozen): {len(real_flares)}; scatter = {scatter:.3e} "
          f"(relative); one run = {secs:.1f} s")
    print(f"mendoza2022 shape: peak = {PEAK_FACTOR:.4f} x ampl, FWHM = {WIDTH_FACTOR:.4f} x fwhm, "
          f"area = {AREA_UNIT:.4f} x ampl x fwhm")
    print(f"Plan: {N_ROUNDS} rounds x {N_PER_ROUND} flares = {N_ROUNDS * N_PER_ROUND} injections, "
          f"2 runs per round (frozen, strict)")

    amp_range_rel = (AMP_RANGE_SCATTER[0] * scatter, AMP_RANGE_SCATTER[1] * scatter)
    fwhm_range_days = (FWHM_RANGE_MIN[0] / MIN_PER_DAY, FWHM_RANGE_MIN[1] / MIN_PER_DAY)
    flux_err0 = np.asarray(flc["flux_err"].value, float).copy()
    det_base = np.asarray(d_base.detrended_flux, float)

    rows, reached_frozen, reached_strict, err_ok = [], True, True, True
    first_rounds = {}
    for r in range(N_ROUNDS):
        seed, new, truth, res = run_round(flc, r, real_flares, amp_range_rel,
                                          fwhm_range_days, [frozen, strict])
        (rec_f, d_f, ok_f), (rec_s, _, ok_s) = res
        reached_frozen &= ok_f
        reached_strict &= ok_s
        err_ok &= np.array_equal(np.asarray(new["flux_err"].value, float), flux_err0)
        truth = truth.assign(round=r, seed=seed, rec_frozen=rec_f, rec_strict=rec_s,
                             retained_frac=retained_fraction(d_f.detrended_flux, det_base, truth, t))
        rows.append(truth)
        if r < 2:
            first_rounds[r] = (truth.copy(), np.asarray(new["flux"].value, float).copy())
        if (r + 1) % 8 == 0:
            print(f"  round {r + 1}/{N_ROUNDS} done, {time.perf_counter() - t_start:.0f} s elapsed")

    df = pd.concat(rows, ignore_index=True)
    df["amp_scatter"] = df["amp_rel"] / scatter
    q = np.quantile(df["fwhm_min"], [1 / 3, 2 / 3])
    df["fwhm_tercile"] = np.digitize(df["fwhm_min"], q)
    lo, hi = df["fwhm_min"].min(), df["fwhm_min"].max()
    terciles = [f"{lo:.1f}-{q[0]:.1f} min", f"{q[0]:.1f}-{q[1]:.1f} min", f"{q[1]:.1f}-{hi:.1f} min"]

    # Reproducibility: rounds 0 and 1 again from their seeds
    repro = True
    for r, (truth0, flux0) in first_rounds.items():
        _, new, truth, res = run_round(flc, r, real_flares, amp_range_rel,
                                       fwhm_range_days, [frozen])
        same_truth = truth.equals(truth0[truth.columns])
        same_flux = np.array_equal(np.asarray(new["flux"].value, float), flux0)
        same_rec = np.array_equal(res[0][0], truth0["rec_frozen"].to_numpy())
        repro &= same_truth and same_flux and same_rec

    cols = ["round", "seed", "peak_time", "amp_rel", "amp_scatter", "fwhm_min", "fwhm_tercile",
            "ed_s", "ed_sampled_s", "retained_frac", "rec_frozen", "rec_strict"]
    df[cols].to_csv(OUT / "v8_recovery.csv", index=False)
    edges = np.geomspace(*AMP_RANGE_SCATTER, N_AMP_BINS + 1)
    plot(df, edges, terciles, OUT / "v8_recovery.png")

    # ---- Tables ----
    centers = np.sqrt(edges[:-1] * edges[1:])
    counts, frac_f = binned(df, "rec_frozen", edges)
    _, frac_s = binned(df, "rec_strict", edges)
    print("\nAmplitude bin (scatter units) | n | recovered frozen | recovered strict")
    for b in range(N_AMP_BINS):
        print(f"  {edges[b]:5.2f}-{edges[b + 1]:5.2f} | {counts[b]:3d} | {frac_f[b]:.2f} | {frac_s[b]:.2f}")
    print("\nPer FWHM tercile, frozen settings, recovered fraction by amplitude bin:")
    for k, label in enumerate(terciles):
        n, f = binned(df[df["fwhm_tercile"] == k], "rec_frozen", edges)
        print(f"  {label:>16}: " + " ".join(f"{x:.2f}({m})" for x, m in zip(f, n)))
    print("\nDetrending: share of injected flux that survives (median, 16th-84th pct) by tercile:")
    for k, label in enumerate(terciles):
        rf = df.loc[df["fwhm_tercile"] == k, "retained_frac"]
        print(f"  {label:>16}: {rf.median():.3f} ({rf.quantile(0.16):.3f}-{rf.quantile(0.84):.3f})")
    gap_loss = (df["ed_sampled_s"] / df["ed_s"])
    print(f"  sampled ED / analytic ED: median {gap_loss.median():.3f}, "
          f"min {gap_loss.min():.3f} (below 1 when a flare runs into a gap)")

    # ---- Checks ----
    diff_flags = int((df["rec_frozen"] != df["rec_strict"]).sum())
    checks = [
        ("(i) >= 30 injections in every amplitude bin", bool(counts.min() >= MIN_PER_BIN),
         f"min {counts.min()}, counts {counts.tolist()}"),
        ("(ii) frozen and strict recovery differ on identical injections", diff_flags > 0,
         f"{diff_flags} flares differ; recovered {int(df.rec_frozen.sum())} frozen vs "
         f"{int(df.rec_strict.sum())} strict"),
        ("(iii) settings reached both the detrend and the find_flares call",
         bool(reached_frozen and reached_strict),
         f"frozen {reached_frozen}, strict {reached_strict}, every run checked"),
        ("(iv) same seed reproduces truth table, flux and recovered flags", bool(repro),
         "rounds 0 and 1 re-run"),
        ("(v) flux_err of every injected light curve equals the original", bool(err_ok), ""),
    ]
    print()
    for name, ok, detail in checks:
        print(f"{'PASS' if ok else 'FAIL'} {name}: {detail}")

    # ---- Headline numbers ----
    print("\nRecovery crossings under the FROZEN settings "
          "(ED uses the tercile's median FWHM):")
    for lvl in (0.5, 0.9):
        worst = (-1.0, "", "")
        for k, label in enumerate(terciles):
            sub = df[df["fwhm_tercile"] == k]
            _, f = binned(sub, "rec_frozen", edges)
            a_sc, note = crossing(centers, f, lvl)
            fw = sub["fwhm_min"].median() / MIN_PER_DAY
            if note == "never":
                print(f"  {int(lvl * 100)}% | FWHM {label:>16}: not reached by "
                      f"{AMP_RANGE_SCATTER[1]:.0f} x scatter")
                worst = (np.inf, label, note)
                continue
            a_rel = a_sc * scatter
            ed = analytic_ed_s(a_rel, fw)
            print(f"  {int(lvl * 100)}% | FWHM {label:>16}: amp {note}{a_sc:5.2f} x scatter "
                  f"= {a_rel:.2e} rel, ED {note}{ed:6.2f} s (median FWHM {fw * MIN_PER_DAY:.1f} min)")
            if a_sc > worst[0]:
                worst = (a_sc, label, note)
        a_sc, label, note = worst
        if np.isfinite(a_sc):
            print(f"  {int(lvl * 100)}% worst case: amp {note}{a_sc:.2f} x scatter "
                  f"= {a_sc * scatter:.2e} rel (FWHM {label})")
        else:
            print(f"  {int(lvl * 100)}% worst case: not reached in range (FWHM {label})")
    print(f"\nWrote {OUT / 'v8_recovery.csv'} and {OUT / 'v8_recovery.png'}; "
          f"total time {time.perf_counter() - t_start:.0f} s")


if __name__ == "__main__":
    main()
