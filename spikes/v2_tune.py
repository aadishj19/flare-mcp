"""V2 TUNING stage: AltaiPony on TESS 2-minute data, tuning star only.

Tuning star: TIC 140045538, sector 1, SPOC 120 s light curve.
Reference: Guenther et al. 2020 table 1 (92 flares for this star and sector).
The held-out star (AU Mic) is NOT used here; it is scored later, once, with
``v2_common.score`` and the settings frozen in out/v2_frozen_settings.json.

Run from the repository root:
    MPLBACKEND=Agg spikes/.envs/master312/bin/python -W ignore spikes/v2_tune.py
"""

import copy
import itertools
import json
import sys
import time
from importlib.metadata import distribution
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2_common as c  # noqa: E402

TIC, SECTOR = 140045538, 1
CATALOGUE = c.ROOT / ".data" / "reference" / "gunther2020_tic140045538_flares.tsv"
OUT = c.ROOT / "out"

CLEAN = {"exptime": 120, "quality_bitmask": "default", "flux_column": "pdcsap_flux"}
K_VALUES = [2, 3, 4, 5, 7]

# AltaiPony defaults at commit 7acd5af121 (custom_detrending, find_flares)
DEFAULTS = {"gp_bin_factor": 10, "N1": 3, "N2": 2, "N3": 3, "max_window": 10}

# Detrending: at this commit FlareLightCurve.detrend has a single mode,
# custom_detrending (polynomial baseline mask -> quasi-periodic GP ->
# matched-filter re-masking). Any other mode name raises ValueError (recorded
# below). Its main resolution parameter is gp_bin_factor: the GP is trained on
# data binned by this factor (10 = 20-minute bins at 2-min cadence).
DETREND_GRID = [{"gp_bin_factor": b} for b in (10, 5, 2)]

# find_flares: with max_window (window detector, the default) N2 is not used,
# so it is kept at its default there; the classic rule (max_window=None,
# Chang et al. 2015) uses N1, N2 and N3.
FIND_GRID = (
    [{"N1": n1, "N2": 2, "N3": n3, "max_window": 10}
     for n1, n3 in itertools.product((3, 4), (2, 3, 4))]
    + [{"N1": n1, "N2": n2, "N3": n3, "max_window": None}
       for n1, n2, n3 in [(3, 2, 3), (3, 1, 3), (3, 3, 3), (4, 2, 3), (3, 2, 2), (3, 2, 4)]]
)


def distance_to_defaults(det, fnd):
    d = int(det["gp_bin_factor"] != DEFAULTS["gp_bin_factor"])
    for key in ("N1", "N2", "N3", "max_window"):
        d += int(fnd[key] != DEFAULTS[key])
    return d


def try_other_modes(flc):
    """Record what happens with detrending mode names other than the default."""
    out = {}
    for mode in ("savgol", "k2sc", "custom"):
        try:
            c.detrend(flc, {"mode": mode})
            out[mode] = "ran"
        except Exception as exc:  # noqa: BLE001 - we record the error text
            out[mode] = f"{type(exc).__name__}: {exc}"
    return out


def peak_alignment(flc, cat):
    """Offset (minutes) between each catalogue peak and the brightest cadence
    of the undetrended flux within +-3 cadences, for flares with Amp >= 0.01."""
    t = flc.time.value
    f = np.asarray(flc.flux.value, float)
    rows = []
    for _, r in cat.iterrows():
        j = int(np.argmin(np.abs(t - r.tpeak_btjd)))
        gap_min = abs(t[j] - r.tpeak_btjd) * 1440
        lo, hi = max(j - 3, 0), min(j + 4, len(t))
        jm = lo + int(np.argmax(f[lo:hi]))
        rows.append({"amp": r.Amp, "nearest_cadence_min": gap_min,
                     "offset_min": (t[jm] - r.tpeak_btjd) * 1440})
    df = pd.DataFrame(rows)
    big = df[(df.amp >= 0.01) & (df.nearest_cadence_min <= 1.5)]
    return {
        "n_peaks_without_cadence_within_1.5min": int((df.nearest_cadence_min > 1.5).sum()),
        "n_bright_used": int(len(big)),
        "median_offset_min": float(big.offset_min.median()),
        "mean_offset_min": float(big.offset_min.mean()),
        "frac_bright_within_2min": float((big.offset_min.abs() <= 2.0).mean()),
    }


def choose(grid):
    """Selection rule (fixed before looking at the grid):
    among combinations with extra detections per day <= 2, pick the lowest k
    for which recall >= 0.80 is reached, and at that k the combination with
    the highest recall; break ties by fewest extras, then by closeness to
    AltaiPony's defaults (number of parameters that differ). If nothing
    reaches the criteria, the criteria are NOT loosened: the best achieved
    (highest recall among rows with extras/day <= 2, else lowest extras/day)
    is reported and marked as failing."""
    ok = grid[grid.extras_per_day <= c.PASS_EXTRAS_PER_DAY]
    for k in sorted(grid.k.unique()):
        cand = ok[(ok.k == k) & (ok.recall >= c.PASS_RECALL)]
        if len(cand):
            best = cand.sort_values(["recall", "n_extra", "distance_to_defaults"],
                                    ascending=[False, True, True]).iloc[0]
            return best, True
    pool = ok if len(ok) else grid
    keys = ["recall", "n_extra"] if len(ok) else ["extras_per_day", "recall"]
    asc = [False, True] if len(ok) else [True, False]
    return pool.sort_values(keys, ascending=asc).iloc[0], False


def plot(det_flc, flares, cat, res, path, title):
    import matplotlib.pyplot as plt

    t = det_flc.time.value
    f = np.asarray(det_flc.detrended_flux.value, float)
    tpk = cat.tpeak_btjd.to_numpy()
    rec, above = res["cat_recovered"], res["cat_above"]
    extras = flares[~res["det_matched"]]

    # one figure, the sector split into four stacked rows for readability
    edges = np.linspace(t.min(), t.max() + 1e-6, 5)
    fig, axes = plt.subplots(4, 1, figsize=(15, 12), sharey=True)
    ymax = np.nanpercentile(f, 99.95) + 0.01
    for ax, a, b in zip(axes, edges[:-1], edges[1:]):
        m = (t >= a) & (t < b)
        ax.plot(t[m], f[m], lw=0.5, color="0.45", zorder=1)
        for _, r in extras.iterrows():
            if a <= r.tstart < b:
                ax.axvspan(r.tstart, r.tstop, color="#CC79A7", alpha=0.35, lw=0, zorder=0)
        for sel, colr, mk, lab in [
            (rec & above, "#0072B2", "v", "catalogue peak, recovered"),
            (~rec & above, "#D55E00", "x", "catalogue peak, missed"),
            (~above, "0.2", "o", "catalogue peak, below floor"),
        ]:
            s = sel & (tpk >= a) & (tpk < b)
            yy = np.interp(tpk[s], t, f) + 0.004
            ax.scatter(tpk[s], yy, marker=mk, s=40, color=colr, zorder=3, label=lab)
        ax.set_xlim(a, b)
        ax.set_ylim(np.nanpercentile(f, 0.05) - 0.002, min(ymax, 1.08))
        ax.set_ylabel("detrended flux")
        ax.grid(alpha=0.2)
    axes[-1].set_xlabel("time (BTJD = BJD - 2457000)")
    from matplotlib.patches import Patch
    h, l = axes[0].get_legend_handles_labels()
    h.append(Patch(color="#CC79A7", alpha=0.35)); l.append("extra detection (no catalogue peak)")
    uniq = dict(zip(l, h))
    axes[0].legend(uniq.values(), uniq.keys(), loc="upper right", fontsize=8, ncol=2)
    axes[0].set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    t_start = time.time()
    flc, info = c.load_lightcurve(TIC, SECTOR, **CLEAN)
    cat = c.read_catalogue(CATALOGUE, TIC, SECTOR)
    fits_size = Path(info["file"]).stat().st_size

    modes = try_other_modes(flc)
    align = peak_alignment(flc, cat)

    rows, cache = [], {}
    for det in DETREND_GRID:
        t0 = time.perf_counter()
        d = c.detrend(flc, det)
        t_det = time.perf_counter() - t0
        scatter = c.point_to_point_scatter(d.detrended_flux)
        for fnd in FIND_GRID:
            t1 = time.perf_counter()
            flares = c.find_flares(d, fnd)
            t_find = time.perf_counter() - t1
            cache[(det["gp_bin_factor"], *fnd.values())] = (d, flares, scatter)
            for k in K_VALUES:
                res = c.public(c.match(cat, flares, scatter, k, info["observing_days"]))
                rows.append({**det, **fnd, **res, "scatter_rel": scatter,
                             "seconds_detrend": t_det, "seconds_find": t_find,
                             "distance_to_defaults": distance_to_defaults(det, fnd)})
    grid = pd.DataFrame(rows)
    grid["max_window"] = grid["max_window"].astype(object)
    grid.to_csv(OUT / "v2_tuning_grid.csv", index=False)

    best, passed = choose(grid)
    det = {"gp_bin_factor": int(best.gp_bin_factor)}
    mw = best.max_window
    mw = None if (mw is None or (isinstance(mw, float) and np.isnan(mw))) else int(mw)
    fnd = {"N1": int(best.N1), "N2": int(best.N2), "N3": int(best.N3), "max_window": mw}
    k = int(best.k)
    d, flares, scatter = cache[(det["gp_bin_factor"], *fnd.values())]
    res = c.match(cat, flares, scatter, k, info["observing_days"])

    # Timing of one full detrend + detect with the chosen settings
    _, _, secs_one = c.run_altaipony(flc, {"detrend": det, "find_flares": fnd})

    # Below-floor count at every k for the chosen combination
    below = {kk: c.public(c.match(cat, flares, scatter, kk, info["observing_days"]))
             ["n_catalogue_below_floor"] for kk in K_VALUES}

    commit = json.loads(distribution("altaipony").read_text("direct_url.json"))[
        "vcs_info"]["commit_id"]
    frozen = {
        "check": "V2 AltaiPony on 2-minute data",
        "frozen_on": time.strftime("%Y-%m-%d"),
        "altaipony_commit": commit,
        "selection_reached_criteria": bool(passed),
        "settings": {"clean": CLEAN, "detrend": det, "find_flares": fnd, "k": k},
        "tuning_star": {
            **c.public(res), **info, "scatter_rel": scatter,
            "seconds_detrend_detect": secs_one, "fits_bytes": fits_size,
            "below_floor_by_k": below, "peak_alignment": align,
        },
        "other_detrend_modes": modes,
        "grid_size": {"detrend": len(DETREND_GRID), "find_flares": len(FIND_GRID),
                      "combinations": len(DETREND_GRID) * len(FIND_GRID), "k_values": K_VALUES},
    }
    with open(OUT / "v2_frozen_settings.json", "w") as fh:
        json.dump(frozen, fh, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))

    title = (f"TIC {TIC} S{SECTOR} | detrend {det} | find_flares {fnd} | k={k} | "
             f"recall {res['n_recovered_above_floor']}/{res['n_catalogue_above_floor']} | "
             f"extras {res['n_extra']} ({res['extras_per_day']:.2f}/day)")
    plot(d, flares, cat, res, OUT / "v2_tuning_tic140045538.png", title)

    # Compact summary
    print("\n=== V2 tuning summary ===")
    print(f"file: {info['file']} ({fits_size/1e6:.2f} MB)")
    print(f"flux column {info['flux_column']}, quality bitmask {info['quality_bitmask']}: "
          f"{info['n_raw']} cadences, dropped {info['n_dropped_quality']} flagged + "
          f"{info['n_dropped_nonfinite']} non-finite -> {info['n_valid']} valid, "
          f"{info['observing_days']:.3f} observing days")
    print(f"other detrend modes: {modes}")
    print(f"peak alignment (bright flares): {align}")
    print(f"scatter (rel) chosen detrend: {scatter:.6f}")
    summ = (grid.groupby(["gp_bin_factor", "N1", "N2", "N3", "max_window"], dropna=False)
            .apply(lambda g: pd.Series({
                "rec@k2": g[g.k == 2].recall.iloc[0], "rec@k5": g[g.k == 5].recall.iloc[0],
                "rec@k7": g[g.k == 7].recall.iloc[0], "n_det": g.n_detections.iloc[0],
                "extras": g.n_extra.iloc[0], "extras/d": g.extras_per_day.iloc[0]}),
                include_groups=False))
    with pd.option_context("display.width", 200, "display.max_rows", 100):
        print(summ.round(3))
    print(f"\nchosen ({'meets' if passed else 'DOES NOT meet'} recall>=0.80 and extras/day<=2): "
          f"detrend {det}, find_flares {fnd}, k={k}")
    print(f"  recall {res['n_recovered_above_floor']}/{res['n_catalogue_above_floor']} = "
          f"{res['recall']:.3f}; extras {res['n_extra']} of {res['n_detections']} detections "
          f"= {res['extras_per_day']:.3f}/day; below floor by k {below}")
    print(f"  one detrend+detect: {secs_one:.1f} s; whole tuning run {time.time()-t_start:.0f} s")


if __name__ == "__main__":
    main()
