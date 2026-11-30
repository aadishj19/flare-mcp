"""V3 TUNING stage: AltaiPony on TESS 20-second data, tuning data only.

Tuning data (docs/verification.md, "V3: AltaiPony on 20-second data"):
- AU Mic (TIC 441420236) sector 27, 20 s and 2 min products. Reference: the
  2-minute detections made with the frozen V2 settings on the same sector.
- The 20 s light curves of TIC 141807839, 364588501 and 220473309, every 20 s
  sector holding at least one of their flares in the Joshi et al. 2025 list.
  Reference: the catalogue's own flares (a strict list: used only for "are
  these flares recovered", never for counting extra detections).
The held-out data (AU Mic sector 95 and five other catalogue stars) is NOT
used here; the catalogue is filtered to the three tuning stars on reading.

Run from spikes/:
    MPLBACKEND=Agg .envs/master312/bin/python -W ignore v3_tune.py
"""

import os

# One thread per worker process; the grid is parallel over light curves.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json  # noqa: E402
import logging  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from importlib.metadata import distribution  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v3_common as c  # noqa: E402

logging.getLogger("altaipony").setLevel(logging.WARNING)

AUMIC, AUMIC_SECTOR = 441420236, 27
TUNING_STARS = (141807839, 364588501, 220473309)
CATALOGUE = c.ROOT / ".data" / "reference" / "paper_flare_detections.csv"
OUT = c.ROOT / "out"
SETTINGS_2MIN = json.loads((OUT / "v2_frozen_settings.json").read_text())["settings"]
N_WORKERS = 10

# ---------------------------------------------------------------------------
# Grid (fixed before the run)
# ---------------------------------------------------------------------------
# Cadence scaling: a 20 s light curve has 6 points for every 2-minute point.
# N3, minsep and max_window count data points, so "scaled" values are x6.
# gp_bin_factor counts points too (10 = 20-min bins at 2 min, 200 s at 20 s),
# so 60 is the 20 s equivalent of the default. beta_window_days, find_flares'
# maxgap, the polynomial baseline windows and the matched-filter widths are in
# days and need no scaling.
QUALITY = {"default": "default", "keep_impulsive": c.keep_impulsive_bitmask()}
BIN_FACTORS = (10, 60)
FIND_GRID = {
    # classic rule (Chang et al. 2015): N3 consecutive points above N1/N2
    "C1_v2frozen":        {"N1": 3, "N2": 2, "N3": 2, "max_window": None, "minsep": 3},
    "C2_N3=3":            {"N1": 3, "N2": 2, "N3": 3, "max_window": None, "minsep": 3},
    "C3_N3=3_minsep18":   {"N1": 3, "N2": 2, "N3": 3, "max_window": None, "minsep": 18},
    "C5_N1=2_N3=6":       {"N1": 2, "N2": 1, "N3": 6, "max_window": None, "minsep": 18},
    "C6_x6":              {"N1": 3, "N2": 2, "N3": 12, "max_window": None, "minsep": 18},
    # window detector (AltaiPony's default mode); N2 is not used there
    "W1_altaipony_default": {"N1": 3, "N2": 2, "N3": 3, "max_window": 10, "minsep": 3},
    "W2_mw60":            {"N1": 3, "N2": 2, "N3": 3, "max_window": 60, "minsep": 3},
    "W4_N3=2_mw60_ms18":  {"N1": 3, "N2": 2, "N3": 2, "max_window": 60, "minsep": 18},
    "W5_x6":              {"N1": 3, "N2": 2, "N3": 18, "max_window": 60, "minsep": 18},
}
# AltaiPony defaults at commit 7acd5af121
DEFAULTS = {"quality": "default", "gp_bin_factor": 10, "N1": 3, "N2": 2, "N3": 3,
            "max_window": 10, "minsep": 3}


def combo_settings(quality, bf, fname):
    return {"clean": {"exptime": 20, "quality_bitmask": QUALITY[quality],
                      "flux_column": "pdcsap_flux"},
            "detrend": {"gp_bin_factor": bf},
            "find_flares": dict(FIND_GRID[fname])}


def distance_to_defaults(quality, bf, fk):
    d = int(quality != DEFAULTS["quality"]) + int(bf != DEFAULTS["gp_bin_factor"])
    for key in ("N1", "N2", "N3", "max_window", "minsep"):
        if key == "N2" and fk["max_window"] is not None:
            continue  # N2 is unused by the window detector
        d += int(fk[key] != DEFAULTS[key])
    return d


# ---------------------------------------------------------------------------
# Why was a reference flare missed?
# ---------------------------------------------------------------------------

def classify_miss(after, flares, tpeak, tstart, tstop, fk):
    """Reason a reference peak was not recovered, from the detrended light
    curve that find_flares used (``after``: it_med, cont_windows)."""
    t = np.asarray(after.time.value, float)
    f = np.asarray(getattr(after.detrended_flux, "value", after.detrended_flux), float)
    med = np.asarray(getattr(after.it_med, "value", after.it_med), float)
    err = np.asarray(getattr(after.detrended_flux_err, "value", after.detrended_flux_err), float)
    pad = c.MATCH_PAD_DAYS
    if not (np.abs(t - tpeak) <= pad).any():
        return "gap", "no valid cadence within 2 min of the peak"
    j = int(np.argmin(np.abs(t - tpeak)))
    if not any(le <= j < ri for le, ri in after.cont_windows):
        return "gap", "peak in a data fragment shorter than 10 cadences"
    win = (t >= min(tstart, tpeak) - pad) & (t <= max(tstop, tpeak) + pad)
    z = (f[win] - med[win]) / err[win]
    if not np.isfinite(z).any():
        return "gap", "no noise estimate at the peak"
    zmax = float(np.nanmax(z))
    n1, n3 = fk["N1"], fk["N3"]
    above = z > n1
    if fk["max_window"] is None:
        above &= (f[win] - med[win] - err[win]) / err[win] > fk["N2"]
    run, best = 0, 0
    for a in above:
        run = run + 1 if a else 0
        best = max(best, run)
    if zmax <= n1:
        return "below threshold", f"peak {zmax:.1f} sigma, N1={n1}"
    if best < n3:
        return "too short", f"{best} consecutive cadence(s) above N1, N3={n3}, peak {zmax:.1f} sigma"
    if len(flares):
        dist = np.minimum(np.abs(flares.tstart.to_numpy() - tpeak),
                          np.abs(flares.tstop.to_numpy() - tpeak)).min() * 1440
        if dist < 30:
            return "next to a detection", f"peak {dist:.1f} min outside a detection edge"
    return "other", f"{best} cadences above N1, peak {zmax:.1f} sigma, not detected"


# ---------------------------------------------------------------------------
# Worker: one light curve, every grid combination
# ---------------------------------------------------------------------------

def run_lightcurve(job):
    """job: dict(tic, sector, kind, ref_peaks, ref_tstart, ref_tstop).
    Returns a list of per-combination rows."""
    tic, sector = job["tic"], job["sector"]
    peaks = np.asarray(job["ref_peaks"], float)
    rows = []
    try:
        for qname in QUALITY:
            base = combo_settings(qname, 10, "C1_v2frozen")
            t0 = time.perf_counter()
            flc, info = c.load(tic, sector, base)
            t_load = time.perf_counter() - t0
            fits_bytes = Path(info["file"]).stat().st_size
            for bf in BIN_FACTORS:
                d, t_det = c.detrend(flc, combo_settings(qname, bf, "C1_v2frozen"))
                m = c.mirror(d)
                for fname, fk in FIND_GRID.items():
                    after, fl, t_find = c.detect(d, fk)
                    _, flm, _ = c.detect(m, fk)
                    rec = c.recovered(peaks, fl)
                    misses = []
                    for i in np.flatnonzero(~rec):
                        cls, why = classify_miss(after, fl, peaks[i], job["ref_tstart"][i],
                                                 job["ref_tstop"][i], fk)
                        misses.append({"tpeak": float(peaks[i]), "class": cls, "why": why,
                                       **{k: job[k][i] for k in job.get("extra_cols", [])}})
                    rows.append({
                        "tic": tic, "sector": sector, "kind": job["kind"],
                        "quality": qname, "gp_bin_factor": bf, "find": fname,
                        "n_ref": int(len(peaks)), "n_ref_recovered": int(rec.sum()),
                        "n_detections": int(len(fl)), "n_mirrored": int(len(flm)),
                        "observing_days": info["observing_days"], "n_valid": info["n_valid"],
                        "n_dropped_quality": info["n_dropped_quality"],
                        "seconds_load": t_load, "seconds_detrend": t_det,
                        "seconds_detect": t_find, "fits_bytes": fits_bytes,
                        "misses": misses, "error": "",
                    })
    except Exception as exc:  # noqa: BLE001 - recorded, reported
        rows.append({"tic": tic, "sector": sector, "kind": job["kind"],
                     "error": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-800:]}"})
    return rows


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------

def choose(summary):
    """Selection rule (fixed before the run):
    among combinations with mirrored false alarms <= 2 per observing day on
    EVERY tuning light curve, require recall of AU Mic sector 27's 2-minute
    detections >= 0.80 and pooled recall of the three tuning stars' catalogue
    flares >= 0.80; among those pick the highest sum of the two recalls,
    break ties by fewest mirrored false alarms (total over all tuning light
    curves), then by closeness to AltaiPony's defaults (number of parameters
    that differ). If nothing meets the criteria they are NOT loosened: the
    best achieved (highest recall sum among combinations meeting the false
    alarm line if any, else among all) is reported and marked as failing."""
    keys, asc = ["recall_sum", "n_mirrored_total", "distance_to_defaults"], [False, True, True]
    fa_ok = summary[summary.max_mirrored_per_day <= c.PASS_MIRRORED_PER_DAY]
    ok = fa_ok[(fa_ok.recall_2min >= c.PASS_RECALL_2MIN)
               & (fa_ok.recall_catalogue >= c.PASS_RECALL_CATALOGUE)]
    if len(ok):
        return ok.sort_values(keys, ascending=asc).iloc[0], True
    pool = fa_ok if len(fa_ok) else summary
    return pool.sort_values(keys, ascending=asc).iloc[0], False


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------

def plot(d20, fl20, d2, fl2, flm, title, path):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D

    BLUE, ORANGE, PINK, INK = "#0072B2", "#D55E00", "#CC79A7", "0.25"
    t = np.asarray(d20.time.value, float)
    f = np.asarray(d20.detrended_flux.value, float)
    t2 = np.asarray(d2.time.value, float)
    f2 = np.asarray(d2.detrended_flux.value, float)
    pk2 = fl2.tpeak.to_numpy()
    rec2 = c.recovered(pk2, fl20)
    # "found at 20 s but not at 2 min": no 2-min detection overlaps the 20 s
    # detection's interval widened by 2 min
    lo2, hi2 = fl2.tstart.to_numpy(), fl2.tstop.to_numpy()
    pad = c.MATCH_PAD_DAYS
    ov = [((lo2 <= r.tstop + pad) & (hi2 >= r.tstart - pad)).any() for r in fl20.itertuples()]
    only20 = fl20[~np.array(ov, bool)].sort_values("ampl_rec").reset_index(drop=True)

    # overview: the 4-day stretch holding the most 20 s detections
    span = 4.0
    starts = np.arange(t.min(), t.max() - span, 0.25)
    counts = [((fl20.tpeak >= s) & (fl20.tpeak < s + span)).sum() for s in starts]
    a = starts[int(np.argmax(counts))]
    b = a + span

    fig = plt.figure(figsize=(15, 10))
    gs = fig.add_gridspec(3, 4, height_ratios=[1.2, 1.2, 1.0])
    rows = [fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, :])]
    halves = [(a, a + span / 2), (a + span / 2, b)]
    for ax, (x0, x1) in zip(rows, halves):
        m = (t >= x0) & (t < x1)
        ax.plot(t[m], f[m], lw=0.4, color="0.55", zorder=1)
        for r in fl20.itertuples():
            if r.tstop >= x0 and r.tstart < x1:
                ax.axvspan(r.tstart, r.tstop, color=BLUE, alpha=0.25, lw=0, zorder=0)
        s = (pk2 >= x0) & (pk2 < x1)
        yy = np.interp(pk2, t, f)
        top = np.nanpercentile(f[m], 99.9) if m.any() else 1.01
        ax.scatter(pk2[s & rec2], yy[s & rec2] + 0.003, marker="v", s=45, color=ORANGE, zorder=3)
        ax.scatter(pk2[s & ~rec2], yy[s & ~rec2] + 0.003, marker="v", s=45, facecolor="none",
                   edgecolor=ORANGE, lw=1.5, zorder=3)
        mm = (flm.tpeak >= x0) & (flm.tpeak < x1) if len(flm) else []
        if len(flm):
            ymin = np.nanpercentile(f[m], 0.1)
            ax.scatter(flm.tpeak[mm], np.full(int(np.sum(mm)), ymin), marker="x", s=60,
                       color=PINK, lw=2, zorder=3)
        ax.set_xlim(x0, x1)
        ax.set_ylim(np.nanpercentile(f[m], 0.05) - 0.003, min(top + 0.02, np.nanmax(f[m]) + 0.006))
        ax.set_ylabel("detrended flux (20 s)")
        ax.grid(alpha=0.2)
    rows[1].set_xlabel("time (BTJD = BJD - 2457000)")
    handles = [Patch(color=BLUE, alpha=0.25, label="20 s detection"),
               Line2D([], [], ls="", marker="v", color=ORANGE, label="2-min detection peak, recovered at 20 s"),
               Line2D([], [], ls="", marker="v", markerfacecolor="none", markeredgecolor=ORANGE,
                      label="2-min detection peak, missed at 20 s"),
               Line2D([], [], ls="", marker="x", color=PINK, label="mirrored-curve detection (false alarm)")]
    rows[0].legend(handles=handles, loc="upper right", fontsize=8, ncol=2)
    rows[0].set_title(title, fontsize=9)

    # zooms: 4 detections found at 20 s but not at 2 min, spread over amplitude
    if len(only20):
        idx = np.unique(np.round(np.linspace(0, len(only20) - 1, min(4, len(only20)))).astype(int))
        for k, i in enumerate(idx):
            r = only20.iloc[i]
            ax = fig.add_subplot(gs[2, k])
            w = max(r.tstop - r.tstart, 10 / 1440) * 1.5 + 10 / 1440
            x0, x1 = r.tstart - w, r.tstop + w
            m = (t >= x0) & (t <= x1)
            m2 = (t2 >= x0) & (t2 <= x1)
            ax.axvspan((r.tstart - r.tpeak) * 1440, (r.tstop - r.tpeak) * 1440, color=BLUE,
                       alpha=0.25, lw=0)
            ax.plot((t[m] - r.tpeak) * 1440, f[m], ".-", ms=2.5, lw=0.5, color=INK, label="20 s")
            ax.plot((t2[m2] - r.tpeak) * 1440, f2[m2], "s-", ms=4, lw=1, color=ORANGE,
                    mfc="none", label="2 min")
            ax.set_title(f"20 s only: peak {r.tpeak:.3f}, ampl {r.ampl_rec:.4f}, "
                         f"{(r.tstop - r.tstart) * 1440 + 1/3:.1f} min", fontsize=8)
            ax.set_xlabel("minutes from 20 s peak")
            ax.grid(alpha=0.2)
            if k == 0:
                ax.set_ylabel("detrended flux")
                ax.legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return only20


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def jsonable(o):
    v = getattr(o, "value", o)
    v = getattr(v, "unmasked", v)
    if isinstance(v, np.ndarray):
        return v.tolist()
    if hasattr(v, "item"):
        return v.item()
    return str(v)


def main():
    OUT.mkdir(exist_ok=True)
    t_start = time.time()
    log = open(OUT / "v3_tune.log", "w")

    def say(*a):
        msg = " ".join(str(x) for x in a)
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()

    # 2-minute reference on AU Mic sector 27 (frozen V2 settings)
    flc2, info2 = c.load(AUMIC, AUMIC_SECTOR, SETTINGS_2MIN)
    d2, t_det2 = c.detrend(flc2, SETTINGS_2MIN)
    _, fl2, t_find2 = c.detect(d2, SETTINGS_2MIN["find_flares"])
    say(f"AU Mic S27 2 min: {len(fl2)} detections, {info2['observing_days']:.2f} d, "
        f"detrend {t_det2:.1f}s detect {t_find2:.1f}s")

    jobs = [{"tic": AUMIC, "sector": AUMIC_SECTOR, "kind": "aumic_2min_ref",
             "ref_peaks": fl2.tpeak.tolist(), "ref_tstart": fl2.tstart.tolist(),
             "ref_tstop": fl2.tstop.tolist(), "ampl": fl2.ampl_rec.tolist(),
             "extra_cols": ["ampl"]}]
    cat_info = {}
    for tic in TUNING_STARS:
        cat, secs = c.catalogue_by_sector(tic, CATALOGUE)
        cat_info[tic] = {"n_flares": int(len(cat)), "n_outside_20s": int((cat.sector < 0).sum()),
                         "n_20s_sectors": int(len(secs)),
                         "sectors_with_flares": sorted(int(s) for s in cat.sector.unique() if s >= 0)}
        say(f"TIC {tic}: {len(cat)} catalogue flares, {len(secs)} 20 s sectors, "
            f"{len(cat_info[tic]['sectors_with_flares'])} with flares, "
            f"{cat_info[tic]['n_outside_20s']} outside any 20 s sector")
        for sector in cat_info[tic]["sectors_with_flares"]:
            sub = cat[cat.sector == sector]
            jobs.append({"tic": tic, "sector": sector, "kind": "catalogue",
                         "ref_peaks": sub.tpeak.tolist(), "ref_tstart": sub.tstart.tolist(),
                         "ref_tstop": sub.tstop.tolist(), "amp": sub.amp.tolist(),
                         "dur_min": (sub.dur_d * 1440).tolist(), "ed_s": sub.ed_s.tolist(),
                         "extra_cols": ["amp", "dur_min", "ed_s"]})
    say(f"{len(jobs)} light curves x {len(QUALITY) * len(BIN_FACTORS) * len(FIND_GRID)} combinations")

    # Download every file first, one at a time: MAST drops connections when
    # ten workers search and download at once.
    for j in jobs:
        c.load(j["tic"], j["sector"], combo_settings("default", 10, "C1_v2frozen"))
    say(f"all files present ({time.time() - t_start:.0f}s)")

    rows = []
    with ProcessPoolExecutor(N_WORKERS) as ex:
        futs = {ex.submit(run_lightcurve, j): j for j in jobs}
        for n, fut in enumerate(as_completed(futs), 1):
            j = futs[fut]
            r = fut.result()
            rows.extend(r)
            err = [x["error"] for x in r if x.get("error")]
            say(f"[{n}/{len(jobs)}] TIC {j['tic']} S{j['sector']} "
                f"{'ERROR ' + err[0][:300] if err else 'ok'} ({time.time() - t_start:.0f}s)")

    errors = [r for r in rows if r.get("error")]
    per_lc = pd.DataFrame([r for r in rows if not r.get("error")])
    combo_keys = ["quality", "gp_bin_factor", "find"]

    # per-combination summary
    summ = []
    for (q, bf, fn), g in per_lc.groupby(combo_keys, sort=False):
        au = g[g.kind == "aumic_2min_ref"]
        ca = g[g.kind == "catalogue"]
        fk = FIND_GRID[fn]
        mpd = g.n_mirrored / g.observing_days
        row = {"quality": q, "gp_bin_factor": bf, "find": fn, **{k: fk[k] for k in fk},
               "aumic_n_2min": int(au.n_ref.sum()), "aumic_n_recovered": int(au.n_ref_recovered.sum()),
               "recall_2min": au.n_ref_recovered.sum() / au.n_ref.sum(),
               "aumic_n_20s_detections": int(au.n_detections.sum()),
               "aumic_n_mirrored": int(au.n_mirrored.sum()),
               "aumic_mirrored_per_day": float((au.n_mirrored / au.observing_days).iloc[0]),
               "cat_n": int(ca.n_ref.sum()), "cat_n_recovered": int(ca.n_ref_recovered.sum()),
               "recall_catalogue": ca.n_ref_recovered.sum() / ca.n_ref.sum()}
        for tic in TUNING_STARS:
            s = ca[ca.tic == tic]
            row[f"recall_cat_{tic}"] = s.n_ref_recovered.sum() / s.n_ref.sum()
            row[f"mirrored_per_day_{tic}"] = s.n_mirrored.sum() / s.observing_days.sum()
            row[f"max_mirrored_per_day_{tic}"] = float((s.n_mirrored / s.observing_days).max())
        row.update({
            "recall_sum": row["recall_2min"] + row["recall_catalogue"],
            "n_lightcurves": int(len(g)),
            "n_mirrored_total": int(g.n_mirrored.sum()),
            "mirrored_per_day_pooled": g.n_mirrored.sum() / g.observing_days.sum(),
            "max_mirrored_per_day": float(mpd.max()),
            "n_lightcurves_over_fa_line": int((mpd > c.PASS_MIRRORED_PER_DAY).sum()),
            "n_detections_total": int(g.n_detections.sum()),
            "median_seconds_detrend": float(g.seconds_detrend.median()),
            "median_seconds_detect": float(g.seconds_detect.median()),
            "distance_to_defaults": distance_to_defaults(q, bf, fk),
        })
        summ.append(row)
    grid = pd.DataFrame(summ)
    grid["max_window"] = grid["max_window"].astype(object)
    grid.to_csv(OUT / "v3_tuning_grid.csv", index=False)
    per_lc.drop(columns=["misses"]).to_csv(OUT / "v3_tuning_per_lightcurve.csv", index=False)

    base = grid[(grid.quality == "default") & (grid.gp_bin_factor == 10)
                & (grid.find == "C1_v2frozen")].iloc[0]
    best, passed = choose(grid)
    q, bf, fn = best.quality, int(best.gp_bin_factor), best.find
    chosen = combo_settings(q, bf, fn)
    sel = per_lc[(per_lc.quality == q) & (per_lc.gp_bin_factor == bf) & (per_lc.find == fn)]
    base_sel = per_lc[(per_lc.quality == "default") & (per_lc.gp_bin_factor == 10)
                      & (per_lc.find == "C1_v2frozen")]

    def misses_of(df):
        out = []
        for r in df.itertuples():
            for m in r.misses:
                out.append({"tic": r.tic, "sector": r.sector, "kind": r.kind, **m})
        return pd.DataFrame(out)

    miss_chosen = misses_of(sel)
    miss_base = misses_of(base_sel)

    # Public functions on AU Mic S27 with the chosen settings (same code the
    # held-out step will call) and the figure
    r2 = c.recall_vs_2min(AUMIC, AUMIC_SECTOR, chosen, SETTINGS_2MIN)
    fa = c.false_alarms_mirrored(AUMIC, AUMIC_SECTOR, chosen)
    tm = c.timing(AUMIC, AUMIC_SECTOR, chosen)
    tm_base = c.timing(AUMIC, AUMIC_SECTOR, combo_settings("default", 10, "C1_v2frozen"))
    flc20, _ = c.load(AUMIC, AUMIC_SECTOR, chosen)
    d20, _ = c.detrend(flc20, chosen)
    _, fl20, _ = c.detect(d20, chosen["find_flares"])
    _, flm, _ = c.detect(c.mirror(d20), chosen["find_flares"])
    title = (f"AU Mic S27, 20 s, chosen: quality={q}, gp_bin_factor={bf}, {chosen['find_flares']} | "
             f"{len(fl20)} detections at 20 s, {len(fl2)} at 2 min (frozen V2), "
             f"{int(r2['n_2min_recovered'])}/{len(fl2)} 2-min peaks recovered, "
             f"{fa['n_mirrored_detections']} mirrored")
    only20 = plot(d20, fl20, d2, fl2, flm, title, OUT / "v3_tuning_aumic_s27.png")

    commit = json.loads(distribution("altaipony").read_text("direct_url.json"))["vcs_info"]["commit_id"]

    def per_lc_table(df):
        return [{k: (v.item() if hasattr(v, "item") else v) for k, v in r.items()}
                for r in df[["tic", "sector", "kind", "n_ref", "n_ref_recovered", "n_detections",
                             "n_mirrored", "observing_days", "n_valid", "seconds_detrend",
                             "seconds_detect", "fits_bytes"]].assign(
                    mirrored_per_day=df.n_mirrored / df.observing_days).to_dict("records")]

    frozen = {
        "check": "V3 AltaiPony on 20-second data",
        "frozen_on": time.strftime("%Y-%m-%d"),
        "altaipony_commit": commit,
        "selection_reached_criteria": bool(passed),
        "settings": chosen,
        "settings_2min_reference": SETTINGS_2MIN,
        "quality_masks": {"default": "lightkurve 'default' (17087)",
                          "keep_impulsive": f"{QUALITY['keep_impulsive']} = default without bit 512 "
                                            "(Impulsive outlier)"},
        "chosen_summary": {k: jsonable(v) for k, v in best.to_dict().items()},
        "baseline_v2_settings_unchanged_summary": {k: jsonable(v) for k, v in base.to_dict().items()},
        "chosen_per_lightcurve": per_lc_table(sel),
        "baseline_per_lightcurve": per_lc_table(base_sel),
        "chosen_missed_reference_flares": miss_chosen.to_dict("records"),
        "baseline_missed_reference_flares": miss_base.to_dict("records"),
        "aumic_s27_public_functions": {"recall_vs_2min": r2,
                                       "false_alarms_mirrored": {k: v for k, v in fa.items()
                                                                 if k != "detections"},
                                       "mirrored_detections": fa["detections"],
                                       "timing_chosen": tm, "timing_baseline": tm_base},
        "aumic_s27_2min": {"n_detections": int(len(fl2)), "observing_days": info2["observing_days"],
                           "seconds_detrend": t_det2, "seconds_detect": t_find2},
        "aumic_s27_20s_only_detections": only20[["tstart", "tstop", "tpeak", "ampl_rec",
                                                 "ed_rec"]].to_dict("records"),
        "catalogue_tuning_stars": cat_info,
        "grid_size": {"quality": list(QUALITY), "gp_bin_factor": list(BIN_FACTORS),
                      "find_flares": FIND_GRID, "combinations": int(len(grid)),
                      "light_curves": len(jobs)},
        "errors": [{"tic": e["tic"], "sector": e["sector"], "error": e["error"]} for e in errors],
        "seconds_total": time.time() - t_start,
    }
    with open(OUT / "v3_frozen_settings.json", "w") as fh:
        json.dump(frozen, fh, indent=2, default=jsonable)

    # Compact summary
    cols = ["quality", "gp_bin_factor", "find", "recall_2min", "recall_catalogue",
            "aumic_n_20s_detections", "n_mirrored_total", "max_mirrored_per_day",
            "n_lightcurves_over_fa_line", "median_seconds_detect"]
    with pd.option_context("display.width", 250, "display.max_rows", 100):
        say(grid[cols].round(3).to_string())
    say(f"\nerrors: {len(errors)}")
    for e in errors:
        say(f"  TIC {e['tic']} S{e['sector']}: {e['error'][:400]}")
    say(f"\nbaseline (V2 settings unchanged): recall_2min {base.recall_2min:.3f} "
        f"({base.aumic_n_recovered}/{base.aumic_n_2min}), catalogue {base.recall_catalogue:.3f} "
        f"({base.cat_n_recovered}/{base.cat_n}), mirrored max/day {base.max_mirrored_per_day:.2f}, "
        f"total {base.n_mirrored_total}, AU Mic 20 s detections {base.aumic_n_20s_detections}")
    say(f"chosen ({'MEETS' if passed else 'DOES NOT MEET'} criteria): {chosen}")
    say(f"  recall_2min {best.recall_2min:.3f} ({best.aumic_n_recovered}/{best.aumic_n_2min}), "
        f"catalogue {best.recall_catalogue:.3f} ({best.cat_n_recovered}/{best.cat_n}), "
        f"mirrored max/day {best.max_mirrored_per_day:.2f}, total {best.n_mirrored_total}")
    say(f"  public functions on AU Mic S27: {r2} | mirrored {fa['n_mirrored_detections']} | {tm}")
    say(f"  timing baseline: {tm_base}")
    say("\nmissed reference flares (chosen):")
    if len(miss_chosen):
        say(miss_chosen.groupby(["kind", "class"]).size().to_string())
        with pd.option_context("display.width", 250, "display.max_colwidth", 90):
            say(miss_chosen.to_string())
    say(f"\n20 s-only detections on AU Mic S27: {len(only20)}")
    say(f"total {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
