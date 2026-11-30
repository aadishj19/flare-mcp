"""V4 part (b), TUNING stage: reproduce the published AFINO QPP table on the 21
tuning flares and freeze the procedure for the held-out step.

Reads ONLY spikes/.data/reference/v4b_qpp_tuning.csv. The held-out and full
tables are never opened here (docs/verification.md, "V4 part (b), real
flares").

Run:
    cd <repo root>/spikes && MPLBACKEND=Agg \
        .envs/master312/bin/python -W ignore -u v4b_tune.py

Fits are cached in spikes/.data/v4b_cache/ (one pickle per configuration,
keyed by the full procedure dict), so re-running only redoes the reporting.
"""

import json
import pickle
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import v4b_common as c

ROOT = Path(__file__).resolve().parent
TUNING_CSV = ROOT / ".data" / "reference" / "v4b_qpp_tuning.csv"
OUT = ROOT / "out"
CACHE = ROOT / ".data" / "v4b_cache"
AFINO_COMMIT = "6aceac9518fc8056052807e666da9d0c8bebb010"  # tag v1.0, installed
SEED = 1
WORKERS = 12
DAY_S = 86400.0

D = c.AFINO_DEFAULT_GAUSS_BOUNDS


def with_width(lo, hi):
    return [list(b) for b in D[:5]] + [[lo, hi]]


# Explicit, small set of model 1 bound alternatives. Only the bump width is
# varied: every tabulated period (43 to 100 s, ln f -4.6 to -3.8) sits well
# inside the default centre range (-5.7, -1.5), i.e. 4.5 to 299 s.
BOUND_SETS = {
    "default_w0.05-0.25": None,
    "w0.02-0.25": with_width(0.02, 0.25),
    "w0.05-0.40": with_width(0.05, 0.40),
    "w0.02-0.40": with_width(0.02, 0.40),
    "w0.01-0.50": with_width(0.01, 0.50),
}
DEFAULT_KEY = "default_w0.05-0.25"

R1 = "R1: M1 lowest BIC and M0-M1 > 10"
RULES = {
    R1: {"m1_lowest_bic": True, "min_dbic_0_minus_1": 10.0, "min_dbic_2_minus_1": 0.0},
    "R2: M0-M1 > 10 and M2-M1 > 10": {"m1_lowest_bic": True, "min_dbic_0_minus_1": 10.0,
                                      "min_dbic_2_minus_1": 10.0},
    "R3: M0-M1 > 10 only": {"m1_lowest_bic": False, "min_dbic_0_minus_1": 10.0},
    "R4: M1 lowest BIC and M0-M1 > 6": {"m1_lowest_bic": True, "min_dbic_0_minus_1": 6.0,
                                        "min_dbic_2_minus_1": 0.0},
    "R5: M1 lowest BIC and M0-M1 > 2": {"m1_lowest_bic": True, "min_dbic_0_minus_1": 2.0,
                                        "min_dbic_2_minus_1": 0.0},
}
# The author's recollection is tested first.
WHICH = ["smallest_tau_passing", "largest_dbic0_passing", "largest_dbic2_passing",
         "largest_tau_passing"]


# --------------------------------------------------------------------------

def load_table():
    df = pd.read_csv(TUNING_CSV)
    df = df.rename(columns={"Start_Time (TBJD)": "t_start", "End_Time (TBJD)": "t_end",
                            "Time_Extension (days)": "ext", "Duration (days)": "dur",
                            "Period (s)": "P", "Error_P (s)": "errP", "Err_P": "sigma"})
    return df.reset_index(drop=True)


def proc(bounds=None, rule=RULES[R1], which="smallest_tau_passing", standardise=False,
         quality_bitmask=c.LK_PRE26_DEFAULT_BITMASK, edge_tol_s=1.0, seed=SEED):
    return {"gauss_bounds": bounds, "standardise": standardise,
            "quality_bitmask": quality_bitmask, "edge_tol_s": edge_tol_s,
            "detection_rule": rule, "which_window": which, "seed": seed}


def _worker(args):
    tic, t_start, dur, procedure, taus = args
    return c.analyse_flare(tic, t_start, dur, procedure, taus=taus)


def run_config(df, key, procedure, tab_only=False):
    """Fit the tuning flares under one configuration: all four windows, or
    only the tabulated window (tab_only, for the bound alternatives)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    fn = CACHE / f"{key}{'_tab' if tab_only else ''}.pkl"
    sig = json.dumps(procedure, sort_keys=True)
    if fn.exists():
        saved = pickle.loads(fn.read_bytes())
        if saved["sig"] == sig:
            return saved["res"]
    jobs = [(int(r.TIC_ID), float(r.t_start), float(r.dur), procedure,
             (int(r.Tau),) if tab_only else c.TAUS) for r in df.itertuples()]
    t0 = time.time()
    with ProcessPoolExecutor(WORKERS) as ex:
        res = list(ex.map(_worker, jobs))
    nw = sum(len(r["windows"]) for r in res)
    print(f"  [{key}] {nw} windows fitted in {time.time() - t0:.0f} s wall ({WORKERS} workers)")
    fn.write_bytes(pickle.dumps({"sig": sig, "res": res}))
    return res


def win(r, tau):
    return next(w for w in r["windows"] if w["tau"] == tau)


def period_tol(row, w):
    """max(tabulated Error_P, one frequency step of the window expressed in
    seconds at the tabulated period: P^2 * df)."""
    return max(row.errP, row.P ** 2 * w["df_hz"])


def compare_tab_window(df, res):
    rows = []
    for row, r in zip(df.itertuples(), res):
        w = win(r, int(row.Tau))
        base = {"TIC_ID": row.TIC_ID, "Tau": int(row.Tau), "n_points": w["n_points"],
                "n_gaps": w["n_gaps"], "P_tab": row.P}
        if w.get("error"):
            base["error"] = w["error"]
            rows.append(base)
            continue
        tol = period_tol(row, w)
        base.update({
            "n_freq": w["n_freq"], "P_ours": w["period_s"], "dP": w["period_s"] - row.P,
            "P_tol": tol, "P_match": abs(w["period_s"] - row.P) <= tol,
            "sigma_tab": row.sigma, "sigma_ours": w["sigma"],
            "dBIC01_tab": row.BIC_M0_M1, "dBIC01_ours": w["dbic_0_minus_1"],
            "dBIC21_tab": row.BIC_M2_M1, "dBIC21_ours": w["dbic_2_minus_1"],
            "BICbest_tab": row.Best_Model_BIC, "BICm1_ours": w["bic_m1"],
            "index_tab": row.Power_Law_Index, "index_ours": w["m1_index"],
            "rchi2_m1_tab": row.rchi2_M1, "rchi2_m1_ours": w["rchi2_m1"],
            "best_ours": w["best_model"], "on_bound": ";".join(w["on_bound"]),
        })
        rows.append(base)
    return pd.DataFrame(rows)


def summarise(cmp, label):
    a = np.abs
    ok = cmp.dropna(subset=["P_ours"])
    n_err = len(cmp) - len(ok)
    n_sig = int((a(ok.sigma_ours - ok.sigma_tab) <= 0.005).sum())
    n_exact = int((a(ok.BICm1_ours - ok.BICbest_tab) < 0.01).sum())
    print(f"  {label:<26} P match {int(ok.P_match.sum()):>2}/21 | "
          f"|dP| med {a(ok.dP).median():5.2f} max {a(ok.dP).max():5.2f} s | "
          f"sigma +-0.005 {n_sig:>2}/21 | |d dBIC01| med {a(ok.dBIC01_ours - ok.dBIC01_tab).median():5.2f}"
          f" max {a(ok.dBIC01_ours - ok.dBIC01_tab).max():5.2f} | |d dBIC21| med "
          f"{a(ok.dBIC21_ours - ok.dBIC21_tab).median():5.2f} max "
          f"{a(ok.dBIC21_ours - ok.dBIC21_tab).max():5.2f} | M1 BIC exact {n_exact:>2}/21"
          f"{f' | ERRORS {n_err}' if n_err else ''}")
    return (int(ok.P_match.sum()), n_sig, n_exact,
            -a(ok.dBIC01_ours - ok.dBIC01_tab).median() - a(ok.dBIC21_ours - ok.dBIC21_tab).median())


def describe_change(res_a, res_b, label):
    """Count windows whose fit or verdict changes between two runs."""
    n = n_fit = n_verdict = 0
    worst_bic = worst_p = 0.0
    for ra, rb in zip(res_a, res_b):
        for a, b in zip(ra["windows"], rb["windows"]):
            if a.get("error") or b.get("error"):
                continue
            n += 1
            dbic = max(abs(a[k] - b[k]) for k in ("bic_m0", "bic_m1", "bic_m2"))
            n_fit += dbic > 0.01
            n_verdict += c.passes(a, RULES[R1]) != c.passes(b, RULES[R1])
            worst_bic = max(worst_bic, dbic)
            worst_p = max(worst_p, abs(a["period_s"] - b["period_s"]))
    return (f"{label}: {n_fit}/{n} windows change some model BIC by > 0.01 (worst {worst_bic:.2f}, "
            f"worst period change {worst_p:.1f} s); R1 verdict flips in {n_verdict}/{n}")


def flare_table(cmp):
    cols = ["TIC_ID", "Tau", "n_points", "P_tab", "P_ours", "P_tol", "P_match", "sigma_tab",
            "sigma_ours", "dBIC01_tab", "dBIC01_ours", "dBIC21_tab", "dBIC21_ours",
            "BICbest_tab", "BICm1_ours", "best_ours"]
    with pd.option_context("display.width", 250, "display.max_columns", 30,
                           "display.float_format", "{:.3f}".format):
        print(cmp[cols].to_string(index=False))


# --------------------------------------------------------------------------
# Step 2a: which cut of the light curve did the paper fit?
# --------------------------------------------------------------------------

def _edge_job(args):
    """Model 1 BIC of the tabulated window for the four edge choices (start
    cadence in/out, end cadence in/out), quality bitmask 175, raw flux."""
    from afino.afino_main_analysis3 import main_analysis
    from afino.afino_series import AfinoSeries, prep_series

    tic, ts, te = args
    path, _ = c.find_lightcurve(tic, ts)
    t, f, _, _, _ = c._read(path, c.LK_PRE26_DEFAULT_BITMASK)
    eps = 1.0 / DAY_S
    out = {}
    for si in ("in", "out"):
        for ei in ("in", "out"):
            s = ((t >= ts - eps) if si == "in" else (t > ts + eps)) & \
                ((t <= te + eps) if ei == "in" else (t < te - eps))
            np.random.seed(SEED)
            fit = main_analysis(prep_series(AfinoSeries((t[s] - t[s][0]) * DAY_S, f[s])),
                                model="pow_const_gauss")
            out[f"start_{si}/end_{ei}"] = (int(s.sum()), float(fit["BIC"]))
    return out


def edge_fingerprint(df):
    fn = CACHE / "edge_fingerprint.pkl"
    if fn.exists():
        res = pickle.loads(fn.read_bytes())
    else:
        jobs = [(int(r.TIC_ID), float(r.t_start), float(r.t_end)) for r in df.itertuples()]
        t0 = time.time()
        with ProcessPoolExecutor(WORKERS) as ex:
            res = list(ex.map(_edge_job, jobs))
        print(f"  [edge fingerprint] {4 * len(jobs)} model-1 fits in {time.time() - t0:.0f} s wall")
        fn.write_bytes(pickle.dumps(res))
    counts = Counter()
    any_exact = 0
    for row, out in zip(df.itertuples(), res):
        hits = [k for k, (n, b) in out.items() if abs(b - row.Best_Model_BIC) < 0.01]
        any_exact += bool(hits)
        counts.update(hits)
        cells = " | ".join(f"{k}: n={n} {b - row.Best_Model_BIC:+7.3f}" for k, (n, b) in out.items())
        print(f"  TIC {row.TIC_ID:>10} {cells}")
    print(f"  rows reproduced exactly (|d BIC_M1| < 0.01) by at least one edge choice: {any_exact}/21; "
          f"per choice: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    return counts


# --------------------------------------------------------------------------

def main():
    df = load_table()
    OUT.mkdir(exist_ok=True)

    # ---- 1. sanity check -------------------------------------------------
    print("=== 1. Sanity check: table arithmetic and 20 s light curves (tabulated window) ===")
    bad_arith = []
    n_short = n_gappy = 0
    sizes = []
    for row in df.itertuples():
        span = row.t_end - row.t_start
        ok_span = abs(span - (row.dur + row.ext)) < 2e-6  # 0.17 s
        ok_ext = abs(row.ext - 0.5 * row.Tau * row.dur) < 2e-6
        if not (ok_span and ok_ext):
            bad_arith.append(row.TIC_ID)
        lw = c.load_window(int(row.TIC_ID), row.t_start, row.t_end)
        lw26 = c.load_window(int(row.TIC_ID), row.t_start, row.t_end,
                             quality_bitmask="default", edge_tol_s=0.0)
        sizes.append(lw["file_bytes"])
        n_short += lw["n_points"] < 20
        n_gappy += lw["n_gaps"] > 0
        print(f"  TIC {row.TIC_ID:>10} S{lw['sector']:<3} Tau={row.Tau} "
              f"span=dur+ext:{ok_span} ext=0.5*Tau*dur:{ok_ext} covered:{lw['covered']} "
              f"points={lw['n_points']:>3} gaps={lw['n_gaps']} median_dt={lw['median_dt_s']:.2f}s"
              f"   (lightkurve-2.6 mask, exact edges: points={lw26['n_points']:>3} gaps={lw26['n_gaps']})")
    print(f"  arithmetic failures: {bad_arith or 'none'}; tabulated windows with <20 points: "
          f"{n_short}; with gaps: {n_gappy}")
    sizes = np.array(sizes) / 1e6
    print(f"  20 s light-curve files: median {np.median(sizes):.1f} MB "
          f"(range {sizes.min():.1f}-{sizes.max():.1f})")

    # ---- 2a. window cut ----------------------------------------------------
    print("\n=== 2a. Window cut: quality mask and edge cadences, AFINO default bounds ===")
    print("  As briefed (lightkurve 2.6 'default' mask, exact table edges, standardised flux):")
    briefed = run_config(df, "as_briefed", proc(None, standardise=True, quality_bitmask="default",
                                                edge_tol_s=0.0), tab_only=True)
    summarise(compare_tab_window(df, briefed), "as briefed")
    print("  Edge fingerprint (bitmask 175; d = our model-1 BIC minus tabulated Best_Model_BIC):")
    edge_fingerprint(df)

    # ---- 2 + 3. bounds ---------------------------------------------------
    print("\n=== 2/3. Tabulated window, bitmask 175, both edges inclusive, raw flux; bounds ===")
    cmps, scores = {}, {}
    full = run_config(df, DEFAULT_KEY, proc(None))
    for key, b in BOUND_SETS.items():
        res_k = full if key == DEFAULT_KEY else run_config(df, key, proc(b), tab_only=True)
        cmps[key] = compare_tab_window(df, res_k)
        scores[key] = summarise(cmps[key], key)
    best_key = max(scores, key=lambda k: (scores[k], k == DEFAULT_KEY))
    print(f"  best by (period matches, sigma matches, exact M1 BIC, -BIC error): {best_key}")
    print(f"\n  Per flare, {best_key}:")
    flare_table(cmps[best_key])
    cd = cmps[DEFAULT_KEY]
    print(f"\n  Width at a bound: table sigma == 0.05 in {int((cd.sigma_tab == 0.05).sum())} rows, "
          f"== 0.25 in {int((cd.sigma_tab == 0.25).sum())}; tuning sigma range "
          f"{df.sigma.min()}-{df.sigma.max()}")
    for key in BOUND_SETS:
        pin = cmps[key][cmps[key].sigma_tab == 0.05]
        print(f"    {key:<20} on those rows ours: {', '.join(f'{v:.3f}' for v in pin.sigma_ours)}")

    res = full if best_key == DEFAULT_KEY else run_config(df, best_key, proc(BOUND_SETS[best_key]))
    bounds = BOUND_SETS[best_key]

    # ---- 4. which window ---------------------------------------------------
    print(f"\n=== 4. All four windows per flare ({best_key}) ===")
    print("  T<tau><* if passes R1> P_ours / dBIC01 / dBIC21 / best")
    for row, r in zip(df.itertuples(), res):
        cells = []
        for w in r["windows"]:
            if w.get("error"):
                cells.append(f"T{w['tau']}: ERROR")
                continue
            mark = "*" if c.passes(w, RULES[R1]) else " "
            cells.append(f"T{w['tau']}{mark}{w['period_s']:6.1f}/{w['dbic_0_minus_1']:6.1f}/"
                         f"{w['dbic_2_minus_1']:6.1f}/{w['best_model']}")
        print(f"  TIC {row.TIC_ID:>10} tab Tau={row.Tau} | " + " | ".join(cells))

    print("\n  Tabulated Tau explained by (detection rule x which-window rule), of 21:")
    combo = {}
    for rname, rule in RULES.items():
        line = []
        for which in WHICH:
            p = proc(bounds, rule, which)
            n = sum(c.select_window(r["windows"], p) == int(row.Tau)
                    for row, r in zip(df.itertuples(), res))
            combo[(rname, which)] = n
            line.append(f"{which}={n:>2}")
        print(f"    {rname:<34} " + "  ".join(line))
    author = (R1, "smallest_tau_passing")
    print(f"  author's rule (shortest passing window, {R1}) explains {combo[author]}/21")
    best_combo = max(combo, key=lambda k: (combo[k], k == author))
    print(f"  best combination: {best_combo} explains {combo[best_combo]}/21")
    p_auth = proc(bounds, RULES[R1], "smallest_tau_passing")
    for row, r in zip(df.itertuples(), res):
        sel = c.select_window(r["windows"], p_auth)
        if sel != int(row.Tau):
            print(f"    mismatch TIC {row.TIC_ID}: tabulated Tau {row.Tau}, shortest passing {sel}")

    # ---- 5. detection rule -------------------------------------------------
    print("\n=== 5. Detection rule: rows satisfying it, table values vs our tabulated window ===")
    for rname, rule in RULES.items():
        tab_ok = sum(c.passes({"best_model": "m1" if (row.BIC_M0_M1 > 0 and row.BIC_M2_M1 > 0)
                               else "x", "dbic_0_minus_1": row.BIC_M0_M1,
                               "dbic_2_minus_1": row.BIC_M2_M1, "rchi2_m1": row.rchi2_M1}, rule)
                     for row in df.itertuples())
        ours_ok = sum(c.passes(win(r, int(row.Tau)), rule) for row, r in zip(df.itertuples(), res))
        print(f"  {rname:<34} table {tab_ok:>2}/21   ours {ours_ok:>2}/21")
    print(f"  table minima: BIC_M0_M1 {df.BIC_M0_M1.min():.2f}, BIC_M2_M1 {df.BIC_M2_M1.min():.2f}")

    # ---- 6. standardised vs raw ------------------------------------------
    print("\n=== 6. Standardised (paper) vs un-standardised flux, all 84 windows ===")
    std = run_config(df, best_key + "_standardised", proc(bounds, standardise=True))
    worst = {"P": 0.0, "sigma": 0.0, "dBIC01": 0.0, "dBIC21": 0.0}
    n_err_std = 0
    for r1, r2 in zip(res, std):
        for a, b in zip(r1["windows"], r2["windows"]):
            if b.get("error") or a.get("error"):
                n_err_std += bool(b.get("error"))
                if b.get("error"):
                    print(f"    standardised fit failed: TIC {r2['tic']} Tau {b['tau']}: {b['error']}")
                continue
            worst["P"] = max(worst["P"], abs(a["period_s"] - b["period_s"]))
            worst["sigma"] = max(worst["sigma"], abs(a["sigma"] - b["sigma"]))
            worst["dBIC01"] = max(worst["dBIC01"], abs(a["dbic_0_minus_1"] - b["dbic_0_minus_1"]))
            worst["dBIC21"] = max(worst["dBIC21"], abs(a["dbic_2_minus_1"] - b["dbic_2_minus_1"]))
    print("  largest absolute difference: " + ", ".join(f"{k} {v:.3g}" for k, v in worst.items())
          + f"; standardised failures {n_err_std}")
    print("  (the AFINO-normalised spectra agree to ~1e-14; differences are the optimiser landing "
          "in other local optima)")
    print(f"  {describe_change(res, std, 'standardised')}")

    # ---- 6b. seed sensitivity -----------------------------------------------
    print("\n=== 6b. Seed sensitivity: seed 2 vs seed 1, all 84 windows, frozen settings ===")
    s2 = run_config(df, best_key + "_seed2", proc(bounds, seed=2))
    print(f"  {describe_change(res, s2, 'seed 2')}")
    p_auth2 = proc(bounds, RULES[R1], "smallest_tau_passing", seed=2)
    n_tau2 = sum(c.select_window(r["windows"], p_auth2) == int(row.Tau)
                 for row, r in zip(df.itertuples(), s2))
    print(f"  with seed 2 the shortest-passing-window rule still picks the tabulated Tau in "
          f"{n_tau2}/21")

    # ---- data quality and timing over all windows --------------------------
    allw = [w for r in res for w in r["windows"]]
    fit_s = np.array([w["fit_s"] for w in allw if "fit_s" in w])
    cnt = Counter(h.split("(")[0] for w in allw for h in w.get("on_bound", []))
    print(f"\n  All {len(allw)} windows: with gaps {sum(w['n_gaps'] > 0 for w in allw)}, "
          f"<20 points {sum(w['n_points'] < 20 for w in allw)}, errors "
          f"{sum(bool(w.get('error')) for w in allw)}; any parameter on a bound "
          f"{sum(bool(w.get('on_bound')) for w in allw)} (model 1: "
          f"{sum(any(h.startswith('m1:') for h in w.get('on_bound', [])) for w in allw)}, bump width: "
          f"{sum(any('bump_width' in h for h in w.get('on_bound', [])) for w in allw)}); fit time per "
          f"window (3 models) median {np.median(fit_s):.1f} s, max {fit_s.max():.1f} s with "
          f"{WORKERS} in parallel")
    print("  bound hits by parameter: " + ", ".join(f"{k} {v}" for k, v in cnt.most_common()))

    # ---- 7. freeze -------------------------------------------------------
    rule_name, which = best_combo
    frozen = proc(bounds, RULES[rule_name], which)
    frozen.update({
        "gauss_bounds_label": best_key,
        "gauss_bounds_resolved": bounds if bounds is not None else [list(x) for x in D],
        "detection_rule_label": rule_name,
        "afino_commit": AFINO_COMMIT,
        "afino_version": "tag v1.0 (package metadata says 0.5)",
        "windows": "Tau = 0,1,2,3: [start, start + duration * (1 + Tau/2)], start fixed; all four run",
        "flux": "SPOC 20 s pdcsap_flux, quality bitmask 175 (lightkurve <= 2.5 'default'), "
                "NaN cadences dropped, no detrending, raw flux passed to AFINO",
        "period_tolerance": "max(Error_P (s), P_tab^2 * df), df = 1 / (n * dt_afino)",
        "tuned_on": TUNING_CSV.name,
        "frozen": time.strftime("%Y-%m-%d"),
    })
    (OUT / "v4b_frozen_procedure.json").write_text(json.dumps(frozen, indent=2))

    out = cmps[best_key].copy()
    sel_tau, sel_P, sel_match = [], [], []
    for row, r in zip(df.itertuples(), res):
        t = c.select_window(r["windows"], frozen)
        sel_tau.append(t)
        if t is None:
            sel_P.append(np.nan)
            sel_match.append(False)
        else:
            w = win(r, t)
            sel_P.append(w["period_s"])
            sel_match.append(abs(w["period_s"] - row.P) <= period_tol(row, w))
    out["frozen_selected_tau"] = sel_tau
    out["frozen_P"] = sel_P
    out["frozen_match"] = sel_match
    out["tab_window_detected"] = [c.passes(win(r, int(row.Tau)), frozen["detection_rule"])
                                  for row, r in zip(df.itertuples(), res)]
    out.to_csv(OUT / "v4b_tuning_comparison.csv", index=False)

    make_figure(df, res, out, frozen)

    # ---- 8. summary ------------------------------------------------------
    a = np.abs
    print("\n=== 8. Summary (frozen procedure, tuning flares) ===")
    print(f"  frozen: bounds {best_key}, rule '{rule_name}', window '{which}', seed {SEED}, "
          f"bitmask 175, edges inclusive +-1 s, raw flux")
    print(f"  end to end (frozen window choice): detection with period within tolerance "
          f"{int(out.frozen_match.sum())}/21; detected at all "
          f"{int(pd.notna(out.frozen_selected_tau).sum())}/21; selected Tau == tabulated "
          f"{int((out.frozen_selected_tau == out.Tau).sum())}/21")
    tw = out.tab_window_detected & out.P_match
    print(f"  tabulated window: detection with period within tolerance {int(tw.sum())}/21")
    print(f"  tabulated window |dP|: median {a(out.dP).median():.2f} s, worst {a(out.dP).max():.2f} s")
    d01, d21 = out.dBIC01_ours - out.dBIC01_tab, out.dBIC21_ours - out.dBIC21_tab
    print(f"  |d BIC_M0_M1|: median {a(d01).median():.2f}, worst {a(d01).max():.2f}")
    print(f"  |d BIC_M2_M1|: median {a(d21).median():.2f}, worst {a(d21).max():.2f}")
    print(f"  wrote {OUT / 'v4b_frozen_procedure.json'}, {OUT / 'v4b_tuning_comparison.csv'}, "
          f"{OUT / 'v4b_tuning_examples.png'}")


def make_figure(df, res, out, frozen):
    import matplotlib.pyplot as plt

    # Two flares reproduced most closely and the two furthest from the table,
    # so the figure is not a cherry-pick.
    order = (np.abs(out.dP) / out.P_tol).sort_values()
    picks = list(order.index[:2]) + list(order.index[-2:])
    colors = {"m0": "#257de0", "m1": "#f47230", "m2": "#00b894"}
    names = {"m0": "M0 power law", "m1": "M1 power law + bump", "m2": "M2 broken power law"}
    fig, axes = plt.subplots(4, 2, figsize=(11, 12.5))
    for ax_row, i in zip(axes, picks):
        row = df.iloc[i]
        tau = int(row.Tau)
        w = win(res[i], tau)
        lw = c.load_window(int(row.TIC_ID), row.t_start, row.t_end,
                           quality_bitmask=frozen["quality_bitmask"], edge_tol_s=frozen["edge_tol_s"])
        spec = c.window_spectrum(lw["times_s"], lw["flux"], frozen, w["params"])
        a0, a1 = ax_row
        a0.plot(lw["times_s"] / 60, lw["flux"], color="#333333", lw=1.2, marker="o", ms=2.5)
        a0.set_xlabel("minutes since window start")
        a0.set_ylabel("PDCSAP flux (e-/s)")
        a0.set_title(f"TIC {int(row.TIC_ID)}, Tau={tau}, {lw['n_points']} points", fontsize=10)
        a1.loglog(spec["f"], spec["power"], color="#9c9c9c", lw=1, label="data (AFINO-normalised)")
        for k in ("m0", "m1", "m2"):
            a1.loglog(spec["f"], spec[k], color=colors[k], lw=2, label=names[k])
        a1.axvline(1 / row.P, color="black", ls="--", lw=1.2, label=f"table P = {row.P:.1f} s")
        a1.axvline(1 / w["period_s"], color=colors["m1"], ls=":", lw=1.5,
                   label=f"ours P = {w['period_s']:.1f} s")
        a1.set_xlabel("frequency (Hz)")
        a1.set_ylabel("normalised power")
        a1.set_title(f"BIC M0-M1 table {row.BIC_M0_M1:.1f} / ours {w['dbic_0_minus_1']:.1f};  "
                     f"M2-M1 {row.BIC_M2_M1:.1f} / {w['dbic_2_minus_1']:.1f}", fontsize=9)
        a1.xaxis.set_minor_formatter(plt.NullFormatter())
        a1.legend(fontsize=7, frameon=False, loc="lower left")
        for ax in ax_row:
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(alpha=0.2, lw=0.5)
    fig.suptitle("V4b tuning: tabulated window, frozen procedure "
                 "(top two: closest to table; bottom two: furthest)", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "v4b_tuning_examples.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
