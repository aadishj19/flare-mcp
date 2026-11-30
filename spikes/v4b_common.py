"""V4 part (b) shared functions: AFINO on real TESS 20 s flares, following the
published four-window procedure (docs/verification.md, "Notes on the published
QPP table, for V4 part (b)").

Flare-agnostic: every function takes the flare and the procedure as arguments.
The tuning step (``v4b_tune.py``) works out the procedure on the 21 tuning
flares and freezes it in ``spikes/out/v4b_frozen_procedure.json``; the later
held-out step calls ``analyse_flare`` with that frozen dict, unchanged.

The published procedure, per flare:
1. tau = half the flare duration.
2. Four windows: [start, start + duration + k * tau] for k = 0, 1, 2, 3. The
   start never moves. (k is the table's ``Tau`` column.)
3. Each window's PDCSAP flux is standardised ((flux - mean) / std) and handed
   to AFINO with its three standard models (0: power law + constant, 1: same
   plus a Gaussian bump in ln f, 2: broken power law + constant).

A ``procedure`` is a plain JSON-able dict, for example::

    {
      "gauss_bounds": null,            # null = AFINO's defaults (go_gauss)
      "standardise": false,
      "quality_bitmask": 175,          # lightkurve <= 2.5 TESS "default"
      "edge_tol_s": 1.0,               # both window ends inclusive, +-1 s
      "detection_rule": {"m1_lowest_bic": true,
                         "min_dbic_0_minus_1": 10.0,
                         "min_dbic_2_minus_1": 0.0},
      "which_window": "smallest_tau_passing",
      "seed": 1
    }

Quality mask: lightkurve 2.6.0 (installed) widened the TESS "default"
bitmask to also drop ImpulsiveOutlier (512), Argabrightening (16) and
BadCalibrationExclude cadences. Versions 2.0 to 2.5 used 175 (AttitudeTweak,
SafeMode, CoarsePoint, EarthPoint, Desat, ManualExclude). The published table
is reproduced only with 175 (v4b_tune.py, step 2a), so it is passed explicitly.
"""

import time as _time
from pathlib import Path

# Importing the v4a driver sets MPLCONFIGDIR (so matplotlib's font cache does
# not land in HOME) and imports AFINO. Its demo only runs under __main__.
from v4a_afino_driver import (  # noqa: E402
    AFINO_DEFAULT_GAUSS_BOUNDS,
    PARAM_NAMES,
    run_afino,
)

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent
DEFAULT_DOWNLOAD_DIR = ROOT / ".data" / "mast"

CADENCE_S = 20.0
DAY_S = 86400.0
# TESS light-curve times are TBJD = BJD - 2457000. MAST's t_min / t_max are
# MJD = JD - 2400000.5, so MJD ~= TBJD + 56999.5 (BJD vs JD differs by at most
# ~8 minutes, irrelevant for picking a sector).
TBJD_TO_MJD = 56999.5

# Fixed bounds of AFINO models 0 and 2 (afino_model_fitting.go_plaw / go_bpow).
# They cannot be overridden through main_analysis; listed here only to flag
# fits that end on a bound.
M0_BOUNDS = [(-10.0, 10.0), (-1.0, 6.0), (-20.0, 10.0)]
M2_BOUNDS = [(None, None), (1.0, 9.0), (0.0033, 0.25), (1.0, 9.0), (None, None)]

# Number of windows of the published procedure (Tau = 0, 1, 2, 3).
TAUS = (0, 1, 2, 3)

# lightkurve's TESS "default" quality bitmask in versions 2.0 to 2.5.
LK_PRE26_DEFAULT_BITMASK = 175

DEFAULT_PROCEDURE = {
    "gauss_bounds": None,
    "standardise": False,
    "quality_bitmask": LK_PRE26_DEFAULT_BITMASK,
    "edge_tol_s": 1.0,
    "detection_rule": {"m1_lowest_bic": True,
                       "min_dbic_0_minus_1": 10.0,
                       "min_dbic_2_minus_1": 0.0},
    "which_window": "smallest_tau_passing",
    "seed": 1,
}


# --------------------------------------------------------------------------
# Light curves
# --------------------------------------------------------------------------

_LC_CACHE = {}  # (path, quality_bitmask) -> arrays


def _local_fast_files(tic, download_dir):
    pattern = f"*{int(tic):016d}*fast-lc.fits"
    return sorted(Path(download_dir).glob(f"mastDownload/TESS/*/{pattern}"))


def _read(path, quality_bitmask=LK_PRE26_DEFAULT_BITMASK):
    """Read a SPOC light curve (flux column pdcsap_flux, lightkurve's default)
    with ``quality_bitmask`` and return finite time and flux arrays.

    Cadences with non-finite time or flux are dropped (AFINO's FFT cannot take
    NaN); they are counted as gaps by ``load_window``.
    """
    import lightkurve as lk

    key = (str(path), quality_bitmask)
    if key not in _LC_CACHE:
        lc = lk.read(str(path), quality_bitmask=quality_bitmask)
        t = np.asarray(lc.time.value, dtype=float)
        f = np.ma.filled(np.ma.asarray(lc.flux.value, dtype=float), np.nan)
        ok = np.isfinite(t) & np.isfinite(f)
        _LC_CACHE[key] = (t[ok], f[ok], int(len(lc)), int((~ok).sum()), lc.meta.get("SECTOR"))
    return _LC_CACHE[key]


def find_lightcurve(tic, t_tbjd, download_dir=DEFAULT_DOWNLOAD_DIR):
    """Return (path, info) of the SPOC 20 s light curve of ``tic`` whose time
    range contains ``t_tbjd``. Uses an already-downloaded file when one covers
    the time; otherwise searches MAST and downloads the matching sector.
    """
    for path in _local_fast_files(tic, download_dir):
        t, _, _, _, sector = _read(path)
        if t.size and t.min() <= t_tbjd <= t.max():
            return path, {"sector": sector, "from_cache": True,
                          "file_bytes": path.stat().st_size, "download_s": 0.0}

    import lightkurve as lk

    t0 = _time.time()
    sr = lk.search_lightcurve(f"TIC {int(tic)}", mission="TESS", author="SPOC", exptime=20)
    search_s = _time.time() - t0
    if len(sr) == 0:
        raise LookupError(f"TIC {tic}: no SPOC 20 s light curve at MAST")
    t_mjd = t_tbjd + TBJD_TO_MJD
    tmin = np.asarray(sr.table["t_min"], dtype=float)
    tmax = np.asarray(sr.table["t_max"], dtype=float)
    hit = np.where((tmin - 0.01 <= t_mjd) & (t_mjd <= tmax + 0.01))[0]
    if hit.size != 1:
        raise LookupError(f"TIC {tic}: {hit.size} SPOC 20 s products cover TBJD {t_tbjd}")
    t0 = _time.time()
    lc = sr[int(hit[0])].download(download_dir=str(download_dir))
    download_s = _time.time() - t0
    path = Path(lc.meta["FILENAME"])
    return path, {"sector": lc.meta.get("SECTOR"), "from_cache": False,
                  "file_bytes": path.stat().st_size, "download_s": download_s,
                  "search_s": search_s}


def load_window(tic, t_start, t_end, download_dir=DEFAULT_DOWNLOAD_DIR,
                quality_bitmask=LK_PRE26_DEFAULT_BITMASK, edge_tol_s=1.0):
    """Cut the window [t_start - edge_tol_s, t_end + edge_tol_s] (TBJD, both
    ends inclusive) out of the SPOC 20 s PDCSAP light curve of ``tic``.

    Flare start and end times are cadence time stamps; the table rounds them to
    1e-6 day (0.09 s), so an exact comparison would drop an edge cadence at
    random. The 1 s tolerance keeps both edge cadences (half a cadence is 10 s,
    so no extra cadence can enter).

    Returns a dict with
      times_s      : seconds since the first point in the window
      flux         : raw pdcsap flux (not normalised, not detrended)
      n_points     : number of cadences used
      median_dt_s  : median time step in seconds
      n_gaps       : missing 20 s cadences inside the window (between points,
                     plus any missing at the two window edges), i.e. cadences
                     removed by the default quality mask, NaN flux, or absent
      covered      : the light curve spans the whole window
      file, sector, file_bytes, download_s, from_cache
    """
    path, info = find_lightcurve(tic, t_start, download_dir)
    t, f, _, _, _ = _read(path, quality_bitmask)
    tol = edge_tol_s / DAY_S
    sel = (t >= t_start - tol) & (t <= t_end + tol)
    tw, fw = t[sel], f[sel]
    out = dict(info)
    out["file"] = str(path)
    out["covered"] = bool(t.min() <= t_start and t.max() >= t_end)
    out["n_points"] = int(tw.size)
    if tw.size < 2:
        out.update(times_s=(tw - tw[0]) * DAY_S if tw.size else tw, flux=fw,
                   median_dt_s=float("nan"), n_gaps=-1)
        return out
    dts = np.diff(tw) * DAY_S
    internal = int(np.sum(np.maximum(np.rint(dts / CADENCE_S) - 1, 0)))
    edge = int(np.floor(((tw[0] - t_start) * DAY_S + edge_tol_s) / CADENCE_S)
               + np.floor(((t_end - tw[-1]) * DAY_S + edge_tol_s) / CADENCE_S))
    out.update(times_s=(tw - tw[0]) * DAY_S, flux=fw,
               median_dt_s=float(np.median(dts)), n_gaps=internal + max(edge, 0))
    return out


# --------------------------------------------------------------------------
# AFINO per window
# --------------------------------------------------------------------------

def standardise(flux):
    flux = np.asarray(flux, dtype=float)
    return (flux - flux.mean()) / flux.std()


def _on_bounds(values, bounds, names, tol_frac=1e-4):
    hits = []
    for v, (lo, hi), name in zip(values, bounds, names):
        width = (hi - lo) if (lo is not None and hi is not None) else 1.0
        tol = tol_frac * width
        if lo is not None and abs(v - lo) <= tol:
            hits.append(f"{name}=low({lo})")
        if hi is not None and abs(v - hi) <= tol:
            hits.append(f"{name}=high({hi})")
    return hits


def fit_window(times_s, flux, procedure, seed):
    """Run AFINO models 0, 1, 2 on one window and return a flat dict.

    With standardise=True the flux is (flux - mean) / std before AFINO, as in
    the paper. AFINO then divides by the mean again, which is ~1e-17 and can be
    exactly 0.0, in which case every fit is NaN and AFINO raises
    UnboundLocalError. Un-standardised flux gives the same spectrum (step 6 of
    v4b_tune.py) without that failure.
    """
    y = standardise(flux) if procedure.get("standardise", False) else np.asarray(flux, float)
    bounds = procedure.get("gauss_bounds")
    bounds = [tuple(b) for b in bounds] if bounds is not None else None
    t0 = _time.time()
    r = run_afino(times_s, y, seed=seed, gauss_bounds=bounds)
    fit_s = _time.time() - t0
    m = r["models"]
    p1 = list(m["m1"]["params"].values())
    used_m1 = bounds if bounds is not None else AFINO_DEFAULT_GAUSS_BOUNDS
    on_bound = (["m0:" + h for h in _on_bounds(list(m["m0"]["params"].values()), M0_BOUNDS, PARAM_NAMES[0])]
                + ["m1:" + h for h in _on_bounds(p1, used_m1, PARAM_NAMES[1])]
                + ["m2:" + h for h in _on_bounds(list(m["m2"]["params"].values()), M2_BOUNDS, PARAM_NAMES[2])])
    n = len(times_s)
    dt_afino = float(times_s[-1] - times_s[0]) / (n - 1)  # AFINO assumes even sampling
    bics = {k: m[k]["BIC"] for k in ("m0", "m1", "m2")}
    return {
        "period_s": r["bump"]["period_s"],
        "sigma": m["m1"]["params"]["bump_width_ln_f"],
        "dbic_0_minus_1": r["dBIC_0_minus_1"],
        "dbic_2_minus_1": r["dBIC_2_minus_1"],
        "bic_m0": bics["m0"], "bic_m1": bics["m1"], "bic_m2": bics["m2"],
        "best_model": min(bics, key=bics.get),
        "rchi2_m0": m["m0"]["rchi2"], "rchi2_m1": m["m1"]["rchi2"], "rchi2_m2": m["m2"]["rchi2"],
        "m1_index": m["m1"]["params"]["index"],
        "params": {k: list(m[k]["params"].values()) for k in ("m0", "m1", "m2")},
        "n_freq": r["frequencies_hz"]["n"],
        "df_hz": 1.0 / (n * dt_afino),
        "on_bound": on_bound,
        "fit_s": fit_s,
    }


def passes(w, rule):
    """Does window result ``w`` meet the detection ``rule`` (a dict)?"""
    if w is None or w.get("error"):
        return False
    if rule.get("m1_lowest_bic", True) and w["best_model"] != "m1":
        return False
    if w["dbic_0_minus_1"] <= rule.get("min_dbic_0_minus_1", -np.inf):
        return False
    if w["dbic_2_minus_1"] <= rule.get("min_dbic_2_minus_1", -np.inf):
        return False
    if "max_rchi2_m1" in rule and w["rchi2_m1"] > rule["max_rchi2_m1"]:
        return False
    return True


def select_window(windows, procedure):
    """Pick the reported window among the passing ones. Returns its Tau or None.

    which_window:
      "smallest_tau_passing"  shortest window that passes (the author's recollection)
      "largest_dbic0_passing" passing window with the largest BIC(M0) - BIC(M1)
      "largest_dbic2_passing" passing window with the largest BIC(M2) - BIC(M1)
      "largest_tau_passing"   longest window that passes
    """
    rule = procedure["detection_rule"]
    ok = [w for w in windows if passes(w, rule)]
    if not ok:
        return None
    how = procedure["which_window"]
    if how == "smallest_tau_passing":
        return min(w["tau"] for w in ok)
    if how == "largest_tau_passing":
        return max(w["tau"] for w in ok)
    if how == "largest_dbic0_passing":
        return max(ok, key=lambda w: w["dbic_0_minus_1"])["tau"]
    if how == "largest_dbic2_passing":
        return max(ok, key=lambda w: w["dbic_2_minus_1"])["tau"]
    raise ValueError(f"unknown which_window {how!r}")


def analyse_flare(tic, t_start, duration_days, procedure, seed=None, taus=TAUS):
    """Run the published four-window procedure on one flare.

    Returns {"windows": [one dict per Tau], "selected_tau": Tau or None,
    "detected": bool}. Each window dict has the window bounds, the data
    summary from ``load_window`` (n_points, n_gaps, median_dt_s), and the
    AFINO result from ``fit_window`` plus ``passes``. By default all four
    windows are fitted and returned; ``taus`` is only for tuning shortcuts
    (selected_tau is then chosen among the windows run).
    """
    seed = procedure.get("seed", 1) if seed is None else seed
    tau_days = duration_days / 2.0
    windows = []
    for k in taus:
        t_end = t_start + duration_days + k * tau_days
        lw = load_window(tic, t_start, t_end,
                         quality_bitmask=procedure.get("quality_bitmask", LK_PRE26_DEFAULT_BITMASK),
                         edge_tol_s=procedure.get("edge_tol_s", 1.0))
        w = {"tau": k, "t_start": t_start, "t_end": t_end,
             "n_points": lw["n_points"], "n_gaps": lw["n_gaps"],
             "median_dt_s": lw["median_dt_s"], "covered": lw["covered"],
             "sector": lw["sector"]}
        try:
            w.update(fit_window(lw["times_s"], lw["flux"], procedure, seed))
            w["passes"] = passes(w, procedure["detection_rule"])
        except Exception as exc:  # report, never hide
            w.update(error=f"{type(exc).__name__}: {exc}", passes=False)
        windows.append(w)
    sel = select_window(windows, procedure)
    return {"tic": int(tic), "t_start": t_start, "duration_days": duration_days,
            "windows": windows, "selected_tau": sel, "detected": sel is not None}


# --------------------------------------------------------------------------
# Spectra, for plots
# --------------------------------------------------------------------------

def window_spectrum(times_s, flux, procedure, params):
    """AFINO's prepared spectrum of one window and the three fitted models.

    ``params`` is the ``params`` entry of a ``fit_window`` result.
    """
    from afino import afino_spectral_models as sm
    from afino.afino_series import AfinoSeries, prep_series

    y = standardise(flux) if procedure.get("standardise", False) else np.asarray(flux, float)
    ts = prep_series(AfinoSeries(np.asarray(times_s, float), y))
    f = ts.PowerSpectrum.frequencies.positive
    return {"f": f, "power": ts.PowerSpectrum.Npower,
            "m0": sm.pow_const(params["m0"], f),
            "m1": sm.pow_const_gauss(params["m1"], f),
            "m2": sm.bpow_const(params["m2"], f)}
