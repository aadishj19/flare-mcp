"""V2 shared functions: AltaiPony on TESS SPOC 2-minute data, scored against
Guenther et al. 2020 (VizieR J/AJ/159/60, table 1).

Star-agnostic: every function takes the star and the settings as arguments.
The criteria (match rule, size floor, pass numbers) are fixed in
docs/verification.md, section "V2: AltaiPony on 2-minute data"; this module
implements them and nothing is tuned here.

The later scoring step calls ``score(tic, sector, catalogue_path, settings)``
with the settings frozen in ``spikes/out/v2_frozen_settings.json``.
"""

import copy
import time as _time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DEFAULT_DOWNLOAD_DIR = ROOT / ".data" / "mast"

# TESS times in SPOC light curves are BTJD = BJD - 2457000.
BTJD_OFFSET = 2457000.0
# Match rule: the detection's start-to-stop interval is widened by 2 minutes
# on each side (fixed in docs/verification.md).
MATCH_PAD_DAYS = 2.0 / (24 * 60)
# Pass numbers (fixed in docs/verification.md).
PASS_RECALL = 0.80
PASS_EXTRAS_PER_DAY = 2.0


# --------------------------------------------------------------------------
# Loading and cleaning
# --------------------------------------------------------------------------

def load_lightcurve(tic, sector, exptime=120, quality_bitmask="default",
                    flux_column="pdcsap_flux", download_dir=DEFAULT_DOWNLOAD_DIR):
    """Download (or reuse) the SPOC light curve of ``tic`` in ``sector`` with
    exposure time ``exptime`` seconds, clean it, and return
    ``(FlareLightCurve, info)``.

    Flux column: ``flux_column`` (default ``pdcsap_flux``, the SPOC
    systematics-corrected flux, which lightkurve also uses by default).

    Cleaning: the file is read with no quality mask, then every cadence whose
    QUALITY has a bit in lightkurve's ``quality_bitmask`` (default "default":
    attitude tweak, safe mode, coarse point, earth point, argabrightening,
    desaturation, manual exclude, impulsive outlier, bad calibration) is
    dropped, then every cadence with a non-finite time, flux or flux error.
    """
    import lightkurve as lk
    from lightkurve.utils import TessQualityFlags
    from altaipony.lcio import to_flare_lightcurve

    sr = lk.search_lightcurve(f"TIC {tic}", mission="TESS", sector=sector)
    authors = np.array(sr.table["author"]).astype(str)
    exptimes = np.array(sr.table["exptime"]).astype(float)
    sel = (authors == "SPOC") & (exptimes == float(exptime))
    if sel.sum() != 1:
        raise ValueError(f"Expected one SPOC {exptime}s product for TIC {tic} "
                         f"sector {sector}, found {sel.sum()}")
    raw = sr[sel][0].download(download_dir=str(download_dir),
                              quality_bitmask="none", flux_column=flux_column)
    path = raw.meta.get("FILENAME")

    n_raw = len(raw)
    quality = np.asarray(raw.quality.value, dtype=int)
    bitmask = TessQualityFlags.create_quality_mask(quality, bitmask=quality_bitmask)
    # create_quality_mask returns True for cadences to KEEP
    lc = raw[bitmask]
    n_quality = int(n_raw - len(lc))

    t =np.asarray(lc.time.value, dtype=float)
    f = np.ma.filled(np.ma.asarray(lc.flux.value, dtype=float), np.nan)
    e = np.ma.filled(np.ma.asarray(lc.flux_err.value, dtype=float), np.nan)
    ok = np.isfinite(t) & np.isfinite(f) & np.isfinite(e)
    lc = lc[ok]
    n_nan = int((~ok).sum())

    flc = to_flare_lightcurve(lc)
    cadence_s = float(flc.meta["cadence"])
    info = {
        "tic": int(tic),
        "sector": int(sector),
        "exptime_s": int(exptime),
        "file": str(path),
        "flux_column": flux_column,
        "quality_bitmask": quality_bitmask,
        "n_raw": int(n_raw),
        "n_dropped_quality": n_quality,
        "n_dropped_nonfinite": n_nan,
        "n_valid": int(len(flc)),
        "cadence_s": cadence_s,
        "observing_days": observing_days(len(flc), cadence_s),
    }
    return flc, info


def observing_days(n_valid, cadence_s):
    """Observing days = number of valid cadences x cadence."""
    return float(n_valid) * float(cadence_s) / 86400.0


# --------------------------------------------------------------------------
# AltaiPony
# --------------------------------------------------------------------------

def detrend(flc, detrend_kwargs):
    """Detrend a copy of ``flc`` with ``FlareLightCurve.detrend(**detrend_kwargs)``
    (at this AltaiPony commit: ``custom_detrending``, the GP pipeline)."""
    out = copy.deepcopy(flc)
    return out.detrend(**dict(detrend_kwargs or {}))


def find_flares(detrended_flc, find_kwargs):
    """Run ``FlareLightCurve.find_flares(**find_kwargs)`` on a copy of an
    already detrended light curve and return the flare table (DataFrame)."""
    out = copy.deepcopy(detrended_flc)
    out = out.find_flares(**dict(find_kwargs or {}))
    return out.flares.reset_index(drop=True)


def run_altaipony(flc, settings):
    """Detrend + find_flares with ``settings`` ({"detrend": {...},
    "find_flares": {...}}). Returns ``(detrended_flc, flares, seconds)``."""
    t0 = _time.perf_counter()
    d = detrend(flc, settings.get("detrend", {}))
    flares = find_flares(d, settings.get("find_flares", {}))
    return d, flares, _time.perf_counter() - t0


# --------------------------------------------------------------------------
# Scatter, catalogue, matching
# --------------------------------------------------------------------------

def point_to_point_scatter(detrended_flux):
    """Robust point-to-point scatter, relative to the median flux:
    1.4826 x MAD of first differences of the detrended flux, / sqrt(2),
    / median(detrended flux)."""
    f = np.asarray(getattr(detrended_flux, "value", detrended_flux), dtype=float)
    f = f[np.isfinite(f)]
    d = np.diff(f)
    mad = np.median(np.abs(d - np.median(d)))
    return float(1.4826 * mad / np.sqrt(2.0) / np.median(f))


def read_catalogue(catalogue_path, tic, sector):
    """Read a VizieR TSV of Guenther et al. 2020 table 1 (header row, units
    row, dashes row, then data) and return the rows of ``tic`` in ``sector``
    with ``tpeak_btjd = tpeak - 2457000``."""
    df = pd.read_csv(catalogue_path, sep="\t", skiprows=[1, 2], dtype=str)
    df.columns = [c.strip() for c in df.columns]
    df = df.apply(lambda c: c.str.strip())
    for c in ["TIC", "Sec", "Outbst", "Flare"]:
        df[c] = df[c].astype(int)
    for c in ["tpeak", "e_tpeak", "Amp", "FWHMdt"]:
        df[c] = df[c].astype(float)
    df = df[(df["TIC"] == int(tic)) & (df["Sec"] == int(sector))].reset_index(drop=True)
    df["tpeak_btjd"] = df["tpeak"] - BTJD_OFFSET
    return df


def match(catalogue, flares, scatter, k, obs_days, pad_days=MATCH_PAD_DAYS):
    """Apply the fixed V2 rule.

    - Floor: a catalogue flare counts if Amp / scatter >= k.
    - Recovered: its peak lies in [tstart - 2 min, tstop + 2 min] of some
      detection.
    - Extra: a detection with no catalogue peak (any catalogue flare, above or
      below the floor) inside its widened interval.
    """
    tpk = catalogue["tpeak_btjd"].to_numpy(float)
    amp = catalogue["Amp"].to_numpy(float)
    above = amp / scatter >= k
    if len(flares):
        lo = flares["tstart"].to_numpy(float) - pad_days
        hi = flares["tstop"].to_numpy(float) + pad_days
        inside = (tpk[:, None] >= lo[None, :]) & (tpk[:, None] <= hi[None, :])
    else:
        inside = np.zeros((len(tpk), 0), dtype=bool)
    cat_recovered = inside.any(axis=1)
    det_matched = inside.any(axis=0)
    n_above = int(above.sum())
    n_rec = int((cat_recovered & above).sum())
    n_extra = int((~det_matched).sum())
    return {
        "k": k,
        "n_catalogue": int(len(tpk)),
        "n_catalogue_above_floor": n_above,
        "n_catalogue_below_floor": int(len(tpk) - n_above),
        "n_recovered_above_floor": n_rec,
        "n_recovered_any": int(cat_recovered.sum()),
        "n_detections": int(len(det_matched)),
        "n_extra": n_extra,
        "observing_days": float(obs_days),
        "recall": (n_rec / n_above) if n_above else float("nan"),
        "extras_per_day": n_extra / obs_days,
        "cat_recovered": cat_recovered,
        "cat_above": above,
        "det_matched": det_matched,
    }


def public(result):
    """Drop the per-row arrays from a ``match`` result (for JSON / CSV)."""
    return {k: v for k, v in result.items()
            if k not in ("cat_recovered", "cat_above", "det_matched")}


def score(tic, sector, catalogue_path, settings):
    """Load, clean, detrend, detect and score one star with frozen settings.

    ``settings`` keys: "clean" ({exptime, quality_bitmask, flux_column}),
    "detrend" (kwargs of FlareLightCurve.detrend), "find_flares" (kwargs of
    FlareLightCurve.find_flares), "k" (size floor in scatter units).
    Returns a dict with the numbers and the pass verdict.
    """
    clean = dict(settings.get("clean", {}))
    flc, info = load_lightcurve(tic, sector, **clean)
    d, flares, secs = run_altaipony(flc, settings)
    scatter = point_to_point_scatter(d.detrended_flux)
    cat = read_catalogue(catalogue_path, tic, sector)
    res = match(cat, flares, scatter, settings["k"], info["observing_days"])
    out = {**info, "scatter_rel": scatter, "seconds_detrend_detect": secs,
           **public(res)}
    out["pass_recall"] = bool(out["recall"] >= PASS_RECALL)
    out["pass_extras"] = bool(out["extras_per_day"] <= PASS_EXTRAS_PER_DAY)
    out["pass"] = out["pass_recall"] and out["pass_extras"]
    return out
