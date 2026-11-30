"""V3 shared functions: AltaiPony on TESS SPOC 20-second data.

Star-agnostic: every function takes the star, the sector and the settings as
arguments. The criteria (match rule, references, pass numbers, mirrored false
alarm test) are fixed in docs/verification.md, section "V3: AltaiPony on
20-second data"; this module implements them and nothing is tuned here. The
later held-out step calls the four public functions unchanged with the
settings frozen in ``spikes/out/v3_frozen_settings.json``:

- ``recall_vs_2min(tic, sector, settings_20s, settings_2min)``
- ``recall_vs_catalogue(tic, catalogue_path, settings_20s)``
- ``false_alarms_mirrored(tic, sector, settings_20s)``
- ``timing(tic, sector, settings_20s)``

Settings have the V2 layout: ``{"clean": {exptime, quality_bitmask,
flux_column}, "detrend": {kwargs of FlareLightCurve.detrend}, "find_flares":
{kwargs of FlareLightCurve.find_flares}}``. ``quality_bitmask`` is either a
lightkurve name ("default", ...) or an integer bitmask.

The lower-level helpers (``detect``, ``mirror``, ``peak_times``,
``recovered``, ``catalogue_by_sector``) are what the public functions are
built from; the tuning script uses the same helpers with cached detrending, so
tuning and held-out scoring run the same code.
"""

import copy
import sys
import time as _time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2_common as v2  # noqa: E402

ROOT = v2.ROOT
DEFAULT_DOWNLOAD_DIR = v2.DEFAULT_DOWNLOAD_DIR
# Match rule (fixed in docs/verification.md, same as V2): a reference peak is
# recovered if it lies inside a detection's [tstart, tstop] widened by 2
# minutes on each side.
MATCH_PAD_DAYS = v2.MATCH_PAD_DAYS
# Pass numbers (fixed in docs/verification.md).
PASS_RECALL_2MIN = 0.80
PASS_RECALL_CATALOGUE = 0.80
PASS_MIRRORED_PER_DAY = 2.0

# lightkurve TESS quality flags: the default mask without bit 10 (value 512,
# "Impulsive outlier"). Applied with TessQualityFlags.create_quality_mask, a
# cadence is dropped if it has ANY bit of the mask, so a cadence flagged as
# impulsive outlier AND e.g. coarse point is still dropped; only cadences
# whose sole default-mask flag is "impulsive outlier" are kept.
def keep_impulsive_bitmask():
    from lightkurve.utils import TessQualityFlags as Q
    return int(Q.DEFAULT_BITMASK & ~Q.ImpulsiveOutlier)


# --------------------------------------------------------------------------
# Loading, detrending, detecting
# --------------------------------------------------------------------------

def load(tic, sector, settings, retries=5):
    """Load and clean one light curve with ``settings["clean"]`` via
    ``v2_common.load_lightcurve``. Returns ``(flc, info)``. Network errors
    from MAST (dropped connections when several searches run at once) are
    retried with a growing wait; any other error is raised at once."""
    import requests
    for attempt in range(retries):
        try:
            return v2.load_lightcurve(tic, sector, **dict(settings.get("clean", {})))
        except (requests.exceptions.RequestException, ConnectionError, OSError):
            if attempt == retries - 1:
                raise
            _time.sleep(10 * (attempt + 1))


def detrend(flc, settings):
    """Detrended copy of ``flc`` (``settings["detrend"]``) and seconds taken."""
    t0 = _time.perf_counter()
    d = v2.detrend(flc, settings.get("detrend", {}))
    return d, _time.perf_counter() - t0


def detect(detrended_flc, find_kwargs):
    """Run ``FlareLightCurve.find_flares(**find_kwargs)`` on a copy of a
    detrended light curve. Returns ``(flc_after, flares, seconds)``;
    ``flc_after`` carries the ``it_med`` and ``cont_windows`` that
    find_flares used, ``flares`` gets a ``tpeak`` column (time of the highest
    detrended flux between istart and istop, inclusive)."""
    t0 = _time.perf_counter()
    out = copy.deepcopy(detrended_flc)
    out = out.find_flares(**dict(find_kwargs or {}))
    secs = _time.perf_counter() - t0
    flares = out.flares.reset_index(drop=True)
    # AltaiPony fills ed_rec / ampl_rec with astropy (masked) quantities;
    # store plain floats so the table can be written to CSV / JSON.
    for col in ("ed_rec", "ed_rec_err", "ampl_rec"):
        if col in flares:
            flares[col] = [_plain_float(v) for v in flares[col]]
    flares["tpeak"] = peak_times(out, flares)
    return out, flares, secs


def _plain_float(v):
    """float from a number, an astropy Quantity or a Masked Quantity
    (a masked value becomes nan)."""
    v = getattr(v, "value", v)
    mask = getattr(v, "mask", False)
    if np.ndim(mask) == 0 and bool(mask):
        return float("nan")
    v = getattr(v, "unmasked", v)
    return float(np.asarray(v, dtype=float))


def peak_times(detrended_flc, flares):
    """Peak time of each detection: time of the maximum detrended flux over
    cadences istart..istop (inclusive)."""
    if len(flares) == 0:
        return np.array([], dtype=float)
    t = np.asarray(detrended_flc.time.value, float)
    f = np.asarray(getattr(detrended_flc.detrended_flux, "value",
                           detrended_flc.detrended_flux), float)
    out = []
    for a, b in zip(flares["istart"].astype(int), flares["istop"].astype(int)):
        seg = f[a:b + 1]
        j = a + int(np.nanargmax(seg)) if np.isfinite(seg).any() else a
        out.append(t[j])
    return np.array(out, dtype=float)


def mirror(detrended_flc):
    """Copy of a detrended light curve with its detrended flux mirrored about
    its median: new = 2 * median - flux. ``detrended_flux_err`` is kept.

    What this measures: real flares only go up, so after mirroring they become
    dips and cannot be detected; whatever find_flares still reports is a
    noise excursion that looks as flare-like as the detector requires, i.e. a
    false alarm rate of the detection settings on this light curve's own
    noise (including correlated noise and detrending leftovers).
    What it does NOT measure: false alarms caused by positive non-flare
    features (they become dips here), and it is not a pure noise test either:
    any real DIP in the detrended flux (an eclipse, a transit, a downward
    detrending overshoot next to a large flare or a sharp modulation peak)
    becomes an upward bump and can be "detected". So a mirrored detection is
    either a noise false alarm or a real dip; it is an upper bound on the
    noise false alarms of the symmetric part of the noise."""
    m = copy.deepcopy(detrended_flc)
    f = m.detrended_flux
    med = np.nanmedian(np.asarray(getattr(f, "value", f), float))
    m.detrended_flux = 2.0 * med - f
    return m


def recovered(ref_peaks, flares, pad_days=MATCH_PAD_DAYS):
    """Boolean per reference peak: inside some detection's
    [tstart - pad, tstop + pad]."""
    ref_peaks = np.asarray(ref_peaks, float)
    if len(flares) == 0 or len(ref_peaks) == 0:
        return np.zeros(len(ref_peaks), dtype=bool)
    lo = flares["tstart"].to_numpy(float) - pad_days
    hi = flares["tstop"].to_numpy(float) + pad_days
    return ((ref_peaks[:, None] >= lo[None, :]) & (ref_peaks[:, None] <= hi[None, :])).any(axis=1)


# --------------------------------------------------------------------------
# Catalogue (Joshi et al. 2025, 20 s flare list)
# --------------------------------------------------------------------------

def read_catalogue(catalogue_path, tic):
    """Rows of ``tic`` only (filtered right after reading), with short column
    names. Times are BTJD (BJD - 2457000), like the light curve."""
    df = pd.read_csv(catalogue_path)
    df = df[df["TIC_ID"].astype(int) == int(tic)].reset_index(drop=True)
    return df.rename(columns={
        "TIC_ID": "tic", "T_eff (K)": "teff", "Start_time (TBJD)": "tstart",
        "End_time (TBJD)": "tstop", "Peak_time (TBJD)": "tpeak",
        "Amplitude": "amp", "Duration (days)": "dur_d",
        "Flare_energy (erg)": "energy_erg", "ED (s)": "ed_s"})


def sectors_20s(tic):
    """SPOC 20 s products of ``tic``: DataFrame of sector, t_min, t_max
    (BTJD, from the MAST observation table) and file size in bytes."""
    import lightkurve as lk
    sr = lk.search_lightcurve(f"TIC {tic}", mission="TESS")
    t = sr.table
    sel = (np.array(t["author"]).astype(str) == "SPOC") & (np.array(t["exptime"]).astype(float) == 20.0)
    t = t[sel]
    mjd_to_btjd = 2400000.5 - v2.BTJD_OFFSET
    return pd.DataFrame({
        "sector": np.array(t["sequence_number"]).astype(int),
        "t_min": np.array(t["t_min"]).astype(float) + mjd_to_btjd,
        "t_max": np.array(t["t_max"]).astype(float) + mjd_to_btjd,
        "size": np.array(t["size"]).astype(int),
    }).sort_values("sector").reset_index(drop=True)


def catalogue_by_sector(tic, catalogue_path):
    """Assign each catalogue flare of ``tic`` to the 20 s sector whose MAST
    time range contains its peak. Returns ``(catalogue_with_sector_column,
    sectors_table)``; flares outside every 20 s sector get sector -1."""
    cat = read_catalogue(catalogue_path, tic)
    secs = sectors_20s(tic)
    sec_of = np.full(len(cat), -1, dtype=int)
    for _, r in secs.iterrows():
        inside = (cat["tpeak"].to_numpy() >= r.t_min) & (cat["tpeak"].to_numpy() <= r.t_max)
        sec_of[inside] = int(r.sector)
    cat["sector"] = sec_of
    return cat, secs


# --------------------------------------------------------------------------
# The three measures and timing (public, called unchanged by the held-out step)
# --------------------------------------------------------------------------

def recall_vs_2min(tic, sector, settings_20s, settings_2min):
    """Detect at 2 min with ``settings_2min`` (the frozen V2 settings) and at
    20 s with ``settings_20s`` on the same star and sector. A 2-min detection
    is recovered if its peak time lies inside a 20 s detection's
    [tstart, tstop] widened by 2 minutes each side."""
    flc2, info2 = load(tic, sector, settings_2min)
    d2, _ = detrend(flc2, settings_2min)
    _, fl2, _ = detect(d2, settings_2min.get("find_flares", {}))
    flc20, info20 = load(tic, sector, settings_20s)
    d20, _ = detrend(flc20, settings_20s)
    _, fl20, _ = detect(d20, settings_20s.get("find_flares", {}))
    rec = recovered(fl2["tpeak"].to_numpy(), fl20)
    n2 = int(len(fl2))
    return {
        "tic": int(tic), "sector": int(sector),
        "n_2min_detections": n2,
        "n_2min_recovered": int(rec.sum()),
        "recall": (rec.sum() / n2) if n2 else float("nan"),
        "n_20s_detections": int(len(fl20)),
        "observing_days_20s": info20["observing_days"],
        "observing_days_2min": info2["observing_days"],
    }


def recall_vs_catalogue(tic, catalogue_path, settings_20s):
    """Recovery of the catalogue flares of ``tic`` over all its 20 s sectors
    that contain catalogue flares, with the same match rule (catalogue peak
    time). Returns per-sector counts and the pooled recall."""
    cat, _ = catalogue_by_sector(tic, catalogue_path)
    per_sector = []
    for sector in sorted(s for s in cat["sector"].unique() if s >= 0):
        sub = cat[cat["sector"] == sector]
        flc, info = load(tic, sector, settings_20s)
        d, _ = detrend(flc, settings_20s)
        _, fl, _ = detect(d, settings_20s.get("find_flares", {}))
        rec = recovered(sub["tpeak"].to_numpy(), fl)
        per_sector.append({"sector": int(sector), "n_catalogue": int(len(sub)),
                           "n_recovered": int(rec.sum()),
                           "n_20s_detections": int(len(fl)),
                           "observing_days": info["observing_days"]})
    n = sum(r["n_catalogue"] for r in per_sector)
    k = sum(r["n_recovered"] for r in per_sector)
    return {"tic": int(tic), "per_sector": per_sector,
            "n_catalogue_outside_20s_sectors": int((cat["sector"] < 0).sum()),
            "n_catalogue": n, "n_recovered": k,
            "recall": (k / n) if n else float("nan")}


def false_alarms_mirrored(tic, sector, settings_20s):
    """Detrend the 20 s light curve as usual, mirror the detrended flux about
    its median (see ``mirror`` for what this does and does not measure), and
    run only find_flares with the same settings on the mirrored curve.
    Returns the mirrored detections and detections per observing day."""
    flc, info = load(tic, sector, settings_20s)
    d, _ = detrend(flc, settings_20s)
    _, fl, _ = detect(mirror(d), settings_20s.get("find_flares", {}))
    return {"tic": int(tic), "sector": int(sector),
            "n_mirrored_detections": int(len(fl)),
            "observing_days": info["observing_days"],
            "mirrored_per_day": len(fl) / info["observing_days"],
            "detections": fl[["tstart", "tstop", "tpeak", "ampl_rec"]].to_dict("records")}


def timing(tic, sector, settings_20s):
    """Seconds for one detrend and one find_flares at 20 s, and the FITS
    file size in bytes."""
    flc, info = load(tic, sector, settings_20s)
    d, t_det = detrend(flc, settings_20s)
    _, fl, t_find = detect(d, settings_20s.get("find_flares", {}))
    return {"tic": int(tic), "sector": int(sector),
            "seconds_detrend": t_det, "seconds_detect": t_find,
            "fits_bytes": Path(info["file"]).stat().st_size,
            "n_valid": info["n_valid"], "n_detections": int(len(fl))}
