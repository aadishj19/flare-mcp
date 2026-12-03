"""Synthetic TESS SPOC light-curve files, so tests fake only the download.

The file has the layout lightkurve recognizes as an official TESS light curve, so the real
reader, quality mask, cleaning, AltaiPony detrending and detection all run on it.
"""

import numpy as np
from astropy.io import fits

START_BTJD = 1500.0
DECAY_DAYS = 20 / 1440  # flares decay with an e-folding time of 20 minutes
LEVEL = 1000.0
NOISE = 1.0


def product_name(tic: int, sector: int, cadence: int) -> str:
    suffix = "a_fast-lc" if cadence == 20 else "s_lc"
    return f"tess2020186164531-s{sector:04d}-{tic:016d}-0189-{suffix}.fits"


def times(cadence: int, days: float) -> np.ndarray:
    step = cadence / 86400
    return START_BTJD + np.arange(int(round(days / step))) * step


def write_spoc_file(
    path,
    *,
    tic: int,
    sector: int,
    cadence: int,
    days: float = 2.0,
    flares: tuple = (),
    spikes: dict | None = None,
    quality: dict | None = None,
    seed: int = 1,
    oscillation: tuple | None = None,
    noise: float = NOISE,
):
    """Write a light curve with a slow modulation, white noise and the given flares
    ((peak time in BTJD, amplitude in e-/s), each with an instant rise and an exponential
    decay). ``spikes`` adds a value to single cadences by index, ``quality`` sets QUALITY bits.
    ``oscillation`` = (period in s, fraction of the flare amplitude) adds a sinusoid that starts
    at each flare's peak and decays with it. ``noise`` is the standard deviation of the white
    noise in e-/s, also written as the flux uncertainty."""
    rng = np.random.default_rng(seed)
    t = times(cadence, days)
    flux = LEVEL * (1 + 0.01 * np.sin(2 * np.pi * (t - START_BTJD) / 1.3)) + rng.normal(0, noise, t.size)
    for peak, amplitude in flares:
        after = t >= peak
        decay = np.exp(-(t[after] - peak) / DECAY_DAYS)
        flux[after] += amplitude * decay
        if oscillation is not None:
            period_s, fraction = oscillation
            flux[after] += fraction * amplitude * decay * np.sin(2 * np.pi * (t[after] - peak) * 86400 / period_s)
    for index, value in (spikes or {}).items():
        flux[index] += value
    flags = np.zeros(t.size, dtype=np.int32)
    for index, bits in (quality or {}).items():
        flags[index] = bits
    error = np.full(t.size, noise, dtype=np.float32)
    columns = [
        fits.Column("TIME", "D", unit="BJD - 2457000, days", array=t),
        fits.Column("TIMECORR", "E", unit="d", array=np.zeros(t.size)),
        fits.Column("CADENCENO", "J", array=np.arange(t.size) + 10000),
        fits.Column("SAP_FLUX", "E", unit="e-/s", array=flux * 0.9),
        fits.Column("SAP_FLUX_ERR", "E", unit="e-/s", array=error),
        fits.Column("SAP_BKG", "E", unit="e-/s", array=50 + rng.normal(0, 0.5, t.size)),
        fits.Column("SAP_BKG_ERR", "E", unit="e-/s", array=error),
        fits.Column("PDCSAP_FLUX", "E", unit="e-/s", array=flux),
        fits.Column("PDCSAP_FLUX_ERR", "E", unit="e-/s", array=error),
        fits.Column("QUALITY", "J", array=flags),
    ]
    primary = fits.PrimaryHDU()
    primary.header.update(
        {
            "TELESCOP": "TESS",
            "CREATOR": "LightCurveExporterPipelineModule",
            "ORIGIN": "NASA/Ames",
            "TICID": tic,
            "SECTOR": sector,
            "OBJECT": f"TIC {tic}",
        }
    )
    table = fits.BinTableHDU.from_columns(columns, name="LIGHTCURVE")
    table.header.update({"BJDREFI": 2457000, "BJDREFF": 0.0, "TIMESYS": "TDB", "TIMEUNIT": "d", "TIMEDEL": cadence / 86400})
    fits.HDUList([primary, table]).writeto(path)
    return path
