"""The only numbers in a detect_flares result that flare-mcp computes itself.

AltaiPony's flare table gives the start and stop of each flare but not its peak time or its
peak signal-to-noise, and the warning about short detections needs the number of cadences.
Each is computed here from AltaiPony's own outputs, and DEFINITIONS is copied into every
result, into the column notes next to flares.csv and into the text the client sees, so a
reader always knows which numbers came from flare-mcp and how.

The peak time follows the Phase 0 scripts (spikes/v3_common.py, peak_times). The peak
signal-to-noise is the statistic the Phase 0 scripts quoted as "peak ... sigma" for a missed
flare (spikes/v3_tune.py, classify_miss), here taken over the flare's own cadences. It is the
same quantity AltaiPony compares with N1 when no separate sigma is given.
"""

INPUTS = (
    "time is FlareLightCurve.time (BTJD); detrended_flux and detrended_flux_err are the columns "
    "FlareLightCurve.detrend added; it_med is the iterative median FlareLightCurve.find_flares "
    "added; istart and istop are the first and last cadence of the flare in AltaiPony's flare table."
)

DEFINITIONS = {
    "tpeak": {
        "words": "Time of the cadence with the highest detrended flux, among the cadences of the flare "
        "from its first to its last, both included. In BTJD. This span includes the last cadence of the "
        "flare (istop), whereas AltaiPony's amplitude ampl_rec is taken over istart to istop - 1.",
        "expression": "time[istart + argmax(detrended_flux[istart : istop + 1])]",
        "inputs": INPUTS,
    },
    "peak_snr": {
        "words": "Largest excursion of the detrended flux above AltaiPony's iterative median, in units "
        "of AltaiPony's detrended flux uncertainty, over the cadences of the flare. This span includes the "
        "last cadence of the flare (istop), whereas AltaiPony's amplitude ampl_rec is taken over istart to "
        "istop - 1.",
        "expression": "max over i = istart ... istop of (detrended_flux[i] - it_med[i]) / detrended_flux_err[i]",
        "inputs": INPUTS,
    },
    "n_cadences": {
        "words": "Number of cadences from the first to the last cadence of the flare, both included.",
        "expression": "istop - istart + 1",
        "inputs": INPUTS,
    },
}
# One line each for a tool reply; the full definitions are in flares_columns.txt and provenance.json.
SHORT = {
    "tpeak": "time of the highest detrended flux from istart to istop (BTJD)",
    "peak_snr": "max of (detrended_flux - it_med) / detrended_flux_err from istart to istop",
    "n_cadences": "istop - istart + 1",
}


def column(flc: object, name: str):
    import numpy as np

    value = getattr(flc, name)
    value = getattr(value, "value", value)
    return np.ma.filled(np.ma.asarray(value, dtype=float), np.nan)


def per_flare(flc: object, rows: list[dict]) -> list[dict]:
    """DEFINITIONS evaluated for each row of ``flare_table(flc)``, in the same order."""
    import numpy as np

    time = column(flc, "time")
    flux = column(flc, "detrended_flux")
    noise = column(flc, "detrended_flux_err")
    median = column(flc, "it_med")
    out = []
    for row in rows:
        first, last = row["istart"], row["istop"]
        span = slice(first, last + 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            excess = (flux[span] - median[span]) / noise[span]
        peak = first + int(np.nanargmax(flux[span])) if np.isfinite(flux[span]).any() else None
        finite = excess[np.isfinite(excess)]
        snr = float(finite.max()) if finite.size else None
        out.append(
            {
                "tpeak": None if peak is None else float(time[peak]),
                "peak_snr": snr,
                "n_cadences": last - first + 1,
            }
        )
    return out
