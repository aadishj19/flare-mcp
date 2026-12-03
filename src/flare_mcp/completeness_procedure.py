"""The parts of estimate_completeness that are flare-mcp's own and not a library call.

The flare shape, the flux level, the detrending, the search, the equivalent duration of each
synthetic flare and the matching are AltaiPony calls, and the interval on each recovered fraction
is astropy's. The scatter, the draws and where the flares are placed, the count of misses with a
detection starting right after the peak, and the bins of the table are flare-mcp's own, and this
module holds all of them. declaration(cadence) states every step in full; it is copied into every
result.json and provenance.json. The reply the client sees shows short(cadence), one line per step,
and points to provenance.json for the full text. procedure(cadence) holds every setting and goes
into the run id, so a change of any of them gives a new result.

Everything here is pure: no file access and no AltaiPony or lightkurve import, so the draws and
the table can be tested on hand-built data.
"""

import math
from fractions import Fraction

from flare_mcp.qpp_procedure import threads_text

DAY_S = 86400.0
MIN_PER_DAY = 1440.0
REVISION = 1
MODEL = "mendoza2022"
BASE_SEED = 20261130
FLARES_PER_ROUND = 10
AMPL_OVER_SCATTER = (1.0, 30.0)
# The shortest FWHM is one cadence at 20 s; at 120 s it stays at the 2 min of the Phase 0 script
# (spikes/v8_completeness.py), one cadence there too.
FWHM_MIN = {120: (2.0, 60.0), 20: (1 / 3, 60.0)}
# An injected peak is never placed in [tstart - REAL_FLARE_PAD_D, tstop + REAL_FLARE_PAD_D] of a flare
# the run detected. Only the peak is kept out: the tail of a wide synthetic flare can still reach a
# detected flare.
REAL_FLARE_PAD_D = 0.01
# Long flares have slow tails; one day between injected peaks keeps them from overlapping.
INJECTED_SEPARATION_D = 1.0
MAX_TRIES = 1000
AMPL_EDGES = (1.0, 2.3, 5.0, 10.0, 30.0)
FWHM_EDGES_MIN = {120: (2.0, 7.0, 20.0, 60.0), 20: (1 / 3, 2.0, 7.0, 20.0, 60.0)}
INTERVAL = "wilson"
# astropy's own default for binom_conf_interval (one sigma), passed explicitly so an astropy
# release with another default cannot change the table without changing the run id.
CONFIDENCE_LEVEL = 0.68269
# Threads of the linear-algebra library in each pass of detrending and search.
PASS_THREADS = 1
FLUX_DTYPE = "sum in float64, stored in the dtype lightkurve read"

CELL_KEYS = (
    "fwhm_lo_min",
    "fwhm_hi_min",
    "ampl_over_scatter_lo",
    "ampl_over_scatter_hi",
    "injected",
    "recovered",
    "fraction",
    "fraction_low",
    "fraction_high",
    "ed_inj_median_s",
    "detection_starts_after_peak",
)


def _check(cadence: object) -> int:
    if type(cadence) not in (int, float) or cadence not in FWHM_MIN:
        raise ValueError(f"cadence must be 20 or 120 s, got {cadence!r}")
    return int(cadence)


def procedure(cadence: int) -> dict:
    """Every setting of the procedure at this cadence (20 or 120 s). It goes into the run id."""
    cadence = _check(cadence)
    return {
        "revision": REVISION,
        "model": MODEL,
        "base_seed": BASE_SEED,
        "flares_per_round": FLARES_PER_ROUND,
        "ampl_over_scatter": list(AMPL_OVER_SCATTER),
        "fwhm_min": list(FWHM_MIN[cadence]),
        "real_flare_pad_d": REAL_FLARE_PAD_D,
        "injected_separation_d": INJECTED_SEPARATION_D,
        "max_tries": MAX_TRIES,
        "ampl_edges": list(AMPL_EDGES),
        "fwhm_edges_min": list(FWHM_EDGES_MIN[cadence]),
        "interval": INTERVAL,
        "confidence_level": CONFIDENCE_LEVEL,
        "pass_threads": PASS_THREADS,
        "flux_dtype": FLUX_DTYPE,
    }


def _minutes(value: float) -> str:
    """A number of minutes as the declaration writes it: '2', '60', and '1/3' for 20 s."""
    return str(Fraction(value).limit_denominator(60))


def _edges(values: tuple) -> str:
    return ", ".join(_minutes(v) for v in values)


def declaration(cadence: int) -> dict:
    """Every step in full, with the numbers of this cadence; copied into result.json and provenance.json."""
    cadence = _check(cadence)
    a_lo, a_hi = AMPL_OVER_SCATTER
    w_lo, w_hi = FWHM_MIN[cadence]
    return {
        "flare_shape": (
            f'Each synthetic flare is AltaiPony\'s template altaipony.fakeflares.flare_model("{MODEL}", time, '
            "tpeak, fwhm, ampl), evaluated at the time stamps of the light curve (BTJD days), with tpeak the drawn "
            "peak time, fwhm the drawn FWHM in days and ampl the drawn amplitude in relative flux. ampl and fwhm "
            "are passed as drawn, with no correction factor of flare-mcp's own, so they are the arguments of the "
            "template, not a peak or a width measured on the flux added. max_sampled is the largest template "
            "value on the time grid, in relative flux."
        ),
        "flux_level": (
            "The flux level is the first value returned by altaipony.utils.clipped_stats on the raw flux of the "
            "cleaned light curve (as float64, masked values as NaN), one value per light curve. The flux added "
            "for a flare is its template times this level."
        ),
        "scatter": (
            "flare-mcp's own: the point-to-point scatter of the detrended flux of the detection run again without "
            "injections. Non-finite values are dropped, first differences are taken between neighboring values "
            "(across gaps too), and the scatter is 1.4826 times their median absolute deviation about their median, "
            "divided by sqrt(2) and by the median detrended flux. It is a fraction of the flux, without unit."
        ),
        "draws": (
            f"flare-mcp's own: round r draws from numpy.random.default_rng({BASE_SEED} + r), rounds counted from 0. "
            f"One call draws {FLARES_PER_ROUND} values of ln(amplitude / scatter) uniformly between ln {a_lo:g} and "
            f"ln {a_hi:g}, then one call draws {FLARES_PER_ROUND} values of ln(FWHM in minutes) uniformly between "
            f"ln({_minutes(w_lo)}) and ln {_minutes(w_hi)}. Both are exponentiated and clipped to their range, so "
            "amplitude and FWHM are independent and log-uniform. ampl = (amplitude / scatter) x scatter, and the "
            "FWHM in days is the minutes divided by 1440."
        ),
        "placement": (
            f"flare-mcp's own: then for each of the {FLARES_PER_ROUND} slots in turn, up to {MAX_TRIES} peak times "
            "are drawn uniformly between the first and the last time stamp, from the same generator. A draw is "
            "rejected when it lies outside every continuous period that AltaiPony's find_flares used in the run "
            "without injections (from the time stamp of a period's first cadence to that of its last), when it is "
            f"more than one nominal cadence ({cadence} s) from the nearest time stamp, when it lies within "
            f"{REAL_FLARE_PAD_D:g} d of a flare detected in that run (from tstart - {REAL_FLARE_PAD_D:g} to tstop + "
            f"{REAL_FLARE_PAD_D:g}, both ends included), or when it is less than {INJECTED_SEPARATION_D:g} d from a "
            "peak already accepted in the same round. The first draw that is not rejected is the peak. A slot "
            "without one is reported as unplaced and the next slot is drawn. excluded_cadence_share is the number "
            f"of cleaned cadences whose time stamp lies within {REAL_FLARE_PAD_D:g} d of a flare detected in that "
            f"run (from tstart - {REAL_FLARE_PAD_D:g} to tstop + {REAL_FLARE_PAD_D:g}, both ends included, each "
            "cadence counted once) divided by the number of cleaned cadences. It measures this rule only: a cadence "
            "outside every continuous period is not counted unless it lies that close to a detected flare."
        ),
        "injection": (
            "The flux of all placed flares of a round is added to the raw flux of a copy of the cleaned light "
            "curve, before detrending, over its whole time grid. The sum is computed in float64 and stored in the "
            "dtype lightkurve read; flux_err is not changed. Detrending and search then run on that copy with "
            "AltaiPony and the detection run's own settings, as in detect_flares."
        ),
        "ed_inj": (
            "ed_inj_s is altaipony.fakeflares.template_equivalent_duration over the time stamps and template "
            "values of the continuous period that holds the peak, in seconds. It is AltaiPony's left sum: each "
            "template value times the time to the next time stamp, the last value left out. Next to a hole in the "
            "data inside that period it can differ much from the integral of the template: it can be too large, "
            "as the sample before the hole stands for the whole hole, or too small, when the hole leaves out the "
            "peak. The sum covers only the time stamps of that period, so the part of a flare before the period's "
            "first time stamp or after its last is left out."
        ),
        "matching": (
            "An injected flare is recovered when altaipony.fakeflares.match_flares, unchanged, matches its peak "
            "time to a detection of the same pass; the matched detection's tstart, tstop, ed_rec and ampl_rec "
            "are reported. match_flares counts a detection that starts after the peak as a miss."
        ),
        "late_start": (
            "flare-mcp's own, reported only: for a scored injection that match_flares did not recover, "
            "detection_starts_after_peak is true when a detection of the same pass starts after the peak and no "
            f"more than one nominal cadence ({cadence} s) after it (peak < tstart <= peak + {cadence} s). It does "
            "not change the recovered count."
        ),
        "table": (
            f"flare-mcp's own bins: FWHM edges {_edges(FWHM_EDGES_MIN[cadence])} min and amplitude / scatter edges "
            f"{', '.join(f'{v:g}' for v in AMPL_EDGES)}. A bin includes its lower edge and excludes its upper edge, "
            "except that the last bin of each axis includes its upper edge; the drawn values are binned unrounded. "
            "Only scored injections enter: placed flares of a round whose pass finished. Each cell gives injected, "
            "recovered, fraction = recovered / injected with its interval from astropy.stats.binom_conf_interval("
            f'recovered, injected, confidence_level={CONFIDENCE_LEVEL}, interval="{INTERVAL}") (the Wilson score '
            "interval at astropy's default level, about one standard deviation), the median ed_inj_s, and the "
            "number of detection_starts_after_peak. An empty cell has no fraction, interval or median."
        ),
        "threads": (
            f"Each pass of detrending and search runs with {threads_text(PASS_THREADS)} of the linear-algebra "
            "library (threadpoolctl.threadpool_limits), so passes can run side by side in worker processes. Each "
            "round's draws come from its own seed, whatever the number of worker processes."
        ),
    }


def short(cadence: int) -> dict:
    """One line per step for a reply; the full text is in provenance.json and result.json."""
    cadence = _check(cadence)
    a_lo, a_hi = AMPL_OVER_SCATTER
    w_lo, w_hi = FWHM_MIN[cadence]
    return {
        "flare_shape": f'AltaiPony flare_model("{MODEL}"); ampl and fwhm passed as drawn, no correction',
        # No "flux level =" or "ed_inj_s =" before the call: the key names it, and the reply is near its size.
        "flux_level": "AltaiPony clipped_stats of the raw flux, one value per light curve",
        "scatter": "flare-mcp's own: 1.4826 x MAD of first differences / sqrt(2) / median flux",
        "draws": (f"flare-mcp's own: seed {BASE_SEED} + round; log-uniform ampl/scatter {a_lo:g}-{a_hi:g}, "
                  f"FWHM {_minutes(w_lo)}-{_minutes(w_hi)} min"),
        # A peak exactly REAL_FLARE_PAD_D from a detected flare is rejected, one INJECTED_SEPARATION_D
        # from another peak of the same round accepted (_rejection); peaks of different rounds can be closer.
        "placement": (f"flare-mcp's own: peaks in a period, over {REAL_FLARE_PAD_D:g} d from detected flares, "
                      f"{INJECTED_SEPARATION_D:g} d apart in a round"),
        "injection": "added to the raw flux before detrending; float64 sum stored in the dtype read",
        "ed_inj": "AltaiPony template_equivalent_duration over the period of the peak",
        "matching": "recovered = AltaiPony match_flares, unchanged",
        "late_start": f"flare-mcp's own count of misses with a detection starting up to {cadence} s after the peak",
        "table": (f"flare-mcp's own bins; {INTERVAL.capitalize()} interval, confidence {CONFIDENCE_LEVEL} "
                  "(astropy binom_conf_interval)"),
        "threads": f"each pass uses {threads_text(PASS_THREADS)} of the linear-algebra library",
    }


CAVEAT = (
    "Recovery is measured away from detected flares. Each flare is one template sampled at the time stamps: a "
    "flare about one cadence long has its largest sample at 0.51 to 0.95 of ampl on an uninterrupted grid, and it "
    "can be much smaller beside a hole in the data (max_sampled). match_flares counts a detection that starts after "
    "the peak as a miss. ed_inj is AltaiPony's left sum over the time stamps of the peak's period, without the part "
    "of the flare outside the period; next to a hole it can be too large or too small. A recovery at the smallest "
    "amplitudes can be a chance overlap."
)


def fwhm_label(lo_min: float, hi_min: float) -> str:
    """A FWHM bin as the reply text, the warnings and the plot legend show it: 'FWHM 2-7 min', with a
    lower edge below one minute in whole seconds, so the 1/3 min edge at 20 s reads 'FWHM 20 s-2 min'.
    The CSV files and the structured reply keep the edges in minutes."""
    lo = f"{round(lo_min * 60)} s" if lo_min < 1 else f"{lo_min:.3g}"
    return f"FWHM {lo}-{hi_min:.3g} min"


def scatter(detrended_flux: object) -> float:
    """declaration()["scatter"]: the point-to-point scatter as a fraction of the median flux
    (spikes/v2_common.py, point_to_point_scatter). nan with fewer than two finite values or a zero
    median; the task decides what to do with a value that cannot scale flares."""
    import numpy as np

    value = getattr(detrended_flux, "value", detrended_flux)
    f = np.ma.filled(np.ma.asarray(value, dtype=float), np.nan).ravel()
    f = f[np.isfinite(f)]
    if f.size < 2:
        return math.nan
    d = np.diff(f)
    mad = np.median(np.abs(d - np.median(d)))
    level = np.median(f)
    if level == 0:
        return math.nan
    return float(1.4826 * mad / math.sqrt(2.0) / level)


def _clipped_exp(logs: object, lo: float, hi: float) -> list[float]:
    # exp(ln 30) is 30.000000000000004 in floating point, so the ends are clipped back to the range.
    import numpy as np

    return [float(v) for v in np.clip(np.exp(logs), lo, hi)]


def _bounds(time: object, periods: list, avoid: list) -> dict:
    """The arrays the placement rules compare a peak time with, computed once per round."""
    import numpy as np

    t = np.asarray(time, dtype=float)
    return {
        "time": t,
        "period_lo": np.array([t[int(lo)] for lo, _ in periods], dtype=float),
        "period_hi": np.array([t[int(hi) - 1] for _, hi in periods], dtype=float),
        "avoid_lo": np.array([float(a) - REAL_FLARE_PAD_D for a, _ in avoid], dtype=float),
        "avoid_hi": np.array([float(b) + REAL_FLARE_PAD_D for _, b in avoid], dtype=float),
    }


def _rejection(peak: float, bounds: dict, cadence: int, accepted: list[float]) -> str | None:
    """The first placement rule (declaration()["placement"]) a peak time breaks, or None."""
    import numpy as np

    t = bounds["time"]
    if not np.any((peak >= bounds["period_lo"]) & (peak <= bounds["period_hi"])):
        return "outside every period"
    i = int(np.searchsorted(t, peak))
    nearest = min(abs(peak - t[max(i - 1, 0)]), abs(peak - t[min(i, t.size - 1)]))
    if nearest > cadence / DAY_S:
        return "more than one cadence from a time stamp"
    if np.any((peak >= bounds["avoid_lo"]) & (peak <= bounds["avoid_hi"])):
        return "near a detected flare"
    if any(abs(peak - other) < INJECTED_SEPARATION_D for other in accepted):
        return "too close to another injected peak"
    return None


def draw_round(round: int, cadence: int, scatter: float, time: object, periods: list, avoid: list) -> list[dict]:
    """The FLARES_PER_ROUND slots of one round (declaration()["draws"] and ["placement"]).

    ``time`` is the sorted cadence time stamps in BTJD days, ``periods`` the (lo, hi) index pairs of
    the continuous periods into ``time`` with hi exclusive, ``avoid`` the (tstart, tstop) pairs of the
    detected flares in BTJD days. Every slot is returned, placed or not.
    """
    import numpy as np

    cadence = _check(cadence)
    seed = BASE_SEED + int(round)
    rng = np.random.default_rng(seed)
    a_lo, a_hi = AMPL_OVER_SCATTER
    w_lo, w_hi = FWHM_MIN[cadence]
    # The draw order is part of the procedure: all amplitudes, then all FWHMs, then the peaks slot by
    # slot. Changing it changes every result for the same seed.
    amplitudes = _clipped_exp(rng.uniform(math.log(a_lo), math.log(a_hi), FLARES_PER_ROUND), a_lo, a_hi)
    minutes = _clipped_exp(rng.uniform(math.log(w_lo), math.log(w_hi), FLARES_PER_ROUND), w_lo, w_hi)
    bounds = _bounds(time, periods, avoid)
    t = bounds["time"]
    accepted: list[float] = []
    records = []
    for slot in range(FLARES_PER_ROUND):
        peak = None
        # Without a time stamp there is no span to draw from, and no draw could be accepted.
        for _ in range(MAX_TRIES if t.size else 0):
            candidate = float(rng.uniform(t[0], t[-1]))
            if _rejection(candidate, bounds, cadence, accepted) is None:
                peak = candidate
                accepted.append(peak)
                break
        records.append(
            {
                "round": int(round),
                "slot": slot,
                "seed": seed,
                "placed": peak is not None,
                "peak_time": peak,
                "ampl": amplitudes[slot] * float(scatter),
                "ampl_over_scatter": amplitudes[slot],
                "fwhm_d": minutes[slot] / MIN_PER_DAY,
                "fwhm_min": minutes[slot],
            }
        )
    return records


def late_start(peak_time: float, detections: list, cadence: int) -> bool:
    """declaration()["late_start"]: a detection starts after the peak, within one nominal cadence.
    ``detections`` holds (tstart, tstop) pairs in BTJD days."""
    return any(peak_time < tstart <= peak_time + cadence / DAY_S for tstart, _ in detections)


def excluded_share(time: object, avoid: list) -> float:
    """Share of the cadences inside the union of [tstart - pad, tstop + pad] over ``avoid``: the part
    of the light curve where no synthetic peak is placed because a flare was detected there
    (declaration()["placement"])."""
    import numpy as np

    t = np.asarray(time, dtype=float)
    if not t.size:
        return 0.0
    inside = np.zeros(t.size, dtype=bool)
    for tstart, tstop in avoid:
        inside |= (t >= float(tstart) - REAL_FLARE_PAD_D) & (t <= float(tstop) + REAL_FLARE_PAD_D)
    return float(np.count_nonzero(inside) / t.size)


def _bin(value: object, edges: tuple) -> int | None:
    """Index of the bin holding ``value``: lower edge included, upper excluded, the last edge included."""
    if value is None or not math.isfinite(value):
        return None
    last = len(edges) - 2
    for i in range(last + 1):
        if edges[i] <= value < edges[i + 1] or (i == last and value == edges[i + 1]):
            return i
    return None


def tabulate(rows: list[dict], cadence: int) -> list[dict]:
    """declaration()["table"]: one cell per (FWHM bin, amplitude bin), FWHM outer, from the scored rows."""
    cadence = _check(cadence)
    w_edges = FWHM_EDGES_MIN[cadence]
    groups: dict[tuple[int, int], list[dict]] = {}
    for row in rows:
        if not row["scored"]:
            continue
        w, a = _bin(row["fwhm_min"], w_edges), _bin(row["ampl_over_scatter"], AMPL_EDGES)
        if w is not None and a is not None:
            groups.setdefault((w, a), []).append(row)
    cells = []
    for w in range(len(w_edges) - 1):
        for a in range(len(AMPL_EDGES) - 1):
            cell = groups.get((w, a), [])
            cells.append(
                {
                    "fwhm_lo_min": float(w_edges[w]),
                    "fwhm_hi_min": float(w_edges[w + 1]),
                    "ampl_over_scatter_lo": float(AMPL_EDGES[a]),
                    "ampl_over_scatter_hi": float(AMPL_EDGES[a + 1]),
                    **_counts(cell),
                }
            )
    return cells


def _counts(cell: list[dict]) -> dict:
    injected = len(cell)
    recovered = sum(1 for row in cell if row["recovered"])
    late = sum(1 for row in cell if row["detection_starts_after_peak"])
    if not injected:
        # astropy refuses n = 0, and an empty cell has no fraction to give.
        return {"injected": 0, "recovered": 0, "fraction": None, "fraction_low": None, "fraction_high": None,
                "ed_inj_median_s": None, "detection_starts_after_peak": 0}
    from astropy.stats import binom_conf_interval
    import numpy as np

    low, high = binom_conf_interval(recovered, injected, confidence_level=CONFIDENCE_LEVEL, interval=INTERVAL)
    ed = [float(row["ed_inj_s"]) for row in cell if row["ed_inj_s"] is not None and math.isfinite(row["ed_inj_s"])]
    return {
        "injected": injected,
        "recovered": recovered,
        "fraction": recovered / injected,
        "fraction_low": float(low),
        "fraction_high": float(high),
        "ed_inj_median_s": float(np.median(ed)) if ed else None,
        "detection_starts_after_peak": late,
    }
