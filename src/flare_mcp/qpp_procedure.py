"""The parts of test_qpp that are flare-mcp's own and not a library call.

The windows follow Joshi et al. (2025), the rule for one fit and its threshold follow Inglis et
al. (2016), the AFINO authors' own paper, and the verdicts over several seeds and the data
checks made before any fit are flare-mcp's own. DECLARATION states each of them in full; it is
copied into every result.json and provenance.json. The reply the client sees shows SHORT, one
line per step, and points to provenance.json for the full text. Either way a reader knows which
steps are flare-mcp's and where the others come from.
"""

import math

CADENCE_S = 20.0
DAY_S = 86400.0
TAUS = (0, 1, 2, 3)
EDGE_TOL_S = 1.0
# AFINO's fit-quality number for the bump model divides by the number of positive frequencies
# minus 5, which is (n - 1) // 2 - 5 for n cadences: zero or less below 13 cadences.
MIN_POINTS = 13
# Inglis et al. (2016): a BIC difference above 10 is strong evidence, and a model is classified
# when it has the lowest BIC and beats both other models by more than that.
PASS_DBIC = 10.0
# Inglis et al. (2016) do not classify a model whose fit probability is below this. Reported only.
FIT_PROBABILITY_FLOOR = 0.01
LIMIT_TOLERANCE = 1e-4
# Threads of the linear-algebra library (OpenBLAS here) during each fit. Allowed more than one,
# OpenBLAS gives different last digits with one thread than with several, so the result would
# depend on the processor cores of the machine (and on whether the user limited them).
FIT_THREADS = 1


def threads_text(count: int) -> str:
    """'one thread', 'two threads', '12 threads': the thread count as the declaration words it."""
    word = {1: "one", 2: "two", 3: "three", 4: "four"}.get(count, str(count))
    return f"{word} thread{'' if count == 1 else 's'}"


THREADS_TEXT = threads_text(FIT_THREADS)

CANDIDATE = "stationary QPP candidate"
MARGINAL = "marginal"
INCONCLUSIVE = "inconclusive"
INSUFFICIENT = "insufficient_data"
VERDICTS = (CANDIDATE, MARGINAL, INCONCLUSIVE, INSUFFICIENT)

# Every setting of the procedure. It goes into the run id, so a change gives a new result.
PROCEDURE = {
    "quality_bitmask": 175,
    "flux_column": "pdcsap_flux",
    "remove_nans": ["flux"],
    "detrended": False,
    "afino_models": ["pow_const", "pow_const_gauss", "bpow_const"],
    "afino_limits": "AFINO defaults",
    "cadence_s": CADENCE_S,
    "taus": list(TAUS),
    "edge_tolerance_s": EDGE_TOL_S,
    "min_points": MIN_POINTS,
    "pass_dbic_0_minus_1": PASS_DBIC,
    "pass_dbic_2_minus_1": PASS_DBIC,
    "window_verdict": "all seeds pass: candidate; some: marginal; none: inconclusive",
    "fit_probability": "reported, not applied",
    "fit_probability_floor": FIT_PROBABILITY_FLOOR,
    "limit_tolerance": LIMIT_TOLERANCE,
    "flux_dtype": "as lightkurve reads it (dtype and byte order), not converted, in every fit process",
    "fit_threads": FIT_THREADS,
}

DECLARATION = {
    "flare_times": (
        "The flare start is AltaiPony's tstart and the flare duration is tstop - tstart, from row n of the "
        "detect_flares run's flares.csv. Joshi et al. (2025) took both from their own flare catalog, so the "
        "windows here can differ from the published ones."
    ),
    "windows": (
        "tau is half the flare duration (Joshi et al. 2025). Four windows start at the flare start and end at "
        "start + duration * (1 + k / 2) for k = 0, 1, 2 and 3; the start never moves. A cadence belongs to a "
        "window when its time lies within 1 s of the window, both ends included."
    ),
    "data_check": (
        "A window is insufficient_data, and is not fitted, when it holds fewer than 13 cadences (AFINO's "
        "fit-quality number for the bump model divides by the number of positive frequencies minus 5, which "
        "is zero or less below 13 cadences), when any 20 s cadence inside it or at its ends is missing (AFINO's "
        "Fourier transform assumes evenly spaced data without gaps), or when the light curve does not cover it."
    ),
    "fit_rule": (
        f"One fit (one window, one seed) passes when AFINO's bump model (model 1) is better than both other "
        f"models by more than {PASS_DBIC:g} in BIC, following Inglis et al. (2016). The bump frequency must also "
        f"lie within the frequencies AFINO fitted."
    ),
    "window_verdict": (
        "flare-mcp's own, per window over its seeds: stationary QPP candidate when every seed passes the fit "
        "rule, marginal when some seeds pass and some do not, inconclusive when no seed passes. A fit that "
        "failed counts as not passing."
    ),
    "flare_verdict": (
        "The flare's verdict is the strongest window verdict (candidate, then marginal, then inconclusive), and "
        "the reported window is the shortest window with that verdict, as Joshi et al. (2025) report the "
        "shortest window that passes. An inconclusive flare reports no window. Windows with insufficient_data "
        "are left out; when every window has insufficient_data, so has the flare, and it reports no window."
    ),
    "fit_probability": (
        f"For each model and fit, AFINO's own probability of a reduced chi-square this large or larger "
        f"(main_analysis, key 'probability', between 0 and 1) is reported. Inglis et al. (2016) do not classify "
        f"a model whose fit has a probability below {FIT_PROBABILITY_FLOOR:g}; flare-mcp reports it without "
        f"applying it, and warns when the bump model of the reported window falls below {FIT_PROBABILITY_FLOOR:g} "
        f"for any seed."
    ),
    "period": (
        "Period of one fit = 1 / exp(AFINO's bump center, model 1, in ln f). A window's period and width are "
        "the medians over its passing seeds (the mean of the two middle values for an even count); a window "
        "without a passing seed reports none."
    ),
    "period_width_s": (
        "period_width_s = period * bump width (model 1), as in the Error_P column of Joshi et al. (2025). "
        "AFINO's bump width is a standard deviation in ln f, so this is a linearized width of the spectral peak "
        "in seconds (a step of d in ln f changes the period by about period * d). It is the width of the peak, "
        "not a statistical uncertainty on the period."
    ),
    "resolvable": (
        "A period is reported only when its frequency lies between the lowest and the highest frequency AFINO "
        "fitted in that window."
    ),
    "on_limit": (
        f"A parameter is listed as on a limit when it lies within {LIMIT_TOLERANCE:g} of its range from one of "
        f"AFINO's own limits."
    ),
    "seeds": (
        "AFINO itself repeats each model fit from 20 random starting guesses and keeps the most likely one "
        "(Inglis et al. 2016; afino_main_analysis3.py). numpy.random.seed(s) is set before the three fits of a "
        "window, for s = 1 to the number of seeds, which fixes that randomness, so every fit is repeatable."
    ),
    "threads": (
        f"Each fit runs with {THREADS_TEXT} of the linear-algebra library, so the result does not depend on the "
        "number of processor cores or of worker processes. A different build of that library or a different "
        "type of processor can still change the last digits."
    ),
}
# One line each for a reply; the full text is in provenance.json and result.json.
SHORT = {
    "flare_times": "start = AltaiPony tstart, duration = tstop - tstart (the paper used its own catalog)",
    "windows": "4 windows [start, start + duration * (1 + k / 2)], k = 0..3, start fixed",
    "data_check": "insufficient_data before any fit: < 13 cadences, a missing cadence, or not covered",
    "fit_rule": (f"a fit passes: BIC0 - BIC1 > {PASS_DBIC:g} and BIC2 - BIC1 > {PASS_DBIC:g} (Inglis et al. 2016), "
                 "bump within fitted range"),
    "window_verdict": "flare-mcp's own: all seeds pass = candidate, some = marginal, none = inconclusive",
    "flare_verdict": "strongest window verdict; reported window = shortest window with it; inconclusive: none",
    "fit_probability": (f"AFINO's p of each fit, reported only (Inglis et al. 2016 exclude a model below "
                        f"{FIT_PROBABILITY_FLOOR:g})"),
    "period": "1 / bump frequency; window value = median over passing seeds",
    "period_width_s": "period * bump width (ln f): linearized width of the spectral peak, not an uncertainty",
    "threads": f"each fit uses {THREADS_TEXT} of the linear-algebra library: results do not depend on the cores",
}
CAVEAT = (
    "The windows follow Joshi et al. (2025), the fit rule and its threshold follow Inglis et al. (2016), and the "
    "verdicts over seeds are flare-mcp's own. The false-alarm rate of this procedure was not measured here, and a "
    "candidate is not a confirmed QPP."
)


def windows(tstart: float, tstop: float) -> list[dict]:
    """The four windows of a flare that starts at ``tstart`` and stops at ``tstop`` (BTJD)."""
    duration = tstop - tstart
    return [{"tau": k, "start_btjd": tstart, "end_btjd": tstart + duration * (1 + k / 2)} for k in TAUS]


def cut(time_btjd: object, flux: object, window: dict) -> dict:
    """The cadences of one window and whether they can be fitted (see DECLARATION["data_check"]).
    The flux keeps the dtype it was read with (SPOC files store 32-bit floats): nothing here
    converts it before AFINO."""
    import numpy as np

    t = np.asarray(time_btjd, dtype=float)
    f = np.asarray(flux)
    tol = EDGE_TOL_S / DAY_S
    start, end = window["start_btjd"], window["end_btjd"]
    inside = (t >= start - tol) & (t <= end + tol)
    tw, fw = t[inside], f[inside]
    n = int(tw.size)
    covered = bool(t.size and t.min() <= start + tol and t.max() >= end - tol)
    gaps = 0
    if n >= 2:
        steps = np.diff(tw) * DAY_S
        gaps += int(np.sum(np.maximum(np.rint(steps / CADENCE_S) - 1, 0)))
    if n >= 1:
        before = ((tw[0] - start) * DAY_S + EDGE_TOL_S) / CADENCE_S
        after = ((end - tw[-1]) * DAY_S + EDGE_TOL_S) / CADENCE_S
        gaps += int(max(math.floor(before), 0) + max(math.floor(after), 0))
    if not covered:
        reason = "the light curve does not cover the window"
    elif n < MIN_POINTS:
        reason = f"fewer than {MIN_POINTS} cadences"
    elif gaps:
        reason = "missing cadences"
    else:
        reason = None
    return {
        "n_points": n,
        "n_gaps": gaps,
        "covered": covered,
        "reason": reason,
        "times_s": (tw - tw[0]) * DAY_S if n else tw,
        "flux": fw,
    }


def _on_limit(values: list, limits: list, names: list) -> list[str]:
    hits = []
    for value, (low, high), name in zip(values, limits, names):
        if value is None:
            continue
        span = (high - low) if low is not None and high is not None else 1.0
        if low is not None and abs(value - low) <= LIMIT_TOLERANCE * span:
            hits.append(f"{name} at its lower limit {low:g}")
        if high is not None and abs(value - high) <= LIMIT_TOLERANCE * span:
            hits.append(f"{name} at its upper limit {high:g}")
    return hits


def evaluate(fit: dict, limits: dict, names: dict) -> dict:
    """One fit judged by DECLARATION["fit_rule"], with its period and width when resolvable."""
    if fit.get("error"):
        return {"seed": fit["seed"], "error": fit["error"], "passes": False, "m1_lowest": False}
    m = fit["models"]
    bic = {k: m[k]["bic"] for k in m}
    if any(v is None for v in bic.values()) or m["pow_const_gauss"]["params"][4] is None:
        return {"seed": fit["seed"], "error": "non-finite AFINO output", "passes": False, "m1_lowest": False}
    d0 = bic["pow_const"] - bic["pow_const_gauss"]
    d2 = bic["bpow_const"] - bic["pow_const_gauss"]
    frequency = math.exp(m["pow_const_gauss"]["params"][4])
    width = m["pow_const_gauss"]["params"][5]
    resolvable = fit["f_min_hz"] <= frequency <= fit["f_max_hz"]
    period = 1.0 / frequency if resolvable else None
    m1_lowest = d0 > 0 and d2 > 0
    return {
        "seed": fit["seed"],
        "error": None,
        "bic_m0": bic["pow_const"],
        "bic_m1": bic["pow_const_gauss"],
        "bic_m2": bic["bpow_const"],
        "dbic_0_minus_1": d0,
        "dbic_2_minus_1": d2,
        "rchi2_m0": m["pow_const"]["rchi2"],
        "rchi2_m1": m["pow_const_gauss"]["rchi2"],
        "rchi2_m2": m["bpow_const"]["rchi2"],
        # AFINO's own probability of a reduced chi-square this large or larger, passed on unchanged.
        "probability_m0": m["pow_const"].get("probability"),
        "probability_m1": m["pow_const_gauss"].get("probability"),
        "probability_m2": m["bpow_const"].get("probability"),
        "m1_lowest": m1_lowest,
        "resolvable": resolvable,
        "period_s": period,
        "period_width_s": period * width if period is not None and width is not None else None,
        "f_min_hz": fit["f_min_hz"],
        "f_max_hz": fit["f_max_hz"],
        "n_frequencies": fit["n_frequencies"],
        "on_limit": [f"model {i} {hit}" for i, model in enumerate(m) for hit in _on_limit(
            m[model]["params"], limits[model], names[model])],
        "passes": d0 > PASS_DBIC and d2 > PASS_DBIC and resolvable,
    }


def median(values: list[float]) -> float | None:
    """The median: the middle value, or the mean of the two middle values for an even count."""
    ordered = sorted(values)
    if not ordered:
        return None
    middle = len(ordered) // 2
    return ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2


def window_verdict(evaluations: list[dict]) -> str:
    """DECLARATION["window_verdict"] for the evaluated fits of one usable window."""
    passing = sum(1 for e in evaluations if e["passes"])
    if evaluations and passing == len(evaluations):
        return CANDIDATE
    return MARGINAL if passing else INCONCLUSIVE


def summarize_window(window: dict, check: dict, evaluations: list[dict]) -> dict:
    """One row of the window table: the checks, the verdict and the medians over passing seeds."""
    row = {
        **window,
        "n_points": check["n_points"],
        "n_gaps": check["n_gaps"],
        "covered": check["covered"],
        "reason": check["reason"],
        "seeds_fitted": len(evaluations),
        "seeds_passing": sum(1 for e in evaluations if e["passes"]),
        "failures": sorted({e["error"] for e in evaluations if e.get("error")}),
    }
    if check["reason"] is not None:
        return {**row, "verdict": INSUFFICIENT, "period_s": None, "period_width_s": None,
                "dbic_0_minus_1_min": None, "dbic_0_minus_1_max": None,
                "dbic_2_minus_1_min": None, "dbic_2_minus_1_max": None,
                "probability_m1_min": None, "probability_m1_max": None}
    fitted = [e for e in evaluations if not e.get("error")]
    passing = [e for e in fitted if e["passes"]]
    d0 = [e["dbic_0_minus_1"] for e in fitted]
    d2 = [e["dbic_2_minus_1"] for e in fitted]
    p1 = [e["probability_m1"] for e in fitted if e.get("probability_m1") is not None]
    return {
        **row,
        "verdict": window_verdict(evaluations),
        "period_s": median([e["period_s"] for e in passing]),
        "period_width_s": median([e["period_width_s"] for e in passing if e["period_width_s"] is not None]),
        "dbic_0_minus_1_min": min(d0) if d0 else None,
        "dbic_0_minus_1_max": max(d0) if d0 else None,
        "dbic_2_minus_1_min": min(d2) if d2 else None,
        "dbic_2_minus_1_max": max(d2) if d2 else None,
        "probability_m1_min": min(p1) if p1 else None,
        "probability_m1_max": max(p1) if p1 else None,
    }


def fit_probability_warning(rows: list[dict], reported_tau: int | None) -> str | None:
    """A warning when the bump model of the reported window has AFINO's fit probability below
    FIT_PROBABILITY_FLOOR for any seed (DECLARATION["fit_probability"]). The verdict is not changed."""
    row = next((r for r in rows if reported_tau is not None and r["tau"] == reported_tau), None)
    low = row.get("probability_m1_min") if row else None
    if low is None or low >= FIT_PROBABILITY_FLOOR:
        return None
    return (
        f"In the reported window {reported_tau}, AFINO's fit probability of the bump model is below "
        f"{FIT_PROBABILITY_FLOOR:g} for at least one seed (lowest {low:.3g}); the stricter rule of Inglis et al. "
        "(2016) would exclude it. The verdict does not apply this rule."
    )


def flare_verdict(rows: list[dict]) -> tuple[str, int | None]:
    """DECLARATION["flare_verdict"]: the verdict and the tau of the reported window."""
    for verdict in (CANDIDATE, MARGINAL, INCONCLUSIVE):
        taus = [r["tau"] for r in rows if r["verdict"] == verdict]
        if taus:
            return verdict, (min(taus) if verdict != INCONCLUSIVE else None)
    return INSUFFICIENT, None
