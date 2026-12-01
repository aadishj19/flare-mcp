"""The steps of test_qpp that are flare-mcp's own, on hand-built data and fit records."""

import inspect
import math

import numpy as np
import pytest

from flare_mcp import qpp_procedure as p
from flare_mcp.detectors import afino

DAY = 86400.0
CAD = 20 / DAY


# ---- windows ----


def test_the_windows_are_exactly_as_declared():
    tstart, tstop = 1500.0, 1500.02
    duration = tstop - tstart
    wins = p.windows(tstart, tstop)
    assert [w["tau"] for w in wins] == [0, 1, 2, 3]
    assert all(w["start_btjd"] == tstart for w in wins)  # the start never moves
    assert [w["end_btjd"] for w in wins] == [tstart + duration * (1 + k / 2) for k in range(4)]
    # tau is half the duration: each window is one tau longer than the one before.
    assert [round((b["end_btjd"] - a["end_btjd"]) / (duration / 2), 12) for a, b in zip(wins, wins[1:])] == [1, 1, 1]


def _curve(n=400, start=1500.0):
    t = start + np.arange(n) * CAD
    return t, 1000 + np.arange(n, dtype=float)


def test_a_window_holds_the_cadences_within_one_second_of_its_ends():
    t, f = _curve()
    w = {"tau": 0, "start_btjd": t[10] + 0.9 / DAY, "end_btjd": t[40] - 0.9 / DAY}
    c = p.cut(t, f, w)
    assert c["n_points"] == 31 and c["flux"][0] == f[10] and c["flux"][-1] == f[40]
    assert c["times_s"][0] == 0 and abs(c["times_s"][-1] - 600) < 1e-6
    assert c["reason"] is None and c["n_gaps"] == 0
    w = {"tau": 0, "start_btjd": t[10] + 1.1 / DAY, "end_btjd": t[40] - 1.1 / DAY}
    assert p.cut(t, f, w)["n_points"] == 29


@pytest.mark.parametrize(("n", "usable"), [(12, False), (13, True)])
def test_fewer_than_13_cadences_are_insufficient(n, usable):
    t, f = _curve()
    c = p.cut(t, f, {"tau": 0, "start_btjd": t[0], "end_btjd": t[n - 1]})
    assert c["n_points"] == n
    assert (c["reason"] is None) is usable
    if not usable:
        assert c["reason"] == "fewer than 13 cadences"
    # AFINO's fit-quality number for model 1: (n - 1) // 2 positive frequencies minus 5.
    assert ((n - 1) // 2 - 5 >= 1) is usable


@pytest.mark.parametrize("missing", [[20], [10], [40], [25, 26]])
def test_a_missing_cadence_inside_or_at_an_end_makes_a_window_insufficient(missing):
    t, f = _curve()
    keep = np.ones(t.size, bool)
    keep[missing] = False
    c = p.cut(t[keep], f[keep], {"tau": 0, "start_btjd": t[10], "end_btjd": t[40]})
    assert c["n_gaps"] == len(missing)
    assert c["reason"] == "missing cadences"


def test_a_window_beyond_the_light_curve_is_insufficient():
    t, f = _curve(50)
    c = p.cut(t, f, {"tau": 0, "start_btjd": t[20], "end_btjd": t[49] + 30 * CAD})
    assert c["reason"] == "the light curve does not cover the window"


# ---- one fit ----


def _fit(seed=1, d0=20.0, d2=20.0, frequency=1 / 60, width=0.05, f_range=(1e-4, 0.024), p1=0.5):
    """An AFINO fit record (detectors.afino.fit shape) with the given BIC differences."""
    bic1 = -100.0
    return {
        "seed": seed,
        "models": {
            "pow_const": {"bic": bic1 + d0, "rchi2": 1.0, "probability": 0.25, "params": [0.0, 2.0, -5.0]},
            "pow_const_gauss": {"bic": bic1, "rchi2": 1.0, "probability": p1,
                                "params": [0.0, 2.0, -5.0, -3.0, math.log(frequency), width]},
            "bpow_const": {"bic": bic1 + d2, "rchi2": 1.0, "probability": 0.75,
                           "params": [0.0, 2.0, 0.01, 3.0, -5.0]},
        },
        "f_min_hz": f_range[0],
        "f_max_hz": f_range[1],
        "n_frequencies": 100,
    }


def _eval(**kwargs):
    return p.evaluate(_fit(**kwargs), afino.LIMITS, afino.PARAM_NAMES)


@pytest.mark.parametrize(
    ("d0", "d2", "passes"),
    [
        (10.0, 20.0, False),  # exactly 10 does not pass: "more than 10" (Inglis et al. 2016)
        (10.000001, 20.0, True),
        (20.0, 10.0, False),  # the same for model 2
        (20.0, 10.000001, True),
        (10.000001, 10.000001, True),
        (20.0, 9.0, False),  # Joshi et al. (2025) would pass this: model 1 below model 2
        (20.0, 0.0, False),  # model 2 ties model 1, so model 1 is not the lowest
        (20.0, -1.0, False),  # model 2 lower than model 1
        (-3.0, 20.0, False),
    ],
)
def test_the_rule_for_one_fit(d0, d2, passes):
    e = _eval(d0=d0, d2=d2)
    assert e["passes"] is passes
    assert e["dbic_0_minus_1"] == pytest.approx(d0) and e["dbic_2_minus_1"] == pytest.approx(d2)


def test_the_fit_probability_is_passed_on_unchanged_and_never_decides():
    e = _eval(p1=0.001)  # below the 0.01 of Inglis et al. (2016): reported, not applied
    assert (e["probability_m0"], e["probability_m1"], e["probability_m2"]) == (0.25, 0.001, 0.75)
    assert e["passes"] is True


def test_period_and_peak_width_are_as_declared():
    e = _eval(frequency=1 / 64.0, width=0.08)
    assert e["period_s"] == pytest.approx(64.0)
    assert e["period_width_s"] == pytest.approx(64.0 * 0.08)  # as the paper's Error_P = P * Err_P


@pytest.mark.parametrize(
    "frequency",
    [0.1, 5e-5],  # 10 s, faster than the data resolve; 20000 s, slower than the lowest frequency fitted
)
def test_a_bump_outside_the_fitted_frequencies_is_never_reported_and_never_passes(frequency):
    e = _eval(frequency=frequency, f_range=(1e-4, 0.024))
    assert (e["resolvable"], e["period_s"], e["period_width_s"], e["passes"]) == (False, None, None, False)
    assert _eval(frequency=1e-4, f_range=(1e-4, 0.024))["resolvable"] is True  # both ends included


def test_parameters_on_a_limit_are_listed():
    e = _eval(width=0.05)  # AFINO's lowest bump width
    assert "model 1 bump_width_ln_f at its lower limit 0.05" in e["on_limit"]
    assert _eval(width=0.1)["on_limit"] == []


def test_a_failed_fit_never_passes():
    e = p.evaluate({"seed": 3, "error": "ValueError"}, afino.LIMITS, afino.PARAM_NAMES)
    assert (e["passes"], e["error"], e["m1_lowest"]) == (False, "ValueError", False)


# ---- verdicts ----


def _window(*seed_d0, d2=20.0):
    return [_eval(seed=i + 1, d0=d0, d2=d2) for i, d0 in enumerate(seed_d0)]


@pytest.mark.parametrize(
    ("d0s", "verdict"),
    [
        ((10.0001, 11, 20), p.CANDIDATE),  # every seed passes, however narrowly
        ((15, 9, 20), p.MARGINAL),  # the seeds disagree
        ((15, 10, 10), p.MARGINAL),  # one of three passes
        ((10, 10, 10), p.INCONCLUSIVE),  # none passes; no second threshold below 10
        ((9.99, 5, -2), p.INCONCLUSIVE),
        ((-10, -12, -8), p.INCONCLUSIVE),
    ],
)
def test_the_window_verdict_at_every_boundary(d0s, verdict):
    assert p.window_verdict(_window(*d0s)) == verdict


def test_mixed_seeds_by_either_bic_difference_make_a_window_marginal():
    evaluations = [_eval(seed=1, d0=20, d2=20), _eval(seed=2, d0=20, d2=10)]  # seed 2 fails on model 2 only
    assert [e["passes"] for e in evaluations] == [True, False]
    assert p.window_verdict(evaluations) == p.MARGINAL
    assert p.window_verdict(_window(20, 20, d2=10)) == p.INCONCLUSIVE


def test_a_failed_seed_makes_a_candidate_window_marginal():
    evaluations = _window(20, 20) + [p.evaluate({"seed": 3, "error": "ValueError"}, afino.LIMITS, afino.PARAM_NAMES)]
    assert p.window_verdict(evaluations) == p.MARGINAL


def _row(tau, verdict):
    return {"tau": tau, "verdict": verdict}


def test_every_combination_of_window_verdicts_gives_the_declared_flare_verdict_and_window():
    import itertools

    strength = (p.CANDIDATE, p.MARGINAL, p.INCONCLUSIVE, p.INSUFFICIENT)
    for verdicts in itertools.product(strength, repeat=4):  # 256 combinations
        verdict, window = p.flare_verdict([_row(k, v) for k, v in enumerate(verdicts)])
        assert verdict == min(verdicts, key=strength.index)  # the strongest window verdict
        if verdict in (p.CANDIDATE, p.MARGINAL):
            assert window == verdicts.index(verdict)  # the shortest window with it
        else:
            assert window is None  # an inconclusive or insufficient flare reports no window
    assert "An inconclusive flare reports no window" in p.DECLARATION["flare_verdict"]
    assert "reports no window" in p.DECLARATION["flare_verdict"].split("insufficient_data, so has the flare")[1]
    assert "inconclusive: none" in p.SHORT["flare_verdict"]


@pytest.mark.parametrize(
    ("verdicts", "expected"),
    [
        ((p.INCONCLUSIVE, p.CANDIDATE, p.MARGINAL, p.CANDIDATE), (p.CANDIDATE, 1)),  # the shortest candidate
        ((p.MARGINAL, p.INCONCLUSIVE, p.MARGINAL, p.INCONCLUSIVE), (p.MARGINAL, 0)),
        ((p.INCONCLUSIVE,) * 4, (p.INCONCLUSIVE, None)),
        ((p.INSUFFICIENT, p.INSUFFICIENT, p.MARGINAL, p.INCONCLUSIVE), (p.MARGINAL, 2)),  # some windows unusable
        ((p.INSUFFICIENT, p.INCONCLUSIVE, p.INSUFFICIENT, p.INSUFFICIENT), (p.INCONCLUSIVE, None)),
        ((p.INSUFFICIENT,) * 4, (p.INSUFFICIENT, None)),
    ],
)
def test_the_flare_verdict_and_the_reported_window(verdicts, expected):
    assert p.flare_verdict([_row(k, v) for k, v in enumerate(verdicts)]) == expected


def test_a_window_reports_the_median_over_its_passing_seeds_only():
    evaluations = [_eval(seed=1, d0=20, frequency=1 / 60), _eval(seed=2, d0=20, frequency=1 / 64),
                   _eval(seed=3, d0=5, frequency=1 / 90)]  # seed 3 does not pass
    check = {"n_points": 100, "n_gaps": 0, "covered": True, "reason": None}
    row = p.summarize_window({"tau": 0, "start_btjd": 0.0, "end_btjd": 1.0}, check, evaluations)
    assert row["period_s"] == pytest.approx(62.0)  # mean of the two middle values of 60 and 64
    assert (row["seeds_passing"], row["seeds_fitted"]) == (2, 3)
    assert (row["dbic_0_minus_1_min"], row["dbic_0_minus_1_max"]) == pytest.approx((5, 20))


def test_a_window_reports_the_median_and_not_the_mean_for_period_and_width():
    # Three passing seeds whose median differs from their mean, for the period and for the width,
    # and one seed that does not pass with a period and width that would move either.
    evaluations = [
        _eval(seed=1, frequency=1 / 60, width=0.06),
        _eval(seed=2, frequency=1 / 61, width=0.07),
        _eval(seed=3, frequency=1 / 90, width=0.20),
        _eval(seed=4, d0=5, frequency=1 / 200, width=0.25),  # does not pass
    ]
    check = {"n_points": 100, "n_gaps": 0, "covered": True, "reason": None}
    row = p.summarize_window({"tau": 0, "start_btjd": 0.0, "end_btjd": 1.0}, check, evaluations)
    assert row["seeds_passing"] == 3
    assert row["period_s"] == pytest.approx(61.0)  # the median; the mean would be 70.3
    assert row["period_width_s"] == pytest.approx(4.27)  # median of 3.6, 4.27 and 18; mean 8.6; with seed 4, 11.1


def test_a_window_reports_the_range_of_the_bump_model_fit_probability():
    evaluations = [_eval(seed=1, p1=0.2), _eval(seed=2, p1=0.004), _eval(seed=3, p1=0.6),
                   p.evaluate({"seed": 4, "error": "ValueError"}, afino.LIMITS, afino.PARAM_NAMES)]
    check = {"n_points": 100, "n_gaps": 0, "covered": True, "reason": None}
    row = p.summarize_window({"tau": 0, "start_btjd": 0.0, "end_btjd": 1.0}, check, evaluations)
    assert (row["probability_m1_min"], row["probability_m1_max"]) == (0.004, 0.6)


def _probability_rows(low0, low1):
    return [{"tau": 0, "probability_m1_min": low0}, {"tau": 1, "probability_m1_min": low1}]


def test_a_warning_when_the_reported_window_has_a_bump_fit_probability_below_one_percent():
    warning = p.fit_probability_warning(_probability_rows(0.5, 0.0099), 1)
    assert warning is not None and "window 1" in warning and "Inglis et al. (2016)" in warning
    assert "0.0099" in warning
    assert p.fit_probability_warning(_probability_rows(0.5, 0.01), 1) is None  # 0.01 itself is not below
    assert p.fit_probability_warning(_probability_rows(0.001, 0.5), 1) is None  # only the reported window
    assert p.fit_probability_warning(_probability_rows(0.001, 0.001), None) is None  # no reported window
    assert p.fit_probability_warning([{"tau": 0, "probability_m1_min": None}], 0) is None


def test_the_declaration_covers_every_own_step():
    assert set(p.SHORT) <= set(p.DECLARATION)
    assert "false-alarm rate" in p.CAVEAT and "was not measured" in p.CAVEAT and "not a confirmed QPP" in p.CAVEAT
    for source, part in (("Joshi et al. (2025)", "windows"), ("Inglis et al. (2016)", "fit rule"),
                         ("flare-mcp's own", "verdicts")):
        assert source in p.CAVEAT and part in p.CAVEAT
    assert p.DECLARATION["fit_rule"] == (
        "One fit (one window, one seed) passes when AFINO's bump model (model 1) is better than both other models "
        "by more than 10 in BIC, following Inglis et al. (2016). The bump frequency must also lie within the "
        "frequencies AFINO fitted."
    )
    assert "20 random starting guesses" in p.DECLARATION["seeds"]
    assert "without applying it" in p.DECLARATION["fit_probability"]
    width = p.DECLARATION["period_width_s"]
    assert "linearized width of the spectral peak" in width and "standard deviation in ln f" in width
    assert "not a statistical uncertainty on the period" in width and "Error_P" in width
    assert "linearized" in p.SHORT["period_width_s"]
    text = " ".join([*p.DECLARATION.values(), *p.SHORT.values()]).lower()
    assert "detected" not in text and "above 13" not in text and "7 or more" not in text
    assert "61 flares" not in text and "7.5" not in text
    assert p.FIT_THREADS == 1 and p.DECLARATION["threads"].startswith(
        "Each fit runs with one thread of the linear-algebra library, so the result does not depend on the "
        "number of processor cores"
    )
    assert "can still change the last digits" in p.DECLARATION["threads"]  # no more than was verified


def test_every_threshold_is_in_the_run_id_and_its_sentence_comes_from_its_value():
    for key, value in (("pass_dbic_0_minus_1", p.PASS_DBIC), ("pass_dbic_2_minus_1", p.PASS_DBIC),
                       ("fit_probability_floor", p.FIT_PROBABILITY_FLOOR), ("limit_tolerance", p.LIMIT_TOLERANCE),
                       ("min_points", p.MIN_POINTS), ("edge_tolerance_s", p.EDGE_TOL_S),
                       ("fit_threads", p.FIT_THREADS)):
        assert p.PROCEDURE[key] == value, key
    assert f"within {p.LIMIT_TOLERANCE:g} of its range" in p.DECLARATION["on_limit"]
    assert f"below {p.FIT_PROBABILITY_FLOOR:g};" in p.DECLARATION["fit_probability"]
    assert f"more than {p.PASS_DBIC:g} in BIC" in p.DECLARATION["fit_rule"]
    assert f"below {p.FIT_PROBABILITY_FLOOR:g}" in p.SHORT["fit_probability"]
    assert f"below {p.FIT_PROBABILITY_FLOOR:g} for" in p.fit_probability_warning(_probability_rows(0.5, 0.001), 1)
    # The thread sentences come from FIT_THREADS, worded by threads_text.
    assert (p.threads_text(1), p.threads_text(2), p.threads_text(12)) == ("one thread", "two threads", "12 threads")
    assert f"with {p.threads_text(p.FIT_THREADS)} of the" in p.DECLARATION["threads"]
    assert f"uses {p.threads_text(p.FIT_THREADS)} of the" in p.SHORT["threads"]


def test_the_module_says_where_the_full_text_and_the_short_lines_go():
    doc = " ".join(p.__doc__.split())
    assert "copied into every result.json and provenance.json" in doc and "The reply the client sees shows SHORT" in doc


def test_the_plot_colors_use_american_spelling():
    from flare_mcp import plots

    assert plots.GRAY == "#7f7f7f" and not hasattr(plots, "GREY")


def test_the_probability_rule_is_worded_as_below_the_floor_everywhere():
    from flare_mcp import server

    for text in (*p.DECLARATION.values(), *p.SHORT.values(), server.test_qpp.__doc__ or ""):
        assert "p >" not in text and "above 0.01" not in text and "require above" not in text
    assert "below 0.01" in " ".join((server.test_qpp.__doc__ or "").split())


def test_the_afino_limits_are_afinos_own():
    from afino import afino_model_fitting as fitting

    source = {name: inspect.getsource(getattr(fitting, name)) for name in ("go_plaw", "go_gauss", "go_bpow")}
    for function, model in (("go_plaw", "pow_const"), ("go_gauss", "pow_const_gauss"), ("go_bpow", "bpow_const")):
        written = "[" + ",".join(f"({lo},{hi})" for lo, hi in afino.LIMITS[model]) + "]"
        assert written in source[function].replace(" ", ""), function
