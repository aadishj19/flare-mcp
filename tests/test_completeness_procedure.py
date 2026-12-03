"""The steps of estimate_completeness that are flare-mcp's own, on hand-built time grids and rows."""

import json
import math
import warnings

import numpy as np
import pytest

from flare_mcp import completeness_procedure as p
from flare_mcp import provenance

DAY = 86400.0
CAD = 120 / DAY


def _reference_grid():
    """14 days at 120 s starting at BTJD 1325, with a break of 144 cadences after cadence 5000."""
    t = 1325.0 + np.arange(10080) * CAD
    keep = np.ones(t.size, bool)
    keep[5000:5144] = False
    t = t[keep]
    return t, [(0, 5000), (5000, t.size)]


REFERENCE_AVOID = [(1328.0, 1328.02)]


# ---- the draws ----


def test_a_pinned_reference_draw():
    t, periods = _reference_grid()
    records = p.draw_round(0, 120, 1e-3, t, periods, REFERENCE_AVOID)
    assert len(records) == 10 and all(r["placed"] for r in records)
    assert [r["slot"] for r in records] == list(range(10))
    assert all(r["round"] == 0 and r["seed"] == 20261130 for r in records)
    pinned = {
        0: (1325.8467595111638, 9.284261561718484, 42.865380387278975),
        3: (1328.407320404481, 1.0169391181643301, 7.328927007378538),
        4: (1327.2847855116765, 4.409180893678391, 19.921996548854647),
        9: (1329.4287883589918, 22.242868711085347, 8.133982863083652),
    }
    for slot, (peak, ampl_over_scatter, fwhm_min) in pinned.items():
        r = records[slot]
        assert r["peak_time"] == pytest.approx(peak, rel=1e-13, abs=0)
        assert r["ampl_over_scatter"] == pytest.approx(ampl_over_scatter, rel=1e-12)
        assert r["fwhm_min"] == pytest.approx(fwhm_min, rel=1e-12)
        assert r["ampl"] == pytest.approx(ampl_over_scatter * 1e-3, rel=1e-12)
        assert r["fwhm_d"] == pytest.approx(fwhm_min / 1440, rel=1e-12)


def test_the_draw_order_is_amplitudes_then_fwhms_then_peaks_with_rejected_draws_skipped():
    t, periods = _reference_grid()
    records = p.draw_round(0, 120, 1e-3, t, periods, REFERENCE_AVOID)
    rng = np.random.default_rng(p.BASE_SEED)
    amplitudes = np.exp(rng.uniform(math.log(1.0), math.log(30.0), 10))
    minutes = np.exp(rng.uniform(math.log(2.0), math.log(60.0), 10))
    candidates = [float(rng.uniform(t[0], t[-1])) for _ in range(40)]
    assert [r["ampl_over_scatter"] for r in records] == pytest.approx(list(amplitudes), rel=1e-15)
    assert [r["fwhm_min"] for r in records] == pytest.approx(list(minutes), rel=1e-15)
    # Slot 4's first draw (candidate 4, BTJD 1326.17) lies 0.33 d from slot 0's peak and is rejected.
    assert [candidates.index(r["peak_time"]) for r in records] == [0, 1, 2, 3, 5, 6, 7, 19, 23, 25]
    assert abs(candidates[4] - records[0]["peak_time"]) < 1.0


def test_every_value_is_a_plain_python_value():
    t, periods = _reference_grid()
    records = p.draw_round(3, 120, 2e-4, t, periods, REFERENCE_AVOID)
    assert list(records[0]) == ["round", "slot", "seed", "placed", "peak_time", "ampl", "ampl_over_scatter",
                                "fwhm_d", "fwhm_min"]
    for r in records:
        assert (type(r["round"]), type(r["slot"]), type(r["seed"]), type(r["placed"])) == (int, int, int, bool)
        for key in ("peak_time", "ampl", "ampl_over_scatter", "fwhm_d", "fwhm_min"):
            assert type(r[key]) is float, key
    json.dumps(records, allow_nan=False)


@pytest.mark.parametrize("cadence", [20, 120])
def test_the_drawn_values_stay_in_their_ranges(cadence):
    t = 1325.0 + np.arange(int(14 * DAY / cadence)) * cadence / DAY
    low = 1 / 3 if cadence == 20 else 2.0
    for round_ in range(20):
        for r in p.draw_round(round_, cadence, 1e-3, t, [(0, t.size)], []):
            assert 1.0 <= r["ampl_over_scatter"] <= 30.0
            assert low <= r["fwhm_min"] <= 60.0
            assert r["ampl"] == r["ampl_over_scatter"] * 1e-3 and r["fwhm_d"] == r["fwhm_min"] / 1440
            assert r["placed"] and t[0] <= r["peak_time"] <= t[-1]


def test_the_ends_of_a_range_are_clipped_back():
    assert np.exp(math.log(30.0)) > 30.0  # why the clipping is there
    assert p._clipped_exp(np.array([math.log(30.0), math.log(1.0), math.log(5.0)]), 1.0, 30.0) == [
        30.0, 1.0, pytest.approx(5.0)]
    assert p._clipped_exp(np.array([math.log(1 / 3) - 1e-15, math.log(60.0) + 1e-14]), 1 / 3, 60.0) == [1 / 3, 60.0]


def test_the_same_arguments_give_the_same_draw_and_another_round_another():
    t, periods = _reference_grid()
    first = p.draw_round(5, 120, 1e-3, t, periods, REFERENCE_AVOID)
    assert p.draw_round(5, 120, 1e-3, t, periods, REFERENCE_AVOID) == first
    other = p.draw_round(6, 120, 1e-3, t, periods, REFERENCE_AVOID)
    assert other[0]["seed"] == p.BASE_SEED + 6
    assert [r["peak_time"] for r in other] != [r["peak_time"] for r in first]
    assert [r["ampl_over_scatter"] for r in other] != [r["ampl_over_scatter"] for r in first]


def test_an_unknown_cadence_is_refused():
    t, periods = _reference_grid()
    for cadence in (60, "20", None):
        with pytest.raises(ValueError):
            p.draw_round(0, cadence, 1e-3, t, periods, [])
        with pytest.raises(ValueError):
            p.procedure(cadence)


# ---- the placement rules ----


def _placement_grid():
    """Two days, a break of 144 cadences, an isolated stretch of 8 cadences that is in no period,
    another break, then three days with a hole of 3 cadences at cadence 1000 of that stretch."""
    a = 1500.0 + np.arange(1440) * CAD
    b = a[-1] + 145 * CAD + np.arange(8) * CAD
    c = b[-1] + 145 * CAD + np.arange(2160) * CAD
    c = np.delete(c, [1000, 1001, 1002])
    t = np.concatenate([a, b, c])
    periods = [(0, 1440), (1448, t.size)]
    return t, periods, c


def _reason(peak, t, periods, avoid=(), accepted=()):
    return p._rejection(peak, p._bounds(t, periods, list(avoid)), 120, list(accepted))


def test_a_peak_outside_every_period_is_rejected():
    t, periods, _ = _placement_grid()
    in_break = (t[1439] + t[1440]) / 2
    assert _reason(in_break, t, periods) == "outside every period"
    assert _reason(float(t[1439]), t, periods) is None  # a period's last time stamp is inside it


def test_a_peak_in_a_stretch_that_is_in_no_period_is_rejected_even_on_a_time_stamp():
    t, periods, _ = _placement_grid()
    assert _reason(float(t[1443]), t, periods) == "outside every period"


def test_a_peak_in_a_hole_inside_a_period_is_rejected():
    t, periods, c = _placement_grid()
    before_hole = c[999]
    assert _reason(before_hole + 2 * CAD, t, periods) == "more than one cadence from a time stamp"
    assert _reason(before_hole + 1.1 * CAD, t, periods) == "more than one cadence from a time stamp"
    assert _reason(before_hole + 0.9 * CAD, t, periods) is None


def test_a_peak_near_a_detected_flare_is_rejected_with_both_padded_ends_included():
    t, periods, c = _placement_grid()
    tstart, tstop = float(c[500]), float(c[520])
    avoid = [(tstart, tstop)]
    assert _reason((tstart + tstop) / 2, t, periods, avoid) == "near a detected flare"
    assert _reason(tstart - 0.01, t, periods, avoid) == "near a detected flare"
    assert _reason(tstop + 0.01, t, periods, avoid) == "near a detected flare"
    assert _reason(tstop + 0.011, t, periods, avoid) is None
    assert _reason(tstart - 0.011, t, periods, avoid) is None


def test_the_padding_around_a_detected_flare_is_0_01_d():
    # The padding was 0.05 d; on real light curves 0.01 d recovered as many flares and excluded far
    # fewer injections. A peak 0.02 d from a detected flare is now placed, one 0.005 d away is not.
    t, periods, c = _placement_grid()
    tstart, tstop = float(c[500]), float(c[520])
    avoid = [(tstart, tstop)]
    assert p.REAL_FLARE_PAD_D == 0.01
    for peak in (tstart - 0.02, tstop + 0.02):
        assert _reason(peak, t, periods, avoid) is None
    for peak in (tstart - 0.005, tstop + 0.005):
        assert _reason(peak, t, periods, avoid) == "near a detected flare"


def test_a_peak_less_than_a_day_from_another_peak_of_the_round_is_rejected():
    t, periods, c = _placement_grid()
    first = float(c[100])
    assert _reason(first + 0.999, t, periods, accepted=[first]) == "too close to another injected peak"
    assert _reason(first + 1.0, t, periods, accepted=[first]) is None  # exactly one day apart is accepted


def test_every_placed_peak_keeps_every_rule():
    t, periods, c = _placement_grid()
    avoid = [(float(c[500]), float(c[520]))]
    bounds = p._bounds(t, periods, avoid)
    for round_ in range(5):
        peaks = [r["peak_time"] for r in p.draw_round(round_, 120, 1e-3, t, periods, avoid) if r["placed"]]
        assert peaks
        for i, peak in enumerate(peaks):
            assert p._rejection(peak, bounds, 120, peaks[:i] + peaks[i + 1:]) is None


def _count_peak_draws(monkeypatch):
    """The list that gets one entry per scalar draw (a peak time) of draw_round."""
    scalar_draws = []
    real = np.random.default_rng

    class Counting:
        def __init__(self, seed):
            self.rng = real(seed)

        def uniform(self, low, high, size=None):
            if size is None:
                scalar_draws.append(1)
            return self.rng.uniform(low, high, size)

    monkeypatch.setattr(np.random, "default_rng", Counting)
    return scalar_draws


def test_a_peak_on_the_first_time_stamp_of_a_period_is_inside_it():
    t, periods, _ = _placement_grid()
    assert _reason(float(t[1448]), t, periods) is None


def test_a_peak_exactly_one_cadence_from_the_nearest_time_stamp_is_accepted():
    t = np.array([0.0, 0.01, 0.02])  # a hole of 7 cadences after the first time stamp
    peak = 120 / DAY  # one cadence after t[0], exactly as the rule computes it
    assert abs(peak - t[0]) == 120 / DAY and abs(peak - t[1]) > 120 / DAY
    assert _reason(peak, t, [(0, 3)]) is None
    assert _reason(np.nextafter(peak, 1.0), t, [(0, 3)]) == "more than one cadence from a time stamp"


def test_a_slot_that_is_never_placed_takes_exactly_the_maximum_number_of_draws(monkeypatch):
    scalar_draws = _count_peak_draws(monkeypatch)
    t = 1500.0 + np.arange(100) * CAD
    records = p.draw_round(0, 120, 1e-3, t, [], [])  # in no period: every draw is rejected
    assert not any(r["placed"] for r in records)
    assert len(scalar_draws) == p.FLARES_PER_ROUND * p.MAX_TRIES


def test_an_unplaceable_slot_is_kept_and_every_later_slot_is_still_drawn(monkeypatch):
    t = 1500.0 + np.arange(int(3 * DAY / 120)) * CAD  # three days: room for at most four peaks a day apart
    scalar_draws = _count_peak_draws(monkeypatch)
    records = p.draw_round(0, 120, 1e-3, t, [(0, t.size)], [])
    unplaced = [r for r in records if not r["placed"]]
    assert len(records) == 10 and 1 <= len(unplaced) < 10
    assert all(r["peak_time"] is None for r in unplaced)
    assert all(1.0 <= r["ampl_over_scatter"] <= 30.0 and r["fwhm_min"] > 0 for r in unplaced)
    assert records[-1]["slot"] == 9 and not records[-1]["placed"]
    assert len(scalar_draws) >= p.MAX_TRIES * len(unplaced)  # each unplaced slot used all its tries


def test_no_time_stamps_leave_every_slot_unplaced():
    records = p.draw_round(0, 120, 1e-3, np.array([]), [], [])
    assert len(records) == 10 and not any(r["placed"] for r in records)


# ---- late start and excluded share ----


def test_a_late_start_is_a_detection_starting_after_the_peak_within_one_cadence():
    peak = 1500.0
    assert p.late_start(peak, [(peak, peak + 0.01)], 120) is False  # starting at the peak is not after it
    assert p.late_start(peak, [(peak + 120 / DAY, peak + 0.01)], 120) is True
    assert p.late_start(peak, [(peak + 120 / DAY + 1e-9, peak + 0.01)], 120) is False
    assert p.late_start(peak, [(peak - 0.01, peak + 0.01), (peak + 10 / DAY, peak + 0.01)], 20) is True
    assert p.late_start(peak, [(peak + 30 / DAY, peak + 0.01)], 20) is False
    assert p.late_start(peak, [], 120) is False


def test_overlapping_padded_intervals_are_counted_once():
    t = np.arange(1000) * 0.001 + 0.0005
    # Padded by 0.01 d: [0.09, 0.21] and [0.14, 0.31], whose union [0.09, 0.31] holds 220 cadences.
    assert p.excluded_share(t, [(0.1, 0.2), (0.15, 0.3)]) == pytest.approx(0.22)
    assert p.excluded_share(t, []) == 0.0
    assert p.excluded_share(np.array([]), [(0.1, 0.2)]) == 0.0
    assert type(p.excluded_share(t, [(0.1, 0.2)])) is float


def test_the_excluded_share_counts_both_padded_ends():
    tstart, tstop = 1500.5, 1500.6
    lo, hi = tstart - p.REAL_FLARE_PAD_D, tstop + p.REAL_FLARE_PAD_D  # as the rule computes them
    t = np.array([np.nextafter(lo, 0.0), lo, tstart, tstop, hi, np.nextafter(hi, 2000.0)])
    assert p.excluded_share(t, [(tstart, tstop)]) == 4 / 6


# ---- scatter ----


def test_the_scatter_of_white_noise_is_its_sigma_over_the_median():
    flux = np.random.default_rng(7).normal(100.0, 0.01, 20000)
    assert p.scatter(flux) == pytest.approx(1e-4, rel=0.05)
    flux[::50] = np.nan  # non-finite values are dropped
    assert p.scatter(flux) == pytest.approx(1e-4, rel=0.05)
    assert type(p.scatter(flux)) is float


def test_the_scatter_by_hand():
    # Differences 2, -1, 2, 87: median 2, absolute deviations about it 0, 3, 0, 85, their median 1.5.
    # The flux has median 12 (its mean is 29.2).
    assert p.scatter(np.array([10.0, 12.0, 11.0, 13.0, 100.0])) == pytest.approx(1.4826 * 1.5 / math.sqrt(2) / 12,
                                                                                 rel=1e-15)


def test_the_scatter_never_raises_on_unusable_flux():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert p.scatter(np.full(100, 5.0)) == 0.0
        assert math.isnan(p.scatter(np.zeros(100)))
        assert math.isnan(p.scatter(np.array([1.0, np.nan, np.inf])))
        assert math.isnan(p.scatter(np.array([])))
        masked = np.ma.masked_array([1.0, 2.0, 3.0], mask=[False, True, True])
        assert math.isnan(p.scatter(masked))


# ---- the table ----


def _row(ampl_over_scatter, fwhm_min, recovered=False, scored=True, ed=1.0, late=None):
    return {"scored": scored, "recovered": recovered, "ampl_over_scatter": ampl_over_scatter, "fwhm_min": fwhm_min,
            "ed_inj_s": ed, "detection_starts_after_peak": late}


def _cell(cells, fwhm_lo, ampl_lo):
    (cell,) = [c for c in cells if c["fwhm_lo_min"] == fwhm_lo and c["ampl_over_scatter_lo"] == ampl_lo]
    return cell


def test_the_cells_come_in_order_with_every_key():
    cells = p.tabulate([], 120)
    assert len(cells) == 12 and all(tuple(c) == p.CELL_KEYS for c in cells)
    assert [(c["fwhm_lo_min"], c["ampl_over_scatter_lo"]) for c in cells[:5]] == [
        (2.0, 1.0), (2.0, 2.3), (2.0, 5.0), (2.0, 10.0), (7.0, 1.0)]
    assert (cells[-1]["fwhm_hi_min"], cells[-1]["ampl_over_scatter_hi"]) == (60.0, 30.0)
    cells = p.tabulate([], 20)
    assert len(cells) == 16 and cells[0]["fwhm_lo_min"] == 1 / 3 and cells[4]["fwhm_lo_min"] == 2.0


def test_an_empty_cell():
    assert p.tabulate([], 120)[0] == {
        "fwhm_lo_min": 2.0, "fwhm_hi_min": 7.0, "ampl_over_scatter_lo": 1.0, "ampl_over_scatter_hi": 2.3,
        "injected": 0, "recovered": 0, "fraction": None, "fraction_low": None, "fraction_high": None,
        "ed_inj_median_s": None, "detection_starts_after_peak": 0,
    }


@pytest.mark.parametrize(
    ("ampl_over_scatter", "fwhm_min", "cell"),
    [
        (30.0, 60.0, (20.0, 10.0)),  # the last edge of each axis is included
        (2.3, 7.0, (7.0, 2.3)),  # an inner edge belongs to the bin above it
        (2.2999999999, 6.9999999999, (2.0, 1.0)),
        (1.0, 2.0, (2.0, 1.0)),
    ],
)
def test_bin_edges(ampl_over_scatter, fwhm_min, cell):
    cells = p.tabulate([_row(ampl_over_scatter, fwhm_min)], 120)
    assert [(c["fwhm_lo_min"], c["ampl_over_scatter_lo"]) for c in cells if c["injected"]] == [cell]


def test_values_outside_every_bin_and_unscored_rows_are_left_out():
    rows = [_row(0.5, 10.0), _row(31.0, 10.0), _row(5.0, 1.0), _row(5.0, 61.0), _row(math.nan, 10.0),
            _row(5.0, 10.0, scored=False, recovered=True)]
    assert sum(c["injected"] for c in p.tabulate(rows, 120)) == 0
    assert sum(c["injected"] for c in p.tabulate([_row(5.0, 1.0)], 20)) == 1  # 1 min is a bin at 20 s


def test_none_of_five_recovered():
    cell = _cell(p.tabulate([_row(3.0, 10.0) for _ in range(5)], 120), 7.0, 2.3)
    assert (cell["injected"], cell["recovered"], cell["fraction"]) == (5, 0, 0.0)
    assert math.isfinite(cell["fraction_low"]) and 0.0 <= cell["fraction_low"] < 1e-10
    assert 0.1 < cell["fraction_high"] < 0.3


def test_a_filled_cell():
    rows = [_row(12.0, 25.0, recovered=True, ed=1.0, late=False), _row(15.0, 30.0, recovered=True, ed=2.0, late=False),
            _row(20.0, 40.0, recovered=True, ed=3.0, late=False), _row(25.0, 50.0, ed=10.0, late=True),
            _row(11.0, 21.0, ed=None, late=None)]
    cell = _cell(p.tabulate(rows, 120), 20.0, 10.0)
    assert (cell["injected"], cell["recovered"], cell["fraction"]) == (5, 3, 0.6)
    assert cell["ed_inj_median_s"] == 2.5  # the median of the four known values
    assert cell["detection_starts_after_peak"] == 1
    from astropy.stats import binom_conf_interval

    low, high = binom_conf_interval(3, 5, confidence_level=0.68269, interval="wilson")
    assert (cell["fraction_low"], cell["fraction_high"]) == (low, high)
    for key, value in cell.items():
        assert type(value) in (float, int), key
    json.dumps(p.tabulate(rows, 120), allow_nan=False)


# ---- the procedure and its text ----


def test_the_procedure_goes_into_an_id_and_through_json_unchanged():
    for cadence in (20, 120):
        proc = p.procedure(cadence)
        assert all(type(k) is str for k in proc)
        assert json.loads(json.dumps(proc, allow_nan=False)) == proc
        provenance.job_id("x", {"procedure": proc}, libraries={})
    assert p.procedure(20)["fwhm_min"] == [1 / 3, 60.0] and p.procedure(120)["fwhm_min"] == [2.0, 60.0]
    assert p.procedure(20)["fwhm_edges_min"] == [1 / 3, 2.0, 7.0, 20.0, 60.0]
    assert p.procedure(120)["fwhm_edges_min"] == [2.0, 7.0, 20.0, 60.0]
    assert provenance.job_id("x", {"procedure": p.procedure(20)}, libraries={}) != provenance.job_id(
        "x", {"procedure": p.procedure(120)}, libraries={})
    assert p.procedure(120.0) == p.procedure(120)
    assert p.procedure(120) == {
        "revision": 1, "model": "mendoza2022", "base_seed": 20261130, "flares_per_round": 10,
        "ampl_over_scatter": [1.0, 30.0], "fwhm_min": [2.0, 60.0], "real_flare_pad_d": 0.01,
        "injected_separation_d": 1.0, "max_tries": 1000, "ampl_edges": [1.0, 2.3, 5.0, 10.0, 30.0],
        "fwhm_edges_min": [2.0, 7.0, 20.0, 60.0], "interval": "wilson", "confidence_level": 0.68269,
        "pass_threads": 1, "flux_dtype": "sum in float64, stored in the dtype lightkurve read",
    }


@pytest.mark.parametrize("cadence", [20, 120])
def test_the_declaration_names_every_library_call_and_every_own_step(cadence):
    declaration, short = p.declaration(cadence), p.short(cadence)
    assert set(short) == set(declaration) == {"flare_shape", "flux_level", "scatter", "draws", "placement",
                                              "injection", "ed_inj", "matching", "late_start", "table", "threads"}
    for line in short.values():
        assert len(line) <= 90, line
    for key, call in (("flare_shape", 'altaipony.fakeflares.flare_model("mendoza2022"'),
                      ("flux_level", "altaipony.utils.clipped_stats"),
                      ("ed_inj", "altaipony.fakeflares.template_equivalent_duration"),
                      ("matching", "altaipony.fakeflares.match_flares"),
                      ("table", "astropy.stats.binom_conf_interval")):
        assert call in declaration[key], key
    for key in ("scatter", "draws", "placement", "late_start", "table"):
        assert declaration[key].startswith("flare-mcp's own"), key
        assert short[key].startswith("flare-mcp's own"), key
    for key in ("flux_level", "ed_inj", "matching"):
        assert "flare-mcp's own" not in declaration[key], key


def test_the_numbers_in_the_text_come_from_the_constants():
    d20, d120 = p.declaration(20), p.declaration(120)
    assert f"default_rng({p.BASE_SEED} + r)" in d20["draws"]
    assert "between ln(1/3) and ln 60" in d20["draws"] and "between ln(2) and ln 60" in d120["draws"]
    assert "between ln 1 and ln 30" in d20["draws"]
    assert f"up to {p.MAX_TRIES} peak times" in d20["placement"]
    assert "one nominal cadence (20 s)" in d20["placement"] and "one nominal cadence (120 s)" in d120["placement"]
    assert "tstart - 0.01 to tstop + 0.01" in d20["placement"] and "less than 1 d from a peak" in d20["placement"]
    assert "excluded_cadence_share is the number of cleaned cadences whose time stamp lies within 0.01 d" in (
        d20["placement"])
    assert "FWHM edges 1/3, 2, 7, 20, 60 min" in d20["table"] and "FWHM edges 2, 7, 20, 60 min" in d120["table"]
    assert "edges 1, 2.3, 5, 10, 30" in d20["table"]
    assert 'confidence_level=0.68269, interval="wilson"' in d20["table"]
    assert "peak < tstart <= peak + 20 s" in d20["late_start"]
    assert "one thread of the linear-algebra library" in d20["threads"]
    assert "1/3-60 min" in p.short(20)["draws"] and "2-60 min" in p.short(120)["draws"]
    # The bounds as the rules apply them (the placement tests): a peak exactly 0.01 d from a detected
    # flare is rejected, one exactly 1 d from another peak of the same round accepted.
    for cadence in (20, 120):
        assert "over 0.01 d from detected flares, 1 d apart in a round" in p.short(cadence)["placement"]


def test_the_caveat_covers_its_five_points_and_stays_short():
    assert len(p.CAVEAT) <= 600
    for part in ("away from detected flares", "largest sample at 0.51 to 0.95 of ampl", "much smaller",
                 "max_sampled", "counts a detection that starts after the peak as a miss",
                 "left sum", "too large or too small", "without the part of the flare outside the period",
                 "chance overlap"):
        assert part in p.CAVEAT, part
    assert "inflated" not in p.CAVEAT + p.declaration(20)["ed_inj"]  # a hole can also make it too small
    # The sum leaves out both ends of a flare that runs past its period, not only the end.
    assert "before the period's first time stamp or after its last is left out" in p.declaration(20)["ed_inj"]


def test_a_fwhm_bin_below_a_minute_is_labeled_in_seconds():
    assert [p.fwhm_label(lo, hi) for lo, hi in zip(p.FWHM_EDGES_MIN[20], p.FWHM_EDGES_MIN[20][1:])] == [
        "FWHM 20 s-2 min", "FWHM 2-7 min", "FWHM 7-20 min", "FWHM 20-60 min"]
    assert p.fwhm_label(0.3333, 2.0) == "FWHM 20 s-2 min"  # the edge as a reply rounds it


def test_the_module_says_where_the_full_text_and_the_short_lines_go():
    doc = " ".join(p.__doc__.split())
    assert "copied into every result.json and provenance.json" in doc
    assert "The reply the client sees shows short(cadence)" in doc
