"""The numbers of rank_flare_rates that are flare-mcp's own, on hand-written rows as csv.DictReader
gives them: every value is text."""

import json
import math
import statistics

import pytest

from flare_mcp import provenance
from flare_mcp import rank_procedure as p

MIN_ED = 5.0


def _flares(*eds):
    """flares.csv rows with these ed_rec cells (text)."""
    return [{"tstart": "1500.0", "tstop": "1500.01", "ed_rec": ed} for ed in eds]


def _inj(ed_inj, recovered="False", det="", scored="True"):
    """An injections.csv row; an unscored row has empty cells, as the completeness task writes it."""
    if scored != "True":
        recovered, det = "", ""
    return {"round": "0", "slot": "0", "placed": "True", "scored": scored, "ed_inj_s": ed_inj,
            "recovered": recovered, "det_ed_rec": det}


def _band(injected, matched, size="6.0", det="1.0"):
    """``injected`` scored injections of ``size`` in the band of MIN_ED, the first ``matched`` of them
    recovered with a measured ED of ``det`` (below MIN_ED by default, so they give no ratio)."""
    return [_inj(size, "True", det) if i < matched else _inj(size) for i in range(injected)]


def _passing(flares=0, cadences=7200, extra=()):
    """A sector that passes, with ``flares`` flares above MIN_ED; 7200 cadences at 120 s are 10 days."""
    return p.sector_numbers(_flares(*["50.0"] * flares), _band(10, 10) + list(extra), cadences, MIN_ED)


def _sector(injections, flares=(), cadences=1000, min_ed=MIN_ED):
    return p.sector_numbers(_flares(*flares), injections, cadences, min_ed)


# ---- one sector: the 50% test ----


def test_the_band_includes_min_ed_and_excludes_twice_min_ed():
    rows = [_inj("5.0"), _inj(repr(math.nextafter(10.0, 0.0))), _inj("10.0"), _inj(repr(math.nextafter(5.0, 0.0)))]
    assert _sector(rows)["band_injected"] == 2


def test_ten_in_the_band_with_five_matched_passes_and_with_four_does_not():
    passed = _sector(_band(10, 5))
    assert (passed["status"], passed["band_injected"], passed["band_matched"]) == ("passes", 10, 5)
    failed = _sector(_band(10, 4))
    assert (failed["status"], failed["band_injected"], failed["band_matched"]) == ("under 50% recovery", 10, 4)
    assert _sector(_band(11, 5))["status"] == "under 50% recovery"  # 5 of 11 is under half
    assert _sector(_band(11, 6))["status"] == "passes"


def test_nine_in_the_band_is_not_tested_even_with_every_one_matched():
    record = _sector(_band(9, 9) + [_inj("10.0", "True", "8.0")] * 5)  # the injections at 2 x min_ed are out
    assert (record["status"], record["band_injected"], record["band_matched"]) == ("not tested at this size", 9, 9)


def test_scored_and_recovered_are_read_as_text():
    unscored = [{"scored": "False", "ed_inj_s": "6.0", "recovered": "True", "det_ed_rec": "6.0"}] * 20
    record = _sector(_band(10, 0) + unscored)
    assert (record["status"], record["band_injected"], record["band_matched"]) == ("under 50% recovery", 10, 0)
    assert record["ratios"] == []
    for text in ("true", "1", "", "yes"):
        with pytest.raises(ValueError):
            _sector([_inj("6.0", scored=text) | {"recovered": "False"}])
        with pytest.raises(ValueError):
            _sector([_inj("6.0", recovered=text)])


def test_an_injection_without_a_usable_size_is_in_no_count():
    unusable = [_inj(size, "True", "6.0") for size in ("0", "0.0", "", "nan", "inf", "-6.0")] * 10
    alone = _sector(unusable)
    assert (alone["band_injected"], alone["band_matched"], alone["floors_tested_s"], alone["ratios"]) == (
        0, 0, None, [])
    with_band = _sector(_band(10, 5) + unusable)
    assert (with_band["band_injected"], with_band["band_matched"]) == (10, 5)
    assert with_band["floors_tested_s"] == [6.0, 6.0]


def test_ten_of_ten_matched_all_measured_below_min_ed_passes_and_gives_no_ratio():
    record = _sector(_band(10, 10, det="4.99"))
    assert record["status"] == "passes" and record["ratios"] == []
    star = p.star_numbers({1: record}, 120)
    assert star["comparable"] and star["ed_ratio_median"] is None


def test_the_ratios_of_the_matched_injections_measured_at_or_above_min_ed():
    rows = [_inj("6.0", "True", "12.0"),  # a ratio above one, in the band
            _inj("50.0", "True", "20.0"),  # any injected size counts
            _inj("8.0", "True", "5.0"),  # measured exactly min_ed
            _inj("8.0", "True", "4.999"),  # measured under min_ed
            _inj("80.0", "False"),  # missed
            _inj("80.0", "True", ""),  # matched without a measured ED
            _inj("80.0", "True", "nan")]
    assert _sector(rows)["ratios"] == [2.0, 0.4, 0.625]


# ---- one sector: the flares ----


def test_a_flare_at_exactly_min_ed_is_counted():
    record = _sector([], flares=("5.0", repr(math.nextafter(5.0, 0.0)), "120.5"))
    assert (record["flares_total"], record["flares_above"], record["flares_without_ed"]) == (3, 2, 0)


def test_a_flare_without_a_finite_ed_is_never_counted():
    record = _sector([], flares=("", "nan", "inf", "-inf", "7"))
    assert (record["flares_total"], record["flares_above"], record["flares_without_ed"]) == (5, 1, 4)


def test_a_damaged_cell_raises():
    with pytest.raises(ValueError):
        _sector([], flares=("abc",))
    with pytest.raises(ValueError):
        _sector([], flares=(None,))  # a short row: csv.DictReader fills the missing cells with None
    with pytest.raises(ValueError):
        _sector([_inj("six")])
    # Spellings float() takes that no table writer gives: underscores, spaces, other digits.
    for cell in ("1_0", " 10", "10 ", "١٠", "0x10", "1e", "."):
        with pytest.raises(ValueError):
            _sector([], flares=(cell,))
        with pytest.raises(ValueError):
            _sector([_inj(cell)])
    with pytest.raises(ValueError):
        _sector([], flares=("1" * 100000 + "x",))  # refused by its length, before any matching
    assert p._NUMBER_RE.fullmatch("1" * 100000 + "x") is None  # the pattern alone, in one pass
    with pytest.raises(ValueError):
        _sector([], flares=("1" * 65,))
    assert _sector([], flares=("1" * 64,))["flares_above"] == 1
    record = _sector([], flares=("10", "+10.", ".5e1", "1E+1", "-1e-3", "NaN", "-Infinity"))
    assert (record["flares_total"], record["flares_above"], record["flares_without_ed"]) == (7, 4, 2)


def test_the_record_of_a_sector():
    record = _sector(_band(10, 6), flares=("50.0", "1.0", ""), cadences=4321)
    assert tuple(record) == p.SECTOR_KEYS
    assert record == {"status": "passes", "flares_total": 3, "flares_above": 1, "flares_without_ed": 1,
                      "cadences": 4321, "band_injected": 10, "band_matched": 6, "floors_tested_s": [6.0, 6.0],
                      "ratios": []}
    for key in ("flares_total", "flares_above", "flares_without_ed", "cadences", "band_injected", "band_matched"):
        assert type(record[key]) is int, key


@pytest.mark.parametrize("cadences", [0, -1, True, 10.0, "10", None])
def test_the_cadences_must_be_a_whole_number_above_zero(cadences):
    with pytest.raises(ValueError):
        _sector([], cadences=cadences)


@pytest.mark.parametrize("min_ed", [0, -1.0, math.nan, math.inf, True, "5", None])
def test_min_ed_must_be_a_number_above_zero(min_ed):
    with pytest.raises(ValueError):
        _sector([], min_ed=min_ed)


# ---- one sector: the floors that were tested ----


def test_the_floors_tested_on_injections_at_1_10_and_100_s():
    rows = [_inj(size) for size in ("1.0", "10.0", "100.0") for _ in range(10)]
    record = _sector(rows)
    assert record["floors_tested_s"] == [1.0, 100.0]
    # A floor between the two can still be untested, and one slightly below the smaller can be tested.
    assert record["status"] == "not tested at this size"  # [5, 10) holds none of them
    assert _sector(rows, min_ed=0.9)["band_injected"] == 10
    fewer = [_inj(size) for size in ("1.0", "10.0") for _ in range(10)] + [_inj("100.0")] * 9
    assert _sector(fewer)["floors_tested_s"] == [1.0, 10.0]
    unscored = [_inj("1.0") for _ in range(9)] + [_inj("1.0", scored="False")]
    assert _sector(unscored)["floors_tested_s"] is None


def test_the_floors_tested_count_the_injections_in_e_to_twice_e():
    # 1.0 has 1.0 x 5, 1.5 x 4 and 1.9 in [1, 2): ten. 1.5 has 1.5 x 4, 1.9 and 2.5 x 5 in [1.5, 3): ten.
    rows = [_inj("1.0")] * 5 + [_inj("1.5")] * 4 + [_inj("1.9")] + [_inj("2.5")] * 5
    assert _sector(rows)["floors_tested_s"] == [1.0, 1.5]
    # Twice e itself is outside: nine at 1.0 and one at 2.0 test no floor.
    assert _sector([_inj("1.0")] * 9 + [_inj("2.0")])["floors_tested_s"] is None


# ---- one star ----


def test_zero_flares_give_rate_zero_and_the_counting_interval_up_to_1_841():
    star = p.star_numbers({1: _passing(flares=0, cadences=7200)}, 120)
    assert star["observing_days"] == 10.0
    assert (star["flares_above"], star["rate_per_day"], star["rate_low"]) == (0, 0.0, 0.0)
    assert star["rate_high"] == pytest.approx(1.841 / 10.0, abs=5e-5)


def test_five_flares_give_the_counting_interval_2_840_to_8_382():
    star = p.star_numbers({1: _passing(flares=5, cadences=7200)}, 120)
    assert star["rate_per_day"] == 0.5
    assert star["rate_low"] == pytest.approx(2.840 / 10.0, abs=5e-5)
    assert star["rate_high"] == pytest.approx(8.382 / 10.0, abs=5e-5)


def test_the_days_and_the_rate_are_not_rounded():
    star = p.star_numbers({1: _passing(flares=7, cadences=12345)}, 20)
    assert star["observing_days"] == 12345 * 20 / 86400
    assert star["rate_per_day"] == 7 / (12345 * 20 / 86400)
    assert p.observing_days(12345, 20) == star["observing_days"]


def test_two_passing_sectors_and_one_failing_sector_make_one_rate():
    # Ratios: sector 3 has 0.1, 0.2 and 0.3 (median 0.2), sector 5 has 0.9; the median of the two sector
    # medians would be 0.55, the median of the pooled four is 0.25. Sector 4 fails and is left out.
    three = _passing(flares=4, cadences=7200, extra=[_inj("100.0", "True", "10.0"), _inj("50.0", "True", "10.0"),
                                                     _inj("100.0", "True", "30.0")])
    five = _passing(flares=2, cadences=3600, extra=[_inj("100.0", "True", "90.0")])
    four = _sector(_band(10, 4) + [_inj("2.0", "True", "10.0")], flares=["50.0"] * 100, cadences=7200)
    assert four["status"] == "under 50% recovery" and four["ratios"] == [5.0]
    star = p.star_numbers({5: five, 3: three, 4: four}, 120)
    assert star["comparable"] and star["reason"] is None
    assert (star["sectors_used"], star["sectors_total"]) == (2, 3)
    assert (star["flares_above"], star["cadences"], star["observing_days"]) == (6, 10800, 15.0)
    assert star["rate_per_day"] == 6 / 15.0
    assert (star["band_injected"], star["band_matched"]) == (20, 20)
    assert statistics.median([statistics.median(three["ratios"]), statistics.median(five["ratios"])]) == (
        pytest.approx(0.55))
    assert star["ed_ratio_median"] == pytest.approx(0.25)


def test_a_star_with_no_detection_has_no_counts():
    star = p.star_numbers({1: p.sector_cannot("two light curve products in one sector")}, 120)
    assert star == {"comparable": False, "sectors_used": 0, "sectors_total": 1, "flares_above": None,
                    "cadences": None, "observing_days": None, "rate_per_day": None, "rate_low": None,
                    "rate_high": None, "band_injected": None, "band_matched": None, "ed_ratio_median": None,
                    "reason": "two light curve products in one sector"}
    assert tuple(star) == p.STAR_KEYS


def test_a_star_that_is_not_ranked_keeps_the_counts_of_its_sectors_with_a_detection():
    kept = p.sector_cannot("no scatter", _flares("6.0", "7.0", "1.0"), 3600, MIN_ED)
    assert (kept["flares_total"], kept["flares_above"], kept["cadences"], kept["band_injected"]) == (3, 2, 3600, None)
    under = _sector(_band(10, 4), flares=["50.0"] * 3, cadences=7200)
    star = p.star_numbers({1: under, 2: kept, 3: p.sector_cannot("download failed")}, 120)
    assert not star["comparable"] and star["reason"] == "under 50% recovery"
    assert (star["flares_above"], star["cadences"], star["observing_days"]) == (5, 10800, 15.0)
    assert (star["sectors_used"], star["sectors_total"], star["rate_per_day"]) == (0, 3, None)


def test_the_reason_of_a_star_that_is_not_ranked():
    under = _sector(_band(10, 4))
    untested = _sector(_band(9, 9))
    cannot = p.sector_cannot

    def reason(records):
        return p.star_numbers(records, 120)["reason"]

    assert reason({1: cannot("A"), 2: untested, 3: under}) == "under 50% recovery"
    assert reason({1: cannot("A"), 2: untested}) == "not tested at this size"
    assert reason({9: cannot("B"), 2: cannot("A")}) == "A"  # the lowest sector, whatever the order given
    assert reason({}) == "no SPOC light curve at this cadence"
    unresolved = p.star_not_resolved()
    assert unresolved["reason"] == "name not resolved" and unresolved["sectors_total"] == 0
    assert tuple(unresolved) == p.STAR_KEYS


def test_a_sector_that_could_not_be_measured():
    assert p.sector_cannot("no cadences left after cleaning") == {
        "status": "no cadences left after cleaning", "flares_total": None, "flares_above": None,
        "flares_without_ed": None, "cadences": None, "band_injected": None, "band_matched": None,
        "floors_tested_s": None, "ratios": []}
    for reason in ("passes", "not tested at this size", "under 50% recovery", "", None):
        with pytest.raises(ValueError):
            p.sector_cannot(reason)
    with pytest.raises(ValueError):
        p.sector_cannot("no scatter", _flares("6.0"))  # the detection's rows without its cadences
    with pytest.raises(ValueError):
        p.sector_cannot("no scatter", _flares("6.0"), 0, MIN_ED)


def test_a_cadence_other_than_20_or_120_s_is_refused():
    for cadence in (60, "120", None):
        with pytest.raises(ValueError):
            p.star_numbers({1: _passing()}, cadence)


def test_every_value_is_a_plain_python_value():
    star = p.star_numbers({1: _passing(flares=3, extra=[_inj("100.0", "True", "40.0")])}, 120)
    for key in ("observing_days", "rate_per_day", "rate_low", "rate_high", "ed_ratio_median"):
        assert type(star[key]) is float, key
    json.dumps([star, _passing(), p.star_not_resolved()], allow_nan=False)


# ---- the order ----


def _ranked(tic_id, flares, cadences, **extra):
    """A comparable star from one passing sector."""
    return {"tic_id": tic_id, **p.star_numbers({1: _passing(flares=flares, cadences=cadences)}, 120), **extra}


def _star(tic_id, flares, cadences, low, high):
    """A comparable star written by hand, for intervals no count gives."""
    return {"tic_id": tic_id, "comparable": True, "flares_above": flares, "cadences": cadences, "rate_low": low,
            "rate_high": high}


def test_one_flare_in_1001_cadences_ties_with_three_in_3003():
    one, three = _ranked(30, 1, 1001), _ranked(20, 3, 3003)
    assert one["rate_per_day"] != three["rate_per_day"]  # why the rates are compared in whole numbers
    slower = _ranked(10, 1, 2000)
    rows = p.order([one, slower, three])
    assert [(r["tic_id"], r["rank"]) for r in rows] == [(20, 1), (30, 1), (10, 3)]
    assert [r["overlaps_next"] for r in rows] == [True, True, False]


def test_the_highest_rate_comes_first_whatever_the_tic_ids():
    rows = p.order([_ranked(1, 1, 7200), _ranked(2, 40, 7200), _ranked(3, 5, 7200)])
    assert [(r["tic_id"], r["rank"]) for r in rows] == [(2, 1), (3, 2), (1, 3)]
    assert [r["overlaps_next"] for r in rows] == [False, True, False]  # 40 in 10 days is apart from 5


def test_touching_intervals_overlap():
    rows = p.order([_star(1, 3, 100, 1.0, 3.0), _star(2, 1, 100, 0.5, 1.0)])
    assert rows[0]["overlaps_next"] is True
    rows = p.order([_star(1, 3, 100, 1.0, 3.0), _star(2, 1, 100, 0.5, math.nextafter(1.0, 0.0))])
    assert rows[0]["overlaps_next"] is False
    assert rows[1]["overlaps_next"] is False  # the last ranked row


def test_stars_that_are_not_ranked_come_after_by_tic_id_and_unresolved_names_last():
    under = p.star_numbers({1: _sector(_band(10, 4), flares=["50.0"])}, 120)
    stars = [
        {"target": "zeta", **p.star_not_resolved(), "tic_id": None},
        {"target": "TIC 9", "tic_id": 9, **under},
        {"target": "TIC 50", **_ranked(50, 1, 7200)},
        {"target": "alpha", **p.star_not_resolved(), "tic_id": None},
        {"target": "TIC 4", "tic_id": 4, **p.star_numbers({}, 120)},
        {"target": "TIC 60", **_ranked(60, 9, 7200)},
    ]
    rows = p.order(stars)
    assert [r["target"] for r in rows] == ["TIC 60", "TIC 50", "TIC 4", "TIC 9", "zeta", "alpha"]
    assert [r["rank"] for r in rows] == [1, 2, None, None, None, None]
    assert [r["overlaps_next"] for r in rows][2:] == [None] * 4
    assert rows[1]["overlaps_next"] is False  # the last ranked row, though stars follow it
    assert "rank" not in stars[0]  # the stars given are not changed


def test_a_ranked_star_needs_a_tic_id():
    with pytest.raises(ValueError):
        p.order([_ranked(None, 1, 100)])


def test_nothing_to_order():
    assert p.order([]) == []


# ---- the procedure and its text ----


def test_the_procedure_goes_into_an_id_and_through_json_unchanged():
    proc = p.procedure()
    assert proc == {"revision": 1, "band_factor": 2.0, "min_band_injections": 10, "min_fraction": 0.5,
                    "interval": "frequentist-confidence", "sigma": 1}
    assert json.loads(json.dumps(proc, allow_nan=False)) == proc
    provenance.job_id("x", {"procedure": proc}, libraries={})


def test_the_columns_read_are_those_of_the_stored_tables():
    from flare_mcp.detectors import altaipony
    from flare_mcp.tasks.completeness import INJECTION_COLUMNS

    assert set(p.INJECTION_COLUMNS_READ) <= set(INJECTION_COLUMNS)
    assert set(p.FLARE_COLUMNS_READ) <= set(altaipony.CORE_COLUMNS)


def test_the_declaration_names_every_library_call_and_every_own_step():
    assert set(p.SHORT) == set(p.DECLARATION) == {"flares", "observing_time", "test", "pooling", "rate", "interval",
                                                  "order", "ed_ratio", "floors_tested"}
    for line in p.SHORT.values():
        assert len(line) <= 90, line
    for key in ("flares", "observing_time", "test", "pooling", "order", "ed_ratio", "floors_tested"):
        assert p.DECLARATION[key].startswith("flare-mcp's own"), key
        assert p.SHORT[key].startswith("flare-mcp's own"), key
    assert "flare-mcp's own" not in p.DECLARATION["interval"] + p.SHORT["interval"]
    assert 'astropy.stats.poisson_conf_interval(flares_above, interval="frequentist-confidence", sigma=1)' in (
        p.DECLARATION["interval"])
    assert "AltaiPony's measured equivalent duration ed_rec" in p.DECLARATION["flares"]
    assert "AltaiPony's match_flares" in p.DECLARATION["test"]
    # A single ratio can be above one (a measured ED larger than the injected one), as the caveat allows.
    assert "usually lower" in p.DECLARATION["ed_ratio"] and "falls below" not in p.DECLARATION["ed_ratio"]
    assert "usually lower" in p.CAVEAT


def test_the_labels_are_exact_and_in_the_declaration():
    assert p.LABELS == {
        "rate": "detections with measured ED >= min_ed per day of observing time in the sectors that passed",
        "test": "matched injections with injected ED in [min_ed, 2 x min_ed)",
        "ed_ratio": "measured over injected ED of the matched injections whose measured ED is >= min_ed",
    }
    for key, label in p.LABELS.items():
        assert label in p.DECLARATION[key], key


def test_the_numbers_in_the_text_come_from_the_constants():
    assert (p.PASSES, p.NOT_TESTED, p.UNDER) == ("passes", "not tested at this size", "under 50% recovery")
    test = p.DECLARATION["test"]
    assert "min_ed <= ed_inj_s < 2 x min_ed" in test and "at least 10 injections and at least 50%" in test
    assert "compared in whole numbers as 2 x matched >= injected" in test
    assert '"not tested at this size"' in test and '"under 50% recovery"' in test
    assert "in days of 86400 s" in p.DECLARATION["observing_time"]
    assert "at least 10 usable injections in [e, 2e)" in p.DECLARATION["floors_tested"]
    assert ">= 10 injected ED in [min_ed, 2 x min_ed), >= 50% matched" in p.SHORT["test"]
    assert "Equal rates share a rank (1, 1, 3)" in p.DECLARATION["order"]


def test_the_caveat_covers_its_points_and_stays_short():
    assert len(p.CAVEAT) <= 700
    for part in ("not corrected for missed flares", "Measured ED is usually lower than injected ED",
                 "differs from star to star", "same min_ed is not the same true flare size on every star",
                 "central counting uncertainty for the sectors used", "intervals overlap are not separated",
                 "failed the 50% test are left out", "describe its better sectors", "not an energy",
                 "away from detected flares"):
        assert part in p.CAVEAT, part


def test_the_module_says_where_the_full_text_and_the_short_lines_go():
    doc = " ".join(p.__doc__.split())
    assert "copied into every result.json and provenance.json" in doc
    assert "The reply the client sees shows SHORT" in doc
    assert "No number is rounded here" in doc
