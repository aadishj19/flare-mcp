"""rank_flare_rates on real data from MAST. Run with:
uv run pytest -m remote tests/test_remote_rank.py -s

AU Mic (resolved by name) and TIC 140045538 in sector 1 at 120 s with min_ed 5 s and the default
48 rounds, through rank.prepare and rank.run in this process without the MCP layer. That is two
2 MB downloads, two detections and two injection tests. The test recomputes every measured column
of ranking.csv and ranking_sectors.csv from the two pair runs' own files (flares.csv,
injections.csv and the detection's provenance) with its own short code, without rank_procedure,
and prints both tables. No rate, count or recovery number is checked: none is frozen until the
repository owner has seen them.
"""

import csv
import json
import math
import statistics
import time

import pytest
from scipy.stats import chi2

from flare_mcp import store
from flare_mcp.tasks import completeness, flares, rank

pytestmark = pytest.mark.remote

TARGETS = ["AU Mic", "TIC 140045538"]
AU_MIC, OTHER = 441420236, 140045538
SECTOR, CADENCE, MIN_ED = 1, 120, 5.0
ROUNDS = 48  # the default
DAY_S = 86400.0
REL = 1e-12  # both sides compute the same numbers in the same order
ONE_SIGMA = 0.6826894921370859  # the probability inside one standard deviation of a normal
# The status texts of a measured sector, as the declaration words them.
PASSES, NOT_TESTED, UNDER = "passes", "not tested at this size", "under 50% recovery"
# poisson_conf_interval(n, "frequentist-confidence", sigma=1), pinned in the plan for 0 and 5.
PINNED = {0: (0.0, 1.841), 5: (2.840, 8.382)}


# ---- reading the files as text ----


def _rows(path):
    with open(path, newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames), list(reader)


def _flag(text):
    """The CSV texts True and False (the text "False" is truthy in Python)."""
    assert text in ("True", "False"), text
    return text == "True"


def _finite(text):
    """A cell as a finite float, or None when it is empty or not finite."""
    if text == "":
        return None
    value = float(text)
    return value if math.isfinite(value) else None


def _typed(text, kind):
    """A cell of ranking.csv or ranking_sectors.csv as a value: empty is None."""
    if text == "":
        return None
    if kind is bool:
        return _flag(text)
    return kind(text)


RANKING_KINDS = {
    "rank": int, "target": str, "tic_id": int, "comparable": bool, "sectors_used": int, "sectors_total": int,
    "flares_above": int, "observing_days": float, "rate_per_day": float, "rate_low": float, "rate_high": float,
    "overlaps_next": bool, "band_injected": int, "band_matched": int, "ed_ratio_median": float, "reason": str,
}
SECTOR_KINDS = {
    "tic_id": int, "sector": int, "status": str, "detection_run_id": str, "completeness_run_id": str,
    "flares_total": int, "flares_above": int, "flares_without_ed": int, "cadences": int, "observing_days": float,
    "band_injected": int, "band_matched": int, "floors_tested_lo_s": float, "floors_tested_hi_s": float,
    "failed_rounds": int, "searched_at": str,
}


def _read_typed(path, kinds):
    header, rows = _rows(path)
    assert header == list(kinds)
    return [{key: _typed(row[key], kinds[key]) for key in kinds} for row in rows]


# ---- the numbers, recomputed here ----


def _interval(n):
    """The central one-sigma Poisson interval on a count n. For n other than 0 and 5 it is computed
    here with scipy's chi-square quantiles directly, not with astropy's poisson_conf_interval:
    low = chi2.ppf(alpha / 2, 2n) / 2 and high = chi2.ppf(1 - alpha / 2, 2n + 2) / 2 with
    alpha = 1 - 0.6826894921370859 (Gehrels 1986, the frequentist-confidence interval)."""
    if n in PINNED:
        return PINNED[n], 5e-4
    alpha = 1 - ONE_SIGMA
    return (chi2.ppf(alpha / 2, 2 * n) / 2, chi2.ppf(1 - alpha / 2, 2 * n + 2) / 2), 1e-9


def _cadences(detection):
    """Cadences after cleaning: cadences_out of the last provenance step that is not the
    diagnostic re-read for the plots."""
    steps = detection["provenance"]["steps"]
    cleaned = [step for step in steps if not step["diagnostic"]]
    searched = [step for step in steps if step["call"] == "FlareLightCurve.find_flares"]
    assert cleaned and len(searched) == 1
    # The light curve the search ran on: the same count the detection test reads.
    assert cleaned[-1]["cadences_out"] == searched[0]["cadences_out"]
    return cleaned[-1]["cadences_out"]


def _sector(home, did, crid):
    """One measured pair's numbers from its two runs' own files."""
    _, flare_rows = _rows(store.run_dir(home, did) / flares.FILE_NAMES["flares"])
    eds = [_finite(row["ed_rec"]) for row in flare_rows]
    cadences = _cadences(flares.find_run(home, did))

    _, injection_rows = _rows(store.run_dir(home, crid) / completeness.FILE_NAMES["injections"])
    usable = []  # (injected ED, matched, measured ED or None)
    for row in injection_rows:
        if not _flag(row["scored"]):
            continue
        size = _finite(row["ed_inj_s"])
        if size is None or size <= 0:
            continue
        matched = _flag(row["recovered"])
        usable.append((size, matched, _finite(row["det_ed_rec"]) if matched else None))
    band = [matched for size, matched, _ in usable if MIN_ED <= size < 2 * MIN_ED]
    injected, matched = len(band), sum(band)
    if injected < 10:
        status = NOT_TESTED
    else:
        status = PASSES if 2 * matched >= injected else UNDER
    sizes = [size for size, _, _ in usable]
    floors = [e for e in sizes if sum(1 for s in sizes if e <= s < 2 * e) >= 10]
    return {
        "status": status,
        "flares_total": len(eds),
        "flares_above": sum(1 for ed in eds if ed is not None and ed >= MIN_ED),
        "flares_without_ed": sum(1 for ed in eds if ed is None),
        "cadences": cadences,
        "observing_days": cadences * CADENCE / DAY_S,
        "band_injected": injected,
        "band_matched": matched,
        "floors_tested_lo_s": min(floors) if floors else None,
        "floors_tested_hi_s": max(floors) if floors else None,
        "ratios": [measured / size for size, ok, measured in usable if ok and measured is not None
                   and measured >= MIN_ED],
        "scored": sum(1 for row in injection_rows if _flag(row["scored"])),
    }


def _star(records):
    """One star's row of ranking.csv (without rank and overlaps_next) from its sectors' numbers."""
    passing = [r for r in records if r["status"] == PASSES]
    if not passing:
        statuses = [r["status"] for r in records]
        n = sum(r["flares_above"] for r in records)
        cadences = sum(r["cadences"] for r in records)
        return {
            "comparable": False, "sectors_used": 0, "sectors_total": len(records), "flares_above": n,
            "cadences": cadences, "observing_days": cadences * CADENCE / DAY_S,
            "rate_per_day": None, "rate_low": None, "rate_high": None, "band_injected": None, "band_matched": None,
            "ed_ratio_median": None,
            "reason": UNDER if UNDER in statuses else NOT_TESTED if NOT_TESTED in statuses else statuses[0],
        }
    n = sum(r["flares_above"] for r in passing)
    cadences = sum(r["cadences"] for r in passing)
    days = cadences * CADENCE / DAY_S
    (low, high), tolerance = _interval(n)
    ratios = [ratio for r in passing for ratio in r["ratios"]]
    return {
        "comparable": True, "sectors_used": len(passing), "sectors_total": len(records), "flares_above": n,
        "cadences": cadences, "observing_days": days, "rate_per_day": n / days,
        "rate_low": low / days, "rate_high": high / days, "interval_tolerance": tolerance,
        "band_injected": sum(r["band_injected"] for r in passing),
        "band_matched": sum(r["band_matched"] for r in passing),
        "ed_ratio_median": statistics.median(ratios) if ratios else None, "reason": None,
    }


def _ranked(stars):
    """rank and overlaps_next: highest rate first (N1 x C2 against N2 x C1 in whole numbers), then
    the lower TIC id; equal rates share a rank; the stars that are not ranked follow by TIC id."""
    ranked = [s for s in stars if s["comparable"]]
    for i in range(len(ranked)):  # a plain selection sort, so the comparison is written out
        for j in range(i + 1, len(ranked)):
            a, b = ranked[i], ranked[j]
            left, right = a["flares_above"] * b["cadences"], b["flares_above"] * a["cadences"]
            if right > left or (right == left and b["tic_id"] < a["tic_id"]):
                ranked[i], ranked[j] = b, a
    for i, star in enumerate(ranked):
        before = ranked[i - 1] if i else None
        same = before is not None and (
            star["flares_above"] * before["cadences"] == before["flares_above"] * star["cadences"])
        star["rank"] = before["rank"] if same else i + 1
        after = ranked[i + 1] if i + 1 < len(ranked) else None
        star["overlaps_next"] = (after is not None and star["rate_low"] <= after["rate_high"]
                                 and after["rate_low"] <= star["rate_high"])
    rest = sorted((s for s in stars if not s["comparable"]), key=lambda s: s["tic_id"])
    for star in rest:
        star["rank"] = star["overlaps_next"] = None
    return ranked + rest


def _same(got, expected, key, rel=REL):
    if expected is None or isinstance(expected, (bool, int, str)):
        assert got == expected and type(got) is type(expected), (key, got, expected)
    else:
        assert got == pytest.approx(expected, rel=rel), (key, got, expected)


# ---- printing ----


def _cell(value, digits=4):
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}g}"
    return str(value)


def _table(heads, rows):
    widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(heads)]
    lines = ["  ".join(h.rjust(w) for h, w in zip(heads, widths))]
    lines += ["  ".join(c.rjust(w) for c, w in zip(row, widths)) for row in rows]
    return "\n".join(lines)


def _print_tables(ranking_rows, sector_rows):
    print("\nranking.csv:")
    print(_table(
        ["rank", "target", "TIC", "comparable", "sectors", "flares", "days", "rate/day", "low", "high",
         "overlaps", "matched/band", "ED ratio", "reason"],
        [[_cell(r["rank"]), r["target"], str(r["tic_id"]), str(r["comparable"]),
          f"{r['sectors_used']}/{r['sectors_total']}", _cell(r["flares_above"]), _cell(r["observing_days"]),
          _cell(r["rate_per_day"]), _cell(r["rate_low"]), _cell(r["rate_high"]), _cell(r["overlaps_next"]),
          "-" if r["band_injected"] is None else f"{r['band_matched']}/{r['band_injected']}",
          _cell(r["ed_ratio_median"]), _cell(r["reason"])] for r in ranking_rows],
    ))
    print("\nranking_sectors.csv:")
    print(_table(
        ["TIC", "sector", "status", "flares", "above", "no ED", "cadences", "days", "matched/band",
         "floors tested (s)", "failed rounds", "searched_at"],
        [[str(r["tic_id"]), str(r["sector"]), r["status"], _cell(r["flares_total"]), _cell(r["flares_above"]),
          _cell(r["flares_without_ed"]), _cell(r["cadences"]), _cell(r["observing_days"]),
          f"{r['band_matched']}/{r['band_injected']}",
          f"{_cell(r['floors_tested_lo_s'])} to {_cell(r['floors_tested_hi_s'])}", _cell(r["failed_rounds"]),
          r["searched_at"]] for r in sector_rows],
    ))


# ---- the test ----


def _mtimes(home):
    return {path: path.stat().st_mtime_ns for path in home.rglob("*") if path.is_file()}


def test_au_mic_and_tic_140045538_sector_1_at_2_minutes(isolated_home, tmp_path, monkeypatch):
    user = tmp_path / "user"
    user.mkdir()
    monkeypatch.setenv("HOME", str(user))
    home = isolated_home

    prepared = rank.prepare(TARGETS, CADENCE, MIN_ED, [SECTOR])
    params = prepared["params"]
    assert params["rounds"] == ROUNDS and params["sectors"] == [SECTOR] and params["min_ed"] == MIN_ED
    (tmp_path / "job").mkdir()
    started = time.perf_counter()
    result = rank.run(params, tmp_path / "job")
    took = time.perf_counter() - started
    rid = params["rank_run_id"]
    folder = store.run_dir(home, rid)
    assert rank.valid_result(result, rid)
    assert all((home / name).is_file() for name in result["files"])
    print(f"\nrank_flare_rates {TARGETS} sector {SECTOR} at {CADENCE} s, min_ed {MIN_ED:g} s, {ROUNDS} rounds: "
          f"{took:.0f} s")
    print(f"summary: {result['summary']}")
    print(f"warnings: {result['warnings']}")

    # Both stars, both pairs, each with a detection and an injection test with scored injections.
    ranking = _read_typed(folder / rank.FILE_NAMES["ranking"], RANKING_KINDS)
    sectors = _read_typed(folder / rank.FILE_NAMES["sectors"], SECTOR_KINDS)
    assert sorted(row["tic_id"] for row in ranking) == [OTHER, AU_MIC]
    assert {row["tic_id"]: row["target"] for row in ranking} == {AU_MIC: "AU Mic", OTHER: "TIC 140045538"}
    assert [(row["tic_id"], row["sector"]) for row in sectors] == [(OTHER, SECTOR), (AU_MIC, SECTOR)]
    assert result["pairs"]["total"] == result["pairs"]["measured"] == 2 and result["pairs"]["cannot"] == 0
    assert result["ranked"] + result["not_comparable"] == ranking  # the result holds the same cells

    expected = {}
    for row, pair in zip(sectors, result["pair_runs"]):
        tic = row["tic_id"]
        # The pair runs are those a detect_flares and an estimate_completeness call would make.
        did = flares.build_params(tic, SECTOR, CADENCE, params["parameters"])["params"]["run_id"]
        crid = completeness.build_params(home, did, ROUNDS)["completeness_run_id"]
        assert (row["detection_run_id"], row["completeness_run_id"]) == (did, crid)
        assert (pair["tic_id"], pair["sector"], pair["detection_run_id"], pair["completeness_run_id"]) == (
            tic, SECTOR, did, crid)
        injection_run = completeness.find_run(home, crid)
        assert injection_run is not None and injection_run["counts"]["scored"] > 0
        mine = _sector(home, did, crid)
        assert mine["scored"] == injection_run["counts"]["scored"]
        assert row["failed_rounds"] == injection_run["counts"]["failed_rounds"]
        for key in ("status", "flares_total", "flares_above", "flares_without_ed", "cadences", "observing_days",
                    "band_injected", "band_matched", "floors_tested_lo_s", "floors_tested_hi_s"):
            _same(row[key], mine[key], (tic, key))
        expected[tic] = mine
    assert result["pairs"]["passing"] == sum(1 for mine in expected.values() if mine["status"] == PASSES)

    # Each star's row, recomputed from its sectors' numbers.
    stars = _ranked([{**_star([expected[tic]]), "tic_id": tic} for tic in sorted(expected)])
    assert [row["tic_id"] for row in ranking] == [star["tic_id"] for star in stars]
    for row, star in zip(ranking, stars):
        for key in rank.RANKING_COLUMNS:
            if key in ("target", "tic_id"):
                continue
            tolerance = star.get("interval_tolerance", REL) if key in ("rate_low", "rate_high") else REL
            _same(row[key], star[key], (star["tic_id"], key), rel=tolerance)

    # searched_at of each pair is its star's in the checkpoint (for a name, the older of when it was
    # resolved and when its sectors were searched).
    checkpoint = json.loads(store.rank_checkpoint(home, rid).read_text())
    searched = {}
    for star in checkpoint["stars"]:
        assert star["status"] == "resolved" and SECTOR in star["sectors"], star
        searched[star["tic_id"]] = star["searched_at"]
    assert searched.keys() == {AU_MIC, OTHER}
    assert checkpoint["cannot"] == []
    assert checkpoint["position"] == {"done": 2, "total": 2, "tic_id": None, "sector": None}
    for row in sectors:
        assert row["searched_at"] == searched[row["tic_id"]]
    assert result["searched_at_oldest"] in searched.values()

    _print_tables(ranking, sectors)

    # The same request again returns the stored ranking: no archive call, no run, nothing written.
    def refused(*args, **kwargs):
        raise AssertionError("the stored ranking should have been returned")

    before = _mtimes(home)
    for module, name in ((rank.observations, "resolve_tic"), (rank.observations, "find_observations"),
                         (flares, "run"), (completeness, "run"), (rank, "_build")):
        monkeypatch.setattr(module, name, refused)
    assert rank.run(params, tmp_path / "job") == result
    assert _mtimes(home) == before
    # No relative or absolute recovery, rate or count is asserted: none is frozen until the
    # repository owner has seen them.
