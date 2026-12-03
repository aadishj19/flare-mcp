"""rank_flare_rates on synthetic stars (rank_fixtures.py) through the real lightkurve, AltaiPony,
astropy and the real detect_flares and estimate_completeness tasks. Only the archive is faked: in
this process by patching it (rank_fixtures.install), and inside worker processes by
fake_archive_worker.py.

The pair runs of four stars and their ranking are computed once per module in a template data
folder; tests get a copy of it, or only of its pair runs."""

import csv
import dataclasses
import json
import os
import shutil
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from astropy.stats import poisson_conf_interval

import rank_fixtures as rf
from flare_mcp import executor, plots, provenance, store
from flare_mcp import rank_procedure as procedure
from flare_mcp.config import load_config
from flare_mcp.detectors import altaipony
from flare_mcp.executor import TaskError
from flare_mcp.tasks import completeness, flares, rank
from flare_mcp.validation import InvalidInput

FAKE_WORKER = str(Path(__file__).with_name("fake_archive_worker.py"))
TARGETS = ["TIC 101", "TIC 102", "Star B", "TIC 105"]
DAY = 86400.0


def _clean_environment(mp, home, user):
    for name in list(os.environ):
        if name.startswith("FLARE_MCP_"):
            mp.delenv(name)
    mp.setenv("FLARE_MCP_HOME", str(home))
    mp.setenv("HOME", str(user))
    user.mkdir(parents=True, exist_ok=True)
    rf.settings(mp)
    rf.install(mp)
    mp.setattr(flares, "MAX_CLOSEUPS", 0)


@pytest.fixture(scope="module")
def template(tmp_path_factory):
    """A data folder holding the pair runs of TIC 101, 102, 103 and 105 in sector 11 and the ranking
    of TARGETS, made through rank.run itself."""
    base = tmp_path_factory.mktemp("rank")
    home = base / "flare-mcp-home"
    with pytest.MonkeyPatch.context() as mp:
        _clean_environment(mp, home, base / "user")
        mp.setenv("MPLCONFIGDIR", os.environ["MPLCONFIGDIR"])
        prepared = rank.prepare(TARGETS, rf.CADENCE, rf.MIN_ED, None)
        (base / "job").mkdir()
        result = rank.run(prepared["params"], base / "job")
    (home / "rank_calls.txt").unlink()
    return {"home": home, "prepared": prepared, "result": result}


@pytest.fixture(autouse=True)
def archive(isolated_home, tmp_path, monkeypatch):
    _clean_environment(monkeypatch, isolated_home, tmp_path / "user")
    (isolated_home.parent / "job").mkdir()  # the job folder of the rankings run in this process


def copy_of(template, home):
    shutil.copytree(template["home"], home)


def pairs_only(template, home, tics=(101, 102, 103, 105)):
    home.mkdir(parents=True, exist_ok=True)
    rf.copy_pairs(template["home"], home, tics)


def ranking(home, targets, sectors=None, min_ed=rf.MIN_ED, now=None):
    prepared = rank.prepare(targets, rf.CADENCE, min_ed, sectors)
    folder = home.parent / "job"
    folder.mkdir(exist_ok=True)
    return prepared, rank.run(prepared["params"], folder, now)


def builds(home):
    return [line for line in rf.calls(home) if line.startswith("build_")]


def read_csv(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def row_of(result, tic):
    return next(r for r in result["ranked"] + result["not_comparable"] if r["tic_id"] == tic)


def checkpoint(home, prepared):
    return json.loads(store.rank_checkpoint(home, prepared["params"]["rank_run_id"]).read_text())


# ---- the ranking ----


def test_two_stars_are_ranked_by_the_rate_of_their_own_flares(template):
    result, rid = template["result"], template["prepared"]["params"]["rank_run_id"]
    assert rank.valid_result(result, rid)
    assert [r["tic_id"] for r in result["ranked"]] == [101, 102]
    for rank_number, tic in ((1, 101), (2, 102)):
        row = row_of(result, tic)
        flares_counted, cadences = rf.counted_flares(tic), rf.unflagged_cadences(tic)
        days = cadences * rf.CADENCE / DAY
        assert (row["rank"], row["flares_above"], row["sectors_used"], row["sectors_total"]) == (
            rank_number, flares_counted, 1, 1)
        assert row["observing_days"] == pytest.approx(days, rel=1e-12)
        assert row["rate_per_day"] == pytest.approx(flares_counted / days, rel=1e-12)
        low, high = poisson_conf_interval(flares_counted, interval="frequentist-confidence", sigma=1)
        assert (row["rate_low"], row["rate_high"]) == (pytest.approx(low / days), pytest.approx(high / days))
        assert row["band_injected"] >= 10 and 2 * row["band_matched"] >= row["band_injected"]
        assert 0 < row["ed_ratio_median"] < 1.5
    assert (rf.counted_flares(101), rf.counted_flares(102), rf.unflagged_cadences(101)) == (4, 2, 7100)
    # 4 flares (interval 2.1 to 6.4) and 2 (0.7 to 3.9) over the same days: the intervals overlap.
    assert row_of(result, 101)["overlaps_next"] is True and row_of(result, 102)["overlaps_next"] is False


def test_a_star_under_half_recovery_is_listed_apart_with_its_raw_count(template):
    result = template["result"]
    star_b, star_c = row_of(result, 103), row_of(result, 105)
    assert [r["tic_id"] for r in result["not_comparable"]] == [103, 105]
    days = rf.unflagged_cadences(103) * rf.CADENCE / DAY
    assert (star_b["target"], star_b["comparable"], star_b["rank"], star_b["reason"]) == (
        "Star B", False, None, procedure.UNDER)
    assert star_b["flares_above"] == rf.counted_flares(103) == 2
    assert star_b["observing_days"] == pytest.approx(days, rel=1e-12) and star_b["rate_per_day"] is None
    assert star_c["reason"] == procedure.NOT_TESTED and star_c["flares_above"] == rf.counted_flares(105) == 1
    sectors = read_csv(template["home"] / "runs" / template["prepared"]["params"]["rank_run_id"] /
                       "ranking_sectors.csv")
    by_tic = {int(r["tic_id"]): r for r in sectors}
    assert by_tic[103]["status"] == procedure.UNDER
    assert int(by_tic[103]["band_injected"]) >= 10 and 2 * int(by_tic[103]["band_matched"]) < int(
        by_tic[103]["band_injected"])
    assert (result["pairs"], result["archive_dependent"]) == (
        {"total": 4, "measured": 4, "cannot": 0, "passing": 2}, True)


def test_the_files_the_roster_and_the_warnings(template):
    result, params = template["result"], template["prepared"]["params"]
    rid = params["rank_run_id"]
    folder = template["home"] / "runs" / rid
    names = sorted(f.removeprefix(f"runs/{rid}/") for f in result["files"])
    assert names == sorted(p.name for p in folder.iterdir()) == sorted(
        ["ranking.csv", "ranking_sectors.csv", "ranking.pdf", "ranking.png", "ranking_preview.png",
         "provenance.json", "result.json"])
    assert json.loads((folder / "provenance.json").read_text()) == result["provenance"]
    table = read_csv(folder / "ranking.csv")
    assert tuple(table[0]) == rank.RANKING_COLUMNS
    assert [r["tic_id"] for r in table] == ["101", "102", "103", "105"] and table[2]["rank"] == ""
    assert float(table[0]["rate_per_day"]) == result["ranked"][0]["rate_per_day"]  # full precision
    sectors = read_csv(folder / "ranking_sectors.csv")
    assert tuple(sectors[0]) == rank.SECTOR_COLUMNS and len(sectors) == 4
    assert min(sectors, key=lambda r: rank._time(r["searched_at"]))["searched_at"] == result["searched_at_oldest"]
    assert all(int(r["cadences"]) == rf.unflagged_cadences(int(r["tic_id"])) for r in sectors)
    # TIC 102 has two products in sector 11 and a 20 s light curve in sector 12: one pair.
    assert [(p["tic_id"], p["sector"]) for p in result["pair_runs"]] == [(101, 11), (102, 11), (103, 11), (105, 11)]
    assert result["warnings"] == [
        "One name was matched to a TIC id by position only (MAST turned the name into sky coordinates, and one "
        "catalog star lay within 1 arcsec of them), which for a cluster or a multiple system can be an arbitrary "
        "member: 'Star B' -> TIC 103.",
        "The archive answers for 1 star left out 1 row whose sector, cadence or year was missing or not usable.",
    ]
    assert result["declaration"] == procedure.DECLARATION and result["caveat"] == procedure.CAVEAT
    assert result["provenance"]["steps"][0]["call"] == "astropy.stats.poisson_conf_interval"
    saved = checkpoint(template["home"], template["prepared"])
    assert saved["position"] == {"done": 4, "total": 4, "tic_id": None, "sector": None}
    assert [s["status"] for s in saved["stars"]] == ["resolved"] * 4 and saved["cannot"] == []
    assert rank.checkpoint_position(template["home"], params) == saved["position"]


def test_the_pair_runs_have_the_ids_of_direct_requests(template, isolated_home):
    copy_of(template, isolated_home)
    for entry in template["result"]["pair_runs"]:
        direct = flares.prepare(f"TIC {entry['tic_id']}", 11, 120, "altaipony", None, None, None)["params"]
        assert direct["run_id"] == entry["detection_run_id"]
        injection = completeness.prepare(direct["run_id"], None)["params"]
        assert injection["completeness_run_id"] == entry["completeness_run_id"]


def test_rankings_where_no_star_passes_store_a_ranking_without_ranked_stars(template, isolated_home):
    pairs_only(template, isolated_home, (103,))
    prepared, result = ranking(isolated_home, ["TIC 103"], sectors=[11])
    assert result["ranked"] == [] and [r["reason"] for r in result["not_comparable"]] == [procedure.UNDER]
    assert result["provenance"]["steps"] == [] and not result["archive_dependent"]
    assert rank.find_run(isolated_home, prepared["params"]["rank_run_id"]) == result
    assert builds(isolated_home) == []
    prepared, result = ranking(isolated_home, ["Nowhere"])
    row = result["not_comparable"][0]
    assert (row["target"], row["tic_id"], row["reason"], row["sectors_total"]) == (
        "Nowhere", None, procedure.NOT_RESOLVED, 0)
    assert result["pairs"] == {"total": 0, "measured": 0, "cannot": 0, "passing": 0} and result["archive_dependent"]
    assert rank.find_run(isolated_home, prepared["params"]["rank_run_id"]) == result
    assert checkpoint(isolated_home, prepared)["stars"][0]["status"] == procedure.NOT_RESOLVED


def test_two_targets_of_one_star_are_counted_once_under_the_first(template, isolated_home):
    pairs_only(template, isolated_home, (101,))
    _, result = ranking(isolated_home, ["Star A", "Twin A", "TIC 101"], sectors=[11])
    assert [(r["target"], r["tic_id"]) for r in result["ranked"]] == [("Star A", 101)]
    assert result["not_comparable"] == [] and result["pairs"]["total"] == 1
    assert [c for c in rf.calls(isolated_home) if not c.startswith("product")] == [
        "resolve Star A", "search_mast 101", "resolve Twin A"]
    assert result["warnings"][1] == (
        "2 targets named a star already in the list and are counted once, under the first target: 'Twin A' as "
        "'Star A' (TIC 101) and 'TIC 101' as 'Star A' (TIC 101).")
    assert "'Star A' -> TIC 101 and 'Twin A' -> TIC 101" in result["warnings"][0]


# ---- star-sectors that cannot be measured ----


def test_no_scatter_after_a_detection_keeps_its_flares_and_is_tried_again_once_its_data_changes(
    template, isolated_home, monkeypatch
):
    from flare_mcp import completeness_procedure

    pairs_only(template, isolated_home, (101,))
    shutil.rmtree(rf.pair_folders(isolated_home, 101)[2])  # the injection test only
    monkeypatch.setattr(completeness_procedure, "scatter", lambda flux: 0.0)
    prepared, result = ranking(isolated_home, ["TIC 101"], sectors=[11])
    row = result["not_comparable"][0]
    days = rf.unflagged_cadences(101) * rf.CADENCE / DAY
    assert (row["reason"], row["flares_above"]) == (rank.NO_SCATTER, rf.counted_flares(101))
    assert row["observing_days"] == pytest.approx(days, rel=1e-12)
    entry = checkpoint(isolated_home, prepared)["cannot"]
    assert len(entry) == 1 and entry[0]["reason"] == rank.NO_SCATTER and entry[0]["detection_run_id"]
    assert result["pair_runs"][0]["detection_run_id"] == entry[0]["detection_run_id"]
    assert result["pair_runs"][0]["completeness_run_id"] is None and result["pairs"]["cannot"] == 1
    before = entry[0]["data_checksum"]
    # The same request again is answered by the stored ranking, and the "cannot" holds.
    assert ranking(isolated_home, ["TIC 101"], sectors=[11])[1] == result
    (isolated_home / "rank_calls.txt").unlink()
    # A re-released data file with the same flares: the stored ranking is out of date, and the pair
    # is run again (only the detection: the injection test fails the same way).
    rf.same_flares_other_bytes(isolated_home, 101)
    assert rank.find_run(isolated_home, prepared["params"]["rank_run_id"]) is None
    _, again = ranking(isolated_home, ["TIC 101"], sectors=[11])
    assert builds(isolated_home) == ["build_detection 101 11", "build_completeness 101 11"]
    after = checkpoint(isolated_home, prepared)["cannot"]
    assert len(after) == 1 and after[0]["data_checksum"] != before
    assert again["not_comparable"][0]["flares_above"] == rf.counted_flares(101)


def test_products_that_cannot_be_used_are_listed_and_not_tried_again(template, isolated_home):
    prepared, result = ranking(isolated_home, ["TIC 104", "TIC 107", "TIC 106"], sectors=[11])
    reasons = {r["tic_id"]: r["reason"] for r in result["not_comparable"]}
    assert reasons == {104: rank.SEVERAL, 107: rank.UNREADABLE, 106: procedure.NO_LIGHT_CURVE}
    assert result["archive_dependent"]  # a sector without a light curve rests on the archive
    saved = checkpoint(isolated_home, prepared)["cannot"]
    assert [(e["tic_id"], e["reason"], e["detection_run_id"]) for e in saved] == [
        (104, rank.SEVERAL, None), (107, rank.UNREADABLE, None)]  # no SPOC light curve: from the roster
    # lightkurve could not read the file twice: it was downloaded once more (flares.run does that).
    assert rf.calls(isolated_home).count("product 107 11") == 1
    assert result["pairs"] == {"total": 3, "measured": 0, "cannot": 3, "passing": 0}


def _fails_with(error):
    def failing(*args, **kwargs):
        raise TaskError("library_failed", "FlareLightCurve.detrend", type(error).__name__) from error

    return failing


@pytest.mark.parametrize(("error", "stops"), [(ValueError("x"), False), (MemoryError(), True)])
def test_a_failed_detection_is_a_cannot_unless_the_machine_failed(isolated_home, monkeypatch, error, stops):
    monkeypatch.setattr(altaipony, "search", _fails_with(error))
    if stops:
        with pytest.raises(TaskError) as caught:
            ranking(isolated_home, ["TIC 105"], sectors=[11])
        assert caught.value.record() == {"code": "library_failed", "stage": "FlareLightCurve.detrend",
                                         "class": "MemoryError"}
        assert not (isolated_home / "runs").exists() or not any((isolated_home / "runs").glob("*/result.json"))
    else:
        _, result = ranking(isolated_home, ["TIC 105"], sectors=[11])
        assert result["not_comparable"][0]["reason"] == rank.DETECTION_FAILED


@pytest.mark.parametrize("cause", [OSError, ValueError])
def test_a_baseline_that_differs_stops_the_job_only_when_the_machine_failed(template, isolated_home, monkeypatch,
                                                                             cause):
    pairs_only(template, isolated_home, (105,))
    shutil.rmtree(rf.pair_folders(isolated_home, 105)[2])

    def differs(*args):
        try:
            raise cause("/home/someone/private")
        except cause as exc:
            raise TaskError("baseline_differs", "read run") from exc

    monkeypatch.setattr(completeness, "_check_baseline", differs)
    if cause is OSError:
        with pytest.raises(TaskError) as caught:
            ranking(isolated_home, ["TIC 105"], sectors=[11])
        assert caught.value.code == "baseline_differs"
        assert not any((isolated_home / "runs").glob("*/ranking.csv"))
    else:
        _, result = ranking(isolated_home, ["TIC 105"], sectors=[11])
        row = result["not_comparable"][0]
        assert (row["reason"], row["flares_above"]) == (rank.BASELINE, rf.counted_flares(105))
        assert "someone" not in json.dumps(result)


def test_an_injection_table_cut_to_its_header_is_a_cannot_for_this_job_only(template, isolated_home):
    copy_of(template, isolated_home)
    params = template["prepared"]["params"]
    crid = next(p["completeness_run_id"] for p in template["result"]["pair_runs"] if p["tic_id"] == 102)
    table = store.run_dir(isolated_home, crid) / "injections.csv"
    table.write_text(table.read_text().splitlines()[0] + "\n")
    assert rank.find_run(isolated_home, params["rank_run_id"]) is None
    result = rank.run(params, isolated_home.parent / "job")
    assert row_of(result, 102)["reason"] == rank.MISMATCH and builds(isolated_home) == []
    assert [r["tic_id"] for r in result["ranked"]] == [101]
    assert checkpoint(isolated_home, template["prepared"])["cannot"] == []  # looked at again next time


# ---- what is stored, and when it is out of date ----


def test_a_ranking_that_rests_on_the_archive_goes_out_of_date_with_the_search_cache(template, isolated_home):
    copy_of(template, isolated_home)
    params, rid = template["prepared"]["params"], template["prepared"]["params"]["rank_run_id"]
    old = template["result"]
    searched = datetime.fromisoformat(old["searched_at_oldest"])
    assert rank.find_run(isolated_home, rid) == old
    assert rank.find_run(isolated_home, rid, now=searched + timedelta(days=6.9)) == old
    later = searched + timedelta(days=7, seconds=1)
    assert rank.find_run(isolated_home, rid, now=later) is None
    # Redone at that clock: every star is searched again (the search cache is cleared, as it would
    # have expired too), and no pair is built.
    shutil.rmtree(isolated_home / "mast" / "searches")
    new = rank.run(params, isolated_home.parent / "job", now=later)
    calls = rf.calls(isolated_home)
    assert builds(isolated_home) == [] and sorted(c for c in calls if c.startswith("search_mast")) == [
        "search_mast 101", "search_mast 102", "search_mast 103", "search_mast 105"]
    assert "resolve Star B" in calls
    assert new["ranked"] == old["ranked"] and new["searched_at_oldest"] >= old["searched_at_oldest"]
    assert rank.find_run(isolated_home, rid) == new


def test_a_ranking_of_named_sectors_of_tic_ids_does_not_rest_on_the_archive(template, isolated_home):
    pairs_only(template, isolated_home, (101,))
    prepared, result = ranking(isolated_home, ["TIC 101"], sectors=[11])
    assert not result["archive_dependent"]
    far = datetime.now(timezone.utc) + timedelta(days=365)
    assert rank.find_run(isolated_home, prepared["params"]["rank_run_id"], now=far) == result


def test_a_replaced_data_file_makes_the_ranking_stale_and_only_that_pair_is_built_again(template, isolated_home):
    copy_of(template, isolated_home)
    params = template["prepared"]["params"]
    rf.same_flares_other_bytes(isolated_home, 105)
    assert rank.find_run(isolated_home, params["rank_run_id"]) is None
    result = rank.run(params, isolated_home.parent / "job")
    assert builds(isolated_home) == ["build_detection 105 11", "build_completeness 105 11"]
    assert [r["tic_id"] for r in result["ranked"]] == [101, 102]
    assert row_of(result, 105)["flares_above"] == rf.counted_flares(105)
    assert rank.find_run(isolated_home, params["rank_run_id"]) == result


def test_injection_rows_changed_with_the_same_counts_make_the_ranking_stale(template, isolated_home):
    copy_of(template, isolated_home)
    params = template["prepared"]["params"]
    crid = next(p["completeness_run_id"] for p in template["result"]["pair_runs"] if p["tic_id"] == 101)
    path = store.run_dir(isolated_home, crid) / "injections.csv"
    rows = read_csv(path)
    hit = next(r for r in rows if r["recovered"] == "True")
    hit["det_ed_rec"] = repr(float(hit["det_ed_rec"]) * 1.5)  # counts unchanged
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    assert completeness.find_run(isolated_home, crid) is not None  # the completeness run itself is fine
    assert rank.find_run(isolated_home, params["rank_run_id"]) is None
    result = rank.run(params, isolated_home.parent / "job")
    assert builds(isolated_home) == [] and rank.find_run(isolated_home, params["rank_run_id"]) == result


@pytest.mark.parametrize("damage", ["ranking.csv", "result.json"])
def test_a_missing_table_or_a_broken_result_is_rebuilt_without_building_a_pair(template, isolated_home, damage):
    copy_of(template, isolated_home)
    params = template["prepared"]["params"]
    path = store.run_dir(isolated_home, params["rank_run_id"]) / damage
    if damage == "ranking.csv":
        path.unlink()
    else:
        path.write_text(json.dumps({**template["result"], "summary": 5}))
    assert rank.find_run(isolated_home, params["rank_run_id"]) is None
    assert rank.run(params, isolated_home.parent / "job") == template["result"]
    assert builds(isolated_home) == [] and [c for c in rf.calls(isolated_home) if c.startswith(("search", "resolve"))
                                            ] == []


# ---- stopping and going on ----


def test_an_empty_archive_answer_stops_the_job_and_leaves_the_star_pending(template, isolated_home, monkeypatch):
    prepared = rank.prepare(["TIC 109"], 120, rf.MIN_ED, None)
    with pytest.raises(TaskError) as caught:
        rank.run(prepared["params"], isolated_home.parent / "job")
    assert (caught.value.code, caught.value.stage) == ("no_light_curves", "search")
    saved = checkpoint(isolated_home, prepared)
    assert saved["position"] == {"done": 0, "total": None, "tic_id": 109, "sector": None}
    assert saved["stars"][0]["status"] == "pending" and saved["stars"][0]["tic_id"] == 109
    # A star whose answer is empty once and complete later.
    pairs_only(template, isolated_home, (101,))
    empty_once = [True]

    def search(tic):
        if empty_once.pop() if empty_once else False:
            return []
        return rf.search_mast(tic)

    monkeypatch.setattr(rank.observations, "search_mast", search)
    with pytest.raises(TaskError) as caught:
        ranking(isolated_home, ["Star A"], sectors=[11])
    assert caught.value.code == "no_light_curves"
    prepared = rank.prepare(["Star A"], 120, rf.MIN_ED, [11])
    assert checkpoint(isolated_home, prepared)["stars"][0]["status"] == "pending"
    _, result = ranking(isolated_home, ["Star A"], sectors=[11])
    assert [r["tic_id"] for r in result["ranked"]] == [101]


def test_an_archive_call_that_never_answers_is_cut_at_the_timeout(isolated_home, monkeypatch):
    released = threading.Event()
    real = rank.load_config
    monkeypatch.setattr(rank, "load_config", lambda: dataclasses.replace(real(), archive_timeout_s=0.2))

    def hangs(name):
        released.wait()
        return 101

    monkeypatch.setattr(rank.observations, "resolve_tic", hangs)
    try:
        with pytest.raises(TaskError) as caught:
            ranking(isolated_home, ["Star A"])
        assert caught.value.record() == {"code": "rank_archive", "stage": "search", "class": "TimeoutError"}
        prepared = rank.prepare(["Star A"], 120, rf.MIN_ED, None)
        assert checkpoint(isolated_home, prepared)["stars"][0]["status"] == "pending"
    finally:
        released.set()


def test_an_archive_error_in_the_roster_stops_the_job(isolated_home, monkeypatch):
    def down(tic):
        raise rank.observations.ArchiveError("The MAST archive search failed (ConnectionError).")

    monkeypatch.setattr(rank.observations, "search_mast", down)
    with pytest.raises(TaskError) as caught:
        ranking(isolated_home, ["TIC 101"])
    assert caught.value.record() == {"code": "rank_archive", "stage": "search", "class": "ArchiveError"}


def test_the_disk_limit_crossed_between_two_pairs_stops_the_job(template, isolated_home, monkeypatch):
    pairs_only(template, isolated_home, (101, 102))
    sizes = iter([0, 10**15])
    monkeypatch.setattr(store, "disk_use_bytes", lambda home: next(sizes))
    with pytest.raises(TaskError) as caught:
        ranking(isolated_home, ["TIC 101", "TIC 102"], sectors=[11])
    assert (caught.value.code, caught.value.stage) == ("disk_full", "ranking pairs")
    prepared = rank.prepare(["TIC 101", "TIC 102"], 120, rf.MIN_ED, [11])
    assert checkpoint(isolated_home, prepared)["position"] == {"done": 1, "total": 2, "tic_id": 102, "sector": 11}
    assert rank.find_run(isolated_home, prepared["params"]["rank_run_id"]) is None


def test_too_many_star_sectors_stop_the_job(isolated_home):
    with pytest.raises(TaskError) as caught:
        ranking(isolated_home, ["TIC 108"])  # 70 sectors at 120 s, 60 allowed
    assert (caught.value.code, caught.value.stage) == ("too_many_pairs", "ranking pairs")
    assert builds(isolated_home) == [] and not any(c.startswith("product") for c in rf.calls(isolated_home))


def test_a_checkpoint_is_read_only_when_it_fits_the_request_and_old_answers_are_asked_again(isolated_home):
    params = rank.prepare(["TIC 101", "Star B", "Nowhere"], 120, rf.MIN_ED, None)["params"]
    now = datetime(2026, 12, 2, 12, tzinfo=timezone.utc)
    saved = {
        "rank_run_id": params["rank_run_id"],
        "stars": [
            {"target": "TIC 101", "tic_id": 101, "status": "resolved", "sectors": [11],
             "searched_at": (now - timedelta(days=1)).isoformat(), "skipped_rows": 0},
            {"target": "Star B", "tic_id": 103, "status": "resolved", "sectors": [11],
             "searched_at": (now - timedelta(days=8)).isoformat(), "skipped_rows": 0},
            {"target": "Nowhere", "tic_id": None, "status": "name not resolved", "sectors": None,
             "searched_at": now.isoformat(), "skipped_rows": None},
        ],
        "cannot": [{"tic_id": 101, "sector": 12, "reason": rank.SEVERAL, "detection_run_id": None,
                    "data_checksum": None}],
        "position": {"done": 1, "total": 3, "tic_id": 101, "sector": 11},
    }
    store.write_atomic(store.rank_checkpoint(isolated_home, params["rank_run_id"]), saved)
    assert rank.checkpoint_position(isolated_home, params) == saved["position"]
    loaded = rank._load_checkpoint(isolated_home, params, now, 7)
    assert [s["status"] for s in loaded["stars"]] == ["resolved", "pending", "pending"]
    assert loaded["stars"][1]["tic_id"] is None and loaded["cannot"] == saved["cannot"]
    for change in (
        lambda c: c.update(rank_run_id="0" * 16),
        lambda c: c["stars"].pop(),
        lambda c: c["stars"][0].update(tic_id=102),  # not the TIC id the target names
        lambda c: c["stars"][0].update(sectors=[12, 11]),
        lambda c: c["stars"][0].update(searched_at="yesterday"),
        lambda c: c["stars"][2].update(searched_at="2026-12-02T12:00:00"),  # no offset
        lambda c: c["cannot"][0].update(reason="made up"),
        lambda c: c["cannot"][0].update(detection_run_id="0123456789abcdef"),  # SEVERAL keeps no detection
        lambda c: c["cannot"].append(dict(c["cannot"][0])),
        lambda c: c["position"].update(done=4),
    ):
        broken = json.loads(json.dumps(saved))
        change(broken)
        store.write_atomic(store.rank_checkpoint(isolated_home, params["rank_run_id"]), broken)
        assert rank.checkpoint_position(isolated_home, params) is None
        fresh = rank._load_checkpoint(isolated_home, params, now, 7)
        assert [s["status"] for s in fresh["stars"]] == ["pending"] * 3 and fresh["cannot"] == []


def test_the_checkpoint_folder_counts_toward_the_disk_limit(isolated_home):
    path = store.rank_checkpoint(isolated_home, "0123456789abcdef")
    store.write_atomic(path, {"x": "y" * 5000})
    assert store.disk_use_bytes(isolated_home) == path.stat().st_size >= 5000
    with pytest.raises(InvalidInput):
        store.rank_checkpoint(isolated_home, "../etc")


# ---- through the worker ----


def _wait(home, job, timeout=600):
    ends = time.monotonic() + timeout
    while time.monotonic() < ends:
        view = executor.read_job(home, job)
        if view is not None and view.state not in executor.LIVE:
            return view
        time.sleep(0.2)
    raise AssertionError(f"job {job} did not finish")


def test_a_continued_job_asks_the_archive_nothing_twice_and_builds_only_what_is_left(
    template, isolated_home, monkeypatch
):
    pairs_only(template, isolated_home, (101,))
    monkeypatch.setenv("FAKE_WORKER_RANK", "1")
    monkeypatch.setenv(rf.FAILS_ONCE, "105:11")
    local = executor.LocalExecutor([sys.executable, FAKE_WORKER, "0"])
    # In order: a pair that finishes, one with two products ("cannot"), one whose download fails once.
    prepared = rank.prepare(["Star A", "TIC 104", "Star C"], 120, rf.MIN_ED, [11])
    rank.submit(local, load_config(), prepared)
    view = _wait(isolated_home, prepared["job_id"])
    assert (view.state, view.error) == ("failed", {"code": "rank_archive", "stage": "download",
                                                   "class": "ConnectionError"})
    first = rf.calls(isolated_home)
    assert sorted(c for c in first if c.startswith(("resolve", "search_mast"))) == [
        "resolve Star A", "resolve Star C", "search_mast 101", "search_mast 104", "search_mast 105"]
    assert [c for c in first if c.startswith(("product", "build", "download"))] == [
        "product 104 11", "product 105 11", "download_failed 105 11"]
    assert rank.checkpoint_position(isolated_home, prepared["params"]) == {
        "done": 2, "total": 3, "tic_id": 105, "sector": 11}
    assert rank.find_run(isolated_home, prepared["params"]["rank_run_id"]) is None

    (isolated_home / "rank_calls.txt").unlink()
    rank.submit(local, load_config(), prepared)
    view = _wait(isolated_home, prepared["job_id"])
    assert view.state == "done", view
    assert rf.calls(isolated_home) == ["product 105 11", "build_detection 105 11", "build_completeness 105 11"]
    state, params, result = rank.job_outcome(isolated_home, prepared["job_id"])
    assert (state.state, params) == ("done", prepared["params"])
    assert result["pairs"] == {"total": 3, "measured": 2, "cannot": 1, "passing": 1}
    assert row_of(result, 104)["reason"] == rank.SEVERAL and result["ranked"][0]["tic_id"] == 101
    assert rank.params_problem(isolated_home, prepared["job_id"]) is None
    assert rank.request_warnings(params) == []
    assert list((isolated_home.parent / "user").iterdir()) == []  # the workers' HOME stays empty


def test_a_fault_in_a_pool_pass_stops_the_job_and_no_ranking_is_stored(isolated_home, monkeypatch):
    monkeypatch.setenv("FAKE_WORKER_RANK", "1")
    monkeypatch.setenv("FAKE_WORKER_POOL_FAULT", "1")
    monkeypatch.setenv("FLARE_MCP_WORKER_PROCESSES", "2")
    local = executor.LocalExecutor([sys.executable, FAKE_WORKER, "0"])
    prepared = rank.prepare(["TIC 105"], 120, rf.MIN_ED, [11])
    rank.submit(local, load_config(), prepared)
    view = _wait(isolated_home, prepared["job_id"])
    assert (view.state, view.error) == ("failed", {"code": "unexpected", "stage": "injection rounds",
                                                   "class": "MemoryError"})
    assert rank.find_run(isolated_home, prepared["params"]["rank_run_id"]) is None
    assert not store.run_dir(isolated_home, prepared["params"]["rank_run_id"]).exists()
    assert rf.calls(isolated_home).count("build_completeness 105 11") == 1
    assert rank.checkpoint_position(isolated_home, prepared["params"])["tic_id"] == 105


# ---- the request ----


def test_requests_are_checked_before_anything_runs(isolated_home, monkeypatch):
    monkeypatch.setattr(rank.observations, "resolve_tic", lambda name: pytest.fail("prepare reads no archive"))
    for targets, says in (
        ([], "1 to 20"),
        (["TIC 1"] * 21, "1 to 20"),
        ("TIC 5", "must be a list"),
        (["TIC 05", "tic5"], "twice"),
        (["AU Mic", "AU  Mic"], "twice"),
        ([5], "must be text"),
    ):
        with pytest.raises(InvalidInput, match=says):
            rank.prepare(targets, 120, 5.0, None)
    for bad in (0, 0.0009, 10**7, True, "5", float("nan"), float("inf"), None):
        with pytest.raises(InvalidInput, match="min_ed"):
            rank.prepare(["TIC 5"], 120, bad, None)
    for sectors, says in (([], "1 to 60"), ([11, 11], "twice"), ([0], "sector"), ((11,), "list"), ([True], "sector")):
        with pytest.raises(InvalidInput, match=says):
            rank.prepare(["TIC 5"], 120, 5.0, sectors)
    with pytest.raises(InvalidInput, match="cadence"):
        rank.prepare(["TIC 5"], 60, 5.0, None)
    with pytest.raises(InvalidInput, match="20 stars times 4 sectors are 80 star-sectors"):
        rank.prepare([f"TIC {i}" for i in range(1, 21)], 120, 5.0, [1, 2, 3, 4])
    params = rank.prepare(["tic 5", " AU   Mic "], 120, 5, [12, 11])["params"]
    assert (params["targets"], params["min_ed"], params["sectors"]) == (["TIC 5", "AU Mic"], 5.0, [11, 12])
    assert params["rounds"] == rf.ROUNDS and params["parameters"] == altaipony.effective_parameters(120)


def test_a_stored_request_checks_under_other_limits_and_anything_else_is_refused(isolated_home, monkeypatch):
    prepared = rank.prepare(["TIC 5", "TIC 6", "TIC 7"], 120, 5.0, [11, 12])
    params = prepared["params"]
    monkeypatch.setenv("FLARE_MCP_MAX_RANK_STARS", "1")
    monkeypatch.setenv("FLARE_MCP_MAX_RANK_PAIRS", "1")
    monkeypatch.setenv("FLARE_MCP_INJECTION_ROUNDS_DEFAULT", "1")
    monkeypatch.setenv("FLARE_MCP_INJECTION_ROUNDS_MAX", "1")
    with pytest.raises(InvalidInput):
        rank.prepare(["TIC 5", "TIC 6", "TIC 7"], 120, 5.0, [11, 12])
    assert rank.checked_params(params) == params
    for change in ({"min_ed": 5}, {"min_ed": True}, {"sectors": [12, 11]}, {"targets": ["TIC 05", "TIC 6", "TIC 7"]},
                   {"rounds": 10001}, {"rounds": None}, {"rank_run_id": "0" * 16},
                   {"procedure": {**params["procedure"], "sigma": 2}}, {"cadence": 20}, {"extra": 1}):
        with pytest.raises(TaskError) as caught:
            rank.checked_params({**params, **change})
        assert caught.value.code == "params_invalid", change
    monkeypatch.setattr(rank.observations, "find_observations", lambda t: pytest.fail("no archive call"))
    with pytest.raises(TaskError):
        rank.run({**params, "min_ed": 5}, isolated_home.parent)


def test_a_job_reports_its_ranking(template, isolated_home):
    copy_of(template, isolated_home)
    prepared = template["prepared"]
    job = isolated_home / "jobs" / prepared["job_id"]
    job.mkdir(parents=True)
    (job / "params.json").write_text(json.dumps({"task": rank.TASK, "params": prepared["params"],
                                                 "time_limit_s": 3600}))
    me = os.getpid()
    (job / "status.json").write_text(json.dumps({
        "state": "running", "pid": me, "proc_start": executor.process_start(me), "started_at": 1.0,
        "started_mono": time.monotonic(), "time_limit_s": 3600}))
    view, params, result = rank.job_outcome(isolated_home, prepared["job_id"])
    assert (view.state, params, result) == ("done", prepared["params"], template["result"])
    (job / "params.json").write_text(json.dumps({"task": "detect_flares", "params": prepared["params"]}))
    assert rank.job_params(isolated_home, prepared["job_id"]) is None


def test_the_expected_run_time_counts_every_pair():
    one = rank.expected_run_time_s(1, 4, 120, 48)
    assert one == rank.DETECTION_S + completeness.expected_run_time_s(48, 4, 120)
    assert rank.expected_run_time_s(60, 4, 120, 48) == 60 * one
    assert rank.expected_run_time_s(1, 4, 20, 48) > one


# ---- the stored result ----


def test_a_damaged_ranking_is_never_served(template):
    good, rid = template["result"], template["prepared"]["params"]["rank_run_id"]
    assert rank.valid_result(good, rid)
    for change in (
        lambda r: r.update(files=[f for f in r["files"] if f.rsplit("/", 1)[1] not in rank.FIGURE_FILES]),
        lambda r: r.update(warnings=["x" * rank.WARNING_MAX]),
    ):
        other = json.loads(json.dumps(good))
        change(other)
        assert rank.valid_result(other, rid)
    for change in (
        lambda r: r.update(extra=1),
        lambda r: r.pop("pair_runs"),
        lambda r: r.update(summary="x" * (rank.SUMMARY_MAX + 1)),
        lambda r: r["warnings"].append("x" * (rank.WARNING_MAX + 1)),
        lambda r: r.update(warnings=["x" * 500] * 4),
        lambda r: r.update(warnings=["x"] * 6),
        lambda r: r.update(min_ed_s=9.0),
        lambda r: r.update(min_ed_s=8),
        lambda r: r.update(cadence_s=20),
        lambda r: r.update(rounds=11),
        lambda r: r.update(caveat=""),
        lambda r: r["declaration"].update(rate="made up"),
        lambda r: r.update(searched_at_oldest="yesterday"),
        lambda r: r.update(archive_dependent=None),
        lambda r: r.update(archive_dependent=False),  # sectors were not named
        # The rows.
        lambda r: r["ranked"].reverse(),
        lambda r: r["ranked"][0].update(rank=2),
        lambda r: r["ranked"][1].update(rank=1),
        lambda r: r["ranked"][0].update(overlaps_next=False),
        lambda r: r["ranked"][1].update(overlaps_next=True),
        lambda r: r["ranked"][0].update(rate_per_day=r["ranked"][0]["rate_per_day"] * 1.01),
        lambda r: r["ranked"][0].update(flares_above=5),
        lambda r: r["ranked"][0].update(observing_days=r["ranked"][0]["observing_days"] + 1e-9),
        lambda r: r["ranked"][0].update(rate_low=r["ranked"][0]["rate_per_day"] * 1.01),
        lambda r: r["ranked"][0].update(rate_high=float("nan")),
        lambda r: r["ranked"][0].update(band_matched=1),
        lambda r: r["ranked"][0].update(band_injected=9),
        lambda r: r["ranked"][0].update(ed_ratio_median=-1.0),
        lambda r: r["ranked"][0].update(reason="no"),
        lambda r: r["ranked"][0].update(target="TIC 999"),
        lambda r: r["ranked"][0].update(tic_id=102),
        lambda r: r["ranked"].append(dict(r["ranked"][0])),
        lambda r: r["ranked"][0].pop("reason"),
        lambda r: r["not_comparable"].reverse(),
        lambda r: r["not_comparable"][0].update(reason="whatever"),
        lambda r: r["not_comparable"][0].update(rank=3),
        lambda r: r["not_comparable"][0].update(observing_days=None),
        lambda r: r["not_comparable"][0].update(tic_id=None),
        lambda r: r["not_comparable"].pop(),
        # The pairs.
        lambda r: r["pairs"].update(passing=3),
        lambda r: r["pairs"].update(measured=3),
        lambda r: r["pairs"].update(cannot=1),
        lambda r: r["pair_runs"].reverse(),
        lambda r: r["pair_runs"].pop(),
        lambda r: r["pair_runs"][0].update(flares_sha256=None),
        lambda r: r["pair_runs"][0].update(detection_run_id="../etc"),
        lambda r: r["pair_runs"][0].update(tic_id=999),
        lambda r: r["pair_runs"][0].update(injections_sha256="X" * 64),
        # The files and provenance.
        lambda r: r["files"].append("/etc/passwd"),
        lambda r: r["files"].remove(f"runs/{rid}/ranking.png"),
        lambda r: r["provenance"].update(run_id="f" * 16),
        lambda r: r["provenance"].update(targets=["TIC 101"]),
        lambda r: r["provenance"].update(rounds=11),
        lambda r: r["provenance"].update(min_ed_s=9.0),
        lambda r: r["provenance"]["procedure"].update(sigma=2),
        lambda r: r["provenance"]["libraries"]["astropy"].update(version="0"),
        lambda r: r["provenance"].update(flare_mcp_version="9.9.9"),
        lambda r: r["provenance"].update(steps=[]),
        lambda r: r["provenance"]["steps"][0].update(arguments={"interval": "root-n"}),
        lambda r: r["provenance"].pop("declaration"),
        lambda r: r["ranked"][0].update(rate_per_day=10**400),
    ):
        broken = json.loads(json.dumps(good))
        change(broken)
        assert not rank.valid_result(broken, rid)
    assert not rank.valid_result(good, "0" * 16)


def test_the_warnings_name_at_most_ten_and_stay_inside_their_bound():
    names = [f"Star {'x' * 30} {i}" for i in range(20)]  # under the 40 characters of a name
    stars = [{"target": name, "tic_id": 10_000_000_000 + i, "status": "resolved", "sectors": [], "searched_at": "",
              "skipped_rows": 3} for i, name in enumerate(names)]
    merged = [(name, names[0], 10_000_000_000) for name in names[1:]]
    first = {s["tic_id"]: s for s in stars}
    outcomes = [{"record": {"flares_without_ed": 2}}] * 3
    warnings = rank._warnings({"stars": stars}, merged, first, outcomes)
    assert len(warnings) == 4 and all(len(w) <= rank.WARNING_MAX for w in warnings)
    assert warnings[0].startswith("20 names were matched") and warnings[0].endswith("more.")
    assert warnings[1].startswith("19 targets named a star already in the list") and warnings[1].endswith("more.")
    assert warnings[2] == ("6 detected flares in 3 star-sectors have no measured equivalent duration (ed_rec empty "
                           "or not finite) and are not counted.")
    assert warnings[3] == ("The archive answers for 20 stars left out 60 rows whose sector, cadence or year was "
                           "missing or not usable.")
    assert sum(map(len, warnings)) <= rank.WARNINGS_TOTAL_MAX


def test_a_figure_that_fails_leaves_a_warning_and_the_ranking_finishes(template, isolated_home, monkeypatch):
    pairs_only(template, isolated_home, (101,))

    def broken(stem, **kwargs):
        stem.with_suffix(".pdf").write_bytes(b"half")
        raise ValueError("/home/someone/fonts")

    monkeypatch.setattr(plots, "ranking", broken)
    prepared, result = ranking(isolated_home, ["TIC 101"], sectors=[11])
    assert result["warnings"][-1] == (
        "These plots could not be drawn, so they are missing from the files: the ranking plot.")
    assert not any(f.endswith((".pdf", ".png")) for f in result["files"])
    assert rank.find_run(isolated_home, prepared["params"]["rank_run_id"]) == result


def _drawn(monkeypatch):
    seen = []
    real = plots._save

    def save(fig, *args, **kwargs):
        ax = fig.axes[0]
        seen.append({"scale": ax.get_xscale(), "texts": [t.get_text() for t in ax.texts],
                     "label": ax.get_xlabel(),  # the star names from the top of the plot down
                     "ticks": [t.get_text() for t in sorted(ax.get_yticklabels(), key=lambda t: -t.get_position()[1])]})
        return real(fig, *args, **kwargs)

    monkeypatch.setattr(plots, "_save", save)
    return seen


def _star(target, rate, n=2, days=10.0):
    return {"target": target, "rate_per_day": rate, "rate_low": rate / 2, "rate_high": rate * 2 + 0.1,
            "flares_above": n, "observing_days": days}


def test_the_ranking_plot_picks_its_axis_and_names_the_stars_not_ranked(tmp_path, monkeypatch):
    seen = _drawn(monkeypatch)
    plots.ranking(tmp_path / "a", stars=[_star("TIC 1", 5.0), _star("TIC 2", 0.1)], not_ranked=[], min_ed=8.0,
                  description="a test")
    plots.ranking(tmp_path / "b", stars=[_star("TIC 1", 5.0), _star("TIC 2", 0.3)], not_ranked=[], min_ed=8.0,
                  description="a test")
    plots.ranking(tmp_path / "c", stars=[_star("TIC 1", 5.0), _star("TIC 2", 0.0, n=0)], not_ranked=[], min_ed=8.0,
                  description="a test")
    written = plots.ranking(tmp_path / "d", stars=[], not_ranked=[f"TIC {i}" for i in range(12)], min_ed=8.0,
                            description="a test", preview=True)
    assert [s["scale"] for s in seen[:3]] == ["log", "linear", "linear"]
    assert seen[0]["ticks"] == ["TIC 1", "TIC 2"]  # the first in rank order, the highest rate, at the top
    assert "2 in 10.0 d" in seen[0]["texts"]
    assert "No star passed the test" in seen[3]["texts"]
    assert "Not ranked: TIC 0, TIC 1" in seen[3]["label"] and "and 2 more" in seen[3]["label"]
    assert [p.name for p in written] == ["d.pdf", "d.png", "d_preview.png"]


def test_the_ranking_id_and_the_job_id_follow_every_input(isolated_home):
    base = rank.prepare(["TIC 5"], 120, 5.0, None)
    for other in (rank.prepare(["TIC 6"], 120, 5.0, None), rank.prepare(["TIC 5"], 20, 5.0, None),
                  rank.prepare(["TIC 5"], 120, 5.5, None), rank.prepare(["TIC 5"], 120, 5.0, [11])):
        assert other["params"]["rank_run_id"] != base["params"]["rank_run_id"]
        assert other["job_id"] != base["job_id"]
    assert rank.prepare(["tic5"], 120, 5, None) == base
    assert base["params"]["rank_run_id"] == provenance.rank_run_id(
        **{k: v for k, v in base["params"].items() if k != "rank_run_id"})
