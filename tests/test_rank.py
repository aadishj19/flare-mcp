"""rank_flare_rates on synthetic stars (rank_fixtures.py) through the real lightkurve, AltaiPony,
astropy and the real detect_flares and estimate_completeness tasks. Only the archive is faked: in
this process by patching it (rank_fixtures.install), and inside worker processes by
fake_archive_worker.py.

The pair runs of four stars and their ranking are computed once per module in a template data
folder; tests get a copy of it, or only of its pair runs."""

import csv
import dataclasses
import gzip
import hashlib
import json
import os
import pickle
import shutil
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from astropy.stats import poisson_conf_interval

import plot_faults
import rank_fixtures as rf
import synthetic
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


def test_two_targets_of_one_star_are_counted_once_under_the_first(template, isolated_home, monkeypatch):
    pairs_only(template, isolated_home, (101,))
    searched = []
    real = rank.observations.find_observations

    def find_observations(target):  # counted here: a second call would be answered by the search cache
        searched.append(target)
        return real(target)

    monkeypatch.setattr(rank.observations, "find_observations", find_observations)
    _, result = ranking(isolated_home, ["Star A", "Twin A", "TIC 101"], sectors=[11])
    assert searched == ["TIC 101"]
    assert [(r["target"], r["tic_id"]) for r in result["ranked"]] == [("Star A", 101)]
    assert result["not_comparable"] == [] and result["pairs"]["total"] == 1
    assert [c for c in rf.calls(isolated_home) if not c.startswith("product")] == [
        "resolve Star A", "search_mast 101", "resolve Twin A"]
    assert result["warnings"][1] == (
        "2 targets named a star already in the list and are counted once, under the first target: 'Twin A' as "
        "'Star A' (TIC 101) and 'TIC 101' as 'Star A' (TIC 101).")
    assert "'Star A' -> TIC 101 and 'Twin A' -> TIC 101" in result["warnings"][0]


def test_a_name_merged_into_an_earlier_star_keeps_the_older_of_its_two_archive_answers(template, isolated_home):
    """'Star A' is resolved at the job's clock, an hour before the sector search of TIC 101 is
    stamped: merged into TIC 101, it keeps the time it was resolved, so its TIC id is kept no longer
    than the search cache keeps an answer."""
    pairs_only(template, isolated_home, (101,))
    earlier = datetime.now(timezone.utc) - timedelta(hours=1)
    prepared, result = ranking(isolated_home, ["TIC 101", "Star A"], sectors=[11], now=earlier)
    first, merged = checkpoint(isolated_home, prepared)["stars"]
    assert (merged["status"], merged["tic_id"]) == ("resolved", 101)
    assert rank._time(first["searched_at"]) > earlier
    assert merged["searched_at"] == rank._stamp(earlier) == result["searched_at_oldest"]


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


def test_products_that_cannot_be_used_are_listed_and_not_tried_again_within_the_search_cache(
    template, isolated_home, monkeypatch
):
    downloads = []
    real_download = flares._download

    def download(rows, folder):
        downloads.append(int(rows[0]["target_name"]))
        return real_download(rows, folder)

    monkeypatch.setattr(flares, "_download", download)
    targets = ["TIC 104", "TIC 107", "TIC 106"]
    prepared, result = ranking(isolated_home, targets, sectors=[11])
    rid = prepared["params"]["rank_run_id"]
    reasons = {r["tic_id"]: r["reason"] for r in result["not_comparable"]}
    assert reasons == {104: rank.SEVERAL, 107: rank.UNREADABLE, 106: procedure.NO_LIGHT_CURVE}
    assert result["archive_dependent"]  # pairs without a detection rest on the archive
    saved = checkpoint(isolated_home, prepared)["cannot"]
    assert [(e["tic_id"], e["reason"], e["detection_run_id"]) for e in saved] == [
        (104, rank.SEVERAL, None), (107, rank.UNREADABLE, None)]  # no SPOC light curve: from the roster
    # lightkurve could not read the file twice: it was downloaded once more (flares.run does that).
    assert downloads == [107, 107]
    assert result["pairs"] == {"total": 3, "measured": 0, "cannot": 3, "passing": 0}

    # Within the search cache the ranking is current, and made again (its folder removed) it tries
    # neither pair again.
    searched = datetime.fromisoformat(result["searched_at_oldest"])
    within = searched + timedelta(days=6)
    assert rank.find_run(isolated_home, rid, now=within) == result
    shutil.rmtree(store.run_dir(isolated_home, rid))
    (isolated_home / "rank_calls.txt").unlink()
    _, again = ranking(isolated_home, targets, sectors=[11], now=within)
    assert again["not_comparable"] == result["not_comparable"] and downloads == [107, 107]
    assert not any(c.startswith(("product", "search_mast")) for c in rf.calls(isolated_home))

    # After it the stars' archive answers are old, and the "cannot" entries go with them: both
    # pairs are tried again. The clock is past the cache period of the newest search, so of every one.
    newest = max(datetime.fromisoformat(s["searched_at"]) for s in checkpoint(isolated_home, prepared)["stars"])
    after = newest + timedelta(days=7, seconds=1)
    assert rank.find_run(isolated_home, rid, now=after) is None
    _, last = ranking(isolated_home, targets, sectors=[11], now=after)
    calls = rf.calls(isolated_home)
    # The file kept from the second download is read first, then downloaded once more.
    assert "product 104 11" in calls and "product 107 11" in calls and downloads == [107] * 3
    assert {r["tic_id"]: r["reason"] for r in last["not_comparable"]} == reasons
    assert len(checkpoint(isolated_home, prepared)["cannot"]) == 2


def test_a_downloaded_file_of_another_star_is_listed_and_not_kept(isolated_home, monkeypatch):
    real_download = flares._download

    def download(rows, folder):
        path = real_download(rows, folder)
        tic = int(rows[0]["target_name"])
        if tic == 105:  # the archive serves the light curve of TIC 106 under the product name of TIC 105
            spec = rf.STARS[tic]
            path.unlink()
            synthetic.write_spoc_file(path, tic=tic + 1, sector=rf.SECTOR, cadence=rf.CADENCE, days=spec["days"],
                                      flares=spec["flares"], quality=rf.QUALITY, noise=spec["noise"])
        return path

    monkeypatch.setattr(flares, "_download", download)
    _, result = ranking(isolated_home, ["TIC 105"], sectors=[11])
    assert [(r["tic_id"], r["reason"]) for r in result["not_comparable"]] == [(105, rank.WRONG_STAR)]
    assert builds(isolated_home) == []  # found when the file is read, before any run is built
    tess = isolated_home / "mast" / "tess"
    assert [p.name for p in tess.iterdir() if p.name != ".locks"] == []


def _fails_with(error):
    def failing(*args, **kwargs):
        raise TaskError("library_failed", "FlareLightCurve.detrend", type(error).__name__) from error

    return failing


@pytest.mark.parametrize(("error", "stops"), [
    (ValueError("x"), None), (MemoryError(), "unexpected"), (gzip.BadGzipFile("x"), "data_folder")])
def test_a_failed_detection_is_a_cannot_unless_the_machine_failed(isolated_home, monkeypatch, error, stops):
    monkeypatch.setattr(altaipony, "search", _fails_with(error))
    if stops:
        with pytest.raises(TaskError) as caught:
            ranking(isolated_home, ["TIC 105"], sectors=[11])
        # Stopped as the worker stops on the same exception raised directly (an OSError subclass of a
        # module, BadGzipFile, as data_folder), with the stage of the detection.
        assert caught.value.record() == {"code": stops, "stage": "FlareLightCurve.detrend",
                                         "class": type(error).__name__}
        assert caught.value.__cause__.code == "library_failed"
        assert not (isolated_home / "runs").exists() or not any((isolated_home / "runs").glob("*/result.json"))
    else:
        _, result = ranking(isolated_home, ["TIC 105"], sectors=[11])
        assert result["not_comparable"][0]["reason"] == rank.DETECTION_FAILED


@pytest.mark.parametrize(("which", "error"), [("every", MemoryError), ("unmasked", OSError)])
def test_a_machine_failure_in_a_read_stops_the_job_and_is_never_stored_as_unreadable(
    isolated_home, monkeypatch, which, error
):
    """lightkurve.read turns every exception into Unreadable: a MemoryError at every read (also
    after the second download), or an OSError only in the unmasked re-read for the plots after
    the detection, is the machine and stops the job."""
    import lightkurve

    real = lightkurve.read

    def read(path, **kwargs):
        if which == "every" or kwargs.get("quality_bitmask") == "none":
            raise error()
        return real(path, **kwargs)

    monkeypatch.setattr(lightkurve, "read", read)
    with pytest.raises(TaskError) as caught:
        ranking(isolated_home, ["TIC 105"], sectors=[11])
    code = "data_folder" if error is OSError else "unexpected"  # as worker.py records them
    assert caught.value.record() == {"code": code, "stage": "lightkurve.read", "class": error.__name__}
    prepared = rank.prepare(["TIC 105"], rf.CADENCE, rf.MIN_ED, [11])
    assert checkpoint(isolated_home, prepared)["cannot"] == []
    assert rank.find_run(isolated_home, prepared["params"]["rank_run_id"]) is None


@pytest.mark.parametrize("code", ["search_failed", "download_failed", "download_incomplete", "no_product"])
def test_an_archive_failure_in_a_detection_stops_the_job(isolated_home, monkeypatch, code):
    def fails(params, folder):
        raise TaskError(code, "search")

    monkeypatch.setattr(flares, "run", fails)
    with pytest.raises(TaskError) as caught:
        ranking(isolated_home, ["TIC 105"], sectors=[11])
    assert (caught.value.code, caught.value.stage) == ("rank_archive", "search")
    prepared = rank.prepare(["TIC 105"], rf.CADENCE, rf.MIN_ED, [11])
    assert checkpoint(isolated_home, prepared)["cannot"] == []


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
        from flare_mcp import server

        with pytest.raises(TaskError) as caught:
            ranking(isolated_home, ["TIC 105"], sectors=[11])
        record = caught.value.record()
        assert record == {"code": "data_folder", "stage": "read run", "class": "OSError"}
        assert caught.value.__cause__.code == "baseline_differs"
        assert not any((isolated_home / "runs").glob("*/ranking.csv"))
        # The reply speaks of the machine, not of a flare table that differs, and offers calling again
        # (baseline_differs would not: calling again cannot help with a table that differs).
        params = rank.prepare(["TIC 105"], rf.CADENCE, rf.MIN_ED, [11])["params"]
        text = server._stopped("e" * 16, executor.JobView("failed", record, 1.0), params, rank.TASK)[0]
        assert ("The job could not read or write a file (OSError) at stage read run. If the flare-mcp data folder "
                "is full or cannot be written, free space or fix it and call again.") in text
        assert "Calling rank_flare_rates again with the same arguments starts it again" in text
        assert "Running the detection again without injections" not in text
    else:
        _, result = ranking(isolated_home, ["TIC 105"], sectors=[11])
        row = result["not_comparable"][0]
        assert (row["reason"], row["flares_above"]) == (rank.BASELINE, rf.counted_flares(105))
        assert "someone" not in json.dumps(result)


def _from_a_pool(error):
    """``error`` as it comes back from a pool process of estimate_completeness: pickled, which keeps
    its class and attributes (a TaskError's code, stage and cls) and drops its cause and context,
    then given the remote traceback, as text, for its cause, as concurrent.futures does."""
    from concurrent.futures.process import _ExceptionWithTraceback

    try:
        raise error from MemoryError()
    except TaskError as exc:
        sent = _ExceptionWithTraceback(exc, exc.__traceback__)
    received = pickle.loads(pickle.dumps(sent))
    assert type(received.__cause__).__name__ == "_RemoteTraceback" and received.__context__ is None
    return received


@pytest.mark.parametrize(("where", "cls", "code"), [
    ("here", "MemoryError", "unexpected"),
    ("here", "BadGzipFile", "data_folder"),  # an OSError subclass of a module, as worker.py records it
    # The library's own failure in the detection without injections, before the rounds.
    ("here", "ValueError", "library_failed"),
    ("pool", "MemoryError", "unexpected"),
    ("pool", "PermissionError", "data_folder"),
    # A round raises only when the machine failed: here a ValueError raised while handling a MemoryError.
    ("pool", "ValueError", "unexpected"),
])
def test_a_machine_failure_in_the_injection_test_stops_the_job_with_the_code_of_its_class(
    template, isolated_home, monkeypatch, where, cls, code
):
    """A library_failed from the injection test whose chain holds a MemoryError or an OSError stops
    the job as the worker stops on that exception. One sent back from a pool process of the rounds
    has lost its chain and keeps only the class the library raised, in its cls, and the job's stage
    is still "injection rounds"; a round raises one only when the machine failed, so it stops the
    job whatever that class. In this process the library call sets its own stage."""
    pairs_only(template, isolated_home, (105,))

    def run(params, folder):
        error = TaskError("library_failed", "FlareLightCurve.detrend", cls)
        if where == "pool":
            executor.set_stage("injection rounds")
            raise _from_a_pool(error)
        executor.set_stage("FlareLightCurve.detrend")
        raise error from {"MemoryError": MemoryError(), "BadGzipFile": gzip.BadGzipFile("x"),
                          "ValueError": ValueError("/home/someone/private")}[cls]

    monkeypatch.setattr(completeness, "run", run)
    with pytest.raises(TaskError) as caught:
        ranking(isolated_home, ["TIC 105"], sectors=[11])
    assert caught.value.record() == {"code": code, "stage": "FlareLightCurve.detrend", "class": cls}
    assert rank.checkpoint_position(isolated_home, rank.prepare(["TIC 105"], 120, rf.MIN_ED, [11])["params"])[
        "tic_id"] == 105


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
    # The detection itself reads, so the star keeps its flares and days, and the pair names it with
    # the injection test whose table disagrees, without that table's digest.
    row = row_of(result, 102)
    assert row["flares_above"] == rf.counted_flares(102)
    assert row["observing_days"] == pytest.approx(rf.unflagged_cadences(102) * rf.CADENCE / DAY, rel=1e-12)
    old, new = (next(p for p in r["pair_runs"] if p["tic_id"] == 102) for r in (template["result"], result))
    assert new == {**old, "status": rank.MISMATCH, "injections_sha256": None}
    assert (result["pairs"]["measured"], result["pairs"]["cannot"]) == (3, 1)
    assert result["archive_dependent"] and rank.find_run(isolated_home, params["rank_run_id"]) == result
    # While the table is still cut, within the search cache, the ranking stays current: the same
    # request builds nothing and writes nothing.
    files = {path: path.stat().st_mtime_ns for path in isolated_home.rglob("*") if path.is_file()}
    assert rank.run(params, isolated_home.parent / "job") == result
    assert builds(isolated_home) == []
    assert {path: path.stat().st_mtime_ns for path in isolated_home.rglob("*") if path.is_file()} == files


def _rewrite_csv(path, change):
    """Rewrite the table at ``path`` with ``change(rows)`` applied to its rows (the header first)."""
    with open(path, newline="") as handle:
        rows = list(csv.reader(handle))
    change(rows)
    with open(path, "w", newline="") as handle:
        csv.writer(handle).writerows(rows)


def _detection_table(home, tic):
    params = flares.build_params(tic, rf.SECTOR, rf.CADENCE, altaipony.effective_parameters(rf.CADENCE))["params"]
    return store.run_dir(home, params["run_id"]) / "flares.csv"


@pytest.mark.parametrize("table", ["flares.csv", "injections.csv"])
def test_a_table_cut_short_is_a_mismatch_and_not_a_rate_of_zero(template, isolated_home, table):
    """A flare table cut to its header disagrees with the detection's own count, and the star gets
    no counts; an injection table cut short leaves the detection's counts. Either way the ranking
    is looked at again once the search cache expires, though the stars are TIC ids with named
    sectors."""
    pairs_only(template, isolated_home, (101,))
    detection, data, injections = rf.pair_folders(isolated_home, 101)
    path = detection / table if table == "flares.csv" else injections / table
    _rewrite_csv(path, lambda rows: rows.__delitem__(slice(1, None)))
    prepared, result = ranking(isolated_home, ["TIC 101"], sectors=[11])
    row = result["not_comparable"][0]
    counted = rf.counted_flares(101) if table == "injections.csv" else None
    assert (row["reason"], row["flares_above"], result["ranked"]) == (rank.MISMATCH, counted, [])
    assert (result["pair_runs"][0]["detection_run_id"] is None) == (table == "flares.csv")
    assert builds(isolated_home) == [] and result["archive_dependent"]
    far = datetime.now(timezone.utc) + timedelta(days=365)
    assert rank.find_run(isolated_home, prepared["params"]["rank_run_id"], now=far) is None
    # A stored result that says otherwise is refused, also when the pair names its detection.
    assert not rank.valid_result({**result, "archive_dependent": False}, prepared["params"]["rank_run_id"])


def test_a_flare_table_and_a_count_cut_alike_still_disagree_with_the_largest_flares(template, isolated_home):
    """The detection's count is not the only check: its top_flares must agree too. A detection
    whose count was cut with its table is refused by its own check and computed again, so the
    star keeps its flares and does not get a rate of zero."""
    pairs_only(template, isolated_home, (101,))
    detection = rf.pair_folders(isolated_home, 101)[0]
    _rewrite_csv(detection / "flares.csv", lambda rows: rows.__delitem__(slice(1, None)))
    stored = json.loads((detection / "result.json").read_text())
    assert stored["flares_total"] == len(stored["top_flares"]) == 5
    (detection / "result.json").write_text(json.dumps({**stored, "flares_total": 0}))
    assert flares.find_run(isolated_home, stored["provenance"]["run_id"]) is None
    _, result = ranking(isolated_home, ["TIC 101"], sectors=[11])
    assert builds(isolated_home)[0] == "build_detection 101 11"
    assert row_of(result, 101)["flares_above"] == rf.counted_flares(101)


def test_a_detection_that_goes_while_a_mismatch_is_recorded_leaves_the_pair_without_counts(
    isolated_home, monkeypatch
):
    def mismatch(*args):
        raise rank._Mismatch

    def gone(*args):
        raise rank._Changed

    monkeypatch.setattr(rank, "_measure", mismatch)
    monkeypatch.setattr(rank, "_detection", gone)
    _, result = ranking(isolated_home, ["TIC 105"], sectors=[11])
    row = result["not_comparable"][0]
    assert (row["reason"], row["flares_above"], result["pair_runs"][0]["detection_run_id"]) == (
        rank.MISMATCH, None, None)


def test_a_damaged_flare_cell_after_a_detection_is_a_mismatch_each_time(template, isolated_home, monkeypatch):
    """A "cannot" with a detection whose flare table has a damaged cell no longer holds, and the
    pair measured again ends as a mismatch without counts, on the next job too."""
    from flare_mcp import completeness_procedure

    pairs_only(template, isolated_home, (105,))
    shutil.rmtree(rf.pair_folders(isolated_home, 105)[2])  # the injection test only
    monkeypatch.setattr(completeness_procedure, "scatter", lambda flux: 0.0)
    prepared, first = ranking(isolated_home, ["TIC 105"], sectors=[11])
    assert first["not_comparable"][0]["reason"] == rank.NO_SCATTER
    assert checkpoint(isolated_home, prepared)["cannot"][0]["reason"] == rank.NO_SCATTER

    def damage(rows):
        rows[1][rows[0].index("ed_rec")] = "abc"

    _rewrite_csv(_detection_table(isolated_home, 105), damage)
    for _ in range(2):
        shutil.rmtree(store.run_dir(isolated_home, prepared["params"]["rank_run_id"]), ignore_errors=True)
        _, result = ranking(isolated_home, ["TIC 105"], sectors=[11])
        row = result["not_comparable"][0]
        assert (row["reason"], row["flares_above"]) == (rank.MISMATCH, None)
        assert checkpoint(isolated_home, prepared)["cannot"] == []
    assert not any(b.startswith("build_detection") for b in builds(isolated_home))


def test_a_flare_table_cut_inside_its_last_row_is_a_mismatch(template, isolated_home):
    """csv.DictReader gives the missing cells of a row cut short as None, so the table keeps its
    row count and the cut cell reads as a smaller number ("29.0" as "2"): one flare fewer counted."""
    pairs_only(template, isolated_home, (101,))
    detection = rf.pair_folders(isolated_home, 101)[0]
    path = detection / "flares.csv"
    data = path.read_bytes()
    header = data.split(b"\r\n")[0].split(b",")
    body = data.removesuffix(b"\r\n")
    last = body.split(b"\r\n")[-1]
    before = b",".join(last.split(b",")[: header.index(b"ed_rec")]) + b","
    cut = len(body) - len(last) + len(before) + 1  # the first character of the last row's ed_rec
    assert float(last.split(b",")[header.index(b"ed_rec")]) >= 2 * rf.MIN_ED  # counted, and "2" would not be
    path.write_bytes(data[:cut])
    assert flares.find_run(isolated_home, detection.name) is not None  # the detection itself reads
    _, result = ranking(isolated_home, ["TIC 101"], sectors=[11])
    row = result["not_comparable"][0]
    assert (row["reason"], row["flares_above"], result["ranked"]) == (rank.MISMATCH, None, [])


def test_a_table_cut_inside_its_last_cell_does_not_match(isolated_home):
    rid = "0123456789abcdef"
    store.run_dir(isolated_home, rid).mkdir(parents=True)
    path = store.run_dir(isolated_home, rid) / "flares.csv"

    def finder(home, run):
        return {"run": run}

    path.write_bytes(b"tstart,ed_rec\r\n1.0,50.0\r\n")
    assert rank._read_table(isolated_home, finder, rid, "flares.csv", ("ed_rec",))[1] == [
        {"tstart": "1.0", "ed_rec": "50.0"}]
    for cut in (b"tstart,ed_rec\r\n1.0,5", b"tstart,ed_rec\r\n1.0\r\n", b"tstart,ed_rec\r\n1.0,50.0,7\r\n"):
        path.write_bytes(cut)
        with pytest.raises(rank._Mismatch):
            rank._read_table(isolated_home, finder, rid, "flares.csv", ("ed_rec",))


def test_a_table_with_a_blank_line_or_a_cell_over_two_lines_does_not_match(isolated_home):
    """csv.DictReader skips a blank line, and reads a quoted cell over several lines, which no
    writer of these tables produces: the rows of a table must be its lines."""
    rid = "0123456789abcdef"
    store.run_dir(isolated_home, rid).mkdir(parents=True)
    path = store.run_dir(isolated_home, rid) / "flares.csv"

    def finder(home, run):
        return {"run": run}

    for good in (b"tstart,ed_rec\r\n1.0,50.0\r\n2.0,9.0\r\n", b"tstart,ed_rec\n1.0,50.0\n", b"tstart,ed_rec\r\n"):
        path.write_bytes(good)
        rank._read_table(isolated_home, finder, rid, "flares.csv", ("ed_rec",))
    for bad in (
        b"tstart,ed_rec\r\n1.0,50.0\r\n\r\n",
        b"tstart,ed_rec\r\n1.0,50.0\r\n\r\n2.0,9.0\r\n",
        b"tstart,ed_rec\r\n\r\n1.0,50.0\r\n",
        b"\r\ntstart,ed_rec\r\n1.0,50.0\r\n",
        b"tstart,ed_rec\n1.0,50.0\n\n",
        b"tstart,ed_rec\r\n1.0,50.0\r\r\n",
        b'tstart,ed_rec\r\n1.0,"50.0\r\n"\r\n',
    ):
        path.write_bytes(bad)
        with pytest.raises(rank._Mismatch):
            rank._read_table(isolated_home, finder, rid, "flares.csv", ("ed_rec",))


def test_a_held_cannot_is_measured_again_once_its_flare_table_is_repaired(template, isolated_home):
    """A baseline that differs because flares.csv was changed: once the table is put back, the
    "cannot" no longer holds although the detection run and its data file are the same."""
    pairs_only(template, isolated_home, (105,))
    detection, _, injections = rf.pair_folders(isolated_home, 105)
    shutil.rmtree(injections)
    table = detection / "flares.csv"
    good = table.read_bytes()

    def damage(rows):  # the detection without injections no longer gives this tstop
        column = rows[0].index("tstop")
        rows[1][column] = repr(float(rows[1][column]) + 0.01)

    _rewrite_csv(table, damage)
    prepared, first = ranking(isolated_home, ["TIC 105"], sectors=[11])
    assert first["not_comparable"][0]["reason"] == rank.BASELINE
    entry = checkpoint(isolated_home, prepared)["cannot"][0]
    assert entry["flares_sha256"] == hashlib.sha256(table.read_bytes()).hexdigest() != hashlib.sha256(
        good).hexdigest()
    table.write_bytes(good)
    _, again = ranking(isolated_home, ["TIC 105"], sectors=[11])
    row = again["not_comparable"][0]
    assert (row["reason"], again["pairs"]["measured"]) == (procedure.NOT_TESTED, 1)
    assert checkpoint(isolated_home, prepared)["cannot"] == []


def test_a_held_cannot_is_measured_again_once_its_detection_is_made_on_a_new_data_file(
    template, isolated_home, monkeypatch
):
    """The detection run id stays when the data file is re-released and the detection made again;
    the data checksum tells the two apart, also when the flare table has the same bytes."""
    from flare_mcp import completeness_procedure

    pairs_only(template, isolated_home, (105,))
    detection, _, injections = rf.pair_folders(isolated_home, 105)
    shutil.rmtree(injections)
    monkeypatch.setattr(completeness_procedure, "scatter", lambda flux: 0.0)
    prepared, _ = ranking(isolated_home, ["TIC 105"], sectors=[11])
    entry = checkpoint(isolated_home, prepared)["cannot"][0]
    assert entry["reason"] == rank.NO_SCATTER
    table = (detection / "flares.csv").read_bytes()
    # A direct detect_flares request makes the detection again on the new file before the next job.
    rf.same_flares_other_bytes(isolated_home, 105)
    params = flares.build_params(105, rf.SECTOR, rf.CADENCE, altaipony.effective_parameters(rf.CADENCE))["params"]
    flares.run(params, isolated_home.parent / "job")
    (detection / "flares.csv").write_bytes(table)
    new = flares.find_run(isolated_home, entry["detection_run_id"])["provenance"]["data_checksum"]
    assert new != entry["data_checksum"]
    (isolated_home / "rank_calls.txt").unlink()
    ranking(isolated_home, ["TIC 105"], sectors=[11])
    assert builds(isolated_home) == ["build_completeness 105 11"]  # measured again, not held
    # The old table's flare times are not those of the detection on the new file.
    after = checkpoint(isolated_home, prepared)["cannot"]
    assert [(e["reason"], e["data_checksum"]) for e in after] == [(rank.BASELINE, new)]


def test_a_detection_without_cadences_left_is_a_cannot_without_counts(template, isolated_home, monkeypatch):
    pairs_only(template, isolated_home, (105,))
    real = rank._detection
    monkeypatch.setattr(rank, "_detection", lambda *args: {**real(*args), "cadences": 0})
    _, result = ranking(isolated_home, ["TIC 105"], sectors=[11])
    row = result["not_comparable"][0]
    assert (row["reason"], row["flares_above"], row["observing_days"]) == (rank.NO_CADENCES, None, None)
    assert result["pair_runs"][0]["completeness_run_id"] is None and builds(isolated_home) == []


def test_the_observing_time_is_the_cadences_left_after_the_last_cleaning_step(isolated_home, monkeypatch):
    """Ten cadences with a NaN flux are dropped after the file is read: the first and the last
    cleaning step give different counts, and the observing time is the last one's."""
    import numpy as np
    from astropy.io import fits

    real = flares._download

    def download(rows, folder):
        path = real(rows, folder)
        with fits.open(path, mode="update") as hdul:
            hdul[1].data["PDCSAP_FLUX"][100:110] = np.nan
        return path

    monkeypatch.setattr(flares, "_download", download)
    _, result = ranking(isolated_home, ["TIC 105"], sectors=[11])
    detection = flares.find_run(isolated_home, result["pair_runs"][0]["detection_run_id"])
    cleaned = [step["cadences_out"] for step in detection["provenance"]["steps"] if not step["diagnostic"]]
    left = rf.unflagged_cadences(105) - 10
    assert (cleaned[0], cleaned[-1]) == (rf.unflagged_cadences(105), left)
    row = result["not_comparable"][0]
    assert row["observing_days"] == pytest.approx(left * rf.CADENCE / DAY, rel=1e-12)


@pytest.mark.parametrize("held", ["mismatch", "baseline"])
def test_a_job_that_measures_a_pair_does_not_return_the_ranking_that_could_not(
    template, isolated_home, monkeypatch, held
):
    """A stored ranking that holds a pair as a mismatch, or as a "cannot" with a detection, rests
    on the detection alone. Once both runs of the pair are gone, the next job makes the detection
    again byte for byte, which makes that stored ranking current again, and measures the pair: its
    ranking must show the measurement."""
    pairs_only(template, isolated_home, (105,))
    detection, _, injections = rf.pair_folders(isolated_home, 105)
    real_baseline = completeness._check_baseline
    if held == "mismatch":
        table = injections / "injections.csv"
        table.write_text(table.read_text().splitlines()[0] + "\n")
        reason = rank.MISMATCH
    else:
        shutil.rmtree(injections)

        def differs(*args):
            raise TaskError("baseline_differs", "read run")

        monkeypatch.setattr(completeness, "_check_baseline", differs)
        reason = rank.BASELINE
    prepared, first = ranking(isolated_home, ["TIC 105"], sectors=[11])
    assert (first["not_comparable"][0]["reason"], first["pairs"]["measured"]) == (reason, 0)
    monkeypatch.setattr(completeness, "_check_baseline", real_baseline)
    shutil.rmtree(detection)
    shutil.rmtree(injections, ignore_errors=True)
    (isolated_home / "rank_calls.txt").unlink(missing_ok=True)
    _, again = ranking(isolated_home, ["TIC 105"], sectors=[11])
    assert builds(isolated_home) == ["build_detection 105 11", "build_completeness 105 11"]
    old, new = first["pair_runs"][0], again["pair_runs"][0]
    assert (new["detection_run_id"], new["flares_sha256"]) == (old["detection_run_id"], old["flares_sha256"])
    row = again["not_comparable"][0]
    assert (row["reason"], again["pairs"]["measured"], new["status"]) == (procedure.NOT_TESTED, 1, procedure.NOT_TESTED)
    assert rank.find_run(isolated_home, prepared["params"]["rank_run_id"]) == again


def _running_job(home, prepared):
    """The job folder of ``prepared`` as the worker writes it while the job runs (in this process)."""
    job = home / "jobs" / prepared["job_id"]
    job.mkdir(parents=True)
    (job / "params.json").write_text(json.dumps({"task": rank.TASK, "params": prepared["params"],
                                                 "time_limit_s": 3600}))
    me = os.getpid()
    (job / "status.json").write_text(json.dumps({
        "state": "running", "pid": me, "proc_start": executor.process_start(me), "started_at": 1.0,
        "started_mono": time.monotonic(), "time_limit_s": 3600}))


@pytest.mark.parametrize("held", ["mismatch", "baseline"])
def test_a_job_with_work_to_do_never_serves_the_ranking_stored_before_it(
    template, isolated_home, monkeypatch, held
):
    """A stored ranking that holds a pair as a "cannot" with a detection rests on the detection
    alone. Once both runs of the pair are gone it is not current, and it stays out of date: while
    the next job makes the detection again byte for byte, neither find_run nor get_job
    (job_outcome) gives it as final. A pair held as a mismatch names its injection test as well, and
    the one made again agrees with its table, so that pair is no longer current either."""
    pairs_only(template, isolated_home, (105,))
    detection, _, injections = rf.pair_folders(isolated_home, 105)
    real_baseline = completeness._check_baseline
    if held == "mismatch":
        table = injections / "injections.csv"
        table.write_text(table.read_text().splitlines()[0] + "\n")
    else:
        shutil.rmtree(injections)

        def differs(*args):
            raise TaskError("baseline_differs", "read run")

        monkeypatch.setattr(completeness, "_check_baseline", differs)
    prepared, first = ranking(isolated_home, ["TIC 105"], sectors=[11])
    rid = prepared["params"]["rank_run_id"]
    assert first["pair_runs"][0]["status"] == (rank.MISMATCH if held == "mismatch" else rank.BASELINE)
    monkeypatch.setattr(completeness, "_check_baseline", real_baseline)
    shutil.rmtree(detection)
    shutil.rmtree(injections, ignore_errors=True)
    _running_job(isolated_home, prepared)
    seen = []
    real = rank._measure

    def measure(*args):
        outcome = real(*args)  # the detection is made again here, with the same files
        seen.append((rank._pairs_current(isolated_home, first), rank.find_run(isolated_home, rid),
                     rank.job_outcome(isolated_home, prepared["job_id"])[2]))
        return outcome

    monkeypatch.setattr(rank, "_measure", measure)
    _, again = ranking(isolated_home, ["TIC 105"], sectors=[11])
    # For the baseline, every run the old ranking names is as it was read, and still it is not served.
    assert seen == [(held == "baseline", None, None)]
    assert again["pair_runs"][0]["status"] == procedure.NOT_TESTED
    assert rank.find_run(isolated_home, rid) == again


def test_a_mismatch_whose_runs_are_made_again_is_measured_by_the_next_job(template, isolated_home):
    """A stored ranking that holds a pair as a mismatch is current only while that mismatch is
    still there. Both runs of the pair are removed and a detect_flares call makes the detection
    again byte for byte: the ranking is not current (its injection test is gone), and the next
    job measures the pair."""
    pairs_only(template, isolated_home, (105,))
    detection, _, injections = rf.pair_folders(isolated_home, 105)
    table = injections / "injections.csv"
    table.write_text(table.read_text().splitlines()[0] + "\n")
    prepared, first = ranking(isolated_home, ["TIC 105"], sectors=[11])
    rid = prepared["params"]["rank_run_id"]
    assert first["pair_runs"][0]["status"] == rank.MISMATCH
    shutil.rmtree(detection)
    shutil.rmtree(injections)
    assert rank.find_run(isolated_home, rid) is None
    params = flares.build_params(105, rf.SECTOR, rf.CADENCE, altaipony.effective_parameters(rf.CADENCE))["params"]
    flares.run(params, isolated_home.parent / "job")
    assert flares.find_run(isolated_home, params["run_id"])["provenance"]["data_checksum"] == first["pair_runs"][0][
        "data_checksum"]
    assert rank.find_run(isolated_home, rid) is None
    (isolated_home / "rank_calls.txt").unlink(missing_ok=True)
    _, again = ranking(isolated_home, ["TIC 105"], sectors=[11])
    assert builds(isolated_home) == ["build_completeness 105 11"]
    new = again["pair_runs"][0]
    assert (new["status"], again["pairs"]["measured"]) == (procedure.NOT_TESTED, 1)
    assert rank.find_run(isolated_home, rid) == again


@pytest.mark.parametrize("held", ["mismatch", "measured"])
def test_a_reader_never_returns_a_ranking_discarded_while_it_checks_it(template, isolated_home, monkeypatch, held):
    """get_job reads result.json, and then a job finds the ranking out of date, removes that file
    and makes the detection of a pair again, while the reader checks the pairs. The reader does not
    return the old ranking: a mismatch no longer reads as one (its injection test is gone), and in
    any case result.json is no longer the file it read."""
    pairs_only(template, isolated_home, (105,))
    detection, _, injections = rf.pair_folders(isolated_home, 105)
    if held == "mismatch":
        table = injections / "injections.csv"
        table.write_text(table.read_text().splitlines()[0] + "\n")
    prepared, first = ranking(isolated_home, ["TIC 105"], sectors=[11])
    rid = prepared["params"]["rank_run_id"]
    assert (first["pair_runs"][0]["status"] == rank.MISMATCH) == (held == "mismatch")
    assert rank.find_run(isolated_home, rid) == first
    real = rank._pairs_current

    def discarded_meanwhile(home, result):
        store.discard_run(home, rid, rank.FILE_NAMES["result"])
        if held == "mismatch":  # the job made the detection again, not yet the injection test
            shutil.rmtree(detection)
            shutil.rmtree(injections)
            params = flares.build_params(105, rf.SECTOR, rf.CADENCE,
                                         altaipony.effective_parameters(rf.CADENCE))["params"]
            flares.run(params, isolated_home.parent / "job")
            assert real(home, result) is False
        return real(home, result)

    monkeypatch.setattr(rank, "_pairs_current", discarded_meanwhile)
    assert rank.find_run(isolated_home, rid) is None


def test_a_job_whose_targets_resolve_otherwise_builds_its_own_ranking_from_the_same_pairs(
    template, isolated_home, monkeypatch
):
    """A merged name that no longer resolves changes the stars and the warnings, not the pairs: the
    ranking is the job's own, also when the stored one is current again by the time it is written."""
    pairs_only(template, isolated_home, (105,))
    prepared, first = ranking(isolated_home, ["TIC 105", "Star C"], sectors=[11])
    rid = prepared["params"]["rank_run_id"]
    assert [r["tic_id"] for r in first["not_comparable"]] == [105]
    assert any("counted once, under the first target" in w for w in first["warnings"])
    shutil.rmtree(rf.pair_folders(isolated_home, 105)[0])  # made again byte for byte by the next job
    store.rank_checkpoint(isolated_home, rid).unlink()  # so every target is looked up again

    def resolve(name):
        raise rank.observations.NameNotResolved(f"The name {name!r} does not match exactly one star.")

    monkeypatch.setattr(rank.observations, "resolve_tic", resolve)
    _, again = ranking(isolated_home, ["TIC 105", "Star C"], sectors=[11])
    assert again["pair_runs"] == first["pair_runs"]
    assert [(r["target"], r["reason"]) for r in again["not_comparable"]] == [
        ("TIC 105", procedure.NOT_TESTED), ("Star C", procedure.NOT_RESOLVED)]
    assert not any("counted once" in w for w in again["warnings"]) and again["archive_dependent"]
    assert rank.find_run(isolated_home, rid) == again


# ---- what is stored, and when it is out of date ----


def test_a_ranking_that_rests_on_the_archive_goes_out_of_date_with_the_search_cache(template, isolated_home):
    copy_of(template, isolated_home)
    params, rid = template["prepared"]["params"], template["prepared"]["params"]["rank_run_id"]
    old = template["result"]
    searched = datetime.fromisoformat(old["searched_at_oldest"])
    assert rank.find_run(isolated_home, rid) == old
    assert rank.find_run(isolated_home, rid, now=searched + timedelta(days=6.9)) == old
    assert rank.find_run(isolated_home, rid, now=searched - timedelta(seconds=1)) is None  # an answer from the future
    assert rank.find_run(isolated_home, rid, now=searched + timedelta(days=7, seconds=1)) is None
    # Redone past the cache period of the newest search: every star is searched again (the search
    # cache is cleared, as it would have expired too), and no pair is built.
    saved = checkpoint(isolated_home, template["prepared"])
    later = max(datetime.fromisoformat(s["searched_at"]) for s in saved["stars"]) + timedelta(days=7, seconds=1)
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
    # A name that was resolved keeps its TIC id like any other: the ranking stays served.
    prepared, result = ranking(isolated_home, ["Star A"], sectors=[11])
    assert not result["archive_dependent"]
    assert rank.find_run(isolated_home, prepared["params"]["rank_run_id"], now=far) == result
    # A name that was not resolved rests on the archive even with named sectors, and so does a pair
    # that could not be measured before a detection finished (two products listed).
    for targets in (["TIC 101", "Nowhere"], ["TIC 104"]):
        prepared, result = ranking(isolated_home, targets, sectors=[11])
        assert result["archive_dependent"], targets
        assert rank.find_run(isolated_home, prepared["params"]["rank_run_id"], now=far) is None
        assert not rank.valid_result({**result, "archive_dependent": False}, prepared["params"]["rank_run_id"])


def test_the_oldest_archive_answer_decides_when_a_ranking_goes_out_of_date(template, isolated_home, monkeypatch):
    pairs_only(template, isolated_home, (101, 102))
    base = datetime(2026, 12, 1, tzinfo=timezone.utc)
    searched = {"TIC 101": base, "TIC 102": base + timedelta(days=3)}
    real = rank.observations.find_observations

    def find_observations(target):
        found = real(target)
        return {**found, "provenance": {**found["provenance"], "searched_at": searched[target].isoformat()}}

    monkeypatch.setattr(rank.observations, "find_observations", find_observations)
    prepared, result = ranking(isolated_home, ["TIC 101", "TIC 102"], now=base + timedelta(days=4))
    rid = prepared["params"]["rank_run_id"]
    assert result["archive_dependent"] and result["searched_at_oldest"] == base.isoformat()
    assert builds(isolated_home) == []
    assert rank.find_run(isolated_home, rid, now=base + timedelta(days=6)) == result
    # Past the cache period of the older answer and inside that of the newer one: out of date.
    assert rank.find_run(isolated_home, rid, now=base + timedelta(days=8)) is None


def test_a_light_curve_at_the_cadence_that_cannot_be_analyzed_gives_no_star_sector(
    template, isolated_home, monkeypatch
):
    pairs_only(template, isolated_home, (101,))
    product = "hlsp_tess-spoc_tess_phot_0000000000000101-s0012_tess_v1_lc.fits"

    def search(tic):  # a TESS-SPOC light curve at 120 s in sector 12: listed, not analyzable
        return rf.search_mast(tic) + [rf._row(tic, 12, rf.CADENCE, "TESS-SPOC", product)]

    monkeypatch.setattr(rank.observations, "search_mast", search)
    found = rank.observations.find_observations("TIC 101")["observations"]
    assert [(r["sector"], r["cadence_s"], r["analyzable"]) for r in found if r["sector"] == 12] == [(12, 120, False)]
    _, result = ranking(isolated_home, ["TIC 101"])
    assert [(p["tic_id"], p["sector"]) for p in result["pair_runs"]] == [(101, 11)]
    assert not any(c.startswith("product 101 12") for c in rf.calls(isolated_home))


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


def test_flare_rows_changed_with_the_same_count_make_the_ranking_stale(template, isolated_home):
    copy_of(template, isolated_home)
    params = template["prepared"]["params"]

    def change(rows):  # a flare under min_ed measured a little larger: the count above it stays
        column = rows[0].index("ed_rec")
        low = min(rows[1:], key=lambda row: float(row[column]))
        low[column] = repr(float(low[column]) * 1.01)

    _rewrite_csv(_detection_table(isolated_home, 101), change)
    detection = next(p["detection_run_id"] for p in template["result"]["pair_runs"] if p["tic_id"] == 101)
    assert flares.find_run(isolated_home, detection) is not None  # the detection run itself is fine
    assert rank.find_run(isolated_home, params["rank_run_id"]) is None
    result = rank.run(params, isolated_home.parent / "job")
    assert builds(isolated_home) == [] and result["ranked"] == template["result"]["ranked"]
    assert rank.find_run(isolated_home, params["rank_run_id"]) == result


def test_a_pair_whose_runs_change_before_the_ranking_is_written_is_done_again(template, isolated_home, monkeypatch):
    pairs_only(template, isolated_home, (105,))
    real = rank._at
    replaced = []

    def at(home, saved, done, total, tic, sector):
        if total is not None and done == total and tic is None and not replaced:  # every pair done
            replaced.append(rf.same_flares_other_bytes(isolated_home, 105))
        return real(home, saved, done, total, tic, sector)

    monkeypatch.setattr(rank, "_at", at)
    prepared, result = ranking(isolated_home, ["TIC 105"], sectors=[11])
    assert replaced and builds(isolated_home) == ["build_detection 105 11", "build_completeness 105 11"]
    assert rank.find_run(isolated_home, prepared["params"]["rank_run_id"]) == result


def test_runs_that_change_twice_while_read_stop_the_job(template, isolated_home, monkeypatch):
    pairs_only(template, isolated_home, (105,))
    real = rank._measure
    changes = [rank._Changed(), rank._Changed()]

    def measure(*args):
        if changes:
            raise changes.pop()
        return real(*args)

    monkeypatch.setattr(rank, "_measure", measure)
    with pytest.raises(TaskError) as caught:
        ranking(isolated_home, ["TIC 105"], sectors=[11])
    assert (caught.value.code, caught.value.stage) == ("rank_changed", "ranking pairs")
    changes.append(rank._Changed())  # once is done again
    _, result = ranking(isolated_home, ["TIC 105"], sectors=[11])
    assert result["not_comparable"][0]["reason"] == procedure.NOT_TESTED and changes == []


def test_a_run_that_changes_while_it_is_read_is_seen_as_changed(template, isolated_home):
    pairs_only(template, isolated_home, (105,))
    did = rf.pair_folders(isolated_home, 105)[0].name
    checksum = flares.find_run(isolated_home, did)["provenance"]["data_checksum"]
    assert rank._detection(isolated_home, did, checksum)["data_checksum"] == checksum
    # The run found again after its table was read is not the run found before.
    looks = iter([flares.find_run(isolated_home, did), {"another": "run"}])
    with pytest.raises(rank._Changed):
        rank._read_table(isolated_home, lambda home, rid: next(looks), did, "flares.csv", ("ed_rec",))
    # The detection's data file is not the one the injection test was made for.
    with pytest.raises(rank._Changed):
        rank._detection(isolated_home, did, "sha256:" + "0" * 64)


@pytest.mark.parametrize("code", ["run_gone", "data_changed"])
def test_a_detection_that_goes_during_the_injection_test_is_done_once_more(template, isolated_home, monkeypatch,
                                                                            code):
    pairs_only(template, isolated_home, (105,))
    real = completeness.run
    tries = []

    def run(params, folder):
        tries.append(params["completeness_run_id"])
        if len(tries) == 1:
            raise TaskError(code, "read run")
        return real(params, folder)

    monkeypatch.setattr(completeness, "run", run)
    _, result = ranking(isolated_home, ["TIC 105"], sectors=[11])
    assert len(tries) == 2 and result["not_comparable"][0]["reason"] == procedure.NOT_TESTED


def test_a_pair_whose_runs_change_again_after_it_was_done_again_stops_the_job(template, isolated_home, monkeypatch):
    pairs_only(template, isolated_home, (105,))
    monkeypatch.setattr(rank, "_still", lambda home, entry, min_ed: False)  # changed every time it is looked at
    with pytest.raises(TaskError) as caught:
        ranking(isolated_home, ["TIC 105"], sectors=[11])
    assert (caught.value.code, caught.value.stage) == ("rank_changed", "ranking pairs")
    assert not any((isolated_home / "runs").glob("*/ranking.csv"))


def test_a_held_cannot_must_name_the_detection_this_request_gives_the_pair(template, isolated_home):
    pairs_only(template, isolated_home, (101, 105))
    params = rank.prepare(["TIC 105"], rf.CADENCE, rf.MIN_ED, [11])["params"]
    other = next(p for p in template["result"]["pair_runs"] if p["tic_id"] == 101)  # a run that is there
    saved = {
        "rank_run_id": params["rank_run_id"],
        "stars": [{"target": "TIC 105", "tic_id": 105, "status": "pending", "sectors": None, "searched_at": None,
                   "skipped_rows": None}],
        "cannot": [{"tic_id": 105, "sector": 11, "reason": rank.NO_SCATTER,
                    "detection_run_id": other["detection_run_id"], "data_checksum": other["data_checksum"],
                    "flares_sha256": other["flares_sha256"]}],
        "position": {"done": 0, "total": None, "tic_id": None, "sector": None},
    }
    store.write_atomic(store.rank_checkpoint(isolated_home, params["rank_run_id"]), saved)
    assert rank.checkpoint_position(isolated_home, params) == saved["position"]  # a valid checkpoint
    result = rank.run(params, isolated_home.parent / "job")
    row = result["not_comparable"][0]
    assert (row["reason"], row["flares_above"]) == (procedure.NOT_TESTED, rf.counted_flares(105))
    assert builds(isolated_home) == [] and checkpoint(isolated_home, {"params": params})["cannot"] == []


def test_the_job_that_made_a_ranking_delivers_it_whatever_the_age_of_its_archive_answers(
    template, isolated_home, monkeypatch
):
    monkeypatch.setenv("FLARE_MCP_SEARCH_CACHE_DAYS", "0")
    pairs_only(template, isolated_home, (105,))
    prepared, result = ranking(isolated_home, ["TIC 105"])
    rid = prepared["params"]["rank_run_id"]
    assert result["archive_dependent"] and rank.find_run(isolated_home, rid) is None  # stale at once
    assert rank.find_run(isolated_home, rid, check_age=False) == result
    job = isolated_home / "jobs" / prepared["job_id"]
    job.mkdir(parents=True)
    (job / "params.json").write_text(json.dumps({"task": rank.TASK, "params": prepared["params"],
                                                 "time_limit_s": 3600}))
    (job / "status.json").write_text(json.dumps({"state": "done", "finished_at": 1.0}))
    view, params, found = rank.job_outcome(isolated_home, prepared["job_id"])
    assert (view.state, params, found) == ("done", prepared["params"], result)
    # A job that did not finish itself does not deliver a stale ranking.
    (job / "status.json").write_text(json.dumps({"state": "failed", "finished_at": 1.0, "error": {
        "code": "rank_archive", "stage": "search", "class": None}}))
    view, _, found = rank.job_outcome(isolated_home, prepared["job_id"])
    assert (view.state, found) == ("failed", None)


@pytest.mark.parametrize("damage", ["ranking.csv", "empty ranking.csv", "result.json"])
def test_a_missing_table_or_a_broken_result_is_rebuilt_without_building_a_pair(template, isolated_home, damage):
    copy_of(template, isolated_home)
    params = template["prepared"]["params"]
    path = store.run_dir(isolated_home, params["rank_run_id"]) / damage.removeprefix("empty ")
    if damage == "ranking.csv":
        path.unlink()
    elif damage == "empty ranking.csv":
        path.write_bytes(b"")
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


def test_an_archive_answer_whose_rows_are_all_left_out_stops_the_job(isolated_home, monkeypatch):
    monkeypatch.setattr(rank.observations, "search_mast", lambda tic: [{**rf._row(tic, 11, 120), "sector": None}])
    with pytest.raises(TaskError) as caught:
        ranking(isolated_home, ["TIC 101"])
    assert (caught.value.code, caught.value.stage) == ("no_light_curves", "search")
    assert executor.describe(caught.value.record(), None, "e" * 16, rank.TASK).startswith(
        "MAST returned no usable TESS light curves for one of the stars.")


def test_a_name_resolved_before_a_failed_search_is_not_resolved_again(template, isolated_home, monkeypatch):
    pairs_only(template, isolated_home, (101,))
    fails = [True]

    def search(tic):
        if fails and fails.pop():
            raise rank.observations.ArchiveError("The MAST archive search failed (ConnectionError).")
        return rf.search_mast(tic)

    monkeypatch.setattr(rank.observations, "search_mast", search)
    with pytest.raises(TaskError) as caught:
        ranking(isolated_home, ["Star A"], sectors=[11])
    assert caught.value.code == "rank_archive"
    prepared = rank.prepare(["Star A"], 120, rf.MIN_ED, [11])
    star = checkpoint(isolated_home, prepared)["stars"][0]
    assert (star["status"], star["tic_id"]) == ("pending", 101)
    resolved = rank._time(star["searched_at"])
    _, result = ranking(isolated_home, ["Star A"], sectors=[11])
    assert [r["tic_id"] for r in result["ranked"]] == [101]
    assert [c for c in rf.calls(isolated_home) if c.startswith("resolve")] == ["resolve Star A"]
    # Kept no longer than the search cache: then the name is pending with nothing known.
    star.update(status="pending", sectors=None, skipped_rows=None)
    saved = {**checkpoint(isolated_home, prepared), "stars": [star], "cannot": []}
    store.write_atomic(store.rank_checkpoint(isolated_home, prepared["params"]["rank_run_id"]), saved)
    for days, tic in ((6.9, 101), (7.1, None)):
        loaded = rank._load_checkpoint(isolated_home, prepared["params"], resolved + timedelta(days=days), 7)
        assert loaded["stars"][0]["tic_id"] == tic, days


def test_a_name_is_resolved_again_one_search_cache_after_it_was_resolved(template, isolated_home, monkeypatch):
    """A name resolved at T0 whose sector search first succeeds at T0 + 6 d keeps T0, the older of
    its two archive answers: at T0 + 8 d, with a 7-day cache, it is pending again, the resolver is
    asked again, and its ranking (sectors not named) is no longer served."""
    pairs_only(template, isolated_home, (101,))
    now = datetime.now(timezone.utc)
    resolved = now - timedelta(days=6)
    fails = [True]

    def search(tic):
        if fails and fails.pop():
            raise rank.observations.ArchiveError("The MAST archive search failed (ConnectionError).")
        return rf.search_mast(tic)

    monkeypatch.setattr(rank.observations, "search_mast", search)
    with pytest.raises(TaskError):
        ranking(isolated_home, ["Star A"], now=resolved)
    prepared, result = ranking(isolated_home, ["Star A"])  # the search succeeds six days later
    rid = prepared["params"]["rank_run_id"]
    assert checkpoint(isolated_home, prepared)["stars"][0]["searched_at"] == rank._stamp(resolved)
    assert result["searched_at_oldest"] == rank._stamp(resolved) and result["archive_dependent"]
    later = now + timedelta(days=2)
    assert rank.find_run(isolated_home, rid, now=later) is None
    star = rank._load_checkpoint(isolated_home, prepared["params"], later, 7)["stars"][0]
    assert (star["status"], star["tic_id"]) == ("pending", None)
    _, again = ranking(isolated_home, ["Star A"], now=later)
    assert [c for c in rf.calls(isolated_home) if c.startswith("resolve")] == ["resolve Star A"] * 2
    assert [r["tic_id"] for r in again["ranked"]] == [101]


def test_a_new_job_starts_with_nothing_done(template, isolated_home, monkeypatch):
    """The checkpoint holds the position of the request's last job; a new job that has work
    to do resets it before that work, so get_job never shows the earlier job's progress for it."""
    copy_of(template, isolated_home)
    prepared = template["prepared"]
    assert checkpoint(isolated_home, prepared)["position"]["done"] == 4
    shutil.rmtree(store.run_dir(isolated_home, prepared["params"]["rank_run_id"]))  # made again
    seen = []
    real = rank._roster

    def roster(home, params, *args):
        seen.append(rank.checkpoint_position(home, params))
        return real(home, params, *args)

    monkeypatch.setattr(rank, "_roster", roster)
    rank.run(prepared["params"], isolated_home.parent / "job")
    assert seen == [{"done": 0, "total": None, "tic_id": None, "sector": None}]
    assert checkpoint(isolated_home, prepared)["position"] == {"done": 4, "total": 4, "tic_id": None, "sector": None}


def test_a_job_whose_ranking_is_current_returns_it_and_writes_nothing(template, isolated_home):
    """A ranking that is current is returned as it is: no file of the data folder is written again,
    the checkpoint's position included."""
    pairs_only(template, isolated_home)
    prepared, first = ranking(isolated_home, TARGETS)

    def files():
        return {path: (path.stat().st_mtime_ns, path.read_bytes())
                for path in isolated_home.rglob("*") if path.is_file()}

    before = files()
    assert rank.run(prepared["params"], isolated_home.parent / "job") == first
    assert files() == before


def test_a_done_job_whose_ranking_went_stale_is_started_again_by_a_new_call(template, isolated_home, monkeypatch):
    copy_of(template, isolated_home)
    prepared = template["prepared"]
    job = isolated_home / "jobs" / prepared["job_id"]
    job.mkdir(parents=True)
    (job / "params.json").write_text(json.dumps({"task": rank.TASK, "params": prepared["params"],
                                                 "time_limit_s": 3600}))
    (job / "status.json").write_text(json.dumps({"state": "done", "finished_at": 1.0}))
    launched = []

    class Recording(executor.Executor):
        def launch(self, task, folder):
            launched.append(task)

    # While the ranking is current, the done job is the answer.
    assert rank.submit(Recording(), load_config(), prepared).state == "done" and launched == []
    monkeypatch.setenv("FLARE_MCP_SEARCH_CACHE_DAYS", "0")  # its archive answers are out of date now
    assert rank.find_run(isolated_home, prepared["params"]["rank_run_id"]) is None
    assert rank.submit(Recording(), load_config(), prepared).state == "starting" and launched == [rank.TASK]
    view, _, result = rank.job_outcome(isolated_home, prepared["job_id"])
    assert (view.state, result) == ("starting", None)  # not the stale ranking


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


def test_a_ranking_too_large_to_read_back_stops_the_job_and_stores_nothing(template, isolated_home, monkeypatch):
    """At the allowed maxima (1000 stars, 10000 pairs) result.json can pass the size the store reads
    (store.MAX_JSON_BYTES): such a ranking could never be delivered, so the job stops before it is
    stored. Here the limit is lowered while the ranking is built, to the size of its result.json."""
    pairs_only(template, isolated_home, (105,))
    prepared, result = ranking(isolated_home, ["TIC 105"], sectors=[11])
    rid = prepared["params"]["rank_run_id"]
    size = (store.run_dir(isolated_home, rid) / "result.json").stat().st_size
    real = rank._build

    def limited(limit):
        def build(*args):
            usual = store.MAX_JSON_BYTES
            store.MAX_JSON_BYTES = limit
            try:
                return real(*args)
            finally:
                store.MAX_JSON_BYTES = usual

        return build

    for limit in (size, size - 1):
        shutil.rmtree(store.run_dir(isolated_home, rid))
        monkeypatch.setattr(rank, "_build", limited(limit))
        if limit == size:
            assert ranking(isolated_home, ["TIC 105"], sectors=[11])[1] == result
            continue
        with pytest.raises(TaskError) as caught:
            ranking(isolated_home, ["TIC 105"], sectors=[11])
        assert (caught.value.code, caught.value.stage) == ("too_many_pairs", "write run")
        assert not store.run_dir(isolated_home, rid).exists() and rank.find_run(isolated_home, rid) is None
    assert "or than its stored result can hold" in executor.describe(caught.value.record(), None, "e" * 16)
    assert builds(isolated_home) == []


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
        "cannot": [
            {"tic_id": 101, "sector": 12, "reason": rank.SEVERAL, "detection_run_id": None, "data_checksum": None,
             "flares_sha256": None},
            {"tic_id": 103, "sector": 11, "reason": rank.UNREADABLE, "detection_run_id": None, "data_checksum": None,
             "flares_sha256": None},
            {"tic_id": 103, "sector": 12, "reason": rank.NO_SCATTER, "detection_run_id": "0123456789abcdef",
             "data_checksum": "sha256:" + "0" * 64, "flares_sha256": "1" * 64},
        ],
        "position": {"done": 1, "total": 3, "tic_id": 101, "sector": 11},
    }
    store.write_atomic(store.rank_checkpoint(isolated_home, params["rank_run_id"]), saved)
    assert rank.checkpoint_position(isolated_home, params) == saved["position"]
    loaded = rank._load_checkpoint(isolated_home, params, now, 7)
    assert [s["status"] for s in loaded["stars"]] == ["resolved", "pending", "pending"]
    # The "cannot" without a detection of Star B, whose answer is old, goes with it; the one with a
    # detection stays (it holds while its run does).
    assert loaded["stars"][1]["tic_id"] is None and loaded["cannot"] == [saved["cannot"][0], saved["cannot"][2]]
    # Two days earlier, the answer for TIC 101 is from the future and not fresh; Star B's is 6 days old.
    assert [s["status"] for s in rank._load_checkpoint(isolated_home, params, now - timedelta(days=2), 7)[
        "stars"]] == ["pending", "resolved", "pending"]
    for change in (
        lambda c: c.update(rank_run_id="0" * 16),
        lambda c: c["stars"].pop(),
        lambda c: c["stars"][0].update(tic_id=102),  # not the TIC id the target names
        lambda c: c["stars"][0].update(sectors=[12, 11]),
        lambda c: c["stars"][0].update(searched_at="yesterday"),
        lambda c: c["stars"][2].update(searched_at="2026-12-02T12:00:00"),  # no offset
        lambda c: c["cannot"][0].update(reason="made up"),
        lambda c: c["cannot"][0].update(detection_run_id="0123456789abcdef"),  # SEVERAL keeps no detection
        lambda c: c["cannot"][0].update(flares_sha256="1" * 64),  # nor a flare table
        lambda c: c["cannot"][2].pop("flares_sha256"),  # an entry written before the table's digest was kept
        lambda c: c["cannot"][2].update(flares_sha256=None),
        # A name pending with its TIC id must say when it was resolved.
        lambda c: c["stars"][1].update(status="pending", sectors=None, skipped_rows=None, searched_at=None),
        lambda c: c["cannot"].append(dict(c["cannot"][0])),
        lambda c: c["position"].update(done=4),
    ):
        broken = json.loads(json.dumps(saved))
        change(broken)
        store.write_atomic(store.rank_checkpoint(isolated_home, params["rank_run_id"]), broken)
        assert rank.checkpoint_position(isolated_home, params) is None
        fresh = rank._load_checkpoint(isolated_home, params, now, 7)
        assert [s["status"] for s in fresh["stars"]] == ["pending"] * 3 and fresh["cannot"] == []


def test_a_table_that_names_a_column_twice_does_not_match(isolated_home):
    rid = "0123456789abcdef"
    store.run_dir(isolated_home, rid).mkdir(parents=True)
    path = store.run_dir(isolated_home, rid) / "flares.csv"

    def finder(home, run):
        return {"run": run}

    path.write_text("ed_rec,tstart\n5.0,1.0\n")
    assert rank._read_table(isolated_home, finder, rid, "flares.csv", ("ed_rec",))[1] == [
        {"ed_rec": "5.0", "tstart": "1.0"}]
    path.write_text("ed_rec,tstart,ed_rec\n5.0,1.0,50.0\n")  # csv.DictReader would read the last copy
    with pytest.raises(rank._Mismatch):
        rank._read_table(isolated_home, finder, rid, "flares.csv", ("ed_rec",))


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


@pytest.mark.parametrize(("fault", "error"), [
    ("1", {"code": "unexpected", "stage": "injection rounds", "class": "MemoryError"}),
    # A library_failed sent back from a pool process, for a ValueError raised while handling a
    # MemoryError: the machine, not "failed on this light curve".
    ("library", {"code": "unexpected", "stage": "FlareLightCurve.detrend", "class": "ValueError"}),
])
def test_a_fault_in_a_pool_pass_stops_the_job_and_no_ranking_is_stored(isolated_home, monkeypatch, fault, error):
    monkeypatch.setenv("FAKE_WORKER_RANK", "1")
    monkeypatch.setenv("FAKE_WORKER_POOL_FAULT", fault)
    monkeypatch.setenv("FLARE_MCP_WORKER_PROCESSES", "2")
    local = executor.LocalExecutor([sys.executable, FAKE_WORKER, "0"])
    prepared = rank.prepare(["TIC 105"], 120, rf.MIN_ED, [11])
    rank.submit(local, load_config(), prepared)
    view = _wait(isolated_home, prepared["job_id"])
    assert (view.state, view.error) == ("failed", error)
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
        lambda r: r.update(warnings=["x"] * (rank.WARNINGS_MAX + 1)),
        lambda r: r["warnings"].append("café"),
        lambda r: r.update(summary=r["summary"] + "\x01"),
        lambda r: r["provenance"]["steps"][0].update(step="≥ min_ed"),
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
        lambda r: r["ranked"][0].update(rate_high=float("inf")),
        lambda r: r["ranked"][0].update(band_matched=1),
        lambda r: r["ranked"][0].update(band_matched=r["ranked"][0]["band_injected"] + 1),
        lambda r: r["ranked"][0].update(band_injected=9),
        lambda r: r["ranked"][0].update(ed_ratio_median=-1.0),
        lambda r: r["ranked"][0].update(ed_ratio_median=rank.ED_RATIO_MAX * 1.01),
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
        lambda r: r["pair_runs"][0].pop("status"),  # a ranking stored before the status was kept
        lambda r: r["pair_runs"][0].update(status=rank.MISMATCH),  # measured, so its status is a measured one
        lambda r: r["pair_runs"][0].update(status=procedure.UNDER),  # the count of passing pairs disagrees
        lambda r: r["pair_runs"][0].update(status="made up"),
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
    outcomes = [{"record": {"flares_without_ed": 2}, "failed_rounds": 1}] * 3 + [
        {"record": {"flares_without_ed": 0}, "failed_rounds": 0},  # measured, every round finished
        {"record": {"flares_without_ed": 0}, "failed_rounds": None}]  # not measured
    warnings = rank._warnings({"stars": stars}, merged, first, outcomes)
    assert len(warnings) == 5 and all(len(w) <= rank.WARNING_MAX for w in warnings)
    assert warnings[0].startswith("20 names were matched") and warnings[0].endswith("more.")
    assert warnings[1].startswith("19 targets named a star already in the list") and warnings[1].endswith("more.")
    assert warnings[2] == ("6 detected flares in 3 star-sectors have no measured equivalent duration (ed_rec empty "
                           "or not finite) and are not counted.")
    assert warnings[3] == ("The archive answers for 20 stars left out 60 rows whose sector, cadence or year was "
                           "missing or not usable.")
    assert warnings[4] == ("Injection rounds failed in 3 star-sectors; the failed_rounds column of "
                           "ranking_sectors.csv has the counts.")
    # With the plot's warning, six: the most a stored ranking may hold, inside the total bound.
    plot = "These plots could not be drawn, so they are missing from the files: the ranking plot."
    assert len(warnings) + 1 == rank.WARNINGS_MAX
    assert sum(map(len, warnings)) + len(plot) <= rank.WARNINGS_TOTAL_MAX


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


def _ranking_plot_raising(monkeypatch, raised):
    """Make the ranking plot write half a file and raise ``raised``; returns the list of its stems."""
    stems = []

    def broken(stem, **kwargs):
        stems.append(stem)
        stem.with_suffix(".pdf").write_bytes(b"half")  # as if it broke half-way
        raise raised

    monkeypatch.setattr(plots, "ranking", broken)
    return stems


@pytest.mark.parametrize("make", plot_faults.MACHINE)
def test_a_figure_that_stops_on_a_full_disk_or_memory_stops_the_ranking_and_a_second_call_builds_nothing_again(
    isolated_home, monkeypatch, make
):
    real_plot = plots.ranking
    raised = make()
    stems = _ranking_plot_raising(monkeypatch, raised)
    rid = rank.prepare(["TIC 105"], rf.CADENCE, rf.MIN_ED, [11])["params"]["rank_run_id"]
    with pytest.raises(type(raised)) as caught:
        ranking(isolated_home, ["TIC 105"], sectors=[11])  # TIC 105's pair is built here
    assert caught.value is raised
    assert stems and stems[0].parent.name == f".build-{rid}"
    assert not (isolated_home / "runs" / rid).exists()
    assert not (isolated_home / "runs" / f".build-{rid}").exists()  # the half-written figure with it
    assert rank.find_run(isolated_home, rid) is None
    assert builds(isolated_home) == ["build_detection 105 11", "build_completeness 105 11"]
    assert len(rf.pair_folders(isolated_home, 105)) == 3  # the pair's runs and data file are kept

    monkeypatch.setattr(plots, "ranking", real_plot)
    downloads = []
    real_download = flares._download

    def download(rows, folder):
        downloads.append(int(rows[0]["target_name"]))
        return real_download(rows, folder)

    monkeypatch.setattr(flares, "_download", download)
    prepared, result = ranking(isolated_home, ["TIC 105"], sectors=[11])
    assert downloads == []
    assert builds(isolated_home) == ["build_detection 105 11", "build_completeness 105 11"]
    assert [row["tic_id"] for row in result["ranked"] + result["not_comparable"]] == [105]
    assert any(f.endswith(".pdf") for f in result["files"])
    assert rank.find_run(isolated_home, rid) == result


@pytest.mark.parametrize("make", plot_faults.ORDINARY)
def test_a_figure_that_fails_for_another_reason_is_still_a_warning(isolated_home, monkeypatch, make):
    stems = _ranking_plot_raising(monkeypatch, make())
    prepared, result = ranking(isolated_home, ["TIC 105"], sectors=[11])
    rid = prepared["params"]["rank_run_id"]
    assert result["warnings"][-1] == (
        "These plots could not be drawn, so they are missing from the files: the ranking plot.")
    assert not any(f.endswith((".pdf", ".png")) for f in result["files"])
    assert rank.find_run(isolated_home, rid) == result
    assert not (isolated_home / "runs" / rid / f"{stems[0].name}.pdf").exists()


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


def test_the_preview_of_a_long_ranking_fits_in_1000_pixels(tmp_path):
    from matplotlib.image import imread

    stars = [_star(f"TIC {i}", 30.0 - i) for i in range(30)]  # 230 mm tall, 1358 px at 150 dpi
    written = plots.ranking(tmp_path / "r", stars=stars, not_ranked=[], min_ed=8.0, description="a test", preview=True)
    assert written[-1].name == "r_preview.png"
    assert max(imread(written[-1]).shape[:2]) <= 1000


def test_the_floor_is_printed_as_the_number_given(template, isolated_home, monkeypatch):
    """Rounded, 8.000001 would read as 8 while a flare of exactly 8 s is left out."""
    from flare_mcp import server

    seen = _drawn(monkeypatch)
    pairs_only(template, isolated_home, (101,))
    for floor, text in ((8.000001, "8.000001"), (5.0, "5"), (5, "5")):
        _, result = ranking(isolated_home, ["TIC 101"], sectors=[11], min_ed=floor)
        assert f" with min_ed {text} s: " in result["summary"]
        assert seen[-1]["label"].startswith(f"Flares with measured ED >= {text} s per day")
        assert f" s cadence, min_ed {text} s, sectors: " in server._rank_reply(result, None)[1]
    assert builds(isolated_home) == []
    assert [procedure.floor_text(v) for v in (0.001, 1e6, 12.345678901234567, 0.1 + 0.2)] == [
        "0.001", "1000000", "12.345678901234567", "0.30000000000000004"]


def test_the_ranking_id_and_the_job_id_follow_every_input(isolated_home):
    base = rank.prepare(["TIC 5"], 120, 5.0, None)
    for other in (rank.prepare(["TIC 6"], 120, 5.0, None), rank.prepare(["TIC 5"], 20, 5.0, None),
                  rank.prepare(["TIC 5"], 120, 5.5, None), rank.prepare(["TIC 5"], 120, 5.0, [11])):
        assert other["params"]["rank_run_id"] != base["params"]["rank_run_id"]
        assert other["job_id"] != base["job_id"]
    assert rank.prepare(["tic5"], 120, 5, None) == base
    assert base["params"]["rank_run_id"] == provenance.rank_run_id(
        **{k: v for k, v in base["params"].items() if k != "rank_run_id"})
