"""survey_flares on the synthetic stars of the ranking tests (rank_fixtures.py) through the real
lightkurve, AltaiPony and detect_flares task, with only the archive faked (rank_fixtures.install).
The request, the roster and the record of finished work are tested on their own; the surveys run
in this process (survey.run) on copies of detection runs computed once per module."""

import contextlib
import copy
import csv
import dataclasses
import errno
import fcntl
import gzip
import json
import os
import re
import shutil
import socket
import ssl
import threading
from datetime import datetime, timedelta, timezone

import pytest
import requests
from astropy.io import fits

import rank_fixtures as rf
import synthetic
from flare_mcp import executor, provenance, qpp_procedure, store
from flare_mcp import survey_procedure as procedure
from flare_mcp.detectors import afino, altaipony
from flare_mcp.executor import TaskError
from flare_mcp.tasks import flares, observations, qpp, rank, survey
from flare_mcp.validation import InvalidInput

T0 = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
# build_tables' search cache and time for a survey whose archive answers (of T0) are older than the
# cache: its result has the warning of old archive answers.
OLD_ANSWERS = (7, T0 + timedelta(days=30))
STORED = (101, 102, 103, 105)  # the stars whose sector 11 detection the template holds


def _fake_archive(mp, home, user):
    for name in list(os.environ):
        if name.startswith("FLARE_MCP_"):
            mp.delenv(name)
    mp.setenv("FLARE_MCP_HOME", str(home))
    user.mkdir(parents=True, exist_ok=True)
    mp.setenv("HOME", str(user))
    # No search cache of find_observations, so every star search the roster makes reaches the fake
    # archive and is counted; the roster keeps its own answers whatever this setting is.
    mp.setenv("FLARE_MCP_SEARCH_CACHE_DAYS", "0")
    rf.install(mp)
    mp.setattr(flares, "MAX_CLOSEUPS", 0)  # no close-up figures: the detections stay fast


@pytest.fixture(scope="module")
def template(tmp_path_factory):
    """A data folder holding the detect_flares runs of STORED in sector 11 at 120 s, made by
    flares.run itself."""
    base = tmp_path_factory.mktemp("survey")
    home = base / "flare-mcp-home"
    with pytest.MonkeyPatch.context() as mp:
        _fake_archive(mp, home, base / "user")
        mp.setenv("MPLCONFIGDIR", os.environ["MPLCONFIGDIR"])
        (base / "job").mkdir()
        for tic in STORED:
            flares.run(detection_params(tic), base / "job")
    (home / "rank_calls.txt").unlink()
    return home


@pytest.fixture(autouse=True)
def archive(isolated_home, tmp_path, monkeypatch):
    _fake_archive(monkeypatch, isolated_home, tmp_path / "user")
    (tmp_path / "job").mkdir()  # the job folder of the surveys run in this process


def params_of(targets, cadence=120, sectors=None, qpp_flares=0):
    return survey.prepare(targets, cadence, sectors, qpp_flares)["params"]


def archive_calls(home):
    return [c for c in rf.calls(home) if c.startswith(("resolve", "search"))]


def path_of(home, params, name):
    return store.survey_dir(home, params["survey_run_id"]) / survey.RECORD_FILES[name]


def detection_params(tic, sector=rf.SECTOR, cadence=rf.CADENCE):
    return flares.build_params(tic, sector, cadence, altaipony.effective_parameters(cadence))["params"]


def stored(template, home, tics=STORED):
    """Copy the template's detections of ``tics`` (and their data files) into ``home``."""
    home.mkdir(parents=True, exist_ok=True)
    rf.copy_pairs(template, home, tics)


def surveyed(home, targets, sectors=None, now=None):
    """prepare() and run() of a survey at 120 s, as a job in this process would run it."""
    params = params_of(targets, sectors=sectors)
    return params, survey.run(params, home.parent / "job", now)


def builds(home):
    return [c for c in rf.calls(home) if c.startswith("build_")]


def read_csv(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def table(home, params, key):
    return read_csv(store.run_dir(home, params["survey_run_id"]) / survey.FILE_NAMES[key])


def rewrite_csv(path, change):
    """Rewrite the table at ``path`` with ``change(rows)`` applied to its rows (the header first)."""
    with open(path, newline="") as handle:
        rows = list(csv.reader(handle))
    change(rows)
    with open(path, "w", newline="") as handle:
        csv.writer(handle).writerows(rows)


def failing_run(monkeypatch, at, error):
    """flares.run that raises ``error`` on its call number ``at`` (from 1) while ``stop`` holds, and
    the list of the TIC ids it was called for."""
    real = flares.run
    ran, stop = [], [True]

    def run(params, folder):
        ran.append(params["tic_id"])
        if stop[0] and len(ran) == at:
            raise error
        return real(params, folder)

    monkeypatch.setattr(flares, "run", run)
    return ran, stop


def search_clock(monkeypatch, when):
    """find_observations stamps a star search with ``when`` instead of the real clock, so whether a
    survey's archive answers are older than the search cache does not depend on the day the tests
    are run."""

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return when

    monkeypatch.setattr(observations, "datetime", Clock)


# ---- the request ----


def test_prepare_builds_the_params_and_reads_no_archive_and_no_file(isolated_home, monkeypatch):
    prepared = survey.prepare(["Star A", "TIC 102"], 120, None, 0)
    params = prepared["params"]
    assert params == {
        "targets": ["Star A", "TIC 102"],
        "cadence": 120,
        "sectors": None,
        "parameters": altaipony.effective_parameters(120),
        "qpp_flares": 0,
        "seeds": None,
        "procedure": procedure.procedure(),
        "qpp_procedure": survey.qpp_procedure.PROCEDURE,
        "survey_run_id": params["survey_run_id"],
    }
    assert params["survey_run_id"] == provenance.survey_run_id(
        **{key: value for key, value in params.items() if key != "survey_run_id"})
    assert prepared["job_id"] == provenance.job_id(survey.TASK, params)
    assert rf.calls(isolated_home) == [] and not isolated_home.exists()
    # The seeds go into the id only when flares are tested for QPP.
    tested = params_of(["TIC 101"], 20, [11], 2)
    assert tested["seeds"] == 5 and params_of(["TIC 101"], 20, [11, 12])["seeds"] is None
    monkeypatch.setenv("FLARE_MCP_QPP_SEEDS_DEFAULT", "3")
    assert params_of(["TIC 101"], 20, [11], 2)["survey_run_id"] != tested["survey_run_id"]
    assert params_of(["Star A", "TIC 102"])["survey_run_id"] == params["survey_run_id"]
    assert params_of(["TIC 102", "Star A"])["survey_run_id"] != params["survey_run_id"]  # input order counts


def test_qpp_flares_at_120_s_is_refused_with_its_own_reason(isolated_home):
    with pytest.raises(InvalidInput) as caught:
        survey.prepare(["TIC 101"], 120, [11], 1)
    text = str(caught.value)
    assert text == survey.QPP_NEEDS_20S
    assert "shortest period AFINO can resolve is 240 s (twice the cadence)" in text
    assert re.search(r"[0-9a-f]{16}", text) is None  # no run id: there is no run yet
    with pytest.raises(InvalidInput, match="qpp_flares must be between 0 and 5"):
        survey.prepare(["TIC 101"], 20, [11], 6)
    assert params_of(["TIC 101"], 120, [11], 0)["qpp_flares"] == 0
    assert params_of(["TIC 101"], 20, [11], 5)["qpp_flares"] == 5


def test_too_many_pairs_is_refused_by_prepare_when_sectors_are_named(isolated_home, monkeypatch):
    monkeypatch.setenv("FLARE_MCP_MAX_SURVEY_PAIRS", "3")
    with pytest.raises(InvalidInput) as caught:
        survey.prepare(["TIC 101", "TIC 102"], 120, [11, 12], 0)
    assert "are 4 star-sectors" in str(caught.value) and "FLARE_MCP_MAX_SURVEY_PAIRS" in str(caught.value)
    assert params_of(["TIC 101"], 120, [10, 11, 12])["sectors"] == [10, 11, 12]
    assert rf.calls(isolated_home) == []


def test_checked_params_refuses_params_that_were_tampered_with(isolated_home, monkeypatch):
    params = params_of(["Star A", "TIC 102"], 20, [11, 12], 2)
    assert survey.checked_params(copy.deepcopy(params)) == params
    without = params_of(["TIC 101"], 120)
    assert survey.checked_params(copy.deepcopy(without)) == without
    tampered = [
        {**params, "survey_run_id": "0" * 16},
        {**params, "seeds": None},
        {**params, "seeds": 4},
        {**params, "seeds": True},
        {**params, "qpp_flares": 3},
        {**params, "cadence": 120},
        {**params, "sectors": [12, 11]},
        {**params, "targets": ["Star A", "Star A"]},
        {**params, "parameters": altaipony.effective_parameters(20, 4)},
        {**params, "procedure": {**params["procedure"], "revision": 2}},
        {**params, "extra": 1},
        {key: value for key, value in params.items() if key != "seeds"},
        {**without, "seeds": 5},
        {**without, "qpp_flares": 1},
        ["not", "a", "dict"],
    ]
    for index, bad in enumerate(tampered):
        with pytest.raises(TaskError) as caught:
            survey.checked_params(bad)
        assert (caught.value.code, caught.value.stage) == ("params_invalid", "params"), index
    # Checked against the hard ranges, not the configured limits: a job made under higher limits
    # stays readable after they are lowered.
    monkeypatch.setenv("FLARE_MCP_MAX_SURVEY_QPP_FLARES", "20")
    monkeypatch.setenv("FLARE_MCP_MAX_SURVEY_PAIRS", "10000")
    big = params_of([f"TIC {tic}" for tic in range(1, 31)], 20, list(range(1, 101)), 20)  # 3000 star-sectors
    monkeypatch.delenv("FLARE_MCP_MAX_SURVEY_QPP_FLARES")
    monkeypatch.delenv("FLARE_MCP_MAX_SURVEY_PAIRS")
    assert survey.checked_params(copy.deepcopy(big)) == big


# ---- the roster ----


def test_a_name_and_its_tic_id_merge_into_the_first_of_them(isolated_home):
    params = params_of(["Star A", "TIC 101", "Twin A", "TIC 102"])
    record = survey.roster(isolated_home, params, T0)
    assert archive_calls(isolated_home) == ["resolve Star A", "search_mast 101", "resolve Twin A", "search_mast 102"]
    assert sorted(record["stars"]) == ["101", "102"]
    first, unresolved, merged = survey.star_targets(record)
    assert [(tic, entry["target"]) for tic, entry in first.items()] == [(101, "Star A"), (102, "TIC 102")]
    assert unresolved == [] and merged == [("TIC 101", "Star A", 101), ("Twin A", "Star A", 101)]
    assert survey.pairs(params, record) == ([(101, 11), (102, 11)], [])
    assert survey.read_roster(isolated_home, params) == record


def test_an_unresolved_name_and_a_star_with_no_light_curve_listed_are_entries_and_the_roster_finishes(
        isolated_home):
    params = params_of(["Nowhere", "TIC 109", "Star B"])
    record = survey.roster(isolated_home, params, T0)
    assert archive_calls(isolated_home) == ["resolve Nowhere", "search_mast 109", "resolve Star B", "search_mast 103"]
    assert record["targets"][0] == {"target": "Nowhere", "tic_id": None, "status": "not resolved",
                                    "resolved_at": "2026-12-01T12:00:00+00:00"}
    nothing = record["stars"]["109"]
    assert (nothing["status"], nothing["sectors"], nothing["skipped_rows"]) == ("no light curve listed", None, 0)
    assert rank._time(nothing["searched_at"]) is not None
    assert record["stars"]["103"]["status"] == "searched" and record["stars"]["103"]["sectors"] == [11]
    assert survey.pairs(params, record) == ([(103, 11)], [])
    assert survey.star_targets(record)[1] == [record["targets"][0]]
    assert survey.read_roster(isolated_home, params) == record
    assert survey.progress(isolated_home, params) == {"phase": "roster", "done": 3, "total": 3, "tic_id": None,
                                                      "sector": None}


def test_one_named_sector_with_tic_ids_makes_no_star_search(isolated_home):
    params = params_of(["TIC 101", "TIC 110", "Star B"], sectors=[11])
    record = survey.roster(isolated_home, params, T0)
    assert archive_calls(isolated_home) == ["resolve Star B"]  # a name is still resolved
    assert {tic: star["status"] for tic, star in record["stars"].items()} == dict.fromkeys(
        ("101", "110", "103"), "not searched")
    assert all(star["sectors"] == [11] and star["searched_at"] is None for star in record["stars"].values())
    assert survey.pairs(params, record) == ([(101, 11), (103, 11), (110, 11)], [])


def test_two_named_sectors_make_one_search_per_star(isolated_home):
    params = params_of(["TIC 101", "TIC 102", "TIC 108"], sectors=[12, 11])
    record = survey.roster(isolated_home, params, T0)
    assert archive_calls(isolated_home) == ["search_mast 101", "search_mast 102", "search_mast 108"]
    # Only the named sectors are kept, though TIC 108 lists 70; TIC 102 lists sector 12 at 20 s only.
    assert {tic: star["sectors"] for tic, star in record["stars"].items()} == {
        "101": [11], "102": [11], "108": [11, 12]}
    run, without = survey.pairs(params, record)
    assert run == [(101, 11), (102, 11), (108, 11), (108, 12)]
    assert without == [(101, 12), (102, 12)]


def test_a_search_that_fails_at_star_2_of_3_stops_the_roster_and_the_next_call_goes_on_from_there(
        isolated_home, monkeypatch):
    monkeypatch.setenv(rf.SEARCH_FAILS_ONCE, "103")
    params = params_of(["Star A", "Star B", "Star C"])
    with pytest.raises(TaskError) as caught:
        survey.roster(isolated_home, params, T0)
    assert caught.value.record() == {"code": "survey_archive", "stage": "survey roster", "class": "ArchiveError"}
    first = archive_calls(isolated_home)
    assert first == ["resolve Star A", "search_mast 101", "resolve Star B", "search_failed 103"]
    saved = survey.read_roster(isolated_home, params)
    assert [(t["status"], t["tic_id"]) for t in saved["targets"]] == [
        ("resolved", 101), ("resolved", 103), ("pending", None)]
    assert saved["stars"]["103"]["status"] == "pending"
    assert survey.progress(isolated_home, params) == {"phase": "roster", "done": 1, "total": 3, "tic_id": 103,
                                                      "sector": None}
    record = survey.roster(isolated_home, params, T0 + timedelta(hours=1))
    assert archive_calls(isolated_home)[len(first):] == ["search_mast 103", "resolve Star C", "search_mast 105"]
    assert survey.pairs(params, record) == ([(101, 11), (103, 11), (105, 11)], [])


def test_a_name_resolved_before_its_search_failed_keeps_its_tic_id(isolated_home, monkeypatch):
    monkeypatch.setenv(rf.SEARCH_FAILS_ONCE, "101")
    params = params_of(["Star A"])
    with pytest.raises(TaskError):
        survey.roster(isolated_home, params, T0)
    resolved = {"target": "Star A", "tic_id": 101, "status": "resolved", "resolved_at": "2026-12-01T12:00:00+00:00"}
    assert survey.read_roster(isolated_home, params)["targets"] == [resolved]
    record = survey.roster(isolated_home, params, T0 + timedelta(days=3))
    assert record["targets"] == [resolved]  # not asked again, and its time is that of the answer
    assert archive_calls(isolated_home) == ["resolve Star A", "search_failed 101", "search_mast 101"]


def test_an_archive_that_does_not_answer_or_fails_to_resolve_stops_the_roster(isolated_home, monkeypatch):
    released = threading.Event()
    real = survey.load_config
    monkeypatch.setattr(survey, "load_config", lambda: dataclasses.replace(real(), archive_timeout_s=0.2))

    def hangs(name):
        released.wait()
        return 101

    params = params_of(["Star A"])
    monkeypatch.setattr(survey.observations, "resolve_tic", hangs)
    try:
        with pytest.raises(TaskError) as caught:
            survey.roster(isolated_home, params, T0)
        assert caught.value.record() == {"code": "survey_archive", "stage": "survey roster", "class": "TimeoutError"}
        assert survey.read_roster(isolated_home, params) is None  # nothing was learned: nothing saved
    finally:
        released.set()

    def down(name):
        raise survey.observations.ArchiveError("The MAST name resolver could not be reached (ConnectionError).")

    monkeypatch.setattr(survey.observations, "resolve_tic", down)
    with pytest.raises(TaskError) as caught:
        survey.roster(isolated_home, params, T0)
    assert caught.value.record() == {"code": "survey_archive", "stage": "survey roster", "class": "ArchiveError"}


def test_each_answer_of_the_name_resolver_has_the_time_it_came(isolated_home, monkeypatch):
    ticks = iter([T0 + timedelta(minutes=n) for n in range(10)])

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return next(ticks)

    monkeypatch.setattr(survey, "datetime", Clock)
    params = params_of(["Star A", "Nowhere", "Star B"], sectors=[11])  # one named sector: no star search
    record = survey.roster(isolated_home, params)
    assert [t["resolved_at"] for t in record["targets"]] == [
        "2026-12-01T12:00:00+00:00", "2026-12-01T12:01:00+00:00", "2026-12-01T12:02:00+00:00"]
    # A clock passed in (tests) stamps every answer.
    record = survey.roster(isolated_home, params_of(["Star C", "Star A"], sectors=[11]), T0 - timedelta(days=1))
    assert {t["resolved_at"] for t in record["targets"]} == {"2026-11-30T12:00:00+00:00"}


def test_too_many_pairs_stop_the_roster_as_soon_as_the_stars_found_pass_the_limit(isolated_home, monkeypatch):
    monkeypatch.setenv("FLARE_MCP_MAX_SURVEY_PAIRS", "50")
    params = params_of(["TIC 101", "TIC 108", "TIC 102"])
    with pytest.raises(TaskError) as caught:
        survey.roster(isolated_home, params, T0)
    assert (caught.value.code, caught.value.stage) == ("survey_too_many_pairs", "survey roster")
    assert archive_calls(isolated_home) == ["search_mast 101", "search_mast 108"]  # TIC 102 is never searched
    saved = survey.read_roster(isolated_home, params)
    assert len(saved["stars"]["108"]["sectors"]) == 70 and saved["stars"]["102"]["status"] == "pending"
    assert survey.pair_count(params, saved) == 71


def test_the_largest_roster_is_written_and_read_back_under_the_size_limit(isolated_home):
    stamp = "2026-12-01T12:00:00+00:00"
    # 1000 names of 40 characters, all of one star.
    names = [f"S{i:04d}" + "a" * 35 for i in range(1000)]
    params = params_of(names)
    record = survey._new_roster(params)
    for entry in record["targets"]:
        entry.update(tic_id=99999999999, status="resolved", resolved_at=stamp)
    record["stars"] = {"99999999999": {"status": "searched", "sectors": list(range(990, 1000)), "searched_at": stamp,
                                       "skipped_rows": 100000}}
    survey.save_roster(isolated_home, params, record)
    assert path_of(isolated_home, params, "roster").stat().st_size < store.MAX_JSON_BYTES
    assert survey.read_roster(isolated_home, params) == record
    assert len(survey.star_targets(record)[2]) == 999
    # 999 such names and a TIC id of 1000 stars with 10 sectors each: the most star-sectors one survey
    # may run.
    params = params_of(names[:999] + ["TIC 10000000000"])
    record = survey._new_roster(params)
    for i, entry in enumerate(record["targets"][:999]):
        entry.update(tic_id=10**10 + 1 + i, status="resolved", resolved_at=stamp)
    record["stars"] = {str(10**10 + i): {"status": "searched", "sectors": list(range(990, 1000)), "searched_at": stamp,
                                         "skipped_rows": 100000} for i in range(1000)}
    survey.save_roster(isolated_home, params, record)
    size = path_of(isolated_home, params, "roster").stat().st_size
    assert size < store.MAX_JSON_BYTES
    assert survey.read_roster(isolated_home, params) == record
    assert survey.pair_count(params, record) == 10000 == len(survey.pairs(params, record)[0])


def test_a_roster_of_the_wrong_shape_counts_as_absent(isolated_home):
    params = params_of(["Star A", "TIC 102"], sectors=[11, 12])
    record = survey.roster(isolated_home, params, T0)
    path = path_of(isolated_home, params, "roster")

    def damaged(change):
        bad = copy.deepcopy(record)
        change(bad)
        return bad

    variants = [
        damaged(lambda r: r.pop("stars")),
        damaged(lambda r: r.update(survey_run_id="0" * 16)),
        damaged(lambda r: r["targets"].reverse()),
        damaged(lambda r: r["targets"].pop()),
        damaged(lambda r: r["targets"][0].update(status="pending")),  # pending with a TIC id
        damaged(lambda r: r["targets"][1].update(tic_id=103)),  # not the TIC id given
        damaged(lambda r: r["targets"][0].update(resolved_at="yesterday")),
        damaged(lambda r: r["stars"].update({"0102": r["stars"].pop("102")})),
        damaged(lambda r: r["stars"].update({"103": survey._pending_star()})),  # a star no target has
        damaged(lambda r: r["stars"].pop("101")),
        damaged(lambda r: r["stars"]["101"].update(sectors=[12, 11])),
        damaged(lambda r: r["stars"]["101"].update(sectors=[11, 13])),  # a sector not named
        damaged(lambda r: r["stars"]["101"].update(status="not searched")),  # only for one named sector
        damaged(lambda r: r["stars"]["101"].update(skipped_rows=-1)),
        damaged(lambda r: r["stars"]["101"].update(sectors=None, status="no light curve listed", searched_at=None)),
        damaged(lambda r: r["stars"]["101"].update(extra=1)),
    ]
    for index, bad in enumerate(variants):
        store.write_atomic(path, bad)
        assert survey.read_roster(isolated_home, params) is None, index
    path.write_text(json.dumps(record)[:-5])  # cut short
    assert survey.read_roster(isolated_home, params) is None
    # Absent: the roster starts again and asks the archive again.
    store.write_atomic(path, variants[-1])
    before = len(archive_calls(isolated_home))
    again = survey.roster(isolated_home, params, T0)
    assert archive_calls(isolated_home)[before:] == ["resolve Star A", "search_mast 101", "search_mast 102"]
    assert again["targets"] == record["targets"] and set(again["stars"]) == set(record["stars"])


def test_a_position_that_does_not_fit_the_request_shows_no_progress(isolated_home):
    params = params_of(["TIC 101", "TIC 102"], sectors=[11, 12])
    survey.save_position(isolated_home, params, "pairs", 1, 4, 101, 12)
    assert survey.progress(isolated_home, params) == {"phase": "pairs", "done": 1, "total": 4, "tic_id": 101,
                                                      "sector": 12}
    path = path_of(isolated_home, params, "position")
    good = json.loads(path.read_text())
    for index, bad in enumerate([
        {**good, "done": 5},
        {**good, "sector": 13},  # not a named sector
        {**good, "tic_id": None},  # a sector without its star
        {**good, "phase": "ranking"},
        {**good, "phase": "roster"},  # in the roster, total is the number of targets and there is no sector
        {**good, "done": -1},
        {**good, "done": True},
        {**good, "extra": 1},
        {key: value for key, value in good.items() if key != "total"},
        [good],
    ]):
        store.write_atomic(path, bad)
        assert survey.progress(isolated_home, params) is None, index
    path.write_text("{")
    assert survey.progress(isolated_home, params) is None
    with pytest.raises(RuntimeError):
        survey.save_position(isolated_home, params, "roster", 0, 5, None, None)


# ---- rows.jsonl ----


def measured_row(tic=101, sector=11, **changes):
    row = {
        "tic_id": tic, "sector": sector, "status": "measured", "flares": 3, "short_detections": 1, "cadences": 7100,
        "largest_ed_s": 49.0, "largest_amplitude": 0.04, "detection_run_id": "a" * 16,
        "data_checksum": "sha256:" + "b" * 64, "flares_sha256": "c" * 64, "archive": False,
        "made_at": "2026-12-01T12:00:00+00:00", "qpp": [],
    }
    return {**row, **changes}


def qpp_entry(flare, **changes):
    entry = {"flare": flare, "tstart": 1500.1 * flare, "tstop": 1500.1 * flare + 0.01, "ed_rec": 40.0,
             "verdict": survey.qpp_procedure.CANDIDATE, "period_s": 60.0, "period_width_s": 4.0,
             "low_fit_probability": False, "fits_failed": 0, "qpp_run_id": "d" * 16}
    return {**entry, **changes}


def unread_entry(flare, **changes):
    """A flare whose light-curve file could not be read for its QPP test: no test, no QPP run."""
    return qpp_entry(flare, **{"verdict": procedure.QPP_UNREADABLE, "period_s": None, "period_width_s": None,
                               "qpp_run_id": None, **changes})


def qpp_line(flare=1, **changes):
    entry = qpp_entry(flare)
    return {"kind": "qpp", "tic_id": 101, "sector": 11, "data_checksum": "sha256:" + "b" * 64,
            "flares_sha256": "c" * 64, **entry, **changes}


def not_measured(status, tic=101, sector=11, detection=False, **changes):
    row = measured_row(tic, sector, status=status, flares=None, short_detections=None, cadences=None,
                       largest_ed_s=None, largest_amplitude=None, archive=not detection or status == rank.MISMATCH)
    if not detection:
        row.update(detection_run_id=None, data_checksum=None, flares_sha256=None)
    return {**row, **changes}


def test_the_rows_of_the_wrong_shape_count_as_absent(isolated_home):
    params = params_of(["TIC 101", "TIC 102"], 20, [11, 12], 2)
    good = [
        measured_row(qpp=[qpp_entry(1), unread_entry(3)]),
        measured_row(sector=12, flares=0, short_detections=0, largest_ed_s=None, largest_amplitude=None),
        not_measured(procedure.NO_PRODUCT, tic=102),
        not_measured(rank.NO_CADENCES, detection=True, tic=102, sector=12),
    ]
    for row in good:
        survey.append_row(isolated_home, params, row)
    path = path_of(isolated_home, params, "rows")
    bad = [
        measured_row(tic=102, flares=1, short_detections=2),
        measured_row(tic=102, cadences=0),
        measured_row(tic=102, archive=True),
        measured_row(tic=102, sector=13),  # not a named sector
        measured_row(tic=102, largest_ed_s=float("nan")),
        measured_row(tic=102, largest_ed_s=49),  # an int is not what the survey writes
        measured_row(tic=102, flares=0, short_detections=0),  # a largest flare without flares
        measured_row(tic=102, qpp=[qpp_entry(1), qpp_entry(2), qpp_entry(3)]),  # more than qpp_flares
        measured_row(tic=102, qpp=[qpp_entry(1), qpp_entry(1)]),
        measured_row(tic=102, qpp=[qpp_entry(4)]),  # not one of its 3 flares
        measured_row(tic=102, qpp=[qpp_entry(1, verdict="maybe")]),
        measured_row(tic=102, qpp=[unread_entry(1, qpp_run_id="d" * 16)]),  # no QPP run behind it
        measured_row(tic=102, qpp=[unread_entry(1, period_s=60.0)]),
        measured_row(tic=102, qpp=[unread_entry(1, fits_failed=1)]),
        measured_row(tic=102, qpp=[qpp_entry(1, qpp_run_id=None)]),  # a test_qpp verdict has its run
        measured_row(tic=102, data_checksum="b" * 64),
        measured_row(tic=102, status="passes"),
        measured_row(tic=102, made_at="2026-12-01T12:00:00"),  # no offset
        {key: value for key, value in measured_row(tic=102).items() if key != "qpp"},
        not_measured(procedure.NO_PRODUCT, tic=102, detection=True),  # no detection behind this reason
        not_measured(rank.NO_CADENCES, tic=102),  # always with its detection
        not_measured(procedure.NO_PRODUCT, tic=102, archive=False),
        not_measured(procedure.NO_LIGHT_CURVE, tic=102),  # made from the roster, never stored
        not_measured(procedure.NO_PRODUCT, tic=102, flares=0),
        {**qpp_line(), "kind": "row"},
        qpp_line(tic_id=0),
        qpp_line(tstop=1.0),
    ]
    for row in bad:
        with pytest.raises(RuntimeError):
            (survey.append_qpp if "kind" in row else survey.append_row)(isolated_home, params, row)
        store.append_line(path, json.dumps(row))
    store.append_line(path, "not json")
    store.append_line(path, json.dumps([measured_row(tic=102)]))
    rows, tests = survey.read_record(isolated_home, params)
    assert list(rows.values()) == good and tests == {}
    # A survey without QPP tests has no QPP lines.
    without = params_of(["TIC 101", "TIC 102"], 20, [11, 12])
    store.append_line(path_of(isolated_home, without, "rows"), json.dumps(qpp_line()))
    assert survey.read_record(isolated_home, without) == ({}, {})
    with pytest.raises(RuntimeError):
        survey.append_qpp(isolated_home, without, qpp_line())


def test_qpp_lines_a_finished_star_sector_no_longer_uses_are_dropped_and_those_of_an_unfinished_one_kept(
        isolated_home):
    params = params_of(["TIC 101", "TIC 102"], 20, [11], 2)
    stale = qpp_line(1, flares_sha256="e" * 64)  # made for a flare table that changed before the row
    waiting = qpp_line(1, tic_id=102, flares_sha256="e" * 64)  # TIC 102 has no row yet: it may still use it
    for line in (stale, qpp_line(1), waiting):
        survey.append_qpp(isolated_home, params, line)
    survey.append_row(isolated_home, params, measured_row(qpp=[qpp_entry(1)]))
    rows, tests = survey.current_rows(isolated_home, params, [(101, 11), (102, 11)])
    assert list(tests) == [survey.qpp_key(qpp_line(1)), survey.qpp_key(waiting)]
    assert survey.read_record(isolated_home, params) == (rows, tests)  # the file holds no other line
    assert len(store.read_lines(path_of(isolated_home, params, "rows"))) == 3


def test_the_first_line_of_a_pair_wins_and_an_unfinished_last_line_is_left_out(isolated_home):
    params = params_of(["TIC 101", "TIC 102"], 20, [11, 12], 2)
    path = path_of(isolated_home, params, "rows")
    survey.append_qpp(isolated_home, params, qpp_line(1))
    survey.append_qpp(isolated_home, params, qpp_line(1, verdict=survey.qpp_procedure.MARGINAL))  # the same test
    survey.append_qpp(isolated_home, params, qpp_line(1, flares_sha256="e" * 64))  # made for another flare table
    survey.append_row(isolated_home, params, measured_row())
    survey.append_row(isolated_home, params, measured_row(flares=5))
    with open(path, "ab") as handle:  # a job killed in the middle of its write
        handle.write(json.dumps(measured_row(tic=102)).encode()[:40])
    rows, tests = survey.read_record(isolated_home, params)
    assert rows == {(101, 11): measured_row()}
    assert [(line["flares_sha256"][0], line["verdict"]) for line in tests.values()] == [
        ("c", survey.qpp_procedure.CANDIDATE), ("e", survey.qpp_procedure.CANDIDATE)]
    assert survey.qpp_key(qpp_line(1)) in tests
    survey.append_row(isolated_home, params, measured_row(tic=102))  # cuts the unfinished line first
    assert set(survey.read_record(isolated_home, params)[0]) == {(101, 11), (102, 11)}


# ---- the procedure and the fake archive ----


def test_the_largest_flares_are_chosen_by_finite_ed_and_of_equal_ones_the_earlier_row():
    rows = [{"ed_rec": ed} for ed in ("12.0", "nan", "30.5", "", "30.5", "inf", "7")]
    assert procedure.largest(rows, 2) == [3, 5]
    assert procedure.largest(rows, 3) == [3, 5, 1]
    assert procedure.largest(rows, 10) == [3, 5, 1, 7]  # empty and not finite are never chosen
    assert procedure.largest(rows, 0) == [] and procedure.largest([], 5) == []
    with pytest.raises(ValueError):
        procedure.largest([{"ed_rec": "1_0"}], 1)


def test_the_numbers_of_a_star_sector_count_short_detections_and_take_the_largest_finite_values():
    rows = [{"ed_rec": ed, "ampl_rec": amplitude, "derived_n_cadences": n} for ed, amplitude, n in (
        ("12.0", "0.5", "3"), ("nan", "inf", "1"), ("30.5", "", "4"), ("", "0.25", "2"))]
    assert procedure.sector_numbers(rows) == {"flares": 4, "short_detections": 3, "largest_ed_s": 30.5,
                                              "largest_amplitude": 0.5}
    assert procedure.sector_numbers([]) == {"flares": 0, "short_detections": 0, "largest_ed_s": None,
                                            "largest_amplitude": None}
    for damaged in ({"derived_n_cadences": "2.5"}, {"derived_n_cadences": "0"}, {"derived_n_cadences": ""},
                    {"ampl_rec": "1_0"}, {"ed_rec": None}):
        with pytest.raises(ValueError):
            procedure.sector_numbers([{**rows[0], **damaged}])


def test_the_fake_archive_writes_the_cadence_its_product_name_asks_for(isolated_home, tmp_path):
    for cadence in (20, 120):
        name = rf.synthetic.product_name(105, 11, cadence)
        row = {"productFilename": name, "target_name": "105", "sequence_number": 11}
        folder = tmp_path / str(cadence)
        folder.mkdir()
        with fits.open(rf.download([row], folder)) as hdus:
            time = hdus[1].data["TIME"]
        assert (time[1] - time[0]) * 86400 == pytest.approx(cadence)
    assert len(rf.product_search(rf.NO_PRODUCT, 11)) == 0
    assert rf.search_mast(rf.NO_PRODUCT)[0]["sector"] == 11


# ---- the survey ----

NUMBER_COLUMNS = ("flares", "short_detections", "observing_days", "flares_per_day", "largest_ed_s", "largest_amplitude",
                  "qpp_tested", "qpp_candidates")
DETECTION_COLUMNS = ("detection_run_id", "data_checksum", "flares_sha256")


def own_numbers(home, tic):
    """One star-sector's numbers recomputed from its stored detection run: the rows of flares.csv
    and the cadences of its last cleaning step."""
    did = detection_params(tic)["run_id"]
    steps = flares.find_run(home, did)["provenance"]["steps"]
    rows = read_csv(store.run_dir(home, did) / "flares.csv")
    cadences = [step for step in steps if not step["diagnostic"]][-1]["cadences_out"]
    eds = [float(r["ed_rec"]) for r in rows if r["ed_rec"] and float(r["ed_rec"]) not in (float("inf"), float("-inf"))]
    return {"run_id": did, "flares": len(rows), "cadences": cadences, "days": cadences * rf.CADENCE / 86400.0,
            "short": sum(1 for r in rows if int(r["derived_n_cadences"]) <= flares.SHORT_CADENCES),
            "largest_ed": max(eds) if eds else None}


def test_three_stars_get_the_counts_of_their_own_detections(template, isolated_home):
    stored(template, isolated_home, (101, 102, 103))
    params, result = surveyed(isolated_home, ["Star A", "TIC 102", "Star B"], now=T0)
    rid = params["survey_run_id"]
    assert builds(isolated_home) == []  # every detection was stored, and was not made again
    sectors = {int(row["tic_id"]): row for row in table(isolated_home, params, "sectors")}
    stars = table(isolated_home, params, "stars")
    assert [row["target"] for row in stars] == ["Star A", "TIC 102", "Star B"] and sorted(sectors) == [101, 102, 103]
    for tic, star in zip((101, 102, 103), stars):
        own, row = own_numbers(isolated_home, tic), sectors[tic]
        # What detect_flares gives for the same star-sector.
        assert flares.run(detection_params(tic), isolated_home.parent / "job")["flares_total"] == own["flares"]
        assert (row["sector"], row["status"], int(row["flares"]), int(row["short_detections"])) == (
            "11", "measured", own["flares"], own["short"])
        assert float(row["observing_days"]) == pytest.approx(own["days"], rel=1e-12)
        assert float(row["flares_per_day"]) == pytest.approx(own["flares"] / own["days"], rel=1e-12)
        assert float(row["largest_ed_s"]) == own["largest_ed"] and row["detection_run_id"] == own["run_id"]
        assert (row["qpp_tested"], row["qpp_candidates"]) == ("", "")  # no QPP test asked for: not a zero
        assert (star["tic_id"], star["status"], star["sectors_measured"], star["sectors_not_measured"]) == (
            str(tic), "measured", "1", "0")
        assert [star[k] for k in ("flares", "observing_days", "flares_per_day")] == [
            row[k] for k in ("flares", "observing_days", "flares_per_day")]
    assert own_numbers(isolated_home, 101)["cadences"] == rf.unflagged_cadences(101) == 7100
    total = sum(own_numbers(isolated_home, tic)["flares"] for tic in (101, 102, 103))
    short = sum(own_numbers(isolated_home, tic)["short"] for tic in (101, 102, 103))
    assert result["counts"] == {
        "targets": 3, "stars": 3, "merged": 0, "not_resolved": 0, "stars_measured": 3, "star_sectors": 3,
        "measured": 3, "not_measured": 0, "flares": total, "short_detections": short, "qpp_tested": None,
        "qpp_candidates": None}
    first = result["stars"][0]
    assert first == {"target": "Star A", "tic_id": 101, "status": "measured", "sectors_measured": 1,
                     "flares": own_numbers(isolated_home, 101)["flares"],
                     "observing_days": own_numbers(isolated_home, 101)["days"],
                     "flares_per_day": first["flares"] / first["observing_days"], "qpp_candidates": None}
    assert result["summary"] == (
        f"survey_flares on 3 targets (3 stars) at 120 s: 3 star-sectors, 3 measured and 0 not, with {total} flares "
        f"in the measured ones ({short} of 3 cadences or fewer). No QPP test was asked for. Survey id {rid}.")
    assert result["warnings"][0] == (
        "2 names were matched to a TIC id by position only, which for a cluster or a multiple system can be an "
        "arbitrary member (names in the declaration in provenance.json).")
    assert (result["made_at"], result["archive_dependent"], result["qpp_candidates"]) == (
        "2026-12-01T12:00:00+00:00", True, [])
    folder = store.run_dir(isolated_home, rid)
    assert result["files"] == {f"runs/{rid}/{name}": store.sha256_file(folder / name)
                               for name in ("survey.csv", "survey_stars.csv", "provenance.json")}
    assert result["provenance"] == {
        "run_id": rid, "targets": 3, "cadence_s": 120, "sectors": "every sector with a SPOC light curve at the cadence",
        "qpp_flares": 0, "seeds": None, "libraries": provenance.library_versions(),
        "flare_mcp_version": survey.__version__}
    full = json.loads((folder / "provenance.json").read_text())
    assert tuple(full) == survey.PROVENANCE_KEYS
    assert full["targets"] == params["targets"] and full["counts"] == result["counts"]
    assert full["searched_at_oldest"] <= full["searched_at_newest"]
    assert provenance.survey_run_id(
        targets=full["targets"], cadence=full["cadence_s"], sectors=full["sectors"], parameters=full["parameters"],
        qpp_flares=full["qpp_flares"], seeds=full["seeds"], procedure=full["procedure"],
        qpp_procedure=full["qpp_procedure"], libraries=full["libraries"],
        project_version=full["flare_mcp_version"]) == rid
    assert survey.valid_result(result, rid)
    # FLARE_MCP_SEARCH_CACHE_DAYS is 0 here, so a survey that rests on the archive is out of date at once.
    assert survey.find_run(isolated_home, rid) is None
    assert survey.find_run(isolated_home, rid, check_age=False) == result
    assert survey.progress(isolated_home, params) == {"phase": "table", "done": 3, "total": 3, "tic_id": None,
                                                      "sector": None}


def wrong_star_for_105(monkeypatch):
    """The archive serves the light curve of TIC 106 under the product name of TIC 105."""
    real = flares._download

    def download(rows, folder):
        path = real(rows, folder)
        if int(rows[0]["target_name"]) == 105:
            spec = rf.STARS[105]
            path.unlink()
            synthetic.write_spoc_file(path, tic=106, sector=rf.SECTOR, cadence=rf.CADENCE, days=spec["days"],
                                      flares=spec["flares"], quality=rf.QUALITY, noise=spec["noise"])
        return path

    monkeypatch.setattr(flares, "_download", download)


def test_products_that_cannot_be_used_are_rows_and_the_survey_finishes(isolated_home, monkeypatch):
    wrong_star_for_105(monkeypatch)
    params, result = surveyed(isolated_home, ["TIC 104", "TIC 107", "TIC 105", "TIC 110"], sectors=[11])
    statuses = {int(row["tic_id"]): row["status"] for row in table(isolated_home, params, "sectors")}
    assert statuses == {104: rank.SEVERAL, 107: rank.UNREADABLE, 105: rank.WRONG_STAR, 110: procedure.NO_PRODUCT}
    assert builds(isolated_home) == []
    rows = survey.read_record(isolated_home, params)[0]
    assert all(row["archive"] and row["detection_run_id"] is None for row in rows.values())
    assert result["archive_dependent"]  # rows without a detection rest on the archive
    counts = result["counts"]
    assert (counts["measured"], counts["not_measured"], counts["stars_measured"], counts["flares"]) == (0, 4, 0, 0)
    assert [row["status"] for row in result["stars"]] == [rank.SEVERAL, rank.UNREADABLE, rank.WRONG_STAR,
                                                          procedure.NO_PRODUCT]
    assert result["warnings"] == [
        "4 star-sectors could not be measured; the status column of survey.csv gives the reason for each."]


def test_a_mixed_star_counts_only_its_measured_sectors_and_what_is_not_measured_has_empty_cells(
        template, isolated_home):
    stored(template, isolated_home, (102,))
    params, result = surveyed(isolated_home, ["TIC 102", "TIC 110", "Nowhere", "TIC 109"], sectors=[11, 12])
    rows = {(int(row["tic_id"]), int(row["sector"])): row for row in table(isolated_home, params, "sectors")}
    # TIC 110: the star search lists sector 11 at 120 s and the product search finds nothing.
    assert {pair: row["status"] for pair, row in rows.items()} == {
        (102, 11): "measured", (102, 12): procedure.NO_LIGHT_CURVE, (110, 11): procedure.NO_PRODUCT,
        (110, 12): procedure.NO_LIGHT_CURVE}
    for pair, row in rows.items():
        if pair != (102, 11):
            assert all(row[key] == "" for key in NUMBER_COLUMNS + DETECTION_COLUMNS), pair
    stars = {row["target"]: row for row in table(isolated_home, params, "stars")}
    assert list(stars) == ["TIC 102", "TIC 110", "Nowhere", "TIC 109"]
    mixed, measured = stars["TIC 102"], rows[(102, 11)]
    assert (mixed["status"], mixed["sectors_measured"], mixed["sectors_not_measured"]) == ("measured", "1", "1")
    assert [mixed[k] for k in ("flares", "observing_days", "flares_per_day")] == [
        measured[k] for k in ("flares", "observing_days", "flares_per_day")]
    empty = ("flares", "observing_days", "flares_per_day", "qpp_tested", "qpp_candidates")
    for target, status, counted in (("TIC 110", procedure.NO_PRODUCT, ("0", "2")),
                                    ("Nowhere", procedure.NOT_RESOLVED, ("0", "0")),
                                    ("TIC 109", procedure.NOT_LISTED, ("0", "0"))):
        row = stars[target]
        assert row["status"] == status and (row["sectors_measured"], row["sectors_not_measured"]) == counted
        assert all(row[key] == "" for key in empty), target
    assert stars["Nowhere"]["tic_id"] == "" and stars["TIC 102"]["also_given_as"] == ""
    assert [(s["status"], s["flares"]) for s in result["stars"]] == [
        ("measured", int(measured["flares"])), (procedure.NO_PRODUCT, None), (procedure.NOT_RESOLVED, None),
        (procedure.NOT_LISTED, None)]
    assert result["warnings"] == [
        "1 name did not lead to one TIC star and has no star-sector (name not resolved in survey_stars.csv).",
        "The archive listed no light curve at all for 1 star (no light curve listed in survey_stars.csv). An empty "
        "answer can also come from an archive problem; the archive is asked again once the survey is older than "
        "the search cache.",
        "3 star-sectors could not be measured; the status column of survey.csv gives the reason for each.",
    ]


def test_a_job_stopped_by_the_archive_at_one_star_sector_goes_on_and_opens_no_finished_detection_again(
        template, isolated_home, monkeypatch):
    stored(template, isolated_home)
    ran, stop = failing_run(monkeypatch, 3, TaskError("download_failed", "download", "ConnectionError"))
    real_find, found = flares.find_run, []
    monkeypatch.setattr(flares, "find_run", lambda home, rid: found.append(rid) or real_find(home, rid))
    params = params_of(["TIC 101", "TIC 102", "TIC 103", "TIC 105"], sectors=[11])
    with pytest.raises(TaskError) as caught:
        survey.run(params, isolated_home.parent / "job")
    assert caught.value.record() == {"code": "survey_archive", "stage": "download", "class": "ConnectionError"}
    # The star-sector after the failed one was done; the job stopped at the failed one.
    assert list(survey.read_record(isolated_home, params)[0]) == [(101, 11), (102, 11), (105, 11)]
    assert survey.progress(isolated_home, params) == {"phase": "pairs", "done": 3, "total": 4, "tic_id": 103,
                                                      "sector": 11}
    assert store.run_dir(isolated_home, params["survey_run_id"]).exists() is False
    stop[0] = False
    ran.clear()
    found.clear()
    # The next job starts with nothing done: get_job does not show it where the last one stopped.
    real_roster, seen = survey.roster, []
    monkeypatch.setattr(survey, "roster", lambda *args: seen.append(survey.progress(isolated_home, params))
                        or real_roster(*args))
    result = survey.run(params, isolated_home.parent / "job")
    assert seen == [{"phase": "roster", "done": 0, "total": 4, "tic_id": None, "sector": None}]
    assert ran == [103]
    finished = {detection_params(tic)["run_id"] for tic in (101, 102, 105)}
    assert found and not finished & set(found)  # the finished rows' detections were not looked at again
    assert result["counts"]["measured"] == 4 and builds(isolated_home) == []


def failing_for(monkeypatch, tics, error):
    """flares.run that raises ``error`` every time for the TIC ids ``tics``, and the list of the TIC
    ids it was called for."""
    real, ran = flares.run, []

    def run(params, folder):
        ran.append(params["tic_id"])
        if params["tic_id"] in tics:
            raise error
        return real(params, folder)

    monkeypatch.setattr(flares, "run", run)
    return ran


def test_a_star_sector_whose_download_always_fails_does_not_keep_the_others_from_being_done(
        template, isolated_home, monkeypatch):
    stored(template, isolated_home, (105,))
    ran = failing_for(monkeypatch, {103}, TaskError("download_incomplete", "download"))
    params = params_of(["TIC 103", "TIC 105"], sectors=[11])
    for expected in ([103, 105], [103]):  # TIC 105 is done once, then taken from the record
        ran.clear()
        with pytest.raises(TaskError) as caught:
            survey.run(params, isolated_home.parent / "job")
        assert caught.value.record() == {"code": "survey_archive", "stage": "download", "class": None}
        assert ran == expected
        assert list(survey.read_record(isolated_home, params)[0]) == [(105, 11)]  # never a row for TIC 103
        # get_job names the star-sector that failed.
        assert survey.progress(isolated_home, params) == {"phase": "pairs", "done": 1, "total": 2, "tic_id": 103,
                                                          "sector": 11}
    assert not store.run_dir(isolated_home, params["survey_run_id"]).exists()


def test_archive_failures_in_a_row_stop_the_job_at_once_and_a_measured_star_sector_counts_them_anew(
        template, isolated_home, monkeypatch):
    stored(template, isolated_home, (103,))
    ran = failing_for(monkeypatch, {101, 102, 105, 106}, TaskError("search_failed", "search", "ConnectionError"))
    for targets, expected, rows in (([101, 102, 105, 106], [101, 102, 105], []),
                                    ([101, 102, 103, 105, 106], [101, 102, 103, 105, 106], [(103, 11)])):
        ran.clear()
        params = params_of([f"TIC {tic}" for tic in targets], sectors=[11])
        with pytest.raises(TaskError) as caught:
            survey.run(params, isolated_home.parent / "job")
        assert caught.value.record() == {"code": "survey_archive", "stage": "search", "class": "ConnectionError"}
        assert ran == expected and list(survey.read_record(isolated_home, params)[0]) == rows
        # The first star-sector that failed in this job is the one named.
        assert survey.progress(isolated_home, params) == {"phase": "pairs", "done": len(rows), "total": len(targets),
                                                          "tic_id": 101, "sector": 11}


def test_a_star_whose_sectors_all_fail_counts_once_and_the_stars_after_it_are_done(isolated_home, monkeypatch):
    # Every star is listed in sectors 1, 2 and 3 at 120 s.
    monkeypatch.setattr(observations, "search_mast",
                        lambda tic: [rf._row(tic, sector, rf.CADENCE) for sector in (1, 2, 3)])
    ran, stages = [], []

    def run(params, folder):
        ran.append((params["tic_id"], params["sector"]))
        stages.append(executor.current_stage())
        if params["tic_id"] == 101:  # as flares._fetch fails, at its own stage
            executor.set_stage("download")
            raise TaskError("download_failed", "download", "ConnectionError")
        raise TaskError("no_product", "search")  # a row, without a detection

    monkeypatch.setattr(flares, "run", run)
    params = params_of(["TIC 101", "TIC 105", "TIC 106"])
    with pytest.raises(TaskError) as caught:
        survey.run(params, isolated_home.parent / "job")
    assert caught.value.record() == {"code": "survey_archive", "stage": "download", "class": "ConnectionError"}
    # TIC 101 fails at each of its sectors, which counts once; both later stars are done.
    assert ran == [(tic, s) for tic in (101, 105, 106) for s in (1, 2, 3)]
    assert list(survey.read_record(isolated_home, params)[0]) == [(tic, s) for tic in (105, 106) for s in (1, 2, 3)]
    assert survey.progress(isolated_home, params) == {"phase": "pairs", "done": 6, "total": 9, "tic_id": 101,
                                                      "sector": 1}
    # Each star-sector after the failed one starts at the survey's own stage, not the download's.
    assert set(stages) == {"survey pairs"}


def archive_failing(monkeypatch, sectors, fails):
    """The archive lists each star ``tic`` in the sectors ``sectors[tic]`` at 120 s; flares.run fails
    with a download error at the star-sectors ``fails`` and finds no product (a row) at the others.
    Returns the list of the star-sectors it was called for."""
    monkeypatch.setattr(observations, "search_mast", lambda tic: [rf._row(tic, s, rf.CADENCE) for s in sectors[tic]])
    ran = []

    def run(params, folder):
        pair = (params["tic_id"], params["sector"])
        ran.append(pair)
        if pair in fails:
            raise TaskError("download_failed", "download", "ConnectionError")
        raise TaskError("no_product", "search")

    monkeypatch.setattr(flares, "run", run)
    return ran


def test_a_star_sector_that_always_fails_does_not_keep_the_stars_other_sectors_from_being_done(
        isolated_home, monkeypatch):
    ran = archive_failing(monkeypatch, {101: (11, 12), 105: (11,)}, {(101, 11)})
    params = params_of(["TIC 101", "TIC 105"])
    with pytest.raises(TaskError) as caught:
        survey.run(params, isolated_home.parent / "job")
    assert caught.value.record() == {"code": "survey_archive", "stage": "download", "class": "ConnectionError"}
    # One job is enough for sector 12 of TIC 101 and for TIC 105.
    assert ran == [(101, 11), (101, 12), (105, 11)]
    assert list(survey.read_record(isolated_home, params)[0]) == [(101, 12), (105, 11)]
    assert survey.progress(isolated_home, params) == {"phase": "pairs", "done": 2, "total": 3, "tic_id": 101,
                                                      "sector": 11}


@pytest.mark.parametrize("failing", [1, 2])
def test_three_stars_in_a_row_that_each_fail_a_star_sector_stop_the_job_whatever_else_they_finish(
        isolated_home, monkeypatch, failing):
    tics = (101, 102, 103, 105)
    ran = archive_failing(monkeypatch, {tic: (1, 2) for tic in tics}, {(tic, failing) for tic in tics[:3]})
    params = params_of([f"TIC {tic}" for tic in tics])
    with pytest.raises(TaskError) as caught:
        survey.run(params, isolated_home.parent / "job")
    assert caught.value.record()["code"] == "survey_archive"
    # A sector finished before or after the failed one does not clear the count, and the third star's
    # first failed sector stops the job at once: TIC 105 is not tried.
    expected = [(tic, s) for tic in tics[:3] for s in (1, 2)]
    assert ran == (expected if failing == 2 else expected[:-1])
    assert survey.progress(isolated_home, params)["tic_id"] == 101
    assert survey.progress(isolated_home, params)["sector"] == failing


def test_a_star_measured_in_full_clears_the_count_and_a_star_with_nothing_to_try_does_not(
        isolated_home, monkeypatch):
    tics = (101, 102, 103, 105, 106)
    # TIC 101 fails, 102 is done in full, 103 and 105 fail: two in a row, so TIC 106 is done too.
    fails = {(101, 1), (103, 1), (105, 1)}
    ran = archive_failing(monkeypatch, {tic: (1, 2) for tic in tics}, fails)
    params = params_of([f"TIC {tic}" for tic in tics])
    with pytest.raises(TaskError):
        survey.run(params, isolated_home.parent / "job")
    assert ran == [(tic, s) for tic in tics for s in (1, 2)]
    assert sorted(survey.read_record(isolated_home, params)[0]) == sorted(
        (tic, s) for tic in tics for s in (1, 2) if (tic, s) not in fails)
    # The next job, with the rows of TIC 106 gone: TIC 102 has all its rows, so nothing is tried there
    # and the count goes on over 101, 103 and 105. The job stops before TIC 106.
    ran.clear()
    rows_path = path_of(isolated_home, params, "rows")
    store.replace_lines(rows_path, [line for line in store.read_lines(rows_path) if json.loads(line)["tic_id"] != 106])
    with pytest.raises(TaskError):
        survey.run(params, isolated_home.parent / "job")
    assert ran == [(101, 1), (103, 1), (105, 1)]


def _caused_by(exc, cause):
    exc.__cause__ = cause
    return exc


@pytest.mark.parametrize(("cause", "stops", "cls"), [
    (ssl.SSLSyscallError(errno.EIO, "EOF occurred in violation of protocol"), "survey_archive", "SSLSyscallError"),
    (socket.gaierror(errno.EIO, "name lookup"), "survey_archive", "gaierror"),
    (_caused_by(ssl.SSLError(errno.EIO, "x"), MemoryError()), "unexpected", "MemoryError"),
    (_caused_by(requests.ConnectionError("reset"), MemoryError()), "unexpected", "MemoryError"),
    (ConnectionResetError(errno.ECONNRESET, "reset"), "survey_archive", "ConnectionResetError"),
    (TimeoutError("timed out"), "survey_archive", "TimeoutError"),
    (requests.ConnectionError("reset"), "survey_archive", "ConnectionError"),
], ids=["SSL EIO", "gaierror EIO", "SSL from MemoryError", "requests from MemoryError", "reset", "timeout",
        "requests"])
def test_an_archive_error_stops_the_job_as_the_machine_only_by_the_exception_that_is_the_machine(
        isolated_home, monkeypatch, cause, stops, cls):
    def fails(params, folder):  # as flares._fetch wraps whatever the download raised
        raise TaskError("download_failed", "download", type(cause).__name__) from cause

    monkeypatch.setattr(flares, "run", fails)
    params = params_of(["TIC 105"], sectors=[11])
    with pytest.raises(TaskError) as caught:
        survey.run(params, isolated_home.parent / "job")
    assert caught.value.record() == {"code": stops, "stage": "download", "class": cls}


@pytest.mark.parametrize(("cause", "stops"), [
    (OSError(errno.ENOSPC, "No space left on device"), "data_folder"), (MemoryError(), "unexpected"),
    (ConnectionError("reset"), "survey_archive")])
def test_a_download_that_failed_because_of_the_machine_stops_the_job_as_the_machine(
        isolated_home, monkeypatch, cause, stops):
    def fails(params, folder):  # as flares._fetch wraps whatever the download raised
        raise TaskError("download_failed", "download", type(cause).__name__) from cause

    monkeypatch.setattr(flares, "run", fails)
    params = params_of(["TIC 105"], sectors=[11])
    with pytest.raises(TaskError) as caught:
        survey.run(params, isolated_home.parent / "job")
    assert caught.value.record() == {"code": stops, "stage": "download", "class": type(cause).__name__}
    assert survey.read_record(isolated_home, params) == ({}, {})


def test_a_name_lookup_that_failed_because_of_the_machine_stops_the_roster_as_the_machine(isolated_home, monkeypatch):
    def fails(name):  # as observations.resolve_tic wraps an OSError
        raise observations.ArchiveError("The MAST name resolver could not be reached (OSError).") from OSError(
            errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(survey.observations, "resolve_tic", fails)
    with pytest.raises(TaskError) as caught:
        survey.roster(isolated_home, params_of(["Star A"]), T0)
    assert caught.value.record() == {"code": "data_folder", "stage": "survey roster", "class": "OSError"}


def test_a_torn_last_line_makes_that_star_sector_run_again_and_loses_no_other_row(template, isolated_home, monkeypatch):
    stored(template, isolated_home, (101, 102, 103))
    ran, stop = failing_run(monkeypatch, 3, TaskError("search_failed", "search", "ConnectionError"))
    params = params_of(["TIC 101", "TIC 102", "TIC 103"], sectors=[11])
    with pytest.raises(TaskError):
        survey.run(params, isolated_home.parent / "job")
    path = path_of(isolated_home, params, "rows")
    before = survey.read_record(isolated_home, params)[0]
    path.write_bytes(path.read_bytes()[:-20])  # the job was killed while it wrote its second row
    assert list(survey.read_record(isolated_home, params)[0]) == [(101, 11)]
    stop[0] = False
    ran.clear()
    result = survey.run(params, isolated_home.parent / "job")
    assert ran == [102, 103]
    rows = survey.read_record(isolated_home, params)[0]
    assert list(rows) == [(101, 11), (102, 11), (103, 11)] and rows[(101, 11)] == before[(101, 11)]
    assert {k: v for k, v in rows[(102, 11)].items() if k != "made_at"} == {
        k: v for k, v in before[(102, 11)].items() if k != "made_at"}
    assert len(store.read_lines(path)) == 3 and result["counts"]["measured"] == 3


def test_a_stored_detection_needs_no_disk_walk_and_a_full_disk_stops_the_job(template, isolated_home, monkeypatch):
    stored(template, isolated_home, (101,))
    real, walks = store.check_disk, []
    monkeypatch.setattr(store, "check_disk", lambda home, gb: walks.append(home) or real(home, gb))
    surveyed(isolated_home, ["TIC 101"], sectors=[11])
    assert walks == []
    monkeypatch.setattr(store, "disk_use_bytes", lambda home: 10**15)
    params = params_of(["TIC 101", "TIC 105"], sectors=[11])
    with pytest.raises(TaskError) as caught:
        survey.run(params, isolated_home.parent / "job")
    assert (caught.value.code, caught.value.stage) == ("disk_full", "survey pairs")
    assert walks == [isolated_home]  # only for TIC 105, whose detection is not stored
    assert list(survey.read_record(isolated_home, params)[0]) == [(101, 11)] and builds(isolated_home) == []
    assert survey.progress(isolated_home, params)["tic_id"] == 105


def test_an_unfinished_survey_keeps_its_archive_answers_whatever_the_search_cache(
        template, isolated_home, monkeypatch):
    stored(template, isolated_home, (101, 103))
    ran, stop = failing_run(monkeypatch, 2, TaskError("download_failed", "download", "ConnectionError"))
    params = params_of(["Star A", "Star B"])
    with pytest.raises(TaskError):
        survey.run(params, isolated_home.parent / "job", T0)
    asked = archive_calls(isolated_home)
    assert asked == ["resolve Star A", "search_mast 101", "resolve Star B", "search_mast 103"]
    stop[0] = False
    later = T0 + timedelta(days=30)  # and FLARE_MCP_SEARCH_CACHE_DAYS is 0
    result = survey.run(params, isolated_home.parent / "job", later)
    assert archive_calls(isolated_home) == asked and result["counts"]["measured"] == 2
    assert not any("search cache" in warning for warning in result["warnings"])  # no cache, no warning


@pytest.mark.parametrize("days", [30, 6])
def test_a_survey_whose_oldest_archive_search_is_older_than_the_search_cache_says_so_in_a_warning(
        template, isolated_home, monkeypatch, days):
    """Its archive answers are kept while it is unfinished, so the result says how old they are
    when that is older than the search cache; a survey finished within the cache says nothing."""
    monkeypatch.setenv("FLARE_MCP_SEARCH_CACHE_DAYS", "7")
    stored(template, isolated_home, (101, 103))
    ran, stop = failing_run(monkeypatch, 2, TaskError("download_failed", "download", "ConnectionError"))
    params = params_of(["Star A", "Star B"])
    with pytest.raises(TaskError):
        survey.run(params, isolated_home.parent / "job", T0)
    asked = archive_calls(isolated_home)
    # find_observations stamps a star search with the real clock: the job goes on that long after it.
    stars = survey.read_roster(isolated_home, params)["stars"].values()
    searched = min(rank._time(star["searched_at"]) for star in stars)
    stop[0] = False
    result = survey.run(params, isolated_home.parent / "job", searched + timedelta(days=days))
    assert archive_calls(isolated_home) == asked and result["counts"]["measured"] == 2
    assert survey.valid_result(result, params["survey_run_id"])
    old = (f"The oldest archive search this survey rests on is from "
           f"{searched.astimezone(timezone.utc).date().isoformat()}, which is older than the search cache. Calling "
           "survey_flares again once the tables are older than the search cache asks the archive again.")
    assert (old in result["warnings"]) is (days == 30)
    assert not any("oldest archive search" in warning for warning in result["warnings"] if warning != old)


@pytest.mark.parametrize("stopped", ["nothing", "the roster", "the rows", "the discard"])
def test_a_finished_survey_older_than_the_search_cache_is_made_again_with_new_searches_and_no_new_detection(
        template, isolated_home, monkeypatch, stopped):
    """Also when a job stopped after the given step of the reset: the next job does it again or goes
    on from it."""
    monkeypatch.setenv("FLARE_MCP_SEARCH_CACHE_DAYS", "7")
    stored(template, isolated_home, (101,))
    search_clock(monkeypatch, T0)
    params, first = surveyed(isolated_home, ["Star A", "TIC 110"], now=T0)
    rid = params["survey_run_id"]
    old_rows = survey.read_record(isolated_home, params)[0]
    assert [old_rows[p]["status"] for p in sorted(old_rows)] == ["measured", procedure.NO_PRODUCT]
    asked = rf.calls(isolated_home)
    # Within the search cache it is returned, and nothing is asked again.
    within = T0 + timedelta(days=6)
    assert survey.find_run(isolated_home, rid, within) == first
    assert survey.run(params, isolated_home.parent / "job", within) == first and rf.calls(isolated_home) == asked
    after = T0 + timedelta(days=8)
    assert survey.find_run(isolated_home, rid, after) is None
    steps = {"nothing": [], "the roster": [survey.reset_roster], "the rows": [survey.reset_roster, survey.reset_rows],
             "the discard": [survey.reset]}[stopped]
    for step in steps:
        step(isolated_home, params)
    # Eight days on, the searches find_observations keeps are old too.
    shutil.rmtree(isolated_home / "mast" / "searches")
    search_clock(monkeypatch, after)
    second = survey.run(params, isolated_home.parent / "job", after)
    new = rf.calls(isolated_home)[len(asked):]
    # The resolved name keeps its TIC id; both stars are searched again, and the row that rested on
    # the archive alone (no product found) is asked again. The measured row is kept.
    assert new == ["search_mast 101", "search_mast 110", "product 110 11"]
    rows = survey.read_record(isolated_home, params)[0]
    assert rows[(101, 11)] == old_rows[(101, 11)]
    assert rows[(110, 11)]["made_at"] == "2026-12-09T12:00:00+00:00"
    assert second["made_at"] == "2026-12-09T12:00:00+00:00"
    assert {k: v for k, v in second.items() if k not in ("made_at", "files")} == {
        k: v for k, v in first.items() if k not in ("made_at", "files")}
    assert survey.find_run(isolated_home, rid, after) == second


def test_a_finished_survey_whose_result_was_removed_is_built_again_while_young_and_reset_when_too_old(
        template, isolated_home, monkeypatch):
    monkeypatch.setenv("FLARE_MCP_SEARCH_CACHE_DAYS", "7")
    stored(template, isolated_home, (101,))
    params, first = surveyed(isolated_home, ["Star A", "TIC 110"], now=T0)
    result_file = store.run_dir(isolated_home, params["survey_run_id"]) / "result.json"
    asked = rf.calls(isolated_home)
    # Removed while younger than the search cache: built again from the record, with its own made_at.
    result_file.unlink()
    assert survey.run(params, isolated_home.parent / "job", T0 + timedelta(days=6)) == first
    assert rf.calls(isolated_home) == asked
    # A built.json of the wrong shape counts as absent: the record is taken as unfinished.
    for wrong in ({"made_at": "2026-12-01T12:00:00", "archive_dependent": True},  # no offset
                  {"made_at": "2026-12-01T12:00:00+00:00", "archive_dependent": True, "changed": False}):  # a key more
        result_file.unlink()
        store.write_atomic(path_of(isolated_home, params, "built"), wrong)
        assert survey.run(params, isolated_home.parent / "job", T0 + timedelta(days=6))["made_at"] == (
            "2026-12-07T12:00:00+00:00")
        assert rf.calls(isolated_home) == asked
    # Removed once older than the search cache: the record is reset and its archive answers asked again.
    result_file.unlink()
    shutil.rmtree(isolated_home / "mast" / "searches")
    search_clock(monkeypatch, T0 + timedelta(days=14))
    later = survey.run(params, isolated_home.parent / "job", T0 + timedelta(days=14))
    assert rf.calls(isolated_home)[len(asked):] == ["search_mast 101", "search_mast 110", "product 110 11"]
    assert later["made_at"] == "2026-12-15T12:00:00+00:00"
    assert survey.read_built(isolated_home, params) == {"made_at": later["made_at"], "archive_dependent": True}


@pytest.mark.parametrize("step", ["reset_roster", "reset_rows"])
def test_a_reset_that_fails_at_one_of_its_first_steps_is_done_again_by_the_next_job(
        template, isolated_home, monkeypatch, step):
    monkeypatch.setenv("FLARE_MCP_SEARCH_CACHE_DAYS", "7")
    stored(template, isolated_home, (101,))
    params, first = surveyed(isolated_home, ["Star A", "TIC 110"], now=T0)
    (store.run_dir(isolated_home, params["survey_run_id"]) / "result.json").unlink()
    asked = rf.calls(isolated_home)
    real, failed = getattr(survey, step), []

    def failing(home, params_):  # with reset_rows, after the roster was reset
        if not failed:
            failed.append(True)
            raise OSError(errno.ENOSPC, "No space left on device")
        real(home, params_)

    monkeypatch.setattr(survey, step, failing)
    later = T0 + timedelta(days=14)  # the tables built from the record are too old by now
    search_clock(monkeypatch, later)
    with pytest.raises(OSError):
        survey.run(params, isolated_home.parent / "job", later)
    shutil.rmtree(isolated_home / "mast" / "searches")
    result = survey.run(params, isolated_home.parent / "job", later)
    # The reset is done again: both stars are searched again and the archive-only row is asked again.
    assert rf.calls(isolated_home)[len(asked):] == ["search_mast 101", "search_mast 110", "product 110 11"]
    assert result["made_at"] == "2026-12-15T12:00:00+00:00"


def test_a_row_made_again_while_young_keeps_the_made_at_of_the_tables_so_they_go_out_of_date_on_time(
        template, isolated_home, monkeypatch):
    """Built on day 0; result.json and one row deleted on day 6: the job makes the row again and
    the tables keep day 0, so on day 8 the survey is out of date and the next call resets it."""
    monkeypatch.setenv("FLARE_MCP_SEARCH_CACHE_DAYS", "7")
    stored(template, isolated_home, (101,))
    params, first = surveyed(isolated_home, ["Star A", "TIC 110"], now=T0)
    rid = params["survey_run_id"]
    rows_path = path_of(isolated_home, params, "rows")
    store.replace_lines(rows_path, [line for line in store.read_lines(rows_path) if json.loads(line)["tic_id"] != 110])
    (store.run_dir(isolated_home, rid) / "result.json").unlink()
    asked = rf.calls(isolated_home)
    again = survey.run(params, isolated_home.parent / "job", T0 + timedelta(days=6))
    assert rf.calls(isolated_home)[len(asked):] == ["product 110 11"]
    # The row made again is of day 6, its table of day 0.
    assert survey.read_record(isolated_home, params)[0][(110, 11)]["made_at"] == "2026-12-07T12:00:00+00:00"
    assert again["made_at"] == first["made_at"]
    assert survey.read_built(isolated_home, params) == {"made_at": first["made_at"], "archive_dependent": True}
    # Day 8: out of date, and the next call resets the record and asks the archive again.
    day_8 = T0 + timedelta(days=8)
    assert survey.find_run(isolated_home, rid, day_8) is None
    shutil.rmtree(isolated_home / "mast" / "searches")
    asked = rf.calls(isolated_home)
    later = survey.run(params, isolated_home.parent / "job", day_8)
    assert rf.calls(isolated_home)[len(asked):] == ["search_mast 101", "search_mast 110", "product 110 11"]
    assert later["made_at"] == "2026-12-09T12:00:00+00:00"


def test_tables_built_again_keep_the_made_at_of_archive_dependent_tables_before_them(
        template, isolated_home, monkeypatch):
    monkeypatch.setenv("FLARE_MCP_SEARCH_CACHE_DAYS", "7")
    stored(template, isolated_home, (101,))
    later = T0 + timedelta(days=1)
    # The tables before rested on no archive answer, these do: no older time to keep, so they are
    # of now, and still current when the tables before would be out of date.
    params, first = surveyed(isolated_home, ["Star A", "TIC 110"], now=T0)
    rid = params["survey_run_id"]
    (store.run_dir(isolated_home, rid) / "result.json").unlink()
    store.write_atomic(path_of(isolated_home, params, "built"),
                       {"made_at": first["made_at"], "archive_dependent": False})
    again = survey.run(params, isolated_home.parent / "job", later)
    assert again["made_at"] == "2026-12-02T12:00:00+00:00" and again["archive_dependent"]
    assert survey.find_run(isolated_home, rid, T0 + timedelta(days=7)) == again
    # A roster with a star to search again (a reset that stopped before it removed built.json) and no
    # row to make: the tables keep the made_at of those before them.
    params, two = surveyed(isolated_home, ["TIC 101"], sectors=[11, 12], now=T0)
    survey.reset_roster(isolated_home, params)
    (store.run_dir(isolated_home, params["survey_run_id"]) / "result.json").unlink()
    again = survey.run(params, isolated_home.parent / "job", later)
    assert again["made_at"] == two["made_at"] and again["counts"] == two["counts"]
    # Built again with nothing added to the record: the same made_at again.
    (store.run_dir(isolated_home, params["survey_run_id"]) / "result.json").unlink()
    assert survey.run(params, isolated_home.parent / "job", T0 + timedelta(days=2)) == again


def fail_once(monkeypatch, owner, name):
    """``owner.name`` that raises OSError on its first call, after the real call."""
    real, failed = getattr(owner, name), []

    def once(*args):
        out = real(*args)
        if not failed:
            failed.append(True)
            raise OSError(errno.ENOSPC, "No space left on device")
        return out

    monkeypatch.setattr(owner, name, once)


@pytest.mark.parametrize("changed", ["a row", "the roster"])
def test_tables_keep_their_made_at_when_an_earlier_job_changed_the_record_and_stopped_before_its_tables(
        template, isolated_home, monkeypatch, changed):
    monkeypatch.setenv("FLARE_MCP_SEARCH_CACHE_DAYS", "7")
    stored(template, isolated_home, (101,))
    params, first = surveyed(isolated_home, ["Star A", "TIC 110"], now=T0)
    if changed == "a row":
        # The first job makes the row again and stops while it writes the tables.
        rows_path = path_of(isolated_home, params, "rows")
        store.replace_lines(rows_path, [line for line in store.read_lines(rows_path)
                                        if json.loads(line)["tic_id"] != 110])
        fail_once(monkeypatch, survey, "build_tables")
    else:
        # The first job searches both stars again and stops right after its last answer was written.
        survey.reset_roster(isolated_home, params)
        fail_once(monkeypatch, survey, "roster")
    (store.run_dir(isolated_home, params["survey_run_id"]) / "result.json").unlink()
    with pytest.raises(OSError):
        survey.run(params, isolated_home.parent / "job", T0 + timedelta(days=1))
    # The second adds nothing to the record, which changed since the tables of T0 were built: its
    # tables are of T0 all the same, so they go out of date when those would have.
    again = survey.run(params, isolated_home.parent / "job", T0 + timedelta(days=2))
    assert again["made_at"] == first["made_at"]
    assert survey.read_built(isolated_home, params) == {"made_at": first["made_at"], "archive_dependent": True}


def test_a_reset_stopped_before_it_removed_built_json_is_done_again_once_old_after_a_job_went_on_from_it(
        template, isolated_home, monkeypatch):
    monkeypatch.setenv("FLARE_MCP_SEARCH_CACHE_DAYS", "7")
    stored(template, isolated_home, (101,))
    params, first = surveyed(isolated_home, ["Star A", "TIC 110"], now=T0)
    rid = params["survey_run_id"]
    path = store.run_dir(isolated_home, rid) / "survey.csv"
    path.write_bytes(path.read_bytes() + b" ")  # a changed file: the next job resets the survey
    # The reset stops right after result.json is discarded, so built.json of T0 stays.
    fail_once(monkeypatch, store, "discard_run")
    with pytest.raises(OSError):
        survey.run(params, isolated_home.parent / "job", T0 + timedelta(days=1))
    assert survey.read_built(isolated_home, params)["made_at"] == first["made_at"]
    # The next job searches both stars again and asks again for the archive-only row, then stops
    # while it writes the tables.
    shutil.rmtree(isolated_home / "mast" / "searches")
    asked = rf.calls(isolated_home)
    fail_once(monkeypatch, survey, "build_tables")
    with pytest.raises(OSError):
        survey.run(params, isolated_home.parent / "job", T0 + timedelta(days=1))
    assert rf.calls(isolated_home)[len(asked):] == ["search_mast 101", "search_mast 110", "product 110 11"]
    # built.json of T0 stays, and it is the time those new answers are judged by.
    assert survey.read_built(isolated_home, params) == {"made_at": first["made_at"], "archive_dependent": True}
    # Past the search cache counted from T0: the record keeps no later time its answers are judged
    # by, so it is reset and asked again.
    shutil.rmtree(isolated_home / "mast" / "searches")
    asked = rf.calls(isolated_home)
    later = survey.run(params, isolated_home.parent / "job", T0 + timedelta(days=7, hours=12))
    assert rf.calls(isolated_home)[len(asked):] == ["search_mast 101", "search_mast 110", "product 110 11"]
    assert later["made_at"] == "2026-12-09T00:00:00+00:00"


def test_a_refreshed_roster_decides_over_an_old_measured_row(template, isolated_home, monkeypatch):
    stored(template, isolated_home, (105,))
    params, first = surveyed(isolated_home, ["TIC 105"], sectors=[11, 12], now=T0)
    assert [r["status"] for r in table(isolated_home, params, "sectors")] == ["measured", procedure.NO_LIGHT_CURVE]
    # The archive no longer lists sector 11 at 120 s.
    monkeypatch.setattr(observations, "search_mast", lambda tic: [
        row for row in rf.search_mast(tic) if row["cadence_s"] != rf.CADENCE])
    second = survey.run(params, isolated_home.parent / "job", T0 + timedelta(days=1))
    assert [r["status"] for r in table(isolated_home, params, "sectors")] == [procedure.NO_LIGHT_CURVE] * 2
    assert survey.read_record(isolated_home, params) == ({}, {})  # the old row is gone from the record
    assert store.read_lines(path_of(isolated_home, params, "rows")) == []
    assert second["counts"]["measured"] == 0 and second["stars"][0]["status"] == procedure.NO_LIGHT_CURVE


def test_a_name_that_was_not_resolved_is_asked_again_after_a_refresh(isolated_home):
    params, first = surveyed(isolated_home, ["Nowhere", "TIC 109"], now=T0)
    assert archive_calls(isolated_home) == ["resolve Nowhere", "search_mast 109"]
    assert first["counts"]["star_sectors"] == 0 and first["archive_dependent"]
    second = survey.run(params, isolated_home.parent / "job", T0 + timedelta(hours=1))  # the cache is 0 days
    assert archive_calls(isolated_home) == ["resolve Nowhere", "search_mast 109"] * 2
    assert [s["status"] for s in second["stars"]] == [procedure.NOT_RESOLVED, procedure.NOT_LISTED]


@pytest.mark.parametrize("damage", ["a cell", "a column"])
def test_a_damaged_flare_table_is_a_row_and_the_survey_finishes(template, isolated_home, damage):
    stored(template, isolated_home, (105,))
    did = detection_params(105)["run_id"]
    path = store.run_dir(isolated_home, did) / "flares.csv"

    def change(rows):
        if damage == "a cell":
            rows[1][rows[0].index("ed_rec")] = "abc"
        else:  # a column the survey reads, which the ranking does not
            gone = rows[0].index("derived_n_cadences")
            for row in rows:
                del row[gone]

    rewrite_csv(path, change)
    params, result = surveyed(isolated_home, ["TIC 105"], sectors=[11])
    row = survey.read_record(isolated_home, params)[0][(105, 11)]
    assert (row["status"], row["archive"], row["flares"], row["detection_run_id"]) == (rank.MISMATCH, True, None, did)
    assert row["flares_sha256"] == store.sha256_file(path) and builds(isolated_home) == []
    assert result["archive_dependent"] and result["stars"][0]["status"] == rank.MISMATCH


def test_a_second_worker_waits_for_the_surveys_lock(isolated_home, monkeypatch):
    params = params_of(["TIC 109"])
    lock, real_lock, reached, out = survey.lock_path(isolated_home, params), store.file_lock, threading.Event(), {}
    contention, modes = [], []

    @contextlib.contextmanager
    def watched(path, shared=False):
        if path == lock:
            modes.append(shared)
            # First a try that does not wait, on a file of its own: is the survey's lock held?
            with open(path, "a") as probe:
                try:
                    fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    contention.append(True)
                else:
                    contention.append(False)
                    fcntl.flock(probe, fcntl.LOCK_UN)
            reached.set()  # the worker is about to wait for the survey's lock
        with real_lock(path, shared):
            yield

    def work():
        try:
            out["result"] = survey.run(params, isolated_home.parent / "job")
        except BaseException as exc:  # shown by the assertion below
            out["error"] = exc

    monkeypatch.setattr(store, "file_lock", watched)
    with real_lock(lock):
        worker = threading.Thread(target=work)
        worker.start()
        assert reached.wait(60)
        assert contention == [True]  # the worker asked for the lock this thread holds
        assert modes == [False]  # and asked for it exclusively, not as a reader
        # It cannot go on while the lock is held: nothing asked of the archive, no position written.
        assert worker.is_alive() and archive_calls(isolated_home) == []
        assert not path_of(isolated_home, params, "position").exists()
    worker.join(60)
    assert not worker.is_alive()
    assert "error" not in out and out["result"]["stars"][0]["status"] == procedure.NOT_LISTED


def test_a_survey_that_rests_on_no_archive_answer_is_returned_at_any_age(template, isolated_home):
    stored(template, isolated_home, (105,))
    params, result = surveyed(isolated_home, ["TIC 105"], sectors=[11], now=T0)
    assert not result["archive_dependent"]
    asked = rf.calls(isolated_home)
    much_later = T0 + timedelta(days=10000)  # and FLARE_MCP_SEARCH_CACHE_DAYS is 0
    assert survey.find_run(isolated_home, params["survey_run_id"], much_later) == result
    assert survey.run(params, isolated_home.parent / "job", much_later) == result and rf.calls(isolated_home) == asked
    # A name makes it rest on the archive.
    _, named = surveyed(isolated_home, ["Star C"], sectors=[11], now=T0)
    assert named["archive_dependent"]


@pytest.mark.parametrize("name", ["survey.csv", "survey_stars.csv", "provenance.json"])
def test_a_changed_file_of_a_stored_survey_makes_it_made_again(template, isolated_home, name):
    stored(template, isolated_home, (105,))
    params, result = surveyed(isolated_home, ["TIC 105"], sectors=[11], now=T0)
    rid = params["survey_run_id"]
    path = store.run_dir(isolated_home, rid) / name
    path.write_bytes(path.read_bytes() + b" ")
    assert survey.find_run(isolated_home, rid, T0) is None
    asked = rf.calls(isolated_home)
    again = survey.run(params, isolated_home.parent / "job", T0)
    assert again == result and survey.find_run(isolated_home, rid, T0) == result
    assert rf.calls(isolated_home) == asked  # no search and no detection: only the tables were written again


def test_a_job_whose_survey_is_there_reports_it_and_the_job_that_made_it_delivers_it_at_any_age(isolated_home):
    prepared = survey.prepare(["TIC 109"], 120, None, 0)
    params = prepared["params"]
    result = survey.run(params, isolated_home.parent / "job")
    assert result["archive_dependent"] and survey.find_run(isolated_home, params["survey_run_id"]) is None
    job = isolated_home / "jobs" / prepared["job_id"]
    job.mkdir(parents=True)
    (job / "params.json").write_text(json.dumps({"task": survey.TASK, "params": params, "time_limit_s": 3600}))
    (job / "status.json").write_text(json.dumps({"state": "done", "finished_at": 1.0}))
    view, got, found = survey.job_outcome(isolated_home, prepared["job_id"])
    assert (view.state, got, found) == ("done", params, result)
    # A job that did not finish itself does not deliver a survey that is out of date.
    (job / "status.json").write_text(json.dumps({"state": "failed", "finished_at": 1.0, "error": {
        "code": "survey_archive", "stage": "survey roster", "class": None}}))
    view, _, found = survey.job_outcome(isolated_home, prepared["job_id"])
    assert (view.state, found) == ("failed", None)
    (job / "params.json").write_text(json.dumps({"task": "rank_flare_rates", "params": params}))
    assert survey.job_params(isolated_home, prepared["job_id"]) is None
    assert survey.request_warnings(params) == [] and survey.params_problem(isolated_home, prepared["job_id"]) is None


def _fails_with(error):
    def failing(*args, **kwargs):
        raise TaskError("library_failed", "FlareLightCurve.detrend", type(error).__name__) from error

    return failing


@pytest.mark.parametrize(("error", "stops"), [
    (ValueError("x"), None), (MemoryError(), "unexpected"), (gzip.BadGzipFile("x"), "data_folder")])
def test_a_failed_detection_is_a_row_unless_the_machine_failed(isolated_home, monkeypatch, error, stops):
    monkeypatch.setattr(altaipony, "search", _fails_with(error))
    params = params_of(["TIC 105"], sectors=[11])
    if stops:
        with pytest.raises(TaskError) as caught:
            survey.run(params, isolated_home.parent / "job")
        assert caught.value.record() == {"code": stops, "stage": "FlareLightCurve.detrend",
                                         "class": type(error).__name__}
        assert survey.read_record(isolated_home, params) == ({}, {})
    else:
        result = survey.run(params, isolated_home.parent / "job")
        assert result["stars"][0]["status"] == rank.DETECTION_FAILED


def test_an_error_of_the_disk_out_of_a_detection_stops_the_job_and_is_never_a_row(isolated_home, monkeypatch):
    def fails(params, folder):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(flares, "run", fails)
    params = params_of(["TIC 105"], sectors=[11])
    with pytest.raises(OSError):
        survey.run(params, isolated_home.parent / "job")
    assert survey.read_record(isolated_home, params) == ({}, {})


def test_a_detection_that_changes_once_is_read_again_and_twice_stops_the_job(template, isolated_home, monkeypatch):
    stored(template, isolated_home, (105,))
    real = rank.read_detection
    changes = [rank.Changed(), rank.Changed()]

    def read(*args):
        if changes:
            raise changes.pop()
        return real(*args)

    monkeypatch.setattr(rank, "read_detection", read)
    params = params_of(["TIC 105"], sectors=[11])
    with pytest.raises(TaskError) as caught:
        survey.run(params, isolated_home.parent / "job")
    assert (caught.value.code, caught.value.stage) == ("survey_changed", "survey pairs")
    changes.append(rank.Changed())  # once is done again
    result = survey.run(params, isolated_home.parent / "job")
    assert result["stars"][0]["status"] == "measured" and changes == []


def test_a_detection_without_cadences_left_is_a_row_without_numbers(template, isolated_home, monkeypatch):
    stored(template, isolated_home, (105,))
    real = rank.read_detection
    monkeypatch.setattr(rank, "read_detection", lambda *args: {**real(*args), "cadences": 0})
    params, result = surveyed(isolated_home, ["TIC 105"], sectors=[11])
    row = survey.read_record(isolated_home, params)[0][(105, 11)]
    assert (row["status"], row["flares"], row["archive"]) == (rank.NO_CADENCES, None, False)
    assert row["detection_run_id"] == detection_params(105)["run_id"]
    assert not result["archive_dependent"]


def test_the_expected_run_time_counts_the_searches_the_detections_and_the_qpp_tests():
    assert survey.expected_run_time_s(0, 0) == 0
    assert survey.expected_run_time_s(300, 0) == 300 * survey.SEARCH_S == 3600
    assert survey.expected_run_time_s(0, 100) == 100 * rank.DETECTION_S
    assert survey.expected_run_time_s(2, 3) == 2 * 12 + 3 * 25
    # qpp_flares tests for every detection, each as test_qpp estimates one.
    assert survey.expected_run_time_s(2, 3, 2, 5, 8) == 2 * 12 + 3 * 25 + 3 * 2 * qpp.expected_run_time_s(5, 8)
    assert survey.expected_run_time_s(0, 10, 5, 5, 1) == 10 * 25 + 50 * qpp.expected_run_time_s(5, 1)
    assert survey.expected_run_time_s(0, 10, 0, 5, 8) == 10 * 25
    with pytest.raises(ValueError):
        survey.expected_run_time_s(0, 1, 2)  # the seeds are needed


# ---- QPP tests in a survey ----

QPP_TICS = (rf.OSCILLATING, rf.NO_FLARE_20S)


def qpp_settings(mp):
    """One seed per window and one worker process: a QPP test takes a few seconds, and with one
    linear-algebra thread per fit its numbers do not depend on the machine."""
    mp.setenv("FLARE_MCP_QPP_SEEDS_DEFAULT", "1")
    mp.setenv("FLARE_MCP_WORKER_PROCESSES", "1")


@pytest.fixture(scope="module")
def qpp_template(tmp_path_factory):
    """A data folder holding the 20 s detect_flares runs of TIC 111 and 112 in sector 11, and the
    test_qpp runs (one seed) of both flares of TIC 111, each made by a direct request (qpp.prepare
    and qpp.run): {"home", "tests": [(params, result) of flare 1, of flare 2]}."""
    base = tmp_path_factory.mktemp("survey_qpp")
    home = base / "flare-mcp-home"
    with pytest.MonkeyPatch.context() as mp:
        _fake_archive(mp, home, base / "user")
        mp.setenv("MPLCONFIGDIR", os.environ["MPLCONFIGDIR"])
        qpp_settings(mp)
        (base / "job").mkdir()
        for tic in QPP_TICS:
            flares.run(detection_params(tic, cadence=20), base / "job")
        did = detection_params(rf.OSCILLATING, cadence=20)["run_id"]
        tests = []
        for flare in (1, 2):
            params = qpp.prepare(did, flare, None)["params"]
            tests.append((params, qpp.run(params, base / "job")))
    (home / "rank_calls.txt").unlink()
    return {"home": home, "tests": tests}


def stored_qpp(qpp_template, home, with_tests=True):
    """Copy the QPP template into ``home``, without its test_qpp runs when ``with_tests`` is False."""
    shutil.copytree(qpp_template["home"], home, dirs_exist_ok=True)
    if not with_tests:
        for params, _ in qpp_template["tests"]:
            shutil.rmtree(store.run_dir(home, params["qpp_run_id"]))


def counting_qpp(monkeypatch):
    """qpp.run and qpp._build counted: the flares a test was asked for, and those it was computed
    for (a stored result without failed fits is returned without a build)."""
    real_run, real_build = qpp.run, qpp._build
    runs, built = [], []

    def run(params, folder):
        runs.append(params["flare"])
        return real_run(params, folder)

    def build(home, build_dir, params, *args):
        built.append(params["flare"])
        return real_build(home, build_dir, params, *args)

    monkeypatch.setattr(qpp, "run", run)
    monkeypatch.setattr(qpp, "_build", build)
    return runs, built


def surveyed_qpp(home, targets, qpp_flares):
    """prepare() and run() of a survey at 20 s of sector 11."""
    params = params_of(targets, 20, [11], qpp_flares)
    return params, survey.run(params, home.parent / "job")


def oscillating_flares(home):
    did = detection_params(rf.OSCILLATING, cadence=20)["run_id"]
    return store.run_dir(home, did) / "flares.csv"


def test_the_qpp_tests_of_a_survey_are_those_of_a_direct_test_qpp_and_its_candidates_are_counted(
        qpp_template, isolated_home, monkeypatch):
    qpp_settings(monkeypatch)
    stored_qpp(qpp_template, isolated_home, with_tests=False)
    runs, built = counting_qpp(monkeypatch)
    params, result = surveyed_qpp(isolated_home, ["TIC 111"], 2)
    rid = params["survey_run_id"]
    assert built == [1, 2] and builds(isolated_home) == []  # the survey made the tests; the detection was stored
    path = oscillating_flares(isolated_home)
    flare_rows = read_csv(path)
    rows = table(isolated_home, params, "qpp")
    assert [int(row["flare"]) for row in rows] == [1, 2]
    for row, (direct_params, direct) in zip(rows, qpp_template["tests"]):
        flare = direct_params["flare"]
        assert (row["tic_id"], row["sector"], int(row["flare"])) == ("111", "11", flare)
        assert row["qpp_run_id"] == direct_params["qpp_run_id"] and row["verdict"] == direct["verdict"]
        assert float(row["period_s"]) == direct["period_s"]
        assert float(row["period_width_s"]) == direct["period_width_s"]
        low = any("would exclude it" in warning for warning in direct["warnings"])
        assert (row["low_fit_probability"], row["fits_failed"]) == (str(low), "0")
        assert (float(row["tstart"]), float(row["tstop"])) == (direct_params["tstart"], direct_params["tstop"])
        assert float(row["ed_rec"]) == float(flare_rows[flare - 1]["ed_rec"])
        assert row["flares_sha256"] == store.sha256_file(path)
    candidates = [row for row in rows if row["verdict"] == qpp_procedure.CANDIDATE]
    assert candidates  # the oscillating flares are candidates, and counted as such
    found = len(candidates)
    assert (result["counts"]["qpp_tested"], result["counts"]["qpp_candidates"]) == (2, found)
    sector, star = table(isolated_home, params, "sectors")[0], table(isolated_home, params, "stars")[0]
    assert (sector["qpp_tested"], sector["qpp_candidates"]) == (star["qpp_tested"], star["qpp_candidates"]) == (
        "2", str(found))
    assert result["stars"][0]["qpp_candidates"] == found
    assert result["qpp_candidates"] == [
        {"tic_id": 111, "sector": 11, "flare": int(row["flare"]), "period_s": float(row["period_s"]),
         "period_width_s": float(row["period_width_s"]), "low_fit_probability": row["low_fit_probability"] == "True",
         "qpp_run_id": row["qpp_run_id"]} for row in candidates]
    assert result["not_shown"]["qpp_candidates"] == 0
    assert f"2 flares tested for QPP, {found} candidates." in result["summary"]
    folder = store.run_dir(isolated_home, rid)
    assert result["files"][f"runs/{rid}/survey_qpp.csv"] == store.sha256_file(folder / "survey_qpp.csv")
    assert survey.valid_result(result, rid) and result["warnings"] == []
    # Each test went into the record as it finished, and the row after the last of them.
    lines = [json.loads(text) for text in store.read_lines(path_of(isolated_home, params, "rows"))]
    assert [line.get("kind") for line in lines] == ["qpp", "qpp", None]
    assert lines[2]["qpp"] == [{key: line[key] for key in survey.QPP_ENTRY_KEYS} for line in lines[:2]]


def test_a_job_stopped_after_the_first_of_two_qpp_tests_runs_only_the_second_when_it_goes_on(
        qpp_template, isolated_home, monkeypatch):
    qpp_settings(monkeypatch)
    stored_qpp(qpp_template, isolated_home)
    real, ran, stop = qpp.run, [], [True]

    def run(params, folder):
        ran.append(params["flare"])
        if stop[0] and len(ran) == 2:
            raise OSError(28, "No space left on device")  # the data folder: it stops the job, never a row
        return real(params, folder)

    monkeypatch.setattr(qpp, "run", run)
    params = params_of(["TIC 111"], 20, [11], 2)
    with pytest.raises(OSError):
        survey.run(params, isolated_home.parent / "job")
    rows, tests = survey.read_record(isolated_home, params)
    assert rows == {} and [line["flare"] for line in tests.values()] == [1]
    first = next(iter(tests.values()))
    assert survey.progress(isolated_home, params) == {"phase": "pairs", "done": 0, "total": 1, "tic_id": 111,
                                                      "sector": 11}
    stop[0] = False
    ran.clear()
    result = survey.run(params, isolated_home.parent / "job")
    assert ran == [2] and result["counts"]["qpp_tested"] == 2
    row = survey.read_record(isolated_home, params)[0][(111, 11)]
    assert [entry["flare"] for entry in row["qpp"]] == [1, 2]
    assert row["qpp"][0] == {key: first[key] for key in survey.QPP_ENTRY_KEYS}


def test_stored_qpp_runs_are_reused_and_a_star_sector_tests_the_flares_it_has(
        qpp_template, isolated_home, monkeypatch):
    qpp_settings(monkeypatch)
    stored_qpp(qpp_template, isolated_home)
    runs, built = counting_qpp(monkeypatch)
    params, result = surveyed_qpp(isolated_home, ["TIC 111", "TIC 112"], 3)  # TIC 111 has 2 flares, 112 none
    assert runs == [1, 2] and built == [] and builds(isolated_home) == []
    sectors = {int(row["tic_id"]): row for row in table(isolated_home, params, "sectors")}
    assert (sectors[111]["flares"], sectors[111]["qpp_tested"]) == ("2", "2")
    # No flare, no test: a zero, not an empty cell, since the star-sector was measured.
    assert [sectors[112][key] for key in ("status", "flares", "qpp_tested", "qpp_candidates")] == [
        "measured", "0", "0", "0"]
    assert survey.read_record(isolated_home, params)[0][(112, 11)]["qpp"] == []
    rows = table(isolated_home, params, "qpp")
    assert [(row["tic_id"], row["qpp_run_id"], row["verdict"]) for row in rows] == [
        ("111", direct_params["qpp_run_id"], direct["verdict"]) for direct_params, direct in qpp_template["tests"]]
    assert result["counts"]["qpp_tested"] == 2


def test_a_qpp_run_not_stored_yet_is_made_only_under_the_disk_limit(qpp_template, isolated_home, monkeypatch):
    qpp_settings(monkeypatch)
    stored_qpp(qpp_template, isolated_home)
    real, walks = store.check_disk, []
    monkeypatch.setattr(store, "check_disk", lambda home, gb: walks.append(home) or real(home, gb))
    monkeypatch.setattr(store, "disk_use_bytes", lambda home: 10**15)
    # The detection and both QPP runs are stored: no walk over the folder.
    params, result = surveyed_qpp(isolated_home, ["TIC 111"], 2)
    assert walks == [] and result["counts"]["qpp_tested"] == 2
    for direct_params, _ in qpp_template["tests"]:
        shutil.rmtree(store.run_dir(isolated_home, direct_params["qpp_run_id"]))
    runs, built = counting_qpp(monkeypatch)
    other = params_of(["TIC 111"], 20, [11], 1)  # another survey: no QPP line of its own to reuse
    with pytest.raises(TaskError) as caught:
        survey.run(other, isolated_home.parent / "job")
    assert (caught.value.code, caught.value.stage) == ("disk_full", "survey pairs")
    assert walks == [isolated_home] and runs == [] and built == []


def test_a_qpp_period_held_as_a_whole_number_is_recorded_as_a_float(qpp_template, isolated_home, monkeypatch):
    qpp_settings(monkeypatch)
    stored_qpp(qpp_template, isolated_home)
    (direct_params, direct), _ = qpp_template["tests"]
    whole = {"period_s": 60, "period_width_s": 4}
    assert qpp.valid_result({**direct, **whole}, direct_params["qpp_run_id"])  # test_qpp's checks accept it
    real = qpp.run
    monkeypatch.setattr(qpp, "run", lambda params, folder: {**real(params, folder), **whole,
                                                            "verdict": qpp_procedure.CANDIDATE})
    params, result = surveyed_qpp(isolated_home, ["TIC 111"], 1)
    (line,) = survey.read_record(isolated_home, params)[1].values()
    assert [(line[key], type(line[key])) for key in whole] == [(60.0, float), (4.0, float)]
    assert "1 flare tested for QPP, 1 candidate. " in result["summary"]  # the singular for a count of 1


def test_a_survey_without_qpp_tests_runs_none_and_writes_no_qpp_table(qpp_template, isolated_home, monkeypatch):
    qpp_settings(monkeypatch)
    stored_qpp(qpp_template, isolated_home)
    runs, built = counting_qpp(monkeypatch)
    params, result = surveyed_qpp(isolated_home, ["TIC 111"], 0)
    rid = params["survey_run_id"]
    assert runs == [] and built == []
    assert not (store.run_dir(isolated_home, rid) / "survey_qpp.csv").exists()
    assert sorted(result["files"]) == [f"runs/{rid}/{name}" for name in (
        "provenance.json", "survey.csv", "survey_stars.csv")]
    assert (result["counts"]["qpp_tested"], result["qpp_candidates"]) == (None, [])
    assert table(isolated_home, params, "sectors")[0]["qpp_tested"] == ""
    assert survey.read_record(isolated_home, params)[1] == {}


CHANGES = ("refused", "run gone", "data changed", "other times", "other checksum", "run: data_changed",
           "run: run_gone", "run: params_invalid", "flares.csv")


def changing(monkeypatch, home, change, times):
    """The detection of TIC 111 changes under the survey's QPP tests at the test of its flare 1, as
    ``change`` says, the first ``times`` times that test is asked for."""
    left = [times]

    def due(flare):
        if flare == 1 and left[0]:
            left[0] -= 1
            return True
        return False

    real_build, real_run = qpp.build_params, qpp.run

    def build(home_, did, flare, seeds):
        params = real_build(home_, did, flare, seeds)
        if not due(flare):
            return params
        if change == "refused":
            raise InvalidInput(f"Row 1 of the flare table of run {did} cannot be read.")
        if change == "run gone":
            raise qpp.RunGone("There is no current detect_flares run.")
        if change == "data changed":
            raise qpp.DataChanged("The light-curve file changed.")
        if change == "other times":
            return {**params, "tstart": params["tstart"] + 1e-6}
        return {**params, "data_checksum": "sha256:" + "0" * 64}

    def run(params, folder):
        if due(params["flare"]):
            if change == "flares.csv":  # the same rows in other bytes: one line break written as "\n"
                path = oscillating_flares(home)
                path.write_bytes(path.read_bytes().replace(b"\r\n", b"\n", 1))
            else:
                raise TaskError(change.removeprefix("run: "), "params")
        return real_run(params, folder)

    if change.startswith("run:") or change == "flares.csv":
        monkeypatch.setattr(qpp, "run", run)
    else:
        monkeypatch.setattr(qpp, "build_params", build)
    return left


@pytest.mark.parametrize("change", CHANGES)
def test_a_detection_that_changes_under_the_qpp_tests_once_is_done_again_and_twice_stops_the_job(
        qpp_template, isolated_home, monkeypatch, change):
    qpp_settings(monkeypatch)
    stored_qpp(qpp_template, isolated_home)
    left = changing(monkeypatch, isolated_home, change, 2)
    params = params_of(["TIC 111"], 20, [11], 2)
    with pytest.raises(TaskError) as caught:
        survey.run(params, isolated_home.parent / "job")
    assert (caught.value.code, caught.value.stage) == ("survey_changed", "survey pairs")
    assert left == [0] and survey.read_record(isolated_home, params)[0] == {}
    left[0] = 1  # once is done again
    result = survey.run(params, isolated_home.parent / "job")
    assert left == [0] and result["counts"]["qpp_tested"] == 2
    row = survey.read_record(isolated_home, params)[0][(111, 11)]
    assert row["flares_sha256"] == store.sha256_file(oscillating_flares(isolated_home))
    assert [entry["qpp_run_id"] for entry in row["qpp"]] == [p["qpp_run_id"] for p, _ in qpp_template["tests"]]


def test_a_failed_fit_is_recorded_with_its_count_and_not_computed_again_by_the_survey(
        qpp_template, isolated_home, monkeypatch):
    qpp_settings(monkeypatch)
    stored_qpp(qpp_template, isolated_home, with_tests=False)
    real_fit, real_run = afino.fit, qpp.run
    ran, stop = [], [True]

    def failing(times_s, flux, seed, **kwargs):
        raise ValueError("could not read /home/someone/private/file.fits")

    def run(params, folder):
        ran.append(params["flare"])
        if stop[0] and len(ran) == 2:
            raise TaskError("unexpected", "AFINO main_analysis", "MemoryError")
        return real_run(params, folder)

    monkeypatch.setattr(afino, "fit", failing)
    monkeypatch.setattr(qpp, "run", run)
    params = params_of(["TIC 111"], 20, [11], 2)
    with pytest.raises(TaskError):
        survey.run(params, isolated_home.parent / "job")
    (first,) = survey.read_record(isolated_home, params)[1].values()
    made = qpp.find_run(isolated_home, first["qpp_run_id"], with_failures=True)
    failed = sum(1 for fit in made["fits"] if fit["error"] == "ValueError")
    assert first["fits_failed"] == failed > 0
    assert qpp.find_run(isolated_home, first["qpp_run_id"]) is None  # test_qpp would compute it again
    monkeypatch.setattr(afino, "fit", real_fit)
    stop[0] = False
    ran.clear()
    result = survey.run(params, isolated_home.parent / "job")
    assert ran == [2]  # the test with failed fits is not run again
    row = survey.read_record(isolated_home, params)[0][(111, 11)]
    assert [entry["fits_failed"] for entry in row["qpp"]] == [failed, 0]
    assert [row["fits_failed"] for row in table(isolated_home, params, "qpp")] == [str(failed), "0"]
    assert result["warnings"] == [
        f"1 QPP test had AFINO fits that failed ({failed} fits, fits_failed in survey_qpp.csv), which count as not "
        "passing. The survey does not compute it again; test_qpp on that flare computes it again."]
    assert "someone" not in json.dumps(result)


@pytest.mark.parametrize(("error", "stops"), [
    (ValueError("x"), None), (MemoryError(), "unexpected"), (gzip.BadGzipFile("x"), "data_folder")])
def test_a_file_that_cannot_be_read_for_a_qpp_test_is_its_verdict_unless_the_machine_failed(
        qpp_template, isolated_home, monkeypatch, error, stops):
    qpp_settings(monkeypatch)
    stored_qpp(qpp_template, isolated_home, with_tests=False)

    def unreadable(path):
        raise TaskError("library_failed", "lightkurve.read", type(error).__name__) from error

    monkeypatch.setattr(afino, "read", unreadable)
    params = params_of(["TIC 111"], 20, [11], 1)
    if stops:
        with pytest.raises(TaskError) as caught:
            survey.run(params, isolated_home.parent / "job")
        assert caught.value.record() == {"code": stops, "stage": "lightkurve.read", "class": type(error).__name__}
        assert survey.read_record(isolated_home, params) == ({}, {})
        return
    result = survey.run(params, isolated_home.parent / "job")
    (row,) = table(isolated_home, params, "qpp")
    assert (row["verdict"], row["qpp_run_id"], row["period_s"], row["fits_failed"]) == (
        rank.UNREADABLE, "", "", "0")
    assert (result["counts"]["qpp_tested"], result["counts"]["qpp_candidates"]) == (0, 0)
    assert table(isolated_home, params, "sectors")[0]["qpp_tested"] == "0"
    assert result["warnings"] == [
        "For 1 flare chosen for a QPP test the light-curve file could not be read, so it was not tested; "
        "survey_qpp.csv gives it that reason as its verdict."]


# ---- the largest survey ----


MADE_UP_VERDICTS = (*qpp_procedure.VERDICTS, procedure.QPP_UNREADABLE)


def made_up_tests(n, qpp_flares):
    """The QPP tests of made-up row ``n``: every verdict in turn, some with failed fits."""
    tests = []
    for flare in range(1, qpp_flares + 1):
        verdict = MADE_UP_VERDICTS[(n + flare) % len(MADE_UP_VERDICTS)]
        if verdict == procedure.QPP_UNREADABLE:
            tests.append(unread_entry(flare, ed_rec=1.2345678901234567e300))
        else:
            tests.append(qpp_entry(flare, verdict=verdict, ed_rec=1.2345678901234567e300, period_s=1.2345678901234567,
                                   period_width_s=1.2345678901234567e-300, low_fit_probability=flare % 2 == 0,
                                   fits_failed=flare % 3, qpp_run_id=f"{n:08x}{flare:08x}"))
    return tests


def made_up_survey(home, qpp_flares=0):
    """The params, a finished roster and rows of the largest survey: 1000 names of 40 characters,
    996 stars with 10 star-sectors and one with 40 (10000 star-sectors), a merged name, a name not
    resolved and a star the archive lists nothing for; every row with large numbers, and every
    tenth one not measured. Every kind of warning is there, the one of old archive answers when
    the tables are built with OLD_ANSWERS. With ``qpp_flares`` (at 20 s), every measured row has
    that many QPP tests (made_up_tests)."""
    stamp = "2026-12-01T12:00:00+00:00"
    names = [f"S{i:04d}" + "a" * 35 for i in range(1000)]
    params = params_of(names, 20, None, qpp_flares) if qpp_flares else params_of(names)
    record = survey._new_roster(params)
    record["stars"] = {}
    for i, entry in enumerate(record["targets"]):
        if i == 997:
            entry.update(status="not resolved", resolved_at=stamp)
            continue
        tic = 10**10 + (0 if i == 996 else i)
        entry.update(tic_id=tic, status="resolved", resolved_at=stamp)
        if i == 996:
            continue
        sectors = list(range(1, 41)) if i == 999 else list(range(990, 1000))
        record["stars"][str(tic)] = {"status": "no light curve listed" if i == 998 else "searched",
                                     "sectors": None if i == 998 else sectors, "searched_at": stamp,
                                     "skipped_rows": 100000}
    assert survey.valid_roster(record, params)
    rows = {}
    for n, (tic, sector) in enumerate(survey.pairs(params, record)[0]):
        if n % 10 == 9:
            rows[(tic, sector)] = not_measured(procedure.NO_PRODUCT, tic, sector)
        else:
            rows[(tic, sector)] = measured_row(tic, sector, flares=99999, short_detections=99999,
                                               cadences=2**40 + n, largest_ed_s=1.2345678901234567e300,
                                               largest_amplitude=1.2345678901234567e-300,
                                               qpp=made_up_tests(n, qpp_flares))
    return params, record, rows


@pytest.mark.parametrize("qpp_flares", [0, 20])
def test_the_tables_of_the_largest_survey_stay_under_the_size_limit(isolated_home, tmp_path, monkeypatch,
                                                                    qpp_flares):
    monkeypatch.setenv("FLARE_MCP_MAX_SURVEY_QPP_FLARES", "20")
    params, record, rows = made_up_survey(isolated_home, qpp_flares)
    assert len(rows) == 10000
    build = tmp_path / "build"
    build.mkdir()
    result = survey.build_tables(build, params, record, rows, "2026-12-01T12:00:00+00:00", *OLD_ANSWERS)
    assert survey.valid_result(result, params["survey_run_id"])
    for name in ("result.json", "provenance.json"):
        assert (build / name).stat().st_size < store.MAX_JSON_BYTES
        assert store.read_json(build / name) is not None
    assert len(read_csv(build / "survey.csv")) == 10000 and len(read_csv(build / "survey_stars.csv")) == 999
    counts = result["counts"]
    assert (counts["star_sectors"], counts["measured"], counts["merged"], counts["not_resolved"]) == (10000, 9000, 1, 1)
    assert len(result["stars"]) == survey.STARS_SHOWN and result["not_shown"]["stars"] == 999 - survey.STARS_SHOWN
    assert len(result["summary"]) <= survey.SUMMARY_MAX
    warnings = result["warnings"]
    assert len(warnings) == (10 if qpp_flares else 8)  # every kind there is
    assert "The oldest archive search this survey rests on is from" in warnings[-1]
    assert all(len(w) <= survey.WARNING_MAX for w in warnings)
    assert sum(map(len, warnings)) <= survey.WARNINGS_TOTAL_MAX
    if not qpp_flares:
        assert not (build / "survey_qpp.csv").exists() and result["qpp_candidates"] == []
        return
    tests = [entry for row in rows.values() for entry in row["qpp"]]
    unread = sum(1 for entry in tests if entry["verdict"] == procedure.QPP_UNREADABLE)
    candidates = sum(1 for entry in tests if entry["verdict"] == qpp_procedure.CANDIDATE)
    assert len(read_csv(build / "survey_qpp.csv")) == len(tests) == 9000 * 20
    assert (counts["qpp_tested"], counts["qpp_candidates"]) == (len(tests) - unread, candidates)
    assert len(result["qpp_candidates"]) == survey.QPP_SHOWN
    assert result["not_shown"]["qpp_candidates"] == candidates - survey.QPP_SHOWN


def test_a_damaged_survey_result_is_never_served(isolated_home, tmp_path):
    params, record, rows = made_up_survey(isolated_home)
    build = tmp_path / "build"
    build.mkdir()
    good = survey.build_tables(build, params, record, rows, "2026-12-01T12:00:00+00:00")
    rid = params["survey_run_id"]

    def damaged(change):
        bad = copy.deepcopy(good)
        change(bad)
        return bad

    star = good["stars"][0]
    variants = [
        damaged(lambda r: r.pop("made_at")),
        damaged(lambda r: r.update(made_at="2026-12-01T12:00:00")),
        damaged(lambda r: r.update(summary="x" * (survey.SUMMARY_MAX + 1))),
        damaged(lambda r: r.update(summary='a "quoted" summary')),
        damaged(lambda r: r.update(warnings=["x" * (survey.WARNING_MAX + 1)])),
        damaged(lambda r: r.update(warnings=["x" * 300] * 7)),  # over the total
        damaged(lambda r: r.update(warnings=["x"] * (survey.WARNINGS_MAX + 1))),
        damaged(lambda r: r["stars"][0].update(flares_per_day=star["flares_per_day"] * 2)),
        damaged(lambda r: r["stars"][0].update(flares=None)),
        damaged(lambda r: r["stars"][0].update(qpp_candidates=0)),
        damaged(lambda r: r["stars"].pop()),
        damaged(lambda r: r["stars"][0].update(tic_id=None)),
        damaged(lambda r: r["counts"].update(measured=r["counts"]["measured"] + 1)),
        damaged(lambda r: r["counts"].update(qpp_tested=0)),
        damaged(lambda r: r["not_shown"].update(stars=0)),
        damaged(lambda r: r["provenance"].update(targets=params["targets"])),  # never the list
        damaged(lambda r: r["provenance"].update(run_id="0" * 16)),
        damaged(lambda r: r["provenance"].update(sectors="x" * (survey.SECTORS_TEXT_MAX + 1))),
        damaged(lambda r: r["files"].pop(next(iter(r["files"])))),
        damaged(lambda r: r["files"].update({f"runs/{rid}/result.json": "0" * 64})),
        damaged(lambda r: r.update(declaration={})),
        damaged(lambda r: r.update(qpp_candidates=[{}])),
        damaged(lambda r: r.update(archive_dependent=1)),
        damaged(lambda r: r.update(extra=1)),
    ]
    assert survey.valid_result(good, rid) and not survey.valid_result(good, "0" * 16)
    for index, bad in enumerate(variants):
        assert not survey.valid_result(bad, rid), index


def test_a_damaged_qpp_part_of_a_survey_result_is_never_served(isolated_home, tmp_path):
    params, record, rows = made_up_survey(isolated_home, 2)
    build = tmp_path / "build"
    build.mkdir()
    good = survey.build_tables(build, params, record, rows, "2026-12-01T12:00:00+00:00")
    rid = params["survey_run_id"]
    shown = good["qpp_candidates"]
    assert len(shown) == survey.QPP_SHOWN and good["not_shown"]["qpp_candidates"] > 0

    def damaged(change):
        bad = copy.deepcopy(good)
        change(bad)
        return bad

    qpp_file = f"runs/{rid}/survey_qpp.csv"
    variants = [
        damaged(lambda r: r["qpp_candidates"].pop()),
        damaged(lambda r: r["qpp_candidates"].append(shown[0])),
        damaged(lambda r: r["qpp_candidates"].__setitem__(1, shown[0])),  # the same flare twice
        damaged(lambda r: r["not_shown"].update(qpp_candidates=r["not_shown"]["qpp_candidates"] + 1)),
        damaged(lambda r: r["qpp_candidates"][0].update(period_s=-1.0)),
        damaged(lambda r: r["qpp_candidates"][0].update(qpp_run_id=None)),
        damaged(lambda r: r["qpp_candidates"][0].update(low_fit_probability=0)),
        damaged(lambda r: r["qpp_candidates"][0].update(verdict=qpp_procedure.CANDIDATE)),
        damaged(lambda r: r["qpp_candidates"][0].pop("flare")),
        damaged(lambda r: r["files"].pop(qpp_file)),
        damaged(lambda r: r["counts"].update(qpp_candidates=r["counts"]["qpp_tested"] + 1)),
    ]
    assert survey.valid_result(good, rid)
    for index, bad in enumerate(variants):
        assert not survey.valid_result(bad, rid), index
    # Without QPP tests there is no survey_qpp.csv and no candidate.
    plain_params, plain_record, plain_rows = made_up_survey(isolated_home)
    other = tmp_path / "other"
    other.mkdir()
    plain = survey.build_tables(other, plain_params, plain_record, plain_rows, "2026-12-01T12:00:00+00:00")
    plain_rid = plain_params["survey_run_id"]
    assert survey.valid_result(plain, plain_rid)
    for bad in ({**plain, "files": {**plain["files"], f"runs/{plain_rid}/survey_qpp.csv": "0" * 64}},
                {**plain, "qpp_candidates": shown[:1]}):
        assert not survey.valid_result(bad, plain_rid)


def test_the_sectors_asked_for_are_written_as_ranges():
    assert survey._sectors_text([1, 2, 3, 5, 7, 8]) == "1-3, 5, 7-8"
    assert survey._sectors_text(list(range(1, 200, 2))) == "100 sectors from 1 to 199 (provenance.json lists them)"
    assert survey._sectors_text(None) == "every sector with a SPOC light curve at the cadence"
