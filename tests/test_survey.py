"""survey_flares on the synthetic stars of the ranking tests (rank_fixtures.py), with only the
archive faked (rank_fixtures.install). This part covers the request, the roster and the record of
finished work; no detection is run here."""

import copy
import dataclasses
import json
import re
import threading
from datetime import datetime, timedelta, timezone

import pytest
from astropy.io import fits

import rank_fixtures as rf
from flare_mcp import provenance, store
from flare_mcp import survey_procedure as procedure
from flare_mcp.detectors import altaipony
from flare_mcp.executor import TaskError
from flare_mcp.tasks import rank, survey
from flare_mcp.validation import InvalidInput

T0 = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)


@pytest.fixture(autouse=True)
def archive(isolated_home, tmp_path, monkeypatch):
    user = tmp_path / "user"
    user.mkdir()
    monkeypatch.setenv("HOME", str(user))
    # No search cache of find_observations, so every star search the roster makes reaches the fake
    # archive and is counted; the roster keeps its own answers whatever this setting is.
    monkeypatch.setenv("FLARE_MCP_SEARCH_CACHE_DAYS", "0")
    rf.install(monkeypatch)


def params_of(targets, cadence=120, sectors=None, qpp_flares=0):
    return survey.prepare(targets, cadence, sectors, qpp_flares)["params"]


def archive_calls(home):
    return [c for c in rf.calls(home) if c.startswith(("resolve", "search"))]


def path_of(home, params, name):
    return store.survey_dir(home, params["survey_run_id"]) / survey.RECORD_FILES[name]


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
        measured_row(qpp=[qpp_entry(1), qpp_entry(3)]),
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
