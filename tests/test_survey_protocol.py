"""survey_flares through the MCP SDK's in-memory client, with real worker processes on the fake
archive of the ranking tests (fake_archive_worker.py with FAKE_WORKER_RANK), seeded with detection
runs made once per module; and the rendered replies checked on stored surveys at their largest,
built with survey.build_tables."""

import json
import os
import sys
import time
from pathlib import Path

import pytest
from mcp import Client

import rank_fixtures as rf
from flare_mcp import executor, qpp_procedure, server, store
from flare_mcp import survey_procedure as procedure
from flare_mcp.detectors import altaipony
from flare_mcp.tasks import flares, qpp, rank, survey
from test_survey import OLD_ANSWERS, made_up_survey

FAKE_WORKER = str(Path(__file__).with_name("fake_archive_worker.py"))
REPLY_MAX = 5900
DAY = 86400.0
ARGUMENTS = {"targets": ["TIC 101", "Star B"], "cadence": 120, "sectors": [rf.SECTOR]}


@pytest.fixture
def anyio_backend():
    return "asyncio"


def _environment(mp, home, user):
    for name in list(os.environ):
        if name.startswith("FLARE_MCP_"):
            mp.delenv(name)
    mp.setenv("FLARE_MCP_HOME", str(home))
    mp.setenv("HOME", str(user))
    user.mkdir(parents=True, exist_ok=True)
    mp.setenv("FLARE_MCP_WORKER_PROCESSES", "1")


def _detection(tic):
    return flares.build_params(tic, rf.SECTOR, rf.CADENCE, altaipony.effective_parameters(rf.CADENCE))["params"]


@pytest.fixture(scope="module")
def template(tmp_path_factory):
    """A data folder holding the detect_flares runs of TIC 101, 102 and 103 in sector 11 at 120 s,
    made in this process by flares.run."""
    base = tmp_path_factory.mktemp("survey-protocol")
    home = base / "flare-mcp-home"
    with pytest.MonkeyPatch.context() as mp:
        _environment(mp, home, base / "user")
        mp.setenv("MPLCONFIGDIR", os.environ["MPLCONFIGDIR"])
        rf.install(mp)
        mp.setattr(flares, "MAX_CLOSEUPS", 0)
        (base / "job").mkdir()
        for tic in (101, 102, 103):
            flares.run(_detection(tic), base / "job")
    (home / "rank_calls.txt").unlink()
    return home


@pytest.fixture(autouse=True)
def user_home(monkeypatch, tmp_path):
    """HOME is an empty folder in every test here, so nothing can land in the real one."""
    user = tmp_path / "user"
    user.mkdir()
    monkeypatch.setenv("HOME", str(user))
    return user


@pytest.fixture
def worker_home(monkeypatch, tmp_path, isolated_home, user_home):
    """Real worker processes with the fake archive, whose HOME is an empty folder, to see whether
    anything lands there. They hold their task until the file ``release`` exists."""
    _environment(monkeypatch, isolated_home, user_home)
    monkeypatch.setenv("FAKE_WORKER_RANK", "1")
    monkeypatch.setenv("FAKE_WORKER_HOLD", str(tmp_path / "release"))
    monkeypatch.setattr(server, "EXECUTOR", executor.LocalExecutor([sys.executable, FAKE_WORKER, "0"]))
    return user_home


def _wait(home, job_id, timeout=900):  # generous: a slow CI runner must not fail the test
    ends = time.monotonic() + timeout
    while time.monotonic() < ends:
        view = executor.read_job(home, job_id)
        if view is not None and view.state not in executor.LIVE:
            return view
        time.sleep(0.2)
    raise AssertionError(f"job {job_id} did not finish")


def _sizes(reply, text):
    return len(text), len(json.dumps(reply))


def _rows(reply, table):
    return [dict(zip(reply[table]["columns"], row)) for row in reply[table]["rows"]]


def _own(home, tic):
    """One star-sector's flares and observing days from its stored detection run."""
    detection = flares.find_run(home, _detection(tic)["run_id"])
    cadences = [step for step in detection["provenance"]["steps"] if not step["diagnostic"]][-1]["cadences_out"]
    return detection["flares_total"], cadences * rf.CADENCE / DAY


@pytest.mark.anyio
async def test_survey_flares_answers_with_a_job_and_get_job_collects_the_survey(
    template, worker_home, isolated_home, tmp_path
):
    rf.copy_pairs(template, isolated_home, (101, 103))
    async with Client(server.mcp) as client:
        reply = await client.call_tool("survey_flares", ARGUMENTS)
        assert not reply.is_error, reply.content[0].text
        data, text = reply.structured_content, reply.content[0].text
        job_id = data["job_id"]
        assert data["state"] in executor.LIVE, text  # held: the worker has not started on the survey
        assert server.NO_POLLING in text and f"get_job(job_id='{job_id}')" in text
        # One name to look up (12 s) and two star-sectors (25 s each): 62 s.
        assert ("Typical run time: about 12 s for the name lookup, about 25 s for each star-sector whose detection is "
                "not stored yet, a rough estimate; a star-sector whose work is stored takes about a second. For the 2 "
                "star-sectors asked for, at most about 1 minute. Check once after about 1 minute") in text
        assert "star-sectors done" not in text and "searching star" not in text  # nothing recorded yet
        (tmp_path / "release").touch()
        view = _wait(isolated_home, job_id)
        assert view.state == "done", view

        done = await client.call_tool("get_job", {"job_id": job_id})
        data, text = done.structured_content, done.content[0].text
        assert not done.is_error and data["state"] == "done" and data["job_id"] == job_id, text
        stars = _rows(data, "stars")
        assert [(s["target"], s["tic_id"], s["status"], s["sectors_measured"]) for s in stars] == [
            ("TIC 101", 101, "measured", 1), ("Star B", 103, "measured", 1)]
        for star in stars:
            count, days = _own(isolated_home, star["tic_id"])
            assert star["flares"] == count and star["observing_days"] == float(f"{days:.4g}")
            assert star["flares_per_day"] == float(f"{count / days:.4g}") and star["qpp_candidates"] is None
        count, days = _own(isolated_home, 103)
        assert f"\nStar B (TIC 103): {count} in {float(f'{days:.4g}'):g} d = " in text
        assert data["counts"]["measured"] == data["counts"]["star_sectors"] == 2
        assert data["qpp_candidates"]["rows"] == [] and data["not_shown"] == {"stars": 0, "qpp_candidates": 0}
        assert "Not shown here" not in text and "QPP candidates (" not in text
        assert data["declaration"] == procedure.short_declaration(False) and "qpp_selection" not in text
        assert data["caveat"] == procedure.CAVEAT and procedure.CAVEAT in text
        assert text.splitlines()[0] == data["summary"]
        assert data["warnings"][0].startswith("One name was matched to a TIC id by position only")
        assert data["provenance"]["sectors"] == "11" and data["provenance"]["afino_commit"] is None
        rid = data["provenance"]["run_id"]
        assert data["files"] == {"folder": f"runs/{rid}/", "names": ["survey.csv", "survey_stars.csv",
                                                                     "provenance.json", "result.json"]}
        assert [c.type for c in done.content] == ["text"]  # no figure
        assert max(_sizes(data, text)) <= REPLY_MAX
        assert "declaration" not in json.dumps(data["provenance"]) and "also_given_as" not in json.dumps(data)
        print(text)  # the reply as the client sees it, for reading with -s

        again = await client.call_tool("survey_flares", ARGUMENTS)
        assert again.structured_content["job_id"] is None  # the stored survey
        assert again.structured_content["stars"] == data["stars"]
    assert [c for c in rf.calls(isolated_home) if c.startswith("build_")] == []  # the seeded runs were used
    assert str(isolated_home) not in json.dumps(data) + text
    assert sorted(p.name for p in worker_home.iterdir()) == []


@pytest.mark.anyio
async def test_survey_flares_refusals_name_the_argument_and_show_no_path(isolated_home):
    many = [f"TIC {i}" for i in range(1, 1001)]
    async with Client(server.mcp) as client:
        for arguments, message in (
            ({"targets": [f"TIC {i}" for i in range(1, 1002)]}, "targets must hold 1 to 1000 stars, got 1001"),
            ({"targets": ["TIC 05", "tic5"]}, "targets name 'TIC 5' twice. Give each star once."),
            ({"targets": many, "sectors": [1, 2, 3]},
             "1000 stars times 3 sectors are 3000 star-sectors, more than the 2000 one survey may run "
             "(FLARE_MCP_MAX_SURVEY_PAIRS)"),
            ({"qpp_flares": 1}, survey.QPP_NEEDS_20S),
            ({"qpp_flares": 6, "cadence": 20}, "qpp_flares must be between 0 and 5, got 6"),
            ({"qpp_flares": True}, "qpp_flares must be an integer, got True"),
            ({"targets": ["/home/someone/x"]}, "looks like a file path and is not shown"),
            ({"targets": "/home/someone"}, "looks like a file path and is not shown"),
            ({"cadence": "/home/someone"}, "looks like a file path and is not shown"),
            ({"sectors": "/home/someone"}, "looks like a file path and is not shown"),
            ({"qpp_flares": "/home/someone"}, "looks like a file path and is not shown"),
        ):
            reply = await client.call_tool("survey_flares", {"targets": ["TIC 5"], "cadence": 120, **arguments})
            assert reply.is_error and message in reply.content[0].text, reply.content[0].text
            assert "someone" not in reply.content[0].text
        missing = await client.call_tool("survey_flares", {"targets": ["/home/someone/x"]})
        assert missing.is_error and missing.content[0].text == "survey_flares: cadence is required."
    assert not (isolated_home / "jobs").exists()


@pytest.mark.anyio
async def test_the_tool_description_states_the_times_the_disk_and_the_no_polling_rule():
    async with Client(server.mcp) as client:
        tools = {tool.name: tool for tool in (await client.list_tools()).tools}
    description = tools["survey_flares"].description
    longest = max(len(tool.description) for name, tool in tools.items() if name != "survey_flares")
    assert len(description) <= 1.5 * longest, (len(description), longest)
    text = " ".join(description.split())
    for times in ("about 12 s for each star's archive search", "about 25 s for each star-sector whose detection is "
                  "not stored yet", "about 10 s on 8 worker processes and 35 s on one, at 5 seeds",
                  "100 stars in one named sector take about 42 minutes, one job",
                  "300 stars with all their sectors take about an hour of archive searching",
                  "1000 stars in one named sector take about 7 hours, so about 8 calls",
                  "without a named sector 3.3 hours more of searching", "10000 star-sectors, about 70 hours"):
        assert times in text, times
    for disk in ("A download is about 2 MB at 120 s and 11.5 MB at 20 s (measured on TESS files)",
                 "about 2.5 MB at 120 s (measured on two stars of sector 1) and 6.7 MB at 20 s, plus about 0.8 MB "
                 "for each QPP test (measured on one star-sector, AU Mic in sector 27: about 17 MB with its 10.6 MB "
                 "download)",
                 "holds on the order of 1000 star-sectors at 2-minute cadence and 300 at 20 s without QPP tests",
                 "Raise FLARE_MCP_MAX_DISK_GB before a larger survey",
                 "the call is refused while the folder is at or over the limit"):
        assert disk in text, disk
    assert "Do not call get_job in a loop" in text
    assert "call survey_flares again with the same arguments to continue with what is left" in text
    # The figures the description states are those the estimate uses.
    assert (survey.SEARCH_S, rank.DETECTION_S) == (12, 25)
    assert (qpp.expected_run_time_s(5, 8), qpp.expected_run_time_s(5, 1)) == (9.5, 35)
    assert round(survey.expected_run_time_s(0, 100) / 60) == 42
    assert round(survey.expected_run_time_s(300, 0) / 3600) == 1
    assert round(survey.expected_run_time_s(0, 1000) / 3600) == 7
    assert round(survey.expected_run_time_s(1000, 0) / 3600, 1) == 3.3
    assert round(survey.expected_run_time_s(0, 10000) / 3600) == 69  # "about 70 hours"


# ---- progress, run time and stops of jobs that are not done ----


def _job_folder(home, job_id, params, status, time_limit_s=3600):
    folder = home / "jobs" / job_id
    folder.mkdir(parents=True)
    (folder / "params.json").write_text(json.dumps({"task": survey.TASK, "params": params,
                                                    "time_limit_s": time_limit_s, "worker_processes": 1}))
    (folder / "status.json").write_text(json.dumps(status))


def _running_status():
    """A running job whose worker is this test process."""
    me = os.getpid()
    return {"state": "running", "pid": me, "proc_start": executor.process_start(me), "started_at": 1.0,
            "started_mono": time.monotonic(), "time_limit_s": 3600}


async def _get_job_texts(job_ids):
    async with Client(server.mcp) as client:
        texts = {}
        for job_id in job_ids:
            reply = await client.call_tool("get_job", {"job_id": job_id})
            assert not reply.is_error
            texts[job_id] = reply.content[0].text
    return texts


@pytest.mark.anyio
async def test_get_job_says_which_star_is_searched_and_how_many_star_sectors_are_done(isolated_home, monkeypatch):
    monkeypatch.setenv("FLARE_MCP_WORKER_PROCESSES", "1")
    params = survey.prepare(["TIC 101", "Star B", "TIC 102", "TIC 104", "TIC 105"], 120, [11, 12], 0)["params"]
    running = _running_status()
    # Both jobs carry the start stamp the positions below are written with, as if each had written them.
    failed = {"state": "failed", "finished_at": 1.0, "started_at": 1.0, "started_mono": running["started_mono"],
              "error": {"code": "survey_archive", "stage": "survey roster", "class": "ArchiveError"}}
    _job_folder(isolated_home, "a" * 16, params, running)
    _job_folder(isolated_home, "b" * 16, params, failed)
    monkeypatch.setattr(survey, "_job", [running["started_mono"]])
    survey.save_position(isolated_home, params, "roster", 2, 5, 102, None)
    texts = await _get_job_texts(("a" * 16, "b" * 16))
    assert " s ago. It is searching star 3 of 5 (TIC 102) in the archive. " in texts["a" * 16]
    assert texts["b" * 16] == (
        f"Job {'b' * 16} failed: {executor.ERROR_TEMPLATES['survey_archive']} It stopped while searching star 3 of 5 "
        "(TIC 102) in the archive. Calling survey_flares again with the same arguments starts it again, and it goes "
        f"on from what is done. The full log is jobs/{'b' * 16}/log.txt in the flare-mcp data folder.")
    # A name being looked up has no TIC id yet.
    survey.save_position(isolated_home, params, "roster", 1, 5, None, None)
    assert server._survey_progress(isolated_home, params, False) == "It is searching star 2 of 5 in the archive."

    survey.save_position(isolated_home, params, "pairs", 4, 9, 104, 12)
    texts = await _get_job_texts(("a" * 16, "b" * 16))
    assert " s ago. 4 of 9 star-sectors done. " in texts["a" * 16] and "stopped at" not in texts["a" * 16]
    # The time given is that of the 5 star-sectors left (25 s each), not the estimate made at the start.
    assert "Typical run time: at most about 2 minutes for the 5 star-sectors left, a rough estimate" in texts["a" * 16]
    assert "Check once after about 2 minutes" in texts["a" * 16]
    assert f"{executor.ERROR_TEMPLATES['survey_archive']} 4 of 9 star-sectors done. It stopped at TIC 104, sector " \
           "12. Calling survey_flares again" in texts["b" * 16]
    survey.save_position(isolated_home, params, "table", 9, 9, None, None)
    assert server._survey_progress(isolated_home, params, False) == "9 of 9 star-sectors done. It is writing the tables."
    assert server._survey_progress(isolated_home, params, True) == (
        "9 of 9 star-sectors done. It stopped while writing the tables.")
    # A position that does not fit the request gives no numbers.
    other = survey.prepare(["TIC 101"], 120, [11, 12], 0)["params"]
    assert server._survey_progress(isolated_home, other, True) == ""
    assert server._survey_progress(isolated_home, None, True) == ""


@pytest.mark.anyio
async def test_a_job_whose_params_lack_its_time_limit_is_timed_by_the_limit_in_its_status(isolated_home, monkeypatch):
    params = survey.prepare([f"TIC {i}" for i in range(1, 101)], 120, [11, 12], 0)["params"]
    running = {**_running_status(), "time_limit_s": 120}
    # The worker is this test process: never overdue, however long the test is paused.
    monkeypatch.setattr(executor, "_overdue", lambda *args: None)
    folder = isolated_home / "jobs" / ("a" * 16)
    folder.mkdir(parents=True)
    # A params.json with no time limit (a job started before it was recorded); the server's own is 3600 s.
    (folder / "params.json").write_text(json.dumps({"task": survey.TASK, "params": params, "worker_processes": 1}))
    (folder / "status.json").write_text(json.dumps(running))
    monkeypatch.setattr(survey, "_job", [running["started_mono"]])
    survey.save_position(isolated_home, params, "pairs", 0, 200, 1, 11)  # 200 star-sectors left, about 83 minutes
    text = (await _get_job_texts(("a" * 16,)))["a" * 16]
    assert "time limit of 120 s" in text and "3600" not in text, text


def test_the_time_left_of_a_survey_job_is_capped_by_the_time_before_its_limit(isolated_home, monkeypatch):
    params = survey.prepare([f"TIC {i}" for i in range(1, 101)], 120, [11, 12], 0)["params"]
    monkeypatch.setattr(survey, "_job", [5.0])  # the start stamp of the job, as its worker writes it
    survey.save_position(isolated_home, params, "pairs", 0, 200, 1, 11)
    # 200 star-sectors of 25 s are 5000 s, and 3000 s of the job's 3600 s are gone.
    text, check = server._survey_time_left(isolated_home, params, 1, 3600, 5.0, 3000)
    assert text == ("at most about 83 minutes for the 200 star-sectors left, a rough estimate; a star-sector whose "
                    "work is stored takes about a second. The job stops at its time limit of 3600 s before that, and "
                    "calling survey_flares again with the same arguments continues with what is done")
    assert check == "after about 10 minutes"
    # Under a minute left before the limit: the check in seconds, rounded down, and a fraction of a
    # second left is 1 s, before the limit.
    text, check = server._survey_time_left(isolated_home, params, 1, 65, 5.0, 59.5)
    assert "The job stops at its time limit of 65 s before that" in text and check == "after about 5 s"
    text, check = server._survey_time_left(isolated_home, params, 1, 65, 5.0, 64.5)
    assert "The job stops at its time limit of 65 s before that" in text and check == "after about 1 s"
    # No time left: the job is at its limit, the check is after executor.KILL_AFTER_S (within which
    # a server stops a worker that goes on, so no stop is promised), and the same call goes on from
    # what is done once it has stopped.
    monkeypatch.setattr(executor, "KILL_AFTER_S", 45.0)
    for elapsed in (65, 70):
        text, check = server._survey_time_left(isolated_home, params, 1, 65, 5.0, elapsed)
        assert text.endswith(". The job is at its time limit of 65 s; once it has stopped, calling survey_flares "
                             "again with the same arguments continues with what is done")
        assert "before that" not in text and "stopped within" not in text and check == "after about 45 s"
    # Two left (50 s), which fit in the time left.
    survey.save_position(isolated_home, params, "pairs", 198, 200, 100, 11)
    text, check = server._survey_time_left(isolated_home, params, 1, 3600, 5.0, 3000)
    assert "stops" not in text and check == "after about 50 s"
    # At its tables: they are being written, with no estimate from the start, and the limit still counts.
    survey.save_position(isolated_home, params, "table", 200, 200, None, None)
    assert server._survey_time_left(isolated_home, params, 1, 3600, 5.0, 3000) == (
        "a few seconds left, for writing the tables", "after about 10 s")
    text, check = server._survey_time_left(isolated_home, params, 1, 3600, 5.0, 3596)
    assert "The job stops at its time limit of 3600 s before that" in text and check == "after about 4 s"
    # At its tables with no known total: the tables are being written all the same.
    survey.save_position(isolated_home, params, "table", 0, None, None, None)
    assert server._survey_time_left(isolated_home, params, 1, 3600, 5.0, 3000) == (
        "a few seconds left, for writing the tables", "after about 10 s")
    # In the roster, the estimate made at the start with the searches of the 50 targets left (600 s)
    # and 200 star-sectors (5000 s); for a job not running yet, with all 100 searches. Both against
    # the 200 s left.
    survey.save_position(isolated_home, params, "roster", 50, 100, 51, None)
    for running, started, searches in ((True, 5.0, "50 archive searches left"), (False, None, "100 archive searches")):
        text, check = server._survey_time_left(isolated_home, params, 1, 7200, started, 7000, running)
        assert text.startswith(f"about 12 s for each of the {searches}, ")
        assert "The job stops at its time limit of 7200 s before that" in text and check == "after about 3 minutes"
    # Without named sectors: 10 of 300 searches left take 2 minutes, not the 60 minutes of all 300,
    # and the detections still come on top.
    every = survey.prepare([f"TIC {i}" for i in range(1, 301)], 120, None, 0)["params"]
    survey.save_position(isolated_home, every, "roster", 290, 300, 291, None)
    text, check = server._survey_time_left(isolated_home, every, 1, 7200, 5.0, 0)
    assert text.startswith("about 12 s for each of the 10 archive searches left, ")
    assert ". The archive searches left take about 2 minutes. How many star-sectors there are is not known before " \
           "the searches, and their detections, about 25 s each, come on top." in text
    assert check == "after about 2 minutes"
    # The job's parameters cannot be read: the check is at the time left before the limit.
    text, check = server._survey_time_left(isolated_home, None, 1, 3600, 5.0, 3000)
    assert text.startswith("about 12 s for each star's archive search") and check == "after about 10 minutes"


@pytest.mark.anyio
async def test_a_job_that_stopped_before_it_wrote_a_position_shows_no_earlier_jobs_progress(
        isolated_home, monkeypatch):
    params = survey.prepare(["TIC 101", "TIC 102"], 120, [11, 12], 0)["params"]
    monkeypatch.setattr(survey, "_job", [5.0])  # the earlier job's start stamp
    survey.save_position(isolated_home, params, "pairs", 1, 4, 101, 12)
    for job, started in (("a" * 16, 5.0), ("b" * 16, 7.0)):
        _job_folder(isolated_home, job, params, {"state": "failed", "finished_at": 1.0, "started_at": 1.0,
                                                 "started_mono": started, "error": {
                                                     "code": "unexpected", "stage": "params", "class": "ImportError"}})
    texts = await _get_job_texts(("a" * 16, "b" * 16))
    assert "1 of 4 star-sectors done. It stopped at TIC 101, sector 12." in texts["a" * 16]
    assert "star-sectors done" not in texts["b" * 16] and "stopped at" not in texts["b" * 16]


@pytest.mark.anyio
async def test_a_stopped_survey_that_cannot_help_by_running_again_does_not_offer_it(isolated_home):
    params = survey.prepare(["TIC 108"], 120, None, 0)["params"]
    _job_folder(isolated_home, "a" * 16, params, {"state": "failed", "finished_at": 1.0, "error": {
        "code": "survey_too_many_pairs", "stage": "survey roster", "class": None}})
    text = (await _get_job_texts(("a" * 16,)))["a" * 16]
    assert executor.ERROR_TEMPLATES["survey_too_many_pairs"] in text and "Calling survey_flares again" not in text


def test_the_run_time_gives_each_part_and_compares_the_total_with_the_time_limit(monkeypatch):
    monkeypatch.setenv("FLARE_MCP_QPP_SEEDS_DEFAULT", "5")
    named = survey.prepare(["TIC 1", "Star A", "TIC 3"], 20, [1, 2], 2)["params"]
    # Three searches (36 s), six star-sectors (150 s) and up to twelve tests of 9.5 s on 8 workers (114 s).
    text, check = server._run_time(survey.TASK, named, 8, 3600)
    assert text == ("about 12 s for each of the 3 archive searches, about 25 s for each star-sector whose detection is "
                    "not stored yet and about 9.5 s for each QPP test, up to 2 per star-sector, a rough estimate; a "
                    "star-sector whose work is stored takes about a second. For the 6 star-sectors asked for, at most "
                    "about 5 minutes")
    assert check == "after about 5 minutes"
    text, check = server._run_time(survey.TASK, named, 8, 120)
    assert text.endswith("at most about 5 minutes. The job stops at its time limit of 120 s before that, and calling "
                         "survey_flares again with the same arguments continues with what is done")
    assert check == "after about 2 minutes"
    text, _ = server._run_time(survey.TASK, named, 1, 30)  # a test of 35 s on one worker
    assert text.endswith(". One detection or QPP test alone takes longer than this job's time limit of 30 s, so the "
                         "limit (FLARE_MCP_JOB_TIME_LIMIT_S) is too short on this machine")
    # One named sector and TIC ids only: no search; a thousand of them take hours.
    one = survey.prepare([f"TIC {i}" for i in range(1, 1001)], 120, [5], 0)["params"]
    text, check = server._run_time(survey.TASK, one, 8, 3600)
    assert text.startswith("no archive search (one sector is named and every target is a TIC id), about 25 s for each")
    assert "For the 1000 star-sectors asked for, at most about 6.9 hours. The job stops at its time limit" in text
    assert check == "after about 60 minutes"
    # Without named sectors only the searches are known in advance.
    every = survey.prepare([f"TIC {i}" for i in range(1, 301)], 120, None, 0)["params"]
    text, check = server._run_time(survey.TASK, every, 8, 7200)
    assert text.endswith(". The archive searches take about 60 minutes. How many star-sectors there are is not known "
                         "before the searches, and their detections, about 25 s each, come on top. A job that reaches "
                         "its time limit of 7200 s stops, and calling survey_flares again with the same arguments "
                         "continues with what is done") and check == "after about 60 minutes"
    text, _ = server._run_time(survey.TASK, survey.prepare(["Star A"], 120, [5], 0)["params"], 8, 3600)
    assert text.startswith("about 12 s for the name lookup, ")
    text, check = server._run_time(survey.TASK, None, 8, 3600)
    assert text.startswith("about 12 s for each star's archive search") and check == "after about 60 minutes"


@pytest.mark.anyio
async def test_a_timed_out_survey_says_to_call_again_and_the_next_call_finishes_from_the_record(
    template, worker_home, isolated_home, tmp_path, monkeypatch
):
    """The job id survey.prepare gives, and a record with two finished star-sectors made by survey.run
    in this process until it stopped at the third."""
    rf.copy_pairs(template, isolated_home, (101, 102))
    arguments = {"targets": ["TIC 101", "TIC 102", "TIC 103"], "cadence": 120, "sectors": [rf.SECTOR]}
    prepared = survey.prepare(arguments["targets"], 120, [rf.SECTOR], 0)
    params, job_id = prepared["params"], prepared["job_id"]

    class Stop(Exception):
        pass

    def stopped(detection, folder, real=flares.run):
        if detection["tic_id"] == 103:  # not stored: the job stops there
            raise Stop
        return real(detection, folder)

    # The status its worker would have written in the job folder before the task started.
    running = _running_status()
    with pytest.MonkeyPatch.context() as mp:
        rf.install(mp)
        mp.setattr(flares, "run", stopped)
        (tmp_path / "job").mkdir()
        (tmp_path / "job" / "status.json").write_text(json.dumps(running))
        with pytest.raises(Stop):
            survey.run(params, tmp_path / "job")
    finished = [json.loads(line) for line in store.read_lines(store.survey_dir(isolated_home, params["survey_run_id"])
                                                               / "rows.jsonl")]
    assert [(row["tic_id"], row["status"]) for row in finished] == [(101, "measured"), (102, "measured")]
    timed_out = {**running, "state": "timed_out", "finished_at": 1.0, "by": "worker"}
    _job_folder(isolated_home, job_id, params, timed_out)
    assert rf.calls(isolated_home) == []  # the two stored detections needed no archive call

    async with Client(server.mcp) as client:
        stopped_text = (await client.call_tool("get_job", {"job_id": job_id})).content[0].text
        assert stopped_text == (
            f"Job {job_id} timed out: {server._STOPPED['timed_out']} 2 of 3 star-sectors done. It stopped at TIC 103, "
            "sector 11. Calling survey_flares again with the same arguments starts it again, and it goes on from what "
            f"is done. The full log is jobs/{job_id}/log.txt in the flare-mcp data folder.")
        (tmp_path / "release").touch()
        reply = await client.call_tool("survey_flares", arguments)
        assert not reply.is_error and reply.structured_content["job_id"] == job_id, reply.content[0].text
        assert _wait(isolated_home, job_id).state == "done"
        done = await client.call_tool("get_job", {"job_id": job_id})
    data = done.structured_content
    assert [(s["tic_id"], s["status"]) for s in _rows(data, "stars")] == [
        (101, "measured"), (102, "measured"), (103, "measured")]
    # Only the third star-sector was worked on: the finished ones came from the record.
    assert rf.calls(isolated_home) == [f"product 103 {rf.SECTOR}", f"build_detection 103 {rf.SECTOR}"]


# ---- the rendered replies at their largest, from stored surveys built directly ----


def _largest(home, tmp_path, monkeypatch):
    """The stored result of the largest survey (test_survey.made_up_survey): 1000 names of 40
    characters, 10000 star-sectors, 20 QPP tests in each measured one, every kind of warning."""
    monkeypatch.setenv("FLARE_MCP_MAX_SURVEY_QPP_FLARES", "20")
    params, record, rows = made_up_survey(home, 20)
    build = tmp_path / "build"
    build.mkdir()
    result = survey.build_tables(build, params, record, rows, "2026-12-01T12:00:00+00:00", *OLD_ANSWERS)
    assert survey.valid_result(result, params["survey_run_id"])
    return result


def _check(reply, text):
    sizes = _sizes(reply, text)
    assert max(sizes) <= REPLY_MAX, sizes
    return sizes


def test_the_largest_survey_gives_a_small_reply_with_rows_dropped_from_the_stars_first(
    isolated_home, tmp_path, monkeypatch
):
    result = _largest(isolated_home, tmp_path, monkeypatch)
    assert len(result["warnings"]) == 10 and len(result["stars"]) == 20 and len(result["qpp_candidates"]) == 10
    reply, text = server._survey_reply(result, "e" * 16)
    print("largest", _check(reply, text))
    stars, candidates = _rows(reply, "stars"), _rows(reply, "qpp_candidates")
    assert 1 <= len(stars) < 20 and len(candidates) == 10  # the stars go first
    # One more star row would not fit; the rows shown are the first, whole and in order.
    longer = server._survey_compact(result, "e" * 16, len(stars) + 1, 10)
    assert max(len(server._survey_text(longer)), len(json.dumps(longer))) > REPLY_MAX
    assert [s["target"] for s in stars] == [s["target"] for s in result["stars"][: len(stars)]]
    for row, full in zip(stars, result["stars"]):
        assert row["flares_per_day"] == float(f"{full['flares_per_day']:.4g}")
        assert {k: v for k, v in row.items() if k not in ("observing_days", "flares_per_day")} == {
            k: v for k, v in full.items() if k not in ("observing_days", "flares_per_day")}
    assert [(c["tic_id"], c["sector"], c["flare"]) for c in candidates] == [
        (c["tic_id"], c["sector"], c["flare"]) for c in result["qpp_candidates"]]
    hidden = 999 - len(stars)
    assert reply["not_shown"] == {"stars": hidden, "qpp_candidates": result["not_shown"]["qpp_candidates"]}
    rid = result["provenance"]["run_id"]
    assert f"Not shown here: {hidden} stars; runs/{rid}/survey_stars.csv has every star." in text
    assert all(f"Warning: {w}" in text for w in result["warnings"])
    assert reply["declaration"] == procedure.SHORT_DECLARATION
    assert all(f"  {name}: {short}" in text for name, short in procedure.SHORT_DECLARATION.items())
    assert reply["files"]["names"] == ["survey.csv", "survey_stars.csv", "survey_qpp.csv", "provenance.json",
                                       "result.json"]
    assert f'QPP candidates (test_qpp verdict "{qpp_procedure.CANDIDATE}")' in text


def test_a_survey_at_its_text_limits_still_fits_with_no_rows_left(isolated_home, tmp_path, monkeypatch):
    """The longest summary, warnings, sectors text and versions survey.valid_result accepts, with every
    kind of warning: the fixed parts alone fit, and every row is dropped, never cut."""
    result = _largest(isolated_home, tmp_path, monkeypatch)
    rid = result["provenance"]["run_id"]
    result["summary"] += "x" * (survey.SUMMARY_MAX - len(result["summary"]))
    result["warnings"] += ["x"] * (survey.WARNINGS_MAX - len(result["warnings"]))
    room = survey.WARNINGS_TOTAL_MAX - sum(map(len, result["warnings"]))
    for i, warning in enumerate(result["warnings"]):
        added = min(room, survey.WARNING_MAX - len(warning))
        result["warnings"][i], room = warning + "x" * added, room - added
    assert room == 0 and len(result["warnings"]) == survey.WARNINGS_MAX
    # A double quote and a backslash are written as two characters in JSON.
    result["provenance"]["sectors"] = '"\\' * (survey.SECTORS_TEXT_MAX // 2)
    result["provenance"]["flare_mcp_version"] = '"' * 100
    for entry in result["provenance"]["libraries"].values():
        entry.update({key: "\\" * 200 for key in entry if key in ("version", "commit")})
    assert survey.valid_result(result, rid)
    empty = server._survey_compact(result, "e" * 16, 0, 0)
    print("no rows, at the limits", _check(empty, server._survey_text(empty)))
    reply, text = server._survey_reply(result, "e" * 16)
    print("at the limits", _check(reply, text))
    assert all(f"Warning: {w}" in text for w in result["warnings"])
    # Each row shown is whole: every column there.
    for table in ("stars", "qpp_candidates"):
        assert all(len(row) == len(reply[table]["columns"]) for row in reply[table]["rows"])


def test_the_short_declaration_is_short_and_says_what_a_reader_must_not_miss():
    short = procedure.SHORT_DECLARATION
    assert len(json.dumps(short)) <= procedure.SHORT_DECLARATION_MAX
    text = " ".join(short.values())
    for said in ("not corrected for missed flares", "not comparable between stars", "rank_flare_rates",
                 f"{procedure.SHORT_CADENCES} cadences or fewer", procedure.QPP_SELECTION, qpp_procedure.CANDIDATE,
                 "not an occurrence rate", "false-alarm rate was not measured", "true when it was made",
                 "provenance.json"):
        assert said in text, said
    assert procedure.short_declaration(False) == {k: v for k, v in short.items() if k not in procedure.SHORT_QPP_KEYS}
    assert procedure.short_declaration(True) == short
