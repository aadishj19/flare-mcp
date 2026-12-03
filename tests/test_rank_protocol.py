"""rank_flare_rates through the MCP SDK's in-memory client, with real worker processes seeded with
the calibrated pair runs of rank_fixtures.py (so the worker builds nothing), and the rendered
replies checked on constructed results at their largest."""

import base64
import json
import math
import os
import sys
import time
from pathlib import Path

import pytest
from mcp import Client

import rank_fixtures as rf
from flare_mcp import __version__, executor, provenance, server, store
from flare_mcp import rank_procedure as procedure
from flare_mcp.config import load_config
from flare_mcp.provenance import library_versions
from flare_mcp.tasks import flares, rank

FAKE_WORKER = str(Path(__file__).with_name("fake_archive_worker.py"))
REPLY_LIMIT = 6000
DAY = 86400.0
SEARCHED = "2026-12-01T10:00:00+00:00"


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
    rf.settings(mp)


@pytest.fixture(scope="module")
def template(tmp_path_factory):
    """A data folder holding the pair runs of TIC 101 (passes the test) and TIC 103 (under 50%
    recovery) in sector 11, made in this process through rank.run."""
    base = tmp_path_factory.mktemp("rank-protocol")
    home = base / "flare-mcp-home"
    with pytest.MonkeyPatch.context() as mp:
        _environment(mp, home, base / "user")
        mp.setenv("MPLCONFIGDIR", os.environ["MPLCONFIGDIR"])
        rf.install(mp)
        mp.setattr(flares, "MAX_CLOSEUPS", 0)
        (base / "job").mkdir()
        rank.run(rank.prepare(["TIC 101", "TIC 103"], rf.CADENCE, rf.MIN_ED, [rf.SECTOR])["params"], base / "job")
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
    user = tmp_path / "user"
    _environment(monkeypatch, isolated_home, user)
    monkeypatch.setenv("FAKE_WORKER_RANK", "1")
    monkeypatch.setenv("FAKE_WORKER_HOLD", str(tmp_path / "release"))
    monkeypatch.setattr(server, "EXECUTOR", executor.LocalExecutor([sys.executable, FAKE_WORKER, "0"]))
    return user


def _wait(home, job_id, timeout=900):  # generous: a slow CI runner must not fail the test
    ends = time.monotonic() + timeout
    while time.monotonic() < ends:
        view = executor.read_job(home, job_id)
        if view is not None and view.state not in executor.LIVE:
            return view
        time.sleep(0.2)
    raise AssertionError(f"job {job_id} did not finish")


def _sizes(reply):
    return len(reply.content[0].text), len(json.dumps(reply.structured_content))


@pytest.mark.anyio
async def test_rank_flare_rates_answers_with_a_job_and_get_job_collects_the_ranking(
    template, worker_home, isolated_home, tmp_path
):
    rf.copy_pairs(template, isolated_home, (101, 103))
    arguments = {"targets": ["TIC 101", "Star B"], "cadence": 120, "min_ed": rf.MIN_ED, "sectors": [rf.SECTOR]}
    async with Client(server.mcp) as client:
        reply = await client.call_tool("rank_flare_rates", arguments)
        assert not reply.is_error, reply.content[0].text
        data, text = reply.structured_content, reply.content[0].text
        job_id = data["job_id"]
        assert data["state"] in executor.LIVE, text  # held: the worker has not started on the ranking
        assert server.NO_POLLING in text and f"get_job(job_id='{job_id}')" in text
        # 25 s + 10 rounds of 6 s, one at a time, + 20 s is 105 s a star-sector; 210 s for two.
        assert ("Typical run time: about 2 minutes for each star-sector whose runs are not stored yet, a rough "
                "estimate (the detection, then 10 rounds of the injection test, 1 at a time); one whose runs are "
                "stored takes seconds. For the 2 star-sectors asked for, at most about 4 minutes. Check once after "
                "about 4 minutes") in text
        assert "star-sectors done" not in text  # no checkpoint yet
        (tmp_path / "release").touch()
        view = _wait(isolated_home, job_id)
        assert view.state == "done", view

        done = await client.call_tool("get_job", {"job_id": job_id})
        data, text = done.structured_content, done.content[0].text
        assert not done.is_error and data["state"] == "done" and data["job_id"] == job_id, text
        days = rf.unflagged_cadences(101) * rf.CADENCE / DAY
        rate = rf.counted_flares(101) / days
        ranked = [dict(zip(data["ranked"]["columns"], row)) for row in data["ranked"]["rows"]]
        assert [(r["tic_id"], r["rank"], r["target"]) for r in ranked] == [(101, 1, "TIC 101")]
        assert ranked[0]["rate_per_day"] == float(f"{rate:.4g}") and ranked[0]["flares_above"] == 4
        assert ranked[0]["observing_days"] == float(f"{days:.4g}") and ranked[0]["sectors_used/total"] == "1/1"
        assert ranked[0]["overlaps_next"] is False  # the last ranked star
        assert f"\n1. TIC 101: {float(f'{rate:.4g}'):g} [" in text and "\nStar B (TIC 103): 2 in " in text
        others = [dict(zip(data["not_comparable"]["columns"], row)) for row in data["not_comparable"]["rows"]]
        assert others == [{"target": "Star B", "tic_id": 103, "flares_above": rf.counted_flares(103),
                           "observing_days": float(f"{rf.unflagged_cadences(103) * rf.CADENCE / DAY:.4g}"),
                           "reason": procedure.UNDER}]
        assert data["pairs"] == {"total": 2, "measured": 2, "cannot": 0, "passing": 1}
        assert data["not_shown"]["ranked"] == data["not_shown"]["not_comparable"] == 0
        assert "Not shown here" not in text
        assert data["procedure"] == procedure.SHORT and data["caveat"] == procedure.CAVEAT
        assert procedure.CAVEAT in text and text.splitlines()[0] == data["summary"]
        assert all(label in text for label in procedure.LABELS.values())
        assert data["warnings"][0].startswith("One name was matched to a TIC id by position only")
        assert data["provenance"]["sectors"] == "11" and data["provenance"]["rounds"] == rf.ROUNDS
        assert ("Detection: FlareLightCurve.detrend(gp_bin_factor=10), FlareLightCurve.find_flares(N1=3, N2=2, N3=2, "
                "max_window=None, minsep=3).") in text
        assert max(_sizes(done)) < REPLY_LIMIT, _sizes(done)
        assert "defaults_in_effect" not in json.dumps(data) and "pair_runs" not in data
        image = done.content[1]
        preview = isolated_home / data["files"]["folder"] / "ranking_preview.png"
        assert image.type == "image" and base64.b64decode(image.data) == preview.read_bytes()
        print(text)  # the reply as the client sees it, for reading with -s

        again = await client.call_tool("rank_flare_rates", arguments)
        assert again.structured_content["job_id"] is None  # the stored ranking
        assert again.structured_content["ranked"] == data["ranked"]
    assert [c for c in rf.calls(isolated_home) if c.startswith("build_")] == []  # the seeded runs were used
    assert str(isolated_home) not in json.dumps(data) + text
    assert sorted(p.name for p in worker_home.iterdir()) == []


@pytest.mark.anyio
async def test_rank_flare_rates_refusals_are_tool_errors(isolated_home):
    async with Client(server.mcp) as client:
        for arguments, message in (
            ({"targets": [f"TIC {i}" for i in range(1, 22)]}, "targets must hold 1 to 20 stars, got 21"),
            ({"targets": ["TIC 05", "tic5"]}, "targets name 'TIC 5' twice. Give each star once."),
            ({"min_ed": 0}, "min_ed must be between 0.001 and 1e+06 seconds, got 0"),
            ({"min_ed": True}, "min_ed must be a number of seconds, got True"),
            ({"min_ed": "5"}, "min_ed must be a number of seconds, got '5'"),
            ({"targets": [f"TIC {i}" for i in range(1, 21)], "sectors": [1, 2, 3, 4]},
             "20 stars times 4 sectors are 80 star-sectors, more than the 60 one ranking may run"),
            ({"targets": ["/home/someone/x"]}, "looks like a file path and is not shown"),
            ({"min_ed": "/home/someone"}, "looks like a file path and is not shown"),
            ({"sectors": "/home/someone"}, "looks like a file path and is not shown"),
        ):
            reply = await client.call_tool("rank_flare_rates", {"targets": ["TIC 5"], "cadence": 120, "min_ed": 5.0,
                                                                **arguments})
            assert reply.is_error and message in reply.content[0].text, reply.content[0].text
            assert "someone" not in reply.content[0].text
    assert not (isolated_home / "jobs").exists()


# ---- progress and run time of jobs that are not done ----


def _job_folder(home, job_id, params, status, time_limit_s=3600):
    folder = home / "jobs" / job_id
    folder.mkdir(parents=True)
    (folder / "params.json").write_text(json.dumps({"task": rank.TASK, "params": params,
                                                    "time_limit_s": time_limit_s, "worker_processes": 1}))
    (folder / "status.json").write_text(json.dumps(status))


def _checkpoint(home, params, position):
    stars = [{"target": target, "tic_id": int(target.split()[1]), "status": "resolved",
              "sectors": [rf.SECTOR], "searched_at": SEARCHED, "skipped_rows": 0} for target in params["targets"]]
    saved = {"rank_run_id": params["rank_run_id"], "stars": stars, "cannot": [], "position": position}
    path = store.rank_checkpoint(home, params["rank_run_id"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(saved))
    assert rank.checkpoint_position(home, params) == position  # valid for the request


def _running_status():
    """A running job whose worker is this test process (its start time is None without /proc)."""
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
async def test_get_job_says_how_far_a_ranking_got_while_running_failed_or_timed_out(isolated_home, monkeypatch):
    rf.settings(monkeypatch)
    ran = {"started_at": 1.0, "started_mono": 1.0}  # what the worker records when it starts
    failed = {"state": "failed", "finished_at": 1.0, **ran,
              "error": {"code": "rank_archive", "stage": "download", "class": "ConnectionError"}}
    timed_out = {"state": "timed_out", "finished_at": 1.0, "time_limit_s": 3600, "by": "worker", **ran}
    two = rank.prepare(["TIC 101", "TIC 102"], 120, rf.MIN_ED, [rf.SECTOR])["params"]
    # Recorded time limit 150 s: one star-sector (105 s) fits, the two do not.
    _job_folder(isolated_home, "a" * 16, two, _running_status(), time_limit_s=150)
    _job_folder(isolated_home, "b" * 16, two, failed)
    _job_folder(isolated_home, "c" * 16, two, timed_out)
    _checkpoint(isolated_home, two, {"done": 1, "total": 2, "tic_id": 102, "sector": 11})
    texts = await _get_job_texts(("a" * 16, "b" * 16, "c" * 16))
    run = texts["a" * 16]
    assert run.startswith(f"Job {'a' * 16} is running, started ") and " s ago. 1 of 2 star-sectors done. " in run
    assert "stopped at" not in run
    assert ("For the 2 star-sectors asked for, at most about 4 minutes. That is more than this job's time limit "
            "of 150 s: the job may stop at the limit, and calling rank_flare_rates again with the same arguments "
            "continues with what is done. Check once after about 2 minutes") in run
    assert texts["b" * 16] == (
        f"Job {'b' * 16} failed: {executor.ERROR_TEMPLATES['rank_archive']} 1 of 2 star-sectors done. It stopped at "
        "TIC 102, sector 11. Calling rank_flare_rates again with the same arguments starts it again, and it goes "
        f"on from what is done. The full log is jobs/{'b' * 16}/log.txt in the flare-mcp data folder.")
    assert texts["c" * 16].startswith(f"Job {'c' * 16} timed out: {server._STOPPED['timed_out']} 1 of 2 "
                                      "star-sectors done. It stopped at TIC 102, sector 11. Calling")

    # A checkpoint that is not valid for the request gives no numbers.
    store.rank_checkpoint(isolated_home, two["rank_run_id"]).write_text('{"position": {"done": 5}}')
    assert server._rank_progress(isolated_home, two, True) == ""
    assert server._rank_progress(isolated_home, None, True) == ""


@pytest.mark.skipif(not Path("/proc/self/stat").is_file(), reason="tells a dead worker by its start time in /proc")
@pytest.mark.anyio
async def test_get_job_says_where_a_dead_ranking_stopped(isolated_home, monkeypatch):
    rf.settings(monkeypatch)
    running = _running_status()
    dead = {**running, "proc_start": running["proc_start"] + 1}  # this process, not the one that started then
    one = rank.prepare(["TIC 103"], 120, rf.MIN_ED, [rf.SECTOR])["params"]
    _job_folder(isolated_home, "d" * 16, one, dead)
    _checkpoint(isolated_home, one, {"done": 0, "total": None, "tic_id": 103, "sector": None})
    text = (await _get_job_texts(("d" * 16,)))["d" * 16]
    assert text.startswith(f"Job {'d' * 16} dead: {server._STOPPED['dead']} It stopped at TIC 103. Calling")
    assert "star-sectors done" not in text


@pytest.mark.anyio
async def test_a_job_whose_worker_has_not_run_shows_no_progress_of_an_earlier_job(isolated_home, monkeypatch):
    """The checkpoint keeps the position of the request's last job, and a job's worker resets it
    when it starts (rank.run). A new job that is still starting, or that stopped before its worker
    ran, must not show the earlier job's position as its own."""
    rf.settings(monkeypatch)
    two = rank.prepare(["TIC 101", "TIC 102"], 120, rf.MIN_ED, [rf.SECTOR])["params"]
    starting = {"state": "starting", "submitted_at": 1.0, "submitted_mono": time.monotonic(), "time_limit_s": 3600}
    never_ran = {"state": "failed", "finished_at": 1.0,
                 "error": {"code": "worker_start", "stage": "start", "class": "OSError"}}
    _job_folder(isolated_home, "a" * 16, two, starting)
    _job_folder(isolated_home, "b" * 16, two, never_ran)
    _checkpoint(isolated_home, two, {"done": 1, "total": 2, "tic_id": 102, "sector": 11})
    texts = await _get_job_texts(("a" * 16, "b" * 16))
    assert texts["a" * 16].startswith(f"Job {'a' * 16} is starting. ")
    for text in texts.values():
        assert "star-sectors done" not in text and "stopped at" not in text, text
    assert "Calling rank_flare_rates again with the same arguments starts it again" in texts["b" * 16]


@pytest.mark.anyio
async def test_a_stopped_ranking_that_cannot_help_by_running_again_does_not_offer_it(isolated_home):
    params = rank.prepare(["TIC 108"], 120, rf.MIN_ED, None)["params"]
    for job_id, code in (("a" * 16, "too_many_pairs"), ("b" * 16, "no_light_curves")):
        _job_folder(isolated_home, job_id, params, {"state": "failed", "finished_at": 1.0,
                                                    "error": {"code": code, "stage": "search", "class": None}})
    async with Client(server.mcp) as client:
        for job_id, code in (("a" * 16, "too_many_pairs"), ("b" * 16, "no_light_curves")):
            text = (await client.call_tool("get_job", {"job_id": job_id})).content[0].text
            assert executor.ERROR_TEMPLATES[code] in text and "Calling rank_flare_rates again" not in text, text
            if code == "no_light_curves":  # also when every row MAST returned had to be left out
                assert "MAST returned no usable TESS light curves for one of the stars." in text


def test_the_run_time_compares_one_star_sector_and_the_total_with_the_time_limit(monkeypatch):
    monkeypatch.setenv("FLARE_MCP_WORKER_PROCESSES", "8")
    params = {"targets": ["TIC 1", "TIC 2", "TIC 3"], "cadence": 20, "rounds": 48, "sectors": [1, 2]}
    # One star-sector at 20 s, 48 rounds, 4 at a time: 25 + 12 x 17 + 20 = 249 s; six of them 1494 s.
    text, check = server._run_time(rank.TASK, params, 4, 3600)
    assert text == ("about 4 minutes for each star-sector whose runs are not stored yet, a rough estimate (the "
                    "detection, then 48 rounds of the injection test, 4 at a time); one whose runs are stored takes "
                    "seconds. For the 6 star-sectors asked for, at most about 25 minutes")
    assert check == "after about 25 minutes"
    text, check = server._run_time(rank.TASK, params, 4, 600)
    # "may": star-sectors whose runs are stored take seconds, so the estimate is an upper one.
    assert text.endswith("at most about 25 minutes. That is more than this job's time limit of 600 s: the job may "
                         "stop at the limit, and calling rank_flare_rates again with the same arguments continues "
                         "with what is done") and check == "after about 10 minutes"
    text, _ = server._run_time(rank.TASK, params, 4, 200)
    assert text.endswith(". One star-sector alone takes longer than this job's time limit of 200 s, so the limit "
                         "(FLARE_MCP_JOB_TIME_LIMIT_S) is too short for this cadence on this machine")
    assert "the job may stop" not in text
    # Without named sectors there is no total; the time limit still holds for one star-sector.
    text, check = server._run_time(rank.TASK, {**params, "sectors": None}, 4, 600)
    assert "asked for" not in text and "time limit" not in text
    assert check == "after about 4 minutes for each star-sector"
    text, _ = server._run_time(rank.TASK, {**params, "sectors": None}, 4, 200)
    assert "is too short for this cadence on this machine" in text
    # Unreadable parameters: the default rounds over both cadences, with this server's workers.
    # 120 s: 25 + 6 x 6 + 20 = 81 s; 20 s: 25 + 6 x 17 + 20 = 147 s.
    text, _ = server._run_time(rank.TASK, None)
    assert text.startswith("about 1 to 2 minutes for each star-sector") and "48 rounds (the default)" in text
    assert "8 at a time" in text


# ---- the rendered replies at their largest, from constructed results ----


def _name(i, length=40):
    """A star name of exactly ``length`` characters, different for every i."""
    stem = f"Star {i:03d} "
    return stem + "x" * (length - len(stem))


def _sector_record(status, flares_above, cadences, matched=None):
    passing = status == procedure.PASSES
    injected = 17 if status != procedure.NOT_TESTED else 9
    matched = (12 if passing else 3) if matched is None else matched
    return {"status": status, "flares_total": flares_above + 1, "flares_above": flares_above,
            "flares_without_ed": 0, "cadences": cadences, "band_injected": injected, "band_matched": matched,
            "floors_tested_s": [1.0, 100.0], "ratios": [0.71234567, 0.53219876] if passing else []}


def _constructed(ranked, not_ranked, sectors, figures=True, min_ed=12.345678901234567, versions=None,
                 name_length=40, merged=True, failed_rounds=True):
    """A ranking shaped as rank.run writes it, that rank.valid_result accepts: ``ranked`` stars with
    passing sectors, then ``not_ranked`` stars under 50% recovery in every sector, all with names of
    ``name_length`` characters and 11-digit TIC ids, each measured in every one of ``sectors``. Its
    warnings are those rank.run writes: names matched by position, flares without ed_rec, archive
    rows left out, failed injection rounds, with ``merged`` targets merged into every star, and
    without ``figures`` the plot."""
    cadence, rounds = 120, 48
    count = ranked + not_ranked
    targets = [_name(i, name_length) for i in range(count)]
    tics = [10_000_000_000 + 7 * i for i in range(count)]
    params = rank.build_params(targets, cadence, min_ed, sectors, rounds)
    libraries = library_versions()
    version = __version__
    if versions is not None:
        for name, key in (("altaipony", "commit"), ("lightkurve", "version"), ("astropy", "version")):
            libraries.setdefault(name, {})[key] = versions
        version = versions[:100]
    rid = provenance.rank_run_id(**{k: v for k, v in params.items() if k != "rank_run_id"},
                                 libraries=libraries, project_version=version)
    stars, pair_runs = [], []
    for i, (target, tic) in enumerate(zip(targets, tics)):
        records = {}
        for j, sector in enumerate(sectors):
            if i < ranked:
                status = procedure.PASSES if j % 5 else procedure.UNDER  # one sector in five fails
            else:
                status = procedure.UNDER
            records[sector] = _sector_record(status, (3 * i + j) % 7, 7100 + 13 * i + j)
            pair_runs.append({"tic_id": tic, "sector": sector, "status": status, "detection_run_id": f"{i:08x}{j:08x}",
                              "completeness_run_id": f"{j:08x}{i:08x}", "data_checksum": "sha256:" + "f" * 64,
                              "flares_sha256": "e" * 64, "injections_sha256": "d" * 64})
        stars.append({**procedure.star_numbers(records, cadence), "tic_id": tic, "target": target})
    rows = [{c: star[c] for c in rank.RANKING_COLUMNS} for star in procedure.order(stars)]
    ranked_rows = [row for row in rows if row["comparable"]]
    passing = sum(row["sectors_used"] for row in rows)
    pairs = {"total": len(pair_runs), "measured": len(pair_runs), "cannot": 0, "passing": passing}
    checkpoint = {"stars": [{"target": t, "tic_id": tic, "status": "resolved", "skipped_rows": 3}
                            for t, tic in zip(targets, tics)]}
    first = {tic: {"skipped_rows": 3} for tic in tics}
    merged = [(f"Twin {t[5:]}", t, tic) for t, tic in zip(targets, tics)] if merged else []
    outcomes = [{"record": {"flares_without_ed": 2}, "failed_rounds": int(failed_rounds)}] * len(pair_runs)
    warnings = rank._warnings(checkpoint, merged, first, outcomes)
    if not figures:
        warnings.append("These plots could not be drawn, so they are missing from the files: the ranking plot.")
    names = [*rank.FILE_NAMES.values(), *(rank.FIGURE_FILES if figures else ())]
    result = {
        "summary": (
            f"rank_flare_rates on {count} stars at {cadence} s with min_ed {procedure.floor_text(min_ed)} s: "
            f"{len(ranked_rows)} ranked "
            f"and {count - len(ranked_rows)} not ranked. {pairs['total']} star-sectors, {pairs['measured']} measured, "
            f"{passing} passed the 50% recovery test. Ranking id {rid}."
        ),
        "min_ed_s": min_ed, "cadence_s": cadence, "rounds": rounds,
        "ranked": ranked_rows, "not_comparable": [row for row in rows if not row["comparable"]],
        "pairs": pairs, "pair_runs": pair_runs, "searched_at_oldest": SEARCHED, "archive_dependent": True,
        "declaration": procedure.DECLARATION, "caveat": procedure.CAVEAT, "warnings": warnings,
        "files": [f"runs/{rid}/{name}" for name in names],
        "provenance": {
            "run_id": rid, "targets": targets, "cadence_s": cadence, "min_ed_s": min_ed, "sectors": sectors,
            "rounds": rounds, "parameters": params["parameters"],
            "completeness_procedure": params["completeness_procedure"], "procedure": params["procedure"],
            "libraries": libraries, "flare_mcp_version": version, "declaration": procedure.DECLARATION,
            "steps": [rank._poisson_step()] if ranked_rows else [],
        },
    }
    assert rank.valid_result(result, rid)
    return result


def _render(result):
    return server._rank_reply(result, "e" * 16)


def _check_sizes(reply, text):
    sizes = (len(text), len(json.dumps(reply)))
    assert max(sizes) < REPLY_LIMIT, sizes
    assert "defaults_in_effect" not in json.dumps(reply) and "pair_runs" not in reply
    return sizes


def _rows(reply, table):
    return [dict(zip(reply[table]["columns"], row)) for row in reply[table]["rows"]]


# Every other sector from 1 to 599: 300 sectors, as many as 20 stars may have under the hard limit of
# the setting, written as ranges that do not fit the reply.
HUNDREDS = list(range(1, 600, 2))


def _first_rows_in_order(reply, result):
    """The rows shown are the first of the ranking, ranked stars first, and the rest are counted."""
    ranked, rest = _rows(reply, "ranked"), _rows(reply, "not_comparable")
    assert [r["tic_id"] for r in ranked] == [r["tic_id"] for r in result["ranked"][: len(ranked)]]
    assert [r["tic_id"] for r in rest] == [r["tic_id"] for r in result["not_comparable"][: len(rest)]]
    assert not rest or len(ranked) == len(result["ranked"])
    assert reply["not_shown"] == {"ranked": len(result["ranked"]) - len(ranked),
                                  "not_comparable": len(result["not_comparable"]) - len(rest),
                                  "file": f"runs/{result['provenance']['run_id']}/ranking.csv"}
    return ranked, rest


def test_twenty_stars_with_long_names_and_hundreds_of_sectors_give_a_small_reply():
    """Every warning a ranking writes, at its cap, 40-character names, 300 sectors and library versions
    of 200 characters: fewer rows are shown, so that both the text and the data stay small."""
    result = _constructed(20, 0, HUNDREDS, figures=False, versions="9" * 200)
    assert len(result["warnings"]) == rank.WARNINGS_MAX == 6
    assert all(len(w) <= rank.WARNING_MAX for w in result["warnings"])
    assert sum(" more" in w for w in result["warnings"]) == 2  # names and merged targets cut to their cap
    reply, text = _render(result)
    print("twenty stars", _check_sizes(reply, text))
    shown, _ = _first_rows_in_order(reply, result)
    # 20 do not fit with all of this (see the next test); 9 do, with all six kinds of warning.
    assert 9 <= len(shown) < 20
    hidden = 20 - len(shown)
    assert (f"Not shown here: {hidden} ranked and 0 not ranked; runs/{result['provenance']['run_id']}/ranking.csv "
            "has every star.") in text
    # One more row would not fit.
    longer = server._rank_compact(result, "e" * 16, len(shown) + 1)
    assert max(len(server._rank_text(longer)), len(json.dumps(longer))) >= server._RANK_REPLY_MAX
    for row, full in zip(shown, result["ranked"]):
        assert (row["rank"], row["target"], row["tic_id"]) == (full["rank"], full["target"], full["tic_id"])
        assert row["rate_per_day"] == float(f"{full['rate_per_day']:.4g}") != full["rate_per_day"]
        assert row["sectors_used/total"] == f"{full['sectors_used']}/300" and full["sectors_used"] == 240
        assert row["band_matched/injected"] == f"{full['band_matched']}/{full['band_injected']}"
    assert reply["provenance"]["sectors"] == "300 sectors from 1 to 599 (provenance.json lists them)"
    assert reply["provenance"]["lightkurve_version"] == "9" * 61 + "..."
    assert reply["pairs"]["total"] == 6000
    assert all(f"Warning: {w}" in text for w in result["warnings"])
    assert "Not ranked:" not in text and "the ranking plot" in text and "publishable" not in text


def test_twenty_stars_show_in_full_when_no_target_was_merged():
    """With the default 20 targets no target can be merged into another while 20 stars are listed. Then
    20 names of up to 25 characters, all matched by position, show in full, and 40-character ones
    nearly so. When injection rounds failed as well, that warning leaves room for 20 names of up to
    18 characters."""
    result = _constructed(20, 0, [11, 12, 13], figures=False, name_length=25, merged=False, failed_rounds=False)
    reply, text = _render(result)
    print("twenty stars, 25 characters", _check_sizes(reply, text))
    shown, _ = _first_rows_in_order(reply, result)
    assert len(shown) == 20 and "Not shown here" not in text
    assert f"1. {shown[0]['target']} (TIC {shown[0]['tic_id']}): " in text
    result = _constructed(20, 0, [11, 12, 13], figures=False, name_length=40, merged=False, failed_rounds=False)
    reply, text = _render(result)
    _check_sizes(reply, text)
    assert len(_first_rows_in_order(reply, result)[0]) >= 15
    for length, least in ((18, 20), (25, 18)):
        result = _constructed(20, 0, [11, 12, 13], figures=False, name_length=length, merged=False)
        reply, text = _render(result)
        _check_sizes(reply, text)
        assert len(_first_rows_in_order(reply, result)[0]) >= least, length


def test_raised_limits_show_the_ranked_stars_first_and_count_the_rest():
    result = _constructed(30, 30, [11, 12, 13, 27], name_length=12, merged=False)
    reply, text = _render(result)
    print("sixty stars", _check_sizes(reply, text))
    shown, rest = _first_rows_in_order(reply, result)
    assert (len(shown), rest) == (20, [])
    assert (f"Not shown here: 10 ranked and 30 not ranked; runs/{result['provenance']['run_id']}/ranking.csv has "
            "every star.") in text
    assert reply["provenance"]["sectors"] == "11-13, 27"
    result = _constructed(5, 30, [11, 12], name_length=12, merged=False)  # the first sector fails, the second passes
    reply, text = _render(result)
    _check_sizes(reply, text)
    shown, rest = _first_rows_in_order(reply, result)
    assert (len(shown), len(rest)) == (5, 15)
    # With all its warnings and 40-character names, 30 + 30 stars still give a small reply.
    result = _constructed(30, 30, [11, 12, 13, 27], figures=False, versions="9" * 200)
    reply, text = _render(result)
    print("sixty stars at the caps", _check_sizes(reply, text))
    assert len(_first_rows_in_order(reply, result)[0]) >= 10


def test_a_ranking_at_its_text_limits_still_gives_a_small_reply():
    """The longest summary and warnings rank.valid_result accepts, with the longest names and versions."""
    result = _constructed(20, 0, HUNDREDS, figures=False, versions="9" * 200)
    rid = result["provenance"]["run_id"]
    result["summary"] += "x" * (rank.SUMMARY_MAX - len(result["summary"]))
    room = rank.WARNINGS_TOTAL_MAX - sum(map(len, result["warnings"]))
    for i, warning in enumerate(result["warnings"]):
        added = min(room, rank.WARNING_MAX - len(warning))
        result["warnings"][i], room = warning + "x" * added, room - added
    assert room == 0 and rank.valid_result(result, rid)
    reply, text = _render(result)
    print("at the limits", _check_sizes(reply, text))
    shown, _ = _first_rows_in_order(reply, result)
    assert len(shown) >= 1 and all(f"Warning: {w}" in text for w in result["warnings"])


def test_a_ranking_without_a_ranked_star_lists_the_others():
    result = _constructed(0, 25, [11, 12], name_length=20, merged=False)
    assert result["ranked"] == [] and result["provenance"]["steps"] == []
    reply, text = _render(result)
    print("none ranked", _check_sizes(reply, text))
    assert reply["ranked"]["rows"] == [] and "Ranked, highest rate first" not in text
    shown, rest = _first_rows_in_order(reply, result)
    assert (len(shown), len(rest), reply["not_shown"]["not_comparable"]) == (0, 20, 5)
    assert all(row["reason"] == procedure.UNDER for row in rest)
    first = result["not_comparable"][0]
    days = float(f"{first['observing_days']:.4g}")
    star = f"{first['target']} (TIC {first['tic_id']})"
    assert f"\n{star}: {first['flares_above']} in {days:g} d; {procedure.UNDER}\n" in text
    # With 40-character names and every warning, still small.
    _check_sizes(*_render(_constructed(0, 25, [11, 12], figures=False, versions="9" * 200)))


def test_text_that_is_not_printable_ascii_is_refused_so_every_reply_stays_small():
    """JSON writes any other character as a 6 or 12 character escape, so a stored ranking with such
    text could give a reply over the limit; run() and validate_target only produce ASCII."""
    plain = _constructed(20, 0, [11, 12], figures=False)
    rid = plain["provenance"]["run_id"]
    plain["warnings"] = ["x" * rank.WARNING_MAX] * 3
    assert rank.valid_result(plain, rid)
    _check_sizes(*_render(plain))
    for text in ("é", "\U0001F600", "\x01"):
        for change in (lambda r: r.update(warnings=[text * rank.WARNING_MAX] * 3),
                       lambda r: r.update(summary=r["summary"][:-len(text)] + text),
                       lambda r: r["provenance"]["steps"][0].update(step=text)):
            other = json.loads(json.dumps(plain))
            change(other)
            assert not rank.valid_result(other, rid), repr(text)
    # A double quote or a backslash is printable ASCII but written as two characters in JSON: run()
    # writes neither into a summary or a warning.
    for text in ('"', "\\"):
        for change in (lambda r: r.update(warnings=[text * rank.WARNING_MAX] * 3),
                       lambda r: r.update(summary=r["summary"][:-1] + text)):
            other = json.loads(json.dumps(plain))
            change(other)
            assert not rank.valid_result(other, rid), repr(text)
    quoted = json.loads(json.dumps(plain))
    quoted["warnings"] = ['"' * rank.WARNING_MAX] * 3
    assert len(json.dumps(server._rank_compact(quoted, "e" * 16, 0))) > len(json.dumps(server._rank_compact(
        plain, "e" * 16, 0))) + 1700  # what a stored ranking with them would add to the reply


def test_impossible_numbers_are_refused():
    result = _constructed(1, 0, [11, 12])  # one ranked star, so its rank and the order do not move
    rid = result["provenance"]["run_id"]
    row = result["ranked"][0]
    assert len(result["ranked"]) == 1 and row["observing_days"] == pytest.approx(9.86, abs=0.01)
    for flares_above, high, accepted in ((10**8, None, True), (2**53 - 1, None, True),  # about 1e7 and 9e14 a day
                                         (10**8, rank.RATE_MAX * 1.01, False)):
        rate = flares_above / row["observing_days"]
        other = json.loads(json.dumps(result))
        other["ranked"][0].update(flares_above=flares_above, rate_per_day=rate, rate_low=rate * 0.99,
                                  rate_high=rate * 1.01 if high is None else high)
        assert rank.valid_result(other, rid) is accepted, flares_above
    other = json.loads(json.dumps(result))
    other["ranked"][0].update(band_matched=row["band_injected"] + 1)
    assert not rank.valid_result(other, rid)
    for ratio, accepted in ((rank.ED_RATIO_MAX, True), (rank.ED_RATIO_MAX * 1.01, False), (float("inf"), False)):
        other = json.loads(json.dumps(result))
        other["ranked"][0].update(ed_ratio_median=ratio)
        assert rank.valid_result(other, rid) is accepted, ratio
    # With the sectors named, every pair is one of them.
    assert [p["sector"] for p in result["pair_runs"]] == [11, 12] and result["provenance"]["sectors"] == [11, 12]
    other = json.loads(json.dumps(result))
    other["pair_runs"][1].update(sector=13)
    assert not rank.valid_result(other, rid)


def test_the_largest_numbers_run_can_compute_are_served():
    """The bounds on the rates and the ED ratio only keep the four significant digits of the reply
    finite (1.7977e308 rounds to inf): every number run() can compute is under them."""
    for bound in (rank.RATE_MAX, rank.ED_RATIO_MAX):
        assert math.isfinite(float(f"{bound:.4g}"))
    # An injection of 0.001 s measured as 1001 s, in a passing sector at min_ed 12.3 s.
    result = _constructed(1, 0, [11, 12])
    rid, min_ed = result["provenance"]["run_id"], result["min_ed_s"]
    band = [{"scored": "True", "ed_inj_s": "13.0", "recovered": "True", "det_ed_rec": "1.0"}] * 10
    tiny = {"scored": "True", "ed_inj_s": "0.001", "recovered": "True", "det_ed_rec": "1001.0"}
    record = procedure.sector_numbers([], [*band, tiny], 7100, min_ed)
    ratio = procedure.star_numbers({11: record}, 120)["ed_ratio_median"]
    assert ratio == 1001.0 / 0.001
    other = json.loads(json.dumps(result))
    other["ranked"][0].update(ed_ratio_median=ratio)
    assert rank.valid_result(other, rid)
    # The most flares a stored count may hold (_count), in one cadence of 20 s.
    star = procedure.star_numbers({1: {"status": procedure.PASSES, "flares_above": 2**53 - 1, "cadences": 1,
                                       "band_injected": 10, "band_matched": 10, "ratios": []}}, 20)
    assert 3e19 < star["rate_per_day"] <= star["rate_high"] <= rank.RATE_MAX


def test_a_pair_run_agrees_with_its_status_and_a_mismatch_rests_on_the_archive():
    result = _constructed(1, 0, [11, 12])
    rid = result["provenance"]["run_id"]
    assert [p["status"] for p in result["pair_runs"]] == [procedure.UNDER, procedure.PASSES]

    def status(name, test=True, detection=True, digest=True):
        """Pair 0 with the status ``name``, without its injection test, the digest of its injection
        table or its detection when asked. The pairs measured are those with a measured status."""
        def change(r):
            pair = r["pair_runs"][0]
            pair["status"] = name
            if name not in procedure.MEASURED_STATUSES:
                r["pairs"].update(measured=1, cannot=1)
            if not test:
                pair.update(completeness_run_id=None)
            if not (test and digest):
                pair.update(injections_sha256=None)
            if not detection:
                pair.update(detection_run_id=None, data_checksum=None, flares_sha256=None)
        return change

    def not_archive_dependent(change):
        def both(r):
            change(r)
            r["archive_dependent"] = False
        return both

    for change, accepted in (
        (not_archive_dependent(lambda r: None), True),  # named sectors of TIC ids, every pair measured
        # A mismatch that names its detection names the injection test whose table it read, without
        # that table's digest; one without its detection names neither.
        (status(rank.MISMATCH, digest=False), True),
        (status(rank.MISMATCH), False),
        (status(rank.MISMATCH, test=False), False),
        (status(rank.MISMATCH, test=False, detection=False), True),
        (status(rank.MISMATCH, digest=False, detection=False), False),
        # A mismatch rests on the archive, whatever the star's reason (here none: it is ranked).
        (not_archive_dependent(status(rank.MISMATCH, digest=False)), False),
        (status(procedure.UNDER, digest=False), False),  # measured without the digest of its table
        (status(rank.BASELINE, test=False), True),
        (status(rank.BASELINE), False),  # a "cannot" with an injection test
        (status(procedure.UNDER, test=False), False),  # measured without one
        (status(rank.SEVERAL, test=False, detection=False), True),
        (status(rank.NO_SCATTER, test=False, detection=False), False),  # comes with a detection
    ):
        other = json.loads(json.dumps(result))
        change(other)
        assert rank.valid_result(other, rid) is accepted


@pytest.mark.anyio
async def test_a_job_time_limit_that_is_not_a_plain_number_in_range_is_ignored(isolated_home):
    from flare_mcp.detectors import altaipony

    params = flares.build_params(5, 9, 120, altaipony.effective_parameters(120))["params"]
    folder = isolated_home / "jobs" / ("e" * 16)
    folder.mkdir(parents=True)
    (folder / "status.json").write_text(json.dumps(_running_status()))
    for value, read in ((10**400, None), (float("nan"), None), (-1, None), (0, None), (10**7, None), (True, None),
                        ("3600", None), (3600, 3600.0), (150.5, 150.5)):
        (folder / "params.json").write_text(json.dumps({"task": flares.TASK, "params": params,
                                                        "time_limit_s": value}))
        assert server._launch_time_limit(isolated_home, "e" * 16) == read, value
    (folder / "params.json").write_text(json.dumps({"task": flares.TASK, "params": params, "time_limit_s": 10**400}))
    async with Client(server.mcp) as client:
        reply = await client.call_tool("get_job", {"job_id": "e" * 16})
    assert not reply.is_error and reply.structured_content["state"] == "running", reply.content[0].text


@pytest.mark.anyio
async def test_the_tool_description_says_what_stops_a_ranking_and_what_makes_it_again():
    async with Client(server.mcp) as client:
        tools = {tool.name: tool for tool in (await client.list_tools()).tools}
    text = " ".join(tools["rank_flare_rates"].description.split())
    assert ("A star for which MAST returns no usable TESS light curve at all (none, or only rows left out because "
            "their sector, cadence or year was missing or not usable) is different: the job stops (no_light_curves)"
            ) in text
    assert 'listed for it as "no SPOC light curve at this cadence"' in text
    assert "the measured ED is usually lower than the injected ED" in text and "falls below" not in text
    assert ("(sectors left out, a name not resolved, a named sector without a light curve, a star-sector that could "
            "not be measured before its detection finished or whose stored files did not match) is made again") in text
    assert "then each star whose own archive search is that old is searched again" in text
    assert "given as a name" not in text


@pytest.mark.anyio
async def test_a_ranking_without_figures_is_shown_without_an_image(isolated_home):
    result = _constructed(2, 1, [11, 12], figures=False)
    shown = await server._finished_rank(load_config(), result, None)
    reply, text = shown.structured_content, shown.content[0].text
    print("no figures", _check_sizes(reply, text))
    assert [c.type for c in shown.content] == ["text"]
    assert reply["files"]["names"] == ["ranking.csv", "ranking_sectors.csv", "provenance.json", "result.json"]
    assert reply["job_id"] is None and "the ranking plot" in text and "publishable" not in text
    assert not os.path.exists(isolated_home)  # nothing was read or written in the data folder
