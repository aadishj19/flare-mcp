"""detect_flares and get_job through the MCP SDK's in-memory client. Jobs run in real worker
processes; only the archive search and the download inside them are faked."""

import base64
import dataclasses
import json
import sys
import threading
import time
from pathlib import Path

import pytest
from mcp import Client
from mcp.shared.exceptions import MCPError
from mcp_types.jsonrpc import INVALID_PARAMS

from flare_mcp import executor, server, store
from flare_mcp.tasks import flares, observations

FAKE_WORKER = str(Path(__file__).with_name("fake_archive_worker.py"))
ARGS = {"target": "TIC 5", "sector": 3, "cadence": 120}
MANY_FLARES = {"target": "TIC 5", "sector": 7, "cadence": 120}  # twelve flares in the fake archive
REPLY_LIMIT = 6000


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture(autouse=True)
def generous_inline_wait(isolated_home, monkeypatch):
    """detect_flares returns the finished result only when the job ends within the inline wait.
    The default 20 s is too short on a loaded machine, so the tests that expect a result get
    300 s; a test about the wait itself sets its own value, which replaces this one."""
    monkeypatch.setenv("FLARE_MCP_INLINE_WAIT_S", "300")


@pytest.fixture
def fake_worker(monkeypatch):
    def install(delay_s=0.0):
        monkeypatch.setattr(server, "EXECUTOR", executor.LocalExecutor([sys.executable, FAKE_WORKER, str(delay_s)]))

    install()
    return install


async def collect(client, job_id, timeout=300):
    ends = time.monotonic() + timeout
    while time.monotonic() < ends:
        result = await client.call_tool("get_job", {"job_id": job_id})
        if result.structured_content["state"] not in ("starting", "running"):
            return result
        time.sleep(0.3)
    raise AssertionError("job did not finish")


@pytest.mark.anyio
async def test_detect_flares_returns_a_compact_result_and_reuses_it(fake_worker, isolated_home):
    async with Client(server.mcp) as client:
        first = await client.call_tool("detect_flares", MANY_FLARES)
        assert not first.is_error
        data = first.structured_content
        assert data["state"] == "done" and data["job_id"]
        assert set(data) == {
            "summary", "top_flares", "derived_by_flare_mcp", "warnings", "notes", "files", "provenance", "job_id",
            "state",
        }
        table = data["top_flares"]
        assert len(table["rows"]) == 10
        assert table["columns"][-3:] == ["tpeak", "peak_snr", "n_cadences"]
        assert "total_n_valid_data_points" in table["columns"]  # every AltaiPony column
        text = first.content[0].text
        assert text.splitlines()[0] == data["summary"]
        # Small replies: the long record stays in provenance.json.
        assert len(text) < REPLY_LIMIT
        assert len(json.dumps(data)) < REPLY_LIMIT
        for bulky in ("defaults_in_effect", "custom_detrending", "cadences_out", "celerite2", "scipy"):
            assert bulky not in text and bulky not in json.dumps(data)
        record = json.loads((isolated_home / data["provenance"]["full_record"]).read_text())
        assert all("defaults_in_effect" in step for step in record["steps"])
        assert "celerite2" in record["libraries"] and record["derived_by_flare_mcp"]["peak_snr"]["expression"]
        # ...but the declaration that three numbers are flare-mcp's own stays in the reply.
        assert f"* {server.DERIVED_LINE}: tpeak = " in text
        assert all(v.startswith(server.DERIVED_LINE) for v in data["derived_by_flare_mcp"].values())
        for values in table["rows"]:
            row = dict(zip(table["columns"], values))
            assert f"ED {row['ed_rec']:.4g}" in text and f"S/N* {row['peak_snr']:.3g}" in text
        assert "Call: lightkurve.read(quality_bitmask=17087, flux_column='pdcsap_flux')" in text
        assert data["provenance"]["run_id"] in text and data["provenance"]["data_checksum"] in text
        # The chat gets the screen-size preview; the publishable files are listed.
        image = first.content[1]
        preview = isolated_home / f"runs/{data['provenance']['run_id']}/overview_preview.png"
        assert image.type == "image" and base64.b64decode(image.data) == preview.read_bytes()
        assert data["files"]["folder"] == f"runs/{data['provenance']['run_id']}/"
        assert {"overview.pdf", "overview.png"} <= set(data["files"]["names"])
        assert "The publishable figures are the PDF and PNG files" in text

        again = await client.call_tool("detect_flares", MANY_FLARES)
        assert again.structured_content["job_id"] is None  # the stored run, no job at all
        assert again.structured_content["provenance"] == data["provenance"]

        done = await client.call_tool("get_job", {"job_id": data["job_id"]})
        assert done.structured_content["provenance"] == data["provenance"]
    assert str(isolated_home) not in json.dumps(data) + text


@pytest.mark.anyio
async def test_a_missing_preview_still_gives_a_valid_result(fake_worker, isolated_home):
    async with Client(server.mcp) as client:
        first = await client.call_tool("detect_flares", ARGS)
        rid = first.structured_content["provenance"]["run_id"]
        preview = isolated_home / f"runs/{rid}/overview_preview.png"
        preview.write_bytes(b"not a png")  # unreadable: no image, still a result
        reply = await client.call_tool("detect_flares", ARGS)
        assert not reply.is_error and [c.type for c in reply.content] == ["text"]
        assert "overview.png" in reply.content[0].text  # the paths are still given
        preview.unlink()  # missing: the run is recomputed and the preview is back
        again = await client.call_tool("detect_flares", ARGS)
        assert [c.type for c in again.content] == ["text", "image"]


@pytest.mark.anyio
async def test_a_slow_job_returns_its_id_and_get_job_collects_it(fake_worker, isolated_home, monkeypatch):
    fake_worker(delay_s=2)
    monkeypatch.setenv("FLARE_MCP_INLINE_WAIT_S", "0.5")
    async with Client(server.mcp) as client:
        started = time.monotonic()
        reply = await client.call_tool("detect_flares", ARGS)
        assert time.monotonic() - started < 5
        assert not reply.is_error
        data = reply.structured_content
        assert data["state"] in ("starting", "running")
        text = reply.content[0].text
        assert server.NO_POLLING in text and server.TYPICAL_RUN_TIME in text
        assert f"get_job(job_id='{data['job_id']}')" in text
        # Asking again finds the same job.
        assert (await client.call_tool("detect_flares", ARGS)).structured_content["job_id"] == data["job_id"]
        running = await client.call_tool("get_job", {"job_id": data["job_id"]})
        if running.structured_content["state"] in ("starting", "running"):
            assert server.NO_POLLING in running.content[0].text
            assert len(running.content[0].text) < 1000
        done = await collect(client, data["job_id"])
        assert done.structured_content["state"] == "done"
        assert len(done.structured_content["top_flares"]["rows"]) == 3
    jobs =[p for p in (isolated_home / "jobs").iterdir() if p.name != ".lock"]
    assert [p.name for p in jobs] == [data["job_id"]]


@pytest.mark.anyio
async def test_the_name_match_warning_comes_with_every_answer_about_the_job(fake_worker, monkeypatch):
    fake_worker(delay_s=1)
    monkeypatch.setenv("FLARE_MCP_INLINE_WAIT_S", "0")
    monkeypatch.setattr(observations, "resolve_tic", lambda name: 5)
    warning = observations.position_match_warning("AU Mic", 5)
    async with Client(server.mcp) as client:
        first = await client.call_tool("detect_flares", {**ARGS, "target": "AU Mic"})
        assert first.structured_content["warnings"] == [warning]
        done = await collect(client, first.structured_content["job_id"])
        assert done.structured_content["warnings"][0] == warning
        by_tic = await client.call_tool("detect_flares", ARGS)  # same run, no name, no warning
        assert warning not in by_tic.structured_content["warnings"]


@pytest.mark.anyio
async def test_a_failed_job_reaches_the_client_with_its_reason(fake_worker, isolated_home):
    async with Client(server.mcp) as client:
        reply = await client.call_tool("detect_flares", {**ARGS, "sector": 99})
        assert reply.is_error
        text = reply.content[0].text
        assert "failed: MAST lists no SPOC 120 s light curve of TIC 5 in sector 99." in text
        assert "Calling detect_flares again with the same arguments starts it again." in text


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({**ARGS, "n1": 1}, "n1 must be between 2 and 10, got 1"),
        ({**ARGS, "n3": 31}, "n3 must be between 2 and 30, got 31"),
        ({**ARGS, "cadence": 20, "n2": 3}, "n2 cannot be set at 20 s cadence"),
        ({**ARGS, "cadence": 60}, "cadence must be 20 or 120 (seconds), got 60"),
        ({**ARGS, "method": "stella"}, "method must be one of altaipony, got 'stella'"),
        ({**ARGS, "target": "../etc"}, "looks like a file path and is not shown"),
    ],
)
async def test_bad_arguments_are_tool_errors(fake_worker, isolated_home, arguments, message):
    async with Client(server.mcp) as client:
        reply = await client.call_tool("detect_flares", arguments)
    assert reply.is_error
    assert message in reply.content[0].text
    assert not (isolated_home / "jobs").exists()


@pytest.mark.anyio
async def test_strict_integers(fake_worker, isolated_home):
    async with Client(server.mcp) as client:
        for bad in ({**ARGS, "sector": True}, {**ARGS, "sector": "3"}, {**ARGS, "cadence": 120.5}):
            assert (await client.call_tool("detect_flares", bad)).is_error
    assert not (isolated_home / "jobs").exists()


@pytest.mark.anyio
async def test_limits_are_tool_errors_that_name_the_setting(fake_worker, isolated_home, monkeypatch):
    isolated_home.mkdir()
    (isolated_home / "big").write_bytes(b"x" * 20_000_000)
    monkeypatch.setenv("FLARE_MCP_MAX_DISK_GB", "0.01")  # the lowest the setting allows
    async with Client(server.mcp) as client:
        reply = await client.call_tool("detect_flares", ARGS)
    assert reply.is_error and "FLARE_MCP_MAX_DISK_GB" in reply.content[0].text

    monkeypatch.delenv("FLARE_MCP_MAX_DISK_GB")
    monkeypatch.setenv("FLARE_MCP_MAX_JOBS", "1")
    write_job(isolated_home, "aaaaaaaaaaaaaaaa", running_status())
    async with Client(server.mcp) as client:
        reply = await client.call_tool("detect_flares", ARGS)
    assert reply.is_error
    assert "1 job is already running, which is the limit set by FLARE_MCP_MAX_JOBS." in reply.content[0].text


@pytest.mark.anyio
async def test_an_internal_bug_is_not_passed_off_as_a_user_error(fake_worker, monkeypatch):
    def buggy(*args):
        raise KeyError("cadence")

    monkeypatch.setattr(flares, "prepare", buggy)
    caught = []
    original = server.ToolError

    class SpyToolError(original):
        def __init__(self, *args):
            caught.append(args)
            super().__init__(*args)

    monkeypatch.setattr(server, "ToolError", SpyToolError)
    async with Client(server.mcp) as client:
        result = await client.call_tool("detect_flares", ARGS)
    assert result.is_error
    assert caught == []


# ---- deadlines ----


def _short_deadline(monkeypatch, seconds):
    real = server.load_config()
    monkeypatch.setattr(server, "load_config", lambda: dataclasses.replace(real, archive_timeout_s=seconds))


@pytest.mark.anyio
async def test_a_slow_name_lookup_never_starts_a_job_after_the_deadline(fake_worker, isolated_home, monkeypatch):
    _short_deadline(monkeypatch, 0.3)

    def slow(name):
        time.sleep(1.0)
        return 5

    monkeypatch.setattr(observations, "resolve_tic", slow)
    async with Client(server.mcp) as client:
        reply = await client.call_tool("detect_flares", {**ARGS, "target": "AU Mic"})
    assert reply.is_error and "no job was started" in reply.content[0].text
    time.sleep(1.5)  # the abandoned lookup has now returned
    assert not (isolated_home / "jobs").exists()


@pytest.mark.anyio
async def test_a_submission_stuck_on_the_lock_never_starts_a_job_after_the_deadline(fake_worker, isolated_home, monkeypatch):
    _short_deadline(monkeypatch, 0.5)
    held, release = threading.Event(), threading.Event()

    def hold():
        with store.file_lock(store.jobs_root(isolated_home) / ".lock"):
            held.set()
            release.wait(10)

    holder = threading.Thread(target=hold)
    holder.start()
    held.wait(5)
    try:
        async with Client(server.mcp) as client:
            reply = await client.call_tool("detect_flares", ARGS)
    finally:
        release.set()
        holder.join()
    assert reply.is_error and "no job was started" in reply.content[0].text
    time.sleep(1.0)  # the abandoned submission has now got the lock
    assert [p.name for p in store.jobs_root(isolated_home).iterdir()] == [".lock"]


@pytest.mark.anyio
async def test_the_inline_wait_counts_from_when_the_tool_was_called(fake_worker, monkeypatch):
    fake_worker(delay_s=10)
    monkeypatch.setenv("FLARE_MCP_INLINE_WAIT_S", "4")

    def slow(name):
        time.sleep(3.0)
        return 5

    monkeypatch.setattr(observations, "resolve_tic", slow)
    async with Client(server.mcp) as client:
        started = time.monotonic()
        reply = await client.call_tool("detect_flares", {**ARGS, "target": "AU Mic"})
        elapsed = time.monotonic() - started
    assert reply.structured_content["state"] in ("starting", "running")
    # 4 s from the call (at most 4.5 s with the 0.5 s poll), not 3 s of lookup plus 4 s: the
    # bound sits 1.25 s from either answer.
    assert elapsed < 5.75


class _SlowLaunch(executor.LocalExecutor):
    """Claims, then takes longer than the deadline to start the worker."""

    def launch(self, task, folder):
        time.sleep(3.0)
        super().launch(task, folder)


@pytest.mark.anyio
async def test_a_claimed_job_is_never_abandoned_by_the_deadline(isolated_home, monkeypatch):
    monkeypatch.setattr(server, "EXECUTOR", _SlowLaunch([sys.executable, FAKE_WORKER, "0"]))
    monkeypatch.setenv("FLARE_MCP_INLINE_WAIT_S", "0")
    _short_deadline(monkeypatch, 2.0)  # long enough to reach the claim on a slow machine
    async with Client(server.mcp) as client:
        reply = await client.call_tool("detect_flares", ARGS)
    assert not reply.is_error, reply.content[0].text
    job_id = reply.structured_content["job_id"]
    assert job_id and (isolated_home / "jobs" / job_id).is_dir()
    async with Client(server.mcp) as client:
        assert (await collect(client, job_id)).structured_content["state"] == "done"


# ---- concurrency, sizes and edge cases ----


@pytest.mark.anyio
async def test_a_name_request_and_a_tic_request_compute_the_run_once(fake_worker, isolated_home, monkeypatch):
    import anyio

    monkeypatch.setenv("FLARE_MCP_INLINE_WAIT_S", "0")
    monkeypatch.setattr(observations, "resolve_tic", lambda name: 5)
    warning = observations.position_match_warning("AU Mic", 5)
    replies = {}
    async with Client(server.mcp) as client:

        async def ask(key, target):
            replies[key] = await client.call_tool("detect_flares", {**ARGS, "target": target})

        async with anyio.create_task_group() as group:
            group.start_soon(ask, "name", "AU Mic")
            group.start_soon(ask, "tic", "TIC 5")
        ids = {key: reply.structured_content["job_id"] for key, reply in replies.items()}
        assert ids["name"] != ids["tic"]  # two jobs...
        done = {key: await collect(client, job) for key, job in ids.items()}
    assert (isolated_home / "detections.txt").read_text().splitlines() == ["1"]  # ...one detection
    assert done["name"].structured_content["provenance"] == done["tic"].structured_content["provenance"]
    assert warning in done["name"].structured_content["warnings"]
    assert warning not in done["tic"].structured_content["warnings"]


@pytest.mark.anyio
async def test_the_busiest_reply_stays_small(fake_worker, monkeypatch):
    monkeypatch.setattr(observations, "resolve_tic", lambda name: 5)
    async with Client(server.mcp) as client:
        reply = await client.call_tool("detect_flares", {"target": "AU Mic", "sector": 8, "cadence": 20})
    data, text = reply.structured_content, reply.content[0].text
    assert data["state"] == "done", text
    assert data["warnings"][0] == observations.position_match_warning("AU Mic", 5)
    assert data["notes"]  # the N2 note at 20 s
    short = next(w for w in data["warnings"] if "cadences or fewer" in w)
    assert " more)" in short  # more than ten short detections: ten listed, the rest counted
    assert len(text) < REPLY_LIMIT and len(json.dumps(data)) < REPLY_LIMIT, (len(text), len(json.dumps(data)))


@pytest.mark.anyio
async def test_a_quiet_light_curve_keeps_the_columns_and_the_declaration(fake_worker):
    async with Client(server.mcp) as client:
        reply = await client.call_tool("detect_flares", {**ARGS, "sector": 9})
    data, text = reply.structured_content, reply.content[0].text
    assert data["top_flares"]["rows"] == []
    assert data["top_flares"]["columns"][:3] == ["flare", "istart", "istop"]
    assert data["top_flares"]["columns"][-3:] == ["tpeak", "peak_snr", "n_cadences"]
    assert f"* {server.DERIVED_LINE}: tpeak = " in text
    assert "AltaiPony found 0 flares" in text


@pytest.mark.anyio
async def test_a_failed_name_request_keeps_the_name_warning(fake_worker, monkeypatch):
    monkeypatch.setattr(observations, "resolve_tic", lambda name: 5)
    async with Client(server.mcp) as client:
        reply = await client.call_tool("detect_flares", {**ARGS, "target": "AU Mic", "sector": 99})
    assert reply.is_error
    assert "MAST lists no SPOC 120 s light curve of TIC 5 in sector 99." in reply.content[0].text
    assert observations.position_match_warning("AU Mic", 5) in reply.content[0].text


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("tool", "arguments"),
    [
        ("detect_flares", {**ARGS, "sector": "/home/someone/x"}),
        ("detect_flares", {**ARGS, "cadence": "/home/someone/x"}),
        ("detect_flares", {**ARGS, "n1": "/home/someone/x"}),
        ("detect_flares", {**ARGS, "target": ["/home/someone/x"]}),
        ("get_job", {"job_id": {"path": "/home/someone/x"}}),
        ("find_observations", {"target": {"path": "/home/someone/x"}}),
    ],
)
async def test_wrongly_typed_input_is_never_echoed(fake_worker, isolated_home, tool, arguments):
    async with Client(server.mcp) as client:
        reply = await client.call_tool(tool, arguments)
    assert reply.is_error
    assert "someone" not in reply.content[0].text and "input_value" not in reply.content[0].text
    assert not (isolated_home / "jobs").exists()


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("tool", "arguments", "says"),
    [
        ("find_observations", {"note": "/home/someone/x"}, "target is required."),
        ("detect_flares", {"target": "/home/someone/x", "cadence": 120}, "sector is required."),
        ("detect_flares", {"target": "/home/someone/x"}, "cadence is required. sector is required."),
        ("test_qpp", {"run_id": "/home/someone/x"}, "flare is required."),
        ("estimate_completeness", {"rounds": "/home/someone/x"}, "run_id is required."),
        ("rank_flare_rates", {"targets": ["/home/someone/x"], "cadence": 120}, "min_ed is required."),
        ("get_job", {"note": "/home/someone/x"}, "job_id is required."),
    ],
)
async def test_a_missing_argument_is_named_without_echoing_the_others(fake_worker, isolated_home, tool, arguments,
                                                                      says):
    async with Client(server.mcp) as client:
        reply = await client.call_tool(tool, arguments)
    assert reply.is_error
    assert "someone" not in reply.content[0].text and "input_value" not in reply.content[0].text
    assert reply.content[0].text == f"{tool}: {says}"
    assert not (isolated_home / "jobs").exists()


@pytest.mark.anyio
async def test_an_unknown_tool_name_is_not_echoed():
    async with Client(server.mcp) as client:
        reply = await client.call_tool("/home/someone/x", {})
    assert reply.is_error
    assert "someone" not in reply.content[0].text
    assert "There is no tool with that name." in reply.content[0].text


@pytest.mark.anyio
async def test_a_setting_changed_to_a_path_is_not_echoed(monkeypatch):
    monkeypatch.setenv("FLARE_MCP_MAX_JOBS", "/home/someone/x")
    async with Client(server.mcp) as client:
        reply = await client.call_tool("get_job", {"job_id": "0" * 16})
    assert reply.is_error
    assert "FLARE_MCP_MAX_JOBS" in reply.content[0].text
    assert "someone" not in reply.content[0].text


@pytest.mark.anyio
@pytest.mark.parametrize("mode", ["auto", "legacy"])
async def test_a_resource_read_is_refused_without_echoing_the_uri(mode):
    async with Client(server.mcp, mode=mode) as client:
        with pytest.raises(MCPError) as caught:
            await client.read_resource("file:///home/someone/x")
    assert (caught.value.code, caught.value.message) == (INVALID_PARAMS, "This server has no resources.")
    assert caught.value.data is None


@pytest.mark.anyio
@pytest.mark.parametrize("mode", ["auto", "legacy"])
async def test_a_prompt_request_is_refused_without_echoing_the_name(mode):
    async with Client(server.mcp, mode=mode) as client:
        with pytest.raises(MCPError) as caught:
            await client.get_prompt("/home/someone/x")
    assert (caught.value.code, caught.value.message) == (INVALID_PARAMS, "This server has no prompts.")
    assert caught.value.data is None


@pytest.mark.anyio
async def test_the_published_input_schema_keeps_the_types():
    async with Client(server.mcp) as client:
        tools = {t.name: t.input_schema["properties"] for t in (await client.list_tools()).tools}
    assert tools["detect_flares"]["sector"]["type"] == "integer"
    assert tools["detect_flares"]["target"]["type"] == "string"
    assert tools["detect_flares"]["n1"]["anyOf"] == [{"type": "integer"}, {"type": "null"}]
    assert tools["get_job"]["job_id"]["type"] == "string"
    assert tools["find_observations"]["target"]["type"] == "string"


# ---- get_job for every state, from crafted job folders ----


def params_for(sector=3):
    return flares.prepare("TIC 5", sector, 120, "altaipony", None, None, None)["params"]


def write_job(home, job_id, status, log=b"", params=None):
    folder = store.job_dir(home, job_id)
    folder.mkdir(parents=True)
    store.write_atomic(folder / "status.json", status)
    store.write_atomic(folder / "params.json", {"task": "detect_flares", "params": params or params_for()})
    (folder / "log.txt").write_bytes(log)
    return folder


def running_status(**changes):
    import os

    me = os.getpid()
    return {
        "state": "running",
        "pid": me,
        "proc_start": executor.process_start(me),
        "started_at": time.time(),
        "started_mono": time.monotonic(),
        "time_limit_s": 100,
        **changes,
    }


@pytest.mark.anyio
async def test_get_job_reports_every_state_without_log_text(isolated_home):
    now, mono = time.time(), time.monotonic()
    log = b'Traceback\n  File "/home/someone/code/x.py", line 3\nValueError: boom (C:\\Users\\someone\\x)\n'
    no_product = {"code": "no_product", "stage": "search", "class": None}
    crash = {"code": "unexpected", "stage": "FlareLightCurve.detrend", "class": "ValueError"}
    write_job(isolated_home, "1" * 16, {"state": "starting", "submitted_at": now, "submitted_mono": mono,
                                        "time_limit_s": 100})
    write_job(isolated_home, "2" * 16, running_status())
    write_job(isolated_home, "3" * 16, {"state": "failed", "finished_at": now, "error": no_product}, log)
    write_job(isolated_home, "4" * 16, {**running_status(), "state": "timed_out", "finished_at": now, "by": "worker"})
    write_job(isolated_home, "5" * 16, running_status(pid=2**31 - 1))
    write_job(isolated_home, "6" * 16, {"state": "done", "finished_at": now})  # no run behind it
    write_job(isolated_home, "8" * 16, {"state": "failed", "finished_at": now, "error": crash}, log)
    expected = {
        "1": ("starting", None),
        "2": ("running", None),
        "3": ("failed", "MAST lists no SPOC 120 s light curve of TIC 5 in sector 3."),
        "4": ("timed_out", "reached its time limit, set by FLARE_MCP_JOB_TIME_LIMIT_S"),
        "5": ("dead", "stopped without recording a result"),
        "6": ("done", "its stored result is no longer available"),
        "8": ("failed", "unexpected error (ValueError) at stage FlareLightCurve.detrend"),
    }
    async with Client(server.mcp) as client:
        for digit, (state, reason) in expected.items():
            reply = await client.call_tool("get_job", {"job_id": digit * 16})
            assert not reply.is_error
            data, text = reply.structured_content, reply.content[0].text
            assert data["state"] == state, digit
            if reason:
                assert reason in text
            assert "boom" not in text + json.dumps(data) and "someone" not in text + json.dumps(data)
        crashed = (await client.call_tool("get_job", {"job_id": "8" * 16})).structured_content
        assert (crashed["stage"], crashed["error_class"], crashed["log_file"]) == (
            "FlareLightCurve.detrend",
            "ValueError",
            f"jobs/{'8' * 16}/log.txt",
        )
        unknown = await client.call_tool("get_job", {"job_id": "7" * 16})
        assert unknown.is_error and "There is no job with id 7777777777777777" in unknown.content[0].text
        for bad in ("ABCDEF0123456789", "1" * 17):
            reply = await client.call_tool("get_job", {"job_id": bad})
            assert reply.is_error and "job_id must be 16 lowercase hex characters" in reply.content[0].text
        pasted = await client.call_tool("get_job", {"job_id": "/home/someone/.flare-mcp/jobs/x"})
        assert pasted.is_error and "someone" not in pasted.content[0].text


@pytest.mark.anyio
async def test_get_job_returns_the_run_not_the_job_folder_copy(fake_worker, isolated_home):
    async with Client(server.mcp) as client:
        done = await client.call_tool("detect_flares", ARGS)
        job_id = done.structured_content["job_id"]
        folder = store.job_dir(isolated_home, job_id)
        # The time limit fired after the run was placed but before the status was written.
        status = json.loads((folder / "status.json").read_text())
        store.write_atomic(folder / "status.json", {**status, "state": "timed_out", "by": "worker"})
        again = await client.call_tool("get_job", {"job_id": job_id})
        assert again.structured_content["state"] == "done"
        assert again.structured_content["top_flares"] == done.structured_content["top_flares"]
        # The job folder's own copy is never what is served.
        (folder / "result.json").write_text('{"summary": "forged"}')
        assert "forged" not in (await client.call_tool("get_job", {"job_id": job_id})).content[0].text
        # A run whose files are gone is no longer served, and the reply says how to get it back.
        store.write_atomic(folder / "status.json", status)
        run = store.run_dir(isolated_home, done.structured_content["provenance"]["run_id"])
        (run / "flares.csv").unlink()
        gone = await client.call_tool("get_job", {"job_id": job_id})
        assert gone.structured_content["result_available"] is False
        assert "Calling detect_flares again with the same arguments computes it again." in gone.content[0].text
        recomputed = await client.call_tool("detect_flares", ARGS)
        assert recomputed.structured_content["state"] == "done"
        assert (run / "flares.csv").exists()
