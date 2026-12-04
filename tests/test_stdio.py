"""Run the real stdio transport in a child process. No network is needed."""

import json
import os
import subprocess
import sys
import threading
import time

import pytest

# A throwaway server: the real flare_mcp.server with find_observations replaced by a stub.
STUB_SERVER = '''
import os, sys, time
from flare_mcp import server
from flare_mcp.tasks import observations

def stub(target):
    if sys.argv[1] == "noisy":
        print("NOISE flushed print", flush=True)
        print("NOISE unflushed print without newline", end="")
        os.write(1, b"NOISE raw write to fd 1\\n")
    else:
        time.sleep(1.5)
    return {
        "summary": "stub", "observations": [], "files": [], "warnings": [],
        "provenance": {"target": target, "tic_id": 5, "searched_at": "now",
                       "lightkurve_version": "0", "from_cache": False, "flare_mcp_version": "0"},
    }

def logged_exit(code):
    sys.stderr.write("EXIT PATH: os._exit\\n")
    sys.stderr.flush()
    real_exit(code)

real_exit = server.os._exit
server.os._exit = logged_exit
observations.find_observations = stub
server.main()
sys.stderr.write("EXIT PATH: normal return\\n")
'''

# A server whose archive call outlives a tiny deadline and then prints.
STUCK_SERVER = '''
import dataclasses, sys, time
from flare_mcp import server
from flare_mcp.tasks import observations

real_config = server.load_config()
server.load_config = lambda: dataclasses.replace(real_config, archive_timeout_s=0.2)

def stuck(target):
    time.sleep(float(sys.argv[1]))
    print("LATE NOISE from a call the server gave up on", flush=True)
    return {}

observations.find_observations = stuck
server.main()
'''


def _start(home, args=("-m", "flare_mcp.server"), extra_env=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith("FLARE_MCP_")}
    env.update({"FLARE_MCP_HOME": str(home), **(extra_env or {})})
    proc = subprocess.Popen(
        [sys.executable, *args],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        text=True,
    )
    proc.watchdog = threading.Timer(60, proc.kill)  # a hung server fails the test instead of hanging it
    proc.watchdog.start()
    return proc


def _stop(proc):
    """Cancel the watchdog, so the test run does not wait for it, and make sure the child is gone."""
    proc.watchdog.cancel()
    proc.kill()
    proc.wait()


def _start_stub(tmp_path, mode, source=STUB_SERVER):
    script = tmp_path / "stub_server.py"
    script.write_text(source)
    return _start(tmp_path / "home", args=(str(script), mode))


def _send(proc, message):
    proc.stdin.write(json.dumps({"jsonrpc": "2.0", **message}) + "\n")
    proc.stdin.flush()


def _reply(proc, lines):
    line = proc.stdout.readline()
    lines.append(line)
    return json.loads(line)


def _initialize(proc, lines):
    _send(
        proc,
        {
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2025-11-25", "capabilities": {}, "clientInfo": {"name": "t", "version": "0"}},
        },
    )
    init = _reply(proc, lines)
    _send(proc, {"method": "notifications/initialized"})
    return init


def _finish(proc, lines):
    """Close the server's input, collect everything it still writes, and check it exits cleanly."""
    proc.stdin.close()
    lines.extend(proc.stdout.readlines())
    assert proc.wait(timeout=20) == 0


def _assert_all_json_rpc(lines):
    for line in lines:
        if line.strip():
            assert json.loads(line)["jsonrpc"] == "2.0", line


def _call(proc, request_id, target="TIC 5"):
    params = {"name": "find_observations", "arguments": {"target": target}}
    _send(proc, {"id": request_id, "method": "tools/call", "params": params})


def test_stdout_carries_only_json_rpc(isolated_home):
    proc = _start(isolated_home)
    lines: list[str] = []
    try:
        init = _initialize(proc, lines)
        assert init["result"]["serverInfo"]["name"] == "flare-mcp"
        assert init["result"]["serverInfo"]["version"]
        _send(proc, {"id": 2, "method": "tools/list"})
        tools = [t["name"] for t in _reply(proc, lines)["result"]["tools"]]
        assert tools == [
            "find_observations", "detect_flares", "test_qpp", "estimate_completeness", "rank_flare_rates",
            "survey_flares", "get_job",
        ]
        _call(proc, 3, target="../x")
        call = _reply(proc, lines)
        assert call["result"]["isError"] is True
        assert "is not accepted" in call["result"]["content"][0]["text"]
        _finish(proc, lines)
    finally:
        _stop(proc)
    _assert_all_json_rpc(lines)


def test_printing_inside_a_tool_never_reaches_the_protocol_stream(tmp_path):
    proc = _start_stub(tmp_path, "noisy")
    lines: list[str] = []
    try:
        _initialize(proc, lines)
        _call(proc, 2)
        assert _reply(proc, lines)["result"]["isError"] is False
        _finish(proc, lines)
        err = proc.stderr.read()
    finally:
        _stop(proc)
    _assert_all_json_rpc(lines)
    for noise in ("NOISE flushed print", "NOISE unflushed print without newline", "NOISE raw write to fd 1"):
        assert noise in err


def test_a_slow_tool_does_not_block_other_requests(tmp_path):
    proc = _start_stub(tmp_path, "slow")
    lines: list[str] = []
    try:
        _initialize(proc, lines)
        _call(proc, 2)
        _send(proc, {"id": 3, "method": "ping"})
        first, second = _reply(proc, lines), _reply(proc, lines)
        _finish(proc, lines)
    finally:
        _stop(proc)
    assert (first["id"], second["id"]) == (3, 2)


def test_without_a_stuck_call_the_server_returns_normally(tmp_path):
    proc = _start_stub(tmp_path, "slow")
    lines: list[str] = []
    try:
        _initialize(proc, lines)
        _call(proc, 2)
        assert _reply(proc, lines)["result"]["isError"] is False
        _finish(proc, lines)
        err = proc.stderr.read()
    finally:
        _stop(proc)
    assert "EXIT PATH: normal return" in err
    assert "EXIT PATH: os._exit" not in err


@pytest.mark.parametrize(
    "stub_sleep_s",
    [
        "6",  # outlives everything: the process must not wait for it
        "1.0",  # wakes after serving has ended, within the shutdown grace: its print must not reach stdout
    ],
)
def test_a_stuck_archive_call_neither_holds_the_process_nor_writes_to_stdout(tmp_path, stub_sleep_s):
    proc = _start_stub(tmp_path, stub_sleep_s, source=STUCK_SERVER)  # the deadline is 0.2 s
    lines: list[str] = []
    try:
        _initialize(proc, lines)
        _call(proc, 2)
        reply = _reply(proc, lines)
        assert reply["result"]["isError"] is True
        assert "did not answer within 0.2 s" in reply["result"]["content"][0]["text"]
        proc.stdin.close()
        try:
            proc.wait(timeout=3)
            exited_promptly = True
        except subprocess.TimeoutExpired:
            exited_promptly = False
            proc.wait(timeout=20)  # let the stuck call finish, to see where its print lands
        lines.extend(proc.stdout.readlines())
    finally:
        _stop(proc)
    junk = [line for line in lines if line.strip() and not line.startswith('{"jsonrpc"')]
    assert (exited_promptly, junk) == (True, [])
    assert proc.returncode == 0


# The real server, with jobs run by the real worker in which only MAST is faked.
JOB_SERVER = """
import sys
from flare_mcp import executor, server
server.EXECUTOR = executor.LocalExecutor([sys.executable, {worker!r}, sys.argv[1]])
server.main()
"""
DETECT = {"name": "detect_flares", "arguments": {"target": "TIC 5", "sector": 3, "cadence": 120}}


def _start_job_server(tmp_path, home, delay_s):
    from pathlib import Path

    script = tmp_path / "job_server.py"
    worker = str(Path(__file__).with_name("fake_archive_worker.py"))
    script.write_text(JOB_SERVER.format(worker=worker))
    env = {k: v for k, v in os.environ.items() if not k.startswith("FLARE_MCP_")}
    env.update({"FLARE_MCP_HOME": str(home), "FLARE_MCP_INLINE_WAIT_S": "1"})
    proc = subprocess.Popen(
        [sys.executable, str(script), str(delay_s)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        env=env,
        text=True,
        start_new_session=True,  # its own process group, which the test kills like a client would
    )
    proc.watchdog = threading.Timer(90, proc.kill)
    proc.watchdog.start()
    return proc


def _get_job_until_done(proc, lines, job_id, first_id):
    for request_id in range(first_id, first_id + 200):
        _send(proc, {"id": request_id, "method": "tools/call", "params": {"name": "get_job", "arguments": {"job_id": job_id}}})
        reply = _reply(proc, lines)["result"]
        if reply["structuredContent"]["state"] not in ("starting", "running"):
            return reply
        time.sleep(0.3)
    raise AssertionError("job did not finish")


def test_a_detect_job_outlives_the_inline_wait_and_get_job_collects_it(tmp_path, isolated_home):
    proc = _start_job_server(tmp_path, isolated_home, delay_s=3)
    lines: list[str] = []
    try:
        _initialize(proc, lines)
        _send(proc, {"id": 2, "method": "tools/call", "params": DETECT})
        first = _reply(proc, lines)["result"]
        assert first["isError"] is False
        job_id = first["structuredContent"]["job_id"]
        assert first["structuredContent"]["state"] in ("starting", "running")
        assert f"get_job(job_id='{job_id}')" in first["content"][0]["text"]
        assert "Do not call get_job in a loop" in first["content"][0]["text"]
        done = _get_job_until_done(proc, lines, job_id, 3)
        assert done["structuredContent"]["state"] == "done"
        assert len(done["structuredContent"]["top_flares"]["rows"]) == 3
        assert [c["type"] for c in done["content"]] == ["text", "image"]
        _finish(proc, lines)
    finally:
        _stop(proc)
    _assert_all_json_rpc(lines)


def test_a_job_survives_its_client_and_a_new_server_finds_it(tmp_path, isolated_home):
    import signal

    proc = _start_job_server(tmp_path, isolated_home, delay_s=3)
    lines: list[str] = []
    try:
        _initialize(proc, lines)
        _send(proc, {"id": 2, "method": "tools/call", "params": DETECT})
        job_id = _reply(proc, lines)["result"]["structuredContent"]["job_id"]
        # The client goes away and takes the server's whole process group with it.
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(timeout=10)
    finally:
        _stop(proc)

    proc = _start_job_server(tmp_path, isolated_home, delay_s=0)
    lines = []
    try:
        _initialize(proc, lines)
        done = _get_job_until_done(proc, lines, job_id, 2)
        assert done["structuredContent"]["state"] == "done"
        # The same request now finds the stored run, without a job.
        _send(proc, {"id": 500, "method": "tools/call", "params": DETECT})
        again = _reply(proc, lines)["result"]["structuredContent"]
        assert (again["state"], again["job_id"]) == ("done", None)
        assert again["provenance"] == done["structuredContent"]["provenance"]
        _finish(proc, lines)
    finally:
        _stop(proc)
    _assert_all_json_rpc(lines)
    workers = (isolated_home / "jobs" / job_id / "log.txt").read_text()
    assert "Traceback" not in workers


def test_bad_setting_stops_the_server_at_startup(isolated_home):
    proc = _start(isolated_home, extra_env={"FLARE_MCP_MAX_JOBS": "lots"})
    try:
        out, err = proc.communicate(timeout=20)
    finally:
        _stop(proc)
    assert proc.returncode != 0
    assert out == ""
    assert "FLARE_MCP_MAX_JOBS must be a whole number" in err
