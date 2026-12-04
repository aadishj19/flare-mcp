"""test_qpp through the MCP SDK's in-memory client, with real worker processes. Only the archive
search and download of the detection run are faked; lightkurve and AFINO run for real."""

import base64
import json
import os
import signal
import sys
import time
from pathlib import Path

import pytest
from mcp import Client

from flare_mcp import executor, qpp_procedure, server

FAKE_WORKER = str(Path(__file__).with_name("fake_archive_worker.py"))
REPLY_LIMIT = 6000


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def worker_home(monkeypatch, tmp_path):
    """Real worker processes whose HOME is an empty folder, to see whether anything lands there."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(server, "EXECUTOR", executor.LocalExecutor([sys.executable, FAKE_WORKER, "0"]))
    return home


async def collect(client, job_id, timeout=900):  # generous: a slow CI runner must not fail the test
    ends = time.monotonic() + timeout
    while time.monotonic() < ends:
        reply = await client.call_tool("get_job", {"job_id": job_id})
        if reply.structured_content["state"] not in ("starting", "running"):
            return reply
        time.sleep(0.5)
    raise AssertionError("job did not finish")


async def detection_run(client):
    """The run id of the detection on sector 10 at 20 s, collected through get_job if it answered
    with a job (it does when it takes longer than the inline wait)."""
    reply = await client.call_tool("detect_flares", {"target": "TIC 5", "sector": 10, "cadence": 20})
    assert not reply.is_error, reply.content[0].text
    if reply.structured_content["state"] != "done":
        reply = await collect(client, reply.structured_content["job_id"])
    assert reply.structured_content["state"] == "done", reply.content[0].text
    return reply.structured_content["provenance"]["run_id"]


@pytest.mark.anyio
async def test_test_qpp_answers_with_a_job_and_get_job_collects_a_compact_result(worker_home, isolated_home):
    async with Client(server.mcp) as client:
        detection = await client.call_tool("detect_flares", {"target": "TIC 5", "sector": 10, "cadence": 20})
        run_id = detection.structured_content["provenance"]["run_id"]

        reply = await client.call_tool("test_qpp", {"run_id": run_id, "flare": 1, "seeds": 1})
        assert not reply.is_error, reply.content[0].text  # always a background job: it answers with a job id
        job_id = reply.structured_content["job_id"]
        text = reply.content[0].text
        assert reply.structured_content["state"] in ("starting", "running")
        assert server.NO_POLLING in text and "4 AFINO fits of about 1.5 s each" in text and "about 1 minute," in text
        assert f"get_job(job_id='{job_id}')" in text and "Calling test_qpp again" in text

        done = await collect(client, job_id)
        data, text = done.structured_content, done.content[0].text
        assert data["state"] == "done" and data["job_id"] == job_id
        assert data["verdict"] == qpp_procedure.CANDIDATE
        assert len(data["windows"]["rows"]) == 4
        assert data["procedure"] == qpp_procedure.SHORT and data["caveat"] == qpp_procedure.CAVEAT
        assert qpp_procedure.CAVEAT in text and "detected" not in text.lower()
        assert len(text) < REPLY_LIMIT and len(json.dumps(data)) < REPLY_LIMIT, (len(text), len(json.dumps(data)))
        assert "fits" not in data and "defaults_in_effect" not in json.dumps(data)
        image = done.content[1]
        preview = isolated_home / data["files"]["folder"] / "qpp_spectrum_window0_preview.png"
        assert image.type == "image" and base64.b64decode(image.data) == preview.read_bytes()

        again = await client.call_tool("test_qpp", {"run_id": run_id, "flare": 1, "seeds": 1})
        assert again.structured_content["job_id"] is None  # the stored result
        assert again.structured_content["windows"] == data["windows"]
    assert not (worker_home / "afino_repository").exists()
    assert not (worker_home / ".flare-mcp").exists()
    assert sorted(p.name for p in worker_home.iterdir()) == []


@pytest.mark.anyio
async def test_test_qpp_refusals_are_tool_errors(worker_home):
    async with Client(server.mcp) as client:
        slow = await client.call_tool("detect_flares", {"target": "TIC 5", "sector": 10, "cadence": 120})
        reply = await client.call_tool("test_qpp", {"run_id": slow.structured_content["provenance"]["run_id"],
                                                    "flare": 1})
        assert reply.is_error and "test_qpp needs a 20 s detect_flares run" in reply.content[0].text
        for arguments, message in (
            ({"run_id": "0" * 16, "flare": 1}, "There is no current detect_flares run"),
            ({"run_id": "/home/someone/x", "flare": 1}, "looks like a file path and is not shown"),
            ({"run_id": "0" * 16, "flare": "/home/someone"}, "looks like a file path and is not shown"),
            ({"run_id": "0" * 16, "flare": 1, "seeds": 11}, "seeds must be between 1 and 10"),
        ):
            reply = await client.call_tool("test_qpp", arguments)
            assert reply.is_error and message in reply.content[0].text, reply.content[0].text
            assert "someone" not in reply.content[0].text


def test_the_run_time_is_a_rough_estimate_in_plain_words(monkeypatch):
    from flare_mcp.tasks import qpp

    monkeypatch.setenv("FLARE_MCP_WORKER_PROCESSES", "8")
    one, check = server._run_time(qpp.TASK, {"seeds": [1]})  # 4 fits in one round: 1.5 s + 5 s
    assert one.startswith("about 1 minute, a rough estimate") and check == "after about 1 minute"
    assert "4 AFINO fits of about 1.5 s each, 4 at a time" in one
    monkeypatch.setenv("FLARE_MCP_WORKER_PROCESSES", "1")
    many, check = server._run_time(qpp.TASK, {"seeds": list(range(1, 101))})  # 400 rounds: 605 s
    assert many.startswith("about 10 minutes") and "400 AFINO fits of about 1.5 s each, 1 at a time" in many
    assert check == "after about 10 minutes"
    # The worker count counts again: fits no longer slow each other down (one thread each).
    assert qpp.expected_run_time_s(5, 8) == 3 * qpp.SECONDS_PER_FIT + qpp.OVERHEAD_S
    assert qpp.expected_run_time_s(5, 1) == 20 * qpp.SECONDS_PER_FIT + qpp.OVERHEAD_S
    assert qpp.expected_run_time_s(5, 64) == 1 * qpp.SECONDS_PER_FIT + qpp.OVERHEAD_S
    assert "1 minutes" not in one + many


def _job_folder(home, job_id, task, params, status, **extra):
    folder = home / "jobs" / job_id
    folder.mkdir(parents=True)
    (folder / "params.json").write_text(json.dumps({"task": task, "params": params, "time_limit_s": 3600, **extra}))
    (folder / "status.json").write_text(json.dumps(status))
    return folder


@pytest.mark.anyio
async def test_a_detection_run_without_flares_says_there_is_nothing_to_test(worker_home):
    async with Client(server.mcp) as client:
        empty = await client.call_tool("detect_flares", {"target": "TIC 5", "sector": 9, "cadence": 20})
        rid = empty.structured_content["provenance"]["run_id"]
        reply = await client.call_tool("test_qpp", {"run_id": rid, "flare": 1})
        text = reply.content[0].text
        assert reply.is_error and f"detect_flares run {rid} found no flares, so there is no flare to test." in text
        assert "between 1 and 0" not in text


@pytest.mark.anyio
async def test_the_run_time_uses_the_worker_count_the_job_was_started_with(worker_home, isolated_home, monkeypatch):
    from flare_mcp.tasks import qpp

    async with Client(server.mcp) as client:
        detection = await client.call_tool("detect_flares", {"target": "TIC 5", "sector": 10, "cadence": 20})
        params = qpp.prepare(detection.structured_content["provenance"]["run_id"], 1, 10)["params"]
        me = os.getpid()  # a live process stands in for the job's worker
        running = {"state": "running", "pid": me, "proc_start": executor.process_start(me), "started_at": 1.0,
                   "started_mono": time.monotonic(), "time_limit_s": 3600}
        _job_folder(isolated_home, "d" * 16, "test_qpp", params, running, worker_processes=2)
        monkeypatch.setenv("FLARE_MCP_WORKER_PROCESSES", "8")  # this server's own setting differs
        reply = await client.call_tool("get_job", {"job_id": "d" * 16})
        text = reply.content[0].text
        assert reply.structured_content["state"] == "running"
        assert "40 AFINO fits of about 1.5 s each, 2 at a time" in text, text
    assert "worker_processes" not in params  # not part of the request, so in no id


def test_the_task_of_a_job_is_read_again_under_the_lock_and_never_guessed(isolated_home):
    import threading

    from flare_mcp import store

    folder = _job_folder(isolated_home, "a" * 16, "test_qpp", {}, {"state": "done", "finished_at": 1.0})
    params = folder / "params.json"
    aside = folder / "params.moved"
    found = []
    # A restart by another server holds the jobs lock while params.json is briefly missing.
    with store.file_lock(isolated_home / "jobs" / ".lock"):
        params.rename(aside)
        reader = threading.Thread(target=lambda: found.append(server._job_task(isolated_home, "a" * 16)))
        reader.start()
        time.sleep(0.5)
        aside.rename(params)
    reader.join(10)
    assert found == ["test_qpp"]
    params.write_text(json.dumps({"task": "something_else", "params": {}}))
    assert server._job_task(isolated_home, "a" * 16) is None
    params.unlink()
    assert server._job_task(isolated_home, "a" * 16) is None


@pytest.mark.anyio
async def test_get_job_says_to_run_detect_flares_again_when_the_detection_run_is_gone(worker_home, isolated_home):
    import shutil

    from flare_mcp.tasks import qpp

    async with Client(server.mcp) as client:
        detection = await client.call_tool("detect_flares", {"target": "TIC 5", "sector": 10, "cadence": 20})
        run_id = detection.structured_content["provenance"]["run_id"]
        params = qpp.prepare(run_id, 1, 1)["params"]
        _job_folder(isolated_home, "b" * 16, "test_qpp", params, {"state": "done", "finished_at": 1.0})
        failed = {"state": "failed", "finished_at": 1.0, "error": {"code": "unexpected", "stage": "verdict",
                                                                    "class": "ValueError"}}
        _job_folder(isolated_home, "c" * 16, "test_qpp", params, failed)
        shutil.rmtree(isolated_home / "runs" / run_id)
        done = await client.call_tool("get_job", {"job_id": "b" * 16})
        text = done.content[0].text
        assert "Call detect_flares again, then test_qpp" in text and "computes it again" not in text
        stopped = await client.call_tool("get_job", {"job_id": "c" * 16})
        text = stopped.content[0].text
        assert "Call detect_flares again, then test_qpp" in text and "starts it again" not in text
        refused = await client.call_tool("test_qpp", {"run_id": run_id, "flare": 1, "seeds": 1})
        assert refused.is_error and "Call detect_flares again, then test_qpp" in refused.content[0].text


# Linux with a /proc of this namespace, the one the job's pids and groups are numbered in; macOS
# has no /proc.
_HAS_PROC = executor._own_proc()


def _process_group(pgid):
    """The live processes of process group ``pgid``, read from /proc (Linux only)."""
    members = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            text = (entry / "stat").read_text()
        except OSError:
            continue
        fields = text[text.rindex(")") + 2:].split()
        if int(fields[2]) == pgid and fields[0] != "Z":
            members.append(int(entry.name))
    return members


def _wait_for(condition, timeout, step=0.2):
    ends = time.monotonic() + timeout
    while time.monotonic() < ends:
        value = condition()
        if value:
            return value
        time.sleep(step)
    return condition()


def _group_has_no_live_member(pgid):
    """True once process group ``pgid`` has no live member, asked with signal 0, which only checks.
    Without /proc this is the only way to see the whole group, including a fit process that
    started late, the fork server and the resource tracker. macOS answers EPERM rather than ESRCH
    for a group that is left with zombies only (XNU's killpg1 skips them and finds no one); all
    of a job's processes run as this user, so EPERM cannot mean someone else's process."""
    try:
        os.killpg(pgid, 0)
    except (ProcessLookupError, PermissionError):
        return True
    return False


def _kill_group(pgid):
    try:
        os.killpg(pgid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def _holders(pids, path):
    """The processes among ``pids`` that have ``path`` open, read from /proc/<pid>/fd."""
    target = os.path.realpath(path)
    holding = []
    for pid in pids:
        try:
            links = [os.readlink(entry) for entry in Path(f"/proc/{pid}/fd").iterdir()]
        except OSError:
            continue
        if target in links:
            holding.append(pid)
    return holding


@pytest.mark.anyio
async def test_killing_only_the_worker_during_the_fits_leaves_nothing_that_blocks_a_restart(
    worker_home, isolated_home, monkeypatch, tmp_path
):
    from flare_mcp import store
    from flare_mcp.config import load_config
    from flare_mcp.tasks import qpp

    async with Client(server.mcp) as client:
        run_id = await detection_run(client)
    monkeypatch.setenv("FLARE_MCP_WORKER_PROCESSES", "2")  # no more than a small CI runner has
    started = tmp_path / "fits-started"  # each fit process marks itself here as it enters a fit
    started.mkdir()
    monkeypatch.setenv("FAKE_WORKER_FIT_STARTED", str(started))
    gate = tmp_path / "fit-gate"  # the fits wait while it exists, so none ends before the kill
    gate.touch()
    monkeypatch.setenv("FAKE_WORKER_FIT_GATE", str(gate))
    prepared = qpp.prepare(run_id, 1, 10)  # 40 fits
    qrid = prepared["params"]["qpp_run_id"]
    run_lock = store.run_dir(isolated_home, qrid).parent / ".locks" / f"{qrid}.lock"
    worker = executor.LocalExecutor([sys.executable, FAKE_WORKER, "0"])
    # The groups the cleanup below kills. A group seen to have no live member is taken off at once:
    # by the cleanup its id may belong to someone else's group.
    groups = []
    try:
        qpp.submit(worker, load_config(), prepared)
        job = isolated_home / "jobs" / prepared["job_id"]
        assert json.loads((job / "params.json").read_text())["worker_processes"] == 2
        status = job / "status.json"
        pid = _wait_for(lambda: (json.loads(status.read_text()) if status.is_file() else {}).get("pid"), 120)
        groups.append(pid)
        # Wait until a fit process has entered a fit (not just until the fork server is up).
        fitting = _wait_for(lambda: [int(p.name) for p in started.iterdir() if int(p.name) != pid], 120)
        assert fitting, "no fit process ever entered a fit"
        if _HAS_PROC:
            members = _process_group(pid)
            assert set(fitting) & set(members), "the fit processes are not in the worker's group"
            # The worker holds the run lock; no other process of the job does (with fork they would).
            assert _holders([pid], run_lock) == [pid]
            assert _holders([m for m in members if m != pid], run_lock) == []
        else:  # the fits wait at the gate, so each one is still there to be asked
            assert all(os.getpgid(p) == os.getpgid(pid) for p in fitting), "a fit process is not in the worker's group"
        os.kill(pid, signal.SIGKILL)  # only the worker, not its group
        assert executor.read_job(isolated_home, prepared["job_id"]) is not None
        assert _wait_for(lambda: executor.read_job(isolated_home, prepared["job_id"]).state == "dead", 60)
        # The fit processes do not outlive the worker ...
        if _HAS_PROC:
            assert _wait_for(lambda: not _process_group(pid), 60), "fit processes outlived the worker"
        else:
            # pid_alive also reaps the worker, a child of this process: it can be seen as a zombie
            # before it can be reaped, and would then stay in its group as one.
            assert _wait_for(lambda: not executor.pid_alive(pid, None) and _group_has_no_live_member(pid), 60), (
                "fit processes outlived the worker"
            )
        groups.remove(pid)
        # ... and nothing they held stops the same job from running again and finishing.
        gate.unlink()
        view = qpp.submit(worker, load_config(), prepared)
        assert view.state in executor.LIVE
        # From the launch record, which submit writes before it returns; status.json may still
        # say "starting", without a pid.
        second = json.loads((job / "launch.json").read_text())
        groups.append(second["pid"])
        final = _wait_for(lambda: executor.read_job(isolated_home, prepared["job_id"]).state
                          not in executor.LIVE and executor.read_job(isolated_home, prepared["job_id"]), 900, 0.5)
        assert final and final.state == "done", final
        assert _wait_for(lambda: not executor.pid_alive(second["pid"], second["proc_start"]), 60)
        if _wait_for(lambda: _group_ended(second["pid"]), 60):
            groups.remove(second["pid"])
        assert qpp.find_run(isolated_home, prepared["params"]["qpp_run_id"]) is not None
    finally:
        gate.unlink(missing_ok=True)
        for group in groups:
            if not group:
                continue
            if not _HAS_PROC:
                _kill_group(group)
                continue
            for member in _process_group(group):
                try:
                    os.kill(member, signal.SIGKILL)
                except ProcessLookupError:
                    pass


def _status(path):
    return json.loads(path.read_text()) if path.is_file() else {}


_SHM = Path("/dev/shm")  # where Linux keeps named semaphores, as sem.<name>; macOS has no such folder


def _own_semaphores():
    """The names of the named semaphores in /dev/shm that belong to this user; none without /dev/shm."""
    if not _SHM.is_dir():
        return set()
    names = set()
    for entry in _SHM.iterdir():
        try:
            if entry.name.startswith("sem.") and entry.lstat().st_uid == os.getuid():
                names.add(entry.name)
        except FileNotFoundError:  # removed by its owner in the meantime
            pass
    return names


def _remove_semaphores_of(pids, before):
    """Remove the semaphores of this user that are new since ``before`` and that loky made in one of
    ``pids``: loky names them sem.loky-<pid>-<random> (SemLock._make_name in loky's
    synchronize.py). A process killed with its group never removes its own, because the process
    that would do it is killed with it. multiprocessing's own names (sem.mp-<random>) carry no pid,
    so they cannot be tied to the killed processes and are left alone."""
    prefixes = tuple(f"sem.loky-{pid}-" for pid in pids)
    for name in _own_semaphores() - before:
        if prefixes and name.startswith(prefixes):
            (_SHM / name).unlink(missing_ok=True)


def _group_ended(pgid):
    """True once process group ``pgid`` has no live member: read from /proc where there is one,
    otherwise asked with signal 0 (_group_has_no_live_member)."""
    return not _process_group(pgid) if _HAS_PROC else _group_has_no_live_member(pgid)


@pytest.fixture
def private_tmp():
    """An empty folder with a short path, removed after the test (as in test_pool.py)."""
    import shutil
    import tempfile

    folder = Path(tempfile.mkdtemp(dir="/tmp"))
    try:
        yield folder
    finally:
        shutil.rmtree(folder, ignore_errors=True)


@pytest.mark.anyio
async def test_a_worker_killed_with_its_group_leaves_its_socket_only_in_the_job_folder_and_a_restart_removes_it(
    worker_home, isolated_home, monkeypatch, tmp_path, private_tmp
):
    import signal

    from flare_mcp.config import load_config
    from flare_mcp.tasks import qpp

    async with Client(server.mcp) as client:
        run_id = await detection_run(client)
    monkeypatch.setenv("FLARE_MCP_WORKER_PROCESSES", "2")
    started = tmp_path / "fits-started"
    started.mkdir()
    monkeypatch.setenv("FAKE_WORKER_FIT_STARTED", str(started))
    gate = tmp_path / "fit-gate"  # the fits wait while it exists, so none ends before the kill
    gate.touch()
    monkeypatch.setenv("FAKE_WORKER_FIT_GATE", str(gate))
    # The worker's system temp folder, where Python would put the socket: empty, and with a short
    # path, so that the socket would fit there if it went there.
    private = private_tmp
    monkeypatch.setenv("TMPDIR", str(private))
    prepared = qpp.prepare(run_id, 1, 10)
    worker = executor.LocalExecutor([sys.executable, FAKE_WORKER, "0"])
    job = isolated_home / "jobs" / prepared["job_id"]
    status = job / "status.json"
    # The groups the cleanup below kills. A group seen to have no live member is taken off at once:
    # by the cleanup its id may belong to someone else's group.
    groups = []

    def python_s_own():
        return [p.name for p in private.iterdir() if p.name.startswith("pymp-")]

    semaphores = _own_semaphores()  # to remove only the ones the killed processes leave behind
    killed = set()
    try:
        qpp.submit(worker, load_config(), prepared)
        pid = _wait_for(lambda: _status(status).get("pid"), 120)
        groups.append(pid)
        killed.add(pid)
        # Once a fit process has entered a fit, the fork server it came from is listening.
        assert _wait_for(lambda: [p for p in started.iterdir() if int(p.name) != pid], 120), "no fit ever started"
        assert python_s_own() == []
        sockets = _wait_for(lambda: [p.name for p in (job / "mp").iterdir() if p.is_socket()]
                            if (job / "mp").is_dir() else [], 120)
        assert len(sockets) == 1, sockets
        # The pids the semaphores left by the kill can carry: the worker's (seen so far), the fits'.
        killed.update(int(p.name) for p in started.iterdir())
        if _HAS_PROC:
            killed.update(_process_group(pid))
        os.killpg(pid, signal.SIGKILL)  # as at the time limit: the whole job, fork server included
        assert _wait_for(lambda: executor.read_job(isolated_home, prepared["job_id"]).state == "dead", 60)
        if _wait_for(lambda: _group_ended(pid), 60):
            groups.remove(pid)
        gate.unlink()
        view = qpp.submit(worker, load_config(), prepared)
        assert view.state in executor.LIVE
        final = _wait_for(lambda: executor.read_job(isolated_home, prepared["job_id"]).state
                          not in executor.LIVE and executor.read_job(isolated_home, prepared["job_id"]), 900, 0.5)
        assert final and final.state == "done", final
        record = _status(status)
        groups.append(record["pid"])
        assert _wait_for(lambda: not executor.pid_alive(record["pid"], record["proc_start"]), 60)
        if _wait_for(lambda: _group_ended(record["pid"]), 60):
            groups.remove(record["pid"])
        assert python_s_own() == []
        assert [p for p in (isolated_home / "jobs").rglob("*") if p.name == sockets[0]] == []
    finally:
        gate.unlink(missing_ok=True)
        for group in groups:
            try:
                os.killpg(group, signal.SIGKILL)
            except ProcessLookupError:
                pass
        _remove_semaphores_of(killed, semaphores)
