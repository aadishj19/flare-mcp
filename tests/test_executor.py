"""Jobs run by real worker processes. The tasks are small ones registered for the tests, in a
script that adds them to the worker's task table and then runs the real worker."""

import dataclasses
import io
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from flare_mcp import executor, store, worker
from flare_mcp.config import load_config

PRODUCT = "tess2018206045859-s0001-0000000441420236-0120-s_lc.fits"
RUN = "fedcba9876543210"

TEST_WORKER = r'''
import os, signal, sys, time
from pathlib import Path
from flare_mcp import store, worker
from flare_mcp.executor import TaskError

HOME = Path(os.environ["FLARE_MCP_HOME"])
PRODUCT = "tess2018206045859-s0001-0000000441420236-0120-s_lc.fits"

def note(params):
    with open(HOME / "launches.txt", "a") as handle:
        handle.write(f"{params.get('name', '')}\n")

def ok(params, folder):
    note(params)
    time.sleep(params.get("sleep", 0))
    print("ok task printed this")
    return {"answer": params.get("name")}

def crash(params, folder):
    note(params)
    raise ValueError("/home/someone/secret/path.txt is broken")

def full(params, folder):
    note(params)
    raise OSError(28, "No space left on device: /home/someone/.flare-mcp")

def refuse(params, folder):
    note(params)
    raise TaskError("no_product", "search")

def noisy(params, folder):
    note(params)
    line = "x" * 99 + "\n"
    for _ in range(30000):  # 3 MB
        sys.stdout.write(line)
    sys.stdout.write("LAST LINE\n")
    return {}

def stubborn(params, folder):
    # Like a long library call: the worker's own timer handler cannot run.
    note(params)
    signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGALRM})
    time.sleep(params["sleep"])
    return {}

def fetch(params, folder):
    note(params)
    def slow(partial):
        (partial / PRODUCT).write_bytes(b"x" * 1000)
        time.sleep(params["sleep"])
        return partial / PRODUCT
    store.snapshot_download(HOME / "mast" / "tess" / PRODUCT, slow, Path(folder))
    return {}

def build(params, folder):
    note(params)
    with store.building_run(HOME, "fedcba9876543210") as (place, _):
        (place / "a.txt").write_text("x")
        time.sleep(params["sleep"])
    return {}

worker.TASKS.update(
    {"ok": ok, "crash": crash, "full": full, "refuse": refuse, "noisy": noisy, "stubborn": stubborn,
     "fetch": fetch, "build": build}
)
sys.exit(worker.main())
'''


@pytest.fixture
def worker_script(tmp_path):
    script = tmp_path / "test_worker.py"
    script.write_text(TEST_WORKER)
    return script


@pytest.fixture
def local(worker_script):
    return executor.LocalExecutor([sys.executable, str(worker_script)])


def config(**changes):
    return dataclasses.replace(load_config(), **changes)


def launches(home):
    path = home / "launches.txt"
    return path.read_text().splitlines() if path.exists() else []


def status_of(home, job_id):
    return json.loads((store.job_dir(home, job_id) / "status.json").read_text())


def wait(home, job_id, states=("done", "failed", "timed_out", "dead"), timeout=30):
    ends = time.monotonic() + timeout
    while time.monotonic() < ends:
        view = executor.read_job(home, job_id)
        if view is not None and view.state in states:
            return view
        time.sleep(0.1)
    raise AssertionError(f"job {job_id} still {view.state}")


JOB_A, JOB_B, JOB_C = "aaaaaaaaaaaaaaaa", "bbbbbbbbbbbbbbbb", "cccccccccccccccc"


def test_a_job_runs_and_records_its_result(local, isolated_home):
    view = executor.submit(local, config(), "ok", JOB_A, {"name": "a"})
    assert view.state in ("starting", "running")
    assert wait(isolated_home, JOB_A).state == "done"
    folder = store.job_dir(isolated_home, JOB_A)
    assert executor.read_result(folder) == {"answer": "a"}
    status = status_of(isolated_home, JOB_A)
    assert status["pid"] > 0 and status["finished_at"] >= status["started_at"]
    assert "ok task printed this" in (folder / "log.txt").read_text()  # output goes to the log


def test_two_identical_submissions_start_one_worker(local, isolated_home):
    first = executor.submit(local, config(), "ok", JOB_A, {"name": "a", "sleep": 1})
    second = executor.submit(local, config(), "ok", JOB_A, {"name": "a", "sleep": 1})
    assert {first.state, second.state} <= {"starting", "running"}
    wait(isolated_home, JOB_A)
    assert launches(isolated_home) == ["a"]


def test_a_done_job_is_reused_not_run_again(local, isolated_home):
    executor.submit(local, config(), "ok", JOB_A, {"name": "a"})
    wait(isolated_home, JOB_A)
    assert executor.submit(local, config(), "ok", JOB_A, {"name": "a"}).state == "done"
    fresh = executor.submit(local, config(), "ok", JOB_A, {"name": "a"}, done_is_stale=lambda: False)
    assert fresh.state == "done"
    assert launches(isolated_home) == ["a"]
    # ...unless the caller finds the result stale.
    executor.submit(local, config(), "ok", JOB_A, {"name": "a"}, done_is_stale=lambda: True)
    wait(isolated_home, JOB_A)
    assert launches(isolated_home) == ["a", "a"]


def test_a_crash_records_only_a_code_a_stage_and_a_class(local, isolated_home):
    executor.submit(local, config(), "crash", JOB_A, {"name": "c"})
    view = wait(isolated_home, JOB_A)
    assert (view.state, view.error) == ("failed", {"code": "unexpected", "stage": "params", "class": "ValueError"})
    assert "secret" not in json.dumps(status_of(isolated_home, JOB_A))
    assert "Traceback" in (store.job_dir(isolated_home, JOB_A) / "log.txt").read_text()
    text = executor.describe(view.error, None, JOB_A)
    assert text == "The job stopped on an unexpected error (ValueError) at stage params; its log has the traceback."
    assert "fault in flare-mcp" not in text


def test_a_disk_error_is_told_apart_from_other_errors(local, isolated_home):
    executor.submit(local, config(), "full", JOB_A, {})
    view = wait(isolated_home, JOB_A)
    assert view.error == {"code": "data_folder", "stage": "params", "class": "OSError"}
    assert "could not read or write a file (OSError)" in executor.describe(view.error, None, JOB_A)


def test_the_ranking_errors_read_without_fields_and_its_stages_exist():
    # A ranking's parameters have no tic_id, sector or cadence of one star, so its texts use no field.
    params = {"targets": ["TIC 5"], "cadence": 120, "min_ed": 8.0, "sectors": None}
    texts = {
        "too_many_pairs": "The stars have more sectors at this cadence than one ranking may run "
                          "(FLARE_MCP_MAX_RANK_PAIRS) or than its stored result can hold. Pass fewer stars or "
                          "fewer sectors.",
        "no_light_curves": "MAST returned no usable TESS light curves for one of the stars. The TIC id may be "
                           "wrong, or the archive answered incompletely. Take that star out, or try again later.",
        "rank_archive": "The archive did not answer, or a search or download failed. What is done is kept: call "
                        "again later to continue.",
        "rank_changed": "The files of one star-sector changed while the ranking ran. Call again.",
        "disk_full": "The flare-mcp data folder is at its size limit (FLARE_MCP_MAX_DISK_GB). Free space and call "
                     "again to continue.",
    }
    for code, text in texts.items():
        assert executor.ERROR_TEMPLATES[code] == text
        error = executor.TaskError(code, "ranking pairs").record()
        assert executor.describe(error, params, JOB_A, "rank_flare_rates") == text
    assert {"ranking pairs", "ranking table"} <= set(executor.STAGES)
    executor.set_stage("ranking table")
    executor.set_stage("start")


def test_the_survey_errors_read_without_fields_name_no_path_and_its_stages_exist():
    # A survey's parameters, like a ranking's, have no tic_id, sector or cadence of one star.
    params = {"targets": ["TIC 5"], "cadence": 120, "sectors": None, "qpp_flares": 0}
    texts = {
        "survey_archive": "The archive did not answer, or a search or download failed. What the survey has done "
                          "is kept: call again later to continue.",
        "survey_changed": "The files of one star-sector kept changing while the survey ran. What is done is kept: "
                          "call again to continue.",
        "survey_too_many_pairs": "The stars have more sectors at this cadence than one survey may run "
                                 "(FLARE_MCP_MAX_SURVEY_PAIRS). Pass fewer stars or fewer sectors.",
    }
    for code, text in texts.items():
        assert executor.ERROR_TEMPLATES[code] == text
        assert not any(c in text for c in "/\\~")
        error = executor.TaskError(code, "survey pairs").record()
        assert executor.describe(error, params, JOB_A, "survey_flares") == text
    for stage in ("survey roster", "survey pairs", "survey table"):
        executor.set_stage(stage)
        assert executor.current_stage() == stage
    executor.set_stage("start")


def test_a_task_error_is_a_code_rendered_from_the_job_parameters(local, isolated_home):
    executor.submit(local, config(), "refuse", JOB_A, {})
    view = wait(isolated_home, JOB_A)
    assert (view.state, view.error) == ("failed", {"code": "no_product", "stage": "search", "class": None})
    params = {"tic_id": 5, "sector": 3, "cadence": 120}
    assert executor.describe(view.error, params, JOB_A).startswith(
        "MAST lists no SPOC 120 s light curve of TIC 5 in sector 3."
    )


def test_the_log_is_size_limited(local, isolated_home):
    executor.submit(local, config(), "noisy", JOB_A, {})
    assert wait(isolated_home, JOB_A).state == "done"
    log = (store.job_dir(isolated_home, JOB_A) / "log.txt").read_bytes()
    assert len(log) <= worker.LOG_LIMIT_BYTES
    assert log.startswith(b"[earlier output removed")
    assert log.rstrip().endswith(b"LAST LINE")


# ---- time limit and liveness ----


def test_the_worker_records_its_own_time_limit(local, isolated_home):
    started = time.monotonic()
    executor.submit(local, config(job_time_limit_s=1.0), "ok", JOB_A, {"name": "slow", "sleep": 30})
    view = wait(isolated_home, JOB_A, timeout=20)
    assert view.state == "timed_out"
    assert time.monotonic() - started < 10
    status = status_of(isolated_home, JOB_A)
    assert (status["state"], status["by"]) == ("timed_out", "worker")
    assert executor.read_result(store.job_dir(isolated_home, JOB_A)) is None


def test_a_worker_that_cannot_stop_itself_is_killed_by_the_server(local, isolated_home, monkeypatch):
    monkeypatch.setattr(executor, "KILL_AFTER_S", 0.5)
    executor.submit(local, config(job_time_limit_s=1.0), "stubborn", JOB_A, {"sleep": 60})
    wait(isolated_home, JOB_A, states=("running",))
    pid = status_of(isolated_home, JOB_A)["pid"]
    view = wait(isolated_home, JOB_A, timeout=20)
    assert view.state == "timed_out"
    assert status_of(isolated_home, JOB_A)["by"] == "server"
    assert not executor.pid_alive(pid, None)  # killed, not just reported


def write_status(home, job_id, status, launch=None):
    folder = store.job_dir(home, job_id)
    folder.mkdir(parents=True, exist_ok=True)
    store.write_atomic(folder / "status.json", status)
    if launch is not None:
        store.write_atomic(folder / "launch.json", launch)
    return folder


def running(pid, start, started_mono, limit=1.0):
    return {
        "state": "running",
        "pid": pid,
        "proc_start": start,
        "started_at": time.time(),
        "started_mono": started_mono,
        "time_limit_s": limit,
    }


UPTIME_S = 30 * 86400.0


@pytest.fixture
def late_clock(monkeypatch):
    """Run as if the machine had been up for 30 days.

    time.monotonic() counts from boot on Linux. On a machine that booted less than N seconds ago,
    such as a fresh CI runner, a stamp written as "N seconds ago" is negative, so the record is
    invalid, and a stamp of 0.0 is not yet N seconds old. The patched clock is the real one plus
    a fixed offset, so it still advances in real time, and the test and the executor read the
    same clock. Only tests in which no other process writes a monotonic stamp use it: a worker
    would stamp its record with the real clock. A `sleep` process stamps nothing, so it is fine.
    """
    real = time.monotonic
    monkeypatch.setattr(time, "monotonic", lambda: real() + UPTIME_S)


@pytest.fixture
def sleeper():
    """A real process in its own session that stands in for a worker."""
    proc = subprocess.Popen(["sleep", "60"], start_new_session=True)
    yield proc.pid, executor.process_start(proc.pid)
    proc.kill()
    proc.wait()


def test_a_live_worker_is_never_dead_however_long_it_runs(isolated_home, monkeypatch, late_clock, sleeper):
    monkeypatch.setattr(executor, "KILL_AFTER_S", 1e9)
    pid, start = sleeper
    at_boot = 0.0  # as long ago as a monotonic reading allows: 30 days with late_clock
    view = executor.job_view(write_status(isolated_home, JOB_A, running(pid, start, at_boot)))
    assert view.state == "running"
    assert executor.pid_alive(pid, start)


def test_a_live_worker_past_its_limit_is_killed_and_then_timed_out(isolated_home, late_clock, sleeper):
    pid, start = sleeper
    long_ago = time.monotonic() - 1 - executor.KILL_AFTER_S - 1
    view = executor.job_view(write_status(isolated_home, JOB_A, running(pid, start, long_ago)))
    assert view.state == "timed_out"
    assert not executor.pid_alive(pid, start)
    assert status_of(isolated_home, JOB_A)["by"] == "server"


class _SleeperExecutor(executor.Executor):
    """Starts `sleep 60` as a job's worker and records it as running, like a worker would."""

    def __init__(self):
        self.procs = []

    def launch(self, task, folder):
        proc = subprocess.Popen(["sleep", "60"], start_new_session=True)
        self.procs.append(proc)
        start = executor.process_start(proc.pid)
        store.write_atomic(folder / "launch.json", {"pid": proc.pid, "proc_start": start})
        store.write_atomic(folder / "status.json", running(proc.pid, start, time.monotonic(), 100))


def test_a_job_restarted_while_its_old_worker_is_killed_is_not_marked_timed_out(isolated_home, late_clock):
    import threading

    for trial in range(15):
        job = f"{trial + 1:016x}"
        launcher = _SleeperExecutor()
        executor.submit(launcher, config(), "ok", job, {})
        folder = store.job_dir(isolated_home, job)
        overdue = {**status_of(isolated_home, job), "started_mono": 0.0, "time_limit_s": 1}
        store.write_atomic(folder / "status.json", overdue)
        both = threading.Barrier(2)

        def reader():
            both.wait()
            executor.job_view(folder)  # kills the overdue worker

        def restarter():
            both.wait()
            ends = time.monotonic() + 10
            while len(launcher.procs) < 2 and time.monotonic() < ends:
                executor.submit(launcher, config(), "ok", job, {})  # restarts it once it is dead
                time.sleep(0.001)

        threads = [threading.Thread(target=reader), threading.Thread(target=restarter)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        try:
            assert len(launcher.procs) == 2, trial  # the old worker was killed and the job restarted
            status = status_of(isolated_home, job)
            assert (status["state"], status["pid"]) == ("running", launcher.procs[-1].pid), trial
        finally:
            for proc in launcher.procs:
                proc.kill()
                proc.wait()


def test_a_worker_started_from_a_shell_stops_only_itself(worker_script, isolated_home, tmp_path):
    folder = store.job_dir(isolated_home, JOB_A)
    folder.mkdir(parents=True)
    store.write_atomic(folder / "params.json", {"task": "ok", "params": {"name": "s", "sleep": 30}, "time_limit_s": 1})
    sibling_file = tmp_path / "sibling.pid"
    script = (
        f'sleep 30 & echo $! > "{sibling_file}"; "{sys.executable}" "{worker_script}" ok "{folder}"; sleep 30'
    )
    shell = subprocess.Popen(["sh", "-c", script], start_new_session=True)
    try:
        ends = time.monotonic() + 15
        while time.monotonic() < ends:
            status = store.read_json(folder / "status.json")
            if isinstance(status, dict) and status.get("state") == "timed_out":
                break
            time.sleep(0.1)
        assert status["state"] == "timed_out" and status["by"] == "worker"
        time.sleep(0.3)
        assert shell.poll() is None  # the shell that started the worker lives on
        os.kill(int(sibling_file.read_text()), 0)  # and so does its other child
        assert not executor.pid_alive(status["pid"], None)  # the worker itself is gone
    finally:
        os.killpg(shell.pid, signal.SIGKILL)
        shell.wait()


def test_a_gone_worker_without_a_time_limit_record_is_dead(isolated_home):
    view = executor.job_view(write_status(isolated_home, JOB_A, running(2**31 - 1, None, 0.0)))
    assert view.state == "dead"


# Linux and macOS read the start time of a process; a /proc of an outer PID namespace, or a
# system with neither /proc nor libproc, does not.
needs_start_time = pytest.mark.skipif(
    executor.process_start(os.getpid()) is None,
    reason="the start time of a process cannot be read here (a /proc of another PID namespace, "
    "or neither /proc nor libproc)",
)


@needs_start_time
def test_a_reused_process_id_is_not_taken_for_the_worker(isolated_home, late_clock):
    me, start = os.getpid(), executor.process_start(os.getpid())
    now = time.monotonic()
    assert executor.job_view(write_status(isolated_home, JOB_A, running(me, start, now, 100))).state == "running"
    assert executor.job_view(write_status(isolated_home, JOB_B, running(me, start + 1, now, 100))).state == "dead"
    # Without a start time to compare, a live pid far past the limit is not taken for the worker.
    old = now - 100 - executor.UNVERIFIED_GRACE_S - 1
    assert executor.job_view(write_status(isolated_home, JOB_C, running(me, None, old, 100))).state == "dead"


@needs_start_time
def test_the_start_time_of_a_process_is_the_same_whoever_reads_it():
    start = executor.process_start(os.getpid())
    assert type(start) is int
    assert executor.process_start(os.getpid()) == start
    code = "import os; from flare_mcp import executor; print(executor.process_start(os.getppid()))"
    child = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=60)
    assert int(child.stdout) == start  # so a server can tell its worker by it


def test_a_zombie_child_is_not_alive():
    child = subprocess.Popen(["true"])  # never registered in _CHILDREN, so nothing reaps it here
    try:
        ends = time.monotonic() + 30
        while time.monotonic() < ends:
            stat = executor._proc_stat(child.pid)
            if stat == executor._GONE or (isinstance(stat, tuple) and stat[0] == "Z"):
                break
            time.sleep(0.02)
        # macOS reports a zombie as gone; Linux shows it in the zombie state.
        assert stat == executor._GONE or (isinstance(stat, tuple) and stat[0] == "Z"), stat
        assert not executor.pid_alive(child.pid, None)
    finally:
        child.wait()


@needs_start_time
def test_the_same_pid_with_another_start_time_is_not_alive():
    me, start = os.getpid(), executor.process_start(os.getpid())
    assert executor.pid_alive(me, start)
    assert not executor.pid_alive(me, start + 1)


def _overdue_sleeper(home, pid, start):
    """A running job whose worker is ``pid``, past its limit and KILL_AFTER_S (needs late_clock)."""
    long_ago = time.monotonic() - 1 - executor.KILL_AFTER_S - 1
    return write_status(home, JOB_A, running(pid, start, long_ago))


def _no_kills(monkeypatch):
    kills = []
    monkeypatch.setattr(executor, "_signal_kill", kills.append)
    return kills


def test_a_process_that_cannot_be_looked_at_is_alive_and_never_killed(isolated_home, monkeypatch, late_clock, sleeper):
    pid, start = sleeper
    kills = _no_kills(monkeypatch)
    monkeypatch.setattr(executor, "_proc_stat", lambda pid: None)  # as when libproc or /proc fails
    assert executor.pid_alive(pid, start)
    assert executor.job_view(_overdue_sleeper(isolated_home, pid, start)).state == "running"
    assert kills == []
    assert status_of(isolated_home, JOB_A)["state"] == "running"


def test_a_process_reported_gone_is_not_alive(monkeypatch, sleeper):
    pid, start = sleeper  # os.kill(pid, 0) still succeeds: the answer must come from _proc_stat
    monkeypatch.setattr(executor, "_proc_stat", lambda pid: executor._GONE)
    assert not executor.pid_alive(pid, start)
    assert not executor.pid_alive(pid, None)


def _proc_entries_missing(monkeypatch):
    """Every /proc/<pid>/stat is missing from a /proc taken as this namespace's own, as /proc
    mounted with hidepid shows another user's process. Other files open as usual."""
    real_open = open

    def without_proc(path, *args, **kwargs):
        if str(path).startswith("/proc/"):
            raise FileNotFoundError(2, "No such file or directory")
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(executor, "_HAS_PROC", True)
    monkeypatch.setattr(executor, "open", without_proc, raising=False)


def test_a_live_worker_whose_proc_entry_is_missing_is_not_taken_for_gone(
    isolated_home, monkeypatch, late_clock, sleeper
):
    pid, start = sleeper
    kills = _no_kills(monkeypatch)
    _proc_entries_missing(monkeypatch)
    assert executor._proc_stat(pid) is None  # cannot be told, never gone
    assert executor.pid_alive(pid, start)
    now = time.monotonic()
    assert executor.job_view(write_status(isolated_home, JOB_B, running(pid, start, now, 100))).state == "running"
    # Past its limit it is left alone too: one that cannot be looked at is never killed blind.
    assert executor.job_view(_overdue_sleeper(isolated_home, pid, start)).state == "running"
    assert kills == []


def test_a_process_that_does_not_exist_is_gone_also_without_its_proc_entry(monkeypatch):
    _proc_entries_missing(monkeypatch)
    assert executor._proc_stat(2**31 - 1) == executor._GONE


_PROC = os.path.exists("/proc/self/stat")  # Linux; macOS has no /proc


def _proc_seen_as(monkeypatch, self_link, status):
    """/proc as _own_proc sees it, on any system: /proc/self/stat exists, /proc/self links to
    ``self_link`` and /proc/self/status holds ``status``. Other paths are looked at as usual."""
    real_exists, real_open = os.path.exists, open

    def exists(path):
        return path == "/proc/self/stat" or real_exists(path)

    def opens(path, *args, **kwargs):
        if path == "/proc/self/status":
            return io.BytesIO(status.encode())
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(executor.os.path, "exists", exists)
    monkeypatch.setattr(executor.os, "readlink", lambda path: self_link)
    monkeypatch.setattr(executor, "open", opens, raising=False)


def test_a_proc_that_names_this_process_by_its_own_pid_alone_is_its_own(monkeypatch):
    me = os.getpid()
    _proc_seen_as(monkeypatch, str(me), f"Name:\tpython\nNStgid:\t{me}\nNSpid:\t{me}\n")
    assert executor._own_proc() is True


def test_a_proc_whose_self_link_matches_only_by_chance_is_not_its_own(monkeypatch):
    # In the outer namespace this process can have the same number it has in its own.
    me = os.getpid()
    _proc_seen_as(monkeypatch, str(me), f"NStgid:\t{me}\t{me}\n")
    assert executor._own_proc() is False


def test_a_proc_without_the_namespace_pids_is_told_by_its_self_link_alone(monkeypatch):
    # Linux before 4.1 has no NStgid line.
    _proc_seen_as(monkeypatch, str(os.getpid()), "Name:\tpython\nPid:\t1\n")
    assert executor._own_proc() is True


@pytest.mark.skipif(not _PROC, reason="no /proc on this system")
def test_a_proc_that_names_another_pid_for_this_process_is_not_its_own(monkeypatch):
    # In a PID namespace that sees the outer /proc, /proc/self is this process's pid out there.
    monkeypatch.setattr(executor.os, "readlink", lambda path: str(os.getpid() + 1))
    assert executor._own_proc() is False


def test_a_proc_whose_self_link_cannot_be_read_is_not_its_own(monkeypatch):
    def fails(path):
        raise PermissionError(13, "Permission denied")

    _proc_seen_as(monkeypatch, str(os.getpid()), f"NStgid:\t{os.getpid()}\n")
    monkeypatch.setattr(executor.os, "readlink", fails)
    assert executor._own_proc() is False


def test_a_proc_whose_status_cannot_be_read_is_not_its_own(monkeypatch):
    def fails(path, *args, **kwargs):
        raise PermissionError(13, "Permission denied")

    _proc_seen_as(monkeypatch, str(os.getpid()), "")
    monkeypatch.setattr(executor, "open", fails, raising=False)
    assert executor._own_proc() is False


@pytest.mark.parametrize(
    ("status", "own"),
    [
        ("Name:\tpython\nNStgid:\t{me}\nNSpid:\t{me}\n", True),  # one PID namespace: this one
        ("NStgid:\t1234\t{me}\n", False),  # the /proc of the namespace one level out
        ("NStgid:\t{me}\t{me}\n", False),  # also when the numbers are the same
        ("Name:\tpython\nPid:\t{me}\n", None),  # Linux before 4.1: the line is not there
        ("NStgid:\tnot a pid\n", False),
        ("NStgid:\n", False),
    ],
    ids=["own", "outer", "outer same number", "no line", "garbage", "empty"],
)
def test_the_namespace_pids_of_a_status_tell_whose_proc_it_is(status, own):
    me = os.getpid()
    assert executor._status_says_own(status.format(me=me), me) is own


@pytest.mark.skipif(not _PROC, reason="a /proc of another namespace is only found on Linux")
def test_a_proc_of_another_namespace_is_never_read_and_a_live_worker_stays_alive(monkeypatch, sleeper):
    pid, _ = sleeper
    monkeypatch.setattr(executor, "_HAS_PROC", False)  # what _own_proc() answers there
    assert executor._proc_stat(os.getpid()) is None  # cannot be told, never an outer process's start
    assert executor.process_start(pid) is None  # what a launch records for its worker there
    assert executor.pid_alive(pid, None)


@pytest.mark.parametrize(
    ("last", "state"),
    [
        (lambda start: ("Z", start), "dead"),  # it died while the kill waited for the lock
        (lambda start: ("R", start + 1), "dead"),  # and its pid went to another process
        (lambda start: executor._GONE, "dead"),
        (lambda start: None, "running"),  # it could not be looked at: left alone
    ],
    ids=["zombie", "other start", "gone", "cannot tell"],
)
def test_the_worker_is_checked_once_more_right_before_it_is_killed(
    isolated_home, monkeypatch, late_clock, sleeper, last, state
):
    pid, start = sleeper
    kills = _no_kills(monkeypatch)
    real, calls = executor._proc_stat, []

    def changes_after_the_first_look(asked):
        calls.append(asked)
        return real(asked) if len(calls) == 1 else last(start)

    monkeypatch.setattr(executor, "_proc_stat", changes_after_the_first_look)
    view = executor.job_view(_overdue_sleeper(isolated_home, pid, start))
    assert view.state == state
    assert len(calls) >= 2  # the look in pid_alive, then the one under the lock
    assert kills == []
    assert os.waitpid(pid, os.WNOHANG) == (0, 0)  # the sleeper still runs
    assert status_of(isolated_home, JOB_A)["state"] == "running"  # no timed_out record


def _in_threads(*targets):
    """Run each target in its own thread; return the exceptions they raised."""
    errors = []

    def guarded(target):
        try:
            target()
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=guarded, args=(target,)) for target in targets]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return errors


NO_SUCH_PID = 2**31 - 1  # no such process: the answer must come from the registered child


def test_two_threads_checking_one_finished_worker_both_get_false(monkeypatch):
    # The first poll() waits up to 1 s for a second one. Without the lock both threads take the
    # worker before either removes it, and the second removal raised KeyError; with it the second
    # thread finds the worker already removed.
    both_polled = threading.Barrier(2, timeout=1)

    class Finished:
        def poll(self):
            try:
                both_polled.wait()
            except threading.BrokenBarrierError:  # the other thread is held by the lock
                pass
            return 0

    monkeypatch.setitem(executor._CHILDREN, NO_SUCH_PID, Finished())
    answers = []

    def check():
        answers.append(executor.pid_alive(NO_SUCH_PID, None))

    assert _in_threads(check, check) == []
    assert answers == [False, False]
    assert NO_SUCH_PID not in executor._CHILDREN


def test_a_new_worker_that_reuses_the_pid_is_not_removed_with_the_old_one(monkeypatch):
    # The old worker is found finished; while it is polled, a new worker with the same pid is
    # registered, as LocalExecutor.launch does. The old worker's removal must not take the new one.
    polling, replaced = threading.Event(), threading.Event()

    class Finished:
        def poll(self):
            polling.set()
            replaced.wait(1)  # without the lock the replacement lands here
            return 0

    class Running:
        def poll(self):
            return None

    new = Running()
    monkeypatch.setitem(executor._CHILDREN, NO_SUCH_PID, Finished())
    answers = []

    def check():
        answers.append(executor.pid_alive(NO_SUCH_PID, None))

    def register():
        polling.wait(10)
        with executor._CHILDREN_LOCK:
            executor._CHILDREN[NO_SUCH_PID] = new
        replaced.set()

    assert _in_threads(check, register) == []
    assert answers == [False]
    assert executor._CHILDREN.get(NO_SUCH_PID) is new


def test_a_job_whose_worker_never_started_ends_as_dead(isolated_home, late_clock):
    now = time.monotonic()
    status = {"state": "starting", "submitted_at": time.time(), "submitted_mono": now, "time_limit_s": 100}
    assert executor.job_view(write_status(isolated_home, JOB_A, status)).state == "starting"
    late = {**status, "submitted_mono": now - executor.STARTUP_GRACE_S - 1}
    assert executor.job_view(write_status(isolated_home, JOB_B, late)).state == "dead"
    gone = {"pid": 2**31 - 1, "proc_start": None}
    assert executor.job_view(write_status(isolated_home, JOB_C, status, launch=gone)).state == "dead"


def test_a_worker_killed_from_outside_is_dead_and_can_be_restarted(local, isolated_home):
    executor.submit(local, config(), "ok", JOB_A, {"name": "k", "sleep": 30})
    wait(isolated_home, JOB_A, states=("running",))
    os.kill(status_of(isolated_home, JOB_A)["pid"], signal.SIGKILL)
    view = wait(isolated_home, JOB_A)
    assert view.state == "dead"
    # The same request starts it again, in a fresh folder.
    executor.submit(local, config(), "ok", JOB_A, {"name": "k"})
    assert wait(isolated_home, JOB_A).state == "done"
    assert launches(isolated_home) == ["k", "k"]
    assert sorted(p.name for p in store.jobs_root(isolated_home).iterdir()) == [".lock", JOB_A]


def test_failed_jobs_restart_but_only_once_for_two_callers(local, isolated_home):
    executor.submit(local, config(), "refuse", JOB_A, {})
    wait(isolated_home, JOB_A)
    first = executor.submit(local, config(), "ok", JOB_A, {"name": "r", "sleep": 1})
    second = executor.submit(local, config(), "ok", JOB_A, {"name": "r", "sleep": 1})
    assert {first.state, second.state} <= {"starting", "running"}
    wait(isolated_home, JOB_A)
    assert launches(isolated_home) == ["", "r"]


# ---- leftovers of killed work ----


@pytest.mark.parametrize(("task", "leftover"), [("fetch", f"mast/tess/.partial-{PRODUCT}"), ("build", f"runs/.build-{RUN}")])
def test_a_killed_worker_leaves_nothing_behind_after_the_next_attempt(local, isolated_home, task, leftover):
    executor.submit(local, config(), task, JOB_A, {"name": "1", "sleep": 30})
    wait(isolated_home, JOB_A, states=("running",))
    ends = time.monotonic() + 10
    while not (isolated_home / leftover).exists() and time.monotonic() < ends:
        time.sleep(0.05)
    os.killpg(status_of(isolated_home, JOB_A)["pid"], signal.SIGKILL)
    assert wait(isolated_home, JOB_A).state == "dead"
    assert (isolated_home / leftover).exists()  # what the killed worker left
    executor.submit(local, config(), task, JOB_A, {"name": "2", "sleep": 0})
    assert wait(isolated_home, JOB_A).state == "done"
    parent = (isolated_home / leftover).parent
    assert [p.name for p in parent.iterdir() if p.name.startswith((".partial", ".build", ".old"))] == []


def test_a_restart_clears_a_leftover_from_an_earlier_restart(local, isolated_home):
    executor.submit(local, config(), "refuse", JOB_A, {})
    wait(isolated_home, JOB_A)
    old = store.jobs_root(isolated_home) / f".old-{JOB_A}"
    old.mkdir()
    (old / "status.json").write_text("{}")
    executor.submit(local, config(), "ok", JOB_A, {"name": "r"})
    wait(isolated_home, JOB_A)
    assert not old.exists()


def test_a_leftover_is_cleared_even_when_the_job_folder_is_gone(local, isolated_home):
    # A server killed right after renaming the old folder aside leaves only .old-<job id>.
    old = store.jobs_root(isolated_home) / f".old-{JOB_A}"
    old.mkdir(parents=True)
    (old / "status.json").write_text("{}")
    executor.submit(local, config(), "ok", JOB_A, {"name": "n"})
    wait(isolated_home, JOB_A)
    assert not old.exists()


def test_a_worker_whose_launch_record_cannot_be_written_is_stopped(local, isolated_home, monkeypatch):
    started = []
    real_popen = subprocess.Popen

    class Recording(real_popen):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            started.append(self)

    real_write = executor.write_atomic

    def disk_full_for_launch(path, data):
        if path.name == "launch.json":
            raise OSError(28, "No space left on device")
        return real_write(path, data)

    monkeypatch.setattr(executor.subprocess, "Popen", Recording)
    monkeypatch.setattr(executor, "write_atomic", disk_full_for_launch)
    view = executor.submit(local, config(), "ok", JOB_A, {"name": "a", "sleep": 30})
    assert view.state == "failed" and view.error["code"] == "worker_start"
    assert started and started[0].poll() is not None  # stopped and reaped, not left running
    monkeypatch.setattr(executor, "write_atomic", real_write)
    executor.submit(local, config(), "ok", JOB_A, {"name": "b"})  # the retry is the only worker
    assert wait(isolated_home, JOB_A).state == "done"
    assert launches(isolated_home) == ["b"]


# ---- limits ----


def test_max_jobs_counts_running_jobs_in_the_shared_folder(local, isolated_home):
    limited = config(max_jobs=2)
    executor.submit(local, limited, "ok", JOB_A, {"name": "a", "sleep": 30})
    executor.submit(local, limited, "ok", JOB_B, {"name": "b", "sleep": 30})
    with pytest.raises(executor.TooManyJobs, match="2 jobs are already running.*FLARE_MCP_MAX_JOBS"):
        executor.submit(local, limited, "ok", JOB_C, {"name": "c"})
    # A running job asked for again is reused, not refused.
    assert executor.submit(local, limited, "ok", JOB_A, {"name": "a"}).state in ("starting", "running")
    wait(isolated_home, JOB_A, states=("running",))
    os.kill(status_of(isolated_home, JOB_A)["pid"], signal.SIGKILL)
    wait(isolated_home, JOB_A)
    executor.submit(local, limited, "ok", JOB_C, {"name": "c"})
    assert wait(isolated_home, JOB_C).state == "done"
    wait(isolated_home, JOB_B, states=("running",))
    os.kill(status_of(isolated_home, JOB_B)["pid"], signal.SIGKILL)


def test_new_work_is_refused_when_the_disk_cap_is_reached(local, isolated_home):
    isolated_home.mkdir()
    (isolated_home / "big").write_bytes(b"x" * 2_000_000)
    with pytest.raises(store.DiskFull, match="FLARE_MCP_MAX_DISK_GB"):
        executor.submit(local, config(max_disk_gb=0.001), "ok", JOB_A, {"name": "a"})
    assert launches(isolated_home) == []
    assert not store.job_dir(isolated_home, JOB_A).exists()


def test_nothing_is_claimed_when_the_caller_has_given_up(local, isolated_home):
    with pytest.raises(executor.DeadlinePassed):
        executor.submit(local, config(), "ok", JOB_A, {"name": "a"}, may_claim=lambda: False)
    assert not store.job_dir(isolated_home, JOB_A).exists()
    assert launches(isolated_home) == []


SUBMITTER = r'''
import dataclasses, os, sys, time
from pathlib import Path
from flare_mcp import executor
from flare_mcp.config import load_config
worker, job, index, max_jobs, gate = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), Path(sys.argv[5])
config = dataclasses.replace(load_config(), max_jobs=max_jobs)
local = executor.LocalExecutor([sys.executable, worker])
(gate / f"ready-{index}").touch()
while not (gate / "go").exists():
    time.sleep(0.001)
try:
    executor.submit(local, config, "ok", job, {"name": index, "sleep": 3})
    print("submitted")
except executor.TooManyJobs:
    print("refused")
'''


def _race(tmp_path, worker_script, jobs, max_jobs):
    gate = tmp_path / "gate"
    gate.mkdir()
    script = tmp_path / "submitter.py"
    script.write_text(SUBMITTER)
    procs = [
        subprocess.Popen(
            [sys.executable, str(script), str(worker_script), job, str(i), str(max_jobs), str(gate)],
            stdout=subprocess.PIPE,
            text=True,
        )
        for i, job in enumerate(jobs)
    ]
    ends = time.monotonic() + 60
    while len(list(gate.glob("ready-*"))) < len(jobs) and time.monotonic() < ends:
        time.sleep(0.01)
    (gate / "go").touch()
    return [p.communicate(timeout=60)[0].strip() for p in procs]


def test_eight_processes_submitting_one_new_job_start_one_worker(tmp_path, worker_script, isolated_home):
    answers = _race(tmp_path, worker_script, [JOB_A] * 8, max_jobs=8)
    assert answers == ["submitted"] * 8
    wait(isolated_home, JOB_A)
    assert len(launches(isolated_home)) == 1


def test_eight_processes_with_different_jobs_respect_max_jobs(tmp_path, worker_script, isolated_home):
    jobs = [f"{i:x}" * 16 for i in range(8)]
    answers = _race(tmp_path, worker_script, jobs, max_jobs=2)
    assert sorted(answers) == ["refused"] * 6 + ["submitted"] * 2
    started = [job for job in jobs if store.job_dir(isolated_home, job).exists()]
    assert len(started) == 2
    for job in started:
        wait(isolated_home, job)
    assert len(launches(isolated_home)) == 2


# ---- reading a job while another process restarts it ----

RESTARTER = r'''
import dataclasses, sys, time
from flare_mcp import executor, store
from flare_mcp.config import load_config

class FailsAtOnce(executor.Executor):
    def launch(self, task, folder):
        error = executor.error_record("no_product", None, "search")
        store.write_atomic(folder / "status.json", {"state": "failed", "finished_at": time.time(), "error": error})

job, seconds = sys.argv[1], float(sys.argv[2])
config = load_config()
ends, count = time.monotonic() + seconds, 0
while time.monotonic() < ends:
    executor.submit(FailsAtOnce(), config, "ok", job, {})
    count += 1
print(count)
'''


def test_a_reader_never_sees_a_restarting_job_as_missing(tmp_path, isolated_home):
    script = tmp_path / "restarter.py"
    script.write_text(RESTARTER)
    executor.submit(_FailsAtOnce(), config(), "ok", JOB_A, {})
    restarter = subprocess.Popen([sys.executable, str(script), JOB_A, "3"], stdout=subprocess.PIPE, text=True)
    reads, seen = 0, set()
    while restarter.poll() is None:
        view = executor.read_job(isolated_home, JOB_A)
        assert view is not None
        assert (view.error or {}).get("code") != "status_unreadable"
        seen.add(view.state)
        reads += 1
    restarts = int(restarter.communicate()[0])
    assert restarts > 50 and reads > 50
    assert seen <= {"starting", "failed"}


class _FailsAtOnce(executor.Executor):
    def launch(self, task, folder):
        error = executor.error_record("no_product", None, "search")
        store.write_atomic(folder / "status.json", {"state": "failed", "finished_at": time.time(), "error": error})


# ---- files that are wrong ----


@pytest.mark.parametrize(
    "status",
    [
        None,
        [],
        {"state": "flying"},
        {"state": "dead", "finished_at": 1.0},
        {**running(5, None, 1.0), "pid": True},
        {**running(5, None, float("nan"))},
        {k: v for k, v in running(5, 1, 1.0).items() if k != "proc_start"},  # used to block every submission
        {"state": "done"},
        {"state": "done", "finished_at": 1.0, "extra": 1},
        {"state": "failed", "finished_at": 1.0},
        {"state": "failed", "finished_at": 1.0, "error": "free text from a library"},
        {"state": "failed", "finished_at": 1.0, "error": {"code": "made_up", "stage": None, "class": None}},
        {"state": "failed", "finished_at": 1.0, "error": {"code": "unexpected", "stage": None, "class": "a b"}},
        {"state": "timed_out", "finished_at": 1.0, "time_limit_s": 5},
    ],
)
def test_a_wrong_status_file_is_a_failed_job_and_blocks_nothing(local, isolated_home, status):
    folder = store.job_dir(isolated_home, JOB_A)
    folder.mkdir(parents=True)
    if status is not None:
        (folder / "status.json").write_text(json.dumps(status))
    view = executor.job_view(folder)
    assert (view.state, view.error) == ("failed", {"code": "status_unreadable", "stage": None, "class": None})
    executor.submit(local, config(max_jobs=1), "ok", JOB_B, {"name": "b"})
    assert wait(isolated_home, JOB_B).state == "done"


def test_worker_refuses_unknown_tasks_and_folders(tmp_path, capsys, isolated_home):
    folder = store.job_dir(isolated_home, JOB_A)
    folder.mkdir(parents=True)
    store.write_atomic(folder / "params.json", {"task": "os.system", "params": {}, "time_limit_s": 5})
    assert worker.main(["os.system", str(folder)]) == 2
    assert worker.main(["flare_mcp.worker:main", str(folder)]) == 2
    assert worker.main(["detect_flares", str(tmp_path / "../etc")]) == 2
    assert worker.main(["detect_flares"]) == 2
    assert "usage" in capsys.readouterr().err
    assert sorted(p.name for p in folder.iterdir()) == ["params.json"]  # nothing ran, nothing written


def test_the_command_is_the_fixed_worker_module():
    command = executor.LocalExecutor().command
    assert command == [sys.executable, "-P", "-m", "flare_mcp.worker"]
    assert set(worker.TASKS) == {"detect_flares", "test_qpp", "estimate_completeness", "rank_flare_rates",
                                 "survey_flares"}
    assert Path(sys.executable).exists()
