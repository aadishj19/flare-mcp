"""pool.run_in_processes: the order of the results, the initializer in the pool processes, and
the path that runs in the caller. pool.use_job_socket_folder: where the fork server's socket goes.

The pool processes import this module by name to find the functions below, so they are
top-level functions. With two workers it is not known how the tasks are shared between the two
processes, so every check holds for any sharing and any machine speed."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import threading
from pathlib import Path

import pytest

from flare_mcp import pool

# Set by the initializer; read by the function in the same process.
_SETUP: list = []


def _setup(value: str) -> None:
    # The parent watcher is started before this initializer: it is the one daemon thread.
    _SETUP.append((value, any(t.daemon for t in threading.enumerate())))


def _square(task: int) -> tuple:
    return task, task * task, os.getpid(), list(_SETUP)


def test_the_results_keep_the_order_of_the_tasks():
    tasks = [5, 3, 8, 1, 9, 2]
    results = pool.run_in_processes(_square, tasks, 2, ["test_pool"])
    assert [(task, square) for task, square, _, _ in results] == [(t, t * t) for t in tasks]
    assert all(pid != os.getpid() for _, _, pid, _ in results)


def test_the_initializer_runs_in_every_pool_process_after_the_watcher():
    results = pool.run_in_processes(_square, [1, 2, 3, 4], 2, ["test_pool"], _setup, ("ready",))
    assert all(pid != os.getpid() for _, _, pid, _ in results)
    assert all(setup == [("ready", True)] for _, _, _, setup in results)
    assert _SETUP == []  # never in the caller


def test_with_one_worker_or_one_task_it_runs_here_without_the_initializer():
    for tasks, workers in (([4, 2, 7], 1), ([6], 2)):
        results = pool.run_in_processes(_square, tasks, workers, ["test_pool"], _setup, ("ready",))
        assert [(task, square) for task, square, _, _ in results] == [(t, t * t) for t in tasks]
        assert all(pid == os.getpid() for _, _, pid, _ in results)
        assert all(setup == [] for _, _, _, setup in results)
    assert _SETUP == []


# The socket folder tests run each case in a fresh Python started with -c: there is one fork server
# per process, and it imports the main module again, which from -c is no file at all. The code
# below starts every case; ``seen()`` is called while the fork server still runs, so its socket
# file is still there.
_CASE = """
import json, os, sys, tempfile
from flare_mcp import pool

def pool_call():
    assert pool.run_in_processes(abs, [-1, -2, -3], 2, []) == [1, 2, 3]

def seen():
    mp = sorted(os.listdir("mp")) if os.path.isdir("mp") else None
    return {"cwd": sorted(os.listdir(".")), "mp": mp, "tmp": sorted(os.listdir(tempfile.gettempdir()))}
"""


@pytest.fixture
def private_tmp():
    """An empty folder for the TMPDIR of the case, with a short path: Python's own socket folder
    goes there in some cases, and pytest's tmp_path can be too long for a socket path."""
    folder = Path(tempfile.mkdtemp(dir="/tmp"))
    try:
        yield folder
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def _case(code: str, cwd: Path, tmp: Path, *args: str) -> dict:
    """What the case's ``seen()`` printed last, after the case's Python has exited."""
    done = subprocess.run(
        [sys.executable, "-c", _CASE + textwrap.dedent(code), *args],
        cwd=cwd,
        env={**os.environ, "TMPDIR": str(tmp)},
        capture_output=True,
        text=True,
        timeout=600,  # generous: a slow CI runner must not fail the test
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout.splitlines()[-1])


def _python_default(tmp: list[str]) -> bool:
    return len(tmp) == 1 and tmp[0].startswith("pymp-")


def test_a_direct_pool_call_leaves_an_existing_mp_folder_alone(tmp_path, private_tmp):
    cwd = tmp_path / "cwd"
    (cwd / "mp").mkdir(parents=True)
    (cwd / "mp" / "keep").write_text("not the pool's")
    seen = _case("pool_call(); print(json.dumps(seen()))", cwd, private_tmp)
    assert seen["cwd"] == ["mp"] and seen["mp"] == ["keep"]
    assert _python_default(seen["tmp"])  # Python's own socket folder
    assert sorted(os.listdir(cwd)) == ["mp"] and sorted(os.listdir(cwd / "mp")) == ["keep"]


def test_the_socket_folder_falls_back_to_python_s_own_when_mp_is_already_there(tmp_path, private_tmp):
    cwd = tmp_path / "cwd"
    (cwd / "mp").mkdir(parents=True)
    (cwd / "mp" / "keep").write_text("not the pool's")
    seen = _case("pool.use_job_socket_folder(); pool_call(); print(json.dumps(seen()))", cwd, private_tmp)
    assert seen["cwd"] == ["mp"] and seen["mp"] == ["keep"]
    assert _python_default(seen["tmp"])
    # Still there, untouched, after the exit that removes a socket folder the process made itself.
    assert sorted(os.listdir(cwd)) == ["mp"] and sorted(os.listdir(cwd / "mp")) == ["keep"]
    assert (cwd / "mp" / "keep").read_text() == "not the pool's"


def _assert_socket_only_in_mp(seen: dict, cwd: Path, tmp: Path) -> None:
    assert seen["cwd"] == ["mp"] and len(seen["mp"]) == 1, seen  # the socket file
    assert seen["tmp"] == []  # nothing in the system temp folder
    assert not (cwd / "mp").exists() and os.listdir(cwd) == []  # removed at exit
    assert os.listdir(tmp) == []


def test_the_socket_goes_into_mp_in_the_current_folder_and_mp_is_removed_at_exit(tmp_path, private_tmp):
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    seen = _case("pool.use_job_socket_folder(); pool_call(); print(json.dumps(seen()))", cwd, private_tmp)
    _assert_socket_only_in_mp(seen, cwd, private_tmp)


def test_the_socket_folder_still_works_after_the_current_folder_is_renamed(tmp_path, private_tmp):
    cwd, moved = tmp_path / "job", tmp_path / "job-renamed"
    cwd.mkdir()
    code = """
        pool.use_job_socket_folder()
        pool_call()
        os.rename(os.getcwd(), sys.argv[1])  # as the server renames a job folder aside
        pool_call()  # the same fork server, reached by the relative path
        print(json.dumps(seen()))
    """
    seen = _case(code, cwd, private_tmp, str(moved))
    assert not cwd.exists()
    _assert_socket_only_in_mp(seen, moved, private_tmp)


def test_the_socket_folder_works_from_a_folder_whose_path_is_too_long_for_a_socket(tmp_path, private_tmp):
    cwd = tmp_path / ("a-folder-with-a-long-name-" * 5) / ("and-another-one-" * 5)
    cwd.mkdir(parents=True)
    assert len(str(cwd)) > 120  # an absolute socket path under it would be refused
    seen = _case("pool.use_job_socket_folder(); pool_call(); print(json.dumps(seen()))", cwd, private_tmp)
    _assert_socket_only_in_mp(seen, cwd, private_tmp)
