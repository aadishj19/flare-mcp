"""pool.run_in_processes: the order of the results, the initializer in the pool processes, and
the path that runs in the caller.

The pool processes import this module by name to find the functions below, so they are
top-level functions. With two workers it is not known how the tasks are shared between the two
processes, so every check holds for any sharing and any machine speed."""

import os
import threading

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
