"""Running one function over many tasks in separate processes, for a worker.

The processes come from a fork server, a fresh process that holds none of the worker's open
files (the run lock among them) and none of its threads, and each one ends itself when the
worker is gone, so a worker killed alone leaves nothing behind that could keep the run lock or
go on computing. The function, the initializer and the tasks are pickled to the processes, so
the functions must be top-level functions of a module the processes can import.
"""

from collections.abc import Callable

_WATCH_S = 0.25


def _follow_parent(worker: int, worker_start: int | None) -> None:
    """A thread that ends this pool process as soon as the worker that asked for the work is gone
    (or its fork server, the process's own parent, is)."""
    import os
    import threading
    import time

    from flare_mcp.executor import pid_alive

    parent = os.getppid()

    def watch() -> None:
        while os.getppid() == parent and pid_alive(worker, worker_start):
            time.sleep(_WATCH_S)
        os._exit(1)

    threading.Thread(target=watch, daemon=True).start()


def _start(worker: int, worker_start: int | None, initializer: Callable | None, initargs: tuple) -> None:
    """Initializer of every pool process: the parent watcher first, then the caller's own."""
    _follow_parent(worker, worker_start)
    if initializer is not None:
        initializer(*initargs)


def run_in_processes(
    function: Callable, tasks: list, workers: int, preload: list[str], initializer: Callable | None = None,
    initargs: tuple = (),
) -> list:
    """``function`` applied to every task, at most ``workers`` processes at a time, the results in
    the order of ``tasks``. ``preload`` lists the modules the fork server imports once, so each
    process starts with them loaded; ``initializer(*initargs)`` runs once in each process.

    With one worker or one task the function runs here, one task after the other, and the
    initializer is not called: the caller sets up itself what the initializer would."""
    if workers <= 1 or len(tasks) <= 1:
        return [function(t) for t in tasks]
    import multiprocessing
    import os
    from concurrent.futures import ProcessPoolExecutor

    from flare_mcp.executor import process_start

    context = multiprocessing.get_context("forkserver")
    context.set_forkserver_preload(preload)
    with ProcessPoolExecutor(
        max_workers=min(workers, len(tasks)),
        mp_context=context,
        initializer=_start,
        initargs=(os.getpid(), process_start(os.getpid()), initializer, initargs),
    ) as pool:
        return list(pool.map(function, tasks))
