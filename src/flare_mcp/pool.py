"""Running one function over many tasks in separate processes, for a worker.

The processes come from a fork server, a fresh process that holds none of the worker's open
files (the run lock among them) and none of its threads, and each one ends itself when the
worker is gone, so a worker killed alone leaves nothing behind that could keep the run lock or
go on computing. The function, the initializer and the tasks are pickled to the processes, so
the functions must be top-level functions of a module the processes can import.

The fork server listens on a socket file. Python puts it in a new pymp-* folder under the
system temp folder and removes that folder when the process exits normally, which a worker
killed at its time limit never does. The worker therefore calls use_job_socket_folder() first,
which moves the socket into the folder mp/ of the job folder. A killed worker's mp/ then stays
until the job is started again: the restart puts the job in a new folder and removes the old
one, mp/ included. Until then it is counted by the data folder's size limit (a socket file
has size 0).
"""

import os
from collections.abc import Callable

_WATCH_S = 0.25
_SOCKET_FOLDER = "mp"


def use_job_socket_folder() -> None:
    """Make the fork server of this process put its socket in the folder mp/ of the current
    folder (the job folder, for a worker), and remove that folder when the process exits.

    The path is relative because a socket path may be at most about 100 bytes and the data
    folder's path can be long; the worker works inside its job folder, so mp/ is always short,
    also after the server renames the folder aside. Only the worker calls this: anyone else who
    calls run_in_processes keeps Python's own temp folder, so nothing is created or removed in
    a folder that may hold something else. An mp/ that is already there was not made here and
    may belong to someone else, so it is left alone and Python's own temp folder is used. The
    setting is the one Python's multiprocessing.util.get_temp_dir reads and writes, a private
    attribute: on a Python without it, the default stays."""
    import multiprocessing.process
    import multiprocessing.util
    import shutil

    try:
        config = multiprocessing.process.current_process()._config
        if config.get("tempdir") is not None:  # Python has made its own folder already
            return
        os.mkdir(_SOCKET_FOLDER, 0o700)  # FileExistsError is an OSError: not ours, Python's default
        config["tempdir"] = _SOCKET_FOLDER
    except (AttributeError, OSError):  # another Python, or a folder that cannot be written
        return
    # The same priority as Python's own removal of its temp folder: after everything else.
    multiprocessing.util.Finalize(None, shutil.rmtree, args=(_SOCKET_FOLDER, True), exitpriority=-100)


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
