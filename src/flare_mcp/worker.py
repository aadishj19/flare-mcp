"""``flare-mcp-worker <task> <job folder>``: run one task of a job and record the outcome.

The server starts this as a detached process with its output going to the job's log.txt.
The task comes from the fixed table TASKS, never from an import path in the input. The worker
works inside the job folder by relative paths, so if the server renames the folder aside to
start the job again, a worker that is still exiting writes into the renamed folder and not
into the new job.

The time limit is a timer (setitimer) whose handler records "timed_out" in status.json and
then kills the worker's whole process group. That record is the evidence the server needs to
report timed_out. A Python handler only runs between library calls; if a long call keeps it
from running, the server kills the worker once it is well past its limit and writes the record
itself (see executor.KILL_AFTER_S).
"""

import os
import signal
import sys
import threading
import time
import traceback
from collections.abc import Callable
from pathlib import Path

LOG_LIMIT_BYTES = 1_000_000
_LOG_CHECK_S = 0.5


def _detect_flares(params: dict, folder: Path) -> dict:
    from flare_mcp.tasks import flares

    return flares.run(params, folder)


def _test_qpp(params: dict, folder: Path) -> dict:
    from flare_mcp.tasks import qpp

    return qpp.run(params, folder)


def _estimate_completeness(params: dict, folder: Path) -> dict:
    from flare_mcp.tasks import completeness

    return completeness.run(params, folder)


def _rank_flare_rates(params: dict, folder: Path) -> dict:
    from flare_mcp.tasks import rank

    return rank.run(params, folder)


def _survey_flares(params: dict, folder: Path) -> dict:
    from flare_mcp.tasks import survey

    return survey.run(params, folder)


TASKS: dict[str, Callable[[dict, Path], dict]] = {
    "detect_flares": _detect_flares,
    "test_qpp": _test_qpp,
    "estimate_completeness": _estimate_completeness,
    "rank_flare_rates": _rank_flare_rates,
    "survey_flares": _survey_flares,
}


def trim_log(path: Path, limit: int = LOG_LIMIT_BYTES) -> None:
    """Keep the last half of the log once it is over ``limit`` bytes. The worker's own output
    is appended to the same file, so a line written during the trim can be lost."""
    try:
        with open(path, "r+b") as handle:
            size = handle.seek(0, os.SEEK_END)
            if size <= limit:
                return
            handle.seek(size - limit // 2)
            tail = handle.read()
            handle.seek(0)
            handle.truncate()
            handle.write(f"[earlier output removed to keep this log under {limit} bytes]\n".encode() + tail)
    except OSError:
        pass


def _keep_log_small(path: Path) -> None:
    while True:
        time.sleep(_LOG_CHECK_S)
        trim_log(path)


def _usage() -> int:
    print(f"usage: flare-mcp-worker <task> <job folder>; tasks: {', '.join(sorted(TASKS))}", file=sys.stderr)
    return 2


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2 or args[0] not in TASKS:
        return _usage()
    task, folder = args
    # Before anything can import matplotlib: no window, and its cache stays in FLARE_MCP_HOME.
    os.environ.setdefault("MPLBACKEND", "Agg")
    from flare_mcp import executor, pool
    from flare_mcp.config import load_config
    from flare_mcp.store import read_json, set_matplotlib_dir, write_atomic
    from flare_mcp.validation import InvalidInput, validate_job_id

    try:
        validate_job_id(Path(folder).name)
        os.chdir(folder)
    except (InvalidInput, OSError):
        return _usage()
    # The limit the server recorded when it claimed the job, so both sides judge it by the same
    # number; the configured one if the file cannot be read.
    payload = read_json(Path("params.json"))
    limit = payload.get("time_limit_s") if isinstance(payload, dict) else None
    if type(limit) not in (int, float) or not 0 < limit <= 7 * 24 * 3600:
        limit = load_config().job_time_limit_s
    set_matplotlib_dir()
    # The job must be its own process group, so that stopping it never stops whatever started
    # it. LocalExecutor already starts it in a new session; started any other way (from a
    # shell, a scheduler), it makes one now. setsid() is refused only to a group leader, which
    # is then already alone in its own group.
    if os.getpgrp() != os.getpid():
        os.setsid()
    # The fork server's socket goes into the job folder, not the system temp folder, where a
    # killed worker would leave it for good.
    pool.use_job_socket_folder()

    record = {
        "pid": os.getpid(),
        "proc_start": executor.process_start(os.getpid()),
        "started_at": time.time(),
        "started_mono": time.monotonic(),
        "time_limit_s": limit,
    }

    def time_is_up(_signum, _frame):
        write_atomic(Path("status.json"), {**record, "state": "timed_out", "finished_at": time.time(), "by": "worker"})
        if os.getpgrp() == os.getpid():
            os.killpg(os.getpgrp(), signal.SIGKILL)  # the whole job, this process included
        os.kill(os.getpid(), signal.SIGKILL)  # never a group the worker does not lead

    write_atomic(Path("status.json"), {"state": "running", **record})
    signal.signal(signal.SIGALRM, time_is_up)
    signal.setitimer(signal.ITIMER_REAL, limit)
    threading.Thread(target=_keep_log_small, args=(Path("log.txt"),), daemon=True).start()
    try:
        executor.set_stage("params")
        if not (isinstance(payload, dict) and payload.get("task") == task and isinstance(payload.get("params"), dict)):
            raise executor.TaskError("params_invalid", "params")
        result = TASKS[task](payload["params"], Path.cwd())
        signal.setitimer(signal.ITIMER_REAL, 0)
        write_atomic(Path("result.json"), result)
        final = {"state": "done", **record}
    except executor.TaskError as exc:
        signal.setitimer(signal.ITIMER_REAL, 0)
        final = {"state": "failed", **record, "error": exc.record()}
    except Exception as exc:
        signal.setitimer(signal.ITIMER_REAL, 0)
        traceback.print_exc()  # into log.txt; the client only gets the class name
        code = "data_folder" if isinstance(exc, OSError) else "unexpected"
        final = {"state": "failed", **record, "error": executor.error_record(code, exc, executor.current_stage())}
    final["finished_at"] = time.time()
    sys.stdout.flush()
    sys.stderr.flush()
    write_atomic(Path("status.json"), final)
    trim_log(Path("log.txt"))
    return 0 if final["state"] == "done" else 1


if __name__ == "__main__":
    sys.exit(main())
