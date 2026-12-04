"""Background jobs: claiming a job folder, starting the worker, and reading a job's state.

A job lives in jobs/<job id>/. The server claims the folder with one mkdir, writes
params.json and a "starting" status.json, and starts ``flare-mcp-worker <task> <job folder>``.
The worker writes "running" with its process id and start time, then "done", "failed" or,
when its time limit fires, "timed_out". Reading a job's state checks that a running worker is
still alive and is the same process (pid and start time). A worker that is alive is never
reported dead; one past its limit that did not stop itself is killed by the server, which then
records "timed_out". A worker found gone without such a record is "dead".

Elapsed times are measured with time.monotonic(), which on Linux and macOS is one clock for
the whole machine, so the worker and the server can compare readings. Wall-clock times are
stored only for display.

Errors are stored as a code from ERROR_TEMPLATES, the stage that failed and an exception class
name, never as free text: library messages can carry local paths.

Everything that changes a job folder (claim, restart) happens under one file lock in jobs/,
so two server processes sharing FLARE_MCP_HOME can neither start the same job twice nor
exceed max_jobs, and a reader that finds a job half-way through a restart reads it again
under the same lock.
"""

import math
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from flare_mcp import macos_proc
from flare_mcp.config import Config
from flare_mcp.store import check_disk, file_lock, job_dir, jobs_root, read_json, write_atomic
from flare_mcp.validation import InvalidInput, validate_job_id

STATES = ("starting", "running", "done", "failed", "timed_out", "dead")
LIVE = ("starting", "running")
RESTARTABLE = ("failed", "timed_out", "dead")
# A claimed job whose worker has not reported a process id this long after the claim is dead
# (the server stopped between the claim and the start of the worker).
STARTUP_GRACE_S = 60.0
# A worker still alive this long past its time limit did not stop itself (its own timer could
# not run, for example inside a long library call), so the server kills it.
KILL_AFTER_S = 30.0
# A record without a start time (the worker's own could not be read when it started, from /proc
# on Linux or libproc on macOS, or the system has neither) cannot tell a live pid apart from a
# reused one. A pid still alive this long past the limit is then not taken for the worker.
UNVERIFIED_GRACE_S = 120.0
# Stages a job can fail at. Tasks set the current one with set_stage().
STAGES = (
    "start",
    "params",
    "search",
    "download",
    "lightkurve.read",
    "LightCurve.remove_nans",
    "altaipony.lcio.to_flare_lightcurve",
    "FlareLightCurve.detrend",
    "FlareLightCurve.find_flares",
    "flare table",
    "plots",
    "write run",
    "read run",
    "qpp windows",
    "AFINO main_analysis",
    "verdict",
    "injection rounds",
    "recovery table",
    "ranking pairs",
    "ranking table",
    "survey roster",
    "survey pairs",
    "survey table",
)
# Every error a job can record, with the text the user sees. The fields come from the job's
# checked parameters and the tool that started it, never from the error itself.
ERROR_TEMPLATES = {
    "status_unreadable": "The status file of this job is missing or cannot be read.",
    "worker_start": "The worker process could not be started ({cls}).",
    "params_invalid": "The parameters of this job do not match what the tool builds. Call the tool again.",
    "data_folder": (
        "The job could not read or write a file ({cls}) at stage {stage}. If the flare-mcp data folder is "
        "full or cannot be written, free space or fix it and call again."
    ),
    "unexpected": "The job stopped on an unexpected error ({cls}) at stage {stage}; its log has the traceback.",
    "search_failed": "The MAST archive search for TIC {tic} in sector {sector} failed ({cls}). Try again later.",
    "no_product": (
        "MAST lists no SPOC {cadence} s light curve of TIC {tic} in sector {sector}. Call find_observations "
        "to see which sectors and cadences exist for this star."
    ),
    "several_products": (
        "MAST lists more than one SPOC {cadence} s light curve of TIC {tic} in sector {sector}, so it is not "
        "clear which one to analyze."
    ),
    "bad_product_name": (
        "MAST returned a file name that is not the SPOC {cadence} s light curve of TIC {tic} in sector {sector}."
    ),
    "download_failed": "The download from MAST failed ({cls}). Try again later.",
    "download_incomplete": (
        "The download from MAST did not complete or did not give the expected file. Try again later."
    ),
    "wrong_star": "The downloaded file does not say it holds TIC {tic} in sector {sector}.",
    "library_failed": "{stage} failed on this light curve ({cls}).",
    "run_gone": (
        "The detect_flares run this job tests is no longer available or no longer current. Call detect_flares "
        "again, then {tool} on the run it returns."
    ),
    "data_changed": (
        "The light-curve file changed after the detect_flares run was made, so its flare times may no longer "
        "fit it. Call detect_flares again, then {tool} on the run it returns."
    ),
    "baseline_differs": (
        "Running the detection again without injections did not give the flare table stored for this run, so no "
        "completeness was computed. The stored files may have been changed, or the result depends on the machine. "
        "The log has the details."
    ),
    "no_scatter": (
        "The light curve of this run has no usable flux level or scatter, so synthetic flares cannot be scaled."
    ),
    "too_many_pairs": (
        "The stars have more sectors at this cadence than one ranking may run (FLARE_MCP_MAX_RANK_PAIRS) or than "
        "its stored result can hold. Pass fewer stars or fewer sectors."
    ),
    "no_light_curves": (
        "MAST returned no usable TESS light curves for one of the stars. The TIC id may be wrong, or the archive "
        "answered incompletely. Take that star out, or try again later."
    ),
    "rank_archive": (
        "The archive did not answer, or a search or download failed. What is done is kept: call again later to "
        "continue."
    ),
    "rank_changed": "The files of one star-sector changed while the ranking ran. Call again.",
    # The survey's twins of rank_archive, rank_changed and too_many_pairs. A survey's parameters, like a
    # ranking's, have no tic_id, sector or cadence of one star, so these use no field either.
    "survey_archive": (
        "The archive did not answer, or a search or download failed. What the survey has done is kept: call "
        "again later to continue."
    ),
    "survey_changed": (
        "The files of one star-sector kept changing while the survey ran. What is done is kept: call again to "
        "continue."
    ),
    "survey_too_many_pairs": (
        "The stars have more sectors at this cadence than one survey may run (FLARE_MCP_MAX_SURVEY_PAIRS). Pass "
        "fewer stars or fewer sectors."
    ),
    "disk_full": (
        "The flare-mcp data folder is at its size limit (FLARE_MCP_MAX_DISK_GB). Free space and call again to "
        "continue."
    ),
}
_CLASS_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,79}")


class TooManyJobs(Exception):
    """max_jobs jobs are already running. The message names the setting."""


class DeadlinePassed(Exception):
    """The request ran out of time before its job could be claimed, so none was started."""


class TaskError(Exception):
    """A task failed for a reason the user can act on, named by a code from ERROR_TEMPLATES."""

    def __init__(self, code: str, stage: str | None = None, cls: str | None = None):
        if code not in ERROR_TEMPLATES:
            raise ValueError(f"unknown error code {code!r}")
        super().__init__(code)
        self.code, self.stage, self.cls = code, stage, cls

    def record(self) -> dict:
        return {"code": self.code, "stage": self.stage or current_stage(), "class": self.cls}


_stage = ["start"]


def set_stage(stage: str) -> None:
    """Note which stage the task is in, so a failure can name it."""
    if stage not in STAGES:
        raise ValueError(f"unknown stage {stage!r}")
    _stage[0] = stage


def current_stage() -> str:
    return _stage[0]


def error_record(code: str, exc: BaseException | None = None, stage: str | None = None) -> dict:
    return {"code": code, "stage": stage, "class": None if exc is None else type(exc).__name__}


@dataclass(frozen=True)
class JobView:
    state: str
    error: dict | None = None  # {"code", "stage", "class"}
    started_mono: float | None = None


def describe(error: dict | None, params: dict | None, job_id: str, tool: str | None = None) -> str:
    """The user-facing text of a stored error, built from its code, the job's parameters and
    ``tool``, the tool that started the job ("the tool" when not given)."""
    if not error:
        return ""
    fields = {
        "tic": "?",
        "sector": "?",
        "cadence": "?",
        **{k: params[k] for k in ("tic_id", "sector", "cadence") if params and k in params},
        "stage": error.get("stage") or "unknown",
        "cls": error.get("class") or "no exception",
        "log": f"jobs/{job_id}/log.txt",
        "tool": tool or "the tool",
    }
    fields["tic"] = fields.pop("tic_id", fields["tic"])
    return ERROR_TEMPLATES[error["code"]].format(**fields)


# ---- process checks ----

# Workers started by this process. Polling them reaps a finished worker, which would otherwise
# stay a zombie that os.kill(pid, 0) reports as alive. Every read and write of _CHILDREN holds
# _CHILDREN_LOCK, never across anything slower than a poll(): once a worker is reaped its pid can
# be reused by the next worker, so a lookup and the removal it leads to must not be split.
_CHILDREN: dict[int, subprocess.Popen] = {}
_CHILDREN_LOCK = threading.Lock()


def _own_proc() -> bool:
    """True if /proc is there and belongs to this process's PID namespace.

    A PID namespace can still see the /proc of the outer one (bwrap --unshare-pid without --proc,
    unshare -p without --mount-proc). There /proc/<pid> is the outer namespace's process of that
    number, usually an unrelated one, so its start time would be recorded for a worker that is
    later declared dead while it runs. /proc/self names the reading process by its pid in the
    namespace of that /proc, so it differs from os.getpid() in a /proc of another namespace.

    The two can still match by chance, when this process has the same number out there. So the
    NStgid line of /proc/self/status decides as well (see _status_says_own), and where the kernel
    has no such line (before Linux 4.1) the self link decides alone."""
    try:
        me = os.getpid()
        if not os.path.exists("/proc/self/stat") or os.readlink("/proc/self") != str(me):
            return False
        with open("/proc/self/status", "rb") as handle:
            status = handle.read().decode("ascii", "replace")
    except OSError:
        return False
    own = _status_says_own(status, me)
    return True if own is None else own


def _status_says_own(status: str, pid: int) -> bool | None:
    """What the text ``status`` of /proc/self/status says about whose /proc it is: True when it is
    the /proc of the PID namespace of process ``pid``, False when it is not, None when it has no
    NStgid line to tell (Linux before 4.1).

    NStgid lists the process's pid in each PID namespace it belongs to, from the namespace of
    that /proc mount down to its own (proc(5)). So the /proc is this namespace's own only when the
    line holds a single pid, and that pid is ``pid``. Anything else on the line, also two equal
    numbers, says it is not."""
    for line in status.splitlines():
        if line.startswith("NStgid:"):
            return line.removeprefix("NStgid:").split() == [str(pid)]
    return None


_HAS_PROC = _own_proc()
_GONE = macos_proc.GONE


def _proc_stat(pid: int) -> tuple[str, int] | str | None:
    """One of three answers about process ``pid``: a tuple (state letter, start time), the
    constant _GONE when the system says there is no such process, or None when it cannot be told.

    The start time is an integer that the system sets once when the process is created: clock
    ticks after boot from /proc on Linux, microseconds from macOS's libproc (macos_proc) where
    there is no /proc. On any other system the answer is always None. None never means gone:
    a read that failed for another reason says nothing about the process.

    /proc is read only when it is this namespace's own (_own_proc). A /proc of an outer namespace
    is never read, and the answer then comes from macos_proc, which is None on every system but
    macOS; only Linux has a /proc, so in that case every answer is None.

    A missing /proc entry alone is not taken as gone, because /proc mounted with hidepid hides the
    processes of other users. So it is gone only when the signal-0 check also says there is no
    such process."""
    if not _HAS_PROC:
        return macos_proc.stat(pid)
    try:
        with open(f"/proc/{pid}/stat", "rb") as handle:
            text = handle.read().decode("ascii", "replace")
        # The command name in field 2 can hold spaces and parentheses, so split after the last ')'.
        fields = text[text.rindex(")") + 2 :].split()
        return fields[0], int(fields[19])  # fields 3 and 22 of proc(5)
    except (FileNotFoundError, ProcessLookupError):
        # No such process, or it ended during the read, or /proc hides it.
        return _GONE if _signal_says_gone(pid) else None
    except (OSError, ValueError, IndexError):
        return None


def _signal_says_gone(pid: int) -> bool:
    """True only when signal 0 to ``pid`` fails with "no such process". Any other answer is not
    gone: it succeeding, or failing because the process belongs to another user, says it exists."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except OSError:
        return False
    else:
        return False


def process_start(pid: int) -> int | None:
    """The start time of ``pid`` (see _proc_stat), or None when it cannot be read."""
    stat = _proc_stat(pid)
    return stat[1] if isinstance(stat, tuple) else None


def pid_alive(pid: int, start: int | None) -> bool:
    """True if ``pid`` is a live process that started at ``start`` (when that can be checked).

    Only a confirmed exit, a zombie or another start time makes it false. When the process
    cannot be looked at (_proc_stat answers None), it is taken as alive and unverified."""
    with _CHILDREN_LOCK:
        child = _CHILDREN.get(pid)
        if child is not None and child.poll() is not None:
            del _CHILDREN[pid]  # still ``child``: the lock is held from the lookup to here
            return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:  # another user's process: a worker always runs as the server's user
        return False
    stat = _proc_stat(pid)
    if stat is None:
        return True  # it cannot be looked at, which never means it is gone
    if stat == _GONE:
        return False
    state, started = stat
    if state == "Z":
        return False
    return start is None or started == start


def _signal_kill(pid: int) -> None:
    """Send SIGKILL to the worker ``pid``, and to its process group if it leads one."""
    try:
        if os.getpgid(pid) == pid:  # the worker leads its own session and group
            os.killpg(pid, signal.SIGKILL)
        else:
            os.kill(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def _gone(pid: int, start: int) -> bool:
    """Wait up to 5 s for ``pid`` to be gone."""
    ends = time.monotonic() + 5
    while time.monotonic() < ends:
        if not pid_alive(pid, start):
            return True
        time.sleep(0.05)
    return False


# ---- reading job files ----


def _number(value: object, low: float = 0.0) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value >= low


def _valid_error(value: object) -> bool:
    return (
        isinstance(value, dict)
        and set(value) == {"code", "stage", "class"}
        and value["code"] in ERROR_TEMPLATES
        and (value["stage"] is None or value["stage"] in STAGES)
        and (value["class"] is None or (isinstance(value["class"], str) and _CLASS_RE.fullmatch(value["class"])))
    )


_FIELDS = {
    "state": lambda v: v in STATES and v != "dead",
    "pid": lambda v: type(v) is int and 0 < v < 2**31,
    "proc_start": lambda v: v is None or (type(v) is int and v >= 0),
    "submitted_at": _number,
    "submitted_mono": _number,
    "started_at": _number,
    "started_mono": _number,
    "finished_at": _number,
    "time_limit_s": lambda v: _number(v, 1e-3),
    "error": _valid_error,
    "by": lambda v: v in ("worker", "server"),
}
_RUNNING = ("pid", "proc_start", "started_at", "started_mono", "time_limit_s")
# Keys each state must carry; any other key must be one of _FIELDS and pass its check.
_REQUIRED = {
    "starting": ("submitted_at", "submitted_mono", "time_limit_s"),
    "running": _RUNNING,
    "done": ("finished_at",),
    "failed": ("finished_at", "error"),
    "timed_out": ("finished_at", "time_limit_s", "by"),
}


def _read_status(folder: Path) -> dict | None:
    status = read_json(folder / "status.json")
    if not isinstance(status, dict) or not set(status) <= set(_FIELDS) or "state" not in status:
        return None
    if not all(check(status[key]) for key, check in _FIELDS.items() if key in status):
        return None
    if any(key not in status for key in _REQUIRED[status["state"]]):
        return None
    return status


def _read_launch(folder: Path) -> tuple[int, int | None] | None:
    launch = read_json(folder / "launch.json")
    if (
        isinstance(launch, dict)
        and set(launch) == {"pid", "proc_start"}
        and _FIELDS["pid"](launch["pid"])
        and _FIELDS["proc_start"](launch["proc_start"])
    ):
        return launch["pid"], launch["proc_start"]
    return None


def read_result(folder: Path) -> dict | None:
    """The job's result.json if it is a JSON object. The tool checks the rest of its shape."""
    result = read_json(folder / "result.json")
    return result if isinstance(result, dict) else None


def _same_worker(folder: Path, pid: int, start: int) -> dict | None:
    """The job's status if it still names this worker (pid and start time), otherwise None:
    the job may have been restarted by another server meanwhile."""
    status = _read_status(folder)
    if status is None:
        return None
    if status["state"] == "running" and (status["pid"], status["proc_start"]) == (pid, start):
        return status
    if status["state"] == "starting" and _read_launch(folder) == (pid, start):
        return status
    return None


def _overdue(folder: Path, status: dict, pid: int, start: int | None, since_mono: float) -> JobView | None:
    """For a live worker: None while it may go on. Once it is KILL_AFTER_S past its limit, the
    server kills it and records timed_out, the view of the job's state after that.

    The kill and the record each happen under the jobs lock, and only if the status still names
    the same worker, so a job that another server has just restarted is left alone. Right before
    the kill the process is looked at once more: it must still be that worker and not a zombie,
    and one that cannot be looked at is not killed. Waiting for the process to die happens
    outside the lock, so a stuck worker does not hold up others."""
    over = time.monotonic() - since_mono - status["time_limit_s"]
    if over <= KILL_AFTER_S or start is None:
        return None
    lock = folder.parent / ".lock"
    with file_lock(lock):
        if _same_worker(folder, pid, start) is None:
            return job_view(folder, may_kill=False)
        # Looked at once more: while this call waited for the lock the worker may have died, and
        # its pid may even belong to another process by now.
        now = _proc_stat(pid)
        if now is None:
            return None  # it cannot be looked at: left alone, never killed blind
        if now == _GONE or now[0] == "Z" or now[1] != start:
            return job_view(folder, may_kill=False)  # the worker is gone: no time limit to record
        _signal_kill(pid)
    if not _gone(pid, start):
        return None
    with file_lock(lock):
        current = _same_worker(folder, pid, start)
        if current is None:
            return job_view(folder, may_kill=False)
        record = {k: current[k] for k in _RUNNING if k in current}
        timed_out = {
            **record,
            "pid": pid,
            "proc_start": start,
            "state": "timed_out",
            "finished_at": time.time(),
            "time_limit_s": current["time_limit_s"],
            "by": "server",
        }
        write_atomic(folder / "status.json", timed_out)
    return JobView("timed_out", started_mono=current.get("started_mono"))


def job_view(folder: Path, may_kill: bool = True) -> JobView:
    """The state of the job in ``folder``. A file that is missing or has the wrong shape makes
    the job ``failed``, never a crash and never a result. With ``may_kill`` an overdue worker is
    killed (see _overdue); a caller that already holds the jobs lock passes False."""
    for _ in range(2):  # a stopped process is checked twice: it may have finished in between
        status = _read_status(folder)
        if status is None:
            return JobView("failed", error=error_record("status_unreadable"))
        state = status["state"]
        if state in ("done", "failed", "timed_out"):
            return JobView(state, status.get("error"), status.get("started_mono"))
        if state == "running":
            pid, start, since = status["pid"], status["proc_start"], status["started_mono"]
            if pid_alive(pid, start):
                if start is None and time.monotonic() - since > status["time_limit_s"] + UNVERIFIED_GRACE_S:
                    continue  # cannot be the worker (see UNVERIFIED_GRACE_S): treated as gone
                stopped = _overdue(folder, status, pid, start, since) if may_kill else None
                return stopped or JobView("running", started_mono=since)
        else:  # starting
            launch = _read_launch(folder)
            if launch is not None and pid_alive(*launch):
                stopped = _overdue(folder, status, *launch, status["submitted_mono"]) if may_kill else None
                return stopped or JobView("starting")
            waited = time.monotonic() - status["submitted_mono"]
            if launch is None and 0 <= waited <= STARTUP_GRACE_S:
                return JobView("starting")
    return JobView("dead", started_mono=status.get("started_mono"))


def read_job(home: Path, job_id: str) -> JobView | None:
    """The state of a job, or None if there is no such job. A job that looks missing or has no
    readable status is read again under the jobs lock, because a restart holds that lock while
    the folder is briefly renamed and rewritten."""
    folder = job_dir(home, job_id)
    view = job_view(folder) if folder.is_dir() else None
    if view is None or (view.error or {}).get("code") == "status_unreadable":
        with file_lock(jobs_root(home) / ".lock", shared=True):
            view = job_view(folder, may_kill=False) if folder.is_dir() else None
    return view


def launch_workers(home: Path, job_id: str) -> int | None:
    """The worker_processes setting the job was started with, as recorded in its params.json, or
    None when the file has none (a job started before it was recorded) or cannot be read."""
    payload = read_json(job_dir(home, job_id) / "params.json")
    value = payload.get("worker_processes") if isinstance(payload, dict) else None
    return value if type(value) is int and value >= 1 else None


def read_task(home: Path, job_id: str) -> str | None:
    """The task recorded in the job's params.json, or None. A missing or unreadable file is read
    again under the jobs lock, as in read_job, because a restart briefly renames the folder."""
    folder = job_dir(home, job_id)

    def recorded() -> str | None:
        payload = read_json(folder / "params.json")
        task = payload.get("task") if isinstance(payload, dict) else None
        return task if isinstance(task, str) else None

    task = recorded()
    if task is None:
        with file_lock(jobs_root(home) / ".lock", shared=True):
            task = recorded()
    return task


# ---- starting jobs ----


class Executor(ABC):
    """Starts ``flare-mcp-worker <task> <job folder>`` somewhere. Everything else about a job
    (claim, files, state) is the same for every executor; a SLURM executor would only start
    the same command through sbatch."""

    @abstractmethod
    def launch(self, task: str, folder: Path) -> None:
        """Start the worker for the job in ``folder`` so that it outlives this process."""


class LocalExecutor(Executor):
    """Runs the worker as a detached process on this machine."""

    def __init__(self, command: Sequence[str] | None = None):
        # -P keeps the current folder off the worker's import path.
        self.command = list(command) if command else [sys.executable, "-P", "-m", "flare_mcp.worker"]

    def launch(self, task: str, folder: Path) -> None:
        with _CHILDREN_LOCK:
            children = list(_CHILDREN)
        for pid in children:  # reap workers that have finished
            pid_alive(pid, None)
        with open(folder / "log.txt", "ab") as log:
            proc = subprocess.Popen(
                [*self.command, task, str(folder)],
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,  # own session: closing the client does not kill the job
                close_fds=True,
            )
        with _CHILDREN_LOCK:
            _CHILDREN[proc.pid] = proc
        try:
            write_atomic(folder / "launch.json", {"pid": proc.pid, "proc_start": process_start(proc.pid)})
        except BaseException:
            # Without its launch record the job would look dead and be started a second time
            # while this worker runs on, so this worker is stopped and reaped first.
            _signal_kill(proc.pid)
            proc.wait()  # not under the lock: it waits on a process
            with _CHILDREN_LOCK:
                # Only this worker's entry: another thread may have reaped and removed it, and its
                # pid may already belong to a newer worker.
                if _CHILDREN.get(proc.pid) is proc:
                    del _CHILDREN[proc.pid]
            raise


def _live_jobs(root: Path) -> int:
    count = 0
    for entry in root.iterdir():
        try:
            validate_job_id(entry.name)
        except InvalidInput:  # the lock file and folders being removed
            continue
        if entry.is_dir() and job_view(entry, may_kill=False).state in LIVE:
            count += 1
    return count


def submit(
    executor: Executor,
    config: Config,
    task: str,
    job_id: str,
    params: dict,
    *,
    done_is_stale: Callable[[], bool] | None = None,
    may_claim: Callable[[], bool] | None = None,
) -> JobView:
    """Start the job ``job_id`` unless it already exists, and return its state.

    An existing job that is starting, running or done is reused as it is. One that failed,
    timed out or died is started again, and so is a done one for which ``done_is_stale()``
    says its result can no longer be used; that check runs under the lock, so a job that
    finished a moment ago is not started again. New work is refused when the data folder is
    at its size cap or ``max_jobs`` jobs are running. ``may_claim()`` is asked right before the
    claim: if it says no (the caller has given up waiting), nothing is claimed; once it has
    said yes, the claim and the launch go ahead and the caller must not give up on them.
    """
    folder = job_dir(config.home, job_id)
    root = jobs_root(config.home)
    root.mkdir(parents=True, exist_ok=True)
    with file_lock(root / ".lock"):
        if folder.exists():
            view = job_view(folder, may_kill=False)
            stale = view.state == "done" and done_is_stale is not None and done_is_stale()
            if not (view.state in RESTARTABLE or stale):
                return view
        check_disk(config.home, config.max_disk_gb)
        running = _live_jobs(root)
        if running >= config.max_jobs:
            raise TooManyJobs(
                f"{running} {'job is' if running == 1 else 'jobs are'} already running, which is the limit set by "
                "FLARE_MCP_MAX_JOBS. Wait for one of them to finish (get_job reports their state) and call again."
            )
        if may_claim is not None and not may_claim():
            raise DeadlinePassed("The request ran out of time before its job could be started. Call it again.")
        # A leftover of a server killed right after the rename below is removed here, even
        # when the job folder itself is gone.
        aside = root / f".old-{job_id}"
        shutil.rmtree(aside, ignore_errors=True)
        if folder.exists():
            # Renamed aside in one step, so the folder name is free for the claim below. A worker
            # of the old job that is still exiting writes into the renamed folder: it works
            # inside its folder by relative paths (see worker.py).
            os.replace(folder, aside)
            shutil.rmtree(aside, ignore_errors=True)
        try:
            folder.mkdir()  # the claim
        except FileExistsError:
            return job_view(folder, may_kill=False)
        # worker_processes: the setting this job runs with (the worker inherits this server's
        # environment), kept so that any server can estimate the job's run time. Not in any id.
        write_atomic(
            folder / "params.json",
            {
                "task": task,
                "params": params,
                "time_limit_s": config.job_time_limit_s,
                "worker_processes": config.worker_processes,
            },
        )
        write_atomic(
            folder / "status.json",
            {
                "state": "starting",
                "submitted_at": time.time(),
                "submitted_mono": time.monotonic(),
                "time_limit_s": config.job_time_limit_s,
            },
        )
        try:
            executor.launch(task, folder)
        except OSError as exc:
            error = error_record("worker_start", exc, "start")
            write_atomic(folder / "status.json", {"state": "failed", "finished_at": time.time(), "error": error})
        return job_view(folder, may_kill=False)
