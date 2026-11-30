"""Spike MCP stdio server: hands slow work to a detached worker process.

Environment:
  FLARE_JOBS_ROOT    folder that holds one sub-folder per job (required for tests)
  FLARE_INLINE_WAIT  seconds slow_plot waits before answering "still running" (default 10)
"""

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import anyio
from mcp.server.mcpserver import Image, MCPServer
from mcp.server.mcpserver.exceptions import ToolError

JOBS_ROOT = Path(os.environ.get("FLARE_JOBS_ROOT", Path(tempfile.gettempdir()) / "flare-mcp-jobs"))
INLINE_WAIT = float(os.environ.get("FLARE_INLINE_WAIT", "10"))
WORKER = Path(__file__).with_name("worker.py")
JOB_ID_RE = re.compile(r"^[0-9a-f]{16}$")

mcp = MCPServer("flare-spike")


def make_job_id(tool: str, args: dict) -> str:
    key = json.dumps({"tool": tool, "args": args}, sort_keys=True)
    return hashlib.sha256(key.encode()).hexdigest()[:16]


def read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def pid_alive(pid: int) -> bool:
    # If the worker is our own child and has exited, reap it (otherwise it
    # stays a zombie, and os.kill(pid, 0) would still say "alive").
    try:
        done_pid, _ = os.waitpid(pid, os.WNOHANG)
        if done_pid == pid:
            return False
    except ChildProcessError:
        pass  # not our child (e.g. started by an earlier server process)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def job_state(job_dir: Path) -> str:
    status = read_json(job_dir / "status.json") or {}
    state = status.get("state", "starting")
    if state == "running" and not pid_alive(status["pid"]):
        return "dead"
    return state


def start_job(job_dir: Path, seconds: int) -> None:
    (job_dir / "params.json").write_text(json.dumps({"seconds": seconds}))
    (job_dir / "status.json").write_text(json.dumps({"state": "starting"}))
    with open(job_dir / "log.txt", "ab") as log:
        subprocess.Popen(
            [sys.executable, str(WORKER), str(job_dir)],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,  # own process group: survives the client killing ours
        )


def job_answer(job_id: str, job_dir: Path, state: str) -> list[str | Image]:
    if state == "done":
        result = read_json(job_dir / "result.json") or {}
        plot = Path(result["plot_path"])
        return [f"Job {job_id} done. {result['summary']}", Image(path=plot), f"Saved plot: {plot}"]
    if state in ("failed", "dead"):
        log_tail = (job_dir / "log.txt").read_text()[-500:]
        return [f"Job {job_id} {state}. Log tail:\n{log_tail}"]
    return [f"Job {job_id} still running (state: {state}). Call get_job with job_id={job_id}."]


@mcp.tool()
async def slow_plot(seconds: int) -> list[str | Image]:
    """Run a slow plotting job. Returns the plot, or a job id if it takes too long."""
    # Deliberate stray prints: do they stay off the protocol stream?
    # (The SDK points fd 1 at stderr while serving, but Python buffers print.)
    print("SERVER stray print FLUSHED", flush=True)
    print("SERVER stray print UNFLUSHED")

    job_id = make_job_id("slow_plot", {"seconds": seconds})
    job_dir = JOBS_ROOT / job_id
    JOBS_ROOT.mkdir(parents=True, exist_ok=True)
    try:
        job_dir.mkdir()  # atomic claim: only one caller can create it
        start_job(job_dir, seconds)
    except FileExistsError:
        pass  # someone already claimed this job; reuse it

    deadline = time.monotonic() + INLINE_WAIT
    state = job_state(job_dir)
    while state in ("starting", "running") and time.monotonic() < deadline:
        await anyio.sleep(0.2)
        state = job_state(job_dir)
    return job_answer(job_id, job_dir, state)


@mcp.tool()
async def get_job(job_id: str) -> list[str | Image]:
    """Report the state of a job started by slow_plot, with its result when done."""
    if not JOB_ID_RE.fullmatch(job_id):
        raise ToolError(f"invalid job id {job_id!r}: expected 16 lowercase hex characters")
    job_dir = JOBS_ROOT / job_id
    if not job_dir.is_dir():
        raise ToolError(f"unknown job id {job_id}")
    return job_answer(job_id, job_dir, job_state(job_dir))


if __name__ == "__main__":
    mcp.run("stdio")
