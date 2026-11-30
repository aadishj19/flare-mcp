"""Spike test: drive server.py through the SDK's own stdio client.

Run from the repo root:
  spikes/.envs/master312/bin/python spikes/v5_mcp/client_test.py

Prints one PASS/FAIL line per check (a) to (g). Uses a fresh temporary
jobs root, kills any leftover workers, and deletes the folder at the end.
"""

import logging
import os
import shutil
import signal
import sys
import tempfile
import time
from pathlib import Path

import anyio
from mcp import Client, StdioServerParameters
from mcp.client.stdio import stdio_client

HERE = Path(__file__).resolve().parent
SERVER = HERE / "server.py"
JOBS_ROOT = Path(tempfile.mkdtemp(prefix="v5_mcp_jobs_"))
SERVER_STDERR = JOBS_ROOT / "server_stderr.txt"

results: list[str] = []


class WireJunk(logging.Handler):
    """Collects non-JSON lines the stdio client found on the server's stdout."""

    lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        if record.exc_info and record.exc_info[1] is not None:
            self.lines.append(str(record.exc_info[1]).split("input_value=")[-1].split(", input_type")[0])


stdio_logger = logging.getLogger("mcp.client.stdio")
stdio_logger.addHandler(WireJunk())
stdio_logger.propagate = False  # keep the tracebacks out of the report


def report(name: str, ok: bool, detail: str) -> None:
    line = f"{'PASS' if ok else 'FAIL'} ({name}) {detail}"
    results.append(line)
    print(line, flush=True)


def make_client(inline_wait: float, errlog) -> Client:
    params = StdioServerParameters(
        command=sys.executable,
        args=[str(SERVER)],
        env={"FLARE_JOBS_ROOT": str(JOBS_ROOT), "FLARE_INLINE_WAIT": str(inline_wait)},
    )
    # Passing the transport (not the params) lets us capture the server's stderr.
    return Client(stdio_client(params, errlog=errlog))


def find_pids(*needles: str) -> list[int]:
    """Live (non-zombie) pids whose command line contains every needle."""
    pids = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            cmdline = (entry / "cmdline").read_bytes().replace(b"\0", b" ").decode()
            state = (entry / "stat").read_text().rsplit(")", 1)[1].split()[0]
        except OSError:
            continue
        if state != "Z" and all(n in cmdline for n in needles):
            pids.append(int(entry.name))
    return pids


def server_pids() -> list[int]:
    """Server processes started by this test (matched on the jobs root in their env)."""
    pids = []
    for pid in find_pids(str(SERVER)):
        try:
            if str(JOBS_ROOT).encode() in Path(f"/proc/{pid}/environ").read_bytes():
                pids.append(pid)
        except OSError:
            pass
    return pids


def texts(result) -> list[str]:
    return [c.text for c in result.content if c.type == "text"]


def job_id_from(result) -> str | None:
    for t in texts(result):
        if t.startswith("Job "):
            return t.split()[1]
    return None


async def main() -> None:
    errlog = open(SERVER_STDERR, "w")

    # ---- Session 1: long inline wait, for (a), (b), (f), (g) ----
    t0 = time.perf_counter()
    async with make_client(inline_wait=60, errlog=errlog) as client:
        startup = time.perf_counter() - t0
        tools = await client.list_tools()
        names = sorted(t.name for t in tools.tools)
        report(
            "a",
            names == ["get_job", "slow_plot"],
            f"tools={names} startup={startup:.2f}s protocol={client.protocol_version}",
        )

        res = await client.call_tool("slow_plot", {"seconds": 1})
        types_ = [c.type for c in res.content]
        path_lines = [t for t in texts(res) if t.startswith("Saved plot: ")]
        plot_path = Path(path_lines[0].removeprefix("Saved plot: ")) if path_lines else None
        log = (plot_path.parent / "log.txt").read_text() if plot_path else ""
        worker_noise_in_log = "WORKER STDOUT noise" in log and "WORKER STDERR noise" in log
        report(
            "b",
            not res.is_error
            and "image" in types_
            and plot_path is not None
            and plot_path.exists()
            and worker_noise_in_log,
            f"types={types_} file_exists={bool(plot_path and plot_path.exists())} "
            f"worker_prints_in_log={worker_noise_in_log}",
        )

        rejections = []
        for bad in ["../x", "abc"]:
            r = await client.call_tool("get_job", {"job_id": bad})
            rejections.append((bad, r.is_error, texts(r)[0][:70]))
        report("f", all(is_err for _, is_err, _ in rejections), f"{rejections}")

        image_blocks = [c for c in res.content if c.type == "image"]
        mime = image_blocks[0].mime_type if image_blocks else None
        report(
            "g",
            True,
            f"content block types={types_} image mime={mime} "
            f"structured_content present={res.structured_content is not None} is_error={res.is_error}",
        )

    # ---- Session 2: short inline wait, for (c) and (d) ----
    async with make_client(inline_wait=2, errlog=errlog) as client:
        await client.list_tools()
        first = await client.call_tool("slow_plot", {"seconds": 20})
        job_id = job_id_from(first)
        running = any("still running" in t for t in texts(first))
        job_dir = JOBS_ROOT / job_id if job_id else None
        workers = find_pids("worker.py", str(job_dir)) if job_dir else []
        report("c", bool(job_id) and running and len(workers) == 1, f"job_id={job_id} text={texts(first)}")

        second = await client.call_tool("slow_plot", {"seconds": 20})
        workers = find_pids("worker.py", str(job_dir)) if job_dir else []
        report(
            "d",
            job_id_from(second) == job_id and len(workers) == 1,
            f"same_id={job_id_from(second) == job_id} worker_pids={workers}",
        )
        servers_during = server_pids()

    # ---- (e): server gone, worker alive, new session picks the job up ----
    servers_after = server_pids()
    workers_after = find_pids("worker.py", str(job_dir)) if job_dir else []
    async with make_client(inline_wait=2, errlog=errlog) as client:
        await client.list_tools()
        final = None
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            r = await client.call_tool("get_job", {"job_id": job_id})
            if any("done" in t for t in texts(r)) or r.is_error:
                final = r
                break
            await anyio.sleep(1)
    final_types = [c.type for c in final.content] if final else None
    report(
        "e",
        bool(servers_during)
        and not servers_after
        and workers_after == workers
        and final is not None
        and not final.is_error
        and "image" in final_types,
        f"server_pids_during={servers_during} server_pids_after_close={servers_after} "
        f"worker_alive_after_close={workers_after} final_types={final_types}",
    )
    errlog.close()

    # Not a pass/fail check: where did the server's OWN stray prints end up?
    stderr_text = SERVER_STDERR.read_text()
    print(
        "INFO server stray prints: "
        f"flushed->stderr={'stray print FLUSHED' in stderr_text} "
        f"unflushed->stderr={'stray print UNFLUSHED' in stderr_text} "
        f"non-JSON lines the client saw on the wire={WireJunk.lines}"
    )


def cleanup() -> None:
    leftovers = find_pids("worker.py", str(JOBS_ROOT))
    for pid in leftovers:
        os.kill(pid, signal.SIGKILL)
    print(f"cleanup: killed leftover workers {leftovers}; server stderr was:")
    print("  " + SERVER_STDERR.read_text().replace("\n", "\n  ").rstrip())
    shutil.rmtree(JOBS_ROOT, ignore_errors=True)


if __name__ == "__main__":
    print(f"jobs root: {JOBS_ROOT}")
    try:
        anyio.run(main)
    finally:
        cleanup()
    print("\nSUMMARY")
    print("\n".join(results))
