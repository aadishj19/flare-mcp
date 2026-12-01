"""MCP tool definitions. No science code lives here."""

import base64
import os
import sys
import threading
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Any

import anyio
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import CallToolResult, ImageContent, TextContent
from pydantic import WithJsonSchema

# Tool arguments are typed loosely so that every value reaches validation.py, whose messages
# never echo a path. The SDK's own type check would reject a wrong type first, with a message
# that repeats the input. The published input schema still gives each argument its type.
_TEXT = Annotated[Any, WithJsonSchema({"type": "string"})]
_INT = Annotated[Any, WithJsonSchema({"type": "integer"})]
_OPTIONAL_INT = Annotated[Any, WithJsonSchema({"anyOf": [{"type": "integer"}, {"type": "null"}]})]

from flare_mcp import __version__, derived, executor, store
from flare_mcp.config import Config, ConfigError, load_config
from flare_mcp.tasks import flares, observations
from flare_mcp.validation import InvalidInput, validate_job_id

# Errors whose message is written for the user. Anything else is a bug and is not dressed up.
_USER_ERRORS = (
    InvalidInput,
    ConfigError,
    observations.NameNotResolved,
    observations.ArchiveError,
    store.DiskFull,
    executor.TooManyJobs,
    executor.DeadlinePassed,
)
EXECUTOR: executor.Executor = executor.LocalExecutor()
_POLL_S = 0.5
# The screen-size preview of the overview plot that a finished result shows in the chat. A file
# larger than this is not what the worker writes, so it is not attached.
_PREVIEW = "/overview_preview.png"
_MAX_IMAGE_BYTES = 1_000_000
NO_POLLING = (
    "The job runs by itself on this machine and keeps running if the client is closed. Do not call get_job "
    "in a loop: check once, or let the user come back to it later."
)
# From the timings in docs/verification.md.
TYPICAL_RUN_TIME = (
    "the archive search takes 11 to 12 s and the detection 4 to 9 s, plus the download (2 MB at 120 s, 11.5 MB "
    "at 20 s) and the plots"
)
_STOPPED = {
    "timed_out": "The job reached its time limit, set by FLARE_MCP_JOB_TIME_LIMIT_S, and was stopped.",
    "dead": "The worker process of this job stopped without recording a result. It may have been killed or "
    "run out of memory.",
}


@asynccontextmanager
async def _stdout_to_stderr(_server: MCPServer) -> AsyncIterator[None]:
    # While serving, the SDK points file descriptor 1 at stderr, but text still sitting in
    # Python's sys.stdout buffer would be flushed onto the protocol stream after the SDK
    # restores descriptor 1 at shutdown. So the server's own stdout goes to stderr, and stays
    # there: an archive call the server gave up on may still print after serving has ended.
    sys.stdout.flush()
    sys.stdout = sys.stderr
    yield


mcp = MCPServer("flare-mcp", version=__version__, lifespan=_stdout_to_stderr)


def _as_text(result: dict) -> str:
    """The whole result as plain text, so a client that ignores structured data loses nothing."""
    lines = [result["summary"]]
    for row in result["observations"]:
        status = "analysable" if row["analysable"] else f"not analysable ({row['reason']})"
        lines.append(
            f"sector {row['sector']}, {row['cadence_s']} s, {row['author']}, {row['year']}, "
            f"{status}, {row['product']}"
        )
    lines.extend(f"Warning: {w}" for w in result["warnings"])
    prov = result["provenance"]
    lines.append(
        f"Target {prov['target']!r} is TIC {prov['tic_id']}. Archive search made {prov['searched_at']} "
        f"with lightkurve {prov['lightkurve_version']}, "
        f"{'read from the local cache' if prov['from_cache'] else 'fresh from MAST'}. "
        f"Listed by flare-mcp {prov['flare_mcp_version']}."
    )
    return "\n".join(lines)


@mcp.tool()
async def find_observations(target: _TEXT) -> CallToolResult:
    """List the TESS light curves that exist for one star. Downloads nothing.

    target: a TIC id written as 'TIC 441420236', or a star name such as 'AU Mic' made of
    letters, digits, spaces and + - . ' characters. A name is turned into sky coordinates by
    MAST and accepted only if exactly one TIC star lies within 1 arcsec of them; otherwise the
    call fails and you should ask the user for the TIC id. The match is by position only, so
    for a cluster or a multiple system ask for the TIC id. Only light curves of that one star
    are listed, never those of neighbouring stars.

    Each row gives the sector, the cadence in seconds, the pipeline that made the light curve
    (author), the year, the product file name, and whether this server can analyse it with a
    reason. Only SPOC light curves at 20 s and 120 s cadence can be analysed. Full-frame-image
    products and other pipelines are listed but marked not analysable. Kepler and K2 data are
    not listed.

    A fresh archive search takes 11 to 12 s, and looking up a star name adds to that. Searches
    are cached for a few days, and the result says whether it came from the cache and when the
    search was made. This tool does not detect flares.
    """
    try:
        timeout = load_config().archive_timeout_s
        # On expiry the error goes back at once and the stuck thread is left to end by itself.
        with anyio.move_on_after(timeout) as deadline:
            result = await anyio.to_thread.run_sync(observations.find_observations, target, abandon_on_cancel=True)
    except _USER_ERRORS as exc:
        raise ToolError(str(exc)) from exc
    if deadline.cancelled_caught:
        raise ToolError(f"The archive did not answer within {timeout:g} s. Try again later.")
    return CallToolResult(content=[TextContent(type="text", text=_as_text(result))], structured_content=result)


# ---- detect_flares and get_job ----


def _number(value: object, spec: str) -> str:
    return "unknown" if value is None else format(value, spec)


def _arguments(values: dict) -> str:
    return ", ".join(f"{k}={v!r}" for k, v in values.items())


DERIVED_LINE = "Computed by flare-mcp, not by a library"


def _compact(result: dict, job_id: str | None, warnings: list[str]) -> dict:
    """What a reply carries: the stored result without the long provenance, which stays in
    runs/<run id>/provenance.json (library defaults in effect, every library version, cadence
    counts per step, the full definitions of the derived numbers)."""
    prov = result["provenance"]
    libraries = prov["libraries"]
    calls = [
        f"{s['call']}({_arguments(s['arguments'])})" + (" [diagnostic: close-up plots only]" if s["diagnostic"] else "")
        for s in prov["steps"]
    ]
    rows = result["top_flares"]
    library = result["flare_columns"]  # AltaiPony's columns, there even when no flare was found
    table = {
        "columns": ["flare", *library, *derived.SHORT],
        "rows": [
            [row["flare"], *(row[c] for c in library), *(row["derived_by_flare_mcp"][n] for n in derived.SHORT)]
            for row in rows
        ],
    }
    return {
        "summary": result["summary"],
        "top_flares": table,
        "derived_by_flare_mcp": {name: f"{DERIVED_LINE}: {short}" for name, short in derived.SHORT.items()},
        "warnings": warnings + result["warnings"],
        "notes": result["notes"],
        "files": {
            "folder": f"runs/{prov['run_id']}/",
            "names": [f.removeprefix(f"runs/{prov['run_id']}/") for f in result["files"]],
        },
        "provenance": {
            "run_id": prov["run_id"],
            "tic_id": prov["tic_id"],
            "mission": prov["mission"],
            "sector": prov["sector"],
            "cadence_s": prov["cadence_s"],
            "data_file": prov["data_file"],
            "data_checksum": prov["data_checksum"],
            "calls": calls,
            "altaipony_commit": libraries.get("altaipony", {}).get("commit"),
            "afino_commit": libraries.get("afino", {}).get("commit"),
            "lightkurve_version": libraries.get("lightkurve", {}).get("version"),
            "flare_mcp_version": prov["flare_mcp_version"],
            "full_record": f"runs/{prov['run_id']}/provenance.json",
        },
        "job_id": job_id,
        "state": "done",
    }


def _flares_text(reply: dict) -> str:
    """The compact reply as short text. Numbers are rounded for reading; flares.csv holds every
    flare at full precision."""
    lines = [reply["summary"]]
    table = reply["top_flares"]
    for row in (dict(zip(table["columns"], values)) for values in table["rows"]):
        mine = row
        lines.append(
            f"flare {row['flare']}: {row['tstart']:.6f} to {row['tstop']:.6f} BTJD, {row['dur'] * 1440:.1f} min, "
            f"ampl {_number(row['ampl_rec'], '.4g')}, ED {_number(row['ed_rec'], '.4g')} +- "
            f"{_number(row['ed_rec_err'], '.2g')} s, peak* {_number(mine['tpeak'], '.6f')}, "
            f"S/N* {_number(mine['peak_snr'], '.3g')}, cadences* {mine['n_cadences']}"
        )
    lines.append(
        "Start, stop, amplitude (ampl_rec) and equivalent duration (ED, ed_rec) come from AltaiPony's flare table; "
        "the duration is AltaiPony's dur converted from days to minutes. * " + DERIVED_LINE + ": "
        + "; ".join(f"{name} = {short}" for name, short in derived.SHORT.items())
        + ". All rounded here; flares.csv has every value at full precision, dur in days."
    )
    lines.extend(f"Warning: {w}" for w in reply["warnings"])
    lines.extend(f"Note: {n}" for n in reply["notes"])
    prov = reply["provenance"]
    lines.append(
        f"TIC {prov['tic_id']}, {prov['mission']} sector {prov['sector']}, {prov['cadence_s']} s. "
        f"Data file {prov['data_file']}, {prov['data_checksum']}."
    )
    lines.extend(f"Call: {call}" for call in prov["calls"])
    lines.append(
        f"AltaiPony commit {prov['altaipony_commit']}, AFINO commit {prov['afino_commit']}, lightkurve "
        f"{prov['lightkurve_version']}, flare-mcp {prov['flare_mcp_version']}. Run id {prov['run_id']}."
    )
    files = reply["files"]
    lines.append(f"Files in {files['folder']} of the flare-mcp data folder: {', '.join(files['names'])}.")
    lines.append("The publishable figures are the PDF and PNG files; overview_preview.png is a screen-size copy.")
    lines.append(
        f"The full record (library defaults in effect, all library versions, cadences after each step, full "
        f"definitions of the derived numbers) is in {prov['full_record']}."
    )
    return "\n".join(lines)


def _read_png(config: Config, result: dict) -> bytes | None:
    """The preview of the overview plot, or None if it is missing, unreadable or too large.
    Reads at most one byte more than the limit."""
    name = next((f for f in result["files"] if f.endswith(_PREVIEW)), None)
    if name is None:
        return None
    try:
        with open(config.home / name, "rb") as handle:
            data = handle.read(_MAX_IMAGE_BYTES + 1)
    except OSError:
        return None
    return data if len(data) <= _MAX_IMAGE_BYTES and data.startswith(b"\x89PNG") else None


async def _finished(config: Config, result: dict, job_id: str | None, warnings: list[str]) -> CallToolResult:
    shown = _compact(result, job_id, warnings)
    content: list = [TextContent(type="text", text=_flares_text(shown))]
    png = await anyio.to_thread.run_sync(_read_png, config, result)
    if png is not None:
        content.append(ImageContent(type="image", data=base64.b64encode(png).decode("ascii"), mime_type="image/png"))
    return CallToolResult(content=content, structured_content=shown)


def _reply(summary: str, data: dict, warnings: list[str]) -> CallToolResult:
    text = "\n".join([summary, *(f"Warning: {w}" for w in warnings)])
    structured = {"summary": summary, **data, "warnings": warnings}
    return CallToolResult(content=[TextContent(type="text", text=text)], structured_content=structured)


def _waiting(job_id: str, view: executor.JobView, warnings: list[str]) -> CallToolResult:
    since = f", started {time.monotonic() - view.started_mono:.0f} s ago" if view.started_mono else ""
    summary = (
        f"Job {job_id} is {view.state}{since}. {NO_POLLING} Typical run time: {TYPICAL_RUN_TIME}. Check once "
        f"after about a minute with get_job(job_id='{job_id}'). Calling detect_flares again with the same "
        "arguments finds the same job."
    )
    return _reply(summary, {"job_id": job_id, "state": view.state}, warnings)


def _gone(job_id: str, warnings: list[str]) -> CallToolResult:
    summary = (
        f"Job {job_id} finished, but its stored result is no longer available (its files were removed or its "
        "data file changed). Calling detect_flares again with the same arguments computes it again."
    )
    return _reply(summary, {"job_id": job_id, "state": "done", "result_available": False}, warnings)


def _stopped(job_id: str, view: executor.JobView, params: dict | None) -> tuple[str, dict]:
    """What a failed, timed-out or dead job reports: the reason from the fixed vocabulary, the
    stage, the exception class name and where the full log is. Never text from the log."""
    reason = executor.describe(view.error, params, job_id) if view.error else _STOPPED.get(view.state, "")
    log_file = f"jobs/{job_id}/log.txt"
    summary = (
        f"Job {job_id} {view.state.replace('_', ' ')}: {reason} Calling detect_flares again with the same "
        f"arguments starts it again. The full log is {log_file} in the flare-mcp data folder."
    )
    data = {
        "job_id": job_id,
        "state": view.state,
        "stage": (view.error or {}).get("stage"),
        "error_class": (view.error or {}).get("class"),
        "log_file": log_file,
    }
    return summary, data


class _Gate:
    """Decides, once and for both sides, whether a submission may still claim its job or the
    request has given up waiting for it."""

    def __init__(self, deadline: float):
        self._lock = threading.Lock()
        self._deadline = deadline
        self._claimed = self._given_up = False

    def claim(self) -> bool:
        """Asked by the submission right before the claim."""
        with self._lock:
            if self._given_up or time.monotonic() > self._deadline:
                self._given_up = True
                return False
            self._claimed = True
            return True

    def give_up(self) -> bool:
        """Asked by the request when its wait expires. False if the job was already claimed."""
        with self._lock:
            if self._claimed:
                return False
            self._given_up = True
            return True


def _prepare(config: Config, args: tuple) -> tuple[dict, dict | None]:
    prepared = flares.prepare(*args)
    return prepared, flares.find_run(config.home, prepared["params"]["run_id"])


@mcp.tool()
async def detect_flares(
    target: _TEXT,
    sector: _INT,
    cadence: _INT,
    method: _TEXT = "altaipony",
    n1: _OPTIONAL_INT = None,
    n2: _OPTIONAL_INT = None,
    n3: _OPTIONAL_INT = None,
) -> CallToolResult:
    """Find flares in one TESS light curve of one star with AltaiPony, and return a flare table.

    target: a TIC id such as 'TIC 441420236' or a star name such as 'AU Mic', as for
    find_observations. sector: the TESS sector. cadence: 120 or 20 (seconds); call
    find_observations first to see which sectors and cadences exist. Only SPOC light curves
    are analysed. method: only 'altaipony'.

    Which library does what: lightkurve reads the SPOC file, removes cadences with the quality
    flags of quality_bitmask 17087 and drops cadences without flux or without a flux
    uncertainty; AltaiPony detrends the PDCSAP flux and finds the flares. Start, stop,
    duration, amplitude and equivalent duration with its uncertainty come unchanged from
    AltaiPony's flare table. Three numbers are derived by flare-mcp and are labelled so in the
    result: the peak time (time of the highest detrended flux in the flare), the peak
    signal-to-noise (largest value of (detrended flux minus AltaiPony's iterative median)
    divided by AltaiPony's detrended flux uncertainty, over the flare) and the number of
    cadences of the flare. The peak time and peak signal-to-noise include the last cadence of
    the flare; AltaiPony's amplitude does not.

    n1, n2, n3: optional detection thresholds passed to AltaiPony's find_flares (N1 and N2 in
    units of the noise, 2 to 10 and 1 to 10; N3 the number of consecutive points, 2 to 30).
    Leave them out to use the settings that were checked against published flare catalogues:
    N1=3, N2=2, N3=2 at 120 s and N1=3, N2=2, N3=3 at 20 s. At 20 s a maximum window
    (max_window=60) is set, and with a maximum window AltaiPony does not use N2, so n2 cannot
    be given at 20 s. A changed value gives a new run.

    The reply is kept short: a summary, the 10 flares with the largest equivalent duration,
    warnings, notes, a compact provenance (data file and checksum, the arguments passed to each
    library call, the AltaiPony and AFINO commits, the lightkurve and flare-mcp versions, run
    id) and the paths of the files, relative to the flare-mcp data folder: the full flare table,
    the detrended light curve, the plots (an overview and a close-up with raw flux, background
    and quality flags for each of the 5 largest flares) and provenance.json, the full record
    with the library defaults in effect for every call and every library version. The text
    block shows the numbers rounded for reading; flares.csv holds them at full precision. Read
    the warnings: a flare from a neighbouring star in the same aperture is not ruled out.

    Run time: the first call for a sector searches the archive (11 to 12 s), downloads the
    light curve (2 MB at 120 s, 11.5 MB at 20 s) and detects (4 to 9 s). A finished run is
    stored and returned at once by a repeated call. If the work is not done within the inline
    wait, the answer is a job id instead. The job runs by itself on this machine and keeps
    running if the client is closed. Do not call get_job in a loop: check once after about a
    minute, or let the user come back to it later. Calling detect_flares again with the same
    arguments finds the same job; only one job runs for one request.

    This tool does not test for quasi-periodic pulsations and does not estimate completeness.
    """
    entered = time.monotonic()
    args = (target, sector, cadence, method, n1, n2, n3)
    view = None
    try:
        config = load_config()
        deadline = entered + config.archive_timeout_s
        # Preparation (name lookup) may be abandoned at the deadline; it never starts a job.
        with anyio.move_on_after(config.archive_timeout_s) as scope:
            prepared, run = await anyio.to_thread.run_sync(_prepare, config, args, abandon_on_cancel=True)
        if not scope.cancelled_caught:
            warnings = flares.request_warnings(prepared["params"])
            if run is not None:
                return await _finished(config, run, None, warnings)
            # The claim is the point of no return. The submission asks gate.claim() right before
            # claiming; once it has said yes, an expired wait does not abandon the job: the
            # answer is its id, as for any job still running.
            gate, finished, outcome = _Gate(deadline), threading.Event(), {}

            def submission() -> None:
                try:
                    outcome["view"] = flares.submit(EXECUTOR, config, prepared, gate.claim)
                except BaseException as exc:  # handed to the request below
                    outcome["error"] = exc
                finally:
                    finished.set()

            threading.Thread(target=submission, daemon=True).start()
            with anyio.move_on_after(max(0.0, deadline - time.monotonic())) as scope:
                await anyio.to_thread.run_sync(finished.wait, abandon_on_cancel=True)
            if scope.cancelled_caught and not gate.give_up():
                await anyio.to_thread.run_sync(finished.wait)  # claimed: wait for the launch to finish
            if finished.is_set():
                if "error" in outcome:
                    raise outcome["error"]
                view = outcome["view"]
    except _USER_ERRORS as exc:
        raise ToolError(str(exc)) from exc
    if scope.cancelled_caught and view is None:
        raise ToolError(
            f"The request could not be completed within {config.archive_timeout_s:g} s (the archive did not "
            "answer, or the server was busy), so no job was started. Try again later."
        )
    job_id = prepared["job_id"]
    result = None
    waited_until = entered + config.inline_wait_s
    while view is not None and view.state in executor.LIVE and time.monotonic() < waited_until:
        await anyio.sleep(_POLL_S)
        view, _, result = await anyio.to_thread.run_sync(flares.job_outcome, config.home, job_id)
        if result is not None:
            break
    if result is None:
        view, _, result = await anyio.to_thread.run_sync(flares.job_outcome, config.home, job_id)
    if result is not None:
        return await _finished(config, result, job_id, warnings)
    if view is None:
        raise ToolError(f"Job {job_id} could not be found. Call detect_flares again.")
    if view.state in executor.LIVE:
        return _waiting(job_id, view, warnings)
    if view.state == "done":
        return _gone(job_id, warnings)
    summary = _stopped(job_id, view, prepared["params"])[0]
    raise ToolError("\n".join([summary, *(f"Warning: {w}" for w in warnings)]))


@mcp.tool()
async def get_job(job_id: _TEXT) -> CallToolResult:
    """Report the state of a job that detect_flares started, with its result when it is done.

    job_id: the 16-character id that detect_flares returned. The state is one of starting,
    running, done, failed, timed_out (stopped at the job time limit) or dead (the worker process
    ended without recording a result, for example because it was killed). For a done job the
    full detect_flares result is returned, read with the same checks as a repeated
    detect_flares call; if it is no longer available, calling detect_flares again with the same
    arguments computes it again. For a failed, timed-out or dead job the reason, the stage that
    failed, the exception class name and the name of the job's log file are returned; calling
    detect_flares again with the same arguments starts the job again.

    A job runs by itself on this machine and keeps running if the client is closed. Do not call
    get_job in a loop: a first run of one sector needs the archive search (11 to 12 s), the
    download and the detection (4 to 9 s), so check once after about a minute, or let the user
    come back to it later.
    """
    try:
        config = load_config()
        validate_job_id(job_id)
    except _USER_ERRORS as exc:
        raise ToolError(str(exc)) from exc
    view, params, result = await anyio.to_thread.run_sync(flares.job_outcome, config.home, job_id)
    if view is None:
        raise ToolError(f"There is no job with id {job_id}. Job ids come from detect_flares.")
    warnings = flares.request_warnings(params)
    if result is not None:
        return await _finished(config, result, job_id, warnings)
    if view.state in executor.LIVE:
        return _waiting(job_id, view, warnings)
    if view.state == "done":
        return _gone(job_id, warnings)
    summary, data = _stopped(job_id, view, params)
    return _reply(summary, data, warnings)


def main() -> None:
    """Entry point of the ``flare-mcp`` command: serve over stdio."""
    try:
        load_config()  # a bad FLARE_MCP_* variable stops the server here, not on every call
    except ConfigError as exc:
        raise SystemExit(f"flare-mcp: {exc}") from None  # printed on stderr, exit status 1
    mcp.run("stdio")
    # Idle worker threads are told to stop when serving ends and finish within moments, so they
    # get a short wait. A thread still alive after it is a call the server gave up on.
    grace_ends = time.monotonic() + 1.0
    for thread in _stuck_threads():
        thread.join(max(0.0, grace_ends - time.monotonic()))
    if _stuck_threads():
        # An archive call the server gave up on (see archive_timeout_s) is still waiting.
        # Python would wait for it before exiting, so leave without waiting.
        sys.stderr.flush()
        os._exit(0)


def _stuck_threads() -> list[threading.Thread]:
    """Threads other than the main one that would keep the interpreter from exiting."""
    return [t for t in threading.enumerate() if t is not threading.main_thread() and not t.daemon and t.is_alive()]


if __name__ == "__main__":
    main()
