"""MCP tool definitions. No science code lives here."""

import base64
import json
import math
import os
import sys
import threading
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Annotated, Any, NamedTuple, NoReturn

import anyio
from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError, UnexpectedToolError
from mcp.shared.exceptions import MCPError
from mcp.types import CallToolResult, ImageContent, InputRequiredResult, TextContent
from mcp_types.jsonrpc import INVALID_PARAMS
from pydantic import AnyUrl, ValidationError, WithJsonSchema

# Tool arguments are typed loosely so that every value reaches validation.py, whose messages
# never echo a path. The SDK's own type check would reject a wrong type first, with a message
# that repeats the input. The published input schema still gives each argument its type.
_TEXT = Annotated[Any, WithJsonSchema({"type": "string"})]
_INT = Annotated[Any, WithJsonSchema({"type": "integer"})]
_OPTIONAL_INT = Annotated[Any, WithJsonSchema({"anyOf": [{"type": "integer"}, {"type": "null"}]})]
_TEXT_LIST = Annotated[Any, WithJsonSchema({"type": "array", "items": {"type": "string"}})]
_NUMBER = Annotated[Any, WithJsonSchema({"type": "number"})]
_OPTIONAL_INT_LIST = Annotated[
    Any, WithJsonSchema({"anyOf": [{"type": "array", "items": {"type": "integer"}}, {"type": "null"}]})
]

from flare_mcp import (
    __version__,
    completeness_procedure,
    derived,
    executor,
    qpp_procedure,
    rank_procedure,
    store,
    survey_procedure,
)
from flare_mcp.config import Config, ConfigError, allowed_range, load_config
from flare_mcp.tasks import completeness, flares, observations, qpp, rank, survey
from flare_mcp.validation import InvalidInput, validate_job_id, validate_target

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


def _argument_problem(name: str, cause: ValidationError, properties: dict) -> str:
    """The reply to arguments that the SDK's own check refused, such as a missing one. It names
    the arguments only: pydantic's text would repeat every value the client sent."""
    problems = set()
    for err in cause.errors(include_url=False, include_context=False, include_input=False):
        loc = err["loc"]
        argument = loc[0] if loc and loc[0] in properties else "an argument"
        problems.add((str(argument), "is required." if err["type"] == "missing" else "was not accepted."))
    return f"{name}: " + " ".join(f"{argument} {what}" for argument, what in sorted(problems))


class _Server(MCPServer):
    """The SDK's server, with error replies that never repeat what the client sent: an unknown
    tool name, the other arguments of a call that misses one, a resource URI or a prompt name.
    flare-mcp has no resources and no prompts, so those requests are refused with a fixed text."""

    async def call_tool(
        self, name: str, arguments: dict[str, Any], context: Context | None = None
    ) -> CallToolResult | InputRequiredResult:
        schemas = {tool.name: tool.input_schema.get("properties", {}) for tool in await self.list_tools()}
        if name not in schemas:
            raise ToolError("There is no tool with that name. The tools are: " + ", ".join(sorted(schemas)) + ".")
        try:
            return await super().call_tool(name, arguments, context)
        except UnexpectedToolError:
            raise
        except ToolError as exc:
            if isinstance(exc.__cause__, ValidationError):
                # The cause stays the ValidationError, so the SDK still logs the field names.
                raise ToolError(_argument_problem(name, exc.__cause__, schemas[name])) from exc.__cause__
            raise

    async def read_resource(self, uri: AnyUrl | str, context: Context | None = None) -> NoReturn:
        # An MCPError reaches the client as it is; a ResourceError would get the URI attached.
        raise MCPError(INVALID_PARAMS, "This server has no resources.")

    async def get_prompt(
        self, name: str, arguments: dict[str, Any] | None = None, context: Context | None = None
    ) -> NoReturn:
        raise MCPError(INVALID_PARAMS, "This server has no prompts.")


mcp = _Server("flare-mcp", version=__version__, lifespan=_stdout_to_stderr)


def _as_text(result: dict) -> str:
    """The whole result as plain text, so a client that ignores structured data loses nothing."""
    lines = [result["summary"]]
    for row in result["observations"]:
        status = "analyzable" if row["analyzable"] else f"not analyzable ({row['reason']})"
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
    are listed, never those of neighboring stars.

    Each row gives the sector, the cadence in seconds, the pipeline that made the light curve
    (author), the year, the product file name, and whether this server can analyze it with a
    reason. Only SPOC light curves at 20 s and 120 s cadence can be analyzed. Full-frame-image
    products and other pipelines are listed but marked not analyzable. Kepler and K2 data are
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


def _run_time(
    task: str, params: dict | None, workers: int | None = None, time_limit: float | None = None
) -> tuple[str, str]:
    """(typical run time in words, when to check) for a job of ``task``. ``workers`` and
    ``time_limit`` are the worker_processes and job_time_limit_s settings the job was started
    with; this server's own when not known."""
    return _TASKS[task].run_time(params, workers, time_limit)


def _flares_run_time(params: dict | None, workers: int | None, time_limit: float | None = None) -> tuple[str, str]:
    return TYPICAL_RUN_TIME, "after about a minute"


def _qpp_run_time(params: dict | None, workers: int | None, time_limit: float | None = None) -> tuple[str, str]:
    seeds = len(params["seeds"]) if params else load_config().qpp_seeds_default
    workers = workers or load_config().worker_processes
    minutes = _minutes(qpp.expected_run_time_s(seeds, workers))
    fits = len(qpp_procedure.TAUS) * seeds
    text = (f"about {minutes}, a rough estimate ({fits} AFINO fits of about {qpp.SECONDS_PER_FIT:g} s each, "
            f"{min(workers, fits)} at a time, plus reading and plots)")
    return text, f"after about {minutes}"


def _completeness_run_time(
    params: dict | None, workers: int | None, time_limit: float | None = None
) -> tuple[str, str]:
    """The estimate at the job's cadence, or the range over both cadences with the default number of
    rounds when the parameters cannot be read."""
    config = load_config()
    rounds = params["rounds"] if params else config.injection_rounds_default
    workers = workers or config.worker_processes
    cadences = [params["cadence"]] if params else sorted(completeness.SECONDS_PER_BATCH)
    seconds = [completeness.expected_run_time_s(rounds, workers, cadence) for cadence in cadences]
    low, high = _minutes(min(seconds)), _minutes(max(seconds))
    span = low if low == high else f"{low.split()[0]} to {high}"
    passes = f"{rounds} round{'' if rounds == 1 else 's'}" + ("" if params else " (the default)")
    text = (f"about {span}, a rough estimate ({passes} of detrending and search, {min(workers, rounds)} at a time, "
            "plus the run without injections and the plot)")
    return text, f"after about {span}"


def _minutes(seconds: float) -> str:
    count = max(1, round(seconds / 60))
    return "1 minute" if count == 1 else f"{count} minutes"


def _launch_time_limit(home, job_id: str) -> float | None:
    """The job_time_limit_s setting the job was started with, as recorded in its params.json, or
    None when it cannot be read or is not a plain number inside the setting's allowed range."""
    payload = store.read_json(store.job_dir(home, job_id) / "params.json")
    value = payload.get("time_limit_s") if isinstance(payload, dict) else None
    low, high = allowed_range("job_time_limit_s")
    # Compared before any conversion: an integer too large for a float (JSON can hold one) is
    # compared exactly, and NaN fails both comparisons.
    if type(value) not in (int, float) or not low <= value <= high:
        return None
    return float(value)


def _status_time_limit(home, job_id: str) -> float | None:
    """The time limit in the job's status.json, the one its worker is held to (a starting or
    running job always has it), or None when the status cannot be read or has none."""
    status = executor._read_status(store.job_dir(home, job_id))
    value = status.get("time_limit_s") if status is not None else None
    return None if value is None else float(value)


def _waiting(job_id: str, view: executor.JobView, warnings: list[str], task: str = "detect_flares",
             params: dict | None = None) -> CallToolResult:
    elapsed = time.monotonic() - view.started_mono if view.started_mono else None
    since = f", started {elapsed:.0f} s ago" if elapsed is not None else ""
    home = load_config().home
    # The worker count and time limit the job was started with, which another server may have set
    # differently; a params.json without the limit, the one in the job's status.
    workers = executor.launch_workers(home, job_id)
    limit = _launch_time_limit(home, job_id) or _status_time_limit(home, job_id)
    # A starting job's worker has not reset the progress yet, so what is recorded is an earlier job's.
    progress = "" if view.state == "starting" else _TASKS[task].progress(home, params, False, view.started_mono)
    if task == survey.TASK:
        run_time, check = _survey_time_left(home, params, workers, limit, view.started_mono, elapsed,
                                            view.state != "starting")
    else:
        run_time, check = _run_time(task, params, workers, limit)
    summary = (
        f"Job {job_id} is {view.state}{since}.{' ' + progress if progress else ''} {NO_POLLING} Typical run time: "
        f"{run_time}. Check once {check} with get_job(job_id='{job_id}'). Calling {task} again with the same "
        "arguments finds the same job."
    )
    return _reply(summary, {"job_id": job_id, "state": view.state}, warnings)


# Error codes after which calling the same tool again cannot help: detect_flares must run first.
_NEEDS_DETECTION = ("run_gone", "data_changed")
# Error codes after which calling the same tool again cannot help either, and the error text says why.
_NOT_AGAIN = ("baseline_differs", "no_scatter", "too_many_pairs", "no_light_curves", "survey_too_many_pairs")


def _gone(job_id: str, warnings: list[str], task: str = "detect_flares", problem: str | None = None) -> CallToolResult:
    """A done job whose result is no longer available. ``problem`` is the error code that says
    why its parameters cannot be used any more, when that is known."""
    if problem in _NEEDS_DETECTION:
        then = executor.ERROR_TEMPLATES[problem].format(tool=task)
    else:
        then = (f"Its files were removed or its data file changed. Calling {task} again with the same arguments "
                "computes it again.")
    summary = f"Job {job_id} finished, but its stored result is no longer available. {then}"
    return _reply(summary, {"job_id": job_id, "state": "done", "result_available": False}, warnings)


def _stopped(
    job_id: str, view: executor.JobView, params: dict | None, task: str = "detect_flares", problem: str | None = None
) -> tuple[str, dict]:
    """What a failed, timed-out or dead job reports: the reason from the fixed vocabulary, the
    stage, the exception class name, how far the job got (for a ranking or a survey, from its
    record, and only when the job's worker started: before that the record holds an earlier job's
    progress; a survey's record also says which job wrote it) and where the full log is. Never text from the log. When the job cannot simply run
    again (``problem``, or its own error, is run_gone or data_changed), it says what to do instead;
    after an error in _NOT_AGAIN it does not offer to start it again."""
    reason = executor.describe(view.error, params, job_id, task) if view.error else _STOPPED.get(view.state, "")
    log_file = f"jobs/{job_id}/log.txt"
    code = (view.error or {}).get("code")
    if code in _NEEDS_DETECTION:
        again = ""
    elif problem in _NEEDS_DETECTION:
        again = " " + executor.ERROR_TEMPLATES[problem].format(tool=task)
    elif code in _NOT_AGAIN:
        again = ""
    elif task in (rank.TASK, survey.TASK):
        again = f" Calling {task} again with the same arguments starts it again, and it goes on from what is done."
    else:
        again = f" Calling {task} again with the same arguments starts it again."
    # started_mono is recorded by the worker when it starts, so a job without it never ran.
    started = view.started_mono is not None
    progress = _TASKS[task].progress(load_config().home, params, True, view.started_mono) if started else ""
    summary = (
        f"Job {job_id} {view.state.replace('_', ' ')}: {reason}{' ' + progress if progress else ''}{again} The full "
        f"log is {log_file} in the flare-mcp data folder."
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
    are analyzed. method: only 'altaipony'.

    Which library does what: lightkurve reads the SPOC file, removes cadences with the quality
    flags of quality_bitmask 17087 and drops cadences without flux or without a flux
    uncertainty; AltaiPony detrends the PDCSAP flux and finds the flares. Start, stop,
    duration, amplitude and equivalent duration with its uncertainty come unchanged from
    AltaiPony's flare table. Three numbers are derived by flare-mcp and are labeled so in the
    result: the peak time (time of the highest detrended flux in the flare), the peak
    signal-to-noise (largest value of (detrended flux minus AltaiPony's iterative median)
    divided by AltaiPony's detrended flux uncertainty, over the flare) and the number of
    cadences of the flare. The peak time and peak signal-to-noise include the last cadence of
    the flare; AltaiPony's amplitude does not.

    n1, n2, n3: optional detection thresholds passed to AltaiPony's find_flares (N1 and N2 in
    units of the noise, 2 to 10 and 1 to 10; N3 the number of consecutive points, 2 to 30).
    Leave them out to use the settings that were checked against published flare catalogs:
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
    the warnings: a flare from a neighboring star in the same aperture is not ruled out.

    Run time: the first call for a sector searches the archive (11 to 12 s), downloads the
    light curve (2 MB at 120 s, 11.5 MB at 20 s) and detects (4 to 9 s). A finished run is
    stored and returned at once by a repeated call. If the work is not done within the inline
    wait, the answer is a job id instead. The job runs by itself on this machine and keeps
    running if the client is closed. Do not call get_job in a loop: check once after about a
    minute, or let the user come back to it later. Calling detect_flares again with the same
    arguments finds the same job; only one job runs for one request.

    This tool does not test for quasi-periodic pulsations and does not estimate completeness;
    test_qpp and estimate_completeness do, on the run id it returns.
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


_MAIN_ANALYSIS = "afino.afino_main_analysis3.main_analysis"


def _fits_sentence(reply: dict) -> str:
    """What AFINO did, from the record of the calls the fits made (provenance steps)."""
    rows = [dict(zip(reply["windows"]["columns"], values)) for values in reply["windows"]["rows"]]
    if not reply["provenance"]["main_analysis_models"]:
        if all(row["reason"] is not None for row in rows):
            return "No window could be fitted, so AFINO was not called."
        return "No fit reached AFINO's main_analysis; the warnings say which fits failed."
    if any(w.startswith("Some AFINO fits failed") for w in reply["warnings"]):
        return "AFINO was asked to fit every usable window with every seed; some fits failed (see the warnings)."
    return "AFINO fits every usable window with every seed."


def _qpp_compact(result: dict, job_id: str | None) -> dict:
    """The QPP reply: the stored result without the per-seed table and the long provenance, which
    stay in qpp_fits.csv and provenance.json."""
    prov = result["provenance"]
    libraries = prov["libraries"]
    columns = ["tau", "start_btjd", "end_btjd", "n_points", "verdict", "seeds_passing", "seeds_fitted", "period_s",
               "period_width_s", "dbic_0_minus_1_min", "dbic_0_minus_1_max", "dbic_2_minus_1_min",
               "probability_m1_min", "probability_m1_max", "reason"]
    calls = [
        f"{s['call']}({_arguments(s['arguments'])})" for s in prov["steps"]
    ]
    # The models some fit entered, from the record of the calls the fits actually made.
    fitted = next((s["arguments"].get("model", []) for s in prov["steps"] if s["call"] == _MAIN_ANALYSIS), [])
    return {
        "summary": result["summary"],
        "verdict": result["verdict"],
        "reported_window": result["reported_window"],
        "period_s": result["period_s"],
        "period_width_s": result["period_width_s"],
        "windows": {"columns": columns, "rows": [[w.get(c) for c in columns] for w in result["windows"]]},
        "procedure": dict(qpp_procedure.SHORT),
        "caveat": result["caveat"],
        "warnings": result["warnings"],
        "files": {
            "folder": f"runs/{prov['run_id']}/",
            "names": [f.removeprefix(f"runs/{prov['run_id']}/") for f in result["files"]],
        },
        "provenance": {
            "run_id": prov["run_id"],
            "detection_run_id": prov["detection_run_id"],
            "flare": prov["flare"],
            "flare_tstart_btjd": prov["flare_tstart_btjd"],
            "flare_tstop_btjd": prov["flare_tstop_btjd"],
            "tic_id": prov["tic_id"],
            "sector": prov["sector"],
            "data_file": prov["data_file"],
            "data_checksum": prov["data_checksum"],
            "seeds": prov["seeds"],
            "calls": calls,
            "main_analysis_models": fitted,
            "afino_commit": libraries.get("afino", {}).get("commit"),
            "lightkurve_version": libraries.get("lightkurve", {}).get("version"),
            "flare_mcp_version": prov["flare_mcp_version"],
            "full_record": f"runs/{prov['run_id']}/provenance.json",
        },
        "job_id": job_id,
        "state": "done",
    }


def _qpp_text(reply: dict) -> str:
    lines = [reply["summary"]]
    table = reply["windows"]
    for row in (dict(zip(table["columns"], values)) for values in table["rows"]):
        if row["reason"] is not None:
            lines.append(f"window {row['tau']}: insufficient_data ({row['reason']}), {row['n_points']} cadences")
            continue
        period = "no period" if row["period_s"] is None else (
            f"period {row['period_s']:.4g} s, peak width {_number(row['period_width_s'], '.3g')} s")
        lines.append(
            f"window {row['tau']}: {row['verdict']}, {row['seeds_passing']} of {row['seeds_fitted']} seeds pass, "
            f"{period}, BIC0 - BIC1 {_number(row['dbic_0_minus_1_min'], '.1f')} to "
            f"{_number(row['dbic_0_minus_1_max'], '.1f')}, BIC2 - BIC1 from "
            f"{_number(row['dbic_2_minus_1_min'], '.1f')}, bump model fit probability "
            f"{_number(row['probability_m1_min'], '.2g')} to {_number(row['probability_m1_max'], '.2g')}, "
            f"{row['n_points']} cadences"
        )
    lines.append(f"{_fits_sentence(reply)} These steps are flare-mcp's own (full text in provenance.json):")
    lines.extend(f"  {name}: {short}" for name, short in reply["procedure"].items())
    lines.append(reply["caveat"])
    lines.extend(f"Warning: {w}" for w in reply["warnings"])
    prov = reply["provenance"]
    lines.append(
        f"Flare {prov['flare']} of run {prov['detection_run_id']}: TIC {prov['tic_id']}, sector {prov['sector']}, "
        f"{prov['flare_tstart_btjd']:.6f} to {prov['flare_tstop_btjd']:.6f} BTJD. Data file {prov['data_file']}, "
        f"{prov['data_checksum']}. Seeds {', '.join(str(s) for s in prov['seeds'])}."
    )
    lines.extend(f"Call: {call}" for call in prov["calls"])
    lines.append(
        f"AFINO commit {prov['afino_commit']}, lightkurve {prov['lightkurve_version']}, flare-mcp "
        f"{prov['flare_mcp_version']}. Run id {prov['run_id']}."
    )
    files = reply["files"]
    lines.append(f"Files in {files['folder']} of the flare-mcp data folder: {', '.join(files['names'])}.")
    lines.append(
        "qpp_fits.csv has every fit (window, seed) at full precision; the publishable figures are the PDF and "
        f"PNG files. The full record is in {prov['full_record']}."
    )
    return "\n".join(lines)


def _read_preview(config: Config, result: dict) -> bytes | None:
    """The one screen-size preview of a QPP or completeness result, if it is there and readable."""
    name = next((f for f in result["files"] if f.endswith(plots_preview_suffix())), None)
    if name is None:
        return None
    try:
        with open(config.home / name, "rb") as handle:
            data = handle.read(_MAX_IMAGE_BYTES + 1)
    except OSError:
        return None
    return data if len(data) <= _MAX_IMAGE_BYTES and data.startswith(b"\x89PNG") else None


def plots_preview_suffix() -> str:
    return "_preview.png"  # plots.PREVIEW_SUFFIX; plots itself is never imported by the server


async def _finished_qpp(config: Config, result: dict, job_id: str | None) -> CallToolResult:
    shown = _qpp_compact(result, job_id)
    content: list = [TextContent(type="text", text=_qpp_text(shown))]
    png = await anyio.to_thread.run_sync(_read_preview, config, result)
    if png is not None:
        content.append(ImageContent(type="image", data=base64.b64encode(png).decode("ascii"), mime_type="image/png"))
    return CallToolResult(content=content, structured_content=shown)


def _prepare_qpp(config: Config, args: tuple) -> tuple[dict, dict | None]:
    prepared = qpp.prepare(*args)
    return prepared, qpp.find_run(config.home, prepared["params"]["qpp_run_id"])


@mcp.tool()
async def test_qpp(run_id: _TEXT, flare: _INT, seeds: _OPTIONAL_INT = None) -> CallToolResult:
    """Test one flare of a finished 20 s detect_flares run for a stationary quasi-periodic
    pulsation (QPP) with AFINO, with the windows of Joshi et al. (2025) and the fit rule of
    Inglis et al. (2016).

    run_id: the run id a detect_flares call at cadence=20 returned. A 120 s run is refused: at
    2-minute cadence the shortest period that can be resolved is 240 s (twice the cadence) and
    AFINO's bump is limited to periods up to about 300 s, which leaves almost no range. The run
    must be current: one made with other library versions is refused, so call detect_flares
    again. flare: the flare's row number in that run's flares.csv, from 1 (the flare numbers in
    the detect_flares reply). seeds: optional, how many seeds per window (5 by default, at most
    10 unless configured otherwise).

    Which library does what: lightkurve reads the same data file the detection run used, with
    quality bitmask 175 and cadences without flux dropped; nothing is detrended. AFINO fits its
    three spectral models (power law, power law with a Gaussian bump, broken power law) to the raw
    PDCSAP flux of each window with its default limits. flare-mcp's own steps are declared in every
    result: the four windows (start at AltaiPony's tstart, duration tstop - tstart, ending at start
    + duration * (1 + k / 2), k = 0..3, as in Joshi et al. 2025, who took start and duration from
    their own catalog), the data checks made before any fit (insufficient_data: fewer than 13
    cadences, a missing cadence, or a window not covered), the rule for one fit, following Inglis
    et al. (2016) (the bump model better than both other models by more than 10 in BIC, and the
    bump frequency within the fitted range), and flare-mcp's own verdicts over seeds: stationary
    QPP candidate (every seed passes), marginal (some seeds pass), inconclusive (no seed passes).
    The reported window is the shortest with the flare's verdict; an inconclusive flare reports
    no window. AFINO's fit probability of each model is reported but not applied (Inglis et al.
    2016 exclude a model whose fit probability is below 0.01); a warning says when the reported
    window falls below 0.01. period_width_s is a linearized width of the spectral peak in seconds
    (period times AFINO's bump width in ln f), not a statistical uncertainty on the period. Each
    fit runs with a fixed number of threads of the linear-algebra library (given in the result's
    procedure), so the result does not depend on the number of processor cores. The false-alarm
    rate of this procedure was not measured here, and a candidate is not a confirmed QPP.

    Always a background job: 4 windows times seeds AFINO fits, one to two seconds each, several at
    a time (a rough estimate); the reply gives the job id and the expected run time. The job runs
    by itself on this machine and keeps running if the client is closed. Do not call get_job in a
    loop: check once after the expected run time, or let the user come back to it later. A
    repeated call returns a stored result at once; a stored result in which some fit failed is
    computed again.
    """
    try:
        config = load_config()
        prepared, existing = await anyio.to_thread.run_sync(_prepare_qpp, config, (run_id, flare, seeds))
        if existing is not None:
            return await _finished_qpp(config, existing, None)
        view = await anyio.to_thread.run_sync(qpp.submit, EXECUTOR, config, prepared)
    except _USER_ERRORS as exc:
        raise ToolError(str(exc)) from exc
    job = prepared["job_id"]
    view, params, result = await anyio.to_thread.run_sync(qpp.job_outcome, config.home, job)
    if result is not None:
        return await _finished_qpp(config, result, job)
    if view is not None and view.state in executor.LIVE:
        return _waiting(job, view, [], qpp.TASK, prepared["params"])
    if view is not None and view.state == "done":
        problem = await anyio.to_thread.run_sync(qpp.params_problem, config.home, job)
        return _gone(job, [], qpp.TASK, problem)
    raise ToolError(_stopped(job, view or executor.JobView("dead"), prepared["params"], qpp.TASK)[0])


# Table values rounded to 4 significant digits in a reply; recovery.csv has them at full precision.
_ROUNDED = ("fraction", "fraction_low", "fraction_high", "ed_inj_median_s")
_BOUNDS = {
    "fwhm": ("fwhm_lo_min", "fwhm_hi_min"),
    "ampl_over_scatter": ("ampl_over_scatter_lo", "ampl_over_scatter_hi"),
}


def _significant(value: float | None) -> float | None:
    return None if value is None else float(f"{value:.4g}")


# The most characters of a library version, commit or flare-mcp version a completeness reply shows,
# to keep it under 6000 characters. A local build's version can be longer: it is cut to this length,
# ending in "...", and provenance.json holds it in full.
_VERSION_SHOWN_MAX = 64


def _shown_version(value: object) -> object:
    if isinstance(value, str) and len(value) > _VERSION_SHOWN_MAX:
        return value[: _VERSION_SHOWN_MAX - 3] + "..."
    return value


def _recovery_table(cells: list[dict]) -> dict:
    """The table of a reply. Each bin's bounds are given once, and each row names its bins by their
    index, so the four bounds are not repeated in every row (recovery.csv has them in every row)."""
    bins = {axis: list(dict.fromkeys((cell[lo], cell[hi]) for cell in cells)) for axis, (lo, hi) in _BOUNDS.items()}
    values = [c for c in completeness_procedure.CELL_KEYS if c not in _BOUNDS["fwhm"] + _BOUNDS["ampl_over_scatter"]]
    return {
        "fwhm_bins_min": [[_significant(lo), _significant(hi)] for lo, hi in bins["fwhm"]],
        "ampl_over_scatter_bins": [[_significant(lo), _significant(hi)] for lo, hi in bins["ampl_over_scatter"]],
        "columns": ["fwhm_bin", "ampl_over_scatter_bin", *values],
        "rows": [
            [
                *(bins[axis].index((cell[lo], cell[hi])) for axis, (lo, hi) in _BOUNDS.items()),
                *(_significant(cell[c]) if c in _ROUNDED else cell[c] for c in values),
            ]
            for cell in cells
        ],
    }


def _completeness_compact(result: dict, job_id: str | None) -> dict:
    """The completeness reply: the stored result without the full declaration and the long
    provenance, which stay in result.json and provenance.json. Per-flare rows are only in
    injections.csv. To keep the reply under 6000 characters, it lists only the detection's calls
    that were given arguments (a detection step records cadences_out, an injection step does not):
    the injection calls' arguments are settings of the procedure, which its lines state.
    provenance.json lists every call; the files give its path, so there is no full_record."""
    prov = result["provenance"]
    libraries = prov["libraries"]
    calls = [f"{s['call']}({_arguments(s['arguments'])})" for s in prov["steps"]
             if s["arguments"] and "cadences_out" in s]
    return {
        "summary": result["summary"],
        "counts": result["counts"],
        "scatter": result["scatter"],
        "flux_level": {"value": result["flux_level"], "unit": prov["flux_level"]["unit"]},
        "excluded_cadence_share": result["excluded_cadence_share"],
        "table": _recovery_table(result["table"]),
        "procedure": completeness_procedure.short(prov["cadence_s"]),
        "caveat": result["caveat"],
        "warnings": result["warnings"],
        "files": {
            "folder": f"runs/{prov['run_id']}/",
            "names": [f.removeprefix(f"runs/{prov['run_id']}/") for f in result["files"]],
        },
        "provenance": {
            "run_id": prov["run_id"],
            "detection_run_id": prov["detection_run_id"],
            "tic_id": prov["tic_id"],
            "sector": prov["sector"],
            "cadence_s": prov["cadence_s"],
            "data_file": prov["data_file"],
            "data_checksum": prov["data_checksum"],
            "rounds": prov["rounds"],
            "base_seed": prov["parameters"]["procedure"]["base_seed"],
            "calls": calls,
            "altaipony_commit": _shown_version(libraries.get("altaipony", {}).get("commit")),
            "lightkurve_version": _shown_version(libraries.get("lightkurve", {}).get("version")),
            "astropy_version": _shown_version(libraries.get("astropy", {}).get("version")),
            "flare_mcp_version": _shown_version(prov["flare_mcp_version"]),
        },
        "job_id": job_id,
        "state": "done",
    }


def _completeness_text(reply: dict) -> str:
    """The compact reply as short text, one line per FWHM bin. Fractions are computed from the counts
    and rounded for reading; recovery.csv has them at full precision with their intervals."""
    lines = [reply["summary"]]
    table = reply["table"]
    cells = [dict(zip(table["columns"], values)) for values in table["rows"]]
    fwhm = [completeness_procedure.fwhm_label(lo, hi) for lo, hi in table["fwhm_bins_min"]]
    amplitudes = ", ".join(f"{lo:g}-{hi:g}" for lo, hi in table["ampl_over_scatter_bins"])
    lines.append(f"Fraction recovered (recovered/injected) in the amplitude/scatter bins {amplitudes}:")
    for i, name in enumerate(fwhm):
        shown = [
            f"{c['recovered'] / c['injected']:.2f} ({c['recovered']}/{c['injected']})" if c["injected"] else "- (0/0)"
            for c in cells
            if c["fwhm_bin"] == i
        ]
        lines.append(f"{name}: {', '.join(shown)}")
    level, pad = reply["flux_level"], completeness_procedure.REAL_FLARE_PAD_D
    lines.append(
        f"Scatter {reply['scatter']:.4g} of the flux, flux level {level['value']:.6g} {level['unit']}. "
        f"{reply['excluded_cadence_share']:.1%} of the cleaned cadences lie within {pad:g} d of a detected flare "
        f"(from tstart - {pad:g} d to tstop + {pad:g} d), where no synthetic peak is placed."
    )
    late = [
        f"{name}: {', '.join(str(c['detection_starts_after_peak']) for c in cells if c['fwhm_bin'] == i)}"
        for i, name in enumerate(fwhm)
        if any(c["detection_starts_after_peak"] for c in cells if c["fwhm_bin"] == i)
    ]
    if late:
        lines.append(
            "Misses with a detection starting within one cadence after the peak, in the same bins: "
            + "; ".join(late) + "."
        )
    lines.append("How the result was made, one line per step (each step in full in provenance.json):")
    lines.extend(f"  {name}: {short}" for name, short in reply["procedure"].items())
    lines.append(reply["caveat"])
    lines.extend(f"Warning: {w}" for w in reply["warnings"])
    prov = reply["provenance"]
    lines.append(
        f"detect_flares run {prov['detection_run_id']}: TIC {prov['tic_id']}, sector {prov['sector']}, "
        f"{prov['cadence_s']} s. Data file {prov['data_file']}, {prov['data_checksum']}. {prov['rounds']} "
        f"round{'' if prov['rounds'] == 1 else 's'}, seed {prov['base_seed']} + round."
    )
    lines.extend(f"Call: {call}" for call in prov["calls"])
    lines.append(
        f"AltaiPony commit {prov['altaipony_commit']}, lightkurve {prov['lightkurve_version']}, astropy "
        f"{prov['astropy_version']}, flare-mcp {prov['flare_mcp_version']}. Run id {prov['run_id']}."
    )
    files = reply["files"]
    lines.append(f"Files in {files['folder']} of the flare-mcp data folder: {', '.join(files['names'])}.")
    figures = "; the publishable figures are the PDF and PNG files" if any(
        name.endswith(".pdf") for name in files["names"]) else ""
    lines.append(
        "injections.csv has every synthetic flare and recovery.csv the table at full precision with the interval "
        f"of each fraction{figures}. The full record, with every call, is in {files['folder']}provenance.json."
    )
    return "\n".join(lines)


async def _finished_completeness(config: Config, result: dict, job_id: str | None) -> CallToolResult:
    shown = _completeness_compact(result, job_id)
    content: list = [TextContent(type="text", text=_completeness_text(shown))]
    png = await anyio.to_thread.run_sync(_read_preview, config, result)
    if png is not None:
        content.append(ImageContent(type="image", data=base64.b64encode(png).decode("ascii"), mime_type="image/png"))
    return CallToolResult(content=content, structured_content=shown)


def _prepare_completeness(config: Config, args: tuple) -> tuple[dict, dict | None]:
    prepared = completeness.prepare(*args)
    return prepared, completeness.find_run(config.home, prepared["params"]["completeness_run_id"])


@mcp.tool()
async def estimate_completeness(run_id: _TEXT, rounds: _OPTIONAL_INT = None) -> CallToolResult:
    """Estimate which flares the detection of a finished detect_flares run can find: add synthetic
    flares to its light curve, run its detection again, and report the fraction recovered against
    flare amplitude and duration.

    run_id: the run id a detect_flares call returned, at 20 s or 120 s cadence. The run must be
    current: one made with other library versions, or whose light-curve file has changed, is
    refused, so call detect_flares again. rounds: optional, how many rounds (48 by default, at
    most 100 unless configured otherwise). Each round adds up to 10 synthetic flares to one copy of
    the light curve and runs the detection on that copy; a short light curve can take fewer, and a
    round in which none could be placed runs no detection.

    Which library does what: lightkurve reads the same data file the detection run used, with
    quality bitmask 17087, and drops cadences without flux or without a flux uncertainty, as
    detect_flares does. AltaiPony's flare_model ("mendoza2022") gives the shape of each synthetic
    flare, with the drawn amplitude and FWHM passed unchanged as its ampl and fwhm arguments, and
    clipped_stats of the raw flux gives the flux level the shape is multiplied by. The flares are
    added to the raw flux before detrending. AltaiPony then detrends and finds flares with the
    run's own detrend and find_flares settings, template_equivalent_duration gives the equivalent
    duration of each synthetic flare, and match_flares decides which ones were recovered. astropy's
    binom_conf_interval gives the Wilson interval of each fraction (confidence level 0.68269,
    about one standard deviation). Before any flare is added, the detection runs once without
    injections, and its flare start and stop times must be those of the run's flare table, in the
    same order, or the job fails.

    flare-mcp's own steps are declared in every result: the scatter (1.4826 times the median
    absolute deviation of the first differences of the detrended flux, divided by sqrt(2) and by
    the median flux); the draws (seed 20261130 plus the round number; amplitude log-uniform from 1
    to 30 times the scatter; FWHM log-uniform from 2 to 60 min at 120 s and from 20 s to 60 min at
    20 s); the placement (peaks inside a continuous period of the detection and within one cadence
    of a time stamp, outside 0.01 d around every detected flare, at least 1 d apart within a round,
    up to 1000 draws per flare, after which the flare is reported as unplaced); the bins (FWHM
    edges 2, 7, 20 and 60 min, with 20 s as a further lower edge at 20 s; amplitude/scatter edges
    1, 2.3, 5, 10 and 30); and the count of missed flares with a detection starting within one
    cadence after the peak, which match_flares counts as misses. That count is reported only and
    does not change the fractions. Each pass of detrending and search runs with one thread of the
    linear-algebra library.

    Caveats: recovery is measured away from detected flares; the reply gives the share of the
    cleaned cadences within 0.01 d of a detected flare, where no synthetic peak is placed. A
    synthetic flare is one template sampled at the time stamps: a flare about one cadence long has
    its largest sample at 0.51 to 0.95 of ampl on an uninterrupted grid, and it can be much less
    beside a hole in the data (max_sampled in injections.csv). The injected equivalent duration is
    AltaiPony's left sum over the samples of the continuous period that holds the peak: the sum
    covers only the time stamps of that period, so the part of a flare before the period's first
    time stamp or after its last is left out, and next to a hole in the data it can be too large or
    too small. A recovery at the smallest amplitudes can be a chance overlap.

    The reply is kept short: a summary, the counts (requested, placed, unplaced, scored,
    recovered, failed rounds), the scatter, the flux level, the excluded share, the table (the
    bounds of each bin once, then one row per FWHM bin and amplitude bin with the indexes of its
    two bins, its counts, and the fraction, its interval and the median injected equivalent
    duration rounded to 4 significant digits), one line per step, the caveat, warnings, a
    compact provenance (data file and checksum, the detection's library calls that were given
    arguments, the library versions, the run ids) and the paths of the files, relative to the
    flare-mcp data folder: injections.csv (every synthetic flare, placed or not, with what the
    detection found for it), recovery.csv (the table at full precision), the recovery plot and
    provenance.json (the full record, with every call and every step in full). When some flares
    were scored, a warning names the cells with fewer than 10 scored flares; when none was scored,
    a warning says that every cell is empty.

    Always a background job: at most one pass of detrending and search per round (a round with no
    placed flare runs none), several at a time, about 6 s for each batch at 120 s and 17 s at 20 s,
    plus the run without injections and the plot (a rough estimate); the reply gives the job id and
    the expected run time. The job runs by itself on this machine and keeps running if the client is
    closed. Do not call get_job in a loop: check once after the expected run time, or let the user
    come back to it later. A repeated call returns a stored result at once, also one in which some
    rounds failed (its warnings say so).
    """
    try:
        config = load_config()
        prepared, existing = await anyio.to_thread.run_sync(_prepare_completeness, config, (run_id, rounds))
        if existing is not None:
            return await _finished_completeness(config, existing, None)
        view = await anyio.to_thread.run_sync(completeness.submit, EXECUTOR, config, prepared)
    except _USER_ERRORS as exc:
        raise ToolError(str(exc)) from exc
    job = prepared["job_id"]
    view, params, result = await anyio.to_thread.run_sync(completeness.job_outcome, config.home, job)
    if result is not None:
        return await _finished_completeness(config, result, job)
    if view is not None and view.state in executor.LIVE:
        return _waiting(job, view, [], completeness.TASK, prepared["params"])
    if view is not None and view.state == "done":
        problem = await anyio.to_thread.run_sync(completeness.params_problem, config.home, job)
        return _gone(job, [], completeness.TASK, problem)
    raise ToolError(_stopped(job, view or executor.JobView("dead"), prepared["params"], completeness.TASK)[0])


# ---- rank_flare_rates ----

# The most star rows a ranking reply shows, ranked stars first; ranking.csv has every star. Fewer
# are shown when the text or the structured data would otherwise reach _RANK_REPLY_MAX characters
# (long names together with long warnings), so each stays under the 6000 a reply may have.
_RANK_ROWS_SHOWN = 20
_RANK_REPLY_MAX = 5900
_RANKED_COLUMNS = [
    "rank", "target", "tic_id", "rate_per_day", "rate_low", "rate_high", "overlaps_next", "flares_above",
    "observing_days", "sectors_used/total", "band_matched/injected", "ed_ratio_median",
]
_NOT_RANKED_COLUMNS = ["target", "tic_id", "flares_above", "observing_days", "reason"]
# The requested sectors are written as ranges ("1-13, 27"); longer than this, only their count and span.
_SECTORS_SHOWN_MAX = 80


def _sector_ranges(sectors: list[int] | None) -> str:
    if sectors is None:
        return "every sector with a SPOC light curve at the cadence"
    spans: list[list[int]] = []
    for sector in sectors:  # sorted and distinct, as prepare() stores them
        if spans and sector == spans[-1][1] + 1:
            spans[-1][1] = sector
        else:
            spans.append([sector, sector])
    text = ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in spans)
    if len(text) <= _SECTORS_SHOWN_MAX:
        return text
    return f"{len(sectors)} sectors from {sectors[0]} to {sectors[-1]} (provenance.json lists them)"


def _rank_compact(result: dict, job_id: str | None, shown: int = _RANK_ROWS_SHOWN) -> dict:
    """The ranking reply: at most ``shown`` star rows, ranked stars first, rounded to 4 significant
    digits, without the per-sector rows, the full declaration and the long provenance, which stay
    in ranking.csv, ranking_sectors.csv, result.json and provenance.json. Of the detection's calls
    it lists detrend and find_flares with their arguments; provenance.json has every setting."""
    prov = result["provenance"]
    rid = prov["run_id"]
    libraries = prov["libraries"]
    folder = f"runs/{rid}/"
    ranked = result["ranked"][:shown]
    rest = result["not_comparable"][: shown - len(ranked)]
    detection = prov["parameters"]
    calls = [
        f"FlareLightCurve.detrend({_arguments(detection['detrend'])})",
        f"FlareLightCurve.find_flares({_arguments(detection['find_flares'])})",
    ]
    return {
        "summary": result["summary"],
        "min_ed_s": result["min_ed_s"],
        "ranked": {
            "columns": _RANKED_COLUMNS,
            "rows": [
                [
                    row["rank"], row["target"], row["tic_id"], _significant(row["rate_per_day"]),
                    _significant(row["rate_low"]), _significant(row["rate_high"]), row["overlaps_next"],
                    row["flares_above"], _significant(row["observing_days"]),
                    f"{row['sectors_used']}/{row['sectors_total']}", f"{row['band_matched']}/{row['band_injected']}",
                    _significant(row["ed_ratio_median"]),
                ]
                for row in ranked
            ],
        },
        "not_comparable": {
            "columns": _NOT_RANKED_COLUMNS,
            "rows": [
                [row["target"], row["tic_id"], row["flares_above"], _significant(row["observing_days"]), row["reason"]]
                for row in rest
            ],
        },
        "not_shown": {
            "ranked": len(result["ranked"]) - len(ranked),
            "not_comparable": len(result["not_comparable"]) - len(rest),
            "file": folder + rank.FILE_NAMES["ranking"],
        },
        "pairs": result["pairs"],
        "procedure": dict(rank_procedure.SHORT),
        "caveat": result["caveat"],
        "warnings": result["warnings"],
        "files": {"folder": folder, "names": [f.removeprefix(folder) for f in result["files"]]},
        "provenance": {
            "run_id": rid,
            "cadence_s": result["cadence_s"],
            "sectors": _sector_ranges(prov["sectors"]),
            "rounds": result["rounds"],
            "searched_at_oldest": result["searched_at_oldest"],
            "calls": calls,
            "altaipony_commit": _shown_version(libraries.get("altaipony", {}).get("commit")),
            "lightkurve_version": _shown_version(libraries.get("lightkurve", {}).get("version")),
            "astropy_version": _shown_version(libraries.get("astropy", {}).get("version")),
            "flare_mcp_version": _shown_version(prov["flare_mcp_version"]),
        },
        "job_id": job_id,
        "state": "done",
    }


def _star_name(row: dict) -> str:
    """The target as given, with its TIC id when the target is a name that was resolved."""
    if row["tic_id"] is None or row["target"] == f"TIC {row['tic_id']}":
        return row["target"]
    return f"{row['target']} (TIC {row['tic_id']})"


def _rank_text(reply: dict) -> str:
    """The compact reply as short text, one line per star shown."""
    lines = [reply["summary"]]
    labels = rank_procedure.LABELS
    ranked = [dict(zip(reply["ranked"]["columns"], values)) for values in reply["ranked"]["rows"]]
    rest = [dict(zip(reply["not_comparable"]["columns"], values)) for values in reply["not_comparable"]["rows"]]
    if ranked:
        lines.append(
            "Ranked, highest rate first: rank. target: rate per day [interval] (* when the interval reaches the next "
            "star's); flares in days; sectors passed/all; test matched/injected; ED ratio. "
            f"Rate: {labels['rate']}. Test: {labels['test']}. ED ratio: {labels['ed_ratio']}."
        )
    for row in ranked:
        ratio = "-" if row["ed_ratio_median"] is None else f"{row['ed_ratio_median']:g}"
        lines.append(
            f"{row['rank']}. {_star_name(row)}: {row['rate_per_day']:g} [{row['rate_low']:g}, {row['rate_high']:g}]"
            f"{'*' if row['overlaps_next'] else ''}; {row['flares_above']} in {row['observing_days']:g} d; "
            f"{row['sectors_used/total']}; {row['band_matched/injected']}; {ratio}"
        )
    if rest:
        lines.append("Not ranked: target: flares >= min_ed in days, over the sectors with a detection; reason.")
    for row in rest:
        # A star with a detection has both counts (rank.valid_result); one without has neither.
        count = "" if row["flares_above"] is None else f"{row['flares_above']} in {row['observing_days']:g} d; "
        lines.append(f"{_star_name(row)}: {count}{row['reason']}")
    hidden = reply["not_shown"]
    if hidden["ranked"] or hidden["not_comparable"]:
        lines.append(
            f"Not shown here: {hidden['ranked']} ranked and {hidden['not_comparable']} not ranked; "
            f"{hidden['file']} has every star."
        )
    pairs = reply["pairs"]
    lines.append(
        f"Star-sectors: {pairs['total']}, {pairs['measured']} measured, {pairs['cannot']} could not be measured, "
        f"{pairs['passing']} passed."
    )
    lines.append("How the ranking was made (each step in full in provenance.json):")
    lines.extend(f"  {name}: {short}" for name, short in reply["procedure"].items())
    lines.append(reply["caveat"])
    lines.extend(f"Warning: {w}" for w in reply["warnings"])
    prov = reply["provenance"]
    lines.append(
        f"{prov['cadence_s']} s cadence, min_ed {rank_procedure.floor_text(reply['min_ed_s'])} s, sectors: "
        f"{prov['sectors']}, "
        f"{prov['rounds']} injection round{'' if prov['rounds'] == 1 else 's'} per star-sector. Oldest archive search "
        f"{prov['searched_at_oldest']}. Detection: {', '.join(prov['calls'])}."
    )
    lines.append(
        f"AltaiPony commit {prov['altaipony_commit']}, lightkurve {prov['lightkurve_version']}, astropy "
        f"{prov['astropy_version']}, flare-mcp {prov['flare_mcp_version']}."
    )
    files = reply["files"]
    figures = "; the publishable figures are the PDF and PNG files" if any(
        name.endswith(".pdf") for name in files["names"]) else ""
    lines.append(
        f"Files in {files['folder']} of the flare-mcp data folder: {', '.join(files['names'])}. ranking.csv has "
        f"every star and ranking_sectors.csv every star-sector at full precision{figures}; provenance.json is the "
        "full record."
    )
    return "\n".join(lines)


def _rank_reply(result: dict, job_id: str | None) -> tuple[dict, str]:
    """The compact reply and its text with as many star rows, up to _RANK_ROWS_SHOWN, as keep both
    under _RANK_REPLY_MAX characters (the structured data measured as JSON)."""
    for shown in range(_RANK_ROWS_SHOWN, 0, -1):
        reply = _rank_compact(result, job_id, shown)
        text = _rank_text(reply)
        if max(len(text), len(json.dumps(reply))) < _RANK_REPLY_MAX:
            return reply, text
    reply = _rank_compact(result, job_id, 0)
    return reply, _rank_text(reply)


async def _finished_rank(config: Config, result: dict, job_id: str | None) -> CallToolResult:
    shown, text = _rank_reply(result, job_id)
    content: list = [TextContent(type="text", text=text)]
    png = await anyio.to_thread.run_sync(_read_preview, config, result)
    if png is not None:
        content.append(ImageContent(type="image", data=base64.b64encode(png).decode("ascii"), mime_type="image/png"))
    return CallToolResult(content=content, structured_content=shown)


def _prepare_rank(config: Config, args: tuple) -> tuple[dict, dict | None]:
    prepared = rank.prepare(*args)
    return prepared, rank.find_run(config.home, prepared["params"]["rank_run_id"])


def _rank_run_time(params: dict | None, workers: int | None, time_limit: float | None = None) -> tuple[str, str]:
    """The time of one star-sector whose runs are not stored, at the job's cadence (the range over
    both cadences with the default rounds when the parameters cannot be read), and an upper
    estimate of the total when the sectors were named. Compared with the job's time limit."""
    config = load_config()
    rounds = params["rounds"] if params else config.injection_rounds_default
    workers = workers or config.worker_processes
    limit = time_limit or config.job_time_limit_s
    cadences = [params["cadence"]] if params else sorted(completeness.SECONDS_PER_BATCH)
    one = [rank.expected_run_time_s(1, workers, cadence, rounds) for cadence in cadences]
    low, high = _minutes(min(one)), _minutes(max(one))
    span = low if low == high else f"{low.split()[0]} to {high}"
    passes = f"{rounds} round{'' if rounds == 1 else 's'}" + ("" if params else " (the default)")
    text = (
        f"about {span} for each star-sector whose runs are not stored yet, a rough estimate (the detection, then "
        f"{passes} of the injection test, {min(workers, rounds)} at a time); one whose runs are stored takes seconds"
    )
    check = f"after about {span} for each star-sector"
    if params is None:
        return text, check
    total = None
    if params["sectors"] is not None:
        pairs = len(params["targets"]) * len(params["sectors"])
        total = rank.expected_run_time_s(pairs, workers, params["cadence"], rounds)
        text += f". For the {pairs} star-sector{'' if pairs == 1 else 's'} asked for, at most about {_minutes(total)}"
        check = f"after about {_minutes(min(total, limit))}"
    if one[0] > limit:
        text += (
            f". One star-sector alone takes longer than this job's time limit of {limit:g} s, so the limit "
            "(FLARE_MCP_JOB_TIME_LIMIT_S) is too short for this cadence on this machine"
        )
    elif total is not None and total > limit:
        text += (
            f". That is more than this job's time limit of {limit:g} s: the job may stop at the limit, and calling "
            f"{rank.TASK} again with the same arguments continues with what is done"
        )
    return text, check


def _rank_progress(home, params: dict | None, stopped: bool, started: float | None = None) -> str:
    """How far the request's jobs got, from its checkpoint when that is valid for the request:
    "N of M star-sectors done." once the pairs are known, and for a stopped job where it stopped."""
    position = rank.checkpoint_position(home, params) if params else None
    if position is None:
        return ""
    parts = []
    if position["total"] is not None:
        parts.append(f"{position['done']} of {position['total']} star-sector{'' if position['total'] == 1 else 's'} "
                     "done.")
    if stopped and position["tic_id"] is not None:
        sector = "" if position["sector"] is None else f", sector {position['sector']}"
        parts.append(f"It stopped at TIC {position['tic_id']}{sector}.")
    return " ".join(parts)


def _no_progress(home, params: dict | None, stopped: bool, started: float | None = None) -> str:
    return ""


@mcp.tool()
async def rank_flare_rates(
    targets: _TEXT_LIST, cadence: _INT, min_ed: _NUMBER, sectors: _OPTIONAL_INT_LIST = None
) -> CallToolResult:
    """Rank stars by their rate of flares above an equivalent-duration floor that you choose, from
    a detection and an injection test of every star and sector.

    targets: a list of 1 to 20 stars (unless configured otherwise), each a TIC id such as
    'TIC 441420236' or a star name such as 'AU Mic', as for find_observations. The same star
    written twice is refused; two targets that turn out to be one TIC id are counted once, under
    the first, with a warning. cadence: 120 or 20 (seconds). min_ed: the floor, an equivalent
    duration in seconds from 0.001 to 1000000. sectors: optional, a list of TESS sectors. Left out, every
    sector in which MAST lists a SPOC light curve of the star at this cadence is used; a named
    sector that a star does not have is listed for it as "no SPOC light curve at this cadence".
    A star for which MAST returns no usable TESS light curve at all (none, or only rows left out
    because their sector, cadence or year was missing or not usable) is different: the job stops
    (no_light_curves), since the TIC id may be wrong or the archive may have answered
    incompletely; take that star out or try again later. One ranking runs at most 60 star-sectors (unless configured otherwise): with named sectors,
    more stars times sectors are refused at once; without, the job stops when the archive lists
    more.

    For every star-sector the job runs the detection of detect_flares with its default thresholds
    and then the injection test of estimate_completeness with its default number of rounds. Both are
    stored as ordinary runs with the run ids those tools give, so runs already stored are used as
    they are, and those tools return the ranking's runs at once.

    Which library does what: lightkurve reads each SPOC file as detect_flares does; AltaiPony
    detrends, finds the flares and measures their equivalent duration (ed_rec), and its
    match_flares decides which synthetic flares were recovered; astropy's poisson_conf_interval
    (frequentist-confidence, sigma=1) gives the interval of each rate. flare-mcp's own steps are
    declared in every result: the count (flares whose measured ed_rec is finite and at least
    min_ed, used as measured, with no correction); the observing time (the cadences left after
    cleaning times the cadence); the 50% test (a sector passes when at least 10 scored injections
    have an injected ED in [min_ed, 2 x min_ed) and at least half of them are matched, reported as
    the "matched injections with injected ED in [min_ed, 2 x min_ed)"); the pooling (one rate per
    star: the counted flares and the cadences of the sectors that pass are added up, and the
    sectors that do not pass are left out of its rate); the rate ("detections with measured ED >=
    min_ed per day of observing time in the sectors that passed"); the order (highest rate first,
    compared exactly, then by TIC id; equal rates share a rank); and the ED ratio, reported only
    and applied to nothing (the median of the "measured over injected ED of the matched injections
    whose measured ED is >= min_ed"). A star without a passing sector is not ranked: it is listed
    apart with the flares and observing time of its sectors that have a detection, and the reason.

    Caveats: the rate is not corrected for missed flares, and the measured ED is usually lower
    than the injected ED, by a share that differs from star to star, so one min_ed is not the same true
    flare size on every star. The interval is the counting uncertainty only, so stars whose
    intervals overlap are not separated, and an equivalent duration is relative to the star's own
    brightness, not an energy.

    The reply is kept short: a summary, at most 20 stars, fewer when long star names and warnings
    would make it too long (ranked stars first, each with its rank, rate, interval, whether the
    interval reaches the next star's, flares, observing days, passing sectors out of all, the
    test's matched out of injected and the ED ratio, rounded to 4 significant digits; the stars not
    ranked with their counts and reason), the count of stars not shown, the star-sector counts,
    one line per step, the caveat, warnings, a compact provenance
    and the paths of the files, relative to the flare-mcp data folder: ranking.csv (every star),
    ranking_sectors.csv (every star-sector with its status), the ranking plot and provenance.json.

    Always a background job. A star-sector whose runs are not stored takes the detection (about
    25 s) and the injection test (about 6 s for each batch of rounds at 120 s and 17 s at 20 s,
    several rounds at a time), a rough estimate; one whose runs are stored takes seconds. The reply
    gives the job id, the time per star-sector and, when sectors are named, an upper estimate of
    the total. The job runs by itself on this machine and keeps running if the client is closed.
    Do not call get_job in a loop: check once after the expected run time, or let the user come
    back to it later. Each star-sector is stored as it finishes: if the job reaches its time limit
    (FLARE_MCP_JOB_TIME_LIMIT_S) or the archive fails, call rank_flare_rates again with the same
    arguments to continue with what is left. A repeated call returns a stored ranking at once while
    it is current. A ranking that rests on what the archive answered (sectors left out, a name
    not resolved, a named sector without a light curve, a star-sector that could not be measured
    before its detection finished or whose stored files did not match) is made again, from the
    stored runs, once its oldest archive search is older than the search cache; then each star
    whose own archive search is that old is searched again, and its star-sectors that could not be
    measured before a detection finished are tried again.
    """
    try:
        config = load_config()
        args = (targets, cadence, min_ed, sectors)
        prepared, existing = await anyio.to_thread.run_sync(_prepare_rank, config, args)
        if existing is not None:
            return await _finished_rank(config, existing, None)
        view = await anyio.to_thread.run_sync(rank.submit, EXECUTOR, config, prepared)
    except _USER_ERRORS as exc:
        raise ToolError(str(exc)) from exc
    job = prepared["job_id"]
    view, params, result = await anyio.to_thread.run_sync(rank.job_outcome, config.home, job)
    if result is not None:
        return await _finished_rank(config, result, job)
    if view is not None and view.state in executor.LIVE:
        return _waiting(job, view, [], rank.TASK, prepared["params"])
    if view is not None and view.state == "done":
        return _gone(job, [], rank.TASK)
    raise ToolError(_stopped(job, view or executor.JobView("dead"), prepared["params"], rank.TASK)[0])


# ---- survey_flares ----

# A survey reply shows at most survey.STARS_SHOWN star rows and survey.QPP_SHOWN QPP candidates, the
# rows result.json lists. Rows are dropped, never cut, first stars and then candidates, until the text
# and the structured data are each at most _SURVEY_REPLY_MAX characters (the data measured as JSON).
_SURVEY_REPLY_MAX = 5900
# Columns rounded to 4 significant digits in a reply; the CSV files have them at full precision.
_SURVEY_ROUNDED = ("observing_days", "flares_per_day", "period_s", "period_width_s")


def _rounded(value: object) -> object:
    """A number rounded to 4 significant digits, unless rounding would make it infinite (a period
    near the largest float): then as it is."""
    if type(value) is not float:
        return value
    shown = _significant(value)
    return shown if math.isfinite(shown) else value


def _survey_rows(rows: list[dict], columns: tuple) -> dict:
    return {
        "columns": list(columns),
        "rows": [[_rounded(row[c]) if c in _SURVEY_ROUNDED else row[c] for c in columns] for row in rows],
    }


def _survey_compact(
    result: dict, job_id: str | None, stars: int = survey.STARS_SHOWN, candidates: int = survey.QPP_SHOWN
) -> dict:
    """The survey reply: the first ``stars`` star rows and ``candidates`` QPP candidates of the stored
    result, the counts, the short declaration (survey_procedure.SHORT_DECLARATION) and a compact
    provenance. Every star-sector, every star and every tested flare are only in the CSV files, and
    the full declaration and request in provenance.json."""
    prov = result["provenance"]
    rid = prov["run_id"]
    folder = f"runs/{rid}/"
    libraries = prov["libraries"]
    tested = prov["qpp_flares"] > 0
    star_rows = result["stars"][:stars]
    qpp_rows = result["qpp_candidates"][:candidates]
    names = [name.removeprefix(folder) for name in result["files"]] + [survey.FILE_NAMES["result"]]
    return {
        "summary": result["summary"],
        "counts": result["counts"],
        "stars": _survey_rows(star_rows, survey_procedure.REPLY_STAR_COLUMNS),
        "qpp_candidates": _survey_rows(qpp_rows, survey_procedure.REPLY_QPP_COLUMNS),
        "not_shown": {
            "stars": result["not_shown"]["stars"] + len(result["stars"]) - len(star_rows),
            "qpp_candidates": result["not_shown"]["qpp_candidates"] + len(result["qpp_candidates"]) - len(qpp_rows),
        },
        "declaration": survey_procedure.short_declaration(tested),
        "caveat": result["caveat"],
        "warnings": result["warnings"],
        "files": {"folder": folder, "names": names},
        "provenance": {
            "run_id": rid,
            "targets": prov["targets"],
            "cadence_s": prov["cadence_s"],
            "sectors": prov["sectors"],
            "qpp_flares": prov["qpp_flares"],
            "seeds": prov["seeds"],
            "altaipony_commit": _shown_version(libraries.get("altaipony", {}).get("commit")),
            "afino_commit": _shown_version(libraries.get("afino", {}).get("commit")) if tested else None,
            "lightkurve_version": _shown_version(libraries.get("lightkurve", {}).get("version")),
            "flare_mcp_version": _shown_version(prov["flare_mcp_version"]),
            "full_record": folder + survey.FILE_NAMES["provenance"],
        },
        "made_at": result["made_at"],
        "job_id": job_id,
        "state": "done",
    }


def _plural(count: int, noun: str) -> str:
    return f"{count} {noun}{'' if count == 1 else 's'}"


def _survey_text(reply: dict) -> str:
    """The compact reply as short text, one line per star and per QPP candidate shown."""
    lines = [reply["summary"]]
    counts, prov = reply["counts"], reply["provenance"]
    tested = prov["qpp_flares"] > 0
    lines.append(
        f"Stars: {counts['stars']}, {counts['stars_measured']} with a measured star-sector; {counts['merged']} "
        f"merged into an earlier target, {_plural(counts['not_resolved'], 'name')} not resolved."
    )
    stars = [dict(zip(reply["stars"]["columns"], values)) for values in reply["stars"]["rows"]]
    if stars:
        lines.append(
            "In the order given: target: flares in observing days = flares per day (sectors measured"
            + ("; QPP candidates)" if tested else ")") + ", or why none was measured."
        )
    for row in stars:
        if row["sectors_measured"]:
            qpp_part = f"; {row['qpp_candidates']}" if tested else ""
            lines.append(
                f"{_star_name(row)}: {row['flares']} in {row['observing_days']:g} d = {row['flares_per_day']:g} "
                f"per day ({row['sectors_measured']}{qpp_part})"
            )
        else:
            lines.append(f"{_star_name(row)}: {row['status']}")
    candidates = [dict(zip(reply["qpp_candidates"]["columns"], values)) for values in reply["qpp_candidates"]["rows"]]
    if candidates:
        lines.append(
            f'QPP candidates (test_qpp verdict "{qpp_procedure.CANDIDATE}"): TIC, sector, flare (row of flares.csv): '
            "period, peak width; test_qpp run id."
        )
    for row in candidates:
        low = ", low fit probability" if row["low_fit_probability"] else ""
        lines.append(
            f"TIC {row['tic_id']}, sector {row['sector']}, flare {row['flare']}: {_number(row['period_s'], 'g')} s, "
            f"width {_number(row['period_width_s'], 'g')} s{low}; {row['qpp_run_id']}"
        )
    hidden, folder = reply["not_shown"], reply["files"]["folder"]
    if hidden["stars"]:
        lines.append(f"Not shown here: {_plural(hidden['stars'], 'star')}; {folder}survey_stars.csv has every star.")
    if hidden["qpp_candidates"]:
        lines.append(
            f"Not shown here: {_plural(hidden['qpp_candidates'], 'QPP candidate')}; {folder}survey_qpp.csv has every "
            "tested flare."
        )
    lines.append("Declared (each in full in provenance.json):")
    lines.extend(f"  {name}: {text}" for name, text in reply["declaration"].items())
    lines.append(reply["caveat"])
    lines.extend(f"Warning: {w}" for w in reply["warnings"])
    seeds = f", {prov['seeds']} seeds per window" if tested else ""
    lines.append(
        f"{prov['cadence_s']} s cadence, sectors: {prov['sectors']}, {_plural(prov['targets'], 'target')}, "
        f"qpp_flares {prov['qpp_flares']}{seeds}. Tables made {reply['made_at']}."
    )
    afino = f", AFINO commit {prov['afino_commit']}" if tested else ""
    lines.append(
        f"AltaiPony commit {prov['altaipony_commit']}{afino}, lightkurve {prov['lightkurve_version']}, flare-mcp "
        f"{prov['flare_mcp_version']}. Survey id {prov['run_id']}."
    )
    names = reply["files"]["names"]
    qpp_file = ", survey_qpp.csv every tested flare" if survey.FILE_NAMES["qpp"] in names else ""
    lines.append(
        f"Files in {folder} of the flare-mcp data folder: {', '.join(names)}. survey.csv has every star-sector with "
        f"its run id and checksums, survey_stars.csv every star{qpp_file}; provenance.json is the full record."
    )
    return "\n".join(lines)


def _survey_reply(result: dict, job_id: str | None) -> tuple[dict, str]:
    """The compact reply and its text with as many rows as keep both at most _SURVEY_REPLY_MAX
    characters: star rows are dropped first, then QPP candidates, from the end."""
    stars, candidates = len(result["stars"]), len(result["qpp_candidates"])
    while True:
        reply = _survey_compact(result, job_id, stars, candidates)
        text = _survey_text(reply)
        if max(len(text), len(json.dumps(reply))) <= _SURVEY_REPLY_MAX or stars + candidates == 0:
            return reply, text
        if stars:
            stars -= 1
        else:
            candidates -= 1


async def _finished_survey(config: Config, result: dict, job_id: str | None, warnings: list[str]) -> CallToolResult:
    """The reply of a finished survey, with the signature of _finished. It has no figure, and no
    request warnings (survey.request_warnings has none: its warnings are in its result)."""
    shown, text = _survey_reply(result, job_id)
    return CallToolResult(content=[TextContent(type="text", text=text)], structured_content=shown)


def _prepare_survey(config: Config, args: tuple) -> tuple[dict, dict | None]:
    prepared = survey.prepare(*args)
    return prepared, survey.find_run(config.home, prepared["params"]["survey_run_id"])


def _duration(seconds: float) -> str:
    """Minutes up to 90 of them, hours above."""
    if seconds < 90 * 60:
        return _minutes(seconds)
    hours = seconds / 3600
    return f"{hours:.1f} hours" if hours < 10 else f"{round(hours)} hours"


# What writing a survey's tables is taken to take, for when to check a job at its tables.
_SURVEY_TABLE_S = 10


def _survey_wait(estimate: float | None, limit: float, elapsed: float | None) -> tuple[str, str]:
    """The one place that says when to check a survey job, in every phase: after ``estimate`` (the
    time of what is left) or the time left before the job's ``limit`` (``elapsed`` seconds of it
    are gone), whichever is shorter, in seconds under a minute (a fraction of a second is 1 s).
    With it, a sentence when the limit comes first: that the job stops at it before that. With no
    time left at all, the job is at its limit, and the server stops a worker that goes on within
    executor.KILL_AFTER_S of it, so the check is after that long, not every second; the sentence
    promises no stop, since the server that stops it may not be running. When the estimate is not
    known, the check is after the time left and there is no sentence."""
    remaining = limit - (elapsed or 0.0)
    again = f"calling {survey.TASK} again with the same arguments continues with what is done"
    if remaining <= 0:
        kill = executor.KILL_AFTER_S
        return (f"The job is at its time limit of {limit:g} s; once it has stopped, {again}",
                f"after about {kill:g} s")
    wait = remaining if estimate is None else min(estimate, remaining)
    first = estimate is not None and estimate > remaining  # the limit comes before the end of what is left
    sentence = f"The job stops at its time limit of {limit:g} s before that, and {again}" if first else ""
    return sentence, f"after about {_duration(wait) if wait >= 60 else f'{max(1, int(wait))} s'}"


def _survey_run_time(params: dict | None, workers: int | None, time_limit: float | None = None,
                     elapsed: float | None = None, searched: int = 0) -> tuple[str, str]:
    """The times of a survey by part (survey.expected_run_time_s): its archive searches, a detection
    not stored yet and a QPP test; the total when the sectors were named, and the searches alone
    when not (the star-sectors are known only after them), with the detections said to come on top
    and that a job stopped at its time limit goes on when called again. In the roster of a running
    job, ``searched`` targets are done, and only the searches of the others are counted. When to
    check, and whether the job stops at its time limit first, from _survey_wait (``elapsed``
    seconds of the job gone)."""
    config = load_config()
    workers = workers or config.worker_processes
    limit = time_limit or config.job_time_limit_s
    if params is None:
        text = (f"about {survey.SEARCH_S} s for each star's archive search and about {rank.DETECTION_S} s for each "
                "star-sector whose detection is not stored yet, a rough estimate, plus the QPP tests when asked for")
        sentence, check = _survey_wait(None, limit, elapsed)
        return (f"{text}. {sentence}" if sentence else text), check
    targets, sectors, tests = params["targets"], params["sectors"], params["qpp_flares"]
    left = " left" if searched else ""
    names = sum(1 for target in targets[searched:] if isinstance(validate_target(target), str))
    one_sector = sectors is not None and len(sectors) == 1
    searches = names if one_sector else len(targets[searched:])
    if searches:
        what = ("name lookup", "name lookups") if one_sector else ("archive search", "archive searches")
        each = f"the {what[0]}" if searches == 1 else f"each of the {searches} {what[1]}"
        text = f"about {survey.SEARCH_S} s for {each}{left}, "
    elif searched:
        text = "no archive search left, "
    else:
        text = "no archive search (one sector is named and every target is a TIC id), "
    text += f"about {rank.DETECTION_S} s for each star-sector whose detection is not stored yet"
    test_s = 0.0
    if tests:
        test_s = qpp.expected_run_time_s(params["seeds"], workers)
        text += f" and about {test_s:g} s for each QPP test, up to {tests} per star-sector"
    text += ", a rough estimate; a star-sector whose work is stored takes about a second"
    if sectors is not None:
        pairs = len(targets) * len(sectors)
        total = survey.expected_run_time_s(searches, pairs, tests, params["seeds"], workers)
        text += f". For the {_plural(pairs, 'star-sector')} asked for, at most about {_duration(total)}"
    elif searches:
        total = survey.expected_run_time_s(searches, 0)
        text += (f". The archive search{'' if searches == 1 else 'es'}{left} take{'s' if searches == 1 else ''} "
                 f"about {_duration(total)}. How many star-sectors there are is not known before the searches, and "
                 f"their detections, about {rank.DETECTION_S} s each, come on top")
    else:  # the roster has searched every star: the check is after one detection, not at once
        total = rank.DETECTION_S
        text += (f". The archive searches are done, and the detections of the star-sectors they found, about "
                 f"{rank.DETECTION_S} s each, come on top")
    sentence, check = _survey_wait(total, limit, elapsed)
    if sentence:
        text += f". {sentence}"
    elif sectors is None:
        text += (f". A job that reaches its time limit of {limit:g} s stops, and calling {survey.TASK} again with the "
                 "same arguments continues with what is done")
    if max(rank.DETECTION_S, test_s) > limit:
        text += (f". One detection or QPP test alone takes longer than this job's time limit of {limit:g} s, so the "
                 "limit (FLARE_MCP_JOB_TIME_LIMIT_S) is too short on this machine")
    return text, check


def _survey_time_left(home, params: dict | None, workers: int | None, time_limit: float | None,
                      started: float | None, elapsed: float | None = None, running: bool = True) -> tuple[str, str]:
    """For a live survey job, what is left in words and when to check (_survey_wait), ``elapsed``
    seconds of the job gone. From the position of a ``running`` job (position.json written by this
    job): in its roster, the estimate made at the start with only the searches of the targets not
    done yet (_survey_run_time); at its star-sectors (phase "pairs"), the time of those left, each
    as a detection not stored yet with its QPP tests (survey.expected_run_time_s); at its tables, a
    few seconds (_SURVEY_TABLE_S). Otherwise, and at star-sectors of no known total, the estimate
    made at the start."""
    config = load_config()
    workers, limit = workers or config.worker_processes, time_limit or config.job_time_limit_s
    position = survey.progress(home, params, started) if params and running else None
    if position is not None and position["phase"] == "table":
        text, estimate = "a few seconds left, for writing the tables", _SURVEY_TABLE_S
    elif position is None or position["total"] is None:
        return _survey_run_time(params, workers, limit, elapsed)
    elif position["phase"] == "roster":
        return _survey_run_time(params, workers, limit, elapsed, position["done"])
    else:
        left = position["total"] - position["done"]
        estimate = survey.expected_run_time_s(0, left, params["qpp_flares"], params["seeds"], workers)
        text = (f"at most about {_duration(estimate)} for the {_plural(left, 'star-sector')} left, a rough estimate; "
                "a star-sector whose work is stored takes about a second")
    sentence, check = _survey_wait(estimate, limit, elapsed)
    return (f"{text}. {sentence}" if sentence else text), check


def _survey_progress(home, params: dict | None, stopped: bool, started: float | None = None) -> str:
    """How far the request's jobs got, from its position.json when that fits the request (and with
    ``started``, a job's started_mono, when that job wrote it): the target being searched in the
    archive, or "N of M star-sectors done.", and for a stopped job where it stopped."""
    position = survey.progress(home, params, started) if params else None
    if position is None:
        return ""
    done, total, tic = position["done"], position["total"], position["tic_id"]
    if position["phase"] == "roster":
        if done >= total:
            return f"The archive search of all {_plural(total, 'target')} is done."
        star = "" if tic is None else f" (TIC {tic})"
        doing = "It stopped while searching" if stopped else "It is searching"
        return f"{doing} star {done + 1} of {total}{star} in the archive."
    parts = [] if total is None else [f"{done} of {_plural(total, 'star-sector')} done."]
    if position["phase"] == "table":
        parts.append("It stopped while writing the tables." if stopped else "It is writing the tables.")
    elif stopped and tic is not None:
        sector = "" if position["sector"] is None else f", sector {position['sector']}"
        parts.append(f"It stopped at TIC {tic}{sector}.")
    return " ".join(parts)


@mcp.tool()
async def survey_flares(
    targets: _TEXT_LIST, cadence: _INT, sectors: _OPTIONAL_INT_LIST = None, qpp_flares: _INT = 0
) -> CallToolResult:
    """Detect flares in every TESS light curve of a list of stars and return one table of raw flare
    counts, with an optional QPP test of the largest flares. It does not compare stars:
    rank_flare_rates does.

    targets: a list of 1 to 1000 stars (unless configured otherwise), each a TIC id such as
    'TIC 441420236' or a star name such as 'AU Mic', as for find_observations. The same TIC id
    written twice is refused; targets that turn out to be one star are counted once, under the
    first. cadence: 120 or 20 (seconds). sectors: optional, a list of TESS sectors. Left out, each
    star is searched in the archive and every sector with a SPOC light curve at this cadence is
    used. With exactly one named sector no star is searched; with two or more, each star is
    searched once and a named sector it does not have is a row "no SPOC light curve at this
    cadence". qpp_flares: optional, how many flares of each star-sector get the test of test_qpp,
    from 0 (the default: no test) to 5 (unless configured otherwise). It needs cadence=20, for the
    reason test_qpp gives. One survey runs at most 2000 star-sectors (unless configured
    otherwise): with named sectors, more stars times sectors are refused at once; without, the job
    stops as soon as the stars found so far have more.

    For every star-sector the job runs the detection of detect_flares with its default thresholds,
    stored as an ordinary run with the run id detect_flares gives: stored runs are used as they
    are, detect_flares returns the survey's runs at once, and test_qpp and estimate_completeness
    take their run ids (detection_run_id in survey.csv). The QPP tests are test_qpp runs with its
    default number of seeds, which test_qpp returns at once. A star or star-sector that cannot be
    measured (a name not resolved, no light curve listed, two products, an unreadable file, a
    failed detection) is a row with its reason, and the survey goes on.

    Which library does what: as in detect_flares (lightkurve reads and cleans each SPOC file;
    AltaiPony detrends, finds the flares and measures their equivalent duration, ed_rec) and
    test_qpp (AFINO). flare-mcp's own steps are declared in every result: observing_days (the
    cadences left after cleaning times the cadence); flares_per_day (flares / observing_days, for a
    star over its measured sectors together); short_detections (flares of 3 cadences or fewer);
    the flares tested (the largest finite ed_rec first, of equal ones the earlier row of
    flares.csv, a rule that favours long, large flares); and qpp_candidates (the tested flares
    with the verdict "stationary QPP candidate" only; a period listed with another verdict is not
    a detection).

    Caveats: the counts are raw. flares_per_day is not corrected for missed flares, and the share
    of flares the search finds differs from star to star, so it must not be compared between
    stars. flares and flares_per_day include the short detections, which can be cosmic rays or
    noise. qpp_candidates over the flares tested is not an occurrence rate: the false-alarm rate of
    the QPP procedure was not measured. The caveats of detect_flares and test_qpp hold for every
    row. A row was true when it was made (made_at, for the run id and checksums it names); a run
    made again later can differ.

    The reply is kept short: a summary, the counts, the first 20 stars in the order given (status,
    sectors measured, flares, observing days, flares per day, QPP candidates) and up to 10 QPP
    candidates with their period, fewer when long names and warnings would make it too long, the
    count of rows not shown, a short declaration, the caveat, one warning per kind with its count,
    a compact provenance and the paths of the files, relative to the flare-mcp data folder:
    survey.csv (every star-sector, with its run id and checksums), survey_stars.csv (every star),
    survey_qpp.csv (every tested flare, when qpp_flares is above 0) and provenance.json (the full
    request and declaration). No figure.

    Run time, rough estimates: about 12 s for each star's archive search (none with one named
    sector and TIC ids only), about 25 s for each star-sector whose detection is not stored yet,
    and for each QPP test the time test_qpp takes (about 10 s on 8 worker processes and 35 s on
    one, at 5 seeds). A stored star-sector takes about a second. The star-sectors run one after
    the other. At 2-minute cadence without QPP tests: 100 stars in one named sector take about 42
    minutes, one job; 300 stars with all their sectors take about an hour of archive searching
    before the first detection; 1000 stars in one named sector take about 7 hours, so about 8
    calls at the default job time limit of 60 minutes (or one call with FLARE_MCP_JOB_TIME_LIMIT_S
    raised), and without a named sector 3.3 hours more of searching; the largest survey allowed,
    10000 star-sectors, about 70 hours.

    Disk: every star-sector keeps its downloaded light curve and its detection run, as a
    detect_flares call does, so that each row can be checked. A download is about 2 MB at 120 s
    and 11.5 MB at 20 s (measured on TESS files); the run's own files come on top, about 2.5 MB
    at 120 s (measured on two stars of sector 1) and 6.7 MB at 20 s, plus about 0.8 MB for each
    QPP test (measured on one star-sector, AU Mic in sector 27: about 17 MB with its 10.6 MB
    download). So the default limit of 5 GB (FLARE_MCP_MAX_DISK_GB) holds on the order of 1000
    star-sectors at 2-minute cadence and 300 at 20 s without QPP tests. At 2-minute cadence the
    100-star example needs about 0.5 GB, the 1000-star one about 5 GB and the largest survey about
    50 GB, and at 20 s about four times that. Raise
    FLARE_MCP_MAX_DISK_GB before a larger survey. A job that reaches the limit stops (disk_full),
    and the call is refused while the folder is at or over the limit; raise it or free space, then
    call again to continue.

    Always a background job; the reply gives the job id and the expected run time. The job runs
    by itself on this machine and keeps running if the client is closed. Do not call get_job in a
    loop: check once after the expected run time, or let the user come back to it later. Each
    star-sector is stored as it finishes: when the job reaches its time limit or the archive
    fails, call survey_flares again with the same arguments to continue with what is left. A
    repeated call returns a finished survey at once while it is younger than the search cache
    (FLARE_MCP_SEARCH_CACHE_DAYS); after that, a call searches the archive again and reuses every
    stored detection and QPP test. A survey of TIC ids in one named sector whose star-sectors all
    have a detection does not go out of date. With FLARE_MCP_SEARCH_CACHE_DAYS=0, get_job delivers
    the finished survey, and a new survey_flares call starts the searches again.
    """
    try:
        config = load_config()
        args = (targets, cadence, sectors, qpp_flares)
        prepared, existing = await anyio.to_thread.run_sync(_prepare_survey, config, args)
        if existing is not None:
            return await _finished_survey(config, existing, None, [])
        view = await anyio.to_thread.run_sync(survey.submit, EXECUTOR, config, prepared)
    except _USER_ERRORS as exc:
        raise ToolError(str(exc)) from exc
    job = prepared["job_id"]
    view, params, result = await anyio.to_thread.run_sync(survey.job_outcome, config.home, job)
    if result is not None:
        return await _finished_survey(config, result, job, [])
    if view is not None and view.state in executor.LIVE:
        return _waiting(job, view, [], survey.TASK, prepared["params"])
    if view is not None and view.state == "done":
        return _gone(job, [], survey.TASK)
    raise ToolError(_stopped(job, view or executor.JobView("dead"), prepared["params"], survey.TASK)[0])


class _Task(NamedTuple):
    """What get_job needs to know about the jobs of one tool: the task module (job_outcome,
    request_warnings, params_problem), how a finished result is shown, the run-time estimate and
    how far a job got (empty when the task keeps no record of that; given the job's started_mono,
    a survey shows only what that job recorded)."""

    module: Any
    finish: Callable[[Config, dict, str | None, list[str]], Awaitable[CallToolResult]]
    run_time: Callable[[dict | None, int | None, float | None], tuple[str, str]]
    progress: Callable[[Any, dict | None, bool, float | None], str]


async def _finished_qpp_job(config: Config, result: dict, job_id: str | None, warnings: list[str]) -> CallToolResult:
    """_finished_qpp with the signature of _finished. A QPP reply carries no request warnings
    (qpp.request_warnings has none)."""
    return await _finished_qpp(config, result, job_id)


async def _finished_completeness_job(
    config: Config, result: dict, job_id: str | None, warnings: list[str]
) -> CallToolResult:
    """_finished_completeness with the signature of _finished. A completeness reply carries no
    request warnings (completeness.request_warnings has none)."""
    return await _finished_completeness(config, result, job_id)


async def _finished_rank_job(config: Config, result: dict, job_id: str | None, warnings: list[str]) -> CallToolResult:
    """_finished_rank with the signature of _finished. A ranking's warnings are in its result
    (rank.request_warnings has none)."""
    return await _finished_rank(config, result, job_id)


_TASKS = {
    flares.TASK: _Task(flares, _finished, _flares_run_time, _no_progress),
    qpp.TASK: _Task(qpp, _finished_qpp_job, _qpp_run_time, _no_progress),
    completeness.TASK: _Task(completeness, _finished_completeness_job, _completeness_run_time, _no_progress),
    rank.TASK: _Task(rank, _finished_rank_job, _rank_run_time, _rank_progress),
    survey.TASK: _Task(survey, _finished_survey, _survey_run_time, _survey_progress),
}


_JOB_IDS_COME_FROM = (
    "Job ids come from detect_flares, test_qpp, estimate_completeness, rank_flare_rates and survey_flares."
)


def _job_task(home, job_id: str) -> str | None:
    """The tool that started the job, read with the same locked re-read as the job's state, or
    None when it cannot be read. Never a guess."""
    task = executor.read_task(home, job_id)
    return task if task in _TASKS else None


@mcp.tool()
async def get_job(job_id: _TEXT) -> CallToolResult:
    """Report the state of a job that detect_flares, test_qpp, estimate_completeness,
    rank_flare_rates or survey_flares started, with its result when it is done.

    job_id: the 16-character id the tool returned. The state is one of starting, running, done,
    failed, timed_out (stopped at the job time limit) or dead (the worker process ended without
    recording a result, for example because it was killed). For a done job the tool's full result
    is returned, read with the same checks as a repeated call of that tool, except that a finished
    rank_flare_rates job returns its ranking also once its archive searches are older than the
    search cache, and a finished survey_flares job its survey once its tables are (a repeated call
    then makes it again); if it is no longer available, calling the tool again with the same
    arguments computes it again. For a failed, timed-out or dead job the
    reason, the stage that failed, the exception class name and the name of the job's log file
    are returned; calling the tool again with the same arguments starts the job again, unless the
    reason says what to do instead. For a rank_flare_rates or survey_flares job the reply also
    says, once that is known, how far it got (the star being searched, or how many star-sectors
    are done) and, for a stopped job, where it stopped; calling the tool again goes on from what is
    done.

    A job runs by itself on this machine and keeps running if the client is closed. Do not call
    get_job in a loop: a detect_flares job needs about a minute on first use of a sector, a
    test_qpp, estimate_completeness, rank_flare_rates or survey_flares job the time its reply
    gave, so check once after that, or let the user come back to it later.
    """
    try:
        config = load_config()
        validate_job_id(job_id)
    except _USER_ERRORS as exc:
        raise ToolError(str(exc)) from exc
    task = await anyio.to_thread.run_sync(_job_task, config.home, job_id)
    if task is None:
        if await anyio.to_thread.run_sync(executor.read_job, config.home, job_id) is None:
            raise ToolError(f"There is no job with id {job_id}. {_JOB_IDS_COME_FROM}")
        raise ToolError(
            f"The parameters of job {job_id} cannot be read, so it is not known which tool started it. Call that "
            "tool again with the same arguments."
        )
    entry = _TASKS[task]
    view, params, result = await anyio.to_thread.run_sync(entry.module.job_outcome, config.home, job_id)
    if view is None:
        raise ToolError(f"There is no job with id {job_id}. {_JOB_IDS_COME_FROM}")
    warnings = entry.module.request_warnings(params)
    if result is not None:
        return await entry.finish(config, result, job_id, warnings)
    if view.state in executor.LIVE:
        return _waiting(job_id, view, warnings, task, params)
    problem = await anyio.to_thread.run_sync(entry.module.params_problem, config.home, job_id)
    if view.state == "done":
        return _gone(job_id, warnings, task, problem)
    summary, data = _stopped(job_id, view, params, task, problem)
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
