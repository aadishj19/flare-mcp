"""MCP tool definitions. No science code lives here."""

import os
import sys
import threading
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import anyio
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import CallToolResult, TextContent

from flare_mcp import __version__
from flare_mcp.config import ConfigError, load_config
from flare_mcp.tasks import observations
from flare_mcp.validation import InvalidInput

# Errors whose message is written for the user. Anything else is a bug and is not dressed up.
_USER_ERRORS = (InvalidInput, ConfigError, observations.NameNotResolved, observations.ArchiveError)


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
async def find_observations(target: str) -> CallToolResult:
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

    A fresh archive search takes 10 to 20 s when a name has to be resolved first. Searches are
    cached for a few days, and the result says whether it came from the cache and when the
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
