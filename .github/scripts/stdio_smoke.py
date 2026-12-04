"""Start the installed flare-mcp command and talk to it over stdio, as an MCP client would.

Checks that the server answers initialize with its info, protocol version and tools capability,
that tools/list names at least find_observations, detect_flares, test_qpp, survey_flares and
get_job, that it writes nothing but JSON-RPC to stdout, and that it exits with status 0 once its
input is closed.
Standard library only, so it runs after `uv sync --no-dev`. Arguments, if given, are the command
to start instead of flare-mcp.
"""

import json
import os
import subprocess
import sys
import tempfile
import threading

EXPECTED = {"find_observations", "detect_flares", "test_qpp", "survey_flares", "get_job"}  # more tools are fine
INITIALIZE = {"protocolVersion": "2025-11-25", "capabilities": {}, "clientInfo": {"name": "smoke", "version": "0"}}
# Generous on purpose: the first start on a clean machine imports everything cold.
WATCHDOG_S = 300
EXIT_WAIT_S = 60


def fail(message):
    sys.exit(f"stdio smoke check failed: {message}")


def send(proc, message):
    proc.stdin.write(json.dumps({"jsonrpc": "2.0", **message}) + "\n")
    proc.stdin.flush()


def reply(proc, request_id):
    """The result for request_id, skipping notifications (messages without an id) on the way."""
    while True:
        line = proc.stdout.readline()
        if not line:
            fail(f"no reply to request {request_id}: the server closed its output or the watchdog stopped it")
        message = json.loads(line)
        if not isinstance(message, dict) or "id" in message:
            break
    if not isinstance(message, dict) or message["id"] != request_id or "result" not in message:
        fail(f"expected a JSON-RPC result for request {request_id}, got: {line.strip()}")
    return message["result"]


def main():
    command = sys.argv[1:] or ["flare-mcp"]
    with tempfile.TemporaryDirectory() as tmp:
        env = {k: v for k, v in os.environ.items() if not k.startswith("FLARE_MCP_")}
        env["FLARE_MCP_HOME"] = os.path.join(tmp, "home")
        try:
            proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env, text=True)
        except OSError as error:
            fail(f"could not start {command}: {error}")
        watchdog = threading.Timer(WATCHDOG_S, proc.kill)  # a hung server fails the check instead of hanging the job
        watchdog.start()
        try:
            send(proc, {"id": 1, "method": "initialize", "params": INITIALIZE})
            init = reply(proc, 1)
            if not (isinstance(init, dict) and {"serverInfo", "protocolVersion"} <= init.keys()
                    and "tools" in (init.get("capabilities") or {})):
                fail(f"initialize did not return server info, a protocol version and a tools capability: {init}")
            send(proc, {"method": "notifications/initialized"})
            send(proc, {"id": 2, "method": "tools/list"})
            names = [tool["name"] for tool in reply(proc, 2)["tools"]]
            missing = EXPECTED - set(names)
            if missing:
                fail(f"tools/list is missing {sorted(missing)}; it named {names}")
            proc.stdin.close()
            for line in proc.stdout.read().splitlines():
                try:
                    ok = json.loads(line).get("jsonrpc") == "2.0" if line.strip() else True
                except (ValueError, AttributeError):
                    ok = False
                if not ok:
                    fail(f"the server wrote something that is not JSON-RPC to stdout while stopping: {line}")
            try:
                status = proc.wait(timeout=EXIT_WAIT_S)
            except subprocess.TimeoutExpired:
                fail(f"the server did not exit within {EXIT_WAIT_S} s after its input was closed")
            if status != 0:
                fail(f"the server exited with status {status} after its input was closed")
        except (OSError, ValueError, KeyError, TypeError) as error:  # a broken pipe or a reply of the wrong shape
            fail(f"the exchange broke off: {error!r}")
        finally:
            watchdog.cancel()
            if proc.poll() is None:
                proc.kill()
            proc.wait()
    print(f"flare-mcp answered over stdio with tools: {', '.join(names)}")


if __name__ == "__main__":
    main()
