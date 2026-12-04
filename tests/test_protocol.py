"""Drive the server through the MCP SDK's in-memory client, with MAST faked."""

import pytest
from mcp import Client

from flare_mcp import __version__, server
from flare_mcp.tasks import observations

FAKE_ROWS = [
    {"target_name": "441420236", "sector": 27, "cadence_s": 20, "author": "SPOC", "year": 2020, "product": "a.fits"},
    {"target_name": "441420236", "sector": 27, "cadence_s": 600, "author": "QLP", "year": 2020, "product": "b.fits"},
]


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture(autouse=True)
def fake_mast(monkeypatch):
    monkeypatch.setattr(observations, "resolve_tic", lambda name: 441420236)
    monkeypatch.setattr(observations, "search_mast", lambda tic_id: [dict(r) for r in FAKE_ROWS])


@pytest.mark.anyio
async def test_an_archive_that_never_answers_hits_the_deadline(monkeypatch):
    import dataclasses
    import threading
    import time

    real_config = server.load_config()
    # The allowed range starts at 5 s; a tiny deadline keeps the test fast.
    monkeypatch.setattr(server, "load_config", lambda: dataclasses.replace(real_config, archive_timeout_s=0.2))
    release = threading.Event()
    monkeypatch.setattr(observations, "find_observations", lambda target: release.wait(30))
    try:
        async with Client(server.mcp) as client:
            started = time.monotonic()
            result = await client.call_tool("find_observations", {"target": "TIC 5"})
            elapsed = time.monotonic() - started
    finally:
        release.set()  # let the abandoned worker thread finish
    assert result.is_error
    assert "The archive did not answer within 0.2 s. Try again later." in result.content[0].text
    assert elapsed < 5


@pytest.mark.anyio
async def test_list_and_call_tools():
    async with Client(server.mcp) as client:
        assert server.mcp.version == __version__
        tools = await client.list_tools()
        assert [t.name for t in tools.tools] == [
            "find_observations", "detect_flares", "test_qpp", "estimate_completeness", "rank_flare_rates",
            "survey_flares", "get_job",
        ]
        assert "Downloads nothing" in tools.tools[0].description

        result = await client.call_tool("find_observations", {"target": "AU Mic"})
        assert not result.is_error
        data = result.structured_content
        assert set(data) == {"summary", "observations", "files", "provenance", "warnings"}
        assert data["provenance"]["tic_id"] == 441420236
        assert [r["analyzable"] for r in data["observations"]] == [True, False]
        lines = result.content[0].text.splitlines()
        assert lines[0] == data["summary"]
        assert lines[1] == "sector 27, 20 s, SPOC, 2020, analyzable, a.fits"
        assert lines[2] == "sector 27, 600 s, QLP, 2020, not analyzable (full-frame-image light curve from QLP), b.fits"
        assert lines[3] == f"Warning: {data['warnings'][0]}"
        assert lines[3].startswith("Warning: 'AU Mic' was matched by position only.")
        prov = data["provenance"]
        assert lines[4] == (
            f"Target 'AU Mic' is TIC 441420236. Archive search made {prov['searched_at']} with lightkurve "
            f"{prov['lightkurve_version']}, fresh from MAST. Listed by flare-mcp {__version__}."
        )
        assert len(lines) == 5


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("bad", "message"),
    [
        (
            "../../etc/passwd",
            "target is not accepted (the value given looks like a file path and is not shown). Use 'TIC <digits>'",
        ),
        ("Alpha;Cen", "target is not accepted (got 'Alpha;Cen'). Use 'TIC <digits>' or a star name"),
        ("TIC 0", "'TIC 0' is not a valid TIC id"),
        ("", "target is empty. Give a TIC id such as 'TIC 441420236' or a star name."),
        ("TIC " + "1" * 5000, "target is longer than 100 characters"),
    ],
)
async def test_bad_target_is_a_tool_error(bad, message):
    async with Client(server.mcp) as client:
        result = await client.call_tool("find_observations", {"target": bad})
        assert result.is_error
        assert message in result.content[0].text


@pytest.mark.anyio
async def test_archive_and_name_errors_reach_the_client(monkeypatch):
    def unreachable(tic_id):
        raise observations.ArchiveError("The MAST archive search for TIC 5 failed (ConnectionError). Try again later.")

    def unknown(name):
        raise observations.NameNotResolved(f"The MAST name resolver does not know the name {name!r}.")

    monkeypatch.setattr(observations, "search_mast", unreachable)
    monkeypatch.setattr(observations, "resolve_tic", unknown)
    async with Client(server.mcp) as client:
        result = await client.call_tool("find_observations", {"target": "TIC 5"})
        assert result.is_error
        assert "failed (ConnectionError). Try again later." in result.content[0].text
        result = await client.call_tool("find_observations", {"target": "Notastar"})
        assert result.is_error
        assert "does not know the name 'Notastar'" in result.content[0].text


@pytest.mark.anyio
async def test_an_internal_bug_is_not_passed_off_as_a_user_error(monkeypatch):
    def buggy(tic_id):
        raise KeyError("cadence_s")

    monkeypatch.setattr(observations, "search_mast", buggy)
    caught = []
    original = server.ToolError

    class SpyToolError(original):
        def __init__(self, *args):
            caught.append(args)
            super().__init__(*args)

    monkeypatch.setattr(server, "ToolError", SpyToolError)
    async with Client(server.mcp) as client:
        result = await client.call_tool("find_observations", {"target": "TIC 5"})
    assert result.is_error
    assert caught == []  # server.py did not turn the KeyError into a user-facing message
