"""Check the tables in the docs against the server.

The arguments table at the end of docs/tools.md is compared with the tool schemas. Not checked
there: the "Values" column, and the wording of the last cell of the two `sectors` rows. Those
were checked by hand.

The settings table in docs/settings.md is compared with flare_mcp.config. Not checked there:
the meaning of the "What it sets" column, and the default of `worker_processes`, which is
compared with a fixed sentence and not with the formula in the code.
"""

import dataclasses
from pathlib import Path

import pytest
from mcp import Client

from flare_mcp import config, server

TOOLS_MD = Path(__file__).parent.parent / "docs" / "tools.md"
SETTINGS_MD = Path(__file__).parent.parent / "docs" / "settings.md"


@pytest.fixture
def anyio_backend():
    return "asyncio"


def _table_rows():
    """The rows of the first table after "## Arguments", as (tool, argument, values, if left out).

    Tool and argument lose their backticks. The last cell is its visible text, without the
    backticks of a code span.
    """
    lines = TOOLS_MD.read_text(encoding="utf-8").splitlines()
    table = []
    for line in lines[lines.index("## Arguments") + 1:]:
        if line.startswith("|"):
            table.append(line)
        elif table:
            break
    parsed = []
    for line in table:
        stripped = line.strip()
        assert stripped.startswith("|") and stripped.endswith("|"), line
        cells = [cell.strip() for cell in stripped[1:-1].split("|")]
        assert len(cells) == 4, line
        parsed.append((line, cells))
    assert parsed[0][1] == ["Tool", "Argument", "Values", "If left out"]
    rows = []
    for line, (tool, argument, values, if_left_out) in parsed[2:]:  # skip the | --- | row
        for cell in (tool, argument):
            assert len(cell) > 2 and cell.startswith("`") and cell.endswith("`"), line
        tool, argument = tool[1:-1], argument[1:-1]
        assert "`" not in tool and "`" not in argument, line
        if len(if_left_out) > 2 and if_left_out.startswith("`") and if_left_out.endswith("`"):
            if_left_out = if_left_out[1:-1]
        assert "`" not in if_left_out, line
        rows.append((tool, argument, values, if_left_out))
    return rows


def _settings_rows():
    """The rows of the table in docs/settings.md, as (variable, what it sets, default, allowed).

    The variable loses its backticks.
    """
    lines = SETTINGS_MD.read_text(encoding="utf-8").splitlines()
    table = []
    for line in lines:
        if line.startswith("|"):
            table.append(line)
        elif table:
            break
    assert table, "no table in docs/settings.md"
    parsed = []
    for line in table:
        stripped = line.strip()
        assert stripped.startswith("|") and stripped.endswith("|"), line
        cells = [cell.strip() for cell in stripped[1:-1].split("|")]
        assert len(cells) == 4, line
        parsed.append((line, cells))
    assert parsed[0][1] == ["Variable", "What it sets", "Default", "Allowed"]
    assert parsed[1][1] == ["---", "---", "---", "---"]
    rows = []
    for line, (variable, what_it_sets, default, allowed) in parsed[2:]:
        assert variable.startswith("`") and variable.endswith("`"), line
        assert variable.count("`") == 2, line
        rows.append((variable[1:-1], what_it_sets, default, allowed))
    return rows


@pytest.mark.anyio
async def test_the_arguments_table_matches_the_tools():
    rows = _table_rows()
    async with Client(server.mcp) as client:
        tools = (await client.list_tools()).tools

    # Every tool once, in the server's order. A tool whose rows are split would appear twice.
    order = []
    for tool, _, _, _ in rows:
        if not order or order[-1] != tool:
            order.append(tool)
    assert order == [t.name for t in tools]
    for tool, argument, _, if_left_out in rows:
        assert if_left_out, (tool, argument)

    last_cell = {}
    for t in tools:
        names = list(t.input_schema["properties"])
        required = t.input_schema.get("required", [])
        own_rows = [row for row in rows if row[0] == t.name]
        assert [argument for _, argument, _, _ in own_rows] == names
        for _, argument, _, if_left_out in own_rows:
            assert (if_left_out == "required") == (argument in required), (t.name, argument)
            last_cell[t.name, argument] = if_left_out

    schemas = {t.name: t.input_schema["properties"] for t in tools}
    # These defaults come from the configuration, so the signature must not set one of its own.
    from_config = [
        ("test_qpp", "seeds"), ("estimate_completeness", "rounds"),
        ("detect_flares", "n1"), ("detect_flares", "n2"), ("detect_flares", "n3"),
    ]
    for tool, argument in from_config:
        assert schemas[tool][argument].get("default") is None, (tool, argument)

    cfg = config.load_config()
    d = config.detection_defaults
    assert last_cell["detect_flares", "method"] == schemas["detect_flares"]["method"]["default"]
    assert last_cell["survey_flares", "qpp_flares"] == str(schemas["survey_flares"]["qpp_flares"]["default"])
    assert last_cell["test_qpp", "seeds"] == str(cfg.qpp_seeds_default)
    assert last_cell["estimate_completeness", "rounds"] == str(cfg.injection_rounds_default)
    assert d(20)["N1"] == d(120)["N1"]
    assert last_cell["detect_flares", "n1"] == str(d(120)["N1"])
    assert last_cell["detect_flares", "n2"] == str(d(120)["N2"])
    assert last_cell["detect_flares", "n3"] == f"{d(120)['N3']} at 2-minute cadence, {d(20)['N3']} at 20-second cadence"


def test_the_settings_table_matches_the_configuration():
    rows = _settings_rows()
    cfg = config.load_config()
    names = [f.name for f in dataclasses.fields(config.Config) if f.name != "home"]

    # Every setting once, in the order of the Config fields.
    assert [variable for variable, _, _, _ in rows] == ["FLARE_MCP_" + name.upper() for name in names]

    for name, (variable, what_it_sets, default, allowed) in zip(names, rows):
        assert what_it_sets, variable
        low, high = config.allowed_range(name)
        assert allowed == f"{low:g} to {high:g}", variable
        if name == "worker_processes":
            # The default depends on the machine, so the page gives the rule in words.
            assert default == "half the logical processor cores, rounded down, at least 1 and at most 8"
        else:
            assert default == f"{getattr(cfg, name):g}", variable

    # The page says that these five may have a decimal point and the others are whole numbers.
    floats = {name for name in names if type(getattr(cfg, name)) is float}
    assert floats == {"inline_wait_s", "job_time_limit_s", "max_disk_gb", "search_cache_days", "archive_timeout_s"}
