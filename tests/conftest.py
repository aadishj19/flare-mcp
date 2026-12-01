import os
import re

import pytest


def pytest_collection_modifyitems(config, items):
    """Skip tests marked ``remote`` unless the marker expression asks for them.

    pyproject.toml already deselects them by default. This keeps them off the network when
    the tests are run without that file, for example from a copy of the tests folder.
    """
    if re.search(r"(?<!not )\bremote\b", config.getoption("markexpr") or ""):
        return
    skip = pytest.mark.skip(reason="queries MAST; run with -m remote")
    for item in items:
        if "remote" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session", autouse=True)
def matplotlib_dir(tmp_path_factory):
    """Point matplotlib at a temporary folder for the whole run.

    Several tests import lightkurve or astroquery, which import matplotlib. Without this it
    would write its font cache and config folder under the real ~/.cache and ~/.config.
    Tests of the code that sets MPLCONFIGDIR unset it themselves through monkeypatch.
    """
    saved = os.environ.get("MPLCONFIGDIR")
    os.environ["MPLCONFIGDIR"] = str(tmp_path_factory.mktemp("matplotlib"))
    yield
    if saved is None:
        os.environ.pop("MPLCONFIGDIR", None)
    else:
        os.environ["MPLCONFIGDIR"] = saved


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    """Every test gets its own FLARE_MCP_HOME and no inherited FLARE_MCP_* settings."""
    for name in list(os.environ):
        if name.startswith("FLARE_MCP_"):
            monkeypatch.delenv(name)
    home = tmp_path / "flare-mcp-home"
    monkeypatch.setenv("FLARE_MCP_HOME", str(home))
    # Recorded here so that whatever a test sets it to is undone after that test.
    monkeypatch.setenv("MPLCONFIGDIR", os.environ["MPLCONFIGDIR"])
    return home
