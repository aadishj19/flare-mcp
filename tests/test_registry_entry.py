"""Keep server.json, the MCP Registry entry, in step with the package."""

import json
import tomllib
from pathlib import Path

import pytest

from flare_mcp import __version__

ROOT = Path(__file__).parent.parent
REPO_URL = "https://github.com/aadishj19/flare-mcp"
SCHEMA_URL = "https://static.modelcontextprotocol.io/schemas/2025-12-11/server.schema.json"
DOCS_URL = "https://flare-mcp.readthedocs.io/en/latest/"


def test_server_json_matches_the_package():
    entry_path = ROOT / "server.json"
    if not entry_path.exists():
        # A source archive ships tests/ but not server.json. A checkout must have it.
        if (ROOT / ".git").exists():
            pytest.fail("server.json is missing from the checkout")
        pytest.skip("server.json is not part of a source archive")

    entry = json.loads(entry_path.read_text(encoding="utf-8"))
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]

    assert entry["version"] == __version__
    assert entry["description"] == project["description"]
    assert len(entry["description"]) <= 100  # the registry's limit
    assert entry["name"] == "io.github.aadishj19/flare-mcp"
    assert entry["$schema"] == SCHEMA_URL
    assert entry["websiteUrl"] == DOCS_URL
    assert entry["repository"]["url"] == REPO_URL
    assert entry["repository"]["source"] == "github"
    # Installed from a git checkout, so there is nothing to list as a package.
    assert "packages" not in entry
    assert "remotes" not in entry
