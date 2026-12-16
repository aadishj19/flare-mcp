"""Keep CITATION.cff and .zenodo.json, the citation metadata, in step with the package."""

import json
from pathlib import Path

import pytest
import yaml  # PyYAML, a dependency of astropy

from flare_mcp import __version__

ROOT = Path(__file__).parent.parent
ORCID = "0009-0007-1278-2600"


def test_citation_files_match_the_package():
    cff_path = ROOT / "CITATION.cff"
    zenodo_path = ROOT / ".zenodo.json"
    for path in (cff_path, zenodo_path):
        if not path.exists():
            # A source archive ships tests/ but not the citation files. A checkout must have them.
            if (ROOT / ".git").exists():
                pytest.fail(f"{path.name} is missing from the checkout")
            pytest.skip(f"{path.name} is not part of a source archive")

    cff = yaml.safe_load(cff_path.read_text(encoding="utf-8"))
    zenodo = json.loads(zenodo_path.read_text(encoding="utf-8"))

    assert cff["version"] == __version__
    assert zenodo["version"] == __version__
    assert [author["orcid"] for author in cff["authors"]] == [f"https://orcid.org/{ORCID}"]
    assert [creator["orcid"] for creator in zenodo["creators"]] == [ORCID]
