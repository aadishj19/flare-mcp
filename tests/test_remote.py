"""Real MAST queries. Run with: uv run pytest -m remote"""

import pytest

from flare_mcp.tasks import observations

pytestmark = pytest.mark.remote


def test_au_mic():
    result = observations.find_observations("AU Mic")
    assert result["provenance"]["tic_id"] == 441420236
    analyzable = {(r["sector"], r["cadence_s"]) for r in result["observations"] if r["analyzable"]}
    assert {(1, 120), (27, 20), (27, 120)} <= analyzable
    assert all(r["author"] == "SPOC" for r in result["observations"] if r["analyzable"])
    assert any(not r["analyzable"] for r in result["observations"])
    print(result["summary"])


def test_name_with_apostrophe():
    assert observations.resolve_tic("Barnard's Star") == 325554331


def test_unknown_name_is_refused_with_a_request_for_the_tic_id():
    with pytest.raises(observations.NameNotResolved, match="Pass the TIC id"):
        observations.resolve_tic("Notastar XYZ 12")
