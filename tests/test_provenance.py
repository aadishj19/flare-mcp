import copy
import json
from importlib import metadata

import pytest

from flare_mcp import __version__, provenance
from flare_mcp.config import AFINO_COMMIT, ALTAIPONY_COMMIT
from flare_mcp.validation import validate_job_id, validate_run_id

LIBS = {
    "altaipony": {"version": "2.1.2", "commit": ALTAIPONY_COMMIT},
    "afino": {"version": "0.5", "commit": AFINO_COMMIT},
    "lightkurve": {"version": "2.6.0"},
}
BASE = dict(
    mission="TESS",
    tic_id=441420236,
    sector=27,
    cadence=20,
    parameters={"N1": 3, "N2": 2, "N3": 3, "max_window": 60, "minsep": 3},
    libraries=LIBS,
    project_version="0.1.0",
)


def test_run_id_format_matches_validation():
    assert validate_run_id(provenance.run_id(**BASE))


def test_run_id_stable_across_key_order():
    shuffled = dict(BASE)
    shuffled["parameters"] = dict(reversed(list(BASE["parameters"].items())))
    shuffled["libraries"] = {k: dict(reversed(list(v.items()))) for k, v in reversed(list(LIBS.items()))}
    assert provenance.run_id(**shuffled) == provenance.run_id(**BASE)


def test_run_id_changes_with_parameter_commit_and_version():
    first = provenance.run_id(**BASE)
    changes = {
        "parameter": lambda o: o["parameters"].__setitem__("N3", 2),
        "commit": lambda o: o["libraries"]["altaipony"].__setitem__("commit", "0" * 40),
        "library version": lambda o: o["libraries"]["lightkurve"].__setitem__("version", "2.6.1"),
        "project version": lambda o: o.__setitem__("project_version", "0.1.1"),
        "sector": lambda o: o.__setitem__("sector", 28),
        "cadence": lambda o: o.__setitem__("cadence", 120),
        "tic_id": lambda o: o.__setitem__("tic_id", 441420237),
        "mission": lambda o: o.__setitem__("mission", "KEPLER"),
    }
    for name, change in changes.items():
        other = copy.deepcopy(BASE)
        change(other)
        assert provenance.run_id(**other) != first, name


def test_integral_float_equals_int_and_note_is_not_hashed():
    as_floats = copy.deepcopy(BASE)
    as_floats["parameters"]["max_window"] = 60.0
    as_floats["cadence"] = 20.0
    assert provenance.run_id(**as_floats) == provenance.run_id(**BASE)
    fractional = copy.deepcopy(BASE)
    fractional["parameters"]["max_window"] = 60.5
    assert provenance.run_id(**fractional) != provenance.run_id(**BASE)
    noted = copy.deepcopy(BASE)
    noted["libraries"]["altaipony"]["note"] = "installed commit could not be read"
    assert provenance.run_id(**noted) == provenance.run_id(**BASE)


@pytest.mark.parametrize(
    "bad",
    [
        {1: 3},
        {"N1": float("nan")},
        {"N1": float("inf")},
        {"N1": {3, 4}},
        {"N1": b"3"},
        {"N1": object()},
    ],
)
def test_unsupported_values_raise_type_error(bad):
    with pytest.raises(TypeError, match="id"):
        provenance.run_id(**{**BASE, "parameters": bad})


def test_large_integral_float_is_not_collapsed_to_an_int():
    exact = copy.deepcopy(BASE)
    exact["parameters"]["N1"] = 2**60 + 1
    as_float = copy.deepcopy(BASE)
    as_float["parameters"]["N1"] = float(2**60 + 1)  # rounds to 2**60
    rounded_int = copy.deepcopy(BASE)
    rounded_int["parameters"]["N1"] = 2**60
    assert provenance.run_id(**as_float) != provenance.run_id(**exact)
    assert provenance.run_id(**as_float) != provenance.run_id(**rounded_int)


def _nested(depth):
    value: list = []
    for _ in range(depth):
        value = [value]
    return value


@pytest.mark.parametrize(
    ("change", "says"),
    [
        ({"parameters": {"N1": _nested(100000)}}, "nested too deeply"),
        ({"parameters": {"N1": 10**5000}}, "too large"),
        ({"parameters": [1, 2]}, "parameters must be a dict"),
        ({"parameters": None}, "parameters must be a dict"),
        ({"libraries": []}, "libraries must be a dict"),
    ],
)
def test_bad_shapes_raise_our_own_type_error(change, says):
    with pytest.raises(TypeError, match=says):
        provenance.run_id(**{**BASE, **change})


def test_job_id_args_must_be_a_dict():
    with pytest.raises(TypeError, match="args must be a dict"):
        provenance.job_id("detect_flares", ["TIC 5"], libraries=LIBS)


def test_run_and_job_payloads_carry_their_kind(monkeypatch):
    seen = []
    monkeypatch.setattr(provenance, "_digest", lambda payload: seen.append(payload) or "0" * 16)
    provenance.run_id(**BASE)
    provenance.job_id("detect_flares", {}, libraries=LIBS)
    provenance.completeness_run_id(**COMPLETENESS)
    provenance.rank_run_id(**RANK)
    provenance.survey_run_id(**SURVEY)
    assert [p["kind"] for p in seen] == ["run", "job", "completeness", "ranking", "survey"]


COMPLETENESS = dict(
    detection_run_id="0123456789abcdef",
    data_checksum="sha256:" + "a" * 64,
    rounds=48,
    procedure={"revision": 1, "base_seed": 20261130, "fwhm_min": [2, 60]},
    libraries=LIBS,
    project_version="0.1.0",
)


def test_completeness_run_id_changes_with_every_input_and_nothing_else():
    first = provenance.completeness_run_id(**COMPLETENESS)
    assert validate_run_id(first)
    shuffled = {**COMPLETENESS, "procedure": dict(reversed(list(COMPLETENESS["procedure"].items())))}
    assert provenance.completeness_run_id(**shuffled) == first
    as_floats = copy.deepcopy(COMPLETENESS)
    as_floats["procedure"]["fwhm_min"] = [2.0, 60.0]
    assert provenance.completeness_run_id(**as_floats) == first
    changes = {
        "detection run": lambda o: o.__setitem__("detection_run_id", "fedcba9876543210"),
        "data file": lambda o: o.__setitem__("data_checksum", "sha256:" + "b" * 64),
        "rounds": lambda o: o.__setitem__("rounds", 47),
        "procedure": lambda o: o["procedure"].__setitem__("base_seed", 1),
        "library version": lambda o: o["libraries"]["lightkurve"].__setitem__("version", "2.6.1"),
        "project version": lambda o: o.__setitem__("project_version", "0.1.1"),
    }
    for name, change in changes.items():
        other = copy.deepcopy(COMPLETENESS)
        change(other)
        assert provenance.completeness_run_id(**other) != first, name
    with pytest.raises(TypeError, match="procedure must be a dict"):
        provenance.completeness_run_id(**{**COMPLETENESS, "procedure": [1]})


RANK = dict(
    targets=["TIC 5", "AU Mic"],
    cadence=120,
    min_ed=5.0,
    sectors=None,
    parameters={"find_flares": {"N1": 3}},
    rounds=48,
    procedure={"revision": 1, "pass_fraction": 0.5},
    completeness_procedure={"revision": 1, "base_seed": 20261130},
    libraries=LIBS,
    project_version="0.1.0",
)


def test_rank_run_id_changes_with_every_input_and_nothing_else():
    first = provenance.rank_run_id(**RANK)
    assert validate_run_id(first)
    shuffled = {**RANK, "procedure": dict(reversed(list(RANK["procedure"].items())))}
    assert provenance.rank_run_id(**shuffled) == first
    assert provenance.rank_run_id(**{**RANK, "min_ed": 5}) == first  # an integral float is its int
    changes = {
        "targets": lambda o: o.__setitem__("targets", ["TIC 5"]),
        "target order": lambda o: o.__setitem__("targets", ["AU Mic", "TIC 5"]),
        "cadence": lambda o: o.__setitem__("cadence", 20),
        "min_ed": lambda o: o.__setitem__("min_ed", 5.5),
        "sectors": lambda o: o.__setitem__("sectors", [1]),
        "parameters": lambda o: o["parameters"]["find_flares"].__setitem__("N1", 4),
        "rounds": lambda o: o.__setitem__("rounds", 47),
        "procedure": lambda o: o["procedure"].__setitem__("pass_fraction", 0.6),
        "completeness procedure": lambda o: o["completeness_procedure"].__setitem__("base_seed", 1),
        "library version": lambda o: o["libraries"]["lightkurve"].__setitem__("version", "2.6.1"),
        "project version": lambda o: o.__setitem__("project_version", "0.1.1"),
    }
    for name, change in changes.items():
        other = copy.deepcopy(RANK)
        change(other)
        assert provenance.rank_run_id(**other) != first, name
    for name in ("parameters", "procedure", "completeness_procedure"):
        with pytest.raises(TypeError, match=f"{name} must be a dict"):
            provenance.rank_run_id(**{**RANK, name: [1]})


SURVEY = dict(
    targets=["TIC 5", "AU Mic"],
    cadence=20,
    sectors=None,
    parameters={"find_flares": {"N1": 3}},
    qpp_flares=2,
    seeds=5,
    procedure={"revision": 1, "selection": "largest ed_rec"},
    qpp_procedure={"taus": [1, 2], "window_factor": 1.0},
    libraries=LIBS,
    project_version="0.1.0",
)


def test_survey_run_id_changes_with_every_input_and_nothing_else():
    first = provenance.survey_run_id(**SURVEY)
    assert validate_run_id(first)
    shuffled = {**SURVEY, "procedure": dict(reversed(list(SURVEY["procedure"].items())))}
    assert provenance.survey_run_id(**shuffled) == first
    as_floats = copy.deepcopy(SURVEY)
    as_floats["qpp_procedure"]["window_factor"] = 1
    assert provenance.survey_run_id(**as_floats) == first  # an integral float is its int
    changes = {
        "targets": lambda o: o.__setitem__("targets", ["TIC 5"]),
        "target order": lambda o: o.__setitem__("targets", ["AU Mic", "TIC 5"]),
        "cadence": lambda o: o.__setitem__("cadence", 120),
        "sectors": lambda o: o.__setitem__("sectors", [1]),
        "parameters": lambda o: o["parameters"]["find_flares"].__setitem__("N1", 4),
        "qpp_flares": lambda o: o.__setitem__("qpp_flares", 3),
        "seeds": lambda o: o.__setitem__("seeds", 4),
        "no seeds": lambda o: o.__setitem__("seeds", None),
        "procedure": lambda o: o["procedure"].__setitem__("revision", 2),
        "qpp procedure": lambda o: o["qpp_procedure"].__setitem__("window_factor", 2.0),
        "library version": lambda o: o["libraries"]["lightkurve"].__setitem__("version", "2.6.1"),
        "project version": lambda o: o.__setitem__("project_version", "0.1.1"),
    }
    for name, change in changes.items():
        other = copy.deepcopy(SURVEY)
        change(other)
        assert provenance.survey_run_id(**other) != first, name
    for name in ("parameters", "procedure", "qpp_procedure"):
        with pytest.raises(TypeError, match=f"{name} must be a dict"):
            provenance.survey_run_id(**{**SURVEY, name: [1]})


def test_numpy_scalars_are_refused():
    np = pytest.importorskip("numpy")
    for scalar in (np.int64(3), np.float64(3.5), np.bool_(True)):
        with pytest.raises(TypeError, match="cannot go into an id"):
            provenance.run_id(**{**BASE, "parameters": {"N1": scalar}})


def test_job_id():
    args = {"target": "TIC 441420236", "sector": 27, "cadence": 20}
    first = provenance.job_id("detect_flares", args, libraries=LIBS, project_version="0.1.0")
    assert validate_job_id(first)
    assert first == provenance.job_id(
        "detect_flares", dict(reversed(list(args.items()))), libraries=LIBS, project_version="0.1.0"
    )
    assert first != provenance.job_id("detect_flares", {**args, "sector": 28}, libraries=LIBS, project_version="0.1.0")
    assert first != provenance.job_id("other_tool", args, libraries=LIBS, project_version="0.1.0")
    assert first != provenance.job_id("detect_flares", args, libraries=LIBS, project_version="0.1.1")
    other_libs = copy.deepcopy(LIBS)
    other_libs["afino"]["commit"] = "1" * 40
    assert first != provenance.job_id("detect_flares", args, libraries=other_libs, project_version="0.1.0")


def test_library_versions_reads_installed_commits():
    libs = provenance.library_versions()
    assert libs["altaipony"]["commit"] == ALTAIPONY_COMMIT
    assert libs["afino"]["commit"] == AFINO_COMMIT
    assert libs["altaipony"]["commit_verified"] is True
    assert libs["afino"]["commit_verified"] is True
    assert "note" not in libs["altaipony"]
    for dist in ("lightkurve", "celerite2", "pandas", "emcee", "numpy", "scipy", "astropy", "astroquery"):
        assert libs[dist]["version"] == metadata.version(dist)


@pytest.mark.parametrize(
    "failure",
    [
        UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte"),
        PermissionError("direct_url.json"),
        OSError("disk error"),
    ],
)
def test_unreadable_install_metadata_falls_back_to_unverified(monkeypatch, failure):
    class Unreadable:
        version = "2.1.2"  # metadata.version() reads this through distribution()

        def read_text(self, name):
            raise failure

    real_distribution = provenance.metadata.distribution
    monkeypatch.setattr(
        provenance.metadata,
        "distribution",
        lambda dist: Unreadable() if dist in ("altaipony", "afino") else real_distribution(dist),
    )
    libs = provenance.library_versions()
    assert libs["altaipony"] == {
        "version": "2.1.2",
        "commit": ALTAIPONY_COMMIT,
        "commit_verified": False,
        "note": "installed commit could not be read; this is the pinned commit",
    }
    assert libs["afino"]["commit_verified"] is False


def test_library_versions_falls_back_to_pinned_commit(monkeypatch):
    args = {k: v for k, v in BASE.items() if k != "libraries"}
    run_verified = provenance.run_id(**args)
    job_verified = provenance.job_id("detect_flares", {"sector": 27})
    monkeypatch.setattr(provenance, "_installed_commit", lambda dist: None)
    libs = provenance.library_versions()
    assert libs["altaipony"]["commit"] == ALTAIPONY_COMMIT
    assert libs["altaipony"]["commit_verified"] is False
    assert "pinned" in libs["altaipony"]["note"]
    # Same commit, but unchecked: an unverified build must not share ids with a verified one.
    assert provenance.run_id(**args) != run_verified
    assert provenance.job_id("detect_flares", {"sector": 27}) != job_verified


def test_verified_flag_is_hashed_and_note_is_not():
    verified = copy.deepcopy(BASE)
    verified["libraries"]["altaipony"]["commit_verified"] = True
    unverified = copy.deepcopy(BASE)
    unverified["libraries"]["altaipony"]["commit_verified"] = False
    assert provenance.run_id(**verified) != provenance.run_id(**unverified)
    noted = copy.deepcopy(unverified)
    noted["libraries"]["altaipony"]["note"] = "any text"
    assert provenance.run_id(**noted) == provenance.run_id(**unverified)


def test_celerite2_version_is_part_of_every_id(monkeypatch):
    args = {k: v for k, v in BASE.items() if k != "libraries"}
    run_before = provenance.run_id(**args)
    job_before = provenance.job_id("detect_flares", {"sector": 27})
    real_version = provenance._installed_version
    monkeypatch.setattr(
        provenance, "_installed_version", lambda dist: "0.0.1" if dist == "celerite2" else real_version(dist)
    )
    assert provenance.run_id(**args) != run_before
    assert provenance.job_id("detect_flares", {"sector": 27}) != job_before


def test_build_record_and_relative_paths(tmp_path):
    record = provenance.build_record(
        tic_id=441420236, mission="TESS", sector=27, cadence=20, parameters={"N1": 3}, seed=7, libraries=LIBS
    )
    assert record["flare_mcp_version"] == __version__
    assert record["seed"] == 7
    assert record["data_file"] is None and record["data_checksum"] is None
    json.dumps(record)  # must be JSON-friendly

    home = tmp_path / "home"
    assert provenance.home_relative(home / "runs" / "abc" / "flares.csv", home) == "runs/abc/flares.csv"
    with pytest.raises(ValueError):
        provenance.home_relative(tmp_path / "outside.csv", home)
