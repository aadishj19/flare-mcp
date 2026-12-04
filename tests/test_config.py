from pathlib import Path

import pytest

from flare_mcp import provenance
from flare_mcp.config import ConfigError, detection_defaults, load_config


def test_defaults(monkeypatch):
    monkeypatch.delenv("FLARE_MCP_HOME")
    config = load_config()
    assert config.home == Path.home() / ".flare-mcp"
    assert config.inline_wait_s == 20
    assert config.job_time_limit_s == 3600
    assert config.max_jobs == 2
    assert 1 <= config.worker_processes <= 8
    assert (config.max_rank_stars, config.max_rank_pairs) == (20, 60)
    assert (config.max_survey_stars, config.max_survey_pairs, config.max_survey_qpp_flares) == (1000, 2000, 5)
    assert (config.injection_rounds_default, config.injection_rounds_max) == (48, 100)
    assert (config.qpp_seeds_default, config.qpp_seeds_max) == (5, 10)
    assert config.max_disk_gb == 5
    assert config.search_cache_days == 7
    assert config.archive_timeout_s == 120


@pytest.mark.parametrize(("value", "ok"), [("5", True), ("3600", True), ("45.5", True), ("4.9", False), ("3601", False)])
def test_archive_timeout_range(monkeypatch, value, ok):
    monkeypatch.setenv("FLARE_MCP_ARCHIVE_TIMEOUT_S", value)
    if ok:
        assert load_config().archive_timeout_s == float(value)
    else:
        with pytest.raises(ConfigError, match="FLARE_MCP_ARCHIVE_TIMEOUT_S must be between 5 and 3600"):
            load_config()


@pytest.mark.parametrize(
    ("name", "field", "low", "high"),
    [
        ("FLARE_MCP_MAX_SURVEY_STARS", "max_survey_stars", 1, 1000),
        ("FLARE_MCP_MAX_SURVEY_PAIRS", "max_survey_pairs", 1, 10000),
        ("FLARE_MCP_MAX_SURVEY_QPP_FLARES", "max_survey_qpp_flares", 0, 20),
    ],
)
def test_survey_limits_take_their_whole_range_and_nothing_outside_it(monkeypatch, name, field, low, high):
    for value in (low, high):
        monkeypatch.setenv(name, str(value))
        assert getattr(load_config(), field) == value
    for value in (low - 1, high + 1):
        if value < 0:  # a minus sign is refused as not a whole number, which another test covers
            continue
        monkeypatch.setenv(name, str(value))
        with pytest.raises(ConfigError, match=f"{name} must be between {low} and {high}"):
            load_config()


def test_overrides_are_read_on_each_call(monkeypatch, tmp_path):
    monkeypatch.setenv("FLARE_MCP_HOME", str(tmp_path / "elsewhere"))
    monkeypatch.setenv("FLARE_MCP_MAX_JOBS", "4")
    monkeypatch.setenv("FLARE_MCP_INLINE_WAIT_S", " 7.5 ")
    monkeypatch.setenv("FLARE_MCP_MAX_DISK_GB", "1.")
    monkeypatch.setenv("FLARE_MCP_SEARCH_CACHE_DAYS", ".5")
    config = load_config()
    assert config.home == tmp_path / "elsewhere"
    assert config.max_jobs == 4
    assert config.inline_wait_s == 7.5
    assert config.max_disk_gb == 1
    assert config.search_cache_days == 0.5
    monkeypatch.setenv("FLARE_MCP_MAX_JOBS", "3")
    assert load_config().max_jobs == 3


@pytest.mark.parametrize("value", ["", "   ", "\t"])
def test_empty_values_count_as_unset(monkeypatch, value):
    monkeypatch.setenv("FLARE_MCP_MAX_JOBS", value)
    assert load_config().max_jobs == 2


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("FLARE_MCP_MAX_JOBS", "two"),
        ("FLARE_MCP_MAX_JOBS", "2.5"),
        ("FLARE_MCP_MAX_JOBS", "0"),
        ("FLARE_MCP_MAX_JOBS", "1_0"),
        ("FLARE_MCP_MAX_JOBS", "+3"),
        ("FLARE_MCP_MAX_JOBS", chr(0x0663)),  # ARABIC-INDIC DIGIT THREE, which int() accepts
        ("FLARE_MCP_INLINE_WAIT_S", "-1"),
        ("FLARE_MCP_INLINE_WAIT_S", "-0.0"),
        ("FLARE_MCP_INLINE_WAIT_S", "1e1"),
        ("FLARE_MCP_INLINE_WAIT_S", "nan"),
        ("FLARE_MCP_INLINE_WAIT_S", "1_0"),
        ("FLARE_MCP_MAX_DISK_GB", "inf"),
        ("FLARE_MCP_SEARCH_CACHE_DAYS", "1000"),
        ("FLARE_MCP_HOME", "relative/path"),
        ("FLARE_MCP_HOME", "~no_such_user_flare_mcp/x"),
        ("FLARE_MCP_INJECTION_ROUNDS_DEFAULT", "101"),
        ("FLARE_MCP_QPP_SEEDS_MAX", "4"),
    ],
)
def test_bad_values_are_refused_with_the_variable_named(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ConfigError, match=name.removesuffix("_MAX")):
        load_config()


@pytest.mark.parametrize(
    ("name", "value", "says"),
    [
        ("FLARE_MCP_MAX_JOBS", "9" * 5000, "must be between"),
        ("FLARE_MCP_MAX_JOBS", "x" * 5000, "must be a whole number"),
        ("FLARE_MCP_INLINE_WAIT_S", "x" * 5000, "must be a plain decimal number"),
        ("FLARE_MCP_HOME", "y" * 5000, "must be an absolute path"),
    ],
)
def test_error_echo_is_short(monkeypatch, name, value, says):
    monkeypatch.setenv(name, value)
    with pytest.raises(ConfigError, match=says) as caught:
        load_config()
    assert len(str(caught.value)) < 150


@pytest.mark.parametrize(
    ("name", "value", "says"),
    [
        ("FLARE_MCP_MAX_JOBS", "/home/someone/x", "must be a whole number"),
        ("FLARE_MCP_INLINE_WAIT_S", "~someone/x", "must be a plain decimal number"),
        ("FLARE_MCP_HOME", "someone/x", "must be an absolute path"),
        ("FLARE_MCP_HOME", "~someone_flare_mcp_no_such_user/x", "could not be expanded"),
    ],
)
def test_a_setting_that_looks_like_a_path_is_not_echoed(monkeypatch, name, value, says):
    monkeypatch.setenv(name, value)
    with pytest.raises(ConfigError, match=says) as caught:
        load_config()
    assert "someone" not in str(caught.value)


def test_a_setting_that_is_not_a_path_is_still_shown(monkeypatch):
    monkeypatch.setenv("FLARE_MCP_MAX_JOBS", "two")
    with pytest.raises(ConfigError) as caught:
        load_config()
    assert str(caught.value) == "FLARE_MCP_MAX_JOBS must be a whole number written with the digits 0-9, got 'two'"


def test_detection_defaults_are_fresh_plain_dicts():
    assert detection_defaults(120) == {"gp_bin_factor": 10, "N1": 3, "N2": 2, "N3": 2, "max_window": None, "minsep": 3}
    assert detection_defaults(20) == {"gp_bin_factor": 10, "N1": 3, "N2": 2, "N3": 3, "max_window": 60, "minsep": 3}
    changed = detection_defaults(20)
    changed["N3"] = 2
    assert detection_defaults(20)["N3"] == 3
    assert type(detection_defaults(120)) is dict
    for bad in (60, [], {}, "20", 20.0, True):
        with pytest.raises(ValueError, match="no detection defaults"):
            detection_defaults(bad)
    # They must be usable as run parameters.
    provenance.run_id(
        mission="TESS", tic_id=1, sector=1, cadence=120, parameters=detection_defaults(120), libraries={}
    )
