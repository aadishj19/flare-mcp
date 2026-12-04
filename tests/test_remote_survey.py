"""survey_flares on real data from MAST. Run with:
uv run pytest -m remote tests/test_remote_survey.py -s

AU Mic (resolved by name) and TIC 140045538 in sector 1 at 120 s without QPP tests, through
survey.prepare and survey.run in this process without the MCP layer. That is two 2 MB downloads and
two detections. Every count and the observing days of survey.csv and survey_stars.csv are recomputed
from the detect_flares run of the same star-sector (flares.run with the parameters a direct
detect_flares call gives, which returns the stored run) and its flares.csv, with this file's own
short code. No count is frozen here: the test prints the tables, the reply and the disk used.
"""

import csv
import json
import math
import time

import pytest

from flare_mcp import server, store
from flare_mcp.tasks import flares, survey

pytestmark = pytest.mark.remote

TARGETS = ["AU Mic", "TIC 140045538"]
AU_MIC, OTHER = 441420236, 140045538
SECTOR, CADENCE = 1, 120
DAY_S = 86400.0
SHORT = 3  # a detection of this many cadences or fewer is a short one, as detect_flares warns


def _rows(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def _finite(text):
    if text == "":
        return None
    value = float(text)
    return value if math.isfinite(value) else None


def _own(home, tic, folder, parameters):
    """The numbers of one star-sector from its detect_flares run, as a direct call returns it."""
    params = flares.build_params(tic, SECTOR, CADENCE, parameters)["params"]
    detection = flares.run(params, folder)
    rows = _rows(store.run_dir(home, params["run_id"]) / flares.FILE_NAMES["flares"])
    assert detection["flares_total"] == len(rows)
    steps = detection["provenance"]["steps"]
    cadences = [step for step in steps if not step["diagnostic"]][-1]["cadences_out"]
    eds = [ed for ed in (_finite(row["ed_rec"]) for row in rows) if ed is not None]
    amplitudes = [a for a in (_finite(row["ampl_rec"]) for row in rows) if a is not None]
    days = cadences * CADENCE / DAY_S
    return {
        "run_id": params["run_id"],
        "data_checksum": detection["provenance"]["data_checksum"],
        "flares": len(rows),
        "short": sum(1 for row in rows if int(row["derived_n_cadences"]) <= SHORT),
        "days": days,
        "per_day": len(rows) / days,
        "largest_ed": max(eds) if eds else None,
        "largest_amplitude": max(amplitudes) if amplitudes else None,
    }


def test_au_mic_and_tic_140045538_sector_1_at_2_minutes(isolated_home, tmp_path, monkeypatch):
    user = tmp_path / "user"
    user.mkdir()
    monkeypatch.setenv("HOME", str(user))
    home = isolated_home

    params = survey.prepare(TARGETS, CADENCE, [SECTOR], 0)["params"]
    (tmp_path / "job").mkdir()
    started = time.perf_counter()
    result = survey.run(params, tmp_path / "job")
    took = time.perf_counter() - started
    rid = params["survey_run_id"]
    folder = store.run_dir(home, rid)
    assert survey.valid_result(result, rid)
    print(f"\nsurvey_flares {TARGETS} sector {SECTOR} at {CADENCE} s: {took:.0f} s")

    sectors = _rows(folder / survey.FILE_NAMES["sectors"])
    stars = _rows(folder / survey.FILE_NAMES["stars"])
    assert [(row["target"], int(row["tic_id"])) for row in stars] == [("AU Mic", AU_MIC), ("TIC 140045538", OTHER)]
    assert sorted(int(row["tic_id"]) for row in sectors) == [OTHER, AU_MIC]
    total = short = 0
    for row in sectors:
        tic = int(row["tic_id"])
        own = _own(home, tic, tmp_path / "job", params["parameters"])
        assert (row["sector"], row["status"]) == (str(SECTOR), "measured")
        assert (int(row["flares"]), int(row["short_detections"])) == (own["flares"], own["short"])
        assert float(row["observing_days"]) == pytest.approx(own["days"], rel=1e-12)
        assert float(row["flares_per_day"]) == pytest.approx(own["per_day"], rel=1e-12)
        assert _finite(row["largest_ed_s"]) == own["largest_ed"]
        assert _finite(row["largest_amplitude"]) == own["largest_amplitude"]
        assert (row["detection_run_id"], row["data_checksum"]) == (own["run_id"], own["data_checksum"])
        assert row["flares_sha256"] == store.sha256_file(store.run_dir(home, own["run_id"]) / "flares.csv")
        assert (row["qpp_tested"], row["qpp_candidates"]) == ("", "")
        star = next(s for s in stars if int(s["tic_id"]) == tic)
        assert (star["status"], star["sectors_measured"], int(star["flares"])) == ("measured", "1", own["flares"])
        assert float(star["observing_days"]) == pytest.approx(own["days"], rel=1e-12)
        total, short = total + own["flares"], short + own["short"]
        print(f"TIC {tic}: {own['flares']} flares ({own['short']} short) in {own['days']:.4f} d, "
              f"{own['per_day']:.4f} per day, largest ED {own['largest_ed']} s")
    counts = result["counts"]
    assert (counts["star_sectors"], counts["measured"], counts["flares"], counts["short_detections"]) == (
        2, 2, total, short)

    used = store.disk_use_bytes(home)
    downloads = sum(p.stat().st_size for p in (home / "mast").rglob("*") if p.is_file())
    print(f"disk: {used / 1e6:.1f} MB in the data folder, {downloads / 1e6:.1f} MB of it the two downloads")
    reply, text = server._survey_reply(result, None)
    print(text)
    print(f"reply: {len(text)} characters of text, {len(json.dumps(reply))} as JSON")
