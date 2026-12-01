"""test_qpp on two published QPP flares of Joshi et al. (2025). Run with: uv run pytest -m remote

The published table is local only (spikes/.data/reference/paper_qpp_detections.csv, not in the
repository); without it these tests are skipped. Both flares are ones docs/verification.md reports
as reproduced. Each test downloads one 20 s light curve (two downloads in all) and then:

(b) runs the full tool path, detect_flares then test_qpp on AltaiPony's flare at that time, and
    prints how AltaiPony's start and stop change the windows and the outcome (report only);
(a) runs the same core function the task uses (tasks.qpp.analyze) on the same file with the
    PUBLISHED start and duration, and checks that seed 1 reproduces the published period and both
    BIC differences in the published window. Seed 1 is the seed the reproduction in docs/verification.md
    used; the verdict over 5 seeds is printed.
"""

import csv
import os
import time
from pathlib import Path

import numpy as np
import pytest

from flare_mcp import qpp_procedure as procedure
from flare_mcp import store
from flare_mcp.config import load_config
from flare_mcp.detectors import afino
from flare_mcp.tasks import flares, qpp

pytestmark = pytest.mark.remote

TABLE = Path(__file__).resolve().parent.parent / "spikes" / ".data" / "reference" / "paper_qpp_detections.csv"
FLARES = [(55663720, 38), (24518895, 32)]  # TIC id and the sector holding the published flare


def _published(tic):
    if not TABLE.is_file():
        pytest.skip("the published QPP table is not on this machine")
    with open(TABLE, newline="") as handle:
        for row in csv.DictReader(handle):
            if int(row["TIC_ID"]) == tic:
                return {
                    "start": float(row["Start_Time (TBJD)"]),
                    "duration": float(row["Duration (days)"]),
                    "tau": int(row["Tau"]),
                    "period": float(row["Period (s)"]),
                    "error_p": float(row["Error_P (s)"]),
                    "dbic0": float(row["BIC_M0_M1"]),
                    "dbic2": float(row["BIC_M2_M1"]),
                }
    pytest.skip(f"TIC {tic} is not in the published table")


def _altaipony_flare(home, run_id, start, stop):
    """The row of the run's flares.csv that overlaps the published flare the most."""
    with open(store.run_dir(home, run_id) / "flares.csv", newline="") as handle:
        rows = list(csv.DictReader(handle))
    best, overlap = None, 0.0
    for number, row in enumerate(rows, start=1):
        shared = min(stop, float(row["tstop"])) - max(start, float(row["tstart"]))
        if shared > overlap:
            best, overlap = number, shared
    return best, (rows[best - 1] if best else None)


def _windows_text(result):
    return "; ".join(
        f"w{w['tau']} {w['verdict']} {w['seeds_passing']}/{w['seeds_fitted']} "
        f"P={w['period_s'] and round(w['period_s'], 2)} dBIC0={w['dbic_0_minus_1_min'] and round(w['dbic_0_minus_1_min'], 2)}"
        f"..{w['dbic_0_minus_1_max'] and round(w['dbic_0_minus_1_max'], 2)}"
        f" dBIC2={w['dbic_2_minus_1_min'] and round(w['dbic_2_minus_1_min'], 2)}"
        f"..{w['dbic_2_minus_1_max'] and round(w['dbic_2_minus_1_max'], 2)}"
        f" p1={w['probability_m1_min'] is not None and format(w['probability_m1_min'], '.2g')}"
        f"..{w['probability_m1_max'] is not None and format(w['probability_m1_max'], '.2g')} n={w['n_points']}"
        + (f" ({w['reason']})" if w["reason"] else "")
        for w in result["windows"]
    )


@pytest.mark.parametrize(("tic", "sector"), FLARES)
def test_a_published_qpp_flare(tic, sector, tmp_path):
    published = _published(tic)
    home = load_config().home
    seeds = list(range(1, load_config().qpp_seeds_default + 1))

    # (b) the full tool path
    prepared = flares.prepare(f"TIC {tic}", sector, 20, "altaipony", None, None, None)
    (tmp_path / "job").mkdir()
    flares.run(prepared["params"], tmp_path / "job")
    rid = prepared["params"]["run_id"]
    end = published["start"] + published["duration"]
    number, row = _altaipony_flare(home, rid, published["start"], end)
    print(f"\nTIC {tic} sector {sector}: published start {published['start']}, duration "
          f"{published['duration'] * 1440:.2f} min, window {published['tau']}, period {published['period']:.2f} s "
          f"(peak width {published['error_p']:.2f} s), BIC0-BIC1 {published['dbic0']:.2f}, BIC2-BIC1 {published['dbic2']:.2f}")
    if number is None:
        print("(b) AltaiPony found no flare at the published time")
    else:
        print(f"(b) AltaiPony flare {number}: start {float(row['tstart']):.6f} ({(float(row['tstart']) - published['start']) * 86400:+.0f} s), "
              f"duration {(float(row['tstop']) - float(row['tstart'])) * 1440:.2f} min")
        qprepared = qpp.prepare(rid, number, None)
        (tmp_path / "qpp").mkdir()
        started = time.perf_counter()
        tool = qpp.run(qprepared["params"], tmp_path / "qpp")
        print(f"(b) test_qpp with {len(seeds)} seeds took {time.perf_counter() - started:.0f} s on "
              f"{load_config().worker_processes} worker processes")
        print(f"(b) test_qpp: {tool['verdict']}, window {tool['reported_window']}, period {tool['period_s']}, "
              f"width {tool['period_width_s']}")
        print(f"(b) windows: {_windows_text(tool)}")
        print(f"(b) warnings: {tool['warnings'][1:]}")

    # (a) the same core function on the same file, with the published start and duration
    data_file = flares.find_run(home, rid)["provenance"]["data_file"]
    lc, _ = afino.read(store.data_file(home, data_file.removeprefix("mast/tess/")))
    t = np.asarray(lc.time.value, dtype=float)
    f = np.ma.filled(np.ma.asarray(lc.flux.value), np.nan)  # in the dtype read, as the task passes it
    print(f"(a) flux dtype as read: {f.dtype}")
    core = qpp.analyze(t, f, published["start"], end, seeds, load_config().worker_processes)
    print(f"(a) published times, {len(seeds)} seeds: {core['verdict']}, window {core['reported_window']}, "
          f"period {core['period_s']}, width {core['period_width_s']}")
    print(f"(a) windows: {_windows_text(core)}")
    seed1 = next(fit for fit in core["fits"] if fit["tau"] == published["tau"] and fit["seed"] == 1)
    window = next(w for w in core["windows"] if w["tau"] == published["tau"])
    df = 1.0 / (window["n_points"] * procedure.CADENCE_S)
    tolerance = max(published["error_p"], published["period"] ** 2 * df)
    print(f"(a) seed 1 in window {published['tau']}: passes {seed1['passes']}, period {seed1['period_s']:.3f} s "
          f"(published {published['period']:.3f}, tolerance {tolerance:.2f}), BIC0-BIC1 {seed1['dbic_0_minus_1']:.3f} "
          f"(published {published['dbic0']:.3f}), BIC2-BIC1 {seed1['dbic_2_minus_1']:.3f} (published {published['dbic2']:.3f})")
    assert seed1["passes"]
    assert abs(seed1["period_s"] - published["period"]) <= tolerance
    assert seed1["dbic_0_minus_1"] == pytest.approx(published["dbic0"], abs=0.01)
    assert seed1["dbic_2_minus_1"] == pytest.approx(published["dbic2"], abs=0.01)
    print(f"(a) seed 1 fit probabilities (AFINO): model 0 {seed1['probability_m0']:.3g}, model 1 "
          f"{seed1['probability_m1']:.3g}, model 2 {seed1['probability_m2']:.3g}")
    warning = procedure.fit_probability_warning(core["windows"], core["reported_window"])
    print(f"(a) fit probability warning: {warning}")
    # Report only: the same fit with the linear-algebra library allowed every core, as before the
    # one-thread limit.
    check = procedure.cut(t, f, procedure.windows(published["start"], end)[published["tau"]])
    many = os.cpu_count() or 1
    old = procedure.evaluate(afino.fit(check["times_s"], check["flux"], 1, threads=many), afino.LIMITS,
                             afino.PARAM_NAMES)
    print(f"(a) seed 1, {procedure.FIT_THREADS} thread: BIC {seed1['bic_m0']!r} {seed1['bic_m1']!r} "
          f"{seed1['bic_m2']!r}, period {seed1['period_s']!r}, BIC0-BIC1 {seed1['dbic_0_minus_1']:.6f}, "
          f"BIC2-BIC1 {seed1['dbic_2_minus_1']:.6f}")
    print(f"(a) seed 1, {many} threads: BIC {old['bic_m0']!r} {old['bic_m1']!r} {old['bic_m2']!r}, "
          f"period {old['period_s']!r}, BIC0-BIC1 {old['dbic_0_minus_1']:.6f}, BIC2-BIC1 {old['dbic_2_minus_1']:.6f}")
