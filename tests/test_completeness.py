"""estimate_completeness on a synthetic 14-day 120 s light curve through the real lightkurve, the
real AltaiPony and the real pool. Only the archive search and the download of the detection run
are faked.

The light curve has a break of 144 cadences, a hole of 22 cadences inside a continuous period and
an isolated stretch of 8 cadences (too short to be a period), all made with a quality bit in the
mask, and three real flares. Its detection run (with a non-default N2) and a 2-round result are
computed once per module in a template data folder, which tests get a copy of."""

import copy
import csv
import functools
import json
import os
import shutil
import time

import numpy as np
import pytest
from astropy.table import Table

import synthetic
from flare_mcp import completeness_procedure as procedure
from flare_mcp import executor, store
from flare_mcp.detectors import altaipony
from flare_mcp.executor import TaskError
from flare_mcp.tasks import completeness, flares
from flare_mcp.validation import InvalidInput

TIC, SECTOR, CADENCE, DAYS = 5, 11, 120, 14.0
FLARES = ((1502.0, 40.0), (1506.5, 30.0), (1511.5, 50.0))
N2 = 1  # not the default (2 at 120 s), so the passes can be seen to use the run's own settings
ROUNDS = 2
IMPULSIVE_OUTLIER = 512  # a quality bit in bitmask 17087
# Indexes into the file: a break of 144 cadences, a hole of 22 inside the second period, and a
# stretch of 8 cadences between two gaps of 70, which find_flares drops (fewer than 10 cadences).
# The NaN flux in the break makes lightkurve read the flux as a masked column, as in a SPOC file.
BREAK, HOLE, ISOLATED = range(3000, 3144), range(5000, 5022), range(7070, 7078)
GAPS = (range(7000, 7070), range(7078, 7148))
NAN_AT = 3010
# The continuous periods find_flares uses on the cleaned light curve, (lo, hi) with hi exclusive,
# and the cleaned index of the last cadence before the hole.
PERIODS = [(0, 3000), (3000, 6834), (6842, 9774)]
BEFORE_HOLE = 3000 + (HOLE.start - BREAK.stop) - 1
DAY = 86400.0


def _quality():
    return {i: IMPULSIVE_OUTLIER for part in (BREAK, HOLE, *GAPS) for i in part}


def _archive(mp):
    def search(tic_id, sector):
        name = synthetic.product_name(TIC, sector, CADENCE)
        return Table(rows=[{"author": "SPOC", "exptime": float(CADENCE), "sequence_number": sector,
                            "target_name": str(tic_id), "productFilename": name}])

    def download(rows, folder):
        name = str(rows[0]["productFilename"])
        return synthetic.write_spoc_file(folder / name, tic=TIC, sector=int(rows[0]["sequence_number"]),
                                         cadence=CADENCE, days=DAYS, flares=FLARES, quality=_quality(),
                                         spikes={NAN_AT: np.nan})

    mp.setattr(flares, "_search", search)
    mp.setattr(flares, "_download", download)


def _estimate(run_id, tmp, rounds=ROUNDS):
    prepared = completeness.prepare(run_id, rounds)
    folder = tmp / "job"
    folder.mkdir(exist_ok=True)
    return prepared, completeness.run(prepared["params"], folder)


@pytest.fixture(scope="module")
def templates(tmp_path_factory):
    """A data folder holding the detection run and its 2-round completeness result."""
    home = tmp_path_factory.mktemp("completeness") / "flare-mcp-home"
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("FLARE_MCP_HOME", str(home))
        mp.setenv("FLARE_MCP_WORKER_PROCESSES", "1")
        mp.setattr(flares, "MAX_CLOSEUPS", 0)
        _archive(mp)
        detection = flares.prepare(f"TIC {TIC}", SECTOR, CADENCE, "altaipony", None, N2, None)
        folder = home.parent / "detect"
        folder.mkdir()
        flares.run(detection["params"], folder)
        rid = detection["params"]["run_id"]
        prepared, result = _estimate(rid, home.parent)
    return {"home": home, "run_id": rid, "prepared": prepared, "result": result}


@pytest.fixture(scope="module")
def light_curve(templates):
    """The run's light curve as altaipony.prepare gives it, and what the run without injections
    found on a copy of it."""
    params = templates["prepared"]["params"]
    flc, _ = altaipony.prepare(templates["home"] / params["data_file"], params["parameters"])
    baseline, _ = altaipony.search(copy.deepcopy(flc), params["parameters"])
    return {
        "flc": flc,
        "time": np.asarray(flc.time.value, dtype=float),
        "periods": [(int(lo), int(hi)) for lo, hi in baseline.cont_windows],
        "detections": [(r["tstart"], r["tstop"]) for r in altaipony.flare_table(baseline)[1]],
        "parameters": params["parameters"],
        "level": templates["result"]["flux_level"],
        "scatter": templates["result"]["scatter"],
    }


@pytest.fixture(autouse=True)
def serial(monkeypatch):
    # Patches do not reach pool processes, so every test runs the rounds in this process; only the
    # worker-count test sets 2.
    monkeypatch.setenv("FLARE_MCP_WORKER_PROCESSES", "1")


def copy_of(templates, home):
    shutil.copytree(templates["home"], home)
    return templates


def _result_dir(home, templates):
    return store.run_dir(home, templates["prepared"]["params"]["completeness_run_id"])


def _read_rows(path):
    with open(path, newline="") as handle:
        reader = csv.reader(handle)
        return next(reader), list(reader)


def _thread_counts():
    from threadpoolctl import threadpool_info

    return [(pool["internal_api"], pool["num_threads"]) for pool in threadpool_info()]


def _spy_passes(monkeypatch):
    """The passes as _build receives them, from this process or the pool processes."""
    seen = []
    real = completeness._run_passes

    def spy(*args, **kwargs):
        passes = real(*args, **kwargs)
        seen.append(passes)
        return passes

    monkeypatch.setattr(completeness, "_run_passes", spy)
    return seen


def _failing_detrend(monkeypatch, at_call, error):
    """FlareLightCurve.detrend that raises ``error`` on call ``at_call`` (0 is the run without
    injections, 1 and 2 the passes of rounds 0 and 1, in this process; -1 never). Returns the list
    that counts the calls made in this process."""
    from altaipony.flarelc import FlareLightCurve

    real, calls = FlareLightCurve.detrend, []

    @functools.wraps(real)
    def detrend(self, *args, **kwargs):
        calls.append(1)
        if len(calls) - 1 == at_call:
            raise error("/home/someone/private")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(FlareLightCurve, "detrend", detrend)
    return calls


# ---- the light curve and the library calls ----


def test_the_fixture_has_the_periods_hole_and_detections_it_is_built_for(light_curve, templates):
    t = light_curve["time"]
    assert light_curve["periods"] == PERIODS
    assert len(t) == PERIODS[-1][1]  # the isolated stretch is in the light curve but in no period
    assert round((t[BEFORE_HOLE + 1] - t[BEFORE_HOLE]) * DAY / CADENCE) == len(HOLE) + 1
    assert type(light_curve["flc"].flux).__name__ == "MaskedQuantity" and light_curve["flc"].flux.dtype.str == ">f4"
    assert len(light_curve["detections"]) == len(FLARES)
    assert templates["result"]["provenance"]["parameters"]["detection"]["find_flares"]["N2"] == N2


def _flares_at(t, indexes, ampl, fwhm_d):
    return [{"slot": k, "peak_time": float(t[i]), "fwhm_d": fwhm_d, "ampl": ampl} for k, i in enumerate(indexes)]


def test_the_injected_flux_is_the_float64_sum_in_the_dtype_read_and_reaches_detrending(
    light_curve, tmp_path, monkeypatch
):
    from altaipony import detrending
    from altaipony.fakeflares import flare_model

    # The run's light curve (a masked flux column) and one whose flux column is a plain Quantity.
    plain_path = synthetic.write_spoc_file(tmp_path / synthetic.product_name(TIC, SECTOR, CADENCE), tic=TIC,
                                           sector=SECTOR, cadence=CADENCE, days=2.0)
    plain, _ = altaipony.prepare(plain_path, light_curve["parameters"])
    assert type(plain.flux).__name__ == "Quantity"
    for flc in (light_curve["flc"], plain):
        t = np.asarray(flc.time.value, dtype=float)
        before = (flc.flux.dtype.str, np.array(getattr(flc.flux, "unmasked", flc.flux).value).tobytes(),
                  np.array(flc.flux_err.value).tobytes(), type(flc.flux), flc.flux.unit)
        level = altaipony.flux_level(flc)
        placed = _flares_at(t, (200, 230), 0.02, 10 / 1440)
        injected, made = altaipony.inject(flc, placed, level, [(0, len(t))])
        shapes = [flare_model("mendoza2022", t, f["peak_time"], f["fwhm_d"], f["ampl"]) for f in placed]
        raw = np.asarray(getattr(flc.flux, "unmasked", flc.flux).value, dtype=float)
        expected = (raw + (shapes[0] + shapes[1]) * level).astype(">f4")
        got = getattr(injected.flux, "unmasked", injected.flux).value
        assert got.dtype.str == ">f4" and type(injected.flux) is type(flc.flux) and injected.flux.unit == flc.flux.unit
        for i in (199, 200, 201, 215, 230, 260):  # named cadences: before, at and after the peaks
            assert got[i].tobytes() == expected[i].tobytes(), i
        assert got.tobytes() == expected.tobytes() and got[200] > raw[200] + 10
        assert np.array(injected.flux_err.value).tobytes() == before[2]  # flux_err unchanged
        after = (flc.flux.dtype.str, np.array(getattr(flc.flux, "unmasked", flc.flux).value).tobytes(),
                 np.array(flc.flux_err.value).tobytes(), type(flc.flux), flc.flux.unit)
        assert after == before  # the light curve given is untouched
        assert [m["max_sampled"] for m in made] == [float(shape.max()) for shape in shapes]
        if flc is plain:
            continue
        # What FlareLightCurve.detrend hands to custom_detrending is exactly that flux.
        seen = []
        real = detrending.custom_detrending

        @functools.wraps(real)
        def spy(lc, **kwargs):
            seen.append(np.array(getattr(lc.flux, "unmasked", lc.flux).value))
            return real(lc, **kwargs)

        monkeypatch.setattr(detrending, "custom_detrending", spy)
        altaipony.search(injected, light_curve["parameters"])
        assert len(seen) == 1 and seen[0].dtype.str == ">f4" and seen[0].tobytes() == expected.tobytes()


def _left_sum(t, template):
    # AltaiPony's sum, written out: each value times the time to the next stamp, in seconds, with
    # the days turned into seconds in the same order of operations, so the sums agree exactly.
    return float(np.sum(np.diff(np.asarray(t) * 60.0 * 60.0 * 24.0) * np.asarray(template)[:-1]))


def test_ed_inj_is_summed_over_the_period_that_holds_the_peak(light_curve):
    from altaipony.fakeflares import flare_model

    flc, t, periods = light_curve["flc"], light_curve["time"], light_curve["periods"]
    beside_hole = {"slot": 0, "peak_time": float(t[BEFORE_HOLE]), "fwhm_d": 10 / 1440, "ampl": 0.01}
    at_boundary = {"slot": 1, "peak_time": float(t[PERIODS[0][1] - 1]), "fwhm_d": 30 / 1440, "ampl": 0.01}
    _, made = altaipony.inject(flc, [beside_hole, at_boundary], 1000.0, periods)
    for flare, values, (lo, hi) in zip((beside_hole, at_boundary), made, (PERIODS[1], PERIODS[0])):
        template = flare_model("mendoza2022", t, flare["peak_time"], flare["fwhm_d"], flare["ampl"])
        assert values["ed_inj_s"] == _left_sum(t[lo:hi], template[lo:hi])
        assert values["max_sampled"] == float(template.max())
    # Beside the hole, the sum spans the 22 missing cadences: inflated well above the same flare on
    # an uninterrupted grid (the caveat says so).
    regular = t[BEFORE_HOLE] + (np.arange(-200, 200) * CADENCE / DAY)
    unbroken = _left_sum(regular, flare_model("mendoza2022", regular, beside_hole["peak_time"], 10 / 1440, 0.01))
    assert made[0]["ed_inj_s"] > 2 * unbroken
    # At the end of a period, summing over the whole grid would add the break and the next period.
    whole = flare_model("mendoza2022", t, at_boundary["peak_time"], 30 / 1440, 0.01)
    assert abs(_left_sum(t, whole) - made[1]["ed_inj_s"]) > 0.1 * made[1]["ed_inj_s"]


def _loaded(light_curve):
    return {"flc": light_curve["flc"], "parameters": light_curve["parameters"], "level": light_curve["level"],
            "periods": light_curve["periods"], "cadence": CADENCE}


def test_zero_amplitude_flares_away_from_every_detection_are_not_recovered(light_curve, monkeypatch):
    t = light_curve["time"]
    indexes = (500, 4000, 8500)
    assert all(not (a <= t[i] <= b) for i in indexes for a, b in light_curve["detections"])
    monkeypatch.setattr(completeness, "_LOADED", _loaded(light_curve))
    out = completeness._pass((0, _flares_at(t, indexes, 0.0, 10 / 1440)))
    assert out["error"] is None and [r["slot"] for r in out["rows"]] == [0, 1, 2]
    assert all(r["recovered"] is False and r["det_tstart"] is None for r in out["rows"])
    assert all(r["ed_inj_s"] == 0.0 and r["max_sampled"] == 0.0 for r in out["rows"])
    assert out["thread_pools"] and all(pool["num_threads"] == 1 for pool in out["thread_pools"])
    assert set(out["calls"]) == {altaipony.FLARE_MODEL, altaipony.TEMPLATE_ED, altaipony.THREAD_LIMIT,
                                 altaipony.MATCH_FLARES}


def test_a_raise_outside_the_search_is_recorded_as_the_injection_rounds_stage(light_curve, monkeypatch):
    monkeypatch.setattr(completeness, "_LOADED", _loaded(light_curve))
    placed = _flares_at(light_curve["time"], (500,), 0.01, 10 / 1440)

    def broken(*args, **kwargs):
        raise ValueError("/home/someone/private")

    monkeypatch.setattr(altaipony, "inject", broken)
    out = completeness._pass((3, placed))
    assert out["error"] == {"stage": "injection rounds", "class": "ValueError"} and out["rows"] == []
    assert "someone" not in json.dumps(out)

    def out_of_memory(*args, **kwargs):
        raise MemoryError

    monkeypatch.setattr(altaipony, "inject", out_of_memory)
    with pytest.raises(MemoryError):
        completeness._pass((3, placed))


def test_stricter_thresholds_recover_fewer_of_the_same_injected_flares(light_curve):
    t, flc = light_curve["time"], light_curve["flc"]
    # Twelve peaks on time stamps, four per period, far from the real flares, the hole and each other.
    indexes = [lo + int(f * (hi - lo)) for lo, hi in PERIODS for f in (0.15, 0.3, 0.65, 0.85)]
    assert all(min(abs(t[i] - a), abs(t[i] - b)) > 0.3 for i in indexes for a, b in light_curve["detections"])
    assert all(abs(t[i] - t[BEFORE_HOLE]) > 0.3 for i in indexes) and min(np.diff(t[indexes])) > 0.5
    placed = [{"slot": k, "peak_time": float(t[i]), "fwhm_d": 2 * CADENCE / DAY,
               "ampl": (5.0 if k % 2 else 8.0) * light_curve["scatter"]} for k, i in enumerate(indexes)]
    injected, _ = altaipony.inject(flc, placed, light_curve["level"], light_curve["periods"])
    run = light_curve["parameters"]
    stricter = copy.deepcopy(run)
    stricter["find_flares"].update(N1=4, N3=4)
    recovered = []
    for parameters in (run, stricter):
        found, _ = altaipony.search(copy.deepcopy(injected), parameters)  # each on its own copy
        recovered.append(sum(m["recovered"] for m in altaipony.match([f["peak_time"] for f in placed], found)))
    assert recovered[0] >= 1 and recovered[1] < recovered[0]


# ---- the task ----


def test_the_result_folder_and_its_counts(templates):
    from matplotlib.image import imread

    result, params = templates["result"], templates["prepared"]["params"]
    crid = params["completeness_run_id"]
    folder = _result_dir(templates["home"], templates)
    names = sorted(f.removeprefix(f"runs/{crid}/") for f in result["files"])
    assert names == sorted(p.name for p in folder.iterdir())
    assert names == sorted(["injections.csv", "recovery.csv", "recovery.pdf", "recovery.png",
                            "recovery_preview.png", "provenance.json", "result.json"])
    assert max(imread(folder / "recovery_preview.png").shape[:2]) <= 1000
    assert completeness.valid_result(result, crid) and set(result) == completeness.RESULT_KEYS
    counts = result["counts"]
    assert counts["requested"] == 10 * ROUNDS == counts["placed"] + counts["unplaced"]
    assert counts["failed_rounds"] == 0 and counts["scored"] == counts["placed"] > 0
    assert 0 <= counts["recovered"] <= counts["scored"]
    assert result["declaration"] == procedure.declaration(CADENCE) and result["caveat"] == procedure.CAVEAT
    assert result["warnings"][0] == completeness.NEIGHBOR_WARNING
    assert any("fewer than 10 scored injections" in w for w in result["warnings"])
    assert 0 < result["excluded_cadence_share"] < 0.2 and result["scatter"] > 0 and result["flux_level"] > 900

    header, rows = _read_rows(folder / "injections.csv")
    assert tuple(header) == completeness.INJECTION_COLUMNS and len(rows) == 10 * ROUNDS
    col = {name: i for i, name in enumerate(header)}
    assert [(int(r[col["round"]]), int(r[col["slot"]])) for r in rows] == [(r, s) for r in range(ROUNDS)
                                                                           for s in range(10)]
    assert {r[col["seed"]] for r in rows} == {str(procedure.BASE_SEED + r) for r in range(ROUNDS)}
    for row in rows:
        assert row[col["placed"]] in ("True", "False") and row[col["scored"]] == row[col["placed"]]
        if row[col["scored"]] == "True":
            assert row[col["recovered"]] in ("True", "False") and row[col["error"]] == ""
            assert float(row[col["max_sampled"]]) > 0 and float(row[col["ed_inj_s"]]) > 0
            if row[col["recovered"]] == "True":
                assert row[col["detection_starts_after_peak"]] == "False"
                start, peak, stop = (float(row[col[c]]) for c in ("det_tstart", "peak_time_btjd", "det_tstop"))
                assert start <= peak <= stop
            else:
                assert row[col["detection_starts_after_peak"]] in ("True", "False") and row[col["det_tstart"]] == ""
        else:
            assert all(row[col[c]] == "" for c in ("peak_time_btjd", "recovered", "detection_starts_after_peak"))
    assert sum(r[col["recovered"]] == "True" for r in rows) == counts["recovered"]

    header, cells = _read_rows(folder / "recovery.csv")
    assert tuple(header) == procedure.CELL_KEYS and len(cells) == 3 * 4  # 3 FWHM bins and 4 amplitude bins at 120 s
    assert [float(c[0]) for c in cells] == [cell["fwhm_lo_min"] for cell in result["table"]]
    assert sum(cell["injected"] for cell in result["table"]) == counts["scored"]

    stored = json.loads((folder / "provenance.json").read_text())
    assert stored == result["provenance"]
    assert {"run_id", "detection_run_id", "rounds", "data_file", "data_checksum", "steps", "pass_thread_pools",
            "failed_rounds", "flux_level", "declaration"} <= set(stored)
    assert stored["rounds"] == ROUNDS and stored["failed_rounds"] == {"count": 0, "listed": []}
    assert stored["flux_level"] == {"value": result["flux_level"], "unit": "electron / s"}
    assert [s["call"] for s in stored["steps"]] == [
        "lightkurve.read", "LightCurve.remove_nans", "LightCurve.remove_nans", "altaipony.lcio.to_flare_lightcurve",
        "FlareLightCurve.detrend", "FlareLightCurve.find_flares", altaipony.THREAD_LIMIT, altaipony.CLIPPED_STATS,
        altaipony.FLARE_MODEL, altaipony.TEMPLATE_ED, altaipony.MATCH_FLARES,
    ]
    assert all(pool["num_threads"] == 1 for pool in stored["pass_thread_pools"]) and stored["pass_thread_pools"]
    assert "/" not in json.dumps(stored["pass_thread_pools"])
    assert not any(isinstance(v, list) and len(v) > 12 for v in result.values())  # per-flare rows only in the CSV


def test_every_pass_gets_the_runs_settings_and_one_thread(templates, isolated_home, tmp_path, monkeypatch):
    from altaipony import detrending
    from altaipony.flarelc import FlareLightCurve

    copy_of(templates, isolated_home)
    shutil.rmtree(_result_dir(isolated_home, templates))
    calls = {"detrend": [], "find_flares": []}

    def spy(name, real):
        # functools.wraps keeps the real signature, which search() reads for the defaults it records.
        @functools.wraps(real)
        def wrapper(*args, **kwargs):
            calls[name].append(kwargs)
            return real(*args, **kwargs)

        return wrapper

    monkeypatch.setattr(detrending, "custom_detrending", spy("detrend", detrending.custom_detrending))
    monkeypatch.setattr(FlareLightCurve, "find_flares", spy("find_flares", FlareLightCurve.find_flares))
    seen = _spy_passes(monkeypatch)
    _, result = _estimate(templates["run_id"], tmp_path)
    find = {"N1": 3, "N2": N2, "N3": 2, "max_window": None, "minsep": 3}
    assert len(seen) == 1 and len(seen[0]) == ROUNDS  # every round had a placed flare: one pass each
    assert calls["detrend"] == [{"gp_bin_factor": 10}] * (1 + ROUNDS)  # the baseline, then each round
    assert calls["find_flares"] == [find] * (1 + ROUNDS)
    for out in seen[0]:  # serial passes, each with its own record of the pools inside the limit
        assert out["thread_pools"] and all(pool["num_threads"] == 1 for pool in out["thread_pools"])
    assert result == templates["result"]


def test_two_workers_give_the_same_injections_as_one(templates, isolated_home, tmp_path, monkeypatch):
    from threadpoolctl import threadpool_limits

    copy_of(templates, isolated_home)
    shutil.rmtree(_result_dir(isolated_home, templates))
    monkeypatch.setenv("FLARE_MCP_WORKER_PROCESSES", "2")
    seen = _spy_passes(monkeypatch)
    here = _failing_detrend(monkeypatch, -1, ValueError)  # counts the detrend calls made in this process
    # The setting is made here, not taken from the machine: the pools get 2 threads, so a 1-thread
    # limit left behind by a pass would show.
    with threadpool_limits(limits=2):
        before = _thread_counts()
        assert before and all(count == 2 for _, count in before)
        _, result = _estimate(templates["run_id"], tmp_path)
        assert _thread_counts() == before
    assert len(here) == 1  # only the run without injections: both rounds ran in the pool processes
    one = (_result_dir(templates["home"], templates) / "injections.csv").read_bytes()
    assert (_result_dir(isolated_home, templates) / "injections.csv").read_bytes() == one
    assert result == templates["result"]
    for out in seen[0]:  # pool passes, recorded in their own processes
        assert out["thread_pools"] and all(pool["num_threads"] == 1 for pool in out["thread_pools"])
    assert all(pool["num_threads"] == 1 for pool in result["provenance"]["pass_thread_pools"])
    assert list((tmp_path / "job").iterdir()) == []  # the snapshot is gone once the pool is done


def test_a_changed_flare_table_stops_the_job_with_baseline_differs(templates, isolated_home, tmp_path, capsys):
    copy_of(templates, isolated_home)
    table = store.run_dir(isolated_home, templates["run_id"]) / "flares.csv"
    header, rows = _read_rows(table)
    rows[0][header.index("tstart")] = repr(float(rows[0][header.index("tstart")]) + 1e-6)
    with open(table, "w", newline="") as handle:
        csv.writer(handle).writerows([header, *rows])
    with pytest.raises(TaskError) as caught:
        _estimate(templates["run_id"], tmp_path, rounds=1)  # a new id: computed afresh
    assert (caught.value.code, caught.value.stage) == ("baseline_differs", "read run")
    log = capsys.readouterr().out
    assert "found 3 flares and flares.csv" in log and "holds 3" in log and "row 1" in log


def test_the_baseline_check_compares_every_row_exactly(isolated_home, capsys):
    rid = "0123456789abcdef"
    folder = store.run_dir(isolated_home, rid)
    folder.mkdir(parents=True)
    path = folder / "flares.csv"
    path.write_text("istart,tstart,tstop\n")
    completeness._check_baseline(isolated_home, rid, [])  # two empty tables agree
    path.write_text("istart,tstart,tstop\n4,1500.25,1500.5\n9,1501.0,1501.125\n")
    completeness._check_baseline(isolated_home, rid, [(1500.25, 1500.5), (1501.0, 1501.125)])
    for found, says in (([(1500.25, 1500.5)], "found 1 flares and flares.csv of detect_flares run "
                                              f"{rid} holds 2. First row that differs: row 2"),
                        ([(1500.25, 1500.5), (1501.0, 1501.25)], "row 2"),
                        ([], "row 1")):
        with pytest.raises(TaskError) as caught:
            completeness._check_baseline(isolated_home, rid, found)
        assert caught.value.code == "baseline_differs" and says in capsys.readouterr().out
    path.write_bytes(b"\xff\xfe not a table")
    with pytest.raises(TaskError) as caught:
        completeness._check_baseline(isolated_home, rid, [])
    assert caught.value.code == "baseline_differs" and "cannot be read" in capsys.readouterr().out


@pytest.mark.parametrize("broken", ["scatter", "flux_level"])
def test_no_usable_scatter_or_flux_level_stops_the_job(templates, isolated_home, tmp_path, monkeypatch, broken):
    copy_of(templates, isolated_home)
    if broken == "scatter":
        monkeypatch.setattr(procedure, "scatter", lambda flux: 0.0)
    else:
        monkeypatch.setattr(altaipony, "flux_level", lambda flc: float("nan"))
    with pytest.raises(TaskError) as caught:
        _estimate(templates["run_id"], tmp_path, rounds=1)
    assert caught.value.code == "no_scatter"
    assert "cannot be scaled" in executor.describe(caught.value.record(), None, "0" * 16)


def test_a_failing_round_is_recorded_and_the_job_finishes(templates, isolated_home, tmp_path, monkeypatch):
    copy_of(templates, isolated_home)
    shutil.rmtree(_result_dir(isolated_home, templates))
    _failing_detrend(monkeypatch, 2, ValueError)  # the pass of round 1
    prepared, result = _estimate(templates["run_id"], tmp_path)
    crid = prepared["params"]["completeness_run_id"]
    header, rows = _read_rows(_result_dir(isolated_home, templates) / "injections.csv")
    col = {name: i for i, name in enumerate(header)}
    _, good_rows = _read_rows(_result_dir(templates["home"], templates) / "injections.csv")
    placed = [sum(r[col["placed"]] == "True" for r in rows if r[col["round"]] == str(k)) for k in range(ROUNDS)]
    counts = result["counts"]
    assert counts["failed_rounds"] == 1 and counts["placed"] == templates["result"]["counts"]["placed"]
    assert counts["scored"] == placed[0] == counts["placed"] - placed[1]
    assert sum(cell["injected"] for cell in result["table"]) == counts["scored"]
    for row, good in zip(rows, good_rows):
        if row[col["round"]] == "0":
            assert row == good  # the round that ran is scored as before
        elif row[col["placed"]] == "True":
            assert row[col["scored"]] == "False" and row[col["error"]] == "FlareLightCurve.detrend:ValueError"
            assert row[col["recovered"]] == "" and row[col["detection_starts_after_peak"]] == ""
            assert row[col["max_sampled"]] != ""  # the flares were added before the search failed
    assert result["provenance"]["failed_rounds"] == {
        "count": 1,
        "listed": [{"round": 1, "seed": procedure.BASE_SEED + 1, "stage": "FlareLightCurve.detrend",
                    "class": "ValueError"}],
    }
    assert any("1 round failed (FlareLightCurve.detrend: ValueError)" in w for w in result["warnings"])
    assert "someone" not in json.dumps(result)
    # A finished result like any other: reused, not computed again.
    assert completeness.find_run(isolated_home, crid) == result


@pytest.mark.parametrize("error", [PermissionError, MemoryError])
def test_a_machine_or_data_folder_error_in_a_round_fails_the_job(
    templates, isolated_home, tmp_path, monkeypatch, error
):
    copy_of(templates, isolated_home)
    shutil.rmtree(_result_dir(isolated_home, templates))
    _failing_detrend(monkeypatch, 1, error)  # the pass of round 0; search wraps it in a TaskError
    with pytest.raises(TaskError) as caught:
        _estimate(templates["run_id"], tmp_path)
    assert caught.value.record() == {"code": "library_failed", "stage": "FlareLightCurve.detrend",
                                     "class": error.__name__}
    assert completeness.find_run(isolated_home, templates["prepared"]["params"]["completeness_run_id"]) is None
    assert list((tmp_path / "job").iterdir()) == []


def test_a_repeated_request_reuses_the_result(templates, isolated_home, tmp_path, monkeypatch):
    copy_of(templates, isolated_home)
    again = completeness.prepare(templates["run_id"], ROUNDS)
    assert again == templates["prepared"]
    monkeypatch.setattr(altaipony, "search", lambda *a: pytest.fail("a stored result must not be computed again"))
    assert completeness.find_run(isolated_home, again["params"]["completeness_run_id"]) == templates["result"]
    assert _estimate(templates["run_id"], tmp_path)[1] == templates["result"]


def test_a_broken_result_is_computed_again_with_the_same_numbers(templates, isolated_home, tmp_path):
    copy_of(templates, isolated_home)
    folder = _result_dir(isolated_home, templates)
    crid = templates["prepared"]["params"]["completeness_run_id"]
    (folder / "result.json").write_text(json.dumps({**templates["result"], "summary": 5}))
    assert completeness.find_run(isolated_home, crid) is None
    _, result = _estimate(templates["run_id"], tmp_path)
    assert result == templates["result"]
    for name in ("injections.csv", "recovery.csv"):
        assert (folder / name).read_bytes() == (_result_dir(templates["home"], templates) / name).read_bytes()


def test_a_detection_run_that_is_gone_or_changed_says_to_run_detect_flares_again(templates, isolated_home, tmp_path):
    copy_of(templates, isolated_home)
    params = templates["prepared"]["params"]
    data = isolated_home / params["data_file"]
    data.write_bytes(data.read_bytes() + b"re-released")
    assert completeness.find_run(isolated_home, params["completeness_run_id"]) is None
    with pytest.raises(completeness.DataChanged, match="Call detect_flares again, then estimate_completeness"):
        completeness.prepare(templates["run_id"], ROUNDS)
    with pytest.raises(TaskError) as caught:
        completeness.run(params, tmp_path)
    assert caught.value.code == "data_changed"
    shutil.rmtree(store.run_dir(isolated_home, templates["run_id"]))
    with pytest.raises(completeness.RunGone, match="Call detect_flares again, then estimate_completeness"):
        completeness.prepare(templates["run_id"], ROUNDS)
    with pytest.raises(TaskError) as caught:
        completeness.run(params, tmp_path)
    assert caught.value.code == "run_gone"


def test_requests_are_checked_and_a_lower_maximum_keeps_stored_jobs_readable(templates, isolated_home, monkeypatch):
    copy_of(templates, isolated_home)
    rid, params = templates["run_id"], templates["prepared"]["params"]
    for bad in (0, 101, True, 1.0, "1", -3):
        with pytest.raises(InvalidInput, match="rounds"):
            completeness.prepare(rid, bad)
    with pytest.raises(InvalidInput, match="run_id"):
        completeness.prepare("../etc", 1)
    default = completeness.prepare(rid, None)["params"]
    assert default["rounds"] == 48 and default["completeness_run_id"] != params["completeness_run_id"]
    assert default["parameters"] == params["parameters"] and default["procedure"] == procedure.procedure(CADENCE)
    monkeypatch.setenv("FLARE_MCP_INJECTION_ROUNDS_DEFAULT", "1")
    monkeypatch.setenv("FLARE_MCP_INJECTION_ROUNDS_MAX", "1")
    with pytest.raises(InvalidInput, match="rounds must be between 1 and 1"):
        completeness.prepare(rid, ROUNDS)
    assert completeness.checked_params(params, isolated_home) == params
    with pytest.raises(TaskError):  # the hard range of the setting still holds
        completeness.checked_params({**params, "rounds": 10001}, isolated_home)


def test_params_other_than_prepare_builds_never_reach_a_library(templates, isolated_home, tmp_path, monkeypatch):
    copy_of(templates, isolated_home)
    params = templates["prepared"]["params"]
    monkeypatch.setattr(altaipony, "prepare", lambda *a: pytest.fail("no library call"))
    other = copy.deepcopy(params)
    other["parameters"]["find_flares"]["N1"] = 4
    for change in ({"rounds": 2.0}, {"rounds": True}, {"rounds": 0}, {"cadence": 20},
                   {"procedure": {**params["procedure"], "base_seed": 1}}, {"parameters": other["parameters"]},
                   {"completeness_run_id": "0" * 16}, {"detection_run_id": "../etc"}):
        with pytest.raises(TaskError) as caught:
            completeness.run({**params, **change}, tmp_path)
        assert caught.value.code == "params_invalid", change
    with pytest.raises(TaskError):
        completeness.run({k: v for k, v in params.items() if k != "rounds"}, tmp_path)


def test_a_job_reports_its_result_and_why_its_parameters_cannot_be_used(templates, isolated_home):
    copy_of(templates, isolated_home)
    prepared = templates["prepared"]
    job = isolated_home / "jobs" / prepared["job_id"]
    job.mkdir(parents=True)
    (job / "params.json").write_text(json.dumps({"task": completeness.TASK, "params": prepared["params"],
                                                 "time_limit_s": 3600}))
    me = os.getpid()
    running = {"state": "running", "pid": me, "proc_start": executor.process_start(me), "started_at": 1.0,
               "started_mono": time.monotonic(), "time_limit_s": 3600}
    (job / "status.json").write_text(json.dumps(running))
    view, params, result = completeness.job_outcome(isolated_home, prepared["job_id"])
    assert (view.state, params, result) == ("done", prepared["params"], templates["result"])
    assert completeness.params_problem(isolated_home, prepared["job_id"]) is None
    assert completeness.request_warnings(params) == []
    shutil.rmtree(store.run_dir(isolated_home, templates["run_id"]))
    assert completeness.params_problem(isolated_home, prepared["job_id"]) == "run_gone"
    assert completeness.job_outcome(isolated_home, prepared["job_id"])[2] is None


def test_a_damaged_result_is_never_served(templates, isolated_home):
    copy_of(templates, isolated_home)
    good, crid = templates["result"], templates["prepared"]["params"]["completeness_run_id"]
    assert completeness.valid_result(good, crid)
    for change in (
        lambda r: r.update(extra=1),
        lambda r: r["counts"].update(recovered=r["counts"]["scored"] + 1),
        lambda r: r["counts"].update(requested=r["counts"]["requested"] + 10, unplaced=r["counts"]["unplaced"] + 10),
        lambda r: r["counts"].update(scored=r["counts"]["scored"] - 1),
        lambda r: r["table"].pop(),
        lambda r: r["table"].reverse(),
        lambda r: r["table"][0].update(injected=r["table"][0]["injected"] + 1),
        lambda r: r["table"][0].update(fraction=float("nan")),
        lambda r: r.update(scatter=0),
        lambda r: r["declaration"].update(draws="made up"),
        lambda r: r.update(caveat=""),
        lambda r: r["files"].append("/etc/passwd"),
        lambda r: r["provenance"].update(run_id="f" * 16),
        lambda r: r["provenance"].update(rounds=3),
        lambda r: r["provenance"]["failed_rounds"].update(count=1),
        lambda r: r["provenance"].pop("pass_thread_pools"),
    ):
        broken = json.loads(json.dumps(good))
        change(broken)
        assert not completeness.valid_result(broken, crid)
    (_result_dir(isolated_home, templates) / "result.json").write_text(json.dumps({**good, "summary": 5}))
    assert completeness.find_run(isolated_home, crid) is None


def test_the_warnings_count_and_name_at_most_ten(templates):
    table = templates["result"]["table"]
    rows = [{"round": r, "placed": s != 0, "error": "FlareLightCurve.detrend:ValueError" if s and r % 2 else None}
            for r in range(30) for s in range(10)]
    passes = [{"round": r, "error": {"stage": "FlareLightCurve.detrend", "class": "ValueError"} if r % 2 else None}
              for r in range(30)]
    counts = {"requested": 300, "placed": 270, "unplaced": 30, "scored": 135, "recovered": 0, "failed_rounds": 15}
    warnings = completeness._warnings(rows, passes, table, counts)
    assert warnings[0] == completeness.NEIGHBOR_WARNING
    assert warnings[1] == (
        "30 of the 300 synthetic flares could not be placed and are not in the table: none of the 1000 peak times "
        "drawn for each passed the placement rules (rounds 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 and 20 more)."
    )
    assert warnings[2] == (
        "15 rounds failed (FlareLightCurve.detrend: ValueError), so 135 placed flares in them are not scored "
        "(rounds 1, 3, 5, 7, 9, 11, 13, 15, 17, 19 and 5 more)."
    )
    assert warnings[3].startswith("12 of the 12 cells of the table hold fewer than 10 scored injections")
    assert warnings[3].endswith("and 2 more.")
    nothing = completeness._warnings(rows, passes, table, {**counts, "scored": 0})
    assert nothing[-1] == "No synthetic flare was scored, so every cell of the table is empty."
    assert not any("fewer than 10" in w for w in nothing)
    assert all(w.count(". ") == 0 for w in warnings + nothing)  # one sentence each


def test_a_figure_that_fails_leaves_no_figure_file_and_an_empty_table_is_drawn(templates, tmp_path, monkeypatch):
    from flare_mcp import plots

    empty = [{**cell, "injected": 0, "recovered": 0, "fraction": None, "fraction_low": None, "fraction_high": None,
              "ed_inj_median_s": None, "detection_starts_after_peak": 0} for cell in templates["result"]["table"]]
    written, warnings = completeness._plot(tmp_path, "0" * 16, empty)
    assert sorted(p.name for p in written) == ["recovery.pdf", "recovery.png", "recovery_preview.png"]
    assert warnings == []

    def broken(stem, **kwargs):
        stem.with_suffix(".pdf").write_bytes(b"half")  # as if it broke half-way
        raise ValueError("/home/someone/fonts")

    monkeypatch.setattr(plots, "recovery", broken)
    folder = tmp_path / "broken"
    folder.mkdir()
    written, warnings = completeness._plot(folder, "0" * 16, templates["result"]["table"])
    assert written == [] and list(folder.iterdir()) == []
    assert warnings == ["These plots could not be drawn, so they are missing from the files: the recovery plot."]


def test_the_expected_run_time_counts_batches_of_rounds():
    per = completeness.SECONDS_PER_BATCH
    assert completeness.expected_run_time_s(5, 2, 120) == 3 * per[120] + completeness.OVERHEAD_S
    assert completeness.expected_run_time_s(2, 8, 20) == per[20] + completeness.OVERHEAD_S
    assert completeness.expected_run_time_s(48, 4, 20) > completeness.expected_run_time_s(48, 4, 120)
