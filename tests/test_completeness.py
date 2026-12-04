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
import tracemalloc

import numpy as np
import pytest
from astropy.table import Table

import plot_faults
import synthetic
from flare_mcp import completeness_procedure as procedure
from flare_mcp import executor, provenance, store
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


def _archive(mp, days=DAYS, flares_in=FLARES, quality=None, spikes=None):
    """The fake archive: by default the module's light curve, otherwise one of ``days`` with the
    flares ``flares_in`` and no gaps."""
    if (days, flares_in) == (DAYS, FLARES):
        quality, spikes = _quality(), {NAN_AT: np.nan}

    def search(tic_id, sector):
        name = synthetic.product_name(TIC, sector, CADENCE)
        return Table(rows=[{"author": "SPOC", "exptime": float(CADENCE), "sequence_number": sector,
                            "target_name": str(tic_id), "productFilename": name}])

    def download(rows, folder):
        name = str(rows[0]["productFilename"])
        return synthetic.write_spoc_file(folder / name, tic=TIC, sector=int(rows[0]["sequence_number"]),
                                         cadence=CADENCE, days=days, flares=flares_in, quality=quality,
                                         spikes=spikes)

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
        "detrended": baseline.detrended_flux,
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


def test_the_sum_is_rounded_once_to_the_dtype_read(light_curve):
    """At a sample where adding in float32 rounds twice (the flux added rounded to float32, then the
    sum), the injected flux is the float64 sum rounded once."""
    from altaipony.fakeflares import flare_model

    flc, t = light_curve["flc"], light_curve["time"]
    i, fwhm_d, ampl = 200, 10 / 1440, 0.01
    raw = np.float32(getattr(flc.flux, "unmasked", flc.flux).value[i])
    half = float(np.spacing(raw)) / 2
    # Just above or below half a float32 step, by less than float32 resolves at that size and more than
    # float64 resolves at the flux (4 of its steps), so that float32(raw + x) and float32(raw) +
    # float32(x) (a tie, rounded to the even neighbor) differ.
    odd = int(np.array([raw], dtype="<f4").view("<i4")[0]) & 1
    x = half - half * 2**-26 if odd else half + half * 2**-26
    template = flare_model("mendoza2022", t, float(t[i]), fwhm_d, ampl)
    level = x / template[i]
    once = np.float32(float(raw) + template[i] * level)
    twice = raw + np.float32(template[i] * level)
    assert once != twice
    injected, _ = altaipony.inject(flc, [{"slot": 0, "peak_time": float(t[i]), "fwhm_d": fwhm_d, "ampl": ampl}],
                                   level, [(0, len(t))])
    assert getattr(injected.flux, "unmasked", injected.flux).value[i] == once


def test_the_flux_level_is_altaiponys_clipped_median(light_curve, tmp_path):
    from altaipony.utils import clipped_stats

    # A few strong outliers, all high: the plain median moves with them, the clipped one does not.
    path = synthetic.write_spoc_file(tmp_path / synthetic.product_name(TIC, SECTOR, CADENCE), tic=TIC, sector=SECTOR,
                                     cadence=CADENCE, days=2.0, spikes={i: 5000.0 for i in range(100, 400, 10)})
    flc, _ = altaipony.prepare(path, light_curve["parameters"])
    raw = np.asarray(flc.flux.value, dtype=float)
    assert np.nanmedian(raw) != clipped_stats(raw)[0]
    assert altaipony.flux_level(flc) == float(clipped_stats(raw)[0])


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


def test_max_sampled_is_taken_over_the_whole_grid(light_curve):
    from altaipony.fakeflares import flare_model

    # The template peaks a little before tpeak (by 0.003 FWHM, here 2 cadences for a 1-day FWHM): with
    # the peak on the first time stamp of a period, the largest sample is in the cadences before it.
    flc, t = light_curve["flc"], light_curve["time"]
    flare = {"slot": 0, "peak_time": float(t[1000]), "fwhm_d": 1.0, "ampl": 0.01}
    template = flare_model("mendoza2022", t, flare["peak_time"], 1.0, 0.01)
    assert template.max() > template[1000:].max()
    _, made = altaipony.inject(flc, [flare], 1000.0, [(0, 1000), (1000, PERIODS[0][1])])
    assert made[0]["max_sampled"] == float(template.max())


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


def test_a_raise_outside_the_search_is_recorded_as_the_injection_rounds_stage(light_curve, monkeypatch, capsys):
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

    def wrapped_disk_error(*args, **kwargs):
        try:
            raise OSError("/home/someone/private")
        except OSError:
            raise ValueError("while writing") from None  # the OSError is only the context

    monkeypatch.setattr(altaipony, "inject", wrapped_disk_error)
    with pytest.raises(ValueError):
        completeness._pass((3, placed))
    log = capsys.readouterr().out
    assert log.splitlines() == ["estimate_completeness: round 3 stopped the job: MemoryError",
                                "estimate_completeness: round 3 stopped the job: ValueError <- OSError"]


def test_a_machine_error_after_the_search_fails_the_job_at_the_injection_rounds_stage(light_curve, monkeypatch):
    # In this process, as with one worker; a pool process reports it at the stage the worker is in.
    monkeypatch.setattr(completeness, "_LOADED", _loaded(light_curve))

    def out_of_memory(*args, **kwargs):
        raise MemoryError

    monkeypatch.setattr(altaipony, "match", out_of_memory)
    with pytest.raises(MemoryError):
        completeness._pass((0, _flares_at(light_curve["time"], (500,), 0.01, 10 / 1440)))
    assert executor.current_stage() == "injection rounds"


def test_the_chain_of_an_exception_is_followed_to_its_end_and_a_loop_ends_it():
    looped, other = ValueError("a"), KeyError("b")
    looped.__context__, other.__context__ = other, looped
    # Without the check against looking at an exception twice, the walk stops at CHAIN_LINKS_MAX and
    # answers yes, so this fails at once instead of filling the memory.
    assert completeness.machine_failure(looped) == []
    deep = ValueError("c")
    deep.__cause__ = TypeError("d")
    deep.__cause__.__context__ = MemoryError()
    assert completeness.machine_failure(deep) == ["ValueError", "TypeError", "MemoryError"]


def test_a_machine_error_inside_an_exception_group_counts_and_a_chain_past_the_bound_does_too():
    assert completeness.machine_failure(ExceptionGroup("a", [ValueError("b"), MemoryError()])) == [
        "ExceptionGroup", "MemoryError"]
    nested = ValueError("c")
    nested.__cause__ = ExceptionGroup("d", [KeyError("e"), ExceptionGroup("f", [OSError("/home/someone/private")])])
    assert completeness.machine_failure(nested) == ["ValueError", "ExceptionGroup", "ExceptionGroup", "OSError"]
    assert completeness.machine_failure(ExceptionGroup("g", [ValueError("h")])) == []

    def chain(length):
        first = link = ValueError("0")
        for i in range(1, length):
            link.__context__ = KeyError(str(i))
            link = link.__context__
        return first

    assert completeness.machine_failure(chain(completeness.CHAIN_LINKS_MAX)) == []
    assert completeness.machine_failure(chain(completeness.CHAIN_LINKS_MAX + 1)) == [
        "ValueError", f"more than {completeness.CHAIN_LINKS_MAX} exceptions"]


def test_a_wide_exception_group_is_looked_at_only_up_to_the_bound():
    # 100,000 references to one ValueError: each counts, though it is followed only once, and the
    # members are taken from the group one at a time, never all queued.
    error = ValueError("a")
    touched = 0

    class Counted(ExceptionGroup):
        @property
        def exceptions(self):
            nonlocal touched
            for _ in range(100_000):
                touched += 1
                yield error

    cautious = [f"more than {completeness.CHAIN_LINKS_MAX} exceptions"]
    assert completeness.machine_failure(Counted("wide", [error])) == ["Counted", *cautious]
    assert touched <= completeness.CHAIN_LINKS_MAX
    wide = ExceptionGroup("wide", [error] * 100_000)
    tracemalloc.start()
    try:
        assert completeness.machine_failure(wide) == ["ExceptionGroup", *cautious]
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 200_000, peak


def test_a_failed_rounds_class_name_is_kept_to_what_a_job_record_allows():
    assert completeness._class_name("ValueError") == "ValueError"
    assert completeness._class_name("E" * 300) == "E" * 80
    assert completeness._class_name("Ошибка") == completeness._class_name("<lambda>") == "Exception"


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
        altaipony.FLARE_MODEL, altaipony.TEMPLATE_ED, altaipony.MATCH_FLARES, altaipony.CONF_INTERVAL,
    ]
    assert stored["steps"][-1] == {
        "step": "the interval of the fraction recovered in each cell with a scored injection", "library": "astropy",
        "call": "astropy.stats.binom_conf_interval", "arguments": {"confidence_level": 0.68269, "interval": "wilson"},
        "defaults_in_effect": {"astropy.stats.binom_conf_interval": {}},
    }
    assert all(pool["num_threads"] == 1 for pool in stored["pass_thread_pools"]) and stored["pass_thread_pools"]
    assert "/" not in json.dumps(stored["pass_thread_pools"])
    assert not any(isinstance(v, list) and len(v) > 12 for v in result.values())  # per-flare rows only in the CSV


def test_the_scatter_and_the_flux_level_come_from_the_runs_light_curve(templates, light_curve):
    from altaipony.utils import clipped_stats

    result = templates["result"]
    # The detrended flux of the run without injections (computed here without the thread limit, so
    # equal to rounding), not the raw flux, whose scatter differs by far more (0.04% here).
    assert result["scatter"] == pytest.approx(procedure.scatter(light_curve["detrended"]), rel=1e-9)
    assert result["scatter"] != pytest.approx(procedure.scatter(light_curve["flc"].flux), rel=1e-5)
    raw = np.asarray(getattr(light_curve["flc"].flux, "unmasked", light_curve["flc"].flux).value, dtype=float)
    assert result["flux_level"] == float(clipped_stats(raw)[0])


def test_every_pass_gets_the_runs_settings_and_one_thread(templates, light_curve, isolated_home, tmp_path,
                                                          monkeypatch):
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
    draws = []
    real_draw = procedure.draw_round
    monkeypatch.setattr(procedure, "draw_round", lambda *args: draws.append(args) or real_draw(*args))
    _, result = _estimate(templates["run_id"], tmp_path)
    # Every round is drawn on the cleaned time grid, in the continuous periods find_flares used, away
    # from the flares the run without injections found, scaled by the result's scatter.
    assert [args[:3] for args in draws] == [(r, CADENCE, result["scatter"]) for r in range(ROUNDS)]
    for _, _, _, time_grid, periods, avoid in draws:
        assert np.array_equal(time_grid, light_curve["time"]) and periods == PERIODS
        assert avoid == light_curve["detections"]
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
    path.unlink()
    path.mkdir()  # there, but not a file that can be read
    with pytest.raises(TaskError) as caught:
        completeness._check_baseline(isolated_home, rid, [])
    assert caught.value.code == "baseline_differs"
    path.rmdir()  # removed during the job: the detection run is gone
    with pytest.raises(TaskError) as caught:
        completeness._check_baseline(isolated_home, rid, [])
    assert (caught.value.code, caught.value.stage) == ("run_gone", "read run")
    assert "is gone" in capsys.readouterr().out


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


def _value_error_from_memory_error(message):
    """A ValueError raised from a MemoryError, as astropy raises one when a table column cannot be
    allocated."""
    error = ValueError(message)
    error.__cause__ = MemoryError()
    return error


@pytest.mark.parametrize(("error", "cls", "chain"), [
    (PermissionError, "PermissionError", "TaskError <- PermissionError"),
    (MemoryError, "MemoryError", "TaskError <- MemoryError"),
    (_value_error_from_memory_error, "ValueError", "TaskError <- ValueError <- MemoryError"),
])
def test_a_machine_or_data_folder_error_in_a_round_fails_the_job(
    templates, isolated_home, tmp_path, monkeypatch, capsys, error, cls, chain
):
    copy_of(templates, isolated_home)
    shutil.rmtree(_result_dir(isolated_home, templates))
    _failing_detrend(monkeypatch, 1, error)  # the pass of round 0; search wraps it in a TaskError
    with pytest.raises(TaskError) as caught:
        _estimate(templates["run_id"], tmp_path)
    assert caught.value.record() == {"code": "library_failed", "stage": "FlareLightCurve.detrend", "class": cls}
    log = capsys.readouterr().out  # the job's log: the class names of the chain, never the text
    assert f"estimate_completeness: round 0 stopped the job: {chain}\n" in log and "someone" not in log
    assert completeness.find_run(isolated_home, templates["prepared"]["params"]["completeness_run_id"]) is None
    assert list((tmp_path / "job").iterdir()) == []


def test_a_repeated_request_reuses_the_result(templates, isolated_home, tmp_path, monkeypatch):
    copy_of(templates, isolated_home)
    again = completeness.prepare(templates["run_id"], ROUNDS)
    assert again == templates["prepared"]
    monkeypatch.setattr(altaipony, "search", lambda *a: pytest.fail("a stored result must not be computed again"))
    assert completeness.find_run(isolated_home, again["params"]["completeness_run_id"]) == templates["result"]
    assert _estimate(templates["run_id"], tmp_path)[1] == templates["result"]


def test_build_params_gives_what_prepare_gives(templates, isolated_home):
    copy_of(templates, isolated_home)
    params = completeness.build_params(isolated_home, templates["run_id"], ROUNDS)
    assert params == completeness.prepare(templates["run_id"], ROUNDS)["params"]
    assert params["completeness_run_id"] == templates["result"]["provenance"]["run_id"]


def test_a_long_local_build_version_finishes_and_is_found_again(isolated_home, tmp_path, monkeypatch):
    # A local build's lightkurve version of 70 characters, which the reply cuts and provenance.json
    # keeps in full. The ids depend on the versions, so the detection run is made again here, with
    # every reader of the versions patched alike.
    installed = provenance.library_versions()
    long = "2.6.0+g" + "0" * 40 + ".d20261202.linux.x86.64"
    assert len(long) == 70

    def versions():
        return {**installed, "lightkurve": {**installed["lightkurve"], "version": long}}

    for module in (provenance, flares, completeness):
        monkeypatch.setattr(module, "library_versions", versions)
    monkeypatch.setattr(flares, "MAX_CLOSEUPS", 0)
    _archive(monkeypatch)
    detection = flares.prepare(f"TIC {TIC}", SECTOR, CADENCE, "altaipony", None, N2, None)
    (tmp_path / "detect").mkdir()
    flares.run(detection["params"], tmp_path / "detect")
    prepared, result = _estimate(detection["params"]["run_id"], tmp_path, rounds=1)
    assert result["provenance"]["libraries"]["lightkurve"]["version"] == long
    assert completeness.find_run(isolated_home, prepared["params"]["completeness_run_id"]) == result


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


def test_a_data_file_replaced_before_the_snapshot_never_reaches_a_library(templates, isolated_home, tmp_path,
                                                                          monkeypatch):
    copy_of(templates, isolated_home)
    real = store.snapshot_existing

    def replaced(path, folder):  # as if another job replaced the file after checked_params looked
        mine = real(path, folder)
        data = mine.read_bytes()
        mine.unlink()  # a hard link to the shared file, which stays as it is
        mine.write_bytes(data + b"re-released")
        return mine

    monkeypatch.setattr(store, "snapshot_existing", replaced)
    monkeypatch.setattr(altaipony, "prepare", lambda *a, expect=None: pytest.fail("the changed file must not be read"))
    with pytest.raises(TaskError) as caught:
        _estimate(templates["run_id"], tmp_path, rounds=1)
    assert (caught.value.code, caught.value.stage) == ("data_changed", "read run")
    assert list((tmp_path / "job").iterdir()) == []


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
    monkeypatch.setattr(altaipony, "prepare", lambda *a, expect=None: pytest.fail("no library call"))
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


_SHAPES = {
    "short": (2.0, ((1500.7, 40.0),)),  # room for two peaks a round: most cells empty
    "busy": (2.0, tuple((1500.05 + 0.09 * k, 40.0) for k in range(22))),  # no room for any peak
    "quiet": (3.0, ()),  # no detected flare
}
# "busy" leaves no room only with a padding of 0.05 d around detected flares. At the procedure's
# 0.01 d no light curve of these flares is covered: AltaiPony's detections of them last at most
# about 0.06 d, and flares closer than about 0.06 d are partly taken into the detrended baseline.
# The shape keeps 0.05 d, which is still the same code path: a run with nothing placed.
BUSY_PAD_D = 0.05


@pytest.mark.parametrize("shape", list(_SHAPES))
def test_every_kind_of_result_run_writes_is_read_back_as_valid(isolated_home, tmp_path, monkeypatch, shape):
    """run() refuses to write a result that valid_result rejects; each of these is written and then
    found again on disk."""
    from altaipony.flarelc import FlareLightCurve

    from flare_mcp import plots

    monkeypatch.setattr(flares, "MAX_CLOSEUPS", 0)
    if shape == "busy":
        monkeypatch.setattr(procedure, "REAL_FLARE_PAD_D", BUSY_PAD_D)
    _archive(monkeypatch, *_SHAPES[shape])
    detection = flares.prepare(f"TIC {TIC}", SECTOR, CADENCE, "altaipony", None, None, None)
    (tmp_path / "detect").mkdir()
    flares.run(detection["params"], tmp_path / "detect")

    def written(rounds):
        prepared, result = _estimate(detection["params"]["run_id"], tmp_path, rounds)
        crid = prepared["params"]["completeness_run_id"]
        assert completeness.find_run(isolated_home, crid) == result
        return crid, result

    crid, result = written(1)
    counts, calls = result["counts"], [s["call"] for s in result["provenance"]["steps"]]
    if shape == "busy":
        assert counts["placed"] == 0 and altaipony.MATCH_FLARES not in calls and altaipony.CONF_INTERVAL not in calls
        assert result["warnings"][-1] == "No synthetic flare was scored, so every cell of the table is empty."
    elif shape == "quiet":
        assert result["excluded_cadence_share"] == 0.0 and counts["scored"] > 0
    else:
        assert counts["unplaced"] > 0 and any(not cell["injected"] for cell in result["table"])

        def broken(stem, **kwargs):
            raise RuntimeError("/home/someone/fonts")

        monkeypatch.setattr(plots, "recovery", broken)  # the figure failed
        shutil.rmtree(store.run_dir(isolated_home, crid))
        _, result = written(1)
        assert not any(name.endswith(".png") for name in result["files"]) and len(result["files"]) == 4

        real, seen = FlareLightCurve.detrend, []

        @functools.wraps(real)
        def detrend(self, *args, **kwargs):  # every round fails, the run without injections does not
            seen.append(1)
            if len(seen) > 1:
                raise ValueError("/home/someone/private")
            return real(self, *args, **kwargs)

        monkeypatch.setattr(FlareLightCurve, "detrend", detrend)
        _, result = written(3)
        assert result["counts"]["failed_rounds"] == 3 and result["counts"]["scored"] == 0
        assert altaipony.CONF_INTERVAL not in [s["call"] for s in result["provenance"]["steps"]]


_FAILED_ENTRY = {"round": 0, "seed": procedure.BASE_SEED, "stage": "FlareLightCurve.detrend", "class": "ValueError"}


def _round_0_failed(templates):
    """The module's result as run() writes it when the pass of round 0 fails: that round's placed
    flares unscored, so out of the counts and the table, and the round listed in provenance.json."""
    result = json.loads(json.dumps(templates["result"]))
    header, rows = _read_rows(_result_dir(templates["home"], templates) / "injections.csv")
    slots = []
    for values in rows:
        row = dict(zip(header, values))
        slots.append({"scored": row["scored"] == "True" and row["round"] != "0",
                      "recovered": row["recovered"] == "True",
                      "detection_starts_after_peak": row["detection_starts_after_peak"] == "True",
                      "fwhm_min": float(row["fwhm_min"]), "ampl_over_scatter": float(row["ampl_over_scatter"]),
                      "ed_inj_s": float(row["ed_inj_s"]) if row["ed_inj_s"] else None})
    result["table"] = procedure.tabulate(slots, CADENCE)
    result["counts"].update(scored=sum(s["scored"] for s in slots),
                            recovered=sum(s["scored"] and s["recovered"] for s in slots), failed_rounds=1)
    result["provenance"]["failed_rounds"] = {"count": 1, "listed": [dict(_FAILED_ENTRY)]}
    return result


def _failed_round(change):
    """A change to the entry of the failed round in provenance.json, for _round_0_failed's result."""
    return lambda result: result["provenance"]["failed_rounds"]["listed"][0].update(change)


def _failed_rounds(result, count, listed):
    result["counts"]["failed_rounds"] = count
    result["provenance"]["failed_rounds"] = {"count": count, "listed": listed}


def _empty_cell(result):
    return next(i for i, cell in enumerate(result["table"]) if not cell["injected"])


def _filled_cell(result):
    return next(i for i, cell in enumerate(result["table"]) if cell["injected"])


def test_a_damaged_result_is_never_served(templates, isolated_home):
    copy_of(templates, isolated_home)
    good, crid = templates["result"], templates["prepared"]["params"]["completeness_run_id"]
    assert completeness.valid_result(good, crid)
    failed = _round_0_failed(templates)
    counts = failed["counts"]
    assert counts["placed"] - counts["scored"] >= 3 and counts["scored"] > 0  # round 0 lost 3 flares or more
    # What run() can also write: a failed round, at each stage a pass records; no figure files; up
    # to STEPS_WITH_ARGUMENTS_MAX steps with arguments.
    for base, change in (
        (failed, lambda r: None),
        (failed, _failed_round({"class": "E" * 80})),
        *((failed, _failed_round({"stage": stage})) for stage in completeness.PASS_STAGES),
        (good, lambda r: r.update(files=[f for f in r["files"] if f.rsplit("/", 1)[1] not in
                                         completeness.FIGURE_FILES])),
        (good, lambda r: r["provenance"]["steps"].extend([r["provenance"]["steps"][-1]] * 2)),
    ):
        other = json.loads(json.dumps(base))
        change(other)
        assert completeness.valid_result(other, crid)
    assert set(completeness.PASS_STAGES) <= set(executor.STAGES)
    # A failed round recorded in a way run() never writes.
    for change in (
        _failed_round({"class": "Value Error"}),
        _failed_round({"class": "E" * 81}),
        _failed_round({"seed": procedure.BASE_SEED + 1}),
        _failed_round({"stage": "somewhere"}),
        _failed_round({"stage": "lightkurve.read"}),  # a stage of the job, but not one a pass records
        _failed_round({"round": ROUNDS, "seed": procedure.BASE_SEED + ROUNDS}),
        _failed_round({"error": "ValueError"}),
        lambda r: _failed_rounds(r, 2, [dict(_FAILED_ENTRY)] * 2),  # the same round twice
        lambda r: _failed_rounds(r, 0, []),  # flares unscored without a failed round
    ):
        broken = json.loads(json.dumps(failed))
        change(broken)
        assert not completeness.valid_result(broken, crid)
    # A failed round whose flares are all still scored.
    broken = json.loads(json.dumps(good))
    _failed_rounds(broken, 1, [dict(_FAILED_ENTRY)])
    assert not completeness.valid_result(broken, crid)
    # More failed rounds than rounds, with fewer listed than failed.
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(completeness, "FAILED_LISTED", 1)
        broken = json.loads(json.dumps(failed))
        _failed_rounds(broken, ROUNDS + 1, [dict(_FAILED_ENTRY)])
        assert not completeness.valid_result(broken, crid)
        _failed_rounds(broken, ROUNDS, [dict(_FAILED_ENTRY)])
        assert completeness.valid_result(broken, crid)  # the same at the number of rounds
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
        # A provenance the reply cannot show, or one run() never writes.
        lambda r: r["provenance"].pop("tic_id"),
        lambda r: r["provenance"].update(tic_id="5"),
        lambda r: r["provenance"].update(mission="Kepler"),
        lambda r: r["provenance"].update(sector=0),
        lambda r: r["provenance"].pop("flare_mcp_version"),
        lambda r: r["provenance"].update(extra=1),
        lambda r: r["provenance"].update(seed=3),
        lambda r: r["provenance"]["parameters"].update(detection=None),
        lambda r: r["provenance"]["parameters"]["procedure"].update(base_seed=1),
        lambda r: r["provenance"].update(detection_run_id="/home/someone/run"),
        lambda r: r["provenance"]["libraries"].update(altaipony="7acd5af"),
        lambda r: r["provenance"]["libraries"]["astropy"].update(version=["8"]),
        lambda r: r["provenance"].update(steps=[]),
        lambda r: r["provenance"]["steps"][0].pop("cadences_out"),
        lambda r: r["provenance"]["steps"][-1].update(diagnostic=False),  # an injection step has no diagnostic
        lambda r: r["provenance"]["steps"][-1].update(arguments=None),
        lambda r: r["provenance"]["steps"].append("lightkurve.read"),
        lambda r: r["provenance"].update(pass_thread_pools=["openblas"]),
        lambda r: r["provenance"]["flux_level"].update(value=r["flux_level"] * 2),
        # What the reply shows from provenance.json, longer than it can be.
        lambda r: r["provenance"]["steps"][-1]["arguments"].update(interval="x" * (completeness.ARGUMENT_TEXT_MAX + 1)),
        lambda r: r["provenance"]["steps"][-1]["arguments"].update({"x" * (completeness.ARGUMENT_TEXT_MAX + 1): 1}),
        lambda r: r["provenance"]["steps"][-1]["arguments"].update({f"k{i}": 1
                                                                    for i in range(completeness.ARGUMENTS_MAX)}),
        lambda r: r["provenance"]["steps"][4]["arguments"].update(gp_bin_factor=[10]),  # a detection step
        lambda r: r["provenance"]["steps"][4]["arguments"].update(gp_bin_factor=2**53),
        lambda r: r["provenance"]["steps"][4]["arguments"].update(gp_bin_factor={"x": 1}),
        lambda r: r["provenance"]["steps"].extend([r["provenance"]["steps"][-1]] * 3),
        # Cells that report what tabulate() cannot give.
        lambda r: r["table"][_empty_cell(r)].update(fraction=0.9),
        lambda r: r["table"][_empty_cell(r)].update(detection_starts_after_peak=18),
        lambda r: r["table"][_empty_cell(r)].update(recovered=0, ed_inj_median_s=12.0),
        lambda r: r["table"][_filled_cell(r)].update(fraction=r["table"][_filled_cell(r)]["fraction"] + 0.01),
        lambda r: r["table"][_filled_cell(r)].update(fraction_low=-0.1),
        lambda r: r["table"][_filled_cell(r)].update(fraction_high=1.5),
        lambda r: r["table"][_filled_cell(r)].update(fraction_low=r["table"][_filled_cell(r)]["fraction"] + 0.01),
        lambda r: r["table"][_filled_cell(r)].update(fraction_high=r["table"][_filled_cell(r)]["fraction"] - 0.01),
        lambda r: r["table"][_filled_cell(r)].update(fraction=None),
        lambda r: r["table"][_filled_cell(r)].update(ed_inj_median_s="12"),
        lambda r: r["table"][_filled_cell(r)].update(
            detection_starts_after_peak=r["table"][_filled_cell(r)]["injected"]
            - r["table"][_filled_cell(r)]["recovered"] + 1),
        # Files missing or added.
        lambda r: r.update(files=[]),
        lambda r: r["files"].remove(f"runs/{crid}/recovery.csv"),
        lambda r: r["files"].remove(f"runs/{crid}/recovery.png"),  # one figure file without the others
        lambda r: r["files"].append(f"runs/{crid}/injections.csv"),
        lambda r: r["files"].append(f"runs/{crid}/notes.json"),
        # Numbers or text the reply cannot show.
        lambda r: r.update(scatter=10**400),
        lambda r: r.update(excluded_cadence_share=-(10**400)),
        lambda r: r.update(summary="x" * (completeness.SUMMARY_MAX + 1)),
        lambda r: r["warnings"].append("x" * (completeness.WARNING_MAX + 1)),
    ):
        broken = json.loads(json.dumps(good))
        change(broken)
        assert not completeness.valid_result(broken, crid)
    (_result_dir(isolated_home, templates) / "result.json").write_text(json.dumps({**good, "summary": 5}))
    assert completeness.find_run(isolated_home, crid) is None


def test_one_warning_past_its_own_bound_is_rejected_while_the_total_is_far_under_its_bound(templates):
    good, crid = templates["result"], templates["prepared"]["params"]["completeness_run_id"]
    for length, valid in ((completeness.WARNING_MAX, True), (completeness.WARNING_MAX + 1, False)):
        other = json.loads(json.dumps(good))
        other["warnings"] = ["x" * length]
        assert length < completeness.WARNINGS_TOTAL_MAX  # so only WARNING_MAX can reject it
        assert completeness.valid_result(other, crid) is valid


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
        "15 rounds failed (FlareLightCurve.detrend: ValueError), so their 135 placed flares are not scored "
        "(rounds 1, 3, 5, 7, 9, 11, 13, 15, 17, 19 and 5 more)."
    )
    assert warnings[3] == (
        "12 of the 12 cells of the table hold fewer than 10 scored injections, so their fractions are uncertain: "
        "FWHM 2-7 min with amplitude/scatter 1-2.3, 2.3-5, 5-10 and 10-30; FWHM 7-20 min with amplitude/scatter "
        "1-2.3, 2.3-5, 5-10 and 10-30; FWHM 20-60 min with amplitude/scatter 1-2.3, 2.3-5, 5-10 and 10-30."
    )
    nothing = completeness._warnings(rows, passes, table, {**counts, "scored": 0})
    assert nothing[-1] == "No synthetic flare was scored, so every cell of the table is empty."
    assert not any("fewer than 10" in w for w in nothing)
    assert all(w.count(". ") == 0 for w in warnings + nothing)  # one sentence each


@pytest.mark.parametrize(("placed", "says"), [
    (10, "1 round failed (FlareLightCurve.detrend: ValueError), so its 10 placed flares are not scored (round 0)."),
    (1, "1 round failed (FlareLightCurve.detrend: ValueError), so its 1 placed flare is not scored (round 0)."),
])
def test_the_failed_round_warning_agrees_with_its_numbers(templates, placed, says):
    rows = [{"round": 0, "placed": s < placed, "error": "FlareLightCurve.detrend:ValueError" if s < placed else None}
            for s in range(10)]
    passes = [{"round": 0, "error": {"stage": "FlareLightCurve.detrend", "class": "ValueError"}}]
    counts = {"requested": 10, "placed": placed, "unplaced": 10 - placed, "scored": 0, "recovered": 0,
              "failed_rounds": 1}
    assert says in completeness._warnings(rows, passes, templates["result"]["table"], counts)


def test_the_failed_round_warning_names_three_kinds_of_failure(templates):
    kinds = ("AError", "BError", "CError", "DError", "EError")
    rows = [{"round": r, "placed": True, "error": f"FlareLightCurve.detrend:{kinds[r]}"} for r in range(5)]
    passes = [{"round": r, "error": {"stage": "FlareLightCurve.detrend", "class": kinds[r]}} for r in range(5)]
    counts = {"requested": 5, "placed": 5, "unplaced": 0, "scored": 0, "recovered": 0, "failed_rounds": 5}
    warnings = completeness._warnings(rows, passes, templates["result"]["table"], counts)
    assert ("5 rounds failed (FlareLightCurve.detrend: AError, FlareLightCurve.detrend: BError, "
            "FlareLightCurve.detrend: CError and 2 more), so their 5 placed flares are not scored (rounds 0, 1, 2, "
            "3 and 4).") in warnings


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


def _recovery_raising(monkeypatch, raised):
    """Make the recovery plot write half a file and raise ``raised``; returns the list of its stems."""
    from flare_mcp import plots

    stems = []

    def broken(stem, **kwargs):
        stems.append(stem)
        stem.with_suffix(".pdf").write_bytes(b"half")  # as if it broke half-way
        raise raised

    monkeypatch.setattr(plots, "recovery", broken)
    return stems


@pytest.mark.parametrize("make", plot_faults.MACHINE)
def test_a_plot_that_stops_on_a_full_disk_or_memory_fails_the_job_and_stores_nothing(
    templates, isolated_home, tmp_path, monkeypatch, make
):
    copy_of(templates, isolated_home)
    raised = make()
    stems = _recovery_raising(monkeypatch, raised)
    crid = completeness.prepare(templates["run_id"], 1)["params"]["completeness_run_id"]  # not in the template
    with pytest.raises(type(raised)) as caught:
        _estimate(templates["run_id"], tmp_path, rounds=1)
    assert caught.value is raised
    assert stems and stems[0].parent.name == f".build-{crid}"
    assert not (isolated_home / "runs" / crid).exists()
    assert not (isolated_home / "runs" / f".build-{crid}").exists()  # the half-written figure with it
    assert completeness.find_run(isolated_home, crid) is None


@pytest.mark.parametrize("make", plot_faults.ORDINARY)
def test_a_plot_that_fails_for_another_reason_is_still_a_warning(templates, isolated_home, tmp_path, monkeypatch,
                                                                  make):
    copy_of(templates, isolated_home)
    stems = _recovery_raising(monkeypatch, make())
    prepared, result = _estimate(templates["run_id"], tmp_path, rounds=1)
    crid = prepared["params"]["completeness_run_id"]
    assert ("These plots could not be drawn, so they are missing from the files: the recovery plot."
            in result["warnings"])
    assert completeness.find_run(isolated_home, crid) == result
    assert not (isolated_home / "runs" / crid / f"{stems[0].name}.pdf").exists()


def test_the_recovery_plot_names_each_fwhm_bin_with_the_label_it_is_given(templates, tmp_path, monkeypatch):
    from flare_mcp import plots

    table, labels, legends = templates["result"]["table"], ["first bin", "second bin", "third bin"], []
    real = plots._save

    def save(fig, *args, **kwargs):  # the figure as drawn, before it is written and closed
        legends.append([text.get_text() for text in fig.axes[0].get_legend().get_texts()])
        return real(fig, *args, **kwargs)

    monkeypatch.setattr(plots, "_save", save)
    plots.recovery(tmp_path / "recovery", table=table, fwhm_labels=labels, description="a test")
    bins = list(dict.fromkeys(cell["fwhm_lo_min"] for cell in table))
    drawn = [labels[i] for i, lo in enumerate(bins) if any(c["injected"] for c in table if c["fwhm_lo_min"] == lo)]
    assert drawn and legends == [drawn]


def test_the_expected_run_time_counts_batches_of_rounds():
    per = completeness.SECONDS_PER_BATCH
    assert completeness.expected_run_time_s(5, 2, 120) == 3 * per[120] + completeness.OVERHEAD_S
    assert completeness.expected_run_time_s(2, 8, 20) == per[20] + completeness.OVERHEAD_S
    assert completeness.expected_run_time_s(48, 4, 20) > completeness.expected_run_time_s(48, 4, 120)
