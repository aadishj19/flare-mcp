"""test_qpp on synthetic 20 s light curves through the real lightkurve and the real AFINO.
Only the archive search and the download of the detection run are faked.

To keep the suite fast, each synthetic detection run and its QPP result are computed once per
module in a template data folder, which every test then gets a copy of."""

import csv
import functools
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

import plot_faults
import synthetic
from flare_mcp import qpp_procedure as procedure
from flare_mcp import executor, store
from flare_mcp.detectors import afino
from flare_mcp.executor import TaskError
from flare_mcp.tasks import flares, qpp
from flare_mcp.validation import InvalidInput

TIC, SECTOR = 5, 3
OSCILLATION = (60.0, 0.15)  # a 60 s sinusoid, 15% of the flare amplitude, decaying with the flare
FLARES = ((1500.4, 40.0), (1500.75, 30.0))  # two flares, so that flare 2 is a row of its own
DAY = 86400.0


def _archive(mp, cadence, oscillation):
    def search(tic_id, sector):
        name = synthetic.product_name(TIC, sector, cadence)
        return Table(rows=[{"author": "SPOC", "exptime": float(cadence), "sequence_number": sector,
                            "target_name": str(tic_id), "productFilename": name}])

    def download(rows, folder):
        name = str(rows[0]["productFilename"])
        return synthetic.write_spoc_file(folder / name, tic=TIC, sector=int(rows[0]["sequence_number"]),
                                         cadence=cadence, days=1.0, flares=FLARES, oscillation=oscillation)

    mp.setattr(flares, "_search", search)
    mp.setattr(flares, "_download", download)


def _detect(cadence, sector, tmp):
    prepared = flares.prepare(f"TIC {TIC}", sector, cadence, "altaipony", None, None, None)
    folder = tmp / "detect"
    folder.mkdir(exist_ok=True)
    flares.run(prepared["params"], folder)
    return prepared["params"]["run_id"]


def _test_qpp(run_id, tmp, seeds=2):
    prepared = qpp.prepare(run_id, 1, seeds)
    folder = tmp / "qpp"
    folder.mkdir(exist_ok=True)
    return prepared, qpp.run(prepared["params"], folder)


@pytest.fixture(scope="module")
def templates(tmp_path_factory):
    """Data folders holding a finished 20 s detection run of an oscillating flare and its QPP
    result (2 seeds), and a 120 s detection run."""
    made = {}
    for name, cadence, oscillation, sector in (("oscillating", 20, OSCILLATION, SECTOR),
                                               ("slow", 120, OSCILLATION, SECTOR)):
        home = tmp_path_factory.mktemp(name) / "flare-mcp-home"
        with pytest.MonkeyPatch.context() as mp:
            mp.setenv("FLARE_MCP_HOME", str(home))
            mp.setenv("FLARE_MCP_WORKER_PROCESSES", "1")
            mp.setattr(flares, "MAX_CLOSEUPS", 0)
            _archive(mp, cadence, oscillation)
            rid = _detect(cadence, sector, home.parent)
            entry = {"home": home, "run_id": rid}
            if cadence == 20:
                entry["prepared"], entry["result"] = _test_qpp(rid, home.parent)
            made[name] = entry
    return made


@pytest.fixture(autouse=True)
def serial(monkeypatch):
    monkeypatch.setenv("FLARE_MCP_WORKER_PROCESSES", "1")


def copy_of(templates, name, home):
    shutil.copytree(templates[name]["home"], home)
    return templates[name]


# ---- the result, through the real AFINO ----


def test_an_injected_oscillation_is_a_candidate_with_its_period_inside_the_peak_width(templates):
    result, prepared = templates["oscillating"]["result"], templates["oscillating"]["prepared"]
    assert result["verdict"] == procedure.CANDIDATE
    assert result["reported_window"] == 0
    assert abs(result["period_s"] - OSCILLATION[0]) <= result["period_width_s"]
    assert qpp.valid_result(result, prepared["params"]["qpp_run_id"])
    assert result["declaration"] == procedure.DECLARATION and result["caveat"] == procedure.CAVEAT
    assert [w["seeds_fitted"] for w in result["windows"]] == [2, 2, 2, 2]
    assert [f["seed"] for f in result["fits"]] == [1, 2] * 4
    assert "detected" not in json.dumps(result).lower()
    assert result["warnings"][0] == qpp.NEIGHBOR_WARNING  # every QPP result says it
    # The fit-probability warning is there exactly when the reported window falls below 0.01.
    low = result["windows"][0]["probability_m1_min"] < 0.01
    assert any("Inglis et al. (2016) would exclude it" in w for w in result["warnings"]) is low


def test_a_flare_without_oscillation_is_not_a_candidate():
    t, f, start, stop = _oscillating_arrays(with_oscillation=False)
    result = qpp.analyze(t, f, start, stop, [1], workers=1)
    assert result["verdict"] in (procedure.INCONCLUSIVE, procedure.MARGINAL)


def _oscillating_arrays(n=1200, with_oscillation=True):
    """A short synthetic 20 s flare held in memory: start at cadence 100, 1500 s long."""
    t = 1500.0 + np.arange(n) * 20 / DAY
    rng = np.random.default_rng(3)
    flux = 1000.0 + rng.normal(0, 1, n)
    after = np.arange(n) >= 100
    dt = (t[after] - t[100]) * DAY
    decay = np.exp(-dt / 600.0)
    flux[after] += 40 * decay + (6 * decay * np.sin(2 * np.pi * dt / 60.0) if with_oscillation else 0)
    return t, flux, t[100], t[175]


def test_the_same_fits_twice_and_in_parallel(monkeypatch):
    # Two separate computations of the same request, one in worker processes: the same numbers.
    t, f, start, stop = _oscillating_arrays()
    first = qpp.analyze(t, f, start, stop, [1], workers=1)
    parallel = qpp.analyze(t, f, start, stop, [1], workers=2)  # 4 windows: 4 fits, 2 at a time
    assert parallel["fits"] == first["fits"]
    assert first["verdict"] == procedure.CANDIDATE
    assert abs(first["period_s"] - 60.0) <= first["period_width_s"]


def _thread_counts():
    from threadpoolctl import threadpool_info

    return [(pool["internal_api"], pool["num_threads"]) for pool in threadpool_info()]


def test_the_fits_do_not_depend_on_how_many_threads_the_process_has(templates):
    # Simulates a one-core machine and a many-core one: the linear-algebra pools are set to 1 and
    # to many threads around the call. Without a limit inside the fit these give different last
    # bits on this light curve (measured: 1 thread differs from 2 or more; 2 to 16 agree).
    from threadpoolctl import threadpool_limits

    params = templates["oscillating"]["prepared"]["params"]
    lc, _ = afino.read(templates["oscillating"]["home"] / params["data_file"])
    t = np.asarray(lc.time.value, dtype=float)
    f = np.ma.filled(np.ma.asarray(lc.flux.value), np.nan)
    with threadpool_limits(limits=1):
        few = qpp.analyze(t, f, params["tstart"], params["tstop"], [1, 2], workers=1)["fits"]
    with threadpool_limits(limits=max(16, os.cpu_count() or 16)):
        many = qpp.analyze(t, f, params["tstart"], params["tstop"], [1, 2], workers=1)["fits"]
    assert json.dumps(few) == json.dumps(many)  # byte-identical, not just close


def test_every_fit_runs_with_one_thread_of_the_linear_algebra_library_and_gives_it_back(monkeypatch):
    from afino import afino_main_analysis3 as analysis

    inside = []
    real = analysis.main_analysis

    @functools.wraps(real)
    def spy(*args, **kwargs):
        inside.append(_thread_counts())
        return real(*args, **kwargs)

    monkeypatch.setattr(analysis, "main_analysis", spy)
    before = _thread_counts()
    t, f, start, stop = _oscillating_arrays()
    result = qpp.analyze(t, f, start, stop, [1], workers=1)
    assert len(inside) == 3 * 4 and inside[0]  # every main_analysis call, and some pool was loaded
    assert all(count == 1 for counts in inside for _, count in counts)
    assert _thread_counts() == before  # the limit ends with the fit: nothing else runs with it
    # The pool path: each fit records the pools in effect inside it, in its own process.
    parallel = qpp.analyze(t, f, start, stop, [1], workers=2)
    for fits in (result["raw_fits"], parallel["raw_fits"]):
        recorded = [pool for window in fits for fit in window for pool in fit["thread_pools"]]
        assert recorded and all(pool["num_threads"] == 1 for pool in recorded)
        assert all("/" not in json.dumps(pool) for pool in recorded)  # library names, never file paths


def test_detection_after_a_qpp_fit_in_the_same_process_keeps_its_threads(isolated_home, tmp_path, monkeypatch):
    # The baseline is set here, not taken from the machine: the pools get 2 threads (any CI
    # runner allows that, and OPENBLAS_NUM_THREADS does not cap a later explicit setting), so a
    # leaked 1-thread limit would show as a change.
    from altaipony.flarelc import FlareLightCurve
    from threadpoolctl import threadpool_limits

    t, f, start, stop = _oscillating_arrays()
    seen = []
    real_find = FlareLightCurve.find_flares

    def find_flares(self, *args, **kwargs):
        seen.append(_thread_counts())
        return real_find(self, *args, **kwargs)

    monkeypatch.setattr(FlareLightCurve, "find_flares", find_flares)
    monkeypatch.setattr(flares, "MAX_CLOSEUPS", 0)
    _archive(monkeypatch, 20, OSCILLATION)
    with threadpool_limits(limits=2):
        before = _thread_counts()
        assert before and all(count == 2 for _, count in before)
        qpp.analyze(t, f, start, stop, [1], workers=1)
        _detect(20, SECTOR + 1, tmp_path)
    assert seen and all(counts == before for counts in seen)


def test_afino_gets_the_flux_exactly_as_read_in_the_serial_and_the_pool_path(templates, monkeypatch):
    # The raw flux enters AFINO at AfinoSeries. The serial path is watched there directly; the
    # pool path runs in other processes, where each fit records the dtype and the sha256 of the
    # bytes at that same point. Both must be the file's big-endian 32-bit PDCSAP_FLUX bytes.
    from afino import afino_series

    params = templates["oscillating"]["prepared"]["params"]
    path = templates["oscillating"]["home"] / params["data_file"]
    lc, _ = afino.read(path)
    t = np.asarray(lc.time.value, dtype=float)
    f = np.ma.filled(np.ma.asarray(lc.flux.value), np.nan)
    with fits.open(path) as hdul:
        file_time, file_flux = np.array(hdul[1].data["TIME"]), np.array(hdul[1].data["PDCSAP_FLUX"])
    assert file_flux.dtype.str == ">f4"
    entering = []
    real = afino_series.AfinoSeries

    class Series(real):
        def __init__(self, time, data, *args, **kwargs):
            # Only the raw flux handed over by flare-mcp; prep_series builds its own series too.
            if sys._getframe(1).f_globals.get("__name__") == afino.__name__:
                entering.append((data.dtype.str, data.tobytes()))
            super().__init__(time, data, *args, **kwargs)

    monkeypatch.setattr(afino_series, "AfinoSeries", Series)
    serial = qpp.analyze(t, f, params["tstart"], params["tstop"], [1], workers=1)
    pooled = qpp.analyze(t, f, params["tstart"], params["tstop"], [1], workers=2)
    assert len(entering) == 4  # the serial path's fits; the pool's ran in other processes
    for k, window in enumerate(serial["windows"]):
        inside = (file_time >= window["start_btjd"] - 1 / DAY) & (file_time <= window["end_btjd"] + 1 / DAY)
        expected = file_flux[inside].tobytes()
        assert entering[k] == (">f4", expected)
        for result in (serial, pooled):
            assert result["raw_fits"][k][0]["flux_in"] == {"dtype": ">f4", "sha256": hashlib.sha256(expected).hexdigest()}
    assert json.dumps(serial["fits"]) == json.dumps(pooled["fits"])  # and the fits are byte-identical


@pytest.mark.parametrize("fails_at", ["prep_series", "first model"])
def test_the_provenance_lists_only_the_calls_the_fits_made(templates, isolated_home, tmp_path, monkeypatch, fails_at):
    from afino import afino_main_analysis3 as analysis
    from afino import afino_series

    from flare_mcp import server

    entry = copy_of(templates, "oscillating", isolated_home)
    if fails_at == "prep_series":
        def broken(*args, **kwargs):
            raise ValueError("cannot prepare")
        monkeypatch.setattr(afino_series, "prep_series", broken)
    else:
        real = analysis.main_analysis

        def broken(*args, **kwargs):
            if kwargs.get("model") == "pow_const":
                raise ValueError("cannot fit")
            return real(*args, **kwargs)
        monkeypatch.setattr(analysis, "main_analysis", broken)
    _, result = _test_qpp(entry["run_id"], tmp_path, seeds=1)
    steps = {s["call"]: s for s in result["provenance"]["steps"]}
    assert {"threadpoolctl.threadpool_limits", "afino.afino_series.AfinoSeries",
            "afino.afino_series.prep_series"} <= set(steps)
    text = server._qpp_text(server._qpp_compact(result, None))
    if fails_at == "prep_series":
        assert "numpy.random.seed" not in steps and "afino.afino_main_analysis3.main_analysis" not in steps
        assert "No fit reached AFINO's main_analysis" in text
    else:
        assert "numpy.random.seed" in steps
        assert steps["afino.afino_main_analysis3.main_analysis"]["arguments"] == {"model": ["pow_const"]}
        assert "some fits failed" in text
    assert "AFINO fits every usable window" not in text


def test_insufficient_data_is_decided_before_any_fit(monkeypatch):
    from afino import afino_main_analysis3 as analysis

    calls = []
    real = analysis.main_analysis

    @functools.wraps(real)
    def spy(*args, **kwargs):
        calls.append(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(analysis, "main_analysis", spy)
    t, f, start, _ = _oscillating_arrays()
    short = qpp.analyze(t, f, start, t[103], [1, 2], workers=1)  # 4 cadences: every window < 13
    assert short["verdict"] == procedure.INSUFFICIENT
    assert {w["reason"] for w in short["windows"]} == {"fewer than 13 cadences"}
    keep = np.ones(t.size, bool)
    keep[105] = False  # one missing cadence right after the start: in every window
    gappy = qpp.analyze(t[keep], f[keep], start, t[160], [1], workers=1)
    assert gappy["verdict"] == procedure.INSUFFICIENT
    assert {w["reason"] for w in gappy["windows"]} == {"missing cadences"}
    assert calls == []  # AFINO was never called


def test_afinos_fit_probability_reaches_the_result_unchanged(monkeypatch):
    from afino import afino_main_analysis3 as analysis

    returned = []
    real = analysis.main_analysis

    @functools.wraps(real)
    def spy(*args, **kwargs):
        result = real(*args, **kwargs)
        returned.append((kwargs["model"], result["probability"]))
        return result

    monkeypatch.setattr(analysis, "main_analysis", spy)
    t, f, start, _ = _oscillating_arrays()
    result = qpp.analyze(t, f, start, t[140], [1], workers=1)
    names = {"pow_const": "probability_m0", "pow_const_gauss": "probability_m1", "bpow_const": "probability_m2"}
    reported = [(model, fit[column]) for fit in result["fits"] for model, column in names.items()]
    assert len(returned) == 3 * 4 and sorted(reported) == sorted((m, float(p)) for m, p in returned)
    assert all(0.0 <= p <= 1.0 for _, p in reported)  # AFINO's gammaincc: a probability
    for window in result["windows"]:
        own = [fit["probability_m1"] for fit in result["fits"] if fit["tau"] == window["tau"]]
        assert (window["probability_m1_min"], window["probability_m1_max"]) == (min(own), max(own))


def test_only_the_unusable_windows_are_left_out():
    t, f, start, _ = _oscillating_arrays()
    keep = np.ones(t.size, bool)
    keep[150] = False  # after the end of window 0 (cadence 140), inside windows 1 to 3
    result = qpp.analyze(t[keep], f[keep], start, t[140], [1], workers=1)
    assert [w["reason"] is None for w in result["windows"]] == [True, False, False, False]
    assert [w["seeds_fitted"] for w in result["windows"]] == [1, 0, 0, 0]
    assert result["verdict"] != procedure.INSUFFICIENT


# ---- what reaches the libraries ----


def test_the_library_calls_are_exactly_the_declared_ones(templates, isolated_home, tmp_path, monkeypatch):
    import lightkurve
    from afino import afino_main_analysis3 as analysis
    from afino import afino_series
    from altaipony.flarelc import FlareLightCurve

    entry = copy_of(templates, "oscillating", isolated_home)
    reads, wrapped, detrends, fits_called = [], [], [], []
    real_read, real_series, real_main = lightkurve.read, afino_series.AfinoSeries, analysis.main_analysis

    @functools.wraps(real_read)
    def read(*args, **kwargs):
        reads.append(kwargs)
        return real_read(*args, **kwargs)

    class Series(real_series):
        def __init__(self, time, data, *args, **kwargs):
            wrapped.append(np.array(data, copy=True))  # as given, dtype included
            super().__init__(time, data, *args, **kwargs)

    @functools.wraps(real_main)
    def main_analysis(*args, **kwargs):
        fits_called.append((len(args), kwargs))
        return real_main(*args, **kwargs)

    monkeypatch.setattr(lightkurve, "read", read)
    monkeypatch.setattr(afino_series, "AfinoSeries", Series)
    monkeypatch.setattr(analysis, "main_analysis", main_analysis)
    monkeypatch.setattr(FlareLightCurve, "detrend", lambda *a, **k: detrends.append(1))
    prepared, result = _test_qpp(entry["run_id"], tmp_path, seeds=1)  # a new id: computed afresh

    assert reads[0] == {"quality_bitmask": 175, "flux_column": "pdcsap_flux"}
    assert detrends == []  # nothing is detrended
    assert fits_called[:3] == [(1, {"model": "pow_const"}), (1, {"model": "pow_const_gauss"}),
                               (1, {"model": "bpow_const"})]
    assert len(fits_called) == 3 * 4  # 4 usable windows, 1 seed, 3 models
    # The flux handed to AFINO is the file's PDCSAP flux, unchanged in value and in dtype (32-bit
    # floats in a SPOC file), at the cadences of window 0.
    with fits.open(isolated_home / prepared["params"]["data_file"]) as hdul:
        t, raw = np.array(hdul[1].data["TIME"]), np.array(hdul[1].data["PDCSAP_FLUX"])
    w0 = result["windows"][0]
    inside = (t >= w0["start_btjd"] - 1 / DAY) & (t <= w0["end_btjd"] + 1 / DAY)
    assert raw.dtype.kind == "f" and raw.dtype.itemsize == 4
    assert wrapped[0].dtype == raw.dtype and np.array_equal(wrapped[0], raw[inside])
    steps = {s["call"]: s for s in result["provenance"]["steps"]}
    assert steps["lightkurve.read"]["arguments"] == {"quality_bitmask": 175, "flux_column": "pdcsap_flux"}
    assert steps["afino.afino_main_analysis3.main_analysis"]["defaults_in_effect"] == {
        "afino.afino_main_analysis3.main_analysis": {
            "low_frequency_cutoff": None, "overwrite_gauss_bounds": None, "overwrite_extra_gauss_bounds": None,
        }
    }


def _window_plot_raising(monkeypatch, raised):
    """Make the window plot write half a file and raise ``raised``; returns the list of its stems."""
    from flare_mcp import plots

    stems = []

    def broken(stem, **kwargs):
        stems.append(stem)
        stem.with_suffix(".pdf").write_bytes(b"half")  # as if it broke half-way
        raise raised

    monkeypatch.setattr(plots, "qpp_windows", broken)
    return stems


@pytest.mark.parametrize("make", plot_faults.MACHINE)
def test_a_plot_that_stops_on_a_full_disk_or_memory_fails_the_job_and_stores_nothing(
    templates, isolated_home, tmp_path, monkeypatch, make
):
    rid = copy_of(templates, "oscillating", isolated_home)["run_id"]
    raised = make()
    stems = _window_plot_raising(monkeypatch, raised)
    qrid = qpp.prepare(rid, 1, 1)["params"]["qpp_run_id"]  # one seed: a result the template has not stored
    with pytest.raises(type(raised)) as caught:
        _test_qpp(rid, tmp_path, seeds=1)
    assert caught.value is raised
    assert stems and stems[0].parent.name == f".build-{qrid}"
    assert not (isolated_home / "runs" / qrid).exists()
    assert not (isolated_home / "runs" / f".build-{qrid}").exists()  # the half-written figure with it
    assert qpp.find_run(isolated_home, qrid, with_failures=True) is None


@pytest.mark.parametrize("make", plot_faults.ORDINARY)
def test_a_plot_that_fails_for_another_reason_is_still_a_warning(templates, isolated_home, tmp_path, monkeypatch,
                                                                  make):
    rid = copy_of(templates, "oscillating", isolated_home)["run_id"]
    stems = _window_plot_raising(monkeypatch, make())
    prepared, result = _test_qpp(rid, tmp_path, seeds=1)
    qrid = prepared["params"]["qpp_run_id"]
    assert "These plots could not be drawn, so they are missing from the files: the window plot." in result["warnings"]
    assert qpp.find_run(isolated_home, qrid) == result
    assert not (isolated_home / "runs" / qrid / f"{stems[0].name}.pdf").exists()


def test_the_window_plot_legend_stays_above_the_panel_in_every_saved_file(tmp_path, monkeypatch):
    """Two columns of 'stationary QPP candidate' are wider than one journal column, and text is
    wider at 150 and 300 dpi than at the figure's own 100 dpi, so a legend that fits there narrowly
    can be too wide in the files."""
    from matplotlib.backends.backend_pdf import FigureCanvasPdf

    from flare_mcp import plots

    placed, rows = [], []
    real = plots._save

    def save(fig, *args, **kwargs):  # the figure as each file is saved, before it is written and closed
        canvas, dpi = fig.canvas, fig.dpi
        ax = fig.axes[0]
        for resolution in ("pdf", 150, 300):
            if resolution == "pdf":
                FigureCanvasPdf(fig)  # 72 dpi, with the PDF backend's own text widths
            else:
                fig.set_canvas(canvas)
                fig.set_dpi(resolution)
            fig.draw_without_rendering()
            legend, panel = ax.get_legend().get_window_extent(), ax.get_window_extent()
            placed.append(legend.x1 <= panel.x1 and legend.y0 >= panel.y1 and legend.y1 <= fig.bbox.y1)
        rows.append(len({round(text.get_window_extent().y0) for text in ax.get_legend().get_texts()}))
        fig.set_canvas(canvas)
        fig.set_dpi(dpi)
        return real(fig, *args, **kwargs)

    monkeypatch.setattr(plots, "_save", save)
    t = np.arange(1500.0, 1500.5, 20 / DAY)
    shape = 1.0 + 0.2 * np.exp(-np.clip(t - 1500.2, 0.0, None) / 0.01) * (t >= 1500.2)
    cases = (
        (1000.0, [procedure.CANDIDATE, procedure.CANDIDATE, procedure.MARGINAL, procedure.INCONCLUSIVE]),
        (1000.0, [procedure.INSUFFICIENT] * 4),
        # Six-digit flux ticks leave a panel only a little narrower than this legend in two columns.
        (123456.0, [procedure.INCONCLUSIVE] * 3 + [procedure.INSUFFICIENT]),
        # Two columns fit here in the PDF and at 300 dpi, but not in the 150 dpi preview.
        (1000.0, [procedure.INCONCLUSIVE, procedure.MARGINAL, procedure.MARGINAL, procedure.INSUFFICIENT]),
        (1000.0, [procedure.MARGINAL] * 4),
    )
    for level, verdicts in cases:
        windows = [{"tau": i, "start_btjd": 1500.2, "end_btjd": 1500.2 + 0.02 * 2**i, "verdict": v}
                   for i, v in enumerate(verdicts)]
        plots.qpp_windows(tmp_path / "windows", time=t, flux=level * shape, windows=windows, description="a test",
                          preview=True)
    assert placed == [True] * 3 * len(cases)
    assert rows[-1] == 3  # four short verdicts keep two columns: three rows for five entries


# ---- requests ----


def test_a_120_s_run_and_a_wrong_flare_or_seed_number_are_refused(templates, isolated_home):
    copy_of(templates, "slow", isolated_home)
    with pytest.raises(InvalidInput, match="test_qpp needs a 20 s detect_flares run"):
        qpp.prepare(templates["slow"]["run_id"], 1, None)
    shutil.rmtree(isolated_home)
    rid = copy_of(templates, "oscillating", isolated_home)["run_id"]
    with pytest.raises(InvalidInput, match="flare must be between 1 and 2 for run"):
        qpp.prepare(rid, 3, None)
    with pytest.raises(InvalidInput, match="There is no current detect_flares run"):
        qpp.prepare("0" * 16, 1, None)
    for bad in (0, -1, True, 1.0, "1"):
        with pytest.raises(InvalidInput, match="flare"):
            qpp.prepare(rid, bad, None)
    for bad in (0, 11, 2.0, True):
        with pytest.raises(InvalidInput, match="seeds"):
            qpp.prepare(rid, 1, bad)


def test_a_result_is_reused_and_changed_seeds_give_a_new_id(templates, isolated_home):
    entry = copy_of(templates, "oscillating", isolated_home)
    qrid = entry["prepared"]["params"]["qpp_run_id"]
    assert qpp.find_run(isolated_home, qrid) == entry["result"]
    again = qpp.prepare(entry["run_id"], 1, 2)
    assert (again["params"]["qpp_run_id"], again["job_id"]) == (qrid, entry["prepared"]["job_id"])
    assert qpp.prepare(entry["run_id"], 1, 3)["params"]["qpp_run_id"] != qrid
    assert qpp.prepare(entry["run_id"], 1, None)["params"]["seeds"] == [1, 2, 3, 4, 5]  # the default


def test_the_flare_number_picks_its_own_row_of_the_flare_table(templates, isolated_home):
    entry = copy_of(templates, "oscillating", isolated_home)
    with open(store.run_dir(isolated_home, entry["run_id"]) / "flares.csv", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    params = qpp.prepare(entry["run_id"], 2, 1)["params"]
    assert (params["tstart"], params["tstop"]) == (float(rows[1]["tstart"]), float(rows[1]["tstop"]))
    assert params["tstart"] != float(rows[0]["tstart"])


def test_a_changed_data_file_stops_reuse_and_the_job(templates, isolated_home, tmp_path):
    entry = copy_of(templates, "oscillating", isolated_home)
    params = entry["prepared"]["params"]
    data = isolated_home / params["data_file"]
    data.write_bytes(data.read_bytes() + b"re-released")
    assert qpp.find_run(isolated_home, params["qpp_run_id"]) is None
    with pytest.raises(TaskError) as caught:
        qpp.run(params, tmp_path)  # the detection run is no longer current either
    assert caught.value.code == "data_changed"
    with pytest.raises(qpp.DataChanged, match="changed or is gone.*Call detect_flares again, then test_qpp"):
        qpp.prepare(entry["run_id"], 1, 2)


def test_a_detection_run_that_is_gone_says_to_run_detect_flares_again(templates, isolated_home, tmp_path):
    entry = copy_of(templates, "oscillating", isolated_home)
    shutil.rmtree(store.run_dir(isolated_home, entry["run_id"]))
    with pytest.raises(TaskError) as caught:
        qpp.run(entry["prepared"]["params"], tmp_path)
    assert caught.value.code == "run_gone"
    with pytest.raises(qpp.RunGone, match="Call detect_flares again, then test_qpp"):
        qpp.prepare(entry["run_id"], 1, 2)


def test_a_detection_run_made_with_other_library_versions_is_refused(templates, isolated_home, monkeypatch):
    from flare_mcp import provenance

    entry = copy_of(templates, "oscillating", isolated_home)
    installed = provenance.library_versions()
    monkeypatch.setattr(provenance, "library_versions", lambda: {**installed, "numpy": {"version": "0.0.1"}})
    with pytest.raises(qpp.RunGone, match="other library versions.*Call detect_flares again"):
        qpp.prepare(entry["run_id"], 1, 2)
    with pytest.raises(TaskError) as caught:
        qpp.checked_params(entry["prepared"]["params"], isolated_home)
    assert caught.value.code == "run_gone"


def _job_folder_files(folder):
    return sorted(p.name for p in folder.iterdir()) if folder.is_dir() else []


def test_the_worker_checks_and_reads_its_own_snapshot_when_the_shared_file_is_replaced(
    templates, isolated_home, tmp_path, monkeypatch
):
    # Right after the real snapshot is taken, another job replaces the shared file by a new file
    # (a new inode) with other bytes. The task must checksum and read its snapshot, which still
    # holds the recorded bytes, so it succeeds; checking or reading the shared path would fail.
    entry = copy_of(templates, "oscillating", isolated_home)
    params = qpp.prepare(entry["run_id"], 1, 1)["params"]  # a new id: computed afresh
    real_snapshot, real_sha, real_read = store.snapshot_existing, store.sha256_file, afino.read
    snapshots, hashed, read = [], [], []

    def replaced_afterwards(final, folder):
        mine = real_snapshot(final, folder)
        snapshots.append(mine)
        fresh = final.parent / "fresh"
        fresh.write_bytes(final.read_bytes() + b"re-released")
        os.replace(fresh, final)
        assert os.stat(mine).st_ino != os.stat(final).st_ino and mine.read_bytes() != final.read_bytes()
        return mine

    monkeypatch.setattr(store, "snapshot_existing", replaced_afterwards)
    monkeypatch.setattr(store, "sha256_file", lambda path: hashed.append(path) or real_sha(path))
    monkeypatch.setattr(afino, "read", lambda path: read.append(path) or real_read(path))
    job = tmp_path / "job"
    job.mkdir()
    result = qpp.run(params, job)
    assert result["verdict"] in procedure.VERDICTS
    assert hashed[-1] == snapshots[0] and read == [snapshots[0]]  # its own snapshot, checked and read
    assert _job_folder_files(job) == []


def test_a_shared_file_changed_before_the_snapshot_is_refused(templates, isolated_home, tmp_path, monkeypatch):
    # checked_params finds the shared data file intact; another job then changes it before the
    # snapshot is taken. The check on the snapshot catches it, and the snapshot is removed.
    entry = copy_of(templates, "oscillating", isolated_home)
    params = qpp.prepare(entry["run_id"], 1, 1)["params"]  # a new id: computed afresh
    real_snapshot = store.snapshot_existing

    def replaced_meanwhile(final, folder):
        final.write_bytes(final.read_bytes() + b"re-released")
        return real_snapshot(final, folder)

    monkeypatch.setattr(store, "snapshot_existing", replaced_meanwhile)
    job = tmp_path / "job"
    job.mkdir()
    with pytest.raises(TaskError) as caught:
        qpp.run(params, job)
    assert (caught.value.code, caught.value.stage) == ("data_changed", "read run")
    assert _job_folder_files(job) == []  # the private link is gone


def test_a_data_file_gone_before_the_snapshot_is_never_fetched_again(templates, isolated_home, tmp_path, monkeypatch):
    entry = copy_of(templates, "oscillating", isolated_home)
    params = qpp.prepare(entry["run_id"], 1, 1)["params"]
    real_snapshot = store.snapshot_existing

    def removed_meanwhile(final, folder):
        final.unlink()  # another job removed the shared file after checked_params looked
        return real_snapshot(final, folder)

    monkeypatch.setattr(store, "snapshot_existing", removed_meanwhile)
    monkeypatch.setattr(flares, "_download", lambda *a, **k: pytest.fail("test_qpp must never download"))
    job = tmp_path / "job"
    job.mkdir()
    with pytest.raises(TaskError) as caught:
        qpp.run(params, job)
    assert (caught.value.code, caught.value.stage) == ("data_changed", "read run")
    assert _job_folder_files(job) == [] and not (isolated_home / params["data_file"]).exists()


def test_a_job_folder_problem_is_reported_as_one_and_not_as_a_changed_data_file(
    templates, isolated_home, tmp_path, monkeypatch
):
    # Only a missing shared data file means data_changed. A missing job folder, or any other
    # OSError of the snapshot, reaches the worker as an OSError, which the worker records as the
    # data-folder error (tests/test_executor.py covers that mapping).
    entry = copy_of(templates, "oscillating", isolated_home)
    params = qpp.prepare(entry["run_id"], 1, 1)["params"]
    assert (isolated_home / params["data_file"]).is_file()  # the data file itself is there
    with pytest.raises(OSError) as caught:
        qpp.run(params, tmp_path / "no such job folder")
    assert not isinstance(caught.value, TaskError)

    def unwritable(final, folder):
        raise PermissionError("the job folder cannot be written")

    monkeypatch.setattr(store, "snapshot_existing", unwritable)
    job = tmp_path / "job"
    job.mkdir()
    with pytest.raises(PermissionError):
        qpp.run(params, job)


def test_the_private_data_file_is_removed_after_a_failure_and_after_success(templates, isolated_home, tmp_path,
                                                                            monkeypatch):
    entry = copy_of(templates, "oscillating", isolated_home)
    params = qpp.prepare(entry["run_id"], 1, 1)["params"]
    job = tmp_path / "job"
    job.mkdir()

    def broken_read(path):
        assert path.parent == job and path.is_file()  # the snapshot, in the job folder
        raise TaskError("library_failed", "lightkurve.read", "ValueError")

    real_read = afino.read
    monkeypatch.setattr(afino, "read", broken_read)
    with pytest.raises(TaskError):
        qpp.run(params, job)
    assert _job_folder_files(job) == []
    monkeypatch.setattr(afino, "read", real_read)
    result = qpp.run(params, job)
    assert result["verdict"] in procedure.VERDICTS and _job_folder_files(job) == []


def test_a_lower_seed_maximum_limits_new_requests_but_not_stored_jobs(templates, isolated_home, monkeypatch):
    entry = copy_of(templates, "oscillating", isolated_home)
    params = entry["prepared"]["params"]  # 2 seeds
    monkeypatch.setenv("FLARE_MCP_QPP_SEEDS_DEFAULT", "1")
    monkeypatch.setenv("FLARE_MCP_QPP_SEEDS_MAX", "1")
    with pytest.raises(InvalidInput, match="seeds must be between 1 and 1"):
        qpp.prepare(entry["run_id"], 1, 2)
    assert qpp.checked_params(params, isolated_home) == params
    with pytest.raises(TaskError):  # the hard range of the setting still holds
        qpp.checked_params({**params, "seeds": list(range(1, 102))}, isolated_home)


def test_a_failed_fit_keeps_only_its_class_name_and_its_result_is_not_reused(
    templates, isolated_home, tmp_path, monkeypatch
):
    from flare_mcp import server

    entry = copy_of(templates, "oscillating", isolated_home)
    real, calls = afino.fit, []

    def failing(times_s, flux, seed, **kwargs):
        calls.append(seed)
        raise ValueError("could not read /home/someone/private/file.fits")

    monkeypatch.setattr(afino, "fit", failing)
    prepared, result = _test_qpp(entry["run_id"], tmp_path, seeds=1)
    qrid = prepared["params"]["qpp_run_id"]
    assert len(calls) == 4 and {f["error"] for f in result["fits"]} == {"ValueError"}
    assert all(w["failures"] == ["ValueError"] for w in result["windows"])
    folder = isolated_home / "runs" / qrid
    compact = server._qpp_compact(result, None)
    for text in (json.dumps(result), (folder / "qpp_fits.csv").read_text(),
                 (folder / "provenance.json").read_text(), (folder / "result.json").read_text(),
                 server._qpp_text(compact), json.dumps(compact)):
        assert "someone" not in text and "could not read" not in text
    # Shown to the job that made it, never reused: the same request computes it again.
    assert qpp.find_run(isolated_home, qrid, with_failures=True) == result
    assert qpp.find_run(isolated_home, qrid) is None
    job = isolated_home / "jobs" / prepared["job_id"]
    job.mkdir(parents=True)
    (job / "params.json").write_text(json.dumps({"task": qpp.TASK, "params": prepared["params"], "time_limit_s": 3600}))
    me = os.getpid()
    running = {"state": "running", "pid": me, "proc_start": executor.process_start(me), "started_at": 1.0,
               "started_mono": time.monotonic(), "time_limit_s": 3600}
    (job / "status.json").write_text(json.dumps(running))
    view, _, shown = qpp.job_outcome(isolated_home, prepared["job_id"])
    assert (view.state, shown) == ("running", None)  # computed again: the old result is not shown meanwhile
    (job / "status.json").write_text(json.dumps({"state": "done", "finished_at": 1.0}))
    view, _, shown = qpp.job_outcome(isolated_home, prepared["job_id"])
    assert (view.state, shown) == ("done", result)  # the job that made it shows it
    # A rerun that failed, died or timed out reports that, not the older result.
    gone = subprocess.Popen([sys.executable, "-c", "pass"])
    gone.wait()  # a process id that no longer runs: the job's worker died
    for status, state in (
        ({"state": "failed", "finished_at": 1.0,
          "error": {"code": "unexpected", "stage": "verdict", "class": "MemoryError"}}, "failed"),
        ({**running, "pid": gone.pid, "proc_start": None}, "dead"),
        ({"state": "timed_out", "finished_at": 1.0, "time_limit_s": 3600, "by": "worker"}, "timed_out"),
    ):
        (job / "status.json").write_text(json.dumps(status))
        view, _, shown = qpp.job_outcome(isolated_home, prepared["job_id"])
        assert (view.state, shown) == (state, None), state
    monkeypatch.setattr(afino, "fit", real)
    _, again = _test_qpp(entry["run_id"], tmp_path, seeds=1)
    assert not qpp.has_failures(again) and qpp.find_run(isolated_home, qrid) == again


@pytest.mark.parametrize("error", [MemoryError, OSError])
def test_a_machine_or_data_folder_error_fails_the_job_instead_of_one_fit(monkeypatch, error):
    def failing(times_s, flux, seed, **kwargs):
        raise error("no room")

    monkeypatch.setattr(afino, "fit", failing)
    t, f, start, stop = _oscillating_arrays()
    with pytest.raises(error):
        qpp.analyze(t, f, start, stop, [1], workers=1)


def test_a_flare_with_no_fittable_window_records_no_afino_call(templates, isolated_home, tmp_path, monkeypatch):
    from flare_mcp import server

    entry = copy_of(templates, "oscillating", isolated_home)
    monkeypatch.setattr(procedure, "MIN_POINTS", 10**6)  # every window too short: nothing is fitted
    prepared, result = _test_qpp(entry["run_id"], tmp_path, seeds=1)
    assert result["verdict"] == procedure.INSUFFICIENT and result["fits"] == []
    calls = [s["call"] for s in result["provenance"]["steps"]]
    assert calls == ["lightkurve.read", "LightCurve.remove_nans"]
    text = server._qpp_text(server._qpp_compact(result, None))
    assert "AFINO was not called" in text and "AFINO fits" not in text
    assert not any("afino" in call.lower() for call in server._qpp_compact(result, None)["provenance"]["calls"])


def test_params_other_than_prepare_builds_never_reach_a_library(templates, isolated_home, tmp_path):
    params = copy_of(templates, "oscillating", isolated_home)["prepared"]["params"]
    for change in (
        {"tstart": params["tstart"] - 0.01},
        {"seeds": [1.0, 2.0]},
        {"seeds": [1, 7]},
        {"procedure": {**params["procedure"], "quality_bitmask": 17087}},
        {"qpp_run_id": "0" * 16},
        {"flare": 2},
        {"seeds": []},
    ):
        with pytest.raises(TaskError) as caught:
            qpp.run({**params, **change}, tmp_path)
        assert caught.value.code == "params_invalid"


# ---- the result folder and what is read back ----


def test_the_result_folder(templates):
    from matplotlib.image import imread

    entry = templates["oscillating"]
    qrid, result = entry["prepared"]["params"]["qpp_run_id"], entry["result"]
    folder = entry["home"] / "runs" / qrid
    names = sorted(f.removeprefix(f"runs/{qrid}/") for f in result["files"])
    assert names == sorted(p.name for p in folder.iterdir())
    assert {"qpp_fits.csv", "qpp_windows.pdf", "qpp_windows.png", "qpp_spectrum_window0.pdf",
            "qpp_spectrum_window0_preview.png", "provenance.json", "result.json"} <= set(names)
    assert sum(n.endswith("_preview.png") for n in names) == 1  # the reported window only
    assert max(imread(folder / "qpp_spectrum_window0_preview.png").shape[:2]) <= 1000
    lines = (folder / "qpp_fits.csv").read_text().splitlines()
    assert len(lines) == 1 + 2 * 4
    assert {"probability_m0", "probability_m1", "probability_m2"} <= set(lines[0].split(","))
    stored = json.loads((folder / "provenance.json").read_text())
    assert stored["declaration"] == procedure.DECLARATION and stored["seeds"] == [1, 2]
    assert stored["fits"] == result["fits"]
    # The thread limit is recorded: the call, and the pools as they were during the fits.
    limit = next(s for s in stored["steps"] if s["call"] == "threadpoolctl.threadpool_limits")
    assert limit["arguments"] == {"limits": 1}
    pools = stored["fit_thread_pools"]
    assert pools and all(pool["num_threads"] == 1 and pool["internal_api"] for pool in pools)
    assert "/" not in json.dumps(pools)


def test_a_damaged_result_is_never_served(templates, isolated_home):
    entry = copy_of(templates, "oscillating", isolated_home)
    good, qrid = entry["result"], entry["prepared"]["params"]["qpp_run_id"]
    assert qpp.valid_result(good, qrid)
    for change in (
        lambda r: r.update(verdict="detected"),
        lambda r: r.update(period_s=float("nan")),
        lambda r: r.update(period_s=10**400),  # JSON holds it; math.isfinite raises OverflowError on it
        lambda r: r["windows"].pop(),
        lambda r: r["declaration"].update(windows="made up"),
        lambda r: r.update(caveat=""),
        lambda r: r["files"].append("/etc/passwd"),
        lambda r: r["provenance"].update(run_id="f" * 16),
        lambda r: r.update(extra=1),
    ):
        broken = json.loads(json.dumps(good))
        change(broken)
        assert not qpp.valid_result(broken, qrid)
    (isolated_home / "runs" / qrid / "result.json").write_text(json.dumps({**good, "summary": 5}))
    assert qpp.find_run(isolated_home, qrid) is None
