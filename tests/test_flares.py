"""detect_flares on synthetic SPOC files. Only the archive search and the download are faked;
lightkurve's reader and quality mask, AltaiPony's detrending and detection, the plots and the
run folder are all real."""

import builtins
import contextlib
import copy
import csv
import errno
import functools
import getpass
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from astropy.table import Table

import plot_faults
import synthetic
from flare_mcp import derived, failures, store
from flare_mcp.detectors import altaipony
from flare_mcp.executor import TaskError
from flare_mcp.tasks import flares, observations
from flare_mcp.validation import InvalidInput

TIC, SECTOR = 5, 3
DAYS = {120: 4.0, 20: 1.5}
PEAKS = {120: ((1500.7, 40.0), (1501.6, 25.0), (1502.9, 60.0)), 20: ((1500.35, 40.0), (1500.9, 30.0))}
TWO_MINUTES = 2 / 1440
# Twelve flares, and a flux that rises over the last four cadences, so that one detection ends on
# the last cadence with its highest point there.
MANY = tuple((1500.3 + 0.3 * k, 20.0 + 5 * k) for k in range(12))
RAMP = {2876: 10.0, 2877: 20.0, 2878: 40.0, 2879: 80.0}


@pytest.fixture(autouse=True)
def one_closeup(monkeypatch):
    """One close-up per run keeps these tests fast; test_the_run_folder_files draws all five."""
    monkeypatch.setattr(flares, "MAX_CLOSEUPS", 1)


@pytest.fixture
def archive(monkeypatch):
    """A fake MAST: ``files`` maps product names to write_spoc_file arguments."""
    state = {"files": {}, "downloads": 0, "search_error": None, "download_error": None, "broken": 0}

    def search(tic_id, sector):
        if state["search_error"]:
            raise state["search_error"]
        rows = [
            {
                "author": "SPOC",
                "exptime": float(spec["cadence"]),
                "sequence_number": spec["sector"],
                "target_name": str(spec["tic"]),
                "productFilename": name,
            }
            for name, spec in state["files"].items()
            if spec["sector"] == sector
        ]
        if not rows:
            return Table(names=["author", "exptime", "sequence_number", "target_name", "productFilename"])
        return Table(rows=rows)

    def download(rows, folder):
        state["downloads"] += 1
        if state["download_error"]:
            raise state["download_error"]
        name = str(rows[0]["productFilename"])
        if state["broken"]:
            state["broken"] -= 1
            (folder / name).write_bytes(b"SIMPLE  = T truncated")
            return folder / name
        spec = dict(state["files"][name])
        spec["tic"] = spec.pop("file_tic", spec["tic"])
        return synthetic.write_spoc_file(folder / name, **spec)

    monkeypatch.setattr(flares, "_search", search)
    monkeypatch.setattr(flares, "_download", download)

    def add(cadence=120, tic=TIC, sector=SECTOR, **spec):
        spec.setdefault("days", DAYS[cadence])
        spec.setdefault("flares", PEAKS[cadence])
        name = synthetic.product_name(tic, sector, cadence)
        state["files"][name] = {"tic": tic, "sector": sector, "cadence": cadence, **spec}
        return name

    state["add"] = add
    return state


@pytest.fixture
def captured(monkeypatch):
    """The FlareLightCurve each detection returns, to compare the output with."""
    seen = []
    real = altaipony.detect

    def spy(path, parameters, expect=None):
        flc, steps = real(path, parameters, expect=expect)
        seen.append(flc)
        return flc, steps

    monkeypatch.setattr(altaipony, "detect", spy)
    return seen


def detect(tmp_path, cadence=120, n1=None, n2=None, n3=None, sector=SECTOR):
    prepared = flares.prepare(f"TIC {TIC}", sector, cadence, "altaipony", n1, n2, n3)
    folder = tmp_path / "job"
    folder.mkdir(exist_ok=True)
    return prepared, flares.run(prepared["params"], folder)


def read_csv(home, result):
    with open(home / next(f for f in result["files"] if f.endswith("flares.csv"))) as handle:
        reader = csv.reader(handle)
        return next(reader), list(reader)


@pytest.mark.parametrize("cadence", [120, 20])
def test_injected_flares_come_back(archive, isolated_home, tmp_path, cadence):
    archive["add"](cadence)
    prepared, result = detect(tmp_path, cadence)
    found = result["top_flares"]
    assert len(found) == len(PEAKS[cadence])
    for peak, _ in PEAKS[cadence]:
        hits = [r for r in found if r["tstart"] - TWO_MINUTES <= peak <= r["tstop"] + TWO_MINUTES]
        assert len(hits) == 1, peak
        assert abs(hits[0]["derived_by_flare_mcp"]["tpeak"] - peak) <= cadence / 86400
        assert hits[0]["derived_by_flare_mcp"]["peak_snr"] > 10
    assert [r["ed_rec"] for r in found] == sorted((r["ed_rec"] for r in found), reverse=True)
    assert flares.valid_result(result, prepared["params"]["run_id"])
    assert result["warnings"][0] == flares.NEIGHBOR_WARNING
    assert flares.LONG_FLARE_WARNING in result["warnings"]
    assert result["notes"] == ([altaipony.N2_NOTE] if cadence == 20 else [])


def test_the_settings_reach_the_library_calls(archive, isolated_home, tmp_path, monkeypatch):
    import lightkurve
    from altaipony.flarelc import FlareLightCurve

    calls = {}

    def spy(name, real):
        # functools.wraps keeps the real signature visible, so the defaults flare-mcp records
        # with inspect.signature are the library's own, and a call that passed those defaults
        # explicitly would show up in the recorded arguments.
        @functools.wraps(real)
        def wrapper(*args, **kwargs):
            calls.setdefault(name, []).append(kwargs)
            return real(*args, **kwargs)

        return wrapper

    monkeypatch.setattr(lightkurve, "read", spy("read", lightkurve.read))
    monkeypatch.setattr(lightkurve.LightCurve, "remove_nans", spy("remove_nans", lightkurve.LightCurve.remove_nans))
    monkeypatch.setattr(FlareLightCurve, "detrend", spy("detrend", FlareLightCurve.detrend))
    monkeypatch.setattr(FlareLightCurve, "find_flares", spy("find_flares", FlareLightCurve.find_flares))
    archive["add"](120)
    _, result = detect(tmp_path, 120, n1=4, n2=3, n3=5)
    archive["add"](20)
    _, result20 = detect(tmp_path, 20)

    masked = {"quality_bitmask": 17087, "flux_column": "pdcsap_flux"}
    unmasked = {"quality_bitmask": "none", "flux_column": "pdcsap_flux"}
    # The quality mask is an explicit integer, never the string "default"; the second read of
    # each run is the diagnostic one for the close-ups.
    assert calls["read"] == [masked, unmasked, masked, unmasked]
    assert calls["remove_nans"] == [{"column": "flux"}, {"column": "flux_err"}] * 2
    assert calls["detrend"] == [{"gp_bin_factor": 10}, {"gp_bin_factor": 10}]
    assert calls["find_flares"] == [
        {"N1": 4, "N2": 3, "N3": 5, "max_window": None, "minsep": 3},
        {"N1": 3, "N2": 2, "N3": 3, "max_window": 60, "minsep": 3},
    ]
    steps = result["provenance"]["steps"]
    assert [(s["call"], s["arguments"], s["diagnostic"]) for s in steps] == [
        ("lightkurve.read", masked, False),
        ("LightCurve.remove_nans", {"column": "flux"}, False),
        ("LightCurve.remove_nans", {"column": "flux_err"}, False),
        ("altaipony.lcio.to_flare_lightcurve", {}, False),
        ("FlareLightCurve.detrend", {"gp_bin_factor": 10}, False),
        ("FlareLightCurve.find_flares", calls["find_flares"][0], False),
        ("lightkurve.read", unmasked, True),
    ]
    assert result["provenance"]["parameters"]["clean"] == {**masked, "remove_nans": ["flux", "flux_err"]}
    assert [s["library"] for s in result20["provenance"]["steps"]] == ["lightkurve"] * 3 + ["altaipony"] * 3 + [
        "lightkurve"
    ]


def test_the_library_defaults_in_effect_are_recorded(archive, isolated_home, tmp_path):
    archive["add"](120)
    _, result = detect(tmp_path, 120)
    archive["add"](20)
    _, result20 = detect(tmp_path, 20)
    steps = {s["call"]: s["defaults_in_effect"] for s in result["provenance"]["steps"] if not s["diagnostic"]}
    assert steps["lightkurve.read"] == {"lightkurve.io.tess.read_tess_lightcurve": {"time_format": "btjd"}}
    custom = steps["FlareLightCurve.detrend"]["altaipony.detrending.custom_detrending"]
    assert custom["maxgap"] == 10 and custom["gp_optimize"] is True and "gp_bin_factor" not in custom
    find = steps["FlareLightCurve.find_flares"]
    assert find["altaipony.flarelc.FlareLightCurve.find_flares"] == {"fake": False, "maxgap": 0.09, "median_iterations": 4}
    assert find["altaipony.altai.find_flares"]["merge_sigma"] == 0.25
    assert "max_window" not in find["altaipony.altai.find_flares"]  # passed, so not a default
    assert find["altaipony.altai.find_flares_in_cont_obs_period"]["beta_window"] == 720
    find20 = next(s for s in result20["provenance"]["steps"] if s["call"] == "FlareLightCurve.find_flares")
    # With max_window set, AltaiPony works beta_window out from beta_window_days instead.
    assert "beta_window" not in find20["defaults_in_effect"]["altaipony.altai.find_flares_in_cont_obs_period"]


def test_the_quality_mask_removes_flagged_cadences(archive, isolated_home, tmp_path):
    # A two-cadence spike, as a cosmic ray or an artifact would be. Flagged as an impulsive
    # outlier (bit value 512, in the mask) it is removed; flagged with bit value 4096 (not in
    # the mask) it stays and is detected.
    spike = {2000: 60.0, 2001: 50.0}
    archive["add"](120, flares=(), spikes=spike, quality={i: 512 for i in spike})
    _, masked = detect(tmp_path, 120)
    assert masked["top_flares"] == [] and masked["flares_total"] == len(read_csv(isolated_home, masked)[1]) == 0
    assert masked["provenance"]["steps"][0]["cadences_out"] == 2880 - 2
    assert masked["warnings"] == [flares.NEIGHBOR_WARNING]

    # The same light curve as another sector's file, so it is a new download and a new run.
    archive["add"](120, sector=SECTOR + 1, flares=(), spikes=spike, quality={i: 4096 for i in spike})
    _, kept = detect(tmp_path, 120, sector=SECTOR + 1)
    assert kept["provenance"]["steps"][0]["cadences_out"] == 2880
    assert len(kept["top_flares"]) == kept["flares_total"] == len(read_csv(isolated_home, kept)[1]) == 1
    assert kept["top_flares"][0]["derived_by_flare_mcp"]["n_cadences"] <= 3
    assert any("span 3 cadences or fewer (flare 1)" in w for w in kept["warnings"])


def test_n2_cannot_be_set_where_altaipony_ignores_it():
    with pytest.raises(InvalidInput, match="n2 cannot be set at 20 s cadence. There max_window is 60"):
        flares.prepare(f"TIC {TIC}", SECTOR, 20, "altaipony", None, 3, None)
    with pytest.raises(InvalidInput, match="n2 cannot be set"):
        flares.prepare(f"TIC {TIC}", SECTOR, 20, "altaipony", None, 2, None)  # even the default value
    assert flares.prepare(f"TIC {TIC}", SECTOR, 120, "altaipony", None, 3, None)["params"]["parameters"][
        "find_flares"
    ]["N2"] == 3
    assert altaipony.effective_parameters(20)["find_flares"]["N2"] == 2  # still passed as scored


def test_the_flare_table_comes_through_complete_and_unchanged(archive, isolated_home, tmp_path, captured):
    archive["add"](120, flares=MANY, spikes=RAMP)
    _, result = detect(tmp_path, 120)
    table = captured[-1].flares
    header, rows = read_csv(isolated_home, result)
    assert header == list(table.columns) + [f"derived_{n}" for n in derived.DEFINITIONS]
    assert "total_n_valid_data_points" in header
    assert len(rows) == len(table) > 10
    for i, row in enumerate(rows):  # same order as AltaiPony's table
        for j, name in enumerate(table.columns):
            value = table[name].iloc[i]
            value = getattr(value, "value", value)
            assert float(row[j]) == float(np.asarray(value)), (i, name)  # exact, no rounding
    # At most ten in the answer; all of them in the file and in the count.
    assert len(result["top_flares"]) == flares.MAX_TOP_FLARES == 10
    assert result["flares_total"] == len(rows)
    assert [r["flare"] for r in result["top_flares"]] != sorted(r["flare"] for r in result["top_flares"])


def test_the_derived_numbers_match_an_independent_computation(archive, isolated_home, tmp_path, captured):
    archive["add"](120, flares=MANY, spikes=RAMP)
    _, result = detect(tmp_path, 120)
    flc = captured[-1]
    t = np.asarray(flc.time.value, dtype=float)
    f = np.asarray(flc.detrended_flux.value, dtype=float)
    e = np.asarray(flc.detrended_flux_err.value, dtype=float)
    m = np.asarray(getattr(flc.it_med, "value", flc.it_med), dtype=float)
    _, rows = read_csv(isolated_home, result)
    columns = list(flc.flares.columns)
    ended_on_last = False
    for row in rows:
        first, last = int(row[columns.index("istart")]), int(row[columns.index("istop")])
        span = list(range(first, last + 1))
        best = max(span, key=lambda i: f[i])
        assert float(row[-3]) == t[best]  # tpeak
        assert float(row[-2]) == max((f[i] - m[i]) / e[i] for i in span)  # peak_snr
        assert int(row[-1]) == last - first + 1  # n_cadences
        if last == len(t) - 1:
            ended_on_last = best == last
    assert ended_on_last  # a flare ends on the last cadence and peaks there


def test_a_repeated_request_reuses_the_run_and_a_change_gives_a_new_one(archive, isolated_home, tmp_path, monkeypatch):
    archive["add"](120)
    prepared, result = detect(tmp_path, 120)
    rid = prepared["params"]["run_id"]
    assert flares.find_run(isolated_home, rid) == result
    again = flares.prepare(f"TIC {TIC}", SECTOR, 120, "altaipony", None, None, None)
    assert (again["params"]["run_id"], again["job_id"]) == (rid, prepared["job_id"])
    # A default given explicitly is the same request.
    assert flares.prepare(f"TIC {TIC}", SECTOR, 120, "altaipony", 3, 2, 2)["params"]["run_id"] == rid
    # A changed threshold, cadence or library version is a new run and a new job.
    changed = flares.prepare(f"TIC {TIC}", SECTOR, 120, "altaipony", None, None, 3)
    assert changed["params"]["run_id"] != rid and changed["job_id"] != prepared["job_id"]
    assert flares.prepare(f"TIC {TIC}", SECTOR, 20, "altaipony", None, None, None)["params"]["run_id"] != rid
    real = flares.library_versions()
    upgraded = copy.deepcopy(real)
    upgraded["lightkurve"]["version"] = "9.9.9"
    monkeypatch.setattr(flares, "library_versions", lambda: upgraded)
    assert flares.prepare(f"TIC {TIC}", SECTOR, 120, "altaipony", None, None, None)["params"]["run_id"] != rid
    assert archive["downloads"] == 1


@pytest.mark.parametrize(
    ("cadence", "n1", "n2", "n3"), [(120, None, None, None), (20, None, None, None), (120, 4, 3, 5), (20, 4, None, 5)]
)
def test_build_params_gives_what_prepare_gives(isolated_home, monkeypatch, cadence, n1, n2, n3):
    parameters = altaipony.effective_parameters(cadence, n1, n2, n3)
    by_tic = flares.prepare(f"TIC {TIC}", SECTOR, cadence, "altaipony", n1, n2, n3)
    assert flares.build_params(TIC, SECTOR, cadence, parameters) == by_tic
    monkeypatch.setattr(observations, "resolve_tic", lambda name: TIC)
    by_name = flares.prepare("AU Mic", SECTOR, cadence, "altaipony", n1, n2, n3)
    assert flares.build_params(TIC, SECTOR, cadence, parameters, target_name="AU Mic") == by_name
    assert by_name["params"]["target_name"] == "AU Mic"


def test_a_name_request_shares_the_run_but_keeps_its_own_job_and_warning(archive, isolated_home, monkeypatch):
    monkeypatch.setattr(observations, "resolve_tic", lambda name: TIC)
    by_tic = flares.prepare(f"TIC {TIC}", SECTOR, 120, "altaipony", None, None, None)
    by_name = flares.prepare("AU Mic", SECTOR, 120, "altaipony", None, None, None)
    assert by_name["params"]["run_id"] == by_tic["params"]["run_id"]
    assert by_name["job_id"] != by_tic["job_id"]
    assert flares.request_warnings(by_tic["params"]) == []
    assert flares.request_warnings(by_name["params"]) == [observations.position_match_warning("AU Mic", TIC)]


def test_a_run_is_not_reused_once_its_data_file_or_any_listed_file_is_gone(archive, isolated_home, tmp_path):
    archive["add"](120)
    prepared, result = detect(tmp_path, 120)
    rid = prepared["params"]["run_id"]
    data = isolated_home / result["provenance"]["data_file"]
    assert result["provenance"]["data_checksum"] == "sha256:" + store.sha256_file(data)
    data.write_bytes(data.read_bytes() + b"re-released")
    assert flares.find_run(isolated_home, rid) is None
    data.unlink()
    assert flares.find_run(isolated_home, rid) is None
    _, fresh = detect(tmp_path, 120)  # downloads afresh and replaces the old run under the same id
    assert archive["downloads"] == 2
    assert flares.find_run(isolated_home, rid) == fresh
    (isolated_home / next(f for f in fresh["files"] if f.endswith("overview.png"))).unlink()
    assert flares.find_run(isolated_home, rid) is None
    detect(tmp_path, 120)
    assert flares.find_run(isolated_home, rid) is not None


def test_the_run_folder_files(archive, isolated_home, tmp_path, monkeypatch):
    import matplotlib
    from matplotlib.image import imread

    monkeypatch.setattr(flares, "MAX_CLOSEUPS", 5)
    # As a user's matplotlibrc could set it: the figures must still come out at their own size.
    monkeypatch.setitem(matplotlib.rcParams, "savefig.bbox", "tight")
    archive["add"](120)
    prepared, result = detect(tmp_path, 120)
    rid = prepared["params"]["run_id"]
    names = [f.removeprefix(f"runs/{rid}/") for f in result["files"]]
    closeups = sorted(n for n in names if n.startswith("closeup"))
    assert closeups == sorted(f"closeup_flare{r['flare']}.{ext}" for r in result["top_flares"] for ext in ("pdf", "png"))
    assert sorted(p.name for p in (isolated_home / "runs" / rid).iterdir()) == sorted(names)
    # The overview at the full A&A page width, a close-up at one column, both at 300 dpi.
    for stem, width_mm in (("overview", 180), (closeups[0].removesuffix(".pdf"), 88)):
        png = imread(isolated_home / "runs" / rid / f"{stem}.png")
        assert abs(png.shape[1] - round(width_mm / 25.4 * 300)) <= 2
        if stem == "overview":
            assert abs(png.shape[0] - round(85 / 25.4 * 300)) <= 2
        assert (png[..., :3] < 0.9).mean() > 0.01  # not blank
        pdf = (isolated_home / "runs" / rid / f"{stem}.pdf").read_bytes()
        assert pdf.startswith(b"%PDF") and len(pdf) > 10_000
        assert rid.encode() in pdf  # the run id is in the file metadata
    preview = imread(isolated_home / "runs" / rid / "overview_preview.png")
    dpi = min(150, 1000 / (180 / 25.4))  # capped so the long side, the width here, fits in 1000 px
    assert max(preview.shape[:2]) <= 1000 and abs(preview.shape[1] - round(180 / 25.4 * dpi)) <= 2
    note =(isolated_home / "runs" / rid / "flares_columns.txt").read_text()
    for definition in derived.DEFINITIONS.values():
        assert definition["expression"] in note
    stored = json.loads((isolated_home / "runs" / rid / "provenance.json").read_text())
    assert stored == result["provenance"]
    assert [p.name for p in (isolated_home / "runs").iterdir() if p.name.startswith(".") and p.name != ".locks"] == []


def _letters_and_legends(fig):
    """Each panel's letter and legend as drawn: their window extents, the letter's first."""
    fig.draw_without_rendering()
    return [(next(t for t in ax.texts if t.get_text().startswith("(")).get_window_extent(),
             ax.get_legend().get_window_extent()) for ax in fig.axes]


def test_no_legend_covers_its_panel_letter(tmp_path, monkeypatch):
    from flare_mcp import plots

    drawn, rows = [], []
    real = plots._save

    def save(fig, *args, **kwargs):  # the figure as drawn, before it is written and closed
        drawn.extend(_letters_and_legends(fig))
        # The heights of the last panel's legend entries: one height is one row.
        rows.append([round(text.get_window_extent().y0) for text in fig.axes[-1].get_legend().get_texts()])
        return real(fig, *args, **kwargs)

    monkeypatch.setattr(plots, "_save", save)
    rng = np.random.default_rng(0)
    t = np.linspace(1500.0, 1527.0, 5000)
    flux = 1000.0 + rng.normal(0.0, 5.0, t.size)
    plots.overview(tmp_path / "overview", time=t, flux=flux, model=np.full(t.size, 1000.0), detrended=flux / 1000.0,
                   median=np.ones(t.size), flares=[{"tstart": 1510.0, "tstop": 1510.1, "tpeak": 1510.02}],
                   description="a test")
    quality = np.where((t > 1510.03) & (t < 1510.04), 1024, 0)
    plots.closeup(tmp_path / "closeup", time=t, pdcsap=flux, sap=flux, background=flux / 50, quality=quality,
                  kept=quality == 0, quality_bitmask=175 | 1024, tstart=1510.0, tstop=1510.1, description="a test")
    # One column with the overview's three long labels in one panel: the legend did not fit beside the letter.
    preset = plots.JOURNALS[plots.DEFAULT_JOURNAL]
    with plots.plt.rc_context(plots._style(preset)):
        fig, ax = plots._figure(preset, 60, 1)
        ax.plot(t, flux / 1000.0, ".", label="detrended flux")
        ax.plot(t, np.ones(t.size), "--", label="iterative median")
        ax.plot([1510.02], [1.02], "v", label="flare peak")
        ax.set_ylabel("Detrended flux (relative)")
        canvas, dpi = fig.canvas, fig.dpi
        plots._label(ax, "(b)", preset, preview=False)
        assert fig.canvas is canvas and fig.dpi == dpi  # the measurement at each saved resolution is undone
        drawn.extend(_letters_and_legends(fig))
        plots.plt.close(fig)
    assert len(drawn) == 2 + 4 + 1
    for letter, legend in drawn:
        assert letter.x1 < legend.x0
    assert len(rows[0]) == 3 and len(set(rows[0])) == 1  # at the full page width, all three in one row


def test_a_user_default_file_format_does_not_stop_a_figure(tmp_path, monkeypatch):
    """matplotlib measures text with the renderer of rcParams["savefig.format"]; pgf runs LaTeX,
    which is not on the PATH here."""
    import matplotlib

    from flare_mcp import plots

    monkeypatch.setenv("PATH", str(tmp_path))
    t = np.linspace(1500.0, 1527.0, 2000)
    with matplotlib.rc_context({"savefig.format": "pgf"}):
        written = plots.overview(tmp_path / "overview", time=t, flux=np.ones(t.size), model=np.ones(t.size),
                                 detrended=np.ones(t.size), median=np.ones(t.size), flares=[], description="a test")
    assert [p.name for p in written] == ["overview.pdf", "overview.png", "overview_preview.png"]
    assert all(p.stat().st_size > 0 for p in written)


def test_a_figure_that_fails_does_not_cost_the_run(archive, isolated_home, tmp_path, monkeypatch):
    from flare_mcp import plots

    real = plots.closeup
    failing = []

    def sometimes(stem, **kwargs):
        if not failing:
            failing.append(stem.name)
            stem.with_suffix(".pdf").write_bytes(b"half")  # as if it broke half-way
            raise ValueError("/home/someone/fonts")
        return real(stem, **kwargs)

    monkeypatch.setattr(plots, "closeup", sometimes)
    archive["add"](120)
    prepared, result = detect(tmp_path, 120)
    flare = failing[0].removeprefix("closeup_flare")
    expected = f"These plots could not be drawn, so they are missing from the files: the close-up of flare {flare}."
    assert expected in result["warnings"]
    assert not any(f"closeup_flare{flare}." in f for f in result["files"])
    assert flares.find_run(isolated_home, prepared["params"]["run_id"]) == result
    assert not (isolated_home / "runs" / prepared["params"]["run_id"] / f"{failing[0]}.pdf").exists()
    assert "someone" not in json.dumps(result)


def _closeup_raising(monkeypatch, raised):
    """Make the close-up write half a file and raise ``raised``; returns the list of its stems."""
    from flare_mcp import plots

    stems = []

    def broken(stem, **kwargs):
        stems.append(stem)
        stem.with_suffix(".pdf").write_bytes(b"half")  # as if it broke half-way
        raise raised

    monkeypatch.setattr(plots, "closeup", broken)
    return stems


@pytest.mark.parametrize("make", plot_faults.MACHINE)
def test_a_figure_that_stops_on_a_full_disk_or_memory_fails_the_run_and_stores_nothing(
    archive, isolated_home, tmp_path, monkeypatch, make
):
    raised = make()
    stems = _closeup_raising(monkeypatch, raised)
    archive["add"](120)
    rid = flares.prepare(f"TIC {TIC}", SECTOR, 120, "altaipony", None, None, None)["params"]["run_id"]
    with pytest.raises(type(raised)) as caught:
        detect(tmp_path, 120)
    assert caught.value is raised
    assert stems and stems[0].parent.name == f".build-{rid}"
    assert not (isolated_home / "runs" / rid).exists()
    assert not (isolated_home / "runs" / f".build-{rid}").exists()  # the half-written figure with it
    assert flares.find_run(isolated_home, rid) is None


@pytest.mark.parametrize("make", plot_faults.ORDINARY)
def test_a_figure_that_fails_for_another_reason_is_still_a_warning(archive, isolated_home, tmp_path, monkeypatch,
                                                                    make):
    stems = _closeup_raising(monkeypatch, make())
    archive["add"](120)
    prepared, result = detect(tmp_path, 120)
    rid = prepared["params"]["run_id"]
    flare = stems[0].name.removeprefix("closeup_flare")
    expected = f"These plots could not be drawn, so they are missing from the files: the close-up of flare {flare}."
    assert expected in result["warnings"]
    assert flares.find_run(isolated_home, rid) == result
    assert not (isolated_home / "runs" / rid / f"{stems[0].name}.pdf").exists()


def test_a_figure_that_fails_while_it_is_drawn_is_closed(tmp_path, monkeypatch):
    """A long-lived worker would otherwise keep every failed figure open."""
    from flare_mcp import plots

    def broken(*args, **kwargs):
        raise ValueError("measurement")

    monkeypatch.setattr(plots, "_fits_as_saved", broken)
    open_before = plots.plt.get_fignums()
    t = np.linspace(1500.0, 1527.0, 2000)
    failed = []
    written = plots.attempt(failed, "the overview", tmp_path / "overview", lambda: plots.overview(
        tmp_path / "overview", time=t, flux=np.ones(t.size), model=np.ones(t.size), detrended=np.ones(t.size),
        median=np.ones(t.size), flares=[], description="a test"))
    assert written == [] and failed == ["the overview"]
    assert plots.plt.get_fignums() == open_before


def _pillow_error(status):
    """The OSError Pillow raises when its PNG encoder stops with ``status``, built by Pillow itself."""
    from PIL import ImageFile

    return ImageFile._get_oserror(status, encoder=True)


def test_a_png_encoder_out_of_memory_is_raised_again_like_any_failure_of_the_machine(tmp_path):
    from flare_mcp import plots

    no_memory = _pillow_error(-9)
    assert no_memory.errno is None  # so failures.machine_stop alone does not see it
    for raised in (no_memory, plot_faults._linked(RuntimeError("savefig"), "__cause__", no_memory)):
        failed = []

        def draw():
            (tmp_path / "fig.png").write_bytes(b"half")  # as if it broke half-way
            raise raised

        with pytest.raises(type(raised)) as caught:
            plots.attempt(failed, "the overview", tmp_path / "fig", draw)
        assert caught.value is raised
        assert failed == [] and not (tmp_path / "fig.png").exists()


def test_a_png_encoder_out_of_memory_inside_an_exception_group_is_raised_again(tmp_path):
    from flare_mcp import plots

    caused = plot_faults._linked(RuntimeError("savefig"), "__cause__", _pillow_error(-9))
    for raised in (ExceptionGroup("draw", [ValueError("other"), _pillow_error(-9)]),
                   ExceptionGroup("draw", [ExceptionGroup("inner", [caused])])):
        failed = []

        def draw():
            raise raised

        with pytest.raises(ExceptionGroup) as caught:
            plots.attempt(failed, "the overview", tmp_path / "fig", draw)
        assert caught.value is raised
        assert failed == []


@pytest.mark.parametrize(
    "make",
    [lambda: _pillow_error(-2), lambda: OSError("out of memory"), lambda: OSError("/home/someone/fig.png"),
     lambda: OSError(errno.EINVAL, "out of memory when writing image file")],
    ids=["another Pillow status", "another text", "a path", "with an errno"],
)
def test_another_os_error_of_a_figure_is_still_a_warning(tmp_path, make):
    from flare_mcp import plots

    failed = []

    def draw():
        raise make()

    assert plots.attempt(failed, "the overview", tmp_path / "fig", draw) == []
    assert failed == ["the overview"]


def test_an_unreadable_cached_file_is_fetched_again_once(archive, isolated_home, tmp_path):
    name = archive["add"](120)
    cached = isolated_home / "mast" / "tess" / name
    cached.parent.mkdir(parents=True)
    cached.write_bytes(b"SIMPLE  = T and then nothing")  # a truncated file left in place
    _, result = detect(tmp_path, 120)
    assert archive["downloads"] == 1
    assert len(result["top_flares"]) == 3


def test_two_jobs_repairing_one_broken_file_download_it_once(archive, isolated_home, tmp_path, monkeypatch):
    # Job B reads the broken cached file first and fails; job A then fails too, removes the
    # file and downloads a good copy; only then does B get round to removing "its" broken file.
    name = archive["add"](120)
    cached = isolated_home / "mast" / "tess" / name
    cached.parent.mkdir(parents=True)
    cached.write_bytes(b"SIMPLE  = T and then nothing")
    real = altaipony.detect
    b_failed, first_try = threading.Event(), {"A": True, "B": True}

    def staged(path, parameters, expect=None):
        who = threading.current_thread().name
        if who == "A" and first_try["A"]:
            b_failed.wait(10)
        try:
            return real(path, parameters, expect=expect)
        except altaipony.Unreadable:
            if who == "B" and first_try["B"]:
                b_failed.set()
                ends = time.monotonic() + 20
                while not (archive["downloads"] and cached.is_file()) and time.monotonic() < ends:
                    time.sleep(0.05)  # until A has repaired the file
            raise
        finally:
            first_try[who] = False

    monkeypatch.setattr(altaipony, "detect", staged)
    results, errors = {}, []

    def job(who, n1):
        try:
            prepared = flares.prepare(f"TIC {TIC}", SECTOR, 120, "altaipony", n1, None, None)
            folder = tmp_path / who
            folder.mkdir()
            results[who] = flares.run(prepared["params"], folder)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=job, args=(who, n1), name=who) for who, n1 in (("B", 3), ("A", 4))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == [] and set(results) == {"A", "B"}
    assert archive["downloads"] == 1  # B did not remove the copy A had just downloaded


def test_a_repair_between_making_sure_of_the_file_and_snapshotting_it_cannot_fail_a_job(
    archive, isolated_home, tmp_path, monkeypatch
):
    # Two jobs with different settings share one broken cached file. B has read it and failed.
    # A makes sure the file is there and lets go of the download lock; B's repair then removes
    # the file before A takes its snapshot. When those were two holds of the lock, A's snapshot
    # failed with FileNotFoundError; in one hold, A's snapshot is the broken file, which A then
    # repairs like any unreadable file. B is held after its discard until A's first snapshot
    # call has returned or raised, so B cannot repair the file first and hide the failure.
    name = archive["add"](120)
    cached = isolated_home / "mast" / "tess" / name
    cached.parent.mkdir(parents=True)
    cached.write_bytes(b"SIMPLE  = T and then nothing")
    real_detect, real_lock = altaipony.detect, store.file_lock
    real_discard, real_snapshot = store.discard_download, store.snapshot_download
    b_reading, a_let_go, b_discarded, a_snapshot_done = (threading.Event() for _ in range(4))
    b_first, timeouts = [True], []

    def wait_for(event, what):
        if not event.wait(10):
            timeouts.append(what)
            raise AssertionError(f"timed out waiting for {what}")

    def is_download_lock(path):
        return path.parent.name == ".locks" and path.name == f"{name}.lock"

    def staged(path, parameters, expect=None):
        if threading.current_thread().name == "B" and b_first[0]:
            b_first[0] = False
            b_reading.set()
            try:
                return real_detect(path, parameters, expect=expect)
            except altaipony.Unreadable:
                wait_for(a_let_go, "A to let go of the lock")  # only then does B remove the file
                raise
        return real_detect(path, parameters, expect=expect)

    @contextlib.contextmanager
    def watched_lock(path, shared=False):
        who = threading.current_thread().name
        if who == "B" and is_download_lock(path) and b_discarded.is_set():
            wait_for(a_snapshot_done, "A's snapshot")  # B's retry waits for A's snapshot
        with real_lock(path, shared):
            yield
        if who == "A" and is_download_lock(path) and not a_let_go.is_set():
            a_let_go.set()
            wait_for(b_discarded, "B's discard")  # A goes on only after B has removed the file

    def discard(final, still_unreadable):
        removed = real_discard(final, still_unreadable)
        if threading.current_thread().name == "B":
            b_discarded.set()
        return removed

    def snapshot(final, fetch, folder):
        try:
            return real_snapshot(final, fetch, folder)
        finally:
            if threading.current_thread().name == "A":
                a_snapshot_done.set()  # on success and on failure alike

    monkeypatch.setattr(altaipony, "detect", staged)
    monkeypatch.setattr(store, "file_lock", watched_lock)
    monkeypatch.setattr(store, "discard_download", discard)
    monkeypatch.setattr(store, "snapshot_download", snapshot)
    results, errors = {}, []

    def job(who, n1):
        try:
            if who == "A":
                wait_for(b_reading, "B to read the file")
            prepared = flares.prepare(f"TIC {TIC}", SECTOR, 120, "altaipony", n1, None, None)
            folder = tmp_path / who
            folder.mkdir()
            results[who] = flares.run(prepared["params"], folder)
        except Exception as exc:  # noqa: BLE001
            errors.append((who, exc))

    threads = [threading.Thread(target=job, args=(who, n1), name=who) for who, n1 in (("B", 3), ("A", 4))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert timeouts == []
    assert a_let_go.is_set() and b_discarded.is_set() and a_snapshot_done.is_set()  # it did happen
    assert errors == [] and set(results) == {"A", "B"}
    assert archive["downloads"] == 1  # one repair download, shared by both jobs
    assert all(list((tmp_path / who).iterdir()) == [] for who in ("A", "B"))


def test_a_reader_never_finds_a_current_run_missing_while_it_is_rebuilt(archive, isolated_home, tmp_path):
    archive["add"](120)
    prepared, result = detect(tmp_path, 120)
    rid = prepared["params"]["run_id"]
    snapshot = tmp_path / "snapshot"
    shutil.copytree(isolated_home / "runs" / rid, snapshot)
    script = tmp_path / "rebuild.py"
    script.write_text(
        "import shutil, sys, time\n"
        "from pathlib import Path\n"
        "from flare_mcp import store\n"
        "home, rid, snapshot = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])\n"
        "ends, count = time.monotonic() + 2, 0\n"
        "while time.monotonic() < ends:\n"
        "    with store.building_run(home, rid) as (build, _):\n"
        "        shutil.copytree(snapshot, build, dirs_exist_ok=True)\n"
        "    count += 1\n"
        "print(count)\n"
    )
    rebuilder = subprocess.Popen(
        [sys.executable, str(script), str(isolated_home), rid, str(snapshot)], stdout=subprocess.PIPE, text=True
    )
    reads = 0
    while rebuilder.poll() is None:
        assert flares.find_run(isolated_home, rid) is not None
        reads += 1
    assert int(rebuilder.communicate()[0]) > 20 and reads > 20


def test_a_file_that_stays_unreadable_fails_after_one_more_download(archive, isolated_home, tmp_path):
    archive["add"](120)
    archive["broken"] = 2
    with pytest.raises(TaskError) as caught:
        detect(tmp_path, 120)
    assert caught.value.record() == {"code": "library_failed", "stage": "lightkurve.read", "class": caught.value.cls}
    assert archive["downloads"] == 2
    assert list((tmp_path / "job").iterdir()) == []  # no private copy left after the second failure


@pytest.mark.parametrize("failure", ["detrend", "other"])
def test_a_failed_detection_leaves_no_copy_of_the_data_file_in_the_job_folder(
    archive, isolated_home, tmp_path, monkeypatch, failure
):
    # A failed job's folder must not keep its private file: where hard links are not possible it
    # is a full copy of the download.
    from altaipony.flarelc import FlareLightCurve

    name = archive["add"](120)
    real, seen = altaipony.detect, []

    def staged(path, parameters, expect=None):
        seen.append(path.is_file())
        if failure == "other":
            raise RuntimeError("an error that is not a TaskError")
        return real(path, parameters, expect=expect)

    def broken_detrend(self, *args, **kwargs):
        raise ValueError("detrending failed")

    monkeypatch.setattr(altaipony, "detect", staged)
    monkeypatch.setattr(FlareLightCurve, "detrend", broken_detrend)  # reached only in the detrend case
    with pytest.raises(TaskError if failure == "detrend" else RuntimeError) as caught:
        detect(tmp_path, 120)
    if failure == "detrend":
        assert not isinstance(caught.value, altaipony.Unreadable)
        assert caught.value.record()["stage"] == "FlareLightCurve.detrend"
    assert seen == [True]  # the private file was there while detection ran, and there was no retry
    assert list((tmp_path / "job").iterdir()) == []
    assert (isolated_home / "mast" / "tess" / name).is_file()  # the shared download stays


def test_a_successful_run_leaves_no_copy_of_the_data_file_in_the_job_folder(archive, isolated_home, tmp_path, monkeypatch):
    name = archive["add"](120)
    real, seen = altaipony.detect, []

    def spy(path, parameters, expect=None):
        seen.append(path)
        return real(path, parameters, expect=expect)

    monkeypatch.setattr(altaipony, "detect", spy)
    prepared, result = detect(tmp_path, 120)
    assert seen == [tmp_path / "job" / name]  # detection ran on the private file
    assert len(result["top_flares"]) == 3
    assert flares.find_run(isolated_home, prepared["params"]["run_id"]) == result
    assert list((tmp_path / "job").iterdir()) == []


def test_no_absolute_path_or_user_name_in_a_result(archive, isolated_home, tmp_path):
    archive["add"](120)
    _, result = detect(tmp_path, 120)
    text = json.dumps(result)
    assert str(isolated_home) not in text
    assert "/home/" not in text and "/tmp/" not in text
    assert getpass.getuser() not in text
    assert all(not f.startswith("/") for f in result["files"])


@pytest.mark.parametrize(
    ("setup", "code"),
    [
        (lambda a: a["add"](20), "no_product"),  # only a 20 s light curve exists
        (lambda a: a["add"](120, tic=TIC + 1), "no_product"),  # a neighbor's is never chosen
        (lambda a: (a["add"](120), a["files"].update({"tess2020999999999-s0003-0000000000000005-0189-s_lc.fits":
                                                       a["files"][synthetic.product_name(TIC, SECTOR, 120)]})),
         "several_products"),
        (lambda a: a["add"](120, file_tic=TIC + 1), "wrong_star"),
    ],
)
def test_clear_failures(archive, isolated_home, tmp_path, setup, code):
    setup(archive)
    with pytest.raises(TaskError) as caught:
        detect(tmp_path, 120)
    assert caught.value.code == code
    runs = isolated_home / "runs"
    assert not runs.exists() or [p.name for p in runs.iterdir() if p.name != ".locks"] == []


def _place(home, tic=TIC):
    """A complete light curve of TIC ``tic`` in the shared download folder, under the name of the
    product of TIC TIC, as an earlier download left it. Returns the file."""
    path = home / "mast" / "tess" / synthetic.product_name(TIC, SECTOR, 120)
    path.parent.mkdir(parents=True, exist_ok=True)
    return synthetic.write_spoc_file(path, tic=tic, sector=SECTOR, cadence=120, days=DAYS[120], flares=PEAKS[120])


def _disk_error_on(monkeypatch, shared):
    """Make every plain open of the shared download ``shared`` fail as a failing disk does. The
    private copy in the job folder has the same name, so the folder is compared too."""
    real = builtins.open

    def failing(file, *args, **kwargs):
        if isinstance(file, (str, os.PathLike)) and (Path(file).parent.name, Path(file).name) == ("tess", shared.name):
            raise OSError(errno.EIO, "Input/output error")
        return real(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", failing)


def test_a_wrong_star_download_is_removed_and_the_corrected_entry_is_fetched_on_the_next_call(
    archive, isolated_home, tmp_path
):
    name = archive["add"](120, file_tic=TIC + 1)
    with pytest.raises(TaskError) as caught:
        detect(tmp_path, 120)
    assert caught.value.code == "wrong_star"
    assert not (isolated_home / "mast" / "tess" / name).exists()
    assert list((tmp_path / "job").iterdir()) == []  # no private copy either
    assert archive["downloads"] == 1  # not fetched again in the same job: the archive would send the same file
    archive["add"](120)  # the archive corrects its entry, under the same product name
    _, result = detect(tmp_path, 120)
    assert archive["downloads"] == 2
    assert len(result["top_flares"]) == 3


def test_a_wrong_star_is_found_before_the_light_curve_is_detrended(archive, isolated_home, tmp_path, monkeypatch):
    from altaipony.flarelc import FlareLightCurve

    real, detrended = FlareLightCurve.detrend, []

    def spy(self, *args, **kwargs):
        detrended.append(self)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(FlareLightCurve, "detrend", spy)
    archive["add"](120, file_tic=TIC + 1)
    with pytest.raises(TaskError) as caught:
        detect(tmp_path, 120)
    assert caught.value.record() == {"code": "wrong_star", "stage": "lightkurve.read", "class": None}
    assert detrended == []


def test_a_file_whose_header_names_no_star_is_a_wrong_star(archive, isolated_home, tmp_path):
    from astropy.io import fits

    archive["add"](120)
    cached = _place(isolated_home)
    fits.delval(cached, "TICID", ext=0)
    with pytest.raises(TaskError) as caught:
        detect(tmp_path, 120)
    assert caught.value.code == "wrong_star"  # not a KeyError
    assert archive["downloads"] == 0
    assert not cached.exists()


def test_a_wrong_star_file_another_job_has_already_replaced_is_read_again_and_kept(
    archive, isolated_home, tmp_path, monkeypatch
):
    name = archive["add"](120, file_tic=TIC + 1)
    shared = isolated_home / "mast" / "tess" / name
    real, seen = altaipony.detect, []

    def replaced_meanwhile(path, parameters, expect=None):
        seen.append(path)
        if len(seen) == 1:
            # Another job puts the right file in place while this one reads its private link to the
            # wrong one. The private file is a hard link and write_spoc_file does not overwrite, so the
            # new file is written beside the shared one and renamed over it.
            fresh = synthetic.write_spoc_file(shared.with_name("fresh.fits"), tic=TIC, sector=SECTOR, cadence=120,
                                              days=DAYS[120], flares=PEAKS[120])
            os.replace(fresh, shared)
        return real(path, parameters, expect=expect)

    monkeypatch.setattr(altaipony, "detect", replaced_meanwhile)
    _, result = detect(tmp_path, 120)
    assert seen == [tmp_path / "job" / name] * 2  # the second time on a snapshot of the good file
    assert len(result["top_flares"]) == 3
    assert result["provenance"]["data_checksum"] == "sha256:" + store.sha256_file(shared)
    assert archive["downloads"] == 1  # the good file was kept, not downloaded again
    assert list((tmp_path / "job").iterdir()) == []


def test_a_replaced_wrong_star_file_that_is_gone_again_fails_with_the_first_wrong_star(
    archive, isolated_home, tmp_path, monkeypatch
):
    name = archive["add"](120, file_tic=TIC + 1)
    shared = isolated_home / "mast" / "tess" / name
    real_detect, real_snapshot, raised = altaipony.detect, store.snapshot_existing, []

    def replaced_meanwhile(path, parameters, expect=None):
        # As in the test above: another job puts the right file in place during the first read.
        fresh = synthetic.write_spoc_file(shared.with_name("fresh.fits"), tic=TIC, sector=SECTOR, cadence=120,
                                          days=DAYS[120], flares=PEAKS[120])
        os.replace(fresh, shared)
        try:
            return real_detect(path, parameters, expect=expect)
        except altaipony.WrongStar as exc:
            raised.append(exc)
            raise

    def removed_again(final, folder):
        final.unlink()  # yet another job removes it before this one takes its snapshot
        return real_snapshot(final, folder)

    monkeypatch.setattr(altaipony, "detect", replaced_meanwhile)
    monkeypatch.setattr(store, "snapshot_existing", removed_again)
    with pytest.raises(TaskError) as caught:
        detect(tmp_path, 120)
    assert len(raised) == 1 and caught.value is raised[0]  # the first pass's wrong_star, not DownloadMissing
    assert caught.value.code == "wrong_star"
    assert archive["downloads"] == 1  # the second pass never downloads
    assert not shared.exists()
    assert list((tmp_path / "job").iterdir()) == []


@pytest.mark.parametrize("cause", [MemoryError, lambda: OSError(errno.ENOMEM, "Cannot allocate memory")],
                         ids=["MemoryError", "ENOMEM"])
def test_a_wrong_star_check_that_runs_out_of_memory_keeps_the_file_and_fails_the_job(
    archive, isolated_home, tmp_path, monkeypatch, cause
):
    archive["add"](120)
    shared = _place(isolated_home, tic=TIC + 1)
    inode = shared.stat().st_ino
    real, reads, raised = altaipony._read, [], []

    def read(path, arguments):
        reads.append(path.parent.name)
        if len(reads) == 1:
            return real(path, arguments)  # the first read finds the other star
        try:
            raise cause()
        except Exception as exc:  # noqa: BLE001
            raised.append(altaipony.Unreadable(type(exc).__name__))
            raise raised[-1] from exc

    monkeypatch.setattr(altaipony, "_read", read)
    with pytest.raises(altaipony.Unreadable) as caught:
        detect(tmp_path, 120)
    assert caught.value is raised[0]  # the check's own error, not wrong_star
    assert reads == ["job", "tess"]  # the private link, then the shared file under the lock
    assert shared.stat().st_ino == inode  # kept: the machine failed, not the file
    assert archive["downloads"] == 0
    assert list((tmp_path / "job").iterdir()) == []


def test_a_disk_error_at_the_wrong_star_check_keeps_the_file_and_fails_the_job(
    archive, isolated_home, tmp_path, monkeypatch
):
    archive["add"](120)
    shared = _place(isolated_home, tic=TIC + 1)
    inode = shared.stat().st_ino
    _disk_error_on(monkeypatch, shared)
    with pytest.raises(OSError) as caught:
        detect(tmp_path, 120)
    assert caught.value.errno == errno.EIO
    assert shared.stat().st_ino == inode  # the file is kept: the disk failed, not the file
    assert archive["downloads"] == 0
    assert list((tmp_path / "job").iterdir()) == []


def test_a_disk_error_when_an_unreadable_file_is_checked_again_keeps_the_file_and_fails_the_job(
    archive, isolated_home, tmp_path, monkeypatch
):
    archive["add"](120)
    shared = _place(isolated_home)
    inode = shared.stat().st_ino

    def unreadable(path, arguments):
        raise altaipony.Unreadable("LightkurveError")  # as lightkurve reports a disk error: with no cause

    monkeypatch.setattr(altaipony, "_read", unreadable)
    _disk_error_on(monkeypatch, shared)
    with pytest.raises(OSError) as caught:
        detect(tmp_path, 120)
    assert caught.value.errno == errno.EIO
    assert shared.stat().st_ino == inode
    assert archive["downloads"] == 0
    assert list((tmp_path / "job").iterdir()) == []


@pytest.mark.parametrize("cause", [MemoryError, lambda: OSError(errno.ENOMEM, "Cannot allocate memory")],
                         ids=["MemoryError", "ENOMEM"])
@pytest.mark.parametrize("where", ["first read", "check under the lock"])
def test_a_read_that_runs_out_of_memory_keeps_the_file_and_fails_the_job(
    archive, isolated_home, tmp_path, monkeypatch, cause, where
):
    # ENOMEM with the bytes readable is astropy's memory mapping failing on a good file.
    archive["add"](120)
    shared = _place(isolated_home)
    inode = shared.stat().st_ino
    reads = []

    def read(path, arguments):
        reads.append(path.parent.name)
        if where == "check under the lock" and len(reads) == 1:
            raise altaipony.Unreadable("LightkurveError")  # an ordinary unreadable file, as far as this read goes
        try:
            raise cause()
        except Exception as exc:  # noqa: BLE001
            raise altaipony.Unreadable(type(exc).__name__) from exc

    monkeypatch.setattr(altaipony, "_read", read)
    with pytest.raises(altaipony.Unreadable) as caught:
        detect(tmp_path, 120)
    assert failures.machine_stop(caught.value)  # the read that ran out of memory
    assert reads == (["job"] if where == "first read" else ["job", "tess"])
    assert shared.stat().st_ino == inode
    assert archive["downloads"] == 0
    assert list((tmp_path / "job").iterdir()) == []


def _fits_open_out_of_memory(monkeypatch, folders):
    """Make astropy's fits.open fail with ENOMEM, as its memory mapping does, on a file in one of
    ``folders`` ("job" for the private link, "tess" for the shared download). Plain reads of the
    bytes still work. Returns the folders of every fits.open call and the errors raised."""
    from astropy.io import fits

    real, calls, raised = fits.open, [], []

    def opening(name, *args, **kwargs):
        folder = Path(os.fspath(name)).parent.name if isinstance(name, (str, os.PathLike)) else None
        calls.append(folder)
        if folder in folders:
            raised.append(OSError(errno.ENOMEM, "Cannot allocate memory"))
            raise raised[-1]
        return real(name, *args, **kwargs)

    monkeypatch.setattr(fits, "open", opening)
    return calls, raised


def test_a_file_astropy_cannot_open_for_want_of_memory_is_kept_when_checked_again(
    archive, isolated_home, tmp_path, monkeypatch
):
    # lightkurve catches the OSError of fits.open while it tells the file type and raises its own
    # error without it, so only the check under the lock can see that the machine failed.
    archive["add"](120)
    shared = _place(isolated_home)
    inode = shared.stat().st_ino
    calls, raised = _fits_open_out_of_memory(monkeypatch, {"job", "tess"})
    with pytest.raises(OSError) as caught:
        detect(tmp_path, 120)
    assert caught.value is raised[-1]  # the check's own error, not lightkurve's
    assert calls == ["job", "tess"]  # lightkurve's read of the private link, then the check
    assert shared.stat().st_ino == inode  # kept: the machine failed, not the file
    assert archive["downloads"] == 0
    assert list((tmp_path / "job").iterdir()) == []


def test_a_good_file_put_in_place_of_a_wrong_star_is_kept_when_astropy_cannot_open_it(
    archive, isolated_home, tmp_path, monkeypatch
):
    archive["add"](120)
    shared = _place(isolated_home, tic=TIC + 1)
    real, replaced = altaipony.detect, []

    def replaced_meanwhile(path, parameters, expect=None):
        # Another job puts the right file in place while this one reads its link to the wrong one.
        fresh = synthetic.write_spoc_file(shared.with_name("fresh.fits"), tic=TIC, sector=SECTOR, cadence=120,
                                          days=DAYS[120], flares=PEAKS[120])
        os.replace(fresh, shared)
        replaced.append(shared.stat().st_ino)
        return real(path, parameters, expect=expect)

    monkeypatch.setattr(altaipony, "detect", replaced_meanwhile)
    calls, raised = _fits_open_out_of_memory(monkeypatch, {"tess"})
    with pytest.raises(OSError) as caught:
        detect(tmp_path, 120)
    assert caught.value is raised[0] and len(raised) == 1  # the check under the lock, not wrong_star
    assert "job" in calls and calls[-1] == "tess"
    assert shared.stat().st_ino == replaced[0]  # the good file is kept
    assert archive["downloads"] == 0
    assert list((tmp_path / "job").iterdir()) == []


def test_archive_errors_are_told_apart_from_missing_data(archive, isolated_home, tmp_path):
    archive["add"](120)
    archive["search_error"] = ConnectionError("/home/me/.astropy said no")
    with pytest.raises(TaskError) as caught:
        detect(tmp_path, 120)
    assert caught.value.record() == {"code": "search_failed", "stage": "search", "class": "ConnectionError"}
    archive["search_error"] = None
    archive["download_error"] = TimeoutError("/home/me")
    with pytest.raises(TaskError) as caught:
        detect(tmp_path, 120)
    assert caught.value.record() == {"code": "download_failed", "stage": "download", "class": "TimeoutError"}
    assert not (isolated_home / "mast" / "tess" / synthetic.product_name(TIC, SECTOR, 120)).exists()


def test_params_other_than_prepare_builds_never_reach_a_library(archive, isolated_home, tmp_path):
    archive["add"](120)
    params = flares.prepare(f"TIC {TIC}", SECTOR, 120, "altaipony", None, None, None)["params"]
    sneaky = copy.deepcopy(params)
    sneaky["parameters"]["find_flares"]["sigma"] = 1
    other_mask = copy.deepcopy(params)
    other_mask["parameters"]["clean"]["quality_bitmask"] = "default"
    as_float = copy.deepcopy(params)
    as_float["parameters"]["find_flares"]["N1"] = 3.0
    n2_at_20 = flares.prepare(f"TIC {TIC}", SECTOR, 20, "altaipony", None, None, None)["params"]
    n2_at_20 = copy.deepcopy(n2_at_20)
    n2_at_20["parameters"]["find_flares"]["N2"] = 3
    bad_name = {**params, "target_name": "../etc"}
    for bad in (sneaky, other_mask, as_float, n2_at_20, bad_name, {**params, "run_id": "0" * 16},
                {**params, "tic_id": True}, {}):
        with pytest.raises(TaskError) as caught:
            flares.run(bad, tmp_path)
        assert caught.value.code == "params_invalid"
    assert archive["downloads"] == 0
    assert flares.checked_params(copy.deepcopy(params)) == params


def test_a_damaged_result_is_never_served(archive, isolated_home, tmp_path):
    archive["add"](120)
    prepared, good = detect(tmp_path, 120)
    rid = prepared["params"]["run_id"]

    def broken(change):
        result = copy.deepcopy(good)
        change(result)
        return result

    cases = [
        lambda r: r.update(extra=1),
        lambda r: r.pop("notes"),
        lambda r: r["top_flares"][0].update(ed_rec=float("nan")),
        lambda r: r["top_flares"][0].update(istart=-1),
        lambda r: r["top_flares"][0].pop("tstart"),
        lambda r: r["top_flares"][0].update(other=[1]),
        lambda r: r["top_flares"][0]["derived_by_flare_mcp"].update(peak_snr="high"),
        lambda r: r["files"].append("/etc/passwd"),
        lambda r: r["files"].append(f"runs/{rid}/../../x.csv"),
        lambda r: r["files"].append("runs/ffffffffffffffff/flares.csv"),
        lambda r: r["provenance"].update(run_id="f" * 16),
        lambda r: r["provenance"].update(data_checksum="md5:abc"),
        lambda r: r.update(summary="\ud800"),
        lambda r: r["warnings"].append(5),
        lambda r: r["derived_by_flare_mcp"]["peak_snr"].update(expression="made up"),
        lambda r: r.update(top_flares=r["top_flares"] * 11),
        lambda r: r.update(top_flares=r["top_flares"][:-1]),  # fewer than the count
        lambda r: r.update(flares_total=r["flares_total"] + 1),
        lambda r: r.update(flares_total=-1),
        lambda r: r.update(flares_total=float(r["flares_total"])),
        lambda r: r.update(flares_total=True),
        lambda r: r.update(flares_total=None),
        lambda r: r["provenance"]["steps"].append("read"),
        lambda r: r["provenance"]["steps"][0].pop("call"),
        lambda r: r["provenance"]["steps"][0].update(diagnostic="no"),
        lambda r: r["provenance"]["libraries"].update(numpy="2.5"),
        lambda r: r["provenance"]["libraries"]["numpy"].update(version=[1]),
    ]
    assert flares.valid_result(good, rid)
    for change in cases:
        assert not flares.valid_result(broken(change), rid)
    assert not flares.valid_result(good, "../" + rid)
    result_file = isolated_home / "runs" / rid / "result.json"
    # Valid JSON of the wrong shape, with the data file and every listed file still in place.
    result_file.write_text(json.dumps({**good, "summary": 5}))
    assert flares.find_run(isolated_home, rid) is None
    result_file.write_text('{"summary": ')
    assert flares.find_run(isolated_home, rid) is None


def test_a_run_stored_without_its_flare_count_is_computed_again(archive, isolated_home, tmp_path):
    """A run stored before results carried flares_total is out of date like any other stale run:
    no tool is given it, and the next detection replaces it."""
    archive["add"](120)
    prepared, good = detect(tmp_path, 120)
    rid = prepared["params"]["run_id"]
    assert good["flares_total"] == 3
    old = {key: value for key, value in good.items() if key != "flares_total"}
    (isolated_home / "runs" / rid / "result.json").write_text(json.dumps(old))
    assert flares.find_run(isolated_home, rid) is None
    with pytest.raises(flares.RunGone):
        flares.current_run(isolated_home, rid, "test_qpp")
    _, fresh = detect(tmp_path, 120)
    assert fresh == good and flares.find_run(isolated_home, rid) == good


def test_effective_parameters_hold_every_setting():
    assert altaipony.effective_parameters(120) == {
        "clean": {"quality_bitmask": 17087, "flux_column": "pdcsap_flux", "remove_nans": ["flux", "flux_err"]},
        "detrend": {"gp_bin_factor": 10},
        "find_flares": {"N1": 3, "N2": 2, "N3": 2, "max_window": None, "minsep": 3},
    }
    assert altaipony.effective_parameters(20, n3=4)["find_flares"] == {
        "N1": 3,
        "N2": 2,
        "N3": 4,
        "max_window": 60,
        "minsep": 3,
    }


def test_prepare_then_search_is_the_whole_detection(tmp_path):
    path = synthetic.write_spoc_file(
        tmp_path / synthetic.product_name(TIC, SECTOR, 120), tic=TIC, sector=SECTOR, cadence=120, days=DAYS[120],
        flares=PEAKS[120],
    )
    parameters = altaipony.effective_parameters(120)
    flc, steps = altaipony.detect(path, parameters)
    prepared, first = altaipony.prepare(path, parameters)
    assert prepared.detrended_flux is None  # not detrended yet
    searched, second = altaipony.search(prepared, parameters)
    assert first + second == steps
    assert [s["call"] for s in second] == ["FlareLightCurve.detrend", "FlareLightCurve.find_flares"]
    assert altaipony.flare_table(searched) == altaipony.flare_table(flc)
    assert len(searched.flares) == len(PEAKS[120])


def test_the_bitmask_is_lightkurve_2_6_default():
    # The number the scored settings used. If lightkurve changes its default again, this
    # test says so; the server keeps using 17087 either way.
    from lightkurve.utils import TessQualityFlags

    assert set(altaipony.QUALITY_BITMASK.values()) == {17087}
    assert TessQualityFlags.DEFAULT_BITMASK == 17087
