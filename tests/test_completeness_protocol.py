"""estimate_completeness through the MCP SDK's in-memory client, with real worker processes. Only
the archive search and download of the detection run are faked; lightkurve, AltaiPony and astropy
run for real. The rendered replies are also checked on hand-made results at their largest."""

import base64
import json
import os
import shutil
import sys
import time
from pathlib import Path

import pytest
from mcp import Client

from flare_mcp import completeness_procedure as procedure
from flare_mcp import executor, server
from flare_mcp.config import load_config
from flare_mcp.detectors import altaipony
from flare_mcp.provenance import build_record, library_versions
from flare_mcp.tasks import completeness, flares

FAKE_WORKER = str(Path(__file__).with_name("fake_archive_worker.py"))
REPLY_LIMIT = 6000
DETECT = {"target": "TIC 5", "sector": 11, "cadence": 120}  # 14 days with three flares in the fake archive


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def worker_home(monkeypatch, tmp_path):
    """Real worker processes whose HOME is an empty folder, to see whether anything lands there."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(server, "EXECUTOR", executor.LocalExecutor([sys.executable, FAKE_WORKER, "0"]))
    return home


async def collect(client, job_id, timeout=900):  # generous: a slow CI runner must not fail the test
    ends = time.monotonic() + timeout
    while time.monotonic() < ends:
        reply = await client.call_tool("get_job", {"job_id": job_id})
        if reply.structured_content["state"] not in ("starting", "running"):
            return reply
        time.sleep(0.5)
    raise AssertionError("job did not finish")


async def detection_run(client):
    """The run id of the detection on sector 11, collected through get_job if it answered with a job."""
    reply = await client.call_tool("detect_flares", DETECT)
    assert not reply.is_error, reply.content[0].text
    if reply.structured_content["state"] != "done":
        reply = await collect(client, reply.structured_content["job_id"])
    assert reply.structured_content["state"] == "done", reply.content[0].text
    return reply.structured_content["provenance"]["run_id"]


def _sizes(reply):
    data, text = reply.structured_content, reply.content[0].text
    return len(text), len(json.dumps(data))


@pytest.mark.anyio
async def test_estimate_completeness_answers_with_a_job_and_get_job_collects_a_compact_result(
    worker_home, isolated_home
):
    async with Client(server.mcp) as client:
        run_id = await detection_run(client)

        reply = await client.call_tool("estimate_completeness", {"run_id": run_id, "rounds": 1})
        assert not reply.is_error, reply.content[0].text  # always a background job: it answers with a job id
        job_id = reply.structured_content["job_id"]
        text = reply.content[0].text
        assert reply.structured_content["state"] in ("starting", "running")
        assert server.NO_POLLING in text and "about 1 minute, a rough estimate (1 round of detrending" in text
        assert f"get_job(job_id='{job_id}')" in text and "Calling estimate_completeness again" in text

        done = await collect(client, job_id)
        data, text = done.structured_content, done.content[0].text
        assert data["state"] == "done" and data["job_id"] == job_id, text
        assert data["counts"]["requested"] == 10 and data["counts"]["failed_rounds"] == 0
        assert len(data["table"]["rows"]) == 12  # 3 FWHM bins and 4 amplitude bins at 120 s
        assert data["table"]["fwhm_bins_min"] == [[2.0, 7.0], [7.0, 20.0], [20.0, 60.0]]
        assert data["table"]["ampl_over_scatter_bins"] == [[1.0, 2.3], [2.3, 5.0], [5.0, 10.0], [10.0, 30.0]]
        assert data["table"]["columns"] == ["fwhm_bin", "ampl_over_scatter_bin", *procedure.CELL_KEYS[4:]]
        assert data["procedure"] == procedure.short(120) and data["caveat"] == procedure.CAVEAT
        assert procedure.CAVEAT in text and text.splitlines()[0] == data["summary"]
        assert len(text) < REPLY_LIMIT and len(json.dumps(data)) < REPLY_LIMIT, _sizes(done)
        assert "defaults_in_effect" not in json.dumps(data) and "injections" not in data
        assert not any(isinstance(v, list) and len(v) > 12 for v in data.values())  # no per-flare rows
        assert data["provenance"]["base_seed"] == procedure.BASE_SEED and data["provenance"]["rounds"] == 1
        assert "Call: lightkurve.read(quality_bitmask=17087, flux_column='pdcsap_flux')" in text
        assert data["flux_level"]["unit"] == "electron / s" and data["flux_level"]["unit"] in text
        stored = completeness.find_run(isolated_home, data["provenance"]["run_id"])
        for values, cell in zip(data["table"]["rows"], stored["table"]):
            shown = dict(zip(data["table"]["columns"], values))
            assert data["table"]["fwhm_bins_min"][shown["fwhm_bin"]] == [cell["fwhm_lo_min"], cell["fwhm_hi_min"]]
            assert shown["injected"] == cell["injected"] and shown["recovered"] == cell["recovered"]
            assert shown["fraction"] == (None if cell["fraction"] is None else float(f"{cell['fraction']:.4g}"))
        image = done.content[1]
        preview = isolated_home / data["files"]["folder"] / "recovery_preview.png"
        assert image.type == "image" and base64.b64decode(image.data) == preview.read_bytes()
        print(text)  # the reply as the client sees it, for reading with -s

        again = await client.call_tool("estimate_completeness", {"run_id": run_id, "rounds": 1})
        assert again.structured_content["job_id"] is None  # the stored result
        assert again.structured_content["table"] == data["table"]
    assert str(isolated_home) not in json.dumps(data) + text
    assert not (worker_home / ".flare-mcp").exists()
    assert sorted(p.name for p in worker_home.iterdir()) == []


@pytest.mark.anyio
async def test_estimate_completeness_refusals_are_tool_errors(worker_home, isolated_home):
    async with Client(server.mcp) as client:
        for arguments, message in (
            ({"run_id": "0" * 16}, "There is no current detect_flares run with id 0000000000000000. Call "
                                   "detect_flares again, then estimate_completeness"),
            ({"run_id": "/home/someone/x"}, "looks like a file path and is not shown"),
            ({"run_id": "0" * 16, "rounds": 0}, "rounds must be between 1 and 100"),
            ({"run_id": "0" * 16, "rounds": 101}, "rounds must be between 1 and 100"),
            ({"run_id": "0" * 16, "rounds": "5"}, "rounds must be an integer, got '5'"),
            ({"run_id": "0" * 16, "rounds": True}, "rounds must be an integer, got True"),
            ({"run_id": "0" * 16, "rounds": "/home/someone"}, "looks like a file path and is not shown"),
        ):
            reply = await client.call_tool("estimate_completeness", arguments)
            assert reply.is_error and message in reply.content[0].text, reply.content[0].text
            assert "someone" not in reply.content[0].text
    assert not (isolated_home / "jobs").exists()


def _job_folder(home, job_id, task, params, status, **extra):
    folder = home / "jobs" / job_id
    folder.mkdir(parents=True)
    (folder / "params.json").write_text(json.dumps({"task": task, "params": params, "time_limit_s": 3600, **extra}))
    (folder / "status.json").write_text(json.dumps(status))
    return folder


def _failed(code, stage):
    return {"state": "failed", "finished_at": 1.0, "error": {"code": code, "stage": stage, "class": None}}


@pytest.mark.anyio
async def test_get_job_on_stopped_completeness_jobs_says_what_to_do(worker_home, isolated_home):
    async with Client(server.mcp) as client:
        run_id = await detection_run(client)
        params = completeness.prepare(run_id, 1)["params"]
        _job_folder(isolated_home, "a" * 16, completeness.TASK, params, _failed("baseline_differs", "read run"))
        _job_folder(isolated_home, "b" * 16, completeness.TASK, params, _failed("no_scatter", "injection rounds"))
        crash = {"state": "failed", "finished_at": 1.0, "error": {"code": "unexpected", "stage": "recovery table",
                                                                   "class": "ValueError"}}
        _job_folder(isolated_home, "c" * 16, completeness.TASK, params, crash)
        _job_folder(isolated_home, "d" * 16, completeness.TASK, params, {"state": "done", "finished_at": 1.0})
        for job_id, says in (("a" * 16, executor.ERROR_TEMPLATES["baseline_differs"]),
                             ("b" * 16, executor.ERROR_TEMPLATES["no_scatter"])):
            reply = await client.call_tool("get_job", {"job_id": job_id})
            text = reply.content[0].text
            assert reply.structured_content["state"] == "failed" and says in text, text
            assert "starts it again" not in text and f"jobs/{job_id}/log.txt" in text
        crashed = (await client.call_tool("get_job", {"job_id": "c" * 16})).content[0].text
        assert "Calling estimate_completeness again with the same arguments starts it again." in crashed

        # The detection run is gone: every answer about these jobs says to run detect_flares first.
        shutil.rmtree(isolated_home / "runs" / run_id)
        done = (await client.call_tool("get_job", {"job_id": "d" * 16})).content[0].text
        assert "Call detect_flares again, then estimate_completeness" in done and "computes it again" not in done
        stopped = (await client.call_tool("get_job", {"job_id": "c" * 16})).content[0].text
        assert "Call detect_flares again, then estimate_completeness" in stopped and "starts it again" not in stopped
        refused = await client.call_tool("estimate_completeness", {"run_id": run_id, "rounds": 1})
        assert refused.is_error and "Call detect_flares again, then estimate_completeness" in refused.content[0].text
        unknown = await client.call_tool("get_job", {"job_id": "e" * 16})
        assert unknown.is_error
        assert "Job ids come from detect_flares, test_qpp and estimate_completeness." in unknown.content[0].text


def test_the_run_time_is_a_rough_estimate_in_plain_words(monkeypatch):
    monkeypatch.setenv("FLARE_MCP_WORKER_PROCESSES", "8")
    one, check = server._run_time(completeness.TASK, {"rounds": 1, "cadence": 120})  # 6 s + 20 s
    assert one == ("about 1 minute, a rough estimate (1 round of detrending and search, 1 at a time, plus the run "
                   "without injections and the plot)")
    assert check == "after about 1 minute"
    many, check = server._run_time(completeness.TASK, {"rounds": 100, "cadence": 20}, 1)  # 100 x 17 s + 20 s
    assert many.startswith("about 29 minutes, a rough estimate (100 rounds of detrending and search, 1 at a time")
    assert check == "after about 29 minutes"
    # Without the parameters: the default 48 rounds, over both cadences (92 s and 224 s with 4 workers).
    unknown, check = server._run_time(completeness.TASK, None, 4)
    assert unknown.startswith("about 2 to 4 minutes, a rough estimate (48 rounds (the default) of detrending")
    assert "4 at a time" in unknown and check == "after about 2 to 4 minutes"
    assert "1 minutes" not in one + many + unknown and "1 rounds" not in one


# ---- the rendered replies at their largest, from hand-made results ----

# Exception classes for failed rounds, more than a warning names.
_CLASSES = ("LinAlgError", "FloatingPointError", "ZeroDivisionError", "NotImplementedError", "UnboundLocalError",
            "ValueError", "IndexError", "RuntimeError", "KeyError", "TypeError", "AttributeError", "OverflowError")
_STAGES = ("FlareLightCurve.find_flares", "FlareLightCurve.detrend", "injection rounds")


def _center(edges, i):
    return (edges[i] * edges[i + 1]) ** 0.5


def _slot(round_, slot, placed, error=None, cell=None, cadence=120, recovered=False, late=False):
    w_edges = procedure.FWHM_EDGES_MIN[cadence]
    columns = len(procedure.AMPL_EDGES) - 1
    w, a = divmod(cell, columns) if cell is not None else (0, 0)
    scored = cell is not None
    return {"round": round_, "slot": slot, "placed": placed, "scored": scored, "error": error,
            "fwhm_min": _center(w_edges, w), "ampl_over_scatter": _center(procedure.AMPL_EDGES, a),
            "recovered": recovered if scored else None, "detection_starts_after_peak": late if scored else None,
            "ed_inj_s": 12.3456789 * (1 + cell) if scored else None}


def _hand_made(cadence, rounds, rows, passes, figures=True, plot_failed=False):
    """A result shaped as run() writes it, from slot rows and passes, that valid_result accepts."""
    crid, detection = "c" * 16, "d" * 16
    table = procedure.tabulate(rows, cadence)
    failed = [p for p in passes if p["error"] is not None]
    placed = sum(1 for r in rows if r["placed"])
    counts = {"requested": len(rows), "placed": placed, "unplaced": len(rows) - placed,
              "scored": sum(1 for r in rows if r["scored"]),
              "recovered": sum(1 for r in rows if r["scored"] and r["recovered"]), "failed_rounds": len(failed)}
    warnings = completeness._warnings(rows, passes, table, counts)
    if plot_failed:
        warnings.append("These plots could not be drawn, so they are missing from the files: the recovery plot.")
    parameters = altaipony.effective_parameters(cadence)
    steps = [
        {"call": "lightkurve.read", "arguments": {"quality_bitmask": 17087, "flux_column": "pdcsap_flux"}},
        {"call": "LightCurve.remove_nans", "arguments": {"column": "flux"}},
        {"call": "LightCurve.remove_nans", "arguments": {"column": "flux_err"}},
        {"call": "altaipony.lcio.to_flare_lightcurve", "arguments": {}},
        {"call": "FlareLightCurve.detrend", "arguments": parameters["detrend"]},
        {"call": "FlareLightCurve.find_flares", "arguments": parameters["find_flares"]},
        *altaipony.injection_steps({altaipony.THREAD_LIMIT, altaipony.CLIPPED_STATS, altaipony.FLARE_MODEL,
                                    altaipony.TEMPLATE_ED, altaipony.MATCH_FLARES}),
    ]
    provenance = build_record(tic_id=441420236, mission=flares.MISSION, sector=27, cadence=cadence,
                              parameters={"detection": parameters, "procedure": procedure.procedure(cadence)},
                              libraries=library_versions())
    provenance.update({
        "run_id": crid, "detection_run_id": detection, "rounds": rounds,
        "data_file": "mast/tess/tess2020186164531-s0027-0000000441420236-0189-a_fast-lc.fits",
        "data_checksum": "sha256:" + "f" * 64, "steps": steps,
        "pass_thread_pools": [{"internal_api": "openblas", "num_threads": 1, "version": "0.3.27"}],
        "failed_rounds": {"count": len(failed), "listed": [
            {"round": p["round"], "seed": procedure.BASE_SEED + p["round"], **p["error"]}
            for p in failed[:completeness.FAILED_LISTED]]},
        "flux_level": {"value": 123456.789012, "unit": "electron / s"},
        "declaration": procedure.declaration(cadence),
    })
    names = ["injections.csv", "recovery.csv", *(["recovery.pdf", "recovery.png", "recovery_preview.png"]
                                                  if figures else []), "provenance.json", "result.json"]
    result = {
        "summary": (
            f"estimate_completeness on detect_flares run {detection} (TIC 441420236, sector 27, {cadence} s): "
            f"{rounds} rounds, {counts['placed']} of {counts['requested']} synthetic flares placed and "
            f"{counts['scored']} scored. The table gives the fraction recovered by FWHM and amplitude over scatter. "
            f"Run id {crid}."
        ),
        "counts": counts, "scatter": 0.000123456789012, "flux_level": 123456.789012,
        "excluded_cadence_share": 0.0123456789, "table": table, "declaration": procedure.declaration(cadence),
        "caveat": procedure.CAVEAT, "warnings": warnings, "files": [f"runs/{crid}/{n}" for n in names],
        "provenance": provenance,
    }
    assert completeness.valid_result(result, crid)
    return result


def _render(result):
    reply = server._completeness_compact(result, "e" * 16)
    return reply, server._completeness_text(reply)


def _check_sizes(reply, text):
    sizes = (len(text), len(json.dumps(reply)))
    assert max(sizes) < REPLY_LIMIT, sizes
    assert "defaults_in_effect" not in json.dumps(reply)
    return sizes


def test_the_largest_reply_stays_small():
    """A full 16-cell table at 20 s, every cell with a late start, and every warning that can come
    together at its display cap: unplaced flares and failed rounds in more than ten rounds, more
    than ten kinds of failure, more than ten thin cells and a figure that failed. The rounds are
    the hard maximum of the setting, for the longest numbers."""
    cadence, rounds = 20, 10000
    rows, passes = [], []
    for r in range(rounds):
        if r < 16:  # one round per cell: 9 scored flares (a thin cell), some recovered, some late misses
            rows += [_slot(r, s, True, cell=r, cadence=cadence, recovered=s < r % 9, late=s == 8) for s in range(9)]
            passes.append({"round": r, "error": None})
        else:
            kind = (r - 16) % len(_CLASSES)
            error = {"stage": _STAGES[kind % len(_STAGES)], "class": _CLASSES[kind]}
            rows += [_slot(r, s, True, error=f"{error['stage']}:{error['class']}") for s in range(9)]
            passes.append({"round": r, "error": error})
        rows.append(_slot(r, 9, False))  # one unplaced flare in every round
    result = _hand_made(cadence, rounds, rows, passes, figures=False, plot_failed=True)
    assert len(result["table"]) == 16 and all(cell["detection_starts_after_peak"] for cell in result["table"])
    assert len(result["warnings"]) == 5 and sum(" more" in w for w in result["warnings"]) == 3
    reply, text = _render(result)
    print("largest", _check_sizes(reply, text))
    assert len(reply["table"]["rows"]) == 16
    assert text.splitlines()[2] == "FWHM 0.333-2 min: 0.00 (0/9), 0.11 (1/9), 0.22 (2/9), 0.33 (3/9)"
    assert ("in the same bins: FWHM 0.333-2 min: 1, 1, 1, 1; FWHM 2-7 min: 1, 1, 1, 1; FWHM 7-20 min: 1, 1, 1, 1; "
            "FWHM 20-60 min: 1, 1, 1, 1.") in text
    assert all(f"Warning: {w}" in text for w in result["warnings"])
    # Only the calls given arguments; provenance.json has every call.
    assert reply["provenance"]["calls"] == [
        "lightkurve.read(quality_bitmask=17087, flux_column='pdcsap_flux')", "LightCurve.remove_nans(column='flux')",
        "LightCurve.remove_nans(column='flux_err')", "FlareLightCurve.detrend(gp_bin_factor=10)",
        "FlareLightCurve.find_flares(N1=3, N2=2, N3=3, max_window=60, minsep=3)",
        "threadpoolctl.threadpool_limits(limits=1)", "altaipony.fakeflares.flare_model(model='mendoza2022')",
    ]
    table = reply["table"]
    assert table["fwhm_bins_min"] == [[0.3333, 2.0], [2.0, 7.0], [7.0, 20.0], [20.0, 60.0]]
    for values, cell in zip(table["rows"], result["table"]):
        shown = dict(zip(table["columns"], values))
        for key in ("fraction", "fraction_low", "fraction_high", "ed_inj_median_s"):
            assert shown[key] == float(f"{cell[key]:.4g}")
        assert shown["injected"] == cell["injected"] and shown["detection_starts_after_peak"] == 1
        assert table["ampl_over_scatter_bins"][shown["ampl_over_scatter_bin"]] == [cell["ampl_over_scatter_lo"],
                                                                                   cell["ampl_over_scatter_hi"]]


def test_an_all_empty_table_shows_every_cell_as_empty():
    rounds = 48
    rows, passes = [], []
    for r in range(rounds):  # every round failed: nothing is scored
        error = {"stage": "FlareLightCurve.detrend", "class": "ValueError"}
        rows += [_slot(r, s, True, error="FlareLightCurve.detrend:ValueError") for s in range(10)]
        passes.append({"round": r, "error": error})
    result = _hand_made(120, rounds, rows, passes)
    reply, text = _render(result)
    print("empty", _check_sizes(reply, text))
    assert text.count("- (0/0)") == 12 and "Misses with a detection" not in text
    columns = reply["table"]["columns"]
    rounded = [columns.index(c) for c in ("fraction", "fraction_low", "fraction_high", "ed_inj_median_s")]
    assert all(row[i] is None for row in reply["table"]["rows"] for i in rounded)
    assert "Warning: No synthetic flare was scored, so every cell of the table is empty." in text


@pytest.mark.anyio
async def test_a_result_without_figures_is_shown_without_an_image(isolated_home):
    rows = [_slot(0, s, True, cell=s % 12, recovered=s % 2 == 0) for s in range(10)]
    result = _hand_made(120, 1, rows, [{"round": 0, "error": None}], figures=False, plot_failed=True)
    shown = await server._finished_completeness(load_config(), result, None)
    reply, text = shown.structured_content, shown.content[0].text
    print("no figures", _check_sizes(reply, text))
    assert [c.type for c in shown.content] == ["text"]
    assert reply["files"]["names"] == ["injections.csv", "recovery.csv", "provenance.json", "result.json"]
    assert reply["job_id"] is None and "the recovery plot" in text
    assert not os.path.exists(isolated_home)  # nothing was read or written in the data folder
