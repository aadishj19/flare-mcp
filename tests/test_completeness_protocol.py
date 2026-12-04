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
        if reply.structured_content["state"] == "done":
            done = reply  # the worker finished before the tool read the job back: the result, with the job id
        else:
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
        assert ("Job ids come from detect_flares, test_qpp, estimate_completeness, rank_flare_rates and "
                "survey_flares." in unknown.content[0].text)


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

# Exception classes for failed rounds, more than a warning names, each as long as a recorded class
# name can be (80 characters, completeness._class_name), all at the longest stage a pass records.
_CLASSES = tuple(f"{chr(ord('A') + i)}{'e' * 77}{i:02d}" for i in range(12))
_LONGEST_STAGE = "FlareLightCurve.find_flares"
# Floats whose repr is as long as a positive float's gets, and whose text in the reply is long too.
_SCATTER, _FLUX_LEVEL, _EXCLUDED = 1.2345678901234567e-100, 1.2345678901234567e100, 1.2345678901234567e-05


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
    made = {altaipony.THREAD_LIMIT, altaipony.CLIPPED_STATS, altaipony.FLARE_MODEL, altaipony.TEMPLATE_ED,
            altaipony.MATCH_FLARES} | ({altaipony.CONF_INTERVAL} if counts["scored"] else set())
    steps = [
        # A detection step as search() and prepare() record it, with every key they write.
        {"step": "a step of the detection", "library": library, "call": call, "arguments": arguments,
         "cadences_out": 100445, "defaults_in_effect": {}, "diagnostic": False}
        for library, call, arguments in (
            ("lightkurve", "lightkurve.read", {"quality_bitmask": 17087, "flux_column": "pdcsap_flux"}),
            ("lightkurve", "LightCurve.remove_nans", {"column": "flux"}),
            ("lightkurve", "LightCurve.remove_nans", {"column": "flux_err"}),
            ("altaipony", "altaipony.lcio.to_flare_lightcurve", {}),
            ("altaipony", "FlareLightCurve.detrend", parameters["detrend"]),
            ("altaipony", "FlareLightCurve.find_flares", parameters["find_flares"]),
        )
    ]
    steps += altaipony.injection_steps(made)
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
        "flux_level": {"value": _FLUX_LEVEL, "unit": "electron / s"},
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
        "counts": counts, "scatter": _SCATTER, "flux_level": _FLUX_LEVEL,
        "excluded_cadence_share": _EXCLUDED, "table": table, "declaration": procedure.declaration(cadence),
        "caveat": procedure.CAVEAT, "warnings": warnings, "files": [f"runs/{crid}/{n}" for n in names],
        "provenance": provenance,
    }
    assert completeness.valid_result(result, crid)
    return result


def _render(result):
    reply = server._completeness_compact(result, "e" * 16)
    return reply, server._completeness_text(reply)


def _check_sizes(reply, text, spare=0):
    sizes = (len(text), len(json.dumps(reply)))
    assert max(sizes) < REPLY_LIMIT - spare, sizes
    assert "defaults_in_effect" not in json.dumps(reply)
    return sizes


# The largest replies keep this much room under the limit.
SPARE = 100


def _largest():
    """A full 16-cell table at 20 s, every cell with a late start, and every warning that can come
    together at its display cap: unplaced flares and failed rounds in more than ten rounds, more
    kinds of failure than the warning names, each with an 80-character class name, more than ten
    thin cells and a figure that failed. The rounds are the hard maximum of the setting, for the
    longest counts; scatter, flux level and excluded share have the longest float reprs, and the
    versions the reply prints are 200 characters, which it cuts, whatever is installed."""
    cadence, rounds = 20, 10000
    rows, passes = [], []
    for r in range(rounds):
        if r < 16:  # one round per cell: 9 scored flares (a thin cell), some recovered, some late misses
            rows += [_slot(r, s, True, cell=r, cadence=cadence, recovered=s < r % 9, late=s == 8) for s in range(9)]
            passes.append({"round": r, "error": None})
        else:
            error = {"stage": _LONGEST_STAGE, "class": _CLASSES[(r - 16) % len(_CLASSES)]}
            rows += [_slot(r, s, True, error=f"{error['stage']}:{error['class']}") for s in range(9)]
            passes.append({"round": r, "error": error})
        rows.append(_slot(r, 9, False))  # one unplaced flare in every round
    result = _hand_made(cadence, rounds, rows, passes, figures=False, plot_failed=True)
    prov = result["provenance"]
    for name, key in _SHOWN_VERSIONS:
        prov["libraries"].setdefault(name, {})[key] = "9" * 200
    prov["flare_mcp_version"] = "9" * 100  # the most a detection run's provenance allows
    assert completeness.valid_result(result, prov["run_id"])
    return result


# The library versions the reply prints, as (library, key).
_SHOWN_VERSIONS = (("altaipony", "commit"), ("lightkurve", "version"), ("astropy", "version"))
_CUT = "9" * 61 + "..."


def test_the_largest_reply_stays_small():
    result = _largest()
    assert len(result["table"]) == 16 and all(cell["detection_starts_after_peak"] for cell in result["table"])
    # The unplaced and failed rounds and the kinds of failure are counted past their caps; the thin
    # cells are all named, by FWHM bin.
    assert len(result["warnings"]) == 5 and sum(" more" in w for w in result["warnings"]) == 2
    assert f"{_CLASSES[2]} and 9 more), so their" in result["warnings"][2] and _CLASSES[3] not in result["warnings"][2]
    assert all(len(name) == 80 for name in _CLASSES)
    assert result["warnings"][3].endswith("FWHM 20-60 min with amplitude/scatter 1-2.3, 2.3-5, 5-10 and 10-30.")
    assert result["warnings"][3].count("FWHM") == 4
    reply, text = _render(result)
    print("largest", _check_sizes(reply, text, SPARE))
    # Each version cut to 64 characters; provenance.json has them in full.
    assert f"AltaiPony commit {_CUT}, lightkurve {_CUT}, astropy {_CUT}, flare-mcp {_CUT}." in text
    assert [reply["provenance"][f"{name}_{key}"] for name, key in _SHOWN_VERSIONS] == [_CUT] * 3
    assert reply["provenance"]["flare_mcp_version"] == _CUT and len(_CUT) == 64
    assert len(reply["table"]["rows"]) == 16
    assert text.splitlines()[2] == "FWHM 20 s-2 min: 0.00 (0/9), 0.11 (1/9), 0.22 (2/9), 0.33 (3/9)"
    assert ("in the same bins: FWHM 20 s-2 min: 1, 1, 1, 1; FWHM 2-7 min: 1, 1, 1, 1; FWHM 7-20 min: 1, 1, 1, 1; "
            "FWHM 20-60 min: 1, 1, 1, 1.") in text
    assert all(f"Warning: {w}" in text for w in result["warnings"])
    assert "publishable figures" not in text  # no figure file is listed
    # Only the detection's calls given arguments; provenance.json has every call. The arguments of the
    # injection calls are settings of the procedure, which its lines give.
    assert reply["provenance"]["calls"] == [
        "lightkurve.read(quality_bitmask=17087, flux_column='pdcsap_flux')", "LightCurve.remove_nans(column='flux')",
        "LightCurve.remove_nans(column='flux_err')", "FlareLightCurve.detrend(gp_bin_factor=10)",
        "FlareLightCurve.find_flares(N1=3, N2=2, N3=3, max_window=60, minsep=3)",
    ]
    assert 'flare_model("mendoza2022")' in reply["procedure"]["flare_shape"]
    assert "confidence 0.68269 (astropy binom_conf_interval)" in reply["procedure"]["table"]
    assert "one thread" in reply["procedure"]["threads"]
    assert "The full record, with every call, is in runs/cccccccccccccccc/provenance.json." in text
    table = reply["table"]
    assert table["fwhm_bins_min"] == [[0.3333, 2.0], [2.0, 7.0], [7.0, 20.0], [20.0, 60.0]]
    for values, cell in zip(table["rows"], result["table"]):
        shown = dict(zip(table["columns"], values))
        for key in ("fraction", "fraction_low", "fraction_high", "ed_inj_median_s"):
            assert shown[key] == float(f"{cell[key]:.4g}")
        assert shown["injected"] == cell["injected"] and shown["detection_starts_after_peak"] == 1
        assert table["ampl_over_scatter_bins"][shown["ampl_over_scatter_bin"]] == [cell["ampl_over_scatter_lo"],
                                                                                   cell["ampl_over_scatter_hi"]]


@pytest.mark.parametrize("length", [70, 200])
def test_a_long_local_build_version_is_accepted_and_cut_in_the_reply(length):
    result = _largest()
    version = ("2.6.0+g" + "7acd5af" * 6)[:47] + ".d20261202.linux.x86.64" + "1" * (length - 70)
    assert len(version) == length
    result["provenance"]["libraries"]["lightkurve"]["version"] = version
    assert completeness.valid_result(result, result["provenance"]["run_id"])
    reply, text = _render(result)
    _check_sizes(reply, text, SPARE)
    assert reply["provenance"]["lightkurve_version"] == version[:61] + "..."
    assert f"lightkurve {version[:61]}..., astropy" in text and version not in text


def test_a_stored_result_at_its_text_limits_still_gives_a_small_reply():
    """The largest result with its summary and warnings stretched to the longest valid_result accepts."""
    result = _largest()
    crid = result["provenance"]["run_id"]
    result["summary"] += "x" * (completeness.SUMMARY_MAX - len(result["summary"]))
    room = completeness.WARNINGS_TOTAL_MAX - sum(map(len, result["warnings"]))
    for i, warning in enumerate(result["warnings"]):
        added = min(room, completeness.WARNING_MAX - len(warning))
        result["warnings"][i], room = warning + "x" * added, room - added
    assert room == 0 and completeness.valid_result(result, crid)
    print("at the limits", _check_sizes(*_render(result), SPARE))
    # Each one past exactly one limit.
    for key, longer in (("summary", lambda r: r.update(summary=r["summary"] + "x")),
                        ("one warning", lambda r: r.update(warnings=["x" * (completeness.WARNING_MAX + 1)])),
                        ("all warnings", lambda r: r["warnings"].__setitem__(0, r["warnings"][0] + "x")),
                        ("count", lambda r: r.update(warnings=["x"] * (completeness.WARNINGS_MAX + 1)))):
        broken = json.loads(json.dumps(result))
        longer(broken)
        assert not completeness.valid_result(broken, crid), key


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
    assert ("0.0% of the cleaned cadences lie within 0.01 d of a detected flare (from tstart - 0.01 d to tstop + "
            "0.01 d), where no synthetic peak is placed.") in text
    assert "the publishable figures are the PDF and PNG files" in text  # the figure files are listed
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
    assert "publishable" not in text
    assert not os.path.exists(isolated_home)  # nothing was read or written in the data folder


def test_a_displayed_fraction_is_rounded_once_from_the_counts():
    # 501/4007 = 0.12503: 0.13 at two decimals, but 0.12 from the structured value rounded to 0.125.
    rows = [_slot(r, s, 10 * r + s < 4007, cell=0 if 10 * r + s < 4007 else None, recovered=10 * r + s < 501)
            for r in range(401) for s in range(10)]
    result = _hand_made(120, 401, rows, [{"round": r, "error": None} for r in range(401)])
    reply, text = _render(result)
    assert reply["table"]["rows"][0][2:5] == [4007, 501, 0.125]
    assert text.splitlines()[2].startswith("FWHM 2-7 min: 0.13 (501/4007), - (0/0)")


@pytest.mark.anyio
@pytest.mark.parametrize("tool", ["estimate_completeness", "test_qpp"])
async def test_a_job_done_without_a_result_right_after_submit_says_what_to_do(isolated_home, monkeypatch, tool):
    """The worker finished and the detection run went away before the tool read the job back: the
    reply says to call detect_flares first, as get_job does."""
    module, arguments = ((completeness, {"run_id": "0" * 16}) if tool == "estimate_completeness"
                         else (server.qpp, {"run_id": "0" * 16, "flare": 1}))
    prepared = {"params": {"rounds": 1, "cadence": 120}, "job_id": "a" * 16}
    preparer = "_prepare_completeness" if tool == "estimate_completeness" else "_prepare_qpp"
    monkeypatch.setattr(server, preparer, lambda config, args: (prepared, None))
    monkeypatch.setattr(module, "submit", lambda *args: executor.JobView("starting"))
    monkeypatch.setattr(module, "job_outcome", lambda home, job: (executor.JobView("done"), None, None))
    monkeypatch.setattr(module, "params_problem", lambda home, job: "run_gone")
    async with Client(server.mcp) as client:
        reply = await client.call_tool(tool, arguments)
    text = reply.content[0].text
    data = reply.structured_content
    assert (data["job_id"], data["state"], data["result_available"]) == ("a" * 16, "done", False)
    assert f"Call detect_flares again, then {tool} on the run it returns." in text and "computes it again" not in text
