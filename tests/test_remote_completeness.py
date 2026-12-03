"""estimate_completeness on real data from MAST. Run with:
uv run pytest -m remote tests/test_remote_completeness.py -s

detect_flares on TIC 140045538 (the star of the Phase 0 completeness script), sector 1 at 120 s (one
2 MB download), then estimate_completeness on that run with the default 48 rounds, both through the
task path without the MCP layer. The test regroups injections.csv by itself and checks every cell of
the table and of recovery.csv against it. It prints the recovery table beside the Phase 0 table of
docs/verification.md, as a description only: no recovery number is checked.
"""

import csv
import statistics
import time

import pytest

from flare_mcp import completeness_procedure as procedure
from flare_mcp.config import load_config
from flare_mcp.tasks import completeness, flares

pytestmark = pytest.mark.remote

TIC = 140045538
SECTOR, CADENCE = 1, 120
ROUNDS = 48  # the default
REL = 1e-12  # both sides come from the same numbers
# docs/verification.md, "How complete is the detection?": percent recovered by the Phase 0 script
# (spikes/v8_completeness.py) on this star and sector, amplitude/scatter rows (1 to 2.3, 2.3 to 5,
# 5 to 10, 10 to 30) by FWHM columns (2 to 7, 7 to 20, 20 to 60 min). A description only, not a pass
# mark: that script drew the true peak and width of the template and matched with 2 minutes of
# padding, while the tool draws the template's own arguments and uses AltaiPony's match_flares
# unchanged, so the two tables measure different things.
PHASE0_AMPL_EDGES = (1.0, 2.3, 5.0, 10.0, 30.0)
PHASE0_FWHM_EDGES_MIN = (2.0, 7.0, 20.0, 60.0)
PHASE0_PERCENT = (
    (3, 6, 2),
    (11, 22, 41),
    (62, 95, 98),
    (88, 100, 94),
)


def _bin(value, edges):
    """The bin the declaration describes: lower edge included, upper excluded, the last edge of the
    axis included. None outside the edges."""
    for i in range(len(edges) - 1):
        last = i == len(edges) - 2
        if edges[i] <= value < edges[i + 1] or (last and value == edges[i + 1]):
            return i
    return None


def _regrouped(path, w_edges, a_edges):
    """The cells of the table recomputed from the scored rows of injections.csv, FWHM outer."""
    from astropy.stats import binom_conf_interval

    with open(path, newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["scored"] == "True"]
    groups = {}
    for row in rows:
        w, a = _bin(float(row["fwhm_min"]), w_edges), _bin(float(row["ampl_over_scatter"]), a_edges)
        assert w is not None and a is not None, row  # the drawn values are clipped to the edges
        groups.setdefault((w, a), []).append(row)
    cells = []
    for w in range(len(w_edges) - 1):
        for a in range(len(a_edges) - 1):
            group = groups.get((w, a), [])
            injected = len(group)
            recovered = sum(row["recovered"] == "True" for row in group)
            cell = {
                "fwhm_lo_min": w_edges[w],
                "fwhm_hi_min": w_edges[w + 1],
                "ampl_over_scatter_lo": a_edges[a],
                "ampl_over_scatter_hi": a_edges[a + 1],
                "injected": injected,
                "recovered": recovered,
                "fraction": None,
                "fraction_low": None,
                "fraction_high": None,
                "ed_inj_median_s": None,
                "detection_starts_after_peak": sum(row["detection_starts_after_peak"] == "True" for row in group),
            }
            if injected:
                low, high = binom_conf_interval(recovered, injected, confidence_level=procedure.CONFIDENCE_LEVEL,
                                                interval="wilson")
                assert all(row["ed_inj_s"] != "" for row in group)
                cell.update(fraction=recovered / injected, fraction_low=float(low), fraction_high=float(high),
                            ed_inj_median_s=statistics.median(float(row["ed_inj_s"]) for row in group))
            cells.append(cell)
    return rows, cells


def _read_table(path):
    """recovery.csv as a list of cells: counts as int, the rest as float, empty as None."""
    counts = ("injected", "recovered", "detection_starts_after_peak")
    with open(path, newline="") as handle:
        reader = csv.DictReader(handle)
        assert tuple(reader.fieldnames) == procedure.CELL_KEYS
        return [{k: (int(v) if k in counts else None if v == "" else float(v)) for k, v in row.items()}
                for row in reader]


def _same_cell(got, expected):
    for key in procedure.CELL_KEYS:
        if expected[key] is None or type(expected[key]) is int:
            assert got[key] == expected[key], (key, got, expected)
        else:
            assert got[key] == pytest.approx(expected[key], rel=REL), (key, got, expected)


def _grid(percent_of, w_edges, a_edges):
    """A text grid: rows are FWHM bins, columns amplitude/scatter bins."""
    heads = [f"{a_edges[a]:g}-{a_edges[a + 1]:g}" for a in range(len(a_edges) - 1)]
    lines = ["FWHM (min) / ampl over scatter".rjust(30) + "".join(h.rjust(17) for h in heads)]
    for w in range(len(w_edges) - 1):
        label = f"{w_edges[w]:g}-{w_edges[w + 1]:g}"
        lines.append(label.rjust(30) + "".join(percent_of(w, a).rjust(17) for a in range(len(a_edges) - 1)))
    return "\n".join(lines)


def _cell_text(cell):
    if not cell["injected"]:
        return "0/0 = -"
    return f"{cell['recovered']}/{cell['injected']} = {100 * cell['fraction']:.0f}%"


def test_tic_140045538_sector_1_at_2_minutes(isolated_home, tmp_path):
    detection = flares.prepare(f"TIC {TIC}", SECTOR, CADENCE, "altaipony", None, None, None)
    (tmp_path / "detect").mkdir()
    flares.run(detection["params"], tmp_path / "detect")

    prepared = completeness.prepare(detection["params"]["run_id"], None)
    assert prepared["params"]["rounds"] == ROUNDS
    (tmp_path / "job").mkdir()
    workers = load_config().worker_processes
    started = time.perf_counter()
    result = completeness.run(prepared["params"], tmp_path / "job")
    took = time.perf_counter() - started
    crid = prepared["params"]["completeness_run_id"]
    folder = isolated_home / "runs" / crid
    assert completeness.valid_result(result, crid)

    counts, table, prov = result["counts"], result["table"], result["provenance"]
    print(f"\nTIC {TIC} sector {SECTOR} {CADENCE} s, {ROUNDS} rounds: counts {counts}")
    print(f"scatter {result['scatter']:.6g} (relative flux), excluded cadence share "
          f"{result['excluded_cadence_share']:.4f}")
    print(f"estimate_completeness took {took:.1f} s on {workers} worker processes")
    print(f"misses with a detection starting within one cadence after the peak: "
          f"{sum(cell['detection_starts_after_peak'] for cell in table)}")
    print(f"warnings after the first: {result['warnings'][1:]}")

    # A non-trivial run whose counts agree with each other.
    assert counts["requested"] == procedure.FLARES_PER_ROUND * ROUNDS == 480
    assert counts["requested"] == counts["placed"] + counts["unplaced"]
    assert 0 < counts["scored"] <= counts["placed"]
    assert counts["failed_rounds"] == 0 and prov["failed_rounds"] == {"count": 0, "listed": []}
    assert sum(cell["injected"] for cell in table) == counts["scored"]
    reported = [pool["num_threads"] for pool in prov["pass_thread_pools"] if pool.get("num_threads") is not None]
    assert reported and all(n == 1 for n in reported), prov["pass_thread_pools"]

    # Every cell against injections.csv regrouped here, without tabulate().
    w_edges, a_edges = procedure.FWHM_EDGES_MIN[CADENCE], procedure.AMPL_EDGES
    scored, expected = _regrouped(folder / completeness.FILE_NAMES["injections"], w_edges, a_edges)
    assert len(scored) == counts["scored"]
    assert sum(row["recovered"] == "True" for row in scored) == counts["recovered"]
    stored = _read_table(folder / completeness.FILE_NAMES["table"])
    assert len(table) == len(stored) == len(expected) == 12
    for cell, row, mine in zip(table, stored, expected):
        _same_cell(cell, mine)
        _same_cell(row, mine)

    print(f"\nRecovery table of this run (recovered/injected = percent), {counts['scored']} scored injections:")
    print(_grid(lambda w, a: _cell_text(table[w * (len(a_edges) - 1) + a]), w_edges, a_edges))
    print("\nPhase 0 table of docs/verification.md, a description only (another injection and matching, see the "
          "comment at PHASE0_PERCENT):")
    print(_grid(lambda w, a: f"{PHASE0_PERCENT[a][w]}%", PHASE0_FWHM_EDGES_MIN, PHASE0_AMPL_EDGES))
    # No recovery number is asserted: none is frozen until the repository owner has seen them.
