"""The real flare-mcp worker with only the MAST search and download faked.

Run as ``python fake_archive_worker.py <seconds> <task> <job folder>``: the search waits
<seconds> first, so a test can make a job outlive the inline wait. Sector 99 has no light curve;
sector 7 has twelve flares at 120 s; sector 8 has seventy-five flares and many short spikes at
20 s; sector 9 has no flares; sector 10 has one flare with a 60 s oscillation; sector 11 has three
flares over 14 days at 120 s. Every detection run is counted in detections.txt in FLARE_MCP_HOME.

The stars of the rank_flare_rates tests (rank_fixtures.STARS, TIC 101 to 109) get their own
light curves and products. With FAKE_WORKER_RANK set, the roster search and the name resolver
(observations.search_mast and resolve_tic) are faked too, and every fake call and build is noted in
rank_calls.txt in FLARE_MCP_HOME. FAKE_WORKER_DOWNLOAD_FAILS_ONCE="tic:sector,..." makes the first
download of those pairs fail, and FAKE_WORKER_SEARCH_FAILS_ONCE="tic,..." the first roster search of
those stars. TIC 110 (rank_fixtures.NO_PRODUCT) gets the rank fixtures' empty product search. FAKE_WORKER_POOL_FAULT makes every injection inside a pool process
raise MemoryError, a failure of the machine that stops the job; set to "library", every search
there raises a library_failed for a ValueError raised while handling a MemoryError instead.
FAKE_WORKER_HOLD holds the task until a file exists (see held below). FAKE_WORKER_FIT_STARTED and
FAKE_WORKER_FIT_GATE mark and hold test_qpp's fits (see marked_fit below).
"""

import os
import sys
import time
from pathlib import Path

from astropy.table import Table

import rank_fixtures
import synthetic
from flare_mcp import worker
from flare_mcp.detectors import altaipony
from flare_mcp.tasks import completeness, flares, observations

DELAY_S = 0.0  # set from the arguments below, when run as the worker
DAYS = {120: 4.0, 20: 1.5}
PEAKS = {120: ((1500.7, 40.0), (1501.6, 25.0), (1502.9, 60.0)), 20: ((1500.35, 40.0), (1500.9, 30.0))}
MANY = tuple((1500.3 + 0.3 * k, 20.0 + 5 * k) for k in range(12))
LONG = ((1502.0, 40.0), (1506.5, 30.0), (1511.5, 50.0))  # sector 11, over 14 days, for estimate_completeness
# About 77 detections, 14 of them three cadences or shorter.
BUSY = tuple((1500.05 + 0.026 * k, 30.0 + (k % 7) * 5) for k in range(75))
SPIKES = {i: 12.0 for start in range(9600, 17200, 300) for i in (start, start + 1, start + 2)}
NAMES = ["author", "exptime", "sequence_number", "target_name", "productFilename"]


def search(tic_id, sector):
    time.sleep(DELAY_S)
    if tic_id in rank_fixtures.STARS or tic_id == rank_fixtures.NO_PRODUCT:
        return rank_fixtures.product_search(tic_id, sector)
    if sector == 99:
        return Table(names=NAMES)
    rows = [
        {
            "author": "SPOC",
            "exptime": float(cadence),
            "sequence_number": sector,
            "target_name": str(tic_id),
            "productFilename": synthetic.product_name(tic_id, sector, cadence),
        }
        for cadence in (20, 120)
    ]
    return Table(rows=rows)


def download(rows, folder):
    name = str(rows[0]["productFilename"])
    cadence = 20 if "_fast" in name else 120
    tic, sector = int(rows[0]["target_name"]), int(rows[0]["sequence_number"])
    if tic in rank_fixtures.STARS:
        return rank_fixtures.download(rows, folder)
    spec = {"days": DAYS[cadence], "flares": PEAKS[cadence]}
    if sector == 7 and cadence == 120:
        spec["flares"] = MANY
    if sector == 8 and cadence == 20:
        spec = {"days": 4.0, "flares": BUSY, "spikes": SPIKES}
    if sector == 9:
        spec["flares"] = ()
    if sector == 10:  # one flare with a 60 s oscillation, for test_qpp
        spec = {"days": 1.0, "flares": ((1500.4, 40.0),), "oscillation": (60.0, 0.15)}
    if sector == 11 and cadence == 120:
        spec = {"days": 14.0, "flares": LONG}
    return synthetic.write_spoc_file(folder / name, tic=tic, sector=sector, cadence=cadence, **spec)


def counted_detect(path, parameters, expect=None, real=altaipony.detect):
    with open(Path(os.environ["FLARE_MCP_HOME"]) / "detections.txt", "a") as handle:
        handle.write("1\n")
    return real(path, parameters, expect=expect)


# With FIT_STARTED set to a folder, every AFINO fit first writes a file named after its process id
# there, so a test can tell that a fit is under way. With FIT_GATE also set, the fit then waits for
# as long as the file FIT_GATE names exists, so it cannot finish before the test has stopped the
# worker, however fast the machine is. The wait has no limit of its own: a fit process ends itself
# once its worker is gone (pool._follow_parent). This runs at import, outside the guard below,
# because test_qpp's fit processes import this module again (see the guard) and that is where the
# fits run.
FIT_STARTED = os.environ.get("FAKE_WORKER_FIT_STARTED")
FIT_GATE = os.environ.get("FAKE_WORKER_FIT_GATE")
if FIT_STARTED:
    from flare_mcp.detectors import afino

    def marked_fit(*args, real=afino.fit, **kwargs):
        (Path(FIT_STARTED) / str(os.getpid())).touch()
        while FIT_GATE and Path(FIT_GATE).exists():
            time.sleep(0.05)
        return real(*args, **kwargs)

    afino.fit = marked_fit


# Also outside the guard, for the same reason: the injection passes of estimate_completeness run in
# pool processes that import this module again, under the name __mp_main__. Only those processes
# fail, not the worker.
if os.environ.get("FAKE_WORKER_POOL_FAULT") and __name__ == "__mp_main__":

    def out_of_memory(*args, **kwargs):
        raise MemoryError

    def library_out_of_memory(*args, **kwargs):
        """As altaipony.search wraps a ValueError the library raised while handling a MemoryError."""
        from flare_mcp.executor import TaskError

        try:
            try:
                raise MemoryError
            except MemoryError:
                raise ValueError("raised while handling the MemoryError")
        except ValueError as exc:
            raise TaskError("library_failed", "FlareLightCurve.detrend", type(exc).__name__) from exc

    if os.environ["FAKE_WORKER_POOL_FAULT"] == "library":
        altaipony.search = library_out_of_memory
    else:
        altaipony.inject = out_of_memory


# With FAKE_WORKER_HOLD naming a file, the task waits, once the job is running, until that file
# exists (at most HOLD_MAX_S), so a test can read the tool's first reply before the job gets on.
HOLD = os.environ.get("FAKE_WORKER_HOLD")
HOLD_MAX_S = 120.0


def held(task):
    def run(params, folder):
        ends = time.monotonic() + HOLD_MAX_S
        while not Path(HOLD).exists() and time.monotonic() < ends:
            time.sleep(0.05)
        return task(params, folder)

    return run


# Guarded: test_qpp's fit processes come from a fork server, which imports the main module of the
# worker again (as every multiprocessing start method but fork does). Only the worker itself
# reads the arguments and fakes the archive.
if __name__ == "__main__":
    DELAY_S = float(sys.argv.pop(1))
    flares._search = search
    flares._download = download
    altaipony.detect = counted_detect
    if os.environ.get("FAKE_WORKER_RANK"):
        observations.resolve_tic = rank_fixtures.resolve_tic
        observations.search_mast = rank_fixtures.search_mast
        flares._build, completeness._build = rank_fixtures.counting_builds(flares, completeness)
    if HOLD:
        worker.TASKS = {name: held(task) for name, task in worker.TASKS.items()}
    sys.exit(worker.main())
