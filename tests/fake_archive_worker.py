"""The real flare-mcp worker with only the MAST search and download faked.

Run as ``python fake_archive_worker.py <seconds> <task> <job folder>``: the search waits
<seconds> first, so a test can make a job outlive the inline wait. Sector 99 has no light curve;
sector 7 has twelve flares at 120 s; sector 8 has seventy-five flares and many short spikes at
20 s; sector 9 has no flares; sector 10 has one flare with a 60 s oscillation; sector 11 has three
flares over 14 days at 120 s. Every detection run is counted in detections.txt in FLARE_MCP_HOME.
"""

import os
import sys
import time
from pathlib import Path

from astropy.table import Table

import synthetic
from flare_mcp import worker
from flare_mcp.detectors import altaipony
from flare_mcp.tasks import flares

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


def counted_detect(path, parameters, real=altaipony.detect):
    with open(Path(os.environ["FLARE_MCP_HOME"]) / "detections.txt", "a") as handle:
        handle.write("1\n")
    return real(path, parameters)


# With FIT_STARTED set to a folder, every AFINO fit first writes a file named after its process id
# there, so a test can tell that a fit is under way. This runs at import, outside the guard below,
# because test_qpp's fit processes import this module again (see the guard) and that is where the
# fits run.
FIT_STARTED = os.environ.get("FAKE_WORKER_FIT_STARTED")
if FIT_STARTED:
    from flare_mcp.detectors import afino

    def marked_fit(*args, real=afino.fit, **kwargs):
        (Path(FIT_STARTED) / str(os.getpid())).touch()
        return real(*args, **kwargs)

    afino.fit = marked_fit


# Guarded: test_qpp's fit processes come from a fork server, which imports the main module of the
# worker again (as every multiprocessing start method but fork does). Only the worker itself
# reads the arguments and fakes the archive.
if __name__ == "__main__":
    DELAY_S = float(sys.argv.pop(1))
    flares._search = search
    flares._download = download
    altaipony.detect = counted_detect
    sys.exit(worker.main())
