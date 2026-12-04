"""The fake archive of the rank_flare_rates tests, shared by the tests in this process
(install(), which patches the four archive functions) and by fake_archive_worker.py in a worker
process, so both see the same stars. Every fake call and every detection or injection build is
counted, one line each, in rank_calls.txt in FLARE_MCP_HOME (calls()).

The stars, all in sector 11 at 120 s, 10 days with cadences 2000 to 2099 flagged (quality bit 512,
in the default mask), so 7100 cadences are left after cleaning (C, 3 days, has 2060):

    TIC 101 "Star A"   noise 1, four flares of designed ED 30 to 60 s and one of 6 s
    TIC 102            noise 1, two flares of designed ED 42 and 54 s; two products in sector 11 in
                       the roster (one pair), and a 20 s light curve in sector 12
    TIC 103 "Star B"   noise 5, two flares of designed ED 240 and 360 s
    TIC 104            two SPOC 120 s products in the product search of sector 11
    TIC 105 "Star C"   3 days, one flare; cheap to build, for the tests that build a pair
    TIC 106            only a 20 s light curve
    TIC 107            a downloaded file lightkurve cannot read
    TIC 108            sectors 1 to 70 at 120 s in the roster
    TIC 109            the archive answers with no light curve at all
    TIC 110            the roster lists sector 11 at 120 s, but the product search finds nothing
    TIC 111            1 day, two flares, each carrying a 60 s oscillation (the spec of sector 10 of
                       fake_archive_worker.py), for the QPP tests of a survey at 20 s
    TIC 112            1 day, no flare, for a survey at 20 s
"Twin A" is a second name of TIC 101, and "Nowhere" does not resolve. A light curve is written at
the cadence its product name asks for (the ranking tests use 120 s only, and none of TIC 111 and
112). With
FAKE_WORKER_SEARCH_FAILS_ONCE="tic,...", the first roster search of those stars fails as it does
when the archive cannot be reached.

Calibration, with ROUNDS = 10 injection rounds and MIN_ED = 8.0 s (measured with the libraries
pinned in uv.lock on 2026-12-03, with synthetic peaks kept 0.01 d from detected flares): the band
[8, 16) s of TIC 101 holds 17 scored injections and 12 are matched (passes); TIC 102 holds 17 and
12 (passes); TIC 103, whose noise is five times higher
so the same injected ED is a five times smaller amplitude over scatter, holds 12 and 3 (under 50%
recovery, with at least 10 in the band); TIC 105 holds 2 and 2 (not tested at this size). The
measured ED of the flares of TIC 101 is 49.0, 38.1, 3.2, 60.4 and 29.0 s, so 4 count; TIC 102 40.1
and 54.8 s; TIC 103 244.7 and 365.4 s. At MIN_ED = 12 s TIC 103 passes too (7 of 13).
"""

import os
import shutil
from pathlib import Path

from astropy.table import Table

import synthetic

SECTOR, CADENCE = 11, 120
MIN_ED = 8.0
ROUNDS = 10
DAYS = 10.0
FLAGGED = range(2000, 2100)
QUALITY = {i: 512 for i in FLAGGED}
# AltaiPony's equivalent duration of a synthetic flare is about its amplitude over the flux level
# times its e-folding time; the measured one is lower.
ED_PER_AMPLITUDE_S = synthetic.DECAY_DAYS * 86400 / synthetic.LEVEL
STARS = {
    101: {"noise": 1.0, "flares": ((1501.5, 40.0), (1503.5, 30.0), (1504.5, 5.0), (1506.0, 50.0), (1508.5, 25.0))},
    102: {"noise": 1.0, "flares": ((1502.0, 35.0), (1507.0, 45.0))},
    103: {"noise": 5.0, "flares": ((1502.5, 200.0), (1505.5, 300.0))},
    104: {"noise": 1.0, "flares": ((1502.0, 35.0),)},
    105: {"noise": 1.0, "flares": ((1501.5, 40.0),), "days": 3.0},
    106: {"noise": 1.0, "flares": ()},
    107: {"noise": 1.0, "flares": ()},
    # Away from the flagged cadences, which start at 1500.46 d at 20 s.
    111: {"noise": 1.0, "flares": ((1500.2, 40.0), (1500.75, 30.0)), "days": 1.0, "oscillation": (60.0, 0.15)},
    112: {"noise": 1.0, "flares": (), "days": 1.0},
}
OSCILLATING = 111
NO_FLARE_20S = 112
NAMES = {"Star A": 101, "Twin A": 101, "Star B": 103, "Star C": 105}
MANY_SECTORS = 108
NOTHING = 109
TWO_PRODUCTS = 104
UNREADABLE = 107
ONLY_20S = 106
NO_PRODUCT = 110
# The environment variable naming "tic:sector" pairs whose first download fails.
FAILS_ONCE = "FAKE_WORKER_DOWNLOAD_FAILS_ONCE"
# The environment variable naming the TIC ids whose first roster search fails.
SEARCH_FAILS_ONCE = "FAKE_WORKER_SEARCH_FAILS_ONCE"
_PRODUCT_COLUMNS = ("author", "exptime", "sequence_number", "target_name", "productFilename")


def unflagged_cadences(tic: int) -> int:
    """The cadences of a star's light curve that are not quality-flagged."""
    days = STARS[tic].get("days", DAYS)
    count = synthetic.times(CADENCE, days).size
    return count - sum(1 for i in FLAGGED if i < count)


def counted_flares(tic: int, min_ed: float = MIN_ED) -> int:
    """The flares made for a star whose designed equivalent duration is at least twice ``min_ed``
    (all others are far under it): the count a ranking must give."""
    designed = [amplitude * ED_PER_AMPLITUDE_S for _, amplitude in STARS[tic]["flares"]]
    assert all(ed >= 2 * min_ed or ed < min_ed for ed in designed), "a flare too close to the floor"
    return sum(1 for ed in designed if ed >= 2 * min_ed)


def _home() -> Path:
    return Path(os.environ["FLARE_MCP_HOME"])


def note(*words: object) -> None:
    """One line in rank_calls.txt."""
    home = _home()
    home.mkdir(parents=True, exist_ok=True)
    with open(home / "rank_calls.txt", "a") as handle:
        handle.write(" ".join(str(w) for w in words) + "\n")


def calls(home: Path) -> list[str]:
    path = home / "rank_calls.txt"
    return path.read_text().splitlines() if path.exists() else []


# ---- the fakes ----


def resolve_tic(name: str) -> int:
    from flare_mcp.tasks import observations

    note("resolve", name)
    if name in NAMES:
        return NAMES[name]
    raise observations.NameNotResolved(f"The name {name!r} does not match exactly one star.")


def _row(tic, sector, cadence, author="SPOC", product=None):
    return {"target_name": str(tic), "sector": sector, "cadence_s": cadence, "author": author, "year": 2019,
            "product": product or synthetic.product_name(tic, sector, cadence)}


def search_mast(tic_id: int) -> list[dict]:
    """The roster search of observations.find_observations."""
    from flare_mcp.tasks import observations

    if str(tic_id) in os.environ.get(SEARCH_FAILS_ONCE, "").split(","):
        marker = _home() / f"search-failed-{tic_id}"
        if not marker.exists():
            marker.touch()
            note("search_failed", tic_id)
            raise observations.ArchiveError(
                f"The MAST archive search for TIC {tic_id} failed (ConnectionError). Try again later.")
    note("search_mast", tic_id)
    if tic_id == NOTHING:
        return []
    if tic_id == MANY_SECTORS:
        return [_row(tic_id, s, CADENCE) for s in range(1, 71)]
    if tic_id == ONLY_20S:
        return [_row(tic_id, SECTOR, 20)]
    rows = [_row(tic_id, SECTOR, CADENCE), _row(tic_id, SECTOR, 20),
            _row(tic_id, SECTOR, 200, "QLP", f"hlsp_qlp_tess_ffi_s0011-{tic_id}_llc.fits")]
    if tic_id == 101:
        rows.append({**_row(tic_id, SECTOR, CADENCE), "sector": None})  # left out, counted as skipped
    if tic_id == 102:
        rows += [_row(tic_id, SECTOR, CADENCE, product=synthetic.product_name(tic_id, SECTOR, CADENCE)
                      .replace("-0189-", "-0190-")), _row(tic_id, 12, 20)]
    return rows


def product_search(tic_id: int, sector: int):
    """flares._search: the product table of one star and sector."""
    note("product", tic_id, sector)
    if tic_id == NO_PRODUCT:
        return Table(names=_PRODUCT_COLUMNS)
    cadences = (20,) if tic_id == ONLY_20S else (20, 120)
    rows = [{"author": "SPOC", "exptime": float(c), "sequence_number": sector, "target_name": str(tic_id),
             "productFilename": synthetic.product_name(tic_id, sector, c)} for c in cadences]
    if tic_id == TWO_PRODUCTS:
        rows.append({**rows[-1], "productFilename": rows[-1]["productFilename"].replace("-0189-", "-0190-")})
    return Table(rows=rows)


def download(rows, folder: Path) -> Path:
    """flares._download: the star's light curve, written as SPOC writes one at the cadence its
    product name asks for."""
    name = str(rows[0]["productFilename"])
    cadence = 20 if "_fast-lc" in name else CADENCE
    tic, sector = int(rows[0]["target_name"]), int(rows[0]["sequence_number"])
    pair = f"{tic}:{sector}"
    if pair in os.environ.get(FAILS_ONCE, "").split(","):
        marker = _home() / f"download-failed-{tic}-{sector}"
        if not marker.exists():
            marker.touch()
            note("download_failed", tic, sector)
            raise ConnectionError("/home/someone/the archive went away")
    if tic == UNREADABLE:
        path = folder / name
        path.write_bytes(b"not a FITS file")
        return path
    spec = STARS[tic]
    return synthetic.write_spoc_file(folder / name, tic=tic, sector=sector, cadence=cadence,
                                     days=spec.get("days", DAYS), flares=spec["flares"], quality=QUALITY,
                                     noise=spec["noise"], oscillation=spec.get("oscillation"))


def counting_builds(flares_module, completeness_module) -> tuple:
    """Wrappers of flares._build and completeness._build that note each build by TIC and sector."""
    real_detection, real_injection = flares_module._build, completeness_module._build

    def detection(home, build, params, *args, **kwargs):
        note("build_detection", params["tic_id"], params["sector"])
        return real_detection(home, build, params, *args, **kwargs)

    def injection(home, build, params, *args, **kwargs):
        note("build_completeness", params["tic_id"], params["sector"])
        return real_injection(home, build, params, *args, **kwargs)

    return detection, injection


def install(mp) -> None:
    """Patch the archive and count the builds in this process (``mp`` a pytest MonkeyPatch)."""
    from flare_mcp.tasks import completeness, flares, observations

    detection, injection = counting_builds(flares, completeness)
    mp.setattr(observations, "resolve_tic", resolve_tic)
    mp.setattr(observations, "search_mast", search_mast)
    mp.setattr(flares, "_search", product_search)
    mp.setattr(flares, "_download", download)
    mp.setattr(flares, "_build", detection)
    mp.setattr(completeness, "_build", injection)


def settings(mp) -> None:
    """The settings every ranking test runs with."""
    mp.setenv("FLARE_MCP_INJECTION_ROUNDS_DEFAULT", str(ROUNDS))
    mp.setenv("FLARE_MCP_WORKER_PROCESSES", "1")


# ---- the calibrated pair runs ----


def pair_folders(home: Path, tic: int, sector: int = SECTOR) -> list[Path]:
    """The detection and completeness run folders and the data file of one pair stored in ``home``
    (only those that exist)."""
    from flare_mcp import store
    from flare_mcp.detectors import altaipony
    from flare_mcp.tasks import completeness, flares

    params = flares.build_params(tic, sector, CADENCE, altaipony.effective_parameters(CADENCE))["params"]
    folders = []
    detection = flares.find_run(home, params["run_id"])
    if detection is None:
        return folders
    folders += [store.run_dir(home, params["run_id"]), home / detection["provenance"]["data_file"]]
    crid = completeness.build_params(home, params["run_id"], ROUNDS)["completeness_run_id"]
    if completeness.find_run(home, crid) is not None:
        folders.append(store.run_dir(home, crid))
    return folders


def copy_pairs(template: Path, home: Path, tics: tuple = (101, 102, 103, 105)) -> None:
    """Copy the stored pair runs of ``tics`` (sector 11) and their data files from ``template`` into
    ``home``: nothing else, so the new home has no ranking, no checkpoint and no search."""
    for tic in tics:
        for source in pair_folders(template, tic):
            target = home / source.relative_to(template)
            target.parent.mkdir(parents=True, exist_ok=True)
            if source.is_dir():
                shutil.copytree(source, target)
            else:
                shutil.copy2(source, target)


def same_flares_other_bytes(home: Path, tic: int) -> Path:
    """Replace the data file of a stored pair by one with the same flares and other noise, as if
    the archive had re-released it. Returns its path."""
    from flare_mcp import store

    path = store.data_file(home, synthetic.product_name(tic, SECTOR, CADENCE))
    spec = STARS[tic]
    path.unlink()
    synthetic.write_spoc_file(path, tic=tic, sector=SECTOR, cadence=CADENCE, days=spec.get("days", DAYS),
                              flares=spec["flares"], quality=QUALITY, noise=spec["noise"], seed=2)
    return path
