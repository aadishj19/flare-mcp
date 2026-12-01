"""detect_flares on real AU Mic data from MAST. Run with: uv run pytest -m remote

Two downloads in all (2 MB and 11 MB). The expected counts are the ones docs/verification.md
records for the frozen settings, which are the server's defaults.
"""

import csv

import numpy as np
import pytest

from flare_mcp.tasks import flares

pytestmark = pytest.mark.remote

AU_MIC = 441420236


def _detect(tmp_path, sector, cadence):
    prepared = flares.prepare(f"TIC {AU_MIC}", sector, cadence, "altaipony", None, None, None)
    return flares.run(prepared["params"], tmp_path)


def _count_flares(home, result):
    with open(home / next(f for f in result["files"] if f.endswith("/flares.csv"))) as handle:
        return len(list(csv.DictReader(handle)))


def _searched_cadences(result):
    """Cadences in the light curve find_flares searched (the last step is the diagnostic read)."""
    return next(s["cadences_out"] for s in result["provenance"]["steps"] if s["call"] == "FlareLightCurve.find_flares")


def test_au_mic_sector_1_at_2_minutes(isolated_home, tmp_path):
    import lightkurve as lk
    from lightkurve.utils import TessQualityFlags

    result = _detect(tmp_path, 1, 120)
    n_flares = _count_flares(isolated_home, result)
    cadences = _searched_cadences(result)

    # The route of the Phase 0 scoring (spikes/v2_common.py, load_lightcurve) on the same file:
    # read with no mask, apply lightkurve's "default" mask, drop non-finite time, flux and error.
    raw = lk.read(str(isolated_home / result["provenance"]["data_file"]), quality_bitmask="none", flux_column="pdcsap_flux")
    lc = raw[TessQualityFlags.create_quality_mask(np.asarray(raw.quality.value, dtype=int), bitmask="default")]
    t = np.asarray(lc.time.value, dtype=float)
    f = np.ma.filled(np.ma.asarray(lc.flux.value, dtype=float), np.nan)
    e = np.ma.filled(np.ma.asarray(lc.flux_err.value, dtype=float), np.nan)
    spike_route = int((np.isfinite(t) & np.isfinite(f) & np.isfinite(e)).sum())

    print(f"AU Mic S1 120 s: {n_flares} flares, {cadences} cadences (Phase 0 route: {spike_route})")
    # Phase 0: 17687 valid cadences and 50 detections (27 matching catalogue flares plus
    # 0.94 extra detections per day over 24.57 days), spikes/out/v2_heldout_result.json.
    assert cadences == spike_route == 17687
    assert n_flares == 50


def test_au_mic_sector_27_at_20_seconds(isolated_home, tmp_path):
    result = _detect(tmp_path, 27, 20)
    n_flares = _count_flares(isolated_home, result)
    print(f"AU Mic S27 20 s: {n_flares} flares, {_searched_cadences(result)} cadences")
    # docs/verification.md: "In that sector the stricter settings find 65".
    assert n_flares == 65
