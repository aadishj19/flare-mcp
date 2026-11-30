"""V2 scoring stage: run the frozen settings once on the held-out star.

The settings come from spikes/out/v2_frozen_settings.json, written by v2_tune.py on the
tuning star only. Nothing is chosen here. Run this once; the result goes into
docs/verification.md whether it passes or fails.
"""
import json
from pathlib import Path

from v2_common import score

ROOT = Path(__file__).resolve().parent
HELD_OUT_TIC = 441420236  # AU Mic
SECTOR = 1
CATALOGUE = ROOT / ".data" / "reference" / "gunther2020_aumic_flares.tsv"

frozen = json.loads((ROOT / "out" / "v2_frozen_settings.json").read_text())
result = score(HELD_OUT_TIC, SECTOR, CATALOGUE, frozen["settings"])

out_path = ROOT / "out" / "v2_heldout_result.json"
out_path.write_text(json.dumps(result, indent=2, default=str))
for key in ("n_catalogue", "n_catalogue_above_floor", "n_recovered_above_floor", "recall",
            "n_detections", "n_extra", "observing_days", "extras_per_day",
            "scatter_rel", "seconds_detrend_detect", "pass_recall", "pass_extras", "pass"):
    print(f"{key:28s} {result.get(key)}")
print("saved", out_path)
