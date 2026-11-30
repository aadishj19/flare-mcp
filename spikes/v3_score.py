"""V3 scoring stage: run the frozen 20-second settings once on the held-out data.

The settings come from spikes/out/v3_frozen_settings.json, written by v3_tune.py on the
tuning data only. Nothing is chosen here. Run this once; the result goes into
docs/verification.md whether it passes or fails.

Pass lines (fixed before this run), each scored separately:
  - at least 80% of AU Mic sector 95's 2-minute detections are recovered at 20 s;
  - at least 80% of the held-out stars' catalogue flares are recovered (pooled);
  - at most 2 mirrored false alarms per observing day on every held-out light curve.

Stage 1 downloads and scores recall, one process per star, so no two processes fetch the
same file. Stage 2 runs the mirrored false-alarm test on files that are then on disk.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import v3_common as v3

ROOT = Path(__file__).resolve().parent
CATALOGUE = ROOT / ".data" / "reference" / "paper_flare_detections.csv"
AU_MIC, AU_MIC_SECTOR = 441420236, 95
HELD_OUT_STARS = [167551757, 47579336, 150359500, 358176584, 25118964]
PASS_RECALL = 0.80
PASS_MIRRORED_PER_DAY = 2.0
WORKERS = 10

FROZEN = json.loads((ROOT / "out" / "v3_frozen_settings.json").read_text())
S20, S2 = FROZEN["settings"], FROZEN["settings_2min_reference"]
OUT_NAME = "v3_heldout_result.json"

# `python v3_score.py strict` scores the stricter combination instead. It is row W2_mw60 of
# the tuning grid (default quality mask, gp_bin_factor 10), picked on the tuning data before
# any held-out result was seen: 42 of 45 on AU Mic sector 27 with 9 mirrored false alarms in
# total, against 44 of 45 with 149 for the frozen settings.
if len(sys.argv) > 1 and sys.argv[1] == "strict":
    S20 = {"clean": {"exptime": 20, "quality_bitmask": "default", "flux_column": "pdcsap_flux"},
           "detrend": {"gp_bin_factor": 10},
           "find_flares": {"N1": 3, "N2": 2, "N3": 3, "max_window": 60, "minsep": 3}}
    OUT_NAME = "v3_heldout_result_strict.json"


def stage1(task):
    if task == "aumic":
        return "aumic", v3.recall_vs_2min(AU_MIC, AU_MIC_SECTOR, S20, S2)
    return task, v3.recall_vs_catalogue(task, CATALOGUE, S20)


def stage2(pair):
    tic, sector = pair
    r = v3.false_alarms_mirrored(tic, sector, S20)
    r.pop("detections", None)
    return r


def main():
    with ProcessPoolExecutor(WORKERS) as ex:
        s1 = dict(ex.map(stage1, ["aumic"] + HELD_OUT_STARS))
    aumic = s1["aumic"]
    stars = {t: s1[t] for t in HELD_OUT_STARS}
    pairs = [(AU_MIC, AU_MIC_SECTOR)]
    for tic, res in stars.items():
        pairs += [(tic, p["sector"]) for p in res["per_sector"]]
    with ProcessPoolExecutor(WORKERS) as ex:
        mirrored = list(ex.map(stage2, pairs))

    n_cat = sum(p["n_catalogue"] for r in stars.values() for p in r["per_sector"])
    n_rec = sum(p["n_recovered"] for r in stars.values() for p in r["per_sector"])
    worst = max(mirrored, key=lambda m: m["mirrored_per_day"])
    total_fa = sum(m["n_mirrored_detections"] for m in mirrored)
    total_days = sum(m["observing_days"] for m in mirrored)

    out = {"aumic_s95": aumic, "catalogue_stars": stars, "mirrored": mirrored,
           "catalogue_pooled": {"n_catalogue": n_cat, "n_recovered": n_rec}}
    (ROOT / "out" / OUT_NAME).write_text(json.dumps(out, indent=2, default=str))

    print("AU Mic S95 2-min vs 20 s:", {k: v for k, v in aumic.items() if not isinstance(v, (list, dict))})
    for tic, res in stars.items():
        c = sum(p["n_catalogue"] for p in res["per_sector"])
        r = sum(p["n_recovered"] for p in res["per_sector"])
        print(f"TIC {tic}: {r} of {c} catalogue flares, {len(res['per_sector'])} sectors")
    print(f"catalogue pooled: {n_rec} of {n_cat} ({n_rec / n_cat:.3f})")
    print(f"mirrored false alarms: {total_fa} in {total_days:.1f} days over {len(mirrored)} light curves "
          f"({total_fa / total_days:.3f} per day pooled)")
    print(f"worst light curve: TIC {worst['tic']} S{worst['sector']} {worst['mirrored_per_day']:.2f} per day")
    print("pass catalogue recall:", n_rec / n_cat >= PASS_RECALL)
    print("pass mirrored:", worst["mirrored_per_day"] <= PASS_MIRRORED_PER_DAY)
    print("(AU Mic recall pass line: recall >= 0.80, see the first line)")


if __name__ == "__main__":
    main()
