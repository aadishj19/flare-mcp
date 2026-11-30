"""V4 part (b) scoring stage: run the frozen QPP procedure once on the held-out flares.

The procedure comes from spikes/out/v4b_frozen_procedure.json, written by v4b_tune.py on
the 21 tuning flares only. Nothing is chosen here. Run this once; the result goes into
docs/verification.md whether it passes or fails.

Pass line (fixed before this run): at least 70% of held-out flares come back as a
detection with a period within max(tabulated Error_P, one frequency step) of the table.
"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from v4b_common import analyse_flare, find_lightcurve

ROOT = Path(__file__).resolve().parent
PASS_FRACTION = 0.70
WORKERS = 12

PROCEDURE = json.loads((ROOT / "out" / "v4b_frozen_procedure.json").read_text())


def one(row):
    res = analyse_flare(row["TIC_ID"], row["Start_Time (TBJD)"], row["Duration (days)"], PROCEDURE)
    out = {"tic": int(row["TIC_ID"]), "t_start": row["Start_Time (TBJD)"],
           "tau_tab": int(row["Tau"]), "period_tab": row["Period (s)"],
           "error_p_tab": row["Error_P (s)"], "sigma_tab": row["Err_P"],
           "dbic0_tab": row["BIC_M0_M1"], "dbic2_tab": row["BIC_M2_M1"],
           "detected": res["detected"], "tau_sel": res["selected_tau"],
           "windows_passing": [w["tau"] for w in res["windows"] if w.get("passes")],
           "errors": [w["error"] for w in res["windows"] if w.get("error")]}
    if res["detected"]:
        w = next(w for w in res["windows"] if w["tau"] == res["selected_tau"])
        tol = max(row["Error_P (s)"], row["Period (s)"] ** 2 * w["df_hz"])
        out.update(period=w["period_s"], sigma=w["sigma"], dbic0=w["dbic_0_minus_1"],
                   dbic2=w["dbic_2_minus_1"], n_points=w["n_points"], n_gaps=w["n_gaps"],
                   tol_s=tol, period_ok=bool(abs(w["period_s"] - row["Period (s)"]) <= tol))
    out["reproduced"] = bool(out.get("period_ok", False))
    return out


def main():
    held = pd.read_csv(ROOT / ".data" / "reference" / "v4b_qpp_heldout.csv")
    rows = held.to_dict("records")
    for r in rows:  # download serially first, so the workers only read from disk
        find_lightcurve(r["TIC_ID"], r["Start_Time (TBJD)"])
    with ProcessPoolExecutor(WORKERS) as ex:
        results = list(ex.map(one, rows))
    df = pd.DataFrame(results)
    df.to_csv(ROOT / "out" / "v4b_heldout_result.csv", index=False)
    n = len(df)
    n_rep = int(df["reproduced"].sum())
    print(f"held-out flares               {n}")
    print(f"detected                      {int(df['detected'].sum())}")
    print(f"reproduced (period in tol)    {n_rep}  ({n_rep / n:.3f})")
    print(f"selected tau == tabulated tau {int((df['tau_sel'] == df['tau_tab']).sum())}")
    print(f"windows with errors           {int((df['errors'].str.len() > 0).sum())}")
    print(f"pass (>= {PASS_FRACTION})                 {n_rep / n >= PASS_FRACTION}")
    cols = ["tic", "tau_tab", "tau_sel", "period_tab", "period", "error_p_tab", "sigma_tab",
            "sigma", "dbic0_tab", "dbic0", "dbic2_tab", "dbic2", "windows_passing"]
    print(df[~df["reproduced"]][[c for c in cols if c in df.columns]].round(2).to_string())


if __name__ == "__main__":
    main()
