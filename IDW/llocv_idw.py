#!/usr/bin/env python3
"""
Held-out scoring for IDW.

Donors = pool stations, targets = held-out stations,
scored only on test quarters. Uses the global (p, Fz, k) from tune_idw.py.

Writes the predictions parquet and prints RMSE/MAE/NSE/KGE overall and by quarter.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed
from sklearn.neighbors import KDTree
from tqdm import tqdm

SCRIPT_DIR = Path(__file__).resolve().parent
CODE_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(CODE_DIR))
sys.path.insert(0, str(SCRIPT_DIR))

from idw_core import interpolate_idw
from idw_data import load_config, load_global_params, load_panel, print_metrics, hyper_source
from paths import get_llocv_path
from shared.splits.evaluation_sets import (
    apply_evaluation_protocol,
    load_holdout,
    load_quarter_splits,
    quarter_of,
)
from shared.time_res import add_hours_arg, add_time_res_arg, apply_time_res, variables_from_cfg, cap_score_split
from shared.metrics import compute_metrics as eval_metrics, print_eval


TRACE = {
    "precip_sum": {"six_hourly": 0.2, "half_hourly": 0.05, "daily": 0.1, "weekly": 0.7, "monthly": 1.0},
    "snow_mean": {"six_hourly": 0.5, "half_hourly": 0.5, "daily": 0.5, "weekly": 1.0, "monthly": 1.0},
}


def score_field(donors: pd.DataFrame, targets: pd.DataFrame, params: dict,
                var: str = "", trace: float = 1.0) -> pd.DataFrame:
    if len(donors) < 5 or len(targets) < 1:
        return pd.DataFrame()
    k = min(int(params["k"]), len(donors))
    tree = KDTree(donors[["x", "y"]].to_numpy())
    pred = interpolate_idw(
        station_values=donors["value"].to_numpy(),
        station_coords=donors[["x", "y"]].to_numpy(),
        station_elev=donors["elev"].to_numpy(),
        target_coords=targets[["x", "y"]].to_numpy(),
        target_elev=targets["elev"].to_numpy(),
        tree=tree,
        p=float(params["p"]), Fz=float(params["Fz"]), k=k,
        var=var, trace=trace,
    )
    out = targets[["station_name", "x", "y", "time"]].copy()
    out["observed"] = targets["value"].to_numpy()
    out["predicted"] = pred
    out["quarter"] = out["time"].map(quarter_of)
    out["split"] = "test"
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variables", nargs="+", default=None)
    p.add_argument("--months", default=None)
    p.add_argument("--max-times", type=int, default=0,
                   help="cap timestamps (0 = no cap). half_hourly samples whole days.")
    p.add_argument("--jobs", type=int, default=None,
                   help="parallel test timestamps (default: half the logical cores)")
    add_time_res_arg(p)
    add_hours_arg(p)
    args = p.parse_args()

    cfg = load_config()
    time_res = apply_time_res(cfg, args)
    domain = cfg.get("domain", {}).get("preset", "full")
    variables = variables_from_cfg(cfg, args.variables)
    test_quarters = set(load_quarter_splits()["test"])

    print("=" * 72)
    print(f"IDW held-out scoring | {time_res} | test quarters={sorted(test_quarters)}")
    print("=" * 72)

    for var in variables:
        held_out, _pool = load_holdout(variable=var)
        held_set = set(held_out)
        panel = load_panel(cfg, var, hours=getattr(args, 'hours', None))
        tagged, _, _, _ = apply_evaluation_protocol(panel, variable=var)
        if args.months and args.months != "all":
            from idw_data import subset_times
            tagged = subset_times(tagged, args.months)
        if args.max_times:
            tagged = cap_score_split(tagged, args.max_times, time_res)

        src = hyper_source(cfg, var)
        params = load_global_params(time_res, src)
        times = sorted(tagged.loc[tagged["quarter"].isin(test_quarters), "time"].unique())
        n_jobs = int(args.jobs) if args.jobs is not None else max(1, (os.cpu_count() or 1) // 2)
        print(f"\n----- {var}  {len(times)} test timestamps  jobs={n_jobs} -----")
        trace = TRACE.get(var, {}).get(time_res, 1.0)

        def one(t):
            field = tagged[tagged["time"] == t]
            donors = field[~field["station_name"].isin(held_set)]
            targets = field[field["station_name"].isin(held_set)]
            return score_field(donors, targets, params, var=var, trace=trace)

        if n_jobs == 1:
            parts = [one(t) for t in tqdm(times, desc=f"  {var}")]
        else:
            parts = Parallel(n_jobs=n_jobs, backend="threading")(
                delayed(one)(t) for t in tqdm(times, desc=f"  {var}")
            )
        parts = [p for p in parts if len(p)]

        if not parts:
            print(f"  [WARN] no scored rows for {var}")
            continue

        pred = pd.concat(parts, ignore_index=True)
        out = get_llocv_path(
            "IDW", domain, var, 1000,
            start_date=str(cfg["start_date"]),
            end_date=str(cfg["end_date"]),
            time_resolution=time_res,
        )
        pred.to_parquet(out, index=False)
        print(f"  wrote {out.name}  ({len(pred)} rows)")
        print_metrics(pred, by="quarter")
        if "split" in pred.columns and (pred["split"] == "test").any():
            part = pred[pred["split"] == "test"]
            print_eval(eval_metrics(part["observed"], part["predicted"], var, time_res), prefix="  test ")

    print("\nDone.")


if __name__ == "__main__":
    main()
