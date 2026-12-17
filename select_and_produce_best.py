#!/usr/bin/env python3
"""
Read LLOCV scores for every method × variable × time resolution,
pick the method with the lowest RMSE on held-out × test for each variable,
and run map production only for that method + variable with the correct
time coverage:

  monthly / weekly : full 2025
  daily            : 2025-04,2025-05
  six_hourly       : 2025-04
"""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_DIR))

from paths import get_nested_llocv_path
from shared.metrics import compute_metrics

METHODS = ["IDW", "Kriging", "FREI", "GAM", "RFSI", "CNN", "RGI", "SMACNP"]
PARENTS = ["precip_sum", "temp_mean", "wind_mean", "rh_mean", "snow_mean", "swe"]
CHILDREN = ["temp_min", "temp_max", "snow_max", "snow_min"]
VARIABLES = PARENTS + CHILDREN

PRODUCE_CMD = {
    "IDW":     "IDW/produce_idw_maps.py",
    "Kriging": "Kriging/produce_kriging_maps.py",
    "FREI":    "FREI/produce_frei_maps.py",
    "GAM":     "GAM/produce_gam_maps.py",
    "RFSI":    "RFSI/produce_rfsi_maps.py",
    "CNN":     "CNN/produce_cnn_maps.py",
    "RGI":     "RGI/produce_rgi_maps.py",
    "SMACNP":  "SMACNP/produce_smacnp_maps.py",
}

MONTHS = {
    "monthly":    None,                     # full year
    "weekly":     None,                     # full year
    "daily":      "2025-04,2025-05",
    "six_hourly": "2025-04",
}


def rmse_for(method: str, variable: str, time_res: str) -> float | None:
    path = get_nested_llocv_path(method, variable, time_res)
    if not path.exists():
        return None
    try:
        df = pd.read_parquet(path)
    except Exception:
        return None
    if df.empty or "observed" not in df.columns or "predicted" not in df.columns:
        return None
    # Restrict to test split if the column exists
    if "split" in df.columns:
        df = df[df["split"] == "test"]
    if df.empty:
        return None
    m = compute_metrics(df["observed"].to_numpy(), df["predicted"].to_numpy())
    return float(m.get("rmse", float("inf")))


def best_method(variable: str, time_res: str) -> str | None:
    scores = {}
    for m in METHODS:
        r = rmse_for(m, variable, time_res)
        if r is not None and r < float("inf"):
            scores[m] = r
    if not scores:
        return None
    return min(scores, key=scores.get)


def run_produce(method: str, variable: str, time_res: str) -> None:
    script = PRODUCE_CMD[method]
    cmd = [sys.executable, str(CODE_DIR / script),
           "--time-resolution", time_res]
    # Most produce scripts accept --variables (plural) or --variable
    if method in ("FREI", "GAM", "CNN", "SMACNP"):
        cmd += ["--variable", variable]
    else:
        cmd += ["--variables", variable]
    months = MONTHS.get(time_res)
    if months:
        cmd += ["--months", months]
    print(f"  produce {method} {variable} {time_res}: {' '.join(cmd)}")
    subprocess.check_call(cmd, cwd=CODE_DIR)


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--time-resolution", default=None,
                   help="Process only this resolution (monthly|weekly|daily|six_hourly). "
                        "Omit to process all.")
    args = p.parse_args()
    if args.time_resolution:
        resolutions = [args.time_resolution]
    else:
        resolutions = ["monthly", "weekly", "daily", "six_hourly"]
    for res in resolutions:
        print(f"\n=== {res} ===")
        for var in VARIABLES:
            winner = best_method(var, res)
            if winner is None:
                print(f"  {var}: no LLOCV scores found — skip")
                continue
            print(f"  {var}: best = {winner}")
            run_produce(winner, var, res)
    print("\nselect_and_produce_best finished.")


if __name__ == "__main__":
    main()
