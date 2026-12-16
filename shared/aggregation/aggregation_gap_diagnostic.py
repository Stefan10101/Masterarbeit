#!/usr/bin/env python3
"""Diagnostic: how many aggregation bins are rejected by the coverage thresholds.

Replicates the exact threshold logic from aggregation_core.py on the
hourly regridded series (QC/<Var>/full_2020_2025/) and counts how many
periods would be set to NaN.

Run from CODE/:
  python shared/aggregation/aggregation_gap_diagnostic.py
  python shared/aggregation/aggregation_gap_diagnostic.py --resolutions daily six_hourly
  python shared/aggregation/aggregation_gap_diagnostic.py --variables wind_mean temp_mean

Outputs:
  Plots/completeness/aggregation_gap_diagnostic_summary.csv
  Plots/completeness/aggregation_gap_diagnostic_{res}_{var}.parquet
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CODE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_DIR))

from paths import get_plots_root, ensure_dir
from shared.ingest_paths import pipeline_output_dirs
from shared.time_res import TIME_RESOLUTIONS, add_time_res_arg

MIN_PERIOD_COVERAGE = 0.80
PRECIP_MIN_PERIOD_COVERAGE = 0.95

RESAMPLE_RULE = {
    "daily": "D",
    "weekly": "W",
    "monthly": "ME",
    "six_hourly": "6h",
    "half_hourly": "30min",
}

PARENT_VARS = ("temp_mean", "precip_sum", "wind_mean", "rh_mean", "snow_mean")

VAR_FOLDER = {
    "temp_mean": "Temperatur",
    "precip_sum": "Niederschlag",
    "wind_mean": "Wind",
    "rh_mean": "Luftfeuchte",
    "snow_mean": "Schneehoehe",
}


def load_hourly_series(var: str) -> list[tuple[str, pd.Series]]:
    """Return list of (station, hourly Series with DatetimeIndex)."""
    folder = VAR_FOLDER.get(var)
    if folder is None:
        return []
    dirs = pipeline_output_dirs(folder)
    full_dir = dirs["full"]
    if not full_dir.exists():
        print(f"  missing {full_dir}")
        return []

    var_suffix = var.split("_")[0]
    candidates = list(full_dir.glob(f"*/*_{var_suffix}*.parquet"))
    if not candidates:
        candidates = list(full_dir.glob("*/*.parquet"))

    series_list = []
    for pq_path in candidates:
        try:
            df = pd.read_parquet(pq_path, columns=["timestamp", "value"])
        except Exception:
            continue
        if "timestamp" not in df.columns or "value" not in df.columns:
            continue
        df["t"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
        df = df.dropna(subset=["t"]).set_index("t").sort_index()
        s = df["value"]
        if s.empty:
            continue
        series_list.append((pq_path.parent.name, s))
    return series_list


def diagnose_one(res: str, var: str, series_list: list[tuple[str, pd.Series]]) -> tuple[pd.DataFrame, dict]:
    rule = RESAMPLE_RULE.get(res)
    if rule is None:
        print(f"  unsupported resolution {res}")
        return pd.DataFrame(), {}

    is_precip = "precip" in var.lower()
    is_snow = "snow" in var.lower()
    thresh = PRECIP_MIN_PERIOD_COVERAGE if is_precip else MIN_PERIOD_COVERAGE
    # half_hourly bypasses the threshold entirely
    force_enough = res == "half_hourly"

    records = []
    for station, src in series_list:
        try:
            count = src.resample(rule).count()
            expected = src.resample(rule).size()
        except Exception:
            continue
        if count.empty:
            continue

        if force_enough:
            enough = pd.Series(True, index=count.index)
        elif is_snow:
            enough = count >= 1
        else:
            enough = (count / expected.replace(0, np.nan)) >= thresh

        n_bins = int(len(count))
        n_with_any = int((count > 0).sum())
        n_rejected = int((~enough & (count > 0)).sum())  # bins that had data but failed threshold
        n_kept = int(enough.sum())
        frac_rejected = n_rejected / n_with_any if n_with_any else 0.0
        frac_kept = n_kept / n_bins if n_bins else 0.0

        records.append({
            "station": station,
            "n_bins": n_bins,
            "n_bins_with_any": n_with_any,
            "n_bins_rejected": n_rejected,
            "n_bins_kept": n_kept,
            "frac_rejected": frac_rejected,
            "frac_kept": frac_kept,
        })

    detail = pd.DataFrame(records)
    if detail.empty:
        return detail, {}

    summary = {
        "time_resolution": res,
        "variable": var,
        "n_stations": int(len(detail)),
        "threshold": float(thresh) if not force_enough and not is_snow else (0.0 if force_enough else 1.0),
        "median_frac_rejected": float(detail["frac_rejected"].median()),
        "p90_frac_rejected": float(detail["frac_rejected"].quantile(0.90)),
        "mean_frac_rejected": float(detail["frac_rejected"].mean()),
        "frac_stations_rejected_gt_0.05": float((detail["frac_rejected"] > 0.05).mean()),
        "frac_stations_rejected_gt_0.10": float((detail["frac_rejected"] > 0.10).mean()),
        "median_n_bins_rejected": float(detail["n_bins_rejected"].median()),
        "median_n_bins_with_any": float(detail["n_bins_with_any"].median()),
        "median_frac_kept": float(detail["frac_kept"].median()),
    }
    return detail, summary


def main():
    p = argparse.ArgumentParser(description="Count bins rejected by aggregation coverage thresholds")
    add_time_res_arg(p)
    p.add_argument("--resolutions", nargs="*", default=None)
    p.add_argument("--variables", nargs="*", default=list(PARENT_VARS))
    args = p.parse_args()

    wanted = args.resolutions or (
        [args.time_resolution] if args.time_resolution else list(TIME_RESOLUTIONS)
    )
    variables = args.variables
    out_dir = ensure_dir(get_plots_root() / "completeness")

    summaries = []
    for var in variables:
        print(f"\n=== loading hourly series for {var} ===")
        series_list = load_hourly_series(var)
        print(f"  loaded {len(series_list)} stations")
        if not series_list:
            continue
        for res in wanted:
            print(f"  --- {res} ---")
            detail, summary = diagnose_one(res, var, series_list)
            if not summary:
                continue
            summaries.append(summary)
            detail_path = out_dir / f"aggregation_gap_diagnostic_{res}_{var}.parquet"
            detail.to_parquet(detail_path, index=False)
            print(
                f"    stations={summary['n_stations']:4d}  "
                f"med_frac_rejected={summary['median_frac_rejected']:5.3f}  "
                f"p90_frac_rejected={summary['p90_frac_rejected']:5.3f}  "
                f"stations>10%_rej={summary['frac_stations_rejected_gt_0.10']:5.1%}  "
                f"med_n_rejected={summary['median_n_bins_rejected']:6.1f}"
            )
            print(f"    wrote {detail_path.name}")

    if summaries:
        sum_df = pd.DataFrame(summaries)
        sum_path = out_dir / "aggregation_gap_diagnostic_summary.csv"
        sum_df.to_csv(sum_path, index=False)
        print(f"\nwrote {sum_path}")
        print(sum_df.to_string(index=False))
    else:
        print("no results")


if __name__ == "__main__":
    main()
