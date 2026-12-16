#!/usr/bin/env python3
"""Per-station internal timeseries continuity.

Two sources:
  aggregated : post-aggregation panels under Source/aggregated/
  preagg     : post-regrid hourly station series under QC/<Var>/full_2020_2025/
               (input to aggregation; before period-coverage thresholds)

Comparing the two shows whether gaps already exist in the regridded
original data or are introduced by aggregation.

Run from CODE/:
  python shared/aggregation/station_continuity.py
  python shared/aggregation/station_continuity.py --mode preagg
  python shared/aggregation/station_continuity.py --mode both
  python shared/aggregation/station_continuity.py --time-resolution daily --mode both

Outputs under Plots/completeness/:
  station_continuity_summary.csv
  station_continuity_{res}_{var}.parquet
  station_continuity_preagg_summary.csv
  station_continuity_preagg_{var}.parquet
  station_continuity_comparison.csv   (when --mode both)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CODE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_DIR))

from paths import get_aggregated_data_path, get_plots_root, ensure_dir, get_raw_data_dir
from shared.time_res import TIME_RESOLUTIONS, add_time_res_arg
from shared.ingest_paths import pipeline_output_dirs

STEP = {
    "monthly": pd.Timedelta(days=30.4),
    "weekly": pd.Timedelta(days=7),
    "daily": pd.Timedelta(days=1),
    "six_hourly": pd.Timedelta(hours=6),
    "half_hourly": pd.Timedelta(minutes=30),
    "hourly": pd.Timedelta(hours=1),
}

PARENT_VARS = ("temp_mean", "precip_sum", "wind_mean", "rh_mean", "snow_mean")

# Map output variable names to the variable-folder names used under QC/
VAR_FOLDER = {
    "temp_mean": "Temperatur",
    "precip_sum": "Niederschlag",
    "wind_mean": "Wind",
    "rh_mean": "Luftfeuchte",
    "snow_mean": "Schneehoehe",
}


def parse_times(df: pd.DataFrame, time_res: str) -> pd.Series:
    if "time" in df.columns:
        return pd.to_datetime(df["time"], utc=True, errors="coerce")
    col = {
        "weekly": "year_week",
        "daily": "date",
        "monthly": "year_month",
        "six_hourly": "timestamp",
        "half_hourly": "timestamp",
    }.get(time_res)
    if col and col in df.columns:
        if time_res == "weekly":
            return pd.to_datetime(
                df[col].astype(str) + "-1", format="%Y-W%W-%w", utc=True, errors="coerce"
            )
        if time_res == "monthly":
            return pd.to_datetime(df[col].astype(str) + "-01", utc=True, errors="coerce")
        return pd.to_datetime(df[col], utc=True, errors="coerce")
    for c in ("timestamp", "date", "year_month", "year_week"):
        if c in df.columns:
            return pd.to_datetime(df[c], utc=True, errors="coerce")
    raise ValueError(f"no usable time column in {list(df.columns)}")


def station_col(cols: list[str]) -> str | None:
    for c in ("station_name", "station_id", "name"):
        if c in cols:
            return c
    return None


def gap_stats(times: np.ndarray, step: pd.Timedelta) -> tuple[int, int, int, float]:
    """Return (n_gaps, max_gap_steps, longest_run, mean_gap_steps)."""
    if len(times) < 2:
        return 0, 0, len(times), 0.0
    t = times.astype("datetime64[ns]").astype(np.int64)
    step_ns = int(step.total_seconds() * 1e9)
    diffs = np.diff(t)
    gap_mask = diffs > (step_ns * 1.5)
    n_gaps = int(gap_mask.sum())
    if n_gaps == 0:
        return 0, 0, len(times), 0.0
    gap_steps = diffs[gap_mask] // step_ns
    max_gap = int(np.max(gap_steps))
    mean_gap = float(np.mean(gap_steps))
    break_idx = np.where(gap_mask)[0] + 1
    runs = np.diff(np.concatenate(([0], break_idx, [len(times)])))
    longest = int(runs.max())
    return n_gaps, max_gap, longest, mean_gap


def summarise_detail(detail: pd.DataFrame, res: str, var: str) -> dict:
    if detail.empty:
        return {}
    return {
        "source": "aggregated" if res != "hourly" else "preagg",
        "time_resolution": res,
        "variable": var,
        "n_stations": int(len(detail)),
        "median_coverage_span": float(detail["coverage_span"].median()),
        "p10_coverage_span": float(detail["coverage_span"].quantile(0.10)),
        "mean_coverage_span": float(detail["coverage_span"].mean()),
        "frac_span_gt_0.95": float((detail["coverage_span"] > 0.95).mean()),
        "frac_span_gt_0.80": float((detail["coverage_span"] > 0.80).mean()),
        "median_n_gaps": float(detail["n_gaps"].median()),
        "p90_n_gaps": float(detail["n_gaps"].quantile(0.90)),
        "median_max_gap_steps": float(detail["max_gap_steps"].median()),
        "p90_max_gap_steps": float(detail["max_gap_steps"].quantile(0.90)),
        "median_mean_gap_steps": float(detail["mean_gap_steps"].median()),
        "median_longest_run": float(detail["longest_run"].median()),
        "median_span_steps": float(detail["span_steps"].median()),
        "median_missing_in_span": float(detail["missing_in_span"].median()),
    }


def analyse_aggregated(res: str, var: str) -> tuple[pd.DataFrame, dict]:
    path = get_aggregated_data_path(None, res)
    if not path.exists():
        print(f"MISSING  {res}  {path}")
        return pd.DataFrame(), {}

    try:
        import pyarrow.parquet as pq
        schema = pq.read_schema(path)
        cols = schema.names
    except Exception:
        df_head = pd.read_parquet(path)
        cols = list(df_head.columns)
        del df_head

    sid = station_col(cols)
    if sid is None:
        print(f"  {res}/{var}: no station column")
        return pd.DataFrame(), {}

    time_candidates = ["time", "timestamp", "date", "year_month", "year_week"]
    tcol = next((c for c in time_candidates if c in cols), None)
    if tcol is None or var not in cols:
        print(f"  {res}/{var}: missing time or variable column")
        return pd.DataFrame(), {}

    usecols = [sid, tcol, var]
    df = pd.read_parquet(path, columns=usecols)
    df["t"] = parse_times(df, res)

    valid_mask = df["t"].notna() & df[var].notna()
    valid_df = df.loc[valid_mask, [sid, "t"]]
    if valid_df.empty:
        print(f"  {res}/{var}: no valid rows")
        return pd.DataFrame(), {}

    step = STEP[res]
    records = []
    for station, g in valid_df.groupby(sid, sort=False):
        times = np.sort(g["t"].to_numpy())
        n_obs = len(times)
        if n_obs == 0:
            continue
        t_first = pd.Timestamp(times[0])
        t_last = pd.Timestamp(times[-1])
        span_steps = max(1, int(round((t_last - t_first) / step)) + 1)
        coverage_span = n_obs / span_steps if span_steps else np.nan
        missing_in_span = span_steps - n_obs
        n_gaps, max_gap, longest, mean_gap = gap_stats(times, step)
        records.append({
            "station": station,
            "n_obs": n_obs,
            "t_first": t_first,
            "t_last": t_last,
            "span_steps": span_steps,
            "coverage_span": coverage_span,
            "missing_in_span": missing_in_span,
            "n_gaps": n_gaps,
            "max_gap_steps": max_gap,
            "mean_gap_steps": mean_gap,
            "longest_run": longest,
        })

    detail = pd.DataFrame(records)
    return detail, summarise_detail(detail, res, var)


def analyse_preagg(var: str) -> tuple[pd.DataFrame, dict]:
    """Analyse the hourly regridded series that feed aggregation."""
    folder = VAR_FOLDER.get(var)
    if folder is None:
        print(f"  preagg/{var}: no folder mapping")
        return pd.DataFrame(), {}

    dirs = pipeline_output_dirs(folder)
    full_dir = dirs["full"]
    if not full_dir.exists():
        print(f"  preagg/{var}: missing {full_dir}")
        return pd.DataFrame(), {}

    # expected filename pattern: <station>/<station>_<var_lower>.parquet
    var_suffix = var.split("_")[0]  # temp, precip, wind, rh, snow
    # more precise: pipelines use VARIABLE.lower() which is often the short name
    candidates = list(full_dir.glob(f"*/*_{var_suffix}*.parquet"))
    if not candidates:
        # fallback: any parquet
        candidates = list(full_dir.glob("*/*.parquet"))
    if not candidates:
        print(f"  preagg/{var}: no station parquets in {full_dir}")
        return pd.DataFrame(), {}

    step = STEP["hourly"]
    records = []
    for pq_path in candidates:
        try:
            df = pd.read_parquet(pq_path, columns=["timestamp", "value"])
        except Exception:
            continue
        if "timestamp" not in df.columns or "value" not in df.columns:
            continue
        df["t"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
        valid = df["t"].notna() & df["value"].notna()
        times = np.sort(df.loc[valid, "t"].to_numpy())
        n_obs = len(times)
        if n_obs == 0:
            continue
        station = pq_path.parent.name
        t_first = pd.Timestamp(times[0])
        t_last = pd.Timestamp(times[-1])
        span_steps = max(1, int(round((t_last - t_first) / step)) + 1)
        coverage_span = n_obs / span_steps if span_steps else np.nan
        missing_in_span = span_steps - n_obs
        n_gaps, max_gap, longest, mean_gap = gap_stats(times, step)
        records.append({
            "station": station,
            "n_obs": n_obs,
            "t_first": t_first,
            "t_last": t_last,
            "span_steps": span_steps,
            "coverage_span": coverage_span,
            "missing_in_span": missing_in_span,
            "n_gaps": n_gaps,
            "max_gap_steps": max_gap,
            "mean_gap_steps": mean_gap,
            "longest_run": longest,
        })

    detail = pd.DataFrame(records)
    return detail, summarise_detail(detail, "hourly", var)


def print_summary_line(summary: dict) -> None:
    print(
        f"  {summary['variable']:12s}  stations={summary['n_stations']:4d}  "
        f"med_span={summary['median_coverage_span']:5.3f}  "
        f"p10_span={summary['p10_coverage_span']:5.3f}  "
        f">95%={summary['frac_span_gt_0.95']:5.1%}  "
        f"med_gaps={summary['median_n_gaps']:5.1f}  "
        f"med_maxgap={summary['median_max_gap_steps']:6.0f}  "
        f"med_longest={summary['median_longest_run']:6.0f}"
    )


def main():
    p = argparse.ArgumentParser(description="Station timeseries internal continuity and gaps")
    add_time_res_arg(p)
    p.add_argument("--resolutions", nargs="*", default=None)
    p.add_argument("--variables", nargs="*", default=list(PARENT_VARS))
    p.add_argument("--mode", choices=["aggregated", "preagg", "both"], default="aggregated",
                   help="aggregated = post-aggregation panels; preagg = hourly QC series; both = compare")
    args = p.parse_args()

    wanted = args.resolutions or (
        [args.time_resolution] if args.time_resolution else list(TIME_RESOLUTIONS)
    )
    variables = args.variables
    out_dir = ensure_dir(get_plots_root() / "completeness")

    agg_summaries = []
    pre_summaries = []
    pre_details = {}

    if args.mode in ("aggregated", "both"):
        print("\n=== aggregated ===")
        for res in wanted:
            print(f"\n--- {res} ---")
            for var in variables:
                detail, summary = analyse_aggregated(res, var)
                if not summary:
                    continue
                agg_summaries.append(summary)
                detail_path = out_dir / f"station_continuity_{res}_{var}.parquet"
                detail.to_parquet(detail_path, index=False)
                print_summary_line(summary)
                print(f"    wrote {detail_path.name}")

    if args.mode in ("preagg", "both"):
        print("\n=== pre-aggregation (hourly regridded) ===")
        for var in variables:
            detail, summary = analyse_preagg(var)
            if not summary:
                continue
            pre_summaries.append(summary)
            pre_details[var] = detail
            detail_path = out_dir / f"station_continuity_preagg_{var}.parquet"
            detail.to_parquet(detail_path, index=False)
            print_summary_line(summary)
            print(f"    wrote {detail_path.name}")

    # write summaries
    if agg_summaries:
        sum_df = pd.DataFrame(agg_summaries)
        sum_path = out_dir / "station_continuity_summary.csv"
        sum_df.to_csv(sum_path, index=False)
        print(f"\nwrote {sum_path}")
    if pre_summaries:
        sum_df = pd.DataFrame(pre_summaries)
        sum_path = out_dir / "station_continuity_preagg_summary.csv"
        sum_df.to_csv(sum_path, index=False)
        print(f"wrote {sum_path}")

    # comparison when both
    if args.mode == "both" and agg_summaries and pre_summaries:
        print("\n=== comparison (aggregated vs pre-agg hourly) ===")
        # simple side-by-side of summary medians
        # for a more precise per-station join the user can load the detail parquets
        comp_rows = []
        for var in variables:
            pre = next((s for s in pre_summaries if s["variable"] == var), None)
            if pre is None:
                continue
            for res in wanted:
                agg = next((s for s in agg_summaries
                            if s["variable"] == var and s["time_resolution"] == res), None)
                if agg is None:
                    continue
                comp_rows.append({
                    "variable": var,
                    "time_resolution": res,
                    "preagg_median_coverage_span": pre["median_coverage_span"],
                    "agg_median_coverage_span": agg["median_coverage_span"],
                    "delta_median_coverage_span": agg["median_coverage_span"] - pre["median_coverage_span"],
                    "preagg_median_n_gaps": pre["median_n_gaps"],
                    "agg_median_n_gaps": agg["median_n_gaps"],
                    "delta_median_n_gaps": agg["median_n_gaps"] - pre["median_n_gaps"],
                    "preagg_frac_gt_0.95": pre["frac_span_gt_0.95"],
                    "agg_frac_gt_0.95": agg["frac_span_gt_0.95"],
                })
        if comp_rows:
            comp = pd.DataFrame(comp_rows)
            comp_path = out_dir / "station_continuity_comparison.csv"
            comp.to_csv(comp_path, index=False)
            print(comp.to_string(index=False))
            print(f"\nwrote {comp_path}")
            print("\nPositive delta_median_n_gaps means aggregation introduced extra gaps.")
            print("Negative delta_median_coverage_span means aggregation reduced internal continuity.")


if __name__ == "__main__":
    main()
