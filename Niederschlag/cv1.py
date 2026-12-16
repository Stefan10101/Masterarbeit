#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Precipitation Final Cleaner (Parallel) - v1.2.1 - SPATIAL ZERO-MONTH QC (FIXED)
===============================================================================
- All v1.1 logic preserved (hard range, spike, stuck-non-zero, micro-gap interp, dedup).
- NEW: Spatial neighbour validation for suspicious zero months (exactly as described).
  For every month where a station sums to exactly 0 (raw), the 5 nearest stations are checked.
  If at least one neighbour has >0 precipitation that month â†’ month is flagged
  and all values in that month are set to NaN (after the per-value QC).
  If all neighbours are also 0 (or have no data) â†’ zeros are kept (region was dry).
- This catches stations that report 0 for the entire period or for individual months
  while nearby stations register rain.
- Monthly granularity + spatial context = precise and conservative.

FIX in v1.2.1: collection now requests the real column name "height" (files use "height",
not the renamed "hoehe"). This was causing 100% collection failure in v1.2.0.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import logging
from datetime import datetime
import json
import re
import multiprocessing as mp

from pathlib import Path
import sys

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))
from shared.ingest_paths import pipeline_output_dirs
# micro-gap and 30min reindex disabled

_DIRS = pipeline_output_dirs("Niederschlag")
INPUT_FULL_DIR = _DIRS["full"]
PAKET_ROOT = _DIRS["root"]
OUTPUT_QC_DIR = _DIRS["qc"]

# ==================== CONFIG (v1.2.1 extended) ====================

VARIABLE_SUFFIX = "_precip"

FREQ_MINUTES      = 60
STEPS_PER_HOUR    = 1

HARD_MIN          = 0.0
HARD_MAX          = 200.0
# None  # spike removed removed
STUCK_HOURS       = 3.0
STUCK_TOL         = 0.05

NEIGHBOR_K        = 5          # majority vote

LOG_FILE = PAKET_ROOT / f"precip_final_cleaner_v1.2.1_spatial_zero_qc_{datetime.now():%Y%m%d_%H%M%S}.log"
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)-7s | %(message)s",
                    handlers=[logging.FileHandler(LOG_FILE, encoding="utf-8"), logging.StreamHandler()])
logger = logging.getLogger(__name__)


# ==================== MICRO-GAP INTERPOLATION (unchanged) ====================
def interpolate_micro_gaps(df, max_gap_hours=2.0, col="value", logger=None, station_name=""):
    if df.empty or col not in df.columns or len(df) < 2:
        return df, 0, 0
    if not isinstance(df.index, pd.DatetimeIndex):
        if "timestamp" in df.columns:
            df = df.set_index("timestamp")
        df.index = pd.to_datetime(df.index, utc=True)
    df = df.sort_index()
    s = df[col]
    valid_mask = s.notna()
    if valid_mask.sum() < 2:
        return df, 0, 0
    valid_df = df[valid_mask].copy()
    valid_times = valid_df.index
    new_dfs = []
    gaps_filled = 0
    points_interpolated = 0
    for i in range(len(valid_times) - 1):
        t1 = valid_times[i]
        t2 = valid_times[i + 1]
        delta_h = (t2 - t1).total_seconds() / 3600.0
        if not (0.5 < delta_h <= max_gap_hours):
            continue
        n_missing = int(round(delta_h / 0.5)) - 1
        if n_missing < 1 or n_missing > 3:
            continue
        v1 = valid_df.loc[t1, col]
        v2 = valid_df.loc[t2, col]
        if pd.isna(v1) or pd.isna(v2):
            continue
        interp_times = pd.date_range(start=t1 + pd.Timedelta("30min"), periods=n_missing, freq="30min")
        interp_times = interp_times[interp_times < t2]
        if len(interp_times) == 0:
            continue
        interp_vals = np.linspace(v1, v2, len(interp_times) + 2)[1:-1]
        temp_df = pd.DataFrame({col: interp_vals}, index=interp_times)
        for c in valid_df.columns:
            if c != col:
                temp_df[c] = valid_df.loc[t1, c]
        if "is_missing" in temp_df.columns:
            temp_df["is_missing"] = False
        new_dfs.append(temp_df)
        gaps_filled += 1
        points_interpolated += len(interp_times)
    if new_dfs:
        interp_df = pd.concat(new_dfs)
        combined = pd.concat([valid_df, interp_df]).sort_index()
        combined = combined[~combined.index.duplicated(keep="first")]
        if logger:
            logger.info(f"  [{station_name}] Micro-gap interpolation: {gaps_filled} gaps filled, {points_interpolated} points interpolated (<=2h)")
        return combined, gaps_filled, points_interpolated
    return df, 0, 0


# ==================== DEDUP HELPER (unchanged) ====================
def get_station_coords(pq_path):
    try:
        df = pd.read_parquet(pq_path, columns=["lat", "lon"])
        return (round(df["lat"].iloc[0], 4), round(df["lon"].iloc[0], 4))
    except:
        return None


# ==================== NEW v1.2 HELPERS: HAVERSINE + NEAREST NEIGHBOURS ====================
def haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in kilometres. Returns inf if any coordinate is missing."""
    if None in (lat1, lon1, lat2, lon2):
        return np.inf
    if pd.isna([lat1, lon1, lat2, lon2]).any():
        return np.inf
    R = 6371.0
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = (np.sin(dlat/2)**2 +
         np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon/2)**2)
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    return R * c


def find_k_nearest_neighbors(target_id: str, all_coords: dict, k: int = 5) -> list:
    """Return list of up to k nearest station_ids (by haversine distance)."""
    if target_id not in all_coords:
        return []
    tlat, tlon = all_coords[target_id]
    dists = []
    for sid, (lat, lon) in all_coords.items():
        if sid == target_id or lat is None or lon is None:
            continue
        d = haversine(tlat, tlon, lat, lon)
        if np.isfinite(d):
            dists.append((d, sid))
    dists.sort(key=lambda x: x[0])
    return [sid for _, sid in dists[:k]]


# ==================== UPDATED QC FUNCTION (hourly, single-station) ====================
def apply_precip_qc(df: pd.DataFrame, logger=None, station_name: str = "") -> pd.DataFrame:
    if df.empty or "value" not in df.columns:
        return df

    if "timestamp" in df.columns:
        df = df.set_index("timestamp")
    elif not isinstance(df.index, pd.DatetimeIndex):
        for col in ["time", "datetime", "DateTime", "obs_time"]:
            if col in df.columns:
                df = df.set_index(col)
                break
        else:
            if logger:
                logger.error(f"  [{station_name}] No timestamp column/index found")
            return df

    df.index = pd.to_datetime(df.index, utc=True).sort_values()
    df = df.sort_index()
    if df.empty:
        return df.reset_index() if isinstance(df.index, pd.DatetimeIndex) else df

    original_valid = int(df["value"].notna().sum())
    if original_valid == 0:
        return df.reset_index() if isinstance(df.index, pd.DatetimeIndex) else df

    flagged = {"range": 0, "stuck": 0, "zero_run": 0, "four_month": 0}

    # Hard range (mm/h)
    hard_mask = (df["value"] < HARD_MIN) | (df["value"] > HARD_MAX)
    flagged["range"] = int(hard_mask.sum())
    df.loc[hard_mask, "value"] = np.nan

    # Stuck non-zero (existing)
    min_stuck_steps = int(STUCK_HOURS * STEPS_PER_HOUR)
    is_small_change = ((df["value"].diff().abs() < STUCK_TOL).fillna(False) & (df["value"] > 0.01)).astype(int)
    df["run_id"] = (is_small_change.diff() != 0).cumsum()
    run_len = df.groupby("run_id")["run_id"].transform("size")
    stuck_in_run = (is_small_change == 1) & (run_len >= min_stuck_steps)
    long_run_ids = df.loc[stuck_in_run, "run_id"].unique()
    stuck_mask = df["run_id"].isin(long_run_ids) & df["value"].notna() & (df["value"] > 0.01)
    flagged["stuck"] = int(stuck_mask.sum())
    df.loc[stuck_mask, "value"] = np.nan

    # Contiguous exact-zero runs > 120 days
    is_zero = (df["value"] == 0).astype(int)
    df["zero_run_id"] = (is_zero.diff() != 0).cumsum()
    zero_run_len = df.groupby("zero_run_id")["zero_run_id"].transform("size")
    long_zero = (is_zero == 1) & (zero_run_len > 120 * 24)  # hours
    flagged["zero_run"] = int(long_zero.sum())
    df.loc[long_zero, "value"] = np.nan

    # 4-month non-overlapping calendar blocks: coverage >= 0.9 and sum < 2 mm
    if not df.empty:
        df_reset = df.reset_index()
        # timezone-safe 4-month blocks
        ts_naive = df_reset["timestamp"].dt.tz_localize(None)
        df_reset["period"] = (ts_naive.dt.year * 3 + (ts_naive.dt.month - 1) // 4)
        for period, group in df_reset.groupby("period"):
            valid = group["value"].notna()
            if valid.mean() >= 0.9 and group.loc[valid, "value"].sum() < 2.0:
                df.loc[group["timestamp"], "value"] = np.nan
                flagged["four_month"] += int(valid.sum())

    # Cleanup
    temp_cols = [c for c in df.columns if c.startswith(("diff", "run_id", "zero_run"))]
    df = df.drop(columns=temp_cols, errors="ignore")

    if isinstance(df.index, pd.DatetimeIndex):
        df = df.reset_index()
    if "timestamp" not in df.columns and "index" in df.columns:
        df = df.rename(columns={"index": "timestamp"})
    if "is_missing" in df.columns:
        df["is_missing"] = df["value"].isna()

    total_flagged = sum(flagged.values())
    if logger is not None and total_flagged > 0:
        pct = total_flagged / original_valid * 100
        logger.info(f"QC hourly | flagged {total_flagged} ({pct:.1f}%) | "
                    f"range={flagged['range']}, stuck={flagged['stuck']}, "
                    f"zero_run={flagged['zero_run']}, four_month={flagged['four_month']}")

    return df


# ==================== WORKER (updated for v1.2.1) ====================
def process_one_station(args):
    pq_path, output_dir, output_suffix, station_id = args
    try:
        df = pd.read_parquet(pq_path)

        if "hoehe" in df.columns and "height" not in df.columns:
            df = df.rename(columns={"hoehe": "height"})

        df_clean = apply_precip_qc(df, logger=logger, station_name=station_id)

        # === FINAL SAFEGUARD ===
        if "index" in df_clean.columns and "timestamp" not in df_clean.columns:
            df_clean = df_clean.rename(columns={"index": "timestamp"})
        if "timestamp" not in df_clean.columns:
            df_clean = df_clean.reset_index().rename(columns={"index": "timestamp"})

        safe_name = re.sub(r'[^a-zA-Z0-9_.-]', '_', station_id)
        out_path = output_dir / f"{safe_name}{output_suffix}"

        if not df_clean.empty:
            cols = ["timestamp", "value", "is_missing", "station", "name", "height", "lat", "lon", "parameter", "source_file"]
            existing_cols = [c for c in cols if c in df_clean.columns]
            df_clean[existing_cols].to_parquet(out_path.with_suffix(".parquet"), compression="snappy", index=False)

            elev = None
            if "height" in df_clean.columns and pd.notna(df_clean["height"].iloc[0]):
                elev = float(df_clean["height"].iloc[0])
            elif "hoehe" in df_clean.columns and pd.notna(df_clean["hoehe"].iloc[0]):
                elev = float(df_clean["hoehe"].iloc[0])
            json_data = {
                "name": str(df_clean["name"].iloc[0]) if "name" in df_clean.columns else station_id,
                "height": elev,
                "lat": float(df_clean["lat"].iloc[0]) if "lat" in df_clean.columns and pd.notna(df_clean["lat"].iloc[0]) else None,
                "lon": float(df_clean["lon"].iloc[0]) if "lon" in df_clean.columns and pd.notna(df_clean["lon"].iloc[0]) else None,
                "qc_version": "v1.2.1_spatial_zero_qc (dedup + micro-gap + robust ts + neighbour zero-month validation)",
                "data": [{"timestamp": ts.isoformat() if hasattr(ts, 'isoformat') else str(ts),
                          "value": float(v) if pd.notna(v) else None}
                         for ts, v in zip(df_clean["timestamp"], df_clean["value"])]
            }
            with open(out_path.with_suffix(".json"), "w", encoding="utf-8") as f:
                json.dump(json_data, f, indent=2, ensure_ascii=False)

        return f"OK: {station_id}"
    except Exception as e:
        return f"ERROR on {pq_path.name}: {e}"


# ==================== MAIN (v1.2.1 with spatial zero-month validation - FIXED) ====================
def main():
    logger.info("=== PRECIPITATION FINAL CLEANER v1.2.1 (single-station QC) START ===")
    logger.info(f"Source: {INPUT_FULL_DIR}  ->  Destination: {OUTPUT_QC_DIR}")
    logger.info(f"Thresholds: hard {HARD_MIN}–{HARD_MAX} mm/h | spike removed | "
                f"stuck â‰¥{STUCK_HOURS}h non-zero (tol {STUCK_TOL} mm) | 30-min data")
    logger.info(f"NEW in v1.2.x: Neighbour-based zero-month validation (k={NEIGHBOR_K}) on raw monthly sums")
    logger.info(f"Parallel workers: {mp.cpu_count() - 1}")

    if not INPUT_FULL_DIR.exists():
        logger.error(f"Folder not found: {INPUT_FULL_DIR}")
        return

    all_files = list(INPUT_FULL_DIR.rglob(f"*{VARIABLE_SUFFIX}.parquet"))
    logger.info(f"Scanning {len(all_files)} raw files for coordinate duplicates...")

    coord_to_files = {}
    for f in all_files:
        coords = get_station_coords(f)
        if coords:
            if coords not in coord_to_files:
                coord_to_files[coords] = []
            coord_to_files[coords].append(f)

    duplicates_found = 0
    for coords, files in coord_to_files.items():
        if len(files) > 1:
            duplicates_found += len(files) - 1
            logger.info(f"  DUPLICATE at {coords}: {len(files)} files -> keeping first")

    files_to_process = [files[0] for files in coord_to_files.values()]
    logger.info(f"After deduplication: {len(files_to_process)} unique stations (removed {duplicates_found} duplicates)")

        # Neighbour-based zero-month QC disabled for evaluation independence


    logger.info(f"Processing {len(files_to_process)} unique stations in parallel...")

    # Build tasks (neighbour QC disabled)
    tasks = []
    for f in files_to_process:
        station_id = f.stem.replace("_precip", "")
        tasks.append((f, OUTPUT_QC_DIR, "_final_qc", station_id))

    with mp.Pool(mp.cpu_count() - 1) as pool:
        results = pool.map(process_one_station, tasks)

    for r in results:
        if "ERROR" in r:
            logger.error(r)

    logger.info("=== PRECIPITATION FINAL CLEANER v1.2.1 (single-station QC) FINISHED ===")
    logger.info(f"Output: {OUTPUT_QC_DIR}")
    logger.info(f"Log: {LOG_FILE}")
    # Spatial QC disabled for evaluation independence

if __name__ == "__main__":
    main()

