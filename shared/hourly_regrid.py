#!/usr/bin/env python3
"""Hourly regrid helpers. No linear interpolation. Sub-hourly data are aggregated; missing hours stay NaN."""
from __future__ import annotations

import numpy as np
import pandas as pd


def regrid_to_hourly(
    df: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
    how: str = "mean",
) -> pd.DataFrame:
    """Regrid to hourly UTC grid.

    how="sum" for precipitation (and amounts); how="mean" for continuous variables.
    min_count=1 so an hour with no observations stays NaN.
    """
    if df.empty or "timestamp" not in df.columns:
        idx = pd.date_range(start, end, freq="h", tz="UTC")
        return pd.DataFrame({"timestamp": idx, "value": np.nan})

    work = df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"], utc=True)
    work = work.set_index("timestamp").sort_index()
    work = work[~work.index.duplicated(keep="first")]

    target_idx = pd.date_range(start, end, freq="h", tz="UTC")

    if how == "sum":
        agg = work["value"].resample("h", origin="start_day", label="right").sum(min_count=1)
    else:
        agg = work["value"].resample("h", origin="start_day", label="right").mean()

    regridded = agg.reindex(target_idx).to_frame(name="value")
    regridded.index.name = "timestamp"
    regridded = regridded.reset_index()
    regridded["is_missing"] = regridded["value"].isna()

    for col in ["station", "name", "height", "lat", "lon", "parameter", "source_file"]:
        if col in work.columns and not work[col].empty:
            regridded[col] = work[col].iloc[0]
    return regridded
