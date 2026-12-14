#!/usr/bin/env python3
"""Compute empirical and fitted variograms for parent variables and aggregations.

For each parent variable and TIME_RESOLUTIONS entry:
- original series and residual series (linear OLS on elev + coordinates)
- empirical variogram (pooled over all timestamps, parallelized)
- fit exponential / spherical / Gaussian; keep best by WSS
- store practical range L, nugget, sill

Practical range L (distance at which gamma reaches ~95% of sill):
  spherical: range
  exponential: 3 * range
  Gaussian: sqrt(3) * range

No timestamp cap. Uses n_cores-1 workers. No half-hourly hour cut
(full aggregated series; lowest resolution is hourly / six_hourly).

Runnable from repository root (CODE/).
"""

from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# path setup so the script can be run from the repository root
# ---------------------------------------------------------------------------
CODE_DIR = Path(__file__).resolve().parents[2]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))
if str(CODE_DIR / "Kriging") not in sys.path:
    sys.path.insert(0, str(CODE_DIR / "Kriging"))

from paths import (
    get_aggregated_data_path,
    get_domain_stations_path,
    get_station_terrain_path,
    ensure_dir,
    get_source_root,
)
from shared.time_res import TIME_RESOLUTIONS, to_naive_utc
from kriging_core import (
    empirical_variogram,
    fit_variogram,
    pool_empirical,
    _standardize_fit,
    build_design,
    fit_ols,
)

# ---------------------------------------------------------------------------
# constants
# ---------------------------------------------------------------------------
PARENT_VARIABLES = ("temp_mean", "precip_sum", "wind_mean", "rh_mean", "snow_mean")
FAMILIES = ("exponential", "spherical", "gaussian")
N_LAGS = 12
MIN_STATIONS = 15
N_JOBS = max(1, (os.cpu_count() or 1) - 1)

TIME_COL_CANDIDATES = {
    "monthly": ("year_month", "time", "timestamp"),
    "weekly": ("year_week", "time", "timestamp"),
    "daily": ("date", "time", "timestamp"),
    "six_hourly": ("timestamp", "time"),
    "half_hourly": ("timestamp", "time"),
}


def practical_range(family: str, rng: float) -> float:
    """Convert model range parameter to practical range (95% of sill)."""
    fam = family.lower()
    if fam == "spherical":
        return float(rng)
    if fam == "exponential":
        return float(3.0 * rng)
    if fam == "gaussian":
        return float(np.sqrt(3.0) * rng)
    return float(rng)


def load_stations() -> pd.DataFrame:
    """Station coordinates + elevation. Prefer domain stations, fall back to terrain cache."""
    try:
        stations = pd.read_parquet(get_domain_stations_path(None, "full"))
    except Exception:
        stations = pd.read_parquet(get_station_terrain_path())
    if "elev" not in stations.columns and "elev_dem" in stations.columns:
        stations = stations.rename(columns={"elev_dem": "elev"})
    keep = ["station_name", "x", "y"]
    if "elev" in stations.columns:
        keep.append("elev")
    stations = stations[keep].drop_duplicates("station_name").dropna(subset=["x", "y"])
    if "elev" not in stations.columns:
        stations["elev"] = 0.0
    return stations.reset_index(drop=True)


def detect_time_col(df: pd.DataFrame, aggregation: str) -> str:
    candidates = TIME_COL_CANDIDATES.get(aggregation, ("time", "timestamp"))
    for c in candidates:
        if c in df.columns:
            return c
    for c in df.columns:
        if c.lower() in ("time", "timestamp", "date"):
            return c
    raise KeyError(f"no time column found for {aggregation}: {list(df.columns)}")


def _residual_one(args):
    """Worker: residual for one timestamp group. Returns (time, residual array or None)."""
    t, g, var = args
    g = g.dropna(subset=[var, "x", "y", "elev"])
    if len(g) < MIN_STATIONS:
        return t, None
    st, _ = _standardize_fit(g["x"].to_numpy(), g["y"].to_numpy(), g["elev"].to_numpy())
    X = build_design(
        st["x"], st["y"], st["elev"],
        np.zeros(len(g), dtype=np.int32),
        [],
        "none",
        "linear",
    )
    beta, _ = fit_ols(X, g[var].to_numpy(dtype=np.float64))
    resid = g[var].to_numpy(dtype=np.float64) - (X @ beta)
    return t, resid


def residualize(df: pd.DataFrame, var: str) -> pd.DataFrame:
    """Per-timestamp linear OLS residual on standardized x, y, elev (parallel)."""
    groups = [(t, g, var) for t, g in df.groupby("time", sort=False)]
    if not groups:
        return df.assign(resid=np.nan)
    with ProcessPoolExecutor(max_workers=N_JOBS) as ex:
        results = list(ex.map(_residual_one, groups))
    resid_map = {t: r for t, r in results if r is not None}
    pieces = []
    for t, g in df.groupby("time", sort=False):
        g = g.copy()
        if t in resid_map and len(g) == len(resid_map[t]):
            g["resid"] = resid_map[t]
        else:
            g["resid"] = np.nan
        pieces.append(g)
    return pd.concat(pieces, ignore_index=True) if pieces else df.assign(resid=np.nan)


def _emp_one(args):
    """Worker: empirical variogram for one timestamp."""
    coords, values = args
    if len(values) < MIN_STATIONS:
        return None
    return empirical_variogram(coords, values, n_lags=N_LAGS)


def compute_series(df: pd.DataFrame, value_col: str) -> dict | None:
    """Pool empirical variograms across all timestamps (parallel) and fit best family."""
    tasks = []
    for _, g in df.groupby("time", sort=False):
        g = g.dropna(subset=[value_col, "x", "y"])
        if len(g) < MIN_STATIONS:
            continue
        coords = np.column_stack([g["x"].to_numpy(), g["y"].to_numpy()])
        values = g[value_col].to_numpy(dtype=np.float64)
        tasks.append((coords, values))
    if not tasks:
        return None
    with ProcessPoolExecutor(max_workers=N_JOBS) as ex:
        fields = [f for f in ex.map(_emp_one, tasks) if f is not None]
    if not fields:
        return None
    pooled = pool_empirical(fields, n_lags=N_LAGS)
    return fit_best(pooled)


def fit_best(emp: dict) -> dict | None:
    """Fit all families and return the one with lowest WSS."""
    if emp is None:
        return None
    best = None
    for fam in FAMILIES:
        try:
            fit = fit_variogram(emp, fam)
        except Exception:
            continue
        if best is None or fit["wss"] < best["wss"]:
            best = fit
    return best


def process_variable_aggregation(var: str, aggregation: str, stations: pd.DataFrame) -> list[dict]:
    path = get_aggregated_data_path(None, aggregation)
    if not path.exists():
        print(f"skip {var}/{aggregation}: missing {path}")
        return []

    # load only needed columns
    probe = pd.read_parquet(path)
    time_col = detect_time_col(probe, aggregation)
    cols = ["station_name", time_col, var]
    cols = [c for c in cols if c in probe.columns]
    df = probe[cols].copy()
    del probe

    df["time"] = to_naive_utc(df[time_col], aggregation)
    df = df.dropna(subset=["time", var])
    df = df.merge(stations, on="station_name", how="inner")
    df = df.dropna(subset=["x", "y", "elev", var])

    # no hour cut, no timestamp subsample — full series

    rows = []
    # original
    fit = compute_series(df, var)
    if fit is not None:
        rows.append({
            "variable": var,
            "aggregation": aggregation,
            "series": "original",
            "family": fit["family"],
            "L": practical_range(fit["family"], fit["range"]),
            "nugget": fit["nugget"],
            "sill": fit["nugget"] + fit["psill"],
        })

    # residual
    resid_df = residualize(df, var)
    fit = compute_series(resid_df, "resid")
    if fit is not None:
        rows.append({
            "variable": var,
            "aggregation": aggregation,
            "series": "residual",
            "family": fit["family"],
            "L": practical_range(fit["family"], fit["range"]),
            "nugget": fit["nugget"],
            "sill": fit["nugget"] + fit["psill"],
        })
    return rows


def main() -> None:
    stations = load_stations()
    print(f"stations: {len(stations)}  jobs: {N_JOBS}")

    all_rows: list[dict] = []
    for var in PARENT_VARIABLES:
        for aggregation in TIME_RESOLUTIONS:
            print(f"processing {var} / {aggregation}", flush=True)
            try:
                all_rows.extend(process_variable_aggregation(var, aggregation, stations))
            except Exception as exc:
                print(f"  failed: {exc}")

    if not all_rows:
        print("no results")
        return

    out = pd.DataFrame(all_rows)
    dest_dir = ensure_dir(get_source_root() / "network_density")
    dest = dest_dir / "variograms.parquet"
    out.to_parquet(dest, index=False)
    out.to_csv(dest.with_suffix(".csv"), index=False)
    print(f"wrote {len(out)} rows to {dest} and .csv")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
