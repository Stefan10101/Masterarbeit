#!/usr/bin/env python3
"""Compute slr / swe / snow_density and merge into Source/aggregated parquet.

SLR: fixed 24 h net HS change / P ending at 06 UTC on QC 30-min masters.
Event iff HN>=4 cm and P>=2 mm. Evaluable non-event = 0. Every resolution
gets slr / slr_min / slr_max.
Six-hourly and half-hourly: the daily value (min = max = mean).
Daily / weekly / monthly: the daily value, or mean / min / max of the daily
events in the period.

SWE/density: ΔSNOW on daily snow_mean (cm), Alpine nixmass parameters.
Every resolution gets swe / swe_min / swe_max.
Daily and finer: the daily value (min = max = mean).
Weekly / monthly: mean / min / max of the daily values.

Does not rebuild the rest of the aggregated files. Existing columns stay.
Run from CODE/:
  python shared/aggregation/build_snow_derived.py
  python shared/aggregation/build_snow_derived.py --time-resolution daily
  python shared/aggregation/build_snow_derived.py --dry-run
"""

from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

CODE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_DIR))

from paths import (  # noqa: E402
    get_aggregated_data_path,
    get_metadata_path,
    get_raw_data_dir,
)
from shared.snowpack.deltasnow import deltasnow_daily_cm  # noqa: E402
from shared.snowpack.slr import daily_slr, slr_from_half_hourly  # noqa: E402
from shared.time_res import TIME_RESOLUTIONS  # noqa: E402

DERIVED_COLS = ("slr", "slr_min", "slr_max", "swe", "swe_min", "swe_max", "snow_density")
HS_COL = "snow_height"
P_COL = "precipitation"



def _slr_one(task: tuple) -> tuple[str, pd.DataFrame]:
    """One station. Returns (name, daily). Empty frame if unusable."""
    path, name = task
    try:
        df = load_qc_station(Path(path))
        if df.empty or HS_COL not in df.columns or P_COL not in df.columns:
            return name, pd.DataFrame()
        if df[HS_COL].notna().sum() == 0 or df[P_COL].notna().sum() == 0:
            return name, pd.DataFrame()
        day = slr_for_station(df)
        if not day.empty:
            day["station_name"] = name
        return name, day
    except Exception as exc:
        print(f"  [ERROR] {name}: {exc}", flush=True)
        return name, pd.DataFrame()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--time-resolution",
        nargs="*",
        default=["monthly", "weekly", "daily", "six_hourly", "half_hourly"],
        choices=list(TIME_RESOLUTIONS),
    )
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--max-stations", type=int, default=None)
    return p.parse_args()


def _station_col(meta: pd.DataFrame) -> str:
    for c in ("station_name", "station", "name"):
        if c in meta.columns:
            return c
    raise ValueError(f"no station column in metadata: {list(meta.columns)}")


def _resolve_parquet(raw_root: Path, row: pd.Series) -> Path | None:
    for key in ("parquet", "file_path", "path"):
        if key in row.index and pd.notna(row[key]):
            p = Path(str(row[key]))
            if not p.is_absolute():
                p = raw_root / p
            if p.exists():
                return p
    name = str(row.get("station_name") or row.get("station") or "")
    if name:
        safe = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in name)
        cand = raw_root / f"{safe}_full_2020_2025_master.parquet"
        if cand.exists():
            return cand
    return None


def load_qc_station(path: Path) -> pd.DataFrame:
    cols = ["timestamp", HS_COL, P_COL]
    have = pd.read_parquet(path, columns=None)
    use = [c for c in cols if c in have.columns]
    if "timestamp" not in use:
        return pd.DataFrame()
    df = have[use].copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    df = df.dropna(subset=["timestamp"]).sort_values("timestamp")
    return df


def slr_for_station(df: pd.DataFrame) -> pd.DataFrame:
    """Returns daily SLR rows (one per qualifying 06 UTC day). Empty if P or HS missing."""
    if HS_COL not in df.columns or P_COL not in df.columns:
        return pd.DataFrame()
    hh = slr_from_half_hourly(df["timestamp"], df[HS_COL], df[P_COL])
    if hh.empty:
        return pd.DataFrame()
    return daily_slr(hh)


def swe_from_daily_panel(daily: pd.DataFrame) -> pd.DataFrame:
    """ΔSNOW per station on snow_mean [cm]. Skip stations with no real HS."""
    if daily.empty or "snow_mean" not in daily.columns:
        return pd.DataFrame(columns=["station_name", "date", "swe", "snow_density"])
    rows = []
    n_skip = 0
    for station, g in daily.groupby("station_name", sort=False):
        hs = pd.to_numeric(g["snow_mean"], errors="coerce")
        if not (hs > 0.5).any():
            n_skip += 1
            continue
        g = g.assign(_hs=hs).sort_values("date")
        swe, dens = deltasnow_daily_cm(g["_hs"].to_numpy())
        rows.append(pd.DataFrame({
            "station_name": station,
            "date": g["date"].astype(str).to_numpy(),
            "swe": swe,
            "snow_density": dens,
        }))
    print(f"ΔSNOW skipped {n_skip} stations with no HS > 0.5 cm", flush=True)
    if not rows:
        return pd.DataFrame(columns=["station_name", "date", "swe", "snow_density"])
    return pd.concat(rows, ignore_index=True)


def match_timestamp(series, template: pd.Series) -> pd.Series:
    """Same tz and datetime unit as template so merge keys line up."""
    t = pd.to_datetime(series, utc=True, errors="coerce")
    if getattr(template.dtype, "tz", None) is not None:
        if getattr(t.dtype, "tz", None) is None:
            t = t.dt.tz_localize("UTC")
        else:
            t = t.dt.tz_convert("UTC")
    else:
        if getattr(t.dtype, "tz", None) is not None:
            t = t.dt.tz_convert("UTC").dt.tz_localize(None)
    try:
        return t.astype(template.dtype)
    except (TypeError, ValueError):
        return t


def week_key(dates) -> pd.Series:
    t = pd.to_datetime(dates, utc=True, errors="coerce")
    # Drop tz so strftime uses the UTC calendar day, matching the aggregate.
    t = t.dt.tz_convert("UTC").dt.tz_localize(None)
    return t.dt.strftime("%Y-W%W")


def month_key(dates) -> pd.Series:
    t = pd.to_datetime(dates, errors="coerce")
    return t.dt.strftime("%Y-%m")


def _agg_mmm(df: pd.DataFrame, group_cols: list[str], value_col: str, prefix: str) -> pd.DataFrame:
    """Mean / min / max of value_col. Single source value → all three equal."""
    if df.empty or value_col not in df.columns:
        return pd.DataFrame(columns=group_cols + [prefix, f"{prefix}_min", f"{prefix}_max"])
    g = df.groupby(group_cols, as_index=False)[value_col]
    out = g.agg(mean="mean", min="min", max="max")
    out = out.rename(columns={"mean": prefix, "min": f"{prefix}_min", "max": f"{prefix}_max"})
    return out


def merge_columns(base: pd.DataFrame, extra: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    drop = [c for c in DERIVED_COLS if c in base.columns]
    if drop:
        base = base.drop(columns=drop)
    keep = keys + [c for c in DERIVED_COLS if c in extra.columns]
    extra = extra[keep].drop_duplicates(keys)
    return base.merge(extra, on=keys, how="left")


def write_parquet(path: Path, df: pd.DataFrame, dry: bool):
    if dry:
        print(f"  dry-run skip write {path} rows={len(df):,}", flush=True)
        return
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_parquet(tmp, index=False, compression="zstd")
    tmp.replace(path)
    print(f"  wrote {path} rows={len(df):,}", flush=True)



def _precompute_tables(slr_day: pd.DataFrame, swe_day: pd.DataFrame) -> dict:
    """Build mean/min/max tables once. Fine scales paste the daily value."""
    tables = {}
    # SLR daily table; fine scales paste it, coarse scales aggregate
    if not slr_day.empty:
        ev = slr_day.dropna(subset=["slr"]).copy()
        ev["slr_min"] = ev["slr"]
        ev["slr_max"] = ev["slr"]
        ev["year_week"] = week_key(ev["date"])
        ev["year_month"] = month_key(ev["date"])
        tables["slr_daily"] = ev[["station_name", "date", "slr", "slr_min", "slr_max"]]
        tables["slr_weekly"] = _agg_mmm(ev, ["station_name", "year_week"], "slr", "slr")
        tables["slr_monthly"] = _agg_mmm(ev, ["station_name", "year_month"], "slr", "slr")
    else:
        tables["slr_daily"] = pd.DataFrame()
        tables["slr_weekly"] = pd.DataFrame()
        tables["slr_monthly"] = pd.DataFrame()
    # SWE daily table; fine scales paste it, coarse scales aggregate
    if not swe_day.empty:
        sw = swe_day.copy()
        sw["swe_min"] = sw["swe"]
        sw["swe_max"] = sw["swe"]
        sw["year_week"] = week_key(sw["date"])
        sw["year_month"] = month_key(sw["date"])
        tables["swe_daily"] = sw[["station_name", "date", "swe", "swe_min", "swe_max", "snow_density"]]
        tables["swe_weekly"] = _agg_mmm(sw, ["station_name", "year_week"], "swe", "swe")
        dens_w = sw.groupby(["station_name", "year_week"], as_index=False)["snow_density"].mean()
        tables["swe_weekly"] = tables["swe_weekly"].merge(dens_w, on=["station_name", "year_week"], how="left")
        tables["swe_monthly"] = _agg_mmm(sw, ["station_name", "year_month"], "swe", "swe")
        dens_m = sw.groupby(["station_name", "year_month"], as_index=False)["snow_density"].mean()
        tables["swe_monthly"] = tables["swe_monthly"].merge(dens_m, on=["station_name", "year_month"], how="left")
    else:
        tables["swe_daily"] = pd.DataFrame()
        tables["swe_weekly"] = pd.DataFrame()
        tables["swe_monthly"] = pd.DataFrame()
    return tables


def main():
    args = parse_args()
    meta_path = get_metadata_path()
    raw_root = get_raw_data_dir()
    print(f"metadata={meta_path}", flush=True)
    print(f"qc={raw_root}", flush=True)

    slr_day_parts = []
    n_hs_p = 0
    if meta_path.exists():
        meta = pd.read_csv(meta_path)
        sid = _station_col(meta)
        before = len(meta)
        meta = meta.drop_duplicates(subset=[sid], keep="first").reset_index(drop=True)
        if len(meta) < before:
            print(f"deduped overview on {sid}: {before} -> {len(meta)}", flush=True)
        tasks = []
        for _, row in meta.iterrows():
            path = _resolve_parquet(raw_root, row)
            if path is None:
                continue
            tasks.append((str(path), str(row[sid])))
        if args.max_stations is not None:
            tasks = tasks[: args.max_stations]
        n_workers = max(1, (os.cpu_count() or 2) - 1)
        print(f"SLR on {len(tasks)} unique stations with {n_workers} workers", flush=True)
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            futures = [ex.submit(_slr_one, task) for task in tasks]
            for i, fut in enumerate(as_completed(futures), 1):
                name, day = fut.result()
                if not day.empty:
                    n_hs_p += 1
                    slr_day_parts.append(day)
                if i % 100 == 0:
                    print(f"  slr processed {i}/{len(tasks)}", flush=True)
        print(f"SLR co-located stations={n_hs_p}", flush=True)
    else:
        print("WARNING no stations_overview.csv — SLR skipped, SWE still from daily parquet", flush=True)

    slr_day = pd.concat(slr_day_parts, ignore_index=True) if slr_day_parts else pd.DataFrame()
    if not slr_day.empty:
        n_evt = int((slr_day["slr"] > 0).sum())
        n_zero = int((slr_day["slr"] == 0).sum())
        print(
            f"SLR daily rows={len(slr_day):,} events={n_evt:,} zeros={n_zero:,} "
            f"stations={slr_day['station_name'].nunique()} "
            f"median_event={slr_day.loc[slr_day['slr']>0,'slr'].median(skipna=True):.2f}",
            flush=True,
        )

    daily_path = get_aggregated_data_path(None, "daily")
    swe_day = pd.DataFrame()
    if daily_path.exists():
        daily_src = pd.read_parquet(daily_path, columns=None)
        if "snow_mean" in daily_src.columns:
            npos = daily_src.loc[pd.to_numeric(daily_src["snow_mean"], errors="coerce") > 0.5, "station_name"].nunique()
            print(f"ΔSNOW candidates={npos} (HS > 0.5 cm at least once)", flush=True)
            swe_day = swe_from_daily_panel(daily_src)
            ok = swe_day["swe"].notna().sum()
            cover = int((swe_day["snow_density"].notna()).sum()) if not swe_day.empty else 0
            print(
                f"SWE daily finite={ok:,} pack-days={cover:,} "
                f"stations={swe_day['station_name'].nunique() if not swe_day.empty else 0}",
                flush=True,
            )
        else:
            print("daily parquet has no snow_mean — SWE skipped", flush=True)
    else:
        print(f"MISSING {daily_path} — SWE skipped", flush=True)

    tables = _precompute_tables(slr_day, swe_day)
    print("precomputed resolution tables", flush=True)

    for res in args.time_resolution:
        path = get_aggregated_data_path(None, res)
        print(f"\n{res}  {path}", flush=True)
        if not path.exists():
            print("  MISSING, skip", flush=True)
            continue
        base = pd.read_parquet(path)

        if res == "daily":
            extra = pd.DataFrame({"station_name": base["station_name"], "date": base["date"].astype(str)}).drop_duplicates()
            if not tables["slr_daily"].empty:
                extra = extra.merge(tables["slr_daily"], on=["station_name", "date"], how="left")
            if not tables["swe_daily"].empty:
                extra = extra.merge(tables["swe_daily"], on=["station_name", "date"], how="left")
            out = merge_columns(base, extra, ["station_name", "date"])

        elif res == "weekly":
            extra = pd.DataFrame({"station_name": base["station_name"], "year_week": base["year_week"].astype(str)}).drop_duplicates()
            if not tables["slr_weekly"].empty:
                extra = extra.merge(tables["slr_weekly"], on=["station_name", "year_week"], how="left")
            if not tables["swe_weekly"].empty:
                extra = extra.merge(tables["swe_weekly"], on=["station_name", "year_week"], how="left")
            out = merge_columns(base, extra, ["station_name", "year_week"])

        elif res == "monthly":
            extra = pd.DataFrame({"station_name": base["station_name"], "year_month": base["year_month"].astype(str)}).drop_duplicates()
            if not tables["slr_monthly"].empty:
                extra = extra.merge(tables["slr_monthly"], on=["station_name", "year_month"], how="left")
            if not tables["swe_monthly"].empty:
                extra = extra.merge(tables["swe_monthly"], on=["station_name", "year_month"], how="left")
            out = merge_columns(base, extra, ["station_name", "year_month"])

        elif res in ("six_hourly", "half_hourly"):
            tcol = "timestamp" if "timestamp" in base.columns else "time"
            # Paste daily SLR/SWE by calendar date. Do it in station chunks:
            # a full station-time drop_duplicates on half-hourly factorises a
            # string key large enough to raise MemoryError.
            drop = [c for c in DERIVED_COLS if c in base.columns]
            if drop:
                base = base.drop(columns=drop)
            sl = (
                tables["slr_daily"].rename(columns={"date": "_date"})
                if not tables["slr_daily"].empty else None
            )
            sw = (
                tables["swe_daily"].rename(columns={"date": "_date"})
                if not tables["swe_daily"].empty else None
            )
            stations = base["station_name"].drop_duplicates().to_numpy()
            chunk = 200
            parts = []
            for i in range(0, len(stations), chunk):
                sel = stations[i:i + chunk]
                part = base.loc[base["station_name"].isin(sel)].copy()
                part["_date"] = pd.to_datetime(part[tcol], utc=True).dt.strftime("%Y-%m-%d")
                if sl is not None:
                    part = part.merge(sl, on=["station_name", "_date"], how="left")
                if sw is not None:
                    part = part.merge(sw, on=["station_name", "_date"], how="left")
                part = part.drop(columns=["_date"])
                parts.append(part)
                del part
                if (i // chunk) % 5 == 0:
                    print(f"  {res} chunk {i // chunk + 1}/{(len(stations) + chunk - 1) // chunk}", flush=True)
            out = pd.concat(parts, ignore_index=True)
            del parts
            del base
        else:
            print("  not in lock, skip", flush=True)
            continue

        for c in DERIVED_COLS:
            nfin = int(out[c].notna().sum()) if c in out.columns else 0
            print(f"  {c} finite={nfin:,}", flush=True)
        write_parquet(path, out, args.dry_run)


if __name__ == "__main__":
    main()
