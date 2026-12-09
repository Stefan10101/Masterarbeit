#!/usr/bin/env python3
"""
produce_rfsi_maps.py
Pooled RFSI (Sekulić et al. 2020): one forest per variable.

Flow:
  1. Stack all station–time rows (neighbour values + distances at that time,
     plus elevation / landcover at the target).
  2. Fit one RandomForestRegressor.
  3. For every timestamp, predict the grid from that timestamp's stations
     with the frozen forest.
  4. Optional station predictions (self excluded). These are not nested LLOCV.
"""

from __future__ import annotations

from pathlib import Path
import sys
import gc
import pandas as pd
import numpy as np
import yaml
from datetime import datetime
from tqdm import tqdm
import warnings

warnings.filterwarnings("ignore")

sys.path.append(str(Path(__file__).resolve().parents[1]))
from shared.map_io import save_map_with_partials
from rfsi_core import hyper_source
from paths import (
    get_rfsi_tuned_params_path,
    get_aggregated_data_path,
    get_domain_stations_path,
    get_interpolated_map_path,
    get_master_grid_path,
    get_rfsi_model_path,
)
def _sample_field(field, xs, ys, x, y):
    ix = np.clip(((np.asarray(x) - xs[0]) / (xs[1] - xs[0])).astype(int), 0, len(xs) - 1)
    iy = np.clip(((np.asarray(y) - ys[0]) / (ys[1] - ys[0])).astype(int), 0, len(ys) - 1)
    return field[iy, ix]


def subset_times(panel, spec):
    """Local copy. Months filter for prediction only."""
    if spec is None or spec == "" or str(spec).lower() in ("all", "none"):
        return panel
    import pandas as pd
    SEASONAL4_MONTHS = (2, 5, 8, 11)
    spec = str(spec).strip().lower()
    if spec == "seasonal4":
        times = pd.to_datetime(panel["time"])
        return panel.loc[times.dt.month.isin(SEASONAL4_MONTHS)].copy()
    keys = {s.strip() for s in spec.split(",") if s.strip()}
    stamp = pd.to_datetime(panel["time"]).dt.strftime("%Y-%m")
    return panel.loc[stamp.isin(keys)].copy()


from rfsi_core import RFSI, attach_region, build_covariates, build_region_pack, cov_switches, extras_for_var, neighbor_width, two_step_var
from shared.splits.evaluation_sets import apply_evaluation_protocol
from shared.time_res import add_time_res_arg, apply_time_res, variables_from_cfg

SCRIPT_DIR = Path(__file__).resolve().parent
CONFIG_PATH = SCRIPT_DIR / "config.yaml"

with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)

DOMAIN = cfg["domain"]["preset"]
TIME_RES = cfg["time_resolution"]
START_DATE = pd.to_datetime(cfg["start_date"])
END_DATE = pd.to_datetime(cfg["end_date"])
RESOLUTIONS = cfg.get("resolutions_to_process", [1000])

rfsi_cfg = cfg.get("rfsi", {})
RF_FIXED = dict(rfsi_cfg.get("rf_fixed", {"n_estimators": 250, "random_state": 22}))
N_OBS = int(rfsi_cfg.get("n_obs", 10))
CHUNK_SIZE = int(rfsi_cfg.get("predict_chunk_size", 250_000))
SAVE_MODEL = bool(rfsi_cfg.get("save_model", True))
USE_ELEV, USE_LC = cov_switches(cfg)
MIN_STATIONS = cfg.get("min_stations_per_field", 10)
VARIABLES = None  # set in main from variables_to_process

ALL_VARS = [
    "precip_sum", "temp_mean", "temp_min", "temp_max",
    "wind_mean", "wind_max", "rh_mean",
    "snow_mean", "snow_max", "snow_min",
]


def get_time_column(time_resolution: str) -> str:
    try:
        return cfg["aggregation"][time_resolution]["time_col"]
    except Exception:
        return {
            "weekly": "year_week",
            "daily": "date",
            "monthly": "year_month",
            "six_hourly": "timestamp",
            "half_hourly": "timestamp",
        }.get(time_resolution, "time")


def as_naive_utc(values, time_res=None):
    """NetCDF cannot store tz-aware or Python datetime objects."""
    from shared.time_res import to_naive_utc
    return to_naive_utc(values, time_res)


def load_aggregated_data() -> pd.DataFrame:
    df = pd.read_parquet(get_aggregated_data_path("RFSI", TIME_RES))
    time_col = get_time_column(TIME_RES)
    df["time"] = as_naive_utc(df[time_col], TIME_RES)
    from shared.time_res import apply_hour_cut
    df, _ = apply_hour_cut(df, TIME_RES)

    start = pd.Timestamp(START_DATE).tz_localize(None)
    end = pd.Timestamp(END_DATE).tz_localize(None)
    return df[(df["time"] >= start) & (df["time"] <= end)].copy()


def get_all_stations() -> pd.DataFrame:
    stations = pd.read_parquet(get_domain_stations_path("RFSI", "full"))
    if "elev" not in stations.columns:
        if "elev_dem" in stations.columns:
            stations = stations.rename(columns={"elev_dem": "elev"})
        elif "hoehe" in stations.columns:
            stations = stations.rename(columns={"hoehe": "elev"})
    return stations


def prepare_covariates(df, encoder=None, fit_encoder=False, use_elev=True, use_lc=True,
                      extras=None):
    X = build_covariates(
        elev=df["elev"].to_numpy() if use_elev and "elev" in df.columns else None,
        clc_code=df["clc_code"].to_numpy() if use_lc and "clc_code" in df.columns else None,
        use_elev=use_elev and "elev" in df.columns,
        use_lc=use_lc and "clc_code" in df.columns,
        extras=extras,
    )
    return X, None


def predict_in_chunks(model, coords_obs, z_obs, grid_points, X_grid, chunk_size=CHUNK_SIZE):
    n = len(grid_points)
    preds = np.empty(n, dtype=np.float32)
    for i in range(0, n, chunk_size):
        sl = slice(i, i + chunk_size)
        preds[sl] = model.predict_field(
            coords_obs, z_obs,
            grid_points[sl],
            X_cov_pred=X_grid[sl] if X_grid is not None else None,
        )
    return preds


def grid_landcover_flat(grid_crop) -> np.ndarray:
    """CLC already stored on the master grid. No rasterio at production time."""
    for name in ("clc", "clc_code", "landcover"):
        if name in grid_crop:
            return np.asarray(grid_crop[name].values, dtype=np.float32).ravel()
    raise RuntimeError(
        "Master grid has no landcover variable ('clc'). Attach it once with:\n"
        "  cd CODE/shared/grids\n"
        "  python create_grids.py --method RFSI --attach-landcover "
        "--resolutions 1000 --config ../../RFSI/config.yaml"
    )


def main():
    import argparse
    import xarray as xr
    from joblib import dump
    p = argparse.ArgumentParser()
    p.add_argument("--variables", nargs="*", default=None)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--months", default=None)
    add_time_res_arg(p)
    args = p.parse_args()
    global TIME_RES, USE_ELEV, USE_LC, VARIABLES
    TIME_RES = apply_time_res(cfg, args)
    USE_ELEV, USE_LC = cov_switches(cfg)
    VARIABLES = variables_from_cfg(cfg, args.variables)

    print("=" * 80)
    print(f"RFSI pooled production | {DOMAIN} | {TIME_RES}")
    print(f"Period: {START_DATE.date()} → {END_DATE.date()}")
    print(f"n_obs={N_OBS}  n_estimators={RF_FIXED.get('n_estimators')}")
    print("=" * 80)

    station_data = load_aggregated_data()
    stations = get_all_stations()
    from shared.terrain import attach_enabled_terrain, enabled_covariates
    stations = attach_enabled_terrain(stations, cfg)
    if "clc_level2" in stations.columns and "clc_code" not in stations.columns:
        stations["clc_code"] = stations["clc_level2"]
    use_elev = USE_ELEV and "elev" in stations.columns
    use_lc = USE_LC and "clc_code" in stations.columns
    if USE_LC and not use_lc:
        raise RuntimeError(
            "covariates.clc is on but stations have no clc_code or clc_level2. "
            "Re-run create_grids.py --method RFSI --master so stations get CLC."
        )
    print(f"  covariates: {enabled_covariates(cfg)}")

    station_cols = ["station_name", "x", "y"]
    for c in ("elev", "clc_code", *enabled_covariates(cfg)):
        if c in stations.columns and c not in station_cols and (c != "elev" or use_elev) and (c != "clc_code" or use_lc):
            station_cols.append(c)
    stations = stations[station_cols].drop_duplicates("station_name")
    pack = build_region_pack(cfg, int(cfg.get("rfsi", {}).get("n_regions", 6)))

    wanted = [v for v in VARIABLES if v in station_data.columns]
    if not wanted:
        raise RuntimeError(f"None of {VARIABLES} found in aggregated data.")

    rf_params = {
        **RF_FIXED,
        "n_jobs": -1,
        "max_depth": RF_FIXED.get("max_depth"),
        "min_samples_leaf": RF_FIXED.get("min_samples_leaf", 5),
        "max_features": RF_FIXED.get("max_features", "sqrt"),
    }
    # drop keys sklearn does not accept if None-only extras slipped in
    rf_params = {k: v for k, v in rf_params.items() if k in {
        "n_estimators", "max_depth", "min_samples_leaf", "max_features",
        "random_state", "n_jobs", "min_samples_split",
    }}

    for var in wanted:
        print(f"\n{'=' * 60}\nVARIABLE: {var}")
        n_obs = N_OBS
        var_params = dict(rf_params)
        src = hyper_source(cfg, var)
        tpath = get_rfsi_tuned_params_path(src, TIME_RES)
        if tpath.exists():
            tuned = yaml.safe_load(tpath.read_text(encoding="utf-8")) or {}
            n_obs = int(tuned.get("n_obs", n_obs))
            if tuned.get("max_depth") is not None:
                var_params["max_depth"] = int(tuned["max_depth"])
            if tuned.get("min_samples_leaf") is not None:
                var_params["min_samples_leaf"] = int(tuned["min_samples_leaf"])
            if tuned.get("max_features") is not None:
                var_params["max_features"] = tuned["max_features"]
            if tuned.get("n_estimators") is not None:
                var_params["n_estimators"] = int(tuned["n_estimators"])
            print(f"  tuned {tpath.name}  n_obs={n_obs} depth={var_params.get('max_depth')}")
        valid = station_data[["station_name", "time", var]].dropna()
        valid = valid.merge(stations, on="station_name", how="inner")
        valid = valid.dropna(subset=["x", "y", var])
        valid = attach_region(valid, pack)
        if "elev" in valid.columns:
            valid = valid.dropna(subset=["elev"])
        rh_t_mode = str(rfsi_cfg.get("rh_t_mode", "none"))
        if str(var).lower().startswith("rh") and rh_t_mode in ("predicted", "observed") and "temp_mean" in station_data.columns:
            tjoin = station_data[["station_name", "time", "temp_mean"]]
            valid = valid.merge(tjoin, on=["station_name", "time"], how="left")
        # Tag protocol splits. Fit on train+dev only.
        # --months / --quick select prediction times, never the fit set.
        valid, _, _, _ = apply_evaluation_protocol(valid, variable=var)
        fit_valid = valid[valid["split"].isin(("train", "dev"))]
        if fit_valid.empty:
            print(f"  [SKIP] {var}: no train/dev rows")
            continue
        pred_valid = valid
        if args.months:
            pred_valid = subset_times(valid, args.months)
        elif args.quick:
            pred_valid = subset_times(valid, "seasonal4")
            spec_start = pd.Timestamp("2024-01-01")
            pred_valid = pred_valid[pred_valid["time"] >= spec_start]

        n_times = pred_valid["time"].nunique()
        n_stat = fit_valid["station_name"].nunique()
        print(f"  fit {len(fit_valid):,} rows | pred {len(pred_valid):,} rows | {n_stat} stations | {n_times} pred timestamps")
        if n_stat < MIN_STATIONS:
            print("  too few stations — skip")
            continue

        X_cov, encoder = prepare_covariates(
            fit_valid, fit_encoder=True, use_elev=use_elev, use_lc=use_lc,
            extras=extras_for_var(fit_valid, var, rh_t_mode, cfg),
        )
        model = RFSI(
            n_obs=n_obs, rf_params=var_params,
            two_step=bool(rfsi_cfg.get("two_step", True)) and two_step_var(var),
            tau_wet=float(rfsi_cfg.get("tau_wet", 0.5)),
            var_name=var,
        )
        print("  fitting pooled forest …")
        model.fit_pooled(
            times=fit_valid["time"].to_numpy(),
            coords=fit_valid[["x", "y"]].to_numpy(),
            z=fit_valid[var].to_numpy(),
            X_cov=X_cov,
            min_stations=MIN_STATIONS,
        )
        print(f"  trained on {model.n_train_rows_:,} rows, {model.n_features_} features")

        if SAVE_MODEL:
            model_path = get_rfsi_model_path(var, TIME_RES)
            dump({"model": model, "encoder": encoder, "variable": var,
                  "n_obs": n_obs, "rf_params": var_params}, model_path)
            print(f"  saved model → {model_path}")


        for res in RESOLUTIONS:
            print(f"\n  resolution {res} m")
            grid_ds = xr.open_dataset(get_master_grid_path("RFSI", res))
            # Use the full shared master grid (Alpine DEM extent).
            # Other methods do not crop; the old domain_bbox crop is removed.
            grid_crop = grid_ds
            ny = int(grid_crop.sizes["y"])
            nx = int(grid_crop.sizes["x"])
            print(f"  master grid: {ny} x {nx} = {ny * nx:,} cells")

            # Valid cells from the grid itself (DEM mask). No external bbox.
            if "mask" in grid_crop:
                domain_mask = np.asarray(grid_crop["mask"].values, dtype=bool)
            elif "elev" in grid_crop:
                elev = np.asarray(grid_crop["elev"].values)
                domain_mask = np.isfinite(elev) & (np.abs(elev) < 1e6)
            else:
                domain_mask = np.ones((ny, nx), dtype=bool)
            domain_mask_flat = domain_mask.ravel()
            gx, gy = np.meshgrid(grid_crop.x.values, grid_crop.y.values)
            grid_points = np.column_stack([gx.ravel(), gy.ravel()])

            grid_df = pd.DataFrame()
            if use_elev and "elev" in grid_crop:
                grid_df["elev"] = grid_crop.elev.values.astype(np.float32).ravel()
            if use_lc:
                grid_df["clc_code"] = grid_landcover_flat(grid_crop)
            try:
                from paths import get_grid_terrain_path
                tds = xr.open_dataset(get_grid_terrain_path(int(res)))
                for c in enabled_covariates(cfg):
                    if c in ("elev", "clc_level2"):
                        continue
                    if c in tds:
                        grid_df[c] = np.nan_to_num(tds[c].values, nan=0.0).ravel().astype(np.float32)
                tds.close()
            except Exception as exc:
                print(f"  grid terrain cache missing: {exc}")
            if pack is not None:
                grid_df["region"] = _sample_field(
                    pack["regions"], pack["xs"], pack["ys"],
                    grid_points[:, 0], grid_points[:, 1],
                ).astype(np.int32)
            if len(grid_df.columns):
                X_grid, _ = prepare_covariates(
                    grid_df, encoder=encoder, use_elev=use_elev, use_lc=use_lc,
                    extras=extras_for_var(grid_df, var, "none", cfg),
                )
            else:
                X_grid = None
            need_t_grid = (
                str(var).lower().startswith("rh")
                and rh_t_mode in ("predicted", "observed")
                and "temp_mean" in valid.columns
            )
            t_model = None
            if need_t_grid:
                Xt, _ = prepare_covariates(
                    fit_valid, encoder=encoder, use_elev=use_elev, use_lc=use_lc
                )
                t_model = RFSI(n_obs=n_obs, rf_params=var_params, var_name="temp_mean")
                t_model.fit_pooled(
                    times=fit_valid["time"].to_numpy(),
                    coords=fit_valid[["x", "y"]].to_numpy(),
                    z=fit_valid["temp_mean"].to_numpy(),
                    X_cov=Xt,
                    min_stations=MIN_STATIONS,
                )
                print(f"  RH T-model trained on {t_model.n_train_rows_:,} rows")
            if X_grid is not None and model.n_features_ is not None and t_model is None:
                expect = model.n_features_
                got = neighbor_width(n_obs) + X_grid.shape[1]
                if got != expect:
                    raise RuntimeError(
                        f"covariate mismatch: train features={expect}, "
                        f"predict features={got} (n_obs={n_obs}, "
                        f"X_grid={X_grid.shape[1]})"
                    )

            out_file = get_interpolated_map_path(
                "RFSI", DOMAIN, var, res,
                start_date=str(START_DATE.date()),
                end_date=str(END_DATE.date()),
                time_resolution=TIME_RES,
            )
            if out_file.exists() and not cfg.get("overwrite_maps", True):
                print(f"  exists, skip {out_file.name}")
                continue

            time_steps = sorted(pred_valid["time"].unique())
            data_3d = np.full((len(time_steps), ny, nx), np.nan, dtype=np.float32)
            kept_times = []
            for i, t in enumerate(tqdm(time_steps, desc=f"  {var} {res}m")):
                df_t = pred_valid[pred_valid["time"] == t]
                if len(df_t) < MIN_STATIONS:
                    continue
                coords = df_t[["x", "y"]].to_numpy()
                z = df_t[var].to_numpy()
                X_t, _ = prepare_covariates(
                    df_t, encoder=encoder, use_elev=use_elev, use_lc=use_lc,
                    extras=extras_for_var(df_t, var, rh_t_mode, cfg),
                )
                X_grid_t = X_grid
                if t_model is not None and X_grid is not None:
                    t_hat = t_model.predict_field(
                        coords, df_t["temp_mean"].to_numpy(), grid_points, X_cov_pred=X_grid,
                    )
                    grid_df_t = grid_df.copy()
                    grid_df_t["temp_mean"] = t_hat
                    X_grid_t, _ = prepare_covariates(
                        grid_df_t, encoder=encoder, use_elev=use_elev, use_lc=use_lc,
                        extras=extras_for_var(grid_df_t, var, rh_t_mode, cfg),
                    )
                    expect = model.n_features_
                    got = neighbor_width(n_obs) + X_grid_t.shape[1]
                    if got != expect:
                        raise RuntimeError(
                            f"RH covariate mismatch: train={expect} predict={got}"
                        )

                preds = predict_in_chunks(model, coords, z, grid_points, X_grid_t)
                pred_map = preds.reshape(ny, nx)
                pred_map.ravel()[~domain_mask_flat] = np.nan
                idx = len(kept_times)
                data_3d[idx] = pred_map
                kept_times.append(t)

            n_kept = len(kept_times)
            data_3d = data_3d[:n_kept]
            time_coord = as_naive_utc(kept_times)
            ds = xr.Dataset(
                {var: (("time", "y", "x"), data_3d)},
                coords={
                    "time": time_coord,
                    "y": grid_crop.y.values,
                    "x": grid_crop.x.values,
                },
            )
            if "elev" in grid_crop:
                ds["elev"] = (("y", "x"), grid_crop.elev.values.astype(np.float32))
            ds["n_obs"] = ("time", np.full(n_kept, n_obs, dtype=np.int16))
            ds.attrs.update({
                "title": f"{var} - RFSI pooled - {TIME_RES} - {DOMAIN}",
                "domain": DOMAIN,
                "resolution_m": int(res),
                "method": "RFSI",
                "method_full": "Random Forest Spatial Interpolation (pooled space-time)",
                "architecture": "pooled",
                "time_resolution": TIME_RES,
                "variable": var,
                "n_obs": n_obs,
                "n_estimators": int(rf_params.get("n_estimators", 250)),
                "n_train_rows": int(model.n_train_rows_),
                "start_date": str(START_DATE.date()),
                "end_date": str(END_DATE.date()),
                "crs": "EPSG:31287",
                "created": datetime.now().isoformat(),
            })
            out_file.parent.mkdir(parents=True, exist_ok=True)
            save_map_with_partials(ds, out_file, TIME_RES)
            print(f"  saved {n_kept} timesteps → {out_file}")
            grid_ds.close()
            del data_3d, ds
            gc.collect()

    print("\nRFSI pooled production finished.")


if __name__ == "__main__":
    main()
