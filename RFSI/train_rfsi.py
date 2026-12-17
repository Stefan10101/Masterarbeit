#!/usr/bin/env python3
"""
Train one frozen RFSI forest per variable on TRAIN+DEV and save it.
Produce only loads this file.
"""
from __future__ import annotations

from pathlib import Path
import sys
import argparse

import yaml
from joblib import dump

SCRIPT_DIR = Path(__file__).resolve().parent
CODE_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(CODE_DIR))
sys.path.insert(0, str(SCRIPT_DIR))

from rfsi_core import RFSI, attach_region, build_region_pack, cov_switches, extras_for_var, hyper_source, two_step_var
from paths import get_rfsi_model_path, get_rfsi_tuned_params_path
from shared.splits.evaluation_sets import apply_evaluation_protocol
from shared.time_res import add_time_res_arg, apply_time_res, variables_from_cfg


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variables", nargs="*", default=None)
    add_time_res_arg(p)
    args = p.parse_args()

    with open(SCRIPT_DIR / "config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    time_res = apply_time_res(cfg, args)
    variables = variables_from_cfg(cfg, args.variables)
    rfsi_cfg = cfg.get("rfsi", {})
    rf_fixed = dict(rfsi_cfg.get("rf_fixed", {"n_estimators": 250, "random_state": 22}))
    n_obs_default = int(rfsi_cfg.get("n_obs", 10))
    use_elev, use_lc = cov_switches(cfg)

    # Reuse the same data loading helpers that produce uses.
    from produce_rfsi_maps import load_aggregated_data, get_all_stations, prepare_covariates
    station_data = load_aggregated_data()
    stations = get_all_stations()
    from shared.terrain import attach_enabled_terrain, enabled_covariates
    stations = attach_enabled_terrain(stations, cfg)
    if "clc_level2" in stations.columns and "clc_code" not in stations.columns:
        stations["clc_code"] = stations["clc_level2"]
    pack = build_region_pack(cfg, int(rfsi_cfg.get("n_regions", 6)))

    for var in variables:
        if var not in station_data.columns:
            print(f"[SKIP] {var}: not in aggregated data")
            continue
        src = hyper_source(cfg, var)
        tpath = get_rfsi_tuned_params_path(src, time_res)
        n_obs = n_obs_default
        var_params = dict(rf_fixed)
        if tpath.exists():
            tuned = yaml.safe_load(tpath.read_text(encoding="utf-8")) or {}
            n_obs = int(tuned.get("n_obs", n_obs))
            for k in ("max_depth", "min_samples_leaf", "max_features", "n_estimators"):
                if tuned.get(k) is not None:
                    var_params[k] = tuned[k]
        valid = station_data[["station_name", "time", var]].dropna()
        valid = valid.merge(stations, on="station_name", how="inner")
        valid = attach_region(valid, pack)
        valid, _, _, _ = apply_evaluation_protocol(valid, variable=var)
        # Pure train quarters × non-held-out stations only (matches LLOCV protocol)
        fit_valid = valid[(~valid["is_heldout"]) & (valid["split"] == "train")]
        if fit_valid.empty:
            print(f"[SKIP] {var}: no train rows on pool stations")
            continue
        print(f"\n>>> {var}  fitting on {len(fit_valid):,} pool × train rows")
        X_cov, encoder = prepare_covariates(
            fit_valid, fit_encoder=True, use_elev=use_elev, use_lc=use_lc,
            extras=extras_for_var(fit_valid, var, str(rfsi_cfg.get("rh_t_mode", "none")), cfg),
        )
        model = RFSI(
            n_obs=n_obs, rf_params=var_params,
            two_step=bool(rfsi_cfg.get("two_step", True)) and two_step_var(var),
            tau_wet=float(rfsi_cfg.get("tau_wet", 0.5)),
            var_name=var,
        )
        model.fit_pooled(
            times=fit_valid["time"].to_numpy(),
            coords=fit_valid[["x", "y"]].to_numpy(),
            z=fit_valid[var].to_numpy(),
            X_cov=X_cov,
            min_stations=int(cfg.get("min_stations_per_field", 10)),
        )
        path = get_rfsi_model_path(var, time_res)
        dump({"model": model, "encoder": encoder, "variable": var,
              "n_obs": n_obs, "rf_params": var_params}, path)
        print(f"  saved {path}  n_train={model.n_train_rows_:,}")


if __name__ == "__main__":
    main()
