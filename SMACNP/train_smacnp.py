#!/usr/bin/env python3
"""
Final training for SMACNP after hyperparameters are fixed.

Trains on pool stations × train quarters. Early-stop monitor uses the fixed
tune-targets as targets on the same train-quarter timestamps (so the model
never sees the true held-out stations and stays inside the train time split).
Uses the relative-improvement early stop (< 0.3 % over the last 12 epochs).
Overwrites the checkpoint that LLOCV and produce load.
"""
from __future__ import annotations

from pathlib import Path
import sys
import argparse

import numpy as np
import pandas as pd
import torch
import yaml

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))

from smacnp_data import (
    hyper_source,
    load_config,
    load_panel,
    compute_dem_features,
    feature_columns,
    usable_feature_columns,
    fill_feature_nans,
    PaperScaler,
    FeatureScaler,
)
from paths import get_smacnp_model_path, get_smacnp_tuned_params_path
from shared.splits.evaluation_sets import (
    load_holdout,
    load_quarter_splits,
    load_tune_targets,
)
from shared.time_res import add_time_res_arg, apply_time_res, variables_from_cfg, apply_hour_cut
from tune_smacnp import (
    set_seed,
    get_device,
    precompute_days,
    train_one,
)


def load_tuned(var: str, time_res: str) -> dict:
    path = get_smacnp_tuned_params_path(var, time_res)
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variables", nargs="*", default=None)
    add_time_res_arg(p)
    args = p.parse_args()

    cfg = load_config()
    apply_time_res(cfg, args)
    time_res = cfg["time_resolution"]
    variables = variables_from_cfg(cfg, args.variables)
    device = get_device(cfg)
    set_seed(int(cfg["smacnp"].get("seed", 42)))

    for var in variables:
        src = hyper_source(cfg, var)
        tuned = load_tuned(src, time_res)
        if not tuned:
            print(f"[SKIP] {var}: no tuned params for {src}")
            continue
        # Apply fixed hypers
        for k, v in tuned.items():
            if k not in ("variable", "time_resolution", "val_rmse"):
                cfg["smacnp"][k] = v

        print(f"\n>>> {var}  (hypers from {src})")
        panel = load_panel(cfg, var)
        panel, _ = apply_hour_cut(panel, time_res, None)
        df = panel.rename(columns={var: "value"})
        df["station_name"] = df["station_name"].astype(str)

        stations = df[["station_name", "x", "y"]].drop_duplicates("station_name")
        if "elev" in df.columns:
            stations = stations.merge(
                df[["station_name", "elev"]].drop_duplicates("station_name"),
                on="station_name", how="left",
            )
        stations = compute_dem_features(stations, cfg)
        from smacnp_data import attach_clc_onehot, attach_elev_bin
        stations = attach_clc_onehot(stations)
        stations = attach_elev_bin(stations)
        feat_cols = feature_columns(cfg)
        df = df.drop(columns=[c for c in feat_cols if c in df.columns and c not in ("x", "y")], errors="ignore")
        df = df.merge(
            stations[["station_name"] + [c for c in feat_cols if c not in ("x", "y") and c in stations.columns]],
            on="station_name", how="left",
        )

        held_out, pool = load_holdout(variable=var)
        tune_targets, _ = load_tune_targets(variable=var)
        station_names = df["station_name"].unique()
        train_stations = np.array([s for s in station_names if s in set(pool)])
        val_context = np.array([s for s in train_stations if s not in set(tune_targets)])

        train_mask = df["station_name"].isin(train_stations)
        feat_cols = usable_feature_columns(df, feat_cols, train_mask)
        df = fill_feature_nans(df, feat_cols, train_mask)

        two_step = str(var).lower().startswith(("precip", "snow", "slr"))
        y_scaler = PaperScaler(two_step=two_step)
        # Fit scaler on train pool
        train_vals = df.loc[train_mask, "value"].to_numpy()
        y_scaler.fit(train_vals)

        feat_scaler = FeatureScaler()
        feat_scaler.fit(df.loc[train_mask, feat_cols].to_numpy())

        qsplits = load_quarter_splits()
        # Final training protocol: train on train quarters.
        # Validation monitor = the fixed tune-targets evaluated on the same train-quarter times.
        train_days = df.loc[df["quarter"].isin(qsplits["train"]), "time"].unique()
        # Use train-quarter times for the monitor; targets are the tune-targets.
        val_days = train_days

        print(f"  train days={len(train_days)}  val-monitor days={len(val_days)}  "
              f"pool stations={len(train_stations)}  tune-targets={len(tune_targets)}")

        # Validation context excludes the tune-targets so they act as pure targets.
        val_tensors = precompute_days(
            val_days, df, feat_cols, y_scaler, val_context, cfg, on_grid=False, epoch=0,
        )
        if not val_tensors:
            print(f"  [SKIP] {var}: no validation tensors")
            continue

        best_rmse, history, info = train_one(
            cfg, feat_cols, two_step, device, y_scaler,
            train_days, val_days, df, train_stations, val_tensors,
            champion_rmse=None, use_hard_gate=False,
        )
        if info["state"] is None:
            print(f"  [SKIP] {var}: training produced no state")
            continue

        ckpt_path = get_smacnp_model_path(var, time_res)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model": info["state"],
                "scaler": y_scaler.__dict__,
                "feature_scaler": feat_scaler.state_dict(),
                "feature_cols": feat_cols,
                "two_step": two_step,
                "variable": var,
                "snow_hard_gate": bool(cfg.get("smacnp", {}).get("snow_hard_gate", False)),
                "time_resolution": time_res,
                "cfg": cfg["smacnp"],
                "search_cell": tuned,
            },
            ckpt_path,
        )
        print(f"  saved {ckpt_path}  best_val_rmse={best_rmse:.3f}  epochs={info['epochs']}")


if __name__ == "__main__":
    main()
