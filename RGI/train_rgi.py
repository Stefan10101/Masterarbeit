#!/usr/bin/env python3
"""
Train one frozen RGI model per variable on pool stations × train quarters and save it.
Produce and LLOCV only load this file.
"""
from __future__ import annotations

from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
CODE_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(CODE_DIR))
sys.path.insert(0, str(SCRIPT_DIR))

from rgi_data import hyper_source, load_config, load_panel, attach_extras, extra_cols_for_var
from rgi_core import RGI
from llocv_rgi import cfg_to_rgi
from paths import get_rgi_model_path
from shared.time_res import add_time_res_arg, apply_time_res, variables_from_cfg
from shared.splits.evaluation_sets import apply_evaluation_protocol, load_tune_targets


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--variables", nargs="*", default=None)
    add_time_res_arg(p)
    args = p.parse_args()
    cfg = load_config()
    apply_time_res(cfg, args)
    time_res = cfg["time_resolution"]
    variables = variables_from_cfg(cfg, args.variables)
    rgi_cfg = cfg.get("rgi", {})

    for var in variables:
        panel = attach_extras(load_panel(cfg, var), cfg, var)
        # Apply protocol so is_heldout and split columns exist.
        panel, _, _, _ = apply_evaluation_protocol(panel, variable=var)
        # Pure train quarters × non-held-out stations.
        # Validation targets = the fixed tune-targets on the same train-quarter times.
        fit = panel[(~panel["is_heldout"]) & (panel["split"] == "train")]
        if fit.empty:
            print(f"[SKIP] {var}: no train rows on pool stations")
            continue
        tune_targets, _ = load_tune_targets(variable=var)
        val = fit[fit["station_name"].astype(str).isin(tune_targets)]
        from produce_rgi_maps import load_tuned
        tuned = load_tuned(hyper_source(cfg, var), time_res)
        tuned["extra_cols"] = extra_cols_for_var(var, cfg)
        tuned["variable"] = var
        rcfg = cfg_to_rgi(cfg, tuned)
        rcfg.two_step = bool(rgi_cfg.get("two_step", True)) and (
            str(var).lower().startswith("precip") or str(var).lower().startswith("snow")
        )
        print(f"\n>>> {var}  fitting on {len(fit):,} pool × train rows  "
              f"(val targets={len(val):,} on train times)")
        model = RGI(rcfg)
        info = model.fit(fit, var, val_df=val if len(val) else None)
        path = get_rgi_model_path(var, time_res)
        model.save(path)
        print(f"  saved {path}  val_mse={info['best_val_mse']:.4f}  epochs={info['epochs']}")


if __name__ == "__main__":
    main()
