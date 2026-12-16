#!/usr/bin/env python3
"""
Train one frozen RGI model per variable on TRAIN+DEV and save it.
Produce only loads this file.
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
        fit = panel[panel["split"].isin(("train", "dev"))]
        if fit.empty:
            print(f"[SKIP] {var}: no train/dev rows")
            continue
        tuned = {}
        from rgi_data import load_config as _  # already imported
        from produce_rgi_maps import load_tuned
        tuned = load_tuned(hyper_source(cfg, var), time_res)
        tuned["extra_cols"] = extra_cols_for_var(var, cfg)
        tuned["variable"] = var
        rcfg = cfg_to_rgi(cfg, tuned)
        rcfg.two_step = bool(rgi_cfg.get("two_step", True)) and (
            str(var).lower().startswith("precip") or str(var).lower().startswith("snow")
        )
        print(f"\n>>> {var}  fitting on {len(fit):,} train+dev rows")
        val = fit[fit["split"] == "dev"]
        model = RGI(rcfg)
        info = model.fit(fit, var, val_df=val if len(val) else None)
        path = get_rgi_model_path(var, time_res)
        model.save(path)
        print(f"  saved {path}  val_mse={info['best_val_mse']:.4f}  epochs={info['epochs']}")


if __name__ == "__main__":
    main()
