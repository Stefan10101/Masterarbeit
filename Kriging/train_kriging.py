#!/usr/bin/env python3
"""
Train one frozen Kriging model per variable on pool stations × train quarters and save it.
Produce and LLOCV only load this file.
"""
from __future__ import annotations

from pathlib import Path
import sys
import argparse

import joblib
import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
CODE_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(CODE_DIR))
sys.path.insert(0, str(SCRIPT_DIR))

from kriging_data import (
    attach_pack_terrain,
    attach_temperature,
    data_sources,
    hyper_source,
    load_config,
    load_panel,
    pack_from_master,
)
from kriging_core import KrigingInterpolator
from llocv_kriging import cfg_to_kriging
from paths import get_kriging_model_path, get_kriging_tuned_params_path
from shared.time_res import add_time_res_arg, apply_time_res, variables_from_cfg


def load_tuned(var: str, time_res: str) -> dict:
    path = get_kriging_tuned_params_path(var, time_res)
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
    time_res = apply_time_res(cfg, args)
    variables = variables_from_cfg(cfg, args.variables)
    kblock = cfg.get("kriging", {})
    pack = pack_from_master(cfg, int(kblock.get("n_regions", 6)))

    for var in variables:
        panel = load_panel(cfg, var)
        src = hyper_source(cfg, var)
        tuned = load_tuned(src, time_res)
        kcfg = cfg_to_kriging(cfg, tuned)
        if str(var).lower().startswith("rh") and kcfg.rh_t_mode in ("predicted", "observed"):
            panel = attach_temperature(panel, cfg)
        panel = attach_pack_terrain(panel, pack)
        # Pure train quarters × non-held-out stations only (matches LLOCV protocol)
        from shared.splits.evaluation_sets import apply_evaluation_protocol
        panel, _, _, _ = apply_evaluation_protocol(panel, variable=var)
        fit = panel[(~panel["is_heldout"]) & (panel["split"] == "train")]
        if fit.empty:
            print(f"[SKIP] {var}: no train rows on pool stations")
            continue
        print(f"\n>>> {var}  trend={kcfg.trend}  k={kcfg.k}  family={kcfg.family}  "
              f"fitting on {len(fit):,} pool × train rows")
        model = KrigingInterpolator(kcfg)
        model.pack = pack
        info = model.fit(fit, var, time_res, cfg)
        path = get_kriging_model_path(var, time_res)
        joblib.dump(model.state_dict(), path)
        print(f"  saved {path}  n_regimes={info.get('n_regimes')}  "
              f"range={info.get('vgm', {}).get('range', float('nan')):.0f}")


if __name__ == "__main__":
    main()
