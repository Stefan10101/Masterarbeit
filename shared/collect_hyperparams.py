#!/usr/bin/env python3
"""
Collect tuned hyperparameters for every method and time resolution.

Writes one CSV per resolution under the chosen output directory.
Each CSV contains one row per method × variable that has a tuned YAML,
with all YAML content flattened into columns.

Usage (from anywhere):
    python CODE/shared/collect_hyperparams.py
    python CODE/shared/collect_hyperparams.py --out-dir D:/analysis/hyperparams

The script locates paths.py automatically (must live under the CODE tree).
Missing files are skipped; a short summary is printed.
Does not create any parameter directories (avoids side effects of the path helpers).
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import yaml

# ---------------------------------------------------------------------------
# Locate CODE and import path helpers
# ---------------------------------------------------------------------------
CODE = Path(__file__).resolve().parent
while CODE != CODE.parent and not (CODE / "paths.py").exists():
    CODE = CODE.parent
if not (CODE / "paths.py").exists():
    raise RuntimeError("Could not locate paths.py relative to this script")
sys.path.insert(0, str(CODE))

from paths import get_method_output_dir, get_project_root  # noqa: E402

# Stable layout of the tuned YAML files (mirrors paths.py helpers, without ensure_dir).
# subdir is relative to Methods/<Method>/Output/
# pattern is the filename template with {var} and optionally {res}.
LAYOUT = {
    "IDW": ("cluster_params/{res}/idw", "{var}_idw_params.yaml"),
    "Frei": ("cluster_params/{res}/frei", "{var}_frei_params.yaml"),
    "Kriging": ("cluster_params/{res}/kriging", "{var}_kriging_params.yaml"),
    "GAM": ("cluster_params/{res}/gam", "{var}_gam_params.yaml"),
    "RFSI": ("cluster_params/{res}/pooled", "{var}_pooled_params.yaml"),
    "CNN": ("cluster_params/{res}/cnn", "{var}_cnn_params.yaml"),
    "RGI": ("cluster_params/{res}/rgi", "{var}_rgi_params.yaml"),
    "SMACNP": ("tuned", "{var}_{res}.yaml"),
}

KNOWN_RESOLUTIONS = ("monthly", "weekly", "daily", "six_hourly", "half_hourly")


def param_path(method: str, variable: str, resolution: str) -> Path:
    """Return the expected YAML path without creating any directories."""
    rel_dir, tmpl = LAYOUT[method]
    directory = get_method_output_dir(method) / rel_dir.format(res=resolution)
    filename = tmpl.format(var=variable, res=resolution)
    return directory / filename


def discover_resolutions() -> list[str]:
    """Scan existing cluster_params directories and SMACNP tuned files."""
    found: set[str] = set()

    for method, (rel_dir, _) in LAYOUT.items():
        if method == "SMACNP":
            continue
        root = get_method_output_dir(method) / "cluster_params"
        if not root.is_dir():
            continue
        for child in root.iterdir():
            if child.is_dir():
                found.add(child.name)

    # SMACNP filenames: {variable}_{resolution}.yaml
    smac_root = get_method_output_dir("SMACNP") / "tuned"
    if smac_root.is_dir():
        for p in smac_root.glob("*.yaml"):
            stem = p.stem
            for res in KNOWN_RESOLUTIONS:
                if stem.endswith(f"_{res}"):
                    found.add(res)
                    break

    ordered = [r for r in KNOWN_RESOLUTIONS if r in found]
    ordered += sorted(r for r in found if r not in KNOWN_RESOLUTIONS)
    return ordered


def discover_variables(resolution: str) -> set[str]:
    """Collect every variable that has at least one YAML for this resolution."""
    vars_: set[str] = set()

    for method in LAYOUT:
        if method == "SMACNP":
            root = get_method_output_dir("SMACNP") / "tuned"
            if not root.is_dir():
                continue
            suffix = f"_{resolution}.yaml"
            for p in root.glob(f"*{suffix}"):
                stem = p.stem
                if stem.endswith(f"_{resolution}"):
                    var = stem[: -(len(resolution) + 1)]
                    if var:
                        vars_.add(var)
            continue

        # Other methods: look inside the method-specific subdirectory
        rel_dir, _ = LAYOUT[method]
        parent = get_method_output_dir(method) / rel_dir.format(res=resolution)
        if not parent.is_dir():
            continue
        for p in parent.glob("*.yaml"):
            stem = p.stem
            for suffix in (
                "_idw_params",
                "_frei_params",
                "_kriging_params",
                "_gam_params",
                "_pooled_params",
                "_rgi_params",
                "_cnn_params",
            ):
                if stem.endswith(suffix):
                    var = stem[: -len(suffix)]
                    if var:
                        vars_.add(var)
                    break

    return vars_


def flatten(d: dict, prefix: str = "") -> dict:
    """Flatten nested dicts with dot keys. Non-dicts stay as-is (later stringified)."""
    out: dict = {}
    if not isinstance(d, dict):
        return {prefix or "value": d}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict):
            out.update(flatten(v, key))
        else:
            out[key] = v
    return out


def stringify(v):
    """Make a value CSV-safe."""
    if v is None or isinstance(v, (int, float, str, bool)):
        return v
    return str(v)


def collect_for_resolution(resolution: str) -> list[dict]:
    rows: list[dict] = []
    variables = sorted(discover_variables(resolution))

    for method in LAYOUT:
        for var in variables:
            path = param_path(method, var, resolution)
            if not path.exists():
                continue
            try:
                data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            except Exception as exc:  # noqa: BLE001
                rows.append(
                    {
                        "method": method,
                        "variable": var,
                        "resolution": resolution,
                        "source": str(path),
                        "error": str(exc),
                    }
                )
                continue

            flat = flatten(data) if isinstance(data, dict) else {"value": data}
            row = {
                "method": method,
                "variable": var,
                "resolution": resolution,
                "source": str(path),
            }
            for k, v in flat.items():
                row[k] = stringify(v)
            rows.append(row)

    return rows


def write_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        print(f"  (no files) -> {path}")
        return
    keys = sorted({k for r in rows for k in r})
    # Keep identifying columns first
    front = ["method", "variable", "resolution", "source"]
    keys = front + [k for k in keys if k not in front]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"  wrote {len(rows):3d} rows -> {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Directory for the per-resolution CSVs (default: <project>/hyperparams)",
    )
    args = parser.parse_args()

    project = get_project_root()
    out_dir = args.out_dir or (project / "hyperparams")
    out_dir = out_dir.resolve()

    resolutions = discover_resolutions()
    if not resolutions:
        print("No tuned-parameter directories found under Methods/*/Output/.")
        print(f"Looked relative to project root: {project}")
        sys.exit(0)

    print(f"Project root : {project}")
    print(f"Output dir   : {out_dir}")
    print(f"Resolutions  : {', '.join(resolutions)}")
    print()

    for res in resolutions:
        rows = collect_for_resolution(res)
        out_path = out_dir / f"hyperparams_{res}.csv"
        write_csv(rows, out_path)

    print("\nDone.")


if __name__ == "__main__":
    main()
