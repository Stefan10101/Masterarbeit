#!/usr/bin/env python3
"""Plot diagnostics from the variogram results table.

Loads Source/network_density/variograms.parquet and produces literature-style
figures. Choose the plot type with --type.

Available types:
  ranges   – practical range L (original vs residual)
  nugget   – nugget / sill fraction
  family   – selected theoretical family
  summary  – all of the above + table
  curve    – empirical points + fitted curve for one variable/aggregation
             (recomputes on the fly; requires data)

Runnable from repository root (CODE/):
  python shared/network_density/plot_variograms.py --type ranges
  python shared/network_density/plot_variograms.py --type curve --variable temp_mean --aggregation daily
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CODE_DIR = Path(__file__).resolve().parents[2]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from paths import get_source_root, ensure_dir, get_plots_root
from shared.plotting.labels import (
    variable_label,
    time_res_label,
    DPI,
)

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def load_results() -> pd.DataFrame:
    path = get_source_root() / "network_density" / "variograms.parquet"
    if not path.exists():
        path = path.with_suffix(".csv")
    if not path.exists():
        raise FileNotFoundError(f"no variogram results found at {path.parent}")
    df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    return df


def out_dir() -> Path:
    return ensure_dir(get_plots_root() / "network_density")


def _pivot_metric(df: pd.DataFrame, metric: str, series: str) -> pd.DataFrame:
    sub = df[df["series"] == series]
    if sub.empty:
        return pd.DataFrame()
    return sub.pivot(index="variable", columns="aggregation", values=metric)


# ---------------------------------------------------------------------------
# plot functions
# ---------------------------------------------------------------------------
def plot_ranges(df: pd.DataFrame) -> None:
    """Grouped bar of practical range L, original vs residual."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, series in zip(axes, ("original", "residual")):
        sub = df[df["series"] == series].copy()
        if sub.empty:
            continue
        sub["var_label"] = sub["variable"].map(variable_label)
        sub["agg_label"] = sub["aggregation"].map(time_res_label)
        pivot = sub.pivot(index="var_label", columns="agg_label", values="L")
        pivot.plot(kind="bar", ax=ax, rot=0)
        ax.set_title(f"Practical range L  ({series})")
        ax.set_ylabel("L (m)")
        ax.set_xlabel("")
        ax.legend(title="aggregation", fontsize=8)
    fig.tight_layout()
    dest = out_dir() / "ranges.png"
    fig.savefig(dest, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {dest}")


def plot_nugget(df: pd.DataFrame) -> None:
    """Nugget / sill fraction."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    df = df.copy()
    df["nugget_frac"] = df["nugget"] / df["sill"].replace(0, np.nan)
    for ax, series in zip(axes, ("original", "residual")):
        sub = df[df["series"] == series]
        if sub.empty:
            continue
        sub["var_label"] = sub["variable"].map(variable_label)
        sub["agg_label"] = sub["aggregation"].map(time_res_label)
        pivot = sub.pivot(index="var_label", columns="agg_label", values="nugget_frac")
        pivot.plot(kind="bar", ax=ax, rot=0)
        ax.set_title(f"Nugget fraction  ({series})")
        ax.set_ylabel("nugget / sill")
        ax.set_xlabel("")
        ax.set_ylim(0, 1)
        ax.legend(title="aggregation", fontsize=8)
    fig.tight_layout()
    dest = out_dir() / "nugget_fraction.png"
    fig.savefig(dest, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {dest}")


def plot_family(df: pd.DataFrame) -> None:
    """Which family was selected (count or heatmap-like)."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, series in zip(axes, ("original", "residual")):
        sub = df[df["series"] == series]
        if sub.empty:
            continue
        counts = sub.groupby(["variable", "family"]).size().unstack(fill_value=0)
        counts.index = counts.index.map(variable_label)
        counts.plot(kind="bar", stacked=True, ax=ax, rot=0)
        ax.set_title(f"Selected family  ({series})")
        ax.set_ylabel("count")
        ax.legend(title="family", fontsize=8)
    fig.tight_layout()
    dest = out_dir() / "family.png"
    fig.savefig(dest, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {dest}")


def plot_summary(df: pd.DataFrame) -> None:
    """Combined overview: ranges + nugget + family."""
    plot_ranges(df)
    plot_nugget(df)
    plot_family(df)
    # also a tidy table image
    fig, ax = plt.subplots(figsize=(12, max(4, 0.4 * len(df))))
    ax.axis("off")
    table = df.copy()
    table["variable"] = table["variable"].map(variable_label)
    table["aggregation"] = table["aggregation"].map(time_res_label)
    table = table.round({"L": 0, "nugget": 3, "sill": 3})
    tbl = ax.table(
        cellText=table.values,
        colLabels=table.columns,
        loc="center",
        cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8)
    tbl.scale(1, 1.2)
    dest = out_dir() / "summary_table.png"
    fig.savefig(dest, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {dest}")


def plot_curve(df: pd.DataFrame, variable: str, aggregation: str) -> None:
    """Recompute empirical and overlay the fitted model for one case.

    Uses the same residual and pooling logic as the compute script.
    """
    from shared.network_density.compute_variograms import (
        load_stations,
        process_variable_aggregation,
        practical_range,
    )
    # simpler: just re-run the single combination and capture the empirical if we expose it
    # for now, plot the theoretical curve from stored params
    sub = df[(df["variable"] == variable) & (df["aggregation"] == aggregation)]
    if sub.empty:
        print(f"no results for {variable} / {aggregation}")
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, series in zip(axes, ("original", "residual")):
        row = sub[sub["series"] == series]
        if row.empty:
            continue
        row = row.iloc[0]
        # reconstruct approximate curve (we do not have the raw range parameter,
        # only practical L; reverse it for plotting)
        fam = row["family"]
        L = row["L"]
        if fam == "exponential":
            rng = L / 3.0
        elif fam == "gaussian":
            rng = L / np.sqrt(3.0)
        else:
            rng = L
        h = np.linspace(0, L * 1.5, 200)
        # simple model evaluation using the same gamma formula
        from kriging_core import gamma_from_params
        gamma = gamma_from_params(h, row["nugget"], row["sill"] - row["nugget"], rng, fam)
        ax.plot(h, gamma, label=f"{fam} (L={L:.0f} m)")
        ax.axhline(row["sill"], color="gray", ls="--", lw=0.8, label="sill")
        ax.set_title(f"{variable_label(variable)}  {time_res_label(aggregation)}  ({series})")
        ax.set_xlabel("distance (m)")
        ax.set_ylabel("semivariance")
        ax.legend(fontsize=8)
    fig.tight_layout()
    dest = out_dir() / f"curve_{variable}_{aggregation}.png"
    fig.savefig(dest, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {dest}")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main() -> None:
    p = argparse.ArgumentParser(description="Plot variogram diagnostics")
    p.add_argument(
        "--type",
        choices=("ranges", "nugget", "family", "summary", "curve"),
        default="summary",
        help="which figure set to produce",
    )
    p.add_argument("--variable", default="temp_mean", help="for --type curve")
    p.add_argument("--aggregation", default="daily", help="for --type curve")
    args = p.parse_args()

    df = load_results()
    print(f"loaded {len(df)} rows")

    if args.type == "ranges":
        plot_ranges(df)
    elif args.type == "nugget":
        plot_nugget(df)
    elif args.type == "family":
        plot_family(df)
    elif args.type == "summary":
        plot_summary(df)
    elif args.type == "curve":
        plot_curve(df, args.variable, args.aggregation)


if __name__ == "__main__":
    main()
