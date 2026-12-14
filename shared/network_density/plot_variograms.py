#!/usr/bin/env python3
"""Plot results from compute_variograms.py.

Loads Source/network_density/variograms.parquet and produces literature-style
figures of the fitted parameters.

Available figures (choose with --which):
  ranges          : practical range L, original vs residual, by variable and aggregation
  nugget_ratio    : relative nugget (nugget / sill) as microscale variance fraction
  sill            : total sill
  family          : best theoretical family counts
  all             : all of the above

Usage (from CODE/):
  python shared/network_density/plot_variograms.py
  python shared/network_density/plot_variograms.py --which ranges
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from paths import get_source_root, ensure_dir
from shared.plotting.labels import (
    variable_label,
    time_res_label,
    DPI,
)

# ---------------------------------------------------------------------------
sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)
plt.rcParams["figure.dpi"] = DPI
plt.rcParams["savefig.dpi"] = DPI
plt.rcParams["savefig.bbox"] = "tight"

AGG_ORDER = ["monthly", "weekly", "daily", "six_hourly", "half_hourly"]
SERIES_ORDER = ["original", "residual"]


def load_results() -> pd.DataFrame:
    path = get_source_root() / "network_density" / "variograms.parquet"
    if not path.exists():
        raise FileNotFoundError(f"run compute_variograms.py first: {path}")
    df = pd.read_parquet(path)
    df["var_label"] = df["variable"].map(lambda v: variable_label(v))
    df["agg_label"] = df["aggregation"].map(time_res_label)
    df["aggregation"] = pd.Categorical(df["aggregation"], AGG_ORDER, ordered=True)
    df["series"] = pd.Categorical(df["series"], SERIES_ORDER, ordered=True)
    return df.sort_values(["variable", "aggregation", "series"]).reset_index(drop=True)


def plot_ranges(df: pd.DataFrame, out_dir: Path) -> None:
    """Grouped bar of practical range L."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, series in zip(axes, SERIES_ORDER):
        sub = df[df["series"] == series]
        sns.barplot(
            data=sub, x="agg_label", y="L", hue="var_label",
            ax=ax, palette="tab10", errorbar=None,
        )
        ax.set_title(f"{series.capitalize()} series")
        ax.set_xlabel("Aggregation")
        ax.set_ylabel("Practical range L (m)" if series == "original" else "")
        ax.tick_params(axis="x", rotation=30)
        ax.legend(title="Variable", loc="upper right", fontsize=8)
    fig.suptitle("Practical range of spatial correlation")
    fig.savefig(out_dir / "variogram_ranges.png")
    plt.close(fig)

    # heatmap alternative
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, series in zip(axes, SERIES_ORDER):
        pivot = (
            df[df["series"] == series]
            .pivot(index="var_label", columns="agg_label", values="L")
        )
        sns.heatmap(pivot, annot=True, fmt=".0f", cmap="YlOrRd", ax=ax, cbar_kws={"label": "L (m)"})
        ax.set_title(series.capitalize())
        ax.set_xlabel("")
        ax.set_ylabel("")
    fig.suptitle("Practical range L (m)")
    fig.savefig(out_dir / "variogram_ranges_heatmap.png")
    plt.close(fig)


def plot_nugget_ratio(df: pd.DataFrame, out_dir: Path) -> None:
    """Relative nugget (microscale + measurement error fraction)."""
    df = df.copy()
    df["nugget_ratio"] = df["nugget"] / df["sill"].clip(lower=1e-12)
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(
        data=df, x="agg_label", y="nugget_ratio", hue="series",
        ax=ax, errorbar=None,
    )
    ax.set_ylabel("Nugget / sill")
    ax.set_xlabel("Aggregation")
    ax.set_title("Relative nugget (fraction of variance at zero lag)")
    ax.legend(title="Series")
    fig.savefig(out_dir / "variogram_nugget_ratio.png")
    plt.close(fig)


def plot_sill(df: pd.DataFrame, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(
        data=df, x="agg_label", y="sill", hue="series",
        ax=ax, errorbar=None,
    )
    ax.set_ylabel("Sill")
    ax.set_xlabel("Aggregation")
    ax.set_title("Total sill (nugget + partial sill)")
    ax.legend(title="Series")
    fig.savefig(out_dir / "variogram_sill.png")
    plt.close(fig)


def plot_family(df: pd.DataFrame, out_dir: Path) -> None:
    """Best family frequency."""
    counts = (
        df.groupby(["series", "family"], observed=True)
        .size()
        .reset_index(name="n")
    )
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.barplot(data=counts, x="family", y="n", hue="series", ax=ax)
    ax.set_ylabel("Number of fits")
    ax.set_xlabel("Best family (lowest WSS)")
    ax.set_title("Selected theoretical model")
    fig.savefig(out_dir / "variogram_family.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--which",
        default="all",
        choices=["ranges", "nugget_ratio", "sill", "family", "all"],
        help="Which figure set to produce",
    )
    args = parser.parse_args()

    df = load_results()
    out_dir = ensure_dir(get_source_root() / "network_density" / "plots")
    print(f"loaded {len(df)} rows, writing to {out_dir}")

    which = args.which
    if which in ("ranges", "all"):
        plot_ranges(df, out_dir)
    if which in ("nugget_ratio", "all"):
        plot_nugget_ratio(df, out_dir)
    if which in ("sill", "all"):
        plot_sill(df, out_dir)
    if which in ("family", "all"):
        plot_family(df, out_dir)

    print("done")


if __name__ == "__main__":
    main()
