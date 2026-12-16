#!/usr/bin/env python3
"""Compare nested / produce LLOCV parquet files across interpolation methods.

Metrics from shared.metrics (core + precip/snow extras).
Writes per-variable diagnostics and cross-variable heatmaps to
Plots/llocv_compare/{time_resolution}/{variable}/ and .../_overview/.

Uncertainty representation (thesis):
  Error-metric plots (RMSE, MAE, ME, ...) show the mean of the per-station
  metric values together with a 95 % percentile bootstrap confidence
  interval for that mean. Stations are resampled with replacement
  (n_boot=200); the band/error bar is the 2.5th–97.5th percentile of the
  bootstrap means. Equal weight per held-out station. Groups with fewer
  than 3 stations omit the interval (mean still shown). The interval
  width correctly reflects sampling uncertainty of the mean.

Thesis-only output:
  Selected figures listed in THESIS_PLOTS are additionally copied into
  Plots/llocv_compare/{time_resolution}/{variable}/thesis_plots/.
  The full diagnostic set remains in the parent folder. Edit THESIS_PLOTS
  to add or remove figures without touching plot calls.

Variable-specific comparisons use the best method (lowest RMSE) as reference.
Model-specific comparisons (by_method/) use IDW as reference.

Usage (from CODE/):
  python shared/plotting/compare_llocv.py --variable all --time-resolution weekly
  python shared/plotting/compare_llocv.py --variable temp_mean --split test

--variable all plots every parent and child variable from COLUMN_VARS
(precip_sum, temp_mean/min/max, wind_mean/max, rh_mean, snow_mean/max/min,
swe/min/max). Overview heatmaps include the same set.
"""

from __future__ import annotations

from pathlib import Path
import argparse
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CODE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_DIR))

from shared.metrics import (
    compute_metrics as shared_metrics,
    get_trace,
    precip_scores,
    rmse_over_std,
)
from paths import (  # noqa: E402
    get_dem_path,
    get_llocv_compare_dir,
    get_llocv_path,
    get_method_output_dir,
    get_nested_llocv_path,
    get_station_terrain_path,
    get_metadata_path,
)
from shared.splits.evaluation_sets import COLUMN_VARS  # noqa: E402
from shared.plotting.labels import (  # noqa: E402
    method_label, method_color, variable_label, metric_label,
    time_res_label, metric_cmap,
    SEASONS, SEASON_ORDER, ELEV_BINS, ELEV_LABELS, DPI,
)


def make_title(var: str, what: str, method: str = "", time_res: str = "") -> str:
    """variable | what is shown | method | time resolution.

    Omit method when the figure shows more than one method.
    Empty parts are dropped.
    """
    parts = []
    if var:
        parts.append(variable_label(var))
    parts.append(what)
    if method:
        parts.append(method_label(method))
    if time_res:
        parts.append(time_res_label(time_res))
    return " | ".join(parts)


def style_time_axis(ax, times, time_res: str):
    """Abbreviated month ticks, every second label, matching the station timeseries."""
    if times is None or len(times) == 0:
        return
    tmin, tmax = pd.to_datetime(times).min(), pd.to_datetime(times).max()
    if time_res in ("monthly", "daily"):
        ticks = pd.date_range(tmin.replace(day=1), tmax, freq="MS")
        ax.set_xticks(ticks)
        labels = [t.strftime("%b") if i % 2 == 0 else "" for i, t in enumerate(ticks)]
        ax.set_xticklabels(labels, fontsize=6, rotation=45, ha="right")
    elif time_res == "weekly":
        ticks = pd.date_range(tmin, tmax, freq="2W")
        ax.set_xticks(ticks)
        ax.set_xticklabels([t.strftime("%d %b") for t in ticks], fontsize=6, rotation=45, ha="right")
    else:
        ticks = pd.date_range(tmin, tmax, freq="W")
        ax.set_xticks(ticks)
        ax.set_xticklabels([t.strftime("%d %b") for t in ticks], fontsize=6, rotation=45, ha="right")

# Parent variables for the method-level summary figures.
# SLR removed (not used in the thesis suite).
PARENTS = ["precip_sum", "temp_mean", "wind_mean", "rh_mean", "snow_mean", "swe"]

# Figures that belong in the thesis_plots subfolder (filename only).
# Add or remove entries to control what is copied after generation.
THESIS_PLOTS = {
    "test_error_bars.png",
    "test_skill_bars.png",
    "elev_rmse.png",
    "elev_mae.png",
    "season_rmse.png",
    "season_mae.png",
    "test_rmse_over_time.png",
    "test_elev_rmse_curve.png",
    "test_scatter.png",
    "test_combined.png",
    "test_spatial_rmse.png",
    "test_station_rmse_box.png",
}

# Active thesis suite. Internal keys (folders / parquet method column).
# Display abbreviations come from labels.method_label.
DEFAULT_METHODS = [
    "IDW", "Kriging", "Frei", "GAM", "RFSI", "CNN", "SMACNP", "RGI",
]


def _finite(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    return x[m], y[m]


def _percentile_limits(vals, lo=1.0, hi=99.0, pad=0.04):
    """Robust axis limits from percentiles. Returns (lo, hi) or None."""
    v = np.asarray(vals, dtype=float)
    v = v[np.isfinite(v)]
    if v.size < 2:
        return None
    p_lo, p_hi = np.percentile(v, [lo, hi])
    span = p_hi - p_lo
    if span <= 0:
        span = max(abs(p_hi), 1.0)
    return float(p_lo - pad * span), float(p_hi + pad * span)


def _annotate_scores(ax, obs, pred):
    """MAE / RMSE / Corr in the upper-left, white background."""
    met = compute_metrics(obs, pred)
    txt = (f"MAE: {met['mae']:.3f}\n"
           f"RMSE: {met['rmse']:.3f}\n"
           f"Corr: {met['r']:.3f}")
    ax.text(0.03, 0.97, txt, transform=ax.transAxes, va="top", ha="left",
            fontsize=8, family="monospace",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white",
                      alpha=0.8, edgecolor="none"))


def _hexbin(ax, x, y, extent=None, cmap="viridis", gridsize=80):
    """Density hexbin. Grid is built on the visible extent, not the full data range.

    Without extent, hexbin sizes cells over the raw data range; clipping the
    axes afterwards leaves a few huge cells in the window. A log colour scale
    keeps the dense corner readable on zero-inflated variables.
    """
    from matplotlib.colors import LogNorm
    x, y = _finite(x, y)
    if x.size == 0:
        return None
    kw = dict(gridsize=gridsize, cmap=cmap, mincnt=1, linewidths=0)
    if extent is not None:
        kw["extent"] = extent
        # Only points inside the window contribute to the grid.
        x0, x1, y0, y1 = extent
        m = (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
        x, y = x[m], y[m]
        if x.size == 0:
            return None
    # LogNorm needs a positive vmin; mincnt=1 already drops empty bins.
    kw["norm"] = LogNorm(vmin=1)
    return ax.hexbin(x, y, **kw)


def _add_cbar(fig, hb, ax, label="Density of Points"):
    """Colorbar attached to a single axes, outside the plot area."""
    if hb is None:
        return
    cbar = fig.colorbar(hb, ax=ax, shrink=0.85, pad=0.03, fraction=0.046)
    cbar.set_label(label, fontsize=8)
    cbar.ax.tick_params(labelsize=7)


# Fixed physical axis limits for obs-vs-pred scatters.
# Keyed by (family, time_resolution). Values chosen from the variable profile
# (p90 + typical alpine extremes) so most points stay inside without the axis
# being dominated by a few outliers.
FIXED_AXES = {
    # temperature (°C) — range is similar across resolutions
    ("temp", "monthly"): (-25, 40),
    ("temp", "weekly"): (-25, 40),
    ("temp", "daily"): (-25, 40),
    ("temp", "six_hourly"): (-25, 40),
    # precipitation (mm)
    ("precip", "monthly"): (0, 250),
    ("precip", "weekly"): (0, 80),
    ("precip", "daily"): (0, 40),
    ("precip", "six_hourly"): (0, 12),
    # wind (m/s)
    ("wind", "monthly"): (0, 15),
    ("wind", "weekly"): (0, 15),
    ("wind", "daily"): (0, 18),
    ("wind", "six_hourly"): (0, 20),
    ("wind_max", "monthly"): (0, 40),
    ("wind_max", "weekly"): (0, 30),
    ("wind_max", "daily"): (0, 25),
    ("wind_max", "six_hourly"): (0, 20),
    # relative humidity (%)
    ("rh", "monthly"): (0, 100),
    ("rh", "weekly"): (0, 100),
    ("rh", "daily"): (0, 100),
    ("rh", "six_hourly"): (0, 100),
    # snow height (cm)
    ("snow", "monthly"): (0, 300),
    ("snow", "weekly"): (0, 250),
    ("snow", "daily"): (0, 200),
    ("snow", "six_hourly"): (0, 200),
    # snow water equivalent (mm)
    ("swe", "monthly"): (0, 500),
    ("swe", "weekly"): (0, 400),
    ("swe", "daily"): (0, 400),
    ("swe", "six_hourly"): (0, 400),
}

# Residual y-limits (pred - obs). Tighter than the value span so the bulk is readable.
FIXED_RESIDUAL = {
    ("temp", "monthly"): (-8, 8),
    ("temp", "weekly"): (-8, 8),
    ("temp", "daily"): (-10, 10),
    ("temp", "six_hourly"): (-10, 10),
    ("precip", "monthly"): (-80, 80),
    ("precip", "weekly"): (-40, 40),
    ("precip", "daily"): (-20, 20),
    ("precip", "six_hourly"): (-8, 8),
    ("wind", "monthly"): (-5, 5),
    ("wind", "weekly"): (-5, 5),
    ("wind", "daily"): (-6, 6),
    ("wind", "six_hourly"): (-6, 6),
    ("wind_max", "monthly"): (-15, 15),
    ("wind_max", "weekly"): (-12, 12),
    ("wind_max", "daily"): (-10, 10),
    ("wind_max", "six_hourly"): (-8, 8),
    ("rh", "monthly"): (-20, 20),
    ("rh", "weekly"): (-25, 25),
    ("rh", "daily"): (-30, 30),
    ("rh", "six_hourly"): (-30, 30),
    ("snow", "monthly"): (-60, 60),
    ("snow", "weekly"): (-50, 50),
    ("snow", "daily"): (-40, 40),
    ("snow", "six_hourly"): (-40, 40),
    ("swe", "monthly"): (-100, 100),
    ("swe", "weekly"): (-80, 80),
    ("swe", "daily"): (-80, 80),
    ("swe", "six_hourly"): (-80, 80),
}


def _axis_family(var: str) -> str:
    v = var.lower()
    if v.startswith("temp"):
        return "temp"
    if v.startswith("precip"):
        return "precip"
    if v.startswith("wind_max"):
        return "wind_max"
    if v.startswith("wind"):
        return "wind"
    if v.startswith("rh"):
        return "rh"
    if v.startswith("snow"):
        return "snow"
    if v.startswith("swe"):
        return "swe"
    return ""


def _fixed_limits(var: str, time_res: str):
    """Return (lo, hi) for obs-vs-pred axes, or None if unknown."""
    fam = _axis_family(var)
    key = (fam, time_res.lower())
    if key in FIXED_AXES:
        return FIXED_AXES[key]
    # fallback: same family, any resolution
    for (f, _), lim in FIXED_AXES.items():
        if f == fam:
            return lim
    return None


def _fixed_residual(var: str, time_res: str):
    """Return (lo, hi) for residual axes, or None."""
    fam = _axis_family(var)
    key = (fam, time_res.lower())
    if key in FIXED_RESIDUAL:
        return FIXED_RESIDUAL[key]
    for (f, _), lim in FIXED_RESIDUAL.items():
        if f == fam:
            return lim
    return None


def _apply_fixed(ax, var: str, time_res: str, equal: bool = True):
    """Set fixed physical limits. Returns (lo, hi) or None."""
    lim = _fixed_limits(var, time_res)
    if lim is None:
        return None
    lo, hi = lim
    ax.set_xlim(lo, hi)
    if equal:
        ax.set_ylim(lo, hi)
    return lim


def compute_metrics(obs, pred) -> dict:
    """Delegate to the shared evaluation set (core scores only)."""
    return shared_metrics(obs, pred)


def precip_extra(obs, pred, trace: float) -> dict:
    o = np.asarray(obs, dtype=float)
    p = np.asarray(pred, dtype=float)
    m = np.isfinite(o) & np.isfinite(p)
    o, p = o[m], p[m]
    ow, pw = o >= trace, p >= trace
    n = len(o)
    hits = int(np.sum(ow & pw))
    fa = int(np.sum(~ow & pw))
    miss = int(np.sum(ow & ~pw))
    wet = ow
    rmse_wet = float(np.sqrt(np.mean((p[wet] - o[wet]) ** 2))) if wet.any() else np.nan
    freq_bias = float(pw.mean() / ow.mean()) if ow.any() else np.nan
    denom = hits + fa + miss
    ets = np.nan
    if n and denom:
        hits_rand = (hits + miss) * (hits + fa) / n
        ets = float((hits - hits_rand) / (denom - hits_rand)) if (denom - hits_rand) else np.nan
    return {"rmse_wet": rmse_wet, "freq_bias": freq_bias, "pod": hits / (hits + miss) if (hits + miss) else np.nan,
            "far": fa / (hits + fa) if (hits + fa) else np.nan, "ets": ets}


def bootstrap_mean_stats(g: pd.DataFrame, metric: str = "rmse",
                         n_boot: int = 200, seed: int = 42) -> tuple[float, float, float]:
    """Bootstrap confidence interval for the mean of per-station metric values.

    Stations are the resampling units (equal weight per held-out station).
    For each bootstrap replicate the stations are drawn with replacement,
    the metric is recomputed per station, and the mean of those station
    scores is recorded. The returned interval is the 2.5th–97.5th
    percentile of the bootstrap means (95 % CI of the mean).

    Groups with fewer than 3 stations return (nan, nan, nan) for the
    interval so unstable estimates are not plotted. The point estimate
    (ordinary mean) is still returned when at least one station exists.

    Documented normalisation: unweighted mean of station-level scores;
    bootstrap CI of that mean. Sparse bins produce wider intervals,
    correctly reflecting higher uncertainty of the mean.
    """
    if "station_name" not in g.columns or g.empty:
        return np.nan, np.nan, np.nan
    station_vals = []
    for _, gs in g.groupby("station_name"):
        o = gs.observed.to_numpy(dtype=float)
        p = gs.predicted.to_numpy(dtype=float)
        m = np.isfinite(o) & np.isfinite(p)
        if m.sum() < 2:
            continue
        o, p = o[m], p[m]
        if metric == "rmse":
            val = float(np.sqrt(np.mean((p - o) ** 2)))
        elif metric == "mae":
            val = float(np.mean(np.abs(p - o)))
        elif metric == "me":
            val = float(np.mean(p - o))
        else:
            continue
        if np.isfinite(val):
            station_vals.append(val)
    if not station_vals:
        return np.nan, np.nan, np.nan
    arr = np.asarray(station_vals, dtype=float)
    mu = float(np.mean(arr))
    n = arr.size
    if n < 3:
        return mu, np.nan, np.nan
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        sample = rng.choice(arr, size=n, replace=True)
        boots[i] = float(np.mean(sample))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return mu, float(lo), float(hi)


def _norm_cols(df: pd.DataFrame) -> pd.DataFrame:
    rename = {}
    cols = {c.lower(): c for c in df.columns}
    for want, aliases in {
        "observed": ("observed", "obs", "actual", "y_true"),
        "predicted": ("predicted", "pred", "yhat", "y_pred"),
        "station_name": ("station_name", "station", "name"),
        "time": ("time", "timestamp", "date"),
        "split": ("split",),
        "elev": ("elev", "elevation", "z", "height"),
    }.items():
        for a in aliases:
            if a in cols:
                rename[cols[a]] = want
                break
    out = df.rename(columns=rename).copy()
    if "time" in out.columns:
        out["time"] = pd.to_datetime(out["time"], utc=True, errors="coerce").dt.tz_localize(None)
    return out


def _label_from_path(method: str, path: Path) -> str:
    # Active suite is residual kriging only; keep the method name so heatmaps match.
    return method


def find_parquets(method: str, var: str, time_res: str, domain: str, resolution: int,
                  start: str, end: str) -> list[Path]:
    hits: list[Path] = []
    nested = get_nested_llocv_path(method, var, time_res, domain)
    if nested.exists():
        hits.append(nested)
    ndir = nested.parent
    if ndir.exists():
        hits.extend(sorted(ndir.glob(f"{var}*{time_res}*nested_llocv.parquet")))
        hits.extend(sorted(ndir.glob(f"*_{var}_{time_res}_nested_llocv.parquet")))
    prod = get_llocv_path(method, domain, var, resolution, start, end, time_res)
    if prod.exists():
        hits.append(prod)
    pdir = get_method_output_dir(method) / "llocv" / domain / f"res_{resolution}m" / var
    if pdir.exists():
        # Restrict to the requested timescale; the folder holds monthly/weekly/daily together.
        hits.extend(sorted(pdir.glob(f"*{time_res}*llocv.parquet")))
    # SMACNP writes Output/llocv/{time_res}/{var}_heldout.parquet (no nested/ layout).
    held = get_method_output_dir(method) / "llocv" / time_res / f"{var}_heldout.parquet"
    if held.exists():
        hits.append(held)
    hdir = get_method_output_dir(method) / "llocv" / time_res
    if hdir.exists():
        hits.extend(sorted(hdir.glob(f"{var}*heldout*.parquet")))
    seen, out = set(), []
    for path in hits:
        key = str(path.resolve()) if path.exists() else None
        if key and key not in seen:
            seen.add(key)
            out.append(path)
    return out


def attach_elev(df: pd.DataFrame) -> pd.DataFrame:
    """Attach station elevation from the shared terrain cache (fallback: overview)."""
    if "elev" in df.columns and df["elev"].notna().any():
        return df
    if "station_name" not in df.columns:
        return df
    meta = None
    terrain = get_station_terrain_path()
    if terrain.exists():
        try:
            sta = pd.read_parquet(terrain, columns=["station_name", "elev"])
            meta = sta.drop_duplicates("station_name")
        except Exception:
            meta = None
    if meta is None:
        overview = get_metadata_path()
        if overview.exists():
            try:
                sta = pd.read_csv(overview, usecols=lambda c: c in ("station_name", "elev", "elevation"))
                col = "elev" if "elev" in sta.columns else "elevation"
                if col in sta.columns and "station_name" in sta.columns:
                    meta = sta[["station_name", col]].drop_duplicates("station_name").rename(columns={col: "elev"})
            except Exception:
                meta = None
    if meta is None:
        return df
    return df.merge(meta, on="station_name", how="left")


def load_all(methods, var, time_res, domain, resolution, start, end) -> pd.DataFrame:
    frames = []
    for method in methods:
        paths = find_parquets(method, var, time_res, domain, resolution, start, end)
        if not paths:
            print(f"  skip {method}: no LLOCV parquet", flush=True)
            continue
        for path in paths:
            raw = pd.read_parquet(path)
            df = _norm_cols(raw)
            if "observed" not in df.columns or "predicted" not in df.columns:
                print(f"  skip {path.name}: missing observed/predicted", flush=True)
                continue
            label = _label_from_path(method, path)
            df["method"] = label
            df["source"] = str(path)
            if "split" not in df.columns:
                # SMACNP heldout parquet is the test evaluation; it has no split column.
                df["split"] = "test" if "heldout" in path.name.lower() else "all"
            df = attach_elev(df)
            print(f"  {label:12} {len(df):7d} rows  {path}", flush=True)
            frames.append(df)
    if not frames:
        raise FileNotFoundError("no LLOCV parquet found for any method")
    return pd.concat(frames, ignore_index=True)


def season_of(ts: pd.Series) -> pd.Series:
    m = pd.to_datetime(ts).dt.month
    out = pd.Series(index=ts.index, dtype=object)
    for name, months in SEASONS.items():
        out[m.isin(months)] = name
    return out


def metrics_table(df: pd.DataFrame, var: str, time_res: str) -> pd.DataFrame:
    rows = []
    is_p = var.lower().startswith("precip") or var.lower().startswith("snow")
    trace = get_trace(var, time_res) if is_p else None
    for (method, split), g in df.groupby(["method", "split"], sort=False):
        row = {"method": method, "split": split, "subset": "all",
               **shared_metrics(g.observed, g.predicted, var, time_res, trace=trace)}
        rows.append(row)
    for method, g0 in df.groupby("method", sort=False):
        row = {"method": method, "split": "all", "subset": "all",
               **shared_metrics(g0.observed, g0.predicted, var, time_res, trace=trace)}
        rows.append(row)
        g0 = g0.copy()
        g0["season"] = season_of(g0["time"])
        for season, gs in g0.groupby("season"):
            row = {"method": method, "split": "all", "subset": str(season),
                   **shared_metrics(gs.observed, gs.predicted, var, time_res, trace=trace)}
            rows.append(row)
        if "elev" in g0.columns and g0["elev"].notna().any():
            g0["eband"] = pd.cut(g0["elev"], ELEV_BINS, labels=ELEV_LABELS, include_lowest=True)
            for band, gb in g0.groupby("eband", observed=True):
                row = {"method": method, "split": "all", "subset": f"elev:{band}",
                       **shared_metrics(gb.observed, gb.predicted, var, time_res, trace=trace)}
                rows.append(row)
    return pd.DataFrame(rows)


def _color(name: str):
    return method_color(name)


def plot_bars(tab: pd.DataFrame, subset: str, split: str, metrics: list[str], title: str, out: Path,
              df: pd.DataFrame | None = None):
    """Bar plot of overall metrics. When df is supplied, error bars show the
    2.5th–97.5th percentile of per-station scores for error metrics.
    """
    sub = tab[(tab["subset"] == subset) & (tab["split"] == split)].copy()
    if sub.empty:
        sub = tab[(tab["subset"] == subset) & (tab["split"] == "all")].copy()
        split = "all"
    if sub.empty:
        return
    sub = sub.drop_duplicates("method")
    methods = list(sub["method"])
    fig, axes = plt.subplots(1, len(metrics), figsize=(3.2 * len(metrics), 4.2), sharex=True)
    if len(metrics) == 1:
        axes = [axes]
    x = np.arange(len(methods))
    for ax, met in zip(axes, metrics):
        use_station = df is not None and met in ("rmse", "mae", "me")
        if use_station:
            vals, yerr_lo, yerr_hi = [], [], []
            part = df[df["split"] == split] if split != "all" and "split" in df.columns else df
            for method in methods:
                g = part[part["method"] == method]
                mu, lo, hi = bootstrap_mean_stats(g, met)
                vals.append(mu)
                yerr_lo.append(mu - lo if np.isfinite(lo) else 0)
                yerr_hi.append(hi - mu if np.isfinite(hi) else 0)
            ax.bar(x, vals, color=[_color(m) for m in methods], width=0.72)
            if any(yerr_hi):
                ax.errorbar(x, vals, yerr=[yerr_lo, yerr_hi], fmt="none",
                            ecolor="k", elinewidth=0.8, capsize=2, alpha=0.6)
        else:
            vals = sub[met].to_numpy(float)
            ax.bar(x, vals, color=[_color(m) for m in methods], width=0.72)
        ax.set_xticks(x)
        ax.set_xticklabels([method_label(m) for m in methods], rotation=45, ha="right")
        ax.set_title(metric_label(met) + (" (station mean)" if use_station else ""))
        ax.grid(axis="y", alpha=0.3)
        if met in ("nse", "kge", "ccc", "r"):
            ax.set_ylim(min(0.0, np.nanmin(vals) - 0.05) if np.isfinite(vals).any() else 0, 1.02)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out, dpi=DPI)
    plt.close(fig)


def plot_grouped(tab: pd.DataFrame, subset_prefix: str, metric: str, title: str, out: Path,
                 df: pd.DataFrame | None = None):
    """Grouped bars. When df is supplied and metric is an error score,
    bars show the mean of per-station scores and error bars show the
    2.5th–97.5th percentile of those station scores.
    """
    sub = tab[tab["subset"].astype(str).str.startswith(subset_prefix) | (tab["subset"].isin(SEASONS))].copy()
    if subset_prefix == "elev:":
        sub = tab[tab["subset"].astype(str).str.startswith("elev:")].copy()
        groups = [f"elev:{b}" for b in ELEV_LABELS]
        labels = ELEV_LABELS
    else:
        groups = list(SEASONS)
        labels = groups
        sub = tab[tab["subset"].isin(groups) & (tab["split"] == "all")].copy()
    if sub.empty:
        return
    methods = list(dict.fromkeys(sub["method"]))
    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    x = np.arange(len(groups))
    width = 0.8 / max(len(methods), 1)
    use_station = df is not None and metric in ("rmse", "mae", "me")
    for i, method in enumerate(methods):
        vals, yerr_lo, yerr_hi = [], [], []
        for gname in groups:
            if use_station:
                # Reconstruct the group from raw df
                part = df[df["method"] == method].copy()
                if subset_prefix == "elev:":
                    band = gname.split(":", 1)[1]
                    part = part.dropna(subset=["elev"])
                    part["eband"] = pd.cut(part["elev"], ELEV_BINS, labels=ELEV_LABELS, include_lowest=True)
                    gb = part[part["eband"].astype(str) == band]
                else:
                    part["season"] = season_of(part["time"])
                    gb = part[part["season"] == gname]
                mu, lo, hi = bootstrap_mean_stats(gb, metric)
                vals.append(mu)
                yerr_lo.append(mu - lo if np.isfinite(lo) else 0)
                yerr_hi.append(hi - mu if np.isfinite(hi) else 0)
            else:
                hit = sub[(sub["method"] == method) & (sub["subset"] == gname)]
                vals.append(float(hit[metric].iloc[0]) if len(hit) else np.nan)
                yerr_lo.append(0)
                yerr_hi.append(0)
        ypos = x + i * width - 0.4 + width / 2
        ax.bar(ypos, vals, width=width, label=method_label(method), color=_color(method))
        if use_station and any(yerr_hi):
            ax.errorbar(ypos, vals, yerr=[yerr_lo, yerr_hi], fmt="none",
                        ecolor="k", elinewidth=0.8, capsize=2, alpha=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel(metric_label(metric) + (" (station mean)" if use_station else ""))
    ax.set_title(title)
    ax.legend(ncol=min(5, len(methods)), fontsize=8, frameon=False)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=DPI)
    plt.close(fig)


def plot_taylor(df: pd.DataFrame, split: str, title: str, out: Path):
    part = df[df["split"] == split] if split != "all" and "split" in df.columns else df
    fig = plt.figure(figsize=(6.4, 6.2))
    ax = fig.add_subplot(111, polar=True)
    ref_std = None
    for method, g in part.groupby("method"):
        m = np.isfinite(g.observed) & np.isfinite(g.predicted)
        o, p = g.observed[m].to_numpy(), g.predicted[m].to_numpy()
        if len(o) < 2:
            continue
        so, sp = float(np.std(o)), float(np.std(p))
        r = float(np.corrcoef(o, p)[0, 1])
        if ref_std is None:
            ref_std = so
        theta = np.arccos(np.clip(r, -1, 1))
        ax.plot(theta, sp, "o", ms=8, color=_color(method), label=method_label(method))
    if ref_std:
        ax.plot(0.0, ref_std, "k*", ms=12, label="obs")
        ax.set_ylim(0, max(ref_std * 1.6, ax.get_ylim()[1]))
    ax.set_thetamin(0)
    ax.set_thetamax(90)
    ax.set_title(title, pad=16)
    ax.legend(loc="upper right", bbox_to_anchor=(1.28, 1.08), fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def plot_skill(tab: pd.DataFrame, ref: str, split: str, title: str, out: Path):
    """Skill score 1 - MSE / MSE_ref against a baseline method."""
    sub = tab[(tab["subset"] == "all") & (tab["split"] == split)]
    if sub.empty:
        sub = tab[(tab["subset"] == "all") & (tab["split"] == "all")]
    refs = sub[sub["method"] == ref]
    if refs.empty:
        return
    mse_ref = float(refs["rmse"].iloc[0]) ** 2
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    methods, scores = [], []
    for _, row in sub.iterrows():
        methods.append(row["method"])
        mse = float(row["rmse"]) ** 2
        scores.append(1.0 - mse / mse_ref if mse_ref > 0 else np.nan)
    x = np.arange(len(methods))
    ax.bar(x, scores, color=[_color(m) for m in methods])
    ax.axhline(0.0, color="k", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=45, ha="right")
    ax.set_ylabel(f"1 - MSE / MSE_{ref}")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=DPI)
    plt.close(fig)


def plot_roc(df, split, var, time_res, out: Path, title: str):
    """ROC curves for wet/dry occurrence (precip/snow) or for values above the median (other variables).

    One curve per method. Pure numpy implementation (no sklearn).
    """
    part = _split(df, split)
    if part.empty or "observed" not in part.columns:
        return
    is_wet = var.lower().startswith("precip") or var.lower().startswith("snow")
    if is_wet:
        trace = get_trace(var, time_res) if get_trace else 0.1
        if trace is None:
            trace = 0.1
        event = lambda o: o >= trace
        xlabel = f"false alarm rate (trace={trace})"
    else:
        med = float(np.nanmedian(part["observed"]))
        event = lambda o: o >= med
        xlabel = f"false alarm rate (threshold=median {med:.2f})"

    def _roc(y_true, scores):
        # Sort by descending score
        order = np.argsort(-scores)
        y = y_true[order]
        n_pos = y.sum()
        n_neg = len(y) - n_pos
        if n_pos == 0 or n_neg == 0:
            return None, None, np.nan
        tpr = np.cumsum(y) / n_pos
        fpr = np.cumsum(1 - y) / n_neg
        # prepend (0,0)
        tpr = np.concatenate([[0], tpr])
        fpr = np.concatenate([[0], fpr])
        # np.trapz removed in NumPy 2.0; trapezoid is the replacement.
        trap = getattr(np, "trapezoid", None) or getattr(np, "trapz")
        auc_val = float(trap(tpr, fpr))
        return fpr, tpr, auc_val

    fig, ax = plt.subplots(figsize=(6.0, 5.5))
    ax.plot([0, 1], [0, 1], "k--", lw=0.7, label="random")
    for method, g in part.groupby("method"):
        o, p = _finite(g.observed, g.predicted)
        if o.size < 10:
            continue
        y_true = event(o).astype(int)
        if y_true.min() == y_true.max():
            continue
        fpr, tpr, auc_val = _roc(y_true, p)
        if fpr is None:
            continue
        ax.plot(fpr, tpr, lw=1.4, color=_color(method),
                label=f"{method_label(method)} (AUC={auc_val:.3f})")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("hit rate")
    ax.set_title(title)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=DPI)
    plt.close(fig)


def plot_station_box(df: pd.DataFrame, split: str, title: str, out: Path):
    """Violin of per-station RMSE.

    Violin is computed only on stations at or below the global 99th percentile.
    Stations above that are drawn as individual points at their true RMSE
    (no annotations, y-axis left free).
    """
    part = df[df["split"] == split] if split != "all" else df
    recs = []
    for (method, sta), g in part.groupby(["method", "station_name"]):
        recs.append({"method": method, "station_name": sta,
                     "rmse": float(np.sqrt(np.mean((g.predicted - g.observed) ** 2)))})
    box = pd.DataFrame(recs)
    if box.empty:
        return
    methods = list(dict.fromkeys(box["method"]))
    full = [box.loc[box["method"] == m, "rmse"].to_numpy() for m in methods]
    p99 = float(np.percentile(box["rmse"].to_numpy(), 99))
    body = [d[d <= p99] if d.size else d for d in full]
    # violinplot needs at least two points per series
    body = [d if d.size >= 2 else np.array([d[0], d[0]]) if d.size == 1 else np.array([0.0, 0.0])
            for d in body]

    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    parts = ax.violinplot(body, showmeans=False, showmedians=False, showextrema=False)
    for vp, method in zip(parts["bodies"], methods):
        vp.set_facecolor(_color(method))
        vp.set_edgecolor("black")
        vp.set_alpha(0.75)

    for i, (d_body, d_full) in enumerate(zip(body, full), start=1):
        if d_body.size:
            med = float(np.median(d_body))
            ax.plot([i - 0.18, i + 0.18], [med, med], color="#d62728", lw=1.6, zorder=4)
            ax.plot([i, i], [float(d_body.min()), float(d_body.max())],
                    color="black", lw=0.8, zorder=3)
        outliers = d_full[d_full > p99]
        if outliers.size:
            rng = np.random.default_rng(i)
            jitter = rng.uniform(-0.1, 0.1, size=outliers.size)
            ax.scatter(i + jitter, outliers, s=16, c="black", zorder=5, linewidths=0)

    ax.set_xticks(range(1, len(methods) + 1))
    ax.set_xticklabels(methods, rotation=45, ha="right")
    ax.set_ylabel("station RMSE")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=DPI)
    plt.close(fig)


def plot_scatter_grid(df: pd.DataFrame, split: str, title: str, out: Path,
                      var: str = "", time_res: str = ""):
    part = df[df["split"] == split] if split != "all" else df
    methods = list(dict.fromkeys(part["method"]))
    n = len(methods)
    if n == 0:
        return
    ncol = min(3, n)
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.2 * ncol, 4.4 * nrow), squeeze=False)
    for ax, method in zip(axes.ravel(), methods):
        g = part[part["method"] == method]
        xo, yp = _finite(g.observed, g.predicted)
        if xo.size == 0:
            ax.axis("off")
            continue
        lim = _fixed_limits(var, time_res)
        extent = (lim[0], lim[1], lim[0], lim[1]) if lim is not None else None
        hb = _hexbin(ax, xo, yp, extent=extent)
        if lim is not None:
            ax.set_xlim(lim)
            ax.set_ylim(lim)
            ax.plot(lim, lim, "r--", lw=1.0, zorder=3)
        _annotate_scores(ax, xo, yp)
        ax.set_title(method_label(method))
        ax.set_xlabel("observed")
        ax.set_ylabel("predicted")
        ax.set_aspect("equal", adjustable="box")
        _add_cbar(fig, hb, ax)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out, dpi=DPI)
    plt.close(fig)


def plot_rmse_over_time(df: pd.DataFrame, split: str, time_res: str, title: str, out: Path):
    """RMSE time series at the native time resolution (no forced monthly aggregation).

    Thick line = mean of per-station RMSE at that timestamp.
    Shaded band = 2.5th–97.5th percentile of the station RMSEs (equal weight per station).
    """
    part = df[df["split"] == split] if split != "all" else df
    part = part.copy()
    part["time"] = pd.to_datetime(part["time"])
    fig, ax = plt.subplots(figsize=(11.0, 4.2))
    for method, g in part.groupby("method"):
        times, means, los, his = [], [], [], []
        for t, gt in g.groupby("time"):
            mu, lo, hi = bootstrap_mean_stats(gt, "rmse")
            if not np.isfinite(mu):
                continue
            times.append(t)
            means.append(mu)
            los.append(lo if np.isfinite(lo) else mu)
            his.append(hi if np.isfinite(hi) else mu)
        if not times:
            continue
        color = _color(method)
        ax.plot(times, means, marker="o", ms=2.5, lw=1.4, label=method_label(method), color=color)
        ax.fill_between(times, los, his, color=color, alpha=0.15, linewidth=0)
    style_time_axis(ax, part["time"], time_res)
    ax.legend(ncol=4, fontsize=8, frameon=False)
    ax.set_ylabel("RMSE (mean of station RMSEs)")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=DPI)
    plt.close(fig)


def print_table(tab: pd.DataFrame, split: str):
    sub = tab[(tab["subset"] == "all") & (tab["split"] == split)].drop_duplicates("method")
    if sub.empty:
        sub = tab[(tab["subset"] == "all") & (tab["split"] == "all")].drop_duplicates("method")
        split = "all"
    cols = [c for c in ("method", "n", "me", "mae", "rmse", "rmse_std", "nse", "kge", "ccc", "r",
                        "rmse_wet", "freq_bias", "ets") if c in sub.columns]
    print(f"\n{split} scores")
    with pd.option_context("display.float_format", "{:.3f}".format, "display.max_columns", 20):
        print(sub[cols].to_string(index=False))


def _split(df, split):
    return df[df["split"] == split] if split != "all" and "split" in df.columns else df


def best_method(tab: pd.DataFrame, split: str, metric: str = "rmse") -> str:
    sub = tab[(tab["subset"] == "all") & (tab["split"] == split)]
    if sub.empty:
        sub = tab[(tab["subset"] == "all") & (tab["split"] == "all")]
    if sub.empty or metric not in sub.columns:
        return ""
    return str(sub.loc[sub[metric].idxmin(), "method"])


def attach_xy(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing x/y from any method that has them (usually IDW)."""
    if "x" in df.columns and df["x"].notna().any():
        src = df.loc[df["x"].notna(), ["station_name", "x", "y"]].drop_duplicates("station_name")
        if src.empty:
            return df
        base = df.drop(columns=[c for c in ("x", "y") if c in df.columns])
        return base.merge(src, on="station_name", how="left")
    return df


def _load_regions():
    """11 HydroBASINS polygons, numbered 1..11 from west to east by centroid longitude."""
    from paths import get_source_root
    import geopandas as gpd
    from pyproj import Transformer
    basins_path = get_source_root() / "Basins" / "basins_n11.geojson"
    if not basins_path.exists():
        return None
    basins = gpd.read_file(basins_path).to_crs("EPSG:4326").reset_index(drop=True)
    # Centroid in projected CRS to avoid the geographic-CRS warning.
    basins_m = basins.to_crs("EPSG:31287")
    cents_m = basins_m.geometry.centroid
    tr = Transformer.from_crs("EPSG:31287", "EPSG:4326", always_xy=True)
    lon, lat = tr.transform(cents_m.x.to_numpy(), cents_m.y.to_numpy())
    basins["_lon"] = lon
    basins["_lat"] = lat
    basins = basins.sort_values("_lon").reset_index(drop=True)
    basins["_lab"] = [str(i + 1) for i in range(len(basins))]
    return basins


def _region_labels(df: pd.DataFrame) -> pd.Series:
    """Assign each row to region 1..11 (west to east)."""
    import geopandas as gpd
    empty = pd.Series("outside", index=df.index)
    basins = _load_regions()
    if basins is None or "lon" not in df.columns or not df["lon"].notna().any():
        print("  region bins skipped: basins_n11.geojson missing or no coordinates", flush=True)
        return empty
    pts = gpd.GeoDataFrame(
        {"_i": np.arange(len(df))},
        geometry=gpd.points_from_xy(df["lon"].to_numpy(), df["lat"].to_numpy()),
        crs="EPSG:4326",
    )
    joined = gpd.sjoin(pts, basins[["_lab", "geometry"]], how="left", predicate="within")
    lab = joined.drop_duplicates("_i").set_index("_i")["_lab"]
    return pd.Series(lab.reindex(np.arange(len(df))).fillna("outside").to_numpy(), index=df.index)


def plot_region_map(out: Path):
    """Overview map of the 11 regions numbered west to east."""
    import geopandas as gpd
    import cartopy.crs as ccrs
    basins = _load_regions()
    if basins is None:
        return
    peri_path = Path(__file__).resolve().parent / "alpine_perimeter.geojson"
    peri = gpd.read_file(peri_path).to_crs("EPSG:4326") if peri_path.exists() else None
    peri_m = (peri if peri is not None else basins).to_crs("EPSG:31287")
    buffered = peri_m.buffer(100_000).union_all()
    buf_wgs = gpd.GeoDataFrame(geometry=[buffered], crs="EPSG:31287").to_crs("EPSG:4326")
    minx, miny, maxx, maxy = buf_wgs.total_bounds
    extent = (minx - 0.35, maxx + 0.35, miny - 0.35, maxy + 0.35)
    fig = plt.figure(figsize=(12.0, 8.0))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], projection=ccrs.PlateCarree())
    if peri is not None:
        _base_rmse_map(ax, peri, extent)
    else:
        ax.set_extent(extent, crs=ccrs.PlateCarree())
    basins.plot(ax=ax, facecolor="none", edgecolor="#c0392b", linewidth=0.8,
                transform=ccrs.PlateCarree(), zorder=6)
    for _, row in basins.iterrows():
        ax.text(row["_lon"], row["_lat"], row["_lab"], ha="center", va="center", fontsize=11,
                fontweight="bold", color="black", transform=ccrs.PlateCarree(), zorder=7,
                bbox=dict(boxstyle="circle,pad=0.15", fc="white", ec="black", lw=0.4))
    ax.set_title("Regions 1–11, west to east")
    fig.savefig(out, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_heatmap(tab: pd.DataFrame, metric: str, title: str, out: Path, methods, variables):
    sub = tab[(tab["subset"] == "all")].copy()
    if sub.empty or metric not in sub.columns:
        return
    body = sub.pivot_table(index="method", columns="variable", values=metric, aggfunc="first")
    body = body.reindex(index=[m for m in methods if m in set(body.index)],
                        columns=[v for v in variables if v in body.columns])
    if body.empty:
        return
    # Method mean as leftmost column, variable mean as bottom row, grand mean in the corner.
    method_mean = body.mean(axis=1)
    var_mean = body.mean(axis=0)
    grand = float(np.nanmean(body.to_numpy()))
    piv = body.copy()
    piv.insert(0, "mean", method_mean)
    piv.loc["mean"] = [grand] + list(var_mean)

    raw = piv.to_numpy().astype(float)
    show = raw.copy()
    # Colour the body only. Mean row and column stay neutral so a scaled
    # body does not misrepresent the raw averages.
    if metric == "rmse":
        scale = np.nanmin(show[:-1, 1:], axis=0)
        scale = np.where(scale > 0, scale, np.nan)
        show[:-1, 1:] = show[:-1, 1:] / scale
        cmap, vmin, vmax = "viridis_r", 1.0, None
        cbar = "RMSE / best in variable"
    elif metric == "me":
        scale = np.nanmax(np.abs(show[:-1, 1:]), axis=0)
        scale = np.where(scale > 0, scale, np.nan)
        show[:-1, 1:] = show[:-1, 1:] / scale
        cmap, vmin, vmax = "RdBu_r", -1.0, 1.0
        cbar = "ME / max|ME| in variable"
    else:
        cmap = metric_cmap(metric)
        vmin = 0.0 if metric in ("nse", "kge", "ccc") else None
        vmax = 1.0 if metric in ("nse", "kge", "ccc") else None
        cbar = metric_label(metric)
    # Mean is last row and first column: leave them uncoloured.
    show[-1, :] = np.nan
    show[:, 0] = np.nan
    fig, ax = plt.subplots(figsize=(1.6 * piv.shape[1] + 2.5, 0.55 * piv.shape[0] + 2.0))
    im = ax.imshow(show, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    # Thick separators so the mean row/column stand out.
    ax.axhline(piv.shape[0] - 1.5, color="k", lw=2.0)
    ax.axvline(0.5, color="k", lw=2.0)
    ax.set_xticks(range(piv.shape[1]))
    xlabels = ["mean" if c == "mean" else variable_label(c) for c in piv.columns]
    ax.set_xticklabels(xlabels, rotation=30, ha="right")
    ax.set_yticks(range(piv.shape[0]))
    ylabels = ["mean" if m == "mean" else method_label(m) for m in piv.index]
    ax.set_yticklabels(ylabels)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            val = raw[i, j]
            if np.isfinite(val):
                weight = "bold" if i == piv.shape[0] - 1 or j == 0 else "normal"
                ax.text(j, i, f"{val:.3f}", ha="center", va="center",
                        fontsize=8, fontweight=weight)
    fig.colorbar(im, ax=ax, label=cbar)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out, dpi=DPI)
    plt.close(fig)


def plot_rank_heatmap(tab: pd.DataFrame, title: str, out: Path, methods, variables):
    sub = tab[(tab["subset"] == "all")].copy()
    if sub.empty or "rmse" not in sub.columns:
        return
    ranks = []
    for var, g in sub.groupby("variable"):
        gg = g.copy()
        gg["rank"] = gg["rmse"].rank(method="min")
        ranks.append(gg)
    rk = pd.concat(ranks)
    body = rk.pivot_table(index="method", columns="variable", values="rank", aggfunc="first")
    body = body.reindex(index=[m for m in methods if m in body.index],
                        columns=[v for v in variables if v in body.columns])
    if body.empty:
        return
    method_mean = body.mean(axis=1)
    var_mean = body.mean(axis=0)
    grand = float(np.nanmean(body.to_numpy()))
    piv = body.copy()
    piv.insert(0, "mean", method_mean)
    piv.loc["mean"] = [grand] + list(var_mean)
    raw = piv.to_numpy().astype(float)
    show = raw.copy()
    # Mean is last row and first column: leave them uncoloured.
    show[-1, :] = np.nan
    show[:, 0] = np.nan
    fig, ax = plt.subplots(figsize=(1.6 * piv.shape[1] + 2.5, 0.55 * piv.shape[0] + 2.0))
    im = ax.imshow(show, aspect="auto", cmap="viridis_r")
    # Thick separators so the mean row/column stand out.
    ax.axhline(piv.shape[0] - 1.5, color="k", lw=2.0)
    ax.axvline(0.5, color="k", lw=2.0)
    ax.set_xticks(range(piv.shape[1]))
    xlabels = ["mean" if c == "mean" else variable_label(c) for c in piv.columns]
    ax.set_xticklabels(xlabels, rotation=30, ha="right")
    ax.set_yticks(range(piv.shape[0]))
    ylabels = ["mean" if m == "mean" else method_label(m) for m in piv.index]
    ax.set_yticklabels(ylabels)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            val = raw[i, j]
            if np.isfinite(val):
                weight = "bold" if i == piv.shape[0] - 1 or j == 0 else "normal"
                txt = f"{val:.1f}" if i == piv.shape[0] - 1 or j == 0 else f"{int(val)}"
                color = "black" if i == piv.shape[0] - 1 or j == 0 else "white"
                ax.text(j, i, txt, ha="center", va="center", fontsize=9,
                        color=color, fontweight=weight)
    fig.colorbar(im, ax=ax, label="rank (1 = best RMSE)")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out, dpi=DPI)
    plt.close(fig)


def plot_wet_bars(tab: pd.DataFrame, split: str, title: str, out: Path):
    metrics = [m for m in ("rmse_wet", "pod", "far", "ets", "freq_bias") if m in tab.columns]
    if not metrics:
        return
    plot_bars(tab, "all", split, metrics, title, out)


def plot_best_vs_idw(df, split, best, out: Path, title: str,
                     var: str = "", time_res: str = ""):
    part = _split(df, split)
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 5.0), squeeze=False)
    panels = [("IDW", part[part["method"] == "IDW"]), (best, part[part["method"] == best])]
    for ax, (name, g) in zip(axes.ravel(), panels):
        if g.empty:
            ax.axis("off")
            continue
        xo, yp = _finite(g.observed, g.predicted)
        if xo.size == 0:
            ax.axis("off")
            continue
        lim = _fixed_limits(var, time_res)
        extent = (lim[0], lim[1], lim[0], lim[1]) if lim is not None else None
        hb = _hexbin(ax, xo, yp, extent=extent)
        if lim is not None:
            ax.set_xlim(lim)
            ax.set_ylim(lim)
            ax.plot(lim, lim, "r--", lw=1.0, zorder=3)
        _annotate_scores(ax, xo, yp)
        ax.set_title(name)
        ax.set_xlabel("observed")
        ax.set_ylabel("predicted")
        ax.set_aspect("equal", adjustable="box")
        _add_cbar(fig, hb, ax)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out, dpi=DPI)
    plt.close(fig)


def plot_residual_hist_vs(df, split, ref, out: Path, title: str,
                          var: str = "", time_res: str = ""):
    """One residual histogram per method (method vs ref), x-axis fixed to residual limits."""
    part = _split(df, split)
    methods = [m for m in dict.fromkeys(part["method"]) if m != ref]
    if not methods or part[part["method"] == ref].empty:
        return
    ref_r = (part.loc[part["method"] == ref, "predicted"] - part.loc[part["method"] == ref, "observed"]).to_numpy()
    ref_r = ref_r[np.isfinite(ref_r)]
    res_lim = _fixed_residual(var, time_res)
    for method in methods:
        g = part[part["method"] == method]
        res = (g.predicted - g.observed).to_numpy()
        res = res[np.isfinite(res)]
        if res.size == 0 or ref_r.size == 0:
            continue
        fig, ax = plt.subplots(figsize=(5.2, 4.0))
        bins = 60
        ax.hist(ref_r, bins=bins, density=True, alpha=0.45, color="#7f7f7f", label=ref,
                range=res_lim)
        ax.hist(res, bins=bins, density=True, alpha=0.55, color=_color(method), label=method_label(method),
                range=res_lim)
        ax.axvline(0, color="k", lw=0.7, ls="--")
        if res_lim is not None:
            ax.set_xlim(res_lim)
        ax.set_title(f"{title} | {method_label(method)}")
        ax.set_xlabel("residual")
        ax.set_ylabel("density")
        ax.legend(fontsize=8, frameon=False)
        ax.grid(alpha=0.25)
        fig.tight_layout()
        dest = out.with_name(out.stem + f"_{method}" + out.suffix)
        fig.savefig(dest, dpi=DPI)
        plt.close(fig)


def plot_residual_vs_obs(df, split, ref, out: Path, title: str,
                         var: str = "", time_res: str = ""):
    """One side-by-side hexbin file per method (method | ref)."""
    part = _split(df, split)
    methods = [m for m in dict.fromkeys(part["method"]) if m != ref]
    if not methods:
        return
    ref_g = part[part["method"] == ref]
    lim = _fixed_limits(var, time_res)
    res_lim = _fixed_residual(var, time_res)
    for method in methods:
        g = part[part["method"] == method]
        fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6), squeeze=False)
        panels = [(method, g), (ref, ref_g)]
        for ax, (name, gg) in zip(axes.ravel(), panels):
            if gg.empty:
                ax.axis("off")
                continue
            xo, res = _finite(gg.observed, gg.predicted - gg.observed)
            if xo.size == 0:
                ax.axis("off")
                continue
            extent = None
            if lim is not None and res_lim is not None:
                extent = (lim[0], lim[1], res_lim[0], res_lim[1])
            hb = _hexbin(ax, xo, res, extent=extent)
            if lim is not None:
                ax.set_xlim(lim)
            if res_lim is not None:
                ax.set_ylim(res_lim)
            ax.axhline(0, color="k", lw=0.7, ls="--", zorder=3)
            _annotate_scores(ax, gg.observed, gg.predicted)
            ax.set_title(name)
            ax.set_xlabel("observed")
            ax.set_ylabel("residual")
            _add_cbar(fig, hb, ax)
        fig.suptitle(f"{title} | {method_label(method)}")
        fig.tight_layout()
        dest = out.with_name(out.stem + f"_{method}" + out.suffix)
        fig.savefig(dest, dpi=DPI)
        plt.close(fig)


def plot_residual_obs_grid(df: pd.DataFrame, split: str, title: str, out: Path,
                           var: str = "", time_res: str = ""):
    """One figure, one residual-vs-obs panel per method (like the scatter grid)."""
    part = _split(df, split)
    methods = list(dict.fromkeys(part["method"]))
    n = len(methods)
    if n == 0:
        return
    ncol = min(3, n)
    nrow = int(np.ceil(n / ncol))
    lim = _fixed_limits(var, time_res)
    res_lim = _fixed_residual(var, time_res)
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.2 * ncol, 4.4 * nrow), squeeze=False)
    for ax, method in zip(axes.ravel(), methods):
        g = part[part["method"] == method]
        xo, res = _finite(g.observed, g.predicted - g.observed)
        if xo.size == 0:
            ax.axis("off")
            continue
        extent = None
        if lim is not None and res_lim is not None:
            extent = (lim[0], lim[1], res_lim[0], res_lim[1])
        hb = _hexbin(ax, xo, res, extent=extent)
        if lim is not None:
            ax.set_xlim(lim)
        if res_lim is not None:
            ax.set_ylim(res_lim)
        ax.axhline(0, color="k", lw=0.7, ls="--", zorder=3)
        _annotate_scores(ax, g.observed, g.predicted)
        ax.set_title(method_label(method))
        ax.set_xlabel("observed")
        ax.set_ylabel("residual")
        _add_cbar(fig, hb, ax)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out, dpi=DPI)
    plt.close(fig)


def plot_scatter_vs(df, split, ref, out: Path, title: str,
                    var: str = "", time_res: str = ""):
    """One side-by-side hexbin file per method (method | ref)."""
    part = _split(df, split)
    methods = [m for m in dict.fromkeys(part["method"]) if m != ref]
    if not methods:
        return
    ref_g = part[part["method"] == ref]
    for method in methods:
        g = part[part["method"] == method]
        fig, axes = plt.subplots(1, 2, figsize=(11.0, 5.0), squeeze=False)
        panels = [(method, g), (ref, ref_g)]
        for ax, (name, gg) in zip(axes.ravel(), panels):
            if gg.empty:
                ax.axis("off")
                continue
            xo, yp = _finite(gg.observed, gg.predicted)
            if xo.size == 0:
                ax.axis("off")
                continue
            lim = _fixed_limits(var, time_res)
            extent = (lim[0], lim[1], lim[0], lim[1]) if lim is not None else None
            hb = _hexbin(ax, xo, yp, extent=extent)
            if lim is not None:
                ax.set_xlim(lim)
                ax.set_ylim(lim)
                ax.plot(lim, lim, "r--", lw=1.0, zorder=3)
            _annotate_scores(ax, xo, yp)
            ax.set_title(name)
            ax.set_xlabel("observed")
            ax.set_ylabel("predicted")
            ax.set_aspect("equal", adjustable="box")
            _add_cbar(fig, hb, ax)
        fig.suptitle(f"{title} | {method_label(method)}")
        fig.tight_layout()
        dest = out.with_name(out.stem + f"_{method}" + out.suffix)
        fig.savefig(dest, dpi=DPI)
        plt.close(fig)


def plot_metric_over_time(df, split, metric, time_res: str, title: str, out: Path):
    """Metric time series at the native time resolution (replaces cyclic calendar-month aggregation)."""
    part = _split(df, split).copy()
    part["time"] = pd.to_datetime(part["time"])
    fig, ax = plt.subplots(figsize=(11.0, 4.2))
    for method, g in part.groupby("method"):
        def _agg(x):
            if metric == "rmse":
                return float(np.sqrt(np.mean((x.predicted - x.observed) ** 2)))
            return float(np.mean(x.predicted - x.observed))
        ser = g.groupby("time").apply(_agg, include_groups=False).sort_index()
        ax.plot(ser.index, ser.values, marker="o", ms=2.5, lw=1.1, label=method_label(method), color=_color(method))
    style_time_axis(ax, part["time"], time_res)
    ax.set_ylabel(metric.upper())
    ax.set_title(title)
    ax.legend(ncol=4, fontsize=8, frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=DPI)
    plt.close(fig)


def plot_by_year(df, split, title, out: Path):
    part = _split(df, split).copy()
    part["year"] = pd.to_datetime(part["time"]).dt.year
    years = sorted(part["year"].dropna().unique())
    if len(years) < 2:
        return
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    for method, g in part.groupby("method"):
        rows = []
        for y, gy in g.groupby("year"):
            rows.append((y, float(np.sqrt(np.mean((gy.predicted - gy.observed) ** 2)))))
        xs, ys = zip(*sorted(rows))
        ax.plot(xs, ys, marker="o", ms=5, lw=1.3, label=method_label(method), color=_color(method))
    ax.set_ylabel("RMSE")
    ax.set_title(title)
    ax.legend(ncol=4, fontsize=8, frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=DPI)
    plt.close(fig)


def plot_elev_curve(df, split, title, out: Path):
    part = _split(df, split)
    if "elev" not in part.columns or not part["elev"].notna().any():
        return
    part = part.dropna(subset=["elev"]).copy()
    part["eband"] = pd.cut(part["elev"], ELEV_BINS, labels=ELEV_LABELS, include_lowest=True)
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    for method, g in part.groupby("method"):
        xs, means, los, his = [], [], [], []
        for i, (band, gb) in enumerate(g.groupby("eband", observed=True)):
            mu, lo, hi = bootstrap_mean_stats(gb, "rmse")
            if not np.isfinite(mu):
                continue
            xs.append(i)
            means.append(mu)
            los.append(lo if np.isfinite(lo) else mu)
            his.append(hi if np.isfinite(hi) else mu)
        if not xs:
            continue
        color = _color(method)
        ax.plot(xs, means, marker="o", lw=1.8, label=method_label(method), color=color)
        ax.fill_between(xs, los, his, color=color, alpha=0.18, linewidth=0)
        ax.set_xticks(range(len(ELEV_LABELS)))
        ax.set_xticklabels(ELEV_LABELS, rotation=30, ha="right")
    ax.set_ylabel("RMSE (mean of station RMSEs)")
    ax.set_title(title)
    ax.legend(ncol=4, fontsize=8, frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=DPI)
    plt.close(fig)


def plot_residual_vs_elev(df, split, ref, out: Path, title: str,
                          var: str = "", time_res: str = ""):
    """One side-by-side hexbin file per method (method | ref)."""
    part = _split(df, split)
    if "elev" not in part.columns or not part["elev"].notna().any():
        return
    methods = [m for m in dict.fromkeys(part["method"]) if m != ref]
    if not methods:
        return
    ref_g = part[part["method"] == ref]
    lim = _fixed_limits(var, time_res)
    res_lim = _fixed_residual(var, time_res)
    for method in methods:
        g = part[part["method"] == method]
        fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6), squeeze=False)
        panels = [(method, g), (ref, ref_g)]
        for ax, (name, gg) in zip(axes.ravel(), panels):
            if gg.empty:
                ax.axis("off")
                continue
            xe, res = _finite(gg.elev, gg.predicted - gg.observed)
            if xe.size == 0:
                ax.axis("off")
                continue
            # Elevation stays data-driven; residual uses a fixed window.
            e0, e1 = float(np.nanmin(xe)), float(np.nanmax(xe))
            extent = (e0, e1, res_lim[0], res_lim[1]) if res_lim is not None else None
            hb = _hexbin(ax, xe, res, extent=extent)
            if res_lim is not None:
                ax.set_ylim(res_lim)
            ax.axhline(0, color="k", lw=0.7, ls="--", zorder=3)
            _annotate_scores(ax, gg.observed, gg.predicted)
            ax.set_title(name)
            ax.set_xlabel("elevation (m)")
            ax.set_ylabel("residual")
            _add_cbar(fig, hb, ax)
        fig.suptitle(f"{title} | {method_label(method)}")
        fig.tight_layout()
        dest = out.with_name(out.stem + f"_{method}" + out.suffix)
        fig.savefig(dest, dpi=DPI)
        plt.close(fig)


def plot_valley_mountain(df, split, title, out: Path):
    part = _split(df, split)
    if "elev" not in part.columns or not part["elev"].notna().any():
        return
    part = part.dropna(subset=["elev"]).copy()
    part["zone"] = np.where(part["elev"] >= 1500, "mountain", "valley")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for ax, metric, ylab in ((axes[0], "rmse", "RMSE"), (axes[1], "me", "ME")):
        methods = list(dict.fromkeys(part["method"]))
        x = np.arange(len(methods))
        w = 0.35
        for i, zone in enumerate(("valley", "mountain")):
            vals = []
            for m in methods:
                g = part[(part["method"] == m) & (part["zone"] == zone)]
                if g.empty:
                    vals.append(np.nan)
                elif metric == "rmse":
                    vals.append(float(np.sqrt(np.mean((g.predicted - g.observed) ** 2))))
                else:
                    vals.append(float(np.mean(g.predicted - g.observed)))
            ax.bar(x + (i - 0.5) * w, vals, w, label=zone)
        ax.set_xticks(x)
        ax.set_xticklabels(methods, rotation=45, ha="right")
        ax.set_ylabel(ylab)
        ax.legend(frameon=False)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out, dpi=DPI)
    plt.close(fig)


def _station_lonlat(df: pd.DataFrame) -> pd.DataFrame:
    """Station lon/lat for mapping. Prefer overview columns; else project x/y from EPSG:31287."""
    if "lon" in df.columns and "lat" in df.columns and df["lon"].notna().any():
        return df
    overview = get_metadata_path()
    if overview.exists() and "station_name" in df.columns:
        try:
            sta = pd.read_csv(overview)
            cols = {c.lower(): c for c in sta.columns}
            lon_c = cols.get("lon") or cols.get("longitude")
            lat_c = cols.get("lat") or cols.get("latitude")
            name_c = cols.get("station_name")
            if lon_c and lat_c and name_c:
                meta = sta[[name_c, lon_c, lat_c]].drop_duplicates(name_c)
                meta = meta.rename(columns={name_c: "station_name", lon_c: "lon", lat_c: "lat"})
                out = df.drop(columns=[c for c in ("lon", "lat") if c in df.columns])
                return out.merge(meta, on="station_name", how="left")
        except Exception:
            pass
    if "x" in df.columns and "y" in df.columns and df["x"].notna().any():
        try:
            from pyproj import Transformer
            tr = Transformer.from_crs("EPSG:31287", "EPSG:4326", always_xy=True)
            lon, lat = tr.transform(df["x"].to_numpy(), df["y"].to_numpy())
            out = df.copy()
            out["lon"] = lon
            out["lat"] = lat
            return out
        except Exception:
            return df
    return df


def _base_rmse_map(ax, peri, extent):
    """Blackscale DEM + Alpine perimeter, matching the overview station maps."""
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    from rasterio.enums import Resampling
    from rasterio.warp import reproject
    import rasterio

    ax.set_extent(extent, crs=ccrs.PlateCarree())
    mean_lat = (extent[2] + extent[3]) / 2
    ax.set_aspect(1.0 / np.cos(np.radians(mean_lat)))
    ax.set_facecolor("#f5f5f5")
    dem_path = get_dem_path()
    if dem_path.exists():
        with rasterio.open(dem_path) as src:
            width = max(900, min(int((extent[1] - extent[0]) / 0.0018), 4800))
            height = max(700, min(int((extent[3] - extent[2]) / 0.0018), 3800))
            transform = rasterio.transform.from_bounds(extent[0], extent[2], extent[1], extent[3], width, height)
            arr = np.full((height, width), np.nan, dtype=np.float32)
            reproject(
                source=rasterio.band(src, 1), destination=arr,
                src_transform=src.transform, src_crs=src.crs,
                dst_transform=transform, dst_crs="EPSG:4326",
                resampling=Resampling.nearest,
                src_nodata=src.nodata if src.nodata is not None else 0,
                dst_nodata=np.nan,
            )
        arr = np.where(np.isnan(arr) | (arr < -200), np.nan, arr)
        ax.imshow(arr, origin="upper", extent=(extent[0], extent[1], extent[2], extent[3]),
                  cmap="gray_r", vmin=0, vmax=3200, transform=ccrs.PlateCarree(),
                  zorder=1, interpolation="nearest")
    peri_m = peri.to_crs("EPSG:31287")
    buf = peri_m.buffer(100_000).union_all()
    import geopandas as gpd
    buf_gdf = gpd.GeoDataFrame(geometry=[buf], crs="EPSG:31287").to_crs("EPSG:4326")
    buf_gdf.plot(ax=ax, facecolor="none", edgecolor="#7aa2d4", linewidth=0.6,
                 linestyle="--", transform=ccrs.PlateCarree(), zorder=4)
    peri.plot(ax=ax, facecolor="none", edgecolor="#1a365d", linewidth=0.9,
              transform=ccrs.PlateCarree(), zorder=5)
    ax.add_feature(cfeature.COASTLINE.with_scale("10m"), linewidth=0.3, edgecolor="0.4", zorder=3)
    ax.add_feature(cfeature.OCEAN.with_scale("10m"), facecolor="#e6f3ff", edgecolor="none", zorder=0)
    ax.add_feature(cfeature.RIVERS.with_scale("10m"), linewidth=0.28, edgecolor="#4a90d9", zorder=2)
    ax.add_feature(cfeature.LAKES.with_scale("10m"), facecolor="#a8d5e5", edgecolor="#4a90d9",
                   linewidth=0.22, zorder=2)
    gl = ax.gridlines(draw_labels=True, linewidth=0.3, color="0.5", alpha=0.45, linestyle="-")
    gl.top_labels = False
    gl.right_labels = False
    gl.xlabel_style = {"size": 7}
    gl.ylabel_style = {"size": 7}


def plot_spatial_rmse(df, split, title, out: Path):
    """One overview-style map per method. Stations coloured by station RMSE."""
    part = _split(df, split)
    part = _station_lonlat(part)
    if "lon" not in part.columns or not part["lon"].notna().any():
        print("  spatial RMSE skipped: no lon/lat", flush=True)
        return
    try:
        import cartopy.crs as ccrs
        import geopandas as gpd
    except ImportError:
        print("  spatial RMSE skipped: cartopy/geopandas missing", flush=True)
        return
    peri_path = Path(__file__).resolve().parent / "alpine_perimeter.geojson"
    if not peri_path.exists():
        print(f"  spatial RMSE skipped: {peri_path.name} missing", flush=True)
        return
    peri = gpd.read_file(peri_path).to_crs("EPSG:4326")
    peri_m = peri.to_crs("EPSG:31287")
    buffered = peri_m.buffer(100_000).union_all()
    buf_wgs = gpd.GeoDataFrame(geometry=[buffered], crs="EPSG:31287").to_crs("EPSG:4326")
    minx, miny, maxx, maxy = buf_wgs.total_bounds
    pad = 0.35
    extent = (minx - pad, maxx + pad, miny - pad, maxy + pad)
    methods = list(dict.fromkeys(part["method"]))
    # Shared colour scale so methods are comparable.
    station_rmses = []
    per_method = {}
    for method in methods:
        g = part[part["method"] == method]
        recs = []
        for sta, gs in g.groupby("station_name"):
            if not np.isfinite(gs["lon"].iloc[0]) or not np.isfinite(gs["lat"].iloc[0]):
                continue
            recs.append((gs["lon"].iloc[0], gs["lat"].iloc[0],
                         float(np.sqrt(np.mean((gs.predicted - gs.observed) ** 2))),
                         float(gs["elev"].iloc[0]) if "elev" in gs.columns and np.isfinite(gs["elev"].iloc[0]) else np.nan))
        per_method[method] = recs
        station_rmses.extend(r[2] for r in recs)
    if not station_rmses:
        print("  spatial RMSE skipped: no station scores", flush=True)
        return
    vmin, vmax = float(np.nanpercentile(station_rmses, 5)), float(np.nanpercentile(station_rmses, 95))
    out.parent.mkdir(parents=True, exist_ok=True)
    stem = out.stem
    for method, recs in per_method.items():
        if not recs:
            continue
        fig = plt.figure(figsize=(12.0, 8.0))
        ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], projection=ccrs.PlateCarree())
        _base_rmse_map(ax, peri, extent)
        lons, lats, rms, elevs = zip(*recs)
        elevs = np.asarray(elevs)
        valley = ~np.isfinite(elevs) | (elevs < 1500)
        sc = ax.scatter(np.asarray(lons)[valley], np.asarray(lats)[valley], c=np.asarray(rms)[valley],
                        s=16, marker="o", cmap="viridis_r", vmin=vmin, vmax=vmax,
                        edgecolors="black", linewidths=0.3, transform=ccrs.PlateCarree(), zorder=6)
        if (~valley).any():
            ax.scatter(np.asarray(lons)[~valley], np.asarray(lats)[~valley], c=np.asarray(rms)[~valley],
                       s=22, marker="^", cmap="viridis_r", vmin=vmin, vmax=vmax,
                       edgecolors="black", linewidths=0.3, transform=ccrs.PlateCarree(), zorder=6)
        cb = fig.colorbar(sc, ax=ax, fraction=0.03, pad=0.02)
        cb.set_label("station RMSE")
        ax.set_title(f"{title} | {method_label(method)}", fontsize=11)
        fig.savefig(out.with_name(f"{stem}_{method}.png"), dpi=DPI, bbox_inches="tight", facecolor="white")
        plt.close(fig)


def _station_attrs(df: pd.DataFrame) -> pd.DataFrame:
    """Attach TPI, elev_above_valley, and station count within 10 km."""
    if "station_name" not in df.columns:
        return df
    out = df
    need = [c for c in ("tpi", "elev_above_valley") if c not in out.columns]
    if need:
        terrain = get_station_terrain_path()
        if terrain.exists():
            try:
                cols = ["station_name"] + [c for c in ("tpi", "elev_above_valley") if c not in out.columns]
                sta = pd.read_parquet(terrain, columns=cols).drop_duplicates("station_name")
                out = out.merge(sta, on="station_name", how="left")
            except Exception:
                pass
    if {"x", "y"}.issubset(out.columns):
        xy = out[["station_name", "x", "y"]].dropna().drop_duplicates("station_name")
        if len(xy) >= 2:
            from scipy.spatial import cKDTree
            pts = xy[["x", "y"]].to_numpy()
            tree = cKDTree(pts)
            # Discrete count within 10 km (kept for reference).
            if "n_sta_10km" not in out.columns:
                counts = np.array([len(tree.query_ball_point(p, 10_000)) - 1 for p in pts])
                counts_df = pd.DataFrame({"station_name": xy["station_name"].to_numpy(),
                                          "n_sta_10km": counts})
                out = out.merge(counts_df, on="station_name", how="left")
            # Continuous local density: inverse of mean distance to the 5 nearest stations.
            # Higher value = denser network. Uses k=6 to exclude self.
            if "local_density" not in out.columns and len(xy) >= 6:
                dists, _ = tree.query(pts, k=6)
                nn5_mean_km = dists[:, 1:6].mean(axis=1) / 1000.0
                dens_df = pd.DataFrame({
                    "station_name": xy["station_name"].to_numpy(),
                    "nn5_mean_km": nn5_mean_km,
                    "local_density": 1.0 / (nn5_mean_km + 0.5),
                })
                out = out.merge(dens_df, on="station_name", how="left")
    return out


def plot_station_performance(df: pd.DataFrame, split: str, method: str,
                             var: str, time_res: str, out_dir: Path):
    """Station RMSE against TPI, local station density, and height above valley."""
    part = _station_attrs(_split(df, split))
    g = part[part["method"] == method]
    if g.empty or "station_name" not in g.columns:
        return
    rows = []
    for sta, gs in g.groupby("station_name"):
        if len(gs) < 3:
            continue
        rmse = float(np.sqrt(np.mean((gs.predicted - gs.observed) ** 2)))
        row = {"station_name": sta, "rmse": rmse}
        for c in ("tpi", "elev_above_valley", "n_sta_10km"):
            if c in gs.columns:
                row[c] = gs[c].iloc[0]
        rows.append(row)
    if not rows:
        return
    sta = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        ("tpi", "TPI", "station_rmse_by_tpi.png"),
        ("local_density", "local station density (1 / mean NN5 dist)", "station_rmse_by_n10km.png"),
        ("elev_above_valley", "elevation above valley floor (m)", "station_rmse_by_elev_valley.png"),
    ]
    for col, xlabel, fname in specs:
        if col not in sta.columns or sta[col].notna().sum() < 5:
            continue
        sub = sta.dropna(subset=[col, "rmse"])
        fig, ax = plt.subplots(figsize=(7.2, 4.4))
        ax.scatter(sub[col], sub["rmse"], s=12, alpha=0.55, color=method_color(method),
                   edgecolors="none")
        # Binned mean as a guide.
        try:
            bins = pd.qcut(sub[col], q=min(8, sub[col].nunique()), duplicates="drop")
            means = sub.groupby(bins, observed=True)["rmse"].mean()
            centers = sub.groupby(bins, observed=True)[col].mean()
            ax.plot(centers, means, color="k", lw=1.4, marker="o", ms=4, label="bin mean")
            ax.legend(frameon=False, fontsize=8)
        except Exception:
            pass
        ax.set_xlabel(xlabel)
        ax.set_ylabel("station RMSE")
        ax.set_title(make_title(var, f"station RMSE by {xlabel}", method, time_res))
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / fname, dpi=DPI)
        plt.close(fig)


def plot_station_performance_all_methods(df: pd.DataFrame, split: str,
                                          var: str, time_res: str, out_dir: Path):
    """One plot per attribute with all methods overlaid (different colours)."""
    part = _station_attrs(_split(df, split))
    if part.empty or "station_name" not in part.columns:
        return
    rows = []
    for (method, sta), gs in part.groupby(["method", "station_name"]):
        if len(gs) < 3:
            continue
        rmse = float(np.sqrt(np.mean((gs.predicted - gs.observed) ** 2)))
        row = {"method": method, "station_name": sta, "rmse": rmse}
        for c in ("tpi", "elev_above_valley", "local_density"):
            if c in gs.columns:
                row[c] = gs[c].iloc[0]
        rows.append(row)
    if not rows:
        return
    sta = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        ("tpi", "TPI", "station_rmse_by_tpi_all_methods.png"),
        ("local_density", "local station density (1 / mean NN5 dist)", "station_rmse_by_n10km_all_methods.png"),
        ("elev_above_valley", "elevation above valley floor (m)", "station_rmse_by_elev_valley_all_methods.png"),
    ]
    methods = list(dict.fromkeys(sta["method"]))
    for col, xlabel, fname in specs:
        if col not in sta.columns or sta[col].notna().sum() < 5:
            continue
        sub = sta.dropna(subset=[col, "rmse"])
        fig, ax = plt.subplots(figsize=(8.0, 5.0))
        for method in methods:
            msub = sub[sub["method"] == method]
            if msub.empty:
                continue
            ax.scatter(msub[col], msub["rmse"], s=10, alpha=0.45,
                       color=method_color(method), label=method_label(method),
                       edgecolors="none")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("station RMSE")
        ax.set_title(make_title(var, f"station RMSE by {xlabel}", time_res=time_res))
        ax.legend(frameon=False, fontsize=8, ncol=2)
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / fname, dpi=DPI)
        plt.close(fig)


def plot_station_seasonal(df: pd.DataFrame, split: str, method: str,
                          var: str, time_res: str, out_dir: Path):
    """Seasonal RMSE for stations grouped by TPI and by elevation above valley.

    Stations are split into terciles of each attribute. For each tercile the
    RMSE is computed per season from the timestamps that fall in that season.
    """
    part = _station_attrs(_split(df, split))
    g = part[part["method"] == method]
    if g.empty or "time" not in g.columns or "station_name" not in g.columns:
        return
    g = g.copy()
    g["season"] = season_of(g["time"])
    # One attribute value per station.
    attrs = (g.groupby("station_name")[["tpi", "elev_above_valley"]]
               .first()
               .reset_index())
    g = g.merge(attrs, on="station_name", suffixes=("", "_sta"))
    for col in ("tpi", "elev_above_valley"):
        if f"{col}_sta" in g.columns:
            g[col] = g[f"{col}_sta"]
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        ("tpi", "TPI tercile", "station_rmse_tpi_by_season.png"),
        ("elev_above_valley", "elev. above valley tercile", "station_rmse_elev_valley_by_season.png"),
    ]
    for col, label, fname in specs:
        if col not in g.columns or g[col].notna().sum() < 9:
            continue
        sub = g.dropna(subset=[col, "season"])
        try:
            sub = sub.copy()
            sub["bin"] = pd.qcut(sub[col], q=3, labels=["low", "mid", "high"], duplicates="drop")
        except Exception:
            continue
        if sub["bin"].nunique() < 2:
            continue
        fig, ax = plt.subplots(figsize=(7.2, 4.4))
        seasons = [s for s in SEASON_ORDER if s in set(sub["season"])]
        x = np.arange(len(seasons))
        for b in ["low", "mid", "high"]:
            ys = []
            for s in seasons:
                chunk = sub[(sub["bin"] == b) & (sub["season"] == s)]
                if len(chunk) < 3:
                    ys.append(np.nan)
                else:
                    ys.append(float(np.sqrt(np.mean((chunk.predicted - chunk.observed) ** 2))))
            if np.all(np.isnan(ys)):
                continue
            ax.plot(x, ys, marker="o", ms=5, lw=1.4, label=f"{label} {b}")
        ax.set_xticks(x)
        ax.set_xticklabels(seasons)
        ax.set_ylabel("RMSE")
        ax.set_xlabel("season")
        ax.set_title(make_title(var, f"RMSE by season, {label}", method, time_res))
        ax.legend(frameon=False, fontsize=8)
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / fname, dpi=DPI)
        plt.close(fig)


def plot_by_obs_bin(df, split, metric, title, out: Path):
    part = _station_lonlat(_split(df, split).copy())
    part["obin"] = _region_labels(part)
    fig, ax = plt.subplots(figsize=(11.5, 4.6))
    methods = list(dict.fromkeys(part["method"]))
    bins = [b for b in sorted(part["obin"].dropna().unique(), key=lambda s: int(s) if str(s).isdigit() else 99) if b != "outside"]
    x = np.arange(len(bins))
    w = 0.8 / max(len(methods), 1)
    for i, method in enumerate(methods):
        vals = []
        g = part[part["method"] == method]
        for b in bins:
            gb = g[g["obin"] == b]
            if gb.empty:
                vals.append(np.nan)
            elif metric == "rmse":
                vals.append(float(np.sqrt(np.mean((gb.predicted - gb.observed) ** 2))))
            else:
                vals.append(float(np.mean(gb.predicted - gb.observed)))
        ax.bar(x + i * w, vals, w, label=method_label(method), color=_color(method))
    ax.set_xticks(x + w * (len(methods) - 1) / 2)
    ax.set_xticklabels([str(b) for b in bins], rotation=30, ha="right", fontsize=8)
    ax.set_xlabel("region")
    ax.set_ylabel(metric.upper())
    ax.set_title(title)
    ax.legend(ncol=4, fontsize=8, frameon=False)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=DPI)
    plt.close(fig)


def plot_binned_residual(df, split, ref, out: Path, title: str):
    part = _station_lonlat(_split(df, split).copy())
    part["obin"] = _region_labels(part)
    methods = [m for m in dict.fromkeys(part["method"]) if m != ref]
    if not methods:
        return
    bins = [b for b in sorted(part["obin"].dropna().unique(), key=lambda s: int(s) if str(s).isdigit() else 99) if b != "outside"]
    fig, ax = plt.subplots(figsize=(11.5, 4.6))
    for method in [ref] + methods:
        g = part[part["method"] == method]
        xs, ys, ye = [], [], []
        for i, b in enumerate(bins):
            gb = g[g["obin"] == b]
            if gb.empty:
                continue
            r = gb.predicted - gb.observed
            xs.append(i)
            ys.append(float(r.mean()))
            ye.append(float(r.std()))
        if not xs:
            continue
        ax.errorbar(xs, ys, yerr=ye, marker="o", lw=1.2, label=method_label(method), color=_color(method), capsize=2)
    ax.axhline(0, color="k", lw=0.7, ls="--")
    ax.set_xticks(range(len(bins)))
    ax.set_xticklabels([str(b) for b in bins], rotation=30, ha="right", fontsize=8)
    ax.set_xlabel("region")
    ax.set_ylabel("mean residual ± std")
    ax.set_title(title)
    ax.legend(ncol=4, fontsize=8, frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=DPI)
    plt.close(fig)


def plot_method_vs_idw_set(df, split, method, out_dir: Path, var: str, time_res: str = ""):
    """Model-specific diagnostics: method against IDW."""
    if method == "IDW":
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    part = _split(df, split)
    sub = part[part["method"].isin([method, "IDW"])]
    if sub[sub["method"] == method].empty or sub[sub["method"] == "IDW"].empty:
        return
    plot_residual_hist_vs(sub, split, "IDW", out_dir / "residual_hist_vs_idw.png",
                          make_title(var, "residual vs IDW", method, time_res), var=var, time_res=time_res)
    plot_scatter_vs(sub, split, "IDW", out_dir / "scatter_vs_idw.png",
                    make_title(var, "obs-pred vs IDW", method, time_res), var=var, time_res=time_res)
    plot_residual_vs_obs(sub, split, "IDW", out_dir / "residual_vs_obs_idw.png",
                         make_title(var, "residual vs obs vs IDW", method, time_res), var=var, time_res=time_res)
    plot_metric_over_time(sub, split, "me", time_res, make_title(var, "ME over time vs IDW", method, time_res),
                           out_dir / "me_over_time_vs_idw.png")
    if "elev" in sub.columns:
        plot_grouped_pair = sub
        plot_elev_curve(plot_grouped_pair, split, make_title(var, "RMSE by elevation vs IDW", method, time_res),
                        out_dir / "rmse_by_elev_vs_idw.png")
    plot_by_obs_bin(sub, split, "rmse", make_title(var, "RMSE by region vs IDW", method, time_res),
                    out_dir / "rmse_by_region_vs_idw.png")



def plot_combined_figure(df, split, var, time_res, best, out: Path, n_best=5):
    """Single multi-panel figure: (a) obs-pred grid, (b) residual-obs grid,
    (c) RMSE over time, (d) RMSE by elevation, (e) best-station timeseries.
    """
    part = _split(df, split)
    methods = list(dict.fromkeys(part["method"]))
    n = len(methods)
    if n == 0:
        return
    ncol = 3
    nrow = int(np.ceil(n / ncol))

    fig = plt.figure(figsize=(16.5, 4.0 * nrow + 7.5))
    outer = fig.add_gridspec(3, 2, height_ratios=[nrow * 1.15, 1.05, 0.95],
                             hspace=0.42, wspace=0.12)

    # ---- (a) obs vs pred grid ----
    gs_a = outer[0, 0].subgridspec(nrow, ncol, hspace=0.45, wspace=0.40)
    lim = _fixed_limits(var, time_res)
    for i, method in enumerate(methods):
        ax = fig.add_subplot(gs_a[i // ncol, i % ncol])
        g = part[part["method"] == method]
        xo, yp = _finite(g.observed, g.predicted)
        if xo.size == 0:
            ax.axis("off")
            continue
        extent = (lim[0], lim[1], lim[0], lim[1]) if lim is not None else None
        hb = _hexbin(ax, xo, yp, extent=extent, gridsize=60)
        if lim is not None:
            ax.set_xlim(lim)
            ax.set_ylim(lim)
            ax.plot(lim, lim, "r--", lw=0.8, zorder=3)
        _annotate_scores(ax, xo, yp)
        ax.set_title(method_label(method), fontsize=9)
        ax.set_xlabel("observed", fontsize=8)
        ax.set_ylabel("predicted", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.set_aspect("equal", adjustable="box")
        if hb is not None:
            cbar = fig.colorbar(hb, ax=ax, shrink=0.75, pad=0.02, fraction=0.05)
            cbar.ax.tick_params(labelsize=6)
    for i in range(n, nrow * ncol):
        fig.add_subplot(gs_a[i // ncol, i % ncol]).axis("off")
    fig.text(0.02, 0.66, "(a)", fontsize=14, fontweight="bold", transform=fig.transFigure)

    # ---- (b) residual vs obs grid ----
    gs_b = outer[0, 1].subgridspec(nrow, ncol, hspace=0.45, wspace=0.40)
    res_lim = _fixed_residual(var, time_res)
    for i, method in enumerate(methods):
        ax = fig.add_subplot(gs_b[i // ncol, i % ncol])
        g = part[part["method"] == method]
        xo, res = _finite(g.observed, g.predicted - g.observed)
        if xo.size == 0:
            ax.axis("off")
            continue
        extent = None
        if lim is not None and res_lim is not None:
            extent = (lim[0], lim[1], res_lim[0], res_lim[1])
        hb = _hexbin(ax, xo, res, extent=extent, gridsize=60)
        if lim is not None:
            ax.set_xlim(lim)
        if res_lim is not None:
            ax.set_ylim(res_lim)
        ax.axhline(0, color="k", lw=0.6, ls="--", zorder=3)
        _annotate_scores(ax, g.observed, g.predicted)
        ax.set_title(method_label(method), fontsize=9)
        ax.set_xlabel("observed", fontsize=8)
        ax.set_ylabel("residual", fontsize=8)
        ax.tick_params(labelsize=7)
        if hb is not None:
            cbar = fig.colorbar(hb, ax=ax, shrink=0.75, pad=0.02, fraction=0.05)
            cbar.ax.tick_params(labelsize=6)
    for i in range(n, nrow * ncol):
        fig.add_subplot(gs_b[i // ncol, i % ncol]).axis("off")
    fig.text(0.51, 0.66, "(b)", fontsize=14, fontweight="bold", transform=fig.transFigure)

    # ---- (c) RMSE over time ----
    ax_c = fig.add_subplot(outer[1, 0])
    part_t = part.copy()
    part_t["time"] = pd.to_datetime(part_t["time"])
    for method, g in part_t.groupby("method"):
        ser = g.groupby("time").apply(
            lambda x: np.sqrt(np.mean((x.predicted - x.observed) ** 2)), include_groups=False
        ).sort_index()
        ax_c.plot(ser.index, ser.values, marker="o", ms=2.5, lw=1.1,
                  label=method_label(method), color=_color(method))
    style_time_axis(ax_c, part_t["time"], time_res)
    ax_c.set_ylabel("RMSE")
    ax_c.set_title(make_title(var, "RMSE over time", time_res=time_res), fontsize=10)
    ax_c.legend(ncol=4, fontsize=7, frameon=False)
    ax_c.grid(alpha=0.3)
    ax_c.tick_params(labelsize=8)
    fig.text(0.02, 0.38, "(c)", fontsize=14, fontweight="bold", transform=fig.transFigure)

    # ---- (d) RMSE by elevation ----
    ax_d = fig.add_subplot(outer[1, 1])
    if "elev" in part.columns and part["elev"].notna().any():
        pe = part.dropna(subset=["elev"]).copy()
        pe["eband"] = pd.cut(pe["elev"], ELEV_BINS, labels=ELEV_LABELS, include_lowest=True)
        for method, g in pe.groupby("method"):
            rows = []
            for band, gb in g.groupby("eband", observed=True):
                rows.append((str(band), float(np.sqrt(np.mean((gb.predicted - gb.observed) ** 2)))))
            if not rows:
                continue
            ax_d.plot(range(len(rows)), [r[1] for r in rows], marker="o", lw=1.3,
                      label=method_label(method), color=_color(method))
            ax_d.set_xticks(range(len(rows)))
            ax_d.set_xticklabels([r[0] for r in rows], rotation=30, ha="right", fontsize=8)
        ax_d.set_ylabel("RMSE")
        ax_d.set_title(make_title(var, "RMSE by elevation", time_res=time_res), fontsize=10)
        ax_d.legend(ncol=4, fontsize=7, frameon=False)
        ax_d.grid(alpha=0.3)
    else:
        ax_d.axis("off")
    fig.text(0.51, 0.38, "(d)", fontsize=14, fontweight="bold", transform=fig.transFigure)

    # ---- (e) best stations of best method ----
    gs_e = outer[2, :].subgridspec(1, n_best, hspace=0.3, wspace=0.25)
    if best and best in set(part["method"]):
        gbest = part[part["method"] == best]
        vlow = var.lower()
        is_snow = vlow.startswith("snow")
        is_swe = vlow.startswith("swe")
        scores = []
        for sta, gs in gbest.groupby("station_name"):
            if len(gs) < 3:
                continue
            if (is_snow or is_swe) and float(gs["observed"].max()) < 25.0:
                continue
            rmse = float(np.sqrt(np.mean((gs.predicted - gs.observed) ** 2)))
            scores.append((rmse, sta))
        scores.sort()
        best_stas = [s for _, s in scores[:n_best]]
        step_days = {"monthly": 31, "weekly": 8, "daily": 2, "six_hourly": 0.3}.get(time_res, 31)
        max_gap = pd.Timedelta(days=step_days * 2)
        for i, sta in enumerate(best_stas):
            ax = fig.add_subplot(gs_e[0, i])
            gs = gbest[gbest["station_name"] == sta].sort_values("time")
            # break gaps
            t = gs["time"].to_numpy()
            segs, start = [], 0
            for j in range(1, len(t)):
                if pd.Timestamp(t[j]) - pd.Timestamp(t[j - 1]) > max_gap:
                    segs.append(gs.iloc[start:j])
                    start = j
            segs.append(gs.iloc[start:])
            for seg in segs:
                ax.plot(seg["time"], seg["observed"], color="black", lw=1.0,
                        label="observed" if seg is segs[0] else None)
                ax.plot(seg["time"], seg["predicted"], color=_color(best), lw=1.0,
                        label="predicted" if seg is segs[0] else None)
            rmse = float(np.sqrt(np.mean((gs.predicted - gs.observed) ** 2)))
            label = "".join(ch if ord(ch) >= 32 else " " for ch in str(sta))
            ax.set_title(f"best {i+1}: {label}\nRMSE={rmse:.2f}", fontsize=8)
            style_time_axis(ax, gs["time"], time_res)
            ax.tick_params(labelsize=6)
            if i == 0:
                ax.legend(fontsize=6, frameon=False)
                ax.set_ylabel("value", fontsize=8)
        for i in range(len(best_stas), n_best):
            fig.add_subplot(gs_e[0, i]).axis("off")
        fig.text(0.02, 0.12, "(e)", fontsize=14, fontweight="bold", transform=fig.transFigure)
        fig.suptitle(make_title(var, "best stations", best, time_res), fontsize=11, y=0.08)
    else:
        for i in range(n_best):
            fig.add_subplot(gs_e[0, i]).axis("off")

    fig.suptitle(make_title(var, "combined diagnostics", time_res=time_res), fontsize=13, y=0.98)
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def plot_station_timeseries(df, split, method, var, out_dir: Path,
                            n_best: int = 25, n_worst: int = 25, time_res: str = "monthly"):
    """Observed vs predicted time series for the n_best best and n_worst worst stations by RMSE.

    X-axis ticks are thinned so labels stay readable.
    Line segments longer than two timesteps are broken (missing data is not connected).
    Snow and SWE variables: only stations with observed max >= 25 cm (snow) or >= 25 mm (SWE) are eligible.
    """
    part = _split(df, split)
    g = part[part["method"] == method]
    if g.empty:
        return
    vlow = var.lower()
    is_snow = vlow.startswith("snow")
    is_swe = vlow.startswith("swe")
    scores = []
    for sta, gs in g.groupby("station_name"):
        if len(gs) < 3:
            continue
        if (is_snow or is_swe) and float(gs["observed"].max()) < 25.0:
            continue
        rmse = float(np.sqrt(np.mean((gs.predicted - gs.observed) ** 2)))
        scores.append((rmse, sta))
    if not scores:
        return
    scores.sort()
    best = [s for _, s in scores[:n_best]]
    worst = [s for _, s in scores[-n_worst:]]
    out_dir.mkdir(parents=True, exist_ok=True)

    def _break_gaps(gs, max_gap_steps=2):
        """Return list of (time, values) segments. Break when gap > max_gap_steps."""
        gs = gs.sort_values("time")
        if gs.empty:
            return []
        t = gs["time"].to_numpy()
        # expected step in days
        step_days = {"monthly": 31, "weekly": 8, "daily": 2, "six_hourly": 0.3}.get(time_res, 31)
        max_gap = pd.Timedelta(days=step_days * max_gap_steps)
        segments = []
        start = 0
        for i in range(1, len(t)):
            if pd.Timestamp(t[i]) - pd.Timestamp(t[i - 1]) > max_gap:
                segments.append(gs.iloc[start:i])
                start = i
        segments.append(gs.iloc[start:])
        return segments

    def _style_xticks(ax, times):
        style_time_axis(ax, times, time_res)

    def _plot_group(stations, tag, ncols=5):
        n = len(stations)
        if n == 0:
            return
        nrows = (n + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows, ncols, figsize=(3.4 * ncols, 2.6 * nrows), sharex=False, squeeze=False)
        for i, sta in enumerate(stations):
            r, c = divmod(i, ncols)
            ax = axes[r, c]
            gs = g[g["station_name"] == sta].sort_values("time")
            segs = _break_gaps(gs)
            for seg in segs:
                ax.plot(seg["time"], seg["observed"], color="black", lw=1.0, label="observed" if seg is segs[0] else None)
                ax.plot(seg["time"], seg["predicted"], color=_color(method), lw=1.0, label="predicted" if seg is segs[0] else None)
            rmse = float(np.sqrt(np.mean((gs.predicted - gs.observed) ** 2)))
            # Drop control characters that DejaVu cannot render.
            label = "".join(ch if ord(ch) >= 32 else " " for ch in str(sta))
            ax.set_title(f"{tag} {i+1}: {label}\nRMSE={rmse:.2f}", fontsize=8)
            _style_xticks(ax, gs["time"])
            ax.tick_params(labelsize=7)
            if c == 0:
                ax.set_ylabel(tag)
            if r == 0 and c == 0:
                ax.legend(fontsize=7, frameon=False)
        for i in range(n, nrows * ncols):
            r, c = divmod(i, ncols)
            axes[r, c].axis("off")
        fig.suptitle(make_title(var, f"{tag} stations", method, time_res))
        fig.tight_layout()
        fig.savefig(out_dir / f"{split}_station_timeseries_{tag}.png", dpi=DPI, bbox_inches="tight")
        plt.close(fig)

    _plot_group(best, "best")
    _plot_group(worst, "worst")


def plot_method_residual_hists(resid_store: dict, best_store: dict, method: str,
                               time_res: str, split: str, out: Path):
    """One figure, one residual histogram per parent variable for a single method.

    Background histogram is the best method for that variable.
    """
    parents = [v for v in PARENTS if v in resid_store.get(method, {})]
    if not parents:
        return
    ncol = 4
    nrow = int(np.ceil(len(parents) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.4 * nrow), squeeze=False)
    for ax, var in zip(axes.ravel(), parents):
        res = resid_store[method][var]
        best_name, best_res = best_store.get(var, ("", np.array([])))
        res_lim = _fixed_residual(var, time_res)
        bins = 50
        if best_res.size:
            ax.hist(best_res, bins=bins, density=True, alpha=0.4, color="#7f7f7f",
                    label=best_name or "best", range=res_lim)
        if method != best_name and res.size:
            ax.hist(res, bins=bins, density=True, alpha=0.6, color=_color(method),
                    label=method_label(method), range=res_lim)
        elif res.size:
            ax.hist(res, bins=bins, density=True, alpha=0.6, color=_color(method),
                    label=method_label(method), range=res_lim)
        ax.axvline(0, color="k", lw=0.7, ls="--")
        if res_lim is not None:
            ax.set_xlim(res_lim)
        ax.set_title(var, fontsize=9)
        ax.set_xlabel("residual")
        ax.legend(fontsize=7, frameon=False)
        ax.grid(alpha=0.25)
    for ax in axes.ravel()[len(parents):]:
        ax.axis("off")
    fig.suptitle(make_title("", "residual histograms", method, time_res))
    fig.tight_layout()
    fig.savefig(out, dpi=DPI)
    plt.close(fig)


def plot_method_spatial(spatial_store: dict, method: str, split: str, out: Path):
    """One figure, one spatial RMSE map per parent variable for a single method."""
    try:
        import cartopy.crs as ccrs
        import geopandas as gpd
    except ImportError:
        return
    parents = [v for v in PARENTS if v in spatial_store.get(method, {})]
    if not parents:
        return
    peri_path = Path(__file__).resolve().parent / "alpine_perimeter.geojson"
    if not peri_path.exists():
        return
    peri = gpd.read_file(peri_path).to_crs("EPSG:4326")
    peri_m = peri.to_crs("EPSG:31287")
    buffered = peri_m.buffer(100_000).union_all()
    buf_wgs = gpd.GeoDataFrame(geometry=[buffered], crs="EPSG:31287").to_crs("EPSG:4326")
    minx, miny, maxx, maxy = buf_wgs.total_bounds
    pad = 0.35
    extent = (minx - pad, maxx + pad, miny - pad, maxy + pad)
    ncol = 4
    nrow = int(np.ceil(len(parents) / ncol))
    fig = plt.figure(figsize=(4.6 * ncol, 3.8 * nrow))
    for i, var in enumerate(parents):
        recs = spatial_store[method][var]
        if not recs:
            continue
        ax = fig.add_subplot(nrow, ncol, i + 1, projection=ccrs.PlateCarree())
        _base_rmse_map(ax, peri, extent)
        lons, lats, rms, elevs = zip(*recs)
        rms = np.asarray(rms)
        elevs = np.asarray(elevs)
        vmin, vmax = float(np.nanpercentile(rms, 5)), float(np.nanpercentile(rms, 95))
        valley = ~np.isfinite(elevs) | (elevs < 1500)
        sc = ax.scatter(np.asarray(lons)[valley], np.asarray(lats)[valley], c=rms[valley],
                        s=10, marker="o", cmap="viridis_r", vmin=vmin, vmax=vmax,
                        edgecolors="black", linewidths=0.2, transform=ccrs.PlateCarree(), zorder=6)
        if (~valley).any():
            ax.scatter(np.asarray(lons)[~valley], np.asarray(lats)[~valley], c=rms[~valley],
                       s=14, marker="^", cmap="viridis_r", vmin=vmin, vmax=vmax,
                       edgecolors="black", linewidths=0.2, transform=ccrs.PlateCarree(), zorder=6)
        cb = fig.colorbar(sc, ax=ax, fraction=0.04, pad=0.02)
        cb.ax.tick_params(labelsize=6)
        ax.set_title(variable_label(var), fontsize=9)
    fig.suptitle(make_title("", "spatial RMSE", method))
    fig.tight_layout()
    fig.savefig(out, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variable", default="all", help="variable code or 'all' for all parent and child variables (COLUMN_VARS)")
    p.add_argument("--time-resolution", default="monthly")
    p.add_argument("--domain", default="full")
    p.add_argument("--resolution", type=int, default=1000)
    p.add_argument("--start", default="2020-01-01")
    p.add_argument("--end", default="2025-12-31")
    p.add_argument("--split", default="test", help="primary split for ranking plots (test|dev|all)")
    p.add_argument("--methods", default=",".join(DEFAULT_METHODS))
    p.add_argument("--ref", default="IDW")
    args = p.parse_args()

    variables = list(COLUMN_VARS) if args.variable.lower() == "all" else [args.variable]
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]

    all_tabs = []
    # Accumulators for method-level parent summaries.
    resid_store = {}   # method -> var -> residual array
    best_store = {}    # var -> (best_method, residual array)
    spatial_store = {} # method -> var -> list of (lon, lat, rmse, elev)
    for var in variables:
        time_res, split = args.time_resolution, args.split
        print(f"LLOCV compare {var} {time_res} split={split}", flush=True)
        try:
            df = load_all(methods, var, time_res, args.domain, args.resolution, args.start, args.end)
            df = attach_xy(df)
        except FileNotFoundError as e:
            print(f"  skip {var}: {e}", flush=True)
            continue
        tab = metrics_table(df, var, time_res)
        out = get_llocv_compare_dir(time_res, var)
        tab.to_csv(out / "metrics.csv", index=False)
        print_table(tab, split)
        print_table(tab, "all")

        plot_bars(tab, "all", split, ["rmse", "mae", "me"],
                  make_title(var, "error", time_res=time_res), out / f"{split}_error_bars.png", df=df)
        plot_bars(tab, "all", split, ["nse", "kge", "ccc"],
                  make_title(var, "skill", time_res=time_res), out / f"{split}_skill_bars.png")
        plot_grouped(tab, "season", "rmse", make_title(var, "RMSE by season", time_res=time_res), out / "season_rmse.png", df=df)
        plot_grouped(tab, "season", "mae", make_title(var, "MAE by season", time_res=time_res), out / "season_mae.png", df=df)
        plot_grouped(tab, "season", "me", make_title(var, "ME by season", time_res=time_res), out / "season_me.png", df=df)
        plot_grouped(tab, "season", "nse", make_title(var, "NSE by season", time_res=time_res), out / "season_nse.png")
        plot_grouped(tab, "elev:", "rmse", make_title(var, "RMSE by elevation", time_res=time_res), out / "elev_rmse.png", df=df)
        plot_grouped(tab, "elev:", "mae", make_title(var, "MAE by elevation", time_res=time_res), out / "elev_mae.png", df=df)
        plot_grouped(tab, "elev:", "me", make_title(var, "ME by elevation", time_res=time_res), out / "elev_me.png", df=df)
        plot_grouped(tab, "elev:", "nse", make_title(var, "NSE by elevation", time_res=time_res), out / "elev_nse.png")
        plot_taylor(df, split, make_title(var, "Taylor", time_res=time_res), out / f"{split}_taylor.png")
        ref = args.ref if args.ref in set(df["method"]) else df["method"].iloc[0]
        plot_skill(tab, ref, split, make_title(var, f"skill vs {method_label(ref)}", time_res=time_res), out / f"{split}_skill_vs_{ref}.png")
        plot_roc(df, split, var, time_res,
                 out / f"{split}_roc_vs_idw.png",
                 make_title(var, "ROC vs IDW", time_res=time_res))
        plot_station_box(df, split, make_title(var, "station RMSE", time_res=time_res), out / f"{split}_station_rmse_box.png")
        plot_scatter_grid(df, split, make_title(var, "obs vs pred", time_res=time_res), out / f"{split}_scatter.png",
                          var=var, time_res=time_res)
        plot_residual_obs_grid(df, split, make_title(var, "residual vs obs", time_res=time_res),
                               out / f"{split}_residual_vs_obs.png", var=var, time_res=time_res)
        plot_rmse_over_time(df, split, time_res, make_title(var, "RMSE over time", time_res=time_res), out / f"{split}_rmse_over_time.png")

        # Variable-specific expansions: reference is the best method on this variable.
        best = best_method(tab, split, "rmse")
        is_wet = var.lower().startswith("precip") or var.lower().startswith("snow")
        if is_wet:
            plot_wet_bars(tab, split, make_title(var, "wet scores", time_res=time_res), out / f"{split}_wet_bars.png")
        if best:
            plot_best_vs_idw(df, split, best, out / f"{split}_best_vs_idw.png",
                             make_title(var, f"best ({method_label(best)}) vs IDW", time_res=time_res), var=var, time_res=time_res)
            plot_residual_hist_vs(df, split, best, out / f"{split}_residual_hist_vs_best.png",
                                  make_title(var, f"residual vs best ({method_label(best)})", time_res=time_res), var=var, time_res=time_res)
            plot_residual_vs_obs(df, split, best, out / f"{split}_residual_vs_obs_best.png",
                                 make_title(var, f"residual vs obs, best {method_label(best)}", time_res=time_res), var=var, time_res=time_res)
            plot_scatter_vs(df, split, best, out / f"{split}_scatter_vs_best.png",
                            make_title(var, f"obs-pred vs best ({method_label(best)})", time_res=time_res), var=var, time_res=time_res)
            plot_residual_vs_elev(df, split, best, out / f"{split}_residual_vs_elev_best.png",
                                  make_title(var, f"residual vs elev, best {method_label(best)}", time_res=time_res), var=var, time_res=time_res)
        plot_metric_over_time(df, split, "me", time_res, make_title(var, "ME over time", time_res=time_res), out / f"{split}_me_over_time.png")
        plot_by_year(df, split, make_title(var, "RMSE by year", time_res=time_res), out / f"{split}_rmse_by_year.png")
        plot_elev_curve(df, split, make_title(var, "RMSE by elevation", time_res=time_res), out / f"{split}_elev_rmse_curve.png")
        plot_valley_mountain(df, split, make_title(var, "valley vs mountain", time_res=time_res), out / f"{split}_valley_mountain.png")
        plot_spatial_rmse(df, split, make_title(var, "station RMSE", time_res=time_res), out / f"{split}_spatial_rmse.png")
        plot_by_obs_bin(df, split, "rmse", make_title(var, "RMSE by region", time_res=time_res), out / f"{split}_rmse_by_region.png")
        plot_by_obs_bin(df, split, "me", make_title(var, "ME by region", time_res=time_res), out / f"{split}_me_by_region.png")

        # Combined multi-panel figure for the thesis.
        plot_combined_figure(df, split, var, time_res, best,
                             out / f"{split}_combined.png")

        # Model-specific diagnostics: each method against IDW, plus station performance.
        for method in methods:
            plot_method_vs_idw_set(df, split, method, out / "by_method" / method, var, time_res=time_res)
            plot_station_timeseries(df, split, method, var, out / "by_method" / method,
                                    time_res=time_res)
            plot_station_performance(df, split, method, var, time_res, out / "by_method" / method)
            plot_station_seasonal(df, split, method, var, time_res, out / "by_method" / method)

        # All-methods overlays for the station attribute plots.
        plot_station_performance_all_methods(df, split, var, time_res, out)

        # Rankings and subset tables.
        rank_rows = []
        sub = tab[(tab["subset"] == "all") & (tab["split"] == split)]
        if not sub.empty:
            ss = sub.copy()
            ss["rank_rmse"] = ss["rmse"].rank(method="min")
            ss["variable"] = var
            rank_rows.append(ss)
            ss.to_csv(out / "rankings.csv", index=False)
        tab.to_csv(out / "metrics_by_subset.csv", index=False)
        # Accumulate parent residuals and spatial scores for method-level summaries.
        if var in PARENTS:
            part = _split(df, split)
            best = best_method(tab, split, "rmse")
            for method, g in part.groupby("method"):
                res = (g.predicted - g.observed).to_numpy()
                res = res[np.isfinite(res)]
                resid_store.setdefault(method, {})[var] = res
                if method == best:
                    best_store[var] = (method, res)
            # Spatial points for this method.
            spat = _station_lonlat(part)
            if "lon" in spat.columns and spat["lon"].notna().any():
                for method, g in spat.groupby("method"):
                    recs = []
                    for sta, gs in g.groupby("station_name"):
                        if not np.isfinite(gs["lon"].iloc[0]) or not np.isfinite(gs["lat"].iloc[0]):
                            continue
                        recs.append((gs["lon"].iloc[0], gs["lat"].iloc[0],
                                     float(np.sqrt(np.mean((gs.predicted - gs.observed) ** 2))),
                                     float(gs["elev"].iloc[0]) if "elev" in gs.columns and np.isfinite(gs["elev"].iloc[0]) else np.nan))
                    spatial_store.setdefault(method, {})[var] = recs

        all_tabs.append(tab.assign(variable=var))
        print(f"wrote {out}", flush=True)

        # Copy thesis-selected figures into the dedicated subfolder.
        thesis_dir = out / "thesis_plots"
        thesis_dir.mkdir(parents=True, exist_ok=True)
        import shutil
        for name in THESIS_PLOTS:
            src = out / name
            if src.exists():
                shutil.copy2(src, thesis_dir / name)

    # Method-level parent summaries: one folder per method under the time resolution.
    from paths import get_plots_root
    method_root = get_plots_root() / "llocv_compare" / args.time_resolution
    for method in resid_store:
        mdir = method_root / method
        mdir.mkdir(parents=True, exist_ok=True)
        plot_method_residual_hists(resid_store, best_store, method, args.time_resolution,
                                   args.split, mdir / f"{args.split}_residual_hist_parents.png")
        plot_method_spatial(spatial_store, method, args.split,
                            mdir / f"{args.split}_spatial_rmse_parents.png")
        print(f"wrote method summary {mdir}", flush=True)

    if all_tabs:
        cross = pd.concat(all_tabs, ignore_index=True)
        cross = cross[cross["subset"] == "all"]
        wanted = cross[cross["split"] == args.split]
        missing = set(cross["method"]) - set(wanted["method"])
        if missing:
            wanted = pd.concat([wanted, cross[(cross["method"].isin(missing)) & (cross["split"] == "all")]],
                               ignore_index=True)
        cross = wanted
        cross_dir = get_llocv_compare_dir(args.time_resolution, "_overview")
        cross.to_csv(cross_dir / "metrics_all.csv", index=False)
        if not cross.empty:
            best_rows = []
            for var, g in cross.groupby("variable"):
                i = g["rmse"].idxmin()
                best_rows.append(g.loc[i, ["variable", "method", "rmse", "nse", "kge", "ccc", "me"]])
            pd.DataFrame(best_rows).to_csv(cross_dir / "best_by_variable.csv", index=False)
            plot_heatmap(cross, "rmse", make_title("", "RMSE heatmap", time_res=args.time_resolution), cross_dir / "rmse_heatmap.png", methods, variables)
            plot_heatmap(cross, "nse", make_title("", "NSE heatmap", time_res=args.time_resolution), cross_dir / "nse_heatmap.png", methods, variables)
            plot_heatmap(cross, "kge", make_title("", "KGE heatmap", time_res=args.time_resolution), cross_dir / "kge_heatmap.png", methods, variables)
            plot_heatmap(cross, "ccc", make_title("", "CCC heatmap", time_res=args.time_resolution), cross_dir / "ccc_heatmap.png", methods, variables)
            plot_heatmap(cross, "me", make_title("", "ME heatmap", time_res=args.time_resolution), cross_dir / "me_heatmap.png", methods, variables)
            plot_rank_heatmap(cross, make_title("", "RMSE rank heatmap", time_res=args.time_resolution), cross_dir / "rank_heatmap.png", methods, variables)
            plot_region_map(cross_dir / "regions_west_east.png")
            print(f"wrote overview {cross_dir}", flush=True)

    # ------------------------------------------------------------------
    # Additional plots aligned with the research-question structure.
    # Implemented only when the supporting tables are present; otherwise
    # left as TODOs so the diagnostic suite remains unchanged.
    # ------------------------------------------------------------------
    # TODO: Variogram / correlation-length summary (L, nugget/sill)
    #       from Source/network_density/variograms.parquet
    # TODO: Skill versus normalised distance d/L
    #       using aggregate_d_over_L.py outputs
    # TODO: Error-driver scatter or binned plots
    #       (nearest-neighbour distance, elevation difference, terrain complexity)
    #       from network_density/add_error_drivers.py post-processing
    # TODO: Network-thinning curves (skill vs retained fraction or vs d/L)
    # TODO: Method-complexity comparison (geometric → geostatistical → ML/deep)


if __name__ == "__main__":
    main()
