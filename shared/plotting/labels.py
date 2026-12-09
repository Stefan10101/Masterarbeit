"""Shared display labels and visual constants for figures and documentation.

Internal column names and folder names stay unchanged.
Plotting scripts import from here so every figure uses the same abbreviations,
colours, colormaps, and layout defaults.

Usage
-----
from shared.plotting.labels import (
    method_label, variable_label, time_res_label, metric_label,
    method_color, method_marker, variable_cmap, metric_cmap,
    METHOD_DISPLAY, VARIABLE_DISPLAY, TIME_RES_DISPLAY,
    METHOD_COLORS, METHOD_MARKERS, VARIABLE_CMAPS, METRIC_CMAPS,
    SEASONS, ELEV_BINS, ELEV_LABELS, DPI, DOMAIN_LABEL, DATE_FORMAT,
)
"""

from __future__ import annotations

from typing import Dict, Tuple

# ---------------------------------------------------------------------------
# Methods
# internal key (folder / config) → (display abbrev, full name)
# ---------------------------------------------------------------------------
METHOD_MAP: Dict[str, Tuple[str, str]] = {
    "IDW": ("IDW", "Inverse Distance Weighting"),
    "Kriging": ("RK", "Residual Kriging"),
    "RGI": ("RGI", "Residual Graph Interpolator"),
    "Frei": ("FREI", "SPARTACUS adopted"),
    "FREI": ("FREI", "SPARTACUS adopted"),
    "RFSI": ("RFSI", "Random Forest Spatial Interpolation"),
    "GAM": ("GAM", "Generalized Additive Models"),
    "CNN": ("CNN", "Convolutional Neural Network based Approach"),
    "SMACNP": ("SMACNP", "Spatial Multi-Attention Conditional Neural Process"),
}

# Canonical order for legends and tables
METHOD_ORDER = ["IDW", "RK", "RGI", "FREI", "RFSI", "GAM", "CNN", "SMACNP"]

# Consistent colours (matplotlib tab10-ish, fixed)
METHOD_COLORS: Dict[str, str] = {
    "IDW": "#7f7f7f",
    "RK": "#2ca02c",
    "RGI": "#17becf",
    "FREI": "#e377c2",
    "RFSI": "#1f77b4",
    "GAM": "#d62728",
    "CNN": "#9467bd",
    "SMACNP": "#bcbd22",
}

# Markers for colour-blind / print distinction
METHOD_MARKERS: Dict[str, str] = {
    "IDW": "o",
    "RK": "s",
    "RGI": "^",
    "FREI": "D",
    "RFSI": "v",
    "GAM": "P",
    "CNN": "X",
    "SMACNP": "*",
}

# ---------------------------------------------------------------------------
# Variables
# column name → (display abbrev, full name, unit)
# ---------------------------------------------------------------------------
VARIABLE_MAP: Dict[str, Tuple[str, str, str]] = {
    # parents
    "temp_mean": ("T", "Air Temperature", "°C"),
    "precip_sum": ("RR", "Precipitation", "mm"),
    "wind_mean": ("WS", "Wind Speed", "m/s"),
    "rh_mean": ("RH", "Relative Humidity", "%"),
    "snow_mean": ("SH", "Snow Height", "cm"),
    # children
    "temp_min": ("Tmin", "Minimum Air Temperature", "°C"),
    "temp_max": ("Tmax", "Maximum Air Temperature", "°C"),
    "wind_max": ("WSmax", "Maximum Wind Speed", "m/s"),
    "snow_min": ("SHmin", "Minimum Snow Height", "cm"),
    "snow_max": ("SHmax", "Maximum Snow Height", "cm"),
    # additional products present in the pipeline
    "slr": ("SLR", "Snow Liquid Ratio", ""),
    "slr_min": ("SLRmin", "Minimum Snow Liquid Ratio", ""),
    "slr_max": ("SLRmax", "Maximum Snow Liquid Ratio", ""),
    "swe": ("SWE", "Snow Water Equivalent", "mm"),
    "swe_min": ("SWEmin", "Minimum Snow Water Equivalent", "mm"),
    "swe_max": ("SWEmax", "Maximum Snow Water Equivalent", "mm"),
}

VARIABLE_ORDER = [
    "T", "Tmin", "Tmax",
    "RR",
    "WS", "WSmax",
    "RH",
    "SH", "SHmin", "SHmax",
    "SLR", "SLRmin", "SLRmax",
    "SWE", "SWEmin", "SWEmax",
]

# Colormaps for spatial maps and variable-coloured plots
# Matches the existing plotting/config.yaml choices
VARIABLE_CMAPS: Dict[str, str] = {
    "temp_mean": "RdBu_r",
    "temp_min": "RdBu_r",
    "temp_max": "RdBu_r",
    "precip_sum": "Blues",
    "snow_mean": "BuPu",
    "snow_min": "BuPu",
    "snow_max": "BuPu",
    "rh_mean": "viridis",
    "wind_mean": "viridis",
    "wind_max": "viridis",
    "slr": "BuPu",
    "slr_min": "BuPu",
    "slr_max": "BuPu",
    "swe": "BuPu",
    "swe_min": "BuPu",
    "swe_max": "BuPu",
}
VARIABLE_CMAP_DEFAULT = "viridis"

# ---------------------------------------------------------------------------
# Time resolutions
# internal key → display label
# ---------------------------------------------------------------------------
TIME_RES_MAP: Dict[str, str] = {
    "monthly": "monthly",
    "weekly": "weekly",
    "daily": "daily",
    "six_hourly": "6-hourly",
    "half_hourly": "½-hourly",
}

TIME_RES_ORDER = ["monthly", "weekly", "daily", "6-hourly", "½-hourly"]

# ---------------------------------------------------------------------------
# Metrics (display form)
# internal key → display label
# ---------------------------------------------------------------------------
METRIC_MAP: Dict[str, str] = {
    "n": "n",
    "me": "ME",
    "mae": "MAE",
    "rmse": "RMSE",
    "rmse_std": "RMSE/std",
    "nse": "NSE",
    "kge": "KGE",
    "ccc": "CCC",
    "r": "r",
    "rmse_wet": "wetRMSE",
    "freq_bias": "freq",
    "pod": "POD",
    "far": "FAR",
    "ets": "ETS",
}

# Colormaps for metric heatmaps
# lower-is-better → viridis_r; higher-is-better → RdYlGn
METRIC_CMAPS: Dict[str, str] = {
    "rmse": "viridis_r",
    "mae": "viridis_r",
    "me": "RdBu_r",
    "rmse_std": "viridis_r",
    "rmse_wet": "viridis_r",
    "nse": "RdYlGn",
    "kge": "RdYlGn",
    "ccc": "RdYlGn",
    "r": "RdYlGn",
    "pod": "RdYlGn",
    "ets": "RdYlGn",
    "far": "viridis_r",
    "freq_bias": "RdBu_r",
}
METRIC_CMAP_DEFAULT = "viridis_r"

# ---------------------------------------------------------------------------
# Seasons and elevation bands
# ---------------------------------------------------------------------------
SEASONS: Dict[str, Tuple[int, ...]] = {
    "DJF": (12, 1, 2),
    "MAM": (3, 4, 5),
    "JJA": (6, 7, 8),
    "SON": (9, 10, 11),
}
SEASON_ORDER = ["DJF", "MAM", "JJA", "SON"]
SEASON_COLORS: Dict[str, str] = {
    "DJF": "#4C72B0",  # cool
    "MAM": "#55A868",  # green
    "JJA": "#C44E52",  # warm
    "SON": "#CCB974",  # autumn
}

ELEV_BINS = [0, 500, 1000, 1500, 2000, 10_000]
ELEV_LABELS = ["<500", "500-1000", "1000-1500", "1500-2000", ">2000"]
ELEV_COLORS: Dict[str, str] = {
    "<500": "#f7fbff",
    "500-1000": "#c6dbef",
    "1000-1500": "#6baed6",
    "1500-2000": "#2171b5",
    ">2000": "#08306b",
}

# ---------------------------------------------------------------------------
# Layout and text defaults
# ---------------------------------------------------------------------------
DPI = 160
MAP_DPI = 250
DOMAIN_LABEL = "Alpine Convention perimeter"
DATE_FORMAT = "%d.%m.%Y"
DATE_FORMAT_FILE = "%Y%m%d"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def method_label(key: str, full: bool = False) -> str:
    """Return display abbreviation (default) or full name for a method key."""
    entry = METHOD_MAP.get(key)
    if entry is None:
        return key
    return entry[1] if full else entry[0]


def method_color(key: str) -> str:
    """Return the canonical colour for a method (by internal key or display abbrev)."""
    if key in METHOD_COLORS:
        return METHOD_COLORS[key]
    entry = METHOD_MAP.get(key)
    if entry:
        return METHOD_COLORS.get(entry[0], "#333333")
    return "#333333"


def method_marker(key: str) -> str:
    """Return the canonical marker for a method (by internal key or display abbrev)."""
    if key in METHOD_MARKERS:
        return METHOD_MARKERS[key]
    entry = METHOD_MAP.get(key)
    if entry:
        return METHOD_MARKERS.get(entry[0], "o")
    return "o"


def variable_label(column: str, full: bool = False, with_unit: bool = False) -> str:
    """Return display abbreviation (default), full name, or name+unit for a column."""
    entry = VARIABLE_MAP.get(column)
    if entry is None:
        return column
    abbrev, name, unit = entry
    if full:
        text = name
    else:
        text = abbrev
    if with_unit and unit:
        text = f"{text} ({unit})"
    return text


def variable_unit(column: str) -> str:
    """Return the unit string for a column, or empty string."""
    entry = VARIABLE_MAP.get(column)
    return entry[2] if entry else ""


def variable_cmap(column: str) -> str:
    """Return the canonical colormap for a variable column."""
    return VARIABLE_CMAPS.get(column, VARIABLE_CMAP_DEFAULT)


def time_res_label(key: str) -> str:
    """Return the display label for a time-resolution key."""
    return TIME_RES_MAP.get(key, key)


def metric_label(key: str) -> str:
    """Return the display label for a metric key."""
    return METRIC_MAP.get(key, key.upper())


def metric_cmap(key: str) -> str:
    """Return the canonical colormap for a metric heatmap."""
    return METRIC_CMAPS.get(key, METRIC_CMAP_DEFAULT)


def figure_filename(
    method: str,
    variable: str,
    time_res: str,
    metric: str = "",
    ext: str = "png",
) -> str:
    """Build a canonical figure filename.

    Example: figure_filename("Kriging", "temp_mean", "daily", "rmse")
             → "RK_T_daily_RMSE.png"
    """
    m = method_label(method)
    v = variable_label(variable)
    t = time_res_label(time_res).replace("½", "half")  # safe for filenames
    parts = [m, v, t]
    if metric:
        parts.append(metric_label(metric))
    stem = "_".join(parts)
    return f"{stem}.{ext}"


# Convenience dicts for direct lookup (abbrev only)
METHOD_DISPLAY = {k: v[0] for k, v in METHOD_MAP.items()}
VARIABLE_DISPLAY = {k: v[0] for k, v in VARIABLE_MAP.items()}
TIME_RES_DISPLAY = dict(TIME_RES_MAP)
METRIC_DISPLAY = dict(METRIC_MAP)
