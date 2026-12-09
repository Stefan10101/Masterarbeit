#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
General station overview plots (all unique stations, not variable-specific).

Uses QC/stations_overview.csv as the source of truth and the COP30 DEM
for elevation differences. Map style matches overview_domain_map.py
(blackscale DEM, Alpine Convention perimeter, no inset).

Elevation classes (plots only): Valley < 1500 m (circle), Mountain >= 1500 m
(triangle). Stations drawn with white fill and thin black border. Alpine
perimeter in dark blue. Per-variable maps highlight held-out stations in
solid orange. Legends include station counts and correct markers.
"""

from __future__ import annotations

import logging
import sys
import tempfile
import urllib.request
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import yaml
from rasterio.enums import Resampling
from rasterio.warp import reproject

CODE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_DIR))

from paths import DATA_ROOT, get_dem_path, get_metadata_path, get_aggregated_data_path
from shared.splits.evaluation_sets import stations_inside_domain, holdout_path
from shared.plotting.labels import variable_label, DPI

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
ELEV_CUTOFF = 1500  # m; valley below, mountain at or above
ELEV_BINS = [
    ("Valley", 0, ELEV_CUTOFF),
    ("Mountain", ELEV_CUTOFF, 4500),
]
# Station style: white fill, thin black border
MAP_FILL = "white"
MAP_EDGE = "black"
MAP_EDGE_LW = 0.45
ELEV_MARKERS = {
    "Valley": "o",
    "Mountain": "^",
}
ELEV_HIST_BIN = 200

PLOT_DIR = DATA_ROOT / "Plots" / "Overview"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

OVERVIEW_CSV = get_metadata_path()
DEM_PATH = get_dem_path()
DEM_BG_PATH = DEM_PATH.with_name("COP30_mosaic_EPSG31287_unclipped.tif")
if not DEM_BG_PATH.exists():
    DEM_BG_PATH = DEM_PATH

PERIMETER_URL = (
    "https://services5.arcgis.com/qjjtr5pMpt3PDiiR/ArcGIS/rest/services/"
    "Alpine_Convention_Perimeter/FeatureServer/1/query?"
    "where=1%3D1&outFields=*&f=geojson"
)

# Single palette for now; swap once the temperature run has been reviewed.
PALETTES = {
    "black": {
        "primary": "#1a1a1a",
        "secondary": "#4a4a4a",
        "accent": "#c0392b",
        "line": "#000000",
        "fill": "#2c2c2c",
        "edge": "#000000",
    },
}
PAL = PALETTES["black"]  # default; main() loops over all

# Distinct but muted colours for the variable-count map.
VAR_COLORS = {
    1: "#8da0b5",
    2: "#5a7a9a",
    3: "#3d5a73",
    4: "#2c4558",
    5: "#1a2f3d",
}


PROVIDER_LABELS = {
    "DWD": "German Weather Service",
    "MeteoFrance": "MeteoFrance",
    "ZAMG": "Geosphere",
    "zamg": "Geosphere",
    "LWD": "Avalanche Service Tirol",
    "Meteosuisse": "MeteoSuisse",
    "MeteoSuisse": "MeteoSuisse",
    "ARSO": "Slovenian Environment Agency",
    "HydroT": "Hydrological Service Tirol",
    "HYDRO_TIROL": "Hydrological Service Tirol",
    "HydroVO": "Hydrological Service Vorarlberg",
    "HYDRO_VORARLBERG": "Hydrological Service Vorarlberg",
    "Suedtirol": "Autonomous Province South Tyrol",
    "Suedtriol": "Autonomous Province South Tyrol",
    "Meteonetwork": "MeteoNetwork",
    "meteonetwork": "MeteoNetwork",
    "SLF": "SLF",
    "slf": "SLF",
    "Meteohub": "MeteoHub",
    "meteohub": "MeteoHub",
}


def rename_provider(name: str) -> str | None:
    if not isinstance(name, str) or name.strip() == "" or name == "Unknown":
        return None
    return PROVIDER_LABELS.get(name, name)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def elev_class(h):
    if pd.isna(h):
        return None
    return "Valley" if h < ELEV_CUTOFF else "Mountain"


BUFFER_KM = 100


def filter_to_alpine_buffer(stations: pd.DataFrame, peri: gpd.GeoDataFrame) -> pd.DataFrame:
    """Keep stations inside the Alpine Convention polygon buffered by BUFFER_KM.
    Uses the shared stations_inside_domain (same definition as the data pool).
    """
    valid = stations.dropna(subset=["lat", "lon"]).copy()
    n_bad = len(stations) - len(valid)
    if valid.empty:
        return valid

    # Shared implementation (EPSG:31287 buffer of the true perimeter polygon)
    out = stations_inside_domain(valid, lon_col="lon", lat_col="lat", buffer_km=BUFFER_KM)

    # Store the buffer geometry for the redundant keep_inside_buffer check
    peri_m = peri.to_crs("EPSG:31287")
    buffered_m = peri_m.buffer(BUFFER_KM * 1000).union_all()
    global _BUFFER_GEOM
    _BUFFER_GEOM = buffered_m

    minx, miny, maxx, maxy = peri.total_bounds
    logger.info(
        f"Alpine perimeter bounds: lon {minx:.2f}–{maxx:.2f}, lat {miny:.2f}–{maxy:.2f}"
    )
    logger.info(
        f"Domain filter (polygon + {BUFFER_KM} km): kept {len(out)} / {len(stations)} "
        f"(dropped {len(valid) - len(out)} outside, {n_bad} missing coords)"
    )
    if len(out) < len(valid):
        dropped = valid.loc[~valid["station_name"].isin(out["station_name"]), "station_name"].head(8).tolist()
        logger.info(f"  example dropped: {dropped}")
    if len(out) == len(valid) and len(valid) > 50:
        logger.warning("Filter kept every station — check that the perimeter loaded correctly")
    return out


MAP_PAD = 0.2  # degrees beyond the furthest station
FIXED_MAP_EXTENT = None  # set once after the domain filter
_BUFFER_GEOM = None


def map_extent_from_perimeter(peri: gpd.GeoDataFrame, buffer_km: float = 100.0, pad_deg: float = 0.35):
    """Alpine Convention + buffer, plus a small degree pad. Same for every map."""
    peri_m = peri.to_crs("EPSG:31287")
    buffered = peri_m.buffer(buffer_km * 1000).union_all()
    buf_wgs = gpd.GeoDataFrame(geometry=[buffered], crs="EPSG:31287").to_crs("EPSG:4326")
    minx, miny, maxx, maxy = buf_wgs.total_bounds
    extent = (minx - pad_deg, maxx + pad_deg, miny - pad_deg, maxy + pad_deg)
    logger.info(
        f"Fixed map extent: lon {extent[0]:.2f}–{extent[1]:.2f}, "
        f"lat {extent[2]:.2f}–{extent[3]:.2f} (buffer {buffer_km} km + pad {pad_deg}°)"
    )
    return extent


def map_extent_from_stations(stations: pd.DataFrame, pad=MAP_PAD):
    """Fixed rectangle: furthest station in each direction plus MAP_PAD degrees."""
    lon = stations["lon"].dropna()
    lat = stations["lat"].dropna()
    extent = (float(lon.min()) - pad, float(lon.max()) + pad,
              float(lat.min()) - pad, float(lat.max()) + pad)
    logger.info(
        f"Fixed map extent: lon {extent[0]:.2f}–{extent[1]:.2f}, "
        f"lat {extent[2]:.2f}–{extent[3]:.2f} (pad {pad}°)"
    )
    return extent


def load_all_stations() -> pd.DataFrame:
    df = pd.read_csv(OVERVIEW_CSV)
    df["n_variables"] = df["variables"].fillna("").apply(
        lambda s: len([v for v in s.split(",") if v.strip()])
    )
    df["elev_class"] = df["hoehe"].apply(elev_class)
    logger.info(f"Loaded {len(df)} stations from {OVERVIEW_CSV.name}")
    return df


def sample_dem_at_points(lats, lons) -> np.ndarray:
    if not DEM_PATH.exists():
        logger.warning(f"DEM not found: {DEM_PATH}")
        return np.full(len(lats), np.nan)
    from pyproj import Transformer
    with rasterio.open(DEM_BG_PATH) as src:
        transformer = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
        xs, ys = transformer.transform(lons, lats)
        samples = list(src.sample(list(zip(xs, ys))))
        vals = np.array([s[0] if s is not None else np.nan for s in samples], dtype=float)
        nodata = src.nodata if src.nodata is not None else -9999
        vals = np.where((vals == nodata) | (vals < -200), np.nan, vals)
    return vals


def load_alpine_perimeter() -> gpd.GeoDataFrame:
    with tempfile.NamedTemporaryFile(suffix=".geojson", delete=False) as tmp:
        urllib.request.urlretrieve(PERIMETER_URL, tmp.name)
        gdf = gpd.read_file(tmp.name)
    return gdf.to_crs("EPSG:4326")


def load_dem_background(extent, target_res=0.0018):
    lon_min, lat_min, lon_max, lat_max = extent
    pad = 0.12
    bounds = (lon_min - pad, lat_min - pad, lon_max + pad, lat_max + pad)
    with rasterio.open(DEM_BG_PATH) as src:
        width = max(900, min(int((bounds[2] - bounds[0]) / target_res), 4800))
        height = max(700, min(int((bounds[3] - bounds[1]) / target_res), 3800))
        transform = rasterio.transform.from_bounds(
            bounds[0], bounds[1], bounds[2], bounds[3], width, height
        )
        arr = np.full((height, width), np.nan, dtype=np.float32)
        src_nodata = src.nodata if src.nodata is not None else 0
        reproject(
            source=rasterio.band(src, 1),
            destination=arr,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=transform,
            dst_crs="EPSG:4326",
            resampling=Resampling.nearest,
            src_nodata=src_nodata,
            dst_nodata=np.nan,
        )
    arr = np.where(np.isnan(arr) | (arr < -200), np.nan, arr)
    return arr, (bounds[0], bounds[2], bounds[1], bounds[3])


def style_axes(ax):
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("black")
        spine.set_linewidth(0.8)
    ax.grid(True, alpha=0.25, linewidth=0.4, color="0.7")
    ax.tick_params(labelsize=8)


def fine_counts(values, bin_width, align="left"):
    """Fixed-width histogram. Points sit on a bin edge, not the centre.
    align='left':  bin [n, n+w) is plotted at n   (0 °C bin on the 0 line)
    align='right': bin (n-w, n] is plotted at n   (400–500 m bin on the 500 line)
    """
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 5:
        return None, None
    lo = np.floor(values.min() / bin_width) * bin_width
    hi = np.ceil(values.max() / bin_width) * bin_width
    if hi <= lo:
        hi = lo + bin_width
    edges = np.arange(lo, hi + bin_width * 0.5, bin_width)
    counts, edges = np.histogram(values, bins=edges)
    if align == "right":
        x = edges[1:]
    else:
        x = edges[:-1]
    return x, counts.astype(float)


def save(fig, path):
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    logger.info(f"Saved {path.name}")


def _base_map(ax, peri, main_extent):
    """Shared blackscale background used by both maps."""
    ax.set_extent(main_extent, crs=ccrs.PlateCarree())
    mean_lat = (main_extent[2] + main_extent[3]) / 2
    ax.set_aspect(1.0 / np.cos(np.radians(mean_lat)))
    ax.set_facecolor("#f5f5f5")
    if DEM_BG_PATH.exists():
        dem, dem_extent = load_dem_background(main_extent)
        ax.imshow(
            dem, origin="upper", extent=dem_extent,
            cmap="gray_r", vmin=0, vmax=3200,
            transform=ccrs.PlateCarree(), zorder=1, interpolation="nearest",
        )
    # Domain = perimeter + 100 km buffer (light) and the perimeter itself (dark)
    peri_m = peri.to_crs("EPSG:31287")
    buf = peri_m.buffer(BUFFER_KM * 1000).union_all()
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
    gl = ax.gridlines(draw_labels=True, linewidth=0.3, color="0.5", alpha=0.45, linestyle="-",
                      xlocs=np.arange(4, 18, 2), ylocs=np.arange(43, 50, 1))
    gl.top_labels = False
    gl.right_labels = False
    gl.xlabel_style = {"size": 7}
    gl.ylabel_style = {"size": 7}
    ax.annotate("N", xy=(0.965, 0.94), xytext=(0.965, 0.88),
                xycoords="axes fraction", textcoords="axes fraction",
                ha="center", va="center", fontsize=9, fontweight="bold",
                arrowprops=dict(arrowstyle="-|>", color="black", lw=1.15), zorder=8)
    scale_lon = main_extent[0] + 0.5
    scale_lat = main_extent[2] + 0.28
    ax.plot([scale_lon, scale_lon + 1.2], [scale_lat, scale_lat],
            color="black", linewidth=1.4, transform=ccrs.PlateCarree(), zorder=7)
    ax.text(scale_lon + 0.6, scale_lat + 0.1, "100 km", ha="center", fontsize=7,
            transform=ccrs.PlateCarree(), zorder=7)



def keep_inside_buffer(stations: pd.DataFrame) -> pd.DataFrame:
    """Drop any station that is not inside the stored Alpine buffer."""
    if _BUFFER_GEOM is None or stations.empty:
        return stations
    gdf = gpd.GeoDataFrame(
        stations,
        geometry=gpd.points_from_xy(stations["lon"], stations["lat"]),
        crs="EPSG:4326",
    ).to_crs("EPSG:31287")
    inside = gdf.intersects(_BUFFER_GEOM)
    return stations.loc[inside.to_numpy()].copy()


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def plot_station_map(stations: pd.DataFrame):
    stations = keep_inside_buffer(stations)
    peri = load_alpine_perimeter()
    main_extent = FIXED_MAP_EXTENT

    fig = plt.figure(figsize=(12.0, 8.0))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], projection=ccrs.PlateCarree())
    _base_map(ax, peri, main_extent)

    logger.info(f"Station map plotting {len(stations)} filtered stations")
    handles = []
    for name, lo, hi in ELEV_BINS:
        sub = stations[stations["elev_class"] == name]
        if sub.empty:
            continue
        n = len(sub)
        ax.scatter(
            sub["lon"], sub["lat"],
            marker=ELEV_MARKERS[name], s=14, c=MAP_FILL,
            edgecolors=MAP_EDGE, linewidths=MAP_EDGE_LW,
            transform=ccrs.PlateCarree(), zorder=6,
        )
        label = f"{name} (<{ELEV_CUTOFF} m)" if name == "Valley" else f"{name} (≥{ELEV_CUTOFF} m)"
        handles.append(plt.Line2D(
            [0], [0], marker=ELEV_MARKERS[name], color="w",
            markerfacecolor=MAP_FILL, markeredgecolor=MAP_EDGE, markeredgewidth=MAP_EDGE_LW,
            markersize=7, label=f"{label} (n={n})",
        ))
    ax.legend(handles=handles, loc="lower right", frameon=True, framealpha=0.9,
              fontsize=8, title="Station elevation", title_fontsize=8)
    save(fig, PLOT_DIR / "01_all_stations_map.png")


def plot_network_counts(stations: pd.DataFrame):
    labels = stations["network_provider"].map(rename_provider)
    counts = labels.dropna().value_counts().sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(7, max(4, 0.35 * len(counts))))
    ax.barh(counts.index, counts.values, color=PAL["fill"], edgecolor=PAL["edge"], linewidth=0.4)
    ax.set_xlabel("Number of stations")
    for i, v in enumerate(counts.values):
        ax.text(v + max(counts.values) * 0.01, i, str(v), va="center", fontsize=7, color=PAL["line"])
    ax.legend([plt.Rectangle((0, 0), 1, 1, facecolor=PAL["fill"], edgecolor=PAL["edge"])],
              ["Stations"], frameon=False, fontsize=8)
    style_axes(ax)
    save(fig, PLOT_DIR / "02_stations_per_network.png")


def plot_variables_per_station(stations: pd.DataFrame):
    """Stacked bar: percentage of each network's stations by number of variables measured."""
    df = stations.copy()
    df["provider_label"] = df["network_provider"].map(rename_provider)
    df = df.dropna(subset=["provider_label"])
    ct = pd.crosstab(df["provider_label"], df["n_variables"])
    ct = ct.reindex(columns=sorted(ct.columns))
    # Normalize each provider to 100% so absolute station counts do not skew the view
    ct_pct = ct.div(ct.sum(axis=1), axis=0) * 100
    providers = list(ct_pct.index)
    n_vars_levels = list(ct_pct.columns)
    # Muted sequential palette for variable counts
    cmap = plt.cm.Blues(np.linspace(0.35, 0.9, max(len(n_vars_levels), 1)))
    fig, ax = plt.subplots(figsize=(8, max(4, 0.4 * len(providers))))
    bottom = np.zeros(len(providers))
    y = np.arange(len(providers))
    for i, nv in enumerate(n_vars_levels):
        vals = ct_pct[nv].values.astype(float)
        ax.barh(y, vals, left=bottom, color=cmap[i], edgecolor="white", linewidth=0.3,
                label=f"{int(nv)} variable{'s' if nv != 1 else ''}")
        bottom += vals
    ax.set_yticks(y)
    ax.set_yticklabels(providers)
    ax.set_xlabel("Share of stations (%)")
    ax.set_xlim(0, 100)
    ax.legend(frameon=True, framealpha=0.92, fontsize=6, loc="lower right",
              title="Variables measured", title_fontsize=6.5, borderpad=0.3,
              labelspacing=0.25, handlelength=1.0, handletextpad=0.4)
    style_axes(ax)
    save(fig, PLOT_DIR / "03a_variables_per_station_stacked.png")

    # Per-variable maps are produced separately (see plot_per_variable_maps)


def plot_variables_pie(stations: pd.DataFrame):
    """Donut: proportion of stations by number of the five overview variables measured.
    Matches the style of the cold-season overlap pie (center total, outer labels).
    """
    df = keep_inside_buffer(stations).copy()
    if df.empty:
        return
    # Count only the five overview variables (ignore anything else in the list)
    def count_overview(cell) -> int:
        if pd.isna(cell):
            return 0
        parts = {p.strip() for p in str(cell).split(",") if p.strip()}
        return sum(1 for v in VARIABLES if v in parts)
    df["n_overview"] = df["variables"].map(count_overview)
    counts = df["n_overview"].value_counts().sort_index()
    # Keep only 1..5 (drop zeros)
    counts = counts.reindex(range(1, 6), fill_value=0)
    counts = counts[counts > 0]
    if counts.empty:
        logger.info("No stations with overview variables — skipping pie")
        return

    total = int(counts.sum())
    sizes = counts.values
    labels = [f"{int(n)} var{'s' if n != 1 else ''}\n({int(c)} stations)"
              for n, c in zip(counts.index, counts.values)]
    colors = [PIE_COLORS[(int(n) - 1) % len(PIE_COLORS)] for n in counts.index]

    fig, ax = plt.subplots(figsize=(8.5, 8.5))
    wedges, texts = ax.pie(
        sizes,
        labels=labels,
        colors=colors,
        startangle=90,
        wedgeprops=dict(width=0.45, edgecolor="white", linewidth=2),
        textprops=dict(fontsize=9),
    )
    # Center label
    ax.text(0, 0.08, f"{total}", ha="center", va="center",
            fontsize=28, fontweight="bold", color="#1a1a1a")
    ax.text(0, -0.12, "Unique Stations\n(by location)", ha="center", va="center",
            fontsize=10, color="#555555")
    ax.set_title(
        "Proportion of Stations by Number of Variables Measured\n"
        f"(5 variables: {variable_label('precip_sum')}, {variable_label('snow_mean')}, "
        f"{variable_label('rh_mean')}, {variable_label('temp_mean')}, {variable_label('wind_mean')})",
        fontsize=12, pad=18,
    )
    save(fig, PLOT_DIR / "03c_variables_pie.png")
    logger.info(f"Variable-count pie: {total} stations across {len(counts)} bins")


# Overview names used in stations_overview.csv "variables" column
VARIABLES = [
    "temperature",
    "precipitation",
    "wind_speed",
    "relative_humidity",
    "snow_height",
]
# Extra maps whose station set comes from the monthly aggregate (not listed in the overview CSV)
AGGREGATE_VARS = [
    "slr",
    "swe",
]
VAR_SHORT = {
    "temperature": "temp",
    "precipitation": "precip",
    "wind_speed": "wind",
    "relative_humidity": "rh",
    "snow_height": "snow",
    "slr": "slr",
    "swe": "swe",
}
# Parent column name whose hold-out file represents the overview variable
OVERVIEW_TO_PARENT = {
    "temperature": "temp_mean",
    "precipitation": "precip_sum",
    "wind_speed": "wind_mean",
    "relative_humidity": "rh_mean",
    "snow_height": "snow_mean",
    "slr": "slr",
    "swe": "swe",
}
HOLDOUT_COLOR = "#e67e22"  # solid orange for held-out stations

# Donut colours for the variable-count pie (1..5)
PIE_COLORS = ["#e74c3c", "#f39c12", "#27ae60", "#2980b9", "#8e44ad"]


def _stations_for_variable(stations: pd.DataFrame, overview_name: str) -> pd.DataFrame:
    """Stations whose variables list contains the overview name."""
    def has_var(cell) -> bool:
        if pd.isna(cell):
            return False
        return overview_name in [p.strip() for p in str(cell).split(",")]
    mask = stations["variables"].map(has_var)
    return stations.loc[mask].copy()


def _load_holdout_names(overview_name: str) -> set:
    """Load held-out station names for the variable; empty set if file missing.
    Uses the parent column's hold-out file (temp_mean for temperature, etc.).
    """
    code_name = OVERVIEW_TO_PARENT.get(overview_name, overview_name)
    path = holdout_path(code_name)
    if not path.exists():
        # Fall back to overview-named or legacy global file
        splits_dir = CODE_DIR / "shared" / "splits"
        path = splits_dir / f"holdout_stations_{overview_name}.yaml"
        if not path.exists():
            path = splits_dir / "holdout_stations.yaml"
            if not path.exists():
                logger.warning(f"No holdout file for {overview_name} (tried {code_name})")
                return set()
    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        return set(raw.get("held_out", []))
    except Exception as exc:
        logger.warning(f"Could not load holdout for {overview_name}: {exc}")
        return set()


def _stations_for_aggregate_var(stations: pd.DataFrame, code_name: str) -> pd.DataFrame:
    """Stations with at least one non-null value of code_name in the monthly aggregate."""
    agg_path = get_aggregated_data_path("Source", "monthly")
    if not agg_path.exists():
        logger.warning(f"Monthly aggregate not found: {agg_path} — skipping {code_name}")
        return stations.iloc[0:0].copy()
    agg = pd.read_parquet(agg_path, columns=["station_name", code_name])
    if code_name not in agg.columns:
        logger.warning(f"Column {code_name} missing in monthly aggregate — skipping")
        return stations.iloc[0:0].copy()
    have = set(agg.loc[agg[code_name].notna(), "station_name"].astype(str).str.strip())
    mask = stations["station_name"].astype(str).str.strip().isin(have)
    return stations.loc[mask].copy()


def _draw_variable_map(sub: pd.DataFrame, overview_name: str, peri, main_extent):
    """Draw one 03b map for a station subset (hold-outs already flagged)."""
    if sub.empty:
        logger.info(f"No stations for {overview_name}")
        return
    fig = plt.figure(figsize=(12.0, 8.0))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], projection=ccrs.PlateCarree())
    _base_map(ax, peri, main_extent)

    handles = []
    # Non-holdout first (background)
    for name in ("Valley", "Mountain"):
        m = (sub["elev_class"] == name) & (~sub["is_holdout"])
        part = sub.loc[m]
        if part.empty:
            continue
        n = len(part)
        ax.scatter(
            part["lon"], part["lat"],
            marker=ELEV_MARKERS[name], s=14, c=MAP_FILL,
            edgecolors=MAP_EDGE, linewidths=MAP_EDGE_LW,
            transform=ccrs.PlateCarree(), zorder=6,
        )
        label = f"{name} (<{ELEV_CUTOFF} m)" if name == "Valley" else f"{name} (≥{ELEV_CUTOFF} m)"
        handles.append(plt.Line2D(
            [0], [0], marker=ELEV_MARKERS[name], color="w",
            markerfacecolor=MAP_FILL, markeredgecolor=MAP_EDGE, markeredgewidth=MAP_EDGE_LW,
            markersize=7, label=f"{label} (n={n})",
        ))
    # Hold-out on top
    for name in ("Valley", "Mountain"):
        m = (sub["elev_class"] == name) & sub["is_holdout"]
        part = sub.loc[m]
        if part.empty:
            continue
        n = len(part)
        ax.scatter(
            part["lon"], part["lat"],
            marker=ELEV_MARKERS[name], s=16, c=HOLDOUT_COLOR,
            edgecolors="white", linewidths=0.35,
            transform=ccrs.PlateCarree(), zorder=7,
        )
        label = f"Held-out {name} (n={n})"
        handles.append(plt.Line2D(
            [0], [0], marker=ELEV_MARKERS[name], color="w",
            markerfacecolor=HOLDOUT_COLOR, markeredgecolor="white", markeredgewidth=0.35,
            markersize=7, label=label,
        ))
    ax.legend(handles=handles, loc="lower right", frameon=True, framealpha=0.9,
              fontsize=8, title=overview_name.replace("_", " ").title(), title_fontsize=8)
    short = VAR_SHORT[overview_name]
    save(fig, PLOT_DIR / f"03b_{short}_stations_map.png")
    logger.info(
        f"{overview_name}: {len(sub)} stations, {int(sub['is_holdout'].sum())} held out"
    )


def plot_per_variable_maps(stations: pd.DataFrame):
    """One map per variable: stations that measure it, held-out coloured distinctly.
    Markers follow the valley/mountain classification (circle / triangle).
    Overview variables use the stations_overview.csv list; slr and swe use the
    monthly aggregate (stations with at least one non-null value).
    """
    peri = load_alpine_perimeter()
    main_extent = FIXED_MAP_EXTENT
    stations = keep_inside_buffer(stations)

    for overview_name in VARIABLES:
        sub = _stations_for_variable(stations, overview_name)
        holdout = _load_holdout_names(overview_name)
        sub["is_holdout"] = sub["station_name"].isin(holdout)
        _draw_variable_map(sub, overview_name, peri, main_extent)

    for code_name in AGGREGATE_VARS:
        sub = _stations_for_aggregate_var(stations, code_name)
        holdout = _load_holdout_names(code_name)
        sub["is_holdout"] = sub["station_name"].isin(holdout)
        _draw_variable_map(sub, code_name, peri, main_extent)


def plot_elevation_hist(stations: pd.DataFrame):
    h = stations["hoehe"].dropna().values
    if len(h) == 0:
        return
    bins = np.arange(0, np.nanmax(h) + ELEV_HIST_BIN, ELEV_HIST_BIN)
    counts, edges = np.histogram(h, bins=bins)
    pct = counts / counts.sum() * 100
    centers = edges[:-1] + ELEV_HIST_BIN / 2

    fig, ax = plt.subplots(figsize=(8, 5))
    x, y = fine_counts(h, bin_width=100, align='right')
    if x is not None:
        ax.plot(x, y, color=PAL["primary"], linewidth=1.1, marker="o", markersize=3.0, markerfacecolor=PAL["primary"], markeredgecolor="white", markeredgewidth=0.3, label="Stations")
    ax.set_xlabel("Elevation (m)")
    ax.set_ylabel("Number of stations")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    style_axes(ax)
    save(fig, PLOT_DIR / "04_elevation_distribution.png")


def plot_elev_diff(stations: pd.DataFrame):
    valid = stations.dropna(subset=["lat", "lon", "hoehe"])
    if valid.empty:
        return
    dem_elev = sample_dem_at_points(valid["lat"].values, valid["lon"].values)
    diff = valid["hoehe"].values - dem_elev
    diff = diff[np.isfinite(diff)]
    if len(diff) == 0:
        logger.warning("No valid DEM samples")
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    x, y = fine_counts(diff, bin_width=5, align='right')
    if x is not None:
        ax.plot(x, y, color=PAL["primary"], linewidth=1.1, marker="o", markersize=3.0, markerfacecolor=PAL["primary"], markeredgecolor="white", markeredgewidth=0.3)
    ax.axvline(0, color=PAL["line"], linestyle="-", linewidth=0.8, label="Zero")
    ax.axvline(np.median(diff), color=PAL["accent"], linestyle="--", linewidth=1.2,
               label=f"Median {np.median(diff):.0f} m")
    ax.set_xlabel("Metadata elevation − DEM elevation (m)")
    ax.set_ylabel("Number of stations")
    ax.set_xlim(-100, 100)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    style_axes(ax)
    save(fig, PLOT_DIR / "05_elevation_difference.png")


# Columns for the density pairs plot (all parent variables, daily aggregate)
PAIR_COLS = [
    ("temp_mean", variable_label("temp_mean", with_unit=True)),
    ("rh_mean", variable_label("rh_mean", with_unit=True)),
    ("precip_sum", variable_label("precip_sum", with_unit=True)),
    ("snow_mean", variable_label("snow_mean", with_unit=True)),
    ("wind_mean", variable_label("wind_mean", with_unit=True)),
    ("slr", variable_label("slr", with_unit=True)),
    ("swe", variable_label("swe", with_unit=True)),
]


def plot_pairs(stations: pd.DataFrame, resolution: str = "daily"):
    """Pairs plot of all parent variables.
    Diagonal: histogram. Lower: log-scaled hexbin (full data). Upper: Spearman ρ.
    Log colour scale keeps the dense core visible when a variable is zero-inflated.
    """
    from matplotlib.colors import LogNorm

    path = get_aggregated_data_path("Source", resolution)
    if not path.exists():
        logger.warning(f"Aggregate not found ({resolution}): {path} — skipping pairs plot")
        return
    cols = [c for c, _ in PAIR_COLS]
    labels = [lab for _, lab in PAIR_COLS]
    need = ["station_name", *cols]
    df = pd.read_parquet(path, columns=need)
    keep = set(stations["station_name"].astype(str).str.strip())
    df = df[df["station_name"].astype(str).str.strip().isin(keep)]
    finite = df[cols].notna().sum(axis=1)
    df = df.loc[finite >= 2, cols]
    n_obs = len(df)
    if n_obs == 0:
        logger.warning("No paired observations — skipping pairs plot")
        return
    logger.info(f"Pairs plot: {n_obs:,} observations from {resolution} aggregate")

    # Spearman on pairwise-complete observations (robust to skew and zeros)
    spearman = df.corr(method="spearman")

    n = len(cols)
    fig, axes = plt.subplots(n, n, figsize=(13, 13))
    for i in range(n):
        for j in range(n):
            ax = axes[i, j]
            x = df[cols[j]].to_numpy(dtype=float)
            if i == j:
                mask = np.isfinite(x)
                if mask.any():
                    ax.hist(x[mask], bins=50, color="#4c78a8", edgecolor="none", density=True)
                ax.set_yticks([])
            elif i > j:
                y = df[cols[i]].to_numpy(dtype=float)
                mask = np.isfinite(x) & np.isfinite(y)
                if mask.sum() >= 10:
                    ax.hexbin(
                        x[mask], y[mask],
                        gridsize=35, cmap="Blues", mincnt=1, linewidths=0,
                        norm=LogNorm(),
                    )
            else:
                rho = spearman.iloc[i, j]
                ax.axis("off")
                if np.isfinite(rho):
                    ax.text(
                        0.5, 0.5, f"{rho:.2f}",
                        ha="center", va="center", fontsize=11,
                        transform=ax.transAxes,
                        color="#1a1a1a" if abs(rho) >= 0.3 else "#888888",
                    )
                continue
            if i == n - 1:
                ax.set_xlabel(labels[j], fontsize=8)
            else:
                ax.set_xticklabels([])
            if j == 0 and i != j:
                ax.set_ylabel(labels[i], fontsize=8)
            elif j != 0:
                ax.set_yticklabels([])
            ax.tick_params(labelsize=6)
    fig.suptitle(
        f"Pairs Plot – {n_obs/1e6:.2f} Million Observations (2020–2025)\n"
        "Lower: log-density hexbin · Diagonal: histogram · Upper: Spearman ρ",
        fontsize=11, y=0.99,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, PLOT_DIR / "06_pairs.png")


def main():
    global PAL, PLOT_DIR
    stations = load_all_stations()
    if stations.empty:
        logger.error("No stations in stations_overview.csv")
        return
    peri = load_alpine_perimeter()
    stations = filter_to_alpine_buffer(stations, peri)
    logger.info(f"Overview analysis uses {len(stations)} stations inside the buffer")
    if stations.empty:
        logger.error("No stations inside the Alpine buffer")
        return
    global FIXED_MAP_EXTENT
    FIXED_MAP_EXTENT = map_extent_from_perimeter(peri, buffer_km=BUFFER_KM, pad_deg=0.35)

    for name, pal in PALETTES.items():
        PAL = pal
        out = PLOT_DIR / f"palette_{name}"
        out.mkdir(parents=True, exist_ok=True)
        orig = PLOT_DIR
        PLOT_DIR = out
        logger.info(f"=== Palette: {name} ===")
        plot_station_map(stations)
        plot_network_counts(stations)
        plot_variables_per_station(stations)
        plot_variables_pie(stations)
        plot_per_variable_maps(stations)
        plot_elevation_hist(stations)
        plot_elev_diff(stations)
        PLOT_DIR = orig
    # Pairs plot is independent of the palette; write once
    plot_pairs(stations, resolution="daily")
    logger.info(f"Done. Figures under {PLOT_DIR}")


if __name__ == "__main__":
    main()
