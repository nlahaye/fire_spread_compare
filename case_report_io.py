"""Input/output helpers for automated case reports.

This module loads the three kinds of input a case report needs and puts them
on one analysis grid:

* Pyretechnics / EIS-portal simulation decks
  (``<model_dir>/<field>/<field>_<pct>_<hhh>.tif`` and
  ``time-of-arrival_<pct>.tif``),
* fire-front observations (FEDS GeoParquet, FEDS from the VEDA features API,
  SAFD or any other vector / raster product with a time attribute),
* reference RGB imagery (local GeoTIFFs or NASA GIBS WMS layers).

All geometry is returned in the analysis-grid CRS and all times are
timezone-aware UTC ``pandas.Timestamp`` objects.
"""
from __future__ import annotations

import copy
import glob
import json
import logging
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.enums import Resampling
from rasterio.features import rasterize, shapes
from rasterio.transform import from_origin
from rasterio.warp import reproject, transform_bounds
from shapely.geometry import Point, box, mapping, shape
from shapely.ops import unary_union

LOG = logging.getLogger("case_report")

TOA_FIELD = "time-of-arrival"

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

DEFAULT_CONFIG: dict[str, Any] = {
    "case_name": "case",
    "output_dir": "case_reports",
    "simulation": {
        "model_dir": None,
        "submit_json": None,
        "start_time_utc": None,
        "hour_index_origin": 1,          # _001 == simulation start + 0 h
        "fields": ["hours-since-burned", "flame-length", "spread-rate", "crown-fire"],
        "percentiles": None,             # None -> everything discovered
        "primary_percentile": 50,
        "envelope_percentiles": None,    # [lo, hi]; None -> min/max of percentiles
        "burned_source": "auto",         # auto | toa | field:<name>
        "burned_threshold": 0.0,
        "front_source": "auto",          # auto | toa_window | boundary | field:<name>
        "front_threshold": 0.0,
        "front_window_hours": 1.0,
        "display_field": "flame-length",
        "toa_zero_is_unburned": "auto",  # auto | true | false
        "toa_max_valid_hours": 1.0e5,
        "toa_units": "hours",            # hours | minutes | seconds (ELMFIRE native TOA is seconds)
        "toa_offset_hours": 0.0,
        "field_map": {},                 # rename model-specific field names, e.g. {flin: fireline-intensity}
        "name": "Pyretechnics",
        "file_regex": r"^(?P<field>.+?)_(?P<pct>\d+)_(?P<tag>\d{3})\.tif$",
        "toa_regex": r"^time-of-arrival_(?P<pct>\d+)(?:_(?P<tag>\d{3}))?\.tif$",
    },
    "grid": {
        "crs": "auto_utm",               # auto_utm | EPSG code
        "resolution_m": 120.0,           # used for projected CRS
        "resolution_deg": 0.0027,        # used if crs is geographic
        "extent": "auto",                # auto | sim_span | [minlon, minlat, maxlon, maxlat]
        "pad_frac": 0.15,
        "min_size_km": 8.0,
    },
    "observations": [],
    "models": [],                        # extra models for intercomparison (ELMFIRE, CAWFE, ...)
    "intercomparison": {
        "enabled": True,
        "time_tolerance_hours": 0.5,     # model outputs closer than this are treated as simultaneous
        "pairing": "same_percentile",    # same_percentile | primary_only
        "fields": ["flame-length", "spread-rate"],
        "animation": True,
    },
    "matching": {
        "tolerance_hours": 1.0,
        "include_outside_window": False,
    },
    "metrics": {
        "front_tolerance_km": 1.0,
        "growth_metrics": True,
        "write_agreement_rasters": True,
    },
    "reference_rgb": {
        "enabled": True,
        "sources": [],
        "max_age_hours": 30.0,
        "cache_dir": None,
    },
    "animation": {
        "enabled": True,
        "frame_step_hours": 1,
        "fps": 1,                       # frames per second (fractional OK, e.g. 0.5 = 2 s per frame)
        "end_pause_s": 1.5,             # extra hold on the last GIF frame before it loops
        "formats": ["gif", "mp4"],
        "dpi": 110,
        "obs_max_age_hours": 12.0,
        "show_field_panel": True,
    },
}


def deep_merge(base: dict, override: dict | None) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_case_config(conf: dict) -> dict:
    cfg = deep_merge(DEFAULT_CONFIG, conf)
    if not cfg["simulation"].get("model_dir"):
        raise ValueError("simulation.model_dir is required")
    return cfg


# --------------------------------------------------------------------------
# Time helpers
# --------------------------------------------------------------------------

def to_utc(ts) -> pd.Timestamp:
    t = pd.Timestamp(ts)
    if t.tzinfo is None:
        return t.tz_localize("UTC")
    return t.tz_convert("UTC")


def fmt_time(ts: pd.Timestamp | None) -> str:
    if ts is None or pd.isna(ts):
        return ""
    return to_utc(ts).strftime("%Y-%m-%dT%H:%MZ")


def parse_time_from_name(name: str, regex: str, fmt: str | None) -> pd.Timestamp | None:
    m = re.search(regex, name)
    if not m:
        return None
    s = m.group(1)
    try:
        if fmt:
            return to_utc(pd.Timestamp(pd.to_datetime(s, format=fmt)))
        return to_utc(pd.Timestamp(s))
    except Exception:  # noqa: BLE001
        return None


def apply_time_mode(times: pd.Series, mode: str, lon: float | None, offset_hours: float = 0.0) -> pd.Series:
    """Convert a column of observation times to UTC.

    mode = "utc"          naive values are UTC (the repository's FEDS convention:
                          FEDS ``t`` is used directly as the simulation start epoch).
    mode = "local_solar"  naive values are local solar time; UTC = t - lon / 15 h.
    ``offset_hours`` is added afterwards for any remaining fixed shift.
    """
    t = pd.to_datetime(times)
    if getattr(t.dt, "tz", None) is None:
        t = t.dt.tz_localize("UTC")
    else:
        t = t.dt.tz_convert("UTC")
    if mode == "local_solar":
        if lon is None:
            raise ValueError("local_solar time mode needs a longitude")
        t = t - pd.to_timedelta(lon / 15.0, unit="h")
    elif mode != "utc":
        raise ValueError(f"unknown time_mode {mode!r}")
    if offset_hours:
        t = t + pd.to_timedelta(offset_hours, unit="h")
    return t


# --------------------------------------------------------------------------
# Simulation deck
# --------------------------------------------------------------------------

def load_submit_json(path: str | os.PathLike | None) -> dict:
    if not path:
        return {}
    with open(path) as f:
        d = json.load(f)
    args = d.get("arguments", d)
    span = args.get("pyrc_simulation_span", {})
    ign = args.get("pyrc_ignition", {})
    params = args.get("pyrc_sim_params", {})
    out = {
        "fire_name": args.get("pyrc_fire_name"),
        "start_epoch_s": span.get("pyrc_simspan_start_epoch_s", ign.get("pyrc_ignition_epoch_s")),
        "center_lon": span.get("pyrc_simspan_center_lon", ign.get("pyrc_ignition_lon")),
        "center_lat": span.get("pyrc_simspan_center_lat", ign.get("pyrc_ignition_lat")),
        "buffer_km": {
            "south": span.get("pyrc_simspan_buffer_south_km"),
            "north": span.get("pyrc_simspan_buffer_north_km"),
            "west": span.get("pyrc_simspan_buffer_west_km"),
            "east": span.get("pyrc_simspan_buffer_east_km"),
        },
        "span_hours": span.get("pyrc_simspan_num_hours"),
        "runtime_hours": params.get("pyrc_sim_runtime_hr"),
        "n_ensemble": params.get("pyrc_sim_num_ensemble_members"),
        "ignition_lon": ign.get("pyrc_ignition_lon"),
        "ignition_lat": ign.get("pyrc_ignition_lat"),
    }
    return out


@dataclass
class SimDeck:
    """Index of Pyretechnics output rasters for one simulation."""

    model_dir: Path
    start_time: pd.Timestamp
    hour_origin: int
    hourly: dict[str, dict[int, dict[str, Path]]] = field(default_factory=dict)   # field -> pct -> tag -> path
    toa: dict[int, Path] = field(default_factory=dict)                            # pct -> path
    meta: dict = field(default_factory=dict)

    @property
    def fields(self) -> list[str]:
        return sorted(self.hourly)

    @property
    def percentiles(self) -> list[int]:
        pcts = set(self.toa)
        for d in self.hourly.values():
            pcts |= set(d)
        return sorted(pcts)

    @property
    def tags(self) -> list[str]:
        tags = set()
        for d in self.hourly.values():
            for t in d.values():
                tags |= set(t)
        return sorted(tags)

    def tag_to_hours(self, tag: str) -> float:
        return float(int(tag) - self.hour_origin)

    def tag_to_time(self, tag: str) -> pd.Timestamp:
        return self.start_time + pd.to_timedelta(self.tag_to_hours(tag), unit="h")

    def hours_axis(self, runtime_hours: float | None = None) -> list[float]:
        """Hourly offsets to evaluate: from tags if present, else 0..runtime."""
        if self.tags:
            return sorted({self.tag_to_hours(t) for t in self.tags})
        rt = runtime_hours if runtime_hours is not None else self.meta.get("runtime_hours") or 12
        return [float(h) for h in range(0, int(math.ceil(rt)) + 1)]

    def hours_to_tag(self, hours: float) -> str:
        return f"{int(round(hours)) + self.hour_origin:03d}"


def discover_sim_deck(sim_cfg: dict) -> SimDeck:
    model_dir = Path(sim_cfg["model_dir"])
    submit = load_submit_json(sim_cfg.get("submit_json"))
    if sim_cfg.get("start_time_utc"):
        start = to_utc(sim_cfg["start_time_utc"])
    elif submit.get("start_epoch_s") is not None:
        start = pd.Timestamp(int(submit["start_epoch_s"]), unit="s", tz="UTC")
    else:
        raise ValueError("Set simulation.start_time_utc or simulation.submit_json")

    rx = re.compile(sim_cfg["file_regex"])
    rx_toa = re.compile(sim_cfg["toa_regex"])
    deck = SimDeck(model_dir=model_dir, start_time=start,
                   hour_origin=int(sim_cfg["hour_index_origin"]), meta=submit)

    wanted = list(dict.fromkeys(list(sim_cfg.get("fields") or []) + [sim_cfg.get("display_field")]))
    wanted = [w for w in wanted if w]
    pct_filter = sim_cfg.get("percentiles")
    pct_filter = None if pct_filter is None else {int(p) for p in pct_filter}

    candidates = sorted(glob.glob(str(model_dir / "**" / "*.tif"), recursive=True))
    for fp in candidates:
        name = os.path.basename(fp)
        m = rx_toa.match(name)
        if m:
            pct = int(m.group("pct"))
            if pct_filter is None or pct in pct_filter:
                deck.toa[pct] = Path(fp)
            continue
        m = rx.match(name)
        if not m:
            continue
        fld, pct, tag = m.group("field"), int(m.group("pct")), m.group("tag")
        fld = (sim_cfg.get("field_map") or {}).get(fld, fld)
        if fld == TOA_FIELD or (wanted and fld not in wanted):
            continue
        if pct_filter is not None and pct not in pct_filter:
            continue
        deck.hourly.setdefault(fld, {}).setdefault(pct, {})[tag] = Path(fp)

    if not deck.toa and not deck.hourly:
        raise FileNotFoundError(f"No simulation rasters found under {model_dir}")
    LOG.info("Simulation deck: fields=%s pcts=%s tags=%s toa=%s",
             deck.fields, deck.percentiles, deck.tags[:3] + (["..."] if len(deck.tags) > 3 else []),
             sorted(deck.toa))
    return deck


# --------------------------------------------------------------------------
# Analysis grid
# --------------------------------------------------------------------------

@dataclass
class AnalysisGrid:
    crs: rasterio.crs.CRS
    transform: rasterio.Affine
    width: int
    height: int
    dx_m: float
    dy_m: float

    @property
    def shape(self) -> tuple[int, int]:
        return (self.height, self.width)

    @property
    def pixel_area_km2(self) -> float:
        return self.dx_m * self.dy_m / 1.0e6

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        left, top = self.transform.c, self.transform.f
        right = left + self.transform.a * self.width
        bottom = top + self.transform.e * self.height
        return (left, bottom, right, top)

    @property
    def extent(self) -> tuple[float, float, float, float]:
        l, b, r, t = self.bounds
        return (l, r, b, t)

    def bounds_lonlat(self) -> tuple[float, float, float, float]:
        return transform_bounds(self.crs, "EPSG:4326", *self.bounds, densify_pts=21)

    def meta(self) -> dict:
        return {"transform": self.transform, "crs": self.crs, "width": self.width, "height": self.height}


def utm_crs_for(lon: float, lat: float) -> str:
    zone = int((lon + 180.0) // 6.0) + 1
    return f"EPSG:{32600 + zone if lat >= 0 else 32700 + zone}"


def raster_valid_bounds_lonlat(path: Path, valid_fn) -> tuple[float, float, float, float] | None:
    with rasterio.open(path) as src:
        arr = src.read(1, masked=True).astype("float64").filled(np.nan)
        ok = valid_fn(arr)
        if not np.any(ok):
            return None
        rows, cols = np.where(ok)
        r0, r1, c0, c1 = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
        x0, y0 = src.transform @ (c0, r0)
        x1, y1 = src.transform @ (c1, r1)
        return transform_bounds(src.crs, "EPSG:4326", min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))


def raster_full_bounds_lonlat(path: Path):
    with rasterio.open(path) as src:
        return transform_bounds(src.crs, "EPSG:4326", *src.bounds)


def _union_bounds(bl: list):
    bl = [b for b in bl if b is not None]
    if not bl:
        return None
    a = np.array(bl, dtype=float)
    return (a[:, 0].min(), a[:, 1].min(), a[:, 2].max(), a[:, 3].max())


def sim_footprint_lonlat(deck: SimDeck, sim_cfg: dict):
    """Lon/lat bounds of everything the simulation burns (largest percentile)."""
    pcts = deck.percentiles
    if deck.toa:
        p = deck.toa[max(deck.toa)]
        return raster_valid_bounds_lonlat(p, lambda a: np.isfinite(a) & (a > 0) & (a < sim_cfg["toa_max_valid_hours"]))
    if not pcts or not deck.hourly:
        return None
    fld = next(iter(deck.hourly))
    pct = max(deck.hourly[fld])
    last = sorted(deck.hourly[fld][pct])[-1]
    path = deck.hourly[fld][pct][last]
    return raster_valid_bounds_lonlat(path, lambda a: np.isfinite(a) & (a > 0)) or raster_full_bounds_lonlat(path)


def sim_span_lonlat(deck: SimDeck):
    m = deck.meta
    if m.get("center_lon") is None:
        return None
    lat = float(m["center_lat"])
    lon = float(m["center_lon"])
    b = {k: float(v or 40.0) for k, v in m["buffer_km"].items()}
    dlat = 1.0 / 110.574
    dlon = 1.0 / (111.320 * math.cos(math.radians(lat)))
    return (lon - b["west"] * dlon, lat - b["south"] * dlat, lon + b["east"] * dlon, lat + b["north"] * dlat)


def build_grid(grid_cfg: dict, deck: SimDeck, sim_cfg: dict, obs_bounds_lonlat=None) -> AnalysisGrid:
    ext = grid_cfg.get("extent", "auto")
    if isinstance(ext, (list, tuple)):
        bl = tuple(float(v) for v in ext)
    elif ext == "sim_span":
        bl = sim_span_lonlat(deck)
    else:
        bl = _union_bounds([sim_footprint_lonlat(deck, sim_cfg), obs_bounds_lonlat])
        if bl is None:
            bl = sim_span_lonlat(deck)
    if bl is None:
        raise ValueError("Could not determine grid extent; set grid.extent")

    lon_c, lat_c = 0.5 * (bl[0] + bl[2]), 0.5 * (bl[1] + bl[3])
    crs_s = grid_cfg.get("crs", "auto_utm")
    crs = rasterio.crs.CRS.from_string(utm_crs_for(lon_c, lat_c) if crs_s == "auto_utm" else crs_s)
    minx, miny, maxx, maxy = transform_bounds("EPSG:4326", crs, *bl, densify_pts=21)

    if crs.is_geographic:
        res_x = res_y = float(grid_cfg["resolution_deg"])
        min_size = float(grid_cfg["min_size_km"]) / 111.0
    else:
        res_x = res_y = float(grid_cfg["resolution_m"])
        min_size = float(grid_cfg["min_size_km"]) * 1000.0

    pad = float(grid_cfg.get("pad_frac", 0.15))
    w, h = maxx - minx, maxy - miny
    cx, cy = 0.5 * (minx + maxx), 0.5 * (miny + maxy)
    # Keep the aspect ratio of the content but never smaller than min_size.
    half_w = 0.5 * max(w * (1 + 2 * pad), min_size)
    half_h = 0.5 * max(h * (1 + 2 * pad), min_size)
    width = max(1, int(math.ceil(2 * half_w / res_x)))
    height = max(1, int(math.ceil(2 * half_h / res_y)))
    transform = from_origin(cx - half_w, cy + half_h, res_x, res_y)

    if crs.is_geographic:
        dx_m = res_x * 111320.0 * math.cos(math.radians(lat_c))
        dy_m = res_y * 110574.0
    else:
        dx_m, dy_m = res_x, res_y
    grid = AnalysisGrid(crs=crs, transform=transform, width=width, height=height, dx_m=dx_m, dy_m=dy_m)
    LOG.info("Analysis grid: %s %dx%d px, %.0f m pixels", crs.to_string(), width, height, dx_m)
    return grid


# --------------------------------------------------------------------------
# Raster loading onto the grid
# --------------------------------------------------------------------------

def read_to_grid(path: Path, grid: AnalysisGrid, resampling: Resampling, clean_fn=None, band: int = 1) -> np.ndarray:
    """Read a raster, mark invalid cells NaN (``clean_fn``), and warp it to the grid."""
    with rasterio.open(path) as src:
        arr = src.read(band, masked=True).astype("float32").filled(np.nan)
        if clean_fn is not None:
            arr = clean_fn(arr)
        dst = np.full(grid.shape, np.nan, dtype="float32")
        reproject(
            source=arr, destination=dst,
            src_transform=src.transform, src_crs=src.crs, src_nodata=np.nan,
            dst_transform=grid.transform, dst_crs=grid.crs, dst_nodata=np.nan,
            resampling=resampling,
        )
    return dst


def toa_cleaner(sim_cfg: dict):
    zero_mode = sim_cfg.get("toa_zero_is_unburned", "auto")
    max_valid = float(sim_cfg.get("toa_max_valid_hours", 1e5))

    scale = {"hours": 1.0, "h": 1.0, "minutes": 1 / 60.0, "min": 1 / 60.0, "seconds": 1 / 3600.0, "s": 1 / 3600.0,
             "days": 24.0}[str(sim_cfg.get("toa_units", "hours")).lower()]
    offset = float(sim_cfg.get("toa_offset_hours", 0.0))

    def _clean(a: np.ndarray) -> np.ndarray:
        a = a.copy()
        raw_bad = ~np.isfinite(a) | (a < 0)
        a = a * scale + offset
        bad = raw_bad | (a >= max_valid)
        zero_unburned = zero_mode is True or str(zero_mode).lower() == "true"
        if str(zero_mode).lower() == "auto":
            finite = np.isfinite(a) & ~bad
            zero_unburned = finite.any() and np.mean(a[finite] == 0) > 0.5
            if zero_unburned:
                LOG.warning("time-of-arrival: >50%% of valid cells are 0; treating 0 as unburned "
                            "(set simulation.toa_zero_is_unburned to override)")
        if zero_unburned:
            bad |= a == 0
        a[bad] = np.nan
        return a

    return _clean


def field_cleaner(a: np.ndarray) -> np.ndarray:
    a = a.copy()
    a[~np.isfinite(a)] = np.nan
    return a


class SimOnGrid:
    """Lazily warps simulation rasters to the analysis grid and derives masks."""

    def __init__(self, deck: SimDeck, grid: AnalysisGrid, sim_cfg: dict):
        self.deck, self.grid, self.cfg = deck, grid, sim_cfg
        self._cache: dict = {}
        bs = sim_cfg.get("burned_source", "auto")
        if bs == "auto":
            if deck.toa:
                bs = "toa"
            elif "hours-since-burned" in deck.hourly:
                bs = "field:hours-since-burned"
            else:
                bs = f"field:{deck.fields[0]}"
        self.burned_source = bs
        fs = sim_cfg.get("front_source", "auto")
        if fs == "auto":
            fs = "toa_window" if bs == "toa" else "boundary"
        self.front_source = fs

    # -- raw layers -------------------------------------------------------
    def toa(self, pct: int) -> np.ndarray | None:
        key = ("toa", pct)
        if key not in self._cache:
            p = self.deck.toa.get(pct)
            self._cache[key] = None if p is None else read_to_grid(p, self.grid, Resampling.min, toa_cleaner(self.cfg))
        return self._cache[key]

    def field_at(self, fld: str, pct: int, hours: float) -> np.ndarray | None:
        tags = self.deck.hourly.get(fld, {}).get(pct, {})
        if not tags:
            return None
        tag = self.deck.hours_to_tag(hours)
        if tag not in tags:
            # nearest earlier tag
            earlier = [t for t in sorted(tags) if self.deck.tag_to_hours(t) <= hours]
            if not earlier:
                return None
            tag = earlier[-1]
        key = ("field", fld, pct, tag)
        if key not in self._cache:
            self._cache[key] = read_to_grid(tags[tag], self.grid, Resampling.max, field_cleaner)
        return self._cache[key]

    # -- derived masks ----------------------------------------------------
    def burned(self, pct: int, hours: float) -> np.ndarray | None:
        key = ("burned", pct, round(hours, 3))
        if key in self._cache:
            return self._cache[key]
        out = None
        if self.burned_source == "toa":
            t = self.toa(pct)
            if t is not None:
                with np.errstate(invalid="ignore"):
                    out = np.isfinite(t) & (t <= hours)
        else:
            fld = self.burned_source.split(":", 1)[1]
            thr = float(self.cfg.get("burned_threshold", 0.0))
            acc = None
            for h in self.deck.hours_axis():
                if h > hours + 1e-6:
                    break
                a = self.field_at(fld, pct, h)
                if a is None:
                    continue
                with np.errstate(invalid="ignore"):
                    m = np.isfinite(a) & (a > thr)
                acc = m if acc is None else (acc | m)
            out = acc
        self._cache[key] = out
        return out

    def front(self, pct: int, hours: float) -> np.ndarray | None:
        from scipy.ndimage import binary_erosion

        fs = self.front_source
        if fs == "toa_window":
            t = self.toa(pct)
            if t is None:
                fs = "boundary"
            else:
                win = float(self.cfg.get("front_window_hours", 1.0))
                if hours < win:   # nothing has spread yet: the ignition perimeter is the front
                    fs = "boundary"
                    t = None
            if t is not None:
                with np.errstate(invalid="ignore"):
                    m = np.isfinite(t) & (t <= hours) & (t > hours - win)
                if m.any():
                    return m
                fs = "boundary"
        if fs.startswith("field:"):
            a = self.field_at(fs.split(":", 1)[1], pct, hours)
            if a is not None:
                with np.errstate(invalid="ignore"):
                    return np.isfinite(a) & (a > float(self.cfg.get("front_threshold", 0.0)))
            fs = "boundary"
        b = self.burned(pct, hours)
        if b is None:
            return None
        return b & ~binary_erosion(b, iterations=1, border_value=0)


# --------------------------------------------------------------------------
# Observations
# --------------------------------------------------------------------------

@dataclass
class ObsSnapshot:
    source: str
    time: pd.Timestamp
    perimeter: Any = None      # Polygon / MultiPolygon (cumulative burned area)
    front: Any = None          # LineString / MultiLineString (active front)
    detections: Any = None     # Point / MultiPoint / Polygon of detected fire pixels
    attrs: dict = field(default_factory=dict)
    index: int = -1            # position in the time-sorted source series
    invalid: Any = None        # Polygon of cells the sensor could not see (cloud / no data)


@dataclass
class ObservationSource:
    name: str
    kind: str
    snapshots: list[ObsSnapshot]
    style: dict = field(default_factory=dict)
    match_cfg: dict = field(default_factory=dict)
    notes: str = ""
    linked_to: str | None = None   # name of a related source (e.g. SAFD -> FEDS)

    def bounds_lonlat(self, crs) -> tuple | None:
        geoms = []
        for s in self.snapshots:
            for g in (s.perimeter, s.front, s.detections):
                if g is not None and not g.is_empty:
                    geoms.append(g)
        if not geoms:
            return None
        return transform_bounds(crs, "EPSG:4326", *unary_union(geoms).bounds)


DEFAULT_STYLES = {
    "FEDS": {"perimeter_color": "#00e5ff", "front_color": "#0057ff", "marker": "o"},
    "SAFD": {"perimeter_color": "#ff4fd8", "front_color": "#c400a8", "marker": "s", "detection_color": "#ffee00"},
}
FALLBACK_COLORS = [("#7CFC00", "#2e8b00"), ("#ffd400", "#b38f00"), ("#ffffff", "#9e9e9e")]


def _geom_role(g) -> str:
    gt = g.geom_type
    if "Polygon" in gt:
        return "perimeter"
    if "Line" in gt:
        return "front"
    return "detections"


def _to_crs_geom(g, src_crs, dst_crs):
    if g is None or g.is_empty:
        return None
    return gpd.GeoSeries([g], crs=src_crs).to_crs(dst_crs).iloc[0]


def _snapshots_from_gdf(gdf: gpd.GeoDataFrame, name: str, time_col: str, role: str, dst_crs,
                        buffer_m: float = 0.0) -> list[ObsSnapshot]:
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].copy()
    gdf = gdf.to_crs(dst_crs)
    snaps = []
    for t, grp in gdf.groupby(time_col):
        geoms = list(grp.geometry)
        snap = ObsSnapshot(source=name, time=to_utc(t))
        by_role: dict[str, list] = {}
        for g in geoms:
            r = _geom_role(g) if role == "auto" else role
            by_role.setdefault(r, []).append(g)
        for r, gs in by_role.items():
            u = unary_union(gs)
            if r == "detections" and buffer_m > 0:
                u = u.buffer(buffer_m)
            setattr(snap, r, u)
        num = grp.select_dtypes("number")
        snap.attrs = {k: float(v) for k, v in num.iloc[0].items()} if len(num) == 1 else {"n_features": int(len(grp))}
        snaps.append(snap)
    return snaps


def load_feds_parquet(ocfg: dict, dst_crs, ref_lon: float | None) -> list[ObsSnapshot]:
    """FEDS large-fire GeoParquet as used by compare_flines.py / gen_jsons.py."""
    x = gpd.read_parquet(ocfg["path"])
    id_col = ocfg.get("id_column", "mergeid")
    if ocfg.get("fire_id") is not None:
        x = x[x[id_col] == ocfg["fire_id"]].copy()
    if x.empty:
        raise ValueError(f"FEDS: no rows for {id_col}={ocfg.get('fire_id')}")
    hull_col = ocfg.get("perimeter_column", "hull")
    fline_col = ocfg.get("front_column", "fline")
    time_col = ocfg.get("time_column", "t")
    x[time_col] = apply_time_mode(x[time_col], ocfg.get("time_mode", "utc"), ref_lon, ocfg.get("time_offset_hours", 0.0))
    x = x.sort_values(time_col)

    def _series(col, force_crs):
        s = gpd.GeoSeries(x[col], crs=getattr(x[col], "crs", None))
        if force_crs:
            s = s.set_crs(force_crs, allow_override=True)
        if s.crs is None:
            s = s.set_crs("EPSG:4326")
        return s.to_crs(dst_crs)

    hull = _series(hull_col, ocfg.get("perimeter_crs")) if hull_col in x else None
    fline = _series(fline_col, ocfg.get("front_crs", "EPSG:9311")) if fline_col in x else None
    keep = [c for c in ("farea", "fperim", "flinelen", "meanFRP", "meanfrp", "n_newpixels", "n_pixels", "duration") if c in x]
    snaps = []
    for i, (idx, row) in enumerate(x.iterrows()):
        s = ObsSnapshot(source=ocfg["name"], time=row[time_col], index=i)
        if hull is not None:
            g = hull.loc[idx]
            s.perimeter = None if g is None or g.is_empty else g
        if fline is not None:
            g = fline.loc[idx]
            s.front = None if g is None or g.is_empty else g
        s.attrs = {k: (float(row[k]) if pd.notna(row[k]) else None) for k in keep}
        snaps.append(s)
    return snaps


def _veda_items(base: str, collection: str, bbox, t0, t1, limit=1000) -> list[dict]:
    import requests

    url = f"{base.rstrip('/')}/collections/{collection}/items"
    params = {"bbox": ",".join(f"{v:.5f}" for v in bbox),
              "datetime": f"{t0.strftime('%Y-%m-%dT%H:%M:%SZ')}/{t1.strftime('%Y-%m-%dT%H:%M:%SZ')}",
              "limit": limit}
    feats = []
    while url:
        r = requests.get(url, params=params, timeout=120)
        r.raise_for_status()
        d = r.json()
        feats.extend(d.get("features", []))
        url = next((ln["href"] for ln in d.get("links", []) if ln.get("rel") == "next"), None)
        params = None
    return feats


def load_feds_veda(ocfg: dict, dst_crs, ref_lon, ref_lat, window: tuple[pd.Timestamp, pd.Timestamp],
                   cache_dir: Path) -> list[ObsSnapshot]:
    """FEDS perimeters + active fire lines from the NASA VEDA OGC features API."""
    base = ocfg.get("api", "https://openveda.cloud/api/features")
    suffix = ocfg.get("archive", "archive")        # archive | nrt
    pad_h = float(ocfg.get("time_pad_hours", 13))
    t0 = window[0] - pd.Timedelta(hours=pad_h)
    t1 = window[1] + pd.Timedelta(hours=pad_h)
    bbox = ocfg.get("bbox")
    if bbox is None:
        r = float(ocfg.get("search_radius_deg", 0.4))
        bbox = (ref_lon - r, ref_lat - r, ref_lon + r, ref_lat + r)
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = f"feds_{suffix}_{'_'.join(f'{v:.3f}' for v in bbox)}_{t0:%Y%m%d%H}_{t1:%Y%m%d%H}"
    out = {}
    for kind, coll in (("perimeter", f"public.eis_fire_lf_perimeter_{suffix}"),
                       ("front", f"public.eis_fire_lf_fireline_{suffix}")):
        cp = cache_dir / f"{key}_{kind}.geojson"
        if cp.exists():
            gdf = gpd.read_file(cp)
        else:
            feats = _veda_items(base, coll, bbox, t0, t1)
            gdf = gpd.GeoDataFrame.from_features(feats, crs="EPSG:4326") if feats else \
                gpd.GeoDataFrame(columns=["fireid", "t", "geometry"], geometry="geometry", crs="EPSG:4326")
            gdf.to_file(cp, driver="GeoJSON")
        out[kind] = gdf
    per = out["perimeter"]
    if per.empty:
        raise ValueError(f"FEDS VEDA: no perimeters in bbox {bbox} for {t0}..{t1}")
    fid = ocfg.get("fire_id")
    if fid is None:
        p0 = gpd.GeoSeries([Point(ref_lon, ref_lat)], crs="EPSG:4326").to_crs(3857).iloc[0]
        d = per.to_crs(3857).geometry.distance(p0)
        fid = per.loc[d.idxmin(), "fireid"]
        LOG.info("FEDS VEDA: selected fireid %s (nearest to simulation centre)", fid)
    per = per[per["fireid"] == fid].copy()
    fl = out["front"]
    fl = fl[fl["fireid"] == fid].copy() if not fl.empty else fl
    tm = ocfg.get("time_mode", "utc")
    per["t"] = apply_time_mode(per["t"], tm, ref_lon, ocfg.get("time_offset_hours", 0.0))
    if not fl.empty:
        fl["t"] = apply_time_mode(fl["t"], tm, ref_lon, ocfg.get("time_offset_hours", 0.0))
    per = per.sort_values("t").to_crs(dst_crs)
    fl = fl.to_crs(dst_crs) if not fl.empty else fl
    snaps = []
    for i, (_, row) in enumerate(per.iterrows()):
        s = ObsSnapshot(source=ocfg["name"], time=row["t"], perimeter=row.geometry, index=i)
        if not fl.empty:
            m = fl[fl["t"] == row["t"]]
            if len(m):
                s.front = unary_union(list(m.geometry))
        s.attrs = {k: (float(row[k]) if k in row and pd.notna(row[k]) else None)
                   for k in ("farea", "fperim", "flinelen", "meanfrp", "n_newpixels", "n_pixels", "duration")}
        s.attrs["fireid"] = fid
        snaps.append(s)
    return snaps


def load_vector_obs(ocfg: dict, dst_crs, ref_lon) -> list[ObsSnapshot]:
    """Generic vector product (SAFD, FIRMS, agency perimeters...)."""
    paths = sorted(glob.glob(ocfg["path"])) if any(c in ocfg["path"] for c in "*?[") else [ocfg["path"]]
    frames = []
    for p in paths:
        g = gpd.read_parquet(p) if p.endswith(".parquet") else gpd.read_file(p)
        if ocfg.get("crs"):
            g = g.set_crs(ocfg["crs"], allow_override=True)
        if g.crs is None:
            g = g.set_crs("EPSG:4326")
        if ocfg.get("time_column"):
            tc = ocfg["time_column"]
            if ocfg.get("time_format"):
                g["_t"] = pd.to_datetime(g[tc].astype(str), format=ocfg["time_format"])
            else:
                g["_t"] = pd.to_datetime(g[tc])
        else:
            t = parse_time_from_name(os.path.basename(p), ocfg["time_regex"], ocfg.get("time_format"))
            if t is None:
                LOG.warning("%s: no time in %s, skipped", ocfg["name"], p)
                continue
            g["_t"] = t
        frames.append(g)
    if not frames:
        return []
    g = pd.concat(frames, ignore_index=True)
    g = gpd.GeoDataFrame(g, geometry=g.geometry.name, crs=frames[0].crs)
    for col, val in (ocfg.get("filter") or {}).items():
        g = g[g[col].isin(val if isinstance(val, list) else [val])]
    g["_t"] = apply_time_mode(g["_t"], ocfg.get("time_mode", "utc"), ref_lon, ocfg.get("time_offset_hours", 0.0))
    if ocfg.get("time_round"):
        g["_t"] = g["_t"].dt.round(ocfg["time_round"])
    snaps = _snapshots_from_gdf(g, ocfg["name"], "_t", ocfg.get("geometry_role", "auto"), dst_crs,
                                float(ocfg.get("detection_buffer_m", 0.0)))
    snaps.sort(key=lambda s: s.time)
    for i, s in enumerate(snaps):
        s.index = i
    return snaps


def load_raster_obs(ocfg: dict, dst_crs, ref_lon) -> list[ObsSnapshot]:
    """Raster masks (e.g. SAFD GeoTIFFs); cells > threshold become polygons."""
    snaps = []
    for p in sorted(glob.glob(ocfg["path"])):
        t = parse_time_from_name(os.path.basename(p), ocfg["time_regex"], ocfg.get("time_format"))
        if t is None:
            continue
        t = apply_time_mode(pd.Series([t]), ocfg.get("time_mode", "utc"), ref_lon, ocfg.get("time_offset_hours", 0.0)).iloc[0]
        with rasterio.open(p) as src:
            a = src.read(int(ocfg.get("band", 1)), masked=True).filled(0)
            m = (a > float(ocfg.get("threshold", 0))).astype("uint8")
            polys = [shape(geom) for geom, v in shapes(m, mask=m.astype(bool), transform=src.transform) if v == 1]
            src_crs = src.crs
        if not polys:
            continue
        g = _to_crs_geom(unary_union(polys), src_crs, dst_crs)
        role = ocfg.get("geometry_role", "perimeter")
        if role == "auto":
            role = "perimeter"
        s = ObsSnapshot(source=ocfg["name"], time=t)
        if role == "front":
            s.front = g.boundary
        else:
            setattr(s, role, g)
        snaps.append(s)
    snaps.sort(key=lambda s: s.time)
    for i, s in enumerate(snaps):
        s.index = i
    return snaps


# ---- SAFD (VIIRS fire-front classification, ArcView/ESRI BIL + .hdr) ------

SAFD_CLASSES = {0: "No Data", 1: "Nighttime background", 2: "Glint", 3: "Water", 4: "Cloud", 5: "Land",
                6: "Unclassified", 7: "Active fire", 8: "Previous fire", 9: "Previous fire under cloud"}


def read_ehdr_header(hdr_path) -> dict:
    """Parse an ArcView/ESRI ``.hdr`` (NCOLS, NROWS, ..., optional Sensor / Classes block)."""
    h: dict = {"classes": {}}
    in_classes = False
    for raw in Path(hdr_path).read_text(errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith(";"):
            continue
        if line.lower() == "classes":
            in_classes = True
            continue
        m = re.match(r"^(\d+)\s*:\s*(.+)$", line)
        if in_classes and m:
            h["classes"][int(m.group(1))] = m.group(2).strip()
            continue
        parts = line.split(None, 1)
        if len(parts) == 2:
            in_classes = False
            h[parts[0].upper()] = parts[1].strip()
    for k in ("NCOLS", "NROWS", "NBANDS", "NBITS", "SKIPBYTES", "BANDROWBYTES", "TOTALROWBYTES"):
        if k in h:
            h[k] = int(float(h[k]))
    for k in ("ULXMAP", "ULYMAP", "XDIM", "YDIM", "NODATA"):
        if k in h:
            h[k] = float(h[k])
    h.setdefault("NBANDS", 1)
    h.setdefault("NBITS", 8)
    h.setdefault("SKIPBYTES", 0)
    h.setdefault("LAYOUT", "BIL")
    h.setdefault("BYTEORDER", "I")
    return h


def _ehdr_data_path(hdr_path: Path, exts) -> Path | None:
    for e in exts:
        c = hdr_path.with_suffix(e) if e else hdr_path.with_suffix("")
        if c.exists() and c != hdr_path:
            return c
    return None


def read_ehdr_window(hdr: dict, data_path: Path, bounds_lonlat=None, band: int = 1,
                     ulmap_is_center: bool = True):
    """Memory-mapped read of one band, cropped to ``bounds_lonlat``. Returns (array, transform)."""
    nc, nr, nb = hdr["NCOLS"], hdr["NROWS"], hdr["NBANDS"]
    nbits = hdr["NBITS"]
    dt = {8: "u1", 16: "i2", 32: "f4"}.get(nbits, "u1")
    if nbits == 16 and str(hdr.get("PIXELTYPE", "")).upper().startswith("UNSIGNED"):
        dt = "u2"
    dt = ("<" if hdr["BYTEORDER"].upper().startswith("I") else ">") + dt
    xd, yd = hdr["XDIM"], hdr["YDIM"]
    x0 = hdr["ULXMAP"] - (0.5 * xd if ulmap_is_center else 0.0)
    y0 = hdr["ULYMAP"] + (0.5 * yd if ulmap_is_center else 0.0)
    layout = hdr["LAYOUT"].upper()
    mm = np.memmap(data_path, dtype=dt, mode="r", offset=hdr["SKIPBYTES"])
    if layout == "BIL":
        a = mm[: nr * nb * nc].reshape(nr, nb, nc)[:, band - 1, :]
    elif layout == "BSQ":
        a = mm[: nb * nr * nc].reshape(nb, nr, nc)[band - 1]
    else:  # BIP
        a = mm[: nr * nc * nb].reshape(nr, nc, nb)[:, :, band - 1]
    r0, r1, c0, c1 = 0, nr, 0, nc
    if bounds_lonlat is not None:
        w, s, e, n = bounds_lonlat
        c0 = max(0, int(math.floor((w - x0) / xd)))
        c1 = min(nc, int(math.ceil((e - x0) / xd)))
        r0 = max(0, int(math.floor((y0 - n) / yd)))
        r1 = min(nr, int(math.ceil((y0 - s) / yd)))
        if c1 <= c0 or r1 <= r0:
            return np.zeros((0, 0), dtype=a.dtype), from_origin(x0, y0, xd, yd)
    sub = np.array(a[r0:r1, c0:c1])
    return sub, from_origin(x0 + c0 * xd, y0 - r0 * yd, xd, yd)


def _mask_to_geom(mask: np.ndarray, transform, min_pixels: int = 1):
    from scipy.ndimage import label

    if not mask.any():
        return None
    if min_pixels > 1:
        lab, n = label(mask, structure=np.ones((3, 3)))
        sizes = np.bincount(lab.ravel())
        keep = sizes >= min_pixels
        keep[0] = False
        mask = keep[lab]
        if not mask.any():
            return None
    polys = [shape(g) for g, v in shapes(mask.astype("uint8"), mask=mask, transform=transform) if v == 1]
    return unary_union(polys) if polys else None


def load_safd(ocfg: dict, dst_crs, ref_lon, crop_lonlat, window) -> list[ObsSnapshot]:
    """SAFD VIIRS fire-front classification rasters (one file per overpass).

    Classes (from the .hdr): 7 active fire, 8 previous fire, 9 previous fire under
    cloud, 4 cloud, 0 no data. Each overpass becomes one snapshot with

    * ``perimeter``  = cells in ``perimeter_classes`` (default 7, 8, 9: burned to date),
    * ``detections`` = cells in ``active_classes`` (default 7),
    * ``front``      = part of the burned outline within ``front_buffer_px`` of active
                       cells (``front_mode: active_edge``) or the outline of the active
                       cells (``active_outline``),
    * ``invalid``    = cells in ``invalid_classes`` (default 0, 4) used to mask metrics.
    """
    pattern = ocfg["path"]
    files = sorted(glob.glob(pattern)) if any(c in pattern for c in "*?[") else [pattern]
    hdrs = sorted({str(Path(f).with_suffix(".hdr")) for f in files if Path(f).with_suffix(".hdr").exists()})
    # Keep only the class-map files (SAFD_YYYYMMDD_HHMMSS.hdr); companion products such as
    # *_date_obs.hdr or *_frp_sum.hdr share the time stamp but are not class maps.
    name_rx = ocfg.get("file_regex", r"^SAFD_\d{8}_\d{6}\.hdr$")
    if name_rx:
        keep = [h for h in hdrs if re.fullmatch(name_rx, Path(h).name)]
        if len(keep) < len(hdrs):
            LOG.info("%s: %d of %d header(s) kept by file_regex %s", ocfg["name"], len(keep), len(hdrs), name_rx)
        hdrs = keep
    regex = ocfg.get("time_regex", r"SAFD_(\d{8}_\d{6})")
    fmt = ocfg.get("time_format", "%Y%m%d_%H%M%S")
    pad = pd.Timedelta(hours=float(ocfg.get("time_pad_hours", 36)))
    exts = ocfg.get("data_extensions", [".bil", ".BIL", ".img", ".dat", ".bsq", ""])
    perim_cls = list(ocfg.get("perimeter_classes", [7, 8, 9]))
    act_cls = list(ocfg.get("active_classes", [7]))
    inv_cls = list(ocfg.get("invalid_classes", [0, 4]))
    min_px = int(ocfg.get("min_component_pixels", 2))
    crop = ocfg.get("bbox") or crop_lonlat
    if crop is not None:
        pdg = float(ocfg.get("crop_pad_deg", 0.1))
        crop = (crop[0] - pdg, crop[1] - pdg, crop[2] + pdg, crop[3] + pdg)
    snaps = []
    for hp in hdrs:
        hp = Path(hp)
        t = parse_time_from_name(hp.name, regex, fmt)
        if t is None:
            LOG.warning("%s: no time in %s, skipped", ocfg["name"], hp.name)
            continue
        t = apply_time_mode(pd.Series([t]), ocfg.get("time_mode", "utc"), ref_lon, ocfg.get("time_offset_hours", 0.0)).iloc[0]
        if window is not None and not (window[0] - pad <= t <= window[1] + pad):
            continue
        dp = _ehdr_data_path(hp, exts)
        if dp is None:
            LOG.warning("%s: no data file next to %s", ocfg["name"], hp)
            continue
        hdr = read_ehdr_header(hp)
        sensor = hdr.get("SENSOR", "")
        if ocfg.get("sensors") and sensor not in ocfg["sensors"]:
            continue
        a, tr = read_ehdr_window(hdr, dp, crop, ulmap_is_center=bool(ocfg.get("ulmap_is_center", True)))
        if a.size == 0:
            continue
        src_crs = ocfg.get("crs", "EPSG:4326")
        burned = np.isin(a, perim_cls)
        active = np.isin(a, act_cls)
        invalid = np.isin(a, inv_cls)
        per = _mask_to_geom(burned, tr, min_px)
        act = _mask_to_geom(active, tr, 1)
        inv = _mask_to_geom(invalid, tr, 1)
        s = ObsSnapshot(source=ocfg["name"], time=t)
        s.perimeter = _to_crs_geom(per, src_crs, dst_crs)
        s.detections = _to_crs_geom(act, src_crs, dst_crs)
        s.invalid = _to_crs_geom(inv, src_crs, dst_crs)
        n_valid = int((~invalid).sum())
        s.attrs = {"sensor": sensor, "n_active_px": int(active.sum()), "n_burned_px": int(burned.sum()),
                   "invalid_frac": float(invalid.mean()) if invalid.size else float("nan"),
                   "cloud_frac": float(np.isin(a, [4]).mean()) if a.size else float("nan"),
                   "n_valid_px": n_valid, "file": hp.stem}
        snaps.append(s)
    snaps.sort(key=lambda s: s.time)
    for i, s in enumerate(snaps):
        s.index = i
    _safd_fronts(snaps, ocfg)
    return snaps


def _safd_fronts(snaps, ocfg):
    mode = ocfg.get("front_mode", "active_edge")
    if mode == "none":
        return
    buf_m = float(ocfg.get("front_buffer_m", 600.0))
    for s in snaps:
        if s.detections is None:
            continue
        if mode == "active_outline" or s.perimeter is None:
            s.front = s.detections.boundary
            continue
        fr = s.perimeter.boundary.intersection(s.detections.buffer(buf_m))
        s.front = None if fr.is_empty else fr


def link_sources(sources: list["ObservationSource"], cfg_by_name: dict):
    """Restrict a source to the fire defined by another (e.g. SAFD pixels near the FEDS perimeter).

    ``link: {to: FEDS, buffer_km: 3, max_dt_hours: 24}`` keeps only SAFD burned /
    active components that intersect the buffered FEDS perimeter nearest in time,
    removing neighbouring fires and older scars from the regional raster.
    """
    by_name = {s.name: s for s in sources}
    for src in sources:
        lk = (cfg_by_name.get(src.name) or {}).get("link")
        if not lk or lk.get("to") not in by_name:
            continue
        ref = by_name[lk["to"]]
        src.linked_to = ref.name
        buf = float(lk.get("buffer_km", 3.0)) * 1000.0
        max_dt = float(lk.get("max_dt_hours", 24.0))
        ref_snaps = [r for r in ref.snapshots if r.perimeter is not None]
        if not ref_snaps:
            continue
        for s in src.snapshots:
            r = min(ref_snaps, key=lambda r: abs((r.time - s.time).total_seconds()))
            if abs((r.time - s.time).total_seconds()) / 3600.0 > max_dt:
                # fall back to the union of all reference perimeters
                zone = unary_union([x.perimeter for x in ref_snaps]).buffer(buf)
            else:
                zone = r.perimeter.buffer(buf)
            for attr in ("perimeter", "detections"):
                g = getattr(s, attr)
                if g is None:
                    continue
                parts = list(g.geoms) if hasattr(g, "geoms") else [g]
                kept = [p for p in parts if p.intersects(zone)]
                setattr(s, attr, unary_union(kept) if kept else None)
            s.attrs["linked_ref_time_utc"] = fmt_time(r.time)
        _safd_fronts(src.snapshots, cfg_by_name.get(src.name) or {})


def load_observations(cfg: dict, dst_crs, deck: SimDeck, window, cache_dir: Path) -> list[ObservationSource]:
    ref_lon = deck.meta.get("center_lon")
    ref_lat = deck.meta.get("center_lat")
    if ref_lon is None:
        fp = sim_footprint_lonlat(deck, cfg["simulation"])
        if fp is not None:
            ref_lon, ref_lat = 0.5 * (fp[0] + fp[2]), 0.5 * (fp[1] + fp[3])
    crop = sim_footprint_lonlat(deck, cfg["simulation"]) or sim_span_lonlat(deck)
    span = sim_span_lonlat(deck)
    if span is not None and crop is not None:
        crop = (min(crop[0], span[0]), min(crop[1], span[1]), max(crop[2], span[2]), max(crop[3], span[3]))
    sources = []
    cfg_by_name = {}
    for k, ocfg in enumerate(cfg.get("observations") or []):
        if not ocfg.get("enabled", True):
            continue
        ocfg = dict(ocfg)
        ocfg.setdefault("name", f"obs{k}")
        typ = ocfg.get("type", "vector")
        try:
            if typ == "feds_parquet":
                snaps = load_feds_parquet(ocfg, dst_crs, ref_lon)
            elif typ == "feds_veda":
                snaps = load_feds_veda(ocfg, dst_crs, ref_lon, ref_lat, window, cache_dir)
            elif typ == "vector":
                snaps = load_vector_obs(ocfg, dst_crs, ref_lon)
            elif typ == "raster":
                snaps = load_raster_obs(ocfg, dst_crs, ref_lon)
            elif typ == "safd":
                snaps = load_safd(ocfg, dst_crs, ref_lon, crop, window)
            else:
                raise ValueError(f"unknown observation type {typ!r}")
        except Exception as exc:  # noqa: BLE001
            if ocfg.get("required", False):
                raise
            LOG.warning("Observation source %s skipped: %s", ocfg["name"], exc)
            continue
        if not snaps:
            if ocfg.get("required", False):
                raise ValueError(f"Observation source {ocfg['name']} is required but no data was found")
            LOG.warning("Observation source %s skipped: no files/snapshots found (%s)", ocfg["name"], ocfg.get("path", ""))
            continue
        style = dict(DEFAULT_STYLES.get(ocfg["name"].upper(), {}))
        if not style:
            pc, fc = FALLBACK_COLORS[len(sources) % len(FALLBACK_COLORS)]
            style = {"perimeter_color": pc, "front_color": fc, "marker": "^"}
        style.update(ocfg.get("style") or {})
        sources.append(ObservationSource(name=ocfg["name"], kind=typ, snapshots=snaps, style=style,
                                         match_cfg=ocfg.get("match") or {}, notes=ocfg.get("notes", "")))
        cfg_by_name[ocfg["name"]] = ocfg
        LOG.info("Observations %s (%s): %d snapshots", ocfg["name"], typ, len(snaps))
    link_sources(sources, cfg_by_name)
    return sources


def rasterize_on_grid(geom, grid: AnalysisGrid, all_touched: bool = False) -> np.ndarray:
    if geom is None or geom.is_empty:
        return np.zeros(grid.shape, dtype=bool)
    arr = rasterize([(mapping(geom), 1)], out_shape=grid.shape, transform=grid.transform,
                    fill=0, dtype="uint8", all_touched=all_touched)
    return arr.astype(bool)


# --------------------------------------------------------------------------
# Reference RGB imagery
# --------------------------------------------------------------------------

@dataclass
class RGBFrame:
    source: str
    time: pd.Timestamp
    rgb: np.ndarray          # H x W x 3 uint8 on the analysis grid
    valid: np.ndarray        # H x W bool
    label: str = ""


def _stretch(arr: np.ndarray, pmin: float, pmax: float, already_8bit: bool) -> np.ndarray:
    out = np.zeros(arr.shape, dtype=np.uint8)
    for b in range(arr.shape[0]):
        a = arr[b].astype("float32")
        fin = np.isfinite(a)
        if not fin.any():
            continue
        if already_8bit:
            out[b] = np.clip(np.nan_to_num(a), 0, 255).astype(np.uint8)
            continue
        lo, hi = np.nanpercentile(a[fin], [pmin, pmax])
        hi = hi if hi > lo else lo + 1e-6
        out[b] = (np.clip((np.nan_to_num(a, nan=lo) - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
    return out


def warp_rgb_to_grid(path: Path, grid: AnalysisGrid, bands=(1, 2, 3), stretch=(2, 98)) -> tuple[np.ndarray, np.ndarray]:
    with rasterio.open(path) as src:
        nb = list(bands)[:3]
        dst = np.full((3, *grid.shape), np.nan, dtype="float32")
        for i, b in enumerate(nb):
            a = src.read(b, masked=True).astype("float32").filled(np.nan)
            reproject(source=a, destination=dst[i], src_transform=src.transform, src_crs=src.crs,
                      src_nodata=np.nan, dst_transform=grid.transform, dst_crs=grid.crs,
                      dst_nodata=np.nan, resampling=Resampling.bilinear)
        already = src.dtypes[0] == "uint8"
    valid = np.all(np.isfinite(dst), axis=0)
    if already:
        valid &= np.any(dst > 0, axis=0)
    rgb = _stretch(dst, stretch[0], stretch[1], already)
    return np.moveaxis(rgb, 0, -1), valid


def _gibs_fetch(layer: str, time_str: str, bounds_ll, width: int, height: int, out_tif: Path,
                url: str) -> Path | None:
    import io

    import requests
    from PIL import Image

    params = {"SERVICE": "WMS", "REQUEST": "GetMap", "VERSION": "1.1.1", "LAYERS": layer,
              "SRS": "EPSG:4326", "BBOX": ",".join(f"{v:.6f}" for v in bounds_ll),
              "WIDTH": width, "HEIGHT": height, "FORMAT": "image/png", "TRANSPARENT": "TRUE",
              "TIME": time_str}
    r = requests.get(url, params=params, timeout=120)
    r.raise_for_status()
    if "image" not in r.headers.get("content-type", ""):
        return None
    img = np.array(Image.open(io.BytesIO(r.content)).convert("RGBA"))
    alpha = img[..., 3] > 0
    if alpha.mean() < 0.05 or img[..., :3][alpha].mean() < 2:
        return None
    rgb = img[..., :3].copy()
    rgb[~alpha] = 0
    tr = rasterio.transform.from_bounds(*bounds_ll, width, height)
    out_tif.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(out_tif, "w", driver="GTiff", width=width, height=height, count=3, dtype="uint8",
                       crs="EPSG:4326", transform=tr, nodata=0, compress="deflate") as dst:
        dst.write(np.moveaxis(rgb, -1, 0))
        dst.update_tags(GIBS_LAYER=layer, GIBS_TIME=time_str)
    return out_tif


def load_reference_rgb(rgb_cfg: dict, grid: AnalysisGrid, window, cache_dir: Path) -> list[RGBFrame]:
    if not rgb_cfg.get("enabled", True):
        return []
    frames: list[RGBFrame] = []
    bounds_ll = grid.bounds_lonlat()
    lon_c = 0.5 * (bounds_ll[0] + bounds_ll[2])
    for scfg in rgb_cfg.get("sources") or []:
        if not scfg.get("enabled", True):
            continue
        typ = scfg.get("type", "geotiff")
        name = scfg.get("name", typ)
        try:
            if typ == "geotiff":
                for p in sorted(glob.glob(scfg["path"])):
                    t = parse_time_from_name(os.path.basename(p), scfg["time_regex"], scfg.get("time_format"))
                    if t is None:
                        continue
                    if not (window[0] - pd.Timedelta(hours=rgb_cfg["max_age_hours"]) <= t <= window[1]):
                        continue
                    rgb, valid = warp_rgb_to_grid(Path(p), grid, scfg.get("bands", (1, 2, 3)),
                                                  tuple(scfg.get("stretch", (2, 98))))
                    if valid.mean() > 0.02:
                        frames.append(RGBFrame(name, t, rgb, valid, f"{name} {fmt_time(t)}"))
            elif typ == "gibs":
                url = scfg.get("url", "https://gibs.earthdata.nasa.gov/wms/epsg4326/best/wms.cgi")
                cadence = scfg.get("cadence", "daily")
                ar = (bounds_ll[2] - bounds_ll[0]) / max(1e-9, bounds_ll[3] - bounds_ll[1])
                w = int(min(2048, max(256, grid.width * 1.5)))
                h = int(max(64, round(w / ar)))
                times: list[tuple[pd.Timestamp, str]] = []
                if cadence == "daily":
                    ov = float(scfg.get("overpass_local_solar_hour", 13.5))
                    d0 = (window[0] - pd.Timedelta(hours=rgb_cfg["max_age_hours"])).normalize()
                    for d in pd.date_range(d0, window[1].normalize(), freq="D"):
                        t = d + pd.Timedelta(hours=ov - lon_c / 15.0)
                        times.append((t, d.strftime("%Y-%m-%d")))
                else:
                    step = scfg.get("step", "1h")
                    for t in pd.date_range(window[0].floor("h"), window[1].ceil("h"), freq=step):
                        times.append((t, t.strftime("%Y-%m-%dT%H:%M:%SZ")))
                layers = scfg["layers"] if isinstance(scfg.get("layers"), list) else [scfg["layer"]]
                for t, ts in times:
                    for layer in layers:
                        cp = cache_dir / "gibs" / f"{layer}_{ts.replace(':', '')}_{'_'.join(f'{v:.3f}' for v in bounds_ll)}.tif"
                        got = cp if cp.exists() else _gibs_fetch(layer, ts, bounds_ll, w, h, cp, url)
                        if got is None:
                            continue
                        rgb, valid = warp_rgb_to_grid(got, grid, (1, 2, 3), (0, 100))
                        if valid.mean() > 0.05:
                            label = f"{scfg.get('label', name)} {ts}"
                            frames.append(RGBFrame(name, t, rgb, valid, label))
                            break
            else:
                raise ValueError(f"unknown reference_rgb type {typ!r}")
        except Exception as exc:  # noqa: BLE001
            LOG.warning("Reference RGB source %s skipped: %s", name, exc)
    frames.sort(key=lambda f: f.time)
    LOG.info("Reference RGB frames: %d", len(frames))
    return frames


def select_rgb(frames: list[RGBFrame], t: pd.Timestamp, max_age_hours: float, prefer: list[str] | None = None) -> RGBFrame | None:
    best, best_key = None, None
    for f in frames:
        dt = (t - f.time).total_seconds() / 3600.0
        if abs(dt) > max_age_hours:
            continue
        # prefer images at/before t, then the closest; then source preference order
        pref = prefer.index(f.source) if prefer and f.source in prefer else 99
        key = (0 if dt >= -0.5 else 1, abs(dt), pref)
        if best_key is None or key < best_key:
            best, best_key = f, key
    return best
