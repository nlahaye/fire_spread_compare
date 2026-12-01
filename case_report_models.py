"""Model adapters for multi-model case reports (Pyretechnics, ELMFIRE, CAWFE, ...).

Every model is exposed through the same small interface used by
``case_report_metrics`` and ``case_report_viz``:

    model.deck.start_time / hours_axis() / hours_to_tag() / tag_to_hours()
    model.deck.hourly / fields / percentiles / model_dir
    model.burned(pct, hours) -> bool mask on the analysis grid
    model.front(pct, hours)  -> bool mask
    model.toa(pct)           -> hours since that model's start, or None
    model.field_at(fld, pct, hours)

``hours`` are always relative to *that model's* start time. Use
``model.at_time(pct, t_utc)`` to work in absolute time when models start at
different times.

Supported model types (``models:`` list in the case YAML):

* ``deck``  any raster deck laid out like the EIS / Pyretechnics output
  (``<field>/<field>_<pct>_<hhh>.tif`` + ``time-of-arrival_<pct>.tif``). ELMFIRE
  runs exported through the EIS portal use this layout. For native ELMFIRE
  names, set ``file_regex``, ``toa_regex``, ``toa_units: seconds`` and
  ``field_map``.
* ``points_csv``  CAWFE fire output as point CSV(s) with ``LON`` / ``LAT``
  columns, as read by ``fire_compare_utils.cawfe_csv_to_raster``. Time comes
  from a column, the filename, or a fixed ``valid_hours`` / ``valid_time_utc``.
  It is deterministic, so the single member is labelled percentile 0 (the
  repository's ``"00"``).
* ``raster_series``  one burned-mask / arrival GeoTIFF per time step.
"""
from __future__ import annotations

import copy
import glob
import logging
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.warp import reproject, transform_bounds
from scipy.ndimage import binary_closing, binary_erosion, binary_fill_holes

from case_report_io import (
    DEFAULT_CONFIG, AnalysisGrid, SimOnGrid, apply_time_mode, deep_merge, discover_sim_deck, parse_time_from_name,
    fmt_time, sim_footprint_lonlat, sim_span_lonlat, to_utc,
)

LOG = logging.getLogger("case_report")

DETERMINISTIC_PCT = 0
MODEL_COLORS = {"Pyretechnics": "#ff7a00", "ELMFIRE": "#2ca02c", "CAWFE": "#9467bd"}
FALLBACK = ["#17becf", "#8c564b", "#e377c2", "#bcbd22"]


def model_color(name: str, i: int) -> str:
    return MODEL_COLORS.get(name, FALLBACK[i % len(FALLBACK)])


# --------------------------------------------------------------------------
# Deck-type models (Pyretechnics, ELMFIRE via EIS)
# --------------------------------------------------------------------------

class DeckModel(SimOnGrid):
    kind = "deck"

    def __init__(self, name: str, deck, grid: AnalysisGrid, sim_cfg: dict, color: str):
        super().__init__(deck, grid, sim_cfg)
        self.name, self.color = name, color

    @property
    def percentiles(self) -> list[int]:
        return self.deck.percentiles

    def rel_hours(self, t: pd.Timestamp) -> float:
        return (t - self.deck.start_time).total_seconds() / 3600.0

    def at_time(self, pct: int, t: pd.Timestamp, tol_h: float = 0.5):
        """(burned, front, hours) at absolute time t, or (None, None, None) outside the run."""
        rel = self.rel_hours(t)
        hrs = self.deck.hours_axis()
        if rel < min(hrs) - tol_h or rel > max(hrs) + tol_h:
            return None, None, None
        h = min(hrs, key=lambda x: abs(x - rel)) if self.burned_source != "toa" else min(max(rel, min(hrs)), max(hrs))
        if self.burned_source != "toa" and abs(h - rel) > tol_h:
            return None, None, None
        return self.burned(pct, h), self.front(pct, h), h


# --------------------------------------------------------------------------
# Snapshot-type models (CAWFE point CSV, mask series)
# --------------------------------------------------------------------------

@dataclass
class SnapshotDeck:
    """Deck-like index for models that only provide masks at a few times."""

    model_dir: Path
    start_time: pd.Timestamp
    times_h: list[float]
    hourly: dict = field(default_factory=dict)
    toa: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)
    hour_origin: int = 0
    tags: list = field(default_factory=list)

    @property
    def fields(self):
        return []

    @property
    def percentiles(self):
        return [DETERMINISTIC_PCT]

    def hours_axis(self, runtime_hours=None):
        return sorted(self.times_h)

    def hours_to_tag(self, hours: float) -> str:
        return f"{int(round(hours)):03d}"

    def tag_to_hours(self, tag: str) -> float:
        return float(int(tag))


class SnapshotModel:
    """Masks at discrete times (lon/lat or projected geometry or rasters)."""

    kind = "snapshots"

    def __init__(self, name: str, deck: SnapshotDeck, masks: dict[float, np.ndarray], color: str,
                 hold_hours: float = 0.0):
        self.name, self.deck, self.color = name, deck, color
        self._masks = masks
        self.hold_hours = hold_hours
        self.burned_source = "snapshots"
        self.front_source = "boundary"
        self.cfg = {}

    @property
    def percentiles(self):
        return [DETERMINISTIC_PCT]

    def _key(self, hours: float):
        ks = sorted(self._masks)
        best = min(ks, key=lambda k: abs(k - hours))
        if abs(best - hours) <= 0.51:
            return best
        earlier = [k for k in ks if k <= hours and hours - k <= self.hold_hours]
        return earlier[-1] if earlier else None

    def burned(self, pct: int, hours: float):
        k = self._key(hours)
        return None if k is None else self._masks[k]

    def front(self, pct: int, hours: float):
        b = self.burned(pct, hours)
        if b is None:
            return None
        return b & ~binary_erosion(b, iterations=1, border_value=0)

    def toa(self, pct: int):
        if len(self._masks) < 2:
            return None
        out = np.full(next(iter(self._masks.values())).shape, np.nan, dtype="float32")
        for k in sorted(self._masks, reverse=True):
            out[self._masks[k]] = k
        return out

    def field_at(self, fld, pct, hours):
        return None

    def rel_hours(self, t: pd.Timestamp) -> float:
        return (t - self.deck.start_time).total_seconds() / 3600.0

    def at_time(self, pct: int, t: pd.Timestamp, tol_h: float = 0.5):
        rel = self.rel_hours(t)
        ks = sorted(self._masks)
        if not ks:
            return None, None, None
        best = min(ks, key=lambda k: abs(k - rel))
        if abs(best - rel) > tol_h:
            return None, None, None
        return self.burned(pct, best), self.front(pct, best), best


def _points_to_mask(lon, lat, grid: AnalysisGrid, radius_m: float | None, mode: str, fill_holes: bool):
    pts = gpd.GeoSeries(gpd.points_from_xy(lon, lat), crs="EPSG:4326").to_crs(grid.crs)
    if len(pts) == 0:
        return np.zeros(grid.shape, bool), 0.0
    if radius_m is None:
        xy = np.c_[pts.x.values, pts.y.values]
        if len(xy) > 2:
            from scipy.spatial import cKDTree

            d, _ = cKDTree(xy).query(xy[: min(len(xy), 5000)], k=2)
            spacing = float(np.median(d[:, 1]))
        else:
            spacing = grid.dx_m
        radius_m = max(0.75 * spacing, 0.5 * grid.dx_m)
    if mode == "perimeter":
        from shapely import concave_hull
        from shapely.geometry import MultiPoint

        poly = concave_hull(MultiPoint(list(pts)), ratio=0.2)
        m = rasterize([(poly, 1)], out_shape=grid.shape, transform=grid.transform, dtype="uint8").astype(bool)
    else:
        geoms = pts.buffer(radius_m, 8)
        m = rasterize([(g, 1) for g in geoms], out_shape=grid.shape, transform=grid.transform,
                      dtype="uint8", all_touched=True).astype(bool)
        m = binary_closing(m, iterations=1)
    if fill_holes:
        m = binary_fill_holes(m)
    return m, radius_m


def _csv_files(mcfg: dict) -> list[str]:
    """``path`` may be one path/glob or a list of them; ``file_times`` keys are added too."""
    pats = mcfg.get("path") or []
    pats = [pats] if isinstance(pats, (str, os.PathLike)) else list(pats)
    pats += [k for k in (mcfg.get("file_times") or {}) if k not in pats]
    out = []
    for pat in pats:
        pat = str(pat)
        hits = sorted(glob.glob(pat)) if any(c in pat for c in "*?[") else ([pat] if os.path.exists(pat) else [])
        if not hits:
            LOG.warning("CAWFE/points_csv: nothing matches %s", pat)
        out += [h for h in hits if h not in out]
    return out


def _explicit_time(fp: str, mcfg: dict):
    """Valid time from ``file_times`` ({file path or name: local/UTC time string}), if given."""
    ft = mcfg.get("file_times") or {}
    for key in (fp, os.path.basename(fp)):
        if key in ft:
            return _localize(pd.Timestamp(ft[key]), mcfg)
    return None


def _read_csv_points(mcfg: dict):
    pattern = mcfg.get("path")
    files = _csv_files(mcfg)
    lon_c, lat_c = mcfg.get("lon_column", "LON"), mcfg.get("lat_column", "LAT")
    frames = []
    for fp in files:
        df = pd.read_csv(fp)
        if lon_c not in df or lat_c not in df:
            raise ValueError(f"{fp}: expected columns {lon_c}/{lat_c}, found {list(df.columns)[:12]}")
        df["_file"] = os.path.basename(fp)
        df["_path"] = fp
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f"No CSV files match {pattern}")
    return pd.concat(frames, ignore_index=True), lon_c, lat_c


def _localize(t: pd.Timestamp, mcfg: dict) -> pd.Timestamp:
    """Naive file/column time -> UTC using ``time_zone`` (IANA name, e.g. America/Los_Angeles) and
    ``time_offset_hours`` (added afterwards)."""
    tz = mcfg.get("time_zone")
    t = pd.Timestamp(t)
    if t.tzinfo is None:
        t = t.tz_localize(tz or "UTC", ambiguous="NaT", nonexistent="shift_forward")
    t = t.tz_convert("UTC")
    return t + pd.Timedelta(hours=float(mcfg.get("time_offset_hours", 0.0)))


def file_time(name: str, mcfg: dict, default_year: int | None) -> pd.Timestamp | None:
    """Time from a file name with ``time_regex`` / ``time_format``. All capture groups of the regex are
    concatenated before parsing (e.g. ``(\\d{4})_?(\\d{4})_?(\\d{4})`` + ``%Y%m%d%H%M``). Formats without a year
    (e.g. ``%m%d_%H%M``) take ``time_year`` or the simulation start year."""
    m = re.search(mcfg["time_regex"], name)
    if not m:
        return None
    # several capture groups are joined, so one regex can cover inconsistent separators
    s, fmt = "".join(g for g in m.groups() if g), mcfg.get("time_format")
    if fmt and "%Y" not in fmt and "%y" not in fmt:      # e.g. %m%d_%H%M: add the year before parsing
        year = mcfg.get("time_year") or default_year
        if year is None:
            raise ValueError(f"{name}: time_format has no year; set time_year")
        s, fmt = f"{int(year):04d}|{s}", f"%Y|{fmt}"
    try:
        t = pd.to_datetime(s, format=fmt) if fmt else pd.Timestamp(s)
    except Exception:  # noqa: BLE001
        return None
    return _localize(t, mcfg)


def points_csv_times(mcfg: dict, default_year: int | None) -> list[pd.Timestamp]:
    """Absolute valid times of a points_csv model, when they come from file names or valid_time_utc."""
    if mcfg.get("time_regex") or mcfg.get("file_times"):
        ts = []
        for f in _csv_files(mcfg):
            t = _explicit_time(f, mcfg)
            if t is None and mcfg.get("time_regex"):
                t = file_time(os.path.basename(f), mcfg, default_year)
            if t is not None:
                ts.append(t)
        return sorted(ts)
    if mcfg.get("valid_time_utc"):
        return [to_utc(mcfg["valid_time_utc"])]
    return []


def points_csv_footprint_lonlat(mcfg: dict):
    df, lon_c, lat_c = _read_csv_points(mcfg)
    return (float(df[lon_c].min()), float(df[lat_c].min()), float(df[lon_c].max()), float(df[lat_c].max()))


def load_points_csv_model(name: str, mcfg: dict, grid: AnalysisGrid, ref_start: pd.Timestamp, color: str,
                          ref_lon: float | None) -> SnapshotModel:
    df, lon_c, lat_c = _read_csv_points(mcfg)
    start = to_utc(mcfg["start_time_utc"]) if mcfg.get("start_time_utc") else ref_start
    for col, val in (mcfg.get("filter") or {}).items():
        df = df[df[col].isin(val if isinstance(val, list) else [val])]
    if mcfg.get("value_column"):
        df = df[pd.to_numeric(df[mcfg["value_column"]], errors="coerce") > float(mcfg.get("value_threshold", 0.0))]
    tc = mcfg.get("time_column")
    if tc:
        units = mcfg.get("time_units", "datetime")      # datetime | hours_since_start | minutes_since_start | seconds_since_start
        if units == "datetime" and mcfg.get("time_zone"):
            t = pd.to_datetime(df[tc]).map(lambda x: _localize(x, mcfg))
            df["_h"] = (t - start).dt.total_seconds() / 3600.0
        elif units == "datetime":
            t = apply_time_mode(pd.to_datetime(df[tc]), mcfg.get("time_mode", "utc"), ref_lon)
            df["_h"] = (t - start).dt.total_seconds() / 3600.0
        else:
            div = {"hours_since_start": 1.0, "minutes_since_start": 60.0, "seconds_since_start": 3600.0}[units]
            df["_h"] = pd.to_numeric(df[tc], errors="coerce") / div
        if mcfg.get("time_round_hours", 1.0):
            r = float(mcfg.get("time_round_hours", 1.0))
            df["_h"] = (df["_h"] / r).round() * r
    elif mcfg.get("time_regex") or mcfg.get("file_times"):
        hs = {}
        for fp in df["_path"].unique():
            f = os.path.basename(fp)
            t = _explicit_time(fp, mcfg)
            if t is None and mcfg.get("time_regex"):
                t = file_time(f, mcfg, start.year)
            if t is None:
                raise ValueError(f"{name}: no time for {f} (add it to file_times or fix time_regex)")
            LOG.info("Model %s: %s -> %s", name, f, fmt_time(t))
            hs[fp] = (t - start).total_seconds() / 3600.0
        df["_h"] = df["_path"].map(hs)
    elif mcfg.get("valid_time_utc"):
        df["_h"] = (to_utc(mcfg["valid_time_utc"]) - start).total_seconds() / 3600.0
    else:
        df["_h"] = float(mcfg.get("valid_hours", 12.0))
    cumulative = bool(mcfg.get("cumulative", True))
    masks, radius = {}, mcfg.get("point_radius_m")
    acc = None
    for h, g in sorted(df.groupby("_h"), key=lambda kv: kv[0]):
        m, radius = _points_to_mask(g[lon_c].values, g[lat_c].values, grid, radius, mcfg.get("points_are", "cells"),
                                    bool(mcfg.get("fill_holes", True)))
        acc = m if (acc is None or not cumulative) else (acc | m)
        masks[float(h)] = acc.copy()
    srcs = sorted(df["_path"].unique()) if "_path" in df else []
    deck = SnapshotDeck(model_dir=Path(srcs[0]).parent if srcs else Path("."), start_time=start, times_h=list(masks),
                        meta={"point_radius_m": radius, "n_points": int(len(df)), "files": srcs})
    LOG.info("Model %s (points_csv): %d time(s) %s, %d points, point radius %.0f m", name, len(masks),
             sorted(masks), len(df), radius or float("nan"))
    return SnapshotModel(name, deck, masks, color, float(mcfg.get("hold_hours", 0.0)))


def load_raster_series_model(name: str, mcfg: dict, grid: AnalysisGrid, ref_start: pd.Timestamp, color: str):
    start = to_utc(mcfg["start_time_utc"]) if mcfg.get("start_time_utc") else ref_start
    thr = float(mcfg.get("threshold", 0.0))
    masks = {}
    for fp in sorted(glob.glob(mcfg["path"])):
        t = parse_time_from_name(os.path.basename(fp), mcfg["time_regex"], mcfg.get("time_format"))
        if t is None:
            continue
        with rasterio.open(fp) as src:
            a = src.read(1, masked=True).astype("float32").filled(np.nan)
            dst = np.full(grid.shape, np.nan, "float32")
            reproject(a, dst, src_transform=src.transform, src_crs=src.crs, src_nodata=np.nan,
                      dst_transform=grid.transform, dst_crs=grid.crs, dst_nodata=np.nan, resampling=Resampling.max)
        masks[(t - start).total_seconds() / 3600.0] = np.isfinite(dst) & (dst > thr)
    if not masks:
        raise FileNotFoundError(f"{name}: no rasters match {mcfg['path']}")
    deck = SnapshotDeck(model_dir=Path(mcfg["path"]), start_time=start, times_h=list(masks))
    return SnapshotModel(name, deck, masks, color, float(mcfg.get("hold_hours", 0.0)))


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------

def model_sim_cfg(mcfg: dict) -> dict:
    """Deck-model config with the same defaults as the primary ``simulation`` block."""
    return deep_merge(DEFAULT_CONFIG["simulation"], {k: v for k, v in mcfg.items() if k not in ("type", "enabled", "color")})


def prepare_models(cfg: dict) -> list[dict]:
    """Discover decks / read footprints before the grid exists. Returns a list of specs."""
    specs = []
    for i, mcfg in enumerate(cfg.get("models") or []):
        if not mcfg.get("enabled", True):
            continue
        mcfg = dict(mcfg)
        name = mcfg.get("name", f"model{i}")
        typ = mcfg.get("type", "deck")
        try:
            if typ == "deck":
                scfg = model_sim_cfg(mcfg)
                deck = discover_sim_deck(scfg)
                fp = sim_footprint_lonlat(deck, scfg) or sim_span_lonlat(deck)
                specs.append({"name": name, "type": typ, "cfg": scfg, "deck": deck, "footprint": fp, "raw": mcfg})
            elif typ == "points_csv":
                y0 = None
                if cfg["simulation"].get("start_time_utc"):
                    y0 = to_utc(cfg["simulation"]["start_time_utc"]).year
                elif cfg["simulation"].get("submit_json"):
                    from case_report_io import load_submit_json
                    y0 = pd.Timestamp(int(load_submit_json(cfg["simulation"]["submit_json"])["start_epoch_s"]),
                                      unit="s").year
                specs.append({"name": name, "type": typ, "cfg": mcfg, "footprint": points_csv_footprint_lonlat(mcfg),
                              "times": points_csv_times(mcfg, y0), "raw": mcfg})
            elif typ == "raster_series":
                fps = sorted(glob.glob(mcfg["path"]))
                if not fps:
                    raise FileNotFoundError(mcfg["path"])
                with rasterio.open(fps[-1]) as src:
                    fp = transform_bounds(src.crs, "EPSG:4326", *src.bounds)
                specs.append({"name": name, "type": typ, "cfg": mcfg, "footprint": fp, "raw": mcfg})
            else:
                raise ValueError(f"unknown model type {typ!r}")
        except Exception as exc:  # noqa: BLE001
            if mcfg.get("required", False):
                raise
            LOG.warning("Model %s skipped: %s", name, exc)
    return specs


def build_models(cfg: dict, primary_deck, grid: AnalysisGrid, specs: list[dict]) -> list:
    """Primary simulation + extra models, all on ``grid``."""
    pname = cfg["simulation"].get("name", "Pyretechnics")
    models = [DeckModel(pname, primary_deck, grid, cfg["simulation"], model_color(pname, 0))]
    ref_lon = primary_deck.meta.get("center_lon")
    models[0].mcfg = {}
    for i, sp in enumerate(specs, start=1):
        color = sp["raw"].get("color") or model_color(sp["name"], i)
        try:
            if sp["type"] == "deck":
                models.append(DeckModel(sp["name"], sp["deck"], grid, sp["cfg"], color))
            elif sp["type"] == "points_csv":
                models.append(load_points_csv_model(sp["name"], sp["cfg"], grid, primary_deck.start_time, color, ref_lon))
            elif sp["type"] == "raster_series":
                models.append(load_raster_series_model(sp["name"], sp["cfg"], grid, primary_deck.start_time, color))
        except Exception as exc:  # noqa: BLE001
            if sp["raw"].get("required", False):
                raise
            LOG.warning("Model %s skipped: %s", sp["name"], exc)
            continue
        models[-1].mcfg = sp["raw"]
    return models


def model_cfg_view(cfg: dict, model) -> dict:
    """Copy of the case config with percentile settings resolved for one model."""
    c = copy.copy(cfg)
    pcts = model.percentiles
    want = int(cfg["simulation"]["primary_percentile"])
    prim = min(pcts, key=lambda p: abs(p - want))
    env = (cfg.get("_envelope") or (min(pcts), max(pcts)))
    env = (min(pcts, key=lambda p: abs(p - env[0])), min(pcts, key=lambda p: abs(p - env[1])))
    c["_percentiles"], c["_primary"], c["_envelope"] = pcts, prim, env
    tol = (getattr(model, "mcfg", None) or {}).get("match_tolerance_hours")
    if tol is not None:                       # e.g. CAWFE outputs that fall between FEDS/SAFD times
        c["matching"] = {**cfg["matching"], "tolerance_hours": float(tol)}
    return c


def models_time_span(models) -> tuple[pd.Timestamp, pd.Timestamp]:
    t0 = min(m.deck.start_time + pd.Timedelta(hours=min(m.deck.hours_axis())) for m in models)
    t1 = max(m.deck.start_time + pd.Timedelta(hours=max(m.deck.hours_axis())) for m in models)
    return t0, t1
