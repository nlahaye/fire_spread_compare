#!/usr/bin/env python3
"""Build a SYNTHETIC Pyretechnics deck and SYNTHETIC SAFD overpasses for testing case_report.py.

Nothing produced here is a model run or an observation. The deck is grown from
a real FEDS perimeter (anisotropic distance + diurnal rate + per-percentile
scaling) so the report pipeline can be exercised end to end before real EIS
outputs are at hand. The SAFD files reuse the real product layout (ArcView
``.hdr`` + 8-bit BIL on the 0.0035 deg CONUS lattice, VIIRS class codes), with
burned / active / cloud classes derived from interpolated FEDS perimeters.

    python tools/make_synthetic_case.py -y configs/case_report/glass_case_report.yaml \
        --deck-out demo/glass/pyretechnics-deck --safd-out demo/glass/safd
"""
from __future__ import annotations

import argparse
import logging
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_origin
from scipy.ndimage import distance_transform_edt, gaussian_filter
from shapely.geometry import mapping

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from case_report_io import load_case_config, load_feds_veda, load_submit_json, read_ehdr_header  # noqa: E402
from utils import read_yaml  # noqa: E402

LOG = logging.getLogger("synthetic")
SAFD_HDR = """;
;ArcView Image Information
;
NCOLS        {ncols}
NROWS         {nrows}
NBANDS         1
NBITS          8
LAYOUT         BIL
BYTEORDER      I
SKIPBYTES      0
MAPUNITS       DEGREES
ULXMAP        {ulx:.3f}
ULYMAP         {uly:.4f}
XDIM           {xdim:.6f}
YDIM           {ydim:.6f}
Sensor      {sensor}
Classes
     0: No Data
     1: Nighttime background
     2: Glint
     3: Water
     4: Cloud
     5: Land
     6: Unclassified
     7: Active fire
     8: Previous fire
     9: Previous fire under cloud
"""


def _smooth_noise(shape, sigma, rng):
    n = gaussian_filter(rng.standard_normal(shape), sigma)
    return n / (n.std() + 1e-9)


def _diurnal_cdf(start: pd.Timestamp, hours: int, lon: float, step=0.05):
    """Cumulative spread fraction vs hours: rate peaks ~15:00 local solar time."""
    t = np.arange(0, hours + step, step)
    loc = (start.hour + start.minute / 60 + lon / 15.0 + t) % 24
    w = 0.25 + np.clip(np.cos((loc - 15.0) / 24 * 2 * np.pi), 0, None) ** 2
    c = np.concatenate([[0], np.cumsum(0.5 * (w[1:] + w[:-1]) * step)])
    return t, c / c[-1]


def build_deck(cfg, feds, out: Path, res_m: float, pcts, area_scale: float, seed: int):
    sub = load_submit_json(cfg["simulation"].get("submit_json"))
    start = pd.Timestamp(int(sub["start_epoch_s"]), unit="s", tz="UTC")
    hours = int(sub.get("runtime_hours") or 12)
    crs = "EPSG:5070"
    snaps = [s for s in feds if s.perimeter is not None]
    s0 = min(snaps, key=lambda s: abs((s.time - start).total_seconds()))
    target_t = start + pd.Timedelta(hours=hours)
    s1 = min(snaps, key=lambda s: abs((s.time - target_t).total_seconds()))
    import geopandas as gpd

    g0 = gpd.GeoSeries([s0.perimeter], crs=feds_crs).to_crs(crs).iloc[0]
    g1 = gpd.GeoSeries([s1.perimeter], crs=feds_crs).to_crs(crs).iloc[0]
    ctr = gpd.GeoSeries.from_xy([sub["center_lon"]], [sub["center_lat"]], crs=4326).to_crs(crs).iloc[0]
    half = 40000.0
    w = h = int(2 * half / res_m)
    tr = from_origin(ctr.x - half, ctr.y + half, res_m, res_m)
    init = rasterize([(mapping(g0), 1)], out_shape=(h, w), transform=tr, dtype="uint8").astype(bool)
    rng = np.random.default_rng(seed)
    # anisotropy from the observed growth direction (centroid shift t0 -> t1)
    dx, dy = g1.centroid.x - g0.centroid.x, g1.centroid.y - g0.centroid.y
    theta = math.atan2(dy, dx)
    yy, xx = np.mgrid[0:h, 0:w]
    X = tr.c + (xx + 0.5) * res_m
    Y = tr.f - (yy + 0.5) * res_m
    dist = distance_transform_edt(~init) * res_m
    # direction of each cell from the nearest initial-perimeter cell, approximated by the centroid
    ang = np.arctan2(Y - g0.centroid.y, X - g0.centroid.x)
    aniso = 1.0 + 1.6 * np.clip(np.cos(ang - theta), 0, None) ** 1.5 + 0.15
    noise = np.exp(0.25 * _smooth_noise((h, w), 25, rng))
    d_eff = dist / (aniso * noise)
    d_eff[init] = 0.0
    obs_new_km2 = max(5.0, (g1.area - g0.area) / 1e6) * area_scale
    tt, cdf = _diurnal_cdf(start, hours, sub["center_lon"])
    px_km2 = (res_m / 1000) ** 2
    out.mkdir(parents=True, exist_ok=True)
    flat = np.sort(d_eff[~init])
    fields = {"hours-since-burned": None, "flame-length": None, "spread-rate": None, "crown-fire": None}
    for f in fields:
        (out / f).mkdir(exist_ok=True)
    prof = dict(driver="GTiff", height=h, width=w, count=1, dtype="float32", crs=crs, transform=tr,
                compress="deflate", predictor=3, tiled=True, nodata=None)
    lo_p, hi_p = min(pcts), max(pcts)
    fl_base = 1.5 + 6 * np.clip(0.5 + 0.4 * _smooth_noise((h, w), 15, rng), 0, 1.5)
    for p in pcts:
        k = 0.45 + 1.25 * (p - lo_p) / max(1, hi_p - lo_p)          # area multiplier across percentiles
        n_new = int(min(len(flat) - 1, obs_new_km2 * k / px_km2))
        d_star = flat[n_new]
        frac = np.clip(d_eff / d_star, 0, None)
        toa = np.interp(frac, cdf, tt, right=np.nan)
        toa[frac > 1] = np.nan
        toa[init] = 0.0
        with rasterio.open(out / f"time-of-arrival_{p}.tif", "w", **prof) as dst:
            dst.write(np.where(np.isfinite(toa), toa, -1.0).astype("float32"), 1)
        for hr in range(hours + 1):
            tag = f"{hr + 1:03d}"
            burned = np.isfinite(toa) & (toa <= hr)
            active = np.isfinite(toa) & (toa <= hr) & (toa > hr - 1)
            hsb = np.where(burned, hr - np.nan_to_num(toa), 0).astype("float32")
            fl = np.where(active, fl_base * (0.7 + 0.6 * k / 1.7), 0).astype("float32")
            sr = np.where(active, 3 + 12 * fl / 10, 0).astype("float32")
            cf = np.where(active & (fl > 6), 2.0, np.where(active & (fl > 4), 1.0, 0)).astype("float32")
            for name, arr in (("hours-since-burned", hsb), ("flame-length", fl), ("spread-rate", sr), ("crown-fire", cf)):
                with rasterio.open(out / name / f"{name}_{p}_{tag}.tif", "w", **prof) as dst:
                    dst.write(arr, 1)
        LOG.info("deck p%d: final area %.1f km2", p, float((np.isfinite(toa)).sum()) * px_km2)
    (out / "SYNTHETIC_README.txt").write_text(
        "SYNTHETIC deck generated by tools/make_synthetic_case.py for pipeline testing only.\n"
        f"Grown from FEDS perimeter at {s0.time} toward FEDS {s1.time}; area scale {area_scale}.\n")
    return start, hours


def _interp_perimeter(snaps, t, lattice):
    """Signed-distance interpolation of FEDS perimeters to time t on the SAFD lattice."""
    tr, shp = lattice
    before = [s for s in snaps if s.time <= t]
    after = [s for s in snaps if s.time > t]
    ras = lambda g: rasterize([(mapping(g), 1)], out_shape=shp, transform=tr, dtype="uint8").astype(bool)
    if not before:
        return ras(after[0].perimeter), None
    a = before[-1]
    if not after:
        return ras(a.perimeter), ras(a.perimeter)
    b = after[0]
    ma, mb = ras(a.perimeter), ras(b.perimeter) | ras(a.perimeter)
    f = (t - a.time).total_seconds() / max(1, (b.time - a.time).total_seconds())
    sd = lambda m: distance_transform_edt(~m) - distance_transform_edt(m)
    s = (1 - f) * sd(ma) + f * sd(mb)
    return s <= 0, ma


def build_safd(feds, out: Path, times, sensor: str, seed: int, full_conus: bool, center):
    import geopandas as gpd

    xdim = ydim = 0.0035
    ulx, uly, ncols, nrows = -125.0, 50.0, 16571, 7143
    snaps = [s for s in feds if s.perimeter is not None]
    snaps = [type(s)(**{**s.__dict__, "perimeter": gpd.GeoSeries([s.perimeter], crs=feds_crs).to_crs(4326).iloc[0]})
             for s in snaps]
    # work on a ~1 deg window of the CONUS lattice, then embed
    c0 = int((center[0] - 0.6 - ulx) / xdim)
    r0 = int((uly - (center[1] + 0.6)) / ydim)
    wn = int(1.2 / xdim)
    tr = from_origin(ulx + c0 * xdim - 0.5 * xdim, uly - r0 * ydim + 0.5 * ydim, xdim, ydim)
    rng = np.random.default_rng(seed)
    out.mkdir(parents=True, exist_ok=True)
    for t in times:
        burned, prev = _interp_perimeter(snaps, t, (tr, (wn, wn)))
        edge = burned & (distance_transform_edt(burned) <= 1.5)
        new = edge if prev is None else edge & ~prev
        active = new & (rng.random(new.shape) < 0.75)
        loc_h = (t.hour + t.minute / 60 + center[0] / 15) % 24
        night = not (6 <= loc_h <= 19)
        a = np.full((wn, wn), 1 if night else 5, np.uint8)
        cloud = _smooth_noise((wn, wn), 18, rng) > 1.4
        a[cloud] = 4
        a[burned] = 8
        a[burned & cloud] = 9
        a[active & ~cloud] = 7
        name = f"SAFD_{t:%Y%m%d_%H%M%S}"
        hdr = out / f"{name}.hdr"
        if full_conus:
            hdr.write_text(SAFD_HDR.format(ncols=ncols, nrows=nrows, ulx=ulx, uly=uly, xdim=xdim, ydim=ydim, sensor=sensor))
            mm = np.memmap(out / f"{name}.bil", dtype="u1", mode="w+", shape=(nrows, ncols))
            mm[:] = 0
            mm[r0:r0 + wn, c0:c0 + wn] = a
            mm.flush()
            del mm
        else:
            hdr.write_text(SAFD_HDR.format(ncols=wn, nrows=wn, ulx=ulx + c0 * xdim, uly=uly - r0 * ydim,
                                           xdim=xdim, ydim=ydim, sensor=sensor))
            a.tofile(out / f"{name}.bil")
        assert read_ehdr_header(hdr)["NCOLS"] in (ncols, wn)
        LOG.info("SAFD %s: burned %d px, active %d px, cloud %.0f%%", name, burned.sum(), active.sum(), 100 * cloud.mean())
    (out / "SYNTHETIC_README.txt").write_text(
        "SYNTHETIC SAFD-format files (tools/make_synthetic_case.py) derived from interpolated FEDS perimeters. "
        "Not observations.\n")


def to_elmfire_style(deck: Path):
    """Turn a synthetic deck into an ELMFIRE-like one: TOA in seconds, model-specific field name."""
    for fp in deck.glob("time-of-arrival_*.tif"):
        with rasterio.open(fp) as src:
            a, prof = src.read(1), src.profile
        with rasterio.open(fp, "w", **prof) as dst:
            dst.write(np.where(a >= 0, a * 3600.0, -1.0).astype("float32"), 1)
    src_dir, dst_dir = deck / "flame-length", deck / "flame-length-m"
    if src_dir.exists():
        dst_dir.mkdir(exist_ok=True)
        for fp in src_dir.glob("*.tif"):
            fp.rename(dst_dir / fp.name.replace("flame-length_", "flame-length-m_"))
        src_dir.rmdir()
    (deck / "SYNTHETIC_README.txt").write_text(
        "SYNTHETIC ELMFIRE-style deck (tools/make_synthetic_case.py): TOA in seconds, field 'flame-length-m'.\n")


def write_cawfe_csv(tmp_deck: Path, out_csv: Path, pct: int, hours):
    """CAWFE-like burned-point CSV (LON, LAT, HOUR) sampled from a synthetic deck at ~0.0027 deg spacing."""
    import geopandas as gpd

    with rasterio.open(tmp_deck / f"time-of-arrival_{pct}.tif") as src:
        toa, tr, crs = src.read(1), src.transform, src.crs
    step = 2  # 120 m deck -> ~240 m (~0.0027 deg) points
    rows = []
    for hr in hours:
        r, c = np.nonzero((toa >= 0) & (toa <= hr))
        keep = (r % step == 0) & (c % step == 0)
        x, y = rasterio.transform.xy(tr, r[keep], c[keep])
        ll = gpd.GeoSeries(gpd.points_from_xy(x, y), crs=crs).to_crs(4326)
        rows.append(pd.DataFrame({"LON": ll.x.round(5), "LAT": ll.y.round(5), "HOUR": hr}))
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(rows).to_csv(out_csv, index=False)
    LOG.info("CAWFE csv %s: %d points at hours %s", out_csv, sum(len(r) for r in rows), list(hours))


feds_crs = None


def main(argv=None):
    global feds_crs
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("-y", "--yaml", required=True, help="case_report YAML (uses simulation.submit_json and its FEDS block)")
    ap.add_argument("--deck-out", required=True)
    ap.add_argument("--safd-out")
    ap.add_argument("--res-m", type=float, default=120.0)
    ap.add_argument("--pcts", default="10,20,30,40,50,60,70,80,90,99")
    ap.add_argument("--area-scale", type=float, default=0.85)
    ap.add_argument("--safd-times", default="", help="comma list of UTC times; default = VIIRS-like overpasses")
    ap.add_argument("--full-conus", action="store_true", help="write full 16571x7143 SAFD rasters (118 MB each)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--elmfire-out", help="also write an ELMFIRE-style synthetic deck (TOA in seconds)")
    ap.add_argument("--elmfire-pcts", default="10,30,50,70,90")
    ap.add_argument("--elmfire-area-scale", type=float, default=1.15)
    ap.add_argument("--cawfe-out", help="also write a CAWFE-style burned-point CSV (LON, LAT, HOUR)")
    ap.add_argument("--cawfe-hours", default="3,6,9,12")
    ap.add_argument("--cawfe-area-scale", type=float, default=1.8)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_case_config(read_yaml(a.yaml))
    sub = load_submit_json(cfg["simulation"]["submit_json"])
    ocfg = next(o for o in cfg["observations"] if o.get("type") in ("feds_veda",) and o.get("enabled", True))
    start = pd.Timestamp(int(sub["start_epoch_s"]), unit="s", tz="UTC")
    hours = int(sub.get("runtime_hours") or 12)
    feds_crs = "EPSG:4326"
    feds = load_feds_veda(dict(ocfg), feds_crs, sub["center_lon"], sub["center_lat"],
                          (start, start + pd.Timedelta(hours=hours)), Path(cfg["output_dir"]) / "_cache")
    build_deck(cfg, feds, Path(a.deck_out), a.res_m, [int(p) for p in a.pcts.split(",")], a.area_scale, a.seed)
    if a.elmfire_out:
        build_deck(cfg, feds, Path(a.elmfire_out), a.res_m, [int(p) for p in a.elmfire_pcts.split(",")],
                   a.elmfire_area_scale, a.seed + 11)
        to_elmfire_style(Path(a.elmfire_out))
    if a.cawfe_out:
        import tempfile, shutil

        tmp = Path(tempfile.mkdtemp())
        build_deck(cfg, feds, tmp, a.res_m, [50], a.cawfe_area_scale, a.seed + 23)
        write_cawfe_csv(tmp, Path(a.cawfe_out), 50, [int(h) for h in a.cawfe_hours.split(",")])
        shutil.rmtree(tmp)
    if a.safd_out:
        if a.safd_times:
            times = [pd.Timestamp(x, tz="UTC") for x in a.safd_times.split(",")]
        else:  # S-NPP-like ~13:30 / ~01:30 local solar overpasses around the window
            off = -sub["center_lon"] / 15.0
            day0 = (start - pd.Timedelta(hours=24)).normalize()
            times = []
            for d in range(4):
                for lh in (1.6, 13.6):
                    t = day0 + pd.Timedelta(days=d, hours=lh + off)
                    if start - pd.Timedelta(hours=14) <= t <= start + pd.Timedelta(hours=hours + 14):
                        times.append(t.round("min"))
        build_safd(feds, Path(a.safd_out), times, "NPP", a.seed, a.full_conus, (sub["center_lon"], sub["center_lat"]))


if __name__ == "__main__":
    main()
