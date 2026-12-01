"""Quantitative comparison of a simulation deck against fire observations.

Produces tidy pandas tables (one row per item) that the case report writes as
CSV / Markdown / JSON:

* ``hourly_simulation``  per percentile and hour: burned area, growth, front
  length and statistics of every simulated field over the active cells,
* ``observations``        per source and snapshot: area, perimeter, front length,
* ``matchups``            per source, matched snapshot and percentile: overlap
  scores (IoU, Dice, precision/recall), area bias, boundary and front
  distances (km), ensemble-envelope coverage, arrival-time bias, and the
  existing repository metrics (SSIM, convex-hull IoU/SSIM, Hausdorff),
* ``intervals``           per source, consecutive snapshot pairs: observed vs
  simulated growth over the same interval.

Pixel-count metrics in ``fire_compare_utils`` are reused so numbers match
``compare_flines.py``; distances are additionally reported in kilometres.
"""
from __future__ import annotations

import logging
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import binary_erosion, distance_transform_edt

from fire_compare_utils import summarize_binary_pair, write_difference_tif
from case_report_io import (
    AnalysisGrid, ObservationSource, ObsSnapshot, SimOnGrid, fmt_time, rasterize_on_grid,
)

LOG = logging.getLogger("case_report")


# --------------------------------------------------------------------------
# Primitive metrics
# --------------------------------------------------------------------------

def _safe_div(a, b):
    return float(a) / float(b) if b else float("nan")


def overlap_scores(sim: np.ndarray, obs: np.ndarray, px_km2: float, prefix: str = "") -> dict:
    sim = sim.astype(bool)
    obs = obs.astype(bool)
    tp = int(np.sum(sim & obs))
    fp = int(np.sum(sim & ~obs))
    fn = int(np.sum(~sim & obs))
    s_area, o_area = (tp + fp) * px_km2, (tp + fn) * px_km2
    d = {
        "iou": _safe_div(tp, tp + fp + fn),
        "dice": _safe_div(2 * tp, 2 * tp + fp + fn),
        "precision": _safe_div(tp, tp + fp),
        "recall": _safe_div(tp, tp + fn),
        "sim_area_km2": s_area,
        "obs_area_km2": o_area,
        "overlap_area_km2": tp * px_km2,
        "overpred_area_km2": fp * px_km2,
        "underpred_area_km2": fn * px_km2,
        "area_ratio": _safe_div(s_area, o_area),
        "area_bias_pct": 100.0 * (s_area - o_area) / o_area if o_area else float("nan"),
    }
    return {f"{prefix}{k}": v for k, v in d.items()}


def boundary(mask: np.ndarray) -> np.ndarray:
    mask = mask.astype(bool)
    return mask & ~binary_erosion(mask, iterations=1, border_value=0)


def directed_distances_km(a_pix: np.ndarray, b_pix: np.ndarray, grid: AnalysisGrid) -> np.ndarray:
    """Distance (km) from every True pixel of ``a_pix`` to the nearest True pixel of ``b_pix``."""
    if not a_pix.any() or not b_pix.any():
        return np.array([])
    edt = distance_transform_edt(~b_pix, sampling=(grid.dy_m, grid.dx_m))
    return edt[a_pix] / 1000.0


def distance_summary(obs_pix: np.ndarray, sim_pix: np.ndarray, grid: AnalysisGrid, prefix: str,
                     tol_km: float) -> dict:
    o2s = directed_distances_km(obs_pix, sim_pix, grid)
    s2o = directed_distances_km(sim_pix, obs_pix, grid)
    nan = float("nan")
    out = {
        f"{prefix}obs_to_sim_mean_km": float(o2s.mean()) if o2s.size else nan,
        f"{prefix}obs_to_sim_median_km": float(np.median(o2s)) if o2s.size else nan,
        f"{prefix}obs_to_sim_p90_km": float(np.percentile(o2s, 90)) if o2s.size else nan,
        f"{prefix}sim_to_obs_mean_km": float(s2o.mean()) if s2o.size else nan,
        f"{prefix}sim_to_obs_p90_km": float(np.percentile(s2o, 90)) if s2o.size else nan,
        f"{prefix}mean_sym_km": float(0.5 * (o2s.mean() + s2o.mean())) if o2s.size and s2o.size else nan,
        f"{prefix}hausdorff_km": float(max(o2s.max(), s2o.max())) if o2s.size and s2o.size else nan,
        f"{prefix}obs_within_tol_frac": float(np.mean(o2s <= tol_km)) if o2s.size else nan,
        f"{prefix}sim_within_tol_frac": float(np.mean(s2o <= tol_km)) if s2o.size else nan,
    }
    return out


def front_length_km(front_pix: np.ndarray, grid: AnalysisGrid) -> float:
    """Approximate length of a 1-pixel-wide front (pixel count x mean pixel size)."""
    return float(front_pix.sum()) * 0.5 * (grid.dx_m + grid.dy_m) / 1000.0


def _geom_length_km(g) -> float:
    if g is None or g.is_empty:
        return float("nan")
    return g.length / 1000.0


def _geom_area_km2(g) -> float:
    if g is None or g.is_empty:
        return float("nan")
    return g.area / 1.0e6


# --------------------------------------------------------------------------
# Matching observations to simulation hours
# --------------------------------------------------------------------------

def match_snapshots(src: ObservationSource, sim: SimOnGrid, default_tol_h: float,
                    include_outside: bool = False) -> list[tuple[ObsSnapshot, float, float]]:
    """Return (snapshot, sim_hours, dt_hours) for every matched snapshot.

    ``match.mode: nearest`` (default) pairs a snapshot with the nearest
    simulation hour inside ``tolerance_hours``. ``match.mode: explicit`` uses a
    list of ``{obs_index | obs_time, sim_tag | sim_hours}`` pairs, which
    reproduces the legacy ``fcompare`` / ``compare_tint`` settings.
    """
    deck = sim.deck
    hours = deck.hours_axis()
    h_min, h_max = min(hours), max(hours)
    mcfg = src.match_cfg or {}
    tol = float(mcfg.get("tolerance_hours", default_tol_h))
    out = []
    if mcfg.get("mode") == "explicit":
        for pair in mcfg.get("pairs", []):
            if "obs_index" in pair:
                snap = next((s for s in src.snapshots if s.index == int(pair["obs_index"])), None)
            else:
                t = pd.Timestamp(pair["obs_time"], tz="UTC")
                snap = min(src.snapshots, key=lambda s: abs((s.time - t).total_seconds()), default=None)
            if snap is None:
                continue
            h = deck.tag_to_hours(str(pair["sim_tag"])) if "sim_tag" in pair else float(pair["sim_hours"])
            dt = (snap.time - deck.start_time).total_seconds() / 3600.0 - h
            out.append((snap, h, dt))
        return out
    for snap in src.snapshots:
        rel = (snap.time - deck.start_time).total_seconds() / 3600.0
        if not include_outside and (rel < h_min - tol or rel > h_max + tol):
            continue
        h = min(hours, key=lambda x: abs(x - rel))
        if abs(h - rel) <= tol:
            out.append((snap, h, rel - h))
    return out


def initial_snapshot(src: ObservationSource, sim: SimOnGrid, tol_h: float) -> ObsSnapshot | None:
    """Snapshot that represents the simulation's starting state (nearest to t0)."""
    best = None
    for s in src.snapshots:
        if s.perimeter is None:
            continue
        dt = abs((s.time - sim.deck.start_time).total_seconds()) / 3600.0
        if dt <= tol_h and (best is None or dt < best[0]):
            best = (dt, s)
    return best[1] if best else None


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------

def hourly_simulation_table(sim: SimOnGrid, grid: AnalysisGrid, percentiles: list[int]) -> pd.DataFrame:
    rows = []
    deck = sim.deck
    for pct in percentiles:
        prev_area, prev_h = None, None
        for h in deck.hours_axis():
            b = sim.burned(pct, h)
            if b is None:
                continue
            f = sim.front(pct, h)
            area = float(b.sum()) * grid.pixel_area_km2
            row = {
                "percentile": pct, "sim_hours": h, "sim_tag": deck.hours_to_tag(h),
                "time_utc": fmt_time(deck.start_time + pd.Timedelta(hours=h)),
                "burned_area_km2": area,
                "growth_km2": (area - prev_area) if prev_area is not None else float("nan"),
                "growth_rate_km2_per_h": ((area - prev_area) / (h - prev_h)) if prev_area is not None and h > prev_h else float("nan"),
                "front_length_km": front_length_km(f, grid) if f is not None else float("nan"),
                "active_area_km2": float(f.sum()) * grid.pixel_area_km2 if f is not None else float("nan"),
            }
            active = f if f is not None and f.any() else b
            for fld in deck.fields:
                a = sim.field_at(fld, pct, h)
                if a is None:
                    continue
                vals = a[active & np.isfinite(a)]
                vals_pos = vals[vals > 0]
                key = fld.replace("-", "_")
                row[f"{key}_mean_active"] = float(vals_pos.mean()) if vals_pos.size else 0.0
                row[f"{key}_p90_active"] = float(np.percentile(vals_pos, 90)) if vals_pos.size else 0.0
                row[f"{key}_max"] = float(np.nanmax(a)) if np.isfinite(a).any() else float("nan")
                if fld == "crown-fire":
                    row["crown_fire_frac_active"] = float(np.mean(vals > 0)) if vals.size else 0.0
            rows.append(row)
            prev_area, prev_h = area, h
    return pd.DataFrame(rows)


def observations_table(sources: list[ObservationSource], sim: SimOnGrid) -> pd.DataFrame:
    rows = []
    for src in sources:
        for s in src.snapshots:
            rel = (s.time - sim.deck.start_time).total_seconds() / 3600.0
            row = {
                "source": src.name, "obs_index": s.index, "time_utc": fmt_time(s.time),
                "hours_from_sim_start": rel,
                "perimeter_area_km2": _geom_area_km2(s.perimeter),
                "perimeter_length_km": _geom_length_km(s.perimeter.boundary) if s.perimeter is not None else float("nan"),
                "front_length_km": _geom_length_km(s.front),
                "has_detections": s.detections is not None,
            }
            for k, v in (s.attrs or {}).items():
                if isinstance(v, (int, float, str)) or v is None:
                    row[f"attr_{k}"] = v
            rows.append(row)
    return pd.DataFrame(rows)


def compute_matchups(sim: SimOnGrid, sources: list[ObservationSource], grid: AnalysisGrid,
                     cfg: dict, raster_dir: Path | None = None) -> pd.DataFrame:
    scfg, mcfg, metcfg = cfg["simulation"], cfg["matching"], cfg["metrics"]
    percentiles = cfg["_percentiles"]
    env_lo, env_hi = cfg["_envelope"]
    tol_km = float(metcfg["front_tolerance_km"])
    px = grid.pixel_area_km2
    rows = []
    for src in sources:
        pairs = match_snapshots(src, sim, float(mcfg["tolerance_hours"]), bool(mcfg["include_outside_window"]))
        init = initial_snapshot(src, sim, float(mcfg["tolerance_hours"])) if metcfg.get("growth_metrics", True) else None
        if init is None and metcfg.get("growth_metrics", True) and src.linked_to:
            # linked source without its own start-time snapshot (e.g. SAFD): use the reference's start perimeter
            ref = next((x for x in sources if x.name == src.linked_to), None)
            init = initial_snapshot(ref, sim, float(mcfg["tolerance_hours"])) if ref is not None else None
        init_mask = rasterize_on_grid(init.perimeter, grid) if init is not None else None
        for snap, h, dt in pairs:
            obs_perim = rasterize_on_grid(snap.perimeter, grid) if snap.perimeter is not None else None
            obs_front = rasterize_on_grid(snap.front, grid, all_touched=True) if snap.front is not None else None
            obs_det = rasterize_on_grid(snap.detections, grid, all_touched=True) if snap.detections is not None else None
            is_initial = init is not None and snap is init
            valid = None
            if snap.invalid is not None and metcfg.get("mask_invalid_obs", True):
                inv = rasterize_on_grid(snap.invalid, grid)
                valid = ~inv if obs_perim is None else (~inv | obs_perim)
            env_lo_m = sim.burned(env_lo, h)
            env_hi_m = sim.burned(env_hi, h)
            for pct in percentiles:
                b = sim.burned(pct, h)
                if b is None:
                    continue
                f = sim.front(pct, h)
                row = {
                    "source": src.name, "obs_index": snap.index, "obs_time_utc": fmt_time(snap.time),
                    "sim_hours": h, "sim_tag": sim.deck.hours_to_tag(h), "dt_hours": dt,
                    "percentile": pct, "is_initial_state": is_initial,
                    "obs_geometry": "+".join(k for k, v in (("perimeter", obs_perim), ("front", obs_front),
                                                             ("detections", obs_det)) if v is not None),
                }
                if valid is not None:
                    row["obs_invalid_over_sim_frac"] = float((b & ~valid).sum() / max(1, b.sum()))
                    b_eval = b & valid
                else:
                    b_eval = b
                if obs_perim is not None and obs_perim.any():
                    row.update(overlap_scores(b_eval, obs_perim, px))
                    row.update(distance_summary(boundary(obs_perim), boundary(b), grid, "perim_", tol_km))
                    legacy, _, _ = summarize_binary_pair(b.astype(np.int16), obs_perim.astype(np.int16), grid.transform)
                    row["ssim"] = legacy.get("SSIM")
                    row["ch_iou"] = legacy.get("ch_IoU")
                    row["ch_ssim"] = legacy.get("ch_SSIM")
                    row["hausdorff_px"] = legacy.get("hausdorff")
                    if env_lo_m is not None and env_hi_m is not None:
                        n_obs = obs_perim.sum()
                        row["obs_in_envelope_hi_frac"] = float((obs_perim & env_hi_m).sum() / n_obs)
                        row["obs_in_envelope_lo_frac"] = float((obs_perim & env_lo_m).sum() / n_obs)
                        row["obs_outside_envelope_km2"] = float((obs_perim & ~env_hi_m).sum()) * px
                        row["envelope_width_km2"] = float((env_hi_m & ~env_lo_m).sum()) * px
                    if init_mask is not None and not is_initial:
                        sim_new = b_eval & ~init_mask
                        obs_new = obs_perim & ~init_mask
                        if obs_new.any() or sim_new.any():
                            row.update(overlap_scores(sim_new, obs_new, px, prefix="growth_"))
                    toa = sim.toa(pct)
                    if toa is not None:
                        # arrival time is judged on the observed perimeter edge (where the fire is at obs time);
                        # unreached fraction on all newly burned observed cells
                        grown = obs_perim & ~init_mask if (init_mask is not None and not is_initial) else obs_perim
                        target = boundary(obs_perim) & grown
                        obs_rel_h = (snap.time - sim.deck.start_time).total_seconds() / 3600.0
                        if grown.any():
                            row["obs_unreached_frac"] = float(1 - (grown & np.isfinite(toa)).sum() / grown.sum())
                        reached = target & np.isfinite(toa)
                        if target.any() and reached.any():
                            err = toa[reached] - obs_rel_h
                            row["arrival_bias_h"] = float(np.median(err))
                            row["arrival_mae_h"] = float(np.mean(np.abs(err)))
                            row["sim_late_frac"] = float(np.mean(err > 0))
                            row["edge_unreached_frac"] = float(1 - reached.sum() / target.sum())
                    if raster_dir is not None and metcfg.get("write_agreement_rasters") and pct == cfg["_primary"]:
                        tag = f"{src.name}_{snap.time:%Y%m%dT%H%M}_p{pct}"
                        write_difference_tif(b.astype(np.int16), obs_perim.astype(np.int16), grid.transform,
                                             grid.crs.to_wkt(), raster_dir / f"agreement_{tag}.tif",
                                             {"mIoU": row["iou"], "SSIM": row.get("ssim"),
                                              "ch_IoU": row.get("ch_iou"), "ch_SSIM": row.get("ch_ssim"),
                                              "hausdorff": row.get("hausdorff_px")})
                if obs_front is not None and obs_front.any() and f is not None:
                    row.update(distance_summary(obs_front, f, grid, "front_", tol_km))
                    row["obs_front_length_km"] = _geom_length_km(snap.front)
                    row["sim_front_length_km"] = front_length_km(f, grid)
                    if obs_perim is None:
                        # legacy compare_flines behaviour: rasterised front vs simulated mask
                        row.update(overlap_scores(b, obs_front, px, prefix="frontmask_"))
                if obs_det is not None and obs_det.any():
                    n = obs_det.sum()
                    row["det_in_burned_frac"] = float((obs_det & b).sum() / n)
                    row["det_near_front_frac"] = float(np.mean(directed_distances_km(obs_det, f if f is not None and f.any() else boundary(b), grid) <= tol_km))
                    d2b = directed_distances_km(obs_det & ~b, b, grid)
                    row["det_outside_mean_dist_km"] = float(d2b.mean()) if d2b.size else 0.0
                rows.append(row)
    return pd.DataFrame(rows)


def obs_crosscheck_table(sources: list[ObservationSource], grid: AnalysisGrid, sim: SimOnGrid, cfg: dict) -> pd.DataFrame:
    """Observation-to-observation consistency (e.g. SAFD vs FEDS, both VIIRS-derived).

    For every snapshot of a linked source the nearest-in-time snapshot of its
    reference source is compared: burned-area overlap (cloud/no-data masked),
    perimeter and front distances, and where the active-fire pixels fall relative
    to the reference perimeter / fire line. Only snapshots within the simulation
    window +- ``crosscheck.window_pad_hours`` are used.
    """
    ccfg = cfg.get("crosscheck") or {}
    tol_h = float(ccfg.get("tolerance_hours", 12.0))
    pad = float(ccfg.get("window_pad_hours", 12.0))
    tol_km = float(cfg["metrics"]["front_tolerance_km"])
    hours = sim.deck.hours_axis()
    t0 = sim.deck.start_time + pd.Timedelta(hours=min(hours) - pad)
    t1 = sim.deck.start_time + pd.Timedelta(hours=max(hours) + pad)
    by = {s.name: s for s in sources}
    pairs = [(s.name, s.linked_to) for s in sources if s.linked_to in by]
    pairs += [tuple(p) for p in ccfg.get("pairs", []) if tuple(p) not in pairs and p[0] in by and p[1] in by]
    px = grid.pixel_area_km2
    rows = []
    for test_name, ref_name in pairs:
        test, ref = by[test_name], by[ref_name]
        refs = [r for r in ref.snapshots if r.perimeter is not None or r.front is not None]
        if not refs:
            continue
        for s in test.snapshots:
            if not (t0 <= s.time <= t1):
                continue
            r = min(refs, key=lambda r: abs((r.time - s.time).total_seconds()))
            dt = (s.time - r.time).total_seconds() / 3600.0
            if abs(dt) > tol_h:
                continue
            row = {"test_source": test_name, "ref_source": ref_name, "test_time_utc": fmt_time(s.time),
                   "ref_time_utc": fmt_time(r.time), "dt_hours": dt,
                   "hours_from_sim_start": (s.time - sim.deck.start_time).total_seconds() / 3600.0}
            for k in ("sensor", "cloud_frac", "invalid_frac", "n_active_px"):
                if k in s.attrs:
                    row[f"test_{k}"] = s.attrs[k]
            tp = rasterize_on_grid(s.perimeter, grid) if s.perimeter is not None else None
            rp = rasterize_on_grid(r.perimeter, grid) if r.perimeter is not None else None
            valid = None
            if s.invalid is not None:
                valid = ~rasterize_on_grid(s.invalid, grid)
                if tp is not None:
                    valid |= tp
                if rp is not None:
                    row["ref_area_obscured_frac"] = float((rp & ~valid).sum() / max(1, rp.sum()))
            if tp is not None and rp is not None and rp.any():
                rpv = rp & valid if valid is not None else rp
                sc = overlap_scores(tp, rpv, px)
                # overlap_scores(sim, obs): here "sim" = test source, "obs" = reference source
                row.update({f"perim_{k}": v for k, v in sc.items()})
                row.update(distance_summary(boundary(rp), boundary(tp), grid, "perim_", tol_km))
            if s.detections is not None:
                det = rasterize_on_grid(s.detections, grid, all_touched=True)
                if det.any():
                    row["test_active_km2"] = float(det.sum()) * px
                    if rp is not None:
                        row["active_inside_ref_perim_frac"] = float((det & rp).sum() / det.sum())
                    if r.front is not None:
                        rf = rasterize_on_grid(r.front, grid, all_touched=True)
                        if rf.any():
                            d = directed_distances_km(det, rf, grid)
                            row["active_to_ref_front_median_km"] = float(np.median(d))
                            row["active_near_ref_front_frac"] = float(np.mean(d <= tol_km))
            if s.front is not None and r.front is not None:
                tf = rasterize_on_grid(s.front, grid, all_touched=True)
                rf = rasterize_on_grid(r.front, grid, all_touched=True)
                if tf.any() and rf.any():
                    row.update(distance_summary(rf, tf, grid, "front_", tol_km))
            rows.append(row)
    return pd.DataFrame(rows)


def intervals_table(sim: SimOnGrid, sources: list[ObservationSource], grid: AnalysisGrid, cfg: dict) -> pd.DataFrame:
    """Observed vs simulated growth between consecutive snapshots in the sim window."""
    rows = []
    hours = sim.deck.hours_axis()
    h_min, h_max = min(hours), max(hours)
    tol = float(cfg["matching"]["tolerance_hours"])
    for src in sources:
        snaps = [s for s in src.snapshots if s.perimeter is not None]
        for a, b in zip(snaps[:-1], snaps[1:]):
            ra = (a.time - sim.deck.start_time).total_seconds() / 3600.0
            rb = (b.time - sim.deck.start_time).total_seconds() / 3600.0
            if ra < h_min - tol or rb > h_max + tol:
                continue
            ha = min(hours, key=lambda x: abs(x - ra))
            hb = min(hours, key=lambda x: abs(x - rb))
            obs_growth = (b.perimeter.area - a.perimeter.area) / 1e6
            dur = max(1e-9, rb - ra)
            for pct in cfg["_percentiles"]:
                ba, bb = sim.burned(pct, ha), sim.burned(pct, hb)
                if ba is None or bb is None:
                    continue
                sg = float(bb.sum() - ba.sum()) * grid.pixel_area_km2
                rows.append({
                    "source": src.name, "t_start_utc": fmt_time(a.time), "t_end_utc": fmt_time(b.time),
                    "duration_h": dur, "percentile": pct,
                    "obs_growth_km2": obs_growth, "sim_growth_km2": sg,
                    "obs_growth_rate_km2_per_h": obs_growth / dur,
                    "sim_growth_rate_km2_per_h": sg / max(1e-9, hb - ha),
                    "growth_ratio": _safe_div(sg, obs_growth),
                })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Summary
# --------------------------------------------------------------------------

def _nanmean(s):
    s = pd.to_numeric(s, errors="coerce")
    return float(s.mean()) if s.notna().any() else float("nan")


def summarize_case(cfg: dict, sim: SimOnGrid, grid: AnalysisGrid, sources, hourly: pd.DataFrame,
                   obs: pd.DataFrame, match: pd.DataFrame, intervals: pd.DataFrame,
                   crosscheck: pd.DataFrame | None = None) -> dict:
    prim = cfg["_primary"]
    deck = sim.deck
    hours = deck.hours_axis()
    summ = {
        "case_name": cfg["case_name"],
        "simulation": {
            "model_dir": str(deck.model_dir), "start_time_utc": fmt_time(deck.start_time),
            "end_time_utc": fmt_time(deck.start_time + pd.Timedelta(hours=max(hours))),
            "hours": [min(hours), max(hours)], "percentiles": cfg["_percentiles"],
            "primary_percentile": prim, "envelope_percentiles": list(cfg["_envelope"]),
            "burned_source": sim.burned_source, "front_source": sim.front_source,
            "fields": deck.fields, "has_time_of_arrival": bool(deck.toa),
        },
        "grid": {"crs": grid.crs.to_string(), "pixel_m": round(grid.dx_m, 1),
                 "shape": list(grid.shape), "bounds_lonlat": [round(v, 5) for v in grid.bounds_lonlat()]},
        "observations": {s.name: {"type": s.kind, "n_snapshots": len(s.snapshots),
                                  "n_in_window": int(((obs["source"] == s.name) &
                                                      obs["hours_from_sim_start"].between(min(hours) - 1, max(hours) + 1)).sum())
                                  if len(obs) else 0, "notes": s.notes, "linked_to": s.linked_to}
                         for s in sources},
        "sources": {},
        "findings": [],
    }
    hp = hourly[hourly["percentile"] == prim] if len(hourly) else hourly
    if len(hp):
        last = hp.iloc[-1]
        summ["simulation"]["final_area_km2_primary"] = float(last["burned_area_km2"])
        g = hp["growth_rate_km2_per_h"]
        if g.notna().any():
            i = g.idxmax()
            summ["simulation"]["peak_growth_km2_per_h"] = float(g.max())
            summ["simulation"]["peak_growth_time_utc"] = hp.loc[i, "time_utc"]
        fin = hourly[hourly["sim_hours"] == hourly["sim_hours"].max()]
        summ["simulation"]["final_area_km2_by_percentile"] = {int(r.percentile): round(float(r.burned_area_km2), 3)
                                                             for r in fin.itertuples()}
    for src in sources:
        m = match[match["source"] == src.name] if len(match) else match
        d: dict = {"n_matchups": int(m[["obs_index"]].drop_duplicates().shape[0]) if len(m) else 0}
        if len(m):
            ev = m[~m["is_initial_state"]] if (~m["is_initial_state"]).any() else m
            mp = ev[ev["percentile"] == prim]
            for col in ("iou", "dice", "precision", "recall", "area_bias_pct", "growth_iou", "growth_dice",
                        "perim_mean_sym_km", "perim_hausdorff_km", "front_obs_to_sim_mean_km",
                        "front_mean_sym_km", "front_obs_within_tol_frac", "obs_in_envelope_hi_frac",
                        "arrival_bias_h", "obs_unreached_frac", "ch_iou", "ssim", "frontmask_iou",
                        "det_in_burned_frac"):
                if col in mp:
                    v = _nanmean(mp[col])
                    if not math.isnan(v):
                        d[f"{col}_p{prim}"] = round(v, 4)
            score = "growth_iou" if "growth_iou" in ev and ev["growth_iou"].notna().any() else \
                ("iou" if "iou" in ev and ev["iou"].notna().any() else None)
            if score is None and "front_mean_sym_km" in ev:
                bypct = ev.groupby("percentile")["front_mean_sym_km"].mean()
                if bypct.notna().any():
                    d["best_percentile"] = int(bypct.idxmin())
                    d["best_percentile_metric"] = "front_mean_sym_km (min)"
            elif score is not None:
                bypct = ev.groupby("percentile")[score].mean()
                d["best_percentile"] = int(bypct.idxmax())
                d["best_percentile_metric"] = f"{score} (max)"
                d["best_percentile_score"] = round(float(bypct.max()), 4)
                d[f"{score}_by_percentile"] = {int(k): round(float(v), 4) for k, v in bypct.items()}
        if len(intervals):
            iv = intervals[(intervals["source"] == src.name) & (intervals["percentile"] == prim)]
            if len(iv):
                d[f"growth_ratio_p{prim}"] = round(_nanmean(iv["growth_ratio"]), 3)
        summ["sources"][src.name] = d
    if crosscheck is not None and len(crosscheck):
        cc = {}
        for (a, b), g in crosscheck.groupby(["test_source", "ref_source"]):
            d = {"n_pairs": int(len(g))}
            for col in ("perim_iou", "perim_area_bias_pct", "perim_mean_sym_km", "front_mean_sym_km",
                        "active_inside_ref_perim_frac", "active_near_ref_front_frac", "test_cloud_frac",
                        "ref_area_obscured_frac"):
                if col in g:
                    v = _nanmean(g[col])
                    if not math.isnan(v):
                        d[col] = round(v, 4)
            cc[f"{a}_vs_{b}"] = d
        summ["crosscheck"] = cc
    summ["findings"] = _findings(summ, match, prim)
    return summ


def _findings(summ: dict, match: pd.DataFrame, prim: int) -> list[str]:
    out = []
    sim = summ["simulation"]
    if "final_area_km2_primary" in sim:
        out.append(f"At p{prim} the simulation burns {sim['final_area_km2_primary']:.1f} km^2 by "
                   f"{sim['end_time_utc']}; peak growth {sim.get('peak_growth_km2_per_h', float('nan')):.1f} km^2/h "
                   f"at {sim.get('peak_growth_time_utc', '?')}.")
    for name, d in summ["sources"].items():
        if not d.get("n_matchups"):
            out.append(f"{name}: no observation inside the simulation window (tolerance applies).")
            continue
        bits = []
        if f"iou_p{prim}" in d:
            bits.append(f"IoU {d[f'iou_p{prim}']:.2f}")
        if f"growth_iou_p{prim}" in d:
            bits.append(f"growth-only IoU {d[f'growth_iou_p{prim}']:.2f}")
        if f"area_bias_pct_p{prim}" in d:
            b = d[f"area_bias_pct_p{prim}"]
            bits.append(f"{'over' if b > 0 else 'under'}-predicts area by {abs(b):.0f}%")
        if f"front_mean_sym_km_p{prim}" in d:
            bits.append(f"mean front distance {d[f'front_mean_sym_km_p{prim}']:.2f} km")
        if f"perim_mean_sym_km_p{prim}" in d:
            bits.append(f"mean perimeter distance {d[f'perim_mean_sym_km_p{prim}']:.2f} km")
        if f"obs_in_envelope_hi_frac_p{prim}" in d:
            bits.append(f"{100 * d[f'obs_in_envelope_hi_frac_p{prim}']:.0f}% of observed area inside the upper envelope")
        if f"arrival_bias_h_p{prim}" in d:
            b = d[f"arrival_bias_h_p{prim}"]
            bits.append(f"median arrival {'late' if b > 0 else 'early'} by {abs(b):.1f} h")
        if f"det_in_burned_frac_p{prim}" in d:
            bits.append(f"{100 * d[f'det_in_burned_frac_p{prim}']:.0f}% of active-fire pixels inside the simulated extent")
        line = f"{name} ({d['n_matchups']} matched snapshot(s), p{prim}): " + "; ".join(bits) + "."
        if "best_percentile" in d:
            line += f" Best percentile by {d['best_percentile_metric']}: p{d['best_percentile']}."
        out.append(line)
    for key, d in (summ.get("crosscheck") or {}).items():
        a, b = key.split("_vs_")
        bits = []
        if "perim_iou" in d:
            bits.append(f"burned-area IoU {d['perim_iou']:.2f}")
        if "perim_mean_sym_km" in d:
            bits.append(f"mean perimeter distance {d['perim_mean_sym_km']:.2f} km")
        if "active_inside_ref_perim_frac" in d:
            bits.append(f"{100 * d['active_inside_ref_perim_frac']:.0f}% of {a} active pixels inside the {b} perimeter")
        if "active_near_ref_front_frac" in d:
            bits.append(f"{100 * d['active_near_ref_front_frac']:.0f}% within tolerance of the {b} fire line")
        if "test_cloud_frac" in d:
            bits.append(f"mean {a} cloud fraction {100 * d['test_cloud_frac']:.0f}%")
        out.append(f"{a} vs {b} consistency ({d['n_pairs']} overpass pair(s)): " + "; ".join(bits) + ".")
    return out


def summary_row(summ: dict) -> dict:
    """Flatten the summary into one row for cross-case tables."""
    row = {"case_name": summ["case_name"]}
    for k in ("start_time_utc", "end_time_utc", "primary_percentile", "final_area_km2_primary",
              "peak_growth_km2_per_h", "burned_source", "front_source"):
        row[k] = summ["simulation"].get(k)
    row["grid_pixel_m"] = summ["grid"]["pixel_m"]
    for src, d in summ["sources"].items():
        for k, v in d.items():
            if isinstance(v, dict):
                continue
            row[f"{src}__{k}"] = v
    for key, d in (summ.get("crosscheck") or {}).items():
        for k, v in d.items():
            row[f"{key}__{k}"] = v
    return row


def df_to_markdown(df: pd.DataFrame, float_fmt: str = "{:.3f}", max_rows: int | None = None) -> str:
    if df is None or not len(df):
        return "_(no rows)_\n"
    d = df if max_rows is None else df.head(max_rows)

    def f(v):
        if isinstance(v, float):
            return "" if math.isnan(v) else float_fmt.format(v)
        return str(v)

    head = "| " + " | ".join(map(str, d.columns)) + " |"
    sep = "| " + " | ".join("---" for _ in d.columns) + " |"
    body = ["| " + " | ".join(f(v) for v in r) + " |" for r in d.itertuples(index=False)]
    tail = [f"\n_{len(df) - max_rows} more rows in the CSV._"] if max_rows is not None and len(df) > max_rows else []
    return "\n".join([head, sep, *body, *tail]) + "\n"
