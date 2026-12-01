#!/usr/bin/env python3
"""Automated animation, figures, tables and summary for one fire-spread case.

A *case* is one EIS-portal / Pyretechnics simulation deck plus the
observations (FEDS, SAFD, ...) and reference RGB imagery that overlap it.

Usage
-----
    # one case
    python case_report.py run -y configs/case_report/glass_case_report.yaml

    # several cases, then a cross-case table
    python case_report.py run -y configs/case_report/glass_case_report.yaml configs/case_report/creek_case_report.yaml
    python case_report.py aggregate -i case_reports/glass case_reports/creek -o case_reports/all_cases

Outputs (``<output_dir>/<case_name>/``)
---------------------------------------
    summary.md / summary.json         compact, paste-ready quantitative summary
    tables/*.csv + *.md               hourly_simulation, observations, matchups,
                                      intervals, case_summary_row
    figures/*.png                     area / growth time series, skill vs
                                      percentile, per-matchup agreement maps
    animation/<case>_animation.gif/.mp4 + frames/
    rasters/agreement_*.tif           3-band reference/prediction/difference
                                      rasters (same layout as compare_flines.py)
    config_resolved.yaml
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from utils import read_yaml
from case_report_io import (
    SimOnGrid, build_grid, discover_sim_deck, fmt_time, load_case_config, load_observations,
    load_reference_rgb, sim_footprint_lonlat, sim_span_lonlat, transform_bounds, utm_crs_for,
)
from case_report_metrics import (
    compute_matchups, df_to_markdown, hourly_simulation_table, intervals_table, obs_crosscheck_table, observations_table,
    summarize_case, summary_row,
)
from case_report_viz import make_animation, matchup_figures, summary_plots
from case_report_models import build_models, prepare_models
from case_report_intercomp import intercomparison_row, run_intercomparison

LOG = logging.getLogger("case_report")


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if math.isnan(float(o)) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def _write_table(df: pd.DataFrame, tdir: Path, name: str, md_cols: list[str] | None = None, max_rows: int = 60):
    df.to_csv(tdir / f"{name}.csv", index=False)
    d = df
    if md_cols and len(df):
        d = df[[c for c in md_cols if c in df.columns]]
    (tdir / f"{name}.md").write_text(df_to_markdown(d, max_rows=max_rows))


MATCH_MD_COLS = ["source", "obs_time_utc", "sim_tag", "dt_hours", "percentile", "iou", "growth_iou", "dice",
                 "precision", "recall", "sim_area_km2", "obs_area_km2", "area_bias_pct", "perim_mean_sym_km",
                 "front_mean_sym_km", "front_obs_within_tol_frac", "obs_in_envelope_hi_frac", "arrival_bias_h",
                 "frontmask_iou", "det_in_burned_frac"]
CROSS_MD_COLS = ["test_source", "ref_source", "test_time_utc", "ref_time_utc", "dt_hours", "test_sensor",
                 "test_cloud_frac", "perim_iou", "perim_area_bias_pct", "perim_mean_sym_km", "front_mean_sym_km",
                 "active_inside_ref_perim_frac", "active_near_ref_front_frac", "ref_area_obscured_frac"]
HOURLY_MD_COLS = ["percentile", "sim_tag", "time_utc", "burned_area_km2", "growth_rate_km2_per_h", "front_length_km",
                  "flame_length_mean_active", "flame_length_p90_active", "spread_rate_mean_active",
                  "crown_fire_frac_active"]


def write_summary_md(path: Path, summ: dict, match: pd.DataFrame, hourly: pd.DataFrame, intervals: pd.DataFrame,
                     obs: pd.DataFrame, artifacts: dict, cfg: dict, cross: pd.DataFrame | None = None):
    prim = cfg["_primary"]
    s = summ["simulation"]
    L = [f"# Case report: {summ['case_name']}", "",
         f"Simulation `{s['model_dir']}`: {s['start_time_utc']} to {s['end_time_utc']}, percentiles "
         f"{s['percentiles']} (primary p{prim}, envelope p{s['envelope_percentiles'][0]}-p{s['envelope_percentiles'][1]}). "
         f"Burned extent from `{s['burned_source']}`, active front from `{s['front_source']}`. "
         f"Grid {summ['grid']['crs']} at {summ['grid']['pixel_m']} m.", "",
         "## Key findings", ""]
    L += [f"- {x}" for x in summ["findings"]] + [""]
    if summ.get("intercomparison"):
        isumm = summ["intercomparison"]
        L += ["## Model intercomparison", "",
              "Models: " + ", ".join(m["name"] for m in isumm["models"]) +
              ". Full tables, figures and animation: `intercomparison/summary_intercomparison.md`.", ""]
        L += [f"- {x}" for x in isumm["findings"]] + [""]
    L += ["## Observation sources", ""]
    for name, o in summ["observations"].items():
        L.append(f"- {name} ({o['type']}): {o['n_snapshots']} snapshots, {o['n_in_window']} inside the window."
                 + (f" Linked to {o['linked_to']}." if o.get("linked_to") else "")
                 + (f" {o['notes']}" if o.get("notes") else ""))
    L += ["", f"## Matchups at p{prim}", ""]
    if len(match):
        L.append(df_to_markdown(match[match["percentile"] == prim][[c for c in MATCH_MD_COLS if c in match]]))
    else:
        L.append("_No observation matched the simulation window._\n")
    if len(match):
        ev = match[~match["is_initial_state"]] if (~match["is_initial_state"]).any() else match
        cols = [c for c in ("iou", "growth_iou", "area_bias_pct", "perim_mean_sym_km", "front_mean_sym_km",
                            "obs_in_envelope_hi_frac") if c in ev and ev[c].notna().any()]
        if cols:
            byp = ev.groupby(["source", "percentile"])[cols].mean().reset_index()
            L += ["## Skill by ensemble percentile (mean over matched snapshots)", "", df_to_markdown(byp)]
    if cross is not None and len(cross):
        L += ["## Observation cross-check (reference vs reference)", "",
              "Each overpass of the linked source is compared with the nearest snapshot of its reference "
              "(both VIIRS-derived). Low agreement here bounds how well any simulation can score.", "",
              df_to_markdown(cross[[c for c in CROSS_MD_COLS if c in cross]])]
    if len(intervals):
        L += ["## Growth between observation snapshots", "",
              df_to_markdown(intervals[intervals["percentile"] == prim])]
    if len(hourly):
        hp = hourly[hourly["percentile"] == prim]
        L += [f"## Simulated hourly evolution (p{prim})", "",
              df_to_markdown(hp[[c for c in HOURLY_MD_COLS if c in hp]])]
    L += ["## Files", ""]
    for k, v in artifacts.items():
        if isinstance(v, list):
            L.append(f"- {k}: {len(v)} file(s)")
        else:
            L.append(f"- {k}: `{v}`")
    L += ["", "## Metric notes", "",
          "- IoU/Dice/precision/recall compare the simulated burned extent with the observed (cumulative) perimeter. "
          "Growth-only variants remove the observed starting perimeter from both, so the shared ignition area does not inflate skill.",
          "- Distances are symmetric mean nearest-neighbour distances between boundaries (perim_) or active fronts (front_), in km.",
          "- obs_in_envelope_hi_frac is the share of observed burned area inside the upper-percentile extent.",
          "- arrival_bias_h is the median (simulated time of arrival - observation time) along the newly burned part of the observed perimeter edge; positive means the simulation is late. Edge cells the simulation never reaches are counted in edge_unreached_frac, not in the bias.",
          "- ssim, ch_iou and hausdorff_px reuse fire_compare_utils so they match compare_flines.py.",
          ""]
    path.write_text("\n".join(L))


def run_case(conf_path: str, overrides: dict | None = None) -> Path:
    t_start = time.time()
    raw = read_yaml(conf_path)
    cfg = load_case_config(raw)
    if overrides:
        for k, v in overrides.items():
            cfg[k] = v if not isinstance(v, dict) else {**cfg.get(k, {}), **v}
    out_dir = Path(cfg["output_dir"]) / cfg["case_name"]
    tdir, fdir, adir, rdir = (out_dir / d for d in ("tables", "figures", "animation", "rasters"))
    for d in (tdir, fdir, adir, rdir):
        d.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(cfg["reference_rgb"].get("cache_dir") or (Path(cfg["output_dir"]) / "_cache"))

    deck = discover_sim_deck(cfg["simulation"])
    hours = deck.hours_axis()
    window = (deck.start_time + pd.Timedelta(hours=min(hours)), deck.start_time + pd.Timedelta(hours=max(hours)))

    # CRS first (so observations can be loaded in it), then extent.
    fp = sim_footprint_lonlat(deck, cfg["simulation"]) or sim_span_lonlat(deck)
    if cfg["grid"].get("crs", "auto_utm") == "auto_utm":
        cfg["grid"]["crs"] = utm_crs_for(0.5 * (fp[0] + fp[2]), 0.5 * (fp[1] + fp[3]))
    specs = prepare_models(cfg)
    obs_window = window
    if specs:
        mt = [deck.start_time + pd.Timedelta(hours=h) for h in hours]
        for sp in specs:
            if sp["type"] == "deck":
                mt += [sp["deck"].start_time + pd.Timedelta(hours=h) for h in sp["deck"].hours_axis()]
            mt += list(sp.get("times") or [])
        obs_window = (min(mt), max(mt))
    sources = load_observations(cfg, cfg["grid"]["crs"], deck, obs_window, cache_dir)

    tol = float(cfg["matching"]["tolerance_hours"])
    obs_b = []
    for src in sources:
        win_snaps = [s for s in src.snapshots if window[0] - pd.Timedelta(hours=tol) <= s.time <= window[1] + pd.Timedelta(hours=tol)]
        geoms = [g for s in win_snaps for g in (s.perimeter, s.front, s.detections) if g is not None and not g.is_empty]
        if geoms:
            from shapely.ops import unary_union
            obs_b.append(transform_bounds(cfg["grid"]["crs"], "EPSG:4326", *unary_union(geoms).bounds))
    obs_b += [sp["footprint"] for sp in specs if sp.get("footprint")]
    obs_bounds = None
    if obs_b:
        a = np.array(obs_b)
        obs_bounds = (a[:, 0].min(), a[:, 1].min(), a[:, 2].max(), a[:, 3].max())
    grid = build_grid(cfg["grid"], deck, cfg["simulation"], obs_bounds)

    pcts = deck.percentiles
    prim = int(cfg["simulation"]["primary_percentile"])
    prim = min(pcts, key=lambda p: abs(p - prim))
    env = cfg["simulation"].get("envelope_percentiles") or [min(pcts), max(pcts)]
    env = (min(pcts, key=lambda p: abs(p - env[0])), min(pcts, key=lambda p: abs(p - env[1])))
    cfg["_percentiles"], cfg["_primary"], cfg["_envelope"] = pcts, prim, env

    sim = SimOnGrid(deck, grid, cfg["simulation"])
    LOG.info("Computing tables")
    hourly = hourly_simulation_table(sim, grid, pcts)
    obs_tab = observations_table(sources, sim)
    match = compute_matchups(sim, sources, grid, cfg, raster_dir=rdir)
    intervals = intervals_table(sim, sources, grid, cfg)
    cross = obs_crosscheck_table(sources, grid, sim, cfg)
    summ = summarize_case(cfg, sim, grid, sources, hourly, obs_tab, match, intervals, cross)

    _write_table(hourly, tdir, "hourly_simulation", HOURLY_MD_COLS)
    _write_table(obs_tab, tdir, "observations")
    _write_table(match, tdir, "matchups", MATCH_MD_COLS)
    _write_table(intervals, tdir, "intervals")
    _write_table(cross, tdir, "obs_crosscheck", CROSS_MD_COLS)
    row = pd.DataFrame([summary_row(summ)])
    _write_table(row, tdir, "case_summary_row")

    rgb_frames = []
    if cfg["reference_rgb"].get("enabled", True):
        LOG.info("Loading reference RGB")
        rgb_frames = load_reference_rgb(cfg["reference_rgb"], grid, obs_window, cache_dir)
    summ["reference_rgb"] = sorted({f.label for f in rgb_frames})

    LOG.info("Rendering figures")
    artifacts = {"summary_json": str(out_dir / "summary.json"), "tables": str(tdir)}
    artifacts["figures"] = summary_plots(fdir, hourly, obs_tab, match, sources, cfg)
    artifacts["matchup_figures"] = matchup_figures(fdir, grid, sim, sources, rgb_frames, match, cfg)
    if cfg["animation"].get("enabled", True):
        LOG.info("Rendering animation")
        anim = make_animation(adir, grid, sim, sources, rgb_frames, hourly, obs_tab, cfg)
        for k in ("gif", "mp4"):
            if k in anim:
                artifacts[f"animation_{k}"] = anim[k]
        artifacts["animation_frames"] = anim["frames"]
    icfg = cfg["intercomparison"]
    if specs and icfg.get("enabled", True):
        models = build_models(cfg, deck, grid, specs)
        if len(models) > 1:
            LOG.info("Running model intercomparison: %s", ", ".join(m.name for m in models))
            isumm = run_intercomparison(out_dir, models, sources, grid, rgb_frames, obs_tab, cfg)
            summ["intercomparison"] = isumm
            artifacts["intercomparison"] = isumm["artifacts"]["dir"]
            row = pd.DataFrame([{**summary_row(summ), **intercomparison_row(isumm)}])
            _write_table(row, tdir, "case_summary_row")
    summ["artifacts"] = artifacts
    summ["runtime_s"] = round(time.time() - t_start, 1)

    (out_dir / "summary.json").write_text(json.dumps(_jsonable(summ), indent=2))
    write_summary_md(out_dir / "summary.md", summ, match, hourly, intervals, obs_tab, artifacts, cfg, cross)
    resolved = {k: v for k, v in cfg.items() if not k.startswith("_")}
    (out_dir / "config_resolved.yaml").write_text(yaml.safe_dump(_jsonable(resolved), sort_keys=False))
    LOG.info("Case %s done in %.1fs -> %s", cfg["case_name"], time.time() - t_start, out_dir)
    return out_dir


def aggregate(inputs: list[str], output: str):
    rows, mrows = [], []
    for d in inputs:
        d = Path(d)
        p = d / "tables" / "case_summary_row.csv"
        if p.exists():
            rows.append(pd.read_csv(p))
        m = d / "tables" / "matchups.csv"
        if m.exists():
            mm = pd.read_csv(m)
            mm.insert(0, "case_name", d.name)
            mrows.append(mm)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    if rows:
        df = pd.concat(rows, ignore_index=True)
        df.to_csv(out / "cases_summary.csv", index=False)
        (out / "cases_summary.md").write_text(df_to_markdown(df.set_index("case_name").T.reset_index()
                                                              .rename(columns={"index": "metric"})))
    if mrows:
        mm = pd.concat(mrows, ignore_index=True)
        mm.to_csv(out / "cases_matchups.csv", index=False)
        ev = mm[~mm["is_initial_state"]] if "is_initial_state" in mm else mm
        cols = [c for c in ("iou", "growth_iou", "dice", "area_bias_pct", "perim_mean_sym_km", "front_mean_sym_km",
                            "obs_in_envelope_hi_frac", "arrival_bias_h") if c in ev]
        tab = ev.groupby(["case_name", "source", "percentile"])[cols].mean().reset_index()
        tab.to_csv(out / "cases_skill_by_percentile.csv", index=False)
        (out / "cases_skill_by_percentile.md").write_text(df_to_markdown(tab))
    sk = []
    for d in inputs:
        p = Path(d) / "intercomparison" / "tables" / "model_skill.csv"
        if p.exists():
            t = pd.read_csv(p)
            t.insert(0, "case_name", Path(d).name)
            sk.append(t)
    if sk:
        sk = pd.concat(sk, ignore_index=True)
        sk.to_csv(out / "cases_model_skill.csv", index=False)
        (out / "cases_model_skill.md").write_text(df_to_markdown(sk))
    LOG.info("Aggregated %d case(s) -> %s", len(rows), out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="build the report for one or more case YAMLs")
    r.add_argument("-y", "--yaml", nargs="+", required=True)
    r.add_argument("--no-animation", action="store_true")
    r.add_argument("--no-rgb", action="store_true")
    a = sub.add_parser("aggregate", help="combine finished case reports into cross-case tables")
    a.add_argument("-i", "--inputs", nargs="+", required=True)
    a.add_argument("-o", "--output", required=True)
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout)
    if args.cmd == "run":
        ov = {}
        if args.no_animation:
            ov["animation"] = {"enabled": False}
        if args.no_rgb:
            ov["reference_rgb"] = {"enabled": False}
        for y in args.yaml:
            run_case(y, ov)
    else:
        aggregate(args.inputs, args.output)


if __name__ == "__main__":
    main()
