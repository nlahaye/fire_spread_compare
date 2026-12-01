"""Multi-model intercomparison for case reports (Pyretechnics vs ELMFIRE vs CAWFE ...).

Three kinds of comparison are written to ``<case>/intercomparison/``:

1. **model vs observations**: ``compute_matchups`` for each model against every
   observation source (FEDS, SAFD, ...), plus a skill table ranking the models.
   Ranking uses all matched snapshots and, separately, only the snapshots that
   every model matched (``scope = common``), so models with different output
   times are compared fairly.
2. **model vs model**: pairwise agreement at shared UTC times. This covers
   overlap (IoU/Dice), area ratio, perimeter / front distances, the legacy SSIM
   and convex-hull IoU, arrival-time offsets, and continuous field statistics
   (RMSE / bias / Pearson r, the same ``summarize_continuous_pair`` used by
   ``intercompare_spread_models.py``).
3. **consensus**: at each shared time, the area burned by all models, by any
   model, and by only one model.

Figures, a multi-panel animation and ``summary_intercomparison.md`` are built from
these tables.
"""
from __future__ import annotations

import itertools
import logging
import math
import shutil
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from fire_compare_utils import summarize_binary_pair, summarize_continuous_pair
from case_report_io import fmt_time, rasterize_on_grid, select_rgb
from case_report_metrics import (
    boundary, compute_matchups, df_to_markdown, distance_summary, hourly_simulation_table, intervals_table,
)
from case_report_models import DETERMINISTIC_PCT, model_cfg_view
from case_report_viz import (
    AGREE_CMAP, write_gif, _background, _contour, _km_axes, _latest_snapshot, _naive, fill_geom, plot_detections, plot_geom,
)

LOG = logging.getLogger("case_report")


def _pct_label(p: int) -> str:
    return "det" if p == DETERMINISTIC_PCT else f"p{p}"


def _abs_times(model) -> list[pd.Timestamp]:
    return [model.deck.start_time + pd.Timedelta(hours=h) for h in model.deck.hours_axis()]


def shared_times(models, tol_h: float) -> list[pd.Timestamp]:
    """UTC times at which at least two models have output (hourly union, de-duplicated)."""
    all_t = sorted({t.round("min") for m in models for t in _abs_times(m)})
    out = []
    for t in all_t:
        if out and (t - out[-1]).total_seconds() / 3600.0 < tol_h:
            continue
        n = sum(1 for m in models if m.at_time(m.percentiles[0], t, tol_h)[0] is not None)
        if n >= 2:
            out.append(t)
    return out


def _pairs_of_pcts(a, b, mode: str, prim_a: int, prim_b: int):
    pa, pb = a.percentiles, b.percentiles
    if mode == "primary_only":
        return [(prim_a, prim_b)]
    if pa == [DETERMINISTIC_PCT] and pb == [DETERMINISTIC_PCT]:
        return [(DETERMINISTIC_PCT, DETERMINISTIC_PCT)]
    if pa == [DETERMINISTIC_PCT]:
        return [(DETERMINISTIC_PCT, p) for p in pb]
    if pb == [DETERMINISTIC_PCT]:
        return [(p, DETERMINISTIC_PCT) for p in pa]
    common = sorted(set(pa) & set(pb))
    if common:
        return [(p, p) for p in common]
    return [(p, min(pb, key=lambda q: abs(q - p))) for p in pa]


def model_vs_model_table(models, grid, cfg, times) -> pd.DataFrame:
    icfg = cfg["intercomparison"]
    tol_h = float(icfg["time_tolerance_hours"])
    tol_km = float(cfg["metrics"]["front_tolerance_km"])
    fields = icfg.get("fields") or []
    px = grid.pixel_area_km2
    t0 = models[0].deck.start_time
    rows = []
    for a, b in itertools.combinations(models, 2):
        prim_a = model_cfg_view(cfg, a)["_primary"]
        prim_b = model_cfg_view(cfg, b)["_primary"]
        for t in times:
            for pa, pb in _pairs_of_pcts(a, b, icfg.get("pairing", "same_percentile"), prim_a, prim_b):
                ma, fa, ha = a.at_time(pa, t, tol_h)
                mb, fb, hb = b.at_time(pb, t, tol_h)
                if ma is None or mb is None:
                    continue
                tp, fp_, fn = int((ma & mb).sum()), int((ma & ~mb).sum()), int((~ma & mb).sum())
                row = {
                    "model_a": a.name, "model_b": b.name, "time_utc": fmt_time(t),
                    "hours_from_primary_start": (t - t0).total_seconds() / 3600.0,
                    "pct_a": pa, "pct_b": pb, "is_primary_pair": pa == prim_a and pb == prim_b,
                    "hours_a": ha, "hours_b": hb,
                    "iou": tp / (tp + fp_ + fn) if (tp + fp_ + fn) else float("nan"),
                    "dice": 2 * tp / (2 * tp + fp_ + fn) if (tp + fp_ + fn) else float("nan"),
                    "a_inside_b_frac": tp / (tp + fp_) if (tp + fp_) else float("nan"),
                    "b_inside_a_frac": tp / (tp + fn) if (tp + fn) else float("nan"),
                    "area_a_km2": (tp + fp_) * px, "area_b_km2": (tp + fn) * px,
                    "overlap_km2": tp * px, "a_only_km2": fp_ * px, "b_only_km2": fn * px,
                    "area_ratio_a_over_b": (tp + fp_) / (tp + fn) if (tp + fn) else float("nan"),
                }
                if ma.any() and mb.any():
                    d = distance_summary(boundary(mb), boundary(ma), grid, "perim_", tol_km)
                    row["perim_mean_sym_km"] = d["perim_mean_sym_km"]
                    row["perim_hausdorff_km"] = d["perim_hausdorff_km"]
                    leg, _, _ = summarize_binary_pair(ma.astype(np.int16), mb.astype(np.int16), grid.transform)
                    row["ssim"], row["ch_iou"], row["hausdorff_px"] = leg.get("SSIM"), leg.get("ch_IoU"), leg.get("hausdorff")
                if fa is not None and fb is not None and fa.any() and fb.any():
                    d = distance_summary(fb, fa, grid, "front_", tol_km)
                    row["front_mean_sym_km"] = d["front_mean_sym_km"]
                    row["front_within_tol_frac"] = 0.5 * (d["front_obs_within_tol_frac"] + d["front_sim_within_tol_frac"])
                arr = _arrival_diff(a, pa, b, pb, ma & mb)
                if arr:
                    row["arrival_a_minus_b_median_h"], row["arrival_abs_diff_mean_h"] = arr
                for fld in fields:
                    va = a.field_at(fld, pa, ha) if ha is not None else None
                    vb = b.field_at(fld, pb, hb) if hb is not None else None
                    if va is None or vb is None:
                        continue
                    sel = (np.nan_to_num(va) > 0) | (np.nan_to_num(vb) > 0)
                    if not sel.any():
                        continue
                    st = summarize_continuous_pair(np.nan_to_num(va[sel]), np.nan_to_num(vb[sel]))
                    k = fld.replace("-", "_")
                    for s in ("mean_a", "mean_b", "rmse", "bias", "pearson_r", "p90_abs_diff"):
                        row[f"{k}_{s}"] = st[s]
                rows.append(row)
    return pd.DataFrame(rows)


def _arrival_diff(a, pa, b, pb, sel):
    """Median / mean-absolute arrival-time difference (h, A minus B) on cells both models burned.

    Both TOAs are put on model B's clock. When one model only has snapshots, the other model's
    TOA is binned up to the same snapshot times ("burned by"), so both are compared at the same
    temporal resolution. Cells burned at the start in both models are excluded.
    """
    ta, tb = a.toa(pa), b.toa(pb)
    if ta is None or tb is None:
        return None
    ta = ta + (a.deck.start_time - b.deck.start_time).total_seconds() / 3600.0
    snap = [m for m in (a, b) if getattr(m, "kind", "") == "snapshots"]
    if snap:
        keys = np.array(sorted(snap[0].deck.hours_axis()))
        if snap[0] is a:
            keys = keys + (a.deck.start_time - b.deck.start_time).total_seconds() / 3600.0
        def binup(t):
            idx = np.searchsorted(keys, t - 1e-6)
            return np.where(idx < len(keys), keys[np.minimum(idx, len(keys) - 1)], np.nan)
        ta = binup(ta) if snap[0] is b else ta
        tb = binup(tb) if snap[0] is a else tb
    both = sel & np.isfinite(ta) & np.isfinite(tb)
    # exclude the initial burned area: judged on the raw TOA of the deck model(s)
    for m, p in ((a, pa), (b, pb)):
        if getattr(m, "kind", "") != "snapshots":
            both &= ~(np.nan_to_num(m.toa(p), nan=np.inf) <= min(m.deck.hours_axis()) + 1e-6)
    if not both.any():
        return None
    dt = ta[both] - tb[both]
    return float(np.median(dt)), float(np.mean(np.abs(dt)))


def consensus_table(models, grid, cfg, times) -> pd.DataFrame:
    tol_h = float(cfg["intercomparison"]["time_tolerance_hours"])
    px = grid.pixel_area_km2
    rows = []
    for t in times:
        masks = {}
        for m in models:
            b, _, _ = m.at_time(model_cfg_view(cfg, m)["_primary"], t, tol_h)
            if b is not None:
                masks[m.name] = b
        if len(masks) < 2:
            continue
        st = np.stack(list(masks.values()))
        cnt = st.sum(0)
        row = {"time_utc": fmt_time(t), "n_models": len(masks), "models": "+".join(masks),
               "any_km2": float((cnt > 0).sum()) * px, "all_km2": float((cnt == len(masks)).sum()) * px,
               "majority_km2": float((cnt > len(masks) / 2).sum()) * px}
        row["consensus_iou"] = row["all_km2"] / row["any_km2"] if row["any_km2"] else float("nan")
        for i, name in enumerate(masks):
            row[f"only_{name}_km2"] = float((st[i] & (cnt == 1)).sum()) * px
        rows.append(row)
    return pd.DataFrame(rows)


def model_vs_obs_tables(models, sources, grid, cfg):
    match, hourly, intervals = [], [], []
    for m in models:
        mc = model_cfg_view(cfg, m)
        mm = compute_matchups(m, sources, grid, mc, raster_dir=None)
        if len(mm):
            mm.insert(0, "model", m.name)
            mm["is_model_primary"] = mm["percentile"] == mc["_primary"]
            match.append(mm)
        hh = hourly_simulation_table(m, grid, m.percentiles)
        if len(hh):
            hh.insert(0, "model", m.name)
            hourly.append(hh)
        iv = intervals_table(m, sources, grid, mc)
        if len(iv):
            iv.insert(0, "model", m.name)
            intervals.append(iv)
    cat = lambda x: pd.concat(x, ignore_index=True) if x else pd.DataFrame()
    return cat(match), cat(hourly), cat(intervals)


SKILL_COLS = ["iou", "growth_iou", "dice", "precision", "recall", "area_bias_pct", "perim_mean_sym_km",
              "front_mean_sym_km", "front_obs_within_tol_frac", "obs_in_envelope_hi_frac", "arrival_bias_h",
              "det_in_burned_frac"]


def model_skill_table(mvo: pd.DataFrame) -> pd.DataFrame:
    if not len(mvo):
        return pd.DataFrame()
    ev = mvo[~mvo["is_initial_state"]]
    if not len(ev):
        ev = mvo
    rows = []
    for scope in ("all", "common"):
        for src, g in ev.groupby("source"):
            gp = g[g["is_model_primary"]]
            if scope == "common":
                sets = [set(x["obs_time_utc"]) for _, x in gp.groupby("model")]
                common = set.intersection(*sets) if sets else set()
                gp = gp[gp["obs_time_utc"].isin(common)]
                g = g[g["obs_time_utc"].isin(common)]
            for model, gm in gp.groupby("model"):
                r = {"scope": scope, "source": src, "model": model, "n_snapshots": int(gm["obs_time_utc"].nunique()),
                     "percentile": int(gm["percentile"].iloc[0])}
                for c in SKILL_COLS:
                    if c in gm and gm[c].notna().any():
                        r[c] = float(gm[c].mean())
                score = "growth_iou" if "growth_iou" in g and g[g.model == model]["growth_iou"].notna().any() else "iou"
                byp = g[g.model == model].groupby("percentile")[score].mean() if score in g else pd.Series(dtype=float)
                if byp.notna().any():
                    r["best_percentile"] = int(byp.idxmax())
                    r["best_percentile_score"] = float(byp.max())
                    r["best_percentile_metric"] = score
                rows.append(r)
    df = pd.DataFrame(rows)
    if len(df):
        key = "growth_iou" if "growth_iou" in df and df["growth_iou"].notna().any() else "iou"
        df["rank"] = df.groupby(["scope", "source"])[key].rank(ascending=False, method="min").astype("Int64")
        df["rank_metric"] = key
    return df


# --------------------------------------------------------------------------
# Summary
# --------------------------------------------------------------------------

def summarize_intercomparison(models, skill, mvm, cons, hourly, cfg) -> dict:
    s = {"models": [], "skill": {}, "pairs": {}, "consensus": {}, "findings": []}
    for m in models:
        mc = model_cfg_view(cfg, m)
        h = m.deck.hours_axis()
        d = {"name": m.name, "type": m.kind, "start_time_utc": fmt_time(m.deck.start_time),
             "end_time_utc": fmt_time(m.deck.start_time + pd.Timedelta(hours=max(h))),
             "n_times": len(h), "percentiles": m.percentiles, "primary_percentile": mc["_primary"],
             "burned_source": m.burned_source, "fields": list(getattr(m.deck, "fields", []))}
        if len(hourly):
            hp = hourly[(hourly.model == m.name) & (hourly.percentile == mc["_primary"])]
            if len(hp):
                d["final_area_km2"] = round(float(hp["burned_area_km2"].iloc[-1]), 3)
        s["models"].append(d)
    F = s["findings"]
    scored = set(skill["model"]) if len(skill) else set()
    for m in models:
        if m.name not in scored:
            tol = model_cfg_view(cfg, m)["matching"]["tolerance_hours"]
            F.append(f"{m.name} has no observation snapshot within {tol:g} h of its output times "
                     f"({', '.join(fmt_time(t) for t in _abs_times(m)[:6])}), so it is not scored against "
                     f"observations; raise its match_tolerance_hours to pair it with the nearest snapshots.")
    if len(skill):
        for (scope, src), g in skill.groupby(["scope", "source"]):
            key = g["rank_metric"].iloc[0]
            g = g.sort_values("rank")
            s["skill"][f"{src}_{scope}"] = g.drop(columns=["scope", "source"]).to_dict("records")
            if scope == "common" and len(g) >= 2 or (scope == "all" and not (skill.scope == "common").any()):
                parts = [f"{r.model} {_pct_label(r.percentile)} {getattr(r, key):.2f}" for r in g.itertuples()
                         if pd.notna(getattr(r, key, np.nan))]
                if parts:
                    F.append(f"vs {src} ({key}, {'snapshots shared by all models' if scope == 'common' else 'all snapshots'}, "
                             f"{int(g['n_snapshots'].max())} snapshot(s)): " + " > ".join(parts) + ".")
                if "area_bias_pct" in g:
                    F.append(f"Area bias vs {src}: " + ", ".join(f"{r.model} {r.area_bias_pct:+.0f}%"
                                                                for r in g.itertuples() if pd.notna(r.area_bias_pct)) + ".")
    if len(mvm):
        prim = mvm[mvm["is_primary_pair"]]
        for (a, b), g in prim.groupby(["model_a", "model_b"]):
            last = g.iloc[-1]
            d = {"n_times": int(len(g)), "mean_iou": round(float(g["iou"].mean()), 4),
                 "final_time_utc": last["time_utc"], "final_iou": round(float(last["iou"]), 4),
                 "final_area_ratio_a_over_b": round(float(last["area_ratio_a_over_b"]), 3)}
            for c in ("perim_mean_sym_km", "front_mean_sym_km", "arrival_a_minus_b_median_h", "arrival_abs_diff_mean_h",
                      "flame_length_rmse", "flame_length_bias", "spread_rate_rmse"):
                if c in g and g[c].notna().any():
                    d[f"mean_{c}"] = round(float(g[c].mean()), 4)
            s["pairs"][f"{a}_vs_{b}"] = d
            txt = (f"{a} vs {b} (primary members, {d['n_times']} shared time(s)): mean IoU {d['mean_iou']:.2f}; at "
                   f"{d['final_time_utc']} IoU {d['final_iou']:.2f}, {a}/{b} area ratio {d['final_area_ratio_a_over_b']:.2f}")
            if "mean_perim_mean_sym_km" in d:
                txt += f", mean perimeter distance {d['mean_perim_mean_sym_km']:.2f} km"
            if "mean_arrival_a_minus_b_median_h" in d:
                v = d["mean_arrival_a_minus_b_median_h"]
                mad = d.get("mean_arrival_abs_diff_mean_h", float("nan"))
                txt += (f", median arrival offset {v:+.1f} h ({a} minus {b}; mean |difference| {mad:.1f} h on cells "
                        f"both burned)")
            F.append(txt + ".")
    if len(cons):
        last = cons.iloc[-1]
        s["consensus"] = {k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in last.items()}
        uniq = {k[5:-4]: v for k, v in last.items() if k.startswith("only_")}
        top = max(uniq, key=uniq.get) if uniq else None
        F.append(f"Consensus at {last['time_utc']} ({last['models']}): {last['all_km2']:.1f} km² burned by all models, "
                 f"{last['any_km2']:.1f} km² by any (consensus IoU {last['consensus_iou']:.2f})"
                 + (f"; largest single-model area: {top} {uniq[top]:.1f} km²." if top else "."))
    return s


def write_intercomparison_md(path: Path, s: dict, skill, mvm, cons, cfg):
    L = [f"# Model intercomparison: {cfg['case_name']}", "",
         "| model | type | start (UTC) | end (UTC) | members | primary | final area km² |",
         "| --- | --- | --- | --- | --- | --- | --- |"]
    for m in s["models"]:
        mem = "deterministic" if m["percentiles"] == [DETERMINISTIC_PCT] else f"{len(m['percentiles'])} percentiles"
        L.append(f"| {m['name']} | {m['type']} | {m['start_time_utc']} | {m['end_time_utc']} | {mem} | "
                 f"{_pct_label(m['primary_percentile'])} | {m.get('final_area_km2', '')} |")
    L += ["", "## Key findings", ""] + [f"- {x}" for x in s["findings"]] + [""]
    if len(skill):
        cols = ["scope", "source", "model", "percentile", "n_snapshots", "rank", "iou", "growth_iou", "area_bias_pct",
                "perim_mean_sym_km", "front_mean_sym_km", "recall", "obs_in_envelope_hi_frac", "arrival_bias_h",
                "best_percentile"]
        L += ["## Skill against observations (primary member of each model)", "",
              "`scope = common` uses only the observation snapshots that every model matched.", "",
              df_to_markdown(skill.sort_values(["scope", "source", "rank"])[[c for c in cols if c in skill]])]
    if len(mvm):
        cols = ["model_a", "model_b", "time_utc", "pct_a", "pct_b", "iou", "dice", "area_ratio_a_over_b",
                "perim_mean_sym_km", "front_mean_sym_km", "arrival_a_minus_b_median_h", "flame_length_rmse",
                "flame_length_bias", "spread_rate_rmse"]
        L += ["## Model vs model (primary members)", "",
              df_to_markdown(mvm[mvm.is_primary_pair][[c for c in cols if c in mvm]], max_rows=60)]
        byp = mvm.groupby(["model_a", "model_b", "pct_a", "pct_b"])[["iou", "area_ratio_a_over_b"]].mean().reset_index()
        L += ["## Model vs model by member (mean over shared times)", "", df_to_markdown(byp, max_rows=80)]
    if len(cons):
        L += ["## Consensus (primary members)", "", df_to_markdown(cons)]
    L += ["## Notes", "",
          "- Models are aligned in UTC. Each model's own start time comes from its submit JSON or `start_time_utc`.",
          "- Deterministic runs (e.g. CAWFE) have one member, labelled `det` (percentile 0).",
          "- In model-vs-model rows `a_inside_b_frac` is the share of model A's burned area that model B also burns.",
          "- Arrival-time offsets against a snapshot-only model (e.g. CAWFE) bin the other model's TOA up to the "
          "snapshot times, so they resolve only to the snapshot interval; its `arrival_bias_h` against observations "
          "has the same limit.",
          "- Field statistics (`<field>_rmse/bias/pearson_r`) use cells where either model is non-zero, as in "
          "`intercompare_spread_models.py`.", ""]
    path.write_text("\n".join(L))


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------

def _model_handles(models, cfg):
    return [Patch(facecolor=m.color, alpha=0.5, label=f"{m.name} {_pct_label(model_cfg_view(cfg, m)['_primary'])}")
            for m in models]


def area_timeseries_models(ax, models, hourly, obs_tab, sources, cfg, t_mark=None):
    for m in models:
        mc = model_cfg_view(cfg, m)
        h = hourly[hourly.model == m.name].copy() if len(hourly) else hourly
        if not len(h):
            continue
        h["t"] = pd.to_datetime(h["time_utc"]).dt.tz_localize(None)
        lo, hi = mc["_envelope"]
        if lo != hi:
            ls = h[h.percentile == lo].set_index("t")["burned_area_km2"]
            hs = h[h.percentile == hi].set_index("t")["burned_area_km2"]
            ax.fill_between(ls.index, ls.values, hs.reindex(ls.index).values, color=m.color, alpha=0.15)
        p = h[h.percentile == mc["_primary"]]
        ax.plot(p["t"], p["burned_area_km2"], color=m.color, lw=2, marker="o" if len(p) < 4 else None,
                label=f"{m.name} {_pct_label(mc['_primary'])}" + (f" (p{lo}-p{hi})" if lo != hi else ""))
    if len(obs_tab):
        for src in sources:
            o = obs_tab[(obs_tab.source == src.name) & obs_tab["perimeter_area_km2"].notna()]
            if len(o):
                ax.plot(pd.to_datetime(o["time_utc"]).dt.tz_localize(None), o["perimeter_area_km2"], ls="none",
                        marker=src.style.get("marker", "o"), ms=7, color=src.style["perimeter_color"], mec="k",
                        label=f"{src.name} area")
    if t_mark is not None:
        ax.axvline(_naive(t_mark), color="k", lw=1, ls="--")
    ax.set_ylabel("Burned area (km²)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=6.5, loc="upper left", ncol=3)


def _model_panel(ax, grid, m, sources, rgb, t, cfg, tol_h, obs_age):
    mc = model_cfg_view(cfg, m)
    prim, (lo, hi) = mc["_primary"], mc["_envelope"]
    _background(ax, grid, rgb)
    b, f, h = m.at_time(prim, t, tol_h)
    held = False
    if b is None and getattr(m, "kind", "") == "snapshots":   # show the latest earlier snapshot, marked as held
        rel = m.rel_hours(t)
        ks = [k for k in m.deck.hours_axis() if k <= rel]
        if ks:
            h, held = ks[-1], True
            b = m.burned(prim, h)
            f = None
    if b is None:
        ax.text(0.5, 0.5, "no output at this time", transform=ax.transAxes, ha="center", va="center", fontsize=9,
                bbox=dict(facecolor="white", alpha=0.8))
    else:
        over = np.zeros((*grid.shape, 4))
        over[b] = matplotlib.colors.to_rgba(m.color, 0.22 if held else 0.45)
        ax.imshow(over, extent=grid.extent, origin="upper", zorder=2, interpolation="nearest")
        if lo != hi:
            _contour(ax, grid, m.at_time(hi, t, tol_h)[0], m.color, 1.0, "--")
            _contour(ax, grid, m.at_time(lo, t, tol_h)[0], m.color, 1.0, ":")
        if f is not None and f.any():
            over = np.zeros((*grid.shape, 4))
            over[f] = matplotlib.colors.to_rgba("#ff1a1a", 0.95)
            ax.imshow(over, extent=grid.extent, origin="upper", zorder=3, interpolation="nearest")
    for src in sources:
        s = _latest_snapshot(src, t, obs_age)
        if s is None:
            continue
        fresh = abs((t - s.time).total_seconds()) / 3600.0 <= float(cfg["matching"]["tolerance_hours"])
        ls = "-" if fresh else (0, (4, 2))
        plot_geom(ax, s.perimeter, src.style["perimeter_color"], lw=1.4, ls=ls, zorder=6)
        plot_geom(ax, s.front, src.style["front_color"], lw=2.2, ls=ls, zorder=7)
        if fresh:
            plot_detections(ax, s.detections, src.style, zorder=8)
    _km_axes(ax, grid)
    hh = f" (+{h:.0f} h)" if h is not None else ""
    if held:
        _contour(ax, grid, b, m.color, 1.4, "--")
        hh = f" (last output +{h:.0f} h)"
    ax.set_title(f"{m.name} {_pct_label(prim)}{hh}", fontsize=9, color=m.color, fontweight="bold")


def _obs_handles(sources):
    hs = []
    for src in sources:
        st = src.style
        hs.append(Line2D([], [], color=st["perimeter_color"], lw=1.4, label=f"{src.name} perimeter"))
        hs.append(Line2D([], [], color=st["front_color"], lw=2.2, label=f"{src.name} front"))
        if src.kind == "safd":
            hs.append(Patch(color=st.get("detection_color", st["front_color"]), label=f"{src.name} active fire"))
    return hs


def intercomparison_animation(out_dir: Path, grid, models, sources, rgb_frames, hourly, obs_tab, cfg) -> dict:
    acfg = cfg["animation"]
    tol_h = float(cfg["intercomparison"]["time_tolerance_hours"])
    frames_dir = out_dir / "frames"
    if frames_dir.exists():
        shutil.rmtree(frames_dir)
    frames_dir.mkdir(parents=True)
    t0 = min(min(_abs_times(m)) for m in models)
    t1 = max(max(_abs_times(m)) for m in models)
    step = max(1, int(acfg.get("frame_step_hours", 1)))
    times = list(pd.date_range(t0.floor("h"), t1.ceil("h"), freq=f"{step}h"))
    prefer = [s.get("name") for s in cfg["reference_rgb"].get("sources") or []]
    n = len(models)
    aspect = grid.height / grid.width
    pw = 4.6
    paths = []
    for i, t in enumerate(times):
        rgb = select_rgb(rgb_frames, t, float(cfg["reference_rgb"]["max_age_hours"]), prefer)
        fig = plt.figure(figsize=(pw * n, pw * aspect + 3.3))
        gs = fig.add_gridspec(2, n, height_ratios=[pw * aspect, 1.8], hspace=0.5, wspace=0.12)
        for j, m in enumerate(models):
            ax = fig.add_subplot(gs[0, j])
            _model_panel(ax, grid, m, sources, rgb, t, cfg, tol_h, float(acfg["obs_max_age_hours"]))
        hs = [Patch(facecolor="#999", alpha=0.5, label="Model burned (primary)"),
              Line2D([], [], color="#666", lw=1, ls="--", label="Upper / lower envelope"),
              Line2D([], [], color="#ff1a1a", lw=2.5, label="Model active front")] + _obs_handles(sources)
        axt = fig.add_subplot(gs[1, :])
        y1 = axt.get_position().y1
        fig.legend(handles=hs, loc="lower center", bbox_to_anchor=(0.5, y1 + 0.01), ncol=min(len(hs), 6), fontsize=7,
                   framealpha=0.9)
        area_timeseries_models(axt, models, hourly, obs_tab, sources, cfg, t_mark=t)
        axt.set_xlim(_naive(t0 - pd.Timedelta(hours=1)), _naive(t1 + pd.Timedelta(hours=1)))
        fig.suptitle(f"{cfg['case_name']}: model intercomparison  {fmt_time(t)}\n"
                     f"RGB: {rgb.label if rgb else 'none available'}", fontsize=10)
        p = frames_dir / f"frame_{i:03d}.png"
        fig.savefig(p, dpi=int(acfg["dpi"]), bbox_inches="tight", facecolor="white")
        plt.close(fig)
        paths.append(p)
    out = {"frames": [str(p) for p in paths]}
    stem = out_dir / f"{cfg['case_name']}_intercomparison"
    fps = float(acfg.get("fps", 1))
    if paths and "gif" in acfg.get("formats", []):
        write_gif(paths, f"{stem}.gif", fps, float(acfg.get("end_pause_s", 1.5)))
        out["gif"] = f"{stem}.gif"
    if paths and "mp4" in acfg.get("formats", []) and shutil.which("ffmpeg"):
        try:
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i",
                            str(frames_dir / "frame_%03d.png"), "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                            "-r", "24", "-pix_fmt", "yuv420p", "-c:v", "libx264", f"{stem}.mp4"], check=True)
            out["mp4"] = f"{stem}.mp4"
        except Exception as exc:  # noqa: BLE001
            LOG.warning("mp4 encoding failed: %s", exc)
    return out


def intercomparison_figures(fig_dir: Path, grid, models, sources, rgb_frames, hourly, obs_tab, mvo, skill, mvm,
                            cons, cfg) -> list[str]:
    out = []
    tol_h = float(cfg["intercomparison"]["time_tolerance_hours"])
    prefer = [s.get("name") for s in cfg["reference_rgb"].get("sources") or []]

    fig, ax = plt.subplots(figsize=(9, 3.8))
    area_timeseries_models(ax, models, hourly, obs_tab, sources, cfg)
    ax.set_title(f"{cfg['case_name']}: burned area by model", fontsize=10)
    p = fig_dir / "area_timeseries_models.png"
    fig.savefig(p, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    out.append(str(p))

    if len(skill):
        sk = skill[skill.scope == ("common" if (skill.scope == "common").any() else "all")]
        mets = [(c, l) for c, l in (("growth_iou", "Growth-only IoU"), ("iou", "IoU"), ("area_bias_pct", "Area bias (%)"),
                                    ("perim_mean_sym_km", "Perimeter dist (km)"), ("front_mean_sym_km", "Front dist (km)"))
                if c in sk and sk[c].notna().any()]
        if mets:
            srcs = sorted(sk.source.unique())
            fig, axes = plt.subplots(1, len(mets), figsize=(3.2 * len(mets), 3.3), squeeze=False)
            for ax, (c, lab) in zip(axes[0], mets):
                w = 0.8 / max(1, len(models))
                for j, m in enumerate(models):
                    vals = [sk[(sk.source == s) & (sk.model == m.name)][c].mean() for s in srcs]
                    ax.bar(np.arange(len(srcs)) + (j - (len(models) - 1) / 2) * w, vals, w, color=m.color, label=m.name)
                ax.set_xticks(range(len(srcs)))
                ax.set_xticklabels(srcs, fontsize=8)
                ax.set_title(lab, fontsize=9)
                ax.axhline(0, color="k", lw=0.6)
                ax.grid(alpha=0.3, axis="y")
            axes[0][0].legend(fontsize=7)
            fig.suptitle(f"{cfg['case_name']}: skill vs observations (primary members, snapshots shared by all models)",
                         fontsize=10)
            fig.tight_layout()
            p = fig_dir / "skill_by_model.png"
            fig.savefig(p, dpi=140, bbox_inches="tight", facecolor="white")
            plt.close(fig)
            out.append(str(p))

        ev = mvo[~mvo.is_initial_state] if len(mvo) else mvo
        if len(ev):
            score = "growth_iou" if "growth_iou" in ev and ev["growth_iou"].notna().any() else "iou"
            srcs = sorted(ev.source.unique())
            fig, axes = plt.subplots(1, len(srcs), figsize=(4.2 * len(srcs), 3.3), squeeze=False)
            for ax, s in zip(axes[0], srcs):
                for j, m in enumerate(models):
                    g = ev[(ev.source == s) & (ev.model == m.name)].groupby("percentile")[score].mean()
                    if not len(g):
                        continue
                    if list(g.index) == [DETERMINISTIC_PCT]:
                        ax.axhline(g.iloc[0], color=m.color, lw=2, ls="--", label=f"{m.name} (det)")
                    else:
                        ax.plot(g.index, g.values, marker="o", color=m.color, label=m.name)
                ax.set_xlabel("Ensemble percentile")
                ax.set_title(f"{score} vs {s}", fontsize=9)
                ax.grid(alpha=0.3)
                ax.legend(fontsize=7)
            fig.tight_layout()
            p = fig_dir / "skill_vs_percentile_by_model.png"
            fig.savefig(p, dpi=140, bbox_inches="tight", facecolor="white")
            plt.close(fig)
            out.append(str(p))

    if len(mvm):
        prim = mvm[mvm.is_primary_pair]
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
        pair_colors = ["#1f77b4", "#d62728", "#8c564b", "#7f7f7f", "#17becf", "#bcbd22"]
        for k, ((a, b), g) in enumerate(prim.groupby(["model_a", "model_b"])):
            t = pd.to_datetime(g["time_utc"]).dt.tz_localize(None)
            c = pair_colors[k % len(pair_colors)]
            axes[0].plot(t, g["iou"], marker="o", ms=3, color=c, label=f"{a} vs {b}")
            axes[1].plot(t, g["area_ratio_a_over_b"], marker="o", ms=3, color=c, label=f"{a} / {b}")
        axes[0].set_title("Pairwise IoU (primary members)", fontsize=9)
        axes[1].set_title("Area ratio A / B", fontsize=9)
        axes[1].axhline(1, color="k", lw=0.6)
        for ax in axes:
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
            ax.tick_params(labelsize=7)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7)
        fig.tight_layout()
        p = fig_dir / "model_pairs_timeseries.png"
        fig.savefig(p, dpi=140, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        out.append(str(p))

    # agreement maps at shared times with observations (and the last shared time)
    times = []
    if len(cons):
        times.append(pd.Timestamp(cons["time_utc"].iloc[-1]))
    if len(mvo):
        for t in sorted(mvo[~mvo.is_initial_state]["obs_time_utc"].unique()):
            times.append(pd.Timestamp(t))
    seen = set()
    for t in times:
        key = t.strftime("%Y%m%dT%H%M")
        if key in seen:
            continue
        seen.add(key)
        p = _agreement_map(fig_dir, grid, models, sources, rgb_frames, t, cfg, tol_h, prefer)
        if p:
            out.append(p)
    return out


def _agreement_map(fig_dir, grid, models, sources, rgb_frames, t, cfg, tol_h, prefer):
    masks = {}
    for m in models:
        b, _, _ = m.at_time(model_cfg_view(cfg, m)["_primary"], t, max(tol_h, 1.0))
        if b is not None:
            masks[m.name] = (m, b)
    if not masks:
        return None
    rgb = select_rgb(rgb_frames, t, float(cfg["reference_rgb"]["max_age_hours"]), prefer)
    n = len(masks)
    fig, axes = plt.subplots(1, 2, figsize=(10, 6 * grid.height / grid.width + 1.0),
                             gridspec_kw={"width_ratios": [3, 1.6]})
    ax = axes[0]
    _background(ax, grid, rgb)
    cnt = np.sum([b for _, b in masks.values()], axis=0)
    cmap = matplotlib.colormaps["YlOrRd"].resampled(n)
    ax.imshow(np.ma.masked_equal(cnt, 0), extent=grid.extent, origin="upper", cmap=cmap, vmin=0.5, vmax=n + 0.5,
              alpha=0.6, interpolation="nearest", zorder=2)
    for m, b in masks.values():
        _contour(ax, grid, b, m.color, 1.6)
    hs = [Line2D([], [], color=m.color, lw=1.6, label=m.name) for m, _ in masks.values()]
    hs += [Patch(color=cmap(k - 1), alpha=0.6, label=f"{k} model{'s' if k > 1 else ''}") for k in range(1, n + 1)]
    for src in sources:
        s = min(src.snapshots, key=lambda x: abs((x.time - t).total_seconds()), default=None)
        if s is not None and abs((s.time - t).total_seconds()) / 3600.0 <= float(cfg["matching"]["tolerance_hours"]):
            plot_geom(ax, s.perimeter, src.style["perimeter_color"], lw=2.0, ls=(0, (3, 1.5)), zorder=7)
            hs.append(Line2D([], [], color=src.style["perimeter_color"], lw=2, ls="--", label=f"{src.name} {fmt_time(s.time)}"))
    _km_axes(ax, grid)
    ax.legend(handles=hs, loc="lower left", fontsize=7, framealpha=0.85)
    ax.set_title(f"Model agreement {fmt_time(t)} ({'RGB ' + rgb.label if rgb else 'no RGB'})", fontsize=9)
    ax2 = axes[1]
    ax2.axis("off")
    px = grid.pixel_area_km2
    lines = [f"Primary members at {fmt_time(t)}", ""]
    for name, (m, b) in masks.items():
        lines.append(f"{name:<14s} {b.sum() * px:9.1f} km²")
    lines += ["", f"{'burned by all':<14s} {(cnt == n).sum() * px:9.1f} km²",
              f"{'burned by any':<14s} {(cnt > 0).sum() * px:9.1f} km²", ""]
    names = list(masks)
    for a, b in itertools.combinations(names, 2):
        ma, mb = masks[a][1], masks[b][1]
        u = (ma | mb).sum()
        lines.append(f"IoU {a} / {b}: {((ma & mb).sum() / u) if u else float('nan'):.3f}")
    ax2.text(0.0, 0.95, "\n".join(lines), va="top", family="monospace", fontsize=8.5)
    fig.suptitle(f"{cfg['case_name']}: model agreement", fontsize=11)
    p = fig_dir / f"model_agreement_{t:%Y%m%dT%H%M}.png"
    fig.savefig(p, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return str(p)


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------

def run_intercomparison(out_dir: Path, models, sources, grid, rgb_frames, obs_tab, cfg) -> dict:
    idir = out_dir / "intercomparison"
    tdir, fdir, adir = idir / "tables", idir / "figures", idir / "animation"
    for d in (tdir, fdir, adir):
        d.mkdir(parents=True, exist_ok=True)
    tol_h = float(cfg["intercomparison"]["time_tolerance_hours"])
    times = shared_times(models, tol_h)
    LOG.info("Intercomparison: %d models, %d shared time(s)", len(models), len(times))
    mvo, hourly, intervals = model_vs_obs_tables(models, sources, grid, cfg)
    skill = model_skill_table(mvo)
    mvm = model_vs_model_table(models, grid, cfg, times)
    cons = consensus_table(models, grid, cfg, times)
    inv = pd.DataFrame([{"model": m.name, "type": m.kind, "start_time_utc": fmt_time(m.deck.start_time),
                         "hours": ",".join(f"{h:g}" for h in m.deck.hours_axis()),
                         "percentiles": ",".join(map(str, m.percentiles)), "burned_source": m.burned_source,
                         "fields": ",".join(getattr(m.deck, "fields", [])), "source": "; ".join(m.deck.meta.get("files") or []) or str(m.deck.model_dir)}
                        for m in models])
    for name, df in (("model_inventory", inv), ("model_vs_obs", mvo), ("model_hourly", hourly),
                     ("model_intervals", intervals), ("model_skill", skill), ("model_vs_model", mvm),
                     ("model_consensus", cons)):
        df.to_csv(tdir / f"{name}.csv", index=False)
        (tdir / f"{name}.md").write_text(df_to_markdown(df, max_rows=200))
    summ = summarize_intercomparison(models, skill, mvm, cons, hourly, cfg)
    write_intercomparison_md(idir / "summary_intercomparison.md", summ, skill, mvm, cons, cfg)
    figs = intercomparison_figures(fdir, grid, models, sources, rgb_frames, hourly, obs_tab, mvo, skill, mvm, cons, cfg)
    anim = {}
    if cfg["animation"].get("enabled", True) and cfg["intercomparison"].get("animation", True):
        LOG.info("Rendering intercomparison animation")
        anim = intercomparison_animation(adir, grid, models, sources, rgb_frames, hourly, obs_tab, cfg)
    summ["artifacts"] = {"dir": str(idir), "figures": figs, **{k: v for k, v in anim.items() if k != "frames"}}
    return summ


def intercomparison_row(summ: dict) -> dict:
    """Flat columns for case_summary_row / aggregate."""
    row = {}
    for key, recs in summ.get("skill", {}).items():
        for r in recs:
            for c in ("iou", "growth_iou", "area_bias_pct", "front_mean_sym_km", "rank"):
                if c in r and r[c] is not None and not (isinstance(r[c], float) and math.isnan(r[c])):
                    row[f"{r['model']}__{key}__{c}"] = r[c]
    for key, d in summ.get("pairs", {}).items():
        for c in ("mean_iou", "final_iou", "final_area_ratio_a_over_b"):
            if c in d:
                row[f"{key}__{c}"] = d[c]
    if summ.get("consensus"):
        row["consensus_iou_final"] = summ["consensus"].get("consensus_iou")
    return row
