"""Figures and animations for automated case reports."""
from __future__ import annotations

import logging
import shutil
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from case_report_io import AnalysisGrid, ObservationSource, RGBFrame, SimOnGrid, fmt_time, rasterize_on_grid, select_rgb

LOG = logging.getLogger("case_report")

SIM_FILL = "#ff7a00"
SIM_FRONT = "#ff1a1a"
ENV_COLOR = "#ffd27a"
AGREE_CMAP = ListedColormap(["#00000000", "#ff8c00", "#e6194b", "#1e64ff"])  # none, both, sim-only, obs-only


def _naive(t: pd.Timestamp):
    return pd.Timestamp(t).tz_convert("UTC").tz_localize(None).to_pydatetime()


def plot_geom(ax, g, color, lw=1.5, ls="-", ms=6, marker="o", alpha=1.0, zorder=5):
    if g is None or g.is_empty:
        return
    gt = g.geom_type
    if gt in ("Polygon", "MultiPolygon"):
        polys = [g] if gt == "Polygon" else list(g.geoms)
        for p in polys:
            x, y = p.exterior.xy
            ax.plot(x, y, color=color, lw=lw, ls=ls, alpha=alpha, zorder=zorder)
            for r in p.interiors:
                x, y = r.xy
                ax.plot(x, y, color=color, lw=lw * 0.6, ls=ls, alpha=alpha, zorder=zorder)
    elif gt in ("LineString", "LinearRing", "MultiLineString"):
        lines = [g] if gt != "MultiLineString" else list(g.geoms)
        for ln in lines:
            x, y = ln.xy
            ax.plot(x, y, color=color, lw=lw, ls=ls, alpha=alpha, zorder=zorder, solid_capstyle="round")
    elif gt in ("Point", "MultiPoint"):
        pts = [g] if gt == "Point" else list(g.geoms)
        ax.scatter([p.x for p in pts], [p.y for p in pts], s=ms, c=color, marker=marker, alpha=alpha,
                   zorder=zorder, linewidths=0)
    elif gt == "GeometryCollection":
        for sub in g.geoms:
            plot_geom(ax, sub, color, lw, ls, ms, marker, alpha, zorder)


def fill_geom(ax, g, color, alpha=0.9, zorder=7, hatch=None, edge=None):
    """Filled polygons (e.g. SAFD active-fire pixels, cloud masks)."""
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path as MPath

    if g is None or g.is_empty:
        return
    polys = [g] if g.geom_type == "Polygon" else [p for p in getattr(g, "geoms", []) if p.geom_type == "Polygon"]
    for p in polys:
        verts, codes = [], []
        for ring in [p.exterior, *p.interiors]:
            xy = np.asarray(ring.coords)
            verts.extend(xy)
            codes.extend([MPath.MOVETO] + [MPath.LINETO] * (len(xy) - 2) + [MPath.CLOSEPOLY])
        ax.add_patch(PathPatch(MPath(verts, codes), facecolor=color if not hatch else "none", alpha=alpha,
                               hatch=hatch, edgecolor=edge or (color if hatch else "none"), lw=0, zorder=zorder))


def plot_detections(ax, g, style, zorder=7):
    if g is None or g.is_empty:
        return
    if "Polygon" in g.geom_type:
        fill_geom(ax, g, style.get("detection_color", style["front_color"]), alpha=0.95, zorder=zorder)
    else:
        plot_geom(ax, g, style.get("detection_color", style["front_color"]), ms=7, marker=style.get("marker", "o"),
                  zorder=zorder)


def _background(ax, grid: AnalysisGrid, rgb: RGBFrame | None):
    if rgb is not None:
        img = rgb.rgb.copy()
        img[~rgb.valid] = 235
        ax.imshow(img, extent=grid.extent, origin="upper", interpolation="bilinear", zorder=0)
    else:
        ax.imshow(np.full((*grid.shape, 3), 225, np.uint8), extent=grid.extent, origin="upper", zorder=0)


def _km_axes(ax, grid: AnalysisGrid):
    l, r, b, t = grid.extent
    ax.set_xlim(l, r)
    ax.set_ylim(b, t)
    if grid.crs.is_geographic:
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        return
    xt = ax.get_xticks()
    yt = ax.get_yticks()
    ax.set_xticks(xt)
    ax.set_yticks(yt)
    ax.set_xticklabels([f"{(v - l) / 1000:.0f}" for v in xt], fontsize=7)
    ax.set_yticklabels([f"{(v - b) / 1000:.0f}" for v in yt], fontsize=7)
    ax.set_xlim(l, r)
    ax.set_ylim(b, t)
    ax.set_xlabel("km (east)", fontsize=8)
    ax.set_ylabel("km (north)", fontsize=8)


def _contour(ax, grid: AnalysisGrid, mask, color, lw, ls="-", zorder=4):
    if mask is None or not mask.any():
        return
    l, r, b, t = grid.extent
    xs = np.linspace(l, r, grid.width)
    ys = np.linspace(t, b, grid.height)
    ax.contour(xs, ys, mask.astype(float), levels=[0.5], colors=[color], linewidths=lw, linestyles=ls, zorder=zorder)


def _latest_snapshot(src: ObservationSource, t: pd.Timestamp, max_age_h: float):
    best = None
    for s in src.snapshots:
        dt = (t - s.time).total_seconds() / 3600.0
        if -0.5 <= dt <= max_age_h and (best is None or s.time > best.time):
            best = s
    return best


def render_map_panel(ax, grid, sim: SimOnGrid, sources, rgb, t_rel_h, t_abs, cfg, show_obs=True,
                     obs_max_age=12.0, legend=True):
    prim = cfg["_primary"]
    lo, hi = cfg["_envelope"]
    _background(ax, grid, rgb)
    b = sim.burned(prim, t_rel_h)
    if b is not None and b.any():
        over = np.zeros((*grid.shape, 4), dtype=float)
        over[b] = matplotlib.colors.to_rgba(SIM_FILL, 0.42)
        ax.imshow(over, extent=grid.extent, origin="upper", zorder=2, interpolation="nearest")
    if hi != prim:
        _contour(ax, grid, sim.burned(hi, t_rel_h), ENV_COLOR, 1.1, "--")
    if lo != prim:
        _contour(ax, grid, sim.burned(lo, t_rel_h), ENV_COLOR, 1.1, ":")
    f = sim.front(prim, t_rel_h)
    if f is not None and f.any():
        over = np.zeros((*grid.shape, 4), dtype=float)
        over[f] = matplotlib.colors.to_rgba(SIM_FRONT, 0.95)
        ax.imshow(over, extent=grid.extent, origin="upper", zorder=3, interpolation="nearest")
    handles = [Patch(facecolor=SIM_FILL, alpha=0.45, label=f"Sim burned p{prim}"),
               Line2D([], [], color=SIM_FRONT, lw=2.5, label=f"Sim active front p{prim}")]
    if hi != prim or lo != prim:
        handles.append(Line2D([], [], color=ENV_COLOR, lw=1.2, ls="--", label=f"Envelope p{lo}(:)/p{hi}(--)"))
    obs_labels = []
    if show_obs:
        for src in sources:
            s = _latest_snapshot(src, t_abs, obs_max_age)
            if s is None:
                continue
            age = (t_abs - s.time).total_seconds() / 3600.0
            fresh = abs(age) <= float(cfg["matching"]["tolerance_hours"])
            ls = "-" if fresh else (0, (4, 2))
            st = src.style
            plot_geom(ax, s.perimeter, st["perimeter_color"], lw=1.6, ls=ls, zorder=6)
            plot_geom(ax, s.front, st["front_color"], lw=2.8, ls=ls, zorder=7)
            if s.invalid is not None and fresh and cfg["animation"].get("show_invalid", True):
                fill_geom(ax, s.invalid, "#808080", alpha=0.35, zorder=5, hatch="////", edge="#9a9a9a")
                handles.append(Patch(facecolor="none", edgecolor="#9a9a9a", hatch="////",
                                     label=f"{src.name} cloud/no data"))
            plot_detections(ax, s.detections, st, zorder=8)
            if s.perimeter is not None:
                handles.append(Line2D([], [], color=st["perimeter_color"], lw=1.6, label=f"{src.name} perimeter"))
            if s.front is not None:
                handles.append(Line2D([], [], color=st["front_color"], lw=2.8, label=f"{src.name} front"))
            if s.detections is not None:
                handles.append(Patch(color=st.get("detection_color", st["front_color"]), label=f"{src.name} active fire"))
            obs_labels.append(f"{src.name} {fmt_time(s.time)}" + ("" if fresh else f" ({age:+.0f} h old)"))
    _km_axes(ax, grid)
    if legend == "below":
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=4, fontsize=6.5,
                  framealpha=0.9, columnspacing=1.0, handlelength=1.8)
    elif legend:
        ax.legend(handles=handles, loc="lower left", fontsize=6.5, framealpha=0.85)
    return obs_labels


def render_field_panel(ax, grid, sim: SimOnGrid, fld, pct, t_rel_h, vmax, rgb=None):
    _background(ax, grid, rgb)
    a = sim.field_at(fld, pct, t_rel_h)
    im = None
    if a is not None:
        a = np.where(np.isfinite(a) & (a > 0), a, np.nan)
        im = ax.imshow(a, extent=grid.extent, origin="upper", cmap="inferno", vmin=0, vmax=vmax,
                       interpolation="nearest", zorder=2)
    _km_axes(ax, grid)
    ax.set_title(f"{fld} p{pct}", fontsize=9)
    return im


def render_timeseries(ax, hourly: pd.DataFrame, obs_tab: pd.DataFrame, sources, cfg, t_mark=None):
    prim = cfg["_primary"]
    lo, hi = cfg["_envelope"]
    if len(hourly):
        h = hourly.copy()
        h["t"] = pd.to_datetime(h["time_utc"]).dt.tz_localize(None)
        lo_s = h[h["percentile"] == lo].set_index("t")["burned_area_km2"]
        hi_s = h[h["percentile"] == hi].set_index("t")["burned_area_km2"]
        if len(lo_s) and len(hi_s):
            ax.fill_between(lo_s.index, lo_s.values, hi_s.reindex(lo_s.index).values, color=SIM_FILL, alpha=0.18,
                            label=f"Sim p{lo}-p{hi}")
        p = h[h["percentile"] == prim]
        ax.plot(p["t"], p["burned_area_km2"], color=SIM_FILL, lw=2, label=f"Sim p{prim}")
    if len(obs_tab):
        t0, t1 = ax.get_xlim()
        for src in sources:
            o = obs_tab[(obs_tab["source"] == src.name) & obs_tab["perimeter_area_km2"].notna()]
            if not len(o):
                continue
            ot = pd.to_datetime(o["time_utc"]).dt.tz_localize(None)
            keep = (ot >= mdates.num2date(t0).replace(tzinfo=None) - pd.Timedelta(hours=13)) & \
                   (ot <= mdates.num2date(t1).replace(tzinfo=None) + pd.Timedelta(hours=13))
            ax.plot(ot[keep], o["perimeter_area_km2"][keep], ls="none", marker=src.style.get("marker", "o"), ms=7,
                    color=src.style["perimeter_color"], mec="k", label=f"{src.name} area")
    if t_mark is not None:
        ax.axvline(_naive(t_mark), color="k", lw=1, ls="--")
    ax.set_ylabel("Burned area (km²)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=6.5, loc="upper left", ncol=3)


# --------------------------------------------------------------------------
# Animation
# --------------------------------------------------------------------------

def write_gif(paths, gif_path, fps: float, end_pause_s: float = 0.0):
    """GIF with an explicit per-frame delay of 1/fps seconds (GIF delays are stored in milliseconds)."""
    from PIL import Image

    ims = [Image.open(p).convert("RGB") for p in paths]
    w, h = min(im.width for im in ims), min(im.height for im in ims)
    ims = [im.resize((w, h)) for im in ims]
    dur = [int(round(1000.0 / fps))] * len(ims)
    dur[-1] += int(round(1000.0 * end_pause_s))
    ims[0].save(gif_path, save_all=True, append_images=ims[1:], duration=dur, loop=0, optimize=False)


def make_animation(out_dir: Path, grid, sim: SimOnGrid, sources, rgb_frames, hourly, obs_tab, cfg) -> dict:
    acfg = cfg["animation"]
    frames_dir = out_dir / "frames"
    if frames_dir.exists():
        shutil.rmtree(frames_dir)
    frames_dir.mkdir(parents=True)
    prim = cfg["_primary"]
    fld = cfg["simulation"].get("display_field")
    show_field = acfg.get("show_field_panel", True) and fld in sim.deck.hourly
    vmax = None
    if show_field:
        vals = []
        for h in sim.deck.hours_axis():
            a = sim.field_at(fld, prim, h)
            if a is not None and np.isfinite(a).any() and (a > 0).any():
                vals.append(np.nanpercentile(a[a > 0], 98))
        vmax = max(vals) if vals else 1.0
    hours = sim.deck.hours_axis()
    step = max(1, int(acfg.get("frame_step_hours", 1)))
    hours = hours[::step] if len(hours) > 1 else hours
    prefer = [s.get("name") for s in cfg["reference_rgb"].get("sources") or []]
    paths = []
    aspect = grid.height / grid.width
    for i, h in enumerate(hours):
        t = sim.deck.start_time + pd.Timedelta(hours=h)
        rgb = select_rgb(rgb_frames, t, float(cfg["reference_rgb"]["max_age_hours"]), prefer)
        ncol = 2 if show_field else 1
        fig_w = 11.5 if show_field else 7.5
        fig = plt.figure(figsize=(fig_w, fig_w / ncol * aspect + 3.0))
        gs = fig.add_gridspec(2, ncol, height_ratios=[fig_w / ncol * aspect, 1.9], hspace=0.40, wspace=0.18)
        ax = fig.add_subplot(gs[0, 0])
        labels = render_map_panel(ax, grid, sim, sources, rgb, h, t, cfg, obs_max_age=float(acfg["obs_max_age_hours"]),
                                  legend="below")
        ax.set_title("Simulation vs observations", fontsize=9)
        if show_field:
            ax2 = fig.add_subplot(gs[0, 1])
            im = render_field_panel(ax2, grid, sim, fld, prim, h, vmax, rgb)
            if im is not None:
                cb = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.02)
                cb.ax.tick_params(labelsize=7)
        axt = fig.add_subplot(gs[1, :])
        render_timeseries(axt, hourly, obs_tab, sources, cfg, t_mark=t)
        sub = f"RGB: {rgb.label}" if rgb is not None else "RGB: none available"
        if labels:
            sub += "  |  Obs: " + ", ".join(labels)
        fig.suptitle(f"{cfg['case_name']}  {fmt_time(t)}  (sim +{h:.0f} h)\n{sub}", fontsize=9.5)
        p = frames_dir / f"frame_{i:03d}.png"
        fig.savefig(p, dpi=int(acfg["dpi"]), bbox_inches="tight", facecolor="white")
        plt.close(fig)
        paths.append(p)
    out = {"frames": [str(p) for p in paths]}
    if not paths:
        return out
    fps = float(acfg.get("fps", 1))
    stem = out_dir / f"{cfg['case_name']}_animation"
    if "gif" in acfg.get("formats", []):
        write_gif(paths, f"{stem}.gif", fps, float(acfg.get("end_pause_s", 1.5)))
        out["gif"] = f"{stem}.gif"
    if "mp4" in acfg.get("formats", []) and shutil.which("ffmpeg"):
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", str(frames_dir / "frame_%03d.png"),
               "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-r", "24", "-pix_fmt", "yuv420p", "-c:v", "libx264", f"{stem}.mp4"]
        try:
            subprocess.run(cmd, check=True)
            out["mp4"] = f"{stem}.mp4"
        except Exception as exc:  # noqa: BLE001
            LOG.warning("mp4 encoding failed: %s", exc)
    return out


# --------------------------------------------------------------------------
# Static figures
# --------------------------------------------------------------------------

def matchup_figures(fig_dir: Path, grid, sim: SimOnGrid, sources, rgb_frames, match: pd.DataFrame, cfg) -> list[str]:
    prim = cfg["_primary"]
    out = []
    if not len(match):
        return out
    prefer = [s.get("name") for s in cfg["reference_rgb"].get("sources") or []]
    for src in sources:
        m = match[(match["source"] == src.name) & (match["percentile"] == prim)]
        for _, r in m.iterrows():
            snap = next(s for s in src.snapshots if s.index == r["obs_index"])
            h = float(r["sim_hours"])
            t = snap.time
            rgb = select_rgb(rgb_frames, t, float(cfg["reference_rgb"]["max_age_hours"]), prefer)
            fig, axes = plt.subplots(1, 2, figsize=(12, 6 * grid.height / grid.width + 1.2))
            ax = axes[0]
            _background(ax, grid, rgb)
            b = sim.burned(prim, h)
            if snap.perimeter is not None:
                o = rasterize_on_grid(snap.perimeter, grid)
                cat = np.zeros(grid.shape, np.uint8)
                cat[b & o] = 1
                cat[b & ~o] = 2
                cat[~b & o] = 3
                ax.imshow(np.ma.masked_equal(cat, 0), extent=grid.extent, origin="upper", cmap=AGREE_CMAP,
                          vmin=0, vmax=3, alpha=0.6, interpolation="nearest", zorder=2)
            else:
                _contour(ax, grid, b, SIM_FILL, 1.5)
            plot_geom(ax, snap.front, src.style["front_color"], lw=2.8, zorder=7)
            if snap.invalid is not None:
                fill_geom(ax, snap.invalid, "#808080", alpha=0.35, zorder=5, hatch="////", edge="#9a9a9a")
            plot_detections(ax, snap.detections, src.style, zorder=8)
            f = sim.front(prim, h)
            if f is not None and f.any():
                over = np.zeros((*grid.shape, 4))
                over[f] = matplotlib.colors.to_rgba(SIM_FRONT, 0.95)
                ax.imshow(over, extent=grid.extent, origin="upper", zorder=6, interpolation="nearest")
            _km_axes(ax, grid)
            ax.legend(handles=[Patch(color="#ff8c00", label="Both"), Patch(color="#e6194b", label="Simulation only"),
                               Patch(color="#1e64ff", label=f"{src.name} only"),
                               Line2D([], [], color=SIM_FRONT, lw=2.5, label="Sim front"),
                               Line2D([], [], color=src.style["front_color"], lw=2.5, label=f"{src.name} front")],
                      loc="lower left", fontsize=7, framealpha=0.85)
            ax.set_title(f"Agreement p{prim}  ({'RGB ' + rgb.label if rgb else 'no RGB'})", fontsize=9)
            ax2 = axes[1]
            ax2.axis("off")
            keys = [("iou", "IoU"), ("growth_iou", "Growth-only IoU"), ("dice", "Dice"), ("precision", "Precision"),
                    ("recall", "Recall"), ("sim_area_km2", "Sim area km²"), ("obs_area_km2", "Obs area km²"),
                    ("area_bias_pct", "Area bias %"), ("perim_mean_sym_km", "Perimeter mean dist km"),
                    ("perim_hausdorff_km", "Perimeter Hausdorff km"), ("front_mean_sym_km", "Front mean dist km"),
                    ("front_obs_within_tol_frac", "Obs front within tol"), ("obs_in_envelope_hi_frac", "Obs in upper envelope"),
                    ("arrival_bias_h", "Arrival bias h (+late)"), ("obs_unreached_frac", "Obs unreached frac"),
                    ("ch_iou", "Convex-hull IoU"), ("ssim", "SSIM"), ("frontmask_iou", "Front-mask IoU"),
                    ("det_in_burned_frac", "Active fire inside sim"), ("det_near_front_frac", "Active fire near sim front"),
                    ("obs_invalid_over_sim_frac", "Sim area under cloud/no data")]
            lines = [f"{src.name} {fmt_time(t)}  vs  sim +{h:.0f} h (dt {r['dt_hours']:+.1f} h)", ""]
            for k, lab in keys:
                if k in r and pd.notna(r[k]):
                    lines.append(f"{lab:<28s} {r[k]:>9.3f}")
            ax2.text(0.02, 0.98, "\n".join(lines), va="top", family="monospace", fontsize=9)
            fig.suptitle(f"{cfg['case_name']}: {src.name} matchup", fontsize=11)
            p = fig_dir / f"matchup_{src.name}_{t:%Y%m%dT%H%M}_p{prim}.png"
            fig.savefig(p, dpi=130, bbox_inches="tight", facecolor="white")
            plt.close(fig)
            out.append(str(p))
    return out


def summary_plots(fig_dir: Path, hourly, obs_tab, match, sources, cfg) -> list[str]:
    out = []
    fig, ax = plt.subplots(figsize=(8, 3.6))
    render_timeseries(ax, hourly, obs_tab, sources, cfg)
    ax.set_title(f"{cfg['case_name']}: burned area", fontsize=10)
    p = fig_dir / "area_timeseries.png"
    fig.savefig(p, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    out.append(str(p))

    if len(hourly) and "growth_rate_km2_per_h" in hourly:
        fig, ax = plt.subplots(figsize=(8, 3.2))
        for pct, g in hourly.groupby("percentile"):
            ax.plot(pd.to_datetime(g["time_utc"]).dt.tz_localize(None), g["growth_rate_km2_per_h"],
                    lw=2.2 if pct == cfg["_primary"] else 0.9, alpha=1 if pct == cfg["_primary"] else 0.5,
                    label=f"p{pct}")
        ax.set_ylabel("Growth (km²/h)")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
        ax.grid(alpha=0.3)
        ax.legend(fontsize=6.5, ncol=6)
        ax.set_title(f"{cfg['case_name']}: simulated growth rate", fontsize=10)
        p = fig_dir / "growth_rate.png"
        fig.savefig(p, dpi=140, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        out.append(str(p))

    if len(match):
        ev = match[~match["is_initial_state"]] if (~match["is_initial_state"]).any() else match
        metrics = [(c, lab) for c, lab in (("iou", "IoU"), ("growth_iou", "Growth-only IoU"),
                                           ("perim_mean_sym_km", "Perimeter dist (km)"),
                                           ("front_mean_sym_km", "Front dist (km)"),
                                           ("recall", "Obs area covered (recall)"))
                   if c in ev and ev[c].notna().any()]
        if metrics:
            fig, axes = plt.subplots(1, len(metrics), figsize=(3.3 * len(metrics), 3.2), squeeze=False)
            for ax, (c, lab) in zip(axes[0], metrics):
                for src in sources:
                    g = ev[ev["source"] == src.name].groupby("percentile")[c].mean()
                    if g.notna().any():
                        ax.plot(g.index, g.values, marker=src.style.get("marker", "o"),
                                color=src.style["front_color"], label=src.name)
                ax.set_xlabel("Ensemble percentile")
                ax.set_title(lab, fontsize=9)
                ax.grid(alpha=0.3)
            axes[0][0].legend(fontsize=7)
            fig.suptitle(f"{cfg['case_name']}: skill vs ensemble percentile (mean over matched snapshots)", fontsize=10)
            fig.tight_layout()
            p = fig_dir / "metrics_vs_percentile.png"
            fig.savefig(p, dpi=140, bbox_inches="tight", facecolor="white")
            plt.close(fig)
            out.append(str(p))
    return out
