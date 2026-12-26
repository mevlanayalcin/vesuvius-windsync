#!/usr/bin/env python3
"""Render publication-grade 2x4 real-data comparison plates for vesuvius-windsync v4.2.0.

Works identically on PHerc0800 (open wedge, CW s_theta=-1) and PHerc0139 (full 360-deg loop, ACW s_theta=+1).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from PIL import Image


def render_plate(json_path: Path, npz_path: Path, out_png: Path, scroll_label: str) -> None:
    meta_doc = json.loads(json_path.read_text())
    with np.load(npz_path) as archive:
        d = {k: archive[k] for k in archive.files}

    ct = d["ct_ds"]
    H, W = ct.shape
    step_vis = int(d["step_vis"])
    z_vis = int(d["z_vis"])
    roi = d["roi_zyx"]
    umb_yx = d["umb_yx"]
    umb_px = ((umb_yx[1] - roi[4]) / step_vis, (umb_yx[0] - roi[2]) / step_vis)

    # Fixed display choices for the two supported benchmark ROIs.
    is_139 = "0139" in scroll_label
    if is_139 and tuple(roi) != (4640, 4992, 1408, 4800, 1280, 4992):
        scroll_label = "PHerc0139 (subvolume)"
    # Prefer the verified single-preset Strong Hodge + Poisson (l=12) arm when present in both JSON and NPZ;
    # otherwise fall back cleanly to the standard four-arm hero choice.
    runs_all = meta_doc["windsync_v42_sync_fusion"]
    has_strong12 = ("v42_strong_anchor_poisson" in runs_all) and ("w_v42_strong_anchor_poisson" in d)
    if has_strong12:
        v42_best_key = "v42_strong_anchor_poisson"
        v42_best_short = "v4.2 Strong Hodge + Poisson (l=12)"
        v42_best_zoom = "7. Zoom: WindSync v4.2 Strong + Poisson (l=12)"
    else:
        v42_best_key = "v42_hodge_grounded" if is_139 else "v42_hodge_grounded_octant_poisson"
        v42_best_short = "v4.2 Hodge-Grounded (Untwisted)" if is_139 else "v4.2 (Hodge + Octant + Poisson)"
        v42_best_zoom = "7. Zoom: WindSync v4.2 Hodge-Grounded" if is_139 else "7. Zoom: WindSync v4.2 Untwisted + Poisson"

    w_up = d["w_upstream_cut"]
    w_v41 = d["w_v41"]
    w_v42 = d[f"w_{v42_best_key}"]

    # Foreground mask from CT
    fg = ct > 0

    def _phase_rgb(w_arr: np.ndarray, cmap_name: str = "twilight_shifted") -> np.ndarray:
        cmap = plt.get_cmap(cmap_name)
        frac = np.mod(np.nan_to_num(w_arr, nan=0.0), 1.0)
        rgba = cmap(frac)
        rgb = rgba[..., :3].copy()
        bad = (~fg) | (~np.isfinite(w_arr))
        rgb[bad] = 0.06
        return rgb

    # Segment overlays (already in ROI-local L0 coords; divide by step_vis for pixel coords)
    segs_px = []
    for k in range(12):
        key = f"seg_{k}_xy"
        if key in d:
            xy = d[key] / float(step_vis)
            segs_px.append(xy)

    # Pick zoom box centered on richest segment overlap / branch-cut region
    if "0139" in scroll_label:
        # Center zoom box right on the theta=0 (+x) branch-cut ray to expose upstream discontinuity vs v4.2 smoothness!
        ux_p, uy_p = umb_px
        zw = min(int(W * 0.36), 340)
        zh = min(int(H * 0.36), 320)
        zx0 = max(10, min(W - zw - 10, int(ux_p + 40)))
        zy0 = max(10, min(H - zh - 10, int(uy_p - zh // 2)))
    else:
        # Center zoom box on dense central segment region in PHerc0800
        if segs_px:
            all_xy = np.vstack(segs_px)
            cx = float(np.median(all_xy[:, 0]))
            cy = float(np.median(all_xy[:, 1]))
        else:
            cx, cy = W * 0.5, H * 0.5
        zw = min(int(W * 0.42), 340)
        zh = min(int(H * 0.42), 380)
        zx0 = max(10, min(W - zw - 10, int(cx - zw * 0.5)))
        zy0 = max(10, min(H - zh - 10, int(cy - zh * 0.5)))
    zx1, zy1 = zx0 + zw, zy0 + zh

    # Extract exact metrics from JSON
    m = meta_doc["meta"]
    v40 = meta_doc.get("baseline_v4_hf")
    up_cut = meta_doc["upstream_stitcher"]["drop_cut"]
    up_int = meta_doc["upstream_stitcher"]["integer_shift_cut"]
    v41 = meta_doc["windsync_v41_global"]
    v42g = meta_doc["windsync_v42_global_p0fixes"]
    v42s = meta_doc["windsync_v42_sync_fusion"]["v42_hodge_grounded_octant_split"]
    v42_best = meta_doc["windsync_v42_sync_fusion"][v42_best_key]

    if m["z_vis"] != z_vis or list(m["roi_zyx"]) != roi.tolist() or not scroll_label.startswith(m["scroll"]):
        raise ValueError("Benchmark JSON and NPZ must describe the same scroll, ROI and slice")

    paired = v42_best["paired_vs_upstream_cut"]
    wins = f"{paired['b_better_count']}/{paired['n_paired']} wins"
    if "total_pts" in paired:
        wins += f" on {paired['total_pts']:,} paired pts"
    else:
        wins += " (legacy support)"
    up_scores = paired.get("upstream", up_cut["segments_branch_unwrapped"])
    v42_scores = paired.get("candidate", v42_best["segments"])
    seam = v42_best.get("matched_mid_z_seam", {})
    matched = bool(seam.get("n_valid"))
    seam_label = "matched seam" if matched else "mid-z seam"
    up_raw_std = up_cut["segments_raw"]["seg_std"]
    up_unw_std = up_scores["seg_std"]
    up_acc = up_scores["seg_acc05"] * 100.0
    up_slp = up_cut["heldout_rays"]["adj_k1"]["origin_slope"]
    up_p95 = seam["upstream_p95"] if matched else up_cut["seam_stats"]["mid_z_seam_grad_p95"]

    v41_std = v41["segments"]["seg_std"]
    v41_acc = v41["segments"]["seg_acc05"] * 100.0
    v41_slp = v41["heldout_50pct_rays"]["adj_k1"]["origin_slope"]

    v42_std = v42_scores["seg_std"]
    v42_acc = v42_scores["seg_acc05"] * 100.0
    v42_slp = v42_best["heldout_rays"]["adj_k1"]["origin_slope"]
    v42_p95 = seam["candidate_p95"] if matched else v42_best["seam_stats"]["mid_z_seam_grad_p95"]
    n_split = v42_best["split_stats"].get("n_split", 0)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
    })

    fig = plt.figure(figsize=(20.8, 11.6), dpi=180, facecolor="#0b1120")
    gs = fig.add_gridspec(2, 4, left=0.022, right=0.985, top=0.850, bottom=0.055, wspace=0.10, hspace=0.23)

    seg_colors = ["#22d3ee", "#facc15", "#f472b6", "#4ade80", "#fb923c", "#a78bfa"]

    # Title banner
    title_main = (
        f"vesuvius-windsync v4.2.0 — Real-Scroll Head-to-Head on {scroll_label} "
        f"(z = {z_vis:,} | {m['tiles_used']} identical WSM v3 192³ tiles | {m['n_segments']} public .tifxyz segments, {m['total_seg_pts']:,} pts)"
    )
    if abs(up_raw_std - up_unw_std) > 0.02:
        up_tag = f"Upstream drop_cut: raw {up_raw_std:.4f} w (unw {up_unw_std:.4f} w)"
    else:
        up_tag = f"Upstream drop_cut: {up_unw_std:.4f} w | int_shift: {up_int['segments_branch_unwrapped']['seg_std']:.4f} w"
    if has_strong12:
        transfer_tag = " (blind transfer)" if not is_139 else ""
        v42_banner = (
            f"v4.2 Global P0-fix: {v42g['segments']['seg_std']:.4f} w   •   "
            f"v4.2 Strong Hodge + Poisson (l=12{transfer_tag}): {v42_std:.4f} w ({v42_acc:.2f}%, slope={v42_slp:.4f})"
        )
    elif is_139:
        v42_banner = (
            f"v4.2 Global P0-fix: {v42g['segments']['seg_std']:.4f} w ({v42g['segments']['seg_acc05']*100:.1f}%)   •   "
            f"v4.2 Hodge-Grounded Untwisted: {v42_std:.4f} w ({v42_acc:.2f}%, slope={v42_slp:.4f})"
        )
    else:
        v42_banner = (
            f"WindSync v4.1 H=24: {v41_std:.4f} w   •   "
            f"WindSync v4.2 Hodge-Grounded + Octant ({n_split} split) + Poisson: {v42_std:.4f} w ({v42_acc:.2f}%, slope={v42_slp:.4f})"
        )
    title_sub = f"{up_tag}   •   {v42_banner}   •   {wins}"
    fig.text(0.5, 0.968, title_main, ha="center", va="top", color="#f8fafc", fontsize=14.0, fontweight="bold")
    fig.text(0.5, 0.930, title_sub, ha="center", va="top", color="#93c5fd", fontsize=10.4)

    def _style_ax(ax, title: str, subtitle: str, title_color: str = "#f8fafc"):
        ax.set_facecolor("#0b1120")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"{title}\n{subtitle}", color=title_color, fontsize=10.2, fontweight="bold", pad=6, linespacing=1.28)

    def _draw_zoom_rect(ax, color="#facc15"):
        rect = patches.Rectangle((zx0, zy0), zw, zh, linewidth=1.6, edgecolor=color, facecolor="none", linestyle="--")
        ax.add_patch(rect)

    def _draw_segs(ax, lw: float = 1.1, alpha: float = 0.92, in_zoom: bool = False):
        for k, xy in enumerate(segs_px):
            c = seg_colors[k % len(seg_colors)]
            if in_zoom:
                ax.scatter(xy[:, 0] - zx0, xy[:, 1] - zy0, s=3.5, c=c, alpha=alpha, linewidths=0)
            else:
                ax.scatter(xy[:, 0], xy[:, 1], s=1.8, c=c, alpha=alpha, linewidths=0)

    def _draw_umb(ax):
        if 0 <= umb_px[0] < W and 0 <= umb_px[1] < H:
            ax.plot(umb_px[0], umb_px[1], marker="+", color="#ef4444", markersize=11, markeredgewidth=2.0)

    # Row 1: Full-ROI Overview
    # Panel 1: CT + segments
    ax1 = fig.add_subplot(gs[0, 0])
    p2, p98 = np.percentile(ct[fg], [2, 98]) if np.any(fg) else (0, 255)
    ax1.imshow(ct, cmap="gray", vmin=p2, vmax=max(p98, p2 + 1), interpolation="nearest")
    _draw_segs(ax1)
    _draw_umb(ax1)
    _draw_zoom_rect(ax1)
    _style_ax(ax1, "1. Real CT + Public .tifxyz Segments", f"z={z_vis:,} | {len(segs_px)} overlays (dashed = zoom)")

    # Panel 2: Upstream tiled_stitch.py
    ax2 = fig.add_subplot(gs[0, 1])
    rgb_up = _phase_rgb(w_up)
    ax2.imshow(rgb_up, interpolation="nearest")
    _draw_umb(ax2)
    _draw_zoom_rect(ax2)
    up_sub = (
        f"raw std={up_raw_std:.4f} w | unw={up_unw_std:.4f} w | acc={up_acc:.2f}%"
        if abs(up_raw_std - up_unw_std) > 0.02
        else f"SEG std={up_unw_std:.4f} w | acc@0.5w={up_acc:.2f}% | slope={up_slp:.4f}"
    )
    _style_ax(ax2, "2. Upstream villa tiled_stitch (drop_cut)", up_sub, "#fca5a5")

    # Panel 3: WindSync v4.1 Global Hodge
    ax3 = fig.add_subplot(gs[0, 2])
    rgb_v41 = _phase_rgb(w_v41)
    ax3.imshow(rgb_v41, interpolation="nearest")
    _draw_umb(ax3)
    _draw_zoom_rect(ax3)
    _style_ax(ax3, "3. WindSync v4.1 Global Hodge (H=24)", f"SEG std={v41_std:.4f} w | acc@0.5w={v41_acc:.2f}% | HO slope={v41_slp:.4f}", "#fde68a")

    # Panel 4: WindSync v4.2
    ax4 = fig.add_subplot(gs[0, 3])
    rgb_v42 = _phase_rgb(w_v42)
    ax4.imshow(rgb_v42, interpolation="nearest")
    _draw_umb(ax4)
    _draw_zoom_rect(ax4)
    _style_ax(ax4, f"4. WindSync {v42_best_short}", f"SEG std={v42_std:.4f} w | acc@0.5w={v42_acc:.2f}% | slope={v42_slp:.4f}", "#4ade80")

    # Row 2: Zoomed Crops + Direct Seam Comparison
    sl_z = (slice(zy0, zy1), slice(zx0, zx1))

    # Panel 5: Zoomed CT + .tifxyz
    ax5 = fig.add_subplot(gs[1, 0])
    ax5.imshow(ct[sl_z], cmap="gray", vmin=p2, vmax=max(p98, p2 + 1), interpolation="nearest")
    _draw_segs(ax5, in_zoom=True)
    ax5.set_xlim(0, zw - 1)
    ax5.set_ylim(zh - 1, 0)
    _style_ax(ax5, "5. Zoom: CT + Ground-Truth .tifxyz Sheets", f"ROI crop x=[{zx0*step_vis+roi[4]}, {zx1*step_vis+roi[4]}] y=[{zy0*step_vis+roi[2]}, {zy1*step_vis+roi[2]}]")

    # Panel 6: Zoomed Upstream
    ax6 = fig.add_subplot(gs[1, 1])
    ax6.imshow(rgb_up[sl_z], interpolation="nearest")
    _draw_segs(ax6, in_zoom=True, alpha=0.85)
    ax6.set_xlim(0, zw - 1)
    ax6.set_ylim(zh - 1, 0)
    _style_ax(ax6, "6. Zoom: Upstream tiled_stitch.py", f"1 offset/tile | {seam_label} p95={up_p95:.4f}", "#fca5a5")

    # Panel 7: Zoomed WindSync v4.2
    ax7 = fig.add_subplot(gs[1, 2])
    ax7.imshow(rgb_v42[sl_z], interpolation="nearest")
    _draw_segs(ax7, in_zoom=True, alpha=0.85)
    ax7.set_xlim(0, zw - 1)
    ax7.set_ylim(zh - 1, 0)
    p7_sub = f"Untwisted | {seam_label} p95={v42_p95:.4f}"
    _style_ax(ax7, v42_best_zoom, p7_sub, "#4ade80")

    # Panel 8: Quantitative Bar Comparison (shifted right for generous clean y-label gutter!)
    ax8 = fig.add_subplot(gs[1, 3])
    pos8 = ax8.get_position()
    ax8.set_position([pos8.x0 + 0.030, pos8.y0 + 0.012, pos8.width - 0.052, pos8.height - 0.018])
    ax8.set_facecolor("#111827")
    if has_strong12 and is_139:
        v42_hodge_std = runs_all["v42_hodge_grounded"]["paired_vs_upstream_cut"]["candidate"]["seg_std"]
        labels = [
            "v4.1\n(H=24)",
            "Upstream\nraw cut",
            "Upstream\nunw cut",
            "v4.2\nHodge",
            "v4.2\nGlob P0",
            "v4.2\nStrong+P12",
        ]
        vals = [
            v41_std,
            up_raw_std,
            up_unw_std,
            v42_hodge_std,
            v42g["segments"]["seg_std"],
            v42_std,
        ]
        colors = ["#eab308", "#ef4444", "#fb923c", "#38bdf8", "#0ea5e9", "#22c55e"]
    elif has_strong12:
        v42_op_std = runs_all["v42_hodge_grounded_octant_poisson"]["paired_vs_upstream_cut"]["candidate"]["seg_std"]
        labels = [
            "v4.1\n(H=24)",
            "Upstream\ndrop_cut",
            "Upstream\nint_shift",
            "v4.2\nOct+P",
            "v4.2\nStrong+P12",
        ]
        vals = [
            v41_std,
            up_unw_std,
            up_int["segments_branch_unwrapped"]["seg_std"],
            v42_op_std,
            v42_std,
        ]
        colors = ["#eab308", "#f87171", "#fb923c", "#38bdf8", "#22c55e"]
    elif is_139:
        labels = [
            "v4.1\n(H=24)",
            "Upstream\nraw cut",
            "Upstream\nunw cut",
            "v4.2\nHodge",
            "v4.2\nGlob P0",
        ]
        vals = [
            v41_std,
            up_raw_std,
            up_unw_std,
            v42_std,
            v42g["segments"]["seg_std"],
        ]
        colors = ["#eab308", "#ef4444", "#fb923c", "#38bdf8", "#22c55e"]
    else:
        labels = [
            "v4.1\n(H=24)",
            "Upstream\ndrop_cut",
            "Upstream\nint_shift",
            "v4.2\nOctant",
            "v4.2\n+Poisson",
        ]
        vals = [
            v41_std,
            up_unw_std,
            up_int["segments_branch_unwrapped"]["seg_std"],
            v42s["segments"]["seg_std"],
            v42_std,
        ]
        colors = ["#eab308", "#f87171", "#fb923c", "#38bdf8", "#22c55e"]
    if v40:
        labels.insert(0, "v4.0 HF")
        vals.insert(0, v40["segments"]["seg_std"])
        colors.insert(0, "#64748b")
    y_pos = np.arange(len(labels))
    bars = ax8.barh(y_pos, vals, color=colors, edgecolor="#0f172a", height=0.62)
    ax8.set_yticks(y_pos)
    ax8.set_yticklabels(labels, color="#e2e8f0", fontsize=8.4, fontweight="bold")
    ax8.invert_yaxis()
    vmax = max(vals) * 1.28
    ax8.set_xlim(0, vmax)
    ax8.tick_params(axis="x", colors="#94a3b8", labelsize=8.5)
    ax8.set_xlabel("Median Segment Winding Std (wraps, lower is better ↓)", color="#cbd5e1", fontsize=8.8)
    ax8.grid(axis="x", color="#1e293b", linestyle="--", linewidth=0.7)
    ax8.set_axisbelow(True)
    for bar, v in zip(bars, vals):
        ax8.text(
            v + vmax * 0.018,
            bar.get_y() + bar.get_height() / 2.0,
            f"{v:.4f} w",
            va="center",
            ha="left",
            color="#f8fafc",
            fontsize=8.8,
            fontweight="bold",
        )
    ax8.set_title(
        f"8. Quantitative Summary ({scroll_label})\nLower SEG std indicates tighter sheets",
        color="#f8fafc",
        fontsize=9.8,
        fontweight="bold",
        pad=6,
        linespacing=1.28,
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180, facecolor="#0b1120")
    plt.close(fig)

    # Optimize PNG size cleanly with Pillow
    with Image.open(out_png) as im:
        im.load()
        im.save(out_png, format="PNG", optimize=True)
    print(f"[SAVED PLATE] {out_png} ({out_png.stat().st_size / 1e6:.2f} MB, {im.size[0]}x{im.size[1]})")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Render 2x4 real-data comparison plates for vesuvius-windsync v4.2.0.")
    ap.add_argument("--data-dir", type=Path, default=Path("v42_two_scroll_out"))
    ap.add_argument("--assets-dir", type=Path, default=None)
    args = ap.parse_args()
    base = args.data_dir
    out_dir = args.assets_dir if args.assets_dir is not None else base
    rendered = 0
    for name, label in (("pherc0800", "PHerc0800"), ("pherc0139", "PHerc0139 (Full 360°)")):
        json_name = f"{name}_v42_head_to_head.json"
        folder = base / name if (base / name / json_name).exists() else base
        if (folder / json_name).exists():
            runs = json.loads((folder / json_name).read_text())["windsync_v42_sync_fusion"]
            if "v42_hodge_grounded" not in runs:
                ap.error("Comparison plates require the four standard fusion arms")
            render_plate(
                folder / json_name,
                folder / f"{name}_v42_midslice.npz",
                out_dir / f"v42_{name}_head_to_head.png",
                label,
            )
            rendered += 1
    if not rendered:
        ap.error(f"No per-scroll benchmark results found under {base}")
