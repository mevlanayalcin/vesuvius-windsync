"""Publication-grade scientific visualization utilities for vesuvius-windsync."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from vesuvius_windsync.field import WindingField
from vesuvius_windsync.io import load_point_collections


def plot_winding_field_slices(
    field: WindingField,
    umbilicus_fn: Callable[[np.ndarray | float], np.ndarray],
    data_dir: str | Path,
    out_path: str | Path,
    *,
    z_slices: tuple[float, float, float] | None = None,
    scroll_name: str | None = None,
    voxel_label: str = "voxels",
) -> Path:
    """Plot 3 Z-cross-sections showing dense continuous W(z,y,x), 3D defect atlas, and human GT overlay."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    root = Path(data_dir)
    title_scroll = scroll_name or root.name or "Scroll"
    rw_cols = load_point_collections(root / "relative_windings.json")["collections"]

    rw_pts = np.asarray([[pt["p"][0], pt["p"][1], pt["p"][2]] for c in rw_cols.values() for pt in c["points"].values()])

    if z_slices is None:
        z_lo = float(field.origin_zyx[0] + 0.18 * field.span_zyx[0])
        z_mid = float(field.origin_zyx[0] + 0.50 * field.span_zyx[0])
        z_hi = float(field.origin_zyx[0] + 0.80 * field.span_zyx[0])
        z_slices = (round(z_lo), round(z_mid), round(z_hi))

    ny, nx = field.w_tilde.shape[1], field.w_tilde.shape[2]
    ys = np.linspace(float(field.origin_zyx[1]), float(field.origin_zyx[1] + field.span_zyx[1]), ny)
    xs = np.linspace(float(field.origin_zyx[2]), float(field.origin_zyx[2] + field.span_zyx[2]), nx)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")

    fig, axes = plt.subplots(2, len(z_slices), figsize=(15.5, 9.6), dpi=220)
    extent = [xs[0], xs[-1], ys[-1], ys[0]]

    for col_i, zv in enumerate(z_slices):
        pts_sl = np.stack([np.full(yy.size, zv), yy.ravel(), xx.ravel()], axis=-1)
        _, wt, _ = field.evaluate(pts_sl, umbilicus_fn)
        res_sl, _ = field.evaluate_defect(pts_sl)
        w_img = wt.reshape(ny, nx)
        r_img = res_sl.reshape(ny, nx)
        valid_mask = np.isfinite(r_img)
        w_masked = np.where(valid_mask, w_img, np.nan)
        uyx = np.asarray(umbilicus_fn(np.array([zv])), dtype=np.float64)[0]

        ax_top = axes[0, col_i]
        im_w = ax_top.imshow(w_masked % 8.0, extent=extent, cmap="twilight_shifted", vmin=0.0, vmax=8.0)
        if np.any(valid_mask):
            levels = np.arange(np.floor(np.nanmin(w_masked)), np.ceil(np.nanmax(w_masked)), 4.0)
            if len(levels) > 1:
                ax_top.contour(xx, yy, w_masked, levels=levels, colors="white", linewidths=0.45, alpha=0.55)
        ax_top.scatter([uyx[1]], [uyx[0]], s=55, c="#facc15", edgecolors="black", linewidths=0.8, marker="*", zorder=6, label="Umbilicus")
        m_rw = np.abs(rw_pts[:, 2] - zv) <= 120.0
        if np.any(m_rw):
            ax_top.scatter(rw_pts[m_rw, 0], rw_pts[m_rw, 1], s=10, facecolors="none", edgecolors="#22c55e", linewidths=0.9, label="Human RW points")
        ax_top.set_title(f"Winding Field Phase (mod 8) at z={zv:.0f}", fontsize=10.5)
        ax_top.set_xlabel(f"x ({voxel_label})")
        if col_i == 0:
            ax_top.set_ylabel(f"y ({voxel_label})")
            ax_top.legend(loc="lower right", fontsize=8, framealpha=0.85)
        fig.colorbar(im_w, ax=ax_top, fraction=0.042, pad=0.03, label="W phase (mod 8)" if col_i == len(z_slices) - 1 else "")

        ax_bot = axes[1, col_i]
        im_r = ax_bot.imshow(np.clip(r_img, 0.0, 0.45), extent=extent, cmap="magma", vmin=0.04, vmax=0.40)
        ax_bot.scatter([uyx[1]], [uyx[0]], s=55, c="#38bdf8", edgecolors="black", linewidths=0.8, marker="*", zorder=6)
        ax_bot.set_title(f"3D Topological Interval-Defect Atlas (z={zv:.0f})", fontsize=10.5)
        ax_bot.set_xlabel(f"x ({voxel_label})")
        if col_i == 0:
            ax_bot.set_ylabel(f"y ({voxel_label})")
        fig.colorbar(im_r, ax=ax_bot, fraction=0.042, pad=0.03, label="RMS Residual (wraps)" if col_i == len(z_slices) - 1 else "")

    fig.suptitle(f"{title_scroll} Whole-Scroll 3D Continuous Winding Field & Unsupervised Defect Atlas", fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_benchmarks(
    field: WindingField,
    umbilicus_fn: Callable[[np.ndarray | float], np.ndarray],
    data_dir: str | Path,
    eval_report: dict[str, Any],
    out_path: str | Path,
    *,
    scroll_name: str | None = None,
) -> Path:
    """Plot 4-panel quantitative evaluation: ABS scatter, RW correlation, stage progression, defect quartiles."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    root = Path(data_dir)
    title_scroll = scroll_name or root.name or "Scroll"
    aw_cols = load_point_collections(root / "abs_winding.json")["collections"]
    rw_cols = load_point_collections(root / "relative_windings.json")["collections"]

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 10.2), dpi=220)

    # Panel A: abs_winding (59 points, global scroll wraps)
    aw_pts, aw_t = [], []
    for c in aw_cols.values():
        for pt in c["points"].values():
            x, y, z = pt["p"]
            aw_pts.append([z, y, x])
            aw_t.append(float(pt["wind_a"]))
    aw_arr = np.asarray(aw_pts, dtype=np.float64)
    aw_t_arr = np.asarray(aw_t, dtype=np.float64)
    w_aw, _, _ = field.evaluate(aw_arr, umbilicus_fn)
    ok_aw = np.isfinite(w_aw)
    sh = float(np.median(aw_t_arr[ok_aw] - w_aw[ok_aw]))
    aw_p = w_aw[ok_aw] + sh
    aw_gt = aw_t_arr[ok_aw]
    aw_ev = eval_report["stage2_huber_field"]["abs_winding"]

    ax = axes[0, 0]
    ax.scatter(aw_gt, aw_p, s=36, c="#0284c7", alpha=0.88, edgecolors="white", linewidths=0.5)
    lo, hi = float(aw_gt.min()) - 2, float(aw_gt.max()) + 2
    ax.plot([lo, hi], [lo, hi], "--", color="#dc2626", linewidth=1.4, label="Identity (y = x)")
    ax.set_title(f"(a) Absolute Winding (n={int(ok_aw.sum())}/{len(aw_t_arr)}, MAE={aw_ev['mae_cont']:.3f}, r={aw_ev['pearson_r']:.5f})", fontsize=10.5)
    ax.set_xlabel("Human Absolute Winding (wind_a)")
    ax.set_ylabel("Predicted Continuous Winding + Shift")
    ax.legend(loc="upper left", framealpha=0.9)
    ax.grid(alpha=0.25)

    # Panel B: relative_windings hexbin across 16,230 pairs
    rw_pts, rw_groups = [], []
    for c in rw_cols.values():
        items = []
        for pt in c["points"].values():
            x, y, z = pt["p"]
            items.append((len(rw_pts), float(pt["wind_a"])))
            rw_pts.append([z, y, x])
        rw_groups.append(items)
    _, wt_rw, th_rw = field.evaluate(np.asarray(rw_pts, dtype=np.float64), umbilicus_fn)
    bt, bp = [], []
    for items in rw_groups:
        for i in range(len(items)):
            gia, wa = items[i]
            if not np.isfinite(wt_rw[gia]):
                continue
            for j in range(i + 1, len(items)):
                gib, wb = items[j]
                if not np.isfinite(wt_rw[gib]):
                    continue
                dth = np.arctan2(np.sin(th_rw[gib] - th_rw[gia]), np.cos(th_rw[gib] - th_rw[gia]))
                bp.append((wt_rw[gib] - wt_rw[gia]) + field.s_theta * (dth / (2.0 * np.pi)))
                bt.append(wb - wa)
    bt_arr, bp_arr = np.asarray(bt), np.asarray(bp)
    rw_ev = eval_report["stage2_huber_field"]["relative_windings"]

    ax = axes[0, 1]
    hb = ax.hexbin(bt_arr, bp_arr, gridsize=45, bins="log", cmap="viridis", mincnt=1)
    r_lo, r_hi = float(bt_arr.min()) - 1, float(bt_arr.max()) + 1
    ax.plot([r_lo, r_hi], [r_lo, r_hi], "--", color="#f97316", linewidth=1.4, label=f"Slope = {rw_ev['slope']:.4f}")
    fig.colorbar(hb, ax=ax, label="log10(pair count)")
    ax.set_title(f"(b) Relative Windings (n={rw_ev['covered_pairs']:,}/{rw_ev['total_human_pairs']:,}, r={rw_ev['pearson_r']:.5f})", fontsize=10.5)
    ax.set_xlabel("Human Delta-W (wraps)")
    ax.set_ylabel("Predicted Continuous Delta-W (wraps)")
    ax.legend(loc="upper left", framealpha=0.9)
    ax.grid(alpha=0.25)

    # Panel C: Pipeline Progression (Coverage & Within +-1 Accuracy vs Baseline)
    ax = axes[1, 0]
    base_d = eval_report["baseline_same_ray"]["discrete"]["r_8"]
    base_s = eval_report["baseline_same_ray"]["subvoxel"]["r_8"]
    s1_rw = eval_report["stage1_poisson"]["relative_windings"]
    s2_rw = eval_report["stage2_huber_field"]["relative_windings"]
    names = ["Raw Store\n(Discrete)", "Raw Store\n(Sub-voxel)", "Stage 1\nPoisson H=64", "Stage 2\nHuber H=24"]
    covs = [100.0 * base_d.get("coverage", 0.0), 100.0 * base_s.get("coverage", 0.0), 100.0 * s1_rw["coverage"], 100.0 * s2_rw["coverage"]]
    w1s = [100.0 * base_d.get("within_1_acc", 0.0), 100.0 * base_s.get("within_1_acc", 0.0), 100.0 * s1_rw["within_1_acc"], 100.0 * s2_rw["within_1_acc"]]
    xp = np.arange(len(names))
    b1 = ax.bar(xp - 0.18, covs, width=0.35, color="#3b82f6", label="Pair Coverage (%)")
    b2 = ax.bar(xp + 0.18, w1s, width=0.35, color="#10b981", label="Within +/-1 Wrap (%)")
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(xp)
    ax.set_xticklabels(names, fontsize=9)
    ax.set_ylim(0, 128)
    ax.set_ylabel("Percentage (%)")
    ax.set_title(f"(c) Coverage & Accuracy Across Stages ({title_scroll} RW)", fontsize=10.5)
    ax.legend(loc="upper center", ncol=2, framealpha=0.92, fontsize=8.5)
    ax.grid(axis="y", alpha=0.25)

    # Panel D: Defect-RMS Quartile Stratification
    ax = axes[1, 1]
    qs = s2_rw.get("by_defect_quartile", [])
    q_labels = [q["quartile"] for q in qs]
    q_maes = [q["mae_cont"] for q in qs]
    q_ex = [100.0 * q["exact_round_acc"] for q in qs]
    xq = np.arange(len(q_labels))
    bars = ax.bar(xq, q_maes, width=0.52, color=["#10b981", "#38bdf8", "#f59e0b", "#ef4444"][: len(xq)])
    for b, mae, ex in zip(bars, q_maes, q_ex):
        ax.text(b.get_x() + b.get_width() / 2, mae + 0.012, f"MAE {mae:.3f}\n({ex:.1f}% exact)", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(xq)
    ax.set_xticklabels([f"{ql}\n(Lowest Res)" if i == 0 else (f"{ql}\n(Highest Res)" if i == 3 else ql) for i, ql in enumerate(q_labels)], fontsize=9)
    ax.set_ylim(0, max(q_maes or [0.6]) * 1.25)
    ax.set_ylabel("Relative Pair MAE (wraps)")
    ax.set_title("(d) Error Stratification by Interval Residual", fontsize=10.5)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(f"vesuvius-windsync Evaluation on Public {title_scroll}", fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_same_windings_and_residuals(
    field: WindingField,
    umbilicus_fn: Callable[[np.ndarray | float], np.ndarray],
    interval_residuals: np.ndarray,
    data_dir: str | Path,
    out_path: str | Path,
    *,
    residual_threshold: float = 0.65,
) -> Path:
    """Plot same_windings sheet consistency & full 21.56M interval residual quarantine distribution."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sw_cols = load_point_collections(Path(data_dir) / "same_windings.json")["collections"]

    sw_pts, sw_groups = [], {}
    for cid, c in sw_cols.items():
        for pt in c["points"].values():
            x, y, z = pt["p"]
            sw_groups.setdefault(cid, []).append(len(sw_pts))
            sw_pts.append([z, y, x])
    _, wt_sw, th_sw = field.evaluate(np.asarray(sw_pts, dtype=np.float64), umbilicus_fn)
    devs = []
    for idxs in sw_groups.values():
        ok_i = [k for k in idxs if np.isfinite(wt_sw[k])]
        if len(ok_i) < 2:
            continue
        ref_th = th_sw[ok_i[0]]
        vals = np.asarray([wt_sw[k] + field.s_theta * (np.arctan2(np.sin(th_sw[k] - ref_th), np.cos(th_sw[k] - ref_th)) / (2.0 * np.pi)) for k in ok_i])
        devs.extend(np.abs(vals - np.median(vals)).tolist())
    devs_arr = np.asarray(devs, dtype=np.float64)

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.9), dpi=220)

    ax = axes[0]
    ax.hist(np.clip(devs_arr, 0.0, 2.0), bins=45, color="#0284c7", edgecolor="white", alpha=0.88)
    ax.axvline(0.5, color="#10b981", linestyle="--", linewidth=1.4, label=f"<0.5 wraps: {100*np.mean(devs_arr<0.5):.1f}%")
    ax.axvline(1.0, color="#f59e0b", linestyle="--", linewidth=1.4, label=f"<1.0 wraps: {100*np.mean(devs_arr<1.0):.1f}%")
    ax.set_title(f"(a) Sheet Consistency on same_windings.json (n={len(devs_arr):,}, med={np.median(devs_arr):.3f})", fontsize=10.5)
    ax.set_xlabel("|W - median(W_collection)| (wraps)")
    ax.set_ylabel("Point count")
    ax.legend(framealpha=0.9)
    ax.grid(alpha=0.25)

    ax = axes[1]
    clipped = np.clip(interval_residuals, 0.0, 1.2)
    ax.hist(clipped, bins=60, log=True, color="#6366f1", edgecolor="white", alpha=0.88)
    ax.axvline(residual_threshold, color="#dc2626", linestyle="--", linewidth=1.6, label=f"Quarantine split > {residual_threshold:.2f} ({100*np.mean(interval_residuals>residual_threshold):.2f}%)")
    ax.set_title(f"(b) All {len(interval_residuals):,} Ray Interval Residuals (p50={np.percentile(interval_residuals,50):.4f})", fontsize=10.5)
    ax.set_xlabel("|Delta W_field - Delta W_ray| (wraps)")
    ax.set_ylabel("Interval count (log scale)")
    ax.legend(framealpha=0.9)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out
