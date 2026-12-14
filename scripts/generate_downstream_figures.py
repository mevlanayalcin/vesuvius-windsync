"""Generate publication figures for downstream fit_spiral A/B, sensitivity, and verified patches."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ARM_ORDER = ["raw", "purified", "windsync_field"]
ARM_LABELS = {
    "raw": "Raw Inference\n(fit_spiral baseline)",
    "purified": "Purified Store\n(reoriented + split)",
    "windsync_field": "WindSync 3D Field\n(continuous + purified)",
}
ARM_COLORS = {
    "raw": "#64748b",
    "purified": "#2563eb",
    "windsync_field": "#059669",
}


def _plot_grouped_bars(
    ax: plt.Axes,
    ab_data: dict,
    metric_specs: list[tuple[str, str]],
    *,
    ylabel: str,
    title: str,
    as_percent: bool = False,
    delta_fmt: str = "{:+.1f}%",
) -> None:
    agg = ab_data["aggregate"]
    deltas = ab_data["paired_deltas"]["windsync_field_minus_raw"]
    n_metrics = len(metric_specs)
    x = np.arange(n_metrics, dtype=np.float64)
    width = 0.25
    offsets = {"raw": -width, "purified": 0.0, "windsync_field": width}
    scale = 100.0 if as_percent else 1.0
    panel_peak = max(
        max(agg[arm][key]["per_seed"] + [agg[arm][key]["mean"] + agg[arm][key]["std"]])
        for arm in ARM_ORDER
        for key, _ in metric_specs
    ) * scale
    label_pad = 0.025 * panel_peak

    for arm in ARM_ORDER:
        arm_agg = agg[arm]
        means = [arm_agg[key]["mean"] * scale for key, _ in metric_specs]
        stds = [arm_agg[key]["std"] * scale for key, _ in metric_specs]
        xpos = x + offsets[arm]
        ax.bar(
            xpos,
            means,
            width=width * 0.9,
            yerr=stds,
            capsize=3,
            color=ARM_COLORS[arm],
            alpha=0.88,
            edgecolor="#1e293b",
            linewidth=0.6,
            label=ARM_LABELS[arm].replace("\n", " "),
            zorder=3,
        )
        for i, (key, _) in enumerate(metric_specs):
            pts = [v * scale for v in arm_agg[key]["per_seed"]]
            jitter = np.linspace(-0.04, 0.04, len(pts))
            ax.scatter(
                xpos[i] + jitter,
                pts,
                s=18,
                color="#0f172a",
                alpha=0.75,
                zorder=5,
            )
            if arm == "windsync_field":
                pct = deltas[key]["rel_pct"]
                val_str = f"{means[i]:.1f}%" if as_percent else f"{means[i]:.2f}"
                y_top = max(means[i] + stds[i], max(pts)) + label_pad
                ax.text(
                    xpos[i],
                    y_top,
                    f"{val_str}\n({delta_fmt.format(pct)})",
                    ha="center",
                    va="bottom",
                    fontsize=7.4,
                    fontweight="bold",
                    color="#065f46",
                )
            elif arm == "raw":
                val_str = f"{means[i]:.1f}%" if as_percent else f"{means[i]:.2f}"
                y_top = max(means[i] + stds[i], max(pts)) + label_pad
                ax.text(
                    xpos[i],
                    y_top,
                    val_str,
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                    color="#334155",
                )

    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in metric_specs], fontsize=8.5)
    ax.set_ylabel(ylabel, fontsize=9.5)
    ax.set_title(title, fontsize=10.5, fontweight="bold", pad=10)
    ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ymax = ax.get_ylim()[1]
    ax.set_ylim(0, ymax * 1.24)


def make_downstream_figure(ab_path: Path, out_path: Path) -> None:
    ab = json.loads(ab_path.read_text())
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.2), dpi=220)
    fig.patch.set_facecolor("white")

    _plot_grouped_bars(
        axes[0, 0],
        ab,
        [
            ("relative_windings.mae_cont", "Relative Winding\nMAE (14.7k pairs)"),
            ("same_windings.median_abs_dw", "Same-Winding\nMed |ΔW| (73.7k pairs)"),
            ("eval_fibers.median_drift_per_1k_voxels", "Fiber Drift / 1k vx\n(618 eval fibers)"),
            ("abs_winding.mae_cont", "Abs Winding\nMAE (51 pts)"),
        ],
        ylabel="Error (wraps, lower is better)",
        title="(a) Downstream Held-Out Winding Error (3-Seed Mean ± Std)",
    )

    _plot_grouped_bars(
        axes[0, 1],
        ab,
        [
            ("relative_windings.exact_round_acc", "RW Exact\n(±0.5)"),
            ("relative_windings.within_1_acc", "RW Within\n±1 Wrap"),
            ("same_windings.within_0_5_frac", "Same-Wind\n≤0.5 Wrap"),
            ("verified_patches.strict_satisfied_area_frac", "Patches\nStrict Area"),
            ("verified_patches.splicing_satisfied_area_frac", "Patches\nSplicing Area"),
        ],
        ylabel="Accuracy / Satisfied Area (%, higher is better)",
        title="(b) Held-Out Discrete Accuracy & Untouched Verified Patches",
        as_percent=True,
    )

    _plot_grouped_bars(
        axes[1, 0],
        ab,
        [
            ("relative_windings.by_delta_w.1_to_2.mae_cont", "1–2 wraps\n(3,267 pairs)"),
            ("relative_windings.by_delta_w.3_to_5.mae_cont", "3–5 wraps\n(3,300 pairs)"),
            ("relative_windings.by_delta_w.6_to_15.mae_cont", "6–15 wraps\n(4,720 pairs)"),
            ("relative_windings.by_delta_w.gt_15.mae_cont", ">15 wraps\n(3,376 pairs)"),
        ],
        ylabel="Continuous MAE (wraps, lower is better)",
        title="(c) Long-Range Relative Winding Error by Separation |ΔW|",
    )

    # Panel (d): Untouched verified patch count vs GPU runtime
    ax = axes[1, 1]
    agg = ab["aggregate"]
    categories = ["Strict Satisfied\nPatches (of 361 ROI)", "Splicing Satisfied\nPatches (of 361 ROI)", "GPU Opt Time\n(min / 4k steps)"]
    x = np.arange(len(categories), dtype=np.float64)
    width = 0.25
    offsets = {"raw": -width, "purified": 0.0, "windsync_field": width}
    for arm in ARM_ORDER:
        arm_agg = agg[arm]
        means = [
            arm_agg["verified_patches.strict_satisfied_patches"]["mean"],
            arm_agg["verified_patches.splicing_satisfied_patches"]["mean"],
            arm_agg["opt_seconds"]["mean"] / 60.0,
        ]
        stds = [
            arm_agg["verified_patches.strict_satisfied_patches"]["std"],
            arm_agg["verified_patches.splicing_satisfied_patches"]["std"],
            arm_agg["opt_seconds"]["std"] / 60.0,
        ]
        xpos = x + offsets[arm]
        ax.bar(
            xpos,
            means,
            width=width * 0.9,
            yerr=stds,
            capsize=3,
            color=ARM_COLORS[arm],
            alpha=0.88,
            edgecolor="#1e293b",
            linewidth=0.6,
            zorder=3,
        )
        for i, val in enumerate(means):
            ax.text(
                xpos[i],
                val + stds[i],
                f" {val:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold" if arm == "windsync_field" else "normal",
                color="#065f46" if arm == "windsync_field" else "#334155",
            )
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=8.5)
    ax.set_ylabel("Count / Minutes", fontsize=9.5)
    ax.set_title("(d) Satisfied Verified Patch Counts & Training Time", fontsize=10.5, fontweight="bold", pad=10)
    ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.2)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=True, fontsize=9.5, bbox_to_anchor=(0.5, 0.955))
    fig.suptitle(
        "Downstream Unmodified fit_spiral.py Controlled 3-Seed A/B on PHercParis4 (4,000 Steps, All Human Labels Held Out)",
        fontsize=12.5,
        fontweight="bold",
        y=0.988,
    )
    plt.tight_layout(rect=[0.0, 0.01, 1.0, 0.92])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def make_sensitivity_and_patches_figure(sens_path: Path, vp_path: Path, out_path: Path) -> None:
    sens = json.loads(sens_path.read_text())
    vp = json.loads(vp_path.read_text())

    fig = plt.figure(figsize=(16.5, 7.2), dpi=220)
    fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1.0], height_ratios=[0.85, 1.15], hspace=0.55, wspace=0.42)
    ax_l = fig.add_subplot(gs[:, 0])
    sub_top = fig.add_subplot(gs[0, 1])
    sub_bot = fig.add_subplot(gs[1, 1])

    variants = sens["variants"]
    names = list(variants.keys())
    maes = [variants[k]["rw_mae_cont"] for k in names]
    exacts = [100.0 * variants[k]["rw_exact_round_acc"] for k in names]
    y = np.arange(len(names))
    base_mae = variants["baseline_default"]["rw_mae_cont"]

    ax_l.axvspan(base_mae - 0.01, base_mae + 0.01, color="#dbeafe", alpha=0.6, label="Baseline ±0.01 wrap band")
    ax_l.axvline(base_mae, color="#1d4ed8", linestyle="--", linewidth=1.2, label=f"Default ({base_mae:.4f})")
    colors = ["#1d4ed8" if k == "baseline_default" else "#0f766e" for k in names]
    ax_l.barh(y, maes, height=0.62, color=colors, alpha=0.85, edgecolor="#0f172a", linewidth=0.5, zorder=3)
    for yi, (mae, ex) in enumerate(zip(maes, exacts)):
        ax_l.text(mae + 0.0025, yi, f"{mae:.4f} MAE | {ex:.2f}% exact", va="center", fontsize=8.0, color="#0f172a")
    ax_l.set_yticks(y)
    ax_l.set_yticklabels(names, fontsize=8.5)
    ax_l.invert_yaxis()
    ax_l.set_xlim(0.38, 0.495)
    ax_l.set_xlabel("Relative Winding MAE (wraps, lower is better)", fontsize=9.5)
    ax_l.set_title("(a) 13-Config Hyperparameter Sensitivity Sweep (PHercParis4)", fontsize=10.5, fontweight="bold", pad=10)
    ax_l.legend(loc="lower right", fontsize=8.5)
    ax_l.grid(axis="x", linestyle="--", alpha=0.35, zorder=0)
    ax_l.spines["top"].set_visible(False)
    ax_l.spines["right"].set_visible(False)

    # Panel (b1): Inter-ray sign-flip conflict rate reduction across verified_patches_100226
    raw_c = vp["raw_store_ray_consistency"]
    pur_c = vp["purified_store_ray_consistency"]
    f_ev = vp["field_npz_eval"]

    # Top: Inter-ray sign-flip conflict rate reduction across verified_patches_100226
    r_rate = raw_c["inter_ray_sign_flip_conflict_rate"] * 1e4
    p_rate = pur_c["inter_ray_sign_flip_conflict_rate"] * 1e4
    r_conf = int(raw_c.get("inter_ray_sign_flip_conflicts", 12))
    r_obs = int(raw_c.get("multi_ray_patch_pair_observations", 36212))
    p_conf = int(pur_c.get("inter_ray_sign_flip_conflicts", 8))
    p_obs = int(pur_c.get("multi_ray_patch_pair_observations", 36137))
    b1 = sub_top.barh([0, 1], [r_rate, p_rate], height=0.52, color=["#64748b", "#059669"], edgecolor="#0f172a", linewidth=0.6)
    sub_top.set_yticks([0, 1])
    sub_top.set_yticklabels([f"Raw Store\n({r_obs:,} obs)", f"Purified Store\n({p_obs:,} obs)"], fontsize=8.5)
    sub_top.invert_yaxis()
    sub_top.set_xlim(0, max(r_rate, p_rate) * 1.48)
    sub_top.set_xlabel("Sign-flip conflicts per 10,000 multi-ray patch-pair obs", fontsize=8.5)
    sub_top.set_title("(b1) Inter-Ray Sign-Flip Conflicts on Untouched Patches (small counts)", fontsize=9.8, fontweight="bold")
    sub_top.text(r_rate + 0.08, 0, f"{r_conf}/{r_obs:,} ({r_rate:.2f}/10k)", va="center", fontsize=8.5, color="#334155")
    sub_top.text(p_rate + 0.08, 1, f"{p_conf}/{p_obs:,} ({p_rate:.2f}/10k)", va="center", fontsize=8.5, fontweight="bold", color="#065f46")
    sub_top.grid(axis="x", linestyle="--", alpha=0.35)
    sub_top.spines["top"].set_visible(False)
    sub_top.spines["right"].set_visible(False)

    # Bottom: WindingField constancy on 426 in-Z verified_patches_100226 (985,074 verts)
    metrics_b2 = [
        ("ROI Mean Coverage", f_ev["mean_coverage"] * 100.0, "%"),
        ("Mean Within-±0.50 Frac", f_ev["patch_within_0p50_mean_frac"] * 100.0, "%"),
        ("Patches Std ≤ 0.35", f_ev["patch_std_le_0p35_frac"] * 100.0, "%"),
        ("Patches Span ≤ 1.0", f_ev["patch_span_le_1p0_frac"] * 100.0, "%"),
    ]
    yb = np.arange(len(metrics_b2))
    vals_b2 = [v for _, v, _ in metrics_b2]
    sub_bot.barh(yb, vals_b2, height=0.55, color="#2563eb", alpha=0.85, edgecolor="#0f172a", linewidth=0.5)
    sub_bot.set_yticks(yb)
    sub_bot.set_yticklabels([n for n, _, _ in metrics_b2], fontsize=8.5)
    sub_bot.invert_yaxis()
    sub_bot.set_xlim(0, 108)
    sub_bot.set_xlabel("Fraction across 426 ROI patches / 985,074 verts (%)", fontsize=8.5)
    sub_bot.set_title(
        f"(b2) Untouched Verified-Patch WindingField Audit (median std = {f_ev['patch_std_median']:.3f} wraps)",
        fontsize=9.8,
        fontweight="bold",
    )
    for idx, val in enumerate(vals_b2):
        sub_bot.text(val + 1.5, idx, f"{val:.1f}%", va="center", fontsize=8.3, color="#0f172a")
    sub_bot.grid(axis="x", linestyle="--", alpha=0.35)
    sub_bot.spines["top"].set_visible(False)
    sub_bot.spines["right"].set_visible(False)

    fig.suptitle(
        "vesuvius-windsync Hyperparameter Robustness & Untouched verified_patches_100226 Evaluation",
        fontsize=12.5,
        fontweight="bold",
        y=0.97,
    )
    fig.subplots_adjust(left=0.10, right=0.98, top=0.88, bottom=0.09)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate downstream A/B, sensitivity, and verified-patch figures.")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--assets-dir", default="assets")
    args = ap.parse_args()

    res_dir = Path(args.results_dir)
    assets_dir = Path(args.assets_dir)
    make_downstream_figure(
        res_dir / "phercparis4_downstream_ab.json",
        assets_dir / "downstream_ab_comparison.png",
    )
    make_sensitivity_and_patches_figure(
        res_dir / "phercparis4_sensitivity.json",
        res_dir / "phercparis4_verified_patches_eval.json",
        assets_dir / "verified_patches_and_sensitivity.png",
    )
    print("Generated figures in", assets_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
