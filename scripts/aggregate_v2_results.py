#!/usr/bin/env python3
"""Aggregate PHercParis4 v2 (5x3 seeds) and PHerc0332 v2 (4x2 seeds) evaluations + summary plots."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _stats(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(len(arr)),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "values": [float(v) for v in arr],
    }


def _pct_delta(base: float, new: float) -> float:
    return 0.0 if abs(base) < 1e-12 else 100.0 * (new - base) / base


def aggregate_paris4_v2(res_dir: Path) -> dict[str, Any]:
    ab_dir = res_dir / "ab_rocm_v2"
    arms = ["fibers_only", "raw", "fibers_plus_raw", "windsync_field", "fibers_plus_windsync"]
    runs: dict[str, Any] = {}
    by_arm: dict[str, Any] = {}

    for arm in arms:
        rows = []
        for seed in (0, 1, 2):
            rdir = ab_dir / f"{arm}_s{seed}"
            ev = json.loads((rdir / "eval.json").read_text())
            wt = json.loads((rdir / "walltime.json").read_text())
            row = {
                "arm": arm,
                "seed": seed,
                "train_seconds": wt["train_seconds"],
                "eval_seconds": wt["eval_seconds"],
                "dr_per_winding": ev["dr_per_winding"],
                "rw_mae_cont": ev["relative_windings"]["mae_cont"],
                "rw_median_ae": ev["relative_windings"]["median_ae"],
                "rw_exact_round_acc": ev["relative_windings"]["exact_round_acc"],
                "rw_within_1_acc": ev["relative_windings"]["within_1_acc"],
                "abs_mae_cont": ev["abs_winding"]["mae_cont"],
                "abs_exact_round_acc": ev["abs_winding"]["exact_round_acc"],
                "same_median_abs_dw": ev["same_windings"]["median_abs_dw"],
                "same_within_0_5_frac": ev["same_windings"]["within_0_5_frac"],
                "same_within_1_0_frac": ev["same_windings"]["within_1_0_frac"],
                "fib_median_drift_per_1k": ev["eval_fibers"]["median_drift_per_1k_voxels"],
                "fib_jumps_per_1k": ev["eval_fibers"]["jumps_per_1k_voxels"],
                "vp_strict_area_frac": ev["verified_patches"]["strict"]["satisfied_area_frac"],
                "vp_splicing_area_frac": ev["verified_patches"]["splicing"]["satisfied_area_frac"],
                "vp_strict_patches": ev["verified_patches"]["strict"]["satisfied_patches"],
                "vp_splicing_patches": ev["verified_patches"]["splicing"]["satisfied_patches"],
            }
            runs[f"{arm}_s{seed}"] = row
            rows.append(row)
        keys = [k for k in rows[0] if k not in ("arm", "seed")]
        by_arm[arm] = {k: _stats([r[k] for r in rows]) for k in keys}

    # Include v1 ray-only purified reference for cross-reference if present
    purified_ref = None
    v1_path = res_dir / "phercparis4_downstream_ab.json"
    if v1_path.is_file():
        v1 = json.loads(v1_path.read_text())
        v1_agg = v1.get("aggregate", v1.get("summary", {}))
        if "purified" in v1_agg:
            purified_ref = v1_agg["purified"]

    def _pair_summary(base_arm: str, new_arm: str) -> dict[str, Any]:
        metrics = [
            "rw_mae_cont",
            "rw_exact_round_acc",
            "same_median_abs_dw",
            "abs_mae_cont",
            "fib_median_drift_per_1k",
            "fib_jumps_per_1k",
            "vp_strict_area_frac",
            "vp_splicing_area_frac",
        ]
        out: dict[str, Any] = {}
        for m in metrics:
            b = by_arm[base_arm][m]["mean"]
            n = by_arm[new_arm][m]["mean"]
            seed_diffs = [runs[f"{new_arm}_s{s}"][m] - runs[f"{base_arm}_s{s}"][m] for s in (0, 1, 2)]
            out[m] = {
                "baseline_mean": b,
                "new_mean": n,
                "abs_delta": float(np.mean(seed_diffs)),
                "pct_delta": _pct_delta(b, n),
                "per_seed_diff": seed_diffs,
            }
        return out

    return {
        "scroll": "PHercParis4 (CW, 9.6 um fit frame [fit_volume_level=0], z=[8500, 17000), 4000 steps, human patches held out)",
        "cohort": "ab_rocm_v2 (15 unified runs across 5 arms x 3 seeds)",
        "arms": arms,
        "runs": runs,
        "summary_by_arm": by_arm,
        "paired_deltas": {
            "windsync_field_vs_raw": _pair_summary("raw", "windsync_field"),
            "fibers_plus_windsync_vs_fibers_plus_raw": _pair_summary("fibers_plus_raw", "fibers_plus_windsync"),
            "fibers_plus_windsync_vs_fibers_only": _pair_summary("fibers_only", "fibers_plus_windsync"),
            "windsync_field_vs_fibers_plus_raw": _pair_summary("fibers_plus_raw", "windsync_field"),
        },
        "v1_purified_rays_reference": purified_ref,
    }


def aggregate_pherc0332_v2(res_dir: Path) -> dict[str, Any]:
    s32_dir = res_dir / "pherc0332_track3_v2"
    solve_stats = json.loads((s32_dir / "solve_stats.json").read_text())
    standalone_diag = json.loads((s32_dir / "standalone_diag.json").read_text())

    arms = [("pure", "raw"), ("pure", "ws"), ("wc21", "raw"), ("wc21", "ws")]
    runs: dict[str, Any] = {}
    by_arm: dict[str, Any] = {}

    for mode, arm in arms:
        key = f"{mode}_{arm}"
        rows = []
        for seed in (0, 1):
            rdir = s32_dir / f"{key}_s{seed}"
            ev = json.loads((rdir / "eval_0332.json").read_text())
            wt = json.loads((rdir / "walltime.json").read_text())
            sl_all = ev["slice_lines"]["windows"]["all"]
            ah = ev["anchors_held"]
            at = ev["anchors_train"]
            row = {
                "mode": mode,
                "arm": arm,
                "seed": seed,
                "train_seconds": wt["train_seconds"],
                "dr_per_winding": ev["dr_per_winding"],
                "slice_coverage": sl_all["points_scored"] / sl_all["points"],
                "slice_f025": sl_all["f025"],
                "slice_f025_cens": sl_all["f025_cens"],
                "slice_f05": sl_all["f05"],
                "slice_f05_cens": sl_all["f05_cens"],
                "slice_med_abs": sl_all["med_abs"],
                "slice_p90_abs": sl_all["p90_abs"],
                "slice_jumps_per_1k": sl_all["jumps_per_1k"],
                "anchors_held_off_rate": ah["pooled_off_rate"],
                "anchors_held_equal_fiber_off": ah["equal_fiber_off_rate"],
                "anchors_held_median_centred_acc": ah["legacy_median_centred"],
                "anchors_train_off_rate": at["pooled_off_rate"],
                "anchors_train_median_centred_acc": at["legacy_median_centred"],
                "windows": {
                    w: {
                        "f025_cens": wd["f025_cens"],
                        "f05_cens": wd["f05_cens"],
                        "med_abs": wd["med_abs"],
                        "jumps_per_1k": wd["jumps_per_1k"],
                        "coverage": wd["points_scored"] / wd["points"],
                    }
                    for w, wd in ev["slice_lines"]["windows"].items()
                },
            }
            runs[f"{key}_s{seed}"] = row
            rows.append(row)
        mkeys = [k for k in rows[0] if k not in ("mode", "arm", "seed", "windows")]
        by_arm[key] = {k: _stats([r[k] for r in rows]) for k in mkeys}

    def _pair_summary(base_k: str, new_k: str) -> dict[str, Any]:
        metrics = [
            "slice_coverage",
            "slice_f025_cens",
            "slice_f05_cens",
            "slice_med_abs",
            "slice_jumps_per_1k",
            "anchors_held_off_rate",
            "anchors_held_median_centred_acc",
            "anchors_train_off_rate",
        ]
        out: dict[str, Any] = {}
        for m in metrics:
            b = by_arm[base_k][m]["mean"]
            n = by_arm[new_k][m]["mean"]
            sdiffs = [runs[f"{new_k}_s{s}"][m] - runs[f"{base_k}_s{s}"][m] for s in (0, 1)]
            out[m] = {
                "baseline_mean": b,
                "new_mean": n,
                "abs_delta": float(np.mean(sdiffs)),
                "pct_delta": _pct_delta(b, n),
                "per_seed_diff": sdiffs,
            }
        return out

    return {
        "scroll": "PHerc0332 (ACW, 9.6 um L2, z=[1800, 4500), 4000 steps, unseen 2nd public scroll)",
        "standalone_solve_stats": solve_stats,
        "standalone_diagnostics": standalone_diag,
        "runs": runs,
        "summary_by_arm": by_arm,
        "paired_deltas": {
            "pure_ws_vs_pure_raw": _pair_summary("pure_raw", "pure_ws"),
            "wc21_ws_vs_wc21_raw": _pair_summary("wc21_raw", "wc21_ws"),
        },
    }


def make_paris4_v2_summary_figure(p4: dict[str, Any], out_path: Path) -> None:
    arms = ["fibers_only", "raw", "fibers_plus_raw", "windsync_field", "fibers_plus_windsync"]
    labels = ["Fibers\nAlone", "Raw\nWinding", "Fibers +\nRaw", "WindSync\nAlone", "Fibers +\nWindSync"]
    colors = ["#94a3b8", "#64748b", "#475569", "#0ea5e9", "#059669"]
    s = p4["summary_by_arm"]

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.6), dpi=220)
    fig.patch.set_facecolor("white")

    panels = [
        (axes[0, 0], "rw_mae_cont", "Wraps (lower is better)", "(a) Held-Out Relative Winding MAE", 1.0, ".3f"),
        (axes[0, 1], "same_median_abs_dw", "Wraps (lower is better)", "(b) Held-Out Same-Sheet Median Error", 1.0, ".3f"),
        (axes[1, 0], "fib_median_drift_per_1k", "Wraps / 1k vox (lower is better)", "(c) 618 Eval-Fiber Median Drift", 1.0, ".3f"),
        (axes[1, 1], "vp_strict_area_frac", "Satisfied Area % (higher is better)", "(d) Untouched Verified Patches Strict Sat.", 100.0, ".1f"),
    ]

    x = np.arange(len(arms))
    for ax, metric, ylabel, title, scale, fmt in panels:
        means = [s[a][metric]["mean"] * scale for a in arms]
        stds = [s[a][metric]["std"] * scale for a in arms]
        bars = ax.bar(x, means, yerr=stds, capsize=4, width=0.62, color=colors, edgecolor="#0f172a", linewidth=0.7, zorder=3)
        for i, (m, sd) in enumerate(zip(means, stds)):
            val_str = f"{m:{fmt}}%" if scale == 100.0 else f"{m:{fmt}}"
            ax.text(i, m + sd + max(means) * 0.03, val_str, ha="center", va="bottom", fontsize=8.8,
                    fontweight="bold" if "windsync" in arms[i] else "normal",
                    color="#065f46" if arms[i] == "fibers_plus_windsync" else "#1e293b")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9.0)
        ax.set_ylabel(ylabel, fontsize=9.5)
        ax.set_title(title, fontsize=10.8, fontweight="bold", pad=10)
        ax.set_ylim(0, max(m + sd for m, sd in zip(means, stds)) * 1.22)
        ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle(
        "PHercParis4 (CW): Upstream Automatic Inputs vs WindSync (5 Arms x 3 Seeds = 15 Runs, Held-Out Labels)",
        fontsize=12.5,
        fontweight="bold",
        y=0.975,
    )
    plt.tight_layout(rect=[0.01, 0.01, 0.99, 0.945], h_pad=2.2, w_pad=1.6)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def make_pherc0332_summary_figure(s32: dict[str, Any], out_path: Path) -> None:
    s = s32["summary_by_arm"]
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.2), dpi=220)
    fig.patch.set_facecolor("white")

    groups = [("pure_raw", "Pure\nRaw"), ("pure_ws", "Pure\nWindSync"), ("wc21_raw", "wc21\n+ Raw"), ("wc21_ws", "wc21\n+ WindSync")]
    keys = [g[0] for g in groups]
    labels = [g[1] for g in groups]
    colors = ["#64748b", "#0ea5e9", "#475569", "#059669"]
    x = np.arange(len(keys))

    specs = [
        (axes[0], "slice_f05_cens", "Accuracy % (higher is better)", "(a) 51 Hand-Traced Slice Lines (±0.50 Censored)", 100.0, ".1f"),
        (axes[1], "slice_jumps_per_1k", "Jumps / 1k pts (lower is better)", "(b) Sheet-Jumping Rate on Slice Lines", 1.0, ".2f"),
        (axes[2], "anchors_held_median_centred_acc", "Centered Acc % (higher is better)", "(c) 15 Held-Out Anchor Fibers (Centered ±0.5)", 100.0, ".1f"),
    ]
    for ax, metric, ylabel, title, scale, fmt in specs:
        means = [s[k][metric]["mean"] * scale for k in keys]
        stds = [s[k][metric]["std"] * scale for k in keys]
        ax.bar(x, means, yerr=stds, capsize=4, width=0.6, color=colors, edgecolor="#0f172a", linewidth=0.7, zorder=3)
        for i, (m, sd) in enumerate(zip(means, stds)):
            val_str = f"{m:{fmt}}%" if scale == 100.0 else f"{m:{fmt}}"
            ax.text(i, m + sd + max(means) * 0.03, val_str, ha="center", va="bottom", fontsize=8.8,
                    fontweight="bold" if "ws" in keys[i] else "normal")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9.0)
        ax.set_ylabel(ylabel, fontsize=9.5)
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=10)
        ax.set_ylim(0, max(m + sd for m, sd in zip(means, stds)) * 1.24)
        ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle(
        "Unseen 2nd Scroll Validation — PHerc0332 (ACW, s_theta=+1.0 Auto-Detected, Pure + Full wc21 without Tracks)",
        fontsize=12.0,
        fontweight="bold",
        y=0.97,
    )
    plt.tight_layout(rect=[0.01, 0.01, 0.99, 0.90], w_pad=1.6)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--assets-dir", default="assets")
    args = ap.parse_args()
    res_dir = Path(args.results_dir)
    assets_dir = Path(args.assets_dir)

    p4 = aggregate_paris4_v2(res_dir)
    (res_dir / "phercparis4_v2_ablations.json").write_text(json.dumps(p4, indent=2, allow_nan=False) + "\n")

    s32 = aggregate_pherc0332_v2(res_dir)
    (res_dir / "pherc0332_eval.json").write_text(json.dumps(s32, indent=2, allow_nan=False) + "\n")

    make_paris4_v2_summary_figure(p4, assets_dir / "phercparis4_v2_benchmark.png")
    make_pherc0332_summary_figure(s32, assets_dir / "pherc0332_benchmark.png")
    print("AGGREGATION_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
