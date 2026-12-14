"""One-at-a-time hyperparameter sensitivity audit on PHercParis4 (reproducible & parallel)."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing as mp
from pathlib import Path
from typing import Any

from vesuvius_windsync.eval import evaluate_field_benchmarks
from vesuvius_windsync.field import FieldConfig, purify_store_with_field, refine_stage2_huber, solve_stage1_poisson
from vesuvius_windsync.io import load_umbilicus, load_winding_store


DEFAULT_VARIANTS: list[tuple[str, dict[str, Any]]] = [
    ("baseline_default", {}),
    ("reg_0.5x", {"refine_reg_weights": (0.01, 0.005, 0.004)}),
    ("reg_2.0x", {"refine_reg_weights": (0.04, 0.02, 0.016)}),
    ("huber_0.5x", {"huber_delta": 0.175}),
    ("huber_2.0x", {"huber_delta": 0.70}),
    ("lr_0.5x", {"refine_lrs": (0.05, 0.03, 0.02)}),
    ("lr_2.0x", {"refine_lrs": (0.20, 0.12, 0.08)}),
    ("coarse_spacing_48", {"coarse_spacing": 48.0}),
    ("coarse_spacing_80", {"coarse_spacing": 80.0}),
    ("refine_finer_16", {"refine_spacings": (64.0, 32.0, 16.0), "refine_steps": (80, 80, 90), "refine_lrs": (0.10, 0.06, 0.04), "refine_reg_weights": (0.02, 0.01, 0.008), "refine_reg_every": (1, 2, 4)}),
    ("refine_coarser_32", {"refine_spacings": (64.0, 32.0), "refine_steps": (80, 80), "refine_lrs": (0.10, 0.06), "refine_reg_weights": (0.02, 0.01), "refine_reg_every": (1, 2)}),
    ("split_thresh_0.50", {"interval_residual_threshold": 0.50}),
    ("split_thresh_0.80", {"interval_residual_threshold": 0.80}),
]


def _run_one(
    name: str,
    overrides: dict[str, Any],
    winding_dir: str,
    umbilicus_path: str,
    eval_data_dir: str,
    num_threads: int,
) -> tuple[str, dict[str, Any]]:
    store = load_winding_store(winding_dir, verify=False)
    umb = load_umbilicus(umbilicus_path)
    cfg = FieldConfig(num_threads=num_threads, **overrides)
    s1_field, s1_stats = solve_stage1_poisson(store, umb, cfg)
    s2_field, s2_stats = refine_stage2_huber(s1_field, store, umb, cfg)
    pur, _iv_err, _flip, s3_stats = purify_store_with_field(store, s2_field, umb, cfg)
    bench = evaluate_field_benchmarks(s2_field, umb, eval_data_dir)
    rw = bench["relative_windings"]
    aw = bench["abs_winding"]
    sw = bench["same_windings"]
    ef = bench["eval_fibers"]
    return name, {
        "overrides": {k: (list(v) if isinstance(v, tuple) else v) for k, v in overrides.items()},
        "total_seconds": float(s1_stats["stage1_seconds"] + s2_stats["stage2_seconds"] + s3_stats["stage3_seconds"]),
        "rw_coverage": float(rw["coverage"]),
        "rw_exact_round_acc": float(rw["exact_round_acc"]),
        "rw_within_1_acc": float(rw["within_1_acc"]),
        "rw_mae_cont": float(rw["mae_cont"]),
        "rw_pearson_r": float(rw["pearson_r"]),
        "rw_slope": float(rw["slope"]),
        "abs_mae_cont": float(aw["mae_cont"]),
        "abs_pearson_r": float(aw["pearson_r"]),
        "same_median_dev": float(sw["median_dev"]),
        "same_within_0_5_frac": float(sw["within_0_5_frac"]),
        "eval_fibers_median_drift_1k": float(ef["median_drift_per_1k_voxels"]) if ef.get("available") else None,
        "purified_crossings": int(pur.num_crossings),
        "rays_reoriented": int(s3_stats["rays_reoriented"]),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run one-at-a-time hyperparameter sensitivity sweep.")
    ap.add_argument("--winding-dir", required=True)
    ap.add_argument("--umbilicus", required=True)
    ap.add_argument("--eval-data-dir", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--threads-per-worker", type=int, default=24)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args(argv)

    results: dict[str, dict[str, Any]] = {}
    ctx = mp.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, int(args.workers)), mp_context=ctx) as ex:
        futs = [
            ex.submit(_run_one, name, ov, args.winding_dir, args.umbilicus, args.eval_data_dir, args.threads_per_worker)
            for name, ov in DEFAULT_VARIANTS
        ]
        for fut in futs:
            name, row = fut.result()
            results[name] = row
            print(f"[sensitivity] {name}: rw_mae={row['rw_mae_cont']:.4f}, exact={row['rw_exact_round_acc']:.4f}, abs_mae={row['abs_mae_cont']:.4f}", flush=True)

    # Compute summary spread across all perturbations
    maes = [v["rw_mae_cont"] for v in results.values()]
    exacts = [v["rw_exact_round_acc"] for v in results.values()]
    abs_maes = [v["abs_mae_cont"] for v in results.values()]
    summary = {
        "num_configs": len(results),
        "rw_mae_min": float(min(maes)),
        "rw_mae_max": float(max(maes)),
        "rw_exact_min": float(min(exacts)),
        "rw_exact_max": float(max(exacts)),
        "abs_mae_min": float(min(abs_maes)),
        "abs_mae_max": float(max(abs_maes)),
    }
    payload = {"summary": summary, "variants": results}
    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
