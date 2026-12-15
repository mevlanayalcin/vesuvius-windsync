"""Reproducible Stage 1 ablations (gradient estimator & spiral chirality) on PHercParis4."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from vesuvius_windsync.eval import evaluate_field_benchmarks
from vesuvius_windsync.field import FieldConfig, _extract_ray_intervals, solve_stage1_poisson
from vesuvius_windsync.io import load_umbilicus, load_winding_store


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run Stage 1 estimator & chirality ablations and save JSON report.")
    ap.add_argument("--winding-dir", required=True)
    ap.add_argument("--umbilicus", required=True)
    ap.add_argument("--eval-data-dir", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--num-threads", type=int, default=32)
    args = ap.parse_args(argv)

    store = load_winding_store(args.winding_dir, verify=True)
    umb = load_umbilicus(args.umbilicus)
    geom = _extract_ray_intervals(store, umb)

    variants = [
        ("stage1_naive_s_pos1", "naive", 1.0),
        ("stage1_lw_s_pos1", "length_weighted", 1.0),
        ("stage1_lw_s_0", "length_weighted", 0.0),
        ("stage1_lw_s_neg1", "length_weighted", -1.0),
    ]
    report: dict[str, dict] = {}
    for name, est, sense in variants:
        cfg = FieldConfig(gradient_estimator=est, s_theta=sense, num_threads=args.num_threads)
        s1_field, s1_stats = solve_stage1_poisson(store, umb, cfg, geom=geom)
        bench = evaluate_field_benchmarks(s1_field, umb, args.eval_data_dir)
        rw = bench["relative_windings"]
        aw = bench["abs_winding"]
        sw = bench["same_windings"]
        report[name] = {
            "gradient_estimator": est,
            "s_theta": float(s1_stats["s_theta"]),
            "stage1_seconds": float(s1_stats["stage1_seconds"]),
            "rw_covered_pairs": int(rw["covered_pairs"]),
            "rw_exact_round_acc": float(rw["exact_round_acc"]),
            "rw_within_1_acc": float(rw["within_1_acc"]),
            "rw_mae_cont": float(rw["mae_cont"]),
            "rw_pearson_r": float(rw["pearson_r"]),
            "rw_slope": float(rw["slope"]),
            "abs_mae_cont": float(aw["mae_cont"]),
            "abs_pearson_r": float(aw["pearson_r"]),
            "abs_slope": float(aw["slope"]),
            "abs_gt_min": float(aw["gt_min"]),
            "abs_gt_max": float(aw["gt_max"]),
            "same_median_dev": float(sw["median_dev"]),
            "same_within_1_0_frac": float(sw["within_1_0_frac"]),
        }

    def _json_sanitize(obj: object) -> object:
        if isinstance(obj, float):
            return obj if math.isfinite(obj) else None
        if isinstance(obj, dict):
            return {k: _json_sanitize(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_json_sanitize(v) for v in obj]
        return obj

    sanitized = _json_sanitize(report)
    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(sanitized, indent=2, allow_nan=False) + "\n")
    print(json.dumps(sanitized, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
