"""Command-line interface for vesuvius-windsync."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from vesuvius_windsync.eval import run_full_evaluation
from vesuvius_windsync.field import (
    FieldConfig,
    WindingField,
    generate_vc3d_constraints,
    solve_winding_field,
)
from vesuvius_windsync.io import (
    export_point_collections,
    load_umbilicus,
    load_winding_store,
    save_winding_store,
)
from vesuvius_windsync.viz import (
    plot_benchmarks,
    plot_same_windings_and_residuals,
    plot_winding_field_slices,
)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="windsync", description="Zero-GPU Helmholtz-Hodge 3D winding field solver & VC3D constraint generator.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_solve = sub.add_parser("solve", help="Solve 3D continuous winding field, purify rays, and optionally evaluate/plot.")
    p_solve.add_argument("--winding-dir", required=True, help="Input winding_inference directory.")
    p_solve.add_argument("--umbilicus", required=True, help="Path to umbilicus.json.")
    p_solve.add_argument("--out-dir", required=True, help="Output directory for field NPZ, purified store, constraints, and reports.")
    p_solve.add_argument("--spiral-sense", default="cw", choices=("cw", "ccw", "none", "auto"), help="Scroll outward chirality convention.")
    p_solve.add_argument("--eval-data-dir", default=None, help="Optional evaluation dataset root (e.g., PHercParis4/) containing ground-truth benchmarks.")
    p_solve.add_argument("--max-shards", type=int, default=None)
    p_solve.add_argument("--no-verify", action="store_true")
    p_solve.add_argument("--visualize", action="store_true")
    p_solve.add_argument("--num-threads", type=int, default=32)

    p_query = sub.add_parser("query", help="Evaluate continuous winding and defect scores at 3D points (JSON [[z,y,x],...]).")
    p_query.add_argument("--field", required=True, help="Path to winding_field.npz.")
    p_query.add_argument("--umbilicus", required=True, help="Path to umbilicus.json.")
    p_query.add_argument("--points-json", required=True, help="JSON file containing list of [z, y, x] coordinates.")
    p_query.add_argument("--out-json", default=None, help="Optional output JSON path.")

    args = ap.parse_args(argv)

    if args.cmd == "query":
        field = WindingField.load(args.field)
        umb = load_umbilicus(args.umbilicus)
        pts = json.loads(Path(args.points_json).read_text())
        w_tot, w_tilde, th = field.evaluate(pts, umb)
        res_def, curl_def = field.evaluate_defect(pts)
        payload = {
            "w_total": w_tot.tolist(),
            "w_tilde": w_tilde.tolist(),
            "theta": th.tolist(),
            "residual_defect": res_def.tolist(),
            "curl_defect": curl_def.tolist(),
        }
        text = json.dumps(payload, indent=2) + "\n"
        if args.out_json:
            Path(args.out_json).write_text(text)
        else:
            print(text)
        return 0

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg = FieldConfig(s_theta=args.spiral_sense, num_threads=args.num_threads)

    store = load_winding_store(args.winding_dir, verify=not args.no_verify, max_shards=args.max_shards)
    umb = load_umbilicus(args.umbilicus)
    res = solve_winding_field(store, umb, cfg)

    res.field.save(out / "winding_field.npz")
    save_winding_store(out / "purified_winding_inference", res.purified_store, num_shards=max(1, len(store.shard_names)))
    same_cols, rel_cols = generate_vc3d_constraints(res.field, umb)
    export_point_collections(out / "windsync_same_windings.json", same_cols)
    export_point_collections(out / "windsync_relative_windings.json", rel_cols)
    (out / "solve_stats.json").write_text(json.dumps(res.stats, indent=2) + "\n")

    if args.eval_data_dir:
        ev = run_full_evaluation(store, res, umb, args.eval_data_dir)
        (out / "eval_report.json").write_text(json.dumps(ev, indent=2) + "\n")
        if args.visualize:
            plot_winding_field_slices(res.field, umb, args.eval_data_dir, out / "phercparis4_winding_field_slices.png")
            plot_benchmarks(res.field, umb, args.eval_data_dir, ev, out / "phercparis4_benchmarks.png")
            plot_same_windings_and_residuals(
                res.field, umb, res.interval_residuals, args.eval_data_dir, out / "phercparis4_same_windings_consistency.png",
                residual_threshold=cfg.interval_residual_threshold,
            )

    print(json.dumps(res.stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
