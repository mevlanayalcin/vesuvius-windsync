"""Command-line interface for vesuvius-windsync."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from vesuvius_windsync.aniso_v4 import AnisoV4Config, solve_winding_field_v4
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
from vesuvius_windsync.wsm_bridge import load_wsm_normals_npz
from vesuvius_windsync.zarr_export import export_vc3d_ome_zarr


def _json_sanitize(obj: object) -> object:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_sanitize(v) for v in obj]
    return obj


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="windsync", description="Zero-GPU Helmholtz-Hodge 3D winding field solver & VC3D constraint generator.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_solve = sub.add_parser("solve", help="Solve 3D continuous winding field, purify rays, and optionally evaluate/plot.")
    p_solve.add_argument("--winding-dir", required=True, help="Input winding_inference directory.")
    p_solve.add_argument("--umbilicus", required=True, help="Path to umbilicus.json.")
    p_solve.add_argument("--out-dir", required=True, help="Output directory for field NPZ, purified store, constraints, and reports.")
    p_solve.add_argument("--spiral-sense", default="auto", choices=("auto", "cw", "ccw", "acw", "none"), help="Scroll outward chirality ('auto' detects CW s_theta=-1 vs ACW s_theta=+1 from ray circulation).")
    p_solve.add_argument("--eval-data-dir", default=None, help="Optional evaluation dataset root (e.g., PHercParis4/) containing ground-truth benchmarks.")
    p_solve.add_argument("--max-shards", type=int, default=None)
    p_solve.add_argument("--no-verify", action="store_true")
    p_solve.add_argument("--visualize", action="store_true")
    p_solve.add_argument("--num-threads", type=int, default=32)
    p_solve.add_argument("--ct-zarr", default=None, help="Optional CT OME-Zarr level (e.g. vol.zarr/2); enables the v4.0 CT-guided solver.")
    p_solve.add_argument("--ct-scale", type=float, default=4.0, help="Level-array voxels per L0 voxel for --ct-zarr (default: 4.0).")
    p_solve.add_argument("--ct-downsample", type=int, default=1, help="Box-average factor applied to the CT slab before structure tensors (default: 1).")
    p_solve.add_argument("--lam-sina", type=float, default=0.25, help="SINA (scale-invariant sheet-normal alignment) weight for v4.0 refinement (default: 0.25).")
    p_solve.add_argument("--beta-rank1", type=float, default=5.0, help="Aniso-CG tangential prior weight for rank-1 radial-only ray bundles (default: 5.0).")
    p_solve.add_argument("--st-cache", default=None, help="Optional .npz cache path for CT structure tensors.")
    p_solve.add_argument("--wsm-normals-npz", default=None, help="Optional WSM v3 bridge .npz (nrm/coh/origin_zyx/span_zyx) consumed instead of computing CT structure tensors.")
    p_solve.add_argument("--force-aniso-cg", action="store_true", help="Force Stage-1 Aniso-CG (exact directional least squares) even when ray collinearity rho_col <= 0.99 (recommended for WSM v3 multi-directional ray stores).")
    p_solve.add_argument("--device", default="auto", help="Torch device for v4.0 CT guidance ('auto', 'cpu', 'cuda', 'cuda:N').")

    p_import = sub.add_parser("import-fused", help="Convert a fused WSM Zarr selection into a WindingField NPZ for export, queries or spiral fitting.")
    p_import.add_argument("--fused-zarr", required=True, help="Group produced by stream_fused_to_zarr.")
    p_import.add_argument("--out-field", required=True, type=Path, help="Output field .npz path.")
    p_import.add_argument("--crop", nargs=6, type=int, metavar=("Z0", "Z1", "Y0", "Y1", "X0", "X1"),
                          help="Half-open array index bounds before subsampling (default loads the full grid into memory).")
    p_import.add_argument("--stride", type=int, default=1, help="Keep every Nth vertex on each axis without averaging.")

    p_zarr = sub.add_parser("export-zarr", help="Export a WindingField NPZ as a VC3D-streamable OME-Zarr v2 pyramid (levels 0..5).")
    p_zarr.add_argument("--field", required=True, help="Path to winding_field.npz.")
    p_zarr.add_argument("--umbilicus", required=True, help="Path to umbilicus.json.")
    p_zarr.add_argument("--out-zarr", required=True, help="Output OME-Zarr directory path.")
    p_zarr.add_argument("--full-shape", required=True, nargs=3, type=int, metavar=("Z", "Y", "X"), help="Full L0 CT volume shape (Z Y X).")
    p_zarr.add_argument("--levels", default="0,1,2,3,4,5", help="Comma-separated pyramid levels to populate (default: 0,1,2,3,4,5).")
    p_zarr.add_argument("--z-band", nargs=2, type=int, default=None, metavar=("Z_LO", "Z_HI"), help="Optional L0 Z band [Z_LO, Z_HI).")
    p_zarr.add_argument("--chunk-size", type=int, default=128)
    p_zarr.add_argument("--winding-scale", type=float, default=256.0)
    p_zarr.add_argument("--winding-offset", type=float, default=None)
    p_zarr.add_argument("--compression", default="zstd", choices=("zstd", "blosc", "zlib", "none"))
    p_zarr.add_argument("--defect-zarr", default=None, help="Optional output Zarr path for coarse curl/residual defect atlas.")
    p_zarr.add_argument("--out-json", default=None, help="Optional output summary JSON path.")

    p_query = sub.add_parser("query", help="Evaluate continuous winding and defect scores at 3D points (JSON [[z,y,x],...]).")
    p_query.add_argument("--field", required=True, help="Path to winding_field.npz.")
    p_query.add_argument("--umbilicus", required=True, help="Path to umbilicus.json.")
    p_query.add_argument("--points-json", required=True, help="JSON file containing list of [z, y, x] coordinates.")
    p_query.add_argument("--out-json", default=None, help="Optional output JSON path.")

    args = ap.parse_args(argv)

    if args.cmd == "import-fused":
        if args.out_field.suffix != ".npz":
            p_import.error("--out-field must end in .npz")
        try:
            field = WindingField.from_fused_zarr(args.fused_zarr, crop=args.crop, stride=args.stride)
        except (ValueError, KeyError, ImportError) as exc:
            p_import.error(str(exc))
        field.save(args.out_field)
        print(json.dumps({"field": str(args.out_field), "shape_zyx": field.w_tilde.shape,
                          "origin_zyx": field.origin_zyx.tolist(), "span_zyx": field.span_zyx.tolist(),
                          "s_theta": field.s_theta}, allow_nan=False))
        return 0

    if args.cmd == "export-zarr":
        field = WindingField.load(args.field)
        umb = load_umbilicus(args.umbilicus)
        req_levels = tuple(int(tok.strip()) for tok in str(args.levels).split(",") if tok.strip() != "")
        summary = export_vc3d_ome_zarr(
            field,
            umb,
            args.out_zarr,
            full_shape_zyx=tuple(int(v) for v in args.full_shape),
            levels=req_levels,
            z_band=tuple(int(v) for v in args.z_band) if args.z_band is not None else None,
            chunk_size=args.chunk_size,
            winding_scale=args.winding_scale,
            winding_offset=args.winding_offset,
            compression=args.compression,
            write_defect_zarr=args.defect_zarr,
        )
        text = json.dumps(_json_sanitize(summary), indent=2, allow_nan=False) + "\n"
        if args.out_json:
            Path(args.out_json).write_text(text)
        else:
            print(text, end="")
        return 0

    if args.cmd == "query":
        def _finite_or_none(arr) -> list[float | None]:
            return [float(v) if math.isfinite(float(v)) else None for v in arr]

        field = WindingField.load(args.field)
        umb = load_umbilicus(args.umbilicus)
        pts = json.loads(Path(args.points_json).read_text())
        w_tot, w_tilde, th = field.evaluate(pts, umb)
        res_def, curl_def = field.evaluate_defect(pts)
        payload = {
            "w_total": _finite_or_none(w_tot),
            "w_tilde": _finite_or_none(w_tilde),
            "theta": _finite_or_none(th),
            "residual_defect": _finite_or_none(res_def),
            "curl_defect": _finite_or_none(curl_def),
        }
        text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
        if args.out_json:
            Path(args.out_json).write_text(text)
        else:
            print(text)
        return 0

    if args.wsm_normals_npz and (args.ct_zarr or args.st_cache):
        raise SystemExit("--wsm-normals-npz cannot be combined with --ct-zarr or --st-cache")
    if args.force_aniso_cg and not (args.wsm_normals_npz or args.ct_zarr):
        raise SystemExit("--force-aniso-cg requires --wsm-normals-npz or --ct-zarr")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg = FieldConfig(s_theta=args.spiral_sense, num_threads=args.num_threads)

    store = load_winding_store(args.winding_dir, verify=not args.no_verify, max_shards=args.max_shards)
    umb = load_umbilicus(args.umbilicus)
    if args.wsm_normals_npz:
        wsm = load_wsm_normals_npz(args.wsm_normals_npz)
        res = solve_winding_field_v4(
            store,
            umb,
            st_nrm=wsm["nrm"],
            st_coh=wsm["coh"],
            st_origin_zyx=wsm["origin_zyx"],
            st_span_zyx=wsm["span_zyx"],
            cfg=cfg,
            force_aniso_cg=args.force_aniso_cg,
            v4_cfg=AnisoV4Config(
                lam_sina=args.lam_sina,
                beta_rank1=args.beta_rank1,
                rho_col_threshold=1e-6 if args.force_aniso_cg else 0.99,
                device=args.device,
            ),
        )
    elif args.ct_zarr:
        v4_cfg = AnisoV4Config(
            lam_sina=args.lam_sina,
            beta_rank1=args.beta_rank1,
            rho_col_threshold=1e-6 if args.force_aniso_cg else 0.99,
            device=args.device,
            st_cache_path=args.st_cache,
        )
        res = solve_winding_field_v4(
            store,
            umb,
            ct_zarr_path=args.ct_zarr,
            force_aniso_cg=args.force_aniso_cg,
            ct_scale_from_l0=args.ct_scale,
            downsample_factor=args.ct_downsample,
            cfg=cfg,
            v4_cfg=v4_cfg,
        )
    else:
        res = solve_winding_field(store, umb, cfg)

    res.field.save(out / "winding_field.npz")
    save_winding_store(out / "purified_winding_inference", res.purified_store, num_shards=max(1, len(store.shard_names)))
    same_cols, rel_cols = generate_vc3d_constraints(res.field, umb)
    export_point_collections(out / "windsync_same_windings.json", same_cols)
    export_point_collections(out / "windsync_relative_windings.json", rel_cols)
    (out / "solve_stats.json").write_text(json.dumps(_json_sanitize(res.stats), indent=2, allow_nan=False) + "\n")

    if args.eval_data_dir:
        ev = run_full_evaluation(store, res, umb, args.eval_data_dir)
        (out / "eval_report.json").write_text(json.dumps(_json_sanitize(ev), indent=2, allow_nan=False) + "\n")
        if args.visualize:
            plot_winding_field_slices(res.field, umb, args.eval_data_dir, out / "phercparis4_winding_field_slices.png")
            plot_benchmarks(res.field, umb, args.eval_data_dir, ev, out / "phercparis4_benchmarks.png")
            plot_same_windings_and_residuals(
                res.field, umb, res.interval_residuals, args.eval_data_dir, out / "phercparis4_same_windings_consistency.png",
                residual_threshold=cfg.interval_residual_threshold,
            )

    print(json.dumps(_json_sanitize(res.stats), indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
