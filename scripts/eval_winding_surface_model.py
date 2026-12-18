#!/usr/bin/env python3
"""Evaluate grown scrollprize/winding_surface_model (atlas_joint_192_v4) patches inside the
WindSync continuous field and verify VC3D-schema OME-Zarr v2 exports on PHercParis4 and PHerc0332.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

# Avoid ROCm container apex -> aiter JIT crash when timm probes optional apex
sys.modules.setdefault("apex", None)

import numpy as np
from PIL import Image
import torch
import zarr

_SCRIPTS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPTS_DIR.parent
for _p in (str(_REPO_ROOT), str(_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.eval_verified_patches import _unwrap_patch_windings
from vesuvius.neural_tracing.winding_models.legacy.winding_surface_v4.patch_grow import (
    GrowConfig,
    grow_surface_from_seed,
    load_surface_model,
)
from vesuvius_windsync.field import WindingField
from vesuvius_windsync.io import load_umbilicus
from vesuvius_windsync.zarr_export import export_vc3d_ome_zarr


def _paris4_seeds(vp_dir: Path, z_lo: float, z_hi: float, n_seeds: int) -> list[dict[str, Any]]:
    import tifffile

    seeds: list[dict[str, Any]] = []
    for pdir in sorted(vp_dir.iterdir()):
        if not pdir.is_dir() or not (pdir / "x.tif").is_file():
            continue
        x = tifffile.imread(str(pdir / "x.tif")).astype(np.float64)
        y = tifffile.imread(str(pdir / "y.tif")).astype(np.float64)
        z = tifffile.imread(str(pdir / "z.tif")).astype(np.float64)
        ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(z) & (z >= z_lo + 160) & (z <= z_hi - 160)
        rs, cs = np.nonzero(ok)
        if len(rs) < 200:
            continue
        mid = len(rs) // 2
        r, c = int(rs[mid]), int(cs[mid])
        # Compute local normal if neighbors are valid
        if 1 <= r < x.shape[0] - 1 and 1 <= c < x.shape[1] - 1:
            du = np.array([z[r + 1, c] - z[r - 1, c], y[r + 1, c] - y[r - 1, c], x[r + 1, c] - x[r - 1, c]])
            dv = np.array([z[r, c + 1] - z[r, c - 1], y[r, c + 1] - y[r, c - 1], x[r, c + 1] - x[r, c - 1]])
            n = np.cross(du, dv)
            nl = float(np.linalg.norm(n))
            n = (n / nl) if nl > 1e-6 else np.array([0.0, 0.0, 1.0])
        else:
            n = np.array([0.0, 0.0, 1.0])
        seeds.append({
            "seed_id": pdir.name,
            "zyx": [float(z[r, c]), float(y[r, c]), float(x[r, c])],
            "normal_zyx": n.tolist(),
        })
    if len(seeds) > n_seeds:
        idx = np.linspace(0, len(seeds) - 1, n_seeds, dtype=int)
        seeds = [seeds[i] for i in idx]
    return seeds


def _pherc0332_seeds(slice_lines_dir: Path, z_lo: float, z_hi: float, n_seeds: int) -> list[dict[str, Any]]:
    seeds: list[dict[str, Any]] = []
    for jp in sorted(slice_lines_dir.rglob("*.json")):
        try:
            d = json.loads(jp.read_text())
        except Exception:
            continue
        raw_pts = d.get("line_points")
        if not isinstance(d, dict) or not raw_pts:
            continue
        coords = [p["position"] if isinstance(p, dict) else p for p in raw_pts]
        pts = np.asarray(coords, dtype=np.float64)[:, [2, 1, 0]] * 0.25
        pts = pts[(pts[:, 0] >= z_lo + 160) & (pts[:, 0] <= z_hi - 160)]
        if len(pts) < 20:
            continue
        mid = pts[len(pts) // 2]
        seeds.append({
            "seed_id": jp.stem,
            "zyx": mid.tolist(),
            "normal_zyx": None,
        })
    if len(seeds) > n_seeds:
        idx = np.linspace(0, len(seeds) - 1, n_seeds, dtype=int)
        seeds = [seeds[i] for i in idx]
    return seeds


def _sample_ct_texture_from_grid(vol_arr: Any, pts_zyx: np.ndarray, valid: np.ndarray, out_png: Path) -> None:
    """Sample intensity along grown (R, C, 3) tifxyz mesh and save grayscale preview."""
    r0, r1 = np.nonzero(valid)[0].min(), np.nonzero(valid)[0].max() + 1
    c0, c1 = np.nonzero(valid)[1].min(), np.nonzero(valid)[1].max() + 1
    sub_p = pts_zyx[r0:r1, c0:c1]
    sub_v = valid[r0:r1, c0:c1]
    iz = np.clip(np.rint(sub_p[..., 0]).astype(int), 0, vol_arr.shape[0] - 1)
    iy = np.clip(np.rint(sub_p[..., 1]).astype(int), 0, vol_arr.shape[1] - 1)
    ix = np.clip(np.rint(sub_p[..., 2]).astype(int), 0, vol_arr.shape[2] - 1)
    z_lo, z_hi = int(iz[sub_v].min()), int(iz[sub_v].max()) + 1
    y_lo, y_hi = int(iy[sub_v].min()), int(iy[sub_v].max()) + 1
    x_lo, x_hi = int(ix[sub_v].min()), int(ix[sub_v].max()) + 1
    slab = np.asarray(vol_arr[z_lo:z_hi, y_lo:y_hi, x_lo:x_hi], dtype=np.uint8)
    img = np.zeros(sub_v.shape, dtype=np.uint8)
    img[sub_v] = slab[iz[sub_v] - z_lo, iy[sub_v] - y_lo, ix[sub_v] - x_lo]
    Image.fromarray(img).save(str(out_png))


def _run_scroll_wsm(
    scroll: str,
    model: Any,
    vol_arr: Any,
    seeds: list[dict[str, Any]],
    wf: WindingField,
    umb_fn: Any,
    out_dir: Path,
    voxel_um: float,
    radius_tiles: int,
    max_tiles: int,
    device: str,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = GrowConfig(radius_tiles=radius_tiles, max_tiles=max_tiles)
    per_seed = []
    # 1 cell step in WSM Surface at spacing=model.spacing (~4 vx = 38.4um for 9.6um CT)
    saved_preview = False

    for sd in seeds:
        t0 = time.perf_counter()
        n_zyx = np.asarray(sd["normal_zyx"], dtype=np.float32) if sd["normal_zyx"] is not None else None
        try:
            res = grow_surface_from_seed(
                model, vol_arr, np.asarray(sd["zyx"], dtype=np.float32),
                seed_normal_zyx=n_zyx, config=cfg, device=device,
            )
            elapsed = time.perf_counter() - t0
            valid = res.valid
            n_pts = int(np.count_nonzero(valid))
            # Physical area from 3D quad triangles
            p = res.pts_zyx
            v_q = valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:]
            if np.any(v_q):
                d_r = p[1:, :-1][v_q] - p[:-1, :-1][v_q]
                d_c = p[:-1, 1:][v_q] - p[:-1, :-1][v_q]
                area_vx2 = float(np.linalg.norm(np.cross(d_r, d_c), axis=-1).sum())
                area_cm2 = area_vx2 * ((voxel_um * 1e-4) ** 2)
            else:
                area_cm2 = 0.0

            # Measure winding consistency along grown mesh using continuous WindSync field (BFS-unwrapped)
            pts_v = p[valid].astype(np.float64)
            w_tot, wt_v, th_v = wf.evaluate(pts_v, umb_fn)
            wt_grid = np.full(valid.shape, np.nan, dtype=np.float64)
            th_grid = np.full(valid.shape, np.nan, dtype=np.float64)
            wt_grid[valid] = wt_v
            th_grid[valid] = th_v
            w_unw = _unwrap_patch_windings(wt_grid, th_grid, valid, wf.s_theta)
            w_fin = w_unw[np.isfinite(w_unw)]
            if len(w_fin) <= 10:
                w_fin = w_tot[np.isfinite(w_tot)]
            w_std = float(np.std(w_fin)) if len(w_fin) > 10 else None
            w_span = float(np.percentile(w_fin, 95) - np.percentile(w_fin, 5)) if len(w_fin) > 10 else None
            # Edge jumps > 0.5 wraps between adjacent valid grid cells on WSM mesh
            adj_h = valid[:, :-1] & valid[:, 1:]
            adj_v = valid[:-1, :] & valid[1:, :]
            jump_frac = None
            if np.any(adj_h) or np.any(adj_v):
                dh = np.abs(wf.predict_relative(p[:, :-1][adj_h], p[:, 1:][adj_h], umb_fn)) if np.any(adj_h) else np.array([])
                dv = np.abs(wf.predict_relative(p[:-1, :][adj_v], p[1:, :][adj_v], umb_fn)) if np.any(adj_v) else np.array([])
                all_d = np.concatenate([dh, dv])
                all_d = all_d[np.isfinite(all_d)]
                if len(all_d):
                    jump_frac = float(np.mean(all_d > 0.5))

            accepted_tiles = sum(1 for t in res.tiles if t.accepted)
            rejected_tiles = sum(1 for t in res.tiles if not t.accepted)
            if not saved_preview and n_pts > 400:
                _sample_ct_texture_from_grid(vol_arr, res.pts_zyx, res.valid, out_dir / "wsm_surface_preview.png")
                stem = Path(str(sd["seed_id"])).stem
                out_tifxyz = out_dir / f"wsm_grown_{stem}.tifxyz"
                surf = res.to_tifxyz(uuid=f"{scroll}_{stem}")
                write_method = getattr(surf, "write", None)
                if callable(write_method):
                    write_method(out_tifxyz)
                else:
                    try:
                        from vc_reader import tifxyz as _vc_tifxyz

                        _vc_tifxyz.write(str(out_tifxyz), surf, overwrite=True)
                    except OSError as exc:
                        print(f"WARN: vc_reader.tifxyz.write failed ({exc}); writing tifxyz fallback", file=sys.stderr, flush=True)
                        import tifffile

                        rs_v, cs_v = np.where(valid)
                        r0, r1 = int(rs_v.min()), int(rs_v.max()) + 1
                        c0, c1 = int(cs_v.min()), int(cs_v.max()) + 1
                        zyx_c = p[r0:r1, c0:c1].astype(np.float32)
                        val_c = valid[r0:r1, c0:c1]
                        out_tifxyz.mkdir(parents=True, exist_ok=True)
                        for ax_i, fname in enumerate(("z.tif", "y.tif", "x.tif")):
                            arr_c = np.where(val_c, zyx_c[..., ax_i], -1.0).astype(np.float32)
                            tifffile.imwrite(str(out_tifxyz / fname), arr_c)
                        sc = 1.0 / max(float(getattr(res, "spacing", 4.0)), 1e-6)
                        meta = {"uuid": f"{scroll}_{stem}", "type": "seg", "format": "tifxyz", "scale": [sc, sc]}
                        (out_tifxyz / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
                saved_preview = True

            per_seed.append({
                "seed_id": sd["seed_id"],
                "seed_zyx": sd["zyx"],
                "status": "ok",
                "elapsed_seconds": float(elapsed),
                "valid_vertices": n_pts,
                "area_cm2": float(area_cm2),
                "accepted_tiles": int(accepted_tiles),
                "rejected_tiles": int(rejected_tiles),
                "loop_closures": int(len(res.loop_closures)),
                "winding_std": w_std,
                "winding_p5_p95_span": w_span,
                "adjacent_sheet_jump_rate": jump_frac,
            })
        except Exception as exc:
            per_seed.append({
                "seed_id": sd["seed_id"],
                "seed_zyx": sd["zyx"],
                "status": f"err:{exc}",
                "elapsed_seconds": float(time.perf_counter() - t0),
                "area_cm2": 0.0,
            })

    ok_runs = [r for r in per_seed if r["status"] == "ok"]
    return {
        "scroll": scroll,
        "num_seeds": len(seeds),
        "num_succeeded": len(ok_runs),
        "total_grown_area_cm2": float(sum(r["area_cm2"] for r in ok_runs)),
        "mean_grown_area_cm2": float(np.mean([r["area_cm2"] for r in ok_runs])) if ok_runs else 0.0,
        "mean_elapsed_seconds": float(np.mean([r["elapsed_seconds"] for r in ok_runs])) if ok_runs else None,
        "median_winding_std": float(np.median([r["winding_std"] for r in ok_runs if r["winding_std"] is not None])) if ok_runs else None,
        "mean_adjacent_jump_rate": float(np.mean([r["adjacent_sheet_jump_rate"] for r in ok_runs if r["adjacent_sheet_jump_rate"] is not None])) if ok_runs else None,
        "total_accepted_tiles": int(sum(r.get("accepted_tiles", 0) for r in ok_runs)),
        "total_rejected_tiles": int(sum(r.get("rejected_tiles", 0) for r in ok_runs)),
        "seeds": per_seed,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Benchmark scrollprize/winding_surface_model vs vesuvius-windsync & export VC3D OME-Zarr.")
    ap.add_argument("--wsm-ckpt", required=True)
    ap.add_argument("--paris4-vol-l2", required=True)
    ap.add_argument("--paris4-vp-dir", required=True)
    ap.add_argument("--paris4-field", required=True)
    ap.add_argument("--paris4-umb", required=True)
    ap.add_argument("--s0332-vol-l2", required=True)
    ap.add_argument("--s0332-slice-lines", required=True)
    ap.add_argument("--s0332-field", required=True)
    ap.add_argument("--s0332-umb", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--radius-tiles", type=int, default=4)
    ap.add_argument("--max-tiles", type=int, default=81)
    ap.add_argument("--n-seeds", type=int, default=6)
    ap.add_argument("--seed-indices", nargs="*", type=int, default=None, help="Optional subset of seed indices (for parallel multi-GPU runs)")
    ap.add_argument("--scrolls", nargs="+", choices=("PHercParis4", "PHerc0332"), default=["PHercParis4", "PHerc0332"])
    ap.add_argument("--skip-zarr-export", action="store_true", help="skip VC3D OME-Zarr export and reuse existing metadata if present")
    ap.add_argument("--existing-json", default=None, help="optional prior wsm_comparison.json to merge partial scroll runs or vc3d_ome_zarr metadata")
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    existing: dict[str, Any] = {}
    existing_path = Path(args.existing_json) if args.existing_json else (out_dir / "wsm_comparison.json")
    if existing_path.is_file():
        try:
            existing = json.loads(existing_path.read_text())
        except Exception:
            existing = {}

    print(f"Loading WSM checkpoint {args.wsm_ckpt} on {dev}...", flush=True)
    model = load_surface_model(args.wsm_ckpt, device=dev, compile_encoder=False)

    want_scrolls = set(args.scrolls)
    seed_idx = set(args.seed_indices) if args.seed_indices is not None and len(args.seed_indices) > 0 else None
    p4_field = WindingField.load(args.paris4_field)
    p4_umb = load_umbilicus(args.paris4_umb)
    if "PHercParis4" in want_scrolls:
        p4_vol = zarr.open(str(args.paris4_vol_l2), mode="r")
        p4_seeds = _paris4_seeds(Path(args.paris4_vp_dir), 10240.0, 14336.0, args.n_seeds)
        if seed_idx is not None:
            p4_seeds = [s for i, s in enumerate(p4_seeds) if i in seed_idx]
        print(f"Running WSM on {len(p4_seeds)} PHercParis4 seeds...", flush=True)
        p4_res = _run_scroll_wsm("PHercParis4", model, p4_vol, p4_seeds, p4_field, p4_umb, out_dir / "paris4_wsm", 9.6, args.radius_tiles, args.max_tiles, dev)
    else:
        p4_res = existing.get("PHercParis4", {})

    s32_field = WindingField.load(args.s0332_field)
    s32_umb = load_umbilicus(args.s0332_umb)
    if "PHerc0332" in want_scrolls:
        s32_vol = zarr.open(str(args.s0332_vol_l2), mode="r")
        s32_seeds = _pherc0332_seeds(Path(args.s0332_slice_lines), 1800.0, 4500.0, args.n_seeds)
        if seed_idx is not None:
            s32_seeds = [s for i, s in enumerate(s32_seeds) if i in seed_idx]
        print(f"Running WSM on {len(s32_seeds)} PHerc0332 seeds...", flush=True)
        s32_res = _run_scroll_wsm("PHerc0332", model, s32_vol, s32_seeds, s32_field, s32_umb, out_dir / "pherc0332_wsm", 9.596, args.radius_tiles, args.max_tiles, dev)
    else:
        s32_res = existing.get("PHerc0332", {})

    if args.skip_zarr_export:
        zarr_meta = dict(existing.get("vc3d_ome_zarr", {}))
    else:
        print("Exporting VC3D OME-Zarr v2 pyramids for PHercParis4 & PHerc0332...", flush=True)
        p4_zarr_meta = export_vc3d_ome_zarr(
            p4_field, p4_umb, out_dir / "PHercParis4_winding_vc3d.ome.zarr",
            full_shape_zyx=(18946, 8174, 8174), levels=(2, 3, 4, 5),
            compression="zstd", write_defect_zarr=out_dir / "PHercParis4_defects.zarr",
        )
        s32_zarr_meta = export_vc3d_ome_zarr(
            s32_field, s32_umb, out_dir / "PHerc0332_winding_vc3d.ome.zarr",
            full_shape_zyx=(8398, 3941, 3941), levels=(2, 3, 4, 5), z_band=(1792, 4608),
            compression="zstd", write_defect_zarr=out_dir / "PHerc0332_defects.zarr",
        )
        zarr_meta = {"PHercParis4": p4_zarr_meta, "PHerc0332": s32_zarr_meta}

    payload = {
        "wsm_checkpoint": Path(args.wsm_ckpt).name,
        "radius_tiles": args.radius_tiles,
        "max_tiles": args.max_tiles,
        "PHercParis4": p4_res,
        "PHerc0332": s32_res,
        "vc3d_ome_zarr": zarr_meta,
    }
    (out_dir / "wsm_comparison.json").write_text(json.dumps(payload, indent=2) + "\n")
    print("WSM_AND_ZARR_BENCHMARK_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
