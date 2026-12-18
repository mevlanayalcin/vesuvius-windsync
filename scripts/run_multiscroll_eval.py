#!/usr/bin/env python3
"""Multi-scroll unseen generalization: umbilicus radial/column seeding -> neural crossing probes
(winding_surface_model / WSM probes, or winding_model_9um) -> windsync solve (--spiral-sense auto)
-> held-out ray-split & segment eval + VC3D-schema OME-Zarr export.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

_SCRIPTS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPTS_DIR.parent
for _p in (str(_REPO_ROOT), str(_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.eval_verified_patches import _load_tifxyz, _unwrap_patch_windings
from scripts.render_ct_comparisons import ZarrVolumeSlabReader
from vesuvius_windsync.field import INWARD_RAY_TREND, FieldConfig, generate_vc3d_constraints, solve_winding_field
from vesuvius_windsync.graph import compute_ray_geometry
from vesuvius_windsync.io import WindingStoreData, export_point_collections, load_umbilicus, load_winding_store, save_winding_store
from vesuvius_windsync.zarr_export import export_vc3d_ome_zarr


def _write_json_atomic(path: Path, payload: Any) -> None:
    """Write JSON through a sibling temp file + atomic replace so an interrupted resume never truncates a completed marker."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2) + "\n")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _points_strips_to_winding_store(
    points_xyz: np.ndarray,
    points_winding: np.ndarray,
    strip_offsets: np.ndarray,
) -> WindingStoreData:
    """Convert infer_winding_volume ``points/*`` + ``strips/offsets`` into ``WindingStoreData``."""
    offsets_in = np.asarray(strip_offsets, dtype=np.int64)
    lens_in = np.diff(offsets_in)
    keep_strip = lens_in >= 2
    if not np.any(keep_strip):
        return WindingStoreData(
            origin=np.empty((0, 3), dtype=np.float32),
            step=np.empty((0, 3), dtype=np.float32),
            seed_winding=np.empty((0,), dtype=np.int16),
            crossing_t=np.empty((0,), dtype=np.float32),
            crossing_level=np.empty((0,), dtype=np.int16),
            offsets=np.array([0], dtype=np.int64),
            shard_ray_counts=[0],
            shard_names=["inferred"],
        )

    pts_xyz_in = np.asarray(points_xyz, dtype=np.float32)
    pts_w_in = np.asarray(points_winding, dtype=np.int16)
    if np.all(keep_strip):
        pts_zyx = pts_xyz_in[:, ::-1].astype(np.float64)
        w_kept = pts_w_in
        lens = lens_in
    else:
        pt_mask = np.repeat(keep_strip, lens_in)
        pts_zyx = pts_xyz_in[pt_mask][:, ::-1].astype(np.float64)
        w_kept = pts_w_in[pt_mask]
        lens = lens_in[keep_strip]

    offsets = np.r_[0, np.cumsum(lens, dtype=np.int64)]
    p0 = pts_zyx[offsets[:-1]]
    p1 = pts_zyx[offsets[1:] - 1]
    delta = p1 - p0
    dist = np.linalg.norm(delta, axis=1)
    good = np.isfinite(dist) & (dist > 1e-3)
    if not np.all(good):
        if not np.any(good):
            return WindingStoreData(
                origin=np.empty((0, 3), dtype=np.float32),
                step=np.empty((0, 3), dtype=np.float32),
                seed_winding=np.empty((0,), dtype=np.int16),
                crossing_t=np.empty((0,), dtype=np.float32),
                crossing_level=np.empty((0,), dtype=np.int16),
                offsets=np.array([0], dtype=np.int64),
                shard_ray_counts=[0],
                shard_names=["inferred"],
            )
        pt_good = np.repeat(good, lens)
        pts_zyx = pts_zyx[pt_good]
        w_kept = w_kept[pt_good]
        lens = lens[good]
        offsets = np.r_[0, np.cumsum(lens, dtype=np.int64)]
        p0 = pts_zyx[offsets[:-1]]
        p1 = pts_zyx[offsets[1:] - 1]
        delta = p1 - p0
        dist = np.linalg.norm(delta, axis=1)

    step = (delta / dist[:, None]).astype(np.float32)
    origin = p0.astype(np.float32)
    ray_of_pt = np.repeat(np.arange(len(origin), dtype=np.int64), lens)
    crossing_t = np.sum((pts_zyx - p0[ray_of_pt]) * step[ray_of_pt].astype(np.float64), axis=1).astype(np.float32)
    seed_winding = w_kept[offsets[:-1]].astype(np.int16)
    return WindingStoreData(
        origin=origin,
        step=step,
        seed_winding=seed_winding,
        crossing_t=crossing_t,
        crossing_level=w_kept.astype(np.int16),
        offsets=offsets,
        shard_ray_counts=[len(origin)],
        shard_names=["inferred"],
    )


def _load_any_winding_store(wi_dir: Path) -> WindingStoreData:
    if (wi_dir / "points" / "xyz").is_dir() and (wi_dir / "strips" / "offsets").is_dir():
        import zarr

        grp = zarr.open(str(wi_dir), mode="r")
        return _points_strips_to_winding_store(
            np.asarray(grp["points/xyz"][:]),
            np.asarray(grp["points/winding"][:]),
            np.asarray(grp["strips/offsets"][:]),
        )
    return load_winding_store(wi_dir, verify=True)


def build_polar_seed_rays(
    umbilicus_path: Path,
    vol_shape_zyx: tuple[int, int, int],
    z_band: tuple[int, int],
    *,
    z_spacing: float = 64.0,
    r_min: float = 180.0,
    r_step: float = 240.0,
    arc_step: float = 260.0,
    dr_per_winding: float = 16.0,
    fg_zarr_path: Path | None = None,
    fg_threshold: float | None = None,
) -> Path:
    """Create dense polar outward rays purely from umbilicus.json (optionally CT-foreground masked)."""
    umb = load_umbilicus(umbilicus_path)
    nz, ny, nx = (int(v) for v in vol_shape_zyx)
    z0, z1 = max(64, int(z_band[0]) + 64), min(nz - 64, int(z_band[1]) - 64)
    z_vals = np.arange(z0, z1 + 1, z_spacing, dtype=np.float64)

    reader_fg: ZarrVolumeSlabReader | None = None
    scale_zyx = np.ones(3, dtype=np.float64)
    if fg_zarr_path is not None and fg_threshold is not None and float(fg_threshold) > 0.0:
        reader_fg = ZarrVolumeSlabReader(
            fg_zarr_path, preferred_scales=("2", "3", "1", "0"), max_cached_chunks=2048,
        )
        scale_zyx = np.asarray(reader_fg.shape, dtype=np.float64) / np.asarray(vol_shape_zyx, dtype=np.float64)

    origins_xyz, dirs_xyz, winds = [], [], []
    # Conservative radius limit fitting inside XY volume bounds
    r_max = min(ny, nx) * 0.42
    radii = np.arange(r_min, r_max, r_step, dtype=np.float64)
    for r in radii:
        n_ang = max(10, int(round(2.0 * np.pi * r / float(arc_step))))
        thetas = np.linspace(0.0, 2.0 * np.pi, n_ang, endpoint=False)
        for zv in z_vals:
            uy, ux = umb(np.array([zv]))[0]
            dy = np.sin(thetas)
            dx = np.cos(thetas)
            py = uy + r * dy
            px = ux + r * dx
            keep = (py >= 192.0) & (py < ny - 192.0) & (px >= 192.0) & (px < nx - 192.0)
            if reader_fg is not None and np.any(keep):
                idx_k = np.flatnonzero(keep)
                fg_hit = np.zeros(len(idx_k), dtype=bool)
                thr = float(fg_threshold)
                for roff in (-96.0, -48.0, 0.0, 48.0, 96.0):
                    r_probe = np.maximum(0.0, r + roff)
                    pts_l0 = np.column_stack([
                        np.full(len(idx_k), zv),
                        uy + r_probe * dy[idx_k],
                        ux + r_probe * dx[idx_k],
                    ])
                    vals = reader_fg.sample_trilinear(pts_l0 * scale_zyx[None, :])
                    fg_hit |= vals >= thr
                keep[idx_k] &= fg_hit
            if not np.any(keep):
                continue
            pts_xyz = np.column_stack([px[keep], py[keep], np.full(int(keep.sum()), zv)])
            dir_xyz = np.column_stack([dx[keep], dy[keep], np.zeros(int(keep.sum()))])
            origins_xyz.append(pts_xyz.astype(np.float32))
            dirs_xyz.append(dir_xyz.astype(np.float32))
            winds.append(np.full(int(keep.sum()), int(round(r / dr_per_winding)), dtype=np.int16))

    out_npz = umbilicus_path.parent / "polar_seed_rays.npz"
    sw = np.concatenate(winds)
    np.savez(
        out_npz,
        seed_xyz=np.concatenate(origins_xyz, axis=0),
        direction_xyz=np.concatenate(dirs_xyz, axis=0),
        seed_winding=sw,
        dr_per_winding=np.float32(dr_per_winding),
        z_range=np.array([z0, z1], dtype=np.int64),
        seed_windings=np.unique(sw).astype(np.int64),
        umbilicus_path=str(umbilicus_path),
    )
    return out_npz


def _evaluate_segments(
    seg_root: Path,
    field: Any,
    umb: Any,
    raw_store: Any,
    z_band: tuple[int, int],
) -> dict[str, Any]:
    if not seg_root.is_dir():
        return {"num_segments": 0}
    pos_raw, _, _, _, trend_raw = compute_ray_geometry(raw_store, umb)
    pos_raw = pos_raw.astype(np.float64)
    sign_r = np.where(trend_raw < INWARD_RAY_TREND, -1.0, 1.0)
    w_raw_all = (
        np.repeat(raw_store.seed_winding.astype(np.float64), raw_store.lengths)
        + np.repeat(sign_r, raw_store.lengths) * raw_store.crossing_level.astype(np.float64)
    )
    tree = cKDTree(pos_raw) if len(pos_raw) else None

    sheet_stds, raw_stds, acc_050, acc_025, jump_rates, curl_vals = [], [], [], [], [], []
    n_pts_total = 0
    for sdir in sorted(seg_root.iterdir()):
        if not sdir.is_dir() or not (sdir / "x.tif").is_file():
            continue
        zyx, valid, _meta = _load_tifxyz(sdir)
        valid = valid & (zyx[..., 0] >= z_band[0]) & (zyx[..., 0] < z_band[1])
        pts = zyx[valid]
        if len(pts) < 100:
            continue
        _, wt, th = field.evaluate(pts, umb)
        fin = np.isfinite(wt) & np.isfinite(th)
        if int(fin.sum()) < 50:
            continue
        wt_grid = np.full(valid.shape, np.nan, dtype=np.float64)
        th_grid = np.full(valid.shape, np.nan, dtype=np.float64)
        wt_grid[valid] = wt
        th_grid[valid] = th
        valid_fin = valid.copy()
        valid_fin[valid] = fin
        wf = _unwrap_patch_windings(wt_grid, th_grid, valid_fin, field.s_theta)
        if len(wf) < 50:
            continue
        n_pts_total += len(wf)
        med = float(np.median(wf))
        err = np.abs(wf - med)
        sheet_stds.append(float(np.std(wf)))
        acc_050.append(float(np.mean(err <= 0.50)))
        acc_025.append(float(np.mean(err <= 0.25)))

        pf = pts[fin]
        # The defect atlas is vectorised trilinear sampling, so evaluate every valid point:
        # median curl at segments must not depend on an arbitrary point subsample.
        _, curl_s = field.evaluate_defect(pf)
        if np.any(np.isfinite(curl_s)):
            curl_vals.append(float(np.nanmedian(curl_s)))
        if tree is not None:
            dists, idxs = tree.query(pf, distance_upper_bound=24.0)
            m_r = np.isfinite(dists)
            if m_r.sum() >= 20:
                wr = w_raw_all[idxs[m_r]]
                raw_stds.append(float(np.std(wr)))
                jump_rates.append(float(np.mean(np.abs(wr - np.median(wr)) > 0.50)))

    return {
        "num_segments_eval": int(len(sheet_stds)),
        "eval_points": int(n_pts_total),
        "windsync_median_sheet_std": float(np.median(sheet_stds)) if sheet_stds else None,
        "windsync_mean_sheet_std": float(np.mean(sheet_stds)) if sheet_stds else None,
        "windsync_acc_050w": float(np.mean(acc_050)) if acc_050 else None,
        "windsync_acc_025w": float(np.mean(acc_025)) if acc_025 else None,
        "median_curl_at_segments": float(np.median(curl_vals)) if curl_vals else None,
        "raw_knn_median_sheet_std": float(np.median(raw_stds)) if raw_stds else None,
        "raw_knn_mean_jump_rate": float(np.mean(jump_rates)) if jump_rates else None,
    }


def _subset_store(store: WindingStoreData, ray_mask: np.ndarray) -> WindingStoreData:
    sel = np.flatnonzero(ray_mask)
    lens = store.lengths[sel]
    offsets = np.concatenate([np.array([0], dtype=np.int64), np.cumsum(lens, dtype=np.int64)])
    ct_chunks, cl_chunks = [], []
    for r in sel:
        c0, c1 = store.offsets[r], store.offsets[r + 1]
        ct_chunks.append(store.crossing_t[c0:c1])
        cl_chunks.append(store.crossing_level[c0:c1])
    return WindingStoreData(
        origin=store.origin[sel],
        step=store.step[sel],
        seed_winding=store.seed_winding[sel],
        crossing_t=np.concatenate(ct_chunks) if ct_chunks else np.empty(0, dtype=np.float32),
        crossing_level=np.concatenate(cl_chunks) if cl_chunks else np.empty(0, dtype=np.int16),
        offsets=offsets,
        shard_ray_counts=[len(sel)],
        shard_names=["split"],
    )


def _evaluate_ray_split(store: WindingStoreData, umb: Any) -> dict[str, Any]:
    """50/50 random ray train / heldout interval evaluation (branch-cut-free ΔW)."""
    rng = np.random.default_rng(42)
    even_mask = rng.random(store.num_rays) < 0.5
    if int(even_mask.sum()) == 0 or int((~even_mask).sum()) == 0:
        even_mask = (np.arange(store.num_rays) % 2) == 0
    tr_store = _subset_store(store, even_mask)
    te_store = _subset_store(store, ~even_mask)
    if tr_store.num_crossings < 100 or te_store.num_crossings < 100:
        return {"heldout_intervals": 0}
    res_tr = solve_winding_field(tr_store, umb, FieldConfig(s_theta="auto", num_threads=32))
    pos_te, ridx_te, _, _, trend_te = compute_ray_geometry(te_store, umb)
    pos_te = pos_te.astype(np.float64)
    sign_te = np.where(trend_te < INWARD_RAY_TREND, -1.0, 1.0)
    is_last = np.zeros(len(pos_te), dtype=bool)
    is_last[te_store.offsets[1:] - 1] = True
    iv = np.flatnonzero(~is_last)
    if not len(iv):
        return {"heldout_intervals": 0}
    dw_true = sign_te[ridx_te[iv]] * (
        te_store.crossing_level[iv + 1].astype(np.float64) - te_store.crossing_level[iv].astype(np.float64)
    )
    if len(iv) > 200_000:
        sel = np.linspace(0, len(iv) - 1, 200_000, dtype=int)
        iv = iv[sel]
        dw_true = dw_true[sel]
    dw_pred = res_tr.field.predict_relative(pos_te[iv], pos_te[iv + 1], umb)
    fin = np.isfinite(dw_pred)
    err = np.abs(dw_pred[fin] - dw_true[fin])
    return {
        "train_rays": int(tr_store.num_rays),
        "heldout_rays": int(te_store.num_rays),
        "heldout_intervals": int(len(err)),
        "heldout_interval_mae": float(np.mean(err)) if len(err) else None,
        "heldout_interval_med_ae": float(np.median(err)) if len(err) else None,
        "heldout_interval_p90": float(np.percentile(err, 90)) if len(err) else None,
        "heldout_acc_025w": float(np.mean(err <= 0.25)) if len(err) else None,
        "heldout_acc_050w": float(np.mean(err <= 0.50)) if len(err) else None,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run unseen scroll inference -> WindSync auto-solve -> eval + VC3D Zarr export.")
    ap.add_argument("--unseen-root", required=True)
    ap.add_argument("--scrolls", default="PHerc0800,PHerc0211,PHerc0139,PHerc0826")
    ap.add_argument("--villa-dir", required=True)
    ap.add_argument("--model-9um-ckpt", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--gpus", default="0,1,2,3")
    ap.add_argument("--z-spacing", type=float, default=64.0)
    ap.add_argument("--r-min", type=float, default=180.0)
    ap.add_argument("--r-step", type=float, default=240.0)
    ap.add_argument("--arc-step", type=float, default=260.0)
    ap.add_argument("--fg-threshold", type=float, default=0.0, help="CT foreground intensity threshold on L2/L3 (0 disables mask).")
    ap.add_argument("--column-step", type=int, default=0, help="If >0, decode multi-column strips (points/*+strips/*) with this column step instead of --spiral-supervision-only.")
    ap.add_argument("--max-level", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--output-downsample", type=int, default=8)
    ap.add_argument("--re-eval", action="store_true", help="Recompute solve/eval/Zarr even if multiscroll_scroll_done.json exists.")
    ap.add_argument("--eval-only", action="store_true", help="Reuse existing winding_inference/ without running GPU inference.")
    args = ap.parse_args(argv)

    unseen_root = Path(args.unseen_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    infer_script = Path(args.villa_dir) / "vesuvius/src/vesuvius/neural_tracing/winding_models/legacy/winding_model_9um/infer_winding_volume.py"

    z_bands = {
        "PHerc0800": (10752, 12800),
        "PHerc0211": (7424, 9472),
        "PHerc0139": (4096, 6144),
        "PHerc0826": (8192, 10240),
        "PHerc0358": (6144, 8192),
    }

    results: dict[str, Any] = {}
    for s in [tok.strip() for tok in args.scrolls.split(",") if tok.strip()]:
        s_t0 = time.perf_counter()
        sdir = unseen_root / s
        s_out = out_dir / s
        s_out.mkdir(parents=True, exist_ok=True)
        done_json = s_out / "multiscroll_scroll_done.json"
        if (
            not args.re_eval
            and done_json.is_file()
            and (s_out / "xy_mid_snapshot.npz").is_file()
            and (s_out / "winding_field_vc3d.ome.zarr" / ".zattrs").is_file()
        ):
            print(f"=== {s}: REUSE completed scroll -> {done_json} ===", flush=True)
            results[s] = json.loads(done_json.read_text())
            continue

        z0_meta = json.loads((sdir / "vol.zarr/0/.zarray").read_text())
        vol_shape = tuple(int(v) for v in z0_meta["shape"])
        zb = z_bands[s]
        umb_path = sdir / "umbilicus.json"

        wi_dir = s_out / "winding_inference"
        has_infer = (wi_dir / "manifest.json").is_file() or ((wi_dir / "points" / "xyz").is_dir() and (wi_dir / "strips" / "offsets").is_dir())
        if args.eval_only:
            if not has_infer:
                raise FileNotFoundError(f"--eval-only set but inference store missing under {wi_dir}")
        elif not has_infer:
            print(f"=== {s}: Building polar seed rays (shape={vol_shape}, band={zb}, z_spacing={args.z_spacing}, fg_thr={args.fg_threshold}) ===", flush=True)
            rays_npz = build_polar_seed_rays(
                umb_path, vol_shape, zb,
                z_spacing=args.z_spacing, r_min=args.r_min, r_step=args.r_step, arc_step=args.arc_step,
                fg_zarr_path=(sdir / "vol.zarr") if args.fg_threshold > 0.0 else None,
                fg_threshold=args.fg_threshold if args.fg_threshold > 0.0 else None,
            )
            cmd = [
                sys.executable,
                str(infer_script),
                str(umb_path),  # dummy positional arg, never opened with --seed-rays-npz
                str(wi_dir),
                "--reference-zarr", str(sdir / "vol.zarr"),
                "--volume-scale", "0",
                "--model-ckpt", str(args.model_9um_ckpt),
                "--umbilicus", str(umb_path),
                "--seed-rays-npz", str(rays_npz),
                "--batch-size", str(args.batch_size),
                "--gpus", str(args.gpus),
            ]
            if args.column_step > 0:
                cmd += [
                    "--column-step", str(args.column_step),
                    "--max-level", str(args.max_level),
                    "--output-downsample", str(args.output_downsample),
                ]
            else:
                cmd.append("--spiral-supervision-only")
            subprocess.run(cmd, check=True)

        print(f"=== {s}: Solving continuous WindingField (--spiral-sense auto) ===", flush=True)
        store = _load_any_winding_store(wi_dir)
        umb = load_umbilicus(umb_path)
        res = solve_winding_field(store, umb, FieldConfig(s_theta="auto", num_threads=32))
        finite_curl = res.field.curl_defect[np.isfinite(res.field.curl_defect)]
        curl_rms = float(np.sqrt(np.mean(finite_curl ** 2))) if len(finite_curl) else None
        res.stats["curl_rms"] = curl_rms
        res.stats["curl_finite_voxels"] = int(len(finite_curl))
        res.field.save(s_out / "winding_field.npz")
        save_winding_store(s_out / "purified_winding_inference", res.purified_store, num_shards=max(1, len(store.shard_names)))
        same_cols, rel_cols = generate_vc3d_constraints(res.field, umb)
        export_point_collections(s_out / "windsync_same_windings.json", same_cols)
        export_point_collections(s_out / "windsync_relative_windings.json", rel_cols)
        (s_out / "solve_stats.json").write_text(json.dumps(res.stats, indent=2) + "\n")

        print(f"=== {s}: Exporting VC3D OME-Zarr v2 pyramid ===", flush=True)
        zarr_meta = export_vc3d_ome_zarr(
            res.field, umb, s_out / "winding_field_vc3d.ome.zarr",
            full_shape_zyx=vol_shape, levels=(2, 3, 4, 5), compression="zstd",
            z_band=zb, write_defect_zarr=s_out / "defect_atlas.zarr",
        )

        seg_eval = _evaluate_segments(sdir / "segments", res.field, umb, store, zb)
        ray_split_eval = _evaluate_ray_split(store, umb)

        # Save XY mid-slice CT + WindSync grid snapshot for clean visualization
        import zarr

        z_mid = int(0.5 * (zb[0] + zb[1]))
        vol0 = zarr.open(str(sdir / "vol.zarr/0"), mode="r")
        ct_mid = np.asarray(vol0[z_mid], dtype=np.uint8)
        # Downsample 4x to keep figure data tiny (~1800x1800) while preserving exact grid coords
        ds = 4
        ct_ds = ct_mid[::ds, ::ds]
        yy = np.arange(0, vol_shape[1], ds, dtype=np.float64)
        xx = np.arange(0, vol_shape[2], ds, dtype=np.float64)
        Yg, Xg = np.meshgrid(yy, xx, indexing="ij")
        pts = np.column_stack([np.full(Yg.size, float(z_mid)), Yg.ravel(), Xg.ravel()])
        wtot, _, _ = res.field.evaluate(pts, umb)
        cdef, _ = res.field.evaluate_defect(pts)
        np.savez_compressed(
            s_out / "xy_mid_snapshot.npz",
            ct_ds=ct_ds,
            w_total=wtot.reshape(Yg.shape).astype(np.float32),
            curl_defect=cdef.reshape(Yg.shape).astype(np.float32),
            z_mid=np.int64(z_mid),
            ds=np.int64(ds),
        )

        results[s] = {
            "vol_shape_zyx": list(vol_shape),
            "z_band": list(zb),
            "solve_stats": res.stats,
            "detected_chirality": "CW (s_theta=-1)" if res.field.s_theta < 0 else ("ACW (s_theta=+1)" if res.field.s_theta > 0 else "None"),
            "segment_eval": seg_eval,
            "heldout_ray_split_eval": ray_split_eval,
            "vc3d_zarr": zarr_meta,
            "wall_seconds": float(time.perf_counter() - s_t0),
        }
        _write_json_atomic(done_json, results[s])
        curl_str = f"{curl_rms:.4f}" if curl_rms is not None else "None"
        print(f"=== {s} DONE: sense={res.field.s_theta}, curl_rms={curl_str}, seg={seg_eval} ===", flush=True)

    _write_json_atomic(out_dir / "multiscroll_eval.json", results)
    print("ALL_MULTISCROLL_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
