#!/usr/bin/env python3
"""Render continuous Spiral-fit papyrus surfaces, score ink readability with ScrollPrize's
Dataset001_Ink ensemble (get_ink_metrics.py), and extract paired CT XY cross-sections.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any

# Avoid ROCm container apex -> aiter JIT crash when timm probes optional apex
sys.modules.setdefault("apex", None)

import numpy as np
from PIL import Image
from scipy.interpolate import PchipInterpolator
import torch

_SCRIPTS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPTS_DIR.parent
for _p in (str(_REPO_ROOT), str(_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.eval_spiral_checkpoint import _import_spiral_fitting
from scripts.render_ct_comparisons import (
    ZarrVolumeSlabReader,
    load_spiral_model,
    spiral_points_to_slice,
    verify_theta_order,
)
from vesuvius_windsync.io import load_umbilicus

Image.MAX_IMAGE_PIXELS = None


def _save_tifxyz(out_dir: Path, pts_zyx: np.ndarray, valid_mask: np.ndarray, *, scale_vox: float) -> None:
    """Write a standard tifxyz surface directory (x.tif, y.tif, z.tif, meta.json)."""
    import tifffile

    out_dir.mkdir(parents=True, exist_ok=True)
    # Note: tifxyz stores x, y, z float32 arrays with NaN for invalid vertices and scale = 1/vox_per_cell
    inv = ~valid_mask
    for axis, fname in ((2, "x.tif"), (1, "y.tif"), (0, "z.tif")):
        arr = pts_zyx[..., axis].astype(np.float32, copy=True)
        arr[inv] = np.nan
        tifffile.imwrite(str(out_dir / fname), arr)
    fin = pts_zyx[valid_mask]
    bbox = (
        [[float(fin[:, 2].min()), float(fin[:, 1].min()), float(fin[:, 0].min())],
         [float(fin[:, 2].max()), float(fin[:, 1].max()), float(fin[:, 0].max())]]
        if len(fin)
        else [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    )
    meta = {
        "format": "tifxyz",
        "uuid": out_dir.name,
        "scale": [1.0 / float(scale_vox), 1.0 / float(scale_vox)],
        "bbox": bbox,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")


def _prepare_winding_arc(
    model: Any,
    *,
    winding: int,
    z_mid: float,
    arc_step_vox: float,
    device: torch.device,
) -> np.ndarray | None:
    """Compute uniform arc-length ``(y, x)`` radial offsets for one winding turn."""
    # Measure all 512 intervals through the next winding's start. Only the
    # output samples exclude that endpoint, so adjacent strips share no pixel.
    theta_coarse = np.linspace(0.0, 2.0 * np.pi, 513)
    r_mid = np.clip((float(winding) + theta_coarse / (2.0 * np.pi)) * model.dr_per_winding, 0.0, None)
    if model.theta_yx_order == "sin_cos":
        yx_c = np.stack([np.sin(theta_coarse), np.cos(theta_coarse)], axis=-1) * r_mid[:, None]
    else:
        yx_c = np.stack([np.cos(theta_coarse), np.sin(theta_coarse)], axis=-1) * r_mid[:, None]
    sp_coarse = np.column_stack([np.full_like(theta_coarse, z_mid), yx_c])
    pts_coarse = spiral_points_to_slice(model, sp_coarse, device)
    diffs = np.linalg.norm(np.diff(pts_coarse, axis=0), axis=1)
    cum_arc = np.concatenate([[0.0], np.cumsum(diffs)])
    total_arc = float(cum_arc[-1])
    if total_arc < 2.0 * arc_step_vox:
        return None

    n_arc = max(16, int(round(total_arc / arc_step_vox)))
    arc_targets = np.linspace(0.0, total_arc, n_arc, endpoint=False)
    # Smooth the inverse arc map without overshooting its angle bounds.
    # Coincident transformed nodes violate PCHIP's strict ordering requirement.
    if np.all(np.diff(cum_arc) > 0):
        theta_u = PchipInterpolator(cum_arc, theta_coarse)(arc_targets)
    else:
        theta_u = np.interp(arc_targets, cum_arc, theta_coarse)
    r_u = np.clip((float(winding) + theta_u / (2.0 * np.pi)) * model.dr_per_winding, 0.0, None)
    if model.theta_yx_order == "sin_cos":
        return np.stack([np.sin(theta_u), np.cos(theta_u)], axis=-1) * r_u[:, None]
    return np.stack([np.cos(theta_u), np.sin(theta_u)], axis=-1) * r_u[:, None]


def _sample_single_winding_strip(
    model: Any,
    reader: ZarrVolumeSlabReader,
    *,
    winding: int,
    z_values_l0: np.ndarray,
    arc_step_vox: float,
    coord_scale: float,
    normal_offsets_vox: tuple[float, ...],
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Unroll one full winding turn isometrically at uniform arc length ``arc_step_vox``.

    ``coord_scale`` maps model/checkpoint coordinates (L2 for Paris4/0332) into ``reader``
    voxel coordinates (e.g. ``0.5`` when sampling L3 from an L2 checkpoint, ``1.0`` for L2).
    Returns ``(intensity_u8_strip, mid_zyx_model_coords)`` of shapes ``(nz, n_arc)`` and ``(nz, n_arc, 3)``.
    """
    z_mid = float(0.5 * (z_values_l0[0] + z_values_l0[-1]))
    yx_u = _prepare_winding_arc(
        model, winding=winding, z_mid=z_mid, arc_step_vox=arc_step_vox, device=device,
    )
    if yx_u is None:
        return np.zeros((len(z_values_l0), 0), dtype=np.float32), np.zeros((len(z_values_l0), 0, 3), dtype=np.float32)

    nz = len(z_values_l0)
    n_arc = len(yx_u)
    sp_grid = np.empty((nz, n_arc, 3), dtype=np.float64)
    sp_grid[..., 0] = z_values_l0[:, None]
    sp_grid[..., 1] = yx_u[None, :, 0]
    sp_grid[..., 2] = yx_u[None, :, 1]
    pts_surf = spiral_points_to_slice(model, sp_grid.reshape(-1, 3), device).reshape(nz, n_arc, 3)

    tz = np.gradient(pts_surf, axis=0)
    ta = np.gradient(pts_surf, axis=1)
    nrm = np.cross(tz, ta)
    nrm_len = np.linalg.norm(nrm, axis=-1, keepdims=True)
    nrm = np.where(nrm_len > 1e-8, nrm / np.maximum(nrm_len, 1e-8), 0.0)

    comp = None
    for off in normal_offsets_vox:
        sample_zyx = (pts_surf + off * nrm) * float(coord_scale)
        vals = reader.sample_trilinear(sample_zyx.reshape(-1, 3)).reshape(nz, n_arc)
        comp = vals if comp is None else np.maximum(comp, vals)
    return comp.astype(np.float32), pts_surf.astype(np.float32)


def _project_arc_pixels(reader, points, tangent, normal, offsets, scale, samples):
    """Average depth maxima at subpixel midpoints along the local arc tangent."""
    if samples not in (1, 2, 3):
        raise ValueError("arc samples must be 1, 2 or 3")
    result = None
    for i in range(samples):
        fraction = (i + 0.5) / samples - 0.5
        center = points if fraction == 0 else points + fraction * tangent
        peak = None
        for off in offsets:
            coords = (center + off * normal) * float(scale)
            vals = reader.sample_trilinear(coords.reshape(-1, 3)).reshape(points.shape[:2])
            peak = vals if peak is None else np.maximum(peak, vals)
        result = peak if result is None else result + peak
    return result if samples == 1 else result / samples


def _sample_winding_band_zslab(
    model: Any,
    reader: ZarrVolumeSlabReader,
    *,
    windings: range | list[int] | tuple[int, ...],
    z_values_l0: np.ndarray,
    arc_step_vox: float,
    coord_scale: float,
    normal_offsets_vox: tuple[float, ...],
    device: torch.device,
    z_slab_rows: int = 128,
    return_pts: bool = False,
    arc_samples: int = 1,
) -> tuple[list[np.ndarray], list[np.ndarray], dict[int, int]]:
    """Sample multiple windings in Z-localized slabs to keep Zarr chunks resident in cache."""
    nz = len(z_values_l0)
    z_mid = float(0.5 * (z_values_l0[0] + z_values_l0[-1]))
    active: list[tuple[int, np.ndarray]] = []
    strip_widths: dict[int, int] = {}
    for w in windings:
        yx_u = _prepare_winding_arc(
            model, winding=int(w), z_mid=z_mid, arc_step_vox=arc_step_vox, device=device,
        )
        if yx_u is not None:
            active.append((int(w), yx_u))
            strip_widths[int(w)] = int(len(yx_u))

    if not active or nz == 0:
        return [], [], strip_widths

    comps = [np.zeros((nz, len(yx_u)), dtype=np.float32) for _, yx_u in active]
    pts_list = [np.zeros((nz, len(yx_u), 3), dtype=np.float32) for _, yx_u in active] if return_pts else []

    step_rows = max(1, int(z_slab_rows))
    for z0 in range(0, nz, step_rows):
        z1 = min(nz, z0 + step_rows)
        hz0 = max(0, z0 - 1)
        hz1 = min(nz, z1 + 1)
        z_halo = z_values_l0[hz0:hz1]
        s_lo, s_hi = z0 - hz0, z1 - hz0
        for idx, (_w, yx_u) in enumerate(active):
            n_arc = len(yx_u)
            sp_grid = np.empty((len(z_halo), n_arc, 3), dtype=np.float64)
            sp_grid[..., 0] = z_halo[:, None]
            sp_grid[..., 1] = yx_u[None, :, 0]
            sp_grid[..., 2] = yx_u[None, :, 1]
            pts_halo = spiral_points_to_slice(model, sp_grid.reshape(-1, 3), device).reshape(len(z_halo), n_arc, 3)

            tz = np.gradient(pts_halo, axis=0)[s_lo:s_hi]
            ta = np.gradient(pts_halo, axis=1)[s_lo:s_hi]
            pts_slab = pts_halo[s_lo:s_hi]
            nrm = np.cross(tz, ta)
            nrm_len = np.linalg.norm(nrm, axis=-1, keepdims=True)
            nrm = np.where(nrm_len > 1e-8, nrm / np.maximum(nrm_len, 1e-8), 0.0)

            comps[idx][z0:z1] = _project_arc_pixels(
                reader, pts_slab, ta, nrm, normal_offsets_vox, coord_scale, arc_samples,
            )
            if return_pts:
                pts_list[idx][z0:z1] = pts_slab.astype(np.float32)

    return comps, pts_list, strip_widths


def _scale_to_u8_p95(comp: np.ndarray) -> np.ndarray:
    nz_vals = comp[comp > 0]
    p95 = float(np.percentile(nz_vals, 95)) if len(nz_vals) else 1.0
    p95 = max(p95, 1.0)
    return np.clip(np.rint(np.clip(comp / p95, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Flatten, render, and ink-score Spiral checkpoints cleanly.")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--arm-label", required=True)
    ap.add_argument("--umbilicus", required=True)
    ap.add_argument("--ct-l3-zarr", required=True, help="Full-band CT Zarr array dir (e.g. L3 19.2um for Paris4 or L2 9.6um for 0332).")
    ap.add_argument("--ct-l3-voxel-um", type=float, default=19.2)
    ap.add_argument("--ct-l3-coord-scale", type=float, default=0.5, help="Scale from checkpoint ZYX to --ct-l3-zarr voxels (0.5 for Paris4 L3, 1.0 for L2).")
    ap.add_argument("--ct-l2-zarr", default=None, help="Optional 9.6um CT Zarr array dir for high-res papyrus fiber crop.")
    ap.add_argument("--ct-l2-voxel-um", type=float, default=9.6)
    ap.add_argument("--spiral-fitting-dir", required=True)
    ap.add_argument("--ink-model-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--windings", default="20:42", help="Inclusive range first:last of windings to unroll cleanly.")
    ap.add_argument("--z-range", nargs=2, type=float, default=None, help="Override z range in checkpoint space.")
    ap.add_argument("--hr-windings", default="26:32", help="Subset of windings to render at 9.6um fiber resolution.")
    ap.add_argument("--hr-z-range", nargs=2, type=float, default=[10752.0, 13824.0])
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--tile-width", type=int, default=16384)
    ap.add_argument("--skip-ink", action="store_true")
    ap.add_argument("--skip-if-done", action="store_true", help="Skip when summary JSON (and ink metrics unless --skip-ink) already exist.")
    ap.add_argument("--reuse-renders", action="store_true", help="Reuse existing 32um strip/9.6um crops on disk when complete and run only missing stages.")
    ap.add_argument("--arc-samples", type=int, choices=(1, 2, 3), default=1,
                    help="Experimental horizontal samples per 32um pixel. Use a fresh output directory.")
    args = ap.parse_args(argv)
    if args.arc_samples > 1:
        target = Path(args.out_dir)
        if args.reuse_renders or args.skip_if_done or (target.exists() and any(target.iterdir())):
            ap.error("arc supersampling requires a fresh output directory without reuse or skip flags")

    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.skip_if_done and (out_dir / "surface_ink_summary.json").is_file() and (
        args.skip_ink or (out_dir / "ink_metrics" / "metrics.json").is_file()
    ):
        print(f"[{args.arm_label}] SKIP existing {out_dir}", flush=True)
        return 0
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    sf = _import_spiral_fitting(Path(args.spiral_fitting_dir))
    model = load_spiral_model(sf, args.ckpt, label=args.arm_label, umbilicus_path=args.umbilicus, device=dev)
    reader_strip = ZarrVolumeSlabReader(args.ct_l3_zarr, max_cached_chunks=4096)

    z0_m, z1_m = (float(args.z_range[0]), float(args.z_range[1])) if args.z_range else (model.z_begin, model.z_end)
    # Probe theta order cleanly inside z range
    umb_fn = load_umbilicus(args.umbilicus)
    z_probe = 0.5 * (z0_m + z1_m)
    try:
        uyx = umb_fn(z_probe)
        uy, ux = float(uyx[0]), float(uyx[1])
    except Exception:
        uy, ux = float(reader_strip.shape[1] / (2.0 * args.ct_l3_coord_scale)), float(reader_strip.shape[2] / (2.0 * args.ct_l3_coord_scale))
    probe = np.array([[z_probe, uy + 200.0, ux], [z_probe, uy, ux + 200.0], [z_probe, uy - 200.0, ux]], dtype=np.float64)
    order, _ = verify_theta_order(model, probe, dev)
    object.__setattr__(model, "theta_yx_order", order)

    w_lo, w_hi = (int(v) for v in args.windings.split(":"))
    ink_dir = out_dir / "ink"
    ink_dir.mkdir(parents=True, exist_ok=True)
    stem = f"w{w_lo:03d}-{w_hi:03d}_flat"
    hw0, hw1 = (int(v) for v in args.hr_windings.split(":"))
    hr_tifxyz_dir = out_dir / f"w{hw0:03d}-{hw1:03d}_9_6um.tifxyz"
    need_hr = bool(args.ct_l2_zarr and Path(args.ct_l2_zarr).is_dir())
    existing_tiles = sorted(ink_dir.glob(f"{stem}*.jpg"))
    hr_ready = (not need_hr) or (
        (out_dir / "papyrus_9_6um_crop.png").is_file()
        and (hr_tifxyz_dir / "meta.json").is_file()
        and (hr_tifxyz_dir / "x.tif").is_file()
    )

    if args.reuse_renders and existing_tiles and (out_dir / "strip_32um_preview.png").is_file() and hr_ready:
        w_px = 0
        h_px = 0
        for tpath in existing_tiles:
            with Image.open(tpath) as im:
                tw, th = im.size
            w_px += int(tw)
            h_px = max(h_px, int(th))
        surface_area_cm2 = float(h_px * w_px) * (32e-4 ** 2)
        summary: dict[str, Any] = {
            "arm_label": args.arm_label,
            "windings": [w_lo, w_hi],
            "z_range": [z0_m, z1_m],
            "pixel_size_um": 32.0,
            "strip_shape_hw": [int(h_px), int(w_px)],
            "surface_area_cm2": surface_area_cm2,
            "dr_per_winding_vx": float(model.dr_per_winding),
            "theta_yx_order": order,
        }
        if need_hr:
            with Image.open(out_dir / "papyrus_9_6um_crop.png") as him:
                hw_w, hw_h = him.size
            summary["hr_crop_shape_hw"] = [int(hw_h), int(hw_w)]
            summary["hr_tifxyz_dir"] = str(hr_tifxyz_dir)
        print(f"[{args.arm_label}] REUSE renders {h_px}x{w_px} -> {out_dir}", flush=True)
    else:
        target_px_um = 32.0
        model_vx_um = float(args.ct_l3_voxel_um) * float(args.ct_l3_coord_scale)
        step_model_vx = target_px_um / model_vx_um
        z_vals_32 = np.arange(z0_m + step_model_vx, z1_m - step_model_vx, step_model_vx, dtype=np.float64)
        norm_offs = (-4.0, -2.0, 0.0, 2.0, 4.0)

        comps, _, _ = _sample_winding_band_zslab(
            model,
            reader_strip,
            windings=range(w_lo, w_hi + 1),
            z_values_l0=z_vals_32,
            arc_step_vox=step_model_vx,
            coord_scale=args.ct_l3_coord_scale,
            normal_offsets_vox=norm_offs,
            device=dev,
            z_slab_rows=128,
            return_pts=False,
            arc_samples=args.arc_samples,
        )

        full_comp = np.concatenate(comps, axis=1)
        strip_u8 = _scale_to_u8_p95(full_comp)
        h_px, w_px = strip_u8.shape
        tile_w = int(args.tile_width)
        if w_px <= tile_w:
            Image.fromarray(strip_u8).save(str(ink_dir / f"{stem}.jpg"), quality=95)
        else:
            for idx, x0 in enumerate(range(0, w_px, tile_w)):
                tile = strip_u8[:, x0 : min(w_px, x0 + tile_w)]
                Image.fromarray(tile).save(str(ink_dir / f"{stem}.{idx:03d}.jpg"), quality=95)

        prev_w = min(4096, w_px)
        prev_h = max(64, int(round(h_px * (prev_w / max(w_px, 1)))))
        Image.fromarray(strip_u8).resize((prev_w, prev_h), Image.BILINEAR).save(str(out_dir / "strip_32um_preview.png"))

        surface_area_cm2 = float(h_px * w_px) * (32e-4 ** 2)
        summary = {
            "arm_label": args.arm_label,
            "windings": [w_lo, w_hi],
            "z_range": [z0_m, z1_m],
            "pixel_size_um": 32.0,
            "strip_shape_hw": [int(h_px), int(w_px)],
            "surface_area_cm2": surface_area_cm2,
            "dr_per_winding_vx": float(model.dr_per_winding),
            "theta_yx_order": order,
        }

        if need_hr:
            reader_hr = ZarrVolumeSlabReader(args.ct_l2_zarr, max_cached_chunks=4096)
            hz0, hz1 = float(args.hr_z_range[0]), float(args.hr_z_range[1])
            hr_step = 1.0
            z_hr = np.arange(max(z0_m, hz0), min(z1_m, hz1), hr_step, dtype=np.float64)
            hr_comps, hr_pts, _ = _sample_winding_band_zslab(
                model,
                reader_hr,
                windings=range(hw0, hw1 + 1),
                z_values_l0=z_hr,
                arc_step_vox=hr_step,
                coord_scale=1.0,
                normal_offsets_vox=(-2.0, -1.0, 0.0, 1.0, 2.0),
                device=dev,
                z_slab_rows=128,
                return_pts=True,
            )
            if hr_comps:
                hr_full = np.concatenate(hr_comps, axis=1)
                hr_pts_cat = np.concatenate(hr_pts, axis=1)
                hr_u8 = _scale_to_u8_p95(hr_full)
                Image.fromarray(hr_u8).save(str(out_dir / "papyrus_9_6um_crop.png"))
                valid_hr = np.isfinite(hr_pts_cat).all(axis=-1)
                _save_tifxyz(hr_tifxyz_dir, hr_pts_cat, valid_hr, scale_vox=hr_step)
                summary["hr_crop_shape_hw"] = list(hr_u8.shape)
                summary["hr_tifxyz_dir"] = str(hr_tifxyz_dir)

    if args.arc_samples > 1:
        summary["arc_samples_32um"] = args.arc_samples

    # Run upstream Dataset001_Ink ensemble scoring
    if not args.skip_ink:
        ink_out = out_dir / "ink_metrics"
        cmd = [
            sys.executable,
            str(Path(args.spiral_fitting_dir) / "get_ink_metrics.py"),
            str(ink_dir),
            "--model", str(args.ink_model_dir),
            "--output", str(ink_out),
            "--pixel-size-um", "32",
            "--gpus", str(args.gpu),
        ]
        with tempfile.TemporaryDirectory(prefix="windsync_apex_guard_") as guard_dir:
            (Path(guard_dir) / "apex.py").write_text(
                'raise ImportError("Disabled apex in ROCm container to bypass aiter JIT build")\n'
            )
            (Path(guard_dir) / "sitecustomize.py").write_text(
                "try:\n"
                "    import torch\n"
                "    torch.backends.cudnn.benchmark = False\n"
                "    type(torch.backends.cudnn).benchmark = property(lambda s: False, lambda s, v: None)\n"
                "except Exception:\n"
                "    pass\n"
            )
            sub_env = os.environ.copy()
            prev_pp = sub_env.get("PYTHONPATH", "")
            sub_env["PYTHONPATH"] = f"{guard_dir}{os.pathsep}{prev_pp}" if prev_pp else guard_dir
            sub_env.setdefault("MIOPEN_FIND_MODE", "FAST")
            sub_env.setdefault("MIOPEN_FIND_ENFORCE", "NONE")
            subprocess.run(cmd, env=sub_env, check=True)
        m_json = json.loads((ink_out / "metrics.json").read_text())
        summary["ink_metrics"] = m_json["summary"]
        if m_json.get("strips"):
            st0 = m_json["strips"][0]
            summary["ink_detail_metrics"] = {
                k: st0[k]
                for k in (
                    "fg_pixels", "total_pixels", "fg_fraction", "fg_area_cm2",
                    "line_score", "line_median_pitch_px", "line_gap_count", "line_pitches_found",
                    "col_score", "col_width_conformity", "col_gap_contrast",
                    "col_count", "col_median_width_px",
                )
                if k in st0
            }

    summary["elapsed_seconds"] = float(time.perf_counter() - t0)
    (out_dir / "surface_ink_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[{args.arm_label}] DONE in {summary['elapsed_seconds']:.1f}s -> {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
