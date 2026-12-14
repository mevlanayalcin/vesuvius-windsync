"""Evaluate a fitted ScrollPrize/villa fit_spiral.py checkpoint against held-out PHercParis4 human benchmarks."""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
from PIL import Image
import torch


def _import_spiral_fitting(spiral_dir: Path):
    sdir = str(spiral_dir.resolve())
    if sdir not in sys.path:
        sys.path.insert(0, sdir)
    from checkpoint_io import load_checkpoint_cpu  # type: ignore
    from flatten_spiral_checkpoint import _build_model  # type: ignore
    from sample_spiral import get_theta_and_radii, unwrap_shifted_radii  # type: ignore
    from satisfaction_metrics import (  # type: ignore
        PATCH_EVALUATION_CHUNK_SIZE,
        _ListPatchAtlas,
        evaluate_patch_satisfaction_packed,
    )
    from tifxyz import Patch  # type: ignore

    return {
        "load_checkpoint_cpu": load_checkpoint_cpu,
        "_build_model": _build_model,
        "get_theta_and_radii": get_theta_and_radii,
        "unwrap_shifted_radii": unwrap_shifted_radii,
        "evaluate_patch_satisfaction_packed": evaluate_patch_satisfaction_packed,
        "_ListPatchAtlas": _ListPatchAtlas,
        "Patch": Patch,
        "chunk_size": PATCH_EVALUATION_CHUNK_SIZE,
    }


@torch.inference_mode()
def _forward_points(transform, pts_zyx: np.ndarray, device: torch.device, batch_size: int = 32768) -> torch.Tensor:
    if len(pts_zyx) == 0:
        return torch.empty((0, 3), dtype=torch.float32, device=device)
    t_in = torch.from_numpy(np.asarray(pts_zyx, dtype=np.float32))
    outs = []
    for i in range(0, len(t_in), batch_size):
        chunk = t_in[i : i + batch_size].to(device=device)
        outs.append(transform(chunk))
    return torch.cat(outs, dim=0)


@torch.inference_mode()
def _predict_pair_dw(
    sf: dict[str, Any],
    transform,
    dr_per_winding: torch.Tensor,
    p1_zyx: np.ndarray,
    p2_zyx: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    if len(p1_zyx) == 0:
        return np.empty((0,), dtype=np.float64)
    s1 = _forward_points(transform, p1_zyx, device)
    s2 = _forward_points(transform, p2_zyx, device)
    sp = torch.stack([s1, s2], dim=1)  # (N, 2, 3)
    theta, _rad, shifted = sf["get_theta_and_radii"](sp[..., 1:], dr_per_winding)
    unwrapped, _adj = sf["unwrap_shifted_radii"](theta, shifted, dr_per_winding, dim=-1)
    pred = (unwrapped[:, 1] - unwrapped[:, 0]) / dr_per_winding
    return pred.detach().cpu().numpy().astype(np.float64)


def _eval_relative_windings(
    sf: dict[str, Any],
    transform,
    dr: torch.Tensor,
    data_dir: Path,
    z_begin: float,
    z_end: float,
    device: torch.device,
) -> dict[str, Any]:
    cols = json.loads((data_dir / "relative_windings.json").read_text())["collections"]
    p1_l, p2_l, gt_l = [], [], []
    total_pairs = 0
    for c in cols.values():
        items = []
        for pt in c["points"].values():
            x, y, z = pt["p"]
            items.append((np.array([z, y, x], dtype=np.float64), float(pt["wind_a"])))
        total_pairs += len(items) * (len(items) - 1) // 2
        for i in range(len(items)):
            pi, wi = items[i]
            if not (z_begin <= pi[0] < z_end):
                continue
            for j in range(i + 1, len(items)):
                pj, wj = items[j]
                if not (z_begin <= pj[0] < z_end):
                    continue
                p1_l.append(pi)
                p2_l.append(pj)
                gt_l.append(wj - wi)

    if not p1_l:
        return {"total_human_pairs": total_pairs, "evaluated_pairs": 0}

    p1 = np.asarray(p1_l, dtype=np.float64)
    p2 = np.asarray(p2_l, dtype=np.float64)
    gt = np.asarray(gt_l, dtype=np.float64)
    pred = _predict_pair_dw(sf, transform, dr, p1, p2, device)
    finite = np.isfinite(pred)
    gt_f, pred_f = gt[finite], pred[finite]
    pr_r = np.round(pred_f)
    ae = np.abs(pred_f - gt_f)

    def _bin_stats(mask: np.ndarray) -> dict[str, Any]:
        if not np.any(mask):
            return {"pairs": 0}
        return {
            "pairs": int(mask.sum()),
            "mae_cont": float(np.mean(ae[mask])),
            "median_ae": float(np.median(ae[mask])),
            "exact_round_acc": float(np.mean(np.abs(pr_r[mask] - gt_f[mask]) < 0.5)),
            "within_1_acc": float(np.mean(np.abs(pr_r[mask] - gt_f[mask]) <= 1.5)),
        }

    abs_gt = np.abs(gt_f)
    by_dw = {
        bname: _bin_stats((abs_gt >= lo) & (abs_gt < hi))
        for bname, lo, hi in (("1_to_2", 0.5, 2.5), ("3_to_5", 2.5, 5.5), ("6_to_15", 5.5, 15.5), ("gt_15", 15.5, 1e9))
    }
    return {
        "total_human_pairs": int(total_pairs),
        "evaluated_pairs": int(len(gt_f)),
        "roi_coverage": float(len(gt_f) / max(total_pairs, 1)),
        "mae_cont": float(np.mean(ae)),
        "median_ae": float(np.median(ae)),
        "rmse_cont": float(np.sqrt(np.mean((pred_f - gt_f) ** 2))),
        "exact_round_acc": float(np.mean(np.abs(pr_r - gt_f) < 0.5)),
        "within_1_acc": float(np.mean(np.abs(pr_r - gt_f) <= 1.5)),
        "pearson_r": float(np.corrcoef(gt_f, pred_f)[0, 1]) if len(gt_f) >= 3 else 0.0,
        "slope": float(np.dot(gt_f, pred_f) / max(float(np.dot(gt_f, gt_f)), 1e-12)),
        "by_delta_w": by_dw,
    }


def _eval_abs_winding(
    sf: dict[str, Any],
    transform,
    dr: torch.Tensor,
    data_dir: Path,
    z_begin: float,
    z_end: float,
    device: torch.device,
) -> dict[str, Any]:
    cols = json.loads((data_dir / "abs_winding.json").read_text())["collections"]
    pts_l, gt_l = [], []
    total_pts = 0
    for c in cols.values():
        for pt in c["points"].values():
            total_pts += 1
            x, y, z = pt["p"]
            if z_begin <= z < z_end:
                pts_l.append([z, y, x])
                gt_l.append(float(pt["wind_a"]))
    if not pts_l:
        return {"total_points": total_pts, "evaluated_points": 0}
    pts = np.asarray(pts_l, dtype=np.float64)
    gt = np.asarray(gt_l, dtype=np.float64)
    sp = _forward_points(transform, pts, device)
    _theta, radius, _shifted = sf["get_theta_and_radii"](sp[..., 1:], dr)
    pred = (radius / dr).detach().cpu().numpy().astype(np.float64)
    ok = np.isfinite(pred)
    gt_f, pred_f = gt[ok], pred[ok]
    shift = float(np.median(gt_f - pred_f))
    aligned = pred_f + shift
    ae = np.abs(aligned - gt_f)
    return {
        "total_points": int(total_pts),
        "evaluated_points": int(len(gt_f)),
        "roi_coverage": float(len(gt_f) / max(total_pts, 1)),
        "mae_cont": float(np.mean(ae)),
        "median_ae": float(np.median(ae)),
        "max_err": float(np.max(ae)),
        "exact_round_acc": float(np.mean(np.abs(np.round(aligned) - gt_f) < 0.5)),
        "within_1_acc": float(np.mean(np.abs(np.round(aligned) - gt_f) <= 1.5)),
        "pearson_r": float(np.corrcoef(gt_f, pred_f)[0, 1]) if len(gt_f) >= 3 else 0.0,
        "slope": float(np.polyfit(gt_f, aligned, 1)[0]) if len(gt_f) >= 2 else 0.0,
        "global_offset": shift,
    }


def _eval_same_windings(
    sf: dict[str, Any],
    transform,
    dr: torch.Tensor,
    data_dir: Path,
    z_begin: float,
    z_end: float,
    device: torch.device,
) -> dict[str, Any]:
    cols = json.loads((data_dir / "same_windings.json").read_text())["collections"]
    p1_l, p2_l = [], []
    col_count = 0
    for c in cols.values():
        pts = []
        for pt in c["points"].values():
            x, y, z = pt["p"]
            if z_begin <= z < z_end:
                pts.append([z, y, x])
        if len(pts) < 2:
            continue
        col_count += 1
        # Adjacent + endpoint pairs (and all pairs if small) for exact coverage without quadratic blowup
        arr = np.asarray(pts, dtype=np.float64)
        for i in range(len(arr)):
            for j in range(i + 1, len(arr)):
                p1_l.append(arr[i])
                p2_l.append(arr[j])
    if not p1_l:
        return {"covered_collections": 0, "evaluated_pairs": 0}
    p1 = np.asarray(p1_l, dtype=np.float64)
    p2 = np.asarray(p2_l, dtype=np.float64)
    dw = np.abs(_predict_pair_dw(sf, transform, dr, p1, p2, device))
    dw = dw[np.isfinite(dw)]
    return {
        "covered_collections": int(col_count),
        "evaluated_pairs": int(len(dw)),
        "mean_abs_dw": float(np.mean(dw)),
        "median_abs_dw": float(np.median(dw)),
        "p95_abs_dw": float(np.percentile(dw, 95)),
        "within_0_5_frac": float(np.mean(dw < 0.5)),
        "within_1_0_frac": float(np.mean(dw < 1.0)),
    }


@torch.inference_mode()
def _eval_eval_fibers(
    sf: dict[str, Any],
    transform,
    dr: torch.Tensor,
    data_dir: Path,
    z_begin: float,
    z_end: float,
    device: torch.device,
) -> dict[str, Any]:
    fib_dir = data_dir / "eval_fibers"
    if not fib_dir.is_dir():
        return {"available": False}
    files = sorted(glob.glob(str(fib_dir / "*.json")))
    stds, drifts_1k, jump_free = [], [], []
    total_jumps = 0
    total_len_k = 0.0
    for ff in files:
        fd = json.loads(Path(ff).read_text())
        lp = fd.get("line_points", [])
        if len(lp) < 25:
            continue
        pts = np.asarray(lp[::25], dtype=np.float64) * 0.25
        zyx = pts[:, [2, 1, 0]]
        mask = (zyx[:, 0] >= z_begin) & (zyx[:, 0] < z_end)
        if mask.sum() < 5:
            continue
        zyx = zyx[mask]
        sp = _forward_points(transform, zyx, device)
        theta, _r, shifted = sf["get_theta_and_radii"](sp[..., 1:], dr)
        unw, _ = sf["unwrap_shifted_radii"](theta, shifted, dr, dim=0)
        w = (unw / dr).detach().cpu().numpy().astype(np.float64)
        ok = np.isfinite(w)
        if ok.sum() < 5:
            continue
        w = w[ok]
        zyx = zyx[ok]
        ds = float(np.sum(np.linalg.norm(np.diff(zyx, axis=0), axis=1)))
        if ds <= 200.0:
            continue
        diffs = np.abs(np.diff(w))
        total_jumps += int(np.sum(diffs >= 0.5))
        total_len_k += ds / 1000.0
        jump_free.append(bool(np.all(diffs < 0.5)))
        stds.append(float(np.std(w)))
        drifts_1k.append(abs(float(w[-1] - w[0])) / (ds / 1000.0))

    return {
        "available": True,
        "total_files": int(len(files)),
        "evaluated_fibers": int(len(drifts_1k)),
        "median_within_std": float(np.median(stds)) if stds else None,
        "mean_within_std": float(np.mean(stds)) if stds else None,
        "median_drift_per_1k_voxels": float(np.median(drifts_1k)) if drifts_1k else None,
        "mean_drift_per_1k_voxels": float(np.mean(drifts_1k)) if drifts_1k else None,
        "jump_free_frac": float(np.mean(jump_free)) if jump_free else None,
        "jumps_per_1k_voxels": float(total_jumps / total_len_k) if total_len_k > 0 else None,
    }


def _eval_verified_patches(
    sf: dict[str, Any],
    transform,
    dr: torch.Tensor,
    patches_dir: Path | None,
    z_begin: float,
    z_end: float,
    device: torch.device,
) -> dict[str, Any]:
    if patches_dir is None or not patches_dir.is_dir():
        return {"available": False}
    manifest_file = patches_dir / "patches_manifest.json"
    if manifest_file.is_file():
        names = [e["name"] for e in json.loads(manifest_file.read_text()).get("patches", [])]
        dirs = [patches_dir / n for n in names if (patches_dir / n / "x.tif").is_file()]
    else:
        dirs = sorted(p for p in patches_dir.iterdir() if p.is_dir() and (p / "x.tif").is_file())

    patches = []
    for pdir in dirs:
        meta = json.loads((pdir / "meta.json").read_text())
        x = np.asarray(Image.open(pdir / "x.tif"), dtype=np.float32)
        y = np.asarray(Image.open(pdir / "y.tif"), dtype=np.float32)
        z = np.asarray(Image.open(pdir / "z.tif"), dtype=np.float32)
        zyx = np.stack([z, y, x], axis=-1)
        valid_mask = (zyx[..., 0] != -1) & (zyx[..., 1] != -1) & (zyx[..., 2] != -1) & np.all(np.isfinite(zyx), axis=-1)
        q_ok = valid_mask[:-1, :-1] & valid_mask[1:, :-1] & valid_mask[:-1, 1:] & valid_mask[1:, 1:]
        if not np.any(q_ok):
            continue
        # Quick prefilter: skip patches completely outside [z_begin, z_end)
        z_vals = z[valid_mask]
        if not np.any((z_vals >= z_begin) & (z_vals < z_end)):
            continue
        scale = torch.tensor(meta.get("scale", [20.0, 20.0]), dtype=torch.float32)
        patches.append(sf["Patch"](zyxs=torch.from_numpy(zyx), scale=scale, overlapping_ids=None, winding=None, uuid=pdir.name))

    if not patches:
        return {"available": False}
    atlas = sf["_ListPatchAtlas"](patches, device)
    ev = sf["evaluate_patch_satisfaction_packed"](
        transform, dr, patches, atlas, float(z_begin), float(z_end), include_splicing=True
    )
    out: dict[str, Any] = {
        "available": True,
        "roi_patches": int(len(patches)),
        "total_quad_centers": int(ev.patch_offsets[-1].item()) if len(ev.patch_offsets) else 0,
    }
    for pname, prof in ev.profiles.items():
        tot_area = float(prof.total_areas.sum().item())
        sat_area = float(prof.satisfied_areas.sum().item())
        out[pname] = {
            "satisfied_patches": int(prof.satisfied_patches.sum().item()),
            "satisfied_patch_frac": float(prof.satisfied_patches.float().mean().item()),
            "boundary_satisfied_patches": int(prof.boundary_satisfied_patches.sum().item()),
            "satisfied_area_vx2": sat_area,
            "total_area_vx2": tot_area,
            "satisfied_area_frac": float(sat_area / max(tot_area, 1.0)),
            "satisfied_quad_frac": float(prof.packed_satisfied_quads.float().mean().item())
            if len(prof.packed_satisfied_quads)
            else 0.0,
        }
    return out


def _summarize_history(hist_path: Path | None) -> dict[str, Any] | None:
    if hist_path is None or not hist_path.is_file():
        return None
    rows = [json.loads(line) for line in hist_path.read_text().splitlines() if line.strip()]
    if not rows:
        return None
    last = rows[-1]["metrics"]
    return {
        "num_logged_points": len(rows),
        "last_iteration": rows[-1]["iteration"],
        "final_metrics": {k: float(v) for k, v in last.items() if isinstance(v, (int, float))},
    }


def evaluate_checkpoint(
    ckpt_path: Path,
    *,
    umbilicus_path: Path,
    eval_data_dir: Path,
    spiral_fitting_dir: Path,
    patches_dir: Path | None = None,
    metrics_history: Path | None = None,
    device_str: str = "auto",
) -> dict[str, Any]:
    sf = _import_spiral_fitting(spiral_fitting_dir)
    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)
    ckpt = sf["load_checkpoint_cpu"](str(ckpt_path))
    cfg = ckpt["cfg"]
    model = sf["_build_model"](ckpt, cfg, umbilicus_path, device)
    transform = model.get_slice_to_spiral_transform()
    dr = model.get_dr_per_winding()
    z_begin = float(ckpt["z_begin"])
    z_end = float(ckpt["z_end"])

    return {
        "checkpoint": str(ckpt_path),
        "completed_iterations": int(ckpt.get("completed_iterations", 0)),
        "z_begin": z_begin,
        "z_end": z_end,
        "dr_per_winding": float(dr.detach().cpu().item()),
        "spiral_outward_sense": ckpt.get("spiral_outward_sense"),
        "winding_inference_fingerprint": cfg.get("winding_inference_fingerprint") or ckpt.get("winding_inference_fingerprint"),
        "relative_windings": _eval_relative_windings(sf, transform, dr, eval_data_dir, z_begin, z_end, device),
        "abs_winding": _eval_abs_winding(sf, transform, dr, eval_data_dir, z_begin, z_end, device),
        "same_windings": _eval_same_windings(sf, transform, dr, eval_data_dir, z_begin, z_end, device),
        "eval_fibers": _eval_eval_fibers(sf, transform, dr, eval_data_dir, z_begin, z_end, device),
        "verified_patches": _eval_verified_patches(sf, transform, dr, patches_dir, z_begin, z_end, device),
        "training_history": _summarize_history(metrics_history),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate a fit_spiral.py checkpoint on held-out PHercParis4 benchmarks.")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--umbilicus", required=True)
    ap.add_argument("--eval-data-dir", required=True)
    ap.add_argument("--spiral-fitting-dir", required=True)
    ap.add_argument("--patches-dir", default="")
    ap.add_argument("--metrics-history", default="")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args(argv)

    rep = evaluate_checkpoint(
        Path(args.ckpt),
        umbilicus_path=Path(args.umbilicus),
        eval_data_dir=Path(args.eval_data_dir),
        spiral_fitting_dir=Path(args.spiral_fitting_dir),
        patches_dir=Path(args.patches_dir) if args.patches_dir else None,
        metrics_history=Path(args.metrics_history) if args.metrics_history else None,
        device_str=args.device,
    )
    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=2) + "\n")
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
