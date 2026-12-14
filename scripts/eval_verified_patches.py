"""Evaluate WindingField & raw-vs-purified crossing stores on untouched verified_patches_100226."""
from __future__ import annotations

import argparse
from collections import Counter, deque
import concurrent.futures
import hashlib
import json
from pathlib import Path
import re
from typing import Any
import urllib.request

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from vesuvius_windsync.field import INWARD_RAY_TREND, WindingField
from vesuvius_windsync.graph import compute_ray_geometry
from vesuvius_windsync.io import WindingStoreData, load_umbilicus, load_winding_store

PATCHES_BASE_URL = "https://dl.ash2txt.org/datasets/spiral_datasets/PHercParis4/verified_patches_100226/"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def download_verified_patches(
    out_dir: str | Path,
    *,
    base_url: str = PATCHES_BASE_URL,
    limit: int | None = None,
    workers: int = 8,
) -> Path:
    """Download untouched verified_patches_100226 patches deterministically and write SHA-256 manifest."""
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(base_url, headers={"User-Agent": "vesuvius-windsync"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        html = resp.read().decode("utf-8", "ignore")
    dirs = sorted(
        h.rstrip("/")
        for h in re.findall(r'href="([^"]+)"', html)
        if h.endswith("/") and h != "../" and not h.startswith(("?", "/"))
    )
    if limit is not None and limit < len(dirs):
        sel = np.linspace(0, len(dirs) - 1, int(limit), dtype=int)
        dirs = [dirs[int(i)] for i in sel]

    def _fetch_one(name: str) -> dict[str, Any]:
        pdir = dest / name
        pdir.mkdir(parents=True, exist_ok=True)
        hashes: dict[str, str] = {}
        for fname in ("meta.json", "x.tif", "y.tif", "z.tif"):
            fpath = pdir / fname
            if fpath.is_file() and fpath.stat().st_size > 0:
                hashes[fname] = _sha256_bytes(fpath.read_bytes())
                continue
            url = f"{base_url}{name}/{fname}"
            f_req = urllib.request.Request(url, headers={"User-Agent": "vesuvius-windsync"})
            with urllib.request.urlopen(f_req, timeout=45) as r:
                raw = r.read()
            tmp = fpath.with_suffix(fpath.suffix + ".tmp")
            tmp.write_bytes(raw)
            tmp.replace(fpath)
            hashes[fname] = _sha256_bytes(raw)
        return {"name": name, "files": hashes}

    entries: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
        for item in ex.map(_fetch_one, dirs):
            entries.append(item)

    manifest = {
        "source_url": base_url,
        "count": len(entries),
        "patches": entries,
    }
    (dest / "patches_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return dest


def _load_tifxyz(patch_dir: Path) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    meta = json.loads((patch_dir / "meta.json").read_text())
    x = np.asarray(Image.open(patch_dir / "x.tif"), dtype=np.float64)
    y = np.asarray(Image.open(patch_dir / "y.tif"), dtype=np.float64)
    z = np.asarray(Image.open(patch_dir / "z.tif"), dtype=np.float64)
    zyx = np.stack([z, y, x], axis=-1)
    valid = (
        np.all(np.isfinite(zyx), axis=-1)
        & np.all(zyx != -1.0, axis=-1)
        & np.all(zyx >= 0.0, axis=-1)
    )
    return zyx, valid, meta


def _unwrap_patch_windings(wt_grid: np.ndarray, th_grid: np.ndarray, valid_grid: np.ndarray, s_theta: float) -> np.ndarray:
    """BFS-unwrap azimuthal angles along the 2D valid grid so full/multi-turn patches never suffer +/-pi cuts."""
    h, w = valid_grid.shape
    ok = valid_grid & np.isfinite(wt_grid) & np.isfinite(th_grid)
    if not np.any(ok):
        return np.empty((0,), dtype=np.float64)

    # Pick largest connected component to avoid artificial phase disconnection across -1 seams
    seen = np.zeros((h, w), dtype=bool)
    th_unw = np.full((h, w), np.nan, dtype=np.float64)
    comps: list[np.ndarray] = []
    for r0, c0 in zip(*np.nonzero(ok)):
        if seen[r0, c0]:
            continue
        q: deque[tuple[int, int]] = deque([(int(r0), int(c0))])
        seen[r0, c0] = True
        th_unw[r0, c0] = th_grid[r0, c0]
        comp_vals: list[float] = []
        while q:
            r, c = q.popleft()
            w_val = wt_grid[r, c] + s_theta * (th_unw[r, c] / (2.0 * np.pi))
            comp_vals.append(float(w_val))
            t_cur = th_unw[r, c]
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < h and 0 <= nc < w and ok[nr, nc] and not seen[nr, nc]:
                    seen[nr, nc] = True
                    dth = float(np.arctan2(np.sin(th_grid[nr, nc] - th_grid[r, c]), np.cos(th_grid[nr, nc] - th_grid[r, c])))
                    th_unw[nr, nc] = t_cur + dth
                    q.append((nr, nc))
        comps.append(np.asarray(comp_vals, dtype=np.float64))

    largest = max(comps, key=len)
    return largest


def _densify_patch_quads(zyx: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Return 3x3 bilinear samples inside valid quads so nearest-point distance to any crossing is small."""
    q_ok = valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:]
    ri, ci = np.nonzero(q_ok)
    if not len(ri):
        return zyx[valid]
    c00 = zyx[ri, ci]
    c10 = zyx[ri + 1, ci]
    c01 = zyx[ri, ci + 1]
    c11 = zyx[ri + 1, ci + 1]
    pts = []
    for u in (0.0, 0.333333, 0.666667, 1.0):
        for v in (0.0, 0.333333, 0.666667, 1.0):
            pts.append((1 - u) * (1 - v) * c00 + u * (1 - v) * c10 + (1 - u) * v * c01 + u * v * c11)
    return np.concatenate(pts, axis=0)


def evaluate_field_on_patches(
    field: WindingField,
    umbilicus_fn,
    patch_dirs: list[Path],
) -> dict[str, Any]:
    """Evaluate within-patch winding constancy on untouched human-verified patches."""
    per_patch: list[dict[str, Any]] = []
    all_abs_dev: list[np.ndarray] = []
    stds: list[float] = []
    iqrs: list[float] = []
    spans: list[float] = []
    within_05: list[float] = []
    within_025: list[float] = []
    coverages: list[float] = []

    for pdir in patch_dirs:
        zyx, valid, meta = _load_tifxyz(pdir)
        pts = zyx[valid]
        if len(pts) < 10:
            continue
        _w_tot, wt, th = field.evaluate(pts, umbilicus_fn)
        cov = float(np.mean(np.isfinite(wt)))
        coverages.append(cov)
        wt_grid = np.full(valid.shape, np.nan, dtype=np.float64)
        th_grid = np.full(valid.shape, np.nan, dtype=np.float64)
        wt_grid[valid] = wt
        th_grid[valid] = th
        w_unw = _unwrap_patch_windings(wt_grid, th_grid, valid, field.s_theta)
        if len(w_unw) < 10:
            continue
        med = float(np.median(w_unw))
        dev = np.abs(w_unw - med)
        p25, p75 = np.percentile(w_unw, [25.0, 75.0])
        p05, p95 = np.percentile(w_unw, [5.0, 95.0])
        st = float(np.std(w_unw))
        sp = float(p95 - p05)
        w05 = float(np.mean(dev <= 0.5))
        w025 = float(np.mean(dev <= 0.25))
        stds.append(st)
        iqrs.append(float(p75 - p25))
        spans.append(sp)
        within_05.append(w05)
        within_025.append(w025)
        all_abs_dev.append(dev)
        per_patch.append({
            "name": pdir.name,
            "n_valid_vertices": int(len(pts)),
            "n_eval_vertices": int(len(w_unw)),
            "coverage": cov,
            "area_vx2": float(meta.get("area_vx2", 0.0)),
            "median_w": med,
            "std_w": st,
            "iqr_w": float(p75 - p25),
            "span_95_05": sp,
            "within_0p5_frac": w05,
        })

    flat_dev = np.concatenate(all_abs_dev) if all_abs_dev else np.empty((0,), dtype=np.float64)
    return {
        "total_patch_dirs": int(len(patch_dirs)),
        "evaluated_patches": int(len(per_patch)),
        "total_vertices_evaluated": int(len(flat_dev)),
        "mean_coverage": float(np.mean(coverages)) if coverages else 0.0,
        "vertex_mae_from_patch_median": float(np.mean(flat_dev)) if len(flat_dev) else 0.0,
        "vertex_within_0p25_frac": float(np.mean(flat_dev <= 0.25)) if len(flat_dev) else 0.0,
        "vertex_within_0p50_frac": float(np.mean(flat_dev <= 0.50)) if len(flat_dev) else 0.0,
        "patch_std_median": float(np.median(stds)) if stds else 0.0,
        "patch_std_mean": float(np.mean(stds)) if stds else 0.0,
        "patch_std_p95": float(np.percentile(stds, 95)) if stds else 0.0,
        "patch_iqr_median": float(np.median(iqrs)) if iqrs else 0.0,
        "patch_span95_05_median": float(np.median(spans)) if spans else 0.0,
        "patch_span95_05_mean": float(np.mean(spans)) if spans else 0.0,
        "patch_span_le_1p0_frac": float(np.mean(np.asarray(spans) <= 1.0)) if spans else 0.0,
        "patch_std_le_0p35_frac": float(np.mean(np.asarray(stds) <= 0.35)) if stds else 0.0,
        "patch_within_0p50_mean_frac": float(np.mean(within_05)) if within_05 else 0.0,
        "worst_5_patches_by_span": sorted(per_patch, key=lambda d: d["span_95_05"], reverse=True)[:5],
    }


def evaluate_store_ray_consistency_on_patches(
    store: WindingStoreData,
    umbilicus_fn,
    patch_tree: cKDTree,
    sample_patch_id: np.ndarray,
    *,
    match_radius: float = 5.0,
) -> dict[str, Any]:
    """Check multi-ray inter-patch agreement and same-patch self-contradiction on untouched patches."""
    pos, ridx, _lk, _runit, trend = compute_ray_geometry(store, umbilicus_fn)
    sign_r = np.where(trend < INWARD_RAY_TREND, -1.0, 1.0)
    dists, nn = patch_tree.query(pos.astype(np.float64), k=1, distance_upper_bound=match_radius, workers=-1)
    hit_c = np.flatnonzero(dists <= match_radius)
    if not len(hit_c):
        return {"matched_crossings": 0}

    hit_pid = sample_patch_id[nn[hit_c]]
    hit_r = ridx[hit_c]

    # Group hits by ray
    order = np.argsort(hit_r, kind="stable")
    hit_c = hit_c[order]
    hit_pid = hit_pid[order]
    hit_r = hit_r[order]

    pair_obs: dict[tuple[int, int], list[int]] = {}
    same_patch_hits = 0
    same_patch_zero_dw = 0
    unique_rays_with_multi_patch = 0

    n = len(hit_r)
    i = 0
    while i < n:
        j = i + 1
        r = int(hit_r[i])
        while j < n and int(hit_r[j]) == r:
            j += 1
        if j - i >= 2:
            cs = hit_c[i:j]
            pids = hit_pid[i:j]
            lvls = store.crossing_level[cs].astype(np.int64)
            sr = int(sign_r[r])
            distinct = set()
            for a in range(len(cs)):
                pa = int(pids[a])
                for b in range(a + 1, len(cs)):
                    pb = int(pids[b])
                    if pa == pb:
                        same_patch_hits += 1
                        if lvls[a] == lvls[b]:
                            same_patch_zero_dw += 1
                    else:
                        if pa < pb:
                            key = (pa, pb)
                            dw = sr * int(lvls[b] - lvls[a])
                        else:
                            key = (pb, pa)
                            dw = sr * int(lvls[a] - lvls[b])
                        pair_obs.setdefault(key, []).append(dw)
                        distinct.add(key)
            if distinct:
                unique_rays_with_multi_patch += 1
        i = j

    multi_ray_pairs = {k: v for k, v in pair_obs.items() if len(v) >= 2}
    total_obs = sum(len(v) for v in multi_ray_pairs.values())
    exact_agree = 0
    within_1_agree = 0
    sign_flip_conflicts = 0
    for dws in multi_ray_pairs.values():
        mode_val = Counter(dws).most_common(1)[0][0]
        for dw in dws:
            if dw == mode_val:
                exact_agree += 1
            if abs(dw - mode_val) <= 1:
                within_1_agree += 1
            if mode_val != 0 and dw * mode_val < 0:
                sign_flip_conflicts += 1

    return {
        "match_radius_voxels": float(match_radius),
        "matched_crossings": int(len(hit_c)),
        "rays_hitting_multiple_patches": int(unique_rays_with_multi_patch),
        "distinct_patch_pairs": int(len(pair_obs)),
        "multi_ray_patch_pairs": int(len(multi_ray_pairs)),
        "multi_ray_pair_observations": int(total_obs),
        "inter_ray_exact_mode_agreement": float(exact_agree / max(total_obs, 1)),
        "inter_ray_within_1_agreement": float(within_1_agree / max(total_obs, 1)),
        "inter_ray_sign_flip_conflict_rate": float(sign_flip_conflicts / max(total_obs, 1)),
        "same_patch_multi_crossing_pairs": int(same_patch_hits),
        "same_patch_zero_dw_frac": float(same_patch_zero_dw / max(same_patch_hits, 1)) if same_patch_hits else 1.0,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate WindingField and crossing stores on untouched verified_patches_100226.")
    ap.add_argument("--patches-dir", required=True)
    ap.add_argument("--field-npz", required=True)
    ap.add_argument("--umbilicus", required=True)
    ap.add_argument("--raw-store", default="")
    ap.add_argument("--purified-store", default="")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)

    if args.download:
        download_verified_patches(args.patches_dir, limit=(args.limit or None), workers=args.workers)

    p_root = Path(args.patches_dir)
    manifest_file = p_root / "patches_manifest.json"
    if manifest_file.is_file():
        manifest_names = [e["name"] for e in json.loads(manifest_file.read_text()).get("patches", [])]
        patch_dirs = [p_root / name for name in manifest_names if (p_root / name / "x.tif").is_file()]
    else:
        patch_dirs = sorted(p for p in p_root.iterdir() if p.is_dir() and (p / "x.tif").is_file())
        if args.limit and len(patch_dirs) > args.limit:
            sel = np.linspace(0, len(patch_dirs) - 1, args.limit, dtype=int)
            patch_dirs = [patch_dirs[int(i)] for i in sel]

    umb = load_umbilicus(args.umbilicus)
    field = WindingField.load(args.field_npz)
    field_report = evaluate_field_on_patches(field, umb, patch_dirs)

    report: dict[str, Any] = {
        "dataset": "PHercParis4/verified_patches_100226",
        "field_npz_eval": field_report,
    }

    if args.raw_store or args.purified_store:
        dens_pts, dens_ids = [], []
        for pid, pdir in enumerate(patch_dirs):
            zyx, valid, _meta = _load_tifxyz(pdir)
            dpts = _densify_patch_quads(zyx, valid)
            if len(dpts):
                dens_pts.append(dpts)
                dens_ids.append(np.full(len(dpts), pid, dtype=np.int32))
        patch_tree = cKDTree(np.concatenate(dens_pts, axis=0))
        sample_pid = np.concatenate(dens_ids, axis=0)
        if args.raw_store:
            raw_s = load_winding_store(args.raw_store, verify=False)
            report["raw_store_ray_consistency"] = evaluate_store_ray_consistency_on_patches(
                raw_s, umb, patch_tree, sample_pid
            )
        if args.purified_store:
            pur_s = load_winding_store(args.purified_store, verify=False)
            report["purified_store_ray_consistency"] = evaluate_store_ray_consistency_on_patches(
                pur_s, umb, patch_tree, sample_pid
            )

    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
