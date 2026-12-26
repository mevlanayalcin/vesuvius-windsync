"""Scoring routines for the two-scroll WSM benchmark."""
from __future__ import annotations

from typing import Any

import numpy as np

from scripts.eval_verified_patches import _unwrap_patch_windings
from vesuvius_windsync.io import WindingStoreData

Segments = list[tuple[str, np.ndarray, np.ndarray]]
Samples = dict[str, tuple[np.ndarray, np.ndarray]]


def sample_segments(eval_wt_th_fn, segs: Segments) -> Samples:
    """Keep samples in valid-pixel row order so dense method volumes can be freed."""
    if len({name for name, _, _ in segs}) != len(segs):
        raise ValueError("Segment names must be unique")
    return {name: eval_wt_th_fn(grid[mask]) for name, grid, mask in segs}


def _summarize(values: dict[str, np.ndarray]) -> dict[str, Any]:
    rows = []
    for name, w in values.items():
        if len(w) < 20:
            continue
        wc = w - np.median(w)
        rows.append({
            "name": name,
            "n_pts": len(w),
            "std": float(np.std(wc)),
            "acc05": float(np.mean(np.abs(wc) <= 0.5)),
            "acc025": float(np.mean(np.abs(wc) <= 0.25)),
            "span": float(np.percentile(wc, 95) - np.percentile(wc, 5)),
        })

    def aggregate(key, func):
        return round(float(func([r[key] for r in rows])), 4) if rows else None

    return {
        "n_segments": len(rows),
        "total_pts": sum(r["n_pts"] for r in rows),
        "seg_std": aggregate("std", np.median),
        "seg_mean_std": aggregate("std", np.mean),
        "seg_acc05": aggregate("acc05", np.mean),
        "seg_acc025": aggregate("acc025", np.mean),
        "seg_med_p5p95": aggregate("span", np.median),
        "per_seg": [
            {k: r[k] for k in ("name", "n_pts", "std", "acc05")}
            for r in rows
        ],
    }


def score_segments(samples: Samples, segs: Segments, s_theta: float, *, paired: Samples | None = None):
    """BFS unwrap the largest 4-connected component after intersecting finite masks."""
    values = {}
    for name, _, mask in segs:
        wt, th = samples[name]
        ok = np.isfinite(wt) & np.isfinite(th)
        if paired is not None:
            other_wt, other_th = paired[name]
            ok &= np.isfinite(other_wt) & np.isfinite(other_th)
        valid = np.zeros_like(mask)
        valid[mask] = ok
        wt_grid = np.full(mask.shape, np.nan)
        th_grid = np.full(mask.shape, np.nan)
        wt_grid[mask], th_grid[mask] = wt, th
        values[name] = _unwrap_patch_windings(wt_grid, th_grid, valid, s_theta)
    return _summarize(values)


def eval_segments_from_wt_th(eval_wt_th_fn, segs: Segments, s_theta: float):
    return score_segments(sample_segments(eval_wt_th_fn, segs), segs, s_theta)


def eval_segments_raw_scalar(eval_scalar_fn, segs: Segments):
    values = {}
    for name, grid, mask in segs:
        w = eval_scalar_fn(grid[mask])
        values[name] = w[np.isfinite(w)]
    return _summarize(values)


def paired_segment_delta(
    a: Samples, b: Samples, segs: Segments, *, s_theta_a: float, s_theta_b: float, seed: int = 42,
) -> dict[str, Any]:
    """Score both methods on identical pixels and bootstrap the median of segment deltas."""
    upstream = score_segments(a, segs, s_theta_a, paired=b)
    candidate = score_segments(b, segs, s_theta_b, paired=a)
    ref = {r["name"]: r["std"] for r in upstream["per_seg"]}
    trial = {r["name"]: r["std"] for r in candidate["per_seg"]}
    diffs = np.array([trial[k] - ref[k] for k in sorted(ref)], dtype=np.float64)
    out = {
        "n_paired": int(diffs.size),
        "total_pts": upstream["total_pts"],
        "upstream": upstream,
        "candidate": candidate,
        "b_better_count": int(np.sum(diffs < 0)),
    }
    if diffs.size:
        rng = np.random.default_rng(seed)
        boots = np.median(rng.choice(diffs, size=(2000, diffs.size), replace=True), axis=1)
        out.update({
            "median_delta_std": round(float(np.median(diffs)), 4),
            "mean_delta_std": round(float(np.mean(diffs)), 4),
            "bootstrap_ci95_median_delta": np.percentile(boots, (2.5, 97.5)).round(4).tolist(),
        })
    return out


def eval_ray_scale_and_accuracy(
    rel_eval_fn,
    store: WindingStoreData,
    *,
    max_pairs: int = 100_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Score adjacent pairs and exact five-interval pairs; pool both samples without truncation."""
    rng = np.random.default_rng(seed)
    n_rays = store.num_rays
    p1_adj, p2_adj, dw_adj = [], [], []
    p1_k, p2_k, dw_k = [], [], []
    n_adj_acc = 0
    n_k_acc = 0
    for r in rng.permutation(n_rays):
        a = int(store.offsets[r])
        b = int(store.offsets[r + 1])
        m = b - a
        if m < 2:
            continue
        t = store.crossing_t[a:b].astype(np.float64)
        lvl = store.crossing_level[a:b].astype(np.float64)
        orig = store.origin[r].astype(np.float64)
        st = store.step[r].astype(np.float64)
        pts = orig[None, :] + t[:, None] * st[None, :]
        if n_adj_acc < max_pairs:
            p1_adj.append(pts[:-1])
            p2_adj.append(pts[1:])
            dw_adj.append(lvl[1:] - lvl[:-1])
            n_adj_acc += m - 1
        if m >= 6 and n_k_acc < max_pairs // 2:
            step = 5
            p1_k.append(pts[:-step])
            p2_k.append(pts[step:])
            dw_k.append(lvl[step:] - lvl[:-step])
            n_k_acc += m - step
        if n_adj_acc >= max_pairs and n_k_acc >= max_pairs // 2:
            break

    def _predict(p1_list, p2_list, dw_list, limit):
        if not dw_list:
            return np.empty(0), np.empty(0)
        p1, p2, gt = (np.concatenate(xs)[:limit] for xs in (p1_list, p2_list, dw_list))
        pred = rel_eval_fn(p1, p2)
        ok = np.isfinite(pred) & np.isfinite(gt) & (np.abs(gt) > 0)
        return pred[ok], gt[ok]

    def _score_pairs(pred, gt):
        if len(gt) < 100:
            return {"n_pairs": len(gt)}
        err = np.abs(pred - gt)
        origin_slope = float(np.dot(gt, pred) / max(np.dot(gt, gt), 1e-12))
        ratio_med = float(np.median(pred / gt))
        ratio_p25 = float(np.percentile(pred / gt, 25))
        ratio_p75 = float(np.percentile(pred / gt, 75))
        g_var = float(np.var(gt))
        ols_slope = float(np.cov(gt, pred, ddof=0)[0, 1] / g_var) if g_var > 1e-9 else None
        return {
            "n_pairs": len(gt),
            "origin_slope": round(origin_slope, 4),
            "ols_slope": round(ols_slope, 4) if ols_slope is not None else None,
            "ratio_median": round(ratio_med, 4),
            "ratio_iqr": [round(ratio_p25, 4), round(ratio_p75, 4)],
            "mae": round(float(np.mean(err)), 4),
            "med_ae": round(float(np.median(err)), 4),
            "acc_025w": round(float(np.mean(err <= 0.25)), 4),
            "acc_050w": round(float(np.mean(err <= 0.50)), 4),
        }

    adj = _predict(p1_adj, p2_adj, dw_adj, max_pairs)
    multi = _predict(p1_k, p2_k, dw_k, max_pairs // 2)
    return {
        "adj_k1": _score_pairs(*adj),
        "multi_k5": _score_pairs(*multi),
        "pooled_k1_k5": _score_pairs(np.concatenate((adj[0], multi[0])), np.concatenate((adj[1], multi[1]))),
    }


def split_store_50_50(store: WindingStoreData, seed: int = 42) -> tuple[WindingStoreData, WindingStoreData]:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(store.num_rays)
    mid = len(perm) // 2
    idx_a = np.sort(perm[:mid])
    idx_b = np.sort(perm[mid:])

    def _subset(idxs: np.ndarray) -> WindingStoreData:
        starts = store.offsets[idxs]
        ends = store.offsets[idxs + 1]
        lens = ends - starts
        tot = int(lens.sum())
        new_off = np.zeros(len(idxs) + 1, dtype=np.int64)
        np.cumsum(lens, out=new_off[1:])
        ct = np.empty(tot, dtype=store.crossing_t.dtype)
        cl = np.empty(tot, dtype=store.crossing_level.dtype)
        pos = 0
        for s, e in zip(starts, ends):
            n = int(e - s)
            ct[pos : pos + n] = store.crossing_t[s:e]
            cl[pos : pos + n] = store.crossing_level[s:e]
            pos += n
        return WindingStoreData(
            origin=store.origin[idxs].copy(),
            step=store.step[idxs].copy(),
            seed_winding=store.seed_winding[idxs].copy(),
            crossing_t=ct,
            crossing_level=cl,
            offsets=new_off,
            shard_ray_counts=[len(idxs)],
            shard_names=["split"],
        )

    return _subset(idx_a), _subset(idx_b)


def tile_foreground(tiles, points: np.ndarray) -> np.ndarray:
    """Require at least 99% trilinear foreground support within one physical tile."""
    from scipy.ndimage import map_coordinates

    valid = np.zeros(len(points), dtype=bool)
    for tile in tiles:
        idx = (points - tile.origin_zyx) / tile.step_zyx
        inb = (~valid) & np.all((idx >= 0) & (idx <= np.asarray(tile.shape_zyx) - 1), axis=1)
        if np.any(inb):
            valid[inb] = map_coordinates(
                tile.fg_mask, idx[inb].T, output=np.float32, order=1, mode="constant", cval=0,
            ) >= 0.99
    return valid


def measure_branch_cut_jump(
    eval_fn, z_slice: float, umb_yx: tuple[float, float], *, tiles, r_min: float = 250.0, r_max: float = 1400.0,
) -> dict[str, Any]:
    """Evaluate the +x ray only where both sides have measured foreground, excluding global-only infill."""
    uy, ux = umb_yx
    radii = np.linspace(r_min, r_max, 240)
    pos = np.column_stack((np.full_like(radii, z_slice), np.full_like(radii, uy + 8.0), ux + radii))
    neg = pos.copy()
    neg[:, 1] = uy - 8.0
    coverage = tile_foreground(tiles, np.vstack((pos, neg))).reshape(2, -1).all(axis=0)
    out = {"n_probed": len(radii), "n_foreground": int(coverage.sum()), "n_valid": 0}
    if not np.any(coverage):
        return out
    a, b = eval_fn(pos[coverage]), eval_fn(neg[coverage])
    valid = np.isfinite(a) & np.isfinite(b)
    out["n_valid"] = int(valid.sum())
    if out["n_valid"] >= 20:
        jump = a[valid] - b[valid]
        mismatch = np.abs(np.mod(jump + 0.5, 1.0) - 0.5)
        out.update({
            "jump_median": round(float(np.median(jump)), 4),
            "jump_iqr": np.percentile(jump, (25, 75)).round(4).tolist(),
            "jump_min_max": [round(float(np.min(jump)), 4), round(float(np.max(jump)), 4)],
            "phase_seam_mismatch_median_wraps": round(float(np.median(mismatch)), 4),
            "phase_seam_mismatch_p90_wraps": round(float(np.percentile(mismatch, 90)), 4),
        })
    return out
