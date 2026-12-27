#!/usr/bin/env python3
"""Benchmark the two real scrolls with identical WSM predictions per method.

Install the benchmark extra, then run with --checkpoint winding_surface_model_v3.pt
for fresh CUDA inference. For an offline CPU evaluation of existing PHerc0139 tiles,
pass --scroll PHerc0139 --cache-dir PATH --segments-dir PATH --skip-hf.
The script writes per-scroll JSON and visualization arrays under --output-dir.
"""

from __future__ import annotations

import concurrent.futures
import gc
import hashlib
import json
import math
import platform
import resource
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy.ndimage
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.wsm_benchmark_inputs import (
    BASE, HFV4ContinuousCache, download_umbilicus, load_segments, load_tile_cache,
)
from scripts.wsm_benchmark_metrics import (
    eval_ray_scale_and_accuracy,
    eval_segments_from_wt_th,
    eval_segments_raw_scalar,
    measure_branch_cut_jump,
    paired_segment_delta,
    sample_segments,
    score_segments,
    split_store_50_50,
)
from scripts.wsm_seam_metrics import covered_stencil_mid, matched_seam_stats, tile_foreground_mid
from vesuvius_windsync.aniso_v4 import AnisoV4Config
from vesuvius_windsync.field import FieldConfig
from vesuvius_windsync.io import WindingStoreData, load_umbilicus
from vesuvius_windsync.wsm_bridge import (
    WSMNormalAccumulator,
    WSMRayConfig,
    extract_rays_from_tile,
    load_wsm_v3,
    merge_winding_stores,
    predict_wsm_v3_tile,
    solve_winding_field_from_wsm,
)
from vesuvius_windsync.wsm_sync import (
    WSMSyncConfig,
    WSMTileData,
    synchronize_wsm_tiles,
)
from vesuvius_windsync.wsm_fusion import (
    WSMFusionConfig,
    audit_raw_tile_circulation,
    evaluate_fused_volume,
    stream_fused_to_zarr,
)


# Keep the reference stitcher independent of the candidate solver, including
# its float32 taper, unthinned Huber offsets and six IRLS iterations.
def _raised_cosine_taper_3d(shape_zyx: tuple[int, int, int], margin: int = 8) -> np.ndarray:
    d, h, w = shape_zyx
    m = max(1, int(margin))

    def _t1d(n: int) -> np.ndarray:
        idx = np.arange(n, dtype=np.float32)
        dist = np.minimum(idx, float(n - 1) - idx)
        frac = np.clip((dist + 0.5) / float(m), 0.0, 1.0)
        return np.sin(0.5 * math.pi * frac) ** 2

    return (_t1d(d)[:, None, None] * _t1d(h)[None, :, None] * _t1d(w)[None, None, :]).astype(np.float32)


def _segment_crosses_radial_branch_cut(
    c_i_yx: tuple[float, float],
    c_j_yx: tuple[float, float],
    umbilicus_yx: tuple[float, float],
    branch_cut_angle_rad: float,
) -> bool:
    uy, ux = float(umbilicus_yx[0]), float(umbilicus_yx[1])
    ang_i = math.atan2(c_i_yx[0] - uy, c_i_yx[1] - ux) - float(branch_cut_angle_rad)
    ang_j = math.atan2(c_j_yx[0] - uy, c_j_yx[1] - ux) - float(branch_cut_angle_rad)
    ang_i = (ang_i + math.pi) % (2.0 * math.pi) - math.pi
    ang_j = (ang_j + math.pi) % (2.0 * math.pi) - math.pi
    if (ang_i > 0.0 and ang_j < 0.0) or (ang_i < 0.0 and ang_j > 0.0):
        return abs(ang_i - ang_j) < math.pi
    return False


def _tile_overlap_slices(
    orig_i: tuple[int, int, int],
    shape_i: tuple[int, int, int],
    orig_j: tuple[int, int, int],
    shape_j: tuple[int, int, int],
):
    lo = [max(orig_i[a], orig_j[a]) for a in range(3)]
    hi = [min(orig_i[a] + shape_i[a], orig_j[a] + shape_j[a]) for a in range(3)]
    if any(hi[a] - lo[a] < 4 for a in range(3)):
        return None
    si = tuple(slice(lo[a] - orig_i[a], hi[a] - orig_i[a]) for a in range(3))
    sj = tuple(slice(lo[a] - orig_j[a], hi[a] - orig_j[a]) for a in range(3))
    return si, sj


def _solve_z2_from_edges(n: int, edges: list[tuple[int, int, int, float]]):
    if n <= 1:
        return np.ones((n,), dtype=np.int8), {"edges": 0, "frustrated": 0, "frustrated_frac": 0.0}
    edges_sorted = sorted(edges, key=lambda e: -e[3])
    parent = list(range(n))
    rel_sign = [1] * n

    def _find(x: int) -> tuple[int, int]:
        trail = []
        cur = x
        while parent[cur] != cur:
            trail.append(cur)
            cur = parent[cur]
        root = cur
        acc = 1
        for node in reversed(trail):
            acc *= rel_sign[node]
            rel_sign[node] = acc
            parent[node] = root
        return root, (1 if x == root else rel_sign[x])

    for i, j, s_ij, _w in edges_sorted:
        ri, si = _find(i)
        rj, sj = _find(j)
        if ri != rj:
            parent[rj] = ri
            rel_sign[rj] = si * sj * s_ij

    signs = np.array([_find(i)[1] for i in range(n)], dtype=np.int8)
    adj: list[list[tuple[int, int, float]]] = [[] for _ in range(n)]
    for i, j, s_ij, w in edges:
        adj[i].append((j, s_ij, w))
        adj[j].append((i, s_ij, w))
    for _ in range(10):
        flipped = False
        for i in range(1, n):
            score = sum(w * s_ij * int(signs[i]) * int(signs[j]) for j, s_ij, w in adj[i])
            if score < -1e-6:
                signs[i] = -signs[i]
                flipped = True
        if not flipped:
            break
    frustrated = sum(1 for i, j, s_ij, _ in edges if int(signs[i]) * int(signs[j]) != s_ij)
    return signs, {
        "edges": len(edges),
        "frustrated": int(frustrated),
        "frustrated_frac": float(frustrated) / max(len(edges), 1),
    }


def _weighted_huber_offset(diff: np.ndarray, weights: np.ndarray, *, beta: float = 0.15, n_iter: int = 24) -> float:
    w_pos = weights > 0.0
    d_act = np.asarray(diff[w_pos], dtype=np.float64)
    w_act = np.asarray(weights[w_pos], dtype=np.float64)
    if d_act.size == 0:
        return 0.0
    lo_c, hi_c = float(d_act.min()), float(d_act.max())
    inv_b = 1.0 / max(float(beta), 1e-6)
    for _ in range(int(n_iter)):
        mid_c = 0.5 * (lo_c + hi_c)
        if float((w_act * np.clip((d_act - mid_c) * inv_b, -1.0, 1.0)).sum()) > 0.0:
            lo_c = mid_c
        else:
            hi_c = mid_c
    return 0.5 * (lo_c + hi_c)


def _mst_initial_offsets(nodes, edge_u, edge_v, target, base_weight):
    parent = list(range(nodes))

    def _find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    adj: list[list[tuple[int, float]]] = [[] for _ in range(nodes)]
    order = np.argsort(-base_weight, kind="mergesort")
    for idx in order:
        u, v = int(edge_u[idx]), int(edge_v[idx])
        ru, rv = _find(u), _find(v)
        if ru == rv:
            continue
        parent[rv] = ru
        dt = float(target[idx])
        adj[u].append((v, dt))
        adj[v].append((u, -dt))
    x0 = np.zeros(nodes, dtype=np.float64)
    visited = np.zeros(nodes, dtype=bool)
    deg = np.bincount(edge_u, minlength=nodes) + np.bincount(edge_v, minlength=nodes)
    for start in np.argsort(-deg, kind="mergesort"):
        s = int(start)
        if visited[s] or not adj[s]:
            continue
        visited[s] = True
        stack = [s]
        while stack:
            u = stack.pop()
            xu = x0[u]
            for v, dt in adj[u]:
                if not visited[v]:
                    visited[v] = True
                    x0[v] = xu + dt
                    stack.append(v)
    return x0


def _solve_robust_graph_offsets_irls(n, edge_u, edge_v, edge_delta, edge_w, *, iterations=6, huber=0.25, prior_weight=1e-6):
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla

    x = _mst_initial_offsets(n, edge_u, edge_v, edge_delta, edge_w)
    rows = np.concatenate([edge_u, edge_v, edge_u, edge_v])
    cols = np.concatenate([edge_u, edge_v, edge_v, edge_u])
    for _ in range(iterations):
        r = (x[edge_v] - x[edge_u]) - edge_delta
        abs_r = np.abs(r)
        ir = np.where(abs_r <= huber, 1.0, huber / np.maximum(abs_r, 1e-12))
        w = edge_w * ir
        vals = np.concatenate([w, w, -w, -w])
        A = sp.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsc()
        A = A + sp.diags(np.full(n, prior_weight, dtype=np.float64), format="csc")
        rhs = np.zeros(n, dtype=np.float64)
        np.add.at(rhs, edge_u, -w * edge_delta)
        np.add.at(rhs, edge_v, w * edge_delta)
        x = spla.spsolve(A, rhs)
    res = (x[edge_v] - x[edge_u]) - edge_delta
    deg = np.bincount(edge_u, minlength=n) + np.bincount(edge_v, minlength=n)
    return x - x[0], res, deg


def eval_stitched_phi_at_zyx(stitched: dict[str, Any], pts_zyx: np.ndarray) -> np.ndarray:
    """Trilinear sampling without copying the entire dense volume per segment."""
    phi = stitched["phi_96"]
    idx = (pts_zyx - 0.5) * 0.5 - np.asarray(stitched["origin_96_zyx"])
    valid = np.all((idx >= 0) & (idx <= np.asarray(phi.shape) - 1.001), axis=1)
    out = np.full(len(idx), np.nan)
    c = idx[valid]
    if not len(c):
        return out
    # Reproduce the baseline's float32 interpolation of zero-filled samples
    # and its 99% finite-weight threshold. Touch only the eight source corners.
    lo = np.floor(c).astype(np.intp)
    frac = c - lo
    mass = np.zeros(len(c))
    values = np.zeros(len(c))
    for corner in np.ndindex(2, 2, 2):
        w = np.prod(np.where(corner, frac, 1.0 - frac), axis=1)
        samples = phi[tuple((lo + corner).T)]
        finite = np.isfinite(samples)
        mass += w * finite
        values += w * np.where(finite, samples, 0)
    vals = values.astype(np.float32)
    vals[mass.astype(np.float32) < 0.99] = np.nan
    out[valid] = vals
    return out


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def current_rss_mb() -> float:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return float(line.split()[1]) / 1024.0
    except Exception:
        pass
    return rss_mb()


def run_upstream_stitcher_lowmem(
    tiles: list[dict[str, Any]],
    *,
    umbilicus_96_yx: tuple[float, float] | None = None,
    cut_mode: str = "drop_cut",  # "drop_cut" | "no_cut" | "integer_shift_cut"
    s_theta: float = -1.0,
    taper_margin_96: int = 8,
    band_thresh_z2: float = 0.35,
) -> dict[str, Any]:
    """Low-memory reimplementation of the villa stitcher plus a cut-shift variant."""
    t0 = time.perf_counter()
    n = len(tiles)
    # Build O(T) spatial hash for tile overlaps
    origins = [tuple(int(v) for v in t["origin_96_zyx"]) for t in tiles]
    shapes = [t["phi_96"].shape for t in tiles]
    cell = max(max(sh) for sh in shapes)
    buckets: dict[tuple[int, int, int], list[int]] = {}
    for i, o in enumerate(origins):
        k = (o[0] // cell, o[1] // cell, o[2] // cell)
        buckets.setdefault(k, []).append(i)
    cand_pairs: list[tuple[int, int, tuple[slice, ...], tuple[slice, ...]]] = []
    seen_p: set[tuple[int, int]] = set()
    for (bz, by, bx), idxs in buckets.items():
        for dz in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    nbrs = buckets.get((bz + dz, by + dy, bx + dx))
                    if not nbrs:
                        continue
                    for i in idxs:
                        for j in nbrs:
                            if j <= i or (i, j) in seen_p:
                                continue
                            seen_p.add((i, j))
                            ov = _tile_overlap_slices(origins[i], shapes[i], origins[j], shapes[j])
                            if ov is not None:
                                cand_pairs.append((i, j, ov[0], ov[1]))

    taper_96 = _raised_cosine_taper_3d(shapes[0], margin=taper_margin_96)

    # Compute sign gradients only on overlap slices.
    edges_z2: list[tuple[int, int, int, float]] = []
    for i, j, sl_i, sl_j in cand_pairs:
        bi = tiles[i]["band_96"][sl_i]
        bj = tiles[j]["band_96"][sl_j]
        w = ((bi > band_thresh_z2) & (bj > band_thresh_z2)).astype(np.float32)
        w *= taper_96[sl_i] * taper_96[sl_j]
        if float(w.sum()) < 4.0:
            continue
        gi = np.stack(np.gradient(tiles[i]["phi_96"][sl_i].astype(np.float32)), axis=0)
        gj = np.stack(np.gradient(tiles[j]["phi_96"][sl_j].astype(np.float32)), axis=0)
        dot = (gi * gj).sum(axis=0)
        norm_prod = np.sqrt((gi * gi).sum(axis=0) * (gj * gj).sum(axis=0)) + 1e-8
        signed_sum = float((w * dot).sum())
        denom = float((w * norm_prod).sum())
        if abs(signed_sum) / max(denom, 1e-8) >= 0.25:
            edges_z2.append((i, j, 1 if signed_sum >= 0.0 else -1, abs(signed_sum)))

    signs, z2_stats = _solve_z2_from_edges(n, edges_z2)

    # Orient signs radially outward BEFORE offset solve so integer_shift_cut has exact sign!
    if umbilicus_96_yx is not None:
        uy, ux = umbilicus_96_yx
        votes = []
        for i, t in enumerate(tiles):
            p = float(signs[i]) * t["phi_96"].astype(np.float32)[::4, ::4, ::4]
            fg_s = t["fg_96"][::4, ::4, ::4]
            if not np.any(fg_s):
                continue
            gy, gx = np.gradient(p, axis=(1, 2))
            yy = (np.arange(0, p.shape[1], dtype=np.float32) * 4.0 + origins[i][1])[None, :, None]
            xx = (np.arange(0, p.shape[2], dtype=np.float32) * 4.0 + origins[i][2])[None, None, :]
            ry, rx = yy - uy, xx - ux
            rn = np.hypot(ry, rx) + 1e-6
            votes.append(float(np.median((gy * (ry / rn) + gx * (rx / rn))[fg_s])))
        if votes and float(np.median(votes)) < 0.0:
            signs = -signs
            z2_stats["global_outward_flip"] = True
        else:
            z2_stats["global_outward_flip"] = False

    centers_yx = [
        (float(origins[i][1]) + 0.5 * shapes[i][1], float(origins[i][2]) + 0.5 * shapes[i][2])
        for i in range(n)
    ]
    edge_u, edge_v, edge_delta, edge_w = [], [], [], []
    n_cut = 0
    for i, j, sl_i, sl_j in cand_pairs:
        crosses = (
            umbilicus_96_yx is not None
            and _segment_crosses_radial_branch_cut(centers_yx[i], centers_yx[j], umbilicus_96_yx, 0.0)
        )
        if crosses and cut_mode == "drop_cut":
            n_cut += 1
            continue
        w = taper_96[sl_i] * taper_96[sl_j] * (tiles[i]["fg_96"][sl_i] & tiles[j]["fg_96"][sl_j]).astype(np.float32)
        w_sum = float(w.sum())
        if w_sum < 4.0:
            continue
        pi = float(signs[i]) * tiles[i]["phi_96"][sl_i].astype(np.float64)
        pj = float(signs[j]) * tiles[j]["phi_96"][sl_j].astype(np.float64)
        c_ij = _weighted_huber_offset(pi - pj, w)
        if crosses and cut_mode == "integer_shift_cut" and umbilicus_96_yx is not None:
            # keep cut-crossing edge but shift by exact +-s_theta integer wrap!
            uy, ux = umbilicus_96_yx
            ang_i = math.atan2(centers_yx[i][0] - uy, centers_yx[i][1] - ux)
            ang_j = math.atan2(centers_yx[j][0] - uy, centers_yx[j][1] - ux)
            # Crossing theta=0 from ang<0 (2pi-eps) to ang>0 (+eps) wraps by -s_theta in [0, 2pi) chart
            # Specifically W = U + s_theta * th/(2pi), so in [0, 2pi): th_i_pos - th_j_neg = -2pi => jump = -s_theta
            if ang_i > 0.0 and ang_j < 0.0:
                c_ij += float(s_theta)
            elif ang_i < 0.0 and ang_j > 0.0:
                c_ij -= float(s_theta)
            n_cut += 1
        edge_u.append(i)
        edge_v.append(j)
        edge_delta.append(c_ij)
        edge_w.append(w_sum)

    offsets, res, deg = _solve_robust_graph_offsets_irls(
        n,
        np.asarray(edge_u, dtype=np.int64),
        np.asarray(edge_v, dtype=np.int64),
        np.asarray(edge_delta, dtype=np.float64),
        np.asarray(edge_w, dtype=np.float64),
    )
    off_stats = {
        "edges": int(len(res)),
        "supported_tiles": int(np.count_nonzero(deg)),
        "branch_cut_edges": int(n_cut),
        "edge_residual_median_abs": float(np.median(np.abs(res))) if len(res) else 0.0,
        "edge_residual_p95_abs": float(np.quantile(np.abs(res), 0.95)) if len(res) else 0.0,
    }

    mins = np.min(origins, axis=0).astype(np.int64)
    maxs = np.max([np.asarray(origins[i]) + np.asarray(shapes[i]) for i in range(n)], axis=0).astype(np.int64)
    out_shape = tuple(int(v) for v in (maxs - mins))

    # Match the historical float32 reference accumulation.
    phi_num = np.zeros(out_shape, dtype=np.float32)
    w_den = np.zeros(out_shape, dtype=np.float32)
    # Only the mid-plane seam diagnostic is available for the baseline.
    z_mid_idx = out_shape[0] // 2
    g_mid_num = np.zeros((3, out_shape[1], out_shape[2]), dtype=np.float32)
    w_mid_den = np.zeros((out_shape[1], out_shape[2]), dtype=np.float32)

    for i, t in enumerate(tiles):
        o = np.asarray(origins[i], dtype=np.int64) - mins
        sh = shapes[i]
        sl = tuple(slice(int(o[a]), int(o[a] + sh[a])) for a in range(3))
        w = taper_96 + np.float32(1e-4)
        phi_i = (np.float32(signs[i]) * t["phi_96"].astype(np.float32)) + np.float32(offsets[i])
        phi_num[sl] += w * phi_i
        w_den[sl] += w
        if o[0] <= z_mid_idx < o[0] + sh[0]:
            lz = int(z_mid_idx - o[0])
            # Local gradient at lz in physical units (step=2.0)
            z_lo, z_hi = max(0, lz - 1), min(sh[0] - 1, lz + 1)
            gz = (phi_i[z_hi] - phi_i[z_lo]) / np.float32(max(z_hi - z_lo, 1) * 2.0)
            gy, gx = np.gradient(phi_i[lz], 2.0)
            w_sl = w[lz]
            sl2 = (sl[1], sl[2])
            g_mid_num[0][sl2] += w_sl * gz
            g_mid_num[1][sl2] += w_sl * gy.astype(np.float32)
            g_mid_num[2][sl2] += w_sl * gx.astype(np.float32)
            w_mid_den[sl2] += w_sl

    # Normalize the dense output in place.
    valid = w_den > 0.0
    phi_num[valid] /= w_den[valid]
    phi_num[~valid] = np.nan
    phi_out = phi_num
    del w_den, valid

    # Compute seam gradient magnitude ||grad(phi_out) - g_blend|| on mid-z slice!
    mid_valid = (w_mid_den > 0.0) & np.isfinite(phi_out[z_mid_idx])
    z_lo, z_hi = max(0, z_mid_idx - 1), min(out_shape[0] - 1, z_mid_idx + 1)
    gz_out = (np.nan_to_num(phi_out[z_hi]) - np.nan_to_num(phi_out[z_lo])) / np.float32(max(z_hi - z_lo, 1) * 2.0)
    gy_out, gx_out = np.gradient(np.nan_to_num(phi_out[z_mid_idx]), 2.0)
    g_blend_mid = np.where(mid_valid[None], g_mid_num / np.maximum(w_mid_den[None], 1e-8), 0.0)
    seam_mid = np.sqrt((gz_out - g_blend_mid[0]) ** 2 + (gy_out - g_blend_mid[1]) ** 2 + (gx_out - g_blend_mid[2]) ** 2)
    seam_vals = seam_mid[mid_valid]
    seam_stats = {
        "mid_z_seam_grad_median": round(float(np.median(seam_vals)), 6) if seam_vals.size else None,
        "mid_z_seam_grad_p95": round(float(np.percentile(seam_vals, 95)), 6) if seam_vals.size else None,
        "mid_z_seam_grad_mean": round(float(np.mean(seam_vals)), 6) if seam_vals.size else None,
    }
    return {
        "origin_96_zyx": tuple(int(v) for v in mins.tolist()),
        "phi_96": phi_out,
        "seam_mid_2d": np.where(mid_valid, seam_mid, np.nan).astype(np.float32),
        "seam_stats": seam_stats,
        "z2_stats": z2_stats,
        "offset_stats": off_stats,
        "stitch_s": round(time.perf_counter() - t0, 2),
    }


def eval_representation_ceiling(
    fused_native: dict[str, np.ndarray],
    segs_all: list[tuple[str, np.ndarray, np.ndarray]],
    umb,
    s_theta: float,
    spacings: tuple[float, ...] = (24.0, 12.0),
) -> dict[str, Any]:
    """Diagnostic D1/D2: project native untwisted u_tilde onto coarse trilinear H=24 / H=12 grids."""
    u_nat = fused_native["u_tilde"]
    w_nat = fused_native["weight"]
    orig = np.asarray(fused_native["origin_zyx"], dtype=np.float64)
    step = np.asarray(fused_native["step_zyx"], dtype=np.float64)
    span = np.asarray(u_nat.shape, dtype=np.float64) * step
    val_m = (w_nat > 0.0) & np.isfinite(u_nat)
    out: dict[str, Any] = {}
    for H in spacings:
        t0 = time.perf_counter()
        gshape = tuple(max(3, int(round(s / H))) for s in span)
        # Downsample via box-average weighted by coverage onto coarse grid cell centers
        factors = [u_nat.shape[a] / gshape[a] for a in range(3)]
        cz = (np.arange(gshape[0]) + 0.5) * factors[0] - 0.5
        cy = (np.arange(gshape[1]) + 0.5) * factors[1] - 0.5
        cx = (np.arange(gshape[2]) + 0.5) * factors[2] - 0.5
        # Match the Gaussian prefilter to the coarser cell width.
        sig = [max(0.5, 0.35 * f) for f in factors]
        num_s = np.where(val_m, u_nat, np.float32(0.0)).astype(np.float32)
        scipy.ndimage.gaussian_filter(num_s, sigma=sig, output=num_s)
        den_s = val_m.astype(np.float32)
        scipy.ndimage.gaussian_filter(den_s, sigma=sig, output=den_s)
        ok_s = den_s > 0.05
        num_s[ok_s] /= den_s[ok_s]
        num_s[~ok_s] = 0.0
        del den_s
        Z, Y, X = np.meshgrid(cz, cy, cx, indexing="ij")
        u_coarse = scipy.ndimage.map_coordinates(
            num_s, [Z.ravel(), Y.ravel(), X.ravel()], order=1, mode="nearest"
        ).reshape(gshape)
        del num_s
        m_coarse = scipy.ndimage.map_coordinates(
            ok_s.astype(np.float32), [Z.ravel(), Y.ravel(), X.ravel()], order=1, mode="constant", cval=0.0
        ).reshape(gshape)
        del ok_s
        u_coarse[m_coarse < 0.5] = np.nan
        gc.collect()

        # Construct temporary fused dict on coarse grid to evaluate exact trilinear interpolation
        coarse_step = span / np.asarray(gshape, dtype=np.float64)
        coarse_orig = orig + 0.5 * coarse_step - 0.5 * step
        coarse_dict = {
            "u_tilde": u_coarse.astype(np.float32),
            "origin_zyx": coarse_orig,
            "step_zyx": coarse_step,
            "weight": (m_coarse >= 0.5).astype(np.float32),
        }
        seg_m = eval_segments_from_wt_th(
            lambda pts, cd=coarse_dict: eval_supported_fused(cd, pts, umb, s_theta=s_theta)[1:],
            segs_all,
            s_theta=s_theta,
        )
        out[f"H{int(H)}"] = {
            "grid_shape": list(gshape),
            "seg_std": seg_m["seg_std"],
            "seg_acc05": seg_m["seg_acc05"],
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
        print(f"  [DIAG CEILING H={int(H)}] shape={gshape} seg_std={seg_m['seg_std']} acc05={seg_m['seg_acc05']}", flush=True)
    return out


def mask_uncovered_voxels(u_tilde: np.ndarray, weight) -> None:
    """Replace uncovered zeros before interpolation so arbitrary phase shifts cancel.

    A single invalid interpolation corner invalidates the full sample. Process
    one z chunk at a time when reading the denominator from disk.
    """
    for start in range(0, len(u_tilde), 64):
        slab = slice(start, start + 64)
        values = np.asarray(weight[slab])
        u_tilde[slab][~np.isfinite(values) | (values <= 0)] = np.nan


def eval_supported_fused(fused, pts, umb, *, s_theta):
    """Do not credit nearest-neighbor extrapolations outside the fused grid."""
    total, values, theta = evaluate_fused_volume(fused, pts, umb, s_theta=s_theta)
    idx = (pts - fused["origin_zyx"]) / fused["step_zyx"]
    valid = np.all((idx >= 0) & (idx <= np.asarray(fused["u_tilde"].shape) - 1.0), axis=1)
    total[~valid] = np.nan
    values[~valid] = np.nan
    return total, values, theta


def eval_fused_relative(fused: dict[str, np.ndarray], p1: np.ndarray, p2: np.ndarray, umb, s_theta: float) -> np.ndarray:
    _, u1, th1 = eval_supported_fused(fused, p1, umb, s_theta=s_theta)
    _, u2, th2 = eval_supported_fused(fused, p2, umb, s_theta=s_theta)
    dth = np.arctan2(np.sin(th2 - th1), np.cos(th2 - th1))
    return (u2 - u1) + float(s_theta) * (dth / (2.0 * math.pi))


def _infer_tiles(scroll, work, checkpoint, roi_zyx, z_vis, s3_ct_url, umb):
    import fsspec
    import zarr

    z0, z1, y0, y1, x0, x1 = roi_zyx
    # A failed fetch must never leave a partially initialized, reusable CT slab.
    ct_shape = (z1 - z0, y1 - y0, x1 - x0)
    ct_path = work / f"{scroll}_ct_{z0}_{z1}_{y0}_{y1}_{x0}_{x1}.dat"
    if not ct_path.exists():
        t_ct = time.perf_counter()
        arr0 = zarr.open(fsspec.get_mapper(s3_ct_url), mode="r")["0"]
        tmp = ct_path.with_suffix(".part")
        slab_mm = np.memmap(tmp, mode="w+", dtype=np.uint8, shape=ct_shape)
        z_strips = [(zz, min(zz + 64, z1)) for zz in range(z0, z1, 64)]

        def _fetch(ab):
            a, b = ab
            return a, b, np.asarray(arr0[a:b, y0:y1, x0:x1], dtype=np.uint8)

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            for a, b, data in ex.map(_fetch, z_strips):
                slab_mm[a - z0 : b - z0] = data
                del data
        slab_mm.flush()
        del slab_mm
        tmp.replace(ct_path)
        gc.collect()
        print(f"[{scroll} CT FETCH] {time.perf_counter()-t_ct:.1f}s rss={current_rss_mb():.0f}MB", flush=True)
    slab = np.memmap(ct_path, mode="r", dtype=np.uint8, shape=ct_shape)
    ct_vis_slice = np.asarray(slab[z_vis - z0], dtype=np.uint8).copy()

    model, _ = load_wsm_v3(checkpoint, device="cuda")
    stride, ts, min_fg_frac = 160, 192, 0.02
    zs = list(range(z0, z1 - ts + 1, stride))
    ys = list(range(y0, y1 - ts + 1, stride))
    xs = list(range(x0, x1 - ts + 1, stride))
    coords = [(zz, yy, xx) for zz in zs for yy in ys for xx in xs]
    origin_zyx = np.array([float(zs[0]), float(ys[0]), float(xs[0])], dtype=np.float64)
    span_zyx = np.array([float(zs[-1] + ts - zs[0]), float(ys[-1] + ts - ys[0]), float(xs[-1] + ts - xs[0])], dtype=np.float64)
    grid_shape = tuple(max(4, int(round(s / 32.0))) for s in span_zyx)
    ray_cfg = WSMRayConfig(margin=16, ray_stride=24, band_thresh=0.35)
    accum = WSMNormalAccumulator(origin_zyx, span_zyx, grid_shape)

    # Disk-backed tile predictions are shared by all methods.
    mm_phi = np.memmap(work / f"{scroll}_phi96.dat", mode="w+", dtype=np.float32, shape=(len(coords), 96, 96, 96))
    mm_band = np.memmap(work / f"{scroll}_band96.dat", mode="w+", dtype=np.float16, shape=(len(coords), 96, 96, 96))
    mm_fg = np.memmap(work / f"{scroll}_fg96.dat", mode="w+", dtype=bool, shape=(len(coords), 96, 96, 96))
    stores_by_idx: dict[int, WindingStoreData] = {}
    stitch_by_idx: dict[int, dict[str, Any]] = {}
    used, skipped = 0, 0
    t_inf = time.perf_counter()

    def _post(tile_idx, zz, yy, xx, phi_t, bp_t, q_t, fg):
        st = extract_rays_from_tile(phi_t, bp_t, q_t, fg, (zz, yy, xx), umb, ray_cfg)
        phi96 = phi_t.reshape(96, 2, 96, 2, 96, 2).mean(axis=(1, 3, 5)).astype(np.float32)
        band96 = bp_t.reshape(96, 2, 96, 2, 96, 2).mean(axis=(1, 3, 5)).astype(np.float16)
        fg96 = fg.reshape(96, 2, 96, 2, 96, 2).any(axis=(1, 3, 5))
        return tile_idx, zz, yy, xx, phi96, band96, fg96, st, q_t, bp_t, fg

    def _collect(future):
        # Aggregate normals in tile order, independent of worker completion order.
        tile_idx, zz, yy, xx, phi96, band96, fg96, st, q_t, bp_t, fg = future.result()
        mm_phi[tile_idx] = phi96
        mm_band[tile_idx] = band96
        mm_fg[tile_idx] = fg96
        accum.add_tile(q_t, bp_t, fg, (zz, yy, xx), margin=16)
        if st.num_rays > 0:
            stores_by_idx[tile_idx] = st
        stitch_by_idx[tile_idx] = {
            "origin_96_zyx": (zz // 2, yy // 2, xx // 2),
            "origin_l0_zyx": (float(zz) + 0.5, float(yy) + 0.5, float(xx) + 0.5),
            "phi_96": mm_phi[tile_idx],
            "band_96": mm_band[tile_idx].astype(np.float32),
            "fg_96": mm_fg[tile_idx],
        }

    in_flight: list[concurrent.futures.Future] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        for idx, (zz, yy, xx) in enumerate(coords):
            cube = np.asarray(slab[zz - z0 : zz - z0 + ts, yy - y0 : yy - y0 + ts, xx - x0 : xx - x0 + ts], dtype=np.uint8)
            fg = cube > 0
            if float(fg.mean()) < min_fg_frac:
                skipped += 1
                continue
            pred = predict_wsm_v3_tile(model, cube, device="cuda", use_bf16=True)
            in_flight.append(ex.submit(_post, idx, zz, yy, xx, pred["phi_192"][0], pred["band_p"][0], pred["Q"][0], fg))
            if len(in_flight) >= 4:
                _collect(in_flight.pop(0))
            used += 1
            if used % 50 == 0 or (idx + 1) == len(coords):
                dt = time.perf_counter() - t_inf
                print(f"  [{scroll} TILE {idx+1}/{len(coords)}] used={used} skip={skipped} rate={used/max(dt,1e-6):.2f}/s rss={current_rss_mb():.0f}MB", flush=True)
        for fut in in_flight:
            _collect(fut)

    # Release the input slab after extracting all active tiles.
    mm_phi.flush()
    mm_band.flush()
    mm_fg.flush()
    del slab
    ct_path.unlink(missing_ok=True)
    gc.collect()

    del model
    torch.cuda.empty_cache()
    gc.collect()

    inf_s = time.perf_counter() - t_inf
    stores = [stores_by_idx[k] for k in sorted(stores_by_idx)]
    stitch_tiles = [stitch_by_idx[k] for k in sorted(stitch_by_idx)]
    del stores_by_idx, stitch_by_idx
    wsm_store = merge_winding_stores(stores)
    del stores
    wsm_nrm, wsm_coh = accum.finalize()
    print(f"[{scroll} EXTRACT DONE] used={used} skip={skipped} rays={wsm_store.num_rays:,} xings={wsm_store.num_crossings:,} in {inf_s:.1f}s rss={current_rss_mb():.0f}MB", flush=True)

    precision = "bf16" if torch.cuda.get_device_capability(0)[0] >= 8 else "fp16"
    meta = {
        "hardware": f"{torch.cuda.get_device_name(0)} ({precision})",
        "tiles_total": len(coords), "tiles_used": used, "tiles_skipped": skipped,
        "inference_s": round(inf_s, 2), "origin_zyx": origin_zyx, "span_zyx": span_zyx,
    }
    return meta, stitch_tiles, wsm_store, wsm_nrm, wsm_coh, ct_vis_slice


def run_scroll_benchmark(
    scroll: str,
    *,
    work: Path,
    checkpoint: Path | None,
    cache_dir: Path | None,
    s_theta_expected: float,
    roi_zyx: tuple[int, int, int, int, int, int],
    z_vis: int,
    step_vis: int,
    s3_ct_url: str,
    hf_v4_url: str | None,
    strong_anchor_only: bool = False,
    workers: int = 1,
    screening_length: int = 8,
    chunk_blend_margin: int = 0,
    poisson_device: str = "auto",
    umb,
    segs_all: list[tuple[str, np.ndarray, np.ndarray]],
) -> dict[str, Any]:
    import zarr

    t_scroll = time.perf_counter()
    work.mkdir(parents=True, exist_ok=True)
    z0, z1, y0, y1, x0, x1 = roi_zyx
    print(f"\n==================== {scroll} v4.2 BENCHMARK ====================", flush=True)
    print(f"[{scroll}] ROI={roi_zyx}, z_vis={z_vis}, segments={len(segs_all)}, pts={sum(int(v.sum()) for _,_,v in segs_all):,}, rss={current_rss_mb():.0f}MB", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if cache_dir is None:
        inputs = _infer_tiles(scroll, work, checkpoint, roi_zyx, z_vis, s3_ct_url, umb)
    else:
        inputs = load_tile_cache(cache_dir, scroll, roi_zyx, z_vis)
    meta, stitch_tiles, wsm_store, wsm_nrm, wsm_coh, ct_vis_slice = inputs
    del inputs
    origin_zyx = np.asarray(meta["origin_zyx"], dtype=np.float64)
    span_zyx = np.asarray(meta["span_zyx"], dtype=np.float64)
    train_store, held_store = split_store_50_50(wsm_store, seed=42)

    # Visualization grid at z_vis
    yy_g, xx_g = np.meshgrid(
        np.arange(y0, y1, step_vis, dtype=np.float64),
        np.arange(x0, x1, step_vis, dtype=np.float64),
        indexing="ij",
    )
    pts_vis = np.stack([np.full(yy_g.size, float(z_vis)), yy_g.ravel(), xx_g.ravel()], axis=-1)
    u_vis = umb(np.array([float(z_vis)]))[0]
    u_mid_96 = (float(u_vis[0]) * 0.5, float(u_vis[1]) * 0.5)

    results: dict[str, Any] = {
        "meta": {
            "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "hardware": meta["hardware"],
            "source": "tile_cache" if cache_dir else "fresh_inference",
            "input_sha256": file_sha256(cache_dir / "cache_meta.json" if cache_dir else checkpoint),
            "solver_device": device,
            "fusion_workers": workers,
            "hf_baseline": hf_v4_url,
            "hf_l2_grid": "vertex: index * 4" if hf_v4_url else None,
            "solver_num_threads": min(torch.get_num_threads(), 12),
            "versions": {
                "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                "torch": torch.__version__, "zarr": zarr.__version__,
            },
            "source_sha256": {
                path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                for path in (
                    Path(__file__),
                    *sorted(Path(__file__).parent.glob("wsm_*metrics.py")),
                    Path(__file__).with_name("wsm_benchmark_inputs.py"),
                    Path(__file__).with_name("eval_verified_patches.py"),
                    *sorted((Path(__file__).resolve().parents[1] / "vesuvius_windsync").glob("*.py")),
                )
            },
            "metrics": {
                "paired": "common finite wt and theta, then largest 4-connected component",
                "pooled": "union of sampled adjacent and exact five-interval pairs",
                "theta0": "both endpoints require >=99% trilinear foreground support",
                "fused": "no extrapolation, all eight interpolation corners must have positive finite weight",
                "heldout_rays": "shared evaluation rays, held out during fitting only for heldout_50pct_rays",
                "matched_mid_z_seam": "finite paired values, center and six neighbors require tile support",
            },
            "scroll": scroll,
            "s_theta_expected": s_theta_expected,
            "roi_zyx": list(roi_zyx),
            "z_vis": z_vis,
            "n_segments": len(segs_all),
            "total_seg_pts": sum(int(v.sum()) for _, _, v in segs_all),
            **{key: meta[key] for key in ("tiles_total", "tiles_used", "tiles_skipped", "inference_s")},
            "wsm_rays": int(wsm_store.num_rays),
            "wsm_crossings": int(wsm_store.num_crossings),
        }
    }
    vis_arrays: dict[str, Any] = {
        "ct_ds": ct_vis_slice[::step_vis, ::step_vis],
        "z_vis": np.int64(z_vis),
        "step_vis": np.int64(step_vis),
        "roi_zyx": np.array(roi_zyx, dtype=np.int64),
        "umb_yx": np.asarray(u_vis, dtype=np.float64),
    }

    # 3. Published v4.0.0 HF baseline
    if hf_v4_url:
        hf_cache = HFV4ContinuousCache(hf_v4_url, roi_zyx, umb, s_theta=s_theta_expected)
        v4_seg = eval_segments_from_wt_th(hf_cache.eval_wt_th, segs_all, s_theta=s_theta_expected)
        v4_ray = eval_ray_scale_and_accuracy(hf_cache.predict_relative, held_store, max_pairs=80_000)
        v4_slp = v4_ray["adj_k1"].get("origin_slope")
        results["baseline_v4_hf"] = {
            "segments": v4_seg,
            "heldout_rays": v4_ray,
            "scale_normalized_seg_std": round(v4_seg["seg_std"] / max(v4_slp, 1e-6), 4) if v4_seg.get("seg_std") and v4_slp else None,
        }
        vis_arrays["w_v4"] = hf_cache.eval_w_total(pts_vis).reshape(yy_g.shape).astype(np.float32)
        del hf_cache
        gc.collect()
        print(f"[{scroll} v4.0 HF] seg_std={v4_seg['seg_std']} acc05={v4_seg['seg_acc05']} slope={v4_slp}", flush=True)

    wsm_tiles = [
        WSMTileData(
            origin_zyx=t["origin_l0_zyx"],
            phi=t["phi_96"],
            band_p=t["band_96"],
            fg_mask=t["fg_96"],
            step_zyx=(2.0, 2.0, 2.0),
            tile_id=i,
        )
        for i, t in enumerate(stitch_tiles)
    ]

    # 4. Run each reference variant separately and free its dense array.
    results["upstream_stitcher"] = {}
    for cm in ("drop_cut", "no_cut", "integer_shift_cut"):
        rss_before = current_rss_mb()
        st = run_upstream_stitcher_lowmem(
            stitch_tiles, umbilicus_96_yx=u_mid_96, cut_mode=cm, s_theta=s_theta_expected
        )
        rss_after = current_rss_mb()
        eval_s = lambda pts, s=st: eval_stitched_phi_at_zyx(s, pts)

        def _eval_s_rel(p1, p2, s=st, mode=cm):
            diff = eval_stitched_phi_at_zyx(s, p2) - eval_stitched_phi_at_zyx(s, p1)
            if mode in ("drop_cut", "integer_shift_cut"):
                u1 = np.asarray(umb(p1[:, 0]), dtype=np.float64)
                u2 = np.asarray(umb(p2[:, 0]), dtype=np.float64)
                a1 = np.arctan2(p1[:, 1] - u1[:, 0], p1[:, 2] - u1[:, 1])
                a2 = np.arctan2(p2[:, 1] - u2[:, 0], p2[:, 2] - u2[:, 1])
                cross = ((a1 > 0) & (a2 < 0) | (a1 < 0) & (a2 > 0)) & (np.abs(a1 - a2) < np.pi)
                diff = np.where(cross, np.nan, diff)
            return diff

        seg_raw = eval_segments_raw_scalar(eval_s, segs_all)

        def _eval_s_wt_th(pts, s=st):
            pv = eval_stitched_phi_at_zyx(s, pts)
            uyx = np.asarray(umb(pts[:, 0]), dtype=np.float64)
            th_0_2pi = np.mod(np.arctan2(pts[:, 1] - uyx[:, 0], pts[:, 2] - uyx[:, 1]), 2.0 * np.pi)
            wt = pv - float(s_theta_expected) * (th_0_2pi / (2.0 * np.pi))
            return wt, th_0_2pi

        upstream_samples = sample_segments(_eval_s_wt_th, segs_all)
        seg_unw = score_segments(upstream_samples, segs_all, s_theta_expected)
        ray_m = eval_ray_scale_and_accuracy(_eval_s_rel, held_store, max_pairs=80_000)
        seam_jump = measure_branch_cut_jump(eval_s, float(z_vis), u_vis, tiles=wsm_tiles)
        slp = ray_m["adj_k1"].get("origin_slope")
        results["upstream_stitcher"][cm] = {
            "stitch_s": st["stitch_s"],
            "rss_delta_mb": round(rss_after - rss_before, 1),
            "dense_grid_shape": list(st["phi_96"].shape),
            "dense_grid_mb_f32": round(st["phi_96"].nbytes / 1e6, 1),
            "z2_stats": st["z2_stats"],
            "offset_stats": st["offset_stats"],
            "seam_stats": st["seam_stats"],
            "theta0_seam_audit": seam_jump,
            "segments_raw": seg_raw,
            "segments_branch_unwrapped": seg_unw,
            "heldout_rays": ray_m,
            "scale_normalized_seg_std_raw": round(seg_raw["seg_std"] / max(slp, 1e-6), 4) if seg_raw.get("seg_std") and slp else None,
            "scale_normalized_seg_std_unwrapped": round(seg_unw["seg_std"] / max(slp, 1e-6), 4) if seg_unw.get("seg_std") and slp else None,
        }
        if cm == "drop_cut":
            st_cut_seg_ref = upstream_samples
            st_cut_seam = st["seam_mid_2d"]
            vis_arrays["w_upstream_cut"] = eval_s(pts_vis).reshape(yy_g.shape).astype(np.float32)
            # Sample seam map onto vis grid
            sm2d = st["seam_mid_2d"]
            o96 = st["origin_96_zyx"]
            cy = (yy_g - 0.5) * 0.5 - o96[1]
            cx = (xx_g - 0.5) * 0.5 - o96[2]
            vis_arrays["seam_upstream_cut"] = scipy.ndimage.map_coordinates(
                np.nan_to_num(sm2d, nan=0.0), [cy.ravel(), cx.ravel()], order=1, mode="nearest"
            ).reshape(yy_g.shape).astype(np.float32)
        elif cm == "integer_shift_cut":
            vis_arrays["w_upstream_intshift"] = eval_s(pts_vis).reshape(yy_g.shape).astype(np.float32)
        print(
            f"[{scroll} UPSTREAM {cm}] {st['stitch_s']}s raw_std={seg_raw['seg_std']}({seg_raw['seg_acc05']}) "
            f"unw_std={seg_unw['seg_std']}({seg_unw['seg_acc05']}) slope={slp} "
            f"seam_med={st['seam_stats']['mid_z_seam_grad_median']} p95={st['seam_stats']['mid_z_seam_grad_p95']} "
            f"theta0_jump={seam_jump.get('jump_median')} rss={current_rss_mb():.0f}MB",
            flush=True,
        )
        del st, eval_s, _eval_s_rel, _eval_s_wt_th
        gc.collect()

    # 5. Evaluate the v4.1 and v4.2 global Hodge fields.
    t_ws = time.perf_counter()
    res_v41 = solve_winding_field_from_wsm(
        wsm_store, umb, wsm_nrm, wsm_coh, origin_zyx, span_zyx,
        cfg=FieldConfig(s_theta="auto", num_threads=min(torch.get_num_threads(), 12)),
        beta_sheet=25.0, lam_sina=1.0, device=device, stage1_solver="aniso_cg",
    )
    dt_v41 = time.perf_counter() - t_ws
    v41_field = res_v41.field
    s_theta_auto = float(v41_field.s_theta)
    v41_seg = eval_segments_from_wt_th(lambda pts: v41_field.evaluate(pts, umb)[1:], segs_all, s_theta=s_theta_auto)
    v41_ray = eval_ray_scale_and_accuracy(lambda p1, p2: v41_field.predict_relative(p1, p2, umb), held_store, max_pairs=80_000)

    # Also test 50/50 strictly disjoint held-out slope on v4.1
    res_v41_tr = solve_winding_field_from_wsm(
        train_store, umb, wsm_nrm, wsm_coh, origin_zyx, span_zyx,
        cfg=FieldConfig(s_theta="auto", num_threads=min(torch.get_num_threads(), 12)),
        beta_sheet=25.0, lam_sina=1.0, device=device, stage1_solver="aniso_cg",
    )
    v41_ho_ray = eval_ray_scale_and_accuracy(lambda p1, p2: res_v41_tr.field.predict_relative(p1, p2, umb), held_store, max_pairs=80_000)
    del res_v41_tr
    v41_ho_slp = v41_ho_ray["adj_k1"].get("origin_slope")
    results["windsync_v41_global"] = {
        "solve_s": round(dt_v41, 2),
        "s_theta_auto": s_theta_auto,
        "intervals_kept_frac": res_v41.stats.get("intervals_kept_frac"),
        "segments": v41_seg,
        "full_rays": v41_ray,
        "heldout_50pct_rays": v41_ho_ray,
        "scale_normalized_seg_std_ho": round(v41_seg["seg_std"] / max(v41_ho_slp, 1e-6), 4) if v41_seg.get("seg_std") and v41_ho_slp else None,
    }
    vis_arrays["w_v41"] = v41_field.evaluate(pts_vis, umb)[0].reshape(yy_g.shape).astype(np.float32)
    print(f"[{scroll} WindSync v4.1 H=24] {dt_v41:.1f}s s_theta={s_theta_auto} seg_std={v41_seg['seg_std']} acc05={v41_seg['seg_acc05']} HO_slope={v41_ho_slp}", flush=True)

    # Test v4.2 P0 fixes on global solver (support_aware eps_fill + skip_coarser_refine_levels)
    t_fix = time.perf_counter()
    res_v42g = solve_winding_field_from_wsm(
        wsm_store, umb, wsm_nrm, wsm_coh, origin_zyx, span_zyx,
        cfg=FieldConfig(s_theta="auto", num_threads=min(torch.get_num_threads(), 12)),
        v4_cfg=AnisoV4Config(
            lam_sina=1.0, beta_rank1=25.0, rho_col_threshold=1e-6, device=device,
            eps_fill_mode="support_aware", skip_coarser_refine_levels=True,
        ),
        stage1_solver="aniso_cg",
    )
    dt_fix = time.perf_counter() - t_fix
    v42g_seg = eval_segments_from_wt_th(lambda pts: res_v42g.field.evaluate(pts, umb)[1:], segs_all, s_theta=float(res_v42g.field.s_theta))
    v42g_ray = eval_ray_scale_and_accuracy(lambda p1, p2: res_v42g.field.predict_relative(p1, p2, umb), held_store, max_pairs=80_000)
    results["windsync_v42_global_p0fixes"] = {
        "solve_s": round(dt_fix, 2),
        "s_theta": float(res_v42g.field.s_theta),
        "segments": v42g_seg,
        "rays": v42g_ray,
    }
    print(f"[{scroll} WindSync v4.2 Global P0-fixes] {dt_fix:.1f}s seg_std={v42g_seg['seg_std']} acc05={v42g_seg['seg_acc05']} slope={v42g_ray['adj_k1'].get('origin_slope')}", flush=True)
    anchor_field = res_v42g.field if strong_anchor_only else v41_field
    s_theta_auto = float(anchor_field.s_theta)
    del res_v42g

    # 6. Hodge-grounded untwisted tile synchronization and streaming fusion.
    del stitch_tiles
    gc.collect()

    mins_l0 = np.min([t.origin_zyx for t in wsm_tiles], axis=0)
    maxs_l0 = np.max([np.asarray(t.origin_zyx) + np.asarray(t.shape_zyx) * 2.0 for t in wsm_tiles], axis=0)
    grid_shape_96 = tuple(int(round((maxs_l0[a] - mins_l0[a]) / 2.0)) for a in range(3))

    z_mid_i = grid_shape_96[0] // 2
    mid_fg = tile_foreground_mid(wsm_tiles, mins_l0, grid_shape_96, z_mid_i)
    v42_configs = [
        ("v42_untwisted_unanchored", False, False, False),
        ("v42_hodge_grounded", True, False, False),
        ("v42_hodge_grounded_octant_split", True, True, False),
        ("v42_hodge_grounded_octant_poisson", True, True, True),
    ]
    if strong_anchor_only:
        v42_configs = [
            ("v42_strong_anchor", True, False, False),
            ("v42_strong_anchor_poisson", True, False, True),
        ]
    results["windsync_v42_sync_fusion"] = {}
    circ_audited = False
    ceiling_done = False

    # Share the same synchronized offsets between matching Poisson and plain arms.
    sync_cache: dict[tuple[bool, bool], Any] = {}

    for tag, use_anchor, use_split, use_poisson in v42_configs:
        t0 = time.perf_counter()
        skey = (use_anchor, use_split)
        if skey not in sync_cache:
            scfg = WSMSyncConfig(
                band_thresh=0.35,
                taper_margin=8,
                anchor_sigma=(0.002 if strong_anchor_only else 0.20) if use_anchor else math.inf,
                enable_octant_split=use_split,
                split_residual_thresh=0.50,
                octant_overlap_vox=4,
                irls_iterations=60 if strong_anchor_only else 12,
            )
            sync_res = synchronize_wsm_tiles(
                wsm_tiles,
                umb,
                s_theta=s_theta_auto,
                global_field=anchor_field if use_anchor else None,
                cfg=scfg,
            )
            sync_s = time.perf_counter() - t0
            sync_cache[skey] = (sync_res, sync_s, scfg)
        else:
            sync_res, sync_s, scfg = sync_cache[skey]

        if not circ_audited:
            circ_audited = True
            radii = (300.0, 500.0, 800.0, 1100.0) if scroll == "PHerc0139" else (300.0, 500.0)
            results["raw_tile_circulation_audit"] = audit_raw_tile_circulation(
                sync_res.tiles, sync_res.signs, umb, z_slice=float(z_vis), radii=radii, n_angles=72
            )
            print(f"[{scroll} RAW TILE CIRCULATION] {results['raw_tile_circulation_audit']}", flush=True)

        t_f = time.perf_counter()
        fcfg = WSMFusionConfig(
            taper_margin=8,
            global_fallback_weight=1e-3 if use_anchor else 0.0,
            enable_screened_poisson=use_poisson,
            screening_length_cells=float(screening_length),
            poisson_cg_iters=60 if screening_length == 12 else 45,
            poisson_tol=1e-4,
            halo_cells=2 * screening_length if use_poisson else 0,
            chunk_shape=(64, 384, 384),
            chunk_blend_margin=chunk_blend_margin if use_poisson else 0,
            poisson_device=poisson_device if use_poisson else "auto",
        )
        # Stream into a private directory. Never clear an existing user Zarr.
        with tempfile.TemporaryDirectory(dir=work) as temp:
            zarr_out = Path(temp) / "fused.zarr"
            stream_stats = stream_fused_to_zarr(
                sync_res.tiles, sync_res.signs, sync_res.offsets, umb,
                s_theta=s_theta_auto, out_zarr_path=zarr_out,
                grid_origin_zyx=mins_l0, grid_shape_zyx=grid_shape_96,
                step_zyx=(2.0, 2.0, 2.0), global_field=anchor_field if use_anchor else None, cfg=fcfg,
                theta_refs=sync_res.theta_refs, workers=workers,
            )
            zg = zarr.open(str(zarr_out), mode="r")
            sm2 = np.asarray(zg["seam_grad_mag"][z_mid_i], dtype=np.float32)
            weight_slab = np.asarray(zg["weight"][z_mid_i - 1:z_mid_i + 2], dtype=np.float32)
            wm2 = weight_slab[1] > 0.0
            common_fg = mid_fg & covered_stencil_mid(weight_slab, fcfg.global_fallback_weight)
            fused = {
                "u_tilde": np.asarray(zg["u_tilde"], dtype=np.float32),
                "origin_zyx": mins_l0.astype(np.float64),
                "step_zyx": np.array([2.0, 2.0, 2.0], dtype=np.float64),
            }
            # Only load weight array transiently when running representation ceiling once!
            if not ceiling_done and tag == "v42_hodge_grounded":
                fused["weight"] = np.asarray(zg["weight"], dtype=np.float32)
            mask_uncovered_voxels(fused["u_tilde"], fused["weight"] if "weight" in fused else zg["weight"])
        fuse_s = time.perf_counter() - t_f

        # Run Representation Ceiling D1/D2 once on native untwisted field!
        if not ceiling_done and tag == "v42_hodge_grounded":
            ceiling_done = True
            results["diagnostic_representation_ceiling"] = eval_representation_ceiling(
                fused, segs_all, umb, s_theta_auto, spacings=(24.0, 12.0)
            )
            fused.pop("weight", None)
            gc.collect()

        candidate_samples = sample_segments(
            lambda pts: eval_supported_fused(fused, pts, umb, s_theta=s_theta_auto)[1:], segs_all,
        )
        seg_m = score_segments(candidate_samples, segs_all, s_theta_auto)
        ray_m = eval_ray_scale_and_accuracy(
            lambda p1, p2, fd=fused: eval_fused_relative(fd, p1, p2, umb, s_theta_auto),
            held_store, max_pairs=80_000,
        )
        seam_jump = measure_branch_cut_jump(
            lambda pts, fd=fused: eval_supported_fused(fd, pts, umb, s_theta=s_theta_auto)[0],
            float(z_vis), u_vis, tiles=wsm_tiles,
        )
        sv = sm2[wm2]
        slp = ray_m["adj_k1"].get("origin_slope")

        entry = {
            "config": {
                "s_theta": s_theta_auto,
                "anchor": ("v42_global_p0fixes" if strong_anchor_only else "v41_global") if use_anchor else None,
                "anchor_sigma": scfg.anchor_sigma if use_anchor else None,
                "irls_iterations": scfg.irls_iterations,
                "enable_octant_split": use_split,
                "global_fallback_weight": fcfg.global_fallback_weight,
                "enable_screened_poisson": use_poisson,
                "halo_cells": fcfg.halo_cells,
                "screening_length_cells": fcfg.screening_length_cells,
                "poisson_cg_iters": fcfg.poisson_cg_iters,
                "poisson_tol": fcfg.poisson_tol,
                "chunk_blend_margin": fcfg.chunk_blend_margin,
                "poisson_device": fcfg.poisson_device,
            },
            "sync_s": round(sync_s, 2),
            "fuse_s": round(fuse_s, 2),
            "total_post_inf_s": round(sync_s + fuse_s, 2),
            "z2_stats": {k: v for k, v in sync_res.z2_stats.items() if not isinstance(v, np.ndarray)},
            "offset_stats": {k: v for k, v in sync_res.offset_stats.items() if not isinstance(v, np.ndarray)},
            "split_stats": {
                k: v for k, v in sync_res.split_stats.items()
                if k not in ("offsets_before", "per_tile_peak_residual", "per_tile_p90_residual")
            },
            "stream_stats": stream_stats,
            "seam_stats": {
                "mid_z_seam_grad_median": round(float(np.median(sv)), 6) if sv.size else None,
                "mid_z_seam_grad_p95": round(float(np.percentile(sv, 95)), 6) if sv.size else None,
                "mid_z_seam_grad_mean": round(float(np.mean(sv)), 6) if sv.size else None,
            },
            "theta0_seam_audit": seam_jump,
            "segments": seg_m,
            "heldout_rays": ray_m,
            "scale_normalized_seg_std": round(seg_m["seg_std"] / max(slp, 1e-6), 4) if seg_m.get("seg_std") and slp else None,
            "paired_vs_upstream_cut": paired_segment_delta(
                st_cut_seg_ref, candidate_samples, segs_all, s_theta_a=s_theta_expected, s_theta_b=s_theta_auto,
            ),
            "matched_mid_z_seam": matched_seam_stats(st_cut_seam, sm2, common_fg),
        }
        results["windsync_v42_sync_fusion"][tag] = entry

        if tag in (
            "v42_hodge_grounded",
            "v42_hodge_grounded_octant_split",
            "v42_hodge_grounded_octant_poisson",
            "v42_strong_anchor",
            "v42_strong_anchor_poisson",
        ):
            vis_arrays[f"w_{tag}"] = eval_supported_fused(fused, pts_vis, umb, s_theta=s_theta_auto)[0].reshape(yy_g.shape).astype(np.float32)
            cy = (yy_g - mins_l0[1]) / 2.0
            cx = (xx_g - mins_l0[2]) / 2.0
            vis_arrays[f"seam_{tag}"] = scipy.ndimage.map_coordinates(
                np.nan_to_num(sm2, nan=0.0), [cy.ravel(), cx.ravel()], order=1, mode="nearest"
            ).reshape(yy_g.shape).astype(np.float32)

        print(
            f"[{scroll} {tag}] sync={sync_s:.1f}s fuse={fuse_s:.1f}s split={entry['split_stats'].get('n_split',0)} "
            f"seg_std={seg_m['seg_std']} acc05={seg_m['seg_acc05']} slope={slp} "
            f"seam_med={entry['seam_stats']['mid_z_seam_grad_median']} p95={entry['seam_stats']['mid_z_seam_grad_p95']} "
            f"paired_wins={entry['paired_vs_upstream_cut']['b_better_count']}",
            flush=True,
        )
        del fused
        gc.collect()

    # Save a deterministic subset of reference overlays for the plate.
    pick_idxs = np.linspace(0, max(len(segs_all) - 1, 0), min(6, len(segs_all)), dtype=int) if segs_all else []
    for k_i, s_i in enumerate(pick_idxs):
        nm, zyx_2d, v2d = segs_all[int(s_i)]
        pts = zyx_2d[v2d]
        m = np.abs(pts[:, 0] - z_vis) <= 10.0
        if int(m.sum()) >= 10:
            vis_arrays[f"seg_{k_i}_xy"] = np.stack([pts[m, 2] - x0, pts[m, 1] - y0], axis=-1).astype(np.float32)

    npz_out = work / f"{scroll.lower()}_v42_midslice.npz"
    np.savez_compressed(npz_out, **vis_arrays)
    results["meta"]["total_scroll_s"] = round(time.perf_counter() - t_scroll, 2)
    results["meta"]["peak_rss_mb"] = round(rss_mb(), 1)
    json_out = work / f"{scroll.lower()}_v42_head_to_head.json"
    json_out.write_text(json.dumps(results, indent=2) + "\n")
    print(f"[{scroll} SAVED] {json_out} + {npz_out} ({npz_out.stat().st_size/1e6:.2f} MB) peak_rss={rss_mb():.0f}MB", flush=True)
    return results


def main():
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scroll", choices=["PHerc0800", "PHerc0139", "both"], default="both")
    ap.add_argument("--output-dir", type=Path, default=Path("v42_two_scroll_out"))
    inputs = ap.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--checkpoint", type=Path, help="Atlas v14 winding_surface_model_v3.pt for CUDA inference")
    inputs.add_argument("--cache-dir", type=Path, help="Read-only tile cache directory containing cache_meta.json")
    ap.add_argument("--segments-dir", type=Path, help="Read-only segment directories for one scroll (no S3 listing)")
    ap.add_argument("--skip-hf", action="store_true", help="Omit the published v4.0 HF comparison")
    ap.add_argument("--workers", type=int, default=1, help="Concurrent fusion chunks (memory grows with workers)")
    ap.add_argument("--chunk-blend-margin", type=int, default=0,
                    help="Overlap margin in cells for Poisson arms (default 0, disjoint chunks)")
    ap.add_argument("--poisson-device", choices=("auto", "cpu", "cuda"), default="auto",
                    help="Screened Poisson solver device (default auto)")
    ap.add_argument("--strong-anchor-only", action="store_true",
                    help="Replace the four standard arms with the two strong v4.2 anchor ablations")
    ap.add_argument("--screening-length", type=int, choices=(8, 12), default=8,
                    help="Poisson length in cells. The 12-cell ablation uses a 24-cell halo and 60 CG iterations.")
    args = ap.parse_args()
    if args.screening_length != 8 and not args.strong_anchor_only:
        ap.error("--screening-length 12 requires --strong-anchor-only")
    if args.workers < 1:
        ap.error("--workers must be positive")
    if args.chunk_blend_margin < 0:
        ap.error("--chunk-blend-margin must be nonnegative")
    if args.cache_dir and args.scroll == "both":
        ap.error("--cache-dir requires a single scroll")
    if args.segments_dir and args.scroll == "both":
        ap.error("--segments-dir requires a single scroll")
    if args.checkpoint:
        if not args.checkpoint.is_file():
            ap.error(f"missing checkpoint: {args.checkpoint}")
        if not torch.cuda.is_available():
            ap.error("fresh WSM inference requires CUDA. Use --cache-dir for CPU evaluation")

    t_all = time.perf_counter()
    root = args.output_dir / "strong_anchor" if args.strong_anchor_only else args.output_dir
    if args.screening_length == 12:
        root = args.output_dir / "strong_anchor_12"
    summary: dict[str, Any] = {"date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

    for scroll in ("PHerc0800", "PHerc0139"):
        if args.scroll not in ("both", scroll):
            continue
        work = root / scroll.lower()
        work.mkdir(parents=True, exist_ok=True)
        if scroll == "PHerc0800":
            roi = (11392, 12224, 5120, 7072, 2816, 4448)
            z_vis, step, sense = 11808, 2, -1.0
            volume = "20250521135224-8.640um-1.2m-116keV-masked.zarr"
            umb_name = "PHerc0800_umbilicus.json"
        else:
            roi = (4640, 4992, 1408, 4800, 1280, 4992)
            z_vis, step, sense = 4816, 4, +1.0
            volume = "20250728140407-9.362um-1.2m-113keV-masked.zarr"
            umb_name = "PHerc0139_umbilicus_20250728.json"
        if args.cache_dir:
            meta = json.loads((args.cache_dir / "cache_meta.json").read_text())
            roi, z_vis = tuple(meta["roi_zyx"]), int(meta["z_vis"])
            umb_path = args.cache_dir / umb_name
        else:
            umb_path = download_umbilicus(scroll, work / umb_name)
        segments = load_segments(scroll, args.segments_dir or work / "segs", roi, offline=bool(args.segments_dir))
        hf_url = (
            "https://huggingface.co/datasets/mevlanayalcin/vesuvius-windsync-scrolls/resolve/"
            f"4470f6d686fdd151b311d76aa70eefb51140d21c/v4/{scroll}/winding_field_vc3d.ome.zarr"
        )
        summary[scroll] = run_scroll_benchmark(
            scroll, work=work, checkpoint=args.checkpoint, cache_dir=args.cache_dir,
            s_theta_expected=sense, roi_zyx=roi, z_vis=z_vis, step_vis=step,
            s3_ct_url=f"{BASE}{scroll}/volumes/{volume}",
            hf_v4_url=None if args.skip_hf else hf_url,
            umb=load_umbilicus(umb_path), segs_all=segments,
            strong_anchor_only=args.strong_anchor_only, workers=args.workers,
            screening_length=args.screening_length,
            chunk_blend_margin=args.chunk_blend_margin, poisson_device=args.poisson_device,
        )
        gc.collect()
        torch.cuda.empty_cache()

    summary["total_elapsed_s"] = round(time.perf_counter() - t_all, 2)
    summary["peak_rss_mb"] = round(rss_mb(), 1)
    (root / f"v42_{args.scroll.lower()}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[ALL BENCHMARKS COMPLETE ({args.scroll})] total_s={time.perf_counter()-t_all:.1f}s peak_rss={rss_mb():.0f}MB", flush=True)


if __name__ == "__main__":
    main()
