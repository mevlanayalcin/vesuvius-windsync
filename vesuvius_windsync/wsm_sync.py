"""WindSync v4.2: Untwisted Helmholtz-Hodge topology-synchronized tile graph + octant splitting.

Each WSM v3 tile is lifted to a branch-cut-free continuous azimuth ``theta_lifted`` and
untwisted into ``psi_t = sigma_t * phi_t - s_theta * theta_lifted_t / (2*pi)``.
Overlapping tiles then agree on ``psi_t + c_t`` with no ``+-pi`` seam, and the grounded
robust graph solver recovers the global single-valued potential ``U_tilde`` around the
full 360-degree spiral.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

from vesuvius_windsync.field import WindingField

__all__ = [
    "WSMTileData",
    "WSMSyncConfig",
    "WSMSyncResult",
    "raised_cosine_taper_3d",
    "compute_tile_theta_ref",
    "lift_tile_angles",
    "untwist_tile_phase",
    "build_overlap_graph",
    "weighted_huber_location",
    "estimate_tile_signs",
    "solve_grounded_offsets",
    "split_high_residual_tiles",
    "synchronize_wsm_tiles",
]


@dataclass
class WSMTileData:
    """One physical WSM tile on a regular 3D grid (``tile_id`` should be unique per tile)."""

    origin_zyx: tuple[float, float, float]
    phi: np.ndarray
    band_p: np.ndarray
    fg_mask: np.ndarray
    step_zyx: tuple[float, float, float] = (2.0, 2.0, 2.0)
    tile_id: int = 0
    parent_id: int | None = None

    @property
    def shape_zyx(self) -> tuple[int, int, int]:
        return tuple(int(v) for v in self.phi.shape)  # type: ignore[return-value]


@dataclass(frozen=True)
class WSMSyncConfig:
    """Configuration for untwisted topology-synchronized tile fusion."""

    band_thresh: float = 0.35
    taper_margin: int = 8
    z2_min_alignment: float = 0.25
    eta_global_sign: float = 0.5
    overlap_huber: float = 0.15
    anchor_huber: float = 0.35
    anchor_sigma: float = 0.20
    irls_iterations: int = 12
    min_overlap_weight: float = 4.0
    umb_exclude_radius: float = 32.0
    # Opt-in octant splitting: lowers median SEG std on dense slabs (PHerc0800: 0.1932 -> 0.1876 w
    # with Poisson, paired 2/6 segs), while False preserves overlap bridges across sparse fractured
    # full-360 scrolls (PHerc0139: 34/37 paired wins, 0.5067 w / 72.57%).
    enable_octant_split: bool = False
    split_residual_thresh: float = 0.50
    octant_overlap_vox: int = 4
    octant_internal_tie_weight: float = 2.0
    prior_weight: float = 1e-6

    @property
    def offset_irls_iters(self) -> int:
        """Alias for the offset solver's existing ``irls_iterations`` option."""
        return self.irls_iterations

    @classmethod
    def strong_preset(cls, **overrides) -> WSMSyncConfig:
        """Use the strong global anchor with 60 offset IRLS iterations."""
        if "offset_irls_iters" in overrides:
            if "irls_iterations" in overrides:
                raise TypeError("specify only one of offset_irls_iters and irls_iterations")
            overrides["irls_iterations"] = overrides.pop("offset_irls_iters")
        options = dict(anchor_sigma=0.002, irls_iterations=60, enable_octant_split=False)
        return cls(**{**options, **overrides})


@dataclass
class WSMSyncResult:
    """Result of :func:`synchronize_wsm_tiles`."""

    tiles: list[WSMTileData]
    signs: np.ndarray
    offsets: np.ndarray
    s_theta: float
    z2_stats: dict[str, Any]
    offset_stats: dict[str, Any]
    split_stats: dict[str, Any]
    theta_refs: np.ndarray | None = None


_TAPER_CACHE: dict[tuple[tuple[int, int, int], int], np.ndarray] = {}
_TAPER_LOCK = threading.Lock()


def raised_cosine_taper_3d(shape_zyx: tuple[int, int, int], margin: int = 8) -> np.ndarray:
    """Cached 3D separable raised-cosine taper (smoothly ramped over outer ``margin`` voxels; strictly positive)."""

    key = (tuple(int(v) for v in shape_zyx), int(margin))
    with _TAPER_LOCK:
        cached = _TAPER_CACHE.get(key)
        if cached is not None:
            return cached
        axes = [_taper_axis(n, key[1]) for n in key[0]]
        out = (axes[0][:, None, None] * axes[1][None, :, None] * axes[2][None, None, :]).astype(np.float32)
        if len(_TAPER_CACHE) > 64:
            _TAPER_CACHE.clear()
        _TAPER_CACHE[key] = out
        return out


def _taper_axis(n: int, margin: int) -> np.ndarray:
    """Smooth raised-cosine ramp over outer ``margin`` voxels (strictly positive interior & overlap).

    Matches upstream ``ScrollPrize/villa`` ``tiled_stitch.py`` so two tiles of size ``N`` with
    stride ``N - 2*margin`` (e.g. ``N=96, stride=80, margin=8``, 16-voxel overlap) have strictly
    positive overlap product ``taper_i * taper_j > 0`` across the entire overlap slab.
    """
    if n <= 0:
        return np.zeros(0, dtype=np.float64)
    m = int(margin)
    if m <= 0:
        return np.ones(n, dtype=np.float64)
    idx = np.arange(n, dtype=np.float64)
    dist = np.minimum(idx, float(n - 1) - idx)
    frac = np.clip((dist + 0.5) / float(m), 0.0, 1.0)
    return np.sin(0.5 * math.pi * frac) ** 2


def _umbilicus_rows(umbilicus_fn: Callable[[Any], np.ndarray], z_vals: np.ndarray) -> np.ndarray:
    z = np.asarray(z_vals, dtype=np.float64).reshape(-1)
    if z.size == 0:
        return np.zeros((0, 2), dtype=np.float64)
    uy = np.asarray(umbilicus_fn(z), dtype=np.float64)
    if uy.ndim == 1:
        uy = uy[None, :]
    if uy.shape[0] == 1 and z.size > 1:
        uy = np.repeat(uy, z.size, axis=0)
    if uy.shape[0] != z.size:
        raise ValueError(f"umbilicus_fn returned {uy.shape[0]} rows for {z.size} z samples")
    return uy


def compute_tile_theta_ref(
    origin_zyx: Sequence[float],
    shape_zyx: Sequence[int],
    step_zyx: Sequence[float],
    umbilicus_fn: Callable[[Any], np.ndarray],
    *,
    umb_exclude_radius: float = 32.0,
) -> tuple[float, bool]:
    """Compute canonical full-grid circular-mean reference azimuth ``(theta_ref, crosses_umbilicus)``.

    Shared identically by ``wsm_sync.lift_tile_angles`` and ``wsm_fusion`` so sync and fusion
    never disagree by ``+-2*pi`` on tiles straddling the ``theta = +-pi`` ray.
    """

    _, _, crosses, ref = _tile_angles(
        origin_zyx, shape_zyx, step_zyx, umbilicus_fn, umb_exclude_radius
    )
    return ref, crosses


def _tile_coordinates(
    origin_zyx: Sequence[float],
    shape_zyx: Sequence[int],
    step_zyx: Sequence[float],
    umbilicus_fn: Callable[[Any], np.ndarray],
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Return separable signed radii and the physical umbilicus-in-box test."""
    origin = np.asarray(origin_zyx, dtype=np.float64).reshape(3)
    shape = tuple(int(v) for v in shape_zyx)
    step = np.asarray(step_zyx, dtype=np.float64).reshape(3)
    z_vals = origin[0] + np.arange(shape[0], dtype=np.float64) * step[0]
    y_vals = origin[1] + np.arange(shape[1], dtype=np.float64) * step[1]
    x_vals = origin[2] + np.arange(shape[2], dtype=np.float64) * step[2]
    uyx = _umbilicus_rows(umbilicus_fn, z_vals)
    dy = y_vals[None, :, None] - uyx[:, 0:1, None]
    dx = x_vals[None, None, :] - uyx[:, 1:2, None]
    y_min, y_max = float(y_vals[0]), float(y_vals[-1])
    x_min, x_max = float(x_vals[0]), float(x_vals[-1])
    in_box = (
        (uyx[:, 0] >= y_min)
        & (uyx[:, 0] <= y_max)
        & (uyx[:, 1] >= x_min)
        & (uyx[:, 1] <= x_max)
    )
    return dy, dx, bool(np.any(in_box))


def _tile_crosses_umbilicus(
    tile: WSMTileData,
    umbilicus_fn: Callable[[Any], np.ndarray],
    umb_exclude_radius: float,
) -> bool:
    """Exact exclusion test without allocating the full 3-D azimuth and radius grids.

    For each z the nearest voxel uses the nearest y and x independently.
    """
    dy, dx, in_box = _tile_coordinates(tile.origin_zyx, tile.shape_zyx, tile.step_zyx, umbilicus_fn)
    nearest = np.hypot(np.min(np.abs(dy), axis=(1, 2)), np.min(np.abs(dx), axis=(1, 2)))
    return in_box or not bool(np.all(nearest >= float(umb_exclude_radius)))


def _tile_angles(
    origin_zyx: Sequence[float],
    shape_zyx: Sequence[int],
    step_zyx: Sequence[float],
    umbilicus_fn: Callable[[Any], np.ndarray],
    umb_exclude_radius: float,
) -> tuple[np.ndarray, np.ndarray, bool, float]:
    """Compute valid support and canonical reference once per native tile."""
    dy, dx, in_box = _tile_coordinates(origin_zyx, shape_zyx, step_zyx, umbilicus_fn)
    th = np.arctan2(dy, dx)
    valid = np.hypot(dy, dx) >= float(umb_exclude_radius)
    crosses_umbilicus = in_box or not bool(np.all(valid))

    th_v = th[valid] if np.any(valid) and not np.all(valid) else th
    theta_ref = float(math.atan2(float(np.mean(np.sin(th_v))), float(np.mean(np.cos(th_v)))))
    return th, valid, crosses_umbilicus, theta_ref


def _lift_angles(th: np.ndarray, theta_ref: float) -> np.ndarray:
    delta = th - theta_ref
    return theta_ref + np.arctan2(np.sin(delta), np.cos(delta))


def lift_tile_angles(
    origin_zyx: Sequence[float],
    shape_zyx: Sequence[int],
    step_zyx: Sequence[float],
    umbilicus_fn: Callable[[Any], np.ndarray],
    *,
    umb_exclude_radius: float = 32.0,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Lift tile azimuth to a smooth branch-cut-free field around a tile reference angle.

    Returns ``(theta_lifted, valid, crosses_umbilicus)``.
    """

    th, valid, crosses, theta_ref = _tile_angles(
        origin_zyx, shape_zyx, step_zyx, umbilicus_fn, umb_exclude_radius
    )
    return _lift_angles(th, theta_ref), valid, crosses


def untwist_tile_phase(
    phi: np.ndarray,
    sign: int | float,
    theta_lifted: np.ndarray,
    s_theta: float,
) -> np.ndarray:
    """Return untwisted potential ``psi = sign * phi - s_theta * theta_lifted / (2*pi)``."""

    return float(sign) * np.asarray(phi, dtype=np.float64) - float(s_theta) * (
        np.asarray(theta_lifted, dtype=np.float64) / (2.0 * math.pi)
    )


def weighted_huber_location(
    diff: np.ndarray,
    weights: np.ndarray,
    *,
    beta: float = 0.15,
    n_iter: int = 24,
    max_samples: int = 16384,
) -> float:
    """Exact weighted Huber M-estimator via bracketed bisection (strided thinning for large overlaps)."""

    d = np.asarray(diff, dtype=np.float64).ravel()
    w = np.asarray(weights, dtype=np.float64).ravel()
    if max_samples > 0 and d.size > max_samples * 2:
        step = max(1, d.size // max_samples)
        # A periodic foreground mask can lie wholly between stride samples.
        # Never turn a measured edge into a spurious zero-offset constraint.
        ds, ws = d[::step], w[::step]
        if np.any(np.isfinite(ds) & np.isfinite(ws) & (ws > 0.0)):
            d, w = ds, ws
    finite = np.isfinite(d) & np.isfinite(w) & (w > 0.0)
    if not np.any(finite):
        return 0.0
    d_act = d[finite]
    w_act = w[finite]
    lo_c = float(np.min(d_act))
    hi_c = float(np.max(d_act))
    inv_b = 1.0 / max(float(beta), 1e-6)
    for _ in range(max(1, int(n_iter))):
        mid_c = 0.5 * (lo_c + hi_c)
        if float(np.sum(w_act * np.clip((d_act - mid_c) * inv_b, -1.0, 1.0))) > 0.0:
            lo_c = mid_c
        else:
            hi_c = mid_c
    return 0.5 * (lo_c + hi_c)


def _tile_bounds(tile: WSMTileData) -> tuple[np.ndarray, np.ndarray]:
    origin = np.asarray(tile.origin_zyx, dtype=np.float64).reshape(3)
    shape = np.asarray(tile.shape_zyx, dtype=np.float64)
    step = np.asarray(tile.step_zyx, dtype=np.float64).reshape(3)
    return origin, origin + shape * step


def build_overlap_graph(
    tiles: Sequence[WSMTileData],
    *,
    min_overlap_vox: int = 4,
) -> list[tuple[int, int, tuple[slice, slice, slice], tuple[slice, slice, slice]]]:
    """Return pairwise overlapping tile slices using an O(T) 3D spatial hash grid."""

    n = len(tiles)
    if n == 0:
        return []
    bounds = [_tile_bounds(t) for t in tiles]
    extents = [b[1] - b[0] for b in bounds]
    cell_phys = max(float(np.max(e)) for e in extents)
    cell_phys = max(cell_phys, 1e-9)

    buckets: dict[tuple[int, int, int], list[int]] = {}
    for i, (lo, _hi) in enumerate(bounds):
        key = tuple(int(math.floor(float(lo[a]) / cell_phys)) for a in range(3))
        buckets.setdefault(key, []).append(i)

    overlaps: list[tuple[int, int, tuple[slice, slice, slice], tuple[slice, slice, slice]]] = []
    seen: set[tuple[int, int]] = set()
    for key, idxs in buckets.items():
        cand: list[int] = []
        for dz in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    cand.extend(buckets.get((key[0] + dz, key[1] + dy, key[2] + dx), ()))
        for i in idxs:
            for j in cand:
                if j <= i or (i, j) in seen:
                    continue
                seen.add((i, j))
                ov = _overlap_slices(tiles, bounds, i, j, min_overlap_vox=min_overlap_vox)
                if ov is not None:
                    overlaps.append((i, j, ov[0], ov[1]))
    overlaps.sort(key=lambda item: (item[0], item[1]))
    return overlaps


def _overlap_slices(
    tiles: Sequence[WSMTileData],
    bounds: Sequence[tuple[np.ndarray, np.ndarray]],
    i: int,
    j: int,
    *,
    min_overlap_vox: int = 4,
) -> tuple[tuple[slice, slice, slice], tuple[slice, slice, slice]] | None:
    """Convert the physical bounding-box intersection of tiles i,j into grid slices."""

    lo_i, hi_i = bounds[i]
    lo_j, hi_j = bounds[j]
    step_i = np.asarray(tiles[i].step_zyx, dtype=np.float64).reshape(3)
    step_j = np.asarray(tiles[j].step_zyx, dtype=np.float64).reshape(3)
    if not np.allclose(step_i, step_j, rtol=1e-4, atol=1e-6):
        return None
    shape_i = np.asarray(tiles[i].shape_zyx, dtype=np.int64)
    shape_j = np.asarray(tiles[j].shape_zyx, dtype=np.int64)

    # Voxel k of tile t sits at physical coordinate lo_t + k * step_t.  Require matching step and
    # physically aligned voxel centers (within 1e-3 voxel) so misaligned lattices never pair by index.
    eps = 1e-3
    sl_i: list[slice] = []
    sl_j: list[slice] = []
    for a in range(3):
        si = float(step_i[a])
        sj = float(step_j[a])
        # tile j's voxel-center span, expressed in tile i's index coordinates.
        j_lo = float(lo_j[a])
        j_hi = float(lo_j[a] + (int(shape_j[a]) - 1) * sj)
        start_i = max(0, int(math.ceil((j_lo - float(lo_i[a])) / si - eps)))
        end_i = min(int(shape_i[a]), int(math.floor((j_hi - float(lo_i[a])) / si + eps)) + 1)
        i_lo = float(lo_i[a])
        i_hi = float(lo_i[a] + (int(shape_i[a]) - 1) * si)
        start_j = max(0, int(math.ceil((i_lo - float(lo_j[a])) / sj - eps)))
        end_j = min(int(shape_j[a]), int(math.floor((i_hi - float(lo_j[a])) / sj + eps)) + 1)
        if end_i - start_i < int(min_overlap_vox) or end_j - start_j < int(min_overlap_vox):
            return None
        if end_i - start_i != end_j - start_j:
            return None
        pos_i0 = float(lo_i[a]) + float(start_i) * si
        pos_j0 = float(lo_j[a]) + float(start_j) * sj
        # A small step mismatch can accumulate across a nested tile. The
        # centre error is affine, so its maximum occurs at an endpoint.
        pos_i1 = i_lo + (end_i - 1) * si
        pos_j1 = j_lo + (end_j - 1) * sj
        if max(abs(pos_i0 - pos_j0), abs(pos_i1 - pos_j1)) > eps * min(si, sj):
            return None
        sl_i.append(slice(start_i, end_i))
        sl_j.append(slice(start_j, end_j))
    return (sl_i[0], sl_i[1], sl_i[2]), (sl_j[0], sl_j[1], sl_j[2])


def _tile_gradient(phi: np.ndarray, step_zyx: Sequence[float]) -> np.ndarray:
    phi32 = np.asarray(phi, dtype=np.float32)
    step = np.asarray(step_zyx, dtype=np.float32).reshape(3)
    grads = []
    for axis in range(3):
        if phi32.shape[axis] >= 2:
            grads.append(np.gradient(phi32, float(step[axis]), axis=axis))
        else:
            grads.append(np.zeros_like(phi32, dtype=np.float32))
    return np.stack(grads, axis=0)


def _global_ref_subsampled(
    tile: WSMTileData,
    global_field: WindingField,
    umbilicus_fn: Callable[[Any], np.ndarray] | None,
    stride: int = 1,
) -> np.ndarray:
    shape = tile.shape_zyx
    origin = np.asarray(tile.origin_zyx, dtype=np.float64).reshape(3)
    step = np.asarray(tile.step_zyx, dtype=np.float64).reshape(3)
    s = max(1, int(stride))
    z = origin[0] + np.arange(0, shape[0], s, dtype=np.float64) * step[0]
    y = origin[1] + np.arange(0, shape[1], s, dtype=np.float64) * step[1]
    x = origin[2] + np.arange(0, shape[2], s, dtype=np.float64) * step[2]
    Z, Y, X = np.meshgrid(z, y, x, indexing="ij")
    pts = np.stack((Z.ravel(), Y.ravel(), X.ravel()), axis=-1)
    if umbilicus_fn is None:
        ref = global_field._get_w_interp()(pts)
    else:
        ref = global_field.evaluate(pts, umbilicus_fn)[1]
    return np.asarray(ref, dtype=np.float64).reshape(len(z), len(y), len(x))


def _global_ref(tile: WSMTileData, global_field: WindingField, umbilicus_fn: Callable[[Any], np.ndarray] | None) -> np.ndarray:
    return _global_ref_subsampled(tile, global_field, umbilicus_fn, stride=1)


def _radial_ref(tile: WSMTileData, umbilicus_fn: Callable[[Any], np.ndarray]) -> np.ndarray:
    shape = tile.shape_zyx
    origin = np.asarray(tile.origin_zyx, dtype=np.float64).reshape(3)
    step = np.asarray(tile.step_zyx, dtype=np.float64).reshape(3)
    z = origin[0] + np.arange(shape[0], dtype=np.float64) * step[0]
    y = origin[1] + np.arange(shape[1], dtype=np.float64) * step[1]
    x = origin[2] + np.arange(shape[2], dtype=np.float64) * step[2]
    uyx = _umbilicus_rows(umbilicus_fn, z)
    dy = y[None, :, None] - uyx[:, 0:1, None]
    dx = x[None, None, :] - uyx[:, 1:2, None]
    r = np.maximum(np.hypot(dy, dx), 1e-9)
    return np.broadcast_to(r, shape).astype(np.float64)


def _alignment_with_ref(
    tile: WSMTileData,
    ref: np.ndarray,
    taper: np.ndarray,
    band_frac: np.ndarray,
    fg: np.ndarray,
) -> float:
    grad_phi = _tile_gradient(np.asarray(tile.phi, dtype=np.float64), tile.step_zyx)
    ref64 = np.asarray(ref, dtype=np.float64)
    if ref64.shape == tile.shape_zyx:
        ref_grad = _tile_gradient(ref64, tile.step_zyx)
    elif ref64.shape == (3,) + tile.shape_zyx:
        ref_grad = ref64
    else:
        return 0.0
    w = taper.astype(np.float64) * band_frac.astype(np.float64) * fg.astype(np.float64)
    denom = float(np.sum(w))
    if denom <= 1e-12:
        return 0.0
    # Alignment of unit direction fields (normalized per-voxel) weighted by support; for a degenerate
    # constant gradient field, fall back to gradient dot product normalized by its magnitude.
    dot = np.sum(grad_phi * ref_grad, axis=0)
    gnorm2 = np.sum(grad_phi * grad_phi, axis=0)
    rnorm2 = np.sum(ref_grad * ref_grad, axis=0)
    live = (gnorm2 > 1e-18) & (rnorm2 > 1e-18)
    num = float(np.sum(w[live] * dot[live]))
    den = float(np.sum(w[live] * np.sqrt(gnorm2[live] * rnorm2[live])))
    if den > 1e-12:
        return float(num / den)
    # Fallback: global cosine between mean gradients.
    m1 = np.sum(grad_phi * w[None], axis=(1, 2, 3))
    m2 = np.sum(ref_grad * w[None], axis=(1, 2, 3))
    n1 = float(np.linalg.norm(m1))
    n2 = float(np.linalg.norm(m2))
    if n1 <= 1e-12 or n2 <= 1e-12:
        return 0.0
    return float(np.dot(m1, m2) / (n1 * n2))


def estimate_tile_signs(
    tiles: Sequence[WSMTileData],
    overlaps: Sequence[tuple[int, int, tuple[slice, slice, slice], tuple[slice, slice, slice]]],
    *,
    umbilicus_fn: Callable[[Any], np.ndarray] | None = None,
    global_field: WindingField | None = None,
    cfg: WSMSyncConfig | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Solve Z2 sign synchronization on nodes ``0..N`` (node 0 pinned to +1)."""

    c = cfg if cfg is not None else WSMSyncConfig()
    n = len(tiles)
    if n == 0:
        return np.zeros(0, dtype=np.int8), {
            "edges": 0,
            "frustrated": 0,
            "frustrated_frac": 0.0,
            "components": 0,
            "ground_edges": 0,
        }

    tapers = [raised_cosine_taper_3d(t.shape_zyx, c.taper_margin) for t in tiles]

    # node 0 is the ground node; tile t occupies node t+1.
    # Edge polarity s_ij ∈ {+1, -1} encodes the required sign relation sigma_i * sigma_j = s_ij.
    edges: list[tuple[int, int, int, float]] = []
    for i, j, sl_i, sl_j in overlaps:
        ti, tj = tiles[i], tiles[j]
        ov_sh = tuple(sl_i[a].stop - sl_i[a].start for a in range(3))
        ds = tuple(2 if ov_sh[a] >= 16 else 1 for a in range(3))
        sub_i = tuple(slice(sl_i[a].start, sl_i[a].stop, ds[a]) for a in range(3))
        sub_j = tuple(slice(sl_j[a].start, sl_j[a].stop, ds[a]) for a in range(3))
        w = (
            tapers[i][sub_i]
            * tapers[j][sub_j]
            * ((np.asarray(ti.band_p, dtype=np.float32)[sub_i] > float(c.band_thresh))
               & (np.asarray(tj.band_p, dtype=np.float32)[sub_j] > float(c.band_thresh))
               & np.asarray(ti.fg_mask, dtype=bool)[sub_i]
               & np.asarray(tj.fg_mask, dtype=bool)[sub_j]).astype(np.float32)
        )
        if float(np.sum(w)) <= 1e-12:
            continue
        step_i_ds = tuple(float(ti.step_zyx[a]) * ds[a] for a in range(3))
        step_j_ds = tuple(float(tj.step_zyx[a]) * ds[a] for a in range(3))
        gi = _tile_gradient(np.asarray(ti.phi, dtype=np.float32)[sub_i], step_i_ds)
        gj = _tile_gradient(np.asarray(tj.phi, dtype=np.float32)[sub_j], step_j_ds)
        dot = np.sum(gi * gj, axis=0)
        nrm_i = np.sqrt(np.sum(gi * gi, axis=0))
        nrm_j = np.sqrt(np.sum(gj * gj, axis=0))
        live = (w > 0.0) & (nrm_i > 1e-7) & (nrm_j > 1e-7)
        if not np.any(live):
            continue
        w_l = w[live].astype(np.float64)
        cos_l = np.clip((dot[live] / (nrm_i[live] * nrm_j[live])).astype(np.float64), -1.0, 1.0)
        w_sum = float(np.sum(w_l))
        align = float(np.sum(w_l * cos_l) / max(w_sum, 1e-12))
        weight = w_sum * float(ds[0] * ds[1] * ds[2])
        if weight <= 0.0:
            continue
        edges.append((i + 1, j + 1, 1 if align >= 0.0 else -1, weight * abs(align)))

    ground_edges = 0
    for t_idx, tile in enumerate(tiles):
        s_g = 4 if min(tile.shape_zyx) >= 48 else 1
        sl_g = (slice(None, None, s_g), slice(None, None, s_g), slice(None, None, s_g))
        step_g = tuple(float(tile.step_zyx[a]) * s_g for a in range(3))
        sub_tile = WSMTileData(
            origin_zyx=tile.origin_zyx,
            phi=np.asarray(tile.phi, dtype=np.float32)[sl_g],
            band_p=np.asarray(tile.band_p, dtype=np.float32)[sl_g],
            fg_mask=np.asarray(tile.fg_mask, dtype=bool)[sl_g],
            step_zyx=step_g,
            tile_id=tile.tile_id,
        )
        taper_g = tapers[t_idx][sl_g]
        band_g = (sub_tile.band_p > float(c.band_thresh)).astype(np.float32)
        if umbilicus_fn is not None and _tile_crosses_umbilicus(tile, umbilicus_fn, c.umb_exclude_radius):
            continue
        if global_field is not None:
            ref_u = _global_ref_subsampled(tile, global_field, umbilicus_fn, stride=s_g)
            if umbilicus_fn is not None:
                th_l, vl, cr = lift_tile_angles(
                    sub_tile.origin_zyx,
                    sub_tile.shape_zyx,
                    sub_tile.step_zyx,
                    umbilicus_fn,
                    umb_exclude_radius=c.umb_exclude_radius,
                )
                if cr or not np.any(vl):
                    continue
                ref = ref_u + float(global_field.s_theta) * th_l / (2.0 * math.pi)
                fg_eff = sub_tile.fg_mask & vl
            else:
                ref = ref_u
                fg_eff = sub_tile.fg_mask
            align = _alignment_with_ref(sub_tile, ref, taper_g, band_g, fg_eff)
        elif umbilicus_fn is not None:
            ref = _radial_ref(sub_tile, umbilicus_fn)
            fg_eff = sub_tile.fg_mask & (ref >= float(c.umb_exclude_radius))
            align = _alignment_with_ref(sub_tile, ref, taper_g, band_g, fg_eff)
        else:
            continue
        weight = float(c.eta_global_sign) * abs(align)
        if not np.isfinite(weight) or weight <= 0.0 or abs(align) < float(c.z2_min_alignment):
            continue
        desired = 1 if align >= 0.0 else -1
        edges.append((0, t_idx + 1, desired, weight))
        ground_edges += 1

    signs, stats = _solve_z2_from_edges(n + 1, edges)
    stats["ground_edges"] = int(ground_edges)
    return signs[1:].astype(np.int8), stats


def _solve_z2_from_edges(
    n: int,
    edges: Sequence[tuple[int, int, int, float]],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Max-weight spanning tree + iterative greedy local sign flip on nodes 0..n-1."""

    if n <= 0:
        return np.zeros(0, dtype=np.int8), {
            "edges": 0,
            "frustrated": 0,
            "frustrated_frac": 0.0,
            "components": 0,
        }
    valid_edges = [
        (int(u), int(v), 1 if int(s) >= 0 else -1, float(w))
        for u, v, s, w in edges
        if 0 <= int(u) < n and 0 <= int(v) < n and int(u) != int(v)
        and np.isfinite(w) and w > 0.0
    ]
    adj: list[list[tuple[int, int, float]]] = [[] for _ in range(n)]
    for u, v, s_ij, w in valid_edges:
        adj[u].append((v, s_ij, w))
        adj[v].append((u, s_ij, w))

    sorted_edges = sorted(valid_edges, key=lambda item: -item[3])
    parent = list(range(n))
    rel = [1] * n

    def find(a: int) -> tuple[int, int]:
        trail = []
        cur = a
        while parent[cur] != cur:
            trail.append(cur)
            cur = parent[cur]
        root = cur
        acc = 1
        for node in reversed(trail):
            acc *= rel[node]
            rel[node] = acc
            parent[node] = root
        return root, (1 if a == root else rel[a])

    for u, v, s_ij, _w in sorted_edges:
        ru, su = find(u)
        rv, sv = find(v)
        if ru != rv:
            parent[rv] = ru
            rel[rv] = su * sv * s_ij

    signs = np.array([find(i)[1] for i in range(n)], dtype=np.int8)
    comps = len({find(i)[0] for i in range(n)})
    # Pin node 0 to +1.
    if signs[0] != 1:
        root0, _ = find(0)
        for i in range(n):
            if find(i)[0] == root0:
                signs[i] = -signs[i]
    signs[0] = 1

    # Iterative greedy local sign flips maximizing agreement weight (node 0 fixed).
    for _ in range(32):
        changed = False
        for u in range(n):
            if u == 0:
                continue
            agree = 0.0
            disagree = 0.0
            for v, s_ij, w in adj[u]:
                if int(signs[u]) * int(signs[v]) == s_ij:
                    agree += w
                else:
                    disagree += w
            if disagree > agree + 1e-12:
                signs[u] = -signs[u]
                changed = True
        if not changed:
            break

    # Component-level global orientation vote against node 0: prevents a single noisy
    # max-weight ground edge from flipping an entire tile-connected component.
    if n > 1:
        t_parent = list(range(n))

        def t_find(a: int) -> int:
            while t_parent[a] != a:
                t_parent[a] = t_parent[t_parent[a]]
                a = t_parent[a]
            return a

        for u, v, _s_ij, _w in valid_edges:
            if u == 0 or v == 0:
                continue
            ru, rv = t_find(u), t_find(v)
            if ru != rv:
                t_parent[rv] = ru

        comp_members: dict[int, list[int]] = {}
        for u in range(1, n):
            comp_members.setdefault(t_find(u), []).append(u)
        comp_agree: dict[int, float] = {r: 0.0 for r in comp_members}
        comp_disagree: dict[int, float] = {r: 0.0 for r in comp_members}
        for u, v, s_ij, w in valid_edges:
            if u == 0 and v > 0:
                r = t_find(v)
                if int(signs[0]) * int(signs[v]) == s_ij:
                    comp_agree[r] += w
                else:
                    comp_disagree[r] += w
            elif v == 0 and u > 0:
                r = t_find(u)
                if int(signs[u]) * int(signs[0]) == s_ij:
                    comp_agree[r] += w
                else:
                    comp_disagree[r] += w
        for r, members in comp_members.items():
            if comp_disagree[r] > comp_agree[r] + 1e-12:
                for u in members:
                    signs[u] = -signs[u]
    signs[0] = 1

    frustrated = sum(
        1 for u, v, s_ij, _w in valid_edges if int(signs[u]) * int(signs[v]) != s_ij
    )
    total = len(valid_edges)
    return signs, {
        "edges": int(total),
        "frustrated": int(frustrated),
        "frustrated_frac": float(frustrated) / float(total) if total > 0 else 0.0,
        "components": int(comps),
    }


def solve_grounded_offsets(
    n: int,
    edge_u: Sequence[int] | np.ndarray,
    edge_v: Sequence[int] | np.ndarray,
    edge_delta: Sequence[float] | np.ndarray,
    edge_w: Sequence[float] | np.ndarray,
    *,
    anchor_vals: Sequence[float] | np.ndarray | None = None,
    anchor_sigmas: Sequence[float] | np.ndarray | None = None,
    huber: float = 0.15,
    anchor_huber: float = 0.35,
    iterations: int = 12,
    prior_weight: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sparse IRLS for grounded Huber offsets.

    Sign convention: each edge is ``(u, v, delta)`` meaning ``c_u - c_v = delta`` (so that
    ``psi_u + c_u`` aligns with ``psi_v + c_v`` when ``delta = psi_v - psi_u``).
    Returns ``(c, edge_residuals, anchor_residuals)``.
    """

    n = int(n)
    eu = np.asarray(edge_u, dtype=np.int64).reshape(-1)
    ev = np.asarray(edge_v, dtype=np.int64).reshape(-1)
    ed = np.asarray(edge_delta, dtype=np.float64).reshape(-1)
    ew = np.asarray(edge_w, dtype=np.float64).reshape(-1)
    m = min(eu.size, ev.size, ed.size, ew.size)
    eu, ev, ed, ew = eu[:m], ev[:m], ed[:m], ew[:m]
    if n <= 0:
        return np.zeros(0), np.zeros(0), np.zeros(0)

    finite_edge = np.isfinite(ed) & np.isfinite(ew) & (ew > 0.0) & (eu >= 0) & (eu < n) & (ev >= 0) & (ev < n) & (eu != ev)
    eu, ev, ed, ew = eu[finite_edge], ev[finite_edge], ed[finite_edge], ew[finite_edge]

    if anchor_vals is None:
        av = np.full(n, np.nan, dtype=np.float64)
    else:
        av = np.asarray(anchor_vals, dtype=np.float64).reshape(-1)
        if av.size != n:
            raise ValueError(f"anchor_vals must have length {n}, got {av.size}")
    if anchor_sigmas is None:
        asig = np.full(n, np.inf, dtype=np.float64)
    else:
        asig = np.asarray(anchor_sigmas, dtype=np.float64).reshape(-1)
        if asig.size != n:
            raise ValueError(f"anchor_sigmas must have length {n}, got {asig.size}")
    has_anchor = np.isfinite(av) & np.isfinite(asig) & (asig > 0.0)

    # Per-component gauge pins: if a component has no finite anchor, pin its smallest node to 0.
    comp = _connected_components(n, eu, ev)
    roots = [int(v) for v in np.unique(comp)]
    pin_vals = np.zeros(n, dtype=np.float64)
    pin_sigmas = np.full(n, np.inf, dtype=np.float64)
    for root in roots:
        members = np.flatnonzero(comp == root)
        if members.size == 0:
            continue
        if not np.any(has_anchor[members]):
            pin_vals[int(members[0])] = 0.0
            pin_sigmas[int(members[0])] = 1e-3

    use_anchor = has_anchor | np.isfinite(pin_sigmas)
    a_val = np.where(has_anchor, av, pin_vals)
    a_sig = np.where(has_anchor, asig, pin_sigmas)
    if float(iterations) <= 0 and eu.size == 0 and not np.any(use_anchor):
        return np.zeros(n, dtype=np.float64), np.zeros(0, dtype=np.float64), np.zeros(n, dtype=np.float64)

    # Weighted least-squares baseline (single linear solve) plus Huber IRLS refinements.
    # The objective for edge e is w_e * rho_h((c_u - c_v - delta_e)) and anchor t is
    # rho_a((c_t - a_t) / sigma_t); the normal equations are SPD once each component is pinned.
    delta_h = max(float(huber), 1e-9)
    a_delta_h = max(float(anchor_huber), 1e-9)
    prior = max(float(prior_weight), 0.0)
    a_scale = np.where(use_anchor, 1.0 / np.maximum(a_sig, 1e-12), 0.0)
    a_pos = a_scale * a_scale  # 1/sigma^2

    def _solve_once(edge_w: np.ndarray, a_w: np.ndarray) -> np.ndarray:
        # Build symmetric normal matrix: L(c) + anchor diag + prior diag.
        idx = np.arange(n, dtype=np.int64)
        act = use_anchor
        a_idx = idx[act]
        rows = np.concatenate([eu, ev, a_idx, idx])
        cols = np.concatenate([eu, ev, a_idx, idx])
        vals = np.concatenate([
            edge_w,
            edge_w,
            a_w[act],
            np.full(n, prior + 1e-15, dtype=np.float64),
        ])
        off_rows = np.concatenate([eu, ev])
        off_cols = np.concatenate([ev, eu])
        off_vals = np.concatenate([-edge_w, -edge_w])
        mat = coo_matrix(
            (np.concatenate([vals, off_vals]), (np.concatenate([rows, off_rows]), np.concatenate([cols, off_cols]))),
            shape=(n, n),
        ).tocsc()
        rhs = np.zeros(n, dtype=np.float64)
        np.add.at(rhs, eu, edge_w * ed)
        np.add.at(rhs, ev, -edge_w * ed)
        if np.any(act):
            np.add.at(rhs, a_idx, a_w[act] * a_val[act])
        try:
            sol = spsolve(mat, rhs)
        except Exception:
            sol = np.linalg.lstsq(mat.toarray(), rhs, rcond=None)[0]
        sol = np.asarray(sol, dtype=np.float64).reshape(n)
        if not np.all(np.isfinite(sol)):
            sol = np.zeros(n, dtype=np.float64)
        return sol

    edge_base = ew.copy()
    a_base = a_pos.copy()
    c = np.zeros(n, dtype=np.float64)
    for _ in range(max(1, int(iterations))):
        c = _solve_once(edge_base, a_base)
        # Update Huber weights from current residuals.
        r = c[eu] - c[ev] - ed if eu.size else np.zeros(0, dtype=np.float64)
        abs_r = np.abs(r)
        w_huber = np.where(abs_r <= delta_h, 1.0, delta_h / np.maximum(abs_r, 1e-12))
        r_a = np.where(use_anchor, np.abs((c - a_val) * a_scale), 0.0)
        w_a = np.where(r_a <= a_delta_h, 1.0, a_delta_h / np.maximum(r_a, 1e-12))
        edge_base = ew * w_huber
        a_base = a_pos * w_a
    edge_res = c[eu] - c[ev] - ed if eu.size else np.zeros(0, dtype=np.float64)
    a_res = np.where(use_anchor, (c - a_val) * a_scale, 0.0)
    return c, edge_res, a_res


def _connected_components(n: int, eu: np.ndarray, ev: np.ndarray) -> np.ndarray:
    parent = list(range(n))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for u, v in zip(eu.tolist(), ev.tolist()):
        ru, rv = find(int(u)), find(int(v))
        if ru != rv:
            parent[rv] = ru
    roots = [find(i) for i in range(n)]
    # Deterministic smallest-id component labels.
    mapping: dict[int, int] = {}
    out = np.zeros(n, dtype=np.int64)
    for i, r in enumerate(roots):
        if r not in mapping:
            mapping[r] = r
        out[i] = mapping[r]
    return out


def split_high_residual_tiles(
    tiles: Sequence[WSMTileData],
    signs: Sequence[int] | np.ndarray,
    offsets: Sequence[float] | np.ndarray,
    overlaps: Sequence[tuple[int, int, tuple[slice, slice, slice], tuple[slice, slice, slice]]],
    edge_residuals: Any,
    *,
    cfg: WSMSyncConfig,
) -> tuple[list[WSMTileData], np.ndarray, dict[str, Any]]:
    """Split high-residual tiles into 2x2x2 overlapping octants for a second graph pass."""

    tiles = list(tiles)
    signs_arr = np.asarray(signs, dtype=np.int8).reshape(-1)
    offsets_arr = np.asarray(offsets, dtype=np.float64).reshape(-1)
    n = len(tiles)
    incident: list[list[float]] = [[] for _ in range(n)]
    if isinstance(edge_residuals, dict):
        for (i, j), res in edge_residuals.items():
            try:
                r = float(np.max(np.abs(np.asarray(res, dtype=np.float64)))) if np.ndim(res) > 0 else abs(float(res))
            except Exception:
                r = 0.0
            if np.isfinite(r):
                incident[int(i)].append(r)
                incident[int(j)].append(r)
    elif edge_residuals is not None:
        arr = np.asarray(edge_residuals, dtype=np.float64).reshape(-1)
        for idx, (i, j, _si, _sj) in enumerate(overlaps):
            if idx < arr.size and np.isfinite(arr[idx]):
                r = abs(float(arr[idx]))
                incident[int(i)].append(r)
                incident[int(j)].append(r)

    thresh = float(cfg.split_residual_thresh)
    ov = max(int(cfg.octant_overlap_vox), 0)
    new_tiles: list[WSMTileData] = []
    new_signs: list[int] = []
    split_parent_ids: list[int] = []
    n_split = 0
    next_id = max([int(t.tile_id) for t in tiles], default=-1) + 1
    unique_tile_ids = len({int(t.tile_id) for t in tiles}) == n

    for idx, tile in enumerate(tiles):
        res_vals = incident[idx]
        peak = max(res_vals) if res_vals else 0.0
        shape = tile.shape_zyx
        eligible = min(shape) >= 16
        if eligible and np.isfinite(peak) and peak > thresh:
            n_split += 1
            parent_id = int(tile.tile_id) if unique_tile_ids else -(idx + 1)
            split_parent_ids.append(parent_id)
            axes_ranges: list[list[tuple[int, int]]] = []
            for n_a in shape:
                half = n_a // 2
                r0 = (0, min(n_a, half + ov))
                r1 = (max(0, half - ov), n_a)
                axes_ranges.append([r0, r1])
            phi = np.asarray(tile.phi)
            band_p = np.asarray(tile.band_p)
            fg_mask = np.asarray(tile.fg_mask, dtype=bool)
            origin = np.asarray(tile.origin_zyx, dtype=np.float64).reshape(3)
            step = np.asarray(tile.step_zyx, dtype=np.float64).reshape(3)
            for r_z in axes_ranges[0]:
                for r_y in axes_ranges[1]:
                    for r_x in axes_ranges[2]:
                        sub = (slice(r_z[0], r_z[1]), slice(r_y[0], r_y[1]), slice(r_x[0], r_x[1]))
                        sub_origin = (
                            float(origin[0] + r_z[0] * step[0]),
                            float(origin[1] + r_y[0] * step[1]),
                            float(origin[2] + r_x[0] * step[2]),
                        )
                        new_tiles.append(
                            WSMTileData(
                                origin_zyx=sub_origin,
                                phi=phi[sub],
                                band_p=band_p[sub],
                                fg_mask=fg_mask[sub],
                                step_zyx=tuple(float(v) for v in step),
                                tile_id=int(next_id),
                                parent_id=parent_id,
                            )
                        )
                        next_id += 1
                        new_signs.append(int(signs_arr[idx]) if idx < signs_arr.size else 1)
        else:
            new_tiles.append(tile)
            new_signs.append(int(signs_arr[idx]) if idx < signs_arr.size else 1)

    split_stats = {
        "n_split": int(n_split),
        "split_parent_ids": split_parent_ids,
        "n_tiles_before": int(n),
        "n_tiles_after": int(len(new_tiles)),
        "residual_thresh": thresh,
        "per_tile_peak_residual": [float(max(v) if v else 0.0) for v in incident],
        "per_tile_p90_residual": [
            float(np.percentile(v, 90)) if v else 0.0 for v in incident
        ],
        "offsets_before": offsets_arr.copy(),
    }
    return new_tiles, np.asarray(new_signs, dtype=np.int8), split_stats


def _tile_psi(
    tile: WSMTileData,
    sign: int,
    umbilicus_fn: Callable[[Any], np.ndarray],
    *,
    s_theta: float,
    umb_exclude_radius: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool, float]:
    th, valid, crosses, theta_ref = _tile_angles(
        tile.origin_zyx, tile.shape_zyx, tile.step_zyx, umbilicus_fn, umb_exclude_radius
    )
    theta_lifted = _lift_angles(th, theta_ref)
    psi = untwist_tile_phase(tile.phi, sign, theta_lifted, s_theta)
    return psi, theta_lifted, valid, crosses, theta_ref


def synchronize_wsm_tiles(
    tiles: Sequence[WSMTileData],
    umbilicus_fn: Callable[[Any], np.ndarray],
    *,
    s_theta: float,
    global_field: WindingField | None = None,
    cfg: WSMSyncConfig | None = None,
) -> WSMSyncResult:
    """Full untwisted topology-synchronization orchestrator."""

    c = cfg if cfg is not None else WSMSyncConfig()
    effective_s_theta = float(s_theta)

    work_tiles = list(tiles)
    overlaps = build_overlap_graph(work_tiles, min_overlap_vox=2)
    signs, z2_stats = estimate_tile_signs(
        work_tiles, overlaps, umbilicus_fn=umbilicus_fn, global_field=global_field, cfg=c
    )

    def _solve_pass(
        cur_tiles: list[WSMTileData],
        cur_signs: np.ndarray,
        cur_overlaps: list[tuple[int, int, tuple[slice, slice, slice], tuple[slice, slice, slice]]],
        *,
        collect_split_residuals: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any], dict[tuple[int, int], float], np.ndarray]:
        n = len(cur_tiles)
        child_margin = min(int(c.taper_margin), max(1, int(c.octant_overlap_vox) // 2))
        tapers = [
            raised_cosine_taper_3d(
                t.shape_zyx,
                child_margin if t.parent_id is not None else int(c.taper_margin),
            )
            for t in cur_tiles
        ]
        psi_list: list[np.ndarray] = []
        valid_list: list[np.ndarray] = []
        theta_refs = np.zeros(n, dtype=np.float64)
        n_umb_excluded = 0
        for idx, tile in enumerate(cur_tiles):
            psi, _th, valid, crosses, tref = _tile_psi(
                tile,
                int(cur_signs[idx]) if idx < cur_signs.size else 1,
                umbilicus_fn,
                s_theta=effective_s_theta,
                umb_exclude_radius=c.umb_exclude_radius,
            )
            if crosses:
                # Exclude umbilicus-enclosing tiles so no 2*pi lifted-angle discontinuity enters edges/anchors.
                valid = np.zeros_like(valid, dtype=bool)
                n_umb_excluded += 1
            psi_list.append(psi.astype(np.float32))
            valid_list.append(valid)
            theta_refs[idx] = tref

        eu: list[int] = []
        ev: list[int] = []
        ed: list[float] = []
        ew: list[float] = []
        edge_meta: list[tuple[int, int, tuple[slice, slice, slice], tuple[slice, slice, slice]]] = []
        for i, j, sl_i, sl_j in cur_overlaps:
            ti, tj = cur_tiles[i], cur_tiles[j]
            is_internal_sibling = ti.parent_id is not None and ti.parent_id == tj.parent_id
            ov_sh = tuple(sl_i[a].stop - sl_i[a].start for a in range(3))
            ds = tuple(1 if is_internal_sibling else (2 if ov_sh[a] >= 16 else 1) for a in range(3))
            sub_i = tuple(slice(sl_i[a].start, sl_i[a].stop, ds[a]) for a in range(3))
            sub_j = tuple(slice(sl_j[a].start, sl_j[a].stop, ds[a]) for a in range(3))
            pi = psi_list[i][sub_i].astype(np.float64)
            pj = psi_list[j][sub_j].astype(np.float64)
            if is_internal_sibling:
                w = (
                    ((np.asarray(ti.band_p, dtype=np.float32)[sub_i] > float(c.band_thresh))
                     & (np.asarray(tj.band_p, dtype=np.float32)[sub_j] > float(c.band_thresh))
                     & np.asarray(ti.fg_mask, dtype=bool)[sub_i]
                     & np.asarray(tj.fg_mask, dtype=bool)[sub_j]
                     & valid_list[i][sub_i]
                     & valid_list[j][sub_j]).astype(np.float64)
                    * float(c.octant_internal_tie_weight)
                )
            else:
                w = (
                    (tapers[i][sub_i] * tapers[j][sub_j]).astype(np.float64)
                    * ((np.asarray(ti.band_p, dtype=np.float32)[sub_i] > float(c.band_thresh))
                       & (np.asarray(tj.band_p, dtype=np.float32)[sub_j] > float(c.band_thresh))
                       & np.asarray(ti.fg_mask, dtype=bool)[sub_i]
                       & np.asarray(tj.fg_mask, dtype=bool)[sub_j]
                       & valid_list[i][sub_i]
                       & valid_list[j][sub_j]).astype(np.float64)
                )
            ds_vol = float(ds[0] * ds[1] * ds[2])
            wsum = float(np.sum(w)) * ds_vol
            if wsum < float(c.min_overlap_weight):
                continue
            diff = pj - pi
            m_ij = weighted_huber_location(diff, w, beta=float(c.overlap_huber), n_iter=24)
            if is_internal_sibling and np.any(w > 0.0):
                pi_ov = pi
                if pi_ov.size > 1:
                    sep_limit = max(2 * int(c.octant_overlap_vox) + 1, 2)
                    max_jump = 0.0
                    for ax in range(3):
                        if 1 < pi_ov.shape[ax] <= sep_limit:
                            jmp = float(np.max(np.abs(np.diff(pi_ov, axis=ax))))
                            if jmp > max_jump:
                                max_jump = jmp
                    if max_jump > 0.5:
                        continue
            eu.append(i)
            ev.append(j)
            ed.append(float(m_ij))
            ew.append(float(wsum))
            # Only the first pass of a split run consumes voxel residuals.
            if collect_split_residuals:
                edge_meta.append((i, j, sub_i, sub_j))

        anchor_vals = np.full(n, np.nan, dtype=np.float64)
        anchor_sigmas = np.full(n, np.inf, dtype=np.float64)
        if global_field is not None:
            for idx, tile in enumerate(cur_tiles):
                s_a = 4 if min(tile.shape_zyx) >= 48 else 1
                sl_a = (slice(None, None, s_a), slice(None, None, s_a), slice(None, None, s_a))
                ref = _global_ref_subsampled(tile, global_field, umbilicus_fn, stride=s_a)
                psi = psi_list[idx][sl_a].astype(np.float64)
                fg_a = np.asarray(tile.fg_mask, dtype=bool)[sl_a]
                w_a = (
                    tapers[idx][sl_a].astype(np.float64)
                    * fg_a.astype(np.float64)
                    * np.maximum(np.asarray(tile.band_p, dtype=np.float32)[sl_a].astype(np.float64), 0.05)
                )
                valid_a = valid_list[idx][sl_a] & fg_a & (w_a > 0.0) & np.isfinite(ref)
                if not np.any(valid_a):
                    continue
                a_t = weighted_huber_location(
                    ref[valid_a] - psi[valid_a],
                    w_a[valid_a],
                    beta=float(c.anchor_huber),
                    n_iter=24,
                )
                anchor_vals[idx] = float(a_t)
                anchor_sigmas[idx] = float(c.anchor_sigma)

        offsets, edge_res, anchor_res = solve_grounded_offsets(
            n,
            eu,
            ev,
            ed,
            ew,
            anchor_vals=anchor_vals,
            anchor_sigmas=anchor_sigmas,
            huber=float(c.overlap_huber),
            anchor_huber=float(c.anchor_huber),
            iterations=int(c.irls_iterations),
            prior_weight=float(c.prior_weight),
        )
        # Recompute compact scalar active-voxel residual per edge (never triggers on unmasked air/background noise
        # and uses O(E) memory instead of O(E * tile_overlap_voxels)!).
        final_edge_res: dict[tuple[int, int], float] = {}
        for e_idx, (i, j, sl_i, sl_j) in enumerate(edge_meta):
            ti, tj = cur_tiles[i], cur_tiles[j]
            act = (
                (tapers[i][sl_i] > 0.0)
                & (tapers[j][sl_j] > 0.0)
                & (np.asarray(ti.band_p, dtype=np.float32)[sl_i] > float(c.band_thresh))
                & (np.asarray(tj.band_p, dtype=np.float32)[sl_j] > float(c.band_thresh))
                & np.asarray(ti.fg_mask, dtype=bool)[sl_i]
                & np.asarray(tj.fg_mask, dtype=bool)[sl_j]
                & valid_list[i][sl_i]
                & valid_list[j][sl_j]
            )
            graph_r = abs(float(edge_res[e_idx])) if e_idx < edge_res.size else 0.0
            if np.any(act):
                d_act = np.abs(
                    (psi_list[i][sl_i][act].astype(np.float64) + offsets[i])
                    - (psi_list[j][sl_j][act].astype(np.float64) + offsets[j])
                )
                p90_r = float(np.percentile(d_act, 90))
                final_edge_res[(i, j)] = max(graph_r, p90_r)
            else:
                final_edge_res[(i, j)] = graph_r
        # Only measured global anchors count in wraps. The historical
        # standardized statistic also includes pins and unanchored zeros.
        anchored = np.isfinite(anchor_vals) & np.isfinite(anchor_sigmas) & (anchor_sigmas > 0)
        residual_wraps = np.abs(offsets[anchored] - anchor_vals[anchored])
        offset_stats = {
            "num_edges": int(len(eu)),
            "num_nodes": int(n),
            "edge_residual_abs_median": float(np.median(np.abs(edge_res))) if edge_res.size else 0.0,
            "edge_residual_abs_max": float(np.max(np.abs(edge_res))) if edge_res.size else 0.0,
            "anchor_residual_abs_median": float(np.median(np.abs(anchor_res[np.isfinite(anchor_res)]))) if np.any(np.isfinite(anchor_res)) else 0.0,
            "anchor_residual_abs_median_wraps": float(np.median(residual_wraps)) if residual_wraps.size else 0.0,
            "num_anchored": int(np.sum(np.isfinite(anchor_vals))),
            "n_umbilicus_excluded": int(n_umb_excluded),
            "offsets": offsets.copy(),
        }
        return offsets, edge_res, offset_stats, final_edge_res, theta_refs

    offsets, edge_res, offset_stats, final_edge_res, theta_refs = _solve_pass(
        work_tiles, signs, overlaps, collect_split_residuals=c.enable_octant_split
    )

    split_stats: dict[str, Any] = {"n_split": 0, "n_tiles_before": len(work_tiles), "n_tiles_after": len(work_tiles)}
    if bool(c.enable_octant_split):
        new_tiles, new_signs, split_stats = split_high_residual_tiles(
            work_tiles, signs, offsets, overlaps, final_edge_res, cfg=c
        )
        if int(split_stats.get("n_split", 0)) > 0:
            work_tiles = new_tiles
            signs = new_signs
            overlaps = build_overlap_graph(work_tiles, min_overlap_vox=2)
            offsets, edge_res, offset_stats, final_edge_res, theta_refs = _solve_pass(work_tiles, signs, overlaps)
            split_stats["second_pass"] = True

    return WSMSyncResult(
        tiles=work_tiles,
        signs=np.asarray(signs, dtype=np.int8),
        offsets=np.asarray(offsets, dtype=np.float64),
        s_theta=float(effective_s_theta),
        z2_stats=z2_stats,
        offset_stats=offset_stats,
        split_stats=split_stats,
        theta_refs=theta_refs,
    )
