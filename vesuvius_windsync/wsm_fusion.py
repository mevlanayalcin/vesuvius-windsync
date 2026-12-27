"""WindSync v4.2: Bounded-memory chunked streaming fusion + screened Poisson seam polish.

Fuses synchronized tiles in their branch-cut-free untwisted potential ``psi_t + c_t``
into continuous ``u_tilde`` and ``w_total = u_tilde + s_theta * theta_canon / (2*pi)``,
with optional screened Poisson seam polish, raw-tile circulation auditing, and streaming
Zarr output.
"""

from __future__ import annotations

import math
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import islice, product
from operator import index as integer_index
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import map_coordinates

from vesuvius_windsync.field import WindingField
from vesuvius_windsync.wsm_sync import (
    WSMTileData,
    compute_tile_theta_ref,
    _tile_crosses_umbilicus,
    raised_cosine_taper_3d,
    untwist_tile_phase,
)

__all__ = [
    "WSMFusionConfig",
    "fuse_untwisted_chunk",
    "screened_poisson_polish_chunk",
    "evaluate_fused_volume",
    "audit_raw_tile_circulation",
    "stream_fused_to_zarr",
]


def _validate_poisson_options(device: str, gpu_dtype: str) -> None:
    if device not in ("auto", "cpu", "cuda"):
        raise ValueError("poisson_device must be 'auto', 'cpu' or 'cuda'")
    if gpu_dtype not in ("float32", "float64"):
        raise ValueError("poisson_gpu_dtype must be 'float32' or 'float64'")


@dataclass(frozen=True)
class WSMFusionConfig:
    """Configuration for chunked fusion, seam polish, and streaming."""

    taper_margin: int = 8
    octant_overlap_vox: int = 4
    umb_exclude_radius: float = 32.0
    exclude_umbilicus_crossing: bool = True
    global_fallback_weight: float = 1e-3
    enable_screened_poisson: bool = False
    screening_length_cells: float = 8.0
    poisson_cg_iters: int = 60
    poisson_tol: float = 1e-5
    halo_cells: int = 24
    chunk_shape: tuple[int, int, int] = (64, 256, 256)
    poisson_device: str = "auto"
    poisson_gpu_dtype: str = "float32"
    chunk_blend_margin: int = 0

    def __post_init__(self) -> None:
        _validate_poisson_options(self.poisson_device, self.poisson_gpu_dtype)
        if integer_index(self.chunk_blend_margin) < 0:
            raise ValueError("chunk_blend_margin must be nonnegative")

    @classmethod
    def strong_poisson_preset(cls, **overrides) -> WSMFusionConfig:
        """Polish a strong-anchor solution with 12-cell screening and overlapping chunks."""
        options = dict(
            enable_screened_poisson=True, screening_length_cells=12.0,
            halo_cells=24, poisson_cg_iters=60, chunk_blend_margin=16, poisson_device="auto",
        )
        return cls(**{**options, **overrides})


def _umb_rows(umbilicus_fn: Callable[[Any], np.ndarray], z_vals: np.ndarray) -> np.ndarray:
    z = np.asarray(z_vals, dtype=np.float64).reshape(-1)
    if z.size == 0:
        return np.zeros((0, 2), dtype=np.float64)
    uy = np.asarray(umbilicus_fn(z), dtype=np.float64)
    if uy.ndim == 1:
        uy = uy[None, :]
    if uy.shape[0] == 1 and z.size > 1:
        uy = np.repeat(uy, z.size, axis=0)
    if uy.shape[0] != z.size:
        raise ValueError(f"umbilicus_fn returned {uy.shape[0]} rows for {z.size} z values")
    return uy.reshape(z.size, 2)


def _masked_gradient_3d(
    arr: np.ndarray,
    mask: np.ndarray,
    step_zyx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute physical 3D finite-difference gradient strictly within ``mask`` (never differencing across uncovered air).

    Returns ``(grad_zyx, has_grad_mask)`` where ``has_grad_mask`` is True on covered voxels that
    have at least one valid neighbor on every axis of size > 1 (central difference when both
    neighbors are valid, one-sided difference when one neighbor is valid).
    """

    a = np.asarray(arr, dtype=np.float32)
    m = np.asarray(mask, dtype=bool)
    step = np.asarray(step_zyx, dtype=np.float64).reshape(3)
    grad = np.zeros((3,) + a.shape, dtype=np.float32)
    valid_all = m.copy()

    for axis in range(3):
        n = a.shape[axis]
        if n < 2:
            continue
        inv_h = np.float32(1.0 / float(step[axis]))
        g_ax = grad[axis]
        cnt = np.zeros(a.shape, dtype=np.uint8)

        sl_lo = [slice(None)] * 3
        sl_hi = [slice(None)] * 3
        sl_lo[axis] = slice(0, n - 1)
        sl_hi[axis] = slice(1, n)
        t_lo = tuple(sl_lo)
        t_hi = tuple(sl_hi)

        edge_ok = m[t_lo] & m[t_hi]
        diff = np.subtract(a[t_hi], a[t_lo])
        diff *= inv_h
        np.copyto(diff, np.float32(0.0), where=~edge_ok)
        g_ax[t_lo] += diff
        cnt[t_lo] += edge_ok
        g_ax[t_hi] += diff
        cnt[t_hi] += edge_ok
        del diff

        has_ax = cnt > 0
        np.divide(g_ax, cnt, out=g_ax, where=has_ax)
        valid_all &= has_ax

    return grad, valid_all


def _tile_theta_ref(
    tile: WSMTileData,
    umbilicus_fn: Callable[[Any], np.ndarray],
    *,
    umb_exclude_radius: float = 32.0,
) -> tuple[float, bool]:
    """Canonical full-grid tile reference azimuth shared identically with ``wsm_sync``."""

    return compute_tile_theta_ref(
        tile.origin_zyx,
        tile.shape_zyx,
        tile.step_zyx,
        umbilicus_fn,
        umb_exclude_radius=umb_exclude_radius,
    )


def _tile_accumulate(
    tile: WSMTileData,
    sign: int,
    offset: float,
    umbilicus_fn: Callable[[Any], np.ndarray],
    *,
    s_theta: float,
    chunk_origin: np.ndarray,
    chunk_shape: tuple[int, int, int],
    step_zyx: np.ndarray,
    taper_margin: int,
    octant_overlap_vox: int = 4,
    umb_exclude_radius: float = 32.0,
    exclude_umbilicus_crossing: bool = True,
    theta_ref: float | None = None,
    crosses_umbilicus: bool | None = None,
) -> tuple[tuple[slice, slice, slice], np.ndarray, np.ndarray, np.ndarray] | None:
    """Sample one tile onto the chunk grid (shared canonical theta_ref + umbilicus exclusion).

    Returns ``(sl, alpha, alpha_psi, alpha_grad_zyx)`` arrays on the chunk sub-slice,
    where ``alpha = taper * fg * valid_r * max(band_p, 0.05)`` and ``alpha_grad = alpha * grad(psi)``.
    """

    origin = np.asarray(tile.origin_zyx, dtype=np.float64).reshape(3)
    tstep = np.asarray(tile.step_zyx, dtype=np.float64).reshape(3)
    tshape = np.asarray(tile.phi.shape, dtype=np.int64)

    # Physical bounds of both grids (voxel centers).
    tile_lo = origin
    tile_hi = origin + (tshape - 1) * tstep
    chunk_lo = chunk_origin
    chunk_hi = chunk_origin + (np.asarray(chunk_shape, dtype=np.float64) - 1) * step_zyx
    lo = np.maximum(tile_lo, chunk_lo)
    hi = np.minimum(tile_hi, chunk_hi)
    if np.any(hi < lo - 1e-6):
        return None

    eps = 1e-6
    starts = np.maximum(0, np.ceil((lo - chunk_lo) / step_zyx - eps).astype(np.int64))
    ends = np.minimum(
        np.asarray(chunk_shape, dtype=np.int64),
        np.floor((hi - chunk_lo) / step_zyx + eps).astype(np.int64) + 1,
    )
    if np.any(ends <= starts):
        return None

    if theta_ref is None:
        theta_ref, crosses = _tile_theta_ref(tile, umbilicus_fn, umb_exclude_radius=umb_exclude_radius)
        if crosses_umbilicus is None:
            crosses_umbilicus = crosses
    tref = float(theta_ref)
    crosses = (
        _tile_crosses_umbilicus(tile, umbilicus_fn, umb_exclude_radius)
        if crosses_umbilicus is None else bool(crosses_umbilicus)
    )

    if exclude_umbilicus_crossing and crosses:
        return None

    sl = tuple(slice(int(starts[a]), int(ends[a])) for a in range(3))
    shape_sub = tuple(int(ends[a] - starts[a]) for a in range(3))

    eff_margin = (
        min(int(taper_margin), max(1, int(octant_overlap_vox) // 2))
        if tile.parent_id is not None
        else int(taper_margin)
    )
    taper_native = raised_cosine_taper_3d(tuple(int(v) for v in tshape), eff_margin)

    # Fast exact-aligned sub-slice path (only lifts/differentiates the intersecting slab + 1px halo!)
    aligned = (
        np.allclose(tstep, step_zyx, rtol=0.0, atol=1e-9)
        and np.all(np.abs((chunk_origin - origin) / tstep - np.rint((chunk_origin - origin) / tstep)) < 1e-6)
    )

    if aligned:
        off_idx = np.rint((chunk_origin - origin) / tstep).astype(np.int64)
        t_s = starts + off_idx
        t_e = ends + off_idx
        # 1-voxel pad inside tile bounds so interior finite differences match full-tile np.gradient!
        p_s = np.maximum(0, t_s - 1)
        p_e = np.minimum(tshape, t_e + 1)
        pad_sl = tuple(slice(int(p_s[a]), int(p_e[a])) for a in range(3))
        in_sl = tuple(slice(int(t_s[a] - p_s[a]), int(t_e[a] - p_s[a])) for a in range(3))

        zp = origin[0] + np.arange(int(p_s[0]), int(p_e[0]), dtype=np.float64) * tstep[0]
        yp = origin[1] + np.arange(int(p_s[1]), int(p_e[1]), dtype=np.float64) * tstep[1]
        xp = origin[2] + np.arange(int(p_s[2]), int(p_e[2]), dtype=np.float64) * tstep[2]
        uyx = _umb_rows(umbilicus_fn, zp)
        dy_p = yp[None, :, None] - uyx[:, 0:1, None]
        dx_p = xp[None, None, :] - uyx[:, 1:2, None]
        th_p = np.arctan2(dy_p, dx_p)
        # A non-crossing tile is outside the exclusion radius on its entire native grid.
        th_p -= tref
        th_lift_p = tref + np.arctan2(np.sin(th_p), np.cos(th_p))

        phi_p = np.asarray(tile.phi[pad_sl], dtype=np.float32)
        psi_p = (
            np.float32(sign) * phi_p
            - np.float32(s_theta / (2.0 * math.pi)) * th_lift_p.astype(np.float32)
            + np.float32(offset)
        )
        gzs = np.gradient(psi_p, float(tstep[0]), axis=0)[in_sl] if psi_p.shape[0] > 1 else np.zeros(shape_sub, dtype=np.float32)
        gys = np.gradient(psi_p, float(tstep[1]), axis=1)[in_sl] if psi_p.shape[1] > 1 else np.zeros(shape_sub, dtype=np.float32)
        gxs = np.gradient(psi_p, float(tstep[2]), axis=2)[in_sl] if psi_p.shape[2] > 1 else np.zeros(shape_sub, dtype=np.float32)

        tsl = tuple(slice(int(t_s[a]), int(t_e[a])) for a in range(3))
        psi_s = psi_p[in_sl]
        taper_s = taper_native[tsl]
        band_s = np.maximum(np.asarray(tile.band_p[tsl], dtype=np.float32), np.float32(0.05))
        fg_s = np.asarray(tile.fg_mask[tsl], dtype=bool).astype(np.float32)
        if crosses:
            fg_s *= np.hypot(dy_p, dx_p)[in_sl] >= float(umb_exclude_radius)
    else:
        z = chunk_origin[0] + (starts[0] + np.arange(shape_sub[0], dtype=np.float64)) * step_zyx[0]
        y = chunk_origin[1] + (starts[1] + np.arange(shape_sub[1], dtype=np.float64)) * step_zyx[1]
        x = chunk_origin[2] + (starts[2] + np.arange(shape_sub[2], dtype=np.float64)) * step_zyx[2]
        z_t = origin[0] + np.arange(int(tshape[0]), dtype=np.float64) * tstep[0]
        y_t = origin[1] + np.arange(int(tshape[1]), dtype=np.float64) * tstep[1]
        x_t = origin[2] + np.arange(int(tshape[2]), dtype=np.float64) * tstep[2]
        uyx_t = _umb_rows(umbilicus_fn, z_t)
        dy_t = y_t[None, :, None] - uyx_t[:, 0:1, None]
        dx_t = x_t[None, None, :] - uyx_t[:, 1:2, None]
        th_t = np.arctan2(dy_t, dx_t)
        valid_r_t = (np.hypot(dy_t, dx_t) >= float(umb_exclude_radius)).astype(np.float32)
        theta_lifted = tref + np.arctan2(np.sin(th_t - tref), np.cos(th_t - tref))

        psi_native = (untwist_tile_phase(tile.phi, sign, theta_lifted, s_theta) + float(offset)).astype(np.float32)
        band_native = np.maximum(np.asarray(tile.band_p, dtype=np.float32), np.float32(0.05))
        fg_native = np.asarray(tile.fg_mask, dtype=bool).astype(np.float32) * valid_r_t
        gz = np.gradient(psi_native, float(tstep[0]), axis=0) if psi_native.shape[0] > 1 else np.zeros_like(psi_native)
        gy = np.gradient(psi_native, float(tstep[1]), axis=1) if psi_native.shape[1] > 1 else np.zeros_like(psi_native)
        gx = np.gradient(psi_native, float(tstep[2]), axis=2) if psi_native.shape[2] > 1 else np.zeros_like(psi_native)

        iz = (z - origin[0]) / tstep[0]
        iy = (y - origin[1]) / tstep[1]
        ix = (x - origin[2]) / tstep[2]
        coords = np.meshgrid(iz, iy, ix, indexing="ij")
        psi_s = map_coordinates(psi_native, coords, order=1, mode="nearest")
        taper_s = map_coordinates(taper_native, coords, order=1, mode="nearest")
        band_s = map_coordinates(band_native, coords, order=1, mode="nearest")
        fg_s = map_coordinates(fg_native, coords, order=1, mode="nearest")
        gzs = map_coordinates(gz, coords, order=1, mode="nearest")
        gys = map_coordinates(gy, coords, order=1, mode="nearest")
        gxs = map_coordinates(gx, coords, order=1, mode="nearest")

    alpha = (np.maximum(taper_s, np.float32(0.0)) * np.clip(fg_s, np.float32(0.0), np.float32(1.0)) * np.maximum(band_s, np.float32(0.05))).astype(np.float32)
    weighted_grad = np.empty((3,) + shape_sub, dtype=np.float32)
    for axis, grad in enumerate((gzs, gys, gxs)):
        np.multiply(alpha, grad, out=weighted_grad[axis])
    return sl, alpha, alpha * psi_s, weighted_grad


def _global_field_arrays(
    global_field: WindingField,
    chunk_origin: np.ndarray,
    chunk_shape: tuple[int, int, int],
    step_zyx: np.ndarray,
    *,
    z_slab: int = 8,
) -> np.ndarray | None:
    """Trilinear sample of global WindingField's untwisted potential using its exact vertex-centered lattice.

    Evaluated in bounded ``z_slab`` slices into a single float32 array to avoid full-chunk float64
    coordinate meshgrid spikes.
    """

    cz, cy, cx = chunk_shape
    if hasattr(global_field, "_get_w_interp"):
        interp = global_field._get_w_interp()
    else:
        w_tilde = np.asarray(global_field.w_tilde, dtype=np.float64)
        if w_tilde.ndim == 5:
            w_tilde = w_tilde[0, 0] if w_tilde.shape[0] == 1 else w_tilde[0]
        if w_tilde.ndim != 3:
            return None
        g_origin = np.asarray(global_field.origin_zyx, dtype=np.float64).reshape(3)
        g_span = np.asarray(global_field.span_zyx, dtype=np.float64).reshape(3)
        interp = RegularGridInterpolator(
            (
                np.linspace(g_origin[0], g_origin[0] + g_span[0], w_tilde.shape[0]),
                np.linspace(g_origin[1], g_origin[1] + g_span[1], w_tilde.shape[1]),
                np.linspace(g_origin[2], g_origin[2] + g_span[2], w_tilde.shape[2]),
            ),
            w_tilde,
            bounds_error=False,
            fill_value=np.nan,
        )

    z = chunk_origin[0] + np.arange(cz, dtype=np.float64) * step_zyx[0]
    y = chunk_origin[1] + np.arange(cy, dtype=np.float64) * step_zyx[1]
    x = chunk_origin[2] + np.arange(cx, dtype=np.float64) * step_zyx[2]
    out = np.empty((cz, cy, cx), dtype=np.float32)
    slab = max(1, int(z_slab))
    if (
        isinstance(interp, RegularGridInterpolator)
        and interp.method == "linear"
        and interp.values.ndim == 3
        and interp.values.dtype == np.float64
        and all(len(axis) >= 2 for axis in interp.grid)
        and not interp.bounds_error
        and interp.fill_value is not None
        and np.isnan(interp.fill_value)
    ):
        # The query is a Cartesian grid: find the cell and interpolation weights
        # once per axis. Preserve SciPy's eight-corner summation order.
        axes = []
        for coords, axis in zip((z, y, x), interp.grid):
            inside = (coords >= axis[0]) & (coords <= axis[-1])
            lower = np.clip(np.searchsorted(axis, coords, side="right") - 1, 0, len(axis) - 2)
            f = (coords - axis[lower]) / (axis[lower + 1] - axis[lower])
            f[~inside] = np.nan
            axes.append(((lower, 1.0 - f), (lower + 1, f)))
        for z0 in range(0, cz, slab):
            z1 = min(cz, z0 + slab)
            values = np.zeros((z1 - z0, cy, cx), dtype=np.float64)
            for (iz, wz), (iy, wy), (ix, wx) in product(*axes):
                weight = wz[z0:z1, None, None] * wy[None, :, None] * wx[None, None, :]
                weight *= interp.values[np.ix_(iz[z0:z1], iy, ix)]
                values += weight
            out[z0:z1] = values
        return out

    for z0 in range(0, cz, slab):
        z1 = min(cz, z0 + slab)
        zg, yg, xg = np.meshgrid(z[z0:z1], y, x, indexing="ij")
        pts = np.stack([zg.ravel(), yg.ravel(), xg.ravel()], axis=-1)
        out[z0:z1] = np.asarray(interp(pts), dtype=np.float32).reshape(z1 - z0, cy, cx)
    return out


def _poisson_use_cuda(device: str, n_voxels: int) -> bool:
    if device == "cpu" or (device == "auto" and n_voxels < 131_072):
        return False
    try:
        import torch
        available = torch.cuda.is_available()
    except Exception as exc:
        if device == "cuda":
            raise RuntimeError("CUDA is unavailable for screened Poisson") from exc
        return False
    if device == "cuda" and not available:
        raise RuntimeError("CUDA is unavailable for screened Poisson")
    return available


def _screened_poisson_cuda(
    u: np.ndarray,
    grad: np.ndarray,
    valid: np.ndarray,
    step: np.ndarray,
    kappa: float,
    n_cg_iters: int,
    tol: float,
    gpu_dtype: str,
) -> np.ndarray:
    """CUDA stencil with five dense work arrays and optional boolean edge masks."""
    import torch

    dev = torch.device("cuda")
    dtype = torch.float64 if gpu_dtype == "float64" else torch.float32
    with torch.no_grad():
        vt = None if np.all(valid) else torch.as_tensor(np.ascontiguousarray(valid), device=dev)
        x = torch.as_tensor(np.where(valid, u, 0.0), device=dev, dtype=dtype)
        rhs = x * kappa
        tmp = torch.empty_like(x)
        edges = []
        for axis, h in enumerate(step):
            if x.shape[axis] < 2:
                continue
            lo = (slice(None),) * axis + (slice(None, -1),)
            hi = (slice(None),) * axis + (slice(1, None),)
            blocked = None if vt is None else ~(vt[lo] & vt[hi])
            edges.append((lo, hi, blocked))
            # Only one gradient component needs to be resident at a time.
            g = torch.as_tensor(np.ascontiguousarray(grad[axis]), device=dev, dtype=dtype)
            diff = tmp[lo]
            torch.add(g[lo], g[hi], out=diff)
            diff.mul_(0.5 * float(h))
            if blocked is not None:
                diff.masked_fill_(blocked, 0.0)
            rhs[lo].sub_(diff)
            rhs[hi].add_(diff)
            del g
        del vt

        ap = torch.empty_like(x)

        def apply_a(vec: torch.Tensor) -> None:
            torch.mul(vec, kappa, out=ap)
            for lo, hi, blocked in edges:
                diff = tmp[lo]
                torch.sub(vec[hi], vec[lo], out=diff)
                if blocked is not None:
                    diff.masked_fill_(blocked, 0.0)
                ap[lo].sub_(diff)
                ap[hi].add_(diff)

        def dot(lhs: torch.Tensor, rhs: torch.Tensor) -> float:
            # Accumulate in float64 without materializing double-precision operands.
            torch.mul(lhs, rhs, out=tmp)
            return float(torch.sum(tmp, dtype=torch.float64).item())

        b_norm = max(math.sqrt(dot(rhs, rhs)), 1e-12)
        tol_abs = float(tol) * b_norm
        apply_a(x)
        r = rhs.sub_(ap)
        p = r.clone()
        rs_old = dot(r, r)
        for _ in range(max(1, int(n_cg_iters))):
            if math.sqrt(max(rs_old, 0.0)) <= tol_abs:
                break
            apply_a(p)
            denom = dot(p, ap)
            if denom <= 1e-30:
                break
            alpha = rs_old / denom
            x.add_(p, alpha=alpha)
            r.sub_(ap, alpha=alpha)
            rs_new = dot(r, r)
            if math.sqrt(max(rs_new, 0.0)) <= tol_abs:
                break
            p.mul_(rs_new / max(rs_old, 1e-30)).add_(r)
            rs_old = rs_new

        out = x.cpu().numpy().astype(np.float64, copy=False)
    np.copyto(out, u, where=~valid)
    return out


def screened_poisson_polish_chunk(
    u_blend: np.ndarray,
    grad_psi_blend: np.ndarray,
    valid_mask: np.ndarray,
    *,
    step_zyx: Sequence[float] = (1.0, 1.0, 1.0),
    screening_length_cells: float = 8.0,
    n_cg_iters: int = 60,
    tol: float = 1e-5,
    device: str = "auto",
    gpu_dtype: str = "float32",
) -> np.ndarray:
    """Screened Poisson seam polish via matrix-free 3D-stencil CG.

    Minimizes ``sum_{e=(p,q) valid} ((w_q - w_p) - g_pq)^2 + kappa * sum_p (w_p - u_blend_p)^2``
    with ``kappa = 1 / l^2`` and ``g_pq = step[axis] * 0.5 * (grad_p + grad_q)``.

    ``device="auto"`` chooses CUDA at 131,072 voxels or more when available.
    ``"cpu"`` always uses float64. Explicit ``"cuda"`` requires CUDA and uses
    ``gpu_dtype`` (float32 or float64) with float64 reductions.
    """

    _validate_poisson_options(device, gpu_dtype)
    u = np.asarray(u_blend)
    grad = np.asarray(grad_psi_blend)
    valid = np.asarray(valid_mask, dtype=bool)
    step_arr = np.asarray(step_zyx, dtype=np.float64).reshape(3)
    if u.ndim != 3 or grad.shape != (3,) + u.shape or valid.shape != u.shape:
        raise ValueError("screened_poisson_polish_chunk expects 3D u_blend of shape (D,H,W) and grad of shape (3,D,H,W)")
    use_gpu = _poisson_use_cuda(device, u.size)
    if not np.any(valid):
        return np.asarray(u_blend, dtype=np.float64).copy()

    kappa = 1.0 / max(float(screening_length_cells) ** 2, 1e-12)
    if use_gpu:
        return _screened_poisson_cuda(u, grad, valid, step_arr, kappa, n_cg_iters, tol, gpu_dtype)

    # Keep the float64 CPU stencil and reduction order. Invalid voxels stay zero
    # throughout CG, so multiplying by a dense float mask is unnecessary.
    u64 = np.asarray(u_blend, dtype=np.float64)
    source_grad = np.asarray(grad_psi_blend)
    x = np.where(valid, u64, 0.0)
    edges = []
    rhs = kappa * x
    work = np.empty_like(x)
    for axis, h in enumerate(step_arr):
        if x.shape[axis] < 2:
            continue
        lo = (slice(None),) * axis + (slice(None, -1),)
        hi = (slice(None),) * axis + (slice(1, None),)
        edge = valid[lo] & valid[hi]
        mask = None if np.all(edge) else edge
        edges.append((lo, hi, mask))
        diff = work[lo]
        np.add(source_grad[axis][lo], source_grad[axis][hi], dtype=np.float64, out=diff)
        diff *= 0.5 * h
        if mask is not None:
            np.copyto(diff, 0.0, where=~mask)
        rhs[lo] -= diff
        rhs[hi] += diff

    ap = np.empty_like(x)

    def apply_a(vec: np.ndarray) -> None:
        np.multiply(vec, kappa, out=ap)
        for lo, hi, mask in edges:
            diff = work[lo]
            np.subtract(vec[hi], vec[lo], out=diff)
            if mask is not None:
                diff *= mask
            ap[lo] -= diff
            ap[hi] += diff

    def dot(lhs: np.ndarray, rhs: np.ndarray) -> float:
        np.multiply(lhs, rhs, out=work)
        return float(np.sum(work))

    b_norm = max(math.sqrt(dot(rhs, rhs)), 1e-12)
    tol_abs = float(tol) * b_norm
    apply_a(x)
    r = rhs
    r -= ap
    p = r.copy()
    rs_old = dot(r, r)
    for _ in range(max(1, int(n_cg_iters))):
        if math.sqrt(max(rs_old, 0.0)) <= tol_abs:
            break
        apply_a(p)
        denom = dot(p, ap)
        if denom <= 1e-30:
            break
        step_cg = rs_old / denom
        np.multiply(p, step_cg, out=work)
        x += work
        ap *= step_cg
        r -= ap
        rs_new = dot(r, r)
        if math.sqrt(max(rs_new, 0.0)) <= tol_abs:
            break
        p *= rs_new / max(rs_old, 1e-30)
        p += r
        rs_old = rs_new
    np.copyto(x, u64, where=~valid)
    return x


def fuse_untwisted_chunk(
    tiles: Sequence[WSMTileData],
    signs: Sequence[int] | np.ndarray,
    offsets: Sequence[float] | np.ndarray,
    umbilicus_fn: Callable[[Any], np.ndarray],
    *,
    s_theta: float,
    chunk_origin_zyx: Sequence[float] | np.ndarray,
    chunk_shape_zyx: Sequence[int],
    step_zyx: Sequence[float] = (2.0, 2.0, 2.0),
    global_field: WindingField | None = None,
    cfg: WSMFusionConfig | None = None,
    theta_refs: Sequence[float] | None = None,
    _crosses_flags: Sequence[bool] | None = None,
    _tile_indices: Sequence[int] | None = None,
) -> dict[str, np.ndarray]:
    """Fuse synchronized tiles into one chunk of untwisted potential ``u_tilde``."""

    c = cfg if cfg is not None else WSMFusionConfig()
    chunk_origin = np.asarray(chunk_origin_zyx, dtype=np.float64).reshape(3)
    chunk_shape = tuple(int(v) for v in chunk_shape_zyx)
    step = np.asarray(step_zyx, dtype=np.float64).reshape(3)
    cz, cy, cx = chunk_shape
    s = np.asarray(signs, dtype=np.int64).reshape(-1)
    off = np.asarray(offsets, dtype=np.float64).reshape(-1)
    n_tiles = len(tiles)
    trefs_in = theta_refs

    # Halo for screened Poisson.
    halo = max(0, int(c.halo_cells)) if bool(c.enable_screened_poisson) else 0
    if halo > 0:
        pad_origin = chunk_origin - halo * step
        pad_shape = (cz + 2 * halo, cy + 2 * halo, cx + 2 * halo)
    else:
        pad_origin = chunk_origin
        pad_shape = chunk_shape
    num = np.zeros(pad_shape, dtype=np.float32)
    den = np.zeros(pad_shape, dtype=np.float32)
    gnum = np.zeros((3,) + pad_shape, dtype=np.float32)

    for idx in (range(n_tiles) if _tile_indices is None else _tile_indices):
        tile = tiles[idx]
        sign = int(s[idx]) if idx < s.size else 1
        offset = float(off[idx]) if idx < off.size else 0.0
        tref = float(trefs_in[idx]) if (trefs_in is not None and idx < len(trefs_in)) else None
        cflag = bool(_crosses_flags[idx]) if (_crosses_flags is not None and idx < len(_crosses_flags)) else None
        resa = _tile_accumulate(
            tile,
            sign,
            offset,
            umbilicus_fn,
            s_theta=float(s_theta),
            chunk_origin=pad_origin,
            chunk_shape=pad_shape,
            step_zyx=step,
            taper_margin=int(c.taper_margin),
            octant_overlap_vox=int(c.octant_overlap_vox),
            umb_exclude_radius=float(c.umb_exclude_radius),
            exclude_umbilicus_crossing=bool(c.exclude_umbilicus_crossing),
            theta_ref=tref,
            crosses_umbilicus=cflag,
        )
        if resa is None:
            continue
        sl, alpha, alpha_psi, alpha_grad = resa
        num[sl] += alpha_psi
        den[sl] += alpha
        gnum[(slice(None),) + sl] += alpha_grad
        del resa, alpha, alpha_psi, alpha_grad

    # Global fallback: weighted blend of BOTH value AND gradient on the exact finite support.
    if global_field is not None and float(c.global_fallback_weight) > 0.0:
        eta = np.float32(c.global_fallback_weight)
        ug = _global_field_arrays(global_field, pad_origin, pad_shape, step)
        if ug is not None:
            finite = np.isfinite(ug)
            if np.any(finite):
                ug32 = np.where(finite, ug, np.float32(0.0)).astype(np.float32, copy=False)
                g_ug, g_ug_ok = _masked_gradient_3d(ug32, finite, step)
                use_fb = finite & g_ug_ok
                if not np.any(use_fb):
                    use_fb = finite
                ug32 *= eta
                g_ug *= eta
                np.add(num, ug32, out=num, where=use_fb)
                np.add(den, eta, out=den, where=use_fb)
                np.add(gnum, g_ug, out=gnum, where=use_fb[None])
                del ug32, g_ug, g_ug_ok, use_fb
            del finite
        del ug

    covered = den > 0.0
    # Reuse accumulation buffers once all tiles have contributed.
    u_pad, g_blend = num, gnum
    np.divide(num, den, out=u_pad, where=covered)
    np.divide(gnum, den[None], out=g_blend, where=covered[None])
    np.copyto(u_pad, 0.0, where=~covered)
    np.copyto(g_blend, 0.0, where=~covered[None])

    if bool(c.enable_screened_poisson):
        polished = screened_poisson_polish_chunk(
            u_pad,
            g_blend,
            covered,
            step_zyx=step,
            screening_length_cells=float(c.screening_length_cells),
            n_cg_iters=int(c.poisson_cg_iters),
            tol=float(c.poisson_tol),
            device=c.poisson_device,
            gpu_dtype=c.poisson_gpu_dtype,
        ).astype(np.float32)
    else:
        polished = u_pad

    # The diagnostic uses the final field only, including its halo.
    if np.any(covered):
        residual, has_grad = _masked_gradient_3d(polished, covered, step)
        residual -= g_blend
        np.square(residual, out=residual)
        seam = residual[0] + residual[1]
        seam += residual[2]
        np.sqrt(seam, out=seam)
        np.copyto(seam, 0.0, where=~has_grad)
        del residual
    else:
        seam = np.zeros(pad_shape, dtype=np.float32)

    sl_c = (slice(halo, halo + cz), slice(halo, halo + cy), slice(halo, halo + cx))
    u_out = polished[sl_c]
    seam_out = seam[sl_c]
    w_out = den[sl_c]

    z = chunk_origin[0] + np.arange(cz, dtype=np.float64) * step[0]
    umb = _umb_rows(umbilicus_fn, z)
    yg = chunk_origin[1] + np.arange(cy, dtype=np.float64) * step[1]
    xg = chunk_origin[2] + np.arange(cx, dtype=np.float64) * step[2]
    theta = np.arctan2(yg[None, :, None] - umb[:, 0, None, None], xg[None, None, :] - umb[:, 1, None, None])
    w_total = u_out + float(s_theta) * theta / (2.0 * math.pi)

    return {
        "u_tilde": u_out.astype(np.float32),
        "w_total": w_total.astype(np.float32),
        "weight": w_out.astype(np.float32),
        "seam_grad_mag": seam_out.astype(np.float32),
        "origin_zyx": chunk_origin.astype(np.float64),
        "step_zyx": step.astype(np.float64),
    }


def evaluate_fused_volume(
    fused: dict[str, np.ndarray],
    pts_zyx: np.ndarray,
    umbilicus_fn: Callable[[Any], np.ndarray],
    *,
    s_theta: float,
    mask_uncovered: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Trilinearly evaluate ``(w_total, u_tilde, theta)`` from a fused chunk/volume dict.

    By default points outside the grid sample the nearest edge. With
    ``mask_uncovered=True`` all three outputs are NaN outside the grid or if
    any interpolation corner has nonpositive or nonfinite weight.
    """

    pts = np.asarray(pts_zyx, dtype=np.float64).reshape(-1, 3)
    u_raw = np.asarray(fused["u_tilde"])
    u_arr = u_raw if u_raw.dtype in (np.float32, np.float64) else u_raw.astype(np.float32)
    origin = np.asarray(fused["origin_zyx"], dtype=np.float64).reshape(3)
    step = np.asarray(fused["step_zyx"], dtype=np.float64).reshape(3)
    idx = (pts - origin[None, :]) / step[None, :]
    shape_idx = np.asarray(u_arr.shape, dtype=np.float64) - 1.0
    if mask_uncovered:
        valid = np.all((idx >= 0.0) & (idx <= shape_idx), axis=1)
        idx[~valid] = 0.0
        if "weight" in fused:
            weight = fused["weight"]
            if weight.shape != u_arr.shape:
                raise ValueError("weight and u_tilde must have the same shape")
            lo = np.floor(idx).astype(np.intp)
            hi = np.minimum(lo + 1, np.asarray(u_arr.shape) - 1)
            # Positive corners guarantee a positive trilinear interpolant.
            # Gather only the queried corners, even for a large volume.
            for corner in product(*zip(lo.T, hi.T)):
                w = weight[corner]
                valid &= np.isfinite(w) & (w > 0)
        # Bounds-checked umbilicus functions must see only supported points.
        pts, idx = pts[valid], idx[valid]
    else:
        idx = np.clip(idx, 0.0, shape_idx)
    vals = map_coordinates(u_arr, [idx[:, 0], idx[:, 1], idx[:, 2]], order=1, mode="nearest").astype(np.float64)
    umb = _umb_rows(umbilicus_fn, pts[:, 0])
    theta = np.arctan2(pts[:, 1] - umb[:, 0], pts[:, 2] - umb[:, 1])
    w_total = vals + float(s_theta) * theta / (2.0 * math.pi)
    if mask_uncovered:
        out = np.full((3, valid.size), np.nan)
        out[:, valid] = w_total, vals, theta
        return out[0], out[1], out[2]
    return w_total, vals, theta


def audit_raw_tile_circulation(
    tiles: Sequence[WSMTileData],
    signs: Sequence[int] | np.ndarray,
    umbilicus_fn: Callable[[Any], np.ndarray],
    *,
    z_slice: float,
    radii: Sequence[float] = (300.0, 500.0, 700.0),
    n_angles: int = 72,
) -> dict[str, Any]:
    """Measure raw-tile signed circulation around closed circles (offsets cancel)."""

    s = np.asarray(signs, dtype=np.int64).reshape(-1)
    umb = _umb_rows(umbilicus_fn, np.asarray([z_slice], dtype=np.float64))[0]
    angles = np.linspace(0.0, 2.0 * math.pi, int(n_angles), endpoint=False)
    per_radius: list[float] = []
    coverage_fracs: list[float] = []
    for radius in radii:
        cy = umb[0] + float(radius) * np.sin(angles)
        cx = umb[1] + float(radius) * np.cos(angles)
        pts = np.stack([np.full_like(cy, float(z_slice)), cy, cx], axis=-1)
        nxt = np.roll(pts, -1, axis=0)
        circ = 0.0
        covered_steps = 0
        for k in range(len(angles)):
            p0 = pts[k]
            p1 = nxt[k]
            best_w = -1.0
            best_val = 0.0
            for idx, tile in enumerate(tiles):
                origin = np.asarray(tile.origin_zyx, dtype=np.float64).reshape(3)
                step = np.asarray(tile.step_zyx, dtype=np.float64).reshape(3)
                shape = np.asarray(tile.phi.shape, dtype=np.int64)
                hi = origin + (shape - 1) * step
                if np.any(p0 < origin - 1e-6) or np.any(p0 > hi + 1e-6):
                    continue
                if np.any(p1 < origin - 1e-6) or np.any(p1 > hi + 1e-6):
                    continue
                i0 = (p0 - origin) / step
                i1 = (p1 - origin) / step
                v0 = map_coordinates(
                    np.asarray(tile.phi, dtype=np.float64), [[i0[0]], [i0[1]], [i0[2]]], order=1, mode="nearest"
                )[0]
                v1 = map_coordinates(
                    np.asarray(tile.phi, dtype=np.float64), [[i1[0]], [i1[1]], [i1[2]]], order=1, mode="nearest"
                )[0]
                bp0 = map_coordinates(
                    np.asarray(tile.band_p, dtype=np.float64), [[i0[0]], [i0[1]], [i0[2]]], order=1, mode="nearest"
                )[0]
                fg = float(
                    map_coordinates(
                        np.asarray(tile.fg_mask, dtype=np.float64), [[i0[0]], [i0[1]], [i0[2]]], order=1, mode="nearest"
                    )[0]
                    * map_coordinates(
                        np.asarray(tile.fg_mask, dtype=np.float64), [[i1[0]], [i1[1]], [i1[2]]], order=1, mode="nearest"
                    )[0]
                )
                w = max(float(bp0), 0.05) * max(fg, 0.0)
                # Tie-break by taper so the most interior tile win the step.
                taper = raised_cosine_taper_3d(tuple(int(v) for v in shape), 8)
                t0 = map_coordinates(taper, [[i0[0]], [i0[1]], [i0[2]]], order=1, mode="nearest")[0]
                t1 = map_coordinates(taper, [[i1[0]], [i1[1]], [i1[2]]], order=1, mode="nearest")[0]
                score = float(1e-3 + min(t0, t1)) * w
                if score > best_w:
                    best_w = score
                    sig = float(s[idx]) if idx < s.size else 1.0
                    best_val = sig * (v1 - v0)
            if best_w > 0.0:
                circ += best_val
                covered_steps += 1
        per_radius.append(float(circ))
        coverage_fracs.append(float(covered_steps) / float(len(angles)))
    closed_circs = [c for c, f in zip(per_radius, coverage_fracs) if f >= 0.999]
    return {
        "radii": [float(r) for r in radii],
        "circulations": per_radius,
        "coverage_per_radius": coverage_fracs,
        "closed_loops": [bool(f >= 0.999) for f in coverage_fracs],
        "median_circulation": float(np.median(closed_circs)) if closed_circs else (float(np.median(per_radius)) if per_radius else 0.0),
        "median_closed_circulation": float(np.median(closed_circs)) if closed_circs else None,
        "coverage_frac": float(np.mean(coverage_fracs)) if coverage_fracs else 0.0,
    }


def _chunk_tile_index(
    tiles: Sequence[WSMTileData],
    origin: np.ndarray,
    shape: tuple[int, int, int],
    step: np.ndarray,
    chunk_shape: tuple[int, int, int],
    halo: int,
    *,
    margin: int = 0,
    slab_start: int | None = None,
) -> dict[tuple[int, int, int], list[int]]:
    """Index the clamped blend boxes plus Poisson halo in tile summation order."""
    starts = [
        np.array([slab_start]) if a == 0 and slab_start is not None else np.arange(0, n, c)
        for a, (n, c) in enumerate(zip(shape, chunk_shape))
    ]
    # The blend margin stops at the volume edge. The solve halo extends past it.
    chunk_lo, chunk_hi = [], []
    for a, start in enumerate(starts):
        lo = np.maximum(0, start - margin)
        hi = np.minimum(shape[a], start + chunk_shape[a] + margin)
        chunk_lo.append(origin[a] + lo * step[a] - halo * step[a])
        chunk_hi.append(chunk_lo[a] + (hi - lo + 2 * halo - 1) * step[a])
    z_index = 0 if slab_start is None else slab_start // chunk_shape[0]
    index: dict[tuple[int, int, int], list[int]] = {}
    for i, tile in enumerate(tiles):
        lo = np.asarray(tile.origin_zyx, dtype=np.float64).reshape(3)
        hi = lo + (np.asarray(tile.phi.shape) - 1) * np.asarray(tile.step_zyx).reshape(3)
        ranges = [
            range(
                int(np.searchsorted(chunk_hi[a], lo[a] - 1e-6, side="left")),
                int(np.searchsorted(chunk_lo[a] - 1e-6, hi[a], side="right")),
            )
            for a in range(3)
        ]
        for z, y, x in product(*ranges):
            index.setdefault((z + z_index, y, x), []).append(i)
    return index


def _ordered_chunks(fn: Callable, starts, workers: int):
    """Keep at most workers chunks in flight, including results waiting to be written."""
    if workers == 1:
        yield from map(fn, starts)
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = deque(pool.submit(fn, pos) for pos in islice(starts, workers))
        for pos in starts:
            yield pending.popleft().result()
            pending.append(pool.submit(fn, pos))
        while pending:
            yield pending.popleft().result()


def _blend_axis_weights(start: int, stop: int, size: int, margin: int) -> np.ndarray:
    """Raised-cosine weights on a clamped, margin-extended logical interval."""
    lo, hi = max(0, start - margin), min(size, stop + margin)
    weights = np.ones(hi - lo, dtype=np.float64)
    if not margin or (start == 0 and stop == size):
        return weights
    ramp = np.sin((np.arange(2 * margin) + 0.5) * (math.pi / (4 * margin))) ** 2
    if start > 0:
        weights[:2 * margin] = ramp[:hi - lo]
    if stop < size:
        # A short last chunk can truncate both ramps at the same physical edge.
        n = hi - (stop - margin)
        weights[-n:] = 1.0 - ramp[:n]
    return weights


def _accumulate_blend(
    slab: tuple[np.ndarray, ...],
    logical: tuple[slice, ...],
    shape: tuple[int, ...],
    margin: int,
    fused: dict[str, np.ndarray],
) -> None:
    """Add a solved extended chunk to four sums on the current Z slab."""
    wz, wy, wx = (
        _blend_axis_weights(s.start, s.stop, size, margin)
        for s, size in zip(logical, shape)
    )
    ys, xs = (
        slice(max(0, s.start - margin), min(size, s.stop + margin))
        for s, size in zip(logical[1:], shape[1:])
    )
    num_u, den_u, num_seam, num_w = (a[:len(wz), ys, xs] for a in slab)
    window = wz[:, None, None] * wy[None, :, None] * wx[None, None, :]
    num_w += window * fused["weight"]
    window[fused["weight"] <= 0] = 0.0
    den_u += window
    num_u += window * fused["u_tilde"]
    num_seam += window * fused["seam_grad_mag"]


def _finalize_blend(
    slab: tuple[np.ndarray, ...],
    z_start: int,
    z_stop: int,
    chunk_shape: tuple[int, ...],
    origin: np.ndarray,
    step: np.ndarray,
    umbilicus_fn: Callable[[Any], np.ndarray],
    s_theta: float,
):
    """Normalize completed planes and retwist the stored float32 field in bounded blocks."""
    _, height, width = slab[0].shape
    cz, cy, cx = chunk_shape
    for z0 in range(z_start, z_stop, cz):
        z1 = min(z0 + cz, z_stop)
        umb = _umb_rows(umbilicus_fn, origin[0] + np.arange(z0, z1) * step[0])
        zs = slice(z0 - z_start, z1 - z_start)
        for y0 in range(0, height, cy):
            ys = slice(y0, min(y0 + cy, height))
            y = origin[1] + np.arange(ys.start, ys.stop) * step[1]
            for x0 in range(0, width, cx):
                xs = slice(x0, min(x0 + cx, width))
                x = origin[2] + np.arange(xs.start, xs.stop) * step[2]
                u, den, seam, weight = (a[zs, ys, xs] for a in slab)
                covered = den > 0
                # Zero support leaves both zero-initialized numerators unchanged.
                np.divide(u, den, out=u, where=covered)
                np.divide(seam, den, out=seam, where=covered)
                u32 = u.astype(np.float32)
                theta = np.arctan2(y[None, :, None] - umb[:, 0, None, None],
                                   x[None, None, :] - umb[:, 1, None, None])
                total = u32 + float(s_theta) * theta / (2.0 * math.pi)
                yield (slice(z0, z1), ys, xs), {
                    "u_tilde": u32, "w_total": total.astype(np.float32),
                    "weight": weight.astype(np.float32), "seam_grad_mag": seam.astype(np.float32),
                }


def stream_fused_to_zarr(
    tiles: Sequence[WSMTileData],
    signs: Sequence[int] | np.ndarray,
    offsets: Sequence[float] | np.ndarray,
    umbilicus_fn: Callable[[Any], np.ndarray],
    *,
    s_theta: float,
    out_zarr_path: str | Path,
    grid_origin_zyx: Sequence[float] | np.ndarray,
    grid_shape_zyx: Sequence[int],
    step_zyx: Sequence[float] = (2.0, 2.0, 2.0),
    global_field: WindingField | None = None,
    cfg: WSMFusionConfig | None = None,
    theta_refs: Sequence[float] | None = None,
    workers: int = 1,
) -> dict[str, Any]:
    """Stream chunked fusion into a Zarr group with approximate seam quantiles.

    With workers > 1, compute up to that many chunks concurrently. Inputs and
    the umbilicus callback must support concurrent reads. Budget one chunk
    workspace per worker, including its halo. Zarr writes remain serial and
    deterministic. Use one worker on GPU to keep device memory bounded.
    Blending additionally needs four float64 accumulators spanning at most
    chunk_shape[0] + 2 * chunk_blend_margin planes, independent of volume depth.
    """

    import zarr

    c = cfg if cfg is not None else WSMFusionConfig()
    origin = np.asarray(grid_origin_zyx, dtype=np.float64).reshape(3)
    shape = tuple(int(v) for v in grid_shape_zyx)
    step = np.asarray(step_zyx, dtype=np.float64).reshape(3)
    chunk_shape = tuple(int(v) for v in c.chunk_shape)
    workers = integer_index(workers)
    if workers < 1:
        raise ValueError("workers must be positive")
    if (len(shape) != 3 or len(chunk_shape) != 3 or min(shape + chunk_shape) < 1
            or not np.isfinite(origin).all() or not np.isfinite(step).all() or np.any(step <= 0)):
        raise ValueError("fusion requires a finite origin and positive 3D grid, chunk shape and step")
    margin = integer_index(c.chunk_blend_margin)
    if any(2 * margin > cs and n > cs for n, cs in zip(shape, chunk_shape)):
        raise ValueError("2 * chunk_blend_margin must not exceed chunk_shape on any split axis")
    root = zarr.open_group(str(out_zarr_path), mode="w")
    chunks_clamped = tuple(min(cs, s) for cs, s in zip(chunk_shape, shape))

    def _mk_arr(name: str):
        if hasattr(root, "create_array"):
            return root.create_array(name, shape=shape, chunks=chunks_clamped, dtype="f4", overwrite=True)
        return root.create_dataset(name, shape=shape, chunks=chunks_clamped, dtype="f4", overwrite=True)

    u_arr = _mk_arr("u_tilde")
    w_arr = _mk_arr("w_total")
    weight_arr = _mk_arr("weight")
    seam_arr = _mk_arr("seam_grad_mag")
    # A supplied canonical angle only needs the separable exclusion test.
    resolved_theta_refs = []
    crosses_flags = []
    for i, tile in enumerate(tiles):
        if theta_refs is not None and i < len(theta_refs):
            ref = float(theta_refs[i])
            crosses = _tile_crosses_umbilicus(tile, umbilicus_fn, c.umb_exclude_radius)
        else:
            ref, crosses = _tile_theta_ref(tile, umbilicus_fn, umb_exclude_radius=c.umb_exclude_radius)
        resolved_theta_refs.append(ref)
        crosses_flags.append(crosses)
    halo = max(0, int(c.halo_cells)) if c.enable_screened_poisson else 0
    signs_arr = np.asarray(signs, dtype=np.int64)
    offsets_arr = np.asarray(offsets, dtype=np.float64)
    peak_tiles = 0
    seam_vals: list[np.ndarray] = []
    n_chunks = 0
    cz, cy, cx = chunk_shape
    index: dict[tuple[int, int, int], list[int]]

    def compute(pos: tuple[int, int, int]):
        z0, y0, x0 = pos
        z1, y1, x1 = min(z0 + cz, shape[0]), min(y0 + cy, shape[1]), min(x0 + cx, shape[2])
        sl = (slice(z0, z1), slice(y0, y1), slice(x0, x1))
        candidates = index.get((z0 // cz, y0 // cy, x0 // cx), [])
        if margin:
            z0, y0, x0 = (max(0, s.start - margin) for s in sl)
            z1, y1, x1 = (min(n, s.stop + margin) for s, n in zip(sl, shape))
        cshape = (z1 - z0, y1 - y0, x1 - x0)
        corigin = origin + np.array([z0, y0, x0], dtype=np.float64) * step
        fused = fuse_untwisted_chunk(
            tiles,
            signs_arr,
            offsets_arr,
            umbilicus_fn,
            s_theta=s_theta,
            chunk_origin_zyx=corigin,
            chunk_shape_zyx=cshape,
            step_zyx=step,
            global_field=global_field,
            cfg=c,
            theta_refs=resolved_theta_refs,
            _crosses_flags=crosses_flags,
            _tile_indices=candidates,
        )
        # Count intersecting tiles cheaply for peak-tile tracking.
        n_int = 0
        chi = corigin + (np.asarray(cshape, dtype=np.float64) - 1.0) * step
        for i in candidates:
            tile = tiles[i]
            to = np.asarray(tile.origin_zyx, dtype=np.float64).reshape(3)
            ts = np.asarray(tile.step_zyx, dtype=np.float64).reshape(3)
            th = to + (np.asarray(tile.phi.shape, dtype=np.float64) - 1.0) * ts
            if np.all(th >= corigin - 1e-6) and np.all(to <= chi + 1e-6):
                n_int += 1
        return sl, fused, n_int

    def output_chunks():
        nonlocal index, peak_tiles, n_chunks
        if not margin:
            index = _chunk_tile_index(tiles, origin, shape, step, chunk_shape, halo)
            starts = product(*(range(0, n, size) for n, size in zip(shape, chunk_shape)))
            for sl, fused, n_int in _ordered_chunks(compute, starts, workers):
                peak_tiles = max(peak_tiles, n_int)
                n_chunks += 1
                yield sl, fused
                del fused
            return

        slab_shape = (min(shape[0], cz + 2 * margin), shape[1], shape[2])
        slab = tuple(np.zeros(slab_shape, dtype=np.float64) for _ in range(4))
        for z0 in range(0, shape[0], cz):
            z1 = min(z0 + cz, shape[0])
            lo, hi = max(0, z0 - margin), min(shape[0], z1 + margin)
            index = _chunk_tile_index(tiles, origin, shape, step, chunk_shape, halo,
                                      margin=margin, slab_start=z0)
            starts = product((z0,), range(0, shape[1], cy), range(0, shape[2], cx))
            for sl, fused, n_int in _ordered_chunks(compute, starts, workers):
                peak_tiles = max(peak_tiles, n_int)
                n_chunks += 1
                _accumulate_blend(slab, sl, shape, margin, fused)
                del fused
            # The next slab starts at z1 - margin. Everything before it is final.
            stop = z1 if z1 == shape[0] else z1 - margin
            yield from _finalize_blend(slab, lo, stop, chunk_shape, origin, step,
                                       umbilicus_fn, s_theta)
            if stop < hi:
                keep = hi - stop
                for buf in slab:
                    buf[:keep] = buf[stop - lo:hi - lo]
                    buf[keep:].fill(0.0)

    # Sample at most 2^20 covered voxels across the blended volume. Advance a
    # single deterministic stride across blocks, even on sparsely covered grids.
    stride = (math.prod(shape) + (1 << 20) - 1) // (1 << 20)
    offset = 0
    for sl, fused in output_chunks():
        u_arr[sl] = fused["u_tilde"]
        w_arr[sl] = fused["w_total"]
        weight_arr[sl] = fused["weight"]
        seam_arr[sl] = fused["seam_grad_mag"]
        w_pos = np.asarray(fused["weight"]) > 0.0
        if np.any(w_pos):
            sv = np.asarray(fused["seam_grad_mag"], dtype=np.float32)[w_pos]
            if margin:
                sample = sv[offset::stride]
                offset = (offset - sv.size) % stride
                if sample.size:
                    seam_vals.append(sample.copy())
            else:
                # Preserve the legacy sample stride exactly.
                if sv.size > 16384:
                    stride_s = max(1, sv.size // 16384)
                    sv = sv[::stride_s].copy()
                seam_vals.append(sv)
        del fused

    all_seam = np.concatenate(seam_vals) if seam_vals else np.zeros(1)
    stats = {
        "n_chunks": int(n_chunks),
        "peak_chunk_tiles": int(peak_tiles),
        "seam_grad_median": float(np.median(all_seam)),
        "seam_grad_p95": float(np.percentile(all_seam, 95)),
    }
    root.attrs["s_theta"] = float(s_theta)
    root.attrs["origin_zyx"] = [float(v) for v in origin]
    root.attrs["step_zyx"] = [float(v) for v in step]
    root.attrs["shape_zyx"] = [int(v) for v in shape]
    return stats
