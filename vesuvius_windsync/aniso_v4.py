"""WindSync v4.0: CT structure-tensor guided SINA, rank-conditioned Aniso-CG, and Hodge CT auto-chirality.

This module is a strictly additive layer on top of the v3.0 three-stage pipeline in
:mod:`vesuvius_windsync.field`.  It provides

* :class:`AnisoV4Config` -- frozen validated defaults for every v4.0 knob.
* :func:`separable_gauss3d` -- elementwise separable 3D Gaussian (no ``F.conv3d``, hence no
  MIOpen/ROCm stall and no ``/tmp`` permission requirement).
* :func:`compute_structure_tensor_cell_centers` -- CT structure-tensor eigenvectors and
  coherence at cell centres of a coarse grid, with ``np.linalg.eigh`` (never
  ``torch.linalg.eigh``) and atomic ``.npz`` caching.
* :func:`measure_ray_collinearity` -- spectral rank-1 collinearity ``tr(A_ray^2)`` of the
  per-cell ray bundle, used as the rank-conditioned solver gate.
* :func:`estimate_hodge_chirality_with_st` -- ray-only *and* CT-completed Helmholtz-Hodge
  harmonic projections with the frozen decision rule for ``s_theta``.
* :func:`solve_fullrank_aniso_cg` -- matrix-free Jacobi-PCG SPD solve of the full-rank
  per-ray length-weighted energy plus a coherence-weighted tangential prior.
* :func:`refine_stage2_sina` -- exact multi-resolution trilinear Huber refinement augmented
  with the regularized Scale-Invariant Sheet-Normal Alignment loss (``SINA_EPS = 1e-8``,
  detached activity weight ``SINA_ACTIVE_EPS = 4e-4``), whose exact radial derivative is
  non-positive (``O(SINA_EPS / ||g||^2)``, zero in the ``SINA_EPS -> 0`` limit) and therefore
  never exerts inward radial shrinkage.
* :func:`solve_winding_field_v4` -- end-to-end v4.0 pipeline returning a full
  :class:`~vesuvius_windsync.field.FieldSolveResult`.

Grid conventions: structure-tensor arrays describe a ``(cz, cy, cx)`` grid of *cells* covering
``origin_zyx + [0, span_zyx]``; sample ``i`` along an axis sits at the cell centre
``origin + (i + 0.5) * span / n``.  The v4.0 cubic node grid is identical to that cell grid, so
structure-tensor lookups at nodes are exact identity index mappings.

All v3.0 entry points, file formats and CLI invocations are untouched.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import os
from pathlib import Path
import time
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F

from vesuvius_windsync.field import (
    FieldConfig,
    FieldSolveResult,
    WindingField,
    _estimate_c_harm,
    _extract_ray_intervals,
    _normalize_xyz_for_grid_sample,
    _resolve_s_theta,
    _sample_refine_pairs,
    _solve_coarse_system,
    purify_store_with_field,
    solve_stage1_poisson,
)
from vesuvius_windsync.io import WindingStoreData

RAY_ONLY_HODGE_FLOOR = 0.25
ST_HODGE_FLOOR = 0.20
MIN_RAY_COLLINEARITY_CELLS = 5
MIN_RAY_COLLINEARITY_CELLS_FALLBACK = 2
ST_HALO_VOXELS = 2
ST_CACHE_VERSION = 1
SINA_EPS = 1e-8
SINA_ACTIVE_EPS = 4e-4
CG_STABILIZER = 0.02
_DEVICE_KEYS = ("auto", "cpu", "cuda")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class AnisoV4Config:
    """Frozen, validated configuration for the WindSync v4.0 CT-guided solver."""

    lam_sina: float = 0.25
    beta_rank1: float = 5.0
    rho_col_threshold: float = 0.99
    st_sigma_d: float = 1.0
    st_sigma_i: float = 4.0
    st_z_chunk: int = 64
    st_grid_spacing: float = 32.0
    eps_fill: float = 0.05
    cg_maxiter: int = 1200
    cg_rtol: float = 1e-5
    refine_spacings: tuple[float, ...] = (64.0, 32.0, 24.0)
    refine_steps: tuple[int, ...] = (240, 140, 90)
    refine_lrs: tuple[float, ...] = (0.15, 0.06, 0.04)
    refine_tp_weights: tuple[float, ...] = (0.005, 0.003, 0.002)
    refine_batch_size: int = 250_000
    device: str = "auto"
    st_cache_path: str | Path | None = None
    eps_fill_mode: str = "uniform"
    skip_coarser_refine_levels: bool = False
    diag_sync_every: int = 20

    def __post_init__(self) -> None:
        if str(self.eps_fill_mode) not in ("uniform", "support_aware"):
            raise ValueError(
                f"AnisoV4Config.eps_fill_mode must be 'uniform' or 'support_aware', got {self.eps_fill_mode!r}"
            )
        if int(self.diag_sync_every) < 1:
            raise ValueError(f"AnisoV4Config.diag_sync_every must be >= 1, got {self.diag_sync_every!r}")
        for name in ("lam_sina", "beta_rank1", "st_sigma_d", "st_sigma_i", "eps_fill", "cg_rtol"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"AnisoV4Config.{name} must be a finite non-negative float, got {value!r}")
        if not (0.0 < float(self.rho_col_threshold) <= 1.0):
            raise ValueError(f"AnisoV4Config.rho_col_threshold must lie in (0, 1], got {self.rho_col_threshold!r}")
        if not np.isfinite(float(self.st_grid_spacing)) or float(self.st_grid_spacing) <= 0.0:
            raise ValueError(f"AnisoV4Config.st_grid_spacing must be positive and finite, got {self.st_grid_spacing!r}")
        for name in ("st_z_chunk", "cg_maxiter", "refine_batch_size"):
            if int(getattr(self, name)) < 1:
                raise ValueError(f"AnisoV4Config.{name} must be >= 1, got {getattr(self, name)!r}")
        n_levels = len(self.refine_spacings)
        if n_levels == 0:
            raise ValueError("AnisoV4Config.refine_spacings must contain at least one level")
        for name in ("refine_steps", "refine_lrs", "refine_tp_weights"):
            if len(getattr(self, name)) != n_levels:
                raise ValueError(
                    f"AnisoV4Config.{name} must have {n_levels} entries to match refine_spacings, "
                    f"got {len(getattr(self, name))}"
                )
        if any(float(v) <= 0.0 for v in self.refine_spacings):
            raise ValueError("AnisoV4Config.refine_spacings entries must be positive")
        if any(int(v) < 1 for v in self.refine_steps):
            raise ValueError("AnisoV4Config.refine_steps entries must be >= 1")
        if any(float(v) <= 0.0 for v in self.refine_lrs):
            raise ValueError("AnisoV4Config.refine_lrs entries must be positive")
        if any(float(v) < 0.0 for v in self.refine_tp_weights):
            raise ValueError("AnisoV4Config.refine_tp_weights entries must be non-negative")
        if str(self.device).strip().lower().split(":")[0] not in _DEVICE_KEYS:
            raise ValueError(
                f"AnisoV4Config.device must be one of {_DEVICE_KEYS} or 'cuda:N', got {self.device!r}"
            )

    def resolved_grid_spacing(self, span_zyx: np.ndarray) -> float:
        """Return ``st_grid_spacing``, auto-capped to ``48.0`` when the node count exceeds 5M."""

        span = np.asarray(span_zyx, dtype=np.float64).reshape(3)
        spacing = float(self.st_grid_spacing)
        if _grid_node_count(span, spacing) > 5_000_000:
            spacing = max(spacing, 48.0)
        return spacing


def _grid_node_count(span_zyx: np.ndarray, spacing: float) -> float:
    counts = [max(float(np.floor(float(s) / float(spacing))) + 1.0, 4.0) for s in np.asarray(span_zyx).reshape(3)]
    return float(np.prod(counts))


def _resolve_torch_device(spec: str | torch.device | None) -> torch.device:
    """Resolve a device specification to a concrete ``torch.device``."""

    if isinstance(spec, torch.device):
        if spec.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("A CUDA device was requested but torch.cuda.is_available() is False")
        return spec
    key = "auto" if spec is None else str(spec).strip().lower()
    if key == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if key.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("A CUDA device was requested but torch.cuda.is_available() is False")
        return torch.device(key)
    if key == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unsupported device specification: {spec!r}")


class _ConfigView:
    """Read v4 or v3 config attributes with ``FieldConfig`` defaults as fallback."""

    def __init__(self, cfg: Any) -> None:
        base = FieldConfig()
        for name in (
            "coarse_spacing",
            "cg_maxiter",
            "cg_rtol",
            "eps_fill",
            "gradient_estimator",
            "max_node_weight",
            "max_spacing",
            "min_abs_trend",
            "min_spacing",
            "min_voxel_count",
            "num_threads",
        ):
            setattr(self, name, getattr(cfg, name, getattr(base, name)))


# ---------------------------------------------------------------------------
# Separable Gaussian and differential operators (elementwise, no conv3d)
# ---------------------------------------------------------------------------


def _gauss_kernel_1d(sigma: float, dtype: torch.dtype) -> torch.Tensor:
    radius = max(1, int(4.0 * float(sigma) + 0.5))
    x = torch.arange(-radius, radius + 1, dtype=dtype)
    weights = torch.exp(-0.5 * (x / float(sigma)).pow(2))
    return weights / weights.sum()


def separable_gauss3d(vol: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable 3D Gaussian blur using replicate padding and elementwise accumulation.

    Matches ``scipy.ndimage.gaussian_filter(vol, sigma, mode="nearest")`` (4-sigma kernel
    truncation, normalized weights).  Implemented with ``F.pad(mode="replicate")`` plus
    ``acc.add_(shifted, alpha=w)``, so it never issues a ``conv3d`` call and stays free of AMD
    ROCm MIOpen stalls and ``/tmp`` permission requirements.
    """

    if vol.ndim != 3:
        raise ValueError(f"separable_gauss3d expects a 3D tensor, got shape {tuple(vol.shape)}")
    if vol.numel() == 0:
        raise ValueError("separable_gauss3d expects a non-empty tensor")
    if not np.isfinite(float(sigma)) or float(sigma) < 0.0:
        raise ValueError(f"sigma must be a finite non-negative float, got {sigma!r}")
    out_dtype = vol.dtype
    work_dtype = torch.float64 if out_dtype == torch.float64 else torch.float32
    src = vol.to(work_dtype).contiguous()
    if float(sigma) == 0.0:
        return src.to(out_dtype)
    weights = _gauss_kernel_1d(float(sigma), work_dtype)
    radius = (int(weights.numel()) - 1) // 2
    for axis in range(3):
        # ``F.pad(mode="replicate")`` only accepts padding on the trailing 3 dims, so the target
        # axis is moved last and padded there; the remaining pad entries are left at zero.
        work = src.movedim(axis, -1).contiguous()
        n = int(work.shape[-1])
        padded = F.pad(work, (radius, radius), mode="replicate")
        acc = torch.zeros_like(work)
        for k in range(int(weights.numel())):
            acc.add_(padded[..., k:k + n], alpha=float(weights[k]))
        src = acc.movedim(-1, axis).contiguous()
    return src.to(out_dtype)


def _central_gradient(vol: torch.Tensor, axis: int, spacing: float) -> torch.Tensor:
    """Central difference along ``axis`` with replicate boundary handling (shape preserving)."""

    if vol.ndim != 3:
        raise ValueError(f"expected a 3D tensor, got shape {tuple(vol.shape)}")
    if int(vol.shape[axis]) < 2:
        return torch.zeros_like(vol)
    padded = F.pad(vol.contiguous().view(1, 1, *vol.shape), (1, 1, 1, 1, 1, 1), mode="replicate")[0, 0]
    hi = [slice(1, -1)] * 3
    lo = [slice(1, -1)] * 3
    hi[int(axis)] = slice(2, None)
    lo[int(axis)] = slice(None, -2)
    return (padded[tuple(hi)] - padded[tuple(lo)]) / (2.0 * float(max(spacing, 1e-9)))


# ---------------------------------------------------------------------------
# CT structure tensor
# ---------------------------------------------------------------------------


class _SqueezeChannel:
    """3D view over a 4D Zarr array with exactly one singleton axis."""

    def __init__(self, arr: Any, axis: int) -> None:
        self._arr = arr
        self._axis = int(axis)
        self.shape = tuple(s for i, s in enumerate(arr.shape) if i != self._axis)

    def __getitem__(self, key: tuple[slice, ...]) -> np.ndarray:
        full = list(key)
        full.insert(self._axis, 0)
        return np.squeeze(np.asarray(self._arr[tuple(full)]), axis=self._axis)


def _open_ct_level(ct_zarr_path: str | Path) -> Any:
    """Open a single-level ``Z, Y, X`` CT array from a Zarr store, group, or directory."""

    try:
        import zarr
    except ImportError as exc:  # pragma: no cover - only without the zarr extra installed
        raise RuntimeError("zarr is required to read CT structure tensors; install vesuvius-windsync[zarr]") from exc

    path = Path(ct_zarr_path)
    if not path.exists():
        raise FileNotFoundError(f"CT Zarr level not found: {path}")
    node = zarr.open(str(path), mode="r")
    arr = node
    if not hasattr(node, "shape"):
        keys = [str(k) for k in getattr(node, "array_keys", lambda: [])()]
        if not keys:
            raise ValueError(f"No arrays found inside CT Zarr group: {path}")
        arr = node[sorted(keys)[0]]
    shape = tuple(int(v) for v in arr.shape)
    if len(shape) == 4:
        single = [i for i, s in enumerate(shape) if s == 1]
        if len(single) != 1:
            raise ValueError(f"Multi-channel CT level is not supported: shape {shape} at {path}")
        arr = _SqueezeChannel(arr, single[0])
        shape = tuple(int(v) for v in arr.shape)
    if len(shape) != 3:
        raise ValueError(f"CT level must be 3D (Z, Y, X) after squeezing channels, got {shape} at {path}")
    return arr


def _cell_positions(origin_zyx: np.ndarray, span_zyx: np.ndarray, grid_shape: tuple[int, int, int], dtype=np.float64) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cell-centre coordinates along each axis for the ``(cz, cy, cx)`` cell grid."""

    origin = np.asarray(origin_zyx, dtype=np.float64).reshape(3)
    span = np.asarray(span_zyx, dtype=np.float64).reshape(3)
    axes = []
    for a in range(3):
        n = int(grid_shape[a])
        axes.append((origin[a] + (np.arange(n, dtype=np.float64) + 0.5) * (span[a] / float(n))).astype(dtype))
    return axes[0], axes[1], axes[2]


def _atomic_savez(path: Path, **arrays: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # ``np.savez_compressed`` appends ``.npz`` unless the target already ends in it, so the temp
    # name keeps the suffix; the real file is still created by the atomic ``os.replace`` below.
    tmp = path.with_name(f".{path.stem}.tmp{os.getpid()}{path.suffix or '.npz'}")
    try:
        np.savez_compressed(tmp, **arrays)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def compute_structure_tensor_cell_centers(
    ct_zarr_path: str | Path,
    origin_zyx: np.ndarray,
    span_zyx: np.ndarray,
    grid_shape: tuple[int, int, int],
    *,
    ct_scale_from_l0: float = 4.0,
    downsample_factor: int = 1,
    sigma_d: float = 1.0,
    sigma_i: float = 4.0,
    z_chunk: int = 64,
    device: str | torch.device | None = None,
    cache_path: str | Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute CT structure-tensor eigenvectors and coherence at cell centres.

    Parameters
    ----------
    ct_zarr_path:
        Path to a single CT OME-Zarr level (for example ``vol.zarr/2``).  The array is ``Z, Y, X``
        (a singleton channel axis is squeezed).
    origin_zyx, span_zyx:
        Region of interest in level-0 (L0) voxel coordinates.
    grid_shape:
        ``(cz, cy, cx)`` cell counts.  Cell centres are ``origin + (i + 0.5) * span / cells``.
    ct_scale_from_l0:
        Level-array voxels per L0 voxel (``4.0`` for level 2 of a 2x pyramid).
    downsample_factor:
        Integer box-average factor applied to the CT slab before gradients (``1`` disables).
    sigma_i, sigma_d:
        Integration and differentiation scales, in level-array voxels.  ``sigma_d`` pre-smooths
        the slab before the gradient; ``sigma_i`` integrates the outer product afterwards.
    z_chunk:
        Output cells per Z slab; bounds peak memory.
    cache_path:
        Optional ``.npz`` path, written atomically and reused verbatim when present.

    Returns
    -------
    ``(nrm, coh)`` with shapes ``(cz, cy, cx, 3)`` and ``(cz, cy, cx)``.  ``nrm`` is the
    eigenvector of the *largest* structure-tensor eigenvalue -- the direction of steepest
    intensity change, i.e. the papyrus sheet normal -- with a deterministic sign (dominant
    component positive).  ``coh`` is the scale-invariant planar-sheet coherence
    ``((l1 - l2) / (l1 + 1e-4)) * (l1 / (l1 + 1e-3 * max(1, p95(l1))))`` clipped to ``[0, 1]``,
    which reaches ``1`` for a clean sheet stack and stays near ``0`` for air.  Cells outside the
    CT array get ``nrm = (0, 0, 1)`` and ``coh = 0``.
    """

    origin = np.asarray(origin_zyx, dtype=np.float64).reshape(3)
    span = np.asarray(span_zyx, dtype=np.float64).reshape(3)
    grid = tuple(int(v) for v in grid_shape)
    if len(grid) != 3 or any(g < 1 for g in grid):
        raise ValueError(f"grid_shape must be three positive ints, got {grid_shape!r}")
    if not np.all(np.isfinite(origin)) or not np.all(np.isfinite(span)):
        raise ValueError("origin_zyx and span_zyx must be finite")
    if np.any(span <= 0.0):
        raise ValueError(f"span_zyx must be strictly positive, got {span!r}")
    if not np.isfinite(float(ct_scale_from_l0)) or float(ct_scale_from_l0) <= 0.0:
        raise ValueError(f"ct_scale_from_l0 must be a positive finite float, got {ct_scale_from_l0!r}")
    if int(downsample_factor) < 1:
        raise ValueError(f"downsample_factor must be >= 1, got {downsample_factor!r}")
    if int(z_chunk) < 1:
        raise ValueError(f"z_chunk must be >= 1, got {z_chunk!r}")

    if cache_path is not None:
        cache = Path(cache_path)
        if cache.is_file():
            with np.load(cache, allow_pickle=False) as zf:
                nrm_c = np.asarray(zf["nrm"], dtype=np.float32)
                coh_c = np.asarray(zf["coh"], dtype=np.float32)
                cached_grid = tuple(int(v) for v in np.asarray(zf["grid_shape"]).reshape(3))
                cached_origin = np.asarray(zf["origin_zyx"], dtype=np.float64).reshape(3)
                cached_span = np.asarray(zf["span_zyx"], dtype=np.float64).reshape(3)
            same_region = bool(np.allclose(cached_origin, origin, atol=1e-6) and np.allclose(cached_span, span, atol=1e-6))
            if nrm_c.shape != grid + (3,) or coh_c.shape != grid or cached_grid != grid or not same_region:
                raise ValueError(
                    f"structure-tensor cache {cache} holds nrm {nrm_c.shape}, coh {coh_c.shape}, grid {cached_grid}, "
                    f"origin {cached_origin.tolist()}, span {cached_span.tolist()}; expected {grid + (3,)}, {grid}, "
                    f"{grid} at origin {origin.tolist()} span {span.tolist()}"
                )
            return nrm_c, coh_c

    arr = _open_ct_level(ct_zarr_path)
    level_shape = tuple(int(v) for v in arr.shape)
    dev = _resolve_torch_device(device)
    k = int(downsample_factor)

    zc, yc, xc = _cell_positions(origin, span, grid, dtype=np.float64)
    scale = float(ct_scale_from_l0)
    pooled = [[(c / scale + 0.5) / float(k) - 0.5 for c in axis] for axis in (zc, yc, xc)]
    pooled = [np.asarray(axis, dtype=np.float64) for axis in pooled]

    radius = int(4.0 * float(sigma_i) + 0.5) + int(4.0 * float(sigma_d) + 0.5) + ST_HALO_VOXELS
    halo = int(np.ceil(radius / float(k))) + 1

    def _bounds(lo: float, hi: float, limit: int) -> tuple[int, int]:
        start = max(0, int(np.floor(lo)) * k)
        stop = min(limit, (int(np.ceil(hi)) + 1) * k)
        return start, max(stop, start)

    ys, ye = _bounds(pooled[1].min() - halo, pooled[1].max() + halo, level_shape[1])
    xs, xe = _bounds(pooled[2].min() - halo, pooled[2].max() + halo, level_shape[2])
    if ye <= ys or xe <= xs:
        raise ValueError(
            f"requested region origin={origin.tolist()} span={span.tolist()} lies outside CT level shape {level_shape}"
        )

    nrm_out = np.zeros(grid + (3,), dtype=np.float32)
    nrm_out[..., 2] = 1.0
    coh_out = np.zeros(grid, dtype=np.float32)

    for cz0 in range(0, grid[0], int(z_chunk)):
        cz1 = min(grid[0], cz0 + int(z_chunk))
        zs, ze = _bounds(pooled[0][cz0:cz1].min() - halo, pooled[0][cz0:cz1].max() + halo, level_shape[0])
        if ze <= zs:
            continue
        slab = np.asarray(arr[zs:ze, ys:ye, xs:xe], dtype=np.float32)
        if slab.size == 0:
            continue
        vol = torch.nan_to_num(torch.from_numpy(np.ascontiguousarray(slab)).to(dev), nan=0.0, posinf=0.0, neginf=0.0)
        if k > 1:
            vol = F.avg_pool3d(vol[None, None], kernel_size=k, ceil_mode=True)[0, 0]

        # Pre-smooth with the *differentiation* scale, then integrate |grad grad| with the
        # *integration* scale (Koethe's classic structure-tensor ordering).
        smooth = separable_gauss3d(vol, float(sigma_d)) if float(sigma_d) > 0.0 else vol
        grad = [_central_gradient(smooth, axis, 1.0) for axis in range(3)]
        comps: list[np.ndarray] = []
        for a in range(3):
            for b in range(a, 3):
                prod = grad[a] * grad[b]
                tensor = separable_gauss3d(prod, float(sigma_i)) if float(sigma_i) > 0.0 else prod
                comps.append(tensor.detach().to("cpu").numpy())

        pz0, py0, px0 = zs // k, ys // k, xs // k
        idx: list[np.ndarray] = []
        ok: list[np.ndarray] = []
        for axis_local, (base, extent) in enumerate(((pz0, comps[0].shape[0]), (py0, comps[0].shape[1]), (px0, comps[0].shape[2]))):
            raw = np.rint(pooled[axis_local] - base).astype(np.int64)
            ok.append((raw >= 0) & (raw < extent))
            idx.append(np.clip(raw, 0, extent - 1))
        valid = ok[0][cz0:cz1, None, None] & ok[1][None, :, None] & ok[2][None, None, :]
        if not np.any(valid):
            continue

        zi, yi, xi = idx[0][cz0:cz1], idx[1], idx[2]
        Zi, Yi, Xi = np.meshgrid(zi, yi, xi, indexing="ij")
        t00, t01, t02, t11, t12, t22 = (c[Zi, Yi, Xi] for c in comps)
        mats = np.empty(t00.shape + (3, 3), dtype=np.float64)
        mats[..., 0, 0] = t00
        mats[..., 0, 1] = t01
        mats[..., 0, 2] = t02
        mats[..., 1, 0] = t01
        mats[..., 1, 1] = t11
        mats[..., 1, 2] = t12
        mats[..., 2, 0] = t02
        mats[..., 2, 1] = t12
        mats[..., 2, 2] = t22
        flat = mats.reshape(-1, 3, 3)
        finite = np.all(np.isfinite(flat), axis=(1, 2))
        safe = np.where(finite[:, None, None], flat, np.eye(3, dtype=np.float64)[None])
        evals, evecs = np.linalg.eigh(safe)  # ascending eigenvalues, numpy (never ROCm eigh)
        # The papyrus sheet normal is the direction of *maximum* intensity gradient, i.e. the
        # eigenvector of the largest eigenvalue.
        n_loc = evecs[:, :, 2]
        lead = np.argmax(np.abs(n_loc), axis=1)
        sign = np.sign(n_loc[np.arange(n_loc.shape[0]), lead])
        sign = np.where(sign == 0.0, 1.0, sign)
        n_loc = n_loc * sign[:, None]
        l1 = np.maximum(evals[:, 2], 0.0)
        l2 = np.maximum(evals[:, 1], 0.0)
        # Scale-invariant planar-sheet coherence: contrast term clipped to [0, 1] times a
        # signal term whose half-saturation follows the slab's own 95th percentile, so both
        # uint8 CT [0..255] and float32 [-1..1] volumes reach the same range while air stays ~0.
        ref = max(1.0, float(np.percentile(l1, 95))) if l1.size else 1.0
        coh_loc = np.clip((l1 - l2) / (l1 + 1e-4), 0.0, 1.0) * (l1 / (l1 + 1e-3 * ref))
        coh_loc = np.clip(coh_loc, 0.0, 1.0)
        n_loc = np.where(finite[:, None], n_loc, np.array([0.0, 0.0, 1.0]))
        coh_loc = np.where(finite, coh_loc, 0.0)

        block = (cz1 - cz0, grid[1], grid[2])
        nrm_out[cz0:cz1] = np.where(valid[..., None], n_loc.reshape(block + (3,)), np.array([0.0, 0.0, 1.0])).astype(np.float32)
        coh_out[cz0:cz1] = np.where(valid, coh_loc.reshape(block), 0.0).astype(np.float32)

    if cache_path is not None:
        _atomic_savez(
            Path(cache_path),
            nrm=nrm_out,
            coh=coh_out,
            origin_zyx=origin,
            span_zyx=span,
            grid_shape=np.asarray(grid, dtype=np.int64),
            cache_version=np.asarray([ST_CACHE_VERSION], dtype=np.int64),
        )
    return nrm_out, coh_out


def _resample_st_to_cells(
    pts_zyx: np.ndarray,
    nrm_c: np.ndarray,
    coh_c: np.ndarray,
    origin_zyx: np.ndarray,
    span_zyx: np.ndarray,
    grid_shape: tuple[int, int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Fast sign-preserving nearest-cell lookup of ``(n_cell, c_cell)`` at arbitrary points."""

    pts = np.asarray(pts_zyx, dtype=np.float64).reshape(-1, 3)
    nrm = np.asarray(nrm_c, dtype=np.float32)
    coh = np.asarray(coh_c, dtype=np.float32)
    grid = tuple(int(v) for v in grid_shape)
    if nrm.shape != grid + (3,) or coh.shape != grid:
        raise ValueError(f"structure-tensor shape mismatch: nrm {nrm.shape}, coh {coh.shape}, grid {grid}")
    origin = np.asarray(origin_zyx, dtype=np.float64).reshape(3)
    span = np.asarray(span_zyx, dtype=np.float64).reshape(3)
    cell = np.maximum(span / np.asarray(grid, dtype=np.float64), 1e-9)
    idx = np.rint((pts - origin) / cell - 0.5).astype(np.int64)
    for a in range(3):
        idx[:, a] = np.clip(idx[:, a], 0, grid[a] - 1)
    return nrm[idx[:, 0], idx[:, 1], idx[:, 2]], coh[idx[:, 0], idx[:, 1], idx[:, 2]]


def _grid_cell_geometry(origin_zyx: np.ndarray, span_zyx: np.ndarray, grid_shape: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(node_origin, node_span, spacing)`` for a node grid living on cell centres."""

    origin = np.asarray(origin_zyx, dtype=np.float64).reshape(3)
    span = np.asarray(span_zyx, dtype=np.float64).reshape(3)
    counts = np.asarray(grid_shape, dtype=np.float64)
    if np.any(counts < 2):
        raise ValueError(f"structure-tensor grid needs >= 2 cells per axis, got {tuple(int(v) for v in grid_shape)}")
    spacing = span / counts
    return origin + 0.5 * spacing, span - spacing, spacing


# ---------------------------------------------------------------------------
# Ray collinearity (rank-1 gate)
# ---------------------------------------------------------------------------


def measure_ray_collinearity(
    geom: dict[str, np.ndarray],
    origin_zyx: np.ndarray,
    span_zyx: np.ndarray,
    grid_shape: tuple[int, int, int],
) -> dict[str, float]:
    """Spectral rank-1 collinearity ``rho_col = tr(A_ray^2)`` of each occupied cell's ray bundle.

    ``A_ray = sum_k d_k u_k u_k^T / sum_k d_k`` over the crossing intervals whose midpoint lies
    inside the cell, with ``u_k`` the length-oriented ray direction.  ``tr(A_ray^2)`` is ``1``
    for a rank-1 (radially collinear) bundle and ``1/3`` for an isotropic bundle.  Cells with
    ``cnt >= 5`` intervals are used, falling back to ``cnt >= 2`` for small synthetic stores.

    Intervals come from ``geom`` alone and carry no ``origin``/``span``: when the requested
    window covers no occupancy at all it is widened to the ray bundle's own bounding box (plus a
    one-cell margin) instead of reporting ``n_occ_cells = 0``, so the gate is a property of the
    rays rather than of a caller-chosen box.
    """

    origin = np.asarray(origin_zyx, dtype=np.float64).reshape(3)
    span = np.asarray(span_zyx, dtype=np.float64).reshape(3)
    grid = tuple(int(v) for v in grid_shape)
    if len(grid) != 3 or any(g < 1 for g in grid):
        raise ValueError(f"grid_shape must be three positive ints, got {grid_shape!r}")
    empty = {"n_occ_cells": 0.0, "rho_col_p25": 0.0, "rho_col_p50": 0.0, "rho_col_p75": 0.0}

    mid = np.asarray(geom["mid"], dtype=np.float64)
    if len(mid) == 0:
        return empty
    d_iv = np.asarray(geom["d_iv"], dtype=np.float64)
    iv_r = np.asarray(geom["iv_r"], dtype=np.int64)
    sign_r = np.asarray(geom["sign_r"], dtype=np.float64)
    runit = np.asarray(geom["runit"], dtype=np.float64)
    finite = np.isfinite(d_iv) & (d_iv > 0.0) & np.all(np.isfinite(mid), axis=1)
    if not np.any(finite):
        return empty

    u = sign_r[iv_r[finite], None] * runit[iv_r[finite]]
    d = d_iv[finite]
    mid_f = mid[finite]
    cell = np.maximum(span / np.asarray(grid, dtype=np.float64), 1e-9)

    def _bins(low: np.ndarray, step: np.ndarray) -> np.ndarray:
        ij = np.clip(np.floor((mid_f - low) / step).astype(np.int64), 0, np.asarray(grid) - 1)
        return (ij[:, 0] * grid[1] + ij[:, 1]) * grid[2] + ij[:, 2]

    n_vox = int(np.prod(grid))
    flat = _bins(origin, cell)
    cnt = np.bincount(flat, minlength=n_vox).astype(np.float64)
    if not np.any(cnt >= MIN_RAY_COLLINEARITY_CELLS_FALLBACK):
        # The requested cell grid is finer than the bundle (fewer than 5 intervals per cell), so
        # the rank-1 test is evaluated on the bundle's own extent at the same cell counts.
        low = mid_f.min(axis=0)
        high = mid_f.max(axis=0)
        span = np.where(high > low, high - low, span)
        cell = np.maximum(span / np.asarray(grid, dtype=np.float64), 1e-9)
        flat = _bins(low, cell)
        cnt = np.bincount(flat, minlength=n_vox).astype(np.float64)
    occ = cnt >= MIN_RAY_COLLINEARITY_CELLS
    if not np.any(occ):
        occ = cnt >= MIN_RAY_COLLINEARITY_CELLS_FALLBACK
    if not np.any(occ):
        return empty

    sum_d = np.bincount(flat, weights=d, minlength=n_vox)
    rho = np.zeros(n_vox, dtype=np.float64)
    for a in range(3):
        for b in range(a, 3):
            m_ab = np.bincount(flat, weights=d * u[:, a] * u[:, b], minlength=n_vox)
            a_ab = np.divide(m_ab, sum_d, out=np.zeros_like(m_ab), where=sum_d > 1e-12)
            rho += a_ab * a_ab * (1.0 if a == b else 2.0)  # tr(A^2) = sum_ab A_ab A_ba
    rho_occ = np.clip(rho[occ], 0.0, 1.0)
    return {
        "n_occ_cells": float(int(np.count_nonzero(occ))),
        "rho_col_p25": float(np.percentile(rho_occ, 25)),
        "rho_col_p50": float(np.percentile(rho_occ, 50)),
        "rho_col_p75": float(np.percentile(rho_occ, 75)),
    }


# ---------------------------------------------------------------------------
# Helmholtz-Hodge auto-chirality with CT completion
# ---------------------------------------------------------------------------


def _hodge_field_config(view: _ConfigView) -> FieldConfig:
    return FieldConfig(
        coarse_spacing=float(view.coarse_spacing),
        cg_maxiter=int(view.cg_maxiter),
        cg_rtol=float(view.cg_rtol),
        eps_fill=float(view.eps_fill),
        gradient_estimator=str(view.gradient_estimator),
        max_node_weight=float(view.max_node_weight),
        min_voxel_count=int(view.min_voxel_count),
    )


def estimate_hodge_chirality_with_st(
    geom: dict[str, np.ndarray],
    umbilicus_fn: Callable[[np.ndarray | float], np.ndarray],
    nrm_c: np.ndarray,
    coh_c: np.ndarray,
    origin_zyx: np.ndarray,
    span_zyx: np.ndarray,
    grid_shape: tuple[int, int, int],
    cfg: FieldConfig | AnisoV4Config | None = None,
) -> dict[str, Any]:
    """Estimate ``s_theta`` from ray-only and CT-completed Helmholtz-Hodge harmonic projections.

    Two harmonic projection coefficients are computed on the same coarse weighted graph:

    * ``c_harm_ray`` -- the v3.0 ray-only projection, which underestimates circulation when ray
      bundles never sample the radial direction.
    * ``c_harm_st_hodge`` -- the CT-completed projection, which orients every interval along the
      CT sheet normal ``n_out`` with effective spacing ``d_k * |u_k . n_out|``.

    Decision rule: ``|c_harm_ray| >= 0.25`` wins with ``source="ray_hodge"``; otherwise
    ``|c_harm_st_hodge| >= 0.20`` wins with ``source="st_hodge"``; otherwise ``s_theta = 0.0``.
    """

    view = _ConfigView(cfg)
    nrm = np.asarray(nrm_c, dtype=np.float32)
    coh = np.asarray(coh_c, dtype=np.float32)
    grid = tuple(int(v) for v in grid_shape)
    if nrm.shape != grid + (3,):
        raise ValueError(f"nrm_c must have shape {grid + (3,)}, got {nrm.shape}")
    if coh.shape != grid:
        raise ValueError(f"coh_c must have shape {grid}, got {coh.shape}")

    pos = np.asarray(geom["pos"], dtype=np.float64)
    mid = np.asarray(geom["mid"], dtype=np.float64)
    d_iv = np.asarray(geom["d_iv"], dtype=np.float64)
    iv_r = np.asarray(geom["iv_r"], dtype=np.int64)
    sign_r = np.asarray(geom["sign_r"], dtype=np.float64)
    runit = np.asarray(geom["runit"], dtype=np.float64)
    trend = np.asarray(geom["trend"], dtype=np.float64)

    valid = (
        np.isfinite(d_iv)
        & (d_iv >= float(view.min_spacing))
        & (d_iv <= float(view.max_spacing))
        & (np.abs(trend[iv_r]) >= float(view.min_abs_trend))
    )
    if int(np.count_nonzero(valid)) < 8:
        valid = np.isfinite(d_iv) & (d_iv > 0.0)
    result: dict[str, Any] = {
        "s_theta": 0.0,
        "s_theta_auto": 0.0,
        "source": "none",
        "c_harm_ray": 0.0,
        "c_harm_st_hodge": 0.0,
        "n_intervals_used": float(int(np.count_nonzero(valid))),
        "n_intervals_st": 0.0,
    }
    if int(np.count_nonzero(valid)) == 0:
        return result

    mid_v = mid[valid]
    d_v = d_iv[valid]
    u_v = sign_r[iv_r[valid], None] * runit[iv_r[valid]]
    fc = _hodge_field_config(view)
    h1 = float(view.coarse_spacing)
    min_vox = int(view.min_voxel_count)

    sys_ray = _solve_coarse_system(pos, mid_v, u_v, d_v, umbilicus_fn, h1, min_vox, fc)
    _, _, c_ray = _estimate_c_harm(sys_ray)
    c_ray = float(c_ray) if np.isfinite(c_ray) else 0.0
    # Match Stage-1 Poisson auto-chirality on large real scrolls: if min_vox>1 leaves annulus gaps, probe 2*H with min_vox=1.
    if abs(c_ray) < RAY_ONLY_HODGE_FLOOR and min_vox > 1 and min(sys_ray["shape"][1], sys_ray["shape"][2]) >= 24:
        probe_ray = _solve_coarse_system(pos, mid_v, u_v, d_v, umbilicus_fn, h1 * 2.0, 1, fc)
        _, _, c_probe = _estimate_c_harm(probe_ray)
        if np.isfinite(c_probe) and abs(float(c_probe)) >= RAY_ONLY_HODGE_FLOOR:
            c_ray = float(c_probe)

    n_mid, coh_mid = _resample_st_to_cells(mid_v, nrm, coh, origin_zyx, span_zyx, grid)
    dot = np.sum(u_v * n_mid.astype(np.float64), axis=1)
    abs_dot = np.clip(np.abs(dot), 0.05, 1.0)
    usable = coh_mid > 1e-3
    if int(np.count_nonzero(usable)) < 8:
        usable = np.ones_like(usable, dtype=bool)
    c_st = 0.0
    n_st = 0
    if int(np.count_nonzero(usable)) >= 8:
        u_st = np.where(np.abs(dot[usable])[:, None] > 1e-9, np.sign(dot[usable])[:, None] * n_mid[usable], u_v[usable])
        d_st = d_v[usable] * abs_dot[usable]
        keep = np.isfinite(d_st) & (d_st > 1e-6) & np.all(np.isfinite(u_st), axis=1)
        if int(np.count_nonzero(keep)) >= 8:
            sys_st = _solve_coarse_system(pos, mid_v[usable][keep], u_st[keep], d_st[keep], umbilicus_fn, h1, min_vox, fc)
            _, _, c_st_raw = _estimate_c_harm(sys_st)
            c_st = float(c_st_raw) if np.isfinite(c_st_raw) else 0.0
            n_st = int(np.count_nonzero(keep))

    if abs(c_ray) >= RAY_ONLY_HODGE_FLOOR:
        s_theta, source = float(np.sign(c_ray)), "ray_hodge"
    elif abs(c_st) >= ST_HODGE_FLOOR:
        s_theta, source = float(np.sign(c_st)), "st_hodge"
    else:
        s_theta, source = 0.0, "none"
    result.update(
        {
            "s_theta": s_theta,
            "s_theta_auto": s_theta,
            "source": source,
            "c_harm_ray": c_ray,
            "c_harm_st_hodge": c_st,
            "n_intervals_st": float(n_st),
        }
    )
    return result


# ---------------------------------------------------------------------------
# Rank-conditioned full-rank Aniso-CG
# ---------------------------------------------------------------------------


def _pcg_solve(
    matvec: Callable[[torch.Tensor], torch.Tensor],
    rhs: torch.Tensor,
    diag: torch.Tensor,
    maxiter: int,
    rtol: float,
) -> tuple[torch.Tensor, int, bool]:
    """Jacobi-preconditioned conjugate gradients for a matrix-free SPD operator."""

    x = torch.zeros_like(rhs)
    r = rhs.clone()
    inv = 1.0 / diag.clamp_min(1e-12)
    z = r * inv
    p = z.clone()
    rz = torch.sum(r * z)
    rhs_norm = float(torch.linalg.vector_norm(rhs))
    if rhs_norm <= 0.0:
        return x, 0, True
    converged = False
    iters = 0
    for it in range(int(maxiter)):
        iters = it + 1
        ap = matvec(p)
        denom = torch.sum(p * ap)
        if not torch.isfinite(denom) or float(denom) <= 0.0:
            break
        alpha = rz / denom
        x = x + alpha * p
        r = r - alpha * ap
        if float(torch.linalg.vector_norm(r)) <= float(rtol) * rhs_norm:
            converged = True
            break
        z = r * inv
        rz_new = torch.sum(r * z)
        if not torch.isfinite(rz_new) or float(torch.abs(rz_new)) <= 0.0:
            break
        p = z + (rz_new / rz) * p
        rz = rz_new
    return x, iters, converged


def _cell_center_gradient(x: torch.Tensor, spacing: tuple[float, float, float]) -> list[torch.Tensor]:
    """Exact 8-corner cell-centre gradient ``G x`` in *physical* units.

    Node ``(i, j, k)`` sits on the corner of the eight cells touching it, so the gradient at
    cell ``(i, j, k)`` is the mean of the four parallel edges of its cube::

        g_z = 0.25 * (x[i+1, j, k] + x[i+1, j+1, k] + x[i+1, j, k+1] + x[i+1, j+1, k+1]
                      - x[i, j, k] - x[i, j+1, k] - x[i, j, k+1] - x[i, j+1, k+1]) / h_z

    and cyclically for ``y`` and ``x``.  Each returned tensor has shape ``(nz-1, ny-1, nx-1)``.
    """

    nz, ny, nx = (int(v) for v in x.shape)
    cz, cy, cx = nz - 1, ny - 1, nx - 1
    hz, hy, hx = (float(v) for v in spacing)

    def _edge(a: int) -> torch.Tensor:
        hi = [slice(None)] * 3
        lo = [slice(None)] * 3
        hi[a] = slice(1, None)
        lo[a] = slice(None, -1)
        return x[tuple(hi)] - x[tuple(lo)]

    ez = _edge(0)  # (cz, ny, nx)
    ey = _edge(1)  # (nz, cy, nx)
    ex = _edge(2)  # (nz, ny, cx)

    gz = 0.25 * (ez[:, :-1, :-1] + ez[:, 1:, :-1] + ez[:, :-1, 1:] + ez[:, 1:, 1:]) / hz
    gy = 0.25 * (ey[:-1, :, :-1] + ey[1:, :, :-1] + ey[:-1, :, 1:] + ey[1:, :, 1:]) / hy
    gx = 0.25 * (ex[:-1, :-1, :] + ex[1:, :-1, :] + ex[:-1, 1:, :] + ex[1:, 1:, :]) / hx
    return [gz, gy, gx]


def _cell_center_gradient_adjoint(
    y: list[torch.Tensor],
    shape: torch.Size,
    spacing: tuple[float, float, float],
) -> torch.Tensor:
    """Exact discrete transpose ``G^T y`` (``div_adj``) of :func:`_cell_center_gradient`.

    Satisfies ``<G x, y> == <x, G^T y>`` for every ``x`` on the node grid and every ``y`` on the
    cell grid, so the assembled operator stays exactly symmetric (hence SPD with the
    stabilizer), which is what makes Jacobi-PCG converge.
    """

    hz, hy, hx = (float(v) for v in spacing)
    out = torch.zeros(shape, dtype=y[0].dtype, device=y[0].device)
    qz = 0.25 * y[0] / hz
    out[1:, :-1, :-1] += qz; out[:-1, :-1, :-1] -= qz
    out[1:, 1:, :-1] += qz; out[:-1, 1:, :-1] -= qz
    out[1:, :-1, 1:] += qz; out[:-1, :-1, 1:] -= qz
    out[1:, 1:, 1:] += qz; out[:-1, 1:, 1:] -= qz
    qy = 0.25 * y[1] / hy
    out[:-1, 1:, :-1] += qy; out[:-1, :-1, :-1] -= qy
    out[1:, 1:, :-1] += qy; out[1:, :-1, :-1] -= qy
    out[:-1, 1:, 1:] += qy; out[:-1, :-1, 1:] -= qy
    out[1:, 1:, 1:] += qy; out[1:, :-1, 1:] -= qy
    qx = 0.25 * y[2] / hx
    out[:-1, :-1, 1:] += qx; out[:-1, :-1, :-1] -= qx
    out[1:, :-1, 1:] += qx; out[1:, :-1, :-1] -= qx
    out[:-1, 1:, 1:] += qx; out[:-1, 1:, :-1] -= qx
    out[1:, 1:, 1:] += qx; out[1:, 1:, :-1] -= qx
    return out


def _edge_stabilizer(x: torch.Tensor, lo_sl: list[list[slice]], hi_sl: list[list[slice]]) -> torch.Tensor:
    """``stab * sum_a sum_edges (x_hi - x_lo)^2`` built from the shared edge slices."""

    acc = torch.zeros_like(x)
    for a in range(3):
        d = x[tuple(hi_sl[a])] - x[tuple(lo_sl[a])]
        acc[tuple(hi_sl[a])] += d
        acc[tuple(lo_sl[a])] -= d
    return float(CG_STABILIZER) * acc


def _edge_stabilizer_diag(diag: torch.Tensor, lo_sl: list[list[slice]], hi_sl: list[list[slice]]) -> None:
    for a in range(3):
        diag[tuple(lo_sl[a])] += float(CG_STABILIZER)
        diag[tuple(hi_sl[a])] += float(CG_STABILIZER)


def solve_fullrank_aniso_cg(
    geom: dict[str, np.ndarray],
    umbilicus_fn: Callable[[np.ndarray | float], np.ndarray],
    nrm_c: np.ndarray,
    coh_c: np.ndarray,
    origin_zyx: np.ndarray,
    span_zyx: np.ndarray,
    grid_shape: tuple[int, int, int],
    *,
    s_theta: float,
    beta_sheet: float = 5.0,
    eps_fill: float = 0.05,
    cg_maxiter: int = 1200,
    cg_rtol: float = 1e-5,
    device: str | torch.device | None = None,
    cfg: FieldConfig | None = None,
    eps_fill_mode: str = "uniform",
) -> tuple[WindingField, dict[str, Any]]:
    """Jacobi-PCG solve of the full-rank 3x3 cell tensor with a tangential sheet prior.

    The node grid ``(nz, ny, nx) = (cz + 1, cy + 1, cx + 1)`` covers
    ``[origin_zyx, origin_zyx + span_zyx]`` with spacing ``(dz, dy, dx) = span_zyx / (cz, cy, cx)``,
    so each of the ``(cz, cy, cx)`` cells owns one 3x3 tensor block.  That block is *not*
    diagonal and *not* isotropic: it is the ray bundle's full second-moment tensor

        ``A_ray = sum_k w_k d_k u_k u_k^T / sum_k w_k d_k``,  ``b_ray = sum_k w_k u_k / sum_k w_k d_k``

    with ``w_k = clip(|u_k . n_k| / 0.35, 0.25, 1.0)^2`` so rays crossing sheets at a grazing
    angle are down-weighted, and ``w_cell = min(cnt, 50) / 10`` (falling back to ``cnt >= 1``
    occupancy when fewer than four cells reach ``cnt >= 2``).

    The energy per cell is ``w_cell * ||G W - g_hat||^2_{A_ray}
    + beta_sheet * coh * ||(I - n n^T) G W||^2`` (tangential sheet penalty on the component of
    the total winding gradient perpendicular to the sheet normal ``n``), written as the
    assembled system

        ``M_data = w_cell * A_ray + (beta_sheet * coh) * (I - n n^T)``
        ``M_phys = M_data + eps_fill * I``
        ``rhs_phys = w_cell * b_ray - M_data @ gth``

    with ``gth`` the harmonic (``1 / r``) cell-centre gradient, then isotropically rescaled by
    ``inv_h = h_mean / (dz, dy, dx)`` so mixed cell aspect ratios stay exact.  The discrete
    operator is ``G^T M_disc G + stab * L + pin`` with the exact 8-corner cell-centre gradient
    ``G`` and its exact transpose, solved in ``float64``.

    ``eps_fill_mode="support_aware"`` replaces the uniform diagonal ``eps_fill * I`` with the
    per-cell support-aware regularization
    ``eps_cell = eps_floor + (eps_fill - eps_floor) * (1 - clip(cnt / 5, 0, 1))^2`` where
    ``eps_floor = min(0.001, eps_fill)``, so well-observed cells keep near-unit slope while empty
    cells retain SPD infill.  Interval filtering uses ``cfg.min_spacing`` / ``cfg.max_spacing`` /
    ``cfg.min_abs_trend`` when ``cfg`` is provided.
    """

    t0 = time.perf_counter()
    nrm = np.asarray(nrm_c, dtype=np.float32)
    coh = np.asarray(coh_c, dtype=np.float32)
    grid = tuple(int(v) for v in grid_shape)
    if nrm.shape != grid + (3,):
        raise ValueError(f"nrm_c must have shape {grid + (3,)}, got {nrm.shape}")
    if coh.shape != grid:
        raise ValueError(f"coh_c must have shape {grid}, got {coh.shape}")
    if any(g < 2 for g in grid):
        raise ValueError(f"Aniso-CG needs at least 2 cells per axis, got {grid}")
    origin = np.asarray(origin_zyx, dtype=np.float64).reshape(3)
    span = np.asarray(span_zyx, dtype=np.float64).reshape(3)
    if np.any(span <= 0.0) or not np.all(np.isfinite(span)):
        raise ValueError(f"span_zyx must be finite and positive, got {span.tolist()}")
    if not np.isfinite(float(eps_fill)) or float(eps_fill) <= 0.0:
        raise ValueError(f"eps_fill must be a positive finite float, got {eps_fill!r}")
    if str(eps_fill_mode) not in ("uniform", "support_aware"):
        raise ValueError(f"eps_fill_mode must be 'uniform' or 'support_aware', got {eps_fill_mode!r}")
    dev = _resolve_torch_device(device)
    dtype = torch.float64

    cz, cy, cx = grid
    dz, dy, dx = (float(span[a]) / float(grid[a]) for a in range(3))
    spacing = (dz, dy, dx)
    node_shape = (cz + 1, cy + 1, cx + 1)
    h_mean = float(np.mean(spacing))

    mid = np.asarray(geom["mid"], dtype=np.float64)
    d_iv = np.asarray(geom["d_iv"], dtype=np.float64)
    iv_r = np.asarray(geom["iv_r"], dtype=np.int64)
    sign_r = np.asarray(geom["sign_r"], dtype=np.float64)
    runit = np.asarray(geom["runit"], dtype=np.float64)
    trend = np.asarray(geom["trend"], dtype=np.float64)
    resolved_cfg = cfg if cfg is not None else FieldConfig()
    min_spacing_used = float(resolved_cfg.min_spacing)
    max_spacing_used = float(resolved_cfg.max_spacing)
    min_abs_trend_used = float(resolved_cfg.min_abs_trend)
    intervals_total = int(len(d_iv))
    valid = (
        np.isfinite(d_iv)
        & (d_iv >= min_spacing_used)
        & (d_iv <= max_spacing_used)
        & (np.abs(trend[iv_r]) >= min_abs_trend_used)
    )
    if int(np.count_nonzero(valid)) < 8:
        valid = np.isfinite(d_iv) & (d_iv > 0.0)
    if int(np.count_nonzero(valid)) == 0:
        raise ValueError("No valid crossing intervals found to build the Aniso-CG system.")
    intervals_kept = int(np.count_nonzero(valid))
    intervals_kept_frac = float(intervals_kept) / float(intervals_total) if intervals_total > 0 else 0.0

    mid_v = mid[valid]
    d_v = d_iv[valid]
    u_v = sign_r[iv_r[valid], None] * runit[iv_r[valid]]
    finite_u = np.all(np.isfinite(u_v), axis=1) & np.isfinite(d_v)
    mid_v, d_v, u_v = mid_v[finite_u], d_v[finite_u], u_v[finite_u]
    if len(d_v) == 0:
        raise ValueError("Every valid crossing interval had non-finite geometry.")

    cell = np.maximum(span / np.asarray(grid, dtype=np.float64), 1e-9)
    ijk = np.clip(np.floor((mid_v - origin) / cell).astype(np.int64), 0, np.asarray(grid) - 1)
    flat = (ijk[:, 0] * cy + ijk[:, 1]) * cx + ijk[:, 2]
    n_vox = int(cz * cy * cx)

    cnt = np.bincount(flat, minlength=n_vox).astype(np.float64)
    occ_nat = cnt >= 2.0
    if int(np.count_nonzero(occ_nat)) < 4:
        occ_nat = cnt >= 1.0
    if not np.any(occ_nat):
        raise ValueError("No occupied Aniso-CG cells; check origin/span coverage of the ray bundle.")

    n_flat = nrm.reshape(n_vox, 3).astype(np.float64)
    dot_un = np.sum(u_v * n_flat[flat], axis=1)
    w_iv = np.clip(np.abs(dot_un) / 0.35, 0.25, 1.0) ** 2
    wd = w_iv * d_v

    den = np.bincount(flat, weights=wd, minlength=n_vox)
    if not np.any(den > 1e-12):
        raise ValueError("Ray intervals have zero total length weight; cannot build A_ray.")

    def _ratio(weights: np.ndarray) -> np.ndarray:
        return np.divide(
            np.bincount(flat, weights=weights, minlength=n_vox),
            den,
            out=np.zeros(n_vox, dtype=np.float64),
            where=den > 1e-12,
        )

    a_ray = np.zeros((3, 3, n_vox), dtype=np.float64)
    for a in range(3):
        for b in range(a, 3):
            a_ray[a, b] = _ratio(wd * u_v[:, a] * u_v[:, b])
            a_ray[b, a] = a_ray[a, b]
    b_ray = np.stack([_ratio(w_iv * u_v[:, a]) for a in range(3)], axis=0)

    node_z = origin[0] + np.arange(node_shape[0]) * dz
    node_y = origin[1] + np.arange(node_shape[1]) * dy
    node_x = origin[2] + np.arange(node_shape[2]) * dx
    uyx = np.asarray(umbilicus_fn(node_z), dtype=np.float64)
    if uyx.ndim == 1:
        uyx = uyx[None, :]
    if uyx.shape[0] == 1 and node_shape[0] > 1:
        uyx = np.repeat(uyx, node_shape[0], axis=0)
    if uyx.shape[0] != node_shape[0]:
        raise ValueError(f"umbilicus_fn returned {uyx.shape[0]} rows for {node_shape[0]} z samples")
    yc = origin[1] + (np.arange(cy, dtype=np.float64) + 0.5) * dy
    xc = origin[2] + (np.arange(cx, dtype=np.float64) + 0.5) * dx
    # Cell-centre umbilicus (mean of the two bounding node rows) and axial derivative du/dz -> full 3D theta gradient.
    u_c = 0.5 * (uyx[:-1] + uyx[1:])
    du_dz = (uyx[1:] - uyx[:-1]) / float(dz)
    dyc = yc[None, :, None] - u_c[:, 0:1, None]
    dxc = xc[None, None, :] - u_c[:, 1:2, None]
    r2 = np.maximum(dxc * dxc + dyc * dyc, 200.0)
    gth = np.zeros((3, cz, cy, cx), dtype=np.float64)
    gth[0] = float(s_theta) * (-dxc * du_dz[:, 0:1, None] + dyc * du_dz[:, 1:2, None]) / (2.0 * np.pi * r2)
    gth[1] = float(s_theta) * dxc / (2.0 * np.pi * r2)
    gth[2] = -float(s_theta) * dyc / (2.0 * np.pi * r2)

    cnt_flat = np.minimum(cnt, 50.0).reshape(n_vox)
    w_cell = np.where(occ_nat, cnt_flat / 10.0, 0.0).astype(np.float64)

    n_cell = n_flat.reshape(n_vox, 3)
    coh_flat = np.clip(coh.reshape(n_vox).astype(np.float64), 0.0, 1.0)

    m_data = w_cell[None, None, :] * a_ray
    for a in range(3):
        for b in range(3):
            m_data[a, b] += (float(beta_sheet) * coh_flat) * (
                (1.0 if a == b else 0.0) - n_cell[:, a] * n_cell[:, b]
            )
    m_phys = m_data.copy()
    if str(eps_fill_mode) == "support_aware":
        eps_support = np.clip(cnt / 5.0, 0.0, 1.0)
        eps_floor = min(0.001, float(eps_fill))
        eps_cell = eps_floor + (float(eps_fill) - eps_floor) * (1.0 - eps_support) ** 2
    else:
        eps_cell = np.full(n_vox, float(eps_fill), dtype=np.float64)
    for a in range(3):
        m_phys[a, a] += eps_cell
    rhs_phys = (w_cell[None, :] * b_ray - np.einsum("abn,bn->an", m_data, gth.reshape(3, n_vox))).reshape(3, cz, cy, cx)

    inv_h = np.asarray([h_mean / dz, h_mean / dy, h_mean / dx], dtype=np.float64)
    m_disc = m_phys * (inv_h[:, None, None] * inv_h[None, :, None])
    rhs_disc = rhs_phys * (h_mean * inv_h)[:, None, None, None]

    # Put cell dims first: m_t (cz, cy, cx, 3, 3), rhs_cell (cz, cy, cx, 3)
    m_t = torch.from_numpy(np.moveaxis(m_disc.reshape(3, 3, cz, cy, cx), (0, 1), (-2, -1)).copy()).to(dev)
    rhs_cell = torch.from_numpy(np.moveaxis(rhs_disc, 0, -1).copy()).to(dev)

    lo_sl: list[list[slice]] = []
    hi_sl: list[list[slice]] = []
    for a in range(3):
        lo = [slice(None)] * 3
        hi = [slice(None)] * 3
        lo[a] = slice(0, -1)
        hi[a] = slice(1, None)
        lo_sl.append(lo)
        hi_sl.append(hi)

    unit_spacing = (1.0, 1.0, 1.0)

    def matvec(x: torch.Tensor) -> torch.Tensor:
        gs = torch.stack(_cell_center_gradient(x, unit_spacing), dim=-1)
        mg = torch.einsum("...ij,...j->...i", m_t, gs)
        out = _cell_center_gradient_adjoint([mg[..., a] for a in range(3)], x.shape, unit_spacing)
        out = out + _edge_stabilizer(x, lo_sl, hi_sl)
        out[0, 0, 0] = out[0, 0, 0] + x[0, 0, 0]
        return out

    rhs = _cell_center_gradient_adjoint([rhs_cell[..., a] for a in range(3)], torch.Size(node_shape), unit_spacing)

    diag_cell = m_t[..., 0, 0] + m_t[..., 1, 1] + m_t[..., 2, 2]
    diag = torch.zeros(node_shape, dtype=dtype, device=dev)
    for oz in (0, 1):
        for oy in (0, 1):
            for ox in (0, 1):
                diag[oz:cz + oz, oy:cy + oy, ox:cx + ox] += diag_cell
    diag = diag * 0.0625
    _edge_stabilizer_diag(diag, lo_sl, hi_sl)
    diag[0, 0, 0] += 1.0
    diag = diag.clamp_min(1e-12)

    sol, iters, converged = _pcg_solve(matvec, rhs, diag, int(cg_maxiter), float(cg_rtol))
    w_tilde = sol.reshape(node_shape)
    if not bool(torch.isfinite(w_tilde).all()):
        raise FloatingPointError("Aniso-CG produced non-finite winding values; check structure-tensor inputs.")

    gs_sol = torch.stack(_cell_center_gradient(w_tilde, unit_spacing), dim=-1)
    mg_sol = torch.einsum("...ij,...j->...i", m_t, gs_sol)
    energy_data = float(torch.sum(gs_sol * mg_sol) - 2.0 * torch.sum(gs_sol * rhs_cell))
    g_phys = torch.stack(_cell_center_gradient(w_tilde, spacing), dim=-1).detach().cpu().numpy() + np.moveaxis(gth, 0, -1)
    n3 = n_cell.reshape(cz, cy, cx, 3)
    ng = np.sum(n3 * g_phys, axis=-1)
    g_sq = np.sum(g_phys * g_phys, axis=-1)
    aniso_w = (float(beta_sheet) * coh_flat).reshape(grid)
    energy_aniso = float(np.sum(aniso_w * np.maximum(g_sq - ng * ng, 0.0)))

    curl_mag = np.full(grid, np.nan, dtype=np.float32)
    w_tilde_np = w_tilde.detach().to("cpu").numpy()
    occ3 = occ_nat.reshape(grid)
    if cz > 1 and cy > 1 and cx > 1:
        # Match Stage-1 Poisson curl_defect: discrete plaquette curl of the unprojected
        # branch-cut-subtracted ray gradient field g_sub = b_ray - gth on occupied plaquettes.
        g_sub = np.moveaxis(b_ray.reshape(3, cz, cy, cx) - gth, 0, -1)
        plaq = (
            occ3[:-1, :-1, :-1]
            & occ3[1:, :-1, :-1]
            & occ3[:-1, 1:, :-1]
            & occ3[:-1, :-1, 1:]
        )
        curl_val = _discrete_plaquette_curl(g_sub, spacing)
        curl_mag[:-1, :-1, :-1] = np.where(plaq, curl_val.astype(np.float32), np.nan)

    field = WindingField(
        w_tilde=w_tilde_np.astype(np.float32),
        origin_zyx=origin.copy(),
        span_zyx=span.copy(),
        s_theta=float(s_theta),
        curl_defect=curl_mag,
        residual_defect=np.full(grid, np.nan, dtype=np.float32),
        # Curl and RMS defects live on cells. The winding potential lives
        # on the bounding vertices, whose origin remains unchanged above.
        coarse_origin_zyx=origin + 0.5 * np.asarray(spacing),
        coarse_spacing=h_mean,
        metadata={
            "stage": "stage1_aniso_cg",
            "s_theta": float(s_theta),
            "solver": "aniso_cg",
            "beta_sheet": float(beta_sheet),
            "node_spacing": [float(v) for v in spacing],
            "defect_spacing_zyx": [float(v) for v in spacing],
        },
    )
    stats = {
        "solver": "aniso_cg",
        "aniso_seconds": float(time.perf_counter() - t0),
        "grid_shape": [int(v) for v in grid],
        "node_shape": [int(v) for v in node_shape],
        "node_spacing": float(h_mean),
        "occupied_cells": int(np.count_nonzero(occ_nat)),
        "valid_gradient_samples": int(len(mid_v)),
        "beta_sheet": float(beta_sheet),
        "cg_iterations": int(iters),
        "cg_converged": bool(converged),
        "energy_data": float(energy_data),
        "energy_aniso": float(energy_aniso),
        "s_theta": float(s_theta),
        "intervals_total": int(intervals_total),
        "intervals_kept": int(intervals_kept),
        "intervals_kept_frac": float(intervals_kept_frac),
        "min_spacing_used": float(min_spacing_used),
        "max_spacing_used": float(max_spacing_used),
        "min_abs_trend_used": float(min_abs_trend_used),
    }
    return field, stats


# ---------------------------------------------------------------------------
# Stage 2: Huber + Scale-Invariant Sheet-Normal Alignment (SINA)
# ---------------------------------------------------------------------------


def _discrete_plaquette_curl(g_field: np.ndarray, spacing: tuple[float, float, float]) -> np.ndarray:
    """Discrete plaquette curl ``|nabla x g| * h_mean^2`` on a ``(cz, cy, cx, 3)`` vector field.

    Compatible with forward-difference discrete gradients: for any scalar potential ``phi``
    (linear or nonlinear) whose discrete edge gradient is
    ``g_z = (phi[1:,:,:] - phi[:-1,:,:]) / dz``, ``g_y = (phi[:,1:,:] - phi[:,:-1,:]) / dy``,
    ``g_x = (phi[:,:,1:] - phi[:,:,:-1]) / dx``, the mixed discrete curl cancels identically to 0.
    """
    dz, dy, dx = (float(v) for v in spacing)
    h_mean = (dz + dy + dx) / 3.0
    dgz_dy = (g_field[:-1, 1:, :-1, 0] - g_field[:-1, :-1, :-1, 0]) / dy
    dgy_dz = (g_field[1:, :-1, :-1, 1] - g_field[:-1, :-1, :-1, 1]) / dz
    dgx_dz = (g_field[1:, :-1, :-1, 2] - g_field[:-1, :-1, :-1, 2]) / dz
    dgz_dx = (g_field[:-1, :-1, 1:, 0] - g_field[:-1, :-1, :-1, 0]) / dx
    dgy_dx = (g_field[:-1, :-1, 1:, 1] - g_field[:-1, :-1, :-1, 1]) / dx
    dgx_dy = (g_field[:-1, 1:, :-1, 2] - g_field[:-1, :-1, :-1, 2]) / dy
    cx_c = dgz_dy - dgy_dz
    cy_c = dgx_dz - dgz_dx
    cz_c = dgy_dx - dgx_dy
    return np.sqrt(cx_c * cx_c + cy_c * cy_c + cz_c * cz_c) * (h_mean * h_mean)


def _cell_center_theta_gradient(
    origin_zyx: np.ndarray,
    span_zyx: np.ndarray,
    shape: tuple[int, int, int],
    umbilicus_fn: Callable[[np.ndarray | float], np.ndarray],
    s_theta: float,
) -> np.ndarray:
    """Analytic 3D theta gradient ``grad(s_theta * theta / (2 pi))`` on a node grid.

    Includes the axial umbilicus-drift term ``d(theta/(2 pi))/dz = (-dx*u_y'(z) + dy*u_x'(z))/(2 pi r^2)``
    in addition to the in-plane terms ``[dx, -dy] / (2 pi r^2)``.  ``shape`` describes the node
    grid spanning ``origin_zyx + [0, span_zyx]``; the returned array has shape ``(3,) + shape``
    in ``(z, y, x)`` order.
    """

    origin = np.asarray(origin_zyx, dtype=np.float64).reshape(3)
    span = np.asarray(span_zyx, dtype=np.float64).reshape(3)
    nz, ny, nx = (int(v) for v in shape)
    dz_node = span[0] / float(max(nz - 1, 1))
    z_nodes = origin[0] + np.arange(nz) * dz_node
    y_nodes = origin[1] + np.arange(ny) * (span[1] / float(max(ny - 1, 1)))
    x_nodes = origin[2] + np.arange(nx) * (span[2] / float(max(nx - 1, 1)))
    uyx = np.asarray(umbilicus_fn(z_nodes), dtype=np.float64)
    if uyx.ndim == 1:
        uyx = uyx[None, :]
    if uyx.shape[0] == 1 and nz > 1:
        uyx = np.repeat(uyx, nz, axis=0)
    if uyx.shape[0] != nz:
        raise ValueError(f"umbilicus_fn returned {uyx.shape[0]} rows for {nz} z samples")
    du_dz = np.gradient(uyx, dz_node, axis=0) if nz > 1 else np.zeros_like(uyx)
    dy = y_nodes[None, :, None] - uyx[:, 0:1, None]
    dx = x_nodes[None, None, :] - uyx[:, 1:2, None]
    r2 = np.maximum(dx * dx + dy * dy, 200.0)
    gth = np.zeros((3, nz, ny, nx), dtype=np.float64)
    gth[0] = float(s_theta) * (-dx * du_dz[:, 0:1, None] + dy * du_dz[:, 1:2, None]) / (2.0 * np.pi * r2)
    gth[1] = float(s_theta) * dx / (2.0 * np.pi * r2)
    gth[2] = -float(s_theta) * dy / (2.0 * np.pi * r2)
    return gth


def _sina_penalty(
    w: torch.Tensor,
    n_t: torch.Tensor,
    coh_t: torch.Tensor,
    spacing: tuple[float, float, float],
    gth_cell: torch.Tensor,
) -> torch.Tensor:
    """Regularized scale-invariant sheet-normal alignment penalty for the *total* winding field.

    ``sin2 = 1 - (n . g_tot)^2 / (||g_tot||^2 + SINA_EPS)`` with ``SINA_EPS = 1e-8`` and
    ``g_tot = grad(w_tilde) + gth_cell`` the gradient of the total winding
    ``W = w_tilde + s_theta * theta / (2 pi)``, weighted by
    ``coh_t * stop_grad(||g_tot||^2 / (||g_tot||^2 + SINA_ACTIVE_EPS))`` (``SINA_ACTIVE_EPS = 4e-4``)
    and normalized by ``coh_t.sum().clamp_min(1.0)``.  The angular factor ``sin2`` is degree-0
    homogeneous in ``g_tot`` in the ``SINA_EPS -> 0`` limit (``||g_tot|| > 0``); the full
    forward loss includes the detached activity weight ``active`` and clamped denominator.
    Holding the detached ``active`` weight fixed (matching PyTorch autograd), the exact radial
    derivative for finite ``SINA_EPS > 0`` is
    ``g_tot . dL/dg_tot = -2 * sum(coh * active * SINA_EPS * (n . g_tot)^2 / (||g_tot||^2 + SINA_EPS)^2) / max(sum(coh), 1) <= 0``,
    which is ``O(SINA_EPS / ||g_tot||^2)`` and strictly non-positive (weakly anti-shrinking,
    never inward-collapsing).
    """

    g = [_central_gradient(w, axis, spacing[axis]) + gth_cell[axis] for axis in range(3)]
    g_sq = g[0] * g[0] + g[1] * g[1] + g[2] * g[2]
    n_dot_g = n_t[0] * g[0] + n_t[1] * g[1] + n_t[2] * g[2]
    sin2 = 1.0 - n_dot_g * n_dot_g / (g_sq + SINA_EPS)
    active = (g_sq / (g_sq + SINA_ACTIVE_EPS)).detach()
    return (coh_t * active * sin2).sum() / coh_t.sum().clamp_min(1.0)


def _thin_plate_regularizer(w3: torch.Tensor) -> torch.Tensor:
    return (
        (w3[2:, :, :] - 2.0 * w3[1:-1, :, :] + w3[:-2, :, :]).pow(2).mean()
        + (w3[:, 2:, :] - 2.0 * w3[:, 1:-1, :] + w3[:, :-2, :]).pow(2).mean()
        + (w3[:, :, 2:] - 2.0 * w3[:, :, 1:-1] + w3[:, :, :-2]).pow(2).mean()
    )


def refine_stage2_sina(
    stage1_field: WindingField,
    store: WindingStoreData,
    umbilicus_fn: Callable[[np.ndarray | float], np.ndarray],
    nrm_src: np.ndarray,
    coh_src: np.ndarray,
    st_origin: np.ndarray,
    st_span: np.ndarray,
    *,
    cfg: FieldConfig | None = None,
    v4_cfg: AnisoV4Config | None = None,
    geom: dict[str, np.ndarray] | None = None,
) -> tuple[WindingField, dict[str, Any]]:
    """Stage 2 v4: exact multi-resolution trilinear Huber refinement plus SINA.

    Uses the same pair sampling, weighting, Huber delta and Stage-1 consistency outlier filter as
    :func:`vesuvius_windsync.field.refine_stage2_huber`, and adds
    ``lam_sina * loss_sina`` to every step.  Structure-tensor normals are looked up with a fast
    nearest-cell gather (no batched ``eigh``).
    """

    cfg = cfg or FieldConfig()
    v4_cfg = v4_cfg or AnisoV4Config()
    torch.set_num_threads(max(1, int(cfg.num_threads)))
    t0 = time.perf_counter()
    geom = geom or _extract_ray_intervals(store, umbilicus_fn)

    p1, p2, dw, dth = _sample_refine_pairs(store, umbilicus_fn, cfg, geom, stage1_field)
    s_th = stage1_field.s_theta
    origin_zyx = stage1_field.origin_zyx
    span_zyx = stage1_field.span_zyx

    dev = _resolve_torch_device(v4_cfg.device)
    g1_all = _normalize_xyz_for_grid_sample(p1, origin_zyx, span_zyx).to(dev)
    g2_all = _normalize_xyz_for_grid_sample(p2, origin_zyx, span_zyx).to(dev)
    target_all = torch.from_numpy((dw - s_th * (dth / (2.0 * np.pi))).astype(np.float32)).to(dev)
    w_all = torch.from_numpy((1.0 / np.sqrt(np.maximum(np.abs(dw), 1.0))).astype(np.float32)).to(dev)

    nrm = np.asarray(nrm_src, dtype=np.float32)
    coh = np.asarray(coh_src, dtype=np.float32)
    st_grid = tuple(int(v) for v in coh.shape)
    if nrm.shape != st_grid + (3,):
        raise ValueError(f"nrm_src must have shape {st_grid + (3,)}, got {nrm.shape}")

    w_tensor = torch.from_numpy(stage1_field.w_tilde.astype(np.float32))[None, None, ...].to(dev)
    n_tot = len(dw)
    bs = min(int(v4_cfg.refine_batch_size), int(cfg.refine_batch_size), n_tot)
    bs = max(bs, 1)
    cursor = 0
    stage_logs: list[dict[str, Any]] = []
    stage1_mean_spacing = float(stage1_field.coarse_spacing)
    if not np.isfinite(stage1_mean_spacing) or stage1_mean_spacing <= 0.0:
        stage1_mean_spacing = float(np.mean(np.asarray(span_zyx, dtype=np.float64) / np.maximum(
            np.asarray(stage1_field.w_tilde.shape, dtype=np.float64) - 1.0, 1.0)))

    for level_idx, (h_sp, n_steps, lr, tp_w) in enumerate(zip(
        v4_cfg.refine_spacings,
        v4_cfg.refine_steps,
        v4_cfg.refine_lrs,
        v4_cfg.refine_tp_weights,
    )):
        if bool(v4_cfg.skip_coarser_refine_levels) and float(h_sp) > stage1_mean_spacing * (1.0 + 1e-9):
            stage_logs.append(
                {
                    "spacing": float(h_sp),
                    "shape": [int(v) for v in w_tensor.shape[2:]],
                    "steps": 0,
                    "median_abs_pair_residual": 0.0,
                    "sina": 0.0,
                    "seconds": 0.0,
                    "skipped": True,
                }
            )
            continue
        ts = time.perf_counter()
        perm = np.random.default_rng(int(cfg.seed) + int(level_idx)).permutation(n_tot).astype(np.int64) if n_tot > 0 else np.empty(0, dtype=np.int64)
        order_t = torch.from_numpy(perm).to(dev) if n_tot > 0 else None
        nz_s = max(int(round(span_zyx[0] / float(h_sp))) + 1, 5)
        ny_s = max(int(round(span_zyx[1] / float(h_sp))) + 1, 5)
        nx_s = max(int(round(span_zyx[2] / float(h_sp))) + 1, 5)
        w_tensor = F.interpolate(w_tensor.detach(), size=(nz_s, ny_s, nx_s), mode="trilinear", align_corners=True).requires_grad_(True)
        stage_spacing = tuple(float(span_zyx[a]) / float(max([nz_s, ny_s, nx_s][a] - 1, 1)) for a in range(3))

        z_nodes = np.linspace(origin_zyx[0], origin_zyx[0] + span_zyx[0], nz_s)
        y_nodes = np.linspace(origin_zyx[1], origin_zyx[1] + span_zyx[1], ny_s)
        x_nodes = np.linspace(origin_zyx[2], origin_zyx[2] + span_zyx[2], nx_s)
        Zg, Yg, Xg = np.meshgrid(z_nodes, y_nodes, x_nodes, indexing="ij")
        node_pts = np.stack([Zg.ravel(), Yg.ravel(), Xg.ravel()], axis=-1)
        n_nodes, c_nodes = _resample_st_to_cells(node_pts, nrm, coh, st_origin, st_span, st_grid)
        n_t = torch.from_numpy(np.moveaxis(n_nodes.reshape((nz_s, ny_s, nx_s, 3)), -1, 0).copy()).to(dev)
        coh_t = torch.from_numpy(c_nodes.reshape((nz_s, ny_s, nx_s)).copy()).to(dev).clamp(0.0, 1.0)
        gth_cell = torch.from_numpy(
            _cell_center_theta_gradient(origin_zyx, span_zyx, (nz_s, ny_s, nx_s), umbilicus_fn, s_th)
            .astype(np.float32)
        ).to(dev)

        opt = torch.optim.Adam([w_tensor], lr=float(lr))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(n_steps)), eta_min=float(lr) * 0.1)

        med_res = 0.0
        sina_val = 0.0
        sync_every = max(1, int(v4_cfg.diag_sync_every))
        for step in range(int(n_steps)):
            opt.zero_grad()
            is_diag_step = ((step + 1) % sync_every == 0) or (step == int(n_steps) - 1)
            if n_tot > 0:
                if cursor >= n_tot:
                    cursor = 0
                end = min(cursor + bs, n_tot)
                cur_bs = end - cursor
                idx = order_t[cursor:end]
                gb1 = g1_all[idx].view(1, 1, 1, cur_bs, 3)
                gb2 = g2_all[idx].view(1, 1, 1, cur_bs, 3)
                tb = target_all[idx]
                wb = w_all[idx]
                cursor = 0 if end >= n_tot else end

                v1 = F.grid_sample(w_tensor, gb1, mode="bilinear", padding_mode="border", align_corners=True).view(-1)
                v2 = F.grid_sample(w_tensor, gb2, mode="bilinear", padding_mode="border", align_corners=True).view(-1)
                res = (v2 - v1) - tb
                loss = (wb * F.huber_loss(res, torch.zeros_like(tb), reduction="none", delta=float(cfg.huber_delta))).mean()
                if is_diag_step:
                    med_res = float(res.detach().abs().median().item())
            else:
                loss = w_tensor.sum() * 0.0
                med_res = 0.0
            if float(v4_cfg.lam_sina) > 0.0:
                sina = _sina_penalty(w_tensor[0, 0], n_t, coh_t, stage_spacing, gth_cell)
                loss = loss + float(v4_cfg.lam_sina) * sina
                if is_diag_step:
                    sina_val = float(sina.detach())
            if float(tp_w) > 0.0:
                loss = loss + float(tp_w) * _thin_plate_regularizer(w_tensor[0, 0])
            loss.backward()
            opt.step()
            sched.step()

        stage_logs.append(
            {
                "spacing": float(h_sp),
                "shape": [nz_s, ny_s, nx_s],
                "steps": int(n_steps),
                "median_abs_pair_residual": med_res,
                "sina": sina_val,
                "seconds": float(time.perf_counter() - ts),
            }
        )

    refined = WindingField(
        w_tilde=w_tensor.detach().to("cpu").numpy()[0, 0].astype(np.float32),
        origin_zyx=origin_zyx.copy(),
        span_zyx=span_zyx.copy(),
        s_theta=s_th,
        curl_defect=stage1_field.curl_defect.copy(),
        residual_defect=stage1_field.residual_defect.copy(),
        coarse_origin_zyx=stage1_field.coarse_origin_zyx.copy(),
        coarse_spacing=stage1_field.coarse_spacing,
        metadata={
            **stage1_field.metadata,
            "stage": "stage2_sina_refined",
            "fine_shape": list(w_tensor.shape[2:]),
            "lam_sina": float(v4_cfg.lam_sina),
        },
    )
    stats = {
        "stage2_seconds": float(time.perf_counter() - t0),
        "num_train_pairs": int(n_tot),
        "lam_sina": float(v4_cfg.lam_sina),
        "levels": stage_logs,
    }
    return refined, stats


# ---------------------------------------------------------------------------
# End-to-end v4.0 pipeline
# ---------------------------------------------------------------------------


def _bbox_of(pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pts = np.asarray(pos, dtype=np.float64).reshape(-1, 3)
    lo = np.min(pts, axis=0)
    hi = np.max(pts, axis=0)
    return lo, np.maximum(hi - lo, 1.0)


def solve_winding_field_v4(
    store: WindingStoreData,
    umbilicus_fn: Callable[[np.ndarray | float], np.ndarray],
    *,
    ct_zarr_path: str | Path | None = None,
    st_nrm: np.ndarray | None = None,
    st_coh: np.ndarray | None = None,
    st_origin_zyx: np.ndarray | None = None,
    st_span_zyx: np.ndarray | None = None,
    ct_scale_from_l0: float = 4.0,
    downsample_factor: int = 1,
    cfg: FieldConfig | None = None,
    v4_cfg: AnisoV4Config | None = None,
    force_aniso_cg: bool = False,
) -> FieldSolveResult:
    """Run the WindSync v4.0 pipeline: Hodge auto-chirality, rank gate, Aniso-CG, SINA, purify.

    Supply either ``ct_zarr_path`` (CT structure tensors are computed and cached) or the
    precomputed ``(st_nrm, st_coh, st_origin_zyx, st_span_zyx)`` tuple, which lets unit tests run
    without any Zarr file. Set ``force_aniso_cg`` to bypass the collinearity
    gate even when no cell contains enough intervals to estimate it.
    """

    cfg = cfg or FieldConfig()
    v4_cfg = v4_cfg or AnisoV4Config()
    t0 = time.perf_counter()
    geom = _extract_ray_intervals(store, umbilicus_fn)
    pos = np.asarray(geom["pos"], dtype=np.float64)
    if len(pos) == 0:
        raise ValueError("Cannot solve a winding field from an empty crossing store.")

    if ct_zarr_path is not None:
        if any(v is not None for v in (st_nrm, st_coh, st_origin_zyx, st_span_zyx)):
            raise ValueError("Pass either ct_zarr_path or precomputed structure tensors, not both.")
        origin = _bbox_of(pos)[0]
        span = _bbox_of(pos)[1]
        spacing = v4_cfg.resolved_grid_spacing(span)
        grid = tuple(int(max(np.floor(float(s) / spacing), 2.0)) + 1 for s in span)
        nrm, coh = compute_structure_tensor_cell_centers(
            ct_zarr_path,
            origin,
            span,
            grid,
            ct_scale_from_l0=float(ct_scale_from_l0),
            downsample_factor=int(downsample_factor),
            sigma_d=float(v4_cfg.st_sigma_d),
            sigma_i=float(v4_cfg.st_sigma_i),
            z_chunk=int(v4_cfg.st_z_chunk),
            device=v4_cfg.device,
            cache_path=v4_cfg.st_cache_path,
        )
    else:
        if st_nrm is None or st_coh is None or st_origin_zyx is None or st_span_zyx is None:
            raise ValueError(
                "solve_winding_field_v4 needs ct_zarr_path or all of "
                "st_nrm, st_coh, st_origin_zyx, st_span_zyx."
            )
        nrm = np.asarray(st_nrm, dtype=np.float32)
        coh = np.asarray(st_coh, dtype=np.float32)
        origin = np.asarray(st_origin_zyx, dtype=np.float64).reshape(3)
        span = np.asarray(st_span_zyx, dtype=np.float64).reshape(3)
        grid = tuple(int(v) for v in coh.shape)
        if nrm.shape != grid + (3,):
            raise ValueError(f"st_nrm must have shape {grid + (3,)}, got {nrm.shape}")

    auto = isinstance(cfg.s_theta, str) and cfg.s_theta.strip().lower() == "auto"
    if auto:
        hodge = estimate_hodge_chirality_with_st(geom, umbilicus_fn, nrm, coh, origin, span, grid, cfg)
        s_theta = float(hodge["s_theta"])
    else:
        s_theta = float(_resolve_s_theta(cfg.s_theta))
        hodge = {
            "s_theta": s_theta,
            "s_theta_auto": s_theta,
            "source": "explicit",
            "c_harm_ray": None,
            "c_harm_st_hodge": None,
            "n_intervals_used": 0.0,
            "n_intervals_st": 0.0,
        }

    collin = measure_ray_collinearity(geom, origin, span, grid)
    rank1 = bool(force_aniso_cg or collin["rho_col_p50"] > float(v4_cfg.rho_col_threshold))
    if rank1:
        stage1_field, s1_stats = solve_fullrank_aniso_cg(
            geom,
            umbilicus_fn,
            nrm,
            coh,
            origin,
            span,
            grid,
            s_theta=s_theta,
            beta_sheet=float(v4_cfg.beta_rank1),
            eps_fill=float(v4_cfg.eps_fill),
            cg_maxiter=int(v4_cfg.cg_maxiter),
            cg_rtol=float(v4_cfg.cg_rtol),
            device=v4_cfg.device,
            cfg=cfg,
            eps_fill_mode=str(v4_cfg.eps_fill_mode),
        )
    else:
        stage1_field, s1_stats = solve_stage1_poisson(store, umbilicus_fn, replace(cfg, s_theta=s_theta), geom=geom)
        s1_stats = dict(s1_stats)
        s1_stats["solver"] = "stage1_poisson"

    stage2_field, s2_stats = refine_stage2_sina(
        stage1_field,
        store,
        umbilicus_fn,
        nrm,
        coh,
        origin,
        span,
        cfg=cfg,
        v4_cfg=v4_cfg,
        geom=geom,
    )
    purified, iv_err, flip_mask, s3_stats = purify_store_with_field(store, stage2_field, umbilicus_fn, cfg, geom=geom)
    stage1_field.residual_defect = stage2_field.residual_defect

    stats: dict[str, Any] = {
        "total_seconds": float(time.perf_counter() - t0),
        "pipeline": "v4_sina",
        "s_theta": float(s_theta),
        "chirality_source": str(hodge["source"]),
        "c_harm_ray": hodge["c_harm_ray"],
        "c_harm_st_hodge": hodge["c_harm_st_hodge"],
        "rank1_gate": "aniso_cg" if rank1 else "stage1_poisson",
        "beta_rank1": float(v4_cfg.beta_rank1),
        "lam_sina": float(v4_cfg.lam_sina),
        "rho_col_threshold": float(v4_cfg.rho_col_threshold),
        "st_grid_shape": [int(v) for v in grid],
        **dict(collin),
        **dict(s1_stats),
        **dict(s2_stats),
        **dict(s3_stats),
    }
    return FieldSolveResult(
        field=stage2_field,
        stage1_field=stage1_field,
        purified_store=purified,
        interval_residuals=iv_err,
        ray_flip_mask=flip_mask,
        stats=stats,
    )
