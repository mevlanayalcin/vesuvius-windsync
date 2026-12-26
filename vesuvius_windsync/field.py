"""Multi-resolution length-weighted Helmholtz-Hodge 3D Winding Field & Defect Atlas Engine."""
from __future__ import annotations

from dataclasses import dataclass, field as dc_field
from operator import index
from pathlib import Path
import time
from typing import Any, Callable

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.interpolate import RegularGridInterpolator
import torch
import torch.nn.functional as F

from vesuvius_windsync.graph import compute_ray_geometry
from vesuvius_windsync.io import (
    WindingStoreData,
    load_winding_field_npz,
    save_winding_field_npz,
)

INWARD_RAY_TREND = -0.5


@dataclass
class FieldConfig:
    """Configuration for the 3-stage 3D winding field reconstruction and purification pipeline."""

    coarse_spacing: float = 64.0
    refine_spacings: tuple[float, ...] = (64.0, 32.0, 24.0)
    refine_steps: tuple[int, ...] = (80, 80, 90)
    refine_lrs: tuple[float, ...] = (0.10, 0.06, 0.04)
    refine_reg_weights: tuple[float, ...] = (0.02, 0.01, 0.008)
    refine_reg_every: tuple[int, ...] = (1, 2, 4)
    refine_batch_size: int = 250_000
    s_theta: float | str = "auto"
    gradient_estimator: str = "length_weighted"
    huber_delta: float = 0.35
    num_adj_pairs: int = 3_000_000
    num_multi_pairs: int = 3_000_000
    max_multi_delta: int = 24
    min_spacing: float = 4.0
    max_spacing: float = 40.0
    min_abs_trend: float = 0.35
    eps_fill: float = 0.05
    max_node_weight: float = 50.0
    min_voxel_count: int = 2
    cg_rtol: float = 1e-7
    cg_maxiter: int = 2500
    interval_residual_threshold: float = 0.65
    num_threads: int = 32
    seed: int = 42


def _resolve_s_theta(spec: float | str, c_harm: float | None = None) -> float:
    """Resolve branch-cut circulation sign ``s_theta`` in ``W = w_tilde + s_theta * theta/(2*pi)``.

    In image ``(z, y, x)`` coordinates (``theta = atan2(y - y_umb, x - x_umb)``),
    upstream ``ScrollPrize/villa`` defines shifted winding ``r/dr - theta_spiral/(2*pi)``.
    For clockwise outward scrolls (``cw``, where ``dr/dtheta > 0``, e.g. PHercParis4),
    ``theta_spiral = +theta`` gives ``s_theta = -1.0``. For anticlockwise outward
    scrolls (``acw`` / ``ccw``, where ``villa`` horizontally flips ``x_spiral = -x`` so
    ``theta_spiral = pi - theta``, e.g. PHerc0332), the sign flips to ``s_theta = +1.0``.
    Numeric literals ``"+1"`` / ``"1"`` and ``"-1"`` keep their direct arithmetic signs.
    """
    if isinstance(spec, (int, float)):
        return float(spec)
    key = str(spec).strip().lower()
    if key == "cw":
        return -1.0
    if key in ("ccw", "acw"):
        return 1.0
    if key in ("+1", "1"):
        return 1.0
    if key == "-1":
        return -1.0
    if key in ("none", "0"):
        return 0.0
    if key == "auto":
        if c_harm is None:
            raise ValueError("c_harm must be supplied when s_theta='auto'")
        if abs(c_harm) >= 0.25:
            return float(np.sign(c_harm))
        return 0.0
    try:
        return float(key)
    except ValueError as exc:
        raise ValueError(f"Unsupported s_theta specification: {spec!r}") from exc


def _grid_axes(origin_zyx: np.ndarray, span_zyx: np.ndarray, shape: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (
        np.linspace(float(origin_zyx[0]), float(origin_zyx[0] + span_zyx[0]), shape[0]),
        np.linspace(float(origin_zyx[1]), float(origin_zyx[1] + span_zyx[1]), shape[1]),
        np.linspace(float(origin_zyx[2]), float(origin_zyx[2] + span_zyx[2]), shape[2]),
    )


def _masked_grid_interp(axes: tuple[np.ndarray, ...], data: np.ndarray) -> Callable:
    """Require finite support only at vertices with nonzero trilinear weight."""
    bad = ~np.isfinite(data)
    value = RegularGridInterpolator(axes, np.where(bad, 0, data), bounds_error=False)
    missing = RegularGridInterpolator(axes, bad.astype(np.float32), bounds_error=False)
    # 0 * NaN would otherwise invalidate an exact vertex next to a hole.
    return lambda pts: np.where(missing(pts) <= 1e-12, value(pts), np.nan)


def _normalize_xyz_for_grid_sample(pts_zyx: np.ndarray, origin_zyx: np.ndarray, span_zyx: np.ndarray) -> torch.Tensor:
    z_n = 2.0 * (pts_zyx[:, 0] - origin_zyx[0]) / max(float(span_zyx[0]), 1e-9) - 1.0
    y_n = 2.0 * (pts_zyx[:, 1] - origin_zyx[1]) / max(float(span_zyx[1]), 1e-9) - 1.0
    x_n = 2.0 * (pts_zyx[:, 2] - origin_zyx[2]) / max(float(span_zyx[2]), 1e-9) - 1.0
    return torch.from_numpy(np.stack([x_n, y_n, z_n], axis=-1).astype(np.float32))


@dataclass
class WindingField:
    """Continuous 3D winding potential W_tilde(z, y, x) paired with 3D topological defect atlases."""

    w_tilde: np.ndarray
    origin_zyx: np.ndarray
    span_zyx: np.ndarray
    s_theta: float
    curl_defect: np.ndarray
    residual_defect: np.ndarray
    coarse_origin_zyx: np.ndarray
    coarse_spacing: float
    metadata: dict[str, Any] = dc_field(default_factory=dict)
    _w_interp: Callable | None = dc_field(default=None, init=False, repr=False)
    _res_interp: Callable | None = dc_field(default=None, init=False, repr=False)
    _curl_interp: Callable | None = dc_field(default=None, init=False, repr=False)

    @classmethod
    def from_fused_zarr(
        cls,
        path: str | Path,
        *,
        crop: tuple[int, int, int, int, int, int] | None = None,
        stride: int = 1,
    ) -> "WindingField":
        """Read a selection of a ``stream_fused_to_zarr`` grid into memory.

        Crop bounds are half-open array indices (z0,z1,y0,y1,x0,x1). A stride
        above one subsamples vertices without averaging. Positive fusion weight
        includes any global fallback. Fused grids lack ray and curl atlases.
        """
        import zarr

        group = zarr.open_group(str(path), mode="r")
        u, weight = group["u_tilde"], group["weight"]
        origin = np.asarray(group.attrs["origin_zyx"], dtype=np.float64)
        step = np.asarray(group.attrs["step_zyx"], dtype=np.float64)
        sign = float(group.attrs["s_theta"])
        if (u.ndim != 3 or weight.shape != u.shape or tuple(group.attrs["shape_zyx"]) != u.shape
                or origin.shape != (3,) or not np.isfinite(origin).all()
                or step.shape != (3,) or not np.isfinite(step).all() or np.any(step <= 0)
                or not np.isfinite(sign)):
            raise ValueError("Inconsistent fused Zarr grid or invalid geometry")
        stride = index(stride)
        if stride < 1:
            raise ValueError("stride must be positive")
        lo, hi = (0, 0, 0), u.shape
        if crop is not None:
            lo, hi = tuple(map(index, crop[::2])), tuple(map(index, crop[1::2]))
            if len(crop) != 6 or any(not 0 <= a < b <= n for a, b, n in zip(lo, hi, u.shape)):
                raise ValueError("crop must be a nonempty half-open box inside the fused grid")
        selection = tuple(slice(a, b, stride) for a, b in zip(lo, hi))
        values = np.asarray(u[selection], dtype=np.float32)
        w = weight[selection]
        valid = (w > 0) & np.isfinite(w) & np.isfinite(values)
        if not valid.any():
            raise ValueError("No covered samples in the selected fused grid")
        values[~valid] = np.nan
        start = origin + step * lo
        span = step * stride * (np.asarray(values.shape) - 1)
        missing = np.full((1, 1, 1), np.nan, dtype=np.float32)
        return cls(
            w_tilde=values, origin_zyx=start, span_zyx=span, s_theta=sign,
            curl_defect=missing, residual_defect=missing.copy(),
            coarse_origin_zyx=start.copy(), coarse_spacing=float(step.min() * stride),
            metadata={"source": "wsm_fused_zarr", "stride": stride, "defect_atlases": False},
        )

    def _get_w_interp(self) -> Callable:
        if self._w_interp is None:
            za, ya, xa = _grid_axes(self.origin_zyx, self.span_zyx, self.w_tilde.shape)
            if self.metadata.get("source") == "wsm_fused_zarr":
                self._w_interp = _masked_grid_interp((za, ya, xa), self.w_tilde)
            else:
                self._w_interp = RegularGridInterpolator((za, ya, xa), self.w_tilde.astype(np.float64), bounds_error=False, fill_value=np.nan)
        return self._w_interp

    def _get_defect_interps(self) -> tuple[Callable, Callable]:
        if self._res_interp is None or self._curl_interp is None:
            spacing = self.metadata.get("defect_spacing_zyx")
            h = spacing if spacing is not None else (self.coarse_spacing,) * 3
            axes = tuple(self.coarse_origin_zyx[i] + np.arange(n) * h[i]
                         for i, n in enumerate(self.residual_defect.shape))
            if spacing is not None:
                self._res_interp = _masked_grid_interp(axes, self.residual_defect)
                self._curl_interp = _masked_grid_interp(axes, self.curl_defect)
            else:
                # Preserve the original vertex atlas convention for saved fields.
                self._res_interp = RegularGridInterpolator(axes, self.residual_defect.astype(np.float64), bounds_error=False)
                self._curl_interp = RegularGridInterpolator(axes, self.curl_defect.astype(np.float64), bounds_error=False)
        return self._res_interp, self._curl_interp

    def evaluate(
        self,
        pts_zyx: np.ndarray,
        umbilicus_fn: Callable[[np.ndarray | float], np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate (w_total, w_tilde, theta) at arbitrary 3D points (N, 3) in zyx order."""
        pts = np.asarray(pts_zyx, dtype=np.float64)
        wt = self._get_w_interp()(pts)
        uy = np.asarray(umbilicus_fn(pts[:, 0]), dtype=np.float64)
        if uy.ndim == 1:
            uy = uy[None, :]
        th = np.arctan2(pts[:, 1] - uy[:, 0], pts[:, 2] - uy[:, 1])
        w_tot = wt + self.s_theta * (th / (2.0 * np.pi))
        return w_tot, wt, th

    def predict_relative(
        self,
        p1_zyx: np.ndarray,
        p2_zyx: np.ndarray,
        umbilicus_fn: Callable[[np.ndarray | float], np.ndarray],
    ) -> np.ndarray:
        """Predict branch-cut-free winding difference W(p2) - W(p1) between point pairs."""
        _, wt1, th1 = self.evaluate(p1_zyx, umbilicus_fn)
        _, wt2, th2 = self.evaluate(p2_zyx, umbilicus_fn)
        dth = np.arctan2(np.sin(th2 - th1), np.cos(th2 - th1))
        return (wt2 - wt1) + self.s_theta * (dth / (2.0 * np.pi))

    def evaluate_defect(self, pts_zyx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate (residual_rms_wraps, curl_magnitude) defect atlas at 3D points (N, 3)."""
        pts = np.asarray(pts_zyx, dtype=np.float64)
        res_i, curl_i = self._get_defect_interps()
        return res_i(pts), curl_i(pts)

    def save(self, path: str | Path) -> Path:
        return save_winding_field_npz(
            path,
            w_tilde=self.w_tilde,
            origin_zyx=self.origin_zyx,
            span_zyx=self.span_zyx,
            s_theta=self.s_theta,
            curl_defect=self.curl_defect,
            residual_defect=self.residual_defect,
            coarse_origin_zyx=self.coarse_origin_zyx,
            coarse_spacing=self.coarse_spacing,
            metadata=self.metadata,
        )

    @classmethod
    def load(cls, path: str | Path) -> "WindingField":
        raw = load_winding_field_npz(path)
        return cls(**raw)


@dataclass
class FieldSolveResult:
    """Outputs of the 3-stage Helmholtz-Hodge & Exact Trilinear Huber pipeline."""

    field: WindingField
    stage1_field: WindingField
    purified_store: WindingStoreData
    interval_residuals: np.ndarray
    ray_flip_mask: np.ndarray
    stats: dict[str, Any] = dc_field(default_factory=dict)


def _extract_ray_intervals(store: WindingStoreData, umbilicus_fn: Callable) -> dict[str, np.ndarray]:
    pos, ridx, _lk, runit, trend = compute_ray_geometry(store, umbilicus_fn)
    step64 = store.step.astype(np.float64)
    snorm = np.maximum(np.linalg.norm(step64, axis=-1), 1e-9)
    sign_r = np.where(trend < INWARD_RAY_TREND, -1.0, 1.0)

    is_last = np.zeros(len(pos), dtype=bool)
    if store.num_rays > 0:
        is_last[store.offsets[1:] - 1] = True
    iv = np.flatnonzero(~is_last)
    iv_r = ridx[iv]
    mid = 0.5 * (pos[iv].astype(np.float64) + pos[iv + 1].astype(np.float64))
    d_iv = (store.crossing_t[iv + 1].astype(np.float64) - store.crossing_t[iv].astype(np.float64)) * snorm[iv_r]
    return {
        "pos": pos,
        "ridx": ridx,
        "runit": runit.astype(np.float64),
        "snorm": snorm,
        "trend": trend.astype(np.float64),
        "sign_r": sign_r,
        "iv": iv,
        "iv_r": iv_r,
        "mid": mid,
        "d_iv": d_iv,
    }


def _solve_coarse_system(
    pos: np.ndarray,
    mid_v: np.ndarray,
    u_v: np.ndarray,
    d_v: np.ndarray,
    umbilicus_fn: Callable[[np.ndarray | float], np.ndarray],
    h1: float,
    min_vox: int,
    cfg: FieldConfig,
) -> dict[str, Any]:
    """Assemble and solve the HxHxH weighted Poisson edge system, returning fields and harmonic projection."""
    g_min = np.floor(pos.min(axis=0).astype(np.float64) / h1) * h1 - 2.0 * h1
    g_max = np.ceil(pos.max(axis=0).astype(np.float64) / h1) * h1 + 2.0 * h1
    nc = np.maximum(np.ceil((g_max - g_min) / h1).astype(int), 4)
    nz1, ny1, nx1 = int(nc[0]) + 1, int(nc[1]) + 1, int(nc[2]) + 1
    n_vox = nz1 * ny1 * nx1
    span_zyx = np.array([(nz1 - 1) * h1, (ny1 - 1) * h1, (nx1 - 1) * h1], dtype=np.float64)

    ijk = np.clip(np.round((mid_v - g_min) / h1).astype(np.int32), 0, [nz1 - 1, ny1 - 1, nx1 - 1])
    flat = (ijk[:, 0].astype(np.int64) * ny1 + ijk[:, 1].astype(np.int64)) * nx1 + ijk[:, 2].astype(np.int64)

    c3 = np.bincount(flat, minlength=n_vox).astype(np.float64).reshape(nz1, ny1, nx1)
    m3 = c3 >= float(min_vox)
    if not np.any(m3):
        m3 = c3 >= 1.0

    est = str(cfg.gradient_estimator).strip().lower()
    if est not in ("length_weighted", "naive"):
        raise ValueError(f"Unsupported gradient_estimator: {cfg.gradient_estimator!r}")
    sum_d = np.bincount(flat, weights=d_v, minlength=n_vox).reshape(nz1, ny1, nx1)
    g_lw = np.zeros((nz1, ny1, nx1, 3), dtype=np.float64)
    for ax in range(3):
        if est == "length_weighted":
            us = np.bincount(flat, weights=u_v[:, ax], minlength=n_vox).reshape(nz1, ny1, nx1)
            g_lw[..., ax] = np.where(m3, us / np.maximum(sum_d, 1e-6), 0.0)
        else:
            us = np.bincount(flat, weights=u_v[:, ax] / np.maximum(d_v, 1e-6), minlength=n_vox).reshape(nz1, ny1, nx1)
            g_lw[..., ax] = np.where(m3, us / np.maximum(c3, 1.0), 0.0)

    z1 = g_min[0] + np.arange(nz1) * h1
    y1 = g_min[1] + np.arange(ny1) * h1
    x1 = g_min[2] + np.arange(nx1) * h1
    uyx1 = np.asarray(umbilicus_fn(z1), dtype=np.float64)
    if uyx1.ndim == 1:
        uyx1 = uyx1[None, :]
    dy1 = y1[None, :, None] - uyx1[:, 0:1, None]
    dx1 = x1[None, None, :] - uyx1[:, 1:2, None]
    r2_1 = np.maximum(dx1 * dx1 + dy1 * dy1, 200.0)
    gth = np.zeros((nz1, ny1, nx1, 3), dtype=np.float64)
    gth[..., 1] = dx1 / (2.0 * np.pi * r2_1)
    gth[..., 2] = -dy1 / (2.0 * np.pi * r2_1)

    idx3 = np.arange(n_vox, dtype=np.int32).reshape(nz1, ny1, nx1)
    w_node = np.where(m3, np.minimum(c3, cfg.max_node_weight), 0.0)
    eu_l, ev_l, ew_l, dw0_l, dgth_l, both_l = [], [], [], [], [], []
    for ax, (dz, dyy, dxx) in enumerate(((1, 0, 0), (0, 1, 0), (0, 0, 1))):
        u_i = idx3[: nz1 - dz, : ny1 - dyy, : nx1 - dxx].ravel()
        v_i = idx3[dz:, dyy:, dxx:].ravel()
        both = m3[: nz1 - dz, : ny1 - dyy, : nx1 - dxx].ravel() & m3[dz:, dyy:, dxx:].ravel()
        wu = w_node[: nz1 - dz, : ny1 - dyy, : nx1 - dxx].ravel()
        wv = w_node[dz:, dyy:, dxx:].ravel()
        eu_l.append(u_i)
        ev_l.append(v_i)
        ew_l.append(np.where(both, np.minimum(wu, wv), cfg.eps_fill))
        both_l.append(both)
        gu = g_lw[: nz1 - dz, : ny1 - dyy, : nx1 - dxx, ax].ravel()
        gv = g_lw[dz:, dyy:, dxx:, ax].ravel()
        tu = gth[: nz1 - dz, : ny1 - dyy, : nx1 - dxx, ax].ravel()
        tv = gth[dz:, dyy:, dxx:, ax].ravel()
        dw0_l.append(np.where(both, h1 * 0.5 * (gu + gv), 0.0))
        dgth_l.append(np.where(both, h1 * 0.5 * (tu + tv), 0.0))

    eu = np.concatenate(eu_l)
    ev = np.concatenate(ev_l)
    ew = np.concatenate(ew_l)
    dw_0 = np.concatenate(dw0_l)
    dgth = np.concatenate(dgth_l)
    both_all = np.concatenate(both_l)

    pin = np.zeros(n_vox, dtype=np.float64)
    pin[0] = 1.0
    diag = np.bincount(eu, weights=ew, minlength=n_vox) + np.bincount(ev, weights=ew, minlength=n_vox) + pin
    laplacian = sp.csr_matrix(
        (
            np.concatenate([diag, -ew, -ew]),
            (np.concatenate([np.arange(n_vox), eu, ev]), np.concatenate([np.arange(n_vox), ev, eu])),
        ),
        shape=(n_vox, n_vox),
    )
    m_inv = sp.diags(1.0 / np.maximum(diag, 1e-9), format="csr")

    def solve_edges(dw_edges: np.ndarray) -> tuple[np.ndarray, int]:
        rhs = np.bincount(ev, weights=ew * dw_edges, minlength=n_vox) - np.bincount(eu, weights=ew * dw_edges, minlength=n_vox)
        sol, info = spla.cg(laplacian, rhs, rtol=cfg.cg_rtol, maxiter=cfg.cg_maxiter, M=m_inv)
        return sol, int(info)

    return {
        "h1": h1, "g_min": g_min, "span_zyx": span_zyx, "shape": (nz1, ny1, nx1),
        "m3": m3, "g_lw": g_lw, "gth": gth, "eu": eu, "ev": ev, "ew": ew,
        "dw_0": dw_0, "dgth": dgth, "both_all": both_all, "solve": solve_edges,
    }


def _estimate_c_harm(sys_bundle: dict[str, Any]) -> tuple[np.ndarray, int, float]:
    w0_flat, cg0 = sys_bundle["solve"](sys_bundle["dw_0"])
    res0 = sys_bundle["dw_0"] - (w0_flat[sys_bundle["ev"]] - w0_flat[sys_bundle["eu"]])
    both_all = sys_bundle["both_all"]
    wb = sys_bundle["ew"][both_all]
    dg_b = sys_bundle["dgth"][both_all]
    den = float(np.sum(wb * dg_b * dg_b))
    c_harm = float(np.sum(wb * res0[both_all] * dg_b) / den) if den > 1e-12 else 0.0
    return w0_flat, cg0, c_harm


def solve_stage1_poisson(
    store: WindingStoreData,
    umbilicus_fn: Callable[[np.ndarray | float], np.ndarray],
    cfg: FieldConfig | None = None,
    *,
    geom: dict[str, np.ndarray] | None = None,
) -> tuple[WindingField, dict[str, Any]]:
    """Stage 1: length-weighted (reduces Jensen bias) Helmholtz-Hodge 3D Poisson potential & curl atlas."""
    cfg = cfg or FieldConfig()
    t0 = time.perf_counter()
    geom = geom or _extract_ray_intervals(store, umbilicus_fn)
    pos = geom["pos"]
    iv_r = geom["iv_r"]
    d_iv = geom["d_iv"]
    mid = geom["mid"]
    trend = geom["trend"]
    sign_r = geom["sign_r"]
    runit = geom["runit"]

    valid = (d_iv >= cfg.min_spacing) & (d_iv <= cfg.max_spacing) & (np.abs(trend[iv_r]) >= cfg.min_abs_trend)
    if not np.any(valid):
        raise ValueError("No valid crossing intervals found to build the Stage 1 gradient field.")

    mid_v = mid[valid]
    d_v = d_iv[valid]
    u_v = sign_r[iv_r[valid], None] * runit[iv_r[valid]]

    h1 = float(cfg.coarse_spacing)
    sys_b = _solve_coarse_system(pos, mid_v, u_v, d_v, umbilicus_fn, h1, int(cfg.min_voxel_count), cfg)
    g_min, span_zyx = sys_b["g_min"], sys_b["span_zyx"]
    nz1, ny1, nx1 = sys_b["shape"]
    m3, g_lw, gth = sys_b["m3"], sys_b["g_lw"], sys_b["gth"]
    eu, ev, dw_0, dgth, both_all = sys_b["eu"], sys_b["ev"], sys_b["dw_0"], sys_b["dgth"], sys_b["both_all"]

    c_harm: float | None = None
    if isinstance(cfg.s_theta, str) and cfg.s_theta.strip().lower() == "auto":
        w0_flat, cg0, c_harm = _estimate_c_harm(sys_b)
        s_theta = _resolve_s_theta("auto", c_harm)
        # If coarse cells leave annulus gaps (eps_fill leaks harmonic loop), probe 2*H with min_vox=1.
        if s_theta == 0.0:
            probe_b = _solve_coarse_system(pos, mid_v, u_v, d_v, umbilicus_fn, h1 * 2.0, 1, cfg)
            _, _, c_probe = _estimate_c_harm(probe_b)
            s_probe = _resolve_s_theta("auto", c_probe)
            if s_probe != 0.0:
                c_harm, s_theta = c_probe, s_probe
        if s_theta == 0.0:
            w1_flat, cg_info = w0_flat, cg0
        else:
            w1_flat, cg_info = sys_b["solve"](dw_0 - s_theta * dgth)
    else:
        s_theta = _resolve_s_theta(cfg.s_theta)
        w1_flat, cg_info = sys_b["solve"](dw_0 - s_theta * dgth)

    # 3D discrete curl defect field: |nabla x g_tilde| * H^2 (dimensionless plaquette circulation in wraps around an H x H coarse cell)
    g_sub = g_lw - s_theta * gth * m3[..., None]
    curl_mag = np.full((nz1, ny1, nx1), np.nan, dtype=np.float32)
    cz_c = (g_sub[:-1, 1:, :-1, 2] - g_sub[:-1, :-1, :-1, 2]) - (g_sub[:-1, :-1, 1:, 1] - g_sub[:-1, :-1, :-1, 1])
    cy_c = (g_sub[:-1, :-1, 1:, 0] - g_sub[:-1, :-1, :-1, 0]) - (g_sub[1:, :-1, :-1, 2] - g_sub[:-1, :-1, :-1, 2])
    cx_c = (g_sub[1:, :-1, :-1, 1] - g_sub[:-1, :-1, :-1, 1]) - (g_sub[:-1, 1:, :-1, 0] - g_sub[:-1, :-1, :-1, 0])
    m_pl = m3[:-1, :-1, :-1] & m3[1:, :-1, :-1] & m3[:-1, 1:, :-1] & m3[:-1, :-1, 1:]
    curl_mag[:-1, :-1, :-1] = np.where(m_pl, np.sqrt(cz_c * cz_c + cy_c * cy_c + cx_c * cx_c) * h1, np.nan).astype(np.float32)

    elapsed = time.perf_counter() - t0
    dw_s = dw_0 - s_theta * dgth
    edge_rms = float(np.sqrt(np.mean(((w1_flat[ev] - w1_flat[eu]) - dw_s)[both_all] ** 2)))
    field = WindingField(
        w_tilde=w1_flat.reshape(nz1, ny1, nx1).astype(np.float32),
        origin_zyx=g_min,
        span_zyx=span_zyx,
        s_theta=s_theta,
        curl_defect=curl_mag,
        residual_defect=np.full((nz1, ny1, nx1), np.nan, dtype=np.float32),
        coarse_origin_zyx=g_min.copy(),
        coarse_spacing=h1,
        metadata={"stage": "stage1_poisson", "s_theta": s_theta, "c_harm": c_harm},
    )
    stats = {
        "stage1_seconds": float(elapsed),
        "coarse_grid_shape": [nz1, ny1, nx1],
        "occupied_voxels": int(m3.sum()),
        "valid_gradient_samples": int(len(mid_v)),
        "s_theta": float(s_theta),
        "c_harm": c_harm,
        "cg_info": cg_info,
        "poisson_edge_rms": edge_rms,
    }
    return field, stats


def _sample_refine_pairs(
    store: WindingStoreData,
    umbilicus_fn: Callable[[np.ndarray | float], np.ndarray],
    cfg: FieldConfig,
    geom: dict[str, np.ndarray],
    field: WindingField,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample adjacent + multi-distance ray pairs and drop pairs contradicting ``field``.

    Returns ``(p1, p2, dw, dth)``: pair endpoints in zyx order, observed oriented winding
    differences, and wrapped azimuthal differences.  Shared by the v3 Huber refinement and the
    v4 SINA refinement so both see identical pair sets and outlier filtering.
    """
    pos = geom["pos"]
    iv = geom["iv"]
    iv_r = geom["iv_r"]
    sign_r = geom["sign_r"]

    rng = np.random.default_rng(cfg.seed)
    n_adj = min(int(cfg.num_adj_pairs), len(iv))
    sel_adj = rng.choice(iv, size=n_adj, replace=False)
    p1_adj = pos[sel_adj].astype(np.float64)
    p2_adj = pos[sel_adj + 1].astype(np.float64)
    dw_adj = sign_r[ridx_sel := iv_r[np.searchsorted(iv, sel_adj)]] * (
        store.crossing_level[sel_adj + 1].astype(np.float64) - store.crossing_level[sel_adj].astype(np.float64)
    )
    del ridx_sel

    lengths = store.lengths
    long_rays = np.flatnonzero(lengths >= 3)
    if len(long_rays) and int(cfg.num_multi_pairs) > 0:
        n_mul = min(int(cfg.num_multi_pairs), max(int(len(iv)), 1))
        r_pick = rng.choice(long_rays, size=n_mul, replace=True)
        rl_pick = lengths[r_pick]
        max_d = np.maximum(np.minimum(rl_pick - 1, int(cfg.max_multi_delta)), 2)
        sep = rng.integers(2, max_d + 1)
        st = rng.integers(0, rl_pick - sep)
        i1 = store.offsets[r_pick] + st
        i2 = i1 + sep
        p1_mul = pos[i1].astype(np.float64)
        p2_mul = pos[i2].astype(np.float64)
        dw_mul = sign_r[r_pick] * (store.crossing_level[i2].astype(np.float64) - store.crossing_level[i1].astype(np.float64))
        p1 = np.concatenate([p1_adj, p1_mul], axis=0)
        p2 = np.concatenate([p2_adj, p2_mul], axis=0)
        dw = np.concatenate([dw_adj, dw_mul], axis=0)
    else:
        p1, p2, dw = p1_adj, p2_adj, dw_adj

    perm = rng.permutation(len(dw))
    p1, p2, dw = p1[perm], p2[perm], dw[perm]

    u1 = np.asarray(umbilicus_fn(p1[:, 0]), dtype=np.float64)
    u2 = np.asarray(umbilicus_fn(p2[:, 0]), dtype=np.float64)
    th1 = np.arctan2(p1[:, 1] - u1[:, 0], p1[:, 2] - u1[:, 1])
    th2 = np.arctan2(p2[:, 1] - u2[:, 0], p2[:, 2] - u2[:, 1])
    dth = np.arctan2(np.sin(th2 - th1), np.cos(th2 - th1))

    # Reject pairs contradicting the reference global field (flipped blind rays / major skips)
    s1_dw = field.predict_relative(p1, p2, umbilicus_fn)
    consistent = np.isfinite(s1_dw) & (np.abs(s1_dw - dw) <= (1.2 + 0.25 * np.abs(dw)))
    if np.mean(consistent) >= 0.5 and int(np.sum(consistent)) >= 64:
        p1, p2, dw, dth = p1[consistent], p2[consistent], dw[consistent], dth[consistent]
    return p1, p2, dw, dth


def refine_stage2_huber(
    stage1_field: WindingField,
    store: WindingStoreData,
    umbilicus_fn: Callable[[np.ndarray | float], np.ndarray],
    cfg: FieldConfig | None = None,
    *,
    geom: dict[str, np.ndarray] | None = None,
) -> tuple[WindingField, dict[str, Any]]:
    """Stage 2: Coarse-to-fine exact trilinear ray-pair Huber refinement with thin-plate smoothing."""
    cfg = cfg or FieldConfig()
    torch.set_num_threads(max(1, int(cfg.num_threads)))
    t0 = time.perf_counter()
    geom = geom or _extract_ray_intervals(store, umbilicus_fn)
    p1, p2, dw, dth = _sample_refine_pairs(store, umbilicus_fn, cfg, geom, stage1_field)
    s_th = stage1_field.s_theta
    origin_zyx = stage1_field.origin_zyx
    span_zyx = stage1_field.span_zyx

    g1_all = _normalize_xyz_for_grid_sample(p1, origin_zyx, span_zyx)
    g2_all = _normalize_xyz_for_grid_sample(p2, origin_zyx, span_zyx)
    target_all = torch.from_numpy((dw - s_th * (dth / (2.0 * np.pi))).astype(np.float32))
    w_all = torch.from_numpy((1.0 / np.sqrt(np.maximum(np.abs(dw), 1.0))).astype(np.float32))

    w_tensor = torch.from_numpy(stage1_field.w_tilde.astype(np.float32))[None, None, ...]
    n_tot = len(dw)
    bs = min(int(cfg.refine_batch_size), n_tot)
    cursor = 0
    stage_logs: list[dict[str, Any]] = []

    for h_sp, n_steps, lr, lam_s, reg_every in zip(
        cfg.refine_spacings,
        cfg.refine_steps,
        cfg.refine_lrs,
        cfg.refine_reg_weights,
        cfg.refine_reg_every,
    ):
        ts = time.perf_counter()
        nz_s = max(int(round(span_zyx[0] / float(h_sp))) + 1, 5)
        ny_s = max(int(round(span_zyx[1] / float(h_sp))) + 1, 5)
        nx_s = max(int(round(span_zyx[2] / float(h_sp))) + 1, 5)
        w_tensor = F.interpolate(w_tensor.detach(), size=(nz_s, ny_s, nx_s), mode="trilinear", align_corners=True).requires_grad_(True)
        opt = torch.optim.Adam([w_tensor], lr=float(lr))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(n_steps)), eta_min=float(lr) * 0.1)

        med_res = 0.0
        for step in range(int(n_steps)):
            end = cursor + bs
            if end > n_tot:
                cursor = 0
                end = bs
            gb1 = g1_all[cursor:end].view(1, 1, 1, bs, 3)
            gb2 = g2_all[cursor:end].view(1, 1, 1, bs, 3)
            tb = target_all[cursor:end]
            wb = w_all[cursor:end]
            cursor = end

            opt.zero_grad()
            v1 = F.grid_sample(w_tensor, gb1, mode="bilinear", padding_mode="border", align_corners=True).view(-1)
            v2 = F.grid_sample(w_tensor, gb2, mode="bilinear", padding_mode="border", align_corners=True).view(-1)
            res = (v2 - v1) - tb
            loss = (wb * F.huber_loss(res, torch.zeros_like(tb), reduction="none", delta=float(cfg.huber_delta))).mean()
            if (step % int(reg_every)) == 0:
                w3 = w_tensor[0, 0]
                reg = (
                    (w3[2:, :, :] - 2.0 * w3[1:-1, :, :] + w3[:-2, :, :]).pow(2).mean()
                    + (w3[:, 2:, :] - 2.0 * w3[:, 1:-1, :] + w3[:, :-2, :]).pow(2).mean()
                    + (w3[:, :, 2:] - 2.0 * w3[:, :, 1:-1] + w3[:, :, :-2]).pow(2).mean()
                )
                loss = loss + (float(lam_s) * float(reg_every)) * reg
            loss.backward()
            opt.step()
            sched.step()
            med_res = float(res.detach().abs().median().item())

        stage_logs.append({
            "spacing": float(h_sp),
            "shape": [nz_s, ny_s, nx_s],
            "steps": int(n_steps),
            "median_abs_pair_residual": med_res,
            "seconds": float(time.perf_counter() - ts),
        })

    refined = WindingField(
        w_tilde=w_tensor.detach().numpy()[0, 0].astype(np.float32),
        origin_zyx=origin_zyx.copy(),
        span_zyx=span_zyx.copy(),
        s_theta=s_th,
        curl_defect=stage1_field.curl_defect.copy(),
        residual_defect=stage1_field.residual_defect.copy(),
        coarse_origin_zyx=stage1_field.coarse_origin_zyx.copy(),
        coarse_spacing=stage1_field.coarse_spacing,
        metadata={**stage1_field.metadata, "stage": "stage2_huber_refined", "fine_shape": list(w_tensor.shape[2:])},
    )
    stats = {
        "stage2_seconds": float(time.perf_counter() - t0),
        "num_train_pairs": int(n_tot),
        "levels": stage_logs,
    }
    return refined, stats


def _chunked_sample_w_tilde(field: WindingField, pts_zyx: np.ndarray, chunk_size: int = 4_000_000) -> np.ndarray:
    w_t = torch.from_numpy(field.w_tilde.astype(np.float32))[None, None, ...]
    n = len(pts_zyx)
    out = np.empty(n, dtype=np.float64)
    with torch.no_grad():
        for start in range(0, n, chunk_size):
            end = min(n, start + chunk_size)
            g = _normalize_xyz_for_grid_sample(pts_zyx[start:end], field.origin_zyx, field.span_zyx).view(1, 1, 1, end - start, 3)
            out[start:end] = F.grid_sample(w_t, g, mode="bilinear", padding_mode="border", align_corners=True).view(-1).numpy()
    return out


def purify_store_with_field(
    store: WindingStoreData,
    field: WindingField,
    umbilicus_fn: Callable[[np.ndarray | float], np.ndarray],
    cfg: FieldConfig | None = None,
    *,
    geom: dict[str, np.ndarray] | None = None,
) -> tuple[WindingStoreData, np.ndarray, np.ndarray, dict[str, Any]]:
    """Stage 3: Score all intervals against W(z,y,x), build residual defect atlas, flip bad rays, split defects."""
    cfg = cfg or FieldConfig()
    t0 = time.perf_counter()
    geom = geom or _extract_ray_intervals(store, umbilicus_fn)
    pos = geom["pos"].astype(np.float64)
    iv = geom["iv"]
    iv_r = geom["iv_r"]
    mid = geom["mid"]
    trend = geom["trend"]
    sign_r = geom["sign_r"]

    # Sample field once at all crossing points (not twice per interval!)
    wt_all = _chunked_sample_w_tilde(field, pos)
    uy_all = np.asarray(umbilicus_fn(pos[:, 0]), dtype=np.float64)
    th_all = np.arctan2(pos[:, 1] - uy_all[:, 0], pos[:, 2] - uy_all[:, 1])

    dth_iv = np.arctan2(np.sin(th_all[iv + 1] - th_all[iv]), np.cos(th_all[iv + 1] - th_all[iv]))
    dw_field_iv = (wt_all[iv + 1] - wt_all[iv]) + field.s_theta * (dth_iv / (2.0 * np.pi))
    dw_obs_iv = sign_r[iv_r] * (store.crossing_level[iv + 1].astype(np.float64) - store.crossing_level[iv].astype(np.float64))
    iv_err = np.abs(dw_field_iv - dw_obs_iv)

    # Populate coarse-grid spatial residual defect atlas from input-store interval errors
    nz_c, ny_c, nx_c = field.curl_defect.shape
    spacing = field.metadata.get("defect_spacing_zyx")
    if spacing is not None:
        # Match Aniso-CG's half-open cells, including ties on cell faces.
        bins = np.floor((mid - field.origin_zyx) / spacing)
    else:
        bins = np.round((mid - field.coarse_origin_zyx) / field.coarse_spacing)
    ijk_all = np.clip(bins.astype(np.int32), 0, [nz_c - 1, ny_c - 1, nx_c - 1])
    del bins
    flat_all = (ijk_all[:, 0].astype(np.int64) * ny_c + ijk_all[:, 1].astype(np.int64)) * nx_c + ijk_all[:, 2].astype(np.int64)
    n_vox = nz_c * ny_c * nx_c
    c_all = np.bincount(flat_all, minlength=n_vox).astype(np.float64)
    s_e2 = np.bincount(flat_all, weights=iv_err * iv_err, minlength=n_vox)
    res_vol = np.where(c_all >= float(cfg.min_voxel_count), np.sqrt(s_e2 / np.maximum(c_all, 1.0)), np.nan).reshape(nz_c, ny_c, nx_c).astype(np.float32)
    field.residual_defect = res_vol
    field._res_interp = None

    # Check whole-ray orientation against global winding field BEFORE flagging bad intervals
    first = store.offsets[:-1]
    last = store.offsets[1:] - 1
    dth_ray = np.arctan2(np.sin(th_all[last] - th_all[first]), np.cos(th_all[last] - th_all[first]))
    dw_field_ray = (wt_all[last] - wt_all[first]) + field.s_theta * (dth_ray / (2.0 * np.pi))
    dw_obs_ray = sign_r * (store.crossing_level[last].astype(np.float64) - store.crossing_level[first].astype(np.float64))
    ray_flip_mask = (dw_field_ray * dw_obs_ray < 0.0) & (np.abs(dw_field_ray) >= 1.0) & (np.abs(dw_obs_ray) >= 1.0)

    # Recompute effective interval errors after whole-ray reorientation before splitting bad intervals
    dw_obs_eff = np.where(ray_flip_mask[iv_r], -dw_obs_iv, dw_obs_iv)
    iv_err_eff = np.abs(dw_field_iv - dw_obs_eff)
    bad_iv = iv_err_eff > float(cfg.interval_residual_threshold)
    is_bad_after = np.zeros(store.num_crossings, dtype=bool)
    is_bad_after[iv] = bad_iv

    new_origins, new_steps, new_seeds, new_ts, new_lvls = [], [], [], [], []
    new_offsets = [0]
    n_rays_flipped = 0
    n_intervals_split = int(bad_iv.sum())

    for r in range(store.num_rays):
        c0, c1 = int(store.offsets[r]), int(store.offsets[r + 1])
        if c1 - c0 < 2:
            continue
        t_arr = store.crossing_t[c0:c1]
        l_arr = store.crossing_level[c0:c1]
        orig = store.origin[r]
        stp = store.step[r]
        seed = store.seed_winding[r]

        if ray_flip_mask[r]:
            n_rays_flipped += 1
            if abs(float(trend[r])) < 0.499:
                stp = -stp
                t_arr = -t_arr[::-1]
                l_arr = (-l_arr[::-1].astype(np.int32)).astype(np.int16)
                bad_local = is_bad_after[c0 : c1 - 1][::-1]
            else:
                l_arr = (-l_arr.astype(np.int32)).astype(np.int16)
                bad_local = is_bad_after[c0 : c1 - 1]
        else:
            bad_local = is_bad_after[c0 : c1 - 1]

        breaks = np.flatnonzero(bad_local)
        if len(breaks) == 0:
            new_origins.append(orig)
            new_steps.append(stp)
            new_seeds.append(seed)
            new_ts.append(t_arr)
            new_lvls.append(l_arr)
            new_offsets.append(new_offsets[-1] + len(t_arr))
        else:
            starts = np.concatenate([[0], breaks + 1])
            ends = np.concatenate([breaks + 1, [len(t_arr)]])
            parent_sign = 1.0 if (ray_flip_mask[r] and abs(float(trend[r])) < 0.499) else float(sign_r[r])
            stp64 = stp.astype(np.float64)
            stp_norm = float(np.linalg.norm(stp64))
            orig64 = orig.astype(np.float64)
            for sa, sb in zip(starts, ends):
                if sb - sa < 2:
                    continue
                p_seg = np.stack([
                    orig64 + float(t_arr[sa]) * stp64,
                    orig64 + float(t_arr[sb - 1]) * stp64,
                ], axis=0)
                u_seg = np.asarray(umbilicus_fn(p_seg[:, 0]), dtype=np.float64)
                if u_seg.ndim == 1:
                    u_seg = u_seg[None, :]
                r_seg = np.linalg.norm(p_seg[:, 1:] - u_seg, axis=-1)
                seg_span = max(float(t_arr[sb - 1] - t_arr[sa]) * stp_norm, 1e-9)
                seg_trend = float((r_seg[1] - r_seg[0]) / seg_span)
                seg_sign = -1.0 if seg_trend < INWARD_RAY_TREND else 1.0
                seg_lvls = l_arr[sa:sb] if seg_sign == parent_sign else (-l_arr[sa:sb].astype(np.int32)).astype(np.int16)
                new_origins.append(orig)
                new_steps.append(stp)
                new_seeds.append(seed)
                new_ts.append(t_arr[sa:sb])
                new_lvls.append(seg_lvls)
                new_offsets.append(new_offsets[-1] + int(sb - sa))

    purified = WindingStoreData(
        origin=np.asarray(new_origins, dtype=np.float32) if new_origins else np.empty((0, 3), dtype=np.float32),
        step=np.asarray(new_steps, dtype=np.float32) if new_steps else np.empty((0, 3), dtype=np.float32),
        seed_winding=np.asarray(new_seeds, dtype=np.int16) if new_seeds else np.empty((0,), dtype=np.int16),
        crossing_t=np.concatenate(new_ts).astype(np.float32, copy=False) if new_ts else np.empty((0,), dtype=np.float32),
        crossing_level=np.concatenate(new_lvls).astype(np.int16, copy=False) if new_lvls else np.empty((0,), dtype=np.int16),
        offsets=np.asarray(new_offsets, dtype=np.int64),
        shard_ray_counts=[],
        shard_names=list(store.shard_names),
        root_manifest=dict(store.root_manifest),
        shard_manifests=[],
    )

    stats = {
        "stage3_seconds": float(time.perf_counter() - t0),
        "raw_rays": int(store.num_rays),
        "raw_crossings": int(store.num_crossings),
        "purified_rays": int(purified.num_rays),
        "purified_crossings": int(purified.num_crossings),
        "rays_reoriented": int(n_rays_flipped),
        "corrupted_intervals_split": n_intervals_split,
        "interval_err_p50": float(np.percentile(iv_err_eff, 50)) if len(iv_err_eff) else 0.0,
        "interval_err_p90": float(np.percentile(iv_err_eff, 90)) if len(iv_err_eff) else 0.0,
        "interval_err_p99": float(np.percentile(iv_err_eff, 99)) if len(iv_err_eff) else 0.0,
    }
    return purified, iv_err_eff, ray_flip_mask, stats


def generate_vc3d_constraints(
    field: WindingField,
    umbilicus_fn: Callable[[np.ndarray | float], np.ndarray],
    *,
    num_same_collections: int = 80,
    num_relative_collections: int = 120,
    max_defect_quantile: float = 0.5,
    seed: int = 42,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Generate clean, low-defect VC3D PointCollections covering the solved 3D volume."""
    rng = np.random.default_rng(seed)
    res_def = field.residual_defect
    finite_def = res_def[np.isfinite(res_def)]
    def_thresh = float(np.quantile(finite_def, max_defect_quantile)) if len(finite_def) else np.inf

    nz, ny, nx = field.w_tilde.shape
    za, ya, xa = _grid_axes(field.origin_zyx, field.span_zyx, (nz, ny, nx))
    z_samples = za[max(1, nz // 10) : max(2, nz - nz // 10)]
    if len(z_samples) == 0:
        z_samples = za

    # Sample candidate interior grid points where field & defect are valid and low-defect
    pts_zyx_grid = np.stack(np.meshgrid(z_samples[:: max(1, len(z_samples) // 24)], ya[::2], xa[::2], indexing="ij"), axis=-1).reshape(-1, 3)
    w_tot, _wt, th = field.evaluate(pts_zyx_grid, umbilicus_fn)
    d_res, _ = field.evaluate_defect(pts_zyx_grid)
    clean_mask = np.isfinite(w_tot) & np.isfinite(d_res) & (d_res <= def_thresh)
    pts_clean = pts_zyx_grid[clean_mask]
    w_clean = w_tot[clean_mask]
    th_clean = th[clean_mask]

    # Query smooth constant-(z, w) iso-winding azimuthal arcs so adjacent points satisfy |dtheta| < pi
    same_cols: dict[str, dict[str, Any]] = {}
    if len(pts_clean):
        w_min, w_max = np.percentile(w_clean, [10, 90])
        target_ws = np.unique(np.round(np.linspace(w_min, w_max, min(num_same_collections, max(1, int(w_max - w_min) + 1)))))
        z_centers = np.linspace(float(pts_clean[:, 0].min()), float(pts_clean[:, 0].max()), 12)
        z_half = max(36.0, 0.5 * float(field.span_zyx[0]) / max(nz - 1, 1))
        pt_id = 1
        col_i = 1
        seen_zw: set[tuple[int, int]] = set()
        for zi in range(len(z_centers)):
            for wi, tw in enumerate(target_ws):
                if col_i > num_same_collections:
                    break
                key_zw = ((zi * 7 + wi * 3) % len(z_centers), wi)
                if key_zw in seen_zw:
                    continue
                seen_zw.add(key_zw)
                zc = z_centers[key_zw[0]]
                near = np.flatnonzero((np.abs(w_clean - tw) <= 0.18) & (np.abs(pts_clean[:, 0] - zc) <= z_half))
                if len(near) < 6:
                    continue
                ord_idx = near[np.argsort(th_clean[near])]
                th_ord = th_clean[ord_idx]
                # Split across large azimuthal gaps so consecutive points remain densely ordered (|dtheta| <= 0.6 rad << pi)
                split_at = np.flatnonzero(np.diff(th_ord) > 0.6) + 1
                arcs = np.split(ord_idx, split_at)
                best_arc = max(arcs, key=len)
                if len(best_arc) < 5:
                    continue
                if len(best_arc) > 48:
                    sel = np.linspace(0, len(best_arc) - 1, 48, dtype=int)
                    best_arc = best_arc[sel]
                pts_dict = {}
                for k in best_arc:
                    pk = pts_clean[k]
                    pts_dict[str(pt_id)] = {"p": [float(pk[2]), float(pk[1]), float(pk[0])], "wind_a": None}
                    pt_id += 1
                same_cols[str(col_i)] = {
                    "color": [0.0, 0.745, 0.627],
                    "metadata": {"winding_is_absolute": False, "source": "vesuvius-windsync"},
                    "name": f"windsync_same_wrap_{col_i}",
                    "points": pts_dict,
                }
                col_i += 1
            if col_i > num_same_collections:
                break
        # Fallback if tight Z slicing yielded too few collections on tiny synthetic domains
        if col_i == 1:
            for tw in target_ws[:num_same_collections]:
                near = np.flatnonzero(np.abs(w_clean - tw) <= 0.22)
                if len(near) < 5:
                    continue
                ord_idx = near[np.argsort(th_clean[near])]
                if len(ord_idx) > 48:
                    ord_idx = ord_idx[np.linspace(0, len(ord_idx) - 1, 48, dtype=int)]
                pts_dict = {}
                for k in ord_idx:
                    pk = pts_clean[k]
                    pts_dict[str(pt_id)] = {"p": [float(pk[2]), float(pk[1]), float(pk[0])], "wind_a": None}
                    pt_id += 1
                same_cols[str(col_i)] = {
                    "color": [0.0, 0.745, 0.627],
                    "metadata": {"winding_is_absolute": False, "source": "vesuvius-windsync"},
                    "name": f"windsync_same_wrap_{col_i}",
                    "points": pts_dict,
                }
                col_i += 1

    # Query smooth radial spokes from the umbilicus across clean Z planes for exact integer-wrap chains
    rel_cols: dict[str, dict[str, Any]] = {}
    if len(pts_clean):
        z_cand = np.linspace(float(pts_clean[:, 0].min()), float(pts_clean[:, 0].max()), 16)
        ang_cand = np.linspace(-np.pi + 0.1, np.pi - 0.1, 10, endpoint=False)
        r_max = 0.55 * float(max(field.span_zyx[1], field.span_zyx[2]))
        r_steps = np.linspace(max(20.0, r_max * 0.04), r_max, 240)
        col_idx = 1
        pt_id = 1
        for zv in z_cand:
            if col_idx > num_relative_collections:
                break
            uyx = np.asarray(umbilicus_fn(np.array([zv], dtype=np.float64)), dtype=np.float64)[0]
            for ang in ang_cand:
                if col_idx > num_relative_collections:
                    break
                sp_pts = np.stack([
                    np.full_like(r_steps, zv),
                    uyx[0] + r_steps * np.sin(ang),
                    uyx[1] + r_steps * np.cos(ang),
                ], axis=-1)
                w_sp, _, _ = field.evaluate(sp_pts, umbilicus_fn)
                d_sp, _ = field.evaluate_defect(sp_pts)
                ok_sp = np.isfinite(w_sp) & np.isfinite(d_sp) & (d_sp <= def_thresh)
                if ok_sp.sum() < 4:
                    continue
                idx_ok = np.flatnonzero(ok_sp)
                w_ok = w_sp[idx_ok]
                # Keep points closest to integer winding crossings within 0.22 wraps
                w_round = np.round(w_ok)
                good = np.abs(w_ok - w_round) <= 0.22
                idx_ok, w_round, dist_to_int = idx_ok[good], w_round[good], np.abs(w_ok[good] - w_round[good])
                if len(idx_ok) < 4:
                    continue
                best_by_w: dict[int, tuple[float, int]] = {}
                for k_loc, wi_f, dd in zip(idx_ok, w_round, dist_to_int):
                    wi = int(wi_f)
                    if wi not in best_by_w or dd < best_by_w[wi][0]:
                        best_by_w[wi] = (float(dd), int(k_loc))
                if len(best_by_w) < 4:
                    continue
                sorted_ws = sorted(best_by_w.keys())
                if len(sorted_ws) > 40:
                    sel = np.linspace(0, len(sorted_ws) - 1, 40, dtype=int)
                    sorted_ws = [sorted_ws[i] for i in sel]
                base_w = float(sorted_ws[0])
                pts_dict = {}
                for wi in sorted_ws:
                    k_loc = best_by_w[wi][1]
                    pk = sp_pts[k_loc]
                    pts_dict[str(pt_id)] = {"p": [float(pk[2]), float(pk[1]), float(pk[0])], "wind_a": float(wi - base_w)}
                    pt_id += 1
                rel_cols[str(col_idx)] = {
                    "autoFillConstant": 0.0,
                    "autoFillMode": 1,
                    "color": [0.15, 0.45, 0.85],
                    "metadata": {"winding_is_absolute": False, "source": "vesuvius-windsync"},
                    "name": f"windsync_wraps_{col_idx}",
                    "points": pts_dict,
                }
                col_idx += 1

    return same_cols, rel_cols


def solve_winding_field(
    store: WindingStoreData,
    umbilicus_fn: Callable[[np.ndarray | float], np.ndarray],
    cfg: FieldConfig | None = None,
) -> FieldSolveResult:
    """Run Stage 1 (length-weighted Poisson), Stage 2 (Huber refinement), and Stage 3 (defect atlas & store purification)."""
    cfg = cfg or FieldConfig()
    t0 = time.perf_counter()
    geom = _extract_ray_intervals(store, umbilicus_fn)
    s1_field, s1_stats = solve_stage1_poisson(store, umbilicus_fn, cfg, geom=geom)
    s2_field, s2_stats = refine_stage2_huber(s1_field, store, umbilicus_fn, cfg, geom=geom)
    purified, iv_err, flip_mask, s3_stats = purify_store_with_field(store, s2_field, umbilicus_fn, cfg, geom=geom)
    # Keep stage1 residual_defect aligned so stage1 ablation can also be queried cleanly
    s1_field.residual_defect = s2_field.residual_defect
    stats = {
        "total_seconds": float(time.perf_counter() - t0),
        **s1_stats,
        **s2_stats,
        **s3_stats,
    }
    return FieldSolveResult(
        field=s2_field,
        stage1_field=s1_field,
        purified_store=purified,
        interval_residuals=iv_err,
        ray_flip_mask=flip_mask,
        stats=stats,
    )
