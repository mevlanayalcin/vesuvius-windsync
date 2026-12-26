"""Optional PyTorch GPU supervision adapter for continuous WindingField integration into neural spiral fitting."""
from __future__ import annotations

import json
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from vesuvius_windsync.io import load_winding_field_npz


def _load_umbilicus_table(umbilicus_path: str | Path, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    data = json.loads(Path(umbilicus_path).read_text())
    pts = sorted(data["control_points"], key=lambda p: float(p["z"]))
    zs = torch.tensor([float(p["z"]) for p in pts], dtype=torch.float32, device=device)
    yxs = torch.tensor([[float(p["y"]), float(p["x"])] for p in pts], dtype=torch.float32, device=device)
    return zs, yxs


def _interp1d_umbilicus(zs_table: torch.Tensor, yxs_table: torch.Tensor, z_query: torch.Tensor) -> torch.Tensor:
    idx = torch.searchsorted(zs_table, z_query.clamp(zs_table[0], zs_table[-1]))
    i0 = (idx - 1).clamp(min=0, max=len(zs_table) - 2)
    i1 = i0 + 1
    z0 = zs_table[i0]
    z1 = zs_table[i1]
    t = ((z_query - z0) / (z1 - z0).clamp(min=1e-6)).unsqueeze(-1)
    return yxs_table[i0] + t * (yxs_table[i1] - yxs_table[i0])


def _unwrap_two_point_shifted(theta: torch.Tensor, shifted: torch.Tensor, dr_per_winding: torch.Tensor) -> torch.Tensor:
    """Exact two-point unwrap matching ScrollPrize/villa/spiral-fitting unwrap_shifted_radii."""
    theta_diff = theta[:, 1] - theta[:, 0]
    adj = (
        (theta_diff > torch.pi).to(shifted.dtype) - (theta_diff < -torch.pi).to(shifted.dtype)
    ) * dr_per_winding.detach()
    return torch.stack([shifted[:, 0], shifted[:, 1] + adj], dim=-1)


class WindingFieldSupervision:
    """Device-resident trilinear WindingField oracle & pair sampler for Spiral fitting."""

    def __init__(
        self,
        field_path: str | Path,
        umbilicus_path: str | Path,
        device: torch.device | str,
        *,
        z_range: tuple[float, float] | None = None,
        max_defect_quantile: float = 0.85,
        seed: int = 42,
    ) -> None:
        raw = load_winding_field_npz(field_path)
        self.device = torch.device(device)
        self.s_theta = float(raw["s_theta"])
        self.z_range = (float(z_range[0]), float(z_range[1])) if z_range is not None else None
        self.origin_zyx = torch.as_tensor(raw["origin_zyx"], dtype=torch.float32, device=self.device)
        self.span_zyx = torch.as_tensor(raw["span_zyx"], dtype=torch.float32, device=self.device)
        self.w_tilde = torch.from_numpy(np.asarray(raw["w_tilde"], dtype=np.float32))[None, None, ...].to(self.device)
        self.umb_zs, self.umb_yxs = _load_umbilicus_table(umbilicus_path, self.device)
        self._fused_last = None
        self._rng_gen = torch.Generator(device=self.device).manual_seed(seed)

        if raw["metadata"].get("source") == "wsm_fused_zarr":
            # The fused grid supplies support but no ray residuals. Build only
            # eligible points in z-major order, preserving the half-open window.
            valid = np.isfinite(raw["w_tilde"])
            self._fused_last = torch.tensor(valid.shape, device=self.device) - 1
            self._corners = torch.tensor(list(product((0, 1), repeat=3)), device=self.device)
            step = raw["span_zyx"] / np.maximum(np.array(valid.shape) - 1, 1)
            if self.z_range is not None:
                z = raw["origin_zyx"][0] + np.arange(valid.shape[0]) * step[0]
                valid[(z < self.z_range[0]) | (z >= self.z_range[1])] = False
            pts = raw["origin_zyx"] + np.argwhere(valid) * step
            self.valid_points = torch.as_tensor(pts, dtype=torch.float32, device=self.device)
            self._valid_z = self.valid_points[:, 0].contiguous()
            return

        # Precompute low-defect, z-eligible sampling coordinates sorted by Z for fast local/global windows
        nz, ny, nx = raw["w_tilde"].shape
        o = raw["origin_zyx"]
        sp = raw["span_zyx"]
        za = np.linspace(float(o[0]), float(o[0] + sp[0]), nz)
        ya = np.linspace(float(o[1]), float(o[1] + sp[1]), ny)
        xa = np.linspace(float(o[2]), float(o[2] + sp[2]), nx)
        zg, yg, xg = np.meshgrid(za, ya, xa, indexing="ij")
        pts = np.stack([zg, yg, xg], axis=-1).reshape(-1, 3)

        res_def = raw["residual_defect"]
        spacing = raw["metadata"].get("defect_spacing_zyx")
        indices = []
        for axis, coords in enumerate((za, ya, xa)):
            if spacing is not None:
                # Aniso-CG and purification use half-open cells on each axis.
                bins = np.floor((coords - o[axis]) / spacing[axis])
            else:
                bins = np.round((coords - raw["coarse_origin_zyx"][axis]) / raw["coarse_spacing"])
            indices.append(np.clip(bins.astype(int), 0, res_def.shape[axis] - 1))
        pt_def = res_def[np.ix_(*indices)].ravel()
        finite_def = pt_def[np.isfinite(pt_def)]
        thresh = float(np.quantile(finite_def, max_defect_quantile)) if len(finite_def) else np.inf
        mask = np.isfinite(raw["w_tilde"].ravel()) & np.isfinite(pt_def) & (pt_def <= thresh)
        if z_range is not None:
            mask &= (pts[:, 0] >= float(z_range[0])) & (pts[:, 0] < float(z_range[1]))

        valid_pts = pts[mask]
        if not len(valid_pts) and spacing is None:
            valid_pts = pts[np.isfinite(raw["w_tilde"].ravel())]
        if len(valid_pts):
            order = np.argsort(valid_pts[:, 0], kind="mergesort")
            valid_pts = valid_pts[order]
        self.valid_points = torch.from_numpy(valid_pts.astype(np.float32)).to(self.device)
        self._valid_z = self.valid_points[:, 0].contiguous()

    def _sample_w_tilde(self, pts_zyx: torch.Tensor) -> torch.Tensor:
        if self._fused_last is not None:
            # Work in native coordinates. Normalized float32 grid_sample
            # coordinates can leak across a hole even at an exact vertex.
            last = self._fused_last
            delta = pts_zyx - self.origin_zyx
            inside = ((delta >= 0) & (delta <= self.span_zyx)).all(dim=1)
            idx = delta * last / self.span_zyx.clamp(min=1e-6)
            idx = torch.where(inside[:, None], idx, 0.)
            lo = idx.floor().long()
            frac = idx - lo
            vertices = torch.minimum(lo[:, None] + self._corners, last)
            w = torch.where(self._corners.bool(), frac[:, None], 1 - frac[:, None]).prod(dim=-1)
            z, y, x = vertices.unbind(-1)
            values = self.w_tilde[0, 0, z, y, x]
            wt = torch.where(w > 0, w * values, 0.).sum(dim=1)
            return torch.where(inside, wt, torch.nan)
        z_n = 2.0 * (pts_zyx[:, 0] - self.origin_zyx[0]) / self.span_zyx[0].clamp(min=1e-6) - 1.0
        y_n = 2.0 * (pts_zyx[:, 1] - self.origin_zyx[1]) / self.span_zyx[1].clamp(min=1e-6) - 1.0
        x_n = 2.0 * (pts_zyx[:, 2] - self.origin_zyx[2]) / self.span_zyx[2].clamp(min=1e-6) - 1.0
        grid = torch.stack([x_n, y_n, z_n], dim=-1).view(1, 1, 1, -1, 3)
        return F.grid_sample(self.w_tilde, grid, mode="bilinear", padding_mode="border", align_corners=True).view(-1)

    @torch.no_grad()
    def predict_relative(self, p1_zyx: torch.Tensor, p2_zyx: torch.Tensor) -> torch.Tensor:
        """Predict branch-cut-free winding difference W(p2) - W(p1) between 3D points on device."""
        wt1 = self._sample_w_tilde(p1_zyx)
        wt2 = self._sample_w_tilde(p2_zyx)
        u1 = _interp1d_umbilicus(self.umb_zs, self.umb_yxs, p1_zyx[:, 0])
        u2 = _interp1d_umbilicus(self.umb_zs, self.umb_yxs, p2_zyx[:, 0])
        th1 = torch.atan2(p1_zyx[:, 1] - u1[:, 0], p1_zyx[:, 2] - u1[:, 1])
        th2 = torch.atan2(p2_zyx[:, 1] - u2[:, 0], p2_zyx[:, 2] - u2[:, 1])
        dth = torch.atan2(torch.sin(th2 - th1), torch.cos(th2 - th1))
        return (wt2 - wt1) + self.s_theta * (dth / (2.0 * torch.pi))

    @torch.no_grad()
    def sample_pairs(
        self,
        count: int,
        *,
        min_abs_dw: float = 0.0,
        max_abs_dw: float | None = None,
        max_abs_dtheta: float = 1.8,
        max_dz: float | None = None,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        """Sample valid low-defect 3D pairs safely away from the antipodal pi branch-cut."""
        n = len(self.valid_points)
        if n < 2 or count <= 0:
            return {
                "points": self.valid_points.new_empty((0, 2, 3)),
                "target": self.valid_points.new_empty((0,)),
            }
        gen = generator if (generator is not None and generator.device == self.device) else self._rng_gen
        over = max(int(count * 2), count + 128)
        idx1 = torch.randint(0, n, (over,), device=self.device, generator=gen)
        p1 = self.valid_points[idx1]
        if max_dz is None:
            idx2 = torch.randint(0, n, (over,), device=self.device, generator=gen)
        else:
            lo = torch.searchsorted(self._valid_z, p1[:, 0] - float(max_dz))
            hi = torch.searchsorted(self._valid_z, p1[:, 0] + float(max_dz), right=True)
            span = (hi - lo).clamp(min=1)
            u = torch.rand((over,), device=self.device, generator=gen)
            idx2 = (lo + (u * span.to(u.dtype)).long()).clamp(min=0, max=n - 1)
        p2 = self.valid_points[idx2]
        u1 = _interp1d_umbilicus(self.umb_zs, self.umb_yxs, p1[:, 0])
        u2 = _interp1d_umbilicus(self.umb_zs, self.umb_yxs, p2[:, 0])
        th1 = torch.atan2(p1[:, 1] - u1[:, 0], p1[:, 2] - u1[:, 1])
        th2 = torch.atan2(p2[:, 1] - u2[:, 0], p2[:, 2] - u2[:, 1])
        dth = torch.atan2(torch.sin(th2 - th1), torch.cos(th2 - th1))
        dw = self.predict_relative(p1, p2)
        keep = torch.isfinite(dw) & (dw.abs() >= min_abs_dw) & (dth.abs() <= max_abs_dtheta) & (idx1 != idx2)
        if max_abs_dw is not None:
            keep &= dw.abs() <= float(max_abs_dw)
        p1, p2, dw = p1[keep][:count], p2[keep][:count], dw[keep][:count]
        return {"points": torch.stack([p1, p2], dim=1), "target": dw}

    def _pair_residuals(
        self,
        slice_to_spiral_transform: Any,
        dr_per_winding: torch.Tensor,
        pts: torch.Tensor,
        target: torch.Tensor,
        *,
        shell_pair_valid: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        spiral = slice_to_spiral_transform(pts.reshape(-1, 3)).reshape(-1, 2, 3)
        rel_yx = spiral[..., 1:]
        safe_x = torch.where(rel_yx[..., 1].abs() < 1e-10, torch.full_like(rel_yx[..., 1], 1e-10), rel_yx[..., 1])
        theta = torch.atan2(rel_yx[..., 0], safe_x) % (2.0 * torch.pi)
        radius = torch.linalg.norm(rel_yx, dim=-1)
        shifted = (radius - theta / (2.0 * torch.pi) * dr_per_winding).clamp(min=0.0)
        unwrapped = _unwrap_two_point_shifted(theta, shifted, dr_per_winding)
        pred = (unwrapped[:, 1] - unwrapped[:, 0]) / dr_per_winding
        valid = torch.isfinite(pts).all(dim=(-2, -1)) & torch.isfinite(spiral).all(dim=(-2, -1)) & torch.isfinite(pred)
        if self.z_range is not None:
            valid &= ((pts[..., 0] >= self.z_range[0]) & (pts[..., 0] < self.z_range[1])).all(dim=-1)
        if shell_pair_valid is not None:
            valid &= shell_pair_valid
        residual = pred - target
        safe_residual = torch.where(valid, residual, torch.zeros_like(residual))
        return safe_residual, valid

    def pair_huber_loss(
        self,
        slice_to_spiral_transform: Any,
        dr_per_winding: torch.Tensor,
        count: int,
        *,
        huber_delta: float = 0.5,
    ) -> torch.Tensor:
        """Compute Huber supervision loss aligning fitted spiral map to continuous 3D WindingField."""
        batch = self.sample_pairs(count)
        if len(batch["target"]) == 0:
            return dr_per_winding.new_zeros(())
        safe_residual, valid = self._pair_residuals(
            slice_to_spiral_transform, dr_per_winding, batch["points"], batch["target"]
        )
        per_pair = F.huber_loss(safe_residual, torch.zeros_like(safe_residual), reduction="none", delta=huber_delta)
        valid_f = valid.to(per_pair.dtype)
        return (per_pair * valid_f).sum() / valid_f.sum().clamp(min=1)

    def pair_huber_loss_with_shell(
        self,
        slice_to_spiral_transform: Any,
        dr_per_winding: torch.Tensor,
        shell_map: Any,
        *,
        local_count: int = 24000,
        global_count: int = 24000,
        local_max_dz: float = 500.0,
        global_max_dz: float = 4000.0,
        local_max_dw: float = 35.0,
        global_max_dw: float = 60.0,
        max_abs_dtheta: float = 1.8,
        huber_delta: float = 0.5,
        with_metrics: bool = False,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Shell-filtered local cross-ray + global 3D WindingField Huber supervision loss."""
        local_batch = self.sample_pairs(
            local_count,
            min_abs_dw=0.0,
            max_abs_dw=local_max_dw,
            max_abs_dtheta=max_abs_dtheta,
            max_dz=local_max_dz,
            generator=generator,
        )
        global_batch = self.sample_pairs(
            global_count,
            min_abs_dw=0.0,
            max_abs_dw=global_max_dw,
            max_abs_dtheta=max_abs_dtheta,
            max_dz=global_max_dz,
            generator=generator,
        )
        pts = torch.cat([local_batch["points"], global_batch["points"]], dim=0)
        targets = torch.cat([local_batch["target"], global_batch["target"]], dim=0)
        if len(targets) == 0:
            return dr_per_winding.new_zeros(()), {}

        shell_radius, sample_radius, _shell_confidence, shell_valid = shell_map.lookup(pts)
        shell_pair_valid = (shell_valid & (sample_radius <= shell_radius)).all(dim=-1)
        safe_residual, valid = self._pair_residuals(
            slice_to_spiral_transform, dr_per_winding, pts, targets, shell_pair_valid=shell_pair_valid
        )
        per_pair = F.huber_loss(safe_residual, torch.zeros_like(safe_residual), reduction="none", delta=huber_delta)
        valid_f = valid.to(per_pair.dtype)
        loss = (per_pair * valid_f).sum() / valid_f.sum().clamp(min=1)

        metrics: dict[str, float] = {}
        if with_metrics and len(valid):
            values = safe_residual.detach().abs()[valid]
            metrics["windsync_field_valid_fraction"] = float(valid.float().mean().item())
            if len(values):
                q50, q95 = torch.quantile(values.float(), torch.tensor([0.5, 0.95], device=values.device))
                metrics.update({
                    "windsync_field_residual_abs_mean": float(values.float().mean().item()),
                    "windsync_field_residual_abs_p50": float(q50.item()),
                    "windsync_field_residual_abs_p95": float(q95.item()),
                })
        return loss, metrics
