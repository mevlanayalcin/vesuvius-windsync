"""Pure-PyTorch `scrollprize/winding_surface_model_v3` (Atlas v14) -> WindSync v4 bridge.

Strictly additive optional bridge module: default v3/v4 solver codepaths remain untouched
unless WSM v3 bridge functions or ``--wsm-normals-npz`` / ``--force-aniso-cg`` are explicitly
invoked.  The module provides

* :class:`WSMv3Model` / :func:`load_wsm_v3` -- the exact Atlas v14 inference architecture, loading
  ``winding_surface_model_v3.pt`` ``ema_model`` with ``strict=True`` and zero Triton / ``dinovol_2``
  / ``vc_reader`` dependencies;
* :func:`eigendecomp_q_3x3_torch` / :func:`eigendecomp_q_3x3_numpy` -- closed-form Cardano
  eigendecomposition of the 5-channel traceless ``Q`` tensor into ``(n_zyx, aniso)``;
* :class:`WSMRayConfig` / :func:`orient_tile_phase_outward` / :func:`extract_rays_from_tile` /
  :func:`merge_winding_stores` -- per-tile multi-directional ray extraction into the canonical
  :class:`~vesuvius_windsync.io.WindingStoreData` schema;
* :class:`WSMNormalAccumulator` -- sign-invariant coarse-grid ``Q`` binning onto the exact
  ``origin + (i + 0.5) * span / n`` cell centres used by ``solve_winding_field_v4``;
* :func:`run_wsm_v3_bridge_on_zarr` -- single-pass tiled Zarr driver returning both the ray store
  and the ``(wsm_nrm, wsm_coh)`` normal/coherence pair.

Coordinate convention: everything is ``zyx`` and, inside a tile, in tile-local voxel coordinates
unless a function name says otherwise.  ``coord_scale`` converts tile voxels to the target store
coordinates (``1.0`` when WSM runs on L0 ``9.36 um``, ``4.0`` when WSM runs on L2 ``9.6 um`` and the
store lives on L0 ``2.4 um``).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Callable, Iterable, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from vesuvius_windsync.aniso_v4 import AnisoV4Config, solve_winding_field_v4
from vesuvius_windsync.field import FieldConfig, FieldSolveResult
from vesuvius_windsync.io import WindingStoreData

WSM_NORMALS_VERSION = 1
_WSM_SKIP_KEYS = frozenset(
    {
        "backbone.mask_token",
        "backbone.local_cls_norm.weight",
        "backbone.local_cls_norm.bias",
    }
)
_RAY_CHUNK = 2048
_SAMPLE_CHUNK = 1 << 20


# ---------------------------------------------------------------------------
# Pure-PyTorch Atlas v14 architecture
# ---------------------------------------------------------------------------


class _LayerNormNd(nn.Module):
    """Channel-first LayerNorm (matches the checkpoint's ``weight``/``bias`` of length ``C``)."""

    def __init__(self, c: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(c))
        self.bias = nn.Parameter(torch.zeros(c))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(
            x.movedim(1, -1), (self.weight.shape[0],), self.weight, self.bias, self.eps
        ).movedim(-1, 1)


class _ConvNorm(nn.Module):
    def __init__(self, ci: int, co: int, kernel: int = 3, stride: int = 1, bias: bool = False, act: bool = True):
        super().__init__()
        pad = kernel // 2
        self.conv = nn.Conv3d(ci, co, kernel, stride=stride, padding=pad, bias=bias)
        self.norm = _LayerNormNd(co)
        self.act = act

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.norm(self.conv(x))
        return F.relu(y, inplace=True) if self.act else y


class _BasicBlock(nn.Module):
    def __init__(self, ci: int, co: int, stride: int = 1):
        super().__init__()
        self.conv1 = _ConvNorm(ci, co, 3, stride=stride, bias=False, act=True)
        self.conv2 = _ConvNorm(co, co, 3, stride=1, bias=False, act=False)
        if stride != 1 or ci != co:
            self.skip = nn.Sequential(nn.AvgPool3d(stride, stride), _ConvNorm(ci, co, 1, 1, False, False))
        else:
            self.skip = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.conv2(self.conv1(x)) + self.skip(x), inplace=True)


class _Stem(nn.Module):
    def __init__(self):
        super().__init__()
        self.convs = nn.ModuleList([_ConvNorm(1, 32, 3, stride=1, bias=True, act=True)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.convs[0](x)


class _Stage(nn.Module):
    def __init__(self, ci: int, co: int, depth: int, stride: int):
        super().__init__()
        self.blocks = nn.ModuleList(
            [_BasicBlock(ci if i == 0 else co, co, stride if i == 0 else 1) for i in range(depth)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for b in self.blocks:
            x = b(x)
        return x


class _DownProjection(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = _Stem()
        self.stages = nn.ModuleList(
            [
                _Stage(32, 32, 1, 1),
                _Stage(32, 64, 2, 2),
                _Stage(64, 128, 2, 2),
                _Stage(128, 256, 1, 2),
            ]
        )
        self.final_proj = nn.Conv3d(256, 480, 1, bias=True)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        x = self.stem(x)
        skips = []
        for s in self.stages:
            x = s(x)
            skips.append(x)
        return self.final_proj(x), skips[:3]


class _CompassRoPE(nn.Module):
    def __init__(self, head_dim: int = 48, num_heads: int = 10):
        super().__init__()
        pairs = head_dim // 2
        # Every value here is overwritten by ``load_wsm_v3``; zero-initialising them keeps a freshly
        # constructed (checkpoint-free) model finite instead of exposing uninitialised memory.
        self.register_buffer("periods", torch.zeros(pairs, dtype=torch.float32))
        self.radii = nn.Parameter(torch.zeros(num_heads, pairs, dtype=torch.float32))
        self.angles = nn.Parameter(torch.zeros(num_heads, pairs, 2, dtype=torch.float32))
        idx = torch.arange(pairs, dtype=torch.float32)
        ph = (2.0 * math.pi / pairs) * idx[:, None] * idx[None, :]
        self.register_buffer("_hartley", (ph.cos() + ph.sin()) / math.sqrt(pairs), persistent=False)
        self._cache: dict[
            tuple[tuple[int, int, int], torch.device],
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        ] = {}

    def _load_from_state_dict(self, *args: Any, **kwargs: Any) -> None:
        self._cache.clear()
        super()._load_from_state_dict(*args, **kwargs)

    def forward(self, shape: tuple[int, int, int]) -> tuple[torch.Tensor, torch.Tensor]:
        dev = self.radii.device
        key = (shape, dev)
        hit = self._cache.get(key)
        r_snap = self.radii.detach()
        a_snap = self.angles.detach()
        if hit is not None:
            sin_t, cos_t, r_prev, a_prev = hit
            if torch.equal(r_prev, r_snap) and torch.equal(a_prev, a_snap):
                return sin_t, cos_t
        if len(self._cache) > 8:
            self._cache.clear()
        # RoPE trig tables are built explicitly on CPU FP32 (independent of default device).
        axes = [torch.arange(0.5, s, dtype=torch.float32, device="cpu") / s for s in shape]
        coords = 2.0 * torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(-1, 3) - 1.0
        az = a_snap.cpu().float()[..., 0]
        pol = a_snap.cpu().float()[..., 1]
        radii = r_snap.cpu().float()
        hartley = self._hartley.detach().cpu().float()
        sp = pol.sin()
        dirs = torch.stack((sp * az.cos(), sp * az.sin(), pol.cos()), dim=-1)
        freq = hartley @ (radii[..., None] * dirs)
        phases = (2.0 * math.pi * torch.einsum("td,hpd->htp", coords, freq)).tile(2)
        sin_out, cos_out = phases.sin().to(dev), phases.cos().to(dev)
        self._cache[key] = (sin_out, cos_out, r_snap.clone(), a_snap.clone())
        return sin_out, cos_out


def _apply_rope(x: torch.Tensor, sin: torch.Tensor, cos: torch.Tensor, prefix: int = 5) -> torch.Tensor:
    body = x[:, :, prefix:].float()
    a, b = body.chunk(2, dim=-1)
    rot = torch.cat((-b, a), dim=-1)
    spun = (body * cos + rot * sin).to(x.dtype)
    return torch.cat((x[:, :, :prefix], spun), dim=2)


class _Attention(nn.Module):
    def __init__(self, dim: int = 480, heads: int = 10):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
        self.proj = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor, sin: torch.Tensor, cos: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        q = _apply_rope(self.q_norm(q).type_as(v), sin, cos)
        k = _apply_rope(self.k_norm(k).type_as(v), sin, cos)
        y = F.scaled_dot_product_attention(q, k, v)
        return self.proj(y.transpose(1, 2).reshape(b, n, c))


class _SwiGLU(nn.Module):
    def __init__(self, dim: int = 480, hidden: int = 3456):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden * 2, bias=True)
        self.fc2 = nn.Linear(hidden, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g, h = self.fc1(x).chunk(2, dim=-1)
        return self.fc2(F.silu(g) * h)


class _ViTBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(480)
        self.attn = _Attention(480, 10)
        self.rope_embed = _CompassRoPE(48, 10)
        self.gamma_1 = nn.Parameter(torch.ones(480))
        self.norm2 = nn.LayerNorm(480)
        self.mlp = _SwiGLU(480, 3456)
        self.gamma_2 = nn.Parameter(torch.ones(480))

    def forward(self, x: torch.Tensor, shape: tuple[int, int, int]) -> torch.Tensor:
        sin, cos = self.rope_embed(shape)
        x = x + self.gamma_1 * self.attn(self.norm1(x), sin, cos)
        return x + self.gamma_2 * self.mlp(self.norm2(x))


class _Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.cls_token = nn.Parameter(torch.zeros(1, 1, 480))
        self.reg_token = nn.Parameter(torch.zeros(1, 4, 480))
        self.down_projection = _DownProjection()
        self.blocks = nn.ModuleList([_ViTBlock() for _ in range(10)])
        self.norm = nn.LayerNorm(480)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        tok, skips = self.down_projection(x)
        b, c, d, h, w = tok.shape
        seq = tok.flatten(2).transpose(1, 2)
        prefix = torch.cat((self.cls_token, self.reg_token), dim=1).expand(b, -1, -1).to(seq.dtype)
        seq = torch.cat((prefix, seq), dim=1)
        shape = (d, h, w)
        for blk in self.blocks:
            seq = blk(seq, shape)
        patches = self.norm(seq[:, 5:]).transpose(1, 2).reshape(b, c, d, h, w)
        return patches, skips


class _ResBlock(nn.Module):
    def __init__(self, ci: int, co: int):
        super().__init__()
        self.first = nn.Conv3d(ci, co, 3, padding=1, bias=False)
        self.norm_first = nn.GroupNorm(8, co)
        self.second = nn.Conv3d(co, co, 3, padding=1, bias=False)
        self.norm_second = nn.GroupNorm(8, co)
        self.skip = nn.Conv3d(ci, co, 1, bias=False) if ci != co else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.silu(self.norm_first(self.first(x)))
        return F.silu(self.norm_second(self.second(y)) + self.skip(x))


def _proj1x1(ci: int, co: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv3d(ci, co, 1, bias=False), nn.GroupNorm(8, co), nn.SiLU())


def _tri_up(x: torch.Tensor, size: tuple[int, int, int]) -> torch.Tensor:
    return F.interpolate(x, size=size, mode="trilinear", align_corners=False)


class _CleanTrilinearDecoder(nn.Module):
    def __init__(self, widths: tuple[int, int, int, int] = (256, 128, 64, 32)):
        super().__init__()
        c3, c2, c1, c0 = widths
        self.tokens_proj = _proj1x1(480, c3)
        self.bottom1 = _ResBlock(c3, c3)
        self.bottom2 = _ResBlock(c3, c3)
        self.proj_24 = _proj1x1(c3, c2)
        self.skip2_proj = _proj1x1(128, c2)
        self.block_48 = _ResBlock(2 * c2, c2)
        self.proj_48 = _proj1x1(c2, c1)
        self.skip1_proj = _proj1x1(64, c1)
        self.block_96 = _ResBlock(2 * c1, c1)
        self.proj_96 = _proj1x1(c1, c0)
        self.skip0_proj = _proj1x1(33, c0)
        self.block_192 = _ResBlock(2 * c0, c0)

    def forward(self, ct_std: torch.Tensor, tokens: torch.Tensor, skips: list[torch.Tensor]):
        _, _, d, h, w = ct_std.shape
        y24 = self.bottom2(self.bottom1(self.tokens_proj(tokens)))
        y48 = self.block_48(
            torch.cat((_tri_up(self.proj_24(y24), (d // 4, h // 4, w // 4)), self.skip2_proj(skips[2])), dim=1)
        )
        y96 = self.block_96(
            torch.cat((_tri_up(self.proj_48(y48), (d // 2, h // 2, w // 2)), self.skip1_proj(skips[1])), dim=1)
        )
        s0 = self.skip0_proj(torch.cat((skips[0], ct_std.to(skips[0].dtype)), dim=1))
        feat = self.block_192(torch.cat((_tri_up(self.proj_96(y96), (d, h, w)), s0), dim=1))
        return y24, y48, y96, feat


def _spline_samples(knots: torch.Tensor) -> torch.Tensor:
    for dim in (-3, -2, -1):
        n = knots.shape[dim]
        lo = torch.cat((knots.narrow(dim, 0, 1), knots.narrow(dim, 0, n - 1)), dim=dim)
        hi = torch.cat((knots.narrow(dim, 1, n - 1), knots.narrow(dim, n - 1, 1)), dim=dim)
        knots = (lo + 4.0 * knots + hi) / 6.0
    return knots


class _PooledPhasorHead(nn.Module):
    def __init__(self, channels: int = 32, grid: int = 16, k_ev: int = 12, width: int = 48, max_turns: float = 0.55):
        super().__init__()
        if int(grid) < 2 or (int(grid) % 2) != 0:
            raise ValueError(f"_PooledPhasorHead requires an even grid >= 2, got {grid!r}")
        self.grid = int(grid)
        self.k_ev = k_ev
        self.max_turns = max_turns
        self.ev_proj = nn.Conv3d(channels, k_ev, 1, bias=True)
        in_ch = 12 + 3 * k_ev + 8
        self.e0 = _ResBlock(in_ch, width)
        self.e1 = _ResBlock(width, width * 2)
        self.u0 = _ResBlock(width * 2 + width, width)
        self.out_proj = nn.Conv3d(width, 1, 1)

    def forward(
        self,
        feat: torch.Tensor,
        ct_std: torch.Tensor,
        ct_raw: torch.Tensor,
        base_192: torch.Tensor,
        base_96: torch.Tensor,
        bp: torch.Tensor,
    ) -> torch.Tensor:
        _, _, d, h, w = base_192.shape
        g = self.grid
        if d < g or h < g or w < g or (d % g) != 0 or (h % g) != 0 or (w % g) != 0:
            raise ValueError(
                f"_PooledPhasorHead(grid={g}) requires spatial dims (D, H, W) divisible by {g}, "
                f"got {(d, h, w)}"
            )
        sz, sy, sx = d // g, h // g, w // g
        pool_k = (sz, sy, sx)
        step_cells = max(1, g // 4)
        ct_fg = ct_raw[:, None] if ct_raw.ndim == 4 else ct_raw
        re_b_c, im_b_c, m_b_c, fg_c, re_k_c, im_k_c = [], [], [], [], [], []
        for cell0 in range(0, g, step_cells):
            c_cells = min(step_cells, g - cell0)
            z0, z1 = cell0 * sz, (cell0 + c_cells) * sz
            bp_c = bp[:, :, z0:z1].float()
            ct_c = ct_std[:, :, z0:z1].float()
            ang = math.tau * base_192[:, :, z0:z1].float()
            ca, sa = ang.cos(), ang.sin()
            ev_b = torch.cat(((bp_c - 0.5).clamp_min(0.0).square(), bp_c, ct_c, torch.ones_like(bp_c)), dim=1)
            re_b_c.append(F.avg_pool3d(ev_b * ca, pool_k, pool_k))
            im_b_c.append(F.avg_pool3d(ev_b * sa, pool_k, pool_k))
            m_b_c.append(F.avg_pool3d(ev_b, pool_k, pool_k))
            fg_c.append(F.avg_pool3d((ct_fg[:, :, z0:z1] > 0).float(), pool_k, pool_k))
            ev_k = self.ev_proj(feat[:, :, z0:z1].float())
            re_k_c.append(F.avg_pool3d(ev_k * ca, pool_k, pool_k))
            im_k_c.append(F.avg_pool3d(ev_k * sa, pool_k, pool_k))

        re_b = torch.cat(re_b_c, dim=2)
        im_b = torch.cat(im_b_c, dim=2)
        m_b = torch.cat(m_b_c, dim=2)
        fg = torch.cat(fg_c, dim=2)
        re_k = torch.cat(re_k_c, dim=2)
        im_k = torch.cat(im_k_c, dim=2)

        bg = F.interpolate(base_96.float(), size=(g, g, g), mode="area")
        grad_g = torch.cat(torch.gradient(bg, dim=(2, 3, 4)), dim=1) * (float(g) / 24.0)
        mag_b = (re_b.square() + im_b.square() + 1e-6).sqrt()
        mag_k = (re_k.square() + im_k.square() + 1e-6).sqrt()
        x = torch.cat(
            (re_b / (mag_b + 0.05), im_b / (mag_b + 0.05), mag_b, re_k / (mag_k + 0.05), im_k / (mag_k + 0.05), mag_k, m_b, grad_g, fg),
            dim=1,
        )
        h0 = self.e0(x)
        h1 = self.e1(F.avg_pool3d(h0, 2))
        h1 = h1 + h1.mean(dim=(2, 3, 4), keepdim=True)
        u0 = self.u0(torch.cat((_tri_up(h1, h0.shape[2:]), h0), dim=1))
        knots = self.max_turns * torch.tanh(self.out_proj(u0))
        return _tri_up(_spline_samples(knots), (d // 2, h // 2, w // 2))


class WSMv3Model(nn.Module):
    """Exact pure-PyTorch inference architecture for ``scrollprize/winding_surface_model_v3``."""

    def __init__(self, pooled_phasor_grid: int = 16, pooled_phasor_max_turns: float = 0.55):
        super().__init__()
        self.backbone = _Backbone()
        self.decoder = _CleanTrilinearDecoder()
        self.heads = nn.ModuleDict(
            {
                "band": nn.Conv3d(32, 1, 1),
                "Q": nn.Sequential(
                    nn.Conv3d(32, 32, 3, padding=1, bias=False),
                    nn.GroupNorm(8, 32),
                    nn.SiLU(),
                    nn.Conv3d(32, 5, 1),
                ),
                "phi_24": nn.Conv3d(256, 1, 1, bias=False),
                "delta_phi_48": nn.Conv3d(128, 1, 1, bias=False),
                "delta_phi_96": nn.Conv3d(64, 1, 1, bias=False),
                "phasor": _PooledPhasorHead(32, grid=pooled_phasor_grid, max_turns=pooled_phasor_max_turns),
            }
        )

    @torch.no_grad()
    def forward(self, ct_raw: torch.Tensor) -> dict[str, torch.Tensor]:
        x = normalize_zscore_nonzero(ct_raw)
        _, _, d, h, w = x.shape
        req_div = math.lcm(8, int(self.heads["phasor"].grid))
        if any(dim < req_div or (dim % req_div) != 0 for dim in (d, h, w)):
            raise ValueError(
                f"WSMv3Model requires spatial dims divisible by lcm(8, {self.heads['phasor'].grid})={req_div}, "
                f"got {(d, h, w)}"
            )
        tokens, skips = self.backbone(x)
        y24, y48, y96, feat = self.decoder(x, tokens, skips)
        band = self.heads["band"](feat).float()
        Q = self.heads["Q"](feat).float()
        phi_24 = self.heads["phi_24"](y24.float())
        phi_48 = _tri_up(phi_24, (d // 4, h // 4, w // 4)) + self.heads["delta_phi_48"](y48.float())
        phi_96_raw = _tri_up(phi_48, (d // 2, h // 2, w // 2)) + self.heads["delta_phi_96"](y96.float())
        phi_96 = phi_96_raw - phi_96_raw.mean(dim=(2, 3, 4), keepdim=True)
        bp = band.sigmoid()
        # Ridge-weighted circular alignment, identical to training/eval.
        w_b = (bp - 0.5).clamp_min(0.0).square()
        phi_up = _tri_up(phi_96, (d, h, w))
        ang = math.tau * phi_up
        ws = w_b.sum(dim=(2, 3, 4), keepdim=True)
        sm = (w_b * ang.sin()).sum(dim=(2, 3, 4), keepdim=True)
        cm = (w_b * ang.cos()).sum(dim=(2, 3, 4), keepdim=True)
        c_cube = torch.where(ws > 1e-4, torch.atan2(sm, cm) / math.tau, torch.zeros_like(sm))
        base_192 = phi_up - c_cube
        base_96 = phi_96 - c_cube
        delta_96 = self.heads["phasor"](feat, x, ct_raw.float(), base_192, base_96, bp)
        phi_192 = base_192 + _tri_up(delta_96, (d, h, w))
        return {"band_p": bp, "Q": Q, "phi_192": phi_192, "feat": feat.float()}


def normalize_zscore_nonzero(ct: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Exact ``vc_reader.transforms.Normalize('zscore', nonzero=True)`` match.

    Per-batch-element z-score over ``ct != 0`` voxels; zero voxels stay exactly ``0.0``.
    """
    x = ct[:, None].float() if ct.ndim == 4 else ct.float()
    out = torch.zeros_like(x)
    for b in range(x.shape[0]):
        xb = x[b]
        nz = xb != 0
        if nz.any():
            vals = xb[nz]
            mu = vals.mean()
            sd = vals.std(unbiased=False).clamp_min(eps)
            out[b] = torch.where(nz, (xb - mu) / sd, torch.zeros_like(xb))
    return out


def _clean_state_dict(raw_sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    clean_sd: dict[str, torch.Tensor] = {}
    for k, v in raw_sd.items():
        kc = k.replace("_orig_mod.", "").replace("module.", "")
        if ".all_modules." in kc or kc in _WSM_SKIP_KEYS:
            continue
        clean_sd[kc] = v.detach().float().contiguous()
    return clean_sd


def _resolve_wsm_device(device: str | torch.device) -> torch.device:
    if isinstance(device, torch.device):
        return device
    key = str(device).strip().lower()
    if key == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(key)


def load_wsm_v3(
    ckpt_path: str | Path,
    device: str | torch.device = "auto",
    *,
    weights_only: bool = True,
) -> tuple[WSMv3Model, dict[str, Any]]:
    """Load ``ema_model`` from ``winding_surface_model_v3.pt`` with ``strict=True``.

    Uses restricted PyTorch deserialization (``weights_only=True``) by default to avoid
    arbitrary pickle execution on untrusted checkpoints.  Pass ``weights_only=False`` only
    for explicitly trusted checkpoints that embed non-tensor Python metadata objects.
    """

    if not isinstance(weights_only, bool):
        raise TypeError(f"weights_only must be a bool (True or False), got {type(weights_only).__name__}")
    try:
        ck = torch.load(Path(ckpt_path), map_location="cpu", weights_only=weights_only)
    except Exception as exc:
        if weights_only:
            raise RuntimeError(
                f"Restricted checkpoint load (weights_only=True) failed for {ckpt_path}: {exc}. "
                "If this checkpoint comes from a trusted source and stores non-tensor Python objects, "
                "re-call load_wsm_v3(..., weights_only=False) explicitly."
            ) from exc
        raise
    cfg = ck.get("cfg", {}) or {}
    model = WSMv3Model(
        pooled_phasor_grid=int(cfg.get("pooled_phasor_grid", 16)),
        pooled_phasor_max_turns=float(cfg.get("pooled_phasor_max_turns", 0.55)),
    )
    raw_sd = ck.get("ema_model")
    source = "ema_model"
    if raw_sd is None:
        raw_sd = ck.get("model")
        source = "model"
    if raw_sd is None:
        raise KeyError(f"checkpoint {ckpt_path} contains neither 'ema_model' nor 'model'")
    clean_sd = _clean_state_dict(raw_sd)
    model.load_state_dict(clean_sd, strict=True)
    dev = _resolve_wsm_device(device)
    model.eval().to(dev)
    val = ck.get("val", {}) or {}
    meta = {
        "source": source,
        "step": int(ck.get("step", -1)),
        "ct_norm": str(cfg.get("ct_norm", "zscore_nonzero")),
        "loaded_tensors": len(clean_sd),
        "device": str(dev),
        "val_extract_recall": float(val.get("extract_recall", float("nan"))),
        "val_wrap_count_exact_acc": float(val.get("wrap_count_exact_acc", float("nan"))),
    }
    return model, meta


# ---------------------------------------------------------------------------
# Closed-form Cardano eigendecomposition of the traceless 5-channel Q tensor
# ---------------------------------------------------------------------------

def _exact_near_repeated_q_eigen(
    q_zz: float | Fraction,
    q_yy: float | Fraction,
    q_zy: float | Fraction,
    q_zx: float | Fraction,
    q_yx: float | Fraction,
    b00: float,
    b11: float,
    b22: float,
    b01: float,
    b02: float,
    b12: float,
    lam3: float,
    *,
    weight: float | Fraction | None = None,
) -> tuple[tuple[float, float, float], float]:
    """Exact high-precision gap & principal eigenvector recovery when ``mu1 ~= mu2 > mu3``."""

    r0 = (b00 - lam3, b01, b02)
    r1 = (b01, b11 - lam3, b12)
    r2 = (b02, b12, b22 - lam3)

    def _cross3_f(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
        return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])

    cands = (_cross3_f(r0, r1), _cross3_f(r0, r2), _cross3_f(r1, r2))
    v3_f = max(cands, key=lambda c: c[0] * c[0] + c[1] * c[1] + c[2] * c[2])
    v3_n = math.sqrt(v3_f[0] * v3_f[0] + v3_f[1] * v3_f[1] + v3_f[2] * v3_f[2])
    if v3_n <= 0.0:
        v3_f = (0.0, 0.0, 1.0)
    else:
        v3_f = (v3_f[0] / v3_n, v3_f[1] / v3_n, v3_f[2] / v3_n)

    Q00 = q_zz if isinstance(q_zz, Fraction) else Fraction(q_zz)
    Q11 = q_yy if isinstance(q_yy, Fraction) else Fraction(q_yy)
    Q22 = -(Q00 + Q11)
    Q01 = q_zy if isinstance(q_zy, Fraction) else Fraction(q_zy)
    Q02 = q_zx if isinstance(q_zx, Fraction) else Fraction(q_zx)
    Q12 = q_yx if isinstance(q_yx, Fraction) else Fraction(q_yx)
    # Exact cubic discriminant check for traceless 3x3 symmetric Q:
    # charpoly is mu^3 - p*mu - q = 0 with p = 0.5*tr(Q^2) >= 0, q = det(Q).
    # Exact repeated principal eigenvalues (mu1 == mu2 > mu3) occur iff 4*p^3 == 27*q^2 and q <= 0.
    p_fr = (Q00 * Q00 + Q11 * Q11 + Q22 * Q22) / 2 + Q01 * Q01 + Q02 * Q02 + Q12 * Q12
    q_det = (
        Q00 * (Q11 * Q22 - Q12 * Q12)
        - Q01 * (Q01 * Q22 - Q12 * Q02)
        + Q02 * (Q01 * Q12 - Q11 * Q02)
    )
    if p_fr == 0 or (4 * p_fr * p_fr * p_fr == 27 * q_det * q_det and q_det <= 0):
        # Exact multiplicity >= 2 at the top eigenvalue: principal gap is identically zero,
        # independent of any finite-bit dyadic deflation approximation.
        abs_v = (abs(v3_f[0]), abs(v3_f[1]), abs(v3_f[2]))
        min_ax = 0 if (abs_v[0] <= abs_v[1] and abs_v[0] <= abs_v[2]) else (1 if abs_v[1] <= abs_v[2] else 2)
        e_ax = (1.0 if min_ax == 0 else 0.0, 1.0 if min_ax == 1 else 0.0, 1.0 if min_ax == 2 else 0.0)
        u1_f = _cross3_f(v3_f, e_ax)
        u1_n = math.sqrt(u1_f[0] * u1_f[0] + u1_f[1] * u1_f[1] + u1_f[2] * u1_f[2])
        v1 = (u1_f[0] / u1_n, u1_f[1] / u1_n, u1_f[2] / u1_n) if u1_n > 0.0 else (1.0, 0.0, 0.0)
        lead = max(range(3), key=lambda i: abs(v1[i]))
        if v1[lead] < 0.0:
            v1 = (-v1[0], -v1[1], -v1[2])
        return v1, 0.0

    # Adaptive bit precision from both the widest magnitude ratio and overall positive exponent
    # so neither tiny couplings (Q_zx = 2^-200) nor huge scales (2^600) introduce deflation drift.
    cand_fr = (Q00, Q11, Q22, Q01, Q02, Q12, Q00 - Q11, Q00 - Q22, Q11 - Q22)
    exps = [abs(f).numerator.bit_length() - abs(f).denominator.bit_length() for f in cand_fr if f != 0]
    ratio_bits = (max(exps) - min(exps)) if len(exps) >= 2 else 0
    max_exp = max(exps) if exps else 0
    prec_bits = max(128, max(0, max_exp) + 2 * ratio_bits + 128)
    pow2 = 1 << prec_bits
    conv_tol = Fraction(1, 1 << (prec_bits - 16))
    v = [Fraction(v3_f[0]), Fraction(v3_f[1]), Fraction(v3_f[2])]
    for _ in range(16):
        qv0 = Q00 * v[0] + Q01 * v[1] + Q02 * v[2]
        qv1 = Q01 * v[0] + Q11 * v[1] + Q12 * v[2]
        qv2 = Q02 * v[0] + Q12 * v[1] + Q22 * v[2]
        vv = v[0] * v[0] + v[1] * v[1] + v[2] * v[2]
        if vv == 0:
            break
        vqv = v[0] * qv0 + v[1] * qv1 + v[2] * qv2
        alpha = -vqv / (2 * vv)
        w = [qv0 - alpha * v[0], qv1 - alpha * v[1], qv2 - alpha * v[2]]
        wm = max(abs(w[0]), abs(w[1]), abs(w[2]))
        if wm == 0:
            break
        # Keep sign aligned with v to simplify convergence check.
        dot_vw = v[0] * w[0] + v[1] * w[1] + v[2] * w[2]
        if dot_vw < 0:
            w = [-w[0], -w[1], -w[2]]
        v_new = [Fraction(round((wi * pow2) / wm), pow2) for wi in w]
        diff_v = max(abs(v_new[0] - v[0]), abs(v_new[1] - v[1]), abs(v_new[2] - v[2]))
        v = v_new
        if diff_v <= conv_tol:
            break

    # Build exact orthogonal basis (u1, u2) for v^\perp and evaluate 2x2 projected gap exactly.
    abs_v = (abs(v[0]), abs(v[1]), abs(v[2]))
    min_ax = 0 if (abs_v[0] <= abs_v[1] and abs_v[0] <= abs_v[2]) else (1 if abs_v[1] <= abs_v[2] else 2)
    e = [Fraction(1 if i == min_ax else 0) for i in range(3)]
    u1 = [v[1] * e[2] - v[2] * e[1], v[2] * e[0] - v[0] * e[2], v[0] * e[1] - v[1] * e[0]]
    u2 = [v[1] * u1[2] - v[2] * u1[1], v[2] * u1[0] - v[0] * u1[2], v[0] * u1[1] - v[1] * u1[0]]
    n1 = u1[0] * u1[0] + u1[1] * u1[1] + u1[2] * u1[2]
    n2 = u2[0] * u2[0] + u2[1] * u2[1] + u2[2] * u2[2]

    def _q_vec(u: list[Fraction]) -> list[Fraction]:
        return [
            Q00 * u[0] + Q01 * u[1] + Q02 * u[2],
            Q01 * u[0] + Q11 * u[1] + Q12 * u[2],
            Q02 * u[0] + Q12 * u[1] + Q22 * u[2],
        ]

    qu1 = _q_vec(u1)
    qu2 = _q_vec(u2)
    a_fr = (u1[0] * qu1[0] + u1[1] * qu1[1] + u1[2] * qu1[2]) / n1
    c_fr = (u2[0] * qu2[0] + u2[1] * qu2[1] + u2[2] * qu2[2]) / n2
    b_raw = u1[0] * qu2[0] + u1[1] * qu2[1] + u1[2] * qu2[2]
    diff_ac = a_fr - c_fr
    gap_sq = diff_ac * diff_ac + (4 * b_raw * b_raw) / (n1 * n2)
    if weight is not None:
        w_fr = weight if isinstance(weight, Fraction) else Fraction(float(weight))
        gap_sq = gap_sq / (w_fr * w_fr)
    if gap_sq >= 1:
        aniso_ex = 1.0
    elif gap_sq <= 0:
        aniso_ex = 0.0
    else:
        # Scale gap_sq by 2^(2*k) before float/sqrt so representable binary64 gaps like 2^-599
        # (whose square 2^-1198 underflows float64) never underflow to 0.
        exp_gs = gap_sq.numerator.bit_length() - gap_sq.denominator.bit_length()
        k_half = -(exp_gs // 2)
        if k_half > 0:
            gs_scaled = gap_sq * (1 << (2 * k_half))
            aniso_ex = min(1.0, math.ldexp(math.sqrt(float(gs_scaled)), -k_half))
        else:
            aniso_ex = min(1.0, math.sqrt(float(gap_sq)))

    u1_f = [float(x) for x in u1]
    u1_n = math.sqrt(u1_f[0] * u1_f[0] + u1_f[1] * u1_f[1] + u1_f[2] * u1_f[2])
    u1h = (u1_f[0] / u1_n, u1_f[1] / u1_n, u1_f[2] / u1_n)
    u2_f = [float(x) for x in u2]
    u2_n = math.sqrt(u2_f[0] * u2_f[0] + u2_f[1] * u2_f[1] + u2_f[2] * u2_f[2])
    u2h = (u2_f[0] / u2_n, u2_f[1] / u2_n, u2_f[2] / u2_n)
    if gap_sq > 0:
        scale_m = max(abs(diff_ac), abs(b_raw))
        da_n = float(diff_ac / scale_m)
        b_n = float(b_raw / scale_m) / math.sqrt(float(n1) * float(n2))
        theta = 0.5 * math.atan2(2.0 * b_n, da_n)
        ct, st = math.cos(theta), math.sin(theta)
        v1 = (ct * u1h[0] + st * u2h[0], ct * u1h[1] + st * u2h[1], ct * u1h[2] + st * u2h[2])
        v1_n = math.sqrt(v1[0] * v1[0] + v1[1] * v1[1] + v1[2] * v1[2])
        v1 = (v1[0] / v1_n, v1[1] / v1_n, v1[2] / v1_n)
    else:
        v1 = u1h
    lead = max(range(3), key=lambda i: abs(v1[i]))
    if v1[lead] < 0.0:
        v1 = (-v1[0], -v1[1], -v1[2])
    return v1, aniso_ex


def eigendecomp_q_3x3_numpy(
    q: np.ndarray,
    *,
    weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form Cardano eigendecomposition of 5-channel traceless ``Q`` -> ``(n_zyx, aniso)``.

    ``q`` has shape ``(5, ...)`` holding ``(Q_zz, Q_yy, Q_zy, Q_zx, Q_yx)`` with ``Q_xx =
    -(Q_zz + Q_yy)``.  Returns ``n_zyx`` of shape ``(..., 3)`` (unit length, dominant component
    made positive so the sign is deterministic) and ``aniso = clip((mu1 - mu2) / weights, 0, 1)``.
    Passing ``weights`` applies weight normalization *after* eigenvector/gap recovery so dividing
    raw ``q_sum`` by a non-power-of-two weight never introduces rounding that breaks exact
    eigenvalue multiplicity.
    """
    arr = np.asarray(q, dtype=np.float64)
    if arr.ndim < 2 or arr.shape[0] != 5:
        raise ValueError(f"q must have shape (5, ...), got {arr.shape}")
    w_arr: np.ndarray | None = None
    if weights is not None:
        w_arr = np.asarray(weights, dtype=np.float64)
        if w_arr.shape != arr.shape[1:]:
            raise ValueError(f"weights must have shape {arr.shape[1:]}, got {w_arr.shape}")
    # Vectorised closed form (Cardano).  A pure ``np.linalg.eigh`` per voxel would be 100x slower.
    q_zz, q_yy, q_zy, q_zx, q_yx = arr[0], arr[1], arr[2], arr[3], arr[4]
    # Mask non-finite tensors BEFORE dividing/forming quadratic invariants so Q=(inf,0,0,0,0)
    # never triggers inf*0 RuntimeWarnings under warning-strict execution.
    q_all_fin = (
        np.isfinite(q_zz) & np.isfinite(q_yy) & np.isfinite(q_zy) & np.isfinite(q_zx) & np.isfinite(q_yx)
    )
    pos_w = (np.isfinite(w_arr) & (w_arr > 0.0)) if w_arr is not None else np.ones(arr.shape[1:], dtype=bool)
    q_active = q_all_fin & pos_w
    q_zz_f = np.where(q_active, q_zz, 0.0)
    q_yy_f = np.where(q_active, q_yy, 0.0)
    q_zy_f = np.where(q_active, q_zy, 0.0)
    q_zx_f = np.where(q_active, q_zx, 0.0)
    q_yx_f = np.where(q_active, q_yx, 0.0)
    q_max = np.maximum(
        np.maximum(np.abs(q_zz_f), np.abs(q_yy_f)),
        np.maximum(np.abs(q_zy_f), np.maximum(np.abs(q_zx_f), np.abs(q_yx_f))),
    )
    q_fin_pos = q_active & (q_max > 0.0)
    scale_q = np.where(q_fin_pos, q_max, 1.0)
    s_zz, s_yy = q_zz_f / scale_q, q_yy_f / scale_q
    s_zy, s_zx, s_yx = q_zy_f / scale_q, q_zx_f / scale_q, q_yx_f / scale_q
    s_xx = -(s_zz + s_yy)
    p2_s = s_zz * s_zz + s_yy * s_yy + s_xx * s_xx + 2.0 * (s_zy * s_zy + s_zx * s_zx + s_yx * s_yx)
    degenerate = (~q_fin_pos) | (p2_s <= 0.0)
    p_s = np.sqrt(np.maximum(p2_s * (1.0 / 6.0), 1e-30))
    inv_ps = 1.0 / p_s
    b00, b11, b22 = s_zz * inv_ps, s_yy * inv_ps, s_xx * inv_ps
    b01, b02, b12 = s_zy * inv_ps, s_zx * inv_ps, s_yx * inv_ps
    det_b = b00 * (b11 * b22 - b12 * b12) - b01 * (b01 * b22 - b12 * b02) + b02 * (b01 * b12 - b11 * b02)
    phi = np.arccos(np.clip(0.5 * det_b, -1.0, 1.0)) * (1.0 / 3.0)
    lam1 = 2.0 * np.cos(phi)
    lam3 = 2.0 * np.cos(phi + (2.0 * math.pi / 3.0))
    lam2 = -(lam1 + lam3)
    gap_s = np.maximum(p_s * (lam1 - lam2), 0.0)
    if w_arr is None:
        big_s = q_fin_pos & (scale_q > 1.0)
        inv_sq = np.where(big_s, 1.0 / np.where(big_s, scale_q, 1.0), 1.0)
        sat = big_s & (gap_s >= inv_sq)
        gap = np.where(degenerate, 0.0, np.where(sat, 1.0, np.where(sat, 0.0, scale_q) * gap_s))
    else:
        w_safe = np.where(pos_w, w_arr, 1.0)
        ge_w = q_fin_pos & (scale_q >= w_safe)
        lt_w = q_fin_pos & (~ge_w)
        ratio_ws = np.where(ge_w, w_safe / np.where(ge_w, scale_q, 1.0), 1.0)
        sat_w = ge_w & (gap_s > 0.0) & (gap_s >= ratio_ws)
        sub_ge = ge_w & (gap_s > 0.0) & (~sat_w)
        # Exponent-safe normalization on BOTH magnitude branches:
        # - ge_w (scale_q >= w_safe): gap_s / (w_safe / scale_q) avoids subnormal gap_s * scale_q underflow.
        # - lt_w (scale_q < w_safe): frexp/ldexp avoids scale_q / w_safe underflow when scale_q = 2^-1074
        #   and avoids gap_s * scale_q overflow when scale_q ~ DBL_MAX.
        gap_ge = np.where(sat_w, 1.0, np.where(sub_ge, gap_s, 0.0) / np.where(sub_ge, ratio_ws, 1.0))
        if np.any(lt_w):
            m_sq, e_sq = np.frexp(np.where(lt_w, scale_q, 1.0))
            m_ws, e_ws = np.frexp(np.where(lt_w, w_safe, 1.0))
            gap_lt = np.where(lt_w, np.ldexp((gap_s * m_sq) / m_ws, e_sq - e_ws), 0.0)
        else:
            gap_lt = 0.0
        gap = np.where(degenerate, 0.0, np.where(ge_w, gap_ge, gap_lt))
    aniso = np.clip(gap, 0.0, 1.0)

    # Compute eigenvectors on the scale-normalized matrix B = Q / p so weak non-degenerate
    # tensors (e.g. ||Q|| ~ 1e-5) stay O(1) and never trip an absolute norm cutoff.
    r0 = np.stack((b00 - lam1, b01, b02), axis=-1)
    r1 = np.stack((b01, b11 - lam1, b12), axis=-1)
    r2 = np.stack((b02, b12, b22 - lam1), axis=-1)
    c0 = np.cross(r0, r1)
    c1 = np.cross(r0, r2)
    c2 = np.cross(r1, r2)
    n0 = np.sum(c0 * c0, axis=-1, keepdims=True)
    n1 = np.sum(c1 * c1, axis=-1, keepdims=True)
    n2 = np.sum(c2 * c2, axis=-1, keepdims=True)
    best = np.where(n0 >= n1, c0, c1)
    bn = np.maximum(n0, n1)
    best = np.where(n2 > bn, c2, best)
    bn = np.maximum(bn, n2)
    # If bn <= 1e-18 on a non-degenerate tensor, mu1 == mu2 > mu3 (rank-1 B - lam1 I whose
    # dominant row points along the unique minimum eigenvector mu3); any unit vector orthogonal
    # to that row spans the exact 2D principal eigenspace.
    rn0 = np.sum(r0 * r0, axis=-1, keepdims=True)
    rn1 = np.sum(r1 * r1, axis=-1, keepdims=True)
    rn2 = np.sum(r2 * r2, axis=-1, keepdims=True)
    rmax = np.where(rn0 >= rn1, r0, r1)
    rmn = np.maximum(rn0, rn1)
    rmax = np.where(rn2 > rmn, r2, rmax)
    rmn = np.maximum(rmn, rn2)
    ref_ax = np.zeros_like(rmax)
    ref_ax[..., 1] = 1.0
    alt_ax = np.zeros_like(rmax)
    alt_ax[..., 2] = 1.0
    pick_ref = np.where(np.abs(rmax[..., 1:2]) > 0.9 * np.sqrt(np.maximum(rmn, 1e-30)), alt_ax, ref_ax)
    orth = np.cross(rmax, pick_ref)
    orth_n = np.sum(orth * orth, axis=-1, keepdims=True)
    fb = np.zeros_like(best)
    fb[..., 0] = 1.0
    rep_vec = np.where((~degenerate[..., None]) & (orth_n > 1e-18), orth / np.sqrt(np.maximum(orth_n, 1e-18)), fb)
    valid_vec = (~degenerate[..., None]) & (bn > 1e-18)
    vec = np.where(valid_vec, best / np.sqrt(np.maximum(bn, 1e-18)), rep_vec)
    lead = np.argmax(np.abs(vec), axis=-1, keepdims=True)
    sign = np.sign(np.take_along_axis(vec, lead, axis=-1))
    vec = vec * np.where(sign == 0.0, 1.0, sign)
    # Recover exact principal gap & eigenvector on near-repeated tensors at ANY magnitude
    # (e.g. Q=(1,1,2^-34,0,0) or Q=(2^60,2^60,0.25,0,0)) where normalized Cardano invariants collapse.
    near_rep = (~degenerate) & q_fin_pos & (gap_s < 1e-3 * np.maximum(p_s, 1e-12))
    if np.any(near_rep):
        vec = vec.astype(np.float64, copy=True)
        aniso = aniso.astype(np.float64, copy=True)
        for idx_nr in np.argwhere(near_rep):
            t_idx = tuple(int(v) for v in idx_nr)
            v1_ex, an_ex = _exact_near_repeated_q_eigen(
                float(q_zz_f[t_idx]), float(q_yy_f[t_idx]), float(q_zy_f[t_idx]), float(q_zx_f[t_idx]), float(q_yx_f[t_idx]),
                float(b00[t_idx]), float(b11[t_idx]), float(b22[t_idx]),
                float(b01[t_idx]), float(b02[t_idx]), float(b12[t_idx]), float(lam3[t_idx]),
                weight=(float(w_arr[t_idx]) if w_arr is not None else None),
            )
            vec[t_idx] = v1_ex
            aniso[t_idx] = an_ex
    return vec.astype(np.float64), aniso.astype(np.float64)


def eigendecomp_q_3x3_torch(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Torch twin of :func:`eigendecomp_q_3x3_numpy`; ``q`` is ``(B, 5, ...)`` -> ``(B, 3, ...)``."""

    Q = q.to(dtype=torch.float64)
    if Q.ndim < 3 or Q.shape[1] != 5:
        raise ValueError(f"q must have shape (B, 5, ...), got {tuple(Q.shape)}")
    q_zz, q_yy, q_zy, q_zx, q_yx = Q.unbind(dim=1)
    q_all_fin = (
        torch.isfinite(q_zz) & torch.isfinite(q_yy) & torch.isfinite(q_zy) & torch.isfinite(q_zx) & torch.isfinite(q_yx)
    )
    zeros_q = torch.zeros_like(q_zz)
    ones_q = torch.ones_like(q_zz)
    q_zz_f = torch.where(q_all_fin, q_zz, zeros_q)
    q_yy_f = torch.where(q_all_fin, q_yy, zeros_q)
    q_zy_f = torch.where(q_all_fin, q_zy, zeros_q)
    q_zx_f = torch.where(q_all_fin, q_zx, zeros_q)
    q_yx_f = torch.where(q_all_fin, q_yx, zeros_q)
    q_max = torch.maximum(
        torch.maximum(q_zz_f.abs(), q_yy_f.abs()),
        torch.maximum(q_zy_f.abs(), torch.maximum(q_zx_f.abs(), q_yx_f.abs())),
    )
    q_fin_pos = q_all_fin & (q_max > 0.0)
    scale_q = torch.where(q_fin_pos, q_max, ones_q)
    s_zz, s_yy = q_zz_f / scale_q, q_yy_f / scale_q
    s_zy, s_zx, s_yx = q_zy_f / scale_q, q_zx_f / scale_q, q_yx_f / scale_q
    s_xx = -(s_zz + s_yy)
    p2_s = s_zz * s_zz + s_yy * s_yy + s_xx * s_xx + 2.0 * (s_zy * s_zy + s_zx * s_zx + s_yx * s_yx)
    degenerate = (~q_fin_pos) | (p2_s <= 0.0)
    p_s = torch.sqrt((p2_s * (1.0 / 6.0)).clamp_min(1e-30))
    inv_ps = 1.0 / p_s
    b00, b11, b22 = s_zz * inv_ps, s_yy * inv_ps, s_xx * inv_ps
    b01, b02, b12 = s_zy * inv_ps, s_zx * inv_ps, s_yx * inv_ps
    det_b = b00 * (b11 * b22 - b12 * b12) - b01 * (b01 * b22 - b12 * b02) + b02 * (b01 * b12 - b11 * b02)
    phi = torch.acos((0.5 * det_b).clamp(-1.0, 1.0)) * (1.0 / 3.0)
    lam1 = 2.0 * torch.cos(phi)
    lam3 = 2.0 * torch.cos(phi + (2.0 * math.pi / 3.0))
    lam2 = -(lam1 + lam3)
    gap_s = (p_s * (lam1 - lam2)).clamp_min(0.0)
    big_s = q_fin_pos & (scale_q > 1.0)
    inv_sq = torch.where(big_s, 1.0 / torch.where(big_s, scale_q, ones_q), ones_q)
    sat = big_s & (gap_s >= inv_sq)
    gap = torch.where(degenerate, zeros_q, torch.where(sat, ones_q, torch.where(sat, zeros_q, scale_q) * gap_s))
    aniso = gap.clamp(0.0, 1.0)

    r0 = torch.stack((b00 - lam1, b01, b02), dim=-1)
    r1 = torch.stack((b01, b11 - lam1, b12), dim=-1)
    r2 = torch.stack((b02, b12, b22 - lam1), dim=-1)
    c0 = torch.cross(r0, r1, dim=-1)
    c1 = torch.cross(r0, r2, dim=-1)
    c2 = torch.cross(r1, r2, dim=-1)
    n0 = (c0 * c0).sum(dim=-1, keepdim=True)
    n1 = (c1 * c1).sum(dim=-1, keepdim=True)
    n2 = (c2 * c2).sum(dim=-1, keepdim=True)
    best = torch.where(n0 >= n1, c0, c1)
    bn = torch.maximum(n0, n1)
    best = torch.where(n2 > bn, c2, best)
    bn = torch.maximum(bn, n2)
    rn0 = (r0 * r0).sum(dim=-1, keepdim=True)
    rn1 = (r1 * r1).sum(dim=-1, keepdim=True)
    rn2 = (r2 * r2).sum(dim=-1, keepdim=True)
    rmax = torch.where(rn0 >= rn1, r0, r1)
    rmn = torch.maximum(rn0, rn1)
    rmax = torch.where(rn2 > rmn, r2, rmax)
    rmn = torch.maximum(rmn, rn2)
    ref_ax = torch.zeros_like(rmax)
    ref_ax[..., 1] = 1.0
    alt_ax = torch.zeros_like(rmax)
    alt_ax[..., 2] = 1.0
    pick_ref = torch.where(rmax[..., 1:2].abs() > 0.9 * torch.sqrt(rmn.clamp_min(1e-30)), alt_ax, ref_ax)
    orth = torch.cross(rmax, pick_ref, dim=-1)
    orth_n = (orth * orth).sum(dim=-1, keepdim=True)
    fb = torch.zeros_like(best)
    fb[..., 0] = 1.0
    rep_vec = torch.where((~degenerate.unsqueeze(-1)) & (orth_n > 1e-18), orth / torch.sqrt(orth_n.clamp_min(1e-18)), fb)
    valid_vec = (~degenerate.unsqueeze(-1)) & (bn > 1e-18)
    vec = torch.where(valid_vec, best / torch.sqrt(bn.clamp_min(1e-18)), rep_vec)
    lead = vec.abs().argmax(dim=-1, keepdim=True)
    sign = torch.sign(torch.gather(vec, -1, lead))
    vec = vec * torch.where(sign == 0.0, torch.ones_like(sign), sign)
    near_rep = (~degenerate) & q_fin_pos & (gap_s < 1e-3 * p_s.clamp_min(1e-12))
    if bool(near_rep.any()):
        vec = vec.clone()
        aniso = aniso.clone()
        nr_coords = torch.nonzero(near_rep, as_tuple=False).detach().cpu().tolist()
        for coord in nr_coords:
            t_idx = tuple(int(v) for v in coord)
            v1_ex, an_ex = _exact_near_repeated_q_eigen(
                float(q_zz[t_idx].item()), float(q_yy[t_idx].item()),
                float(q_zy[t_idx].item()), float(q_zx[t_idx].item()), float(q_yx[t_idx].item()),
                float(b00[t_idx].item()), float(b11[t_idx].item()), float(b22[t_idx].item()),
                float(b01[t_idx].item()), float(b02[t_idx].item()), float(b12[t_idx].item()),
                float(lam3[t_idx].item()),
            )
            vec[t_idx] = torch.tensor(v1_ex, dtype=vec.dtype, device=vec.device)
            aniso[t_idx] = an_ex
    return vec.movedim(-1, 1).float(), aniso.float()


# ---------------------------------------------------------------------------
# Inference wrapper
# ---------------------------------------------------------------------------


def _as_batch(ct_cube: Any) -> torch.Tensor:
    if isinstance(ct_cube, torch.Tensor):
        t = ct_cube
    else:
        arr = np.asarray(ct_cube)
        if arr.dtype == np.uint16:
            arr = arr.astype(np.float32)
        t = torch.from_numpy(np.ascontiguousarray(arr))
    if t.ndim == 3:
        t = t[None, None]
    elif t.ndim == 4:
        t = t[:, None]
    elif t.ndim != 5 or t.shape[1] != 1:
        raise ValueError(f"ct_cube must be (S, S, S), (B, S, S, S), or (B, 1, S, S, S), got {tuple(t.shape)}")
    if t.dtype in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64, torch.bool):
        t = t.float()
    return t.float()


def _resolve_model_device(model: nn.Module, device: str | torch.device) -> torch.device:
    """Resolve ``device='auto'`` from ``model``'s own parameter/buffer device when available."""

    if isinstance(device, torch.device):
        return device
    if str(device).strip().lower() == "auto":
        p = next(model.parameters(), None)
        if p is not None:
            return p.device
        b = next(model.buffers(), None)
        if b is not None:
            return b.device
    return _resolve_wsm_device(device)


def predict_wsm_v3_tile(
    model: WSMv3Model,
    ct_cube: Any,
    device: str | torch.device = "auto",
    *,
    use_bf16: bool = True,
) -> dict[str, np.ndarray]:
    """Run one WSM v3 forward pass and return ``band_p``, ``Q``, ``phi_192`` as NumPy arrays.

    Returns shapes ``band_p`` ``(B, S, S, S)``, ``Q`` ``(B, 5, S, S, S)``, and ``phi_192`` ``(B, S, S, S)``.
    """

    dev = _resolve_model_device(model, device)
    x = _as_batch(ct_cube).to(dev)
    autocast = bool(use_bf16) and dev.type == "cuda"
    amp_dtype = (
        torch.bfloat16
        if (autocast and torch.cuda.get_device_capability(dev)[0] >= 8)
        else torch.float16
    )
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=autocast):
        out = model(x)
    bp = out["band_p"].detach().float().cpu().numpy()
    q = out["Q"].detach().float().cpu().numpy()
    phi = out["phi_192"].detach().float().cpu().numpy()
    if bp.ndim == 5 and bp.shape[1] == 1:
        bp = bp[:, 0]
    if phi.ndim == 5 and phi.shape[1] == 1:
        phi = phi[:, 0]
    return {
        "band_p": bp,
        "Q": q,
        "phi_192": phi,
    }


# ---------------------------------------------------------------------------
# Ray extraction
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WSMRayConfig:
    """Validated knobs for :func:`extract_rays_from_tile`."""

    margin: int = 16
    ray_stride: int = 12
    band_thresh: float = 0.35
    min_dphi: float = 0.03
    max_dphi: float = 0.85
    min_crossings_per_ray: int = 3
    max_ray_length: int = 160
    cone_angles_deg: tuple[float, ...] = (0.0, -20.0, 20.0)
    axial_tilt_deg: float = 15.0
    include_radial: bool = True
    min_outward_cos: float = 0.20
    coord_scale: float = 1.0
    min_spacing_vox: float = 3.0
    max_spacing_vox: float = 45.0
    border_tol: float = 1e-3

    def __post_init__(self) -> None:
        if int(self.margin) < 1:
            raise ValueError(f"margin must be >= 1, got {self.margin!r}")
        if int(self.ray_stride) < 1:
            raise ValueError(f"ray_stride must be >= 1, got {self.ray_stride!r}")
        if int(self.max_ray_length) < 3:
            raise ValueError(f"max_ray_length must be >= 3, got {self.max_ray_length!r}")
        if int(self.min_crossings_per_ray) < 2:
            raise ValueError(f"min_crossings_per_ray must be >= 2, got {self.min_crossings_per_ray!r}")
        for name in ("band_thresh", "min_dphi", "max_dphi", "axial_tilt_deg", "min_outward_cos",
                     "coord_scale", "min_spacing_vox", "max_spacing_vox", "border_tol"):
            value = float(getattr(self, name))
            if not np.isfinite(value):
                raise ValueError(f"WSMRayConfig.{name} must be finite, got {value!r}")
        if not (0.0 <= float(self.band_thresh) <= 1.0):
            raise ValueError(f"band_thresh must lie in [0, 1], got {self.band_thresh!r}")
        if not (0.0 <= float(self.min_dphi) < float(self.max_dphi) <= 1.0):
            raise ValueError(
                f"need 0 <= min_dphi < max_dphi <= 1.0 (at most one crossing per unit step), "
                f"got {self.min_dphi!r}/{self.max_dphi!r}"
            )
        if float(self.coord_scale) <= 0.0:
            raise ValueError(f"coord_scale must be positive, got {self.coord_scale!r}")
        if not (0.0 <= float(self.min_spacing_vox) < float(self.max_spacing_vox)):
            raise ValueError(
                f"need 0 <= min_spacing_vox < max_spacing_vox, got {self.min_spacing_vox!r}/{self.max_spacing_vox!r}"
            )
        if not (0.0 <= float(self.min_outward_cos) < 1.0):
            raise ValueError(f"min_outward_cos must lie in [0, 1), got {self.min_outward_cos!r}")
        if not (0.0 <= float(self.axial_tilt_deg) <= 90.0):
            raise ValueError(f"axial_tilt_deg must lie in [0, 90], got {self.axial_tilt_deg!r}")
        cone = tuple(float(a) for a in self.cone_angles_deg)
        if not cone or any(not np.isfinite(a) for a in cone):
            raise ValueError(f"cone_angles_deg must be a non-empty finite tuple, got {self.cone_angles_deg!r}")

    @property
    def cone_angles_rad(self) -> np.ndarray:
        return np.deg2rad(np.asarray(self.cone_angles_deg, dtype=np.float64))

    @property
    def axial_tilt_rad(self) -> float:
        return float(np.deg2rad(float(self.axial_tilt_deg)))


def _safe_diff_sign_preserving(
    b: np.ndarray,
    a: np.ndarray,
    *,
    out: np.ndarray | None = None,
    return_scaled: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Compute ``b - a`` without overflow for finite extreme inputs by falling back to ``0.25*b - 0.25*a``."""

    with np.errstate(over="ignore", invalid="ignore"):
        d = np.subtract(b, a, out=out) if out is not None else (b - a)
        ov = np.isfinite(a) & np.isfinite(b) & (~np.isfinite(d))
        if np.any(ov):
            bb, aa = np.broadcast_arrays(b, a)
            if out is None:
                d = np.array(d, dtype=np.float64, copy=True)
            d[ov] = (bb[ov] * 0.25) - (aa[ov] * 0.25)
    return (d, ov) if return_scaled else d


def _radial_hat(pts_zyx: np.ndarray, umbilicus_fn: Callable[[Any], np.ndarray]) -> np.ndarray:
    pts = np.asarray(pts_zyx, dtype=np.float64).reshape(-1, 3)
    uy = np.asarray(umbilicus_fn(pts[:, 0]), dtype=np.float64)
    if uy.ndim == 1:
        uy = uy[None, :]
    uy = np.broadcast_to(uy, (pts.shape[0], 2))
    with np.errstate(over="ignore", invalid="ignore"):
        dy = pts[:, 1] - uy[:, 0]
        dx = pts[:, 2] - uy[:, 1]
        ov_y = np.isfinite(pts[:, 1]) & np.isfinite(uy[:, 0]) & (~np.isfinite(dy))
        ov_x = np.isfinite(pts[:, 2]) & np.isfinite(uy[:, 1]) & (~np.isfinite(dx))
        if np.any(ov_y | ov_x):
            ov_any = ov_y | ov_x
            dy = np.where(ov_any, 0.25 * pts[:, 1] - 0.25 * uy[:, 0], dy)
            dx = np.where(ov_any, 0.25 * pts[:, 2] - 0.25 * uy[:, 1], dx)
        m = np.maximum(np.abs(dy), np.abs(dx))
    d = np.zeros_like(pts)
    ok = np.isfinite(m) & (m > 0.0)
    if np.any(ok):
        sy = dy[ok] / m[ok]
        sx = dx[ok] / m[ok]
        h = np.hypot(sy, sx)
        gt = m[ok] > (1e-6 / np.maximum(h, 1.0))
        idx_ok = np.flatnonzero(ok)[gt]
        if idx_ok.size > 0:
            d[idx_ok, 1] = sy[gt] / h[gt]
            d[idx_ok, 2] = sx[gt] / h[gt]
    return d


def _exact_median_anchor(vals: np.ndarray) -> tuple[float, Fraction]:
    """Return ``(raw_shift_int, med_fr)`` with infinite-precision exact median ``Fraction``."""

    n = int(vals.size)
    if n == 0:
        return 0.0, Fraction(0)
    if n % 2 == 1:
        mid = n // 2
        a0 = float(np.partition(vals, mid)[mid])
        b0 = a0
    else:
        hi = n // 2
        lo = hi - 1
        part = np.partition(vals, (lo, hi))
        a0 = float(part[lo])
        b0 = float(part[hi])
    med_fr = (Fraction(a0) + Fraction(b0)) / 2
    # Derive integer shift from the exact rational median so finite extreme inputs such as
    # (-2^1023, +2^1023) never overflow b0 - a0 in binary64.
    raw_shift = float(round(med_fr))
    return raw_shift, med_fr


def _mod1_diff_sincos(ph_vals: np.ndarray, ref_frac: float) -> tuple[np.ndarray, np.ndarray]:
    """Error-free ``(sin, cos)(tau * ((ph_vals - ref_frac) mod 1))`` via TwoDiff in ``[-0.5, 0.5]``."""

    a = ph_vals - np.rint(ph_vals)
    s = a - ref_frac
    v = s - a
    e = (a - (s - v)) - (ref_frac + v)
    s = np.where(
        (s > 0.5) | ((s == 0.5) & (e > 0.0)),
        s - 1.0,
        np.where((s < -0.5) | ((s == -0.5) & (e < 0.0)), s + 1.0, s),
    )
    f_hi = s + e
    f_lo = e - (f_hi - s)
    ang = math.tau * f_hi
    s0 = np.sin(ang)
    c0 = np.cos(ang)
    af = np.abs(f_hi)
    if np.any((af == 0.5) | (af == 0.25)):
        m_half = af == 0.5
        if np.any(m_half):
            s0[m_half] = 0.0
            c0[m_half] = -1.0
        m_qp = f_hi == 0.25
        if np.any(m_qp):
            s0[m_qp] = 1.0
            c0[m_qp] = 0.0
        m_qm = f_hi == -0.25
        if np.any(m_qm):
            s0[m_qm] = -1.0
            c0[m_qm] = 0.0
    if np.any(f_lo != 0.0):
        d_ang = math.tau * f_lo
        return s0 + c0 * d_ang, c0 - s0 * d_ang
    return s0, c0


def _orient_tile_phase_sign(
    ph: np.ndarray,
    bp: np.ndarray,
    fg: np.ndarray,
    origin: np.ndarray,
    umbilicus_fn: Callable[[Any], np.ndarray],
    scale: float,
    band_thresh: float,
    *,
    compute_centering: bool = False,
) -> float | tuple[float, bool, float, float, Fraction, bool, bool]:
    """Compute outward ``±1`` sign (and optional exact translation-equivariant centering) in z-slabs."""

    nz, ny, nx = ph.shape
    bp_thr = np.float32(band_thresh)
    bp_half = np.float32(0.5)
    z_idx = np.arange(nz, dtype=np.float64)
    y_idx = np.arange(ny, dtype=np.float64)
    x_idx = np.arange(nx, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        z_glob = (origin[0] + z_idx) * scale
    z_fin = np.isfinite(z_glob)
    if np.all(z_fin):
        uy = np.asarray(umbilicus_fn(z_glob), dtype=np.float64)
        if uy.ndim == 1:
            uy = uy[None, :]
        uy = np.broadcast_to(uy, (nz, 2))
    else:
        uy = np.full((nz, 2), np.nan, dtype=np.float64)
        if np.any(z_fin):
            uy_f = np.asarray(umbilicus_fn(z_glob[z_fin]), dtype=np.float64)
            if uy_f.ndim == 1:
                uy_f = uy_f[None, :]
            uy[z_fin] = np.broadcast_to(uy_f, (int(z_fin.sum()), 2))

    # Accumulate weighted ridge & unweighted fallback votes in 16-slice z-slabs so working
    # arrays stay inside CPU L3 cache instead of allocating multiple 56 MB full-tile copies.
    slab = 16
    w_neg_r = 0.0
    w_pos_r = 0.0
    has_ridge_nz = False
    first_nz_r = 0.0
    w_neg_f = 0.0
    w_pos_f = 0.0
    has_fg_nz = False
    first_nz_f = 0.0
    zero_w_ridge_vals: list[np.ndarray] = []
    zero_w_fg_vals: list[np.ndarray] = []

    # Optional fused centering accumulators (computed in the exact same L3-hot slab pass).
    all_finite = True
    phi_bounded = True
    has_any_fg_fin = False
    raw_shift = 0.0
    med_fr = Fraction(0)
    if compute_centering:
        if ph.size <= 65536:
            fg_all_fin = fg & np.isfinite(ph)
            if np.any(fg_all_fin):
                has_any_fg_fin = True
                raw_shift, med_fr = _exact_median_anchor(ph[fg_all_fin])
        else:
            ph_sub = ph[::8, ::8, ::8]
            fg_sub = fg[::8, ::8, ::8] & np.isfinite(ph_sub)
            if int(fg_sub.sum()) >= 32:
                has_any_fg_fin = True
                raw_shift, med_fr = _exact_median_anchor(ph_sub[fg_sub])
            else:
                fg_all_fin = fg & np.isfinite(ph)
                if np.any(fg_all_fin):
                    has_any_fg_fin = True
                    raw_shift, med_fr = _exact_median_anchor(ph[fg_all_fin])
    ridge_med_hi_vals: list[np.ndarray] = []
    ridge_med_fb_vals: list[np.ndarray] = []
    ridge_med_hi_fr: Fraction | None = None
    ridge_med_fb_fr: Fraction | None = None
    if compute_centering and ph.size > 65536:
        ph_sub_r = ph[::8, ::8, ::8]
        bp_sub_r = bp[::8, ::8, ::8]
        fg_sub_r = fg[::8, ::8, ::8] & np.isfinite(ph_sub_r)
        hi_sub_r = fg_sub_r & (bp_sub_r > bp_half)
        if int(hi_sub_r.sum()) >= 32:
            _, ridge_med_hi_fr = _exact_median_anchor(ph_sub_r[hi_sub_r])
        fb_sub_r = fg_sub_r & (bp_sub_r >= bp_thr)
        if int(fb_sub_r.sum()) >= 32:
            _, ridge_med_fb_fr = _exact_median_anchor(ph_sub_r[fb_sub_r])
    w_sum_hi = 0.0
    sm_hi = 0.0
    cm_hi = 0.0
    has_ref_hi = False
    ref_hi = 0.0
    best_w_hi = -1.0
    best_ph_hi = 0.0
    w_sum_fb = 0.0
    sm_fb = 0.0
    cm_fb = 0.0
    has_ref_fb = False
    ref_fb = 0.0
    best_w_fb = -1.0
    best_ph_fb = 0.0

    dphi_y_buf = np.empty((min(slab, nz), ny, nx), dtype=np.float64)
    dphi_x_buf = np.empty((min(slab, nz), ny, nx), dtype=np.float64)
    has_y_buf = np.empty((min(slab, nz), ny, nx), dtype=bool)
    has_x_buf = np.empty((min(slab, nz), ny, nx), dtype=bool)

    for z0 in range(0, nz, slab):
        z1 = min(nz, z0 + slab)
        sz = z1 - z0
        ph_s_raw = ph[z0:z1]
        ph_s = ph_s_raw if ph_s_raw.dtype == np.float64 else ph_s_raw.astype(np.float64)
        if compute_centering and all_finite:
            s_min = float(ph_s.min())
            s_max = float(ph_s.max())
            if not (math.isfinite(s_min) and math.isfinite(s_max)):
                all_finite = False
                phi_bounded = False
            elif phi_bounded and (s_min < -1e290 or s_max > 1e290):
                phi_bounded = False
        slab_bounded = bool(compute_centering and all_finite and phi_bounded)
        fg_s = fg[z0:z1]
        if not np.any(fg_s):
            continue
        bp_s = bp[z0:z1]
        fg_fin = fg_s if (compute_centering and all_finite) else (fg_s & np.isfinite(ph_s))
        if not np.any(fg_fin):
            continue
        if compute_centering:
            if not has_any_fg_fin:
                has_any_fg_fin = True
                raw_shift, med_fr = _exact_median_anchor(ph_s[fg_fin])
            hi_m = fg_fin & (bp_s > bp_half)
            if np.any(hi_m):
                w_h = np.square(bp_s[hi_m].astype(np.float64) - 0.5)
                w_s = float(w_h.sum())
                if w_s > 0.0:
                    w_sum_hi += w_s
                    ph_h = ph_s[hi_m]
                    if ridge_med_hi_fr is None:
                        ridge_med_hi_vals.append(ph_h)
                    # Compute circular mean in a translation-equivariant frame anchored at the first
                    # positive-weight ridge voxel ref_hi so (ph + c) - (ref_hi + c) == ph - ref_hi
                    # identically for ANY constant shift c (e.g. +13/64 or +2^50).
                    if not has_ref_hi:
                        has_ref_hi = True
                        ref_hi = float(ph_h[0])
                        ref_frac_hi = ref_hi - float(np.rint(ref_hi))
                    s_h, c_h = _mod1_diff_sincos(ph_h, ref_frac_hi)
                    sm_hi += float((w_h * s_h).sum())
                    cm_hi += float((w_h * c_h).sum())
                    i_mx = int(np.argmax(w_h))
                    if float(w_h[i_mx]) > best_w_hi:
                        best_w_hi = float(w_h[i_mx])
                        best_ph_hi = float(ph_h[i_mx])
            if w_sum_hi <= 1e-4:
                fb_m = fg_fin & (bp_s >= bp_thr)
                if np.any(fb_m):
                    w_fb = np.square(np.clip(bp_s[fb_m].astype(np.float64), 0.0, 1.0))
                    w_s_fb = float(w_fb.sum())
                    if w_s_fb > 0.0:
                        w_sum_fb += w_s_fb
                        ph_fb = ph_s[fb_m]
                        if ridge_med_fb_fr is None:
                            ridge_med_fb_vals.append(ph_fb)
                        if not has_ref_fb:
                            has_ref_fb = True
                            ref_fb = float(ph_fb[0])
                            ref_frac_fb = ref_fb - float(np.rint(ref_fb))
                        s_fb, c_fb = _mod1_diff_sincos(ph_fb, ref_frac_fb)
                        sm_fb += float((w_fb * s_fb).sum())
                        cm_fb += float((w_fb * c_fb).sum())
                        i_mx = int(np.argmax(w_fb))
                        if float(w_fb[i_mx]) > best_w_fb:
                            best_w_fb = float(w_fb[i_mx])
                            best_ph_fb = float(ph_fb[i_mx])

        with np.errstate(over="ignore", invalid="ignore"):
            yg_s = (origin[1] + y_idx) * scale
            xg_s = (origin[2] + x_idx) * scale
            dy, ov_dy = _safe_diff_sign_preserving(yg_s, uy[z0:z1, 0:1], return_scaled=True)
            dx, ov_dx = _safe_diff_sign_preserving(xg_s, uy[z0:z1, 1:2], return_scaled=True)
            dy3 = dy[:, :, None]
            dx3 = dx[:, None, :]
            if np.any(ov_dy) or np.any(ov_dx):
                ov_dy3 = ov_dy[:, :, None]
                ov_dx3 = ov_dx[:, None, :]
                dy3 = np.where(ov_dx3 & (~ov_dy3), dy3 * 0.25, dy3)
                dx3 = np.where(ov_dy3 & (~ov_dx3), dx3 * 0.25, dx3)
        if slab_bounded:
            max_ph_s = max(abs(s_min), abs(s_max))
            max_dxy_s = max(float(np.max(np.abs(dy))), float(np.max(np.abs(dx))))
            if not (math.isfinite(max_dxy_s) and max_ph_s * max(1.0, max_dxy_s) * max(1.0, scale) <= 1e280):
                slab_bounded = False

        u_s_sl = uy[z0:z1]
        need_unc_r = (
            (scale != 1.0)
            or (origin[1] != math.floor(origin[1]))
            or (origin[2] != math.floor(origin[2]))
            or (abs(origin[1]) + ny >= float(2**50))
            or (abs(origin[2]) + nx >= float(2**50))
            or bool(np.any(u_s_sl != np.floor(u_s_sl)))
        )

        # Fast ridge-only path once has_ridge_nz is True on a bounded exact-integer-coordinate slab:
        # non-ridge voxels can never affect sign_val, so compute central/one-sided differences ONLY
        # on r_fg using 1D flat indices; non-integer/scaled slabs fall through to exact Fraction recovery.
        if has_ridge_nz and slab_bounded and (not need_unc_r):
            r_fg = fg_fin & (bp_s >= bp_thr)
            if not np.any(r_fg):
                continue
            f_r = np.flatnonzero(r_fg)
            plane_s = ny * nx
            iz_r = f_r // plane_s
            rem_r = f_r - iz_r * plane_s
            iy_r = rem_r // nx
            ix_r = rem_r - iy_r * nx
            dy_r = dy[iz_r, iy_r]
            dx_r = dx[iz_r, ix_r]
            ph_fl = ph_s.ravel()
            fg_fl = fg_fin.ravel()
            py_r = np.zeros(f_r.size, dtype=np.float64)
            hy_r = np.zeros(f_r.size, dtype=bool)
            sub_r = np.zeros(f_r.size, dtype=bool)
            if ny >= 2:
                m_dy = dy_r != 0.0
                if np.any(m_dy):
                    fp = np.zeros(f_r.size, dtype=bool)
                    fm = np.zeros(f_r.size, dtype=bool)
                    fp_idx = m_dy & (iy_r + 1 < ny)
                    fm_idx = m_dy & (iy_r > 0)
                    if np.any(fp_idx):
                        fp[fp_idx] = fg_fl[f_r[fp_idx] + nx]
                    if np.any(fm_idx):
                        fm[fm_idx] = fg_fl[f_r[fm_idx] - nx]
                    both = fp & fm
                    if np.any(both):
                        fb_i = f_r[both]
                        diff_yb = ph_fl[fb_i + nx] - ph_fl[fb_i - nx]
                        py_r[both] = 0.5 * diff_yb * dy_r[both]
                        hy_r[both] = True
                        sub_r[both] |= (diff_yb != 0.0) & ((np.abs(diff_yb) < 1e-300) | (np.abs(py_r[both]) < 1e-300))
                    one_p = fp & (~fm)
                    if np.any(one_p):
                        fp_i = f_r[one_p]
                        diff_yp = ph_fl[fp_i + nx] - ph_fl[fp_i]
                        py_r[one_p] = diff_yp * dy_r[one_p]
                        hy_r[one_p] = True
                        sub_r[one_p] |= (diff_yp != 0.0) & (np.abs(py_r[one_p]) < 1e-300)
                    one_m = fm & (~fp)
                    if np.any(one_m):
                        fm_i = f_r[one_m]
                        diff_ym = ph_fl[fm_i] - ph_fl[fm_i - nx]
                        py_r[one_m] = diff_ym * dy_r[one_m]
                        hy_r[one_m] = True
                        sub_r[one_m] |= (diff_ym != 0.0) & (np.abs(py_r[one_m]) < 1e-300)
            px_r = np.zeros(f_r.size, dtype=np.float64)
            hx_r = np.zeros(f_r.size, dtype=bool)
            if nx >= 2:
                m_dx = dx_r != 0.0
                if np.any(m_dx):
                    fp = np.zeros(f_r.size, dtype=bool)
                    fm = np.zeros(f_r.size, dtype=bool)
                    fp_idx = m_dx & (ix_r + 1 < nx)
                    fm_idx = m_dx & (ix_r > 0)
                    if np.any(fp_idx):
                        fp[fp_idx] = fg_fl[f_r[fp_idx] + 1]
                    if np.any(fm_idx):
                        fm[fm_idx] = fg_fl[f_r[fm_idx] - 1]
                    both = fp & fm
                    if np.any(both):
                        fb_i = f_r[both]
                        diff_xb = ph_fl[fb_i + 1] - ph_fl[fb_i - 1]
                        px_r[both] = 0.5 * diff_xb * dx_r[both]
                        hx_r[both] = True
                        sub_r[both] |= (diff_xb != 0.0) & ((np.abs(diff_xb) < 1e-300) | (np.abs(px_r[both]) < 1e-300))
                    one_p = fp & (~fm)
                    if np.any(one_p):
                        fp_i = f_r[one_p]
                        diff_xp = ph_fl[fp_i + 1] - ph_fl[fp_i]
                        px_r[one_p] = diff_xp * dx_r[one_p]
                        hx_r[one_p] = True
                        sub_r[one_p] |= (diff_xp != 0.0) & (np.abs(px_r[one_p]) < 1e-300)
                    one_m = fm & (~fp)
                    if np.any(one_m):
                        fm_i = f_r[one_m]
                        diff_xm = ph_fl[fm_i] - ph_fl[fm_i - 1]
                        px_r[one_m] = diff_xm * dx_r[one_m]
                        hx_r[one_m] = True
                        sub_r[one_m] |= (diff_xm != 0.0) & (np.abs(px_r[one_m]) < 1e-300)
            rv_all = py_r + px_r
            # Resolve cancellation-sensitive near-zero projections or subnormal halving underflow via Fraction.
            canc_r = sub_r | (hy_r & hx_r & (np.abs(rv_all) <= 1e-11 * (np.abs(py_r) + np.abs(px_r))))
            if np.any(canc_r):
                sc_fr_o = Fraction(float(scale))
                oy_fr_o = Fraction(float(origin[1]))
                ox_fr_o = Fraction(float(origin[2]))
                for ic in np.flatnonzero(canc_r):
                    iic = int(ic)
                    iz_c, iy_c, ix_c = int(iz_r[iic]), int(iy_r[iic]), int(ix_r[iic])
                    dy_fc = (oy_fr_o + iy_c) * sc_fr_o - Fraction(float(uy[z0 + iz_c, 0]))
                    dx_fc = (ox_fr_o + ix_c) * sc_fr_o - Fraction(float(uy[z0 + iz_c, 1]))
                    has_yp = (iy_c + 1 < ny) and bool(fg_fin[iz_c, iy_c + 1, ix_c])
                    has_ym = (iy_c > 0) and bool(fg_fin[iz_c, iy_c - 1, ix_c])
                    if has_yp and has_ym:
                        dpy_fc = (Fraction(float(ph_s[iz_c, iy_c + 1, ix_c])) - Fraction(float(ph_s[iz_c, iy_c - 1, ix_c]))) / 2
                    elif has_yp and (not has_ym or dy_fc >= 0):
                        dpy_fc = Fraction(float(ph_s[iz_c, iy_c + 1, ix_c])) - Fraction(float(ph_s[iz_c, iy_c, ix_c]))
                    elif has_ym:
                        dpy_fc = Fraction(float(ph_s[iz_c, iy_c, ix_c])) - Fraction(float(ph_s[iz_c, iy_c - 1, ix_c]))
                    else:
                        dpy_fc = Fraction(0)
                    has_xp = (ix_c + 1 < nx) and bool(fg_fin[iz_c, iy_c, ix_c + 1])
                    has_xm = (ix_c > 0) and bool(fg_fin[iz_c, iy_c, ix_c - 1])
                    if has_xp and has_xm:
                        dpx_fc = (Fraction(float(ph_s[iz_c, iy_c, ix_c + 1])) - Fraction(float(ph_s[iz_c, iy_c, ix_c - 1]))) / 2
                    elif has_xp and (not has_xm or dx_fc >= 0):
                        dpx_fc = Fraction(float(ph_s[iz_c, iy_c, ix_c + 1])) - Fraction(float(ph_s[iz_c, iy_c, ix_c]))
                    elif has_xm:
                        dpx_fc = Fraction(float(ph_s[iz_c, iy_c, ix_c])) - Fraction(float(ph_s[iz_c, iy_c, ix_c - 1]))
                    else:
                        dpx_fc = Fraction(0)
                    ex_pr = dpy_fc * dy_fc + dpx_fc * dx_fc
                    if ex_pr == 0:
                        rv_all[iic] = 0.0
                    else:
                        fp_r = float(ex_pr) if abs(ex_pr) <= _MAX_F64_FR else (1.0 if ex_pr > 0 else -1.0)
                        rv_all[iic] = fp_r if fp_r != 0.0 else (1e-300 if ex_pr > 0 else -1e-300)
            if scale != 1.0:
                rv_all *= scale
            ok_rv = (hy_r | hx_r) & np.isfinite(rv_all) & (rv_all != 0.0)
            if np.any(ok_rv):
                rv = rv_all[ok_rv]
                rb = bp_s.ravel()[f_r[ok_rv]].astype(np.float64)
                rw = np.where(np.isfinite(rb) & (rb > 0.0), rb, 0.0)
                if first_nz_r == 0.0:
                    nz_rw = rw > 0.0
                    first_nz_r = float(rv[int(np.argmax(nz_rw))] if np.any(nz_rw) else rv[0])
                w_neg_r += float(np.sum(rw, where=rv < 0.0))
                w_pos_r += float(np.sum(rw, where=rv > 0.0))
                if (w_neg_r + w_pos_r) <= 0.0:
                    zero_w_ridge_vals.append(rv)
            continue

        # Compute foreground-only radial differences in-place so inactive non-foreground neighbors
        # (arbitrary values or NaN) never poison sign votes, without allocating full-slab temporaries.
        dphi_y = dphi_y_buf[:sz]
        has_y = has_y_buf[:sz]
        has_y.fill(False)
        ov_py = np.zeros((sz, ny, nx), dtype=bool) if not slab_bounded else None
        ov_px = np.zeros((sz, ny, nx), dtype=bool) if not slab_bounded else None
        sub_dp_m = np.zeros((sz, ny, nx), dtype=bool)
        with np.errstate(over="ignore", invalid="ignore"):
            if ny >= 3:
                if slab_bounded:
                    np.subtract(ph_s[:, 2:, :], ph_s[:, :-2, :], out=dphi_y[:, 1:-1, :])
                    sub_cy = (dphi_y[:, 1:-1, :] != 0.0) & (np.abs(dphi_y[:, 1:-1, :]) < 1e-300)
                    dphi_y[:, 1:-1, :] *= 0.5
                    np.logical_and(fg_fin[:, 2:, :], fg_fin[:, :-2, :], out=has_y[:, 1:-1, :])
                    sub_dp_m[:, 1:-1, :] |= has_y[:, 1:-1, :] & sub_cy
                else:
                    _, ov_cy = _safe_diff_sign_preserving(
                        ph_s[:, 2:, :], ph_s[:, :-2, :], out=dphi_y[:, 1:-1, :], return_scaled=True
                    )
                    sub_cy = (dphi_y[:, 1:-1, :] != 0.0) & (np.abs(dphi_y[:, 1:-1, :]) < 1e-300)
                    dphi_y[:, 1:-1, :] *= 0.5
                    has_y[:, 1:-1, :] = fg_fin[:, 2:, :] & fg_fin[:, :-2, :] & np.isfinite(dphi_y[:, 1:-1, :])
                    ov_py[:, 1:-1, :] = ov_cy & has_y[:, 1:-1, :]
                    sub_dp_m[:, 1:-1, :] |= has_y[:, 1:-1, :] & sub_cy
            if ny >= 2:
                one_y = fg_fin & (~has_y)
                if np.any(one_y):
                    oz, oy, ox = np.nonzero(one_y)
                    has_p = (oy + 1 < ny)
                    has_m = (oy > 0)
                    fp = np.zeros(oz.size, dtype=bool)
                    fm = np.zeros(oz.size, dtype=bool)
                    if np.any(has_p):
                        fp[has_p] = fg_fin[oz[has_p], oy[has_p] + 1, ox[has_p]]
                    if np.any(has_m):
                        fm[has_m] = fg_fin[oz[has_m], oy[has_m] - 1, ox[has_m]]
                    any_n = fp | fm
                    if np.any(any_n):
                        oz, oy, ox, fp, fm = oz[any_n], oy[any_n], ox[any_n], fp[any_n], fm[any_n]
                        pref_p = fp & ((~fm) | (dy[oz, oy] >= 0.0))
                        oy_nb = np.where(pref_p, oy + 1, oy - 1)
                        pb_y = np.where(pref_p, ph_s[oz, oy_nb, ox], ph_s[oz, oy, ox])
                        pa_y = np.where(pref_p, ph_s[oz, oy, ox], ph_s[oz, oy_nb, ox])
                        cand, ov_oy = _safe_diff_sign_preserving(pb_y, pa_y, return_scaled=True)
                        ok_c = np.isfinite(cand)
                        if np.any(ok_c):
                            dphi_y[oz[ok_c], oy[ok_c], ox[ok_c]] = cand[ok_c]
                            has_y[oz[ok_c], oy[ok_c], ox[ok_c]] = True
                            if ov_py is not None:
                                ov_py[oz[ok_c], oy[ok_c], ox[ok_c]] = ov_oy[ok_c]

            dphi_x = dphi_x_buf[:sz]
            has_x = has_x_buf[:sz]
            has_x.fill(False)
            if nx >= 3:
                if slab_bounded:
                    np.subtract(ph_s[:, :, 2:], ph_s[:, :, :-2], out=dphi_x[:, :, 1:-1])
                    sub_cx = (dphi_x[:, :, 1:-1] != 0.0) & (np.abs(dphi_x[:, :, 1:-1]) < 1e-300)
                    dphi_x[:, :, 1:-1] *= 0.5
                    np.logical_and(fg_fin[:, :, 2:], fg_fin[:, :, :-2], out=has_x[:, :, 1:-1])
                    sub_dp_m[:, :, 1:-1] |= has_x[:, :, 1:-1] & sub_cx
                else:
                    _, ov_cx = _safe_diff_sign_preserving(
                        ph_s[:, :, 2:], ph_s[:, :, :-2], out=dphi_x[:, :, 1:-1], return_scaled=True
                    )
                    sub_cx = (dphi_x[:, :, 1:-1] != 0.0) & (np.abs(dphi_x[:, :, 1:-1]) < 1e-300)
                    dphi_x[:, :, 1:-1] *= 0.5
                    has_x[:, :, 1:-1] = fg_fin[:, :, 2:] & fg_fin[:, :, :-2] & np.isfinite(dphi_x[:, :, 1:-1])
                    ov_px[:, :, 1:-1] = ov_cx & has_x[:, :, 1:-1]
                    sub_dp_m[:, :, 1:-1] |= has_x[:, :, 1:-1] & sub_cx
            if nx >= 2:
                one_x = fg_fin & (~has_x)
                if np.any(one_x):
                    oz, oy, ox = np.nonzero(one_x)
                    has_p = (ox + 1 < nx)
                    has_m = (ox > 0)
                    fp = np.zeros(oz.size, dtype=bool)
                    fm = np.zeros(oz.size, dtype=bool)
                    if np.any(has_p):
                        fp[has_p] = fg_fin[oz[has_p], oy[has_p], ox[has_p] + 1]
                    if np.any(has_m):
                        fm[has_m] = fg_fin[oz[has_m], oy[has_m], ox[has_m] - 1]
                    any_n = fp | fm
                    if np.any(any_n):
                        oz, oy, ox, fp, fm = oz[any_n], oy[any_n], ox[any_n], fp[any_n], fm[any_n]
                        pref_px = fp & ((~fm) | (dx[oz, ox] >= 0.0))
                        ox_nb = np.where(pref_px, ox + 1, ox - 1)
                        pb_x = np.where(pref_px, ph_s[oz, oy, ox_nb], ph_s[oz, oy, ox])
                        pa_x = np.where(pref_px, ph_s[oz, oy, ox], ph_s[oz, oy, ox_nb])
                        cand, ov_ox = _safe_diff_sign_preserving(pb_x, pa_x, return_scaled=True)
                        ok_c = np.isfinite(cand)
                        if np.any(ok_c):
                            dphi_x[oz[ok_c], oy[ok_c], ox[ok_c]] = cand[ok_c]
                            has_x[oz[ok_c], oy[ok_c], ox[ok_c]] = True
                            if ov_px is not None:
                                ov_px[oz[ok_c], oy[ok_c], ox[ok_c]] = ov_ox[ok_c]

            if slab_bounded:
                if need_unc_r:
                    gy_mag_m = (np.abs((origin[1] + y_idx) * scale)[None, :] + np.abs(u_s_sl[:, 0:1]))[:, :, None]
                    gx_mag_m = (np.abs((origin[2] + x_idx) * scale)[None, :] + np.abs(u_s_sl[:, 1:2]))[:, None, :]
                    unc_ry_m = has_y & (np.abs(dy3) <= 1e-11 * gy_mag_m)
                    unc_rx_m = has_x & (np.abs(dx3) <= 1e-11 * gx_mag_m)
                    err_proj_m = (64.0 * 2.220446049250313e-16) * (
                        np.where(has_y, np.abs(dphi_y), 0.0) * gy_mag_m
                        + np.where(has_x, np.abs(dphi_x), 0.0) * gx_mag_m
                    )
                nz_py_pre = has_y & (dphi_y != 0.0) & (dy3 != 0.0)
                nz_px_pre = has_x & (dphi_x != 0.0) & (dx3 != 0.0)
                dphi_y *= dy3
                has_y &= (dy3 != 0.0)
                dphi_y[~has_y] = 0.0
                dphi_x *= dx3
                has_x &= (dx3 != 0.0)
                dphi_x[~has_x] = 0.0
                sub_dp_m |= (nz_py_pre & (np.abs(dphi_y) < 1e-300)) | (nz_px_pre & (np.abs(dphi_x) < 1e-300))
                canc_m = fg_fin & (
                    sub_dp_m
                    | (has_y & has_x & (np.abs(dphi_y + dphi_x) <= 1e-11 * (np.abs(dphi_y) + np.abs(dphi_x))))
                )
                if need_unc_r:
                    canc_m |= fg_fin & (unc_ry_m | unc_rx_m | ((has_y | has_x) & (np.abs(dphi_y + dphi_x) <= err_proj_m)))
                dphi_y += dphi_x
                proj = dphi_y
                if scale != 1.0:
                    proj *= scale
            else:
                gy_mag_m = (np.abs((origin[1] + y_idx) * scale)[None, :] + np.abs(uy[z0:z1, 0:1]))[:, :, None]
                gx_mag_m = (np.abs((origin[2] + x_idx) * scale)[None, :] + np.abs(uy[z0:z1, 1:2]))[:, None, :]
                # Apply common per-voxel 0.25 scaling across (dphi_y, dphi_x) whenever either
                # component overflowed subtraction so their relative ratio stays exact.
                unc_ry_m = has_y & (np.abs(dy3) <= 1e-11 * gy_mag_m)
                unc_rx_m = has_x & (np.abs(dx3) <= 1e-11 * gx_mag_m)
                dphi_y[~has_y] = 0.0
                dphi_x[~has_x] = 0.0
                if ov_py is not None and ov_px is not None and (np.any(ov_py) or np.any(ov_px)):
                    dphi_x[ov_py & (~ov_px)] *= 0.25
                    dphi_y[ov_px & (~ov_py)] *= 0.25
                dp_sc = np.maximum(np.abs(dphi_y), np.abs(dphi_x))
                dp_sc = np.where(dp_sc > 0.0, dp_sc, 1.0)
                r_sc = np.maximum(
                    np.where(has_y & np.isfinite(dy3), np.abs(dy3), 0.0),
                    np.where(has_x & np.isfinite(dx3), np.abs(dx3), 0.0),
                )
                r_sc = np.where(np.isfinite(r_sc) & (r_sc > 0.0), r_sc, 1.0)
                dy_u = np.where(has_y & np.isfinite(dy3) & (dy3 != 0.0), dy3 / r_sc, 0.0)
                dx_u = np.where(has_x & np.isfinite(dx3) & (dx3 != 0.0), dx3 / r_sc, 0.0)
                sub_r_u = (
                    (has_y & np.isfinite(dy3) & (dy3 != 0.0) & (dy_u == 0.0))
                    | (has_x & np.isfinite(dx3) & (dx3 != 0.0) & (dx_u == 0.0))
                )
                has_y &= (dy_u != 0.0)
                has_x &= (dx_u != 0.0)
                ty_u = (dphi_y / dp_sc) * dy_u
                tx_u = (dphi_x / dp_sc) * dx_u
                proj = ty_u + tx_u
                err_proj_u = (64.0 * 2.220446049250313e-16) * (
                    np.abs(dphi_y / dp_sc) * (gy_mag_m / r_sc)
                    + np.abs(dphi_x / dp_sc) * (gx_mag_m / r_sc)
                )
                canc_m = fg_fin & (
                    sub_dp_m
                    | sub_r_u
                    | unc_ry_m
                    | unc_rx_m
                    | ((has_y | has_x) & ((~np.isfinite(err_proj_u)) | (np.abs(proj) <= err_proj_u)))
                    | (has_y & has_x & (np.abs(proj) <= 1e-11 * (np.abs(ty_u) + np.abs(tx_u))))
                )
        if np.any(canc_m):
            sc_fr_o = Fraction(float(scale))
            oy_fr_o = Fraction(float(origin[1]))
            ox_fr_o = Fraction(float(origin[2]))
            cz_a, cy_a, cx_a = np.nonzero(canc_m)
            for iz_c, iy_c, ix_c in zip(cz_a, cy_a, cx_a):
                izc, iyc, ixc = int(iz_c), int(iy_c), int(ix_c)
                if not (math.isfinite(float(uy[z0 + izc, 0])) and math.isfinite(float(uy[z0 + izc, 1]))):
                    continue
                dy_fc = (oy_fr_o + iyc) * sc_fr_o - Fraction(float(uy[z0 + izc, 0]))
                dx_fc = (ox_fr_o + ixc) * sc_fr_o - Fraction(float(uy[z0 + izc, 1]))
                has_yp = (iyc + 1 < ny) and bool(fg_fin[izc, iyc + 1, ixc])
                has_ym = (iyc > 0) and bool(fg_fin[izc, iyc - 1, ixc])
                if has_yp and has_ym:
                    dpy_fc = (Fraction(float(ph_s[izc, iyc + 1, ixc])) - Fraction(float(ph_s[izc, iyc - 1, ixc]))) / 2
                elif has_yp and (not has_ym or dy_fc >= 0):
                    dpy_fc = Fraction(float(ph_s[izc, iyc + 1, ixc])) - Fraction(float(ph_s[izc, iyc, ixc]))
                elif has_ym:
                    dpy_fc = Fraction(float(ph_s[izc, iyc, ixc])) - Fraction(float(ph_s[izc, iyc - 1, ixc]))
                else:
                    dpy_fc = Fraction(0)
                has_xp = (ixc + 1 < nx) and bool(fg_fin[izc, iyc, ixc + 1])
                has_xm = (ixc > 0) and bool(fg_fin[izc, iyc, ixc - 1])
                if has_xp and has_xm:
                    dpx_fc = (Fraction(float(ph_s[izc, iyc, ixc + 1])) - Fraction(float(ph_s[izc, iyc, ixc - 1]))) / 2
                elif has_xp and (not has_xm or dx_fc >= 0):
                    dpx_fc = Fraction(float(ph_s[izc, iyc, ixc + 1])) - Fraction(float(ph_s[izc, iyc, ixc]))
                elif has_xm:
                    dpx_fc = Fraction(float(ph_s[izc, iyc, ixc])) - Fraction(float(ph_s[izc, iyc, ixc - 1]))
                else:
                    dpx_fc = Fraction(0)
                ex_pr = dpy_fc * dy_fc + dpx_fc * dx_fc
                if dy_fc != 0 and (has_yp or has_ym):
                    has_y[izc, iyc, ixc] = True
                if dx_fc != 0 and (has_xp or has_xm):
                    has_x[izc, iyc, ixc] = True
                if ex_pr == 0:
                    proj[izc, iyc, ixc] = 0.0
                else:
                    fp_r = float(ex_pr) if abs(ex_pr) <= _MAX_F64_FR else (1.0 if ex_pr > 0 else -1.0)
                    proj[izc, iyc, ixc] = fp_r if fp_r != 0.0 else (1e-300 if ex_pr > 0 else -1e-300)
        base_sel = fg_fin & (has_y | has_x) & np.isfinite(proj) & (proj != 0.0)
        if not np.any(base_sel):
            continue

        r_sel = base_sel & (bp_s >= bp_thr)
        if np.any(r_sel):
            has_ridge_nz = True
            rv = proj[r_sel]
            rb = bp_s[r_sel].astype(np.float64)
            rw = np.where(np.isfinite(rb) & (rb > 0.0), rb, 0.0)
            if first_nz_r == 0.0:
                nz_rw = rw > 0.0
                first_nz_r = float(rv[int(np.argmax(nz_rw))] if np.any(nz_rw) else rv[0])
            w_neg_r += float(np.sum(rw, where=rv < 0.0))
            w_pos_r += float(np.sum(rw, where=rv > 0.0))
            if (w_neg_r + w_pos_r) <= 0.0:
                zero_w_ridge_vals.append(rv)

        if not has_ridge_nz:
            has_fg_nz = True
            fv = proj[base_sel]
            fb = bp_s[base_sel].astype(np.float64)
            fw = np.where(np.isfinite(fb) & (fb > 0.0), fb, 0.0)
            if first_nz_f == 0.0:
                nz_fw = fw > 0.0
                first_nz_f = float(fv[int(np.argmax(nz_fw))] if np.any(nz_fw) else fv[0])
            w_neg_f += float(np.sum(fw, where=fv < 0.0))
            w_pos_f += float(np.sum(fw, where=fv > 0.0))
            if (w_neg_f + w_pos_f) <= 0.0:
                zero_w_fg_vals.append(fv)

    if has_ridge_nz:
        if (w_neg_r + w_pos_r) > 0.0:
            if w_neg_r > w_pos_r:
                sign_val = -1.0
            elif w_pos_r > w_neg_r:
                sign_val = 1.0
            else:
                sign_val = -1.0 if first_nz_r < 0.0 else 1.0
        else:
            _, med_r_fr = _exact_median_anchor(np.concatenate(zero_w_ridge_vals))
            if med_r_fr != 0:
                sign_val = 1.0 if med_r_fr > 0 else -1.0
            else:
                sign_val = -1.0 if first_nz_r < 0.0 else 1.0
    elif has_fg_nz:
        if (w_neg_f + w_pos_f) > 0.0:
            if w_neg_f > w_pos_f:
                sign_val = -1.0
            elif w_pos_f > w_neg_f:
                sign_val = 1.0
            else:
                sign_val = -1.0 if first_nz_f < 0.0 else 1.0
        else:
            _, med_f_fr = _exact_median_anchor(np.concatenate(zero_w_fg_vals))
            if med_f_fr != 0:
                sign_val = 1.0 if med_f_fr > 0 else -1.0
            else:
                sign_val = -1.0 if first_nz_f < 0.0 else 1.0
    else:
        # Zero foreground radial phase gradient anywhere in the tile:
        # 1) Prioritize ALL foreground-only evidence first: fg & fg face edges, then fg & fg
        #    3x3x3 diagonal edges (so unvisited background planes never override a diagonal fg).
        # 2) Only when phi is completely constant on fg itself, fall back to outward one-sided
        #    radial differences to active non-fg interpolation neighbors, then fg | fg face
        #    neighbors, then 3x3x3 non-fg diagonal corners of fg.
        sign_val = 1.0
        found_nz_diff = False
        edge_pairs = (
            ((slice(0, nz - 1), slice(None), slice(None)), (slice(1, nz), slice(None), slice(None))),
            ((slice(None), slice(0, ny - 1), slice(None)), (slice(None), slice(1, ny), slice(None))),
            ((slice(None), slice(None), slice(0, nx - 1)), (slice(None), slice(None), slice(1, nx))),
        )
        for axis_sl_a, axis_sl_b in edge_pairs:
            fg_e = fg[axis_sl_a] & fg[axis_sl_b]
            if not np.any(fg_e):
                continue
            dp_e = _safe_diff_sign_preserving(ph[axis_sl_b][fg_e], ph[axis_sl_a][fg_e])
            nz_e = np.isfinite(dp_e) & (dp_e != 0.0)
            if np.any(nz_e):
                sign_val = -1.0 if float(dp_e[int(np.argmax(nz_e))]) < 0.0 else 1.0
                found_nz_diff = True
                break
        if not found_nz_diff:
            # Canonical positive-leading diagonal directions (first nonzero component is +1),
            # checking outward radial projection on fg-fg diagonal pairs before index-order tie-break.
            diag_dirs = (
                (1, 0, 1), (1, 0, -1), (1, 1, 0), (1, -1, 0),
                (1, 1, 1), (1, 1, -1), (1, -1, 1), (1, -1, -1),
                (0, 1, 1), (0, 1, -1),
            )
            diag_pos = 0.0
            diag_neg = 0.0
            diag_first = 0.0
            for dz_d, dy_d, dx_d in diag_dirs:
                sa_z = slice(max(0, -dz_d), nz - max(0, dz_d))
                sb_z = slice(max(0, dz_d), nz - max(0, -dz_d))
                sa_y = slice(max(0, -dy_d), ny - max(0, dy_d))
                sb_y = slice(max(0, dy_d), ny - max(0, -dy_d))
                sa_x = slice(max(0, -dx_d), nx - max(0, dx_d))
                sb_x = slice(max(0, dx_d), nx - max(0, -dx_d))
                if sa_z.start >= sa_z.stop or sa_y.start >= sa_y.stop or sa_x.start >= sa_x.stop:
                    continue
                fg_d = fg[sa_z, sa_y, sa_x] & fg[sb_z, sb_y, sb_x]
                if not np.any(fg_d):
                    continue
                dp_d = _safe_diff_sign_preserving(ph[sb_z, sb_y, sb_x][fg_d], ph[sa_z, sa_y, sa_x][fg_d])
                nz_d = np.isfinite(dp_d) & (dp_d != 0.0)
                if not np.any(nz_d):
                    continue
                if dy_d != 0 or dx_d != 0:
                    iz_d, iy_d, ix_d = np.nonzero(fg_d)
                    iz_g = iz_d[nz_d] + sa_z.start
                    iy_g = iy_d[nz_d] + sa_y.start
                    ix_g = ix_d[nz_d] + sa_x.start
                    with np.errstate(over="ignore", invalid="ignore"):
                        ry_g, ov_ry = _safe_diff_sign_preserving(
                            (origin[1] + iy_g) * scale, uy[iz_g, 0], return_scaled=True
                        )
                        rx_g, ov_rx = _safe_diff_sign_preserving(
                            (origin[2] + ix_g) * scale, uy[iz_g, 1], return_scaled=True
                        )
                        if np.any(ov_ry) or np.any(ov_rx):
                            rx_g = np.where(ov_ry & (~ov_rx), rx_g * 0.25, rx_g)
                            ry_g = np.where(ov_rx & (~ov_ry), ry_g * 0.25, ry_g)
                        r_sc_d = np.maximum(
                            np.abs(ry_g) if dy_d != 0 else 0.0,
                            np.abs(rx_g) if dx_d != 0 else 0.0,
                        )
                        r_sc_d = np.where(np.isfinite(r_sc_d) & (r_sc_d > 0.0), r_sc_d, 1.0)
                        ry_du = ry_g / r_sc_d
                        rx_du = rx_g / r_sc_d
                        sub_r_d = (
                            ((dy_d != 0) & np.isfinite(ry_g) & (ry_g != 0.0) & (ry_du == 0.0))
                            | ((dx_d != 0) & np.isfinite(rx_g) & (rx_g != 0.0) & (rx_du == 0.0))
                        )
                        r_proj = dy_d * ry_du + dx_d * rx_du
                        r_proj_raw = dy_d * ry_g + dx_d * rx_g
                        pv = np.sign(dp_d[nz_d]) * r_proj
                        gy_mag_d = np.abs((origin[1] + iy_g) * scale) + np.abs(uy[iz_g, 0])
                        gx_mag_d = np.abs((origin[2] + ix_g) * scale) + np.abs(uy[iz_g, 1])
                        err_r_d = (64.0 * 2.220446049250313e-16) * (
                            (gy_mag_d if dy_d != 0 else 0.0) + (gx_mag_d if dx_d != 0 else 0.0)
                        )
                        canc_d = (
                            sub_r_d
                            | (~np.isfinite(r_proj))
                            | (~np.isfinite(r_proj_raw))
                            | (~np.isfinite(err_r_d))
                            | (np.abs(r_proj) <= 1e-11 * (np.abs(ry_du) + np.abs(rx_du)))
                            | (np.abs(r_proj_raw) <= err_r_d)
                            | ((dy_d != 0) & (np.abs(ry_g) <= 1e-11 * gy_mag_d))
                            | ((dx_d != 0) & (np.abs(rx_g) <= 1e-11 * gx_mag_d))
                        )
                    if np.any(canc_d):
                        sc_fr_d = Fraction(float(scale))
                        oy_fr_d = Fraction(float(origin[1]))
                        ox_fr_d = Fraction(float(origin[2]))
                        for j_cd in np.flatnonzero(canc_d):
                            jj = int(j_cd)
                            izj, iyj, ixj = int(iz_g[jj]), int(iy_g[jj]), int(ix_g[jj])
                            if not (math.isfinite(float(uy[izj, 0])) and math.isfinite(float(uy[izj, 1]))):
                                continue
                            ry_ex = (oy_fr_d + iyj) * sc_fr_d - Fraction(float(uy[izj, 0]))
                            rx_ex = (ox_fr_d + ixj) * sc_fr_d - Fraction(float(uy[izj, 1]))
                            rp_ex = dy_d * ry_ex + dx_d * rx_ex
                            dp_ex = (
                                Fraction(float(ph[izj + dz_d, iyj + dy_d, ixj + dx_d]))
                                - Fraction(float(ph[izj, iyj, ixj]))
                            )
                            prod_ex = dp_ex * rp_ex
                            pv[jj] = 1.0 if prod_ex > 0 else (-1.0 if prod_ex < 0 else 0.0)
                    ok_pv = np.isfinite(pv) & (pv != 0.0)
                    if np.any(ok_pv):
                        pvv = pv[ok_pv]
                        if diag_first == 0.0:
                            diag_first = float(pvv[0])
                        diag_pos += float((pvv > 0.0).sum())
                        diag_neg += float((pvv < 0.0).sum())
            if (diag_pos + diag_neg) > 0.0:
                if diag_neg > diag_pos:
                    sign_val = -1.0
                elif diag_pos > diag_neg:
                    sign_val = 1.0
                else:
                    sign_val = -1.0 if diag_first < 0.0 else 1.0
                found_nz_diff = True
            else:
                for dz_d, dy_d, dx_d in diag_dirs:
                    sa_z = slice(max(0, -dz_d), nz - max(0, dz_d))
                    sb_z = slice(max(0, dz_d), nz - max(0, -dz_d))
                    sa_y = slice(max(0, -dy_d), ny - max(0, dy_d))
                    sb_y = slice(max(0, dy_d), ny - max(0, -dy_d))
                    sa_x = slice(max(0, -dx_d), nx - max(0, dx_d))
                    sb_x = slice(max(0, dx_d), nx - max(0, -dx_d))
                    if sa_z.start >= sa_z.stop or sa_y.start >= sa_y.stop or sa_x.start >= sa_x.stop:
                        continue
                    fg_d = fg[sa_z, sa_y, sa_x] & fg[sb_z, sb_y, sb_x]
                    if not np.any(fg_d):
                        continue
                    dp_d = _safe_diff_sign_preserving(ph[sb_z, sb_y, sb_x][fg_d], ph[sa_z, sa_y, sa_x][fg_d])
                    nz_d = np.isfinite(dp_d) & (dp_d != 0.0)
                    if np.any(nz_d):
                        sign_val = -1.0 if float(dp_d[int(np.argmax(nz_d))]) < 0.0 else 1.0
                        found_nz_diff = True
                        break
        if not found_nz_diff:
            os_pos = 0.0
            os_neg = 0.0
            os_first = 0.0
            for z0 in range(0, nz, slab):
                z1 = min(nz, z0 + slab)
                fg_s = fg[z0:z1]
                if not np.any(fg_s):
                    continue
                ph_s = ph[z0:z1]
                fin_s = np.isfinite(ph_s)
                fg_f = fg_s & fin_s
                if not np.any(fg_f):
                    continue
                with np.errstate(over="ignore", invalid="ignore"):
                    dy3_raw, ov_oy_r = _safe_diff_sign_preserving(
                        (origin[1] + y_idx) * scale, uy[z0:z1, 0:1], return_scaled=True
                    )
                    dx3_raw, ov_ox_r = _safe_diff_sign_preserving(
                        (origin[2] + x_idx) * scale, uy[z0:z1, 1:2], return_scaled=True
                    )
                    dy3_raw = dy3_raw[:, :, None]
                    dx3_raw = dx3_raw[:, None, :]
                    if np.any(ov_oy_r) or np.any(ov_ox_r):
                        o_yr = ov_oy_r[:, :, None]
                        o_xr = ov_ox_r[:, None, :]
                        dy3_raw = np.where(o_xr & (~o_yr), dy3_raw * 0.25, dy3_raw)
                        dx3_raw = np.where(o_yr & (~o_xr), dx3_raw * 0.25, dx3_raw)
                    r_sc_o = np.maximum(np.abs(dy3_raw), np.abs(dx3_raw))
                    r_sc_o = np.where(np.isfinite(r_sc_o) & (r_sc_o > 0.0), r_sc_o, 1.0)
                    dy3 = np.where(np.isfinite(dy3_raw), dy3_raw / r_sc_o, 0.0)
                    dx3 = np.where(np.isfinite(dx3_raw), dx3_raw / r_sc_o, 0.0)
                    sub_r_os = (
                        (np.isfinite(dy3_raw) & (dy3_raw != 0.0) & (dy3 == 0.0))
                        | (np.isfinite(dx3_raw) & (dx3_raw != 0.0) & (dx3 == 0.0))
                    )
                    os_dy = np.zeros_like(ph_s)
                    os_dx = np.zeros_like(ph_s)
                    ov_os_y = np.zeros(ph_s.shape, dtype=bool)
                    ov_os_x = np.zeros(ph_s.shape, dtype=bool)
                    has_oy = np.zeros(ph_s.shape, dtype=bool)
                    has_ox = np.zeros(ph_s.shape, dtype=bool)
                    if ny >= 2:
                        step_y, ov_sy = _safe_diff_sign_preserving(ph_s[:, 1:, :], ph_s[:, :-1, :], return_scaled=True)
                        dy_p = np.zeros_like(ph_s)
                        dy_p[:, :-1, :] = step_y
                        ov_yp = np.zeros(ph_s.shape, dtype=bool)
                        ov_yp[:, :-1, :] = ov_sy
                        ok_yp = np.zeros(ph_s.shape, dtype=bool)
                        ok_yp[:, :-1, :] = fin_s[:, 1:, :] & np.isfinite(step_y)
                        dy_m = np.zeros_like(ph_s)
                        dy_m[:, 1:, :] = step_y
                        ov_ym = np.zeros(ph_s.shape, dtype=bool)
                        ov_ym[:, 1:, :] = ov_sy
                        ok_ym = np.zeros(ph_s.shape, dtype=bool)
                        ok_ym[:, 1:, :] = fin_s[:, :-1, :] & np.isfinite(step_y)
                        use_yp = (dy3 > 0.0) & ok_yp
                        use_ym = (dy3 < 0.0) & ok_ym
                        os_dy = np.where(use_yp, dy_p, np.where(use_ym, dy_m, 0.0))
                        ov_os_y = np.where(use_yp, ov_yp, np.where(use_ym, ov_ym, False))
                        has_oy = use_yp | use_ym
                    if nx >= 2:
                        step_x, ov_sx = _safe_diff_sign_preserving(ph_s[:, :, 1:], ph_s[:, :, :-1], return_scaled=True)
                        dx_p = np.zeros_like(ph_s)
                        dx_p[:, :, :-1] = step_x
                        ov_xp = np.zeros(ph_s.shape, dtype=bool)
                        ov_xp[:, :, :-1] = ov_sx
                        ok_xp = np.zeros(ph_s.shape, dtype=bool)
                        ok_xp[:, :, :-1] = fin_s[:, :, 1:] & np.isfinite(step_x)
                        dx_m = np.zeros_like(ph_s)
                        dx_m[:, :, 1:] = step_x
                        ov_xm = np.zeros(ph_s.shape, dtype=bool)
                        ov_xm[:, :, 1:] = ov_sx
                        ok_xm = np.zeros(ph_s.shape, dtype=bool)
                        ok_xm[:, :, 1:] = fin_s[:, :, :-1] & np.isfinite(step_x)
                        use_xp = (dx3 > 0.0) & ok_xp
                        use_xm = (dx3 < 0.0) & ok_xm
                        os_dx = np.where(use_xp, dx_p, np.where(use_xm, dx_m, 0.0))
                        ov_os_x = np.where(use_xp, ov_xp, np.where(use_xm, ov_xm, False))
                        has_ox = use_xp | use_xm
                    if np.any(ov_os_y) or np.any(ov_os_x):
                        os_dx = np.where(ov_os_y & (~ov_os_x), os_dx * 0.25, os_dx)
                        os_dy = np.where(ov_os_x & (~ov_os_y), os_dy * 0.25, os_dy)
                    dp_sc_o = np.maximum(np.abs(os_dy), np.abs(os_dx))
                    dp_sc_o = np.where(np.isfinite(dp_sc_o) & (dp_sc_o > 0.0), dp_sc_o, 1.0)
                    ty_os = (os_dy / dp_sc_o) * dy3
                    tx_os = (os_dx / dp_sc_o) * dx3
                    os_p = ty_os + tx_os
                    has_os = has_oy | has_ox
                    gy_mag_os = (np.abs((origin[1] + y_idx) * scale)[None, :] + np.abs(uy[z0:z1, 0:1]))[:, :, None]
                    gx_mag_os = (np.abs((origin[2] + x_idx) * scale)[None, :] + np.abs(uy[z0:z1, 1:2]))[:, None, :]
                    err_os = (64.0 * 2.220446049250313e-16) * (
                        np.abs(os_dy / dp_sc_o) * (gy_mag_os / r_sc_o)
                        + np.abs(os_dx / dp_sc_o) * (gx_mag_os / r_sc_o)
                    )
                    unc_r_os = (
                        (np.abs(dy3_raw) <= 1e-11 * gy_mag_os)
                        | (np.abs(dx3_raw) <= 1e-11 * gx_mag_os)
                    )
                    canc_os = fg_f & (
                        sub_r_os
                        | unc_r_os
                        | (has_os & ((~np.isfinite(err_os)) | (np.abs(os_p) <= err_os)))
                        | (has_oy & has_ox & ((~np.isfinite(os_p)) | (np.abs(os_p) <= 1e-11 * (np.abs(ty_os) + np.abs(tx_os)))))
                    )
                if np.any(canc_os):
                    sc_fr_os = Fraction(float(scale))
                    oy_fr_os = Fraction(float(origin[1]))
                    ox_fr_os = Fraction(float(origin[2]))
                    cz_o, cy_o, cx_o = np.nonzero(canc_os)
                    for iz_o, iy_o, ix_o in zip(cz_o, cy_o, cx_o):
                        izo, iyo, ixo = int(iz_o), int(iy_o), int(ix_o)
                        if not (math.isfinite(float(uy[z0 + izo, 0])) and math.isfinite(float(uy[z0 + izo, 1]))):
                            continue
                        dy_fo = (oy_fr_os + iyo) * sc_fr_os - Fraction(float(uy[z0 + izo, 0]))
                        dx_fo = (ox_fr_os + ixo) * sc_fr_os - Fraction(float(uy[z0 + izo, 1]))
                        used_ex = False
                        if dy_fo > 0 and iyo + 1 < ny and bool(fin_s[izo, iyo + 1, ixo]):
                            dpy_fo = Fraction(float(ph_s[izo, iyo + 1, ixo])) - Fraction(float(ph_s[izo, iyo, ixo]))
                            used_ex = True
                        elif dy_fo < 0 and iyo > 0 and bool(fin_s[izo, iyo - 1, ixo]):
                            dpy_fo = Fraction(float(ph_s[izo, iyo, ixo])) - Fraction(float(ph_s[izo, iyo - 1, ixo]))
                            used_ex = True
                        else:
                            dpy_fo = Fraction(0)
                        if dx_fo > 0 and ixo + 1 < nx and bool(fin_s[izo, iyo, ixo + 1]):
                            dpx_fo = Fraction(float(ph_s[izo, iyo, ixo + 1])) - Fraction(float(ph_s[izo, iyo, ixo]))
                            used_ex = True
                        elif dx_fo < 0 and ixo > 0 and bool(fin_s[izo, iyo, ixo - 1]):
                            dpx_fo = Fraction(float(ph_s[izo, iyo, ixo])) - Fraction(float(ph_s[izo, iyo, ixo - 1]))
                            used_ex = True
                        else:
                            dpx_fo = Fraction(0)
                        ex_os = dpy_fo * dy_fo + dpx_fo * dx_fo
                        has_os[izo, iyo, ixo] = used_ex
                        os_p[izo, iyo, ixo] = 1.0 if ex_os > 0 else (-1.0 if ex_os < 0 else 0.0)
                sel_os = fg_f & has_os & np.isfinite(os_p) & (os_p != 0.0)
                if np.any(sel_os):
                    ov = os_p[sel_os]
                    if os_first == 0.0:
                        os_first = float(ov[0])
                    os_pos += float((ov > 0.0).sum())
                    os_neg += float((ov < 0.0).sum())
            if (os_pos + os_neg) > 0.0:
                if os_neg > os_pos:
                    sign_val = -1.0
                elif os_pos > os_neg:
                    sign_val = 1.0
                else:
                    sign_val = -1.0 if os_first < 0.0 else 1.0
                found_nz_diff = True
        if not found_nz_diff:
            for axis_sl_a, axis_sl_b in edge_pairs:
                fg_e = fg[axis_sl_a] | fg[axis_sl_b]
                if not np.any(fg_e):
                    continue
                dp_e = _safe_diff_sign_preserving(ph[axis_sl_b][fg_e], ph[axis_sl_a][fg_e])
                nz_e = np.isfinite(dp_e) & (dp_e != 0.0)
                if np.any(nz_e):
                    sign_val = -1.0 if float(dp_e[int(np.argmax(nz_e))]) < 0.0 else 1.0
                    found_nz_diff = True
                    break
        if not found_nz_diff:
            for dz_d in (-1, 0, 1):
                for dy_d in (-1, 0, 1):
                    for dx_d in (-1, 0, 1):
                        if abs(dz_d) + abs(dy_d) + abs(dx_d) < 2:
                            continue
                        sa_z = slice(max(0, -dz_d), nz - max(0, dz_d))
                        sb_z = slice(max(0, dz_d), nz - max(0, -dz_d))
                        sa_y = slice(max(0, -dy_d), ny - max(0, dy_d))
                        sb_y = slice(max(0, dy_d), ny - max(0, -dy_d))
                        sa_x = slice(max(0, -dx_d), nx - max(0, dx_d))
                        sb_x = slice(max(0, dx_d), nx - max(0, -dx_d))
                        if sa_z.start >= sa_z.stop or sa_y.start >= sa_y.stop or sa_x.start >= sa_x.stop:
                            continue
                        fg_d = fg[sa_z, sa_y, sa_x]
                        if not np.any(fg_d):
                            continue
                        dp_d = _safe_diff_sign_preserving(ph[sb_z, sb_y, sb_x][fg_d], ph[sa_z, sa_y, sa_x][fg_d])
                        nz_d = np.isfinite(dp_d) & (dp_d != 0.0)
                        if np.any(nz_d):
                            sign_val = -1.0 if float(dp_d[int(np.argmax(nz_d))]) < 0.0 else 1.0
                            found_nz_diff = True
                            break
                    if found_nz_diff:
                        break
                if found_nz_diff:
                    break

    if not compute_centering:
        return sign_val

    # Build an exact rational centering offset ``offset_fr`` so ``centered(p) = sgn * phi(p) - offset_fr``
    # is BOTH translation-invariant modulo Z and bit-exact Z_2 sign-equivariant.
    sgn_f = Fraction(-1) if sign_val < 0.0 else Fraction(1)
    anchor_med_fr = med_fr
    if w_sum_hi > 1e-4:
        sm_use, cm_use, w_use, ref_use, best_use = sm_hi * sign_val, cm_hi, w_sum_hi, ref_hi, best_ph_hi
        if ridge_med_hi_fr is not None:
            anchor_med_fr = ridge_med_hi_fr
        elif ridge_med_hi_vals:
            _, anchor_med_fr = _exact_median_anchor(
                ridge_med_hi_vals[0] if len(ridge_med_hi_vals) == 1 else np.concatenate(ridge_med_hi_vals)
            )
    elif w_sum_fb > 1e-6:
        sm_use, cm_use, w_use, ref_use, best_use = sm_fb * sign_val, cm_fb, w_sum_fb, ref_fb, best_ph_fb
        if ridge_med_fb_fr is not None:
            anchor_med_fr = ridge_med_fb_fr
        elif ridge_med_fb_vals:
            _, anchor_med_fr = _exact_median_anchor(
                ridge_med_fb_vals[0] if len(ridge_med_fb_vals) == 1 else np.concatenate(ridge_med_fb_vals)
            )
    else:
        sm_use = cm_use = w_use = ref_use = best_use = 0.0

    if w_use > 1e-6:
        if (sm_use * sm_use + cm_use * cm_use) > 1e-12 * (w_use * w_use):
            if sm_use == 0.0:
                sm_use = 0.0
            c_delta = math.atan2(sm_use, cm_use) / math.tau
            raw_offset_fr = sgn_f * Fraction(ref_use) + Fraction(c_delta)
        else:
            raw_offset_fr = sgn_f * Fraction(best_use)
    elif has_any_fg_fin:
        raw_offset_fr = sgn_f * med_fr
    else:
        raw_offset_fr = Fraction(0)

    # Shift raw_offset_fr by an exact integer K toward a representable robust anchor: use the
    # ridge median when it leaves >= 0.5*DBL_MAX headroom (preserving O(1) rays against a +/-2^1023
    # background), falling back to the foreground median (or 0) when the sole ridge voxel is an
    # extreme outlier like -DBL_MAX so valid foreground samples stay representable in binary64.
    half_max_fr = _MAX_F64_FR / 2
    if abs(anchor_med_fr) > half_max_fr:
        anchor_med_fr = med_fr if abs(med_fr) <= half_max_fr else Fraction(0)
    k_int = round(raw_offset_fr - sgn_f * anchor_med_fr)
    offset_fr = raw_offset_fr - Fraction(k_int)
    raw_shift_int = round(sgn_f * offset_fr)
    if abs(raw_shift_int) > _MAX_F64_FR:
        raw_shift_int = round(anchor_med_fr)
    raw_shift = float(raw_shift_int)
    # Compute c_ridge relative to the ACTUAL binary64 raw_shift (not raw_shift_int) so large
    # integer medians (e.g. 2^60 + 128 rounding to 2^60) preserve exact centering residuals.
    c_ridge = float(offset_fr - sgn_f * Fraction(raw_shift))
    return sign_val, all_finite, raw_shift, c_ridge, offset_fr, has_any_fg_fin, phi_bounded


def orient_tile_phase_outward(
    phi: np.ndarray,
    band_p: np.ndarray,
    fg_mask: np.ndarray,
    tile_origin_zyx: Sequence[int] | np.ndarray,
    umbilicus_fn: Callable[[Any], np.ndarray],
    coord_scale: float = 1.0,
    band_thresh: float = 0.3,
) -> tuple[np.ndarray, float]:
    """Resolve the per-tile ``Z_2`` sign ambiguity (``±phi``) so ``phi`` grows radially outward."""

    ph = np.asarray(phi, dtype=np.float64)
    bp_in = np.asarray(band_p)
    bp = bp_in if bp_in.dtype == np.float32 else np.asarray(bp_in, dtype=np.float64)
    fg = np.asarray(fg_mask, dtype=bool)
    if ph.shape != bp.shape or ph.shape != fg.shape:
        raise ValueError(f"phi/band_p/fg_mask shape mismatch: {ph.shape}, {bp.shape}, {fg.shape}")
    if ph.ndim != 3:
        raise ValueError(f"phi must be 3D, got {ph.shape}")
    scale = float(coord_scale)
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"coord_scale must be a positive finite float, got {coord_scale!r}")
    origin = np.asarray(tile_origin_zyx, dtype=np.float64).reshape(3)
    sign_val = _orient_tile_phase_sign(ph, bp, fg, origin, umbilicus_fn, scale, float(band_thresh))
    return ph * sign_val, sign_val


def _lerp_safe_extreme(
    a: np.ndarray,
    b: np.ndarray,
    t: np.ndarray,
    t1: np.ndarray | None = None,
) -> np.ndarray:
    """Overflow-free convex lerp preserving both endpoint weights ``t1`` and ``t`` independently."""

    w0 = (1.0 - t) if t1 is None else t1
    with np.errstate(over="ignore", invalid="ignore"):
        out = a * w0 + b * t
    out = np.where(t == 0.0, a, out)
    out = np.where(w0 == 0.0, b, out)
    return out


_MAX_F64_FR = Fraction(float(np.finfo(np.float64).max))


def _safe_abs_float(fr: Fraction) -> float:
    a = abs(fr)
    if a > _MAX_F64_FR:
        return float("inf")
    return float(a)


def _lerp_no_nan(
    a: np.ndarray,
    b: np.ndarray,
    t: np.ndarray,
    *,
    t1: np.ndarray | None = None,
    exact_lo: np.ndarray | None = None,
    exact_hi: np.ndarray | None = None,
) -> np.ndarray:
    """Linear interpolation that never propagates NaN or overflow from a truly zero-weight endpoint."""

    w0 = (1.0 - t) if t1 is None else t1
    with np.errstate(over="ignore", invalid="ignore"):
        out = a * w0 + b * t
    lo_mask = (t == 0.0) if exact_lo is None else exact_lo
    hi_mask = (w0 == 0.0) if exact_hi is None else exact_hi
    out = np.where(lo_mask, a, out)
    out = np.where(hi_mask, b, out)
    return out


def _sample_trilinear(
    vol_flat: np.ndarray,
    shape: tuple[int, int, int],
    pos: np.ndarray,
    *,
    all_finite: bool | None = None,
    origin_shift: np.ndarray | None = None,
    return_cmax: bool = False,
    affine: tuple[float, float, float] | None = None,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Trilinear sample ``vol_flat = vol.ravel()`` at zyx positions ``pos`` ``(N, 3)``.

    Preserves ``float64`` precision when ``vol_flat`` is ``float64``, supports integer
    ``origin_shift`` (evaluating ``floor(pos) - origin_shift`` without subtracting ``origin``
    first so sub-ULP displacements near 0 are preserved), ignores only truly zero-weight
    ``NaN`` neighbours, and optionally applies ``(c - raw_shift) * sign_val - c_ridge`` to
    gathered float64 corners via ``affine`` without allocating a full shifted tile copy.
    """

    nz, ny, nx = (int(v) for v in shape)
    if nz < 2 or ny < 2 or nx < 2:
        raise ValueError(f"_sample_trilinear needs every axis >= 2, got {shape}")
    # Always evaluate trilinear interpolation in float64 so float32 volumes with extreme
    # endpoints (e.g. [-FLT_MAX, +FLT_MAX]) or ULP-sensitive slopes (e.g. [-1, 3+2^-22]) never
    # overflow or round away sub-ULP slopes before root certification.
    dtype = np.float64
    need_cast = vol_flat.dtype != np.float64
    if affine is not None:
        aff_sh, aff_sgn, aff_cr = float(affine[0]), float(affine[1]), float(affine[2])
        has_aff = (aff_sh != 0.0) or (aff_sgn < 0.0) or (aff_cr != 0.0)
    else:
        aff_sh, aff_sgn, aff_cr = 0.0, 1.0, 0.0
        has_aff = False

    def _apply_aff(c_arr: np.ndarray) -> np.ndarray:
        if aff_sh != 0.0:
            c_arr -= aff_sh
        if aff_sgn < 0.0:
            c_arr *= -1.0
        if aff_cr != 0.0:
            c_arr -= aff_cr
        return c_arr
    out = np.empty(pos.shape[0], dtype=dtype)
    cmax = np.empty(pos.shape[0], dtype=dtype) if return_cmax else None
    if pos.shape[0] == 0:
        return (out, cmax) if return_cmax else out
    osh = np.zeros(3, dtype=np.int64) if origin_shift is None else np.asarray(origin_shift, dtype=np.int64)
    if osh.ndim == 1:
        osh_row: np.ndarray | None = None
        lo_lim = osh.astype(dtype)
        hi_lim = (osh + np.array([nz - 1, ny - 1, nx - 1], dtype=np.int64)).astype(dtype)
    else:
        osh_row = osh
        lo_lim = None
        hi_lim = None
    plane = ny * nx
    is_fin = bool(np.isfinite(vol_flat).all()) if all_finite is None else bool(all_finite)
    for lo in range(0, pos.shape[0], _SAMPLE_CHUNK):
        hi = min(pos.shape[0], lo + _SAMPLE_CHUNK)
        if osh_row is None:
            p = np.clip(np.asarray(pos[lo:hi], dtype=dtype), lo_lim, hi_lim)
            o_sl = osh[None, :]
        else:
            o_sl = osh_row[lo:hi]
            p = np.clip(
                np.asarray(pos[lo:hi], dtype=dtype),
                o_sl.astype(dtype),
                (o_sl + np.array([nz - 1, ny - 1, nx - 1], dtype=np.int64)).astype(dtype),
            )
        pf = np.floor(p).astype(np.int64) - o_sl
        np.clip(pf, 0, np.array([nz - 2, ny - 2, nx - 2], dtype=np.int64), out=pf)
        iz, iy, ix = pf[:, 0], pf[:, 1], pf[:, 2]
        g_lo = (pf + o_sl).astype(dtype)
        f_loc = p - g_lo
        np.clip(f_loc, 0.0, 1.0, out=f_loc)
        if is_fin and not np.any(p < 0.0):
            f1_loc = 1.0 - f_loc
            g_hi = None
        else:
            g_hi = (pf + o_sl + 1).astype(dtype)
            f1_loc = g_hi - p
            np.clip(f1_loc, 0.0, 1.0, out=f1_loc)
        fz, fy, fx = f_loc[:, 0], f_loc[:, 1], f_loc[:, 2]
        fz1, fy1, fx1 = f1_loc[:, 0], f1_loc[:, 1], f1_loc[:, 2]
        base = (iz * ny + iy) * nx + ix
        if need_cast:
            c000 = vol_flat[base].astype(np.float64)
            c001 = vol_flat[base + 1].astype(np.float64)
            c010 = vol_flat[base + nx].astype(np.float64)
            c011 = vol_flat[base + nx + 1].astype(np.float64)
        else:
            c000 = vol_flat[base]
            c001 = vol_flat[base + 1]
            c010 = vol_flat[base + nx]
            c011 = vol_flat[base + nx + 1]
        if has_aff:
            with np.errstate(over="ignore", invalid="ignore"):
                c000 = _apply_aff(c000)
                c001 = _apply_aff(c001)
                c010 = _apply_aff(c010)
                c011 = _apply_aff(c011)
        if is_fin:
            need_cm = (cmax is not None) or (vol_flat.dtype != np.float32) or has_aff
            if need_cm:
                cm_lo = np.maximum(
                    np.maximum(np.abs(c000), np.abs(c001)),
                    np.maximum(np.abs(c010), np.abs(c011)),
                )
            else:
                cm_lo = None
            if cm_lo is not None and np.any(cm_lo > 1e290):
                c00 = _lerp_safe_extreme(c000, c001, fx, fx1)
                c01 = _lerp_safe_extreme(c010, c011, fx, fx1)
                low = _lerp_safe_extreme(c00, c01, fy, fy1)
            else:
                c00 = c000 * fx1 + c001 * fx
                c01 = c010 * fx1 + c011 * fx
                low = c00 * fy1 + c01 * fy
            nz_fz = fz != dtype(0.0)
            if not np.any(nz_fz):
                out[lo:hi] = low
                if cmax is not None:
                    cmax[lo:hi] = cm_lo
            elif np.all(nz_fz):
                up = base + plane
                if need_cast:
                    c100 = vol_flat[up].astype(np.float64)
                    c101 = vol_flat[up + 1].astype(np.float64)
                    c110 = vol_flat[up + nx].astype(np.float64)
                    c111 = vol_flat[up + nx + 1].astype(np.float64)
                else:
                    c100 = vol_flat[up]
                    c101 = vol_flat[up + 1]
                    c110 = vol_flat[up + nx]
                    c111 = vol_flat[up + nx + 1]
                if has_aff:
                    with np.errstate(over="ignore", invalid="ignore"):
                        c100 = _apply_aff(c100)
                        c101 = _apply_aff(c101)
                        c110 = _apply_aff(c110)
                        c111 = _apply_aff(c111)
                if need_cm:
                    cm_hi = np.maximum(
                        np.maximum(np.abs(c100), np.abs(c101)),
                        np.maximum(np.abs(c110), np.abs(c111)),
                    )
                else:
                    cm_hi = None
                if cm_hi is not None and (np.any(cm_hi > 1e290) or np.any(cm_lo > 1e290)):
                    c10 = _lerp_safe_extreme(c100, c101, fx, fx1)
                    c11 = _lerp_safe_extreme(c110, c111, fx, fx1)
                    high = _lerp_safe_extreme(c10, c11, fy, fy1)
                    out[lo:hi] = _lerp_safe_extreme(low, high, fz, fz1)
                else:
                    c10 = c100 * fx1 + c101 * fx
                    c11 = c110 * fx1 + c111 * fx
                    high = c10 * fy1 + c11 * fy
                    out[lo:hi] = low * fz1 + high * fz
                if cmax is not None:
                    cmax[lo:hi] = np.maximum(cm_lo, cm_hi)
            else:
                out_sl = low
                up = base[nz_fz] + plane
                fx_n = fx[nz_fz]
                fy_n = fy[nz_fz]
                fx_n1 = fx1[nz_fz]
                fy_n1 = fy1[nz_fz]
                fz_n = fz[nz_fz]
                fz_n1 = fz1[nz_fz]
                if need_cast:
                    c100 = vol_flat[up].astype(np.float64)
                    c101 = vol_flat[up + 1].astype(np.float64)
                    c110 = vol_flat[up + nx].astype(np.float64)
                    c111 = vol_flat[up + nx + 1].astype(np.float64)
                else:
                    c100 = vol_flat[up]
                    c101 = vol_flat[up + 1]
                    c110 = vol_flat[up + nx]
                    c111 = vol_flat[up + nx + 1]
                if has_aff:
                    with np.errstate(over="ignore", invalid="ignore"):
                        c100 = _apply_aff(c100)
                        c101 = _apply_aff(c101)
                        c110 = _apply_aff(c110)
                        c111 = _apply_aff(c111)
                if need_cm:
                    cm_hi = np.maximum(
                        np.maximum(np.abs(c100), np.abs(c101)),
                        np.maximum(np.abs(c110), np.abs(c111)),
                    )
                else:
                    cm_hi = None
                if cm_hi is not None and (np.any(cm_hi > 1e290) or np.any(cm_lo[nz_fz] > 1e290)):
                    c10 = _lerp_safe_extreme(c100, c101, fx_n, fx_n1)
                    c11 = _lerp_safe_extreme(c110, c111, fx_n, fx_n1)
                    high = _lerp_safe_extreme(c10, c11, fy_n, fy_n1)
                    out_sl[nz_fz] = _lerp_safe_extreme(low[nz_fz], high, fz_n, fz_n1)
                else:
                    c10 = c100 * fx_n1 + c101 * fx_n
                    c11 = c110 * fx_n1 + c111 * fx_n
                    high = c10 * fy_n1 + c11 * fy_n
                    out_sl[nz_fz] = low[nz_fz] * fz_n1 + high * fz_n
                out[lo:hi] = out_sl
                if cmax is not None:
                    cm_lo[nz_fz] = np.maximum(cm_lo[nz_fz], cm_hi)
                    cmax[lo:hi] = cm_lo
        else:
            gz0, gy0, gx0 = g_lo[:, 0], g_lo[:, 1], g_lo[:, 2]
            gz1, gy1, gx1 = g_hi[:, 0], g_hi[:, 1], g_hi[:, 2]
            up = base + plane
            if need_cast:
                c100 = vol_flat[up].astype(np.float64)
                c101 = vol_flat[up + 1].astype(np.float64)
                c110 = vol_flat[up + nx].astype(np.float64)
                c111 = vol_flat[up + nx + 1].astype(np.float64)
            else:
                c100 = vol_flat[up]
                c101 = vol_flat[up + 1]
                c110 = vol_flat[up + nx]
                c111 = vol_flat[up + nx + 1]
            if has_aff:
                with np.errstate(over="ignore", invalid="ignore"):
                    c100 = _apply_aff(c100)
                    c101 = _apply_aff(c101)
                    c110 = _apply_aff(c110)
                    c111 = _apply_aff(c111)
            x_lo, x_hi = p[:, 2] <= gx0, p[:, 2] >= gx1
            y_lo, y_hi = p[:, 1] <= gy0, p[:, 1] >= gy1
            z_lo, z_hi = p[:, 0] <= gz0, p[:, 0] >= gz1
            c00 = _lerp_no_nan(c000, c001, fx, t1=fx1, exact_lo=x_lo, exact_hi=x_hi)
            c01 = _lerp_no_nan(c010, c011, fx, t1=fx1, exact_lo=x_lo, exact_hi=x_hi)
            c10 = _lerp_no_nan(c100, c101, fx, t1=fx1, exact_lo=x_lo, exact_hi=x_hi)
            c11 = _lerp_no_nan(c110, c111, fx, t1=fx1, exact_lo=x_lo, exact_hi=x_hi)
            low = _lerp_no_nan(c00, c01, fy, t1=fy1, exact_lo=y_lo, exact_hi=y_hi)
            high = _lerp_no_nan(c10, c11, fy, t1=fy1, exact_lo=y_lo, exact_hi=y_hi)
            out[lo:hi] = _lerp_no_nan(low, high, fz, t1=fz1, exact_lo=z_lo, exact_hi=z_hi)
            if cmax is not None:
                cm = np.zeros(hi - lo, dtype=dtype)
                for cv in (c000, c001, c010, c011, c100, c101, c110, c111):
                    av = np.abs(cv)
                    cm = np.maximum(cm, np.where(np.isfinite(av), av, dtype(0.0)))
                cmax[lo:hi] = cm
    return (out, cmax) if return_cmax else out


def _sample_nearest(
    vol_flat: np.ndarray,
    shape: tuple[int, int, int],
    pos: np.ndarray,
    *,
    origin_shift: np.ndarray | None = None,
) -> np.ndarray:
    """Nearest-neighbour sample ``vol_flat = vol.ravel()`` preserving its dtype at zyx positions ``(N, 3)``."""

    nz, ny, nx = (int(v) for v in shape)
    out = np.empty(pos.shape[0], dtype=vol_flat.dtype)
    osh = np.zeros(3, dtype=np.int64) if origin_shift is None else np.asarray(origin_shift, dtype=np.int64)
    hi_lim = np.array([nz - 1, ny - 1, nx - 1], dtype=np.int64)
    for lo in range(0, pos.shape[0], _SAMPLE_CHUNK):
        hi = min(pos.shape[0], lo + _SAMPLE_CHUNK)
        o_sl = osh[None, :] if osh.ndim == 1 else osh[lo:hi]
        p = np.rint(np.asarray(pos[lo:hi], dtype=np.float64)).astype(np.int64) - o_sl
        p = np.clip(p, 0, hi_lim)
        flat = (p[:, 0] * ny + p[:, 1]) * nx + p[:, 2]
        out[lo:hi] = vol_flat[flat]
    return out


def _float_diff_rat(a: float, b: float) -> tuple[int, int]:
    """Exact rational ``a - b == num / den`` with ``den > 0`` a power of 2 (zero ``gcd``)."""

    na, da = a.as_integer_ratio()
    nb, db = b.as_integer_ratio()
    if da == db:
        return na - nb, da
    if da > db:
        return na - nb * (da // db), da
    return na * (db // da) - nb, db


def _exact_floor_div(vals: np.ndarray, scale: float) -> np.ndarray:
    """Exact ``floor(vals / scale)`` in binary64-rational arithmetic for ``scale != 1.0``."""

    q_f = vals / scale
    out = np.floor(q_f).astype(np.int64)
    if scale == 1.0:
        return out
    near = np.abs(q_f - np.rint(q_f)) <= 1e-11 * np.maximum(1.0, np.abs(q_f))
    if not np.any(near):
        return out
    sc_fr = Fraction(float(scale))
    cache: dict[float, int] = {}
    flat_v = vals.ravel()
    flat_o = out.ravel()
    for ii in np.flatnonzero(near.ravel()):
        vf = float(flat_v[int(ii)])
        res = cache.get(vf)
        if res is None:
            res = math.floor(Fraction(vf) / sc_fr)
            cache[vf] = res
        flat_o[int(ii)] = res
    return out


def _exact_ray_coord_fr(
    exact_ray: tuple[Any, ...],
    a: int,
    t_fr: Fraction,
) -> Fraction:
    """Exact rational anchor-relative coordinate ``(orig_t + t * step_t) / scale - g_anc_int``."""

    if len(exact_ray) == 5:
        orig_t, st_t, sc_f, s_i, g_int = exact_ray
        return (Fraction(float(orig_t[a])) + (s_i + t_fr) * Fraction(float(st_t[a]))) / Fraction(float(sc_f)) - int(g_int[a])
    aft, st_t, sc_f, s_i = exact_ray
    return (Fraction(float(aft[a])) + (s_i + t_fr) * Fraction(float(st_t[a]))) / Fraction(float(sc_f))


def _exact_dda_breakpoints_rat(
    p0: np.ndarray,
    p1: np.ndarray,
    osh: np.ndarray,
    *,
    exact_ray: tuple[Any, ...] | None = None,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]], list[tuple[int, int]]]:
    """Exact rational DDA breakpoints ``0 = U[0] < ... < U[-1] = 1`` as ``(num, den)`` pairs.

    When ``exact_ray`` is supplied for ``scale != 1``, endpoints are formed as exact rationals
    directly from stored float32 target origin/step without any prior binary64 division or
    anchor-subtraction rounding.
    """

    from functools import cmp_to_key

    P0: list[tuple[int, int]] = []
    dP: list[tuple[int, int]] = []
    raw_u: list[tuple[int, int]] = [(0, 1), (1, 1)]
    if exact_ray is not None:
        st_t = exact_ray[1]
        sc_fr = Fraction(float(exact_ray[2]))
        for a in range(3):
            p0_fr = _exact_ray_coord_fr(exact_ray, a, Fraction(0))
            dp_fr = Fraction(float(st_t[a])) / sc_fr
            P0.append((p0_fr.numerator, p0_fr.denominator))
            dP.append((dp_fr.numerator, dp_fr.denominator))
            if dp_fr == 0:
                continue
            p1_fr = p0_fr + dp_fr
            oa = int(osh[a])
            j0 = math.floor(p0_fr) - oa
            j1 = math.floor(p1_fr) - oa
            lo_p = (j0 + 1) if j1 > j0 else (j1 + 1)
            hi_p = (j1 + 1) if j1 > j0 else (j0 + 1)
            for pl in range(lo_p, hi_p):
                u_fr = (Fraction(pl + oa) - p0_fr) / dp_fr
                if 0 < u_fr < 1:
                    raw_u.append((u_fr.numerator, u_fr.denominator))
    else:
        for a in range(3):
            v0 = float(p0[a])
            v1 = float(p1[a])
            if v0 == v1:
                P0.append(v0.as_integer_ratio())
                dP.append((0, 1))
                continue
            r0 = v0.as_integer_ratio()
            rd = _float_diff_rat(v1, v0)
            P0.append(r0)
            dP.append(rd)
            oa = int(osh[a])
            j0 = math.floor(v0) - oa
            j1 = math.floor(v1) - oa
            lo_p = (j0 + 1) if j1 > j0 else (j1 + 1)
            hi_p = (j1 + 1) if j1 > j0 else (j0 + 1)
            nd, dd = rd
            for pl in range(lo_p, hi_p):
                nn, dn = _float_diff_rat(float(pl + oa), v0)
                un = nn * dd
                ud = nd * dn
                if ud < 0:
                    un, ud = -un, -ud
                if 0 < un < ud:
                    raw_u.append((un, ud))

    def _cmp(x: tuple[int, int], y: tuple[int, int]) -> int:
        d = x[0] * y[1] - y[0] * x[1]
        return -1 if d < 0 else (1 if d > 0 else 0)

    raw_u.sort(key=cmp_to_key(_cmp))
    U: list[tuple[int, int]] = [raw_u[0]]
    for item in raw_u[1:]:
        prev = U[-1]
        if item[0] * prev[1] != prev[0] * item[1]:
            U.append(item)
    return P0, dP, U


def _exact_floor_at_rat(p0_r: tuple[int, int], dp_r: tuple[int, int], u_r: tuple[int, int]) -> int:
    """Exact ``floor(p0 + u * dp)`` using pure integer arithmetic."""

    n0, d0 = p0_r
    nd, dd = dp_r
    un, ud = u_r
    return (n0 * dd * ud + nd * un * d0) // (d0 * dd * ud)


def _exact_dda_fg_row(
    fg_flat: np.ndarray,
    shape: tuple[int, int, int],
    p0: np.ndarray,
    p1: np.ndarray,
    osh: np.ndarray,
    *,
    exact_ray: tuple[np.ndarray, np.ndarray, float, int] | None = None,
) -> bool:
    """Infinite-precision rational 3D DDA foreground check for one segment ``p0 -> p1``."""

    nz, ny, nx = shape
    o0, o1, o2 = int(osh[0]), int(osh[1]), int(osh[2])
    P0, dP, U = _exact_dda_breakpoints_rat(p0, p1, osh, exact_ray=exact_ray)
    f0 = (P0[0][0] // P0[0][1]) if exact_ray is not None else math.floor(float(p0[0]))
    f1 = (P0[1][0] // P0[1][1]) if exact_ray is not None else math.floor(float(p0[1]))
    f2 = (P0[2][0] // P0[2][1]) if exact_ray is not None else math.floor(float(p0[2]))

    def _in_fg(u: tuple[int, int]) -> bool:
        vz = (_exact_floor_at_rat(P0[0], dP[0], u) if dP[0][0] else f0) - o0
        vy = (_exact_floor_at_rat(P0[1], dP[1], u) if dP[1][0] else f1) - o1
        vx = (_exact_floor_at_rat(P0[2], dP[2], u) if dP[2][0] else f2) - o2
        if not (0 <= vz < nz and 0 <= vy < ny and 0 <= vx < nx):
            return False
        return bool(fg_flat[(vz * ny + vy) * nx + vx])

    for k in range(len(U) - 1):
        an, ad = U[k]
        bn, bd = U[k + 1]
        if not _in_fg((an * bd + bn * ad, 2 * ad * bd)):
            return False
    for u in U[1:-1]:
        if not _in_fg(u):
            return False
    return True


def _exact_cell_cubic_monotone_fraction(
    c_vals: tuple[float, ...],
    z0: Fraction,
    y0: Fraction,
    x0: Fraction,
    dz: Fraction,
    dy: Fraction,
    dx: Fraction,
    *,
    phase_sign: float = 1.0,
) -> bool:
    """Infinite-precision rational check that trilinear ``q(s)`` is strictly increasing on ``[0, 1]`` (``q' >= 0`` and ``q' != 0``) with finite active corners."""

    uz0, uz1 = (z0 < 1) or (dz != 0), (z0 > 0) or (dz != 0)
    uy0, uy1 = (y0 < 1) or (dy != 0), (y0 > 0) or (dy != 0)
    ux0, ux1 = (x0 < 1) or (dx != 0), (x0 > 0) or (dx != 0)
    act = (
        uz0 and uy0 and ux0,
        uz0 and uy0 and ux1,
        uz0 and uy1 and ux0,
        uz0 and uy1 and ux1,
        uz1 and uy0 and ux0,
        uz1 and uy0 and ux1,
        uz1 and uy1 and ux0,
        uz1 and uy1 and ux1,
    )
    sgn_f = Fraction(-1) if phase_sign < 0.0 else Fraction(1)
    cf: list[Fraction] = []
    for is_a, val in zip(act, c_vals):
        if is_a:
            if not math.isfinite(val):
                return False
            cf.append(sgn_f * Fraction(val))
        else:
            cf.append(Fraction(0))
    c000, c001, c010, c011, c100, c101, c110, c111 = cf
    kz = c100 - c000
    ky = c010 - c000
    kx = c001 - c000
    kzy = c110 - c100 - c010 + c000
    kzx = c101 - c100 - c001 + c000
    kyx = c011 - c010 - c001 + c000
    kzyx = c111 - c110 - c101 - c011 + c100 + c010 + c001 - c000

    A = 3 * kzyx * dz * dy * dx
    B = 2 * (
        kzy * dz * dy
        + kzx * dz * dx
        + kyx * dy * dx
        + kzyx * (z0 * dy * dx + y0 * dz * dx + x0 * dz * dy)
    )
    C = (
        (kz + kzy * y0 + kzx * x0 + kzyx * y0 * x0) * dz
        + (ky + kzy * z0 + kyx * x0 + kzyx * z0 * x0) * dy
        + (kx + kzx * z0 + kyx * y0 + kzyx * z0 * y0) * dx
    )
    q1 = A + B + C
    # A degree <= 3 polynomial is strictly increasing on [0, 1] iff q'(s) >= 0 on [0, 1] and
    # q' is not identically zero (isolated derivative zeros such as (2s - 1)^3 are strictly monotone).
    if (A == 0 and B == 0 and C == 0) or C < 0 or q1 < 0:
        return False
    if A > 0 and -B > 0 and -B < 2 * A:
        if 4 * A * C - B * B < 0:
            return False
    return True


def _exact_dda_phi_row(
    phi_vol: np.ndarray,
    shape: tuple[int, int, int],
    p0: np.ndarray,
    p1: np.ndarray,
    osh: np.ndarray,
    *,
    all_finite: bool = False,
    phase_sign: float = 1.0,
    force_exact_deriv: bool = False,
    precomputed_rat: tuple[list[tuple[int, int]], list[tuple[int, int]], list[tuple[int, int]]] | None = None,
    exact_ray: tuple[np.ndarray, np.ndarray, float, int] | None = None,
) -> bool:
    """Exact rational DDA traversal with fast float64 cubic check + rational derivative fallback."""

    nz, ny, nx = shape
    plane_stride = ny * nx
    osh0, osh1, osh2 = int(osh[0]), int(osh[1]), int(osh[2])
    p00, p01, p02 = float(p0[0]), float(p0[1]), float(p0[2])
    dp0, dp1, dp2 = float(p1[0]) - p00, float(p1[1]) - p01, float(p1[2]) - p02
    sgn = -1.0 if phase_sign < 0.0 else 1.0
    P0, dP, U = (
        _exact_dda_breakpoints_rat(p0, p1, osh, exact_ray=exact_ray)
        if precomputed_rat is None
        else precomputed_rat
    )
    if exact_ray is not None:
        f0 = P0[0][0] // P0[0][1]
        f1 = P0[1][0] // P0[1][1]
        f2 = P0[2][0] // P0[2][1]
        force_exact_deriv = True
    else:
        f0, f1, f2 = math.floor(p00), math.floor(p01), math.floor(p02)
    for k in range(len(U) - 1):
        an, ad = U[k]
        bn, bd = U[k + 1]
        um = (an * bd + bn * ad, 2 * ad * bd)
        iz = min(max((_exact_floor_at_rat(P0[0], dP[0], um) if dP[0][0] else f0) - osh0, 0), nz - 2)
        iy = min(max((_exact_floor_at_rat(P0[1], dP[1], um) if dP[1][0] else f1) - osh1, 0), ny - 2)
        ix = min(max((_exact_floor_at_rat(P0[2], dP[2], um) if dP[2][0] else f2) - osh2, 0), nx - 2)
        base = (iz * ny + iy) * nx + ix
        up = base + plane_stride
        c000 = float(phi_vol[base])
        c001 = float(phi_vol[base + 1])
        c010 = float(phi_vol[base + nx])
        c011 = float(phi_vol[base + nx + 1])
        c100 = float(phi_vol[up])
        c101 = float(phi_vol[up + 1])
        c110 = float(phi_vol[up + nx])
        c111 = float(phi_vol[up + nx + 1])
        c_vals = (c000, c001, c010, c011, c100, c101, c110, c111)
        if not force_exact_deriv:
            if not all_finite:
                uz0 = (dP[0][0] != 0) or (P0[0][0] < (iz + osh0 + 1) * P0[0][1])
                uz1 = (dP[0][0] != 0) or (P0[0][0] > (iz + osh0) * P0[0][1])
                uy0 = (dP[1][0] != 0) or (P0[1][0] < (iy + osh1 + 1) * P0[1][1])
                uy1 = (dP[1][0] != 0) or (P0[1][0] > (iy + osh1) * P0[1][1])
                ux0 = (dP[2][0] != 0) or (P0[2][0] < (ix + osh2 + 1) * P0[2][1])
                ux1 = (dP[2][0] != 0) or (P0[2][0] > (ix + osh2) * P0[2][1])
                act = (
                    uz0 and uy0 and ux0, uz0 and uy0 and ux1,
                    uz0 and uy1 and ux0, uz0 and uy1 and ux1,
                    uz1 and uy0 and ux0, uz1 and uy0 and ux1,
                    uz1 and uy1 and ux0, uz1 and uy1 and ux1,
                )
                cf = [0.0] * 8
                for ci, (is_a, val) in enumerate(zip(act, c_vals)):
                    if is_a:
                        if not math.isfinite(val):
                            return False
                        cf[ci] = sgn * val
                c000, c001, c010, c011, c100, c101, c110, c111 = cf
            elif sgn < 0.0:
                c000, c001, c010, c011 = -c000, -c001, -c010, -c011
                c100, c101, c110, c111 = -c100, -c101, -c110, -c111
            c_peak = max(
                abs(c000), abs(c001), abs(c010), abs(c011),
                abs(c100), abs(c101), abs(c110), abs(c111),
            )
            if c_peak <= 1e290:
                ua_f = an / ad
                du_f = (bn * ad - an * bd) / (ad * bd)
                # Sterbenz truncation for |p0| >= 2 preserves full 53-bit local coordinate precision.
                pi0 = int(math.trunc(p00)) if abs(p00) >= 2.0 else 0
                pi1 = int(math.trunc(p01)) if abs(p01) >= 2.0 else 0
                pi2 = int(math.trunc(p02)) if abs(p02) >= 2.0 else 0
                fz0 = ((p00 - pi0) + ua_f * dp0) - (iz + osh0 - pi0)
                fz0 = 0.0 if fz0 < 0.0 else (1.0 if fz0 > 1.0 else fz0)
                fy0 = ((p01 - pi1) + ua_f * dp1) - (iy + osh1 - pi1)
                fy0 = 0.0 if fy0 < 0.0 else (1.0 if fy0 > 1.0 else fy0)
                fx0 = ((p02 - pi2) + ua_f * dp2) - (ix + osh2 - pi2)
                fx0 = 0.0 if fx0 < 0.0 else (1.0 if fx0 > 1.0 else fx0)
                fdz, fdy, fdx = du_f * dp0, du_f * dp1, du_f * dp2
                kz, ky, kx = c100 - c000, c010 - c000, c001 - c000
                kzy = c110 - c100 - c010 + c000
                kzx = c101 - c100 - c001 + c000
                kyx = c011 - c010 - c001 + c000
                kzyx = c111 - c110 - c101 - c011 + c100 + c010 + c001 - c000
                A = 3.0 * kzyx * fdz * fdy * fdx
                B = 2.0 * (
                    kzy * fdz * fdy + kzx * fdz * fdx + kyx * fdy * fdx
                    + kzyx * (fz0 * fdy * fdx + fy0 * fdz * fdx + fx0 * fdz * fdy)
                )
                C = (
                    (kz + kzy * fy0 + kzx * fx0 + kzyx * fy0 * fx0) * fdz
                    + (ky + kzy * fz0 + kyx * fx0 + kzyx * fz0 * fx0) * fdy
                    + (kx + kzx * fz0 + kyx * fy0 + kzyx * fz0 * fy0) * fdx
                )
                q1 = A + B + C
                q_mid = 0.25 * A + 0.5 * B + C
                c_mag = (
                    abs(c000) + abs(c001) + abs(c010) + abs(c011)
                    + abs(c100) + abs(c101) + abs(c110) + abs(c111)
                )
                eps_b = 1e-11 * (c_mag if c_mag > 1.0 else 1.0) * (abs(fdz) + abs(fdy) + abs(fdx) + 1e-15)
                if (
                    math.isfinite(A) and math.isfinite(B) and math.isfinite(C)
                    and math.isfinite(q1) and math.isfinite(q_mid) and math.isfinite(eps_b)
                ):
                    if C < -eps_b or q1 < -eps_b or q_mid < -eps_b:
                        return False
                    if C > eps_b and q1 > eps_b and q_mid > eps_b:
                        if A <= 0.0 or B >= 0.0 or (-0.5 * B) >= A:
                            continue
                        # Overflow-free vertex value q'(s*) = C + 0.5 * B * s* with s* = (-0.5 * B) / A in (0, 1).
                        s_star = (-0.5 * B) / A
                        if math.isfinite(s_star):
                            if not (0.0 < s_star < 1.0):
                                continue
                            q_min = C + 0.5 * B * s_star
                            if math.isfinite(q_min):
                                if q_min < -eps_b:
                                    return False
                                if q_min > eps_b:
                                    continue
        ua_fr = Fraction(an, ad)
        du_fr = Fraction(bn, bd) - ua_fr
        if exact_ray is not None:
            fp0, fp1, fp2 = Fraction(P0[0][0], P0[0][1]), Fraction(P0[1][0], P0[1][1]), Fraction(P0[2][0], P0[2][1])
            fdp0, fdp1, fdp2 = Fraction(dP[0][0], dP[0][1]), Fraction(dP[1][0], dP[1][1]), Fraction(dP[2][0], dP[2][1])
        else:
            fp0 = Fraction(p00)
            fp1 = Fraction(p01)
            fp2 = Fraction(p02)
            fdp0 = Fraction(float(p1[0])) - fp0
            fdp1 = Fraction(float(p1[1])) - fp1
            fdp2 = Fraction(float(p1[2])) - fp2
        z0 = (fp0 + ua_fr * fdp0) - (iz + osh0)
        y0 = (fp1 + ua_fr * fdp1) - (iy + osh1)
        x0 = (fp2 + ua_fr * fdp2) - (ix + osh2)
        dz, dy, dx = du_fr * fdp0, du_fr * fdp1, du_fr * fdp2
        if not _exact_cell_cubic_monotone_fraction(c_vals, z0, y0, x0, dz, dy, dx, phase_sign=phase_sign):
            return False
    return True


def _has_near_u_tie(
    diff: np.ndarray,
    u_ax: np.ndarray,
    p0: np.ndarray,
    p1: np.ndarray,
    plane_g: np.ndarray,
    *,
    allow_sym_shortcut: bool = True,
    coord_scale_arr: np.ndarray | None = None,
) -> np.ndarray:
    """True when binary64 crossing ratios may collapse or swap a genuine sub-interval."""

    out = np.zeros(diff.shape[0], dtype=bool)
    any_d = diff[:, 0] | diff[:, 1] | diff[:, 2]
    if not np.any(any_d):
        return out
    if not bool(np.all(any_d)):
        d_s = diff[any_d]
        u_s = u_ax[any_d]
        p0_s = p0[any_d]
        p1_s = p1[any_d]
        pg_s = plane_g[any_d]
        cs_s = None if coord_scale_arr is None else coord_scale_arr[any_d]
    else:
        d_s, u_s, p0_s, p1_s, pg_s, cs_s = diff, u_ax, p0, p1, plane_g, coord_scale_arr

    # Scale-invariant binary64 error bound on (plane_g - p0) / (p1 - p0), incorporating original
    # pre-recentering coordinate magnitudes when supplied so scaled /scale rounding is covered.
    scale_a = np.maximum(1.0, np.maximum(np.maximum(np.abs(p0_s), np.abs(p1_s)), np.abs(pg_s)))
    if cs_s is not None:
        scale_a = np.maximum(scale_a, cs_s)
    safe_dp = np.where(d_s, np.maximum(np.abs(p1_s - p0_s), 1e-15), 1.0)
    tau = (64.0 * 2.220446049250313e-16) * (scale_a / safe_dp)

    rounded_to_end = np.any(
        d_s & (((pg_s != p0_s) & (u_s <= tau)) | ((pg_s != p1_s) & (u_s >= 1.0 - tau))),
        axis=-1,
    )
    m = d_s & (pg_s != p0_s) & (pg_s != p1_s)

    def _pair(a: int, b: int) -> np.ndarray:
        close = m[:, a] & m[:, b] & (np.abs(u_s[:, a] - u_s[:, b]) <= (tau[:, a] + tau[:, b]))
        if not allow_sym_shortcut:
            return close
        ident = (p0_s[:, a] == p0_s[:, b]) & (p1_s[:, a] == p1_s[:, b])
        neg_id = (p0_s[:, a] == -p0_s[:, b]) & (p1_s[:, a] == -p1_s[:, b]) & (pg_s[:, a] == -pg_s[:, b])
        return close & (~ident) & (~neg_id)

    res = rounded_to_end | _pair(0, 1) | _pair(0, 2) | _pair(1, 2)
    if bool(np.all(any_d)):
        return res
    out[any_d] = res
    return out


def _exact_trilinear_values(
    phi_vol: np.ndarray,
    shape: tuple[int, int, int],
    p0: np.ndarray,
    dp: np.ndarray,
    u: float | Fraction,
    osh: np.ndarray,
    *,
    phase_sign: float = 1.0,
    raw_shift: float = 0.0,
    c_ridge: float = 0.0,
    offset_fr: Fraction | None = None,
    exact_ray: tuple[Any, ...] | None = None,
    exact_pos_fr: tuple[Fraction, Fraction, Fraction] | None = None,
    return_cmax: bool = False,
) -> tuple[Fraction, Fraction] | tuple[Fraction, Fraction, float] | None:
    """Exact rational ``(phase_sign * phi_raw(p), centered_phi(p))`` at ``p = p0 + u * dp``, or ``None`` if any active corner is non-finite."""

    nz, ny, nx = shape
    plane_stride = ny * nx
    uf = u if isinstance(u, Fraction) else Fraction(float(u))
    if exact_pos_fr is not None:
        px = list(exact_pos_fr)
    elif exact_ray is not None:
        px = [_exact_ray_coord_fr(exact_ray, a, uf) for a in range(3)]
    else:
        px = [Fraction(float(p0[a])) + uf * Fraction(float(dp[a])) for a in range(3)]
    o = [int(osh[a]) for a in range(3)]
    iz = min(max(math.floor(px[0]) - o[0], 0), nz - 2)
    iy = min(max(math.floor(px[1]) - o[1], 0), ny - 2)
    ix = min(max(math.floor(px[2]) - o[2], 0), nx - 2)
    fz = min(max(px[0] - (iz + o[0]), Fraction(0)), Fraction(1))
    fy = min(max(px[1] - (iy + o[1]), Fraction(0)), Fraction(1))
    fx = min(max(px[2] - (ix + o[2]), Fraction(0)), Fraction(1))
    base = (iz * ny + iy) * nx + ix
    up = base + plane_stride
    corners = (
        phi_vol[base], phi_vol[base + 1], phi_vol[base + nx], phi_vol[base + nx + 1],
        phi_vol[up], phi_vol[up + 1], phi_vol[up + nx], phi_vol[up + nx + 1],
    )
    wz = (1 - fz, fz)
    wy = (1 - fy, fy)
    wx = (1 - fx, fx)
    total = Fraction(0)
    sgn_f = Fraction(-1) if phase_sign < 0.0 else Fraction(1)
    off_f = (sgn_f * Fraction(float(raw_shift)) + Fraction(float(c_ridge))) if offset_fr is None else offset_fr
    cmax_val = 0.0
    idx = 0
    for bz in range(2):
        for by in range(2):
            for bx in range(2):
                w = wz[bz] * wy[by] * wx[bx]
                cv = float(corners[idx])
                if w != 0:
                    if not math.isfinite(cv):
                        return None
                    cv_f = Fraction(cv)
                    total += w * cv_f
                    if return_cmax:
                        cc = _safe_abs_float(sgn_f * cv_f - off_f)
                        if cc > cmax_val:
                            cmax_val = cc
                elif return_cmax and math.isfinite(cv):
                    cc = _safe_abs_float(sgn_f * Fraction(cv) - off_f)
                    if cc > cmax_val:
                        cmax_val = cc
                idx += 1
    raw_signed = sgn_f * total
    centered = raw_signed - off_f
    if return_cmax:
        return raw_signed, centered, cmax_val
    return raw_signed, centered


def _exact_trilinear_residual_sign(
    phi_vol: np.ndarray,
    shape: tuple[int, int, int],
    p0: np.ndarray,
    dp: np.ndarray,
    u: float | Fraction,
    kk: int | float,
    osh: np.ndarray,
    *,
    phase_sign: float = 1.0,
    raw_shift: float = 0.0,
    c_ridge: float = 0.0,
    offset_fr: Fraction | None = None,
    exact_ray: tuple[Any, ...] | None = None,
) -> int | None:
    """Exact rational sign (-1, 0, +1) of ``centered_phi(p0 + u*dp) - kk``, or ``None`` if non-finite."""

    vals = _exact_trilinear_values(
        phi_vol, shape, p0, dp, u, osh,
        phase_sign=phase_sign, raw_shift=raw_shift, c_ridge=c_ridge, offset_fr=offset_fr, exact_ray=exact_ray,
    )
    if vals is None:
        return None
    kk_fr = Fraction(kk) if isinstance(kk, int) else Fraction(float(kk))
    res = vals[1] - kk_fr
    return -1 if res < 0 else (1 if res > 0 else 0)


def _poly_trim(p: list[Fraction]) -> list[Fraction]:
    while len(p) > 1 and p[-1] == 0:
        p.pop()
    return p


def _poly_eval(p: list[Fraction], x: Fraction) -> Fraction:
    acc = Fraction(0)
    for c in reversed(p):
        acc = acc * x + c
    return acc


def _poly_gcd(a: list[Fraction], b: list[Fraction]) -> list[Fraction]:
    a = _poly_trim(list(a))
    b = _poly_trim(list(b))
    while len(b) > 1 or b[0] != 0:
        rem = list(a)
        db = len(b) - 1
        lb = b[-1]
        while (len(rem) - 1) >= db and (len(rem) > 1 or rem[0] != 0):
            shift = (len(rem) - 1) - db
            coef = rem[-1] / lb
            for i in range(db + 1):
                rem[shift + i] -= coef * b[i]
            rem = _poly_trim(rem)
        a, b = b, rem
    if a[-1] != 0:
        lc = a[-1]
        a = [c / lc for c in a]
    return a


def _exact_cell_residual_poly(
    phi_vol: np.ndarray,
    shape: tuple[int, int, int],
    p0: np.ndarray,
    dp: np.ndarray,
    u_mid: Fraction,
    kk: int | float,
    osh: np.ndarray,
    *,
    phase_sign: float,
    raw_shift: float,
    c_ridge: float,
    offset_fr: Fraction | None = None,
    exact_ray: tuple[Any, ...] | None,
) -> list[Fraction] | None:
    """Exact ``Fraction`` cubic coefficients ``[c0, c1, c2, c3]`` of centered residual in cell of ``u_mid``, or ``None`` if any active corner is non-finite."""

    nz, ny, nx = shape
    plane_stride = ny * nx
    if exact_ray is not None:
        sc_fr = Fraction(float(exact_ray[2]))
        p0_f = [_exact_ray_coord_fr(exact_ray, a, Fraction(0)) for a in range(3)]
        dp_f = [Fraction(float(exact_ray[1][a])) / sc_fr for a in range(3)]
    else:
        p0_f = [Fraction(float(p0[a])) for a in range(3)]
        dp_f = [Fraction(float(dp[a])) for a in range(3)]
    pm = [p0_f[a] + u_mid * dp_f[a] for a in range(3)]
    o = [int(osh[a]) for a in range(3)]
    iz = min(max(math.floor(pm[0]) - o[0], 0), nz - 2)
    iy = min(max(math.floor(pm[1]) - o[1], 0), ny - 2)
    ix = min(max(math.floor(pm[2]) - o[2], 0), nx - 2)
    z0, dz = p0_f[0] - (iz + o[0]), dp_f[0]
    y0, dy = p0_f[1] - (iy + o[1]), dp_f[1]
    x0, dx = p0_f[2] - (ix + o[2]), dp_f[2]
    base = (iz * ny + iy) * nx + ix
    up = base + plane_stride
    raw_c = (
        phi_vol[base], phi_vol[base + 1], phi_vol[base + nx], phi_vol[base + nx + 1],
        phi_vol[up], phi_vol[up + 1], phi_vol[up + nx], phi_vol[up + nx + 1],
    )
    uz0, uz1 = (z0 < 1) or (dz != 0), (z0 > 0) or (dz != 0)
    uy0, uy1 = (y0 < 1) or (dy != 0), (y0 > 0) or (dy != 0)
    ux0, ux1 = (x0 < 1) or (dx != 0), (x0 > 0) or (dx != 0)
    act = (
        uz0 and uy0 and ux0, uz0 and uy0 and ux1,
        uz0 and uy1 and ux0, uz0 and uy1 and ux1,
        uz1 and uy0 and ux0, uz1 and uy0 and ux1,
        uz1 and uy1 and ux0, uz1 and uy1 and ux1,
    )
    sgn_f = Fraction(-1) if phase_sign < 0.0 else Fraction(1)
    cf: list[Fraction] = []
    for is_a, v in zip(act, raw_c):
        if is_a:
            vf = float(v)
            if not math.isfinite(vf):
                return None
            cf.append(sgn_f * Fraction(vf))
        else:
            cf.append(Fraction(0))
    c000, c001, c010, c011, c100, c101, c110, c111 = cf
    kz, ky, kx = c100 - c000, c010 - c000, c001 - c000
    kzy = c110 - c100 - c010 + c000
    kzx = c101 - c100 - c001 + c000
    kyx = c011 - c010 - c001 + c000
    kzyx = c111 - c110 - c101 - c011 + c100 + c010 + c001 - c000
    off_f = (sgn_f * Fraction(float(raw_shift)) + Fraction(float(c_ridge))) if offset_fr is None else offset_fr
    shift_const = -off_f - (Fraction(kk) if isinstance(kk, int) else Fraction(float(kk)))
    d0 = (
        c000 + kz * z0 + ky * y0 + kx * x0
        + kzy * z0 * y0 + kzx * z0 * x0 + kyx * y0 * x0 + kzyx * z0 * y0 * x0
        + shift_const
    )
    d1 = (
        (kz + kzy * y0 + kzx * x0 + kzyx * y0 * x0) * dz
        + (ky + kzy * z0 + kyx * x0 + kzyx * z0 * x0) * dy
        + (kx + kzx * z0 + kyx * y0 + kzyx * z0 * y0) * dx
    )
    d2 = (
        kzy * dz * dy + kzx * dz * dx + kyx * dy * dx
        + kzyx * (z0 * dy * dx + y0 * dz * dx + x0 * dz * dy)
    )
    d3 = kzyx * dz * dy * dx
    return _poly_trim([d0, d1, d2, d3])


def _poly_shift(p: list[Fraction], delta: Fraction) -> list[Fraction]:
    """Return exact polynomial ``q(u) = p(u + delta)``."""

    deg = len(p) - 1
    out = [Fraction(0)] * (deg + 1)
    for k, ck in enumerate(p):
        if ck == 0:
            continue
        binom = 1
        dpow = Fraction(1)
        for j in range(k, -1, -1):
            out[j] += ck * binom * dpow
            if j > 0:
                binom = binom * j // (k - j + 1)
                dpow *= delta
    return _poly_trim(out)


def _exact_root_diff_cmp(
    phi_raw_vol: np.ndarray,
    shape: tuple[int, int, int],
    r1: tuple[np.ndarray, np.ndarray, int | float, np.ndarray, tuple[Any, ...] | None],
    r2: tuple[np.ndarray, np.ndarray, int | float, np.ndarray, tuple[Any, ...] | None],
    delta: Fraction,
    *,
    phase_sign: float,
    raw_shift: float,
    c_ridge: float,
    offset_fr: Fraction | None = None,
) -> int | None:
    """Exact algebraic sign (-1, 0, +1) of ``(u2 - u1) - delta`` for monotone trilinear roots, or ``None`` if non-finite."""

    p0_1, dp_1, kk_1, o_1, er_1 = r1
    p0_2, dp_2, kk_2, o_2, er_2 = r2
    a_lo, a_hi = Fraction(0), Fraction(1)
    b_lo, b_hi = Fraction(0), Fraction(1)

    def _sgn1(u: Fraction) -> int | None:
        return _exact_trilinear_residual_sign(
            phi_raw_vol, shape, p0_1, dp_1, u, kk_1, o_1,
            phase_sign=phase_sign, raw_shift=raw_shift, c_ridge=c_ridge, offset_fr=offset_fr, exact_ray=er_1,
        )

    def _sgn2(u: Fraction) -> int | None:
        return _exact_trilinear_residual_sign(
            phi_raw_vol, shape, p0_2, dp_2, u, kk_2, o_2,
            phase_sign=phase_sign, raw_shift=raw_shift, c_ridge=c_ridge, offset_fr=offset_fr, exact_ray=er_2,
        )

    for root_no, (p0_r, dp_r, o_r, er_r, sfn) in enumerate((
        (p0_1, dp_1, o_1, er_1, _sgn1),
        (p0_2, dp_2, o_2, er_2, _sgn2),
    )):
        _, _, U_r = _exact_dda_breakpoints_rat(p0_r, p0_r + dp_r, o_r, exact_ray=er_r)
        lo_u, hi_u = Fraction(0), Fraction(1)
        for k in range(len(U_r) - 1):
            ua = Fraction(U_r[k][0], U_r[k][1])
            ub = Fraction(U_r[k + 1][0], U_r[k + 1][1])
            sa = sfn(ua)
            if sa is None:
                return None
            if sa == 0:
                lo_u = hi_u = ua
                break
            sb = sfn(ub)
            if sb is None:
                return None
            if sb == 0:
                lo_u = hi_u = ub
                break
            if sa < 0 and sb > 0:
                lo_u, hi_u = ua, ub
                break
        if root_no == 0:
            a_lo, a_hi = lo_u, hi_u
        else:
            b_lo, b_hi = lo_u, hi_u

    if b_lo - a_hi > delta:
        return 1
    if b_hi - a_lo < delta:
        return -1
    if a_lo == a_hi and b_lo == b_hi:
        d_ex = (b_lo - a_lo) - delta
        return -1 if d_ex < 0 else (1 if d_ex > 0 else 0)
    if a_lo == a_hi:
        u_p2 = a_lo + delta
        if u_p2 < 0:
            return 1
        if u_p2 > 1:
            return -1
        s2 = _sgn2(u_p2)
        if s2 is None:
            return None
        return 0 if s2 == 0 else (1 if s2 < 0 else -1)
    if b_lo == b_hi:
        u_p1 = b_lo - delta
        if u_p1 < 0:
            return -1
        if u_p1 > 1:
            return 1
        s1 = _sgn1(u_p1)
        if s1 is None:
            return None
        return 0 if s1 == 0 else (-1 if s1 < 0 else 1)

    poly1 = _exact_cell_residual_poly(
        phi_raw_vol, shape, p0_1, dp_1, (a_lo + a_hi) / 2, kk_1, o_1,
        phase_sign=phase_sign, raw_shift=raw_shift, c_ridge=c_ridge, offset_fr=offset_fr, exact_ray=er_1,
    )
    poly2 = _exact_cell_residual_poly(
        phi_raw_vol, shape, p0_2, dp_2, (b_lo + b_hi) / 2, kk_2, o_2,
        phase_sign=phase_sign, raw_shift=raw_shift, c_ridge=c_ridge, offset_fr=offset_fr, exact_ray=er_2,
    )
    if poly1 is None or poly2 is None:
        return None
    if len(poly1) == 2:
        u1_ex = -poly1[0] / poly1[1]
        u_p2 = u1_ex + delta
        if u_p2 < 0:
            return 1
        if u_p2 > 1:
            return -1
        s2 = _sgn2(u_p2)
        if s2 is None:
            return None
        return 0 if s2 == 0 else (1 if s2 < 0 else -1)
    if len(poly2) == 2:
        u2_ex = -poly2[0] / poly2[1]
        u_p1 = u2_ex - delta
        if u_p1 < 0:
            return -1
        if u_p1 > 1:
            return 1
        s1 = _sgn1(u_p1)
        if s1 is None:
            return None
        return 0 if s1 == 0 else (-1 if s1 < 0 else 1)

    # Intersect [a_lo, a_hi] with the shifted second root interval [b_lo - delta, b_hi - delta].
    i_lo = a_lo if a_lo >= (b_lo - delta) else (b_lo - delta)
    i_hi = a_hi if a_hi <= (b_hi - delta) else (b_hi - delta)
    if i_lo <= i_hi:
        p1_ilo = _poly_eval(poly1, i_lo)
        if p1_ilo > 0:
            return 1
        p1_ihi = _poly_eval(poly1, i_hi)
        if p1_ihi < 0:
            return -1
        if p1_ilo == 0:
            u_p2 = i_lo + delta
            s2 = _sgn2(u_p2) if (0 <= u_p2 <= 1) else (1 if u_p2 > 1 else -1)
            if s2 is None:
                return None
            return 0 if s2 == 0 else (1 if s2 < 0 else -1)
        if p1_ihi == 0:
            u_p2 = i_hi + delta
            s2 = _sgn2(u_p2) if (0 <= u_p2 <= 1) else (1 if u_p2 > 1 else -1)
            if s2 is None:
                return None
            return 0 if s2 == 0 else (1 if s2 < 0 else -1)

        # Now u1 lies strictly inside (i_lo, i_hi) and u1 + delta strictly inside (b_lo, b_hi).
        # Compute square-free part of gcd(poly1(u), poly2(u + delta)). Because poly1 is strictly
        # monotone on [a_lo, a_hi], any factor of poly1 has at most ONE real root in [i_lo, i_hi],
        # and square-freeness guarantees that root is simple (strict sign change).
        q_shift = _poly_shift(poly2, delta)
        g = _poly_gcd(poly1, q_shift)
        if len(g) >= 2:
            if len(g) >= 3:
                g_der = _poly_trim([g[i] * i for i in range(1, len(g))])
                g_sq = _poly_gcd(g, g_der)
                if len(g_sq) >= 2:
                    rem = list(g)
                    g_sf: list[Fraction] = [Fraction(0)] * (len(g) - len(g_sq) + 1)
                    ds = len(g_sq) - 1
                    ls = g_sq[-1]
                    while (len(rem) - 1) >= ds and (len(rem) > 1 or rem[0] != 0):
                        sh = (len(rem) - 1) - ds
                        co = rem[-1] / ls
                        g_sf[sh] = co
                        for i in range(ds + 1):
                            rem[sh + i] -= co * g_sq[i]
                        rem = _poly_trim(rem)
                    g = _poly_trim(g_sf)
            ga, gb = _poly_eval(g, i_lo), _poly_eval(g, i_hi)
            if ga == 0 or gb == 0 or (ga < 0 < gb) or (gb < 0 < ga):
                return 0

    # Algebraically guaranteed u2 != u1 + delta; exact rational bisection terminates in finite steps.
    while True:
        am = (a_lo + a_hi) / 2
        sa = _poly_eval(poly1, am)
        if sa < 0:
            a_lo = am
        elif sa > 0:
            a_hi = am
        else:
            a_lo = a_hi = am
        bm = (b_lo + b_hi) / 2
        sb = _poly_eval(poly2, bm)
        if sb < 0:
            b_lo = bm
        elif sb > 0:
            b_hi = bm
        else:
            b_lo = b_hi = bm
        if b_lo - a_hi > delta:
            return 1
        if b_hi - a_lo < delta:
            return -1


def _sample_floor_bool(fg_flat: np.ndarray, shape: tuple[int, int, int], pos: np.ndarray) -> np.ndarray:
    """Half-open voxel-ownership sample (``floor(pos)``) of boolean ``fg_flat`` at ``pos`` ``(N, 3)``."""

    nz, ny, nx = (int(v) for v in shape)
    out = np.empty(pos.shape[0], dtype=bool)
    hi_lim = np.array([nz - 1, ny - 1, nx - 1], dtype=np.int64)
    for lo in range(0, pos.shape[0], _SAMPLE_CHUNK):
        hi = min(pos.shape[0], lo + _SAMPLE_CHUNK)
        p = np.floor(np.asarray(pos[lo:hi], dtype=np.float64)).astype(np.int64)
        in_arr = np.all((p >= 0) & (p <= hi_lim), axis=-1)
        pc = np.clip(p, 0, hi_lim)
        flat = (pc[:, 0] * ny + pc[:, 1]) * nx + pc[:, 2]
        out[lo:hi] = in_arr & fg_flat[flat]
    return out


def _segment_fg_ok(
    fg_flat: np.ndarray,
    fg_cube_ok: np.ndarray,
    shape: tuple[int, int, int],
    p0: np.ndarray,
    p1: np.ndarray,
    fg0: np.ndarray,
    fg1: np.ndarray,
    *,
    origin_shift: np.ndarray | None = None,
    exact_ray_blk: tuple[np.ndarray, np.ndarray, float] | None = None,
) -> np.ndarray:
    """Exact 3D DDA foreground check for unit-length ray segments ``p0 -> p1``.

    Interior steps whose enclosing ``2x2x2`` voxel cell is wholly foreground pass in O(1) via
    ``fg_cube_ok``; boundary-adjacent multi-axis steps evaluate all DDA sub-intervals and
    breakpoints, escalating binary64 ratio near-ties to infinite-precision ``Fraction`` DDA.
    """

    osh_arr = np.zeros(3, dtype=np.int64) if origin_shift is None else np.asarray(origin_shift, dtype=np.int64)
    ok = fg0 & fg1
    r_ok, s_ok = np.nonzero(ok)
    if r_ok.size == 0:
        return ok
    a0_ok = p0[r_ok, s_ok]
    a1_ok = p1[r_ok, s_ok]
    o_ok = osh_arr[None, :] if osh_arr.ndim == 1 else osh_arr[r_ok]
    j0_ok = (np.floor(a0_ok).astype(np.int64) - o_ok).astype(np.int32)
    j1_ok = (np.floor(a1_ok).astype(np.int64) - o_ok).astype(np.int32)
    ep_near_int = np.zeros(r_ok.size, dtype=bool)
    if exact_ray_blk is not None:
        # Reconcile binary64 /scale endpoint floors BEFORE the 1-axis fast path so a rounded
        # floor (e.g. 8/1.6 rounding up to 5 when exact floor is 4) can never bypass exact DDA.
        o_blk_ok = exact_ray_blk[0][r_ok]
        d_blk_ok = exact_ray_blk[1][r_ok]
        sc_blk_ok = abs(float(exact_ray_blk[2]))
        fg_coord_scale = np.maximum(
            np.maximum(np.abs(a0_ok), np.abs(a1_ok)),
            (np.abs(o_blk_ok) + (np.abs(s_ok).astype(np.float64) + 1.0)[:, None] * np.abs(d_blk_ok)) / sc_blk_ok,
        )
        ep_near_int = np.any(
            (np.abs(a0_ok - np.rint(a0_ok)) <= 1e-11 * np.maximum(1.0, fg_coord_scale))
            | (np.abs(a1_ok - np.rint(a1_ok)) <= 1e-11 * np.maximum(1.0, fg_coord_scale)),
            axis=-1,
        )
        if np.any(ep_near_int):
            for ii_e in np.flatnonzero(ep_near_int):
                iie = int(ii_e)
                ri_e = int(r_ok[iie])
                si_e = int(s_ok[iie])
                if len(exact_ray_blk) == 4:
                    er_e: tuple[Any, ...] = (
                        exact_ray_blk[0][ri_e], exact_ray_blk[1][ri_e], exact_ray_blk[2], si_e, exact_ray_blk[3][ri_e]
                    )
                else:
                    er_e = (exact_ray_blk[0][ri_e], exact_ray_blk[1][ri_e], exact_ray_blk[2], si_e)
                for ax_e in range(3):
                    o_ae = int(osh_arr[ax_e]) if osh_arr.ndim == 1 else int(o_ok[iie, ax_e])
                    j0_ok[iie, ax_e] = math.floor(_exact_ray_coord_fr(er_e, ax_e, Fraction(0))) - o_ae
                    j1_ok[iie, ax_e] = math.floor(_exact_ray_coord_fr(er_e, ax_e, Fraction(1))) - o_ae
    dz = np.abs(j1_ok[:, 0] - j0_ok[:, 0])
    dy = np.abs(j1_ok[:, 1] - j0_ok[:, 1])
    dx = np.abs(j1_ok[:, 2] - j0_ok[:, 2])
    # A 1-axis step of length 1 only visits j0 and j1 (both already verified foreground).
    multi = (((dz != 0).astype(np.int8) + (dy != 0) + (dx != 0)) >= 2) | (dz > 1) | (dy > 1) | (dx > 1) | ep_near_int
    if not np.any(multi):
        return ok

    r_m = r_ok[multi]
    s_m = s_ok[multi]
    j0_c = j0_ok[multi]
    j1_c = j1_ok[multi]
    m_c = np.minimum(j0_c, j1_c)
    unit_jump = (dz[multi] <= 1) & (dy[multi] <= 1) & (dx[multi] <= 1)
    c_shape = fg_cube_ok.shape
    in_c = (
        unit_jump
        & (m_c[:, 0] >= 0) & (m_c[:, 0] < c_shape[0])
        & (m_c[:, 1] >= 0) & (m_c[:, 1] < c_shape[1])
        & (m_c[:, 2] >= 0) & (m_c[:, 2] < c_shape[2])
    )
    safe = np.zeros(r_m.size, dtype=bool)
    if np.any(in_c):
        mc = m_c[in_c]
        safe[in_c] = fg_cube_ok[mc[:, 0], mc[:, 1], mc[:, 2]]
    need = ~safe
    if not np.any(need):
        return ok

    r_need = r_m[need]
    s_need = s_m[need]
    a0 = a0_ok[multi][need]
    a1 = a1_ok[multi][need]
    o_need = osh_arr[None, :] if osh_arr.ndim == 1 else osh_arr[r_need]
    dp = a1 - a0
    j0 = j0_c[need].astype(np.int64)
    j1 = j1_c[need].astype(np.int64)
    diff = j1 != j0
    j_step = np.where(j1 > j0, j0 + 1, j0 - 1)
    plane_g = (np.where(j1 > j0, j0 + 1, j0) + o_need).astype(np.float64)
    # Guard against collapsed float64 dp == 0 on exact-reconciled floor jumps (avoiding 0/0).
    zero_dp_diff = diff & (dp == 0.0)
    div_mask = diff & (~zero_dp_diff)
    safe_dp = np.where(div_mask, dp, 1.0)
    u_ax = np.where(div_mask, np.clip((plane_g - a0) / safe_dp, 0.0, 1.0), 0.0)
    U = np.empty((a0.shape[0], 5), dtype=np.float64)
    U[:, 0] = 0.0
    U[:, 1:4] = u_ax
    U[:, 4] = 1.0
    U.sort(axis=1)
    nz, ny, nx = (int(v) for v in shape)
    sub_ok = np.ones(a0.shape[0], dtype=bool)
    inc = j1 > j0
    # Escalate binary64 crossing-ratio near-ties, collapsed zero-dp jumps, multi-voxel jumps, or
    # near-integer scaled endpoints BEFORE float64 subinterval checks.
    fg_need_scale = fg_coord_scale[multi][need] if exact_ray_blk is not None else None
    near_tie = (
        _has_near_u_tie(
            div_mask, u_ax, a0, a1, plane_g,
            allow_sym_shortcut=(exact_ray_blk is None),
            coord_scale_arr=fg_need_scale,
        )
        | np.any(zero_dp_diff, axis=-1)
        | np.any(np.abs(j1 - j0) > 1, axis=-1)
        | ep_near_int[multi][need]
    )
    # 1. Check exact integer DDA voxel on EVERY non-empty open sub-interval (U[k] < U[k+1]).
    for k in range(4):
        active = sub_ok & (~near_tie) & (U[:, k + 1] > U[:, k])
        if np.any(active):
            uk = U[active, k : k + 1]
            vox = np.where(diff[active] & (u_ax[active] <= uk), j_step[active], j0[active])
            in_arr = (
                (vox[:, 0] >= 0) & (vox[:, 0] < nz)
                & (vox[:, 1] >= 0) & (vox[:, 1] < ny)
                & (vox[:, 2] >= 0) & (vox[:, 2] < nx)
            )
            vz = np.clip(vox[:, 0], 0, nz - 1)
            vy = np.clip(vox[:, 1], 0, ny - 1)
            vx = np.clip(vox[:, 2], 0, nx - 1)
            sub_ok[active] &= in_arr & fg_flat[(vz * ny + vy) * nx + vx]
    # 2. Check exact half-open voxel at every internal plane-crossing breakpoint 0 < U[k] < 1.
    for k in (1, 2, 3):
        active = sub_ok & (~near_tie) & (U[:, k] > 0.0) & (U[:, k] < 1.0)
        if np.any(active):
            uk = U[active, k : k + 1]
            crossed = np.where(inc[active], u_ax[active] <= uk, u_ax[active] < uk)
            vox = np.where(diff[active] & crossed, j_step[active], j0[active])
            in_arr = (
                (vox[:, 0] >= 0) & (vox[:, 0] < nz)
                & (vox[:, 1] >= 0) & (vox[:, 1] < ny)
                & (vox[:, 2] >= 0) & (vox[:, 2] < nx)
            )
            vz = np.clip(vox[:, 0], 0, nz - 1)
            vy = np.clip(vox[:, 1], 0, ny - 1)
            vx = np.clip(vox[:, 2], 0, nx - 1)
            sub_ok[active] &= in_arr & fg_flat[(vz * ny + vy) * nx + vx]
    # 3. Resolve all near-tie / multi-jump rows with infinite-precision rational DDA.
    if np.any(near_tie):
        for idx_i in np.flatnonzero(near_tie):
            oi = osh_arr if osh_arr.ndim == 1 else o_need[idx_i]
            if exact_ray_blk is not None:
                ri_e = int(r_need[idx_i])
                si_e = int(s_need[idx_i])
                if len(exact_ray_blk) == 4:
                    er: tuple[Any, ...] | None = (
                        exact_ray_blk[0][ri_e], exact_ray_blk[1][ri_e], exact_ray_blk[2], si_e, exact_ray_blk[3][ri_e]
                    )
                else:
                    er = (exact_ray_blk[0][ri_e], exact_ray_blk[1][ri_e], exact_ray_blk[2], si_e)
            else:
                er = None
            sub_ok[idx_i] = _exact_dda_fg_row(fg_flat, (nz, ny, nx), a0[idx_i], a1[idx_i], oi, exact_ray=er)
    ok[r_need, s_need] = sub_ok
    return ok


def _segment_phi_monotone_ok(
    phi_vol: np.ndarray,
    shape: tuple[int, int, int],
    all_finite: bool,
    p0: np.ndarray,
    p1: np.ndarray,
    *,
    origin_shift: np.ndarray | None = None,
    phase_sign: float = 1.0,
    exact_ray_rows: tuple[np.ndarray, np.ndarray, float, np.ndarray] | None = None,
    phi_bounded: bool = False,
) -> np.ndarray:
    """Exact analytical piecewise-cubic strict monotonicity & finiteness check along ``p0 -> p1``.

    Accepts raw (unshifted) ``phi_vol`` plus ``phase_sign`` so constant-offset centering never
    rounds away sub-ULP reversals before analytical / rational derivative verification.
    """

    k_n = int(p0.shape[0])
    if k_n == 0:
        return np.empty((0,), dtype=bool)
    nz, ny, nx = (int(v) for v in shape)
    sgn = -1.0 if phase_sign < 0.0 else 1.0
    osh_arr = np.zeros(3, dtype=np.int64) if origin_shift is None else np.asarray(origin_shift, dtype=np.int64)
    osh_2d = osh_arr[None, :] if osh_arr.ndim == 1 else osh_arr
    plane_stride = ny * nx
    dp = p1 - p0
    # Re-center large coordinates (>= 1024) via exact Sterbenz truncation so pa = p0_loc + uk * dp
    # preserves full 53-bit precision at large coordinates (e.g. p0 = 2^24) while avoiding extra
    # int64/float64 casts on normal local coordinates and preserving sub-ULP displacements near 0.
    if bool(np.any(np.abs(p0) >= 1024.0)):
        p0_int = np.where(np.abs(p0) >= 2.0, np.trunc(p0).astype(np.int64), 0)
        p0_loc = p0 - p0_int.astype(np.float64)
        p1_loc = p1 - p0_int.astype(np.float64)
        osh_loc = osh_2d - p0_int
    else:
        p0_loc = p0
        p1_loc = p1
        osh_loc = osh_2d
    j0 = np.floor(p0_loc).astype(np.int64) - osh_loc
    j1 = np.floor(p1_loc).astype(np.int64) - osh_loc
    diff = j1 != j0
    any_diff = diff[:, 0] | diff[:, 1] | diff[:, 2]
    # Fast single-cell path for segments that stay strictly inside one voxel cell (any_diff == False)
    # when all_finite=True and exact_ray_rows is None (~45% of 192^3 steps): avoids allocating
    # j_step, plane_g, u_ax, sorting network, and 3 empty k-iterations with bit-identical math.
    if all_finite and exact_ray_rows is None and (not bool(np.all(any_diff))):
        same_m = ~any_diff
        ok_out = np.ones(k_n, dtype=bool)
        # Process single-cell rows in one direct pass (k=0, ua=0, ub=1, du=1, pa=p0_loc, dv=dp).
        s_idx = np.flatnonzero(same_m)
        hi_lim_s = np.array([nz - 2, ny - 2, nx - 2], dtype=np.int64)
        vox_s = np.clip(j0[s_idx], 0, hi_lim_s)
        o_s = osh_loc if osh_loc.shape[0] == 1 else osh_loc[s_idx]
        pa_s = p0_loc[s_idx]
        dv_s = dp[s_idx]
        f0_s = pa_s - (vox_s + o_s)
        np.clip(f0_s, 0.0, 1.0, out=f0_s)
        z0_s, y0_s, x0_s = f0_s[:, 0], f0_s[:, 1], f0_s[:, 2]
        dz_s, dy_s, dx_s = dv_s[:, 0], dv_s[:, 1], dv_s[:, 2]
        base_s = (vox_s[:, 0] * ny + vox_s[:, 1]) * nx + vox_s[:, 2]
        cast_s = phi_vol.dtype != np.float64
        need_ex_s = np.zeros(s_idx.size, dtype=bool)
        flat_s = (dz_s == 0.0) & (z0_s == 0.0)
        if np.any(flat_s):
            all_fs = bool(np.all(flat_s))
            b2 = base_s if all_fs else base_s[flat_s]
            y02 = y0_s if all_fs else y0_s[flat_s]
            x02 = x0_s if all_fs else x0_s[flat_s]
            dy2 = dy_s if all_fs else dy_s[flat_s]
            dx2 = dx_s if all_fs else dx_s[flat_s]
            loc2 = np.arange(s_idx.size, dtype=np.int64) if all_fs else np.flatnonzero(flat_s)
            c000 = phi_vol[b2].astype(np.float64) if cast_s else phi_vol[b2]
            c001 = phi_vol[b2 + 1].astype(np.float64) if cast_s else phi_vol[b2 + 1]
            c010 = phi_vol[b2 + nx].astype(np.float64) if cast_s else phi_vol[b2 + nx]
            c011 = phi_vol[b2 + nx + 1].astype(np.float64) if cast_s else phi_vol[b2 + nx + 1]
            if sgn < 0.0:
                c000, c001, c010, c011 = -c000, -c001, -c010, -c011
            if not phi_bounded:
                cp2 = np.maximum(np.maximum(np.abs(c000), np.abs(c001)), np.maximum(np.abs(c010), np.abs(c011)))
                hg2 = cp2 > 1e290
                if np.any(hg2):
                    need_ex_s[loc2[hg2]] = True
                    c000 = np.where(hg2, 0.0, c000)
                    c001 = np.where(hg2, 0.0, c001)
                    c010 = np.where(hg2, 0.0, c010)
                    c011 = np.where(hg2, 0.0, c011)
            cm2 = np.abs(c000)
            cm2 += np.abs(c001)
            cm2 += np.abs(c010)
            cm2 += np.abs(c011)
            ky2 = c010 - c000
            kx2 = c001 - c000
            kyx2 = c011 - ky2 - kx2 - c000
            B2 = 2.0 * kyx2 * dy2 * dx2
            C2 = (ky2 + kyx2 * x02) * dy2 + (kx2 + kyx2 * y02) * dx2
            q12 = B2 + C2
            eb2 = 1e-11 * np.maximum(1.0, cm2) * (np.abs(dy2) + np.abs(dx2) + 1e-15)
            if phi_bounded:
                neg2 = (C2 < -eb2) | (q12 < -eb2)
                pos2 = (C2 > eb2) & (q12 > eb2)
                amb2 = (~neg2) & (~pos2)
            else:
                fin2 = (~hg2) & np.isfinite(B2) & np.isfinite(C2) & np.isfinite(q12) & np.isfinite(eb2)
                neg2 = fin2 & ((C2 < -eb2) | (q12 < -eb2))
                pos2 = fin2 & (C2 > eb2) & (q12 > eb2)
                amb2 = (~hg2) & (~neg2) & (~pos2)
            if np.any(neg2):
                ok_out[s_idx[loc2[neg2]]] = False
            if np.any(amb2):
                need_ex_s[loc2[amb2]] = True
        rem_s = ~flat_s
        if np.any(rem_s):
            loc3 = np.flatnonzero(rem_s)
            b3 = base_s[rem_s]
            u3 = b3 + plane_stride
            z03, y03, x03 = z0_s[rem_s], y0_s[rem_s], x0_s[rem_s]
            dz3, dy3, dx3 = dz_s[rem_s], dy_s[rem_s], dx_s[rem_s]
            c000 = phi_vol[b3].astype(np.float64) if cast_s else phi_vol[b3]
            c001 = phi_vol[b3 + 1].astype(np.float64) if cast_s else phi_vol[b3 + 1]
            c010 = phi_vol[b3 + nx].astype(np.float64) if cast_s else phi_vol[b3 + nx]
            c011 = phi_vol[b3 + nx + 1].astype(np.float64) if cast_s else phi_vol[b3 + nx + 1]
            c100 = phi_vol[u3].astype(np.float64) if cast_s else phi_vol[u3]
            c101 = phi_vol[u3 + 1].astype(np.float64) if cast_s else phi_vol[u3 + 1]
            c110 = phi_vol[u3 + nx].astype(np.float64) if cast_s else phi_vol[u3 + nx]
            c111 = phi_vol[u3 + nx + 1].astype(np.float64) if cast_s else phi_vol[u3 + nx + 1]
            if sgn < 0.0:
                c000, c001, c010, c011 = -c000, -c001, -c010, -c011
                c100, c101, c110, c111 = -c100, -c101, -c110, -c111
            if not phi_bounded:
                cp3 = np.maximum(
                    np.maximum(np.maximum(np.abs(c000), np.abs(c001)), np.maximum(np.abs(c010), np.abs(c011))),
                    np.maximum(np.maximum(np.abs(c100), np.abs(c101)), np.maximum(np.abs(c110), np.abs(c111))),
                )
                hg3 = cp3 > 1e290
                if np.any(hg3):
                    need_ex_s[loc3[hg3]] = True
                    c000, c001 = np.where(hg3, 0.0, c000), np.where(hg3, 0.0, c001)
                    c010, c011 = np.where(hg3, 0.0, c010), np.where(hg3, 0.0, c011)
                    c100, c101 = np.where(hg3, 0.0, c100), np.where(hg3, 0.0, c101)
                    c110, c111 = np.where(hg3, 0.0, c110), np.where(hg3, 0.0, c111)
            kz3 = c100 - c000
            ky3 = c010 - c000
            kx3 = c001 - c000
            kzy3 = c110 - c100 - c010 + c000
            kzx3 = c101 - c100 - c001 + c000
            kyx3 = c011 - c010 - c001 + c000
            kzyx3 = c111 - c110 - c101 - c011 + c100 + c010 + c001 - c000
            A3 = 3.0 * kzyx3 * dz3 * dy3 * dx3
            B3 = 2.0 * (
                kzy3 * dz3 * dy3 + kzx3 * dz3 * dx3 + kyx3 * dy3 * dx3
                + kzyx3 * (z03 * dy3 * dx3 + y03 * dz3 * dx3 + x03 * dz3 * dy3)
            )
            C3 = (
                (kz3 + kzy3 * y03 + kzx3 * x03 + kzyx3 * y03 * x03) * dz3
                + (ky3 + kzy3 * z03 + kyx3 * x03 + kzyx3 * z03 * x03) * dy3
                + (kx3 + kzx3 * z03 + kyx3 * y03 + kzyx3 * z03 * y03) * dx3
            )
            q13 = A3 + B3 + C3
            qm3 = 0.25 * A3 + 0.5 * B3 + C3
            cm3 = (
                np.abs(c000) + np.abs(c001) + np.abs(c010) + np.abs(c011)
                + np.abs(c100) + np.abs(c101) + np.abs(c110) + np.abs(c111)
            )
            eb3 = 1e-11 * np.maximum(1.0, cm3) * (np.abs(dz3) + np.abs(dy3) + np.abs(dx3) + 1e-15)
            if phi_bounded:
                neg3 = (C3 < -eb3) | (q13 < -eb3) | (qm3 < -eb3)
                pos3 = (C3 > eb3) & (q13 > eb3) & (qm3 > eb3)
                amb3 = (~neg3) & (~pos3)
            else:
                pf3 = (~hg3) & np.isfinite(A3) & np.isfinite(B3) & np.isfinite(C3) & np.isfinite(q13) & np.isfinite(qm3) & np.isfinite(eb3)
                neg3 = pf3 & ((C3 < -eb3) | (q13 < -eb3) | (qm3 < -eb3))
                pos3 = pf3 & (C3 > eb3) & (q13 > eb3) & (qm3 > eb3)
                amb3 = (~hg3) & (~neg3) & (~pos3)
            pa3 = pos3 & (A3 > 0.0)
            if np.any(pa3):
                aa3, bb3, cc3 = A3[pa3], B3[pa3], C3[pa3]
                in3 = (bb3 < 0.0) & ((-0.5 * bb3) < aa3)
                ss3 = np.where(in3, (-0.5 * bb3) / np.where(in3, aa3, 1.0), 0.0)
                in3 &= np.isfinite(ss3) & (ss3 > 0.0) & (ss3 < 1.0)
                qmn3 = np.where(in3, cc3 + 0.5 * bb3 * ss3, eb3[pa3] + 1.0)
                bv3 = in3 & np.isfinite(qmn3) & (qmn3 < -eb3[pa3])
                av3 = in3 & ((~np.isfinite(qmn3)) | ((~bv3) & (qmn3 <= eb3[pa3])))
                neg3[pa3] |= bv3
                amb3[pa3] |= av3
            if np.any(neg3):
                ok_out[s_idx[loc3[neg3]]] = False
            if np.any(amb3):
                need_ex_s[loc3[amb3]] = True
        if np.any(need_ex_s):
            for l_ex in np.flatnonzero(need_ex_s):
                gi_ex = int(s_idx[int(l_ex)])
                oi_ex = osh_arr if osh_arr.ndim == 1 else osh_2d[gi_ex]
                ok_out[gi_ex] = _exact_dda_phi_row(
                    phi_vol, (nz, ny, nx), p0[gi_ex], p1[gi_ex], oi_ex,
                    all_finite=True, phase_sign=phase_sign,
                )
        if np.any(any_diff):
            d_idx = np.flatnonzero(any_diff)
            ok_out[d_idx] = _segment_phi_monotone_ok(
                phi_vol, shape, True, p0[d_idx], p1[d_idx],
                origin_shift=(osh_arr if osh_arr.ndim == 1 else osh_2d[d_idx]),
                phase_sign=phase_sign, exact_ray_rows=None, phi_bounded=phi_bounded,
            )
        return ok_out
    j_step = np.where(j1 > j0, j0 + 1, j0 - 1)
    plane_g = (np.where(j1 > j0, j0 + 1, j0) + osh_loc).astype(np.float64)
    zero_dp_phi = diff & (dp == 0.0)
    div_mask_phi = diff & (~zero_dp_phi)
    u_ax = np.where(div_mask_phi, np.clip((plane_g - p0_loc) / np.where(div_mask_phi, dp, 1.0), 0.0, 1.0), 0.0)
    # Branchless 3-element sorting network on u_ax[:, 0..2] (avoids full (k_n, 5) U allocation & timsort).
    u0_s, u1_s, u2_s = u_ax[:, 0], u_ax[:, 1], u_ax[:, 2]
    t_lo = np.minimum(u0_s, u1_s)
    t_hi = np.maximum(u0_s, u1_s)
    u0_s, u1_s = t_lo, t_hi
    t_lo = np.minimum(u1_s, u2_s)
    t_hi = np.maximum(u1_s, u2_s)
    u1_s, u2_s = t_lo, t_hi
    t_lo = np.minimum(u0_s, u1_s)
    t_hi = np.maximum(u0_s, u1_s)
    u0_s, u1_s = t_lo, t_hi
    z0_u = np.zeros(k_n, dtype=np.float64)
    ones_u = np.ones(k_n, dtype=np.float64)
    u_pairs = ((z0_u, u0_s), (u0_s, u1_s), (u1_s, u2_s), (u2_s, ones_u))

    ok = np.ones(k_n, dtype=bool)
    ep_near_phi = np.zeros(k_n, dtype=bool)
    if exact_ray_rows is not None:
        orig_coord_scale = np.maximum(np.abs(p0), np.abs(p1))
        o_er, d_er, sc_er, s_er = exact_ray_rows[:4]
        s_mag = (np.abs(s_er).astype(np.float64) + 1.0)[:, None]
        orig_coord_scale = np.maximum(
            orig_coord_scale,
            (np.abs(o_er) + s_mag * np.abs(d_er)) / abs(float(sc_er)),
        )
        ep_near_phi = np.any(
            (np.abs(p0 - np.rint(p0)) <= 1e-11 * np.maximum(1.0, orig_coord_scale))
            | (np.abs(p1 - np.rint(p1)) <= 1e-11 * np.maximum(1.0, orig_coord_scale)),
            axis=-1,
        )
    elif p0_loc is not p0:
        orig_coord_scale = np.maximum(np.abs(p0), np.abs(p1))
    else:
        orig_coord_scale = None
    if exact_ray_rows is not None:
        ocs_u = orig_coord_scale if orig_coord_scale is not None else np.maximum(np.abs(p0), np.abs(p1))
        scale_a_phi = np.maximum(
            1.0,
            np.maximum(np.maximum(np.abs(p0_loc), np.abs(p1_loc)), np.maximum(np.abs(plane_g), ocs_u)),
        )
        tau_row_phi: np.ndarray | None = np.where(
            diff,
            (64.0 * 2.220446049250313e-16) * (scale_a_phi / np.where(diff, np.maximum(np.abs(dp), 1e-15), 1.0)),
            0.0,
        ).max(axis=-1)
        delta_p_phi: np.ndarray | None = (64.0 * 2.220446049250313e-16) * np.maximum(1.0, ocs_u).max(axis=-1)
        tiny_dp_exact = np.zeros(k_n, dtype=bool)
    else:
        tau_row_phi = None
        delta_p_phi = None
        # Escalate only the rare unscaled rows with grazing |dp| < 1e-3 across a cell plane
        # directly to exact rational DDA instead of paying per-row uncertainty bands on all rows.
        tiny_dp_exact = np.any(diff & (np.abs(dp) < 1e-3), axis=-1)
    need_exact = (
        _has_near_u_tie(
            div_mask_phi, u_ax, p0_loc, p1_loc, plane_g,
            allow_sym_shortcut=(exact_ray_rows is None),
            coord_scale_arr=orig_coord_scale,
        )
        | tiny_dp_exact
        | np.any(zero_dp_phi, axis=-1)
        | np.any(np.abs(j1 - j0) > 1, axis=-1)
        | ep_near_phi
    )
    hi_vox_lim = np.array([nz - 2, ny - 2, nx - 2], dtype=np.int64)
    for k, (ua, ub) in enumerate(u_pairs):
        du = ub - ua
        active = ok & (~need_exact) & (du > 0.0)
        if not np.any(active):
            continue
        if tau_row_phi is not None:
            unc_u = active & ((4.0 * tau_row_phi) >= du)
            if np.any(unc_u):
                need_exact[unc_u] = True
                active = active & (~unc_u)
                if not np.any(active):
                    continue
        all_act = bool(np.all(active))
        if all_act:
            uk = ua[:, None]
            if k == 3:
                vox = np.clip(j1, 0, hi_vox_lim)
            else:
                vox = np.where(diff & (u_ax <= uk), j_step, j0)
                np.clip(vox, 0, hi_vox_lim, out=vox)
            o_a = osh_loc
            pa = p0_loc if k == 0 else (p0_loc + uk * dp)
            dv = du[:, None] * dp
            act_idx = np.arange(k_n, dtype=np.int64)
        else:
            uk = ua[active, None]
            if k == 3:
                # U[:, 3] == max(u_ax) so every diff axis has u_ax <= uk (and ~need_exact guarantees |j1 - j0| <= 1).
                vox = np.clip(j1[active], 0, hi_vox_lim)
            else:
                vox = np.where(diff[active] & (u_ax[active] <= uk), j_step[active], j0[active])
                np.clip(vox, 0, hi_vox_lim, out=vox)
            o_a = osh_loc if osh_loc.shape[0] == 1 else osh_loc[active]
            pa = p0_loc[active] if k == 0 else (p0_loc[active] + uk * dp[active])
            dv = du[active, None] * dp[active]
            act_idx = np.flatnonzero(active)
        iz, iy, ix = vox[:, 0], vox[:, 1], vox[:, 2]
        if all_finite:
            f0 = pa - (vox + o_a)
            np.clip(f0, 0.0, 1.0, out=f0)
            z0, y0, x0 = f0[:, 0], f0[:, 1], f0[:, 2]
        else:
            z0 = np.clip(pa[:, 0] - (iz + o_a[:, 0]), 0.0, 1.0)
            y0 = np.clip(pa[:, 1] - (iy + o_a[:, 1]), 0.0, 1.0)
            x0 = np.clip(pa[:, 2] - (ix + o_a[:, 2]), 0.0, 1.0)
        dz, dy, dx = dv[:, 0], dv[:, 1], dv[:, 2]

        base = (iz * ny + iy) * nx + ix
        cast_phi = phi_vol.dtype != np.float64
        # Split exact 2D in-plane steps (z0 == 0 and dz == 0, ~70% of rays) BEFORE gathering corners
        # when all_finite=True: avoids both 4/8 upper-plane gathers AND redundant slicing copies.
        if all_finite:
            flat_z = (dz == 0.0) & (z0 == 0.0)
            if np.any(flat_z):
                if bool(np.all(flat_z)):
                    base_2 = base
                    y0_2, x0_2, dy_2, dx_2 = y0, x0, dy, dx
                    idx_2 = act_idx
                else:
                    base_2 = base[flat_z]
                    y0_2, x0_2, dy_2, dx_2 = y0[flat_z], x0[flat_z], dy[flat_z], dx[flat_z]
                    idx_2 = act_idx[flat_z]
                if cast_phi:
                    c000_2 = phi_vol[base_2].astype(np.float64)
                    c001_2 = phi_vol[base_2 + 1].astype(np.float64)
                    c010_2 = phi_vol[base_2 + nx].astype(np.float64)
                    c011_2 = phi_vol[base_2 + nx + 1].astype(np.float64)
                else:
                    c000_2 = phi_vol[base_2]
                    c001_2 = phi_vol[base_2 + 1]
                    c010_2 = phi_vol[base_2 + nx]
                    c011_2 = phi_vol[base_2 + nx + 1]
                if sgn < 0.0:
                    c000_2, c001_2, c010_2, c011_2 = -c000_2, -c001_2, -c010_2, -c011_2
                if not phi_bounded:
                    cp_2 = np.maximum(
                        np.maximum(np.abs(c000_2), np.abs(c001_2)),
                        np.maximum(np.abs(c010_2), np.abs(c011_2)),
                    )
                    huge_2 = cp_2 > 1e290
                    if np.any(huge_2):
                        need_exact[idx_2[huge_2]] = True
                        c000_2 = np.where(huge_2, 0.0, c000_2)
                        c001_2 = np.where(huge_2, 0.0, c001_2)
                        c010_2 = np.where(huge_2, 0.0, c010_2)
                        c011_2 = np.where(huge_2, 0.0, c011_2)
                cm_2 = np.abs(c000_2)
                cm_2 += np.abs(c001_2)
                cm_2 += np.abs(c010_2)
                cm_2 += np.abs(c011_2)
                ky_2 = c010_2
                ky_2 -= c000_2
                kx_2 = c001_2
                kx_2 -= c000_2
                kyx_2 = c011_2
                kyx_2 -= ky_2
                kyx_2 -= kx_2
                kyx_2 -= c000_2
                B_2 = 2.0 * kyx_2 * dy_2 * dx_2
                C_2 = (ky_2 + kyx_2 * x0_2) * dy_2 + (kx_2 + kyx_2 * y0_2) * dx_2
                q1_2 = B_2 + C_2
                if tau_row_phi is not None and delta_p_phi is not None:
                    tr_2 = 4.0 * tau_row_phi[idx_2] / np.maximum(du[idx_2], 1e-15)
                    eb_2 = (
                        np.maximum(1e-11, 8.0 * delta_p_phi[idx_2])
                        * np.maximum(1.0, cm_2)
                        * (np.abs(dy_2) + np.abs(dx_2) + 1e-15)
                        + np.abs(B_2) * tr_2
                    )
                else:
                    eb_2 = 1e-11 * np.maximum(1.0, cm_2) * (np.abs(dy_2) + np.abs(dx_2) + 1e-15)
                # Linear derivative q'(s) = B*s + C on [0, 1] attains its extrema at s=0 (C_2) and s=1 (q1_2).
                if phi_bounded:
                    neg_2 = (C_2 < -eb_2) | (q1_2 < -eb_2)
                    pos_2 = (C_2 > eb_2) & (q1_2 > eb_2)
                    amb_2 = (~neg_2) & (~pos_2)
                else:
                    fin_2 = (~huge_2) & np.isfinite(B_2) & np.isfinite(C_2) & np.isfinite(q1_2) & np.isfinite(eb_2)
                    neg_2 = fin_2 & ((C_2 < -eb_2) | (q1_2 < -eb_2))
                    pos_2 = fin_2 & (C_2 > eb_2) & (q1_2 > eb_2)
                    amb_2 = (~huge_2) & (~neg_2) & (~pos_2)
                if np.any(neg_2):
                    ok[idx_2[neg_2]] = False
                if np.any(amb_2):
                    need_exact[idx_2[amb_2]] = True
            rem_3 = ~flat_z
            if not np.any(rem_3):
                continue
            act_idx = act_idx[rem_3]
            base = base[rem_3]
            z0, y0, x0 = z0[rem_3], y0[rem_3], x0[rem_3]
            dz, dy, dx = dz[rem_3], dy[rem_3], dx[rem_3]
        up = base + plane_stride
        if cast_phi:
            c000 = phi_vol[base].astype(np.float64)
            c001 = phi_vol[base + 1].astype(np.float64)
            c010 = phi_vol[base + nx].astype(np.float64)
            c011 = phi_vol[base + nx + 1].astype(np.float64)
            c100 = phi_vol[up].astype(np.float64)
            c101 = phi_vol[up + 1].astype(np.float64)
            c110 = phi_vol[up + nx].astype(np.float64)
            c111 = phi_vol[up + nx + 1].astype(np.float64)
        else:
            c000 = phi_vol[base]
            c001 = phi_vol[base + 1]
            c010 = phi_vol[base + nx]
            c011 = phi_vol[base + nx + 1]
            c100 = phi_vol[up]
            c101 = phi_vol[up + 1]
            c110 = phi_vol[up + nx]
            c111 = phi_vol[up + nx + 1]
        if sgn < 0.0:
            c000, c001, c010, c011 = -c000, -c001, -c010, -c011
            c100, c101, c110, c111 = -c100, -c101, -c110, -c111

        if not all_finite:
            uz0 = (pa[:, 0] < (iz + o_a[:, 0] + 1)) | (dz != 0.0)
            uz1 = (pa[:, 0] > (iz + o_a[:, 0])) | (dz != 0.0)
            uy0 = (pa[:, 1] < (iy + o_a[:, 1] + 1)) | (dy != 0.0)
            uy1 = (pa[:, 1] > (iy + o_a[:, 1])) | (dy != 0.0)
            ux0 = (pa[:, 2] < (ix + o_a[:, 2] + 1)) | (dx != 0.0)
            ux1 = (pa[:, 2] > (ix + o_a[:, 2])) | (dx != 0.0)
            a000 = uz0 & uy0 & ux0
            a001 = uz0 & uy0 & ux1
            a010 = uz0 & uy1 & ux0
            a011 = uz0 & uy1 & ux1
            a100 = uz1 & uy0 & ux0
            a101 = uz1 & uy0 & ux1
            a110 = uz1 & uy1 & ux0
            a111 = uz1 & uy1 & ux1
            fin = (
                (~a000 | np.isfinite(c000))
                & (~a001 | np.isfinite(c001))
                & (~a010 | np.isfinite(c010))
                & (~a011 | np.isfinite(c011))
                & (~a100 | np.isfinite(c100))
                & (~a101 | np.isfinite(c101))
                & (~a110 | np.isfinite(c110))
                & (~a111 | np.isfinite(c111))
            )
            # Mask both inactive AND non-finite active-corner rows to 0 before polynomial arithmetic
            # so active +/-inf corners never trigger inf * 0 = NaN warnings prior to rejection.
            c000 = np.where(fin & a000, c000, 0.0)
            c001 = np.where(fin & a001, c001, 0.0)
            c010 = np.where(fin & a010, c010, 0.0)
            c011 = np.where(fin & a011, c011, 0.0)
            c100 = np.where(fin & a100, c100, 0.0)
            c101 = np.where(fin & a101, c101, 0.0)
            c110 = np.where(fin & a110, c110, 0.0)
            c111 = np.where(fin & a111, c111, 0.0)
        else:
            fin = np.ones(c000.shape[0], dtype=bool)

        if not phi_bounded:
            cp_3 = np.maximum(
                np.maximum(np.maximum(np.abs(c000), np.abs(c001)), np.maximum(np.abs(c010), np.abs(c011))),
                np.maximum(np.maximum(np.abs(c100), np.abs(c101)), np.maximum(np.abs(c110), np.abs(c111))),
            )
            huge_3 = fin & (cp_3 > 1e290)
            if np.any(huge_3):
                need_exact[act_idx[huge_3]] = True
                c000 = np.where(huge_3, 0.0, c000)
                c001 = np.where(huge_3, 0.0, c001)
                c010 = np.where(huge_3, 0.0, c010)
                c011 = np.where(huge_3, 0.0, c011)
                c100 = np.where(huge_3, 0.0, c100)
                c101 = np.where(huge_3, 0.0, c101)
                c110 = np.where(huge_3, 0.0, c110)
                c111 = np.where(huge_3, 0.0, c111)

        kz = c100 - c000
        ky = c010 - c000
        kx = c001 - c000
        kzy = c110 - c100 - c010 + c000
        kzx = c101 - c100 - c001 + c000
        kyx = c011 - c010 - c001 + c000
        kzyx = c111 - c110 - c101 - c011 + c100 + c010 + c001 - c000

        # Exact derivative q'(s) = A s^2 + B s + C of the trilinear cubic on s in [0, 1].
        A = 3.0 * kzyx * dz * dy * dx
        B = 2.0 * (
            kzy * dz * dy
            + kzx * dz * dx
            + kyx * dy * dx
            + kzyx * (z0 * dy * dx + y0 * dz * dx + x0 * dz * dy)
        )
        C = (
            (kz + kzy * y0 + kzx * x0 + kzyx * y0 * x0) * dz
            + (ky + kzy * z0 + kyx * x0 + kzyx * z0 * x0) * dy
            + (kx + kzx * z0 + kyx * y0 + kzyx * z0 * y0) * dx
        )
        q1 = A + B + C
        q_mid = 0.25 * A + 0.5 * B + C
        # Scale of corner summation for detecting binary64 cancellation near 0.
        c_mag = (
            np.abs(c000) + np.abs(c001) + np.abs(c010) + np.abs(c011)
            + np.abs(c100) + np.abs(c101) + np.abs(c110) + np.abs(c111)
        )
        if tau_row_phi is not None and delta_p_phi is not None:
            tr_3 = 4.0 * tau_row_phi[act_idx] / np.maximum(du[act_idx], 1e-15)
            eps_band = (
                np.maximum(1e-11, 8.0 * delta_p_phi[act_idx])
                * np.maximum(1.0, c_mag)
                * (np.abs(dz) + np.abs(dy) + np.abs(dx) + 1e-15)
                + (2.0 * np.abs(A) + np.abs(B)) * tr_3
                + np.abs(A) * (tr_3 * tr_3)
            )
        else:
            eps_band = 1e-11 * np.maximum(1.0, c_mag) * (np.abs(dz) + np.abs(dy) + np.abs(dx) + 1e-15)
        if phi_bounded:
            clearly_neg = (~fin) | (C < -eps_band) | (q1 < -eps_band) | (q_mid < -eps_band)
            clearly_pos = fin & (C > eps_band) & (q1 > eps_band) & (q_mid > eps_band)
            ambig = (~clearly_neg) & (~clearly_pos)
        else:
            poly_fin = (~huge_3) & np.isfinite(A) & np.isfinite(B) & np.isfinite(C) & np.isfinite(q1) & np.isfinite(q_mid) & np.isfinite(eps_band)
            clearly_neg = (~fin) | (poly_fin & ((C < -eps_band) | (q1 < -eps_band) | (q_mid < -eps_band)))
            clearly_pos = fin & poly_fin & (C > eps_band) & (q1 > eps_band) & (q_mid > eps_band)
            ambig = (~huge_3) & (~clearly_neg) & (~clearly_pos)
        pos_a = clearly_pos & (A > 0.0)
        if np.any(pos_a):
            aa = A[pos_a]
            bb = B[pos_a]
            cc = C[pos_a]
            # Overflow-free interior vertex check: s* = (-0.5 * B) / A in (0, 1) <=> B < 0 and -0.5 * B < A,
            # with q'(s*) = C + 0.5 * B * s* (never squares B, so |B| = 2^600 never overflows).
            in_int = (bb < 0.0) & ((-0.5 * bb) < aa)
            s_star = np.where(in_int, (-0.5 * bb) / np.where(in_int, aa, 1.0), 0.0)
            in_int &= np.isfinite(s_star) & (s_star > 0.0) & (s_star < 1.0)
            q_min = np.where(in_int, cc + 0.5 * bb * s_star, eps_band[pos_a] + 1.0)
            bad_v = in_int & np.isfinite(q_min) & (q_min < -eps_band[pos_a])
            amb_v = in_int & ((~np.isfinite(q_min)) | ((~bad_v) & (q_min <= eps_band[pos_a])))
            clearly_neg[pos_a] |= bad_v
            ambig[pos_a] |= amb_v
        if np.any(clearly_neg):
            ok[act_idx[clearly_neg]] = False
        if np.any(ambig):
            need_exact[act_idx[ambig]] = True

    exact_rows = np.flatnonzero(ok & need_exact)
    if exact_rows.size > 0:
        # Cache exact rational DDA subintervals per unique (p0, p1) geometry and evaluate their
        # float64 derivative band in one vectorized NumPy batch before scalar Fraction fallback.
        if exact_ray_rows is not None:
            for idx_i in exact_rows:
                oi = osh_arr if osh_arr.ndim == 1 else osh_2d[idx_i]
                if len(exact_ray_rows) == 5:
                    er_i: tuple[Any, ...] = (
                        exact_ray_rows[0][idx_i], exact_ray_rows[1][idx_i], exact_ray_rows[2],
                        int(exact_ray_rows[3][idx_i]), exact_ray_rows[4][idx_i],
                    )
                else:
                    er_i = (
                        exact_ray_rows[0][idx_i], exact_ray_rows[1][idx_i], exact_ray_rows[2],
                        int(exact_ray_rows[3][idx_i]),
                    )
                ok[idx_i] = _exact_dda_phi_row(
                    phi_vol, (nz, ny, nx), p0[idx_i], p1[idx_i], oi,
                    all_finite=all_finite, phase_sign=phase_sign, exact_ray=er_i,
                )
        elif exact_rows.size <= 32 or not all_finite:
            bp_cache: dict[tuple[float, ...], tuple[list[tuple[int, int]], list[tuple[int, int]], list[tuple[int, int]]]] = {}
            for idx_i in exact_rows:
                oi = osh_arr if osh_arr.ndim == 1 else osh_2d[idx_i]
                p0_i = p0[idx_i]
                p1_i = p1[idx_i]
                ckey = (
                    float(p0_i[0]), float(p0_i[1]), float(p0_i[2]),
                    float(p1_i[0]), float(p1_i[1]), float(p1_i[2]),
                    int(oi[0]) if p0_i[0] != p1_i[0] else 0,
                    int(oi[1]) if p0_i[1] != p1_i[1] else 0,
                    int(oi[2]) if p0_i[2] != p1_i[2] else 0,
                )
                cached = bp_cache.get(ckey)
                if cached is None:
                    cached = _exact_dda_breakpoints_rat(p0_i, p1_i, oi)
                    bp_cache[ckey] = cached
                ok[idx_i] = _exact_dda_phi_row(
                    phi_vol, (nz, ny, nx), p0_i, p1_i, oi,
                    all_finite=all_finite, phase_sign=phase_sign, precomputed_rat=cached,
                )
        else:
            # Vectorized fast path for large batches of exact-DDA tie rows (all_finite=True).
            # Each unique (p0, p1) produces exact rational relative cell offsets (rz, ry, rx, ua, du).
            sub_cache: dict[
                tuple[float, ...],
                tuple[
                    tuple[list[tuple[int, int]], list[tuple[int, int]], list[tuple[int, int]]],
                    list[tuple[int, int, int, float, float]],
                ],
            ] = {}
            b_row: list[int] = []
            b_iz: list[int] = []
            b_iy: list[int] = []
            b_ix: list[int] = []
            b_ua: list[float] = []
            b_du: list[float] = []
            row_rat: dict[int, tuple[list[tuple[int, int]], list[tuple[int, int]], list[tuple[int, int]]]] = {}
            for idx_i in exact_rows:
                ii = int(idx_i)
                oi = osh_arr if osh_arr.ndim == 1 else osh_2d[ii]
                o0_i, o1_i, o2_i = int(oi[0]), int(oi[1]), int(oi[2])
                p0_i = p0[ii]
                p1_i = p1[ii]
                ckey = (
                    float(p0_i[0]), float(p0_i[1]), float(p0_i[2]),
                    float(p1_i[0]), float(p1_i[1]), float(p1_i[2]),
                )
                ent = sub_cache.get(ckey)
                if ent is None:
                    rat = _exact_dda_breakpoints_rat(p0_i, p1_i, np.zeros(3, dtype=np.int64))
                    P0_c, dP_c, U_c = rat
                    f0_c, f1_c, f2_c = math.floor(float(p0_i[0])), math.floor(float(p0_i[1])), math.floor(float(p0_i[2]))
                    subs: list[tuple[int, int, int, float, float]] = []
                    for kk_s in range(len(U_c) - 1):
                        an, ad = U_c[kk_s]
                        bn, bd = U_c[kk_s + 1]
                        um = (an * bd + bn * ad, 2 * ad * bd)
                        rz = _exact_floor_at_rat(P0_c[0], dP_c[0], um) if dP_c[0][0] else f0_c
                        ry = _exact_floor_at_rat(P0_c[1], dP_c[1], um) if dP_c[1][0] else f1_c
                        rx = _exact_floor_at_rat(P0_c[2], dP_c[2], um) if dP_c[2][0] else f2_c
                        subs.append((rz, ry, rx, an / ad, (bn * ad - an * bd) / (ad * bd)))
                    ent = (rat, subs)
                    sub_cache[ckey] = ent
                rat, subs = ent
                row_rat[ii] = rat
                for rz, ry, rx, ua_f, du_f in subs:
                    b_row.append(ii)
                    b_iz.append(min(max(rz - o0_i, 0), nz - 2))
                    b_iy.append(min(max(ry - o1_i, 0), ny - 2))
                    b_ix.append(min(max(rx - o2_i, 0), nx - 2))
                    b_ua.append(ua_f)
                    b_du.append(du_f)
            br_a = np.asarray(b_row, dtype=np.int64)
            iz_b = np.asarray(b_iz, dtype=np.int64)
            iy_b = np.asarray(b_iy, dtype=np.int64)
            ix_b = np.asarray(b_ix, dtype=np.int64)
            ua_b = np.asarray(b_ua, dtype=np.float64)
            du_b = np.asarray(b_du, dtype=np.float64)
            o_b = osh_loc if osh_loc.shape[0] == 1 else osh_loc[br_a]
            pa_b = p0_loc[br_a] + ua_b[:, None] * dp[br_a]
            dv_b = du_b[:, None] * dp[br_a]
            z0_b = np.clip(pa_b[:, 0] - (iz_b + o_b[:, 0]), 0.0, 1.0)
            y0_b = np.clip(pa_b[:, 1] - (iy_b + o_b[:, 1]), 0.0, 1.0)
            x0_b = np.clip(pa_b[:, 2] - (ix_b + o_b[:, 2]), 0.0, 1.0)
            dz_b, dy_b, dx_b = dv_b[:, 0], dv_b[:, 1], dv_b[:, 2]
            base_b = (iz_b * ny + iy_b) * nx + ix_b
            up_b = base_b + plane_stride
            if phi_vol.dtype != np.float64:
                c000_b = phi_vol[base_b].astype(np.float64)
                c001_b = phi_vol[base_b + 1].astype(np.float64)
                c010_b = phi_vol[base_b + nx].astype(np.float64)
                c011_b = phi_vol[base_b + nx + 1].astype(np.float64)
                c100_b = phi_vol[up_b].astype(np.float64)
                c101_b = phi_vol[up_b + 1].astype(np.float64)
                c110_b = phi_vol[up_b + nx].astype(np.float64)
                c111_b = phi_vol[up_b + nx + 1].astype(np.float64)
            else:
                c000_b, c001_b = phi_vol[base_b], phi_vol[base_b + 1]
                c010_b, c011_b = phi_vol[base_b + nx], phi_vol[base_b + nx + 1]
                c100_b, c101_b = phi_vol[up_b], phi_vol[up_b + 1]
                c110_b, c111_b = phi_vol[up_b + nx], phi_vol[up_b + nx + 1]
            if sgn < 0.0:
                c000_b, c001_b, c010_b, c011_b = -c000_b, -c001_b, -c010_b, -c011_b
                c100_b, c101_b, c110_b, c111_b = -c100_b, -c101_b, -c110_b, -c111_b
            cp_b = np.maximum(
                np.maximum(np.maximum(np.abs(c000_b), np.abs(c001_b)), np.maximum(np.abs(c010_b), np.abs(c011_b))),
                np.maximum(np.maximum(np.abs(c100_b), np.abs(c101_b)), np.maximum(np.abs(c110_b), np.abs(c111_b))),
            )
            huge_b = cp_b > 1e290
            if np.any(huge_b):
                c000_b = np.where(huge_b, 0.0, c000_b)
                c001_b = np.where(huge_b, 0.0, c001_b)
                c010_b = np.where(huge_b, 0.0, c010_b)
                c011_b = np.where(huge_b, 0.0, c011_b)
                c100_b = np.where(huge_b, 0.0, c100_b)
                c101_b = np.where(huge_b, 0.0, c101_b)
                c110_b = np.where(huge_b, 0.0, c110_b)
                c111_b = np.where(huge_b, 0.0, c111_b)
            kz_b, ky_b, kx_b = c100_b - c000_b, c010_b - c000_b, c001_b - c000_b
            kzy_b = c110_b - c100_b - c010_b + c000_b
            kzx_b = c101_b - c100_b - c001_b + c000_b
            kyx_b = c011_b - c010_b - c001_b + c000_b
            kzyx_b = c111_b - c110_b - c101_b - c011_b + c100_b + c010_b + c001_b - c000_b
            A_b = 3.0 * kzyx_b * dz_b * dy_b * dx_b
            B_b = 2.0 * (
                kzy_b * dz_b * dy_b + kzx_b * dz_b * dx_b + kyx_b * dy_b * dx_b
                + kzyx_b * (z0_b * dy_b * dx_b + y0_b * dz_b * dx_b + x0_b * dz_b * dy_b)
            )
            C_b = (
                (kz_b + kzy_b * y0_b + kzx_b * x0_b + kzyx_b * y0_b * x0_b) * dz_b
                + (ky_b + kzy_b * z0_b + kyx_b * x0_b + kzyx_b * z0_b * x0_b) * dy_b
                + (kx_b + kzx_b * z0_b + kyx_b * y0_b + kzyx_b * z0_b * y0_b) * dx_b
            )
            q1_b = A_b + B_b + C_b
            qm_b = 0.25 * A_b + 0.5 * B_b + C_b
            cm_b = (
                np.abs(c000_b) + np.abs(c001_b) + np.abs(c010_b) + np.abs(c011_b)
                + np.abs(c100_b) + np.abs(c101_b) + np.abs(c110_b) + np.abs(c111_b)
            )
            eb_b = 1e-11 * np.maximum(1.0, cm_b) * (np.abs(dz_b) + np.abs(dy_b) + np.abs(dx_b) + 1e-15)
            fin_pb = (~huge_b) & np.isfinite(A_b) & np.isfinite(B_b) & np.isfinite(C_b) & np.isfinite(q1_b) & np.isfinite(qm_b) & np.isfinite(eb_b)
            neg_b = fin_pb & ((C_b < -eb_b) | (q1_b < -eb_b) | (qm_b < -eb_b))
            pos_b = fin_pb & (C_b > eb_b) & (q1_b > eb_b) & (qm_b > eb_b)
            amb_b = huge_b | (~fin_pb) | ((~neg_b) & (~pos_b))
            pa_pos = pos_b & (A_b > 0.0)
            if np.any(pa_pos):
                aa_b, bb_b, cc_b = A_b[pa_pos], B_b[pa_pos], C_b[pa_pos]
                in_b = (bb_b < 0.0) & ((-0.5 * bb_b) < aa_b)
                ss_b = np.where(in_b, (-0.5 * bb_b) / np.where(in_b, aa_b, 1.0), 0.0)
                in_b &= np.isfinite(ss_b) & (ss_b > 0.0) & (ss_b < 1.0)
                qmin_b = np.where(in_b, cc_b + 0.5 * bb_b * ss_b, eb_b[pa_pos] + 1.0)
                bad_b = in_b & np.isfinite(qmin_b) & (qmin_b < -eb_b[pa_pos])
                amb_vb = in_b & ((~np.isfinite(qmin_b)) | ((~bad_b) & (qmin_b <= eb_b[pa_pos])))
                neg_b[pa_pos] |= bad_b
                amb_b[pa_pos] |= amb_vb
            if np.any(neg_b):
                ok[br_a[neg_b]] = False
            if np.any(amb_b):
                for ii in np.unique(br_a[amb_b]):
                    if ok[ii]:
                        oi = osh_arr if osh_arr.ndim == 1 else osh_2d[int(ii)]
                        ok[ii] = _exact_dda_phi_row(
                            phi_vol, (nz, ny, nx), p0[int(ii)], p1[int(ii)], oi,
                            all_finite=True, phase_sign=phase_sign, force_exact_deriv=True,
                            precomputed_rat=row_rat[int(ii)],
                        )
    return ok


def _find_trilinear_crossing_frac(
    phi_vol: np.ndarray,
    shape: tuple[int, int, int],
    all_finite: bool,
    p0: np.ndarray,
    dp: np.ndarray,
    phi_a: np.ndarray,
    phi_b: np.ndarray,
    kk: np.ndarray,
    *,
    origin_shift: np.ndarray | None = None,
    return_valid: bool = False,
    return_width: bool = False,
    return_bounds: bool = False,
    raw_phi_vol: np.ndarray | None = None,
    phase_sign: float = 1.0,
    raw_shift: float = 0.0,
    c_ridge: float = 0.0,
    offset_fr: Fraction | None = None,
    exact_ray_rows: tuple[Any, ...] | None = None,
    c_scale_init: np.ndarray | None = None,
    affine: tuple[float, float, float] | None = None,
) -> np.ndarray | tuple[Any, ...]:
    """Exact root ``u in [0, 1]`` solving ``phi_trilinear(p0 + u * dp) == kk`` on monotone brackets."""

    osh_arr = np.zeros(3, dtype=np.int64) if origin_shift is None else np.asarray(origin_shift, dtype=np.int64)
    nz, ny, nx = (int(v) for v in shape)
    plane_st = ny * nx
    ex_vol = phi_vol if raw_phi_vol is None else raw_phi_vol
    ex_sgn = 1.0 if raw_phi_vol is None else float(phase_sign)
    ex_sh = 0.0 if raw_phi_vol is None else float(raw_shift)
    ex_cr = 0.0 if raw_phi_vol is None else float(c_ridge)
    ex_off = None if raw_phi_vol is None else offset_fr

    # Re-center coordinates with |p0| >= 2 via exact Sterbenz truncation (p0 - trunc(p0) in (-1, 1))
    # while leaving |p0| < 2 bit-unchanged so sub-ULP negative displacements like -2^-56 are preserved.
    osh_2d = osh_arr[None, :] if osh_arr.ndim == 1 else osh_arr
    p0_int = np.where(np.abs(p0) >= 2.0, np.trunc(p0).astype(np.int64), 0)
    p0_loc = p0 - p0_int.astype(np.float64)
    osh_loc = osh_2d - p0_int
    kk_is_int = (kk.dtype == object) or np.issubdtype(kk.dtype, np.integer)
    kk_f64 = np.array([float(v) for v in kk], dtype=np.float64) if kk.dtype == object else np.asarray(kk, dtype=np.float64)
    c_scale = np.maximum(1.0, np.maximum(np.abs(kk_f64), np.maximum(np.abs(phi_a), np.abs(phi_b))))
    if c_scale_init is not None:
        c_scale = np.maximum(c_scale, c_scale_init)
    else:
        def _c_abs(off_idx: np.ndarray) -> np.ndarray:
            v_c = phi_vol[off_idx].astype(np.float64)
            if affine is not None:
                with np.errstate(over="ignore", invalid="ignore"):
                    if affine[0] != 0.0:
                        v_c = v_c - float(affine[0])
                    if affine[1] < 0.0:
                        v_c = -v_c
                    if affine[2] != 0.0:
                        v_c = v_c - float(affine[2])
            return np.abs(v_c)

        pf_0 = np.floor(p0_loc).astype(np.int64) - osh_loc
        iz_0 = np.clip(pf_0[:, 0], 0, nz - 2)
        iy_0 = np.clip(pf_0[:, 1], 0, ny - 2)
        ix_0 = np.clip(pf_0[:, 2], 0, nx - 2)
        b_0 = (iz_0 * ny + iy_0) * nx + ix_0
        u_0 = b_0 + plane_st
        for off in (b_0, b_0 + 1, b_0 + nx, b_0 + nx + 1, u_0, u_0 + 1, u_0 + nx, u_0 + nx + 1):
            vv = _c_abs(off)
            c_scale = np.maximum(c_scale, np.where(np.isfinite(vv), vv, 0.0))
        pf_1 = np.floor(p0_loc + dp).astype(np.int64) - osh_loc
        iz_1 = np.clip(pf_1[:, 0], 0, nz - 2)
        iy_1 = np.clip(pf_1[:, 1], 0, ny - 2)
        ix_1 = np.clip(pf_1[:, 2], 0, nx - 2)
        diff_ep = (iz_1 != iz_0) | (iy_1 != iy_0) | (ix_1 != ix_0)
        if np.any(diff_ep):
            b_1 = (iz_1[diff_ep] * ny + iy_1[diff_ep]) * nx + ix_1[diff_ep]
            u_1 = b_1 + plane_st
            cs_d = c_scale[diff_ep]
            for off in (b_1, b_1 + 1, b_1 + nx, b_1 + nx + 1, u_1, u_1 + 1, u_1 + nx, u_1 + nx + 1):
                vv = _c_abs(off)
                cs_d = np.maximum(cs_d, np.where(np.isfinite(vv), vv, 0.0))
            c_scale[diff_ep] = cs_d

    u_lo = np.zeros(kk.shape[0], dtype=np.float64)
    u_hi = np.ones(kk.shape[0], dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        f_lo = phi_a - kk_f64
        f_hi = phi_b - kk_f64
    valid = np.ones(kk.shape[0], dtype=bool)
    # Propagate scaled stored-ray coordinate rounding uncertainty into endpoint, loop, and IVT
    # residual bands so rounded binary64 endpoints can never certify a shifted root bracket.
    coord_err = np.full(kk.shape[0], 5e-14, dtype=np.float64)
    if exact_ray_rows is not None:
        o_er, d_er, sc_er, s_er = exact_ray_rows[:4]
        with np.errstate(over="ignore", invalid="ignore"):
            p_mag = np.maximum(
                np.maximum(np.abs(p0), np.abs(p0 + dp)),
                (np.abs(o_er) + (np.abs(s_er).astype(np.float64) + 1.0)[:, None] * np.abs(d_er)) / abs(float(sc_er)),
            ).max(axis=-1)
            coord_err = np.maximum(coord_err, (64.0 * 2.220446049250313e-16) * np.maximum(1.0, p_mag))
    # Verify exact rational bracket endpoints when binary64 endpoint residual is near 0 or overflows
    # so a rounded endpoint or extreme inactive corner never warns or fabricates a root.
    with np.errstate(over="ignore", invalid="ignore"):
        ep_tol = np.maximum(1e-11, 8.0 * coord_err) * c_scale
    chk_ep = np.flatnonzero(
        (~np.isfinite(f_lo))
        | (~np.isfinite(f_hi))
        | (~np.isfinite(ep_tol))
        | (f_lo >= 0.0)
        | (f_hi < 0.0)
        | (np.abs(f_lo) <= ep_tol)
        | (np.abs(f_hi) <= ep_tol)
        | (np.abs(kk_f64) >= float(2**52))
        | ((raw_phi_vol is not None) and (abs(ex_sh) >= float(2**52)))
    )
    for gi in chk_ep:
        igi = int(gi)
        oi = osh_arr if osh_arr.ndim == 1 else osh_arr[igi]
        er_g: tuple[Any, ...] | None = None
        if exact_ray_rows is not None:
            if len(exact_ray_rows) == 5:
                er_g = (
                    exact_ray_rows[0][igi], exact_ray_rows[1][igi], exact_ray_rows[2],
                    int(exact_ray_rows[3][igi]), exact_ray_rows[4][igi],
                )
            else:
                er_g = (
                    exact_ray_rows[0][igi], exact_ray_rows[1][igi], exact_ray_rows[2],
                    int(exact_ray_rows[3][igi]),
                )
        kk_g = int(kk[igi]) if kk_is_int else float(kk[igi])
        s0 = _exact_trilinear_residual_sign(
            ex_vol, shape, p0[igi], dp[igi], 0.0, kk_g, oi,
            phase_sign=ex_sgn, raw_shift=ex_sh, c_ridge=ex_cr, offset_fr=ex_off, exact_ray=er_g,
        )
        s1 = _exact_trilinear_residual_sign(
            ex_vol, shape, p0[igi], dp[igi], 1.0, kk_g, oi,
            phase_sign=ex_sgn, raw_shift=ex_sh, c_ridge=ex_cr, offset_fr=ex_off, exact_ray=er_g,
        )
        if s0 is None or s1 is None or not (s0 < 0 and s1 >= 0):
            valid[igi] = False

    with np.errstate(over="ignore", invalid="ignore"):
        df_init = f_hi - f_lo
        ok_init = np.isfinite(f_lo) & np.isfinite(f_hi) & np.isfinite(df_init) & (df_init > 0.0)
        denom = np.where(ok_init, df_init, 1.0)
        u_cur = np.where(ok_init, np.clip(-np.where(ok_init, f_lo, 0.0) / denom, 0.0, 1.0), 0.5)
    prev_side = np.zeros(kk.shape[0], dtype=np.int8)
    # Illinois secant with guaranteed bisection every 4th step gives 40 guaranteed bisections
    # inside 160 iterations (2^-40 << 1e-10) on adversarial kinked brackets while letting smooth
    # brackets converge via superlinear secant steps in ~4 iterations.
    for it in range(160):
        active = valid & ((u_hi - u_lo) > 1e-10)
        if not np.any(active):
            break
        act_idx = np.flatnonzero(active)
        with np.errstate(over="ignore", invalid="ignore"):
            eps_z = coord_err[act_idx] * c_scale[act_idx]
        if it > 0:
            du = u_hi[act_idx] - u_lo[act_idx]
            with np.errstate(over="ignore", invalid="ignore"):
                df = f_hi[act_idx] - f_lo[act_idx]
                use_bis = (
                    ((it % 4) == 3)
                    | (~np.isfinite(df))
                    | (df <= 0.0)
                    | (~np.isfinite(eps_z))
                    | (~np.isfinite(f_lo[act_idx]))
                    | (~np.isfinite(f_hi[act_idx]))
                    | (np.abs(f_lo[act_idx]) <= eps_z)
                    | (np.abs(f_hi[act_idx]) <= eps_z)
                    | (np.abs(kk_f64[act_idx]) >= float(2**52))
                )
                safe_fl = np.where(use_bis, 0.0, f_lo[act_idx])
                safe_df = np.where(use_bis, 1.0, df)
                u_sec = u_lo[act_idx] - safe_fl * du / safe_df
                u_try = np.where(
                    use_bis | (~np.isfinite(u_sec)),
                    0.5 * (u_lo[act_idx] + u_hi[act_idx]),
                    np.clip(u_sec, u_lo[act_idx] + 0.02 * du, u_hi[act_idx] - 0.02 * du),
                )
            u_cur[act_idx] = u_try
        pts = p0_loc[act_idx] + u_cur[act_idx, None] * dp[act_idx]
        o_act = osh_loc[act_idx]
        f_raw, cmax_pts = _sample_trilinear(
            phi_vol, shape, pts, all_finite=all_finite, origin_shift=o_act, return_cmax=True, affine=affine
        )
        c_scale[act_idx] = np.maximum(c_scale[act_idx], cmax_pts)
        with np.errstate(over="ignore", invalid="ignore"):
            eps_z = coord_err[act_idx] * c_scale[act_idx]
            f_val = f_raw - kk_f64[act_idx]
        # Verify binary64 f_val within +/- eps_z of 0 (or huge |kk| >= 2^52, or scaled near-plane,
        # or overflowing tolerance): use vectorized +/- 4e-11 IVT bracketing only when both probe
        # residuals strictly exceed finite coordinate + trilinear uncertainty.
        huge_k = np.abs(kk_f64[act_idx]) >= float(2**52)
        near_pl = (
            np.any(np.abs(pts - np.rint(pts)) <= 16.0 * coord_err[act_idx, None], axis=-1)
            if exact_ray_rows is not None
            else np.zeros(act_idx.shape[0], dtype=bool)
        )
        fin_ez = np.isfinite(eps_z)
        z_local = np.flatnonzero((~np.isfinite(f_val)) | (~fin_ez) | (np.abs(f_val) <= eps_z) | huge_k | near_pl)
        done = np.zeros(act_idx.shape[0], dtype=bool)
        ivt_done = np.zeros(act_idx.shape[0], dtype=bool)
        ivt_lo = np.empty(act_idx.shape[0], dtype=np.float64)
        ivt_hi = np.empty(act_idx.shape[0], dtype=np.float64)
        neg = np.isfinite(f_val) & fin_ez & (~huge_k) & (~near_pl) & (f_val < -eps_z)
        pos = np.isfinite(f_val) & fin_ez & (~huge_k) & (~near_pl) & (f_val > eps_z)
        if z_local.size > 0:
            z_gi = act_idx[z_local]
            u_z = u_cur[z_gi]
            u_l = np.maximum(u_lo[z_gi], u_z - 4e-11)
            u_r = np.minimum(u_hi[z_gi], u_z + 4e-11)
            o_z = osh_loc[z_gi]
            pts_l = p0_loc[z_gi] + u_l[:, None] * dp[z_gi]
            pts_r = p0_loc[z_gi] + u_r[:, None] * dp[z_gi]
            f_l, cm_l = _sample_trilinear(
                phi_vol, shape, pts_l, all_finite=all_finite, origin_shift=o_z, return_cmax=True, affine=affine
            )
            f_r, cm_r = _sample_trilinear(
                phi_vol, shape, pts_r, all_finite=all_finite, origin_shift=o_z, return_cmax=True, affine=affine
            )
            with np.errstate(over="ignore", invalid="ignore"):
                f_l = f_l - kk_f64[z_gi]
                f_r = f_r - kk_f64[z_gi]
                ez_z = coord_err[z_gi] * np.maximum(c_scale[z_gi], np.maximum(cm_l, cm_r))
            pl_lr = (
                np.any(np.abs(pts_l - np.rint(pts_l)) <= 16.0 * coord_err[z_gi, None], axis=-1)
                | np.any(np.abs(pts_r - np.rint(pts_r)) <= 16.0 * coord_err[z_gi, None], axis=-1)
                if exact_ray_rows is not None
                else np.zeros(z_gi.shape[0], dtype=bool)
            )
            bracketed = (
                (~huge_k[z_local])
                & (~pl_lr)
                & np.isfinite(f_l)
                & np.isfinite(f_r)
                & np.isfinite(ez_z)
                & (f_l < -ez_z)
                & (f_r > ez_z)
            )
            if np.any(bracketed):
                zl_b = z_local[bracketed]
                ivt_done[zl_b] = True
                ivt_lo[zl_b] = u_l[bracketed]
                ivt_hi[zl_b] = u_r[bracketed]
            for zl, gi in zip(z_local[~bracketed], z_gi[~bracketed]):
                igi = int(gi)
                oi = osh_arr if osh_arr.ndim == 1 else osh_arr[igi]
                er_g = None
                if exact_ray_rows is not None:
                    if len(exact_ray_rows) == 5:
                        er_g = (
                            exact_ray_rows[0][igi], exact_ray_rows[1][igi], exact_ray_rows[2],
                            int(exact_ray_rows[3][igi]), exact_ray_rows[4][igi],
                        )
                    else:
                        er_g = (
                            exact_ray_rows[0][igi], exact_ray_rows[1][igi], exact_ray_rows[2],
                            int(exact_ray_rows[3][igi]),
                        )
                kk_g = int(kk[igi]) if kk_is_int else float(kk[igi])
                sgn = _exact_trilinear_residual_sign(
                    ex_vol, shape, p0[igi], dp[igi], float(u_cur[igi]), kk_g, oi,
                    phase_sign=ex_sgn, raw_shift=ex_sh, c_ridge=ex_cr, offset_fr=ex_off, exact_ray=er_g,
                )
                if sgn is None:
                    valid[igi] = False
                    done[int(zl)] = True
                elif sgn == 0:
                    done[int(zl)] = True
                elif sgn < 0:
                    neg[int(zl)] = True
                else:
                    pos[int(zl)] = True
        u_a = u_cur[act_idx]
        lo_a = u_lo[act_idx]
        hi_a = u_hi[act_idx]
        flo_a = f_lo[act_idx]
        fhi_a = f_hi[act_idx]
        ps_a = prev_side[act_idx]
        lo_a = np.where(ivt_done, ivt_lo, np.where(done | neg, u_a, lo_a))
        hi_a = np.where(ivt_done, ivt_hi, np.where(done | pos, u_a, hi_a))
        # Illinois damping halves the stale endpoint residual when the same side repeats.
        flo_a = np.where(neg, f_val, np.where(pos & (ps_a == 1), 0.5 * flo_a, flo_a))
        fhi_a = np.where(pos, f_val, np.where(neg & (ps_a == -1), 0.5 * fhi_a, fhi_a))
        prev_side[act_idx] = np.where(neg, -1, np.where(pos, 1, 0)).astype(np.int8)
        u_lo[act_idx] = lo_a
        u_hi[act_idx] = hi_a
        f_lo[act_idx] = flo_a
        f_hi[act_idx] = fhi_a
    frac = 0.5 * (u_lo + u_hi)
    width = np.maximum(0.0, u_hi - u_lo)
    valid &= np.isfinite(u_lo) & np.isfinite(u_hi) & np.isfinite(frac) & (width <= 1e-10)
    if return_bounds:
        if return_width:
            return (frac, valid, width, u_lo, u_hi) if return_valid else (frac, width, u_lo, u_hi)
        return (frac, valid, u_lo, u_hi) if return_valid else (frac, u_lo, u_hi)
    if return_width:
        return (frac, valid, width) if return_valid else (frac, width)
    return (frac, valid) if return_valid else frac


def _global_vox_in_fg(
    fg_flat: np.ndarray,
    shape: tuple[int, int, int],
    global_pts: np.ndarray,
    origin: np.ndarray,
    scale: float,
) -> np.ndarray:
    """Half-open foreground check on global target coordinates without origin-subtraction cancellation."""

    nz, ny, nx = (int(v) for v in shape)
    out = np.zeros(global_pts.shape[0], dtype=bool)
    if global_pts.shape[0] == 0:
        return out
    fin_g = np.all(np.isfinite(global_pts), axis=-1)
    if not np.any(fin_g):
        return out
    gp = global_pts[fin_g]
    with np.errstate(over="ignore", invalid="ignore"):
        q_f = gp / scale
    _MAX_I64 = float(2**60)
    in_i64 = np.all(np.isfinite(q_f) & (np.abs(q_f) < _MAX_I64), axis=-1)
    if not np.any(in_i64):
        return out
    gp_ok = gp[in_i64]
    can_int_orig = bool(np.all(np.isfinite(origin) & (np.abs(origin) < _MAX_I64)))
    if can_int_orig:
        origin_int = np.rint(origin).astype(np.int64)
        if np.all(origin == origin_int.astype(np.float64)):
            vox = _exact_floor_div(gp_ok, scale) - origin_int[None, :]
        else:
            q_sub = gp_ok / scale - origin[None, :]
            sub_ok = np.all(np.isfinite(q_sub) & (np.abs(q_sub) < _MAX_I64), axis=-1)
            vox = np.where(sub_ok[:, None], np.floor(np.where(sub_ok[:, None], q_sub, -1.0)), -1.0).astype(np.int64)
    else:
        q_sub = gp_ok / scale - origin[None, :]
        sub_ok = np.all(np.isfinite(q_sub) & (np.abs(q_sub) < _MAX_I64), axis=-1)
        vox = np.where(sub_ok[:, None], np.floor(np.where(sub_ok[:, None], q_sub, -1.0)), -1.0).astype(np.int64)
    in_arr = (
        (vox[:, 0] >= 0) & (vox[:, 0] < nz)
        & (vox[:, 1] >= 0) & (vox[:, 1] < ny)
        & (vox[:, 2] >= 0) & (vox[:, 2] < nx)
    )
    vz = np.clip(vox[:, 0], 0, nz - 1)
    vy = np.clip(vox[:, 1], 0, ny - 1)
    vx = np.clip(vox[:, 2], 0, nx - 1)
    idx_out = np.flatnonzero(fin_g)[in_i64]
    out[idx_out] = in_arr & fg_flat[(vz * ny + vy) * nx + vx]
    return out


def _orthonormal_basis(n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two unit vectors spanning the plane orthogonal to each row of ``n``."""

    axis = np.array([0.0, 0.0, 1.0])
    alt = np.array([1.0, 0.0, 0.0])
    ref = np.where(np.abs(n[:, 2:3]) > 0.9, alt[None, :], axis[None, :])
    e1 = np.cross(n, ref)
    e1 /= np.maximum(np.linalg.norm(e1, axis=1, keepdims=True), 1e-9)
    e2 = np.cross(n, e1)
    e2 /= np.maximum(np.linalg.norm(e2, axis=1, keepdims=True), 1e-9)
    return e1, e2


def _normalize_q_tile(
    Q: Any,
    spatial_shape: tuple[int, int, int],
    *,
    q_layout: str = "auto",
) -> np.ndarray:
    """Validate and normalize a 5-channel ``Q`` tensor to channel-first ``(5, D, H, W)``.

    ``q_layout`` may be ``"auto"`` (default), ``"channel_first"``, or ``"channel_last"``.
    When ``q_layout="auto"`` and ``spatial_shape == (5, 5, 5)`` (making ``(5, 5, 5, 5)``
    ambiguous between channel-first and channel-last), raises ``ValueError`` so callers
    disambiguate explicitly instead of silently misinterpreting the tensor layout.
    """

    layout = str(q_layout).strip().lower()
    if layout not in ("auto", "channel_first", "channel_last"):
        raise ValueError(f"q_layout must be 'auto', 'channel_first', or 'channel_last', got {q_layout!r}")
    q_arr = np.asarray(Q)
    ch_first = (5,) + spatial_shape
    ch_last = spatial_shape + (5,)
    if layout == "channel_first":
        if q_arr.shape != ch_first:
            raise ValueError(f"Q must have channel-first shape {ch_first}, got {q_arr.shape}")
        return q_arr
    if layout == "channel_last":
        if q_arr.shape != ch_last:
            raise ValueError(f"Q must have channel-last shape {ch_last}, got {q_arr.shape}")
        return np.moveaxis(q_arr, -1, 0)
    if ch_first == ch_last and q_arr.shape == ch_first:
        raise ValueError(
            f"Ambiguous Q shape {q_arr.shape} for spatial shape {spatial_shape}; "
            "pass q_layout='channel_first' or q_layout='channel_last' explicitly"
        )
    if q_arr.shape == ch_first:
        return q_arr
    if q_arr.shape == ch_last:
        return np.moveaxis(q_arr, -1, 0)
    raise ValueError(
        f"Q must have shape {ch_first} (channel-first) or {ch_last} (channel-last), got {q_arr.shape}"
    )


def _empty_store() -> WindingStoreData:
    return WindingStoreData(
        origin=np.empty((0, 3), dtype=np.float32),
        step=np.empty((0, 3), dtype=np.float32),
        seed_winding=np.empty((0,), dtype=np.int16),
        crossing_t=np.empty((0,), dtype=np.float32),
        crossing_level=np.empty((0,), dtype=np.int16),
        offsets=np.array([0], dtype=np.int64),
        shard_ray_counts=[0],
        shard_names=["shard_0"],
        root_manifest={"source": "wsm_v3_bridge", "num_rays": 0, "num_crossings": 0},
    )


def extract_rays_from_tile(
    phi: np.ndarray,
    band_p: np.ndarray,
    Q: np.ndarray,
    fg_mask: np.ndarray,
    tile_origin_zyx: Sequence[int] | np.ndarray,
    umbilicus_fn: Callable[[Any], np.ndarray],
    cfg: WSMRayConfig | None = None,
    *,
    q_layout: str = "auto",
) -> WindingStoreData:
    """Cast multi-directional 3D rays through one tile and emit a canonical ``WindingStoreData``.

    ``umbilicus_fn(z)`` must map target ``z`` coordinates to ``(y, x)`` scroll centre coordinates
    as a piecewise-linear function on integer target-``z`` knots (including constant centres,
    matching ``vesuvius-windsync``'s slice-indexed umbilicus spline).  Retained tilted rays are
    certified for strict outward radial progression across every integer-``z`` knot interval
    spanning both exact (``float64``) and serialized (``float32``) crossing positions, with exact
    rational sign verification on uncertain derivatives.
    """

    cfg = cfg or WSMRayConfig()
    phi_in = np.asarray(phi)
    is_f32_phi = phi_in.dtype == np.float32
    ph = phi_in if is_f32_phi else np.asarray(phi_in, dtype=np.float64)
    bp_in = np.asarray(band_p)
    bp = bp_in if bp_in.dtype == np.float32 else np.asarray(bp_in, dtype=np.float64)
    fg = np.asarray(fg_mask, dtype=bool)
    if ph.ndim != 3:
        raise ValueError(f"phi must be 3D (S, S, S), got {ph.shape}")
    if bp.shape != ph.shape or fg.shape != ph.shape:
        raise ValueError(f"phi/band_p/fg_mask shape mismatch: {ph.shape}, {bp.shape}, {fg.shape}")
    q_arr = _normalize_q_tile(Q, ph.shape, q_layout=q_layout)

    nz, ny, nx = ph.shape
    margin = int(cfg.margin)
    if any(2 * margin + 2 > n for n in (nz, ny, nx)):
        raise ValueError(f"margin {margin} does not fit a tile of shape {ph.shape}")
    origin = np.asarray(tile_origin_zyx, dtype=np.float64).reshape(3)
    if not np.all(np.isfinite(origin)):
        raise ValueError(f"tile_origin_zyx must be finite, got {tile_origin_zyx!r}")
    scale = float(cfg.coord_scale)
    # Serialized WindingStoreData stores float32 ray steps and origins; reject unrepresentable
    # coord_scale (e.g. 2^1023) up front before any scaled coordinate arithmetic can overflow.
    _FLT32_MAX = float(np.finfo(np.float32).max)
    if scale > _FLT32_MAX:
        return _empty_store()

    sign_val, phi_all_finite, raw_shift, c_ridge, offset_fr, has_fg_fin, phi_bounded = _orient_tile_phase_sign(
        ph, bp, fg, origin, umbilicus_fn, scale, float(cfg.band_thresh), compute_centering=True
    )
    if not has_fg_fin:
        return _empty_store()
    if raw_shift == 0.0 and sign_val > 0.0 and c_ridge == 0.0:
        phi_rel = ph
        phi_raw_src = ph
        phi_aff: tuple[float, float, float] | None = None
    elif is_f32_phi:
        # Apply (c - raw_shift) * sign_val - c_ridge on gathered float64 corners inside
        # _sample_trilinear instead of allocating two 56 MB float64 copies of a 192^3 float32 tile.
        phi_rel = ph
        phi_raw_src = ph
        phi_aff = (raw_shift, sign_val, c_ridge)
    else:
        phi_raw_src = ph
        phi_rel = np.empty_like(ph)
        phi_aff = None
        with np.errstate(over="ignore", invalid="ignore"):
            np.subtract(ph, raw_shift, out=phi_rel)
            if sign_val < 0.0:
                phi_rel *= -1.0
            if c_ridge != 0.0:
                phi_rel -= c_ridge

    # ---- seed grid ------------------------------------------------------
    stride = int(cfg.ray_stride)
    gz = np.arange(margin, nz - margin, stride, dtype=np.int32)
    gy = np.arange(margin, ny - margin, stride, dtype=np.int32)
    gx = np.arange(margin, nx - margin, stride, dtype=np.int32)
    if gz.size == 0 or gy.size == 0 or gx.size == 0:
        return _empty_store()
    GZ, GY, GX = np.meshgrid(gz, gy, gx, indexing="ij")
    seeds = np.stack((GZ.ravel(), GY.ravel(), GX.ravel()), axis=-1)
    keep = fg[seeds[:, 0], seeds[:, 1], seeds[:, 2]]
    seeds = seeds[keep]
    if seeds.shape[0] == 0:
        return _empty_store()

    with np.errstate(over="ignore", invalid="ignore"):
        pts_seed = (seeds.astype(np.float64) + origin) * scale
        pts_seed_f32 = pts_seed.astype(np.float32)
    seed_fin = np.all(np.isfinite(pts_seed), axis=-1) & np.all(np.isfinite(pts_seed_f32), axis=-1)
    if not np.all(seed_fin):
        seeds = seeds[seed_fin]
        pts_seed = pts_seed[seed_fin]
        if seeds.shape[0] == 0:
            return _empty_store()
    r_hat = _radial_hat(pts_seed, umbilicus_fn)
    # The sheet-normal field is evaluated on the seed lattice itself: those are the only points
    # where a casting direction is needed, and a dense ``(5, S, S, S)`` Cardano pass would cost
    # several seconds per tile.  Every voxel value is bit-identical to the dense field's value.
    q_seeds = q_arr[:, seeds[:, 0], seeds[:, 1], seeds[:, 2]]
    q_seed_fin = np.all(np.isfinite(q_seeds), axis=0)
    n_seed, aniso_seed = eigendecomp_q_3x3_numpy(np.where(q_seed_fin[None, :], q_seeds, 0.0))
    n_seed = np.asarray(n_seed, dtype=np.float64)
    aniso_seed = np.asarray(aniso_seed, dtype=np.float64)
    n_seed /= np.maximum(np.linalg.norm(n_seed, axis=-1, keepdims=True), 1e-12)
    n_seed = n_seed * np.where(np.sum(n_seed * r_hat, axis=1) < 0.0, -1.0, 1.0)[:, None]
    e1, e2 = _orthonormal_basis(n_seed)

    cone = cfg.cone_angles_rad
    blocks: list[np.ndarray] = []
    block_is_normal: list[bool] = []
    for angle in cone:
        ca, sa = float(np.cos(angle)), float(np.sin(angle))
        blocks.append(ca * n_seed + sa * e1)
        block_is_normal.append(True)
    tilt = cfg.axial_tilt_rad
    if tilt > 0.0:
        ct, st = float(np.cos(tilt)), float(np.sin(tilt))
        blocks.append(ct * n_seed + st * e2)
        block_is_normal.append(True)
        blocks.append(ct * n_seed - st * e2)
        block_is_normal.append(True)
    if cfg.include_radial:
        blocks.append(r_hat.copy())
        block_is_normal.append(False)
    dirs = np.stack(blocks, axis=0)                                     # (K, P, 3)
    dirs = dirs / np.maximum(np.linalg.norm(dirs, axis=-1, keepdims=True), 1e-12)

    # Orient every cast outward (``d . r_hat > 0``) and drop directions missing ``min_outward_cos``
    # or relying on an isotropic / repeated-eigenvalue Q tensor (aniso <= 1e-6).  Only when
    # ``include_radial=True`` does a barren seed receive a single radial ray (never duplicated).
    dots = np.einsum("kpd,pd->kp", dirs, r_hat)
    dirs = dirs * np.where(dots < 0.0, -1.0, 1.0)[..., None]
    # Strictly positive outward projection is required even when min_outward_cos == 0.0.
    valid = (np.abs(dots) > 0.0) & (np.abs(dots) >= float(cfg.min_outward_cos))
    ambig_q = (
        (~q_seed_fin)
        | (~np.isfinite(aniso_seed))
        | (~np.all(np.isfinite(n_seed), axis=-1))
        | (aniso_seed <= 1e-6)
    )
    if np.any(ambig_q):
        for k_idx, is_nrm in enumerate(block_is_normal):
            if is_nrm:
                valid[k_idx, ambig_q] = False
    if cfg.include_radial:
        r_hat_ok = np.linalg.norm(r_hat, axis=-1) > 0.5
        barren = (~np.any(valid, axis=0)) & r_hat_ok
        if np.any(barren):
            dirs[-1, barren] = r_hat[barren]
            valid[-1, barren] = True
    valid_flat = valid.reshape(-1)
    if not np.any(valid_flat):
        return _empty_store()
    row_seed = np.tile(np.arange(seeds.shape[0], dtype=np.int64), dirs.shape[0])[valid_flat]
    dirs = dirs.reshape(-1, 3)[valid_flat]
    # Reject any degenerate zero/sub-unit direction before float32 target quantization.
    dir_ok = np.linalg.norm(dirs, axis=-1) > 0.5
    if not np.all(dir_ok):
        row_seed = row_seed[dir_ok]
        dirs = dirs[dir_ok]
        if dirs.shape[0] == 0:
            return _empty_store()
    n_rays = int(dirs.shape[0])

    m = int(cfg.max_ray_length)
    ts = np.arange(m, dtype=np.float64)
    # Quantize ray origins and directions to the exact float32 representation stored in
    # WindingStoreData BEFORE ray marching, and split each ray anchor into integer voxel
    # anchor + fractional remainder ``anc_frac`` in [0, 1) (origin_shift = -anc_int_local).
    # Marching ``rel_pos = anc_frac + t * dirs`` centered near 0 preserves sub-ULP negative
    # displacements (e.g. -2.22e-18 * t) at EVERY nonzero integer coordinate, not only 0.
    raw_anchors = seeds[row_seed].astype(np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        orig_target_f32 = ((origin[None, :] + raw_anchors) * scale).astype(np.float32)
        step_target_f32 = (dirs * scale).astype(np.float32)
    f32_fin = np.all(np.isfinite(orig_target_f32), axis=-1) & np.all(np.isfinite(step_target_f32), axis=-1)
    if not np.all(f32_fin):
        orig_target_f32 = orig_target_f32[f32_fin]
        step_target_f32 = step_target_f32[f32_fin]
        if orig_target_f32.shape[0] == 0:
            return _empty_store()
        n_rays = int(orig_target_f32.shape[0])
    # Re-validate strict outward radial projection on the serialized float32 ray geometry using
    # overflow-safe scaled radial differences, escalating near-zero / near-threshold projections to
    # exact rational arithmetic so normalized float roundoff (e.g. 3*0.8 - 4*0.6 > 0) never passes.
    orig_t64 = orig_target_f32.astype(np.float64)
    step_t64 = step_target_f32.astype(np.float64)
    uy_q = np.asarray(umbilicus_fn(orig_t64[:, 0]), dtype=np.float64)
    if uy_q.ndim == 1:
        uy_q = uy_q[None, :]
    uy_q = np.broadcast_to(uy_q, (orig_t64.shape[0], 2))
    uy_q_fin = np.all(np.isfinite(uy_q), axis=-1)
    with np.errstate(over="ignore", invalid="ignore"):
        rad_y_q = _safe_diff_sign_preserving(orig_t64[:, 1], uy_q[:, 0])
        rad_x_q = _safe_diff_sign_preserving(orig_t64[:, 2], uy_q[:, 1])
        rm_q = np.maximum(np.abs(rad_y_q), np.abs(rad_x_q))
        sm_q = np.max(np.abs(step_t64), axis=-1)
        rm_safe = np.where(np.isfinite(rm_q) & (rm_q > 0.0), rm_q, 1.0)
        sm_safe = np.where(np.isfinite(sm_q) & (sm_q > 0.0), sm_q, 1.0)
        ry_u = np.where(np.isfinite(rad_y_q), rad_y_q / rm_safe, 0.0)
        rx_u = np.where(np.isfinite(rad_x_q), rad_x_q / rm_safe, 0.0)
        rad_hu = np.hypot(ry_u, rx_u)
        st_u = step_t64 / sm_safe[:, None]
        step_hu = np.sqrt(st_u[:, 0] * st_u[:, 0] + st_u[:, 1] * st_u[:, 1] + st_u[:, 2] * st_u[:, 2])
        raw_dot_u = st_u[:, 1] * ry_u + st_u[:, 2] * rx_u
        dot_mag_u = np.abs(st_u[:, 1] * ry_u) + np.abs(st_u[:, 2] * rx_u) + 1e-15
        denom_u = np.maximum(step_hu * rad_hu, 1e-30)
        cos_q = raw_dot_u / denom_u
    min_cos = float(cfg.min_outward_cos)
    half_sc = 0.5 * scale
    step_ok_q = np.isfinite(sm_q) & (sm_q > (half_sc / np.maximum(step_hu, 1.0)))
    rad_ok_q = uy_q_fin & np.isfinite(rm_q) & (rm_q > (1e-6 / np.maximum(rad_hu, 1.0)))
    q_out_ok = step_ok_q & rad_ok_q & (raw_dot_u > 0.0) & (cos_q >= min_cos)
    near_q = (
        step_ok_q
        & rad_ok_q
        & (
            (np.abs(raw_dot_u) <= 1e-11 * dot_mag_u)
            | (np.abs(cos_q - min_cos) <= 1e-11)
        )
    )
    if np.any(near_q):
        min_cos_sq = Fraction(min_cos) ** 2
        for iq in np.flatnonzero(near_q):
            iiq = int(iq)
            sy = Fraction(float(step_t64[iiq, 1]))
            sx = Fraction(float(step_t64[iiq, 2]))
            sz = Fraction(float(step_t64[iiq, 0]))
            ry = Fraction(float(orig_t64[iiq, 1])) - Fraction(float(uy_q[iiq, 0]))
            rx = Fraction(float(orig_t64[iiq, 2])) - Fraction(float(uy_q[iiq, 1]))
            ex_dot = sy * ry + sx * rx
            if ex_dot <= 0:
                q_out_ok[iiq] = False
            elif min_cos > 0.0:
                s_sq = sz * sz + sy * sy + sx * sx
                r_sq = ry * ry + rx * rx
                q_out_ok[iiq] = (ex_dot * ex_dot) >= (min_cos_sq * s_sq * r_sq)
            else:
                q_out_ok[iiq] = True
    if not np.all(q_out_ok):
        orig_target_f32 = orig_target_f32[q_out_ok]
        step_target_f32 = step_target_f32[q_out_ok]
        orig_t64 = orig_t64[q_out_ok]
        step_t64 = step_t64[q_out_ok]
        if orig_target_f32.shape[0] == 0:
            return _empty_store()
        n_rays = int(orig_target_f32.shape[0])
    origin_in_i64 = bool(np.all(np.isfinite(origin) & (np.abs(origin) < float(2**60))))
    origin_int = np.rint(origin).astype(np.int64) if origin_in_i64 else np.zeros(3, dtype=np.int64)
    origin_is_int = origin_in_i64 and bool(np.all(origin == origin_int.astype(np.float64)))
    dirs = step_t64 / scale
    if origin_is_int:
        with np.errstate(over="ignore", invalid="ignore"):
            q_o = orig_t64 / scale
        o_i64_ok = np.all(np.isfinite(q_o) & (np.abs(q_o) < float(2**60)), axis=-1)
        if not np.all(o_i64_ok):
            orig_target_f32 = orig_target_f32[o_i64_ok]
            step_target_f32 = step_target_f32[o_i64_ok]
            orig_t64 = orig_t64[o_i64_ok]
            step_t64 = step_t64[o_i64_ok]
            dirs = dirs[o_i64_ok]
            if orig_target_f32.shape[0] == 0:
                return _empty_store()
            n_rays = int(orig_target_f32.shape[0])
        g_anc_int = _exact_floor_div(orig_t64, scale)
        anc_int_local = g_anc_int - origin_int[None, :]
        if scale == 1.0:
            anc_frac_t = orig_t64 - g_anc_int.astype(np.float64)
        else:
            # Exact rational remainder orig_t - g_int * scale avoids catastrophic cancellation
            # at large coordinates (e.g. 300000.0 - 999999 * 0.3 losing the 3.7e-11 offset).
            sc_fr_a = Fraction(float(scale))
            rem_cache: dict[tuple[float, int], float] = {}
            anc_frac_t = np.empty_like(orig_t64)
            flat_o64 = orig_t64.ravel()
            flat_gi = g_anc_int.ravel()
            flat_af = anc_frac_t.ravel()
            for ii_a in range(flat_o64.size):
                ov = float(flat_o64[ii_a])
                gv = int(flat_gi[ii_a])
                ck = (ov, gv)
                rv = rem_cache.get(ck)
                if rv is None:
                    rv = float(Fraction(ov) - gv * sc_fr_a)
                    rem_cache[ck] = rv
                flat_af[ii_a] = rv
        anchors = anc_frac_t / scale
    else:
        with np.errstate(over="ignore", invalid="ignore"):
            loc_anc = orig_t64 / scale - origin[None, :]
        # Reject rays whose float32-quantized origin drifts outside the tile's local voxel range
        # BEFORE casting to int64 (e.g. origin=(2^90+2^65,0,0) quantizing to loc_anc_z=-2^65).
        loc_hi = np.array([float(nz + 1), float(ny + 1), float(nx + 1)], dtype=np.float64)[None, :]
        loc_ok = np.all(np.isfinite(loc_anc) & (loc_anc >= -2.0) & (loc_anc <= loc_hi), axis=-1)
        if not np.all(loc_ok):
            orig_target_f32 = orig_target_f32[loc_ok]
            step_target_f32 = step_target_f32[loc_ok]
            orig_t64 = orig_t64[loc_ok]
            step_t64 = step_t64[loc_ok]
            dirs = dirs[loc_ok]
            loc_anc = loc_anc[loc_ok]
            if orig_target_f32.shape[0] == 0:
                return _empty_store()
            n_rays = int(orig_target_f32.shape[0])
        anc_int_local = np.floor(loc_anc).astype(np.int64)
        g_anc_int = anc_int_local + origin_int[None, :]
        anchors = loc_anc - anc_int_local.astype(np.float64)
        anc_frac_t = anchors * scale
    # In relative coordinates ``rel_pos``, local voxel index is ``floor(rel_pos) + anc_int_local
    # = floor(rel_pos) - (-anc_int_local)``, so per-ray ``origin_shift = -anc_int_local``.
    ray_osh = -anc_int_local
    lo_int = np.array([margin, margin, margin], dtype=np.int64)
    hi_int = np.array([nz - margin - 1, ny - margin - 1, nx - margin - 1], dtype=np.int64)

    # Compute exact analytical box-exit upper bound per ray and sort rays by exit length so each
    # batch only steps up to its own max exit step (cuts ~60% out-of-box work with zero change
    # to any ray's crossings).
    lo_rel_all = (lo_int[None, :] + ray_osh).astype(np.float64)
    hi_rel_all = (hi_int[None, :] + ray_osh).astype(np.float64)
    t_exit = np.full(n_rays, float(m - 1), dtype=np.float64)
    for ax in range(3):
        da = dirs[:, ax]
        pos_d = da > 0.0
        neg_d = da < 0.0
        if np.any(pos_d):
            t_exit[pos_d] = np.minimum(t_exit[pos_d], (hi_rel_all[pos_d, ax] - anchors[pos_d, ax]) / da[pos_d])
        if np.any(neg_d):
            t_exit[neg_d] = np.minimum(t_exit[neg_d], (lo_rel_all[neg_d, ax] - anchors[neg_d, ax]) / da[neg_d])
    t_exit_steps = np.clip(np.ceil(np.maximum(t_exit, 0.0)).astype(np.int64) + 2, 1, m)
    ray_perm = np.argsort(t_exit_steps, kind="stable")
    anchors = anchors[ray_perm]
    anc_frac_t = anc_frac_t[ray_perm]
    g_anc_int = g_anc_int[ray_perm]
    orig_t64 = orig_t64[ray_perm]
    dirs = dirs[ray_perm]
    step_t64 = step_t64[ray_perm]
    orig_target_f32 = orig_target_f32[ray_perm]
    step_target_f32 = step_target_f32[ray_perm]
    ray_osh = ray_osh[ray_perm]
    lo_rel_all = lo_rel_all[ray_perm]
    hi_rel_all = hi_rel_all[ray_perm]
    t_exit_steps = t_exit_steps[ray_perm]

    # ---- sample the fields (chunked by ray batches) ---------------------
    # Keep phase sampling in float64 so sub-ULP float32 rounding never turns a genuine double
    # crossing into a single-integer bracket, and sample foreground with exact half-open floor
    # ownership so overhanging border rays cannot leak crossings outside fg / bbox_zyx.
    shape3 = (nz, ny, nx)
    phi_raw_vol = phi_raw_src.ravel()
    phi_vol = phi_rel.ravel()
    bp_vol = bp.ravel()
    fg_flat = fg.ravel()
    fg_x2 = fg[:, :, :-1] & fg[:, :, 1:]
    fg_xy2 = fg_x2[:, :-1, :] & fg_x2[:, 1:, :]
    fg_cube_ok = fg_xy2[:-1, :, :] & fg_xy2[1:, :, :]
    phi_rays = np.full((n_rays, m), np.nan, dtype=np.float64)
    cmax_rays = np.ones((n_rays, m), dtype=np.float64)
    bp_rays = np.zeros((n_rays, m), dtype=bp.dtype)
    step_fg_ok = np.zeros((n_rays, m - 1), dtype=bool)
    for r0 in range(0, n_rays, _RAY_CHUNK):
        r1 = min(n_rays, r0 + _RAY_CHUNK)
        m_blk = int(t_exit_steps[r1 - 1])
        # Divide by scale AFTER multiplying by integer step t so rational target steps like
        # (25 * -7) / 25 = -7.0 remain exact instead of accumulating step/scale pre-rounding.
        if scale == 1.0:
            pos = anchors[r0:r1, None, :] + ts[None, :m_blk, None] * dirs[r0:r1, None, :]
        else:
            pos = (anc_frac_t[r0:r1, None, :] + ts[None, :m_blk, None] * step_t64[r0:r1, None, :]) / scale
        o_blk = ray_osh[r0:r1]
        lo_rel = lo_rel_all[r0:r1]
        hi_rel = hi_rel_all[r0:r1]
        pz, py, px = pos[..., 0], pos[..., 1], pos[..., 2]
        if scale == 1.0 or not origin_is_int:
            in_box = (
                (pz >= lo_rel[:, 0:1]) & (pz <= hi_rel[:, 0:1])
                & (py >= lo_rel[:, 1:2]) & (py <= hi_rel[:, 1:2])
                & (px >= lo_rel[:, 2:3]) & (px <= hi_rel[:, 2:3])
            )
        else:
            # Guard box boundaries against binary64 division rounding (e.g. 8.0 / 1.6 rounding up to 5.0).
            box_tol = 1e-11 * np.maximum(1.0, np.abs(pos))
            in_box = (
                (pz >= lo_rel[:, 0:1] - box_tol[..., 0]) & (pz <= hi_rel[:, 0:1] + box_tol[..., 0])
                & (py >= lo_rel[:, 1:2] - box_tol[..., 1]) & (py <= hi_rel[:, 1:2] + box_tol[..., 1])
                & (px >= lo_rel[:, 2:3] - box_tol[..., 2]) & (px <= hi_rel[:, 2:3] + box_tol[..., 2])
            )
            near_bnd = in_box & (
                (np.abs(pz - lo_rel[:, 0:1]) <= box_tol[..., 0]) | (np.abs(pz - hi_rel[:, 0:1]) <= box_tol[..., 0])
                | (np.abs(py - lo_rel[:, 1:2]) <= box_tol[..., 1]) | (np.abs(py - hi_rel[:, 1:2]) <= box_tol[..., 1])
                | (np.abs(px - lo_rel[:, 2:3]) <= box_tol[..., 2]) | (np.abs(px - hi_rel[:, 2:3]) <= box_tol[..., 2])
            )
            if np.any(near_bnd):
                rn_b, sn_b = np.nonzero(near_bnd)
                for rb_i, sb_i in zip(rn_b, sn_b):
                    rgi = r0 + int(rb_i)
                    er_b = (orig_t64[rgi], step_t64[rgi], scale, int(sb_i), g_anc_int[rgi])
                    ok_b = True
                    for ax_b in range(3):
                        p_ex = _exact_ray_coord_fr(er_b, ax_b, Fraction(0))
                        if p_ex < int(lo_rel[int(rb_i), ax_b]) or p_ex > int(hi_rel[int(rb_i), ax_b]):
                            ok_b = False
                            break
                    in_box[int(rb_i), int(sb_i)] = ok_b
        fg_r = np.zeros((r1 - r0, m_blk), dtype=bool)
        if np.any(in_box):
            r_in, s_in = np.nonzero(in_box)
            pos_in = pos[r_in, s_in]
            o_in = o_blk[r_in]
            pf_in = np.floor(pos_in).astype(np.int64) - o_in
            if scale != 1.0 and origin_is_int:
                near_fl = np.any(
                    np.abs(pos_in - np.rint(pos_in)) <= 1e-11 * np.maximum(1.0, np.abs(pos_in)),
                    axis=-1,
                )
                if np.any(near_fl):
                    for ii_f in np.flatnonzero(near_fl):
                        iif = int(ii_f)
                        rgi = r0 + int(r_in[iif])
                        er_f = (orig_t64[rgi], step_t64[rgi], scale, int(s_in[iif]), g_anc_int[rgi])
                        for ax_f in range(3):
                            pf_in[iif, ax_f] = math.floor(_exact_ray_coord_fr(er_f, ax_f, Fraction(0))) - int(o_in[iif, ax_f])
            in_arr_in = (
                (pf_in[:, 0] >= 0) & (pf_in[:, 0] < nz)
                & (pf_in[:, 1] >= 0) & (pf_in[:, 1] < ny)
                & (pf_in[:, 2] >= 0) & (pf_in[:, 2] < nx)
            )
            pf_c = np.clip(pf_in, 0, np.array([nz - 1, ny - 1, nx - 1], dtype=np.int64))
            fg_in = in_arr_in & fg_flat[(pf_c[:, 0] * ny + pf_c[:, 1]) * nx + pf_c[:, 2]]
            fg_r[r_in, s_in] = fg_in
            if np.any(fg_in):
                r_fg = r_in[fg_in]
                s_fg = s_in[fg_in]
                pos_fg = pos_in[fg_in]
                o_fg = o_in[fg_in]
                phi_fg, cmax_fg = _sample_trilinear(
                    phi_vol, shape3, pos_fg, all_finite=phi_all_finite, origin_shift=o_fg, return_cmax=True, affine=phi_aff
                )
                bp_fg = np.clip(
                    _sample_nearest(bp_vol, shape3, pos_fg, origin_shift=o_fg), bp.dtype.type(0.0), bp.dtype.type(1.0)
                )
                if not phi_bounded:
                    # When extreme corners (|phi| > 1e290) exist, recover any overflowed/cancelled
                    # centered sample directly from exact rational raw interpolation before filtering.
                    need_rec = (~np.isfinite(phi_fg)) | (cmax_fg > 1e290)
                    if np.any(need_rec):
                        for ii_r in np.flatnonzero(need_rec):
                            iir = int(ii_r)
                            rgi = r0 + int(r_fg[iir])
                            er_rec: tuple[Any, ...] | None = (
                                (orig_t64[rgi], step_t64[rgi], scale, int(s_fg[iir]), g_anc_int[rgi])
                                if (scale != 1.0 and origin_is_int)
                                else ((anc_frac_t[rgi], step_t64[rgi], scale, int(s_fg[iir])) if scale != 1.0 else None)
                            )
                            ex_vr = _exact_trilinear_values(
                                phi_raw_vol, shape3, pos_fg[iir], np.zeros(3), 0.0, o_fg[iir],
                                phase_sign=sign_val, raw_shift=raw_shift, c_ridge=c_ridge,
                                offset_fr=offset_fr, exact_ray=er_rec, return_cmax=True,
                            )
                            if ex_vr is None or abs(ex_vr[1]) > _MAX_F64_FR:
                                phi_fg[iir] = np.nan
                            else:
                                phi_fg[iir] = float(ex_vr[1])
                                if ex_vr[2] > cmax_fg[iir]:
                                    cmax_fg[iir] = ex_vr[2]
                if scale != 1.0 and origin_is_int:
                    # Reconcile near-integer scaled samples against exact target coordinates so
                    # binary64 /scale rounding across a cell plane never samples the wrong cell
                    # (omitting huge corners from cmax or masking active NaN corners).
                    near_plane_p = np.any(
                        np.abs(pos_fg - np.rint(pos_fg)) <= 1e-11 * np.maximum(1.0, np.abs(pos_fg)),
                        axis=-1,
                    )
                    if np.any(near_plane_p):
                        for ii_n in np.flatnonzero(near_plane_p):
                            iin = int(ii_n)
                            rgi = r0 + int(r_fg[iin])
                            er_n = (orig_t64[rgi], step_t64[rgi], scale, int(s_fg[iin]), g_anc_int[rgi])
                            ex_v = _exact_trilinear_values(
                                phi_raw_vol, shape3, pos_fg[iin], np.zeros(3), 0.0, o_fg[iin],
                                phase_sign=sign_val, raw_shift=raw_shift, c_ridge=c_ridge,
                                offset_fr=offset_fr, exact_ray=er_n, return_cmax=True,
                            )
                            if ex_v is None or abs(ex_v[1]) > _MAX_F64_FR:
                                phi_fg[iin] = np.nan
                            else:
                                phi_fg[iin] = float(ex_v[1])
                                if ex_v[2] > cmax_fg[iin]:
                                    cmax_fg[iin] = ex_v[2]
                    # Reconcile near-half-integer scaled samples for nearest-neighbour band_p ownership.
                    near_half_p = np.any(
                        np.abs((pos_fg - 0.5) - np.rint(pos_fg - 0.5)) <= 1e-11 * np.maximum(1.0, np.abs(pos_fg)),
                        axis=-1,
                    )
                    if np.any(near_half_p):
                        for ii_h in np.flatnonzero(near_half_p):
                            iih = int(ii_h)
                            rgi = r0 + int(r_fg[iih])
                            er_h = (orig_t64[rgi], step_t64[rgi], scale, int(s_fg[iih]), g_anc_int[rgi])
                            bz_i = min(max(round(_exact_ray_coord_fr(er_h, 0, Fraction(0))) - int(o_fg[iih, 0]), 0), nz - 1)
                            by_i = min(max(round(_exact_ray_coord_fr(er_h, 1, Fraction(0))) - int(o_fg[iih, 1]), 0), ny - 1)
                            bx_i = min(max(round(_exact_ray_coord_fr(er_h, 2, Fraction(0))) - int(o_fg[iih, 2]), 0), nx - 1)
                            bv = float(bp_vol[(bz_i * ny + by_i) * nx + bx_i])
                            bp_fg[iih] = bp.dtype.type(0.0 if bv < 0.0 else (1.0 if bv > 1.0 else bv))
                phi_rays[r0 + r_fg, s_fg] = phi_fg
                cmax_rays[r0 + r_fg, s_fg] = cmax_fg
                bp_rays[r0 + r_fg, s_fg] = bp_fg
        if m_blk >= 2:
            if scale != 1.0:
                er_blk: tuple[Any, ...] | None = (
                    (orig_t64[r0:r1], step_t64[r0:r1], scale, g_anc_int[r0:r1])
                    if origin_is_int
                    else (anc_frac_t[r0:r1], step_t64[r0:r1], scale)
                )
            else:
                er_blk = None
            blk_ok = _segment_fg_ok(
                fg_flat, fg_cube_ok, shape3, pos[:, :-1, :], pos[:, 1:, :],
                fg_r[:, :-1], fg_r[:, 1:], origin_shift=o_blk, exact_ray_blk=er_blk,
            )
            # Require the serialized ray origin (t=0) itself to lie inside the valid foreground
            # interior box so float32 origin quantization never emits an out-of-bbox/background origin.
            orig_valid = in_box[:, 0] & fg_r[:, 0]
            if not np.all(orig_valid):
                blk_ok &= orig_valid[:, None]
            step_fg_ok[r0:r1, : m_blk - 1] = blk_ok

    # ---- strictly increasing single-integer level crossings -------------
    # Evaluate phase differences and integer brackets ONLY on foreground-valid steps (skips ~65%
    # out-of-box / background steps while keeping break_step bit-identical).
    r_fg_st, s_fg_st = np.nonzero(step_fg_ok)
    if r_fg_st.size == 0:
        return _empty_store()
    phi_i_ok = phi_rays[r_fg_st, s_fg_st]
    phi_j_ok = phi_rays[r_fg_st, s_fg_st + 1]
    fin_ok = np.isfinite(phi_i_ok) & np.isfinite(phi_j_ok)
    with np.errstate(over="ignore", invalid="ignore"):
        dphi_ok = np.where(fin_ok, phi_j_ok - phi_i_ok, np.nan)
    flo_ok = np.floor(np.where(fin_ok, phi_i_ok, 0.0))
    fhi_ok = np.floor(np.where(fin_ok, phi_j_ok, 0.0))
    band_ok = np.maximum(bp_rays[r_fg_st, s_fg_st], bp_rays[r_fg_st, s_fg_st + 1]) >= cfg.band_thresh
    slope_ok = fin_ok & np.isfinite(dphi_ok) & (dphi_ok >= cfg.min_dphi) & (dphi_ok <= cfg.max_dphi) & band_ok

    def _er_single(ri: int, si: int) -> tuple[Any, ...] | None:
        if scale == 1.0:
            return None
        if origin_is_int:
            return (orig_t64[ri], step_t64[ri], scale, si, g_anc_int[ri])
        return (anc_frac_t[ri], step_t64[ri], scale, si)

    def _er_batch(r_arr: np.ndarray, s_arr: np.ndarray) -> tuple[Any, ...] | None:
        if scale == 1.0:
            return None
        if origin_is_int:
            return (orig_t64[r_arr], step_t64[r_arr], scale, s_arr, g_anc_int[r_arr])
        return (anc_frac_t[r_arr], step_t64[r_arr], scale, s_arr)

    # Reconcile slope bounds [min_dphi, max_dphi] against exact unshifted raw phase whenever
    # binary64 centered dphi_ok sits within the corner-scaled cancellation band of either threshold.
    c_mag_ok = np.maximum(
        1.0,
        np.maximum(
            np.maximum(cmax_rays[r_fg_st, s_fg_st], cmax_rays[r_fg_st, s_fg_st + 1]),
            np.maximum(np.abs(np.where(fin_ok, phi_i_ok, 0.0)), np.abs(np.where(fin_ok, phi_j_ok, 0.0))),
        ),
    )
    err_ok = 1e-11 * c_mag_ok
    amb_slope = np.flatnonzero(
        fin_ok
        & band_ok
        & (
            (np.abs(dphi_ok - cfg.min_dphi) <= err_ok)
            | (np.abs(dphi_ok - cfg.max_dphi) <= err_ok)
        )
    )
    if amb_slope.size > 0:
        min_dp_fr = Fraction(float(cfg.min_dphi))
        max_dp_fr = Fraction(float(cfg.max_dphi))
        for idx_sl in amb_slope:
            ri = int(r_fg_st[idx_sl])
            si = int(s_fg_st[idx_sl])
            p0_s = (
                anchors[ri] + float(si) * dirs[ri]
                if scale == 1.0
                else (anc_frac_t[ri] + float(si) * step_t64[ri]) / scale
            )
            p1_s = (
                p0_s + dirs[ri]
                if scale == 1.0
                else (anc_frac_t[ri] + float(si + 1) * step_t64[ri]) / scale
            )
            er_s = _er_single(ri, si)
            v0_s = _exact_trilinear_values(
                phi_raw_vol, shape3, p0_s, p1_s - p0_s, 0.0, ray_osh[ri],
                phase_sign=sign_val, raw_shift=raw_shift, c_ridge=c_ridge, exact_ray=er_s,
            )
            v1_s = _exact_trilinear_values(
                phi_raw_vol, shape3, p0_s, p1_s - p0_s, 1.0, ray_osh[ri],
                phase_sign=sign_val, raw_shift=raw_shift, c_ridge=c_ridge, exact_ray=er_s,
            )
            if v0_s is None or v1_s is None:
                slope_ok[idx_sl] = False
                fin_ok[idx_sl] = False
            else:
                dp_ex = v1_s[0] - v0_s[0]
                slope_ok[idx_sl] = (dp_ex >= min_dp_fr) and (dp_ex <= max_dp_fr)

    with np.errstate(over="ignore", invalid="ignore"):
        cross_ok = slope_ok & ((fhi_ok - flo_ok) == 1.0)
    # Reconcile BOTH sides of near-integer phase samples (whether rounded up onto an integer or
    # rounded down to e.g. 1.9999999999999998) via exact rational evaluation on raw phi.
    if np.all(np.abs(flo_ok) < float(2**62)):
        kk_cand: np.ndarray = flo_ok.astype(np.int64) + 1
    else:
        kk_cand = np.array([int(v) + 1 for v in flo_ok], dtype=object)
    near_int_ep = np.flatnonzero(
        slope_ok
        & (
            (np.abs(phi_i_ok - np.rint(phi_i_ok)) <= err_ok)
            | (np.abs(phi_j_ok - np.rint(phi_j_ok)) <= err_ok)
        )
    )
    if near_int_ep.size > 0:
        for idx_l in near_int_ep:
            ri = int(r_fg_st[idx_l])
            si = int(s_fg_st[idx_l])
            p0_l = (
                anchors[ri] + float(si) * dirs[ri]
                if scale == 1.0
                else (anc_frac_t[ri] + float(si) * step_t64[ri]) / scale
            )
            p1_l = (
                p0_l + dirs[ri]
                if scale == 1.0
                else (anc_frac_t[ri] + float(si + 1) * step_t64[ri]) / scale
            )
            er_l = _er_single(ri, si)
            v0_l = _exact_trilinear_values(
                phi_raw_vol, shape3, p0_l, p1_l - p0_l, 0.0, ray_osh[ri],
                phase_sign=sign_val, raw_shift=raw_shift, c_ridge=c_ridge, offset_fr=offset_fr, exact_ray=er_l,
            )
            v1_l = _exact_trilinear_values(
                phi_raw_vol, shape3, p0_l, p1_l - p0_l, 1.0, ray_osh[ri],
                phase_sign=sign_val, raw_shift=raw_shift, c_ridge=c_ridge, offset_fr=offset_fr, exact_ray=er_l,
            )
            if v0_l is None or v1_l is None:
                cross_ok[idx_l] = False
                fin_ok[idx_l] = False
                continue
            k0_l = math.floor(v0_l[1])
            k1_l = math.floor(v1_l[1])
            if k1_l - k0_l == 1:
                cross_ok[idx_l] = True
                k_val = k0_l + 1
                if kk_cand.dtype != object and (k_val < -(2**62) or k_val > (2**62)):
                    kk_cand = kk_cand.astype(object)
                kk_cand[idx_l] = k_val
            else:
                cross_ok[idx_l] = False
    if not np.any(cross_ok):
        return _empty_store()
    ray_idx_grid = r_fg_st[cross_ok]
    step_idx = s_fg_st[cross_ok]

    # Track non-monotonic reversals/plateaus, non-finite phase steps, or foreground gaps along
    # each ray; resolve near-zero centered phase differences against exact raw phase before splitting.
    break_step = ~step_fg_ok
    bad_phase = (~fin_ok) | (dphi_ok <= 0.0)
    amb_bp = np.flatnonzero(
        fin_ok
        & (dphi_ok <= 0.0)
        & (dphi_ok >= -err_ok)
    )
    if amb_bp.size > 0:
        for idx_b in amb_bp:
            ri = int(r_fg_st[idx_b])
            si = int(s_fg_st[idx_b])
            p0_b = (
                anchors[ri] + float(si) * dirs[ri]
                if scale == 1.0
                else (anc_frac_t[ri] + float(si) * step_t64[ri]) / scale
            )
            p1_b = (
                p0_b + dirs[ri]
                if scale == 1.0
                else (anc_frac_t[ri] + float(si + 1) * step_t64[ri]) / scale
            )
            er_b = _er_single(ri, si)
            v0_b = _exact_trilinear_values(
                phi_raw_vol, shape3, p0_b, p1_b - p0_b, 0.0, ray_osh[ri],
                phase_sign=sign_val, raw_shift=raw_shift, c_ridge=c_ridge, exact_ray=er_b,
            )
            v1_b = _exact_trilinear_values(
                phi_raw_vol, shape3, p0_b, p1_b - p0_b, 1.0, ray_osh[ri],
                phase_sign=sign_val, raw_shift=raw_shift, c_ridge=c_ridge, exact_ray=er_b,
            )
            if v0_b is not None and v1_b is not None and (v1_b[0] > v0_b[0]):
                bad_phase[idx_b] = False
    if np.any(bad_phase):
        break_step[r_fg_st[bad_phase], s_fg_st[bad_phase]] = True
    break_prefix = np.zeros((n_rays, m), dtype=np.int32)
    break_prefix[:, 1:] = np.cumsum(break_step, axis=1)

    phi_a = phi_i_ok[cross_ok]
    phi_b = phi_j_ok[cross_ok]
    kk = kk_cand[cross_ok]
    s_br_f = step_idx.astype(np.float64)
    if scale == 1.0:
        p0_br = anchors[ray_idx_grid] + s_br_f[:, None] * dirs[ray_idx_grid]
        p1_br = p0_br + dirs[ray_idx_grid]
    else:
        p0_br = (anc_frac_t[ray_idx_grid] + s_br_f[:, None] * step_t64[ray_idx_grid]) / scale
        p1_br = (anc_frac_t[ray_idx_grid] + (s_br_f + 1.0)[:, None] * step_t64[ray_idx_grid]) / scale
    dp_br = p1_br - p0_br
    o_br = ray_osh[ray_idx_grid]
    # Check strict monotonicity on raw unshifted ph * sign_val so centering never hides a reversal.
    er_br = _er_batch(ray_idx_grid, step_idx)
    br_mono = _segment_phi_monotone_ok(
        phi_raw_vol, shape3, phi_all_finite, p0_br, p1_br,
        origin_shift=o_br, phase_sign=sign_val, exact_ray_rows=er_br, phi_bounded=phi_bounded,
    )
    if not np.any(br_mono):
        return _empty_store()
    ray_idx_grid = ray_idx_grid[br_mono]
    step_idx = step_idx[br_mono]
    phi_a = phi_a[br_mono]
    phi_b = phi_b[br_mono]
    kk = kk[br_mono]
    p0_br = p0_br[br_mono]
    dp_br = dp_br[br_mono]
    o_br = o_br[br_mono]

    er_br2 = _er_batch(ray_idx_grid, step_idx)
    c_scale_br = np.maximum(cmax_rays[ray_idx_grid, step_idx], cmax_rays[ray_idx_grid, step_idx + 1])
    frac, root_ok, u_width, u_lo_br, u_hi_br = _find_trilinear_crossing_frac(
        phi_vol, shape3, phi_all_finite, p0_br, dp_br, phi_a, phi_b, kk,
        origin_shift=o_br, return_valid=True, return_width=True, return_bounds=True,
        raw_phi_vol=phi_raw_vol, phase_sign=sign_val, raw_shift=raw_shift, c_ridge=c_ridge,
        offset_fr=offset_fr, exact_ray_rows=er_br2, c_scale_init=c_scale_br, affine=phi_aff,
    )
    t_cross = step_idx.astype(np.float64) + frac
    if scale == 1.0:
        p_cross = anchors[ray_idx_grid] + t_cross[:, None] * dirs[ray_idx_grid]
    else:
        p_cross = (anc_frac_t[ray_idx_grid] + t_cross[:, None] * step_t64[ray_idx_grid]) / scale
    # Verify half-open foreground ownership in anchor-relative AND stored global coordinates so
    # tiny negative offsets never round back into foreground at either zero or nonzero anchors.
    o_f32 = orig_target_f32[ray_idx_grid]
    d_f32 = step_target_f32[ray_idx_grid]
    t_f32 = t_cross.astype(np.float32)
    with np.errstate(over="ignore", invalid="ignore"):
        g_exact = o_f32.astype(np.float64) + t_cross[:, None] * d_f32.astype(np.float64)
        g_recon_32 = (o_f32 + t_f32[:, None] * d_f32).astype(np.float64)
        g_recon_64 = o_f32.astype(np.float64) + t_f32.astype(np.float64)[:, None] * d_f32.astype(np.float64)
    fin_g = (
        np.all(np.isfinite(g_exact), axis=-1)
        & np.all(np.isfinite(g_recon_32), axis=-1)
        & np.all(np.isfinite(g_recon_64), axis=-1)
    )
    vox_rel = np.floor(p_cross).astype(np.int64) - o_br
    in_rel = (
        (vox_rel[:, 0] >= 0) & (vox_rel[:, 0] < nz)
        & (vox_rel[:, 1] >= 0) & (vox_rel[:, 1] < ny)
        & (vox_rel[:, 2] >= 0) & (vox_rel[:, 2] < nx)
    )
    vrz = np.clip(vox_rel[:, 0], 0, nz - 1)
    vry = np.clip(vox_rel[:, 1], 0, ny - 1)
    vrx = np.clip(vox_rel[:, 2], 0, nx - 1)
    fg_cross = in_rel & fg_flat[(vrz * ny + vry) * nx + vrx]
    fg_exact_g = np.zeros(ray_idx_grid.shape[0], dtype=bool)
    fg_recon_32 = np.zeros(ray_idx_grid.shape[0], dtype=bool)
    fg_recon_64 = np.zeros(ray_idx_grid.shape[0], dtype=bool)
    if np.any(fin_g):
        fg_exact_g[fin_g] = _global_vox_in_fg(fg_flat, shape3, g_exact[fin_g], origin, scale)
        fg_recon_32[fin_g] = _global_vox_in_fg(fg_flat, shape3, g_recon_32[fin_g], origin, scale)
        if np.array_equal(g_recon_64[fin_g], g_recon_32[fin_g]):
            fg_recon_64[fin_g] = fg_recon_32[fin_g]
        else:
            fg_recon_64[fin_g] = _global_vox_in_fg(fg_flat, shape3, g_recon_64[fin_g], origin, scale)
    keep_ok = (
        root_ok
        & fin_g
        & np.isfinite(t_cross)
        & (frac >= 0.0)
        & (frac <= 1.0)
        & (t_cross >= 0.0)
        & (t_cross <= float(m - 1))
        & fg_cross
        & fg_exact_g
        & fg_recon_32
        & fg_recon_64
    )
    ray_idx_grid = ray_idx_grid[keep_ok]
    step_idx = step_idx[keep_ok]
    kk = kk[keep_ok]
    t_cross = t_cross[keep_ok]
    p_cross_k = p_cross[keep_ok]
    frac = frac[keep_ok]
    u_width = u_width[keep_ok]
    u_lo_br = u_lo_br[keep_ok]
    u_hi_br = u_hi_br[keep_ok]
    if ray_idx_grid.size == 0:
        return _empty_store()

    # Vectorised monotonic split: a new segment starts when the ray changes, the integer level
    # does not advance by +1, or any phase reversal / foreground gap occurred between steps.
    order = np.lexsort((t_cross, ray_idx_grid))
    r_sorted = ray_idx_grid[order]
    s_sorted = step_idx[order]
    k_sorted = kk[order]
    t_sorted = t_cross[order]
    p_cross_s = p_cross_k[order]
    f_sorted = frac[order]
    w_sorted = u_width[order]
    ulo_sorted = u_lo_br[order]
    uhi_sorted = u_hi_br[order]
    bp_sorted = break_prefix[r_sorted, s_sorted]
    t_f32_s = t_sorted.astype(np.float32)
    new_seg = np.empty(r_sorted.shape, dtype=bool)
    new_seg[0] = True
    # Split whenever ray changes, integer level does not advance by +1, a break occurred, or
    # float32 serialization collapses consecutive crossing_t values to identical/non-increasing times.
    # Enforce strict outward radial progression against the z-dependent umbilicus along every
    # retained ray segment (both exact float64 and serialized float32 positions) so a tilted ray
    # cannot cross over or move inward relative to a moving umbilicus(z).
    with np.errstate(over="ignore", invalid="ignore"):
        g_c64 = orig_t64[r_sorted] + t_sorted[:, None] * step_t64[r_sorted]
        g_c32 = (orig_target_f32[r_sorted] + t_f32_s[:, None] * step_target_f32[r_sorted]).astype(np.float64)
    uy_c64 = np.asarray(umbilicus_fn(g_c64[:, 0]), dtype=np.float64)
    if uy_c64.ndim == 1:
        uy_c64 = uy_c64[None, :]
    uy_c64 = np.broadcast_to(uy_c64, (g_c64.shape[0], 2))
    if np.array_equal(g_c32[:, 0], g_c64[:, 0]):
        uy_c32 = uy_c64
    else:
        uy_c32 = np.asarray(umbilicus_fn(g_c32[:, 0]), dtype=np.float64)
        if uy_c32.ndim == 1:
            uy_c32 = uy_c32[None, :]
        uy_c32 = np.broadcast_to(uy_c32, (g_c32.shape[0], 2))

    def _scaled_outward_bad(g_arr: np.ndarray, u_arr: np.ndarray, st_arr: np.ndarray) -> np.ndarray:
        fin_gu = np.all(np.isfinite(g_arr), axis=-1) & np.all(np.isfinite(u_arr), axis=-1)
        with np.errstate(over="ignore", invalid="ignore"):
            ry = _safe_diff_sign_preserving(g_arr[:, 1], u_arr[:, 0])
            rx = _safe_diff_sign_preserving(g_arr[:, 2], u_arr[:, 1])
            rm = np.maximum(np.abs(ry), np.abs(rx))
            sm = np.maximum(np.abs(st_arr[:, 1]), np.abs(st_arr[:, 2]))
            rm_s = np.where(np.isfinite(rm) & (rm > 0.0), rm, 1.0)
            sm_s = np.where(np.isfinite(sm) & (sm > 0.0), sm, 1.0)
            ry_u = np.where(np.isfinite(ry), ry / rm_s, 0.0)
            rx_u = np.where(np.isfinite(rx), rx / rm_s, 0.0)
            r_hu = np.hypot(ry_u, rx_u)
            sy_u = st_arr[:, 1] / sm_s
            sx_u = st_arr[:, 2] / sm_s
            dot_u = sy_u * ry_u + sx_u * rx_u
            dmag = np.abs(sy_u * ry_u) + np.abs(sx_u * rx_u) + 1e-15
        r_ok = fin_gu & np.isfinite(rm) & (rm > (1e-6 / np.maximum(r_hu, 1.0)))
        s_ok = np.isfinite(sm) & (sm > 0.0)
        bad_c = (~r_ok) | (~s_ok) | (dot_u <= 0.0)
        near_d = r_ok & s_ok & (np.abs(dot_u) <= 1e-11 * dmag)
        if np.any(near_d):
            for ic in np.flatnonzero(near_d):
                iic = int(ic)
                ex_d = (
                    Fraction(float(st_arr[iic, 1])) * (Fraction(float(g_arr[iic, 1])) - Fraction(float(u_arr[iic, 0])))
                    + Fraction(float(st_arr[iic, 2])) * (Fraction(float(g_arr[iic, 2])) - Fraction(float(u_arr[iic, 1])))
                )
                bad_c[iic] = ex_d <= 0
        return bad_c

    def _pair_radius_non_increasing(
        g_arr: np.ndarray,
        u_arr: np.ndarray,
        active_pairs: np.ndarray,
        *,
        exact_from_t: np.ndarray | None = None,
        allow_equal: bool = False,
    ) -> np.ndarray:
        n_p = g_arr.shape[0] - 1
        bad_p = np.zeros(n_p, dtype=bool)
        if n_p <= 0 or not np.any(active_pairs):
            return bad_p
        pi = np.flatnonzero(active_pairs)
        g0, g1 = g_arr[pi], g_arr[pi + 1]
        u0, u1 = u_arr[pi], u_arr[pi + 1]
        fin_p = (
            np.all(np.isfinite(g0), axis=-1) & np.all(np.isfinite(g1), axis=-1)
            & np.all(np.isfinite(u0), axis=-1) & np.all(np.isfinite(u1), axis=-1)
        )
        with np.errstate(over="ignore", invalid="ignore"):
            ry0 = _safe_diff_sign_preserving(g0[:, 1], u0[:, 0])
            rx0 = _safe_diff_sign_preserving(g0[:, 2], u0[:, 1])
            ry1 = _safe_diff_sign_preserving(g1[:, 1], u1[:, 0])
            rx1 = _safe_diff_sign_preserving(g1[:, 2], u1[:, 1])
            if exact_from_t is not None:
                dt_pr = exact_from_t[pi + 1] - exact_from_t[pi]
                st_pr = step_t64[r_sorted[pi]]
                dg_y = dt_pr * st_pr[:, 1]
                dg_x = dt_pr * st_pr[:, 2]
                g_ey = np.where(st_pr[:, 1] != 0.0, np.abs(g1[:, 1]) + np.abs(g0[:, 1]), 0.0)
                g_ex = np.where(st_pr[:, 2] != 0.0, np.abs(g1[:, 2]) + np.abs(g0[:, 2]), 0.0)
                u_ey = np.where(st_pr[:, 0] != 0.0, np.abs(u1[:, 0]) + np.abs(u0[:, 0]), np.where(u1[:, 0] == u0[:, 0], 0.0, np.abs(u1[:, 0]) + np.abs(u0[:, 0])))
                u_ex = np.where(st_pr[:, 0] != 0.0, np.abs(u1[:, 1]) + np.abs(u0[:, 1]), np.where(u1[:, 1] == u0[:, 1], 0.0, np.abs(u1[:, 1]) + np.abs(u0[:, 1])))
            else:
                dg_y = g1[:, 1] - g0[:, 1]
                dg_x = g1[:, 2] - g0[:, 2]
                g_ey = np.where(g1[:, 1] == g0[:, 1], 0.0, np.abs(g1[:, 1]) + np.abs(g0[:, 1]))
                g_ex = np.where(g1[:, 2] == g0[:, 2], 0.0, np.abs(g1[:, 2]) + np.abs(g0[:, 2]))
                u_ey = np.where(u1[:, 0] == u0[:, 0], 0.0, np.abs(u1[:, 0]) + np.abs(u0[:, 0]))
                u_ex = np.where(u1[:, 1] == u0[:, 1], 0.0, np.abs(u1[:, 1]) + np.abs(u0[:, 1]))
            dd_y = dg_y - (u1[:, 0] - u0[:, 0])
            dd_x = dg_x - (u1[:, 1] - u0[:, 1])
            mr = np.maximum(np.maximum(np.abs(ry0), np.abs(ry1)), np.maximum(np.abs(rx0), np.abs(rx1)))
            mr_ok = fin_p & np.isfinite(mr) & (mr > 0.0)
            mr_s = np.where(mr_ok, mr, 1.0)
            sy = np.where(mr_ok, (ry0 / mr_s) + (ry1 / mr_s), 0.0)
            sx = np.where(mr_ok, (rx0 / mr_s) + (rx1 / mr_s), 0.0)
            dr2_sc = dd_y * sy + dd_x * sx
            tol_sc = (64.0 * 2.220446049250313e-16) * (
                np.abs(dd_y * sy) + np.abs(dd_x * sx)
                + (g_ey + u_ey) * (np.abs(sy) + 1e-15)
                + (g_ex + u_ex) * (np.abs(sx) + 1e-15)
                + 1e-15
            )
        fin_sc = mr_ok & np.isfinite(dr2_sc) & np.isfinite(tol_sc)
        clr_bad = (~fin_p) | (fin_sc & (dr2_sc < -tol_sc))
        unc = fin_p & ((~fin_sc) | (np.abs(dr2_sc) <= tol_sc))
        bad_local = clr_bad.copy()
        if np.any(unc):
            for iu in np.flatnonzero(unc):
                iiu = int(iu)
                idx0 = int(pi[iiu])
                idx1 = idx0 + 1
                if exact_from_t is not None:
                    rid = int(r_sorted[idx0])
                    ft0 = Fraction(float(exact_from_t[idx0]))
                    ft1 = Fraction(float(exact_from_t[idx1]))
                    g0y = Fraction(float(orig_t64[rid, 1])) + ft0 * Fraction(float(step_t64[rid, 1]))
                    g0x = Fraction(float(orig_t64[rid, 2])) + ft0 * Fraction(float(step_t64[rid, 2]))
                    g1y = Fraction(float(orig_t64[rid, 1])) + ft1 * Fraction(float(step_t64[rid, 1]))
                    g1x = Fraction(float(orig_t64[rid, 2])) + ft1 * Fraction(float(step_t64[rid, 2]))
                else:
                    g0y, g0x = Fraction(float(g_arr[idx0, 1])), Fraction(float(g_arr[idx0, 2]))
                    g1y, g1x = Fraction(float(g_arr[idx1, 1])), Fraction(float(g_arr[idx1, 2]))
                fr0y = g0y - Fraction(float(u_arr[idx0, 0]))
                fr0x = g0x - Fraction(float(u_arr[idx0, 1]))
                fr1y = g1y - Fraction(float(u_arr[idx1, 0]))
                fr1x = g1x - Fraction(float(u_arr[idx1, 1]))
                r2_0 = fr0y * fr0y + fr0x * fr0x
                r2_1 = fr1y * fr1y + fr1x * fr1x
                if (r2_1 < r2_0) if allow_equal else (r2_1 <= r2_0):
                    bad_local[iiu] = True
        bad_p[pi] = bad_local
        return bad_p

    st_sorted = step_t64[r_sorted]
    bad_outward_cross = _scaled_outward_bad(g_c64, uy_c64, st_sorted) | _scaled_outward_bad(g_c32, uy_c32, st_sorted)
    # Require serialized float32 crossing points to reconstruct strictly increasing finite UNSHIFTED
    # phase (rejects collapsed float32 coordinates like x32 == 2^28 producing identical phase across
    # distinct levels, while preserving large-background tiles like raw_shift=2^56/2^64 and +/-2^1023).
    # Directly verify strictly increasing finite UNSHIFTED phase at EVERY consecutive level-advancing
    # serialized float32 crossing pair (no endpoint-only cmax skip gate, so drifting across a cell
    # plane into a large neighboring corner is always caught directly, while normal real-scroll
    # coordinates stay fully vectorized without falling into scalar Fraction).
    bad_phi_c32 = np.zeros(max(0, g_c32.shape[0] - 1), dtype=bool)
    if g_c32.shape[0] > 1:
        chk_pair = (r_sorted[1:] == r_sorted[:-1]) & (k_sorted[1:] - k_sorted[:-1] == 1)
        if np.any(chk_pair):
            need_pt = np.zeros(g_c32.shape[0], dtype=bool)
            need_pt[1:] |= chk_pair
            need_pt[:-1] |= chk_pair
            pt_idx = np.flatnonzero(need_pt)
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                loc_sub = (g_c32[pt_idx] - origin[None, :]) if scale == 1.0 else (g_c32[pt_idx] / scale - origin[None, :])
                loc_mag_sub = (
                    (np.abs(g_c32[pt_idx]) + np.abs(origin[None, :]))
                    if scale == 1.0
                    else (np.abs(g_c32[pt_idx]) / abs(scale) + np.abs(origin[None, :]))
                )
                loc_err_sub = (64.0 * 2.220446049250313e-16) * np.maximum(1.0, loc_mag_sub)
                loc_err_sub_max = np.max(loc_err_sub, axis=-1)
            loc_ok = np.all(np.isfinite(loc_sub), axis=-1)
            near_int_sub = np.zeros(pt_idx.size, dtype=bool)
            if np.any(loc_ok):
                ls_ok = loc_sub[loc_ok]
                le_ok = loc_err_sub[loc_ok]
                near_int_sub[loc_ok] = np.any(
                    (~np.isfinite(le_ok))
                    | (le_ok > 1e-3)
                    | (
                        (scale != 1.0)
                        & (np.abs(ls_ok - np.rint(ls_ok)) <= np.maximum(1e-11 * np.maximum(1.0, np.abs(ls_ok)), 4.0 * le_ok))
                    ),
                    axis=-1,
                )
            phi_raw_sub = np.full(pt_idx.size, np.nan, dtype=np.float64)
            cm_raw_sub = np.full(pt_idx.size, np.inf, dtype=np.float64)
            if np.any(loc_ok):
                vals_s, cms_s = _sample_trilinear(
                    phi_raw_vol, shape3, loc_sub[loc_ok], all_finite=phi_all_finite, return_cmax=True
                )
                phi_raw_sub[loc_ok] = vals_s * sign_val
                cm_raw_sub[loc_ok] = cms_s
            phi_raw_full = np.full(g_c32.shape[0], np.nan, dtype=np.float64)
            cm_raw_full = np.full(g_c32.shape[0], np.inf, dtype=np.float64)
            near_int_full = np.zeros(g_c32.shape[0], dtype=bool)
            loc_err_full = np.zeros(g_c32.shape[0], dtype=np.float64)
            phi_raw_full[pt_idx] = phi_raw_sub
            cm_raw_full[pt_idx] = cm_raw_sub
            near_int_full[pt_idx] = near_int_sub
            loc_err_full[pt_idx] = loc_err_sub_max
            p_chk = np.flatnonzero(chk_pair)
            p0_v = phi_raw_full[p_chk]
            p1_v = phi_raw_full[p_chk + 1]
            c_pair = np.maximum(1.0, np.maximum(cm_raw_full[p_chk], cm_raw_full[p_chk + 1]))
            err_pair = np.maximum(loc_err_full[p_chk], loc_err_full[p_chk + 1])
            with np.errstate(over="ignore", invalid="ignore"):
                dp_raw = p1_v - p0_v
                unc_p = (
                    (not phi_bounded)
                    | (~np.isfinite(dp_raw))
                    | (~np.isfinite(err_pair))
                    | (np.abs(dp_raw) <= np.maximum(1e-11, 8.0 * err_pair) * c_pair)
                    | near_int_full[p_chk]
                    | near_int_full[p_chk + 1]
                )
            bad_local = (~unc_p) & (dp_raw <= 0.0)
            if np.any(unc_p):
                sc_fr_c32 = Fraction(float(scale))
                o_fr_c32 = (Fraction(float(origin[0])), Fraction(float(origin[1])), Fraction(float(origin[2])))
                z_dummy = np.zeros(3, dtype=np.float64)
                z_osh = np.zeros(3, dtype=np.int64)
                for iu_p in np.flatnonzero(unc_p):
                    ip = int(p_chk[int(iu_p)])
                    if not (np.all(np.isfinite(g_c32[ip])) and np.all(np.isfinite(g_c32[ip + 1]))):
                        bad_local[int(iu_p)] = True
                        continue
                    if scale == 1.0:
                        pos0_fr = (
                            Fraction(float(g_c32[ip, 0])) - o_fr_c32[0],
                            Fraction(float(g_c32[ip, 1])) - o_fr_c32[1],
                            Fraction(float(g_c32[ip, 2])) - o_fr_c32[2],
                        )
                        pos1_fr = (
                            Fraction(float(g_c32[ip + 1, 0])) - o_fr_c32[0],
                            Fraction(float(g_c32[ip + 1, 1])) - o_fr_c32[1],
                            Fraction(float(g_c32[ip + 1, 2])) - o_fr_c32[2],
                        )
                    else:
                        pos0_fr = (
                            Fraction(float(g_c32[ip, 0])) / sc_fr_c32 - o_fr_c32[0],
                            Fraction(float(g_c32[ip, 1])) / sc_fr_c32 - o_fr_c32[1],
                            Fraction(float(g_c32[ip, 2])) / sc_fr_c32 - o_fr_c32[2],
                        )
                        pos1_fr = (
                            Fraction(float(g_c32[ip + 1, 0])) / sc_fr_c32 - o_fr_c32[0],
                            Fraction(float(g_c32[ip + 1, 1])) / sc_fr_c32 - o_fr_c32[1],
                            Fraction(float(g_c32[ip + 1, 2])) / sc_fr_c32 - o_fr_c32[2],
                        )
                    v0_e = _exact_trilinear_values(
                        phi_raw_vol, shape3, z_dummy, z_dummy, 0.0, z_osh,
                        phase_sign=sign_val, raw_shift=0.0, c_ridge=0.0, exact_pos_fr=pos0_fr,
                    )
                    v1_e = _exact_trilinear_values(
                        phi_raw_vol, shape3, z_dummy, z_dummy, 0.0, z_osh,
                        phase_sign=sign_val, raw_shift=0.0, c_ridge=0.0, exact_pos_fr=pos1_fr,
                    )
                    if v0_e is None or v1_e is None or not (v1_e[0] > v0_e[0]):
                        bad_local[int(iu_p)] = True
            bad_phi_c32[p_chk] = bad_local
    same_cand = (
        (r_sorted[1:] == r_sorted[:-1])
        & (k_sorted[1:] - k_sorted[:-1] == 1)
        & (bp_sorted[1:] == bp_sorted[:-1])
        & (t_f32_s[1:] > t_f32_s[:-1])
        & (~bad_outward_cross[1:])
        & (~bad_outward_cross[:-1])
        & (~bad_phi_c32)
    )
    bad_r_c64 = _pair_radius_non_increasing(g_c64, uy_c64, same_cand, exact_from_t=t_sorted)
    bad_r_c32 = _pair_radius_non_increasing(g_c32, uy_c32, same_cand, exact_from_t=None)
    new_seg[1:] = (~same_cand) | bad_r_c64 | bad_r_c32
    # Also verify exact piecewise-cubic monotonicity & finiteness across every strictly intermediate
    # step (s_prev < s < s_curr) joining consecutive crossings inside candidate-length segments.
    prov_seg = np.cumsum(new_seg) - 1
    prov_ok = np.bincount(prov_seg)[prov_seg] >= int(cfg.min_crossings_per_ray)
    # On tilted rays (step_z != 0), verify strict outward radial progression across EVERY integer-z
    # knot spanning [min(t_a, t_a32), max(t_b, t_b32)] (plus quarter-slice checkpoints on short
    # spans <= 32 slices), streaming in bounded chunks with exact Fraction fallback on uncertain
    # radial derivatives (no lossy subsampling and no unbounded allocation).
    tilt_pair_idx = np.flatnonzero((~new_seg[1:]) & prov_ok[1:] & (step_t64[r_sorted[1:], 0] != 0.0)) + 1
    # Track which tilted pairs had constant U(z) across all evaluated knots so their serialized
    # quarter-step radial monotonicity can use the exact analytical constant-U bound below; all
    # moving-U(z) pairs evaluate every quarter-step checkpoint directly (ser_pair_idx).
    tilt_u_const_map: dict[int, bool] = {}
    tilt_u_has_move: set[int] = set()
    if tilt_pair_idx.size > 0:
        r_tp_arr = r_sorted[tilt_pair_idx]
        sa_tp = s_sorted[tilt_pair_idx - 1]
        sb_tp = s_sorted[tilt_pair_idx]
        ka_tp = k_sorted[tilt_pair_idx - 1]
        kb_tp = k_sorted[tilt_pair_idx]
        ula_tp = ulo_sorted[tilt_pair_idx - 1]
        uha_tp = uhi_sorted[tilt_pair_idx - 1]
        ulb_tp = ulo_sorted[tilt_pair_idx]
        uhb_tp = uhi_sorted[tilt_pair_idx]
        tfa_tp = t_f32_s[tilt_pair_idx - 1].astype(np.float64)
        tfb_tp = t_f32_s[tilt_pair_idx].astype(np.float64)
        za32_tp = g_c32[tilt_pair_idx - 1, 0]
        zb32_tp = g_c32[tilt_pair_idx, 0]
        oz_tp_arr = orig_t64[r_tp_arr, 0]
        dz_tp_arr = step_t64[r_tp_arr, 0]
        with np.errstate(over="ignore", invalid="ignore"):
            # Include parameter extents corresponding to actual serialized float32 z positions
            # (e.g. float32(2^26 + 6) rounding up to 2^26 + 8) alongside certified root brackets.
            tz_a32 = (za32_tp - oz_tp_arr) / dz_tp_arr
            tz_b32 = (zb32_tp - oz_tp_arr) / dz_tp_arr
            ta_lo = np.minimum(
                np.minimum(t_sorted[tilt_pair_idx - 1], sa_tp.astype(np.float64) + ula_tp),
                np.minimum(tfa_tp, tz_a32),
            )
            tb_hi = np.maximum(
                np.maximum(t_sorted[tilt_pair_idx], sb_tp.astype(np.float64) + uhb_tp),
                np.maximum(tfb_tp, tz_b32),
            )
        # Validate integer-knot representability before any int64 conversion: reject tilted pairs
        # whose target z exceeds exact binary64 integer resolution (|z| >= 2^52) or whose span
        # exceeds certifiable integer-knot enumeration (> 2^20 knots).
        _MAX_EXACT_Z = float(2**52)
        _MAX_KNOTS_PER_PAIR = 1 << 20
        with np.errstate(over="ignore", invalid="ignore"):
            oz_int_f = np.floor(oz_tp_arr)
            oz_rem_arr = oz_tp_arr - oz_int_f
            # Compute dza/dzb keeping integer step s and fractional root bound u separate so tiny
            # u > 0 is not swallowed by s + u rounding before multiplying by dz, AND include
            # serialized float32 z extents za32_tp / zb32_tp.
            dza_s = (oz_rem_arr + sa_tp.astype(np.float64) * dz_tp_arr) + ula_tp * dz_tp_arr
            dzb_s = (oz_rem_arr + sb_tp.astype(np.float64) * dz_tp_arr) + uhb_tp * dz_tp_arr
            dza_f = oz_rem_arr + tfa_tp * dz_tp_arr
            dzb_f = oz_rem_arr + tfb_tp * dz_tp_arr
            dza_32 = za32_tp - oz_int_f
            dzb_32 = zb32_tp - oz_int_f
            dz_min_arr = np.minimum(
                np.minimum(np.minimum(dza_s, dzb_s), np.minimum(dza_f, dzb_f)),
                np.minimum(dza_32, dzb_32),
            )
            dz_max_arr = np.maximum(
                np.maximum(np.maximum(dza_s, dzb_s), np.maximum(dza_f, dzb_f)),
                np.maximum(dza_32, dzb_32),
            )
            z_a_abs = np.maximum(np.abs(oz_tp_arr) + np.abs(ta_lo * dz_tp_arr), np.abs(za32_tp))
            z_b_abs = np.maximum(np.abs(oz_tp_arr) + np.abs(tb_hi * dz_tp_arr), np.abs(zb32_tp))
            unsup_tp = (
                (~np.isfinite(oz_int_f))
                | (~np.isfinite(dz_min_arr))
                | (~np.isfinite(dz_max_arr))
                | (~np.isfinite(ta_lo))
                | (~np.isfinite(tb_hi))
                | (z_a_abs >= _MAX_EXACT_Z)
                | (z_b_abs >= _MAX_EXACT_Z)
                | ((dz_max_arr - dz_min_arr) > float(_MAX_KNOTS_PER_PAIR))
            )
        bad_tp = unsup_tp.copy()
        safe_tp = ~unsup_tp
        oz_int_arr = np.zeros(tilt_pair_idx.size, dtype=np.int64)
        k_lo_arr = np.zeros(tilt_pair_idx.size, dtype=np.int64)
        k_hi_arr = np.full(tilt_pair_idx.size, -1, dtype=np.int64)
        n_int_arr = np.zeros(tilt_pair_idx.size, dtype=np.int64)
        if np.any(safe_tp):
            oz_int_arr[safe_tp] = oz_int_f[safe_tp].astype(np.int64)
            # Include boundary integer knots within 1e-11 so sub-ULP overhangs past a knot are
            # always bracketed; exact Fraction clamping discards any knot strictly outside [ft_lo, ft_hi].
            k_lo_arr[safe_tp] = np.floor(dz_min_arr[safe_tp] - 1e-11).astype(np.int64) + 1
            k_hi_arr[safe_tp] = np.ceil(dz_max_arr[safe_tp] + 1e-11).astype(np.int64) - 1
            n_int_arr[safe_tp] = np.maximum(0, k_hi_arr[safe_tp] - k_lo_arr[safe_tp] + 1)
        knot_u_cache: dict[int, tuple[float, float]] = {}

        def _u_at_int_knot(zk: int) -> tuple[float, float]:
            val = knot_u_cache.get(zk)
            if val is None:
                arr = np.asarray(umbilicus_fn(np.array([float(zk)], dtype=np.float64)), dtype=np.float64).reshape(-1, 2)
                val = (float(arr[0, 0]), float(arr[0, 1]))
                knot_u_cache[zk] = val
            return val

        def _root_res_sign(rid_r: int, step_r: int, kk_r: int, u_r: Fraction) -> int | None:
            if scale == 1.0:
                p0_r = anchors[rid_r] + float(step_r) * dirs[rid_r]
                dp_r = dirs[rid_r]
            else:
                p0_r = (anc_frac_t[rid_r] + float(step_r) * step_t64[rid_r]) / scale
                dp_r = (anc_frac_t[rid_r] + float(step_r + 1) * step_t64[rid_r]) / scale - p0_r
            return _exact_trilinear_residual_sign(
                phi_raw_vol, shape3, p0_r, dp_r, u_r, kk_r, ray_osh[rid_r],
                phase_sign=sign_val, raw_shift=raw_shift, c_ridge=c_ridge,
                offset_fr=offset_fr, exact_ray=_er_single(rid_r, step_r),
            )

        def _exact_check_subinterval(
            pid: int,
            rid: int,
            ft0: Fraction,
            ft1: Fraction,
            oz_f: Fraction,
            dz_f: Fraction,
            oy_f: Fraction,
            ox_f: Fraction,
            dy_f: Fraction,
            dx_f: Fraction,
            u0_d: tuple[float, float],
            u1_d: tuple[float, float],
            g0z_f64: float,
            g1z_f64: float,
            allow_direct: bool,
        ) -> bool:
            if ft1 <= ft0:
                return True
            fz0 = oz_f + ft0 * dz_f
            fz1 = oz_f + ft1 * dz_f
            z_lo_e = fz0 if fz0 <= fz1 else fz1
            z_hi_e = fz1 if fz0 <= fz1 else fz0
            # Split at any exact interior integer knot straddled by [fz0, fz1] (e.g. from float64 rounding).
            zk_first = math.floor(z_lo_e) + 1
            zk_last = math.ceil(z_hi_e) - 1
            if zk_first <= zk_last:
                z_knots = range(zk_first, zk_last + 1) if dz_f > 0 else range(zk_last, zk_first - 1, -1)
                t_pts: list[Fraction] = [ft0]
                for zk_i in z_knots:
                    tk_i = (Fraction(zk_i) - oz_f) / dz_f
                    if ft0 < tk_i < ft1:
                        t_pts.append(tk_i)
                t_pts.append(ft1)
                for ii_s in range(len(t_pts) - 1):
                    if not _exact_check_subinterval(
                        pid, rid, t_pts[ii_s], t_pts[ii_s + 1], oz_f, dz_f, oy_f, ox_f, dy_f, dx_f,
                        u0_d, u1_d, g0z_f64, g1z_f64, allow_direct=False,
                    ):
                        return False
                return True
            zk = math.floor((fz0 + fz1) / 2)
            uk0 = _u_at_int_knot(zk)
            uk1 = _u_at_int_knot(zk + 1)
            if not (math.isfinite(uk0[0]) and math.isfinite(uk0[1]) and math.isfinite(uk1[0]) and math.isfinite(uk1[1])):
                return False
            uk0y, uk0x = Fraction(uk0[0]), Fraction(uk0[1])
            duky, dukx = Fraction(uk1[0]) - uk0y, Fraction(uk1[1]) - uk0x
            u0y_lin = uk0y + (fz0 - zk) * duky
            u0x_lin = uk0x + (fz0 - zk) * dukx
            u1y_lin = uk0y + (fz1 - zk) * duky
            u1x_lin = uk0x + (fz1 - zk) * dukx
            # Compare direct umbilicus_fn samples against the integer-knot linear interpolant at the
            # SAME float64 z argument (g0z_f64 / g1z_f64) so binary64 z-rounding never falsely
            # triggers use_direct on a genuinely piecewise-linear umbilicus, while sub-slice
            # nonlinear kinks (e.g. sin^2(2*pi*z)) still route to direct samples.
            use_direct = False
            if allow_direct and math.isfinite(g0z_f64) and math.isfinite(g1z_f64):
                fg0z = Fraction(g0z_f64)
                fg1z = Fraction(g1z_f64)
                if zk <= fg0z <= (zk + 1) and zk <= fg1z <= (zk + 1):
                    u0y_at_g = float(uk0y + (fg0z - zk) * duky)
                    u0x_at_g = float(uk0x + (fg0z - zk) * dukx)
                    u1y_at_g = float(uk0y + (fg1z - zk) * duky)
                    u1x_at_g = float(uk0x + (fg1z - zk) * dukx)
                    if (
                        abs(u0_d[0] - u0y_at_g) > 1e-12 * max(1.0, abs(u0_d[0]), abs(u0y_at_g))
                        or abs(u0_d[1] - u0x_at_g) > 1e-12 * max(1.0, abs(u0_d[1]), abs(u0x_at_g))
                        or abs(u1_d[0] - u1y_at_g) > 1e-12 * max(1.0, abs(u1_d[0]), abs(u1y_at_g))
                        or abs(u1_d[1] - u1x_at_g) > 1e-12 * max(1.0, abs(u1_d[1]), abs(u1x_at_g))
                    ):
                        use_direct = True
            if use_direct:
                fu0y, fu0x = Fraction(u0_d[0]), Fraction(u0_d[1])
                fu1y, fu1x = Fraction(u1_d[0]), Fraction(u1_d[1])
            else:
                fu0y, fu0x, fu1y, fu1x = u0y_lin, u0x_lin, u1y_lin, u1x_lin
            fr0y = (oy_f + ft0 * dy_f) - fu0y
            fr0x = (ox_f + ft0 * dx_f) - fu0x
            fr1y = (oy_f + ft1 * dy_f) - fu1y
            fr1x = (ox_f + ft1 * dx_f) - fu1x
            fdry = fr1y - fr0y
            fdrx = fr1x - fr0x
            ex_dot = fr0y * fdry + fr0x * fdrx
            ex_dr2 = fdry * fdry + fdrx * fdrx
            ex_r20 = fr0y * fr0y + fr0x * fr0x
            ex_r21 = fr1y * fr1y + fr1x * fr1x
            if (ex_r21 > ex_r20) and ((ex_dot > 0) or (ex_dot == 0 and ex_dr2 > 0)):
                return True
            # Before rejecting, resolve exact root-vs-knot ordering if [ft0, ft1] overlaps the
            # certified root uncertainty bracket [u_lo, u_hi] of crossing a or crossing b so an
            # IVT upper bound overshooting a knot never falsely rejects a valid ray stopping at it.
            sb_i = int(sb_tp[pid])
            ft_b_32 = Fraction(float(tfb_tp[pid]))
            ft_bz_32 = (Fraction(float(zb32_tp[pid])) - oz_f) / dz_f
            ft_b_floor = max(Fraction(sb_i) + Fraction(float(ulb_tp[pid])), ft_b_32, ft_bz_32)
            if ft1 > ft_b_floor:
                t_probe = ft0 if ft0 >= ft_b_floor else ft_b_floor
                u_probe = t_probe - Fraction(sb_i)
                if 0 <= u_probe <= 1:
                    sgn_b = _root_res_sign(rid, sb_i, int(kb_tp[pid]), u_probe)
                    if sgn_b is not None and sgn_b >= 0:
                        # Exact root satisfies t*_b <= t_probe; segment never enters (t_probe, ft1].
                        if ft0 >= t_probe:
                            return True
                        return _exact_check_subinterval(
                            pid, rid, ft0, t_probe, oz_f, dz_f, oy_f, ox_f, dy_f, dx_f,
                            u0_d, u1_d, g0z_f64, g1z_f64, allow_direct=False,
                        )
            sa_i = int(sa_tp[pid])
            ft_a_32 = Fraction(float(tfa_tp[pid]))
            ft_az_32 = (Fraction(float(za32_tp[pid])) - oz_f) / dz_f
            ft_a_ceil = min(Fraction(sa_i) + Fraction(float(uha_tp[pid])), ft_a_32, ft_az_32)
            if ft0 < ft_a_ceil:
                t_probe = ft1 if ft1 <= ft_a_ceil else ft_a_ceil
                u_probe = t_probe - Fraction(sa_i)
                if 0 <= u_probe <= 1:
                    sgn_a = _root_res_sign(rid, sa_i, int(ka_tp[pid]), u_probe)
                    if sgn_a is not None and sgn_a <= 0:
                        if ft1 <= t_probe:
                            return True
                        return _exact_check_subinterval(
                            pid, rid, t_probe, ft1, oz_f, dz_f, oy_f, ox_f, dy_f, dx_f,
                            u0_d, u1_d, g0z_f64, g1z_f64, allow_direct=False,
                        )
                    if sgn_a is not None and sgn_a > 0 and ex_dr2 > 0 and ex_dot < 0:
                        # Check exact minimum of convex quadratic r^2(t) on [ft0, t_probe].
                        t_min = ft0 + (-ex_dot * (ft1 - ft0)) / ex_dr2
                        if ft0 < t_min < t_probe:
                            u_min = t_min - Fraction(sa_i)
                            if 0 <= u_min <= 1:
                                sgn_m = _root_res_sign(rid, sa_i, int(ka_tp[pid]), u_min)
                                if sgn_m is not None and sgn_m <= 0:
                                    return True
            return False

        _NO_KNOT = np.int64(-1 << 62)

        def _check_t_intervals(
            r_id_vec: np.ndarray,
            t0_vec: np.ndarray,
            t1_vec: np.ndarray,
            p_id_vec: np.ndarray,
            q0_vec: np.ndarray,
            q1_vec: np.ndarray,
            knot_denom: int,
            *,
            g0_pre: np.ndarray | None = None,
            g1_pre: np.ndarray | None = None,
            u0_pre: np.ndarray | None = None,
            u1_pre: np.ndarray | None = None,
        ) -> None:
            g0 = (orig_t64[r_id_vec] + t0_vec[:, None] * step_t64[r_id_vec]) if g0_pre is None else g0_pre
            g1 = (orig_t64[r_id_vec] + t1_vec[:, None] * step_t64[r_id_vec]) if g1_pre is None else g1_pre
            if u0_pre is None:
                u0 = np.asarray(umbilicus_fn(g0[:, 0]), dtype=np.float64)
                u0 = np.broadcast_to(u0[None, :] if u0.ndim == 1 else u0, (g0.shape[0], 2))
            else:
                u0 = u0_pre
            if u1_pre is None:
                u1 = np.asarray(umbilicus_fn(g1[:, 0]), dtype=np.float64)
                u1 = np.broadcast_to(u1[None, :] if u1.ndim == 1 else u1, (g1.shape[0], 2))
            else:
                u1 = u1_pre
            fin_gu = (
                np.all(np.isfinite(g0), axis=-1) & np.all(np.isfinite(g1), axis=-1)
                & np.all(np.isfinite(u0), axis=-1) & np.all(np.isfinite(u1), axis=-1)
            )
            u_mv_iv = (~fin_gu) | np.any(u1 != u0, axis=-1)
            with np.errstate(over="ignore", invalid="ignore"):
                ry0 = _safe_diff_sign_preserving(g0[:, 1], u0[:, 0])
                rx0 = _safe_diff_sign_preserving(g0[:, 2], u0[:, 1])
                ry1 = _safe_diff_sign_preserving(g1[:, 1], u1[:, 0])
                rx1 = _safe_diff_sign_preserving(g1[:, 2], u1[:, 1])
                # Compute ray coordinate increments directly from (t1 - t0) * step so large global
                # origins (e.g. y = 2^42, dy = -2^-17) never cancel to g1 - g0 == 0.
                dt_iv = t1_vec - t0_vec
                dg_y = dt_iv * step_t64[r_id_vec, 1]
                dg_x = dt_iv * step_t64[r_id_vec, 2]
                dd_y = dg_y - (u1[:, 0] - u0[:, 0])
                dd_x = dg_x - (u1[:, 1] - u0[:, 1])
                m_r = np.maximum(np.maximum(np.abs(ry0), np.abs(ry1)), np.maximum(np.abs(rx0), np.abs(rx1)))
                m_ok = fin_gu & np.isfinite(m_r) & (m_r > 0.0)
                m_s = np.where(m_ok, m_r, 1.0)
                sy0 = np.where(m_ok, ry0 / m_s, 0.0)
                sx0 = np.where(m_ok, rx0 / m_s, 0.0)
                sy1 = np.where(m_ok, ry1 / m_s, 0.0)
                sx1 = np.where(m_ok, rx1 / m_s, 0.0)
                dr2_sc = dd_y * (sy0 + sy1) + dd_x * (sx0 + sx1)
                r0_dot_sc = sy0 * dd_y + sx0 * dd_x
                # Propagate binary64 global-z rounding uncertainty (eps_z) * umbilicus slope into
                # fast-path certification so large-origin z rounding can never flip a negative
                # radial derivative into a false clr_ok pass.
                z_mag = np.maximum(
                    1.0,
                    np.maximum(np.abs(orig_t64[r_id_vec, 0]), np.maximum(np.abs(g0[:, 0]), np.abs(g1[:, 0]))),
                )
                eps_z = (8.0 * 2.220446049250313e-16) * z_mag
                dz_ex = np.abs(dt_iv) * np.abs(step_t64[r_id_vec, 0])
                is_k0 = q0_vec != _NO_KNOT
                is_k1 = q1_vec != _NO_KNOT
                z_unc = (
                    ((g0[:, 0] == g1[:, 0]) & (t1_vec > t0_vec))
                    | (eps_z >= 0.25 * dz_ex)
                    | ((~is_k0) & (np.abs(g0[:, 0] - np.rint(g0[:, 0])) <= 2.0 * eps_z))
                    | ((~is_k1) & (np.abs(g1[:, 0] - np.rint(g1[:, 0])) <= 2.0 * eps_z))
                )
                dz_safe = np.where(~z_unc, np.maximum(dz_ex - 2.0 * eps_z, 1e-30), 1.0)
                slope_uy = np.abs(u1[:, 0] - u0[:, 0]) / dz_safe
                slope_ux = np.abs(u1[:, 1] - u0[:, 1]) / dz_safe
                err_uy = 4.0 * eps_z * slope_uy
                err_ux = 4.0 * eps_z * slope_ux
                # Include global-coordinate quantization uncertainty unconditionally whenever the
                # ray moves along that axis (even if float64 g1 == g0 at large origin like y=2^42).
                g_ey = np.where(step_t64[r_id_vec, 1] != 0.0, np.maximum(np.abs(g1[:, 1]), np.abs(g0[:, 1])), 0.0)
                g_ex = np.where(step_t64[r_id_vec, 2] != 0.0, np.maximum(np.abs(g1[:, 2]), np.abs(g0[:, 2])), 0.0)
                # Include binary64 ULP quantization of U(z) unconditionally on tilted rays so a
                # large-magnitude umbilicus (e.g. Ux = -2^54 + 2*clip(...)) whose sub-slice samples
                # quantize identically to -2^54 always escalates to exact integer-knot slope checks.
                u_ey = np.maximum(np.abs(u1[:, 0]), np.abs(u0[:, 0]))
                u_ex = np.maximum(np.abs(u1[:, 1]), np.abs(u0[:, 1]))
                sy_mag = np.abs(sy0) + np.abs(sy1) + 1e-15
                sx_mag = np.abs(sx0) + np.abs(sx1) + 1e-15
                dtol = (
                    (64.0 * 2.220446049250313e-16) * (
                        np.abs(dd_y) * (sy_mag + 1.0) + np.abs(dd_x) * (sx_mag + 1.0)
                        + (2.0 * g_ey + 2.0 * u_ey) * (sy_mag + 1.0) + (2.0 * g_ex + 2.0 * u_ex) * (sx_mag + 1.0)
                        + 1e-12
                    )
                    + err_uy * (sy_mag + 1.0)
                    + err_ux * (sx_mag + 1.0)
                )
            fin_iv = m_ok & np.isfinite(dr2_sc) & np.isfinite(r0_dot_sc) & np.isfinite(dtol)
            if np.any(u_mv_iv):
                for imv in np.flatnonzero(u_mv_iv):
                    tilt_u_has_move.add(int(tilt_pair_idx[int(p_id_vec[int(imv)])]))
            clr_ok = fin_iv & (~z_unc) & (dr2_sc > dtol) & (r0_dot_sc > dtol)
            clr_bad = (~fin_gu) | (fin_iv & (~z_unc) & ((dr2_sc < -dtol) | (r0_dot_sc < -dtol)))
            # Escalate endpoint-adjacent failing intervals into exact verification so the
            # root-vs-knot oracle can prove whether the true root actually enters the bad zone.
            ep_adj = (~is_k0) | (~is_k1)
            clr_bad_def = clr_bad & (~ep_adj)
            if np.any(clr_bad_def):
                bad_tp[p_id_vec[clr_bad_def]] = True
            unc_iv = np.flatnonzero((~clr_ok) & (~clr_bad_def))
            for ui in unc_iv:
                iui = int(ui)
                pid = int(p_id_vec[iui])
                if bad_tp[pid]:
                    continue
                rid = int(r_id_vec[iui])
                oz_f = Fraction(float(orig_t64[rid, 0]))
                dz_f = Fraction(float(step_t64[rid, 0]))
                oy_f = Fraction(float(orig_t64[rid, 1]))
                ox_f = Fraction(float(orig_t64[rid, 2]))
                dy_f = Fraction(float(step_t64[rid, 1]))
                dx_f = Fraction(float(step_t64[rid, 2]))
                # Exact rational certified bounds covering [s_a+u_lo_a, s_b+u_hi_b], t_f32, AND g_c32[:,0].
                ft_a_ex = Fraction(int(sa_tp[pid])) + Fraction(float(ula_tp[pid]))
                ft_a_32 = Fraction(float(tfa_tp[pid]))
                ft_az_32 = (Fraction(float(za32_tp[pid])) - oz_f) / dz_f
                ft_lo_p = min(ft_a_ex, ft_a_32, ft_az_32)
                ft_b_ex = Fraction(int(sb_tp[pid])) + Fraction(float(uhb_tp[pid]))
                ft_b_32 = Fraction(float(tfb_tp[pid]))
                ft_bz_32 = (Fraction(float(zb32_tp[pid])) - oz_f) / dz_f
                ft_hi_p = max(ft_b_ex, ft_b_32, ft_bz_32)
                # Preserve actual crossing endpoints separately from generated knot parameters
                # (zero tolerance-based endpoint collapse).
                q0_i = int(q0_vec[iui])
                q1_i = int(q1_vec[iui])
                if q0_i != int(_NO_KNOT):
                    z0_ex = Fraction(int(oz_int_arr[pid])) + Fraction(q0_i, knot_denom)
                    ft0 = (z0_ex - oz_f) / dz_f
                    if ft0 < ft_lo_p:
                        ft0 = ft_lo_p
                    elif ft0 > ft_hi_p:
                        ft0 = ft_hi_p
                else:
                    ft0 = ft_lo_p
                if q1_i != int(_NO_KNOT):
                    z1_ex = Fraction(int(oz_int_arr[pid])) + Fraction(q1_i, knot_denom)
                    ft1 = (z1_ex - oz_f) / dz_f
                    if ft1 < ft_lo_p:
                        ft1 = ft_lo_p
                    elif ft1 > ft_hi_p:
                        ft1 = ft_hi_p
                else:
                    ft1 = ft_hi_p
                if not _exact_check_subinterval(
                    pid, rid, ft0, ft1, oz_f, dz_f, oy_f, ox_f, dy_f, dx_f,
                    (float(u0[iui, 0]), float(u0[iui, 1])),
                    (float(u1[iui, 0]), float(u1[iui, 1])),
                    float(g0[iui, 0]), float(g1[iui, 0]),
                    allow_direct=not bool(z_unc[iui]),
                ):
                    bad_tp[pid] = True

        # Vectorized fast path for short spans (<= 32 integer z knots, includes quarter-slice knots
        # 0.25*Z relative to oz_int so sub-slice kinks and large-origin overhangs are both captured).
        short_mask = safe_tp & (n_int_arr <= 32)
        short_ids = np.flatnonzero(short_mask)
        if short_ids.size > 0:
            q_lo = np.floor(dz_min_arr[short_ids] * 4.0 - 1e-11).astype(np.int64) + 1
            q_hi = np.ceil(dz_max_arr[short_ids] * 4.0 + 1e-11).astype(np.int64) - 1
            q_cnt = np.maximum(0, q_hi - q_lo + 1)
            # Build all intervals across short pairs in bounded chunks of <= 65536 intervals,
            # evaluating g_k and umbilicus_fn ONCE per knot point instead of twice per interval.
            ch_start = 0
            while ch_start < short_ids.size:
                acc_iv = 0
                ch_end = ch_start
                while ch_end < short_ids.size and (acc_iv == 0 or acc_iv + int(q_cnt[ch_end]) + 1 <= 65536):
                    acc_iv += int(q_cnt[ch_end]) + 1
                    ch_end += 1
                s_sl = short_ids[ch_start:ch_end]
                qc_sl = q_cnt[ch_start:ch_end]
                ql_sl = q_lo[ch_start:ch_end]
                n_k = qc_sl + 2
                tot_k = int(n_k.sum())
                k_starts = np.cumsum(n_k) - n_k
                p_of_k = np.repeat(np.arange(s_sl.size, dtype=np.int64), n_k)
                loc_k = np.arange(tot_k, dtype=np.int64) - np.repeat(k_starts, n_k)
                t_k = np.empty(tot_k, dtype=np.float64)
                q_k = np.full(tot_k, _NO_KNOT, dtype=np.int64)
                is_first = loc_k == 0
                is_last = loc_k == (n_k[p_of_k] - 1)
                is_mid = (~is_first) & (~is_last)
                t_k[is_first] = ta_lo[s_sl]
                t_k[is_last] = tb_hi[s_sl]
                if np.any(is_mid):
                    pm = p_of_k[is_mid]
                    gm = s_sl[pm]
                    dz_m = dz_tp_arr[gm]
                    q_ord = np.where(dz_m > 0.0, ql_sl[pm] + (loc_k[is_mid] - 1), ql_sl[pm] + (qc_sl[pm] - loc_k[is_mid]))
                    t_m = (q_ord.astype(np.float64) * 0.25 - oz_rem_arr[gm]) / dz_m
                    t_k[is_mid] = np.clip(t_m, ta_lo[gm], tb_hi[gm])
                    q_k[is_mid] = q_ord
                r_of_k = r_tp_arr[s_sl[p_of_k]]
                g_k = orig_t64[r_of_k] + t_k[:, None] * step_t64[r_of_k]
                u_k = np.asarray(umbilicus_fn(g_k[:, 0]), dtype=np.float64)
                u_k = np.broadcast_to(u_k[None, :] if u_k.ndim == 1 else u_k, (tot_k, 2))
                keep_iv = ~is_last[:-1]
                idx0_iv = np.flatnonzero(keep_iv)
                if idx0_iv.size > 0:
                    p_iv = s_sl[p_of_k[idx0_iv]]
                    u_diff_iv = np.any(u_k[idx0_iv + 1] != u_k[idx0_iv], axis=-1)
                    if not np.any(u_diff_iv):
                        for p_u in s_sl:
                            tilt_u_const_map[int(tilt_pair_idx[int(p_u)])] = True
                    else:
                        has_ud = np.zeros(s_sl.size, dtype=bool)
                        np.logical_or.at(has_ud, p_of_k[idx0_iv][u_diff_iv], True)
                        for ii_u, p_u in enumerate(s_sl):
                            if not has_ud[ii_u]:
                                tilt_u_const_map[int(tilt_pair_idx[int(p_u)])] = True
                    _check_t_intervals(
                        r_tp_arr[p_iv], t_k[idx0_iv], t_k[idx0_iv + 1], p_iv,
                        q_k[idx0_iv], q_k[idx0_iv + 1], 4,
                        g0_pre=g_k[idx0_iv], g1_pre=g_k[idx0_iv + 1], u0_pre=u_k[idx0_iv], u1_pre=u_k[idx0_iv + 1],
                    )
                ch_start = ch_end

        # Chunked exact integer-z knot path for large spans (> 32 integer z knots, e.g. coord_scale=4096):
        # visits EVERY integer z knot without lossy subsampling and without unbounded allocation.
        long_ids = np.flatnonzero(safe_tp & (~short_mask))
        for li in long_ids:
            ili = int(li)
            rid = int(r_tp_arr[ili])
            ozr_l = float(oz_rem_arr[ili])
            dz_l = float(dz_tp_arr[ili])
            ta_l = float(ta_lo[ili])
            tb_l = float(tb_hi[ili])
            kl_i = int(k_lo_arr[ili])
            kh_i = int(k_hi_arr[ili])
            t_prev = ta_l
            q_prev = int(_NO_KNOT)
            k_cur = kl_i if dz_l > 0.0 else kh_i
            z_dir = 1 if dz_l > 0.0 else -1
            rem = kh_i - kl_i + 1
            while rem > 0 and not bad_tp[ili]:
                step_n = min(rem, 65536)
                k_blk = k_cur + z_dir * np.arange(step_n, dtype=np.int64)
                t_blk = np.clip((k_blk.astype(np.float64) - ozr_l) / dz_l, ta_l, tb_l)
                if step_n == rem:
                    t_seq = np.concatenate(([t_prev], t_blk, [tb_l]))
                    q_seq = np.concatenate(([q_prev], k_blk, [int(_NO_KNOT)])).astype(np.int64)
                else:
                    t_seq = np.concatenate(([t_prev], t_blk))
                    q_seq = np.concatenate(([q_prev], k_blk)).astype(np.int64)
                n_p = int(t_seq.size - 1)
                if n_p > 0:
                    _check_t_intervals(
                        np.full(n_p, rid, dtype=np.int64),
                        t_seq[:-1],
                        t_seq[1:],
                        np.full(n_p, ili, dtype=np.int64),
                        q_seq[:-1],
                        q_seq[1:],
                        1,
                    )
                t_prev = float(t_blk[-1])
                q_prev = int(k_blk[-1])
                k_cur += z_dir * step_n
                rem -= step_n
            if (not bad_tp[ili]) and (int(tilt_pair_idx[ili]) not in tilt_u_has_move):
                tilt_u_const_map[int(tilt_pair_idx[ili])] = True

        if np.any(bad_tp):
            new_seg[tilt_pair_idx[bad_tp]] = True
            prov_seg = np.cumsum(new_seg) - 1
            prov_ok = np.bincount(prov_seg)[prov_seg] >= int(cfg.min_crossings_per_ray)

    # Certify serialized float32 radial progression along EVERY surviving crossing pair (both
    # constant-z and tilted, constant-U and moving-U) at quarter-step checkpoints [t_a32, ..., t_b32].
    # Together with exact continuous knot certification (_check_t_intervals) and crossing-pair checks
    # (bad_r_c32, bad_outward_cross, bad_phi_c32), this gives a single uniform contract that catches
    # coarse serialized jumps without dropping valid tilted rays on real scrolls with moving U(z).
    # Constant-U pairs fast-skip quarter-step evaluation only when proved_q_c analytically guarantees
    # strict radial increase across every checkpoint interval dt_min_c; all moving-U pairs evaluate
    # quarter-step checkpoints directly.
    ser_cand_idx = np.flatnonzero((~new_seg[1:]) & prov_ok[1:]) + 1
    if ser_cand_idx.size > 0:
        r_sc_c = r_sorted[ser_cand_idx]
        ga_sc = g_c32[ser_cand_idx - 1]
        gb_sc = g_c32[ser_cand_idx]
        ua_sc = uy_c32[ser_cand_idx - 1]
        ub_sc = uy_c32[ser_cand_idx]
        st32_sc = step_target_f32[r_sc_c].astype(np.float64)
        const_z_sc = ga_sc[:, 0] == gb_sc[:, 0]
        if tilt_u_const_map:
            u_const_t = np.array([tilt_u_const_map.get(int(idx_s), False) for idx_s in ser_cand_idx], dtype=bool)
            const_u_sc = const_z_sc | (u_const_t & np.all(ua_sc == ub_sc, axis=-1))
        else:
            const_u_sc = const_z_sc
        need_ser_c = ~const_u_sc
        if np.any(const_u_sc):
            with np.errstate(over="ignore", invalid="ignore"):
                rya_c = ga_sc[:, 1] - ua_sc[:, 0]
                rxa_c = ga_sc[:, 2] - ua_sc[:, 1]
                ryb_c = gb_sc[:, 1] - ub_sc[:, 0]
                rxb_c = gb_sc[:, 2] - ub_sc[:, 1]
                y_out_c = (ga_sc[:, 1] == gb_sc[:, 1]) | (
                    (rya_c * st32_sc[:, 1] >= 0.0) & (ryb_c * st32_sc[:, 1] >= 0.0)
                )
                x_out_c = (ga_sc[:, 2] == gb_sc[:, 2]) | (
                    (rxa_c * st32_sc[:, 2] >= 0.0) & (rxb_c * st32_sc[:, 2] >= 0.0)
                )
                both_out_c = y_out_c & x_out_c
                dot_a_c = rya_c * st32_sc[:, 1] + rxa_c * st32_sc[:, 2]
                sn2_c = st32_sc[:, 1] * st32_sc[:, 1] + st32_sc[:, 2] * st32_sc[:, 2]
                # Certify using the ACTUAL minimum checkpoint step dt_min (including shorter first/last
                # endpoint intervals [tfa, qf/4] and [ql/4, tfb], not just fixed 0.25).
                tfa_c = t_f32_s[ser_cand_idx - 1].astype(np.float64)
                tfb_c = t_f32_s[ser_cand_idx].astype(np.float64)
                dt_first_c = (np.floor(tfa_c * 4.0) + 1.0) * 0.25 - tfa_c
                dt_last_c = tfb_c - (np.ceil(tfb_c * 4.0) - 1.0) * 0.25
                dt_min_c = np.minimum(tfb_c - tfa_c, np.minimum(0.25, np.minimum(dt_first_c, dt_last_c)))
                gain_q_c = dt_min_c * (2.0 * dot_a_c + dt_min_c * sn2_c)
                ym_32 = np.maximum(np.abs(ga_sc[:, 1]), np.abs(gb_sc[:, 1])).astype(np.float32)
                xm_32 = np.maximum(np.abs(ga_sc[:, 2]), np.abs(gb_sc[:, 2])).astype(np.float32)
                # Include intermediate float32 product rounding (t * step_target_f32) prior to origin
                # addition so cancellation like o=-8 + t*d=8.2 (~0.2) uses the full ULP of t*d too.
                yp_32 = np.maximum(np.abs(tfa_c * st32_sc[:, 1]), np.abs(tfb_c * st32_sc[:, 1])).astype(np.float32)
                xp_32 = np.maximum(np.abs(tfa_c * st32_sc[:, 2]), np.abs(tfb_c * st32_sc[:, 2])).astype(np.float32)
                uy_ulp = (
                    np.abs(np.nextafter(ym_32, np.float32(np.inf)) - ym_32).astype(np.float64)
                    + np.abs(np.nextafter(yp_32, np.float32(np.inf)) - yp_32).astype(np.float64)
                )
                ux_ulp = (
                    np.abs(np.nextafter(xm_32, np.float32(np.inf)) - xm_32).astype(np.float64)
                    + np.abs(np.nextafter(xp_32, np.float32(np.inf)) - xp_32).astype(np.float64)
                )
                ry_m = np.maximum(np.abs(rya_c), np.abs(ryb_c))
                rx_m = np.maximum(np.abs(rxa_c), np.abs(rxb_c))
                pert_c = 2.0 * (ry_m * uy_ulp + rx_m * ux_ulp) + uy_ulp * uy_ulp + ux_ulp * ux_ulp
                # On tilted pairs (const_z_sc == False), both_out_c alone only proves non-decreasing
                # radius when XY can freeze across dt_min_c while Z advances; require guaranteed XY
                # step advance on tilted pairs (or exact affine gain dominating full rounding pert).
                xy_adv_c = (dt_min_c * np.abs(st32_sc[:, 1]) > 2.0 * uy_ulp) | (
                    dt_min_c * np.abs(st32_sc[:, 2]) > 2.0 * ux_ulp
                )
                proved_q_c = (
                    const_u_sc
                    & np.isfinite(gain_q_c)
                    & np.isfinite(pert_c)
                    & ((both_out_c & (const_z_sc | xy_adv_c)) | (gain_q_c > 2.0 * pert_c + 1e-12))
                )
            need_ser_c |= const_u_sc & (~proved_q_c)
        ser_pair_idx = ser_cand_idx[need_ser_c]
    else:
        ser_pair_idx = ser_cand_idx
    if ser_pair_idx.size > 0:
        r_sp = r_sorted[ser_pair_idx]
        tfa_sp = t_f32_s[ser_pair_idx - 1].astype(np.float64)
        tfb_sp = t_f32_s[ser_pair_idx].astype(np.float64)
        za32_sp = g_c32[ser_pair_idx - 1, 0]
        zb32_sp = g_c32[ser_pair_idx, 0]
        bad_sp = np.zeros(ser_pair_idx.size, dtype=bool)
        # Quarter-step checkpoints (0.25) on normal spans <= 4096 steps (integer steps on huge spans).
        span_sp = np.maximum(0.0, tfb_sp - tfa_sp)
        use_q_sp = span_sp <= 4096.0
        step_div = np.where(use_q_sp, 4.0, 1.0)
        qf_sp = np.floor(tfa_sp * step_div).astype(np.int64) + 1
        ql_sp = np.ceil(tfb_sp * step_div).astype(np.int64) - 1
        nm_sp = np.maximum(0, ql_sp - qf_sp + 1)
        sh_sp = np.flatnonzero(nm_sp <= 65536)
        ch_s = 0
        while ch_s < sh_sp.size:
            acc_p = 0
            ch_e = ch_s
            while ch_e < sh_sp.size and (acc_p == 0 or acc_p + int(nm_sp[sh_sp[ch_e]]) + 2 <= 65536):
                acc_p += int(nm_sp[sh_sp[ch_e]]) + 2
                ch_e += 1
            sub_i = sh_sp[ch_s:ch_e]
            n_pts_c = nm_sp[sub_i] + 2
            tot_s = int(n_pts_c.sum())
            starts_c = np.cumsum(n_pts_c) - n_pts_c
            p_of_s = np.repeat(np.arange(sub_i.size, dtype=np.int64), n_pts_c)
            loc_s = np.arange(tot_s, dtype=np.int64) - np.repeat(starts_c, n_pts_c)
            is_f_s = loc_s == 0
            is_l_s = loc_s == (n_pts_c[p_of_s] - 1)
            is_m_s = (~is_f_s) & (~is_l_s)
            t_ser_c = np.empty(tot_s, dtype=np.float32)
            t_ser_c[is_f_s] = tfa_sp[sub_i].astype(np.float32)
            t_ser_c[is_l_s] = tfb_sp[sub_i].astype(np.float32)
            if np.any(is_m_s):
                si_m = sub_i[p_of_s[is_m_s]]
                t_ser_c[is_m_s] = ((qf_sp[si_m] + (loc_s[is_m_s] - 1)).astype(np.float64) / step_div[si_m]).astype(np.float32)
            r_of_s = r_sp[sub_i[p_of_s]]
            with np.errstate(over="ignore", invalid="ignore"):
                g32_ser = (orig_target_f32[r_of_s] + t_ser_c[:, None] * step_target_f32[r_of_s]).astype(np.float64)
            u32_ser = np.asarray(umbilicus_fn(g32_ser[:, 0]), dtype=np.float64)
            if u32_ser.ndim == 1:
                u32_ser = u32_ser[None, :]
            u32_ser = np.broadcast_to(u32_ser, (tot_s, 2))
            same_p_s = (~is_l_s[:-1]) & np.any(g32_ser[1:] != g32_ser[:-1], axis=-1)
            if np.any(same_p_s):
                bad_ser = _pair_radius_non_increasing(g32_ser, u32_ser, same_p_s, exact_from_t=None)
                if np.any(bad_ser):
                    bad_sp[sub_i[p_of_s[:-1][bad_ser]]] = True
            ch_s = ch_e
        for lg_i in np.flatnonzero(nm_sp > 65536):
            ilg = int(lg_i)
            rid_l = int(r_sp[ilg])
            tfa_l = float(tfa_sp[ilg])
            tfb_l = float(tfb_sp[ilg])
            s_cur = int(qf_sp[ilg])
            s_end = int(ql_sp[ilg])
            t_prev_s = np.float32(tfa_l)
            while s_cur <= s_end and not bad_sp[ilg]:
                s_blk_end = min(s_end, s_cur + 65535)
                t_blk_s = np.arange(s_cur, s_blk_end + 1, dtype=np.float64).astype(np.float32)
                if s_blk_end == s_end:
                    t_seq_s = np.concatenate(([t_prev_s], t_blk_s, [np.float32(tfb_l)]))
                else:
                    t_seq_s = np.concatenate(([t_prev_s], t_blk_s))
                with np.errstate(over="ignore", invalid="ignore"):
                    g32_l = (orig_target_f32[rid_l] + t_seq_s[:, None] * step_target_f32[rid_l]).astype(np.float64)
                u32_l = np.asarray(umbilicus_fn(g32_l[:, 0]), dtype=np.float64)
                u32_l = np.broadcast_to(u32_l[None, :] if u32_l.ndim == 1 else u32_l, (g32_l.shape[0], 2))
                mv_l = np.any(g32_l[1:] != g32_l[:-1], axis=-1)
                if np.any(mv_l) and np.any(_pair_radius_non_increasing(g32_l, u32_l, mv_l, exact_from_t=None)):
                    bad_sp[ilg] = True
                t_prev_s = t_blk_s[-1]
                s_cur = s_blk_end + 1
        if np.any(bad_sp):
            new_seg[ser_pair_idx[bad_sp]] = True
            prov_seg = np.cumsum(new_seg) - 1
            prov_ok = np.bincount(prov_seg)[prov_seg] >= int(cfg.min_crossings_per_ray)
    link_idx = np.flatnonzero((~new_seg[1:]) & prov_ok[1:] & (s_sorted[1:] > s_sorted[:-1] + 1)) + 1
    if link_idx.size > 0:
        s_lo = s_sorted[link_idx - 1] + 1
        span_lens = s_sorted[link_idx] - s_lo
        pair_ids = np.repeat(np.arange(link_idx.size, dtype=np.int64), span_lens)
        step_offs = np.arange(pair_ids.size, dtype=np.int64) - np.repeat(
            np.cumsum(span_lens) - span_lens, span_lens
        )
        r_mid = r_sorted[link_idx][pair_ids]
        s_mid_i = s_lo[pair_ids] + step_offs
        s_mid = s_mid_i.astype(np.float64)
        if scale == 1.0:
            p0_mid = anchors[r_mid] + s_mid[:, None] * dirs[r_mid]
            p1_mid = p0_mid + dirs[r_mid]
            er_mid = None
        else:
            p0_mid = (anc_frac_t[r_mid] + s_mid[:, None] * step_t64[r_mid]) / scale
            p1_mid = (anc_frac_t[r_mid] + (s_mid + 1.0)[:, None] * step_t64[r_mid]) / scale
            er_mid = _er_batch(r_mid, s_mid_i)
        mid_ok = _segment_phi_monotone_ok(
            phi_raw_vol, shape3, phi_all_finite, p0_mid, p1_mid,
            origin_shift=ray_osh[r_mid], phase_sign=sign_val, exact_ray_rows=er_mid, phi_bounded=phi_bounded,
        )
        if not np.all(mid_ok):
            bad_pair = np.zeros(link_idx.size, dtype=bool)
            np.logical_or.at(bad_pair, pair_ids[~mid_ok], True)
            new_seg[link_idx[bad_pair]] = True
    seg_id = np.cumsum(new_seg) - 1
    counts = np.bincount(seg_id)
    # Prevent int16 crossing_level overflow (max rebased level 32767 => at most 32768 crossings/segment)
    # by splitting oversized monotonic segments evenly so every sub-segment retains >= min_crossings_per_ray
    # crossings whenever feasible (e.g. 32769 -> 16385 + 16384 rather than discarding a trailing singleton).
    _MAX_SEG_LEVELS = int(np.iinfo(np.int16).max) + 1
    if counts.size > 0 and int(counts.max()) > _MAX_SEG_LEVELS:
        seg_starts = np.flatnonzero(new_seg)
        for s_pos, s_len in zip(seg_starts, counts):
            slen = int(s_len)
            if slen > _MAX_SEG_LEVELS:
                n_chunks = (slen + _MAX_SEG_LEVELS - 1) // _MAX_SEG_LEVELS
                base_q, rem_q = divmod(slen, n_chunks)
                off_k = 0
                for ci in range(n_chunks - 1):
                    off_k += base_q + (1 if ci < rem_q else 0)
                    new_seg[int(s_pos) + off_k] = True
        seg_id = np.cumsum(new_seg) - 1
        counts = np.bincount(seg_id)

    # Per-crossing spacing computed as (s_curr - s_prev) + (f_curr - f_prev), with exact
    # algebraic root-difference verification whenever spacing lies within the corner-scaled
    # or certified root-width uncertainty band of min_spacing_vox or max_spacing_vox.
    spacing = np.zeros_like(t_sorted)
    sp_tol = np.full_like(t_sorted, 1e-8)
    if t_sorted.size > 1:
        ds = (s_sorted[1:] - s_sorted[:-1]).astype(np.float64) + (f_sorted[1:] - f_sorted[:-1])
        spacing[1:] = np.where(new_seg[1:] | (k_sorted[1:] - k_sorted[:-1] != 1), 0.0, ds)
        cm_s = np.maximum(cmax_rays[r_sorted, s_sorted], cmax_rays[r_sorted, s_sorted + 1])
        with np.errstate(over="ignore", invalid="ignore"):
            dp_s = np.maximum(np.abs(phi_rays[r_sorted, s_sorted + 1] - phi_rays[r_sorted, s_sorted]), 1e-6)
        rt_err = 1e-10 * cm_s / dp_s
        sp_tol[1:] = np.maximum(1e-8, np.maximum(rt_err[1:] + rt_err[:-1], w_sorted[1:] + w_sorted[:-1]))
    bad = (spacing > 0.0) & ((spacing < cfg.min_spacing_vox) | (spacing > cfg.max_spacing_vox))
    near_sp = np.flatnonzero(
        (spacing > 0.0)
        & (
            (np.abs(spacing - cfg.min_spacing_vox) <= sp_tol)
            | (np.abs(spacing - cfg.max_spacing_vox) <= sp_tol)
        )
    )
    if near_sp.size > 0:
        min_sp_fr = Fraction(float(cfg.min_spacing_vox))
        max_sp_fr = Fraction(float(cfg.max_spacing_vox))
        for idx_sp in near_sp:
            i2 = int(idx_sp)
            i1 = i2 - 1
            r_id = int(r_sorted[i2])
            s1_i, s2_i = int(s_sorted[i1]), int(s_sorted[i2])
            if scale == 1.0:
                p0_1 = anchors[r_id] + float(s1_i) * dirs[r_id]
                dp_1 = dirs[r_id]
                p0_2 = anchors[r_id] + float(s2_i) * dirs[r_id]
                dp_2 = dirs[r_id]
            else:
                p0_1 = (anc_frac_t[r_id] + float(s1_i) * step_t64[r_id]) / scale
                dp_1 = (anc_frac_t[r_id] + float(s1_i + 1) * step_t64[r_id]) / scale - p0_1
                p0_2 = (anc_frac_t[r_id] + float(s2_i) * step_t64[r_id]) / scale
                dp_2 = (anc_frac_t[r_id] + float(s2_i + 1) * step_t64[r_id]) / scale - p0_2
            k1_val = int(k_sorted[i1])
            k2_val = int(k_sorted[i2])
            rt1 = (p0_1, dp_1, k1_val, ray_osh[r_id], _er_single(r_id, s1_i))
            rt2 = (p0_2, dp_2, k2_val, ray_osh[r_id], _er_single(r_id, s2_i))
            ds_int = Fraction(s2_i - s1_i)
            cmp_min = _exact_root_diff_cmp(
                phi_raw_vol, shape3, rt1, rt2, min_sp_fr - ds_int,
                phase_sign=sign_val, raw_shift=raw_shift, c_ridge=c_ridge, offset_fr=offset_fr,
            )
            cmp_max = _exact_root_diff_cmp(
                phi_raw_vol, shape3, rt1, rt2, max_sp_fr - ds_int,
                phase_sign=sign_val, raw_shift=raw_shift, c_ridge=c_ridge, offset_fr=offset_fr,
            )
            bad[i2] = (cmp_min is None) or (cmp_max is None) or (cmp_min < 0) or (cmp_max > 0)
    bad_seg = np.zeros(counts.shape[0], dtype=bool)
    np.logical_or.at(bad_seg, seg_id[bad | bad_outward_cross], True)

    order_ok = (counts >= int(cfg.min_crossings_per_ray)) & (~bad_seg)
    if not np.any(order_ok):
        return _empty_store()
    keep_mask = order_ok[seg_id]
    rs = r_sorted[keep_mask]
    ks = k_sorted[keep_mask]
    tk = t_sorted[keep_mask]
    if ks.size == 0:
        return _empty_store()

    # Group retained crossings by monotonic segment id and rebase each segment's levels to 0, 1, 2, ...
    kept_seg = seg_id[keep_mask]
    uniq_segs, start = np.unique(kept_seg, return_index=True)
    stops = np.append(start[1:], rs.size)
    lengths_grp = stops - start
    level_base = np.repeat(ks[start], lengths_grp)
    levels = (ks - level_base).astype(np.int16)

    seg_rays = rs[start]
    ray_origins = orig_target_f32[seg_rays]
    ray_steps = step_target_f32[seg_rays]

    offsets = np.concatenate(([0], np.cumsum(lengths_grp))).astype(np.int64)
    return WindingStoreData(
        origin=ray_origins,
        step=ray_steps,
        seed_winding=np.zeros(uniq_segs.size, dtype=np.int16),
        crossing_t=tk.astype(np.float32),
        crossing_level=levels,
        offsets=offsets,
        shard_ray_counts=[int(uniq_segs.size)],
        shard_names=["shard_0"],
        root_manifest={
            "source": "wsm_v3_bridge",
            "num_rays": int(uniq_segs.size),
            "num_crossings": int(tk.size),
            "coord_scale": float(scale),
            "tile_origin_zyx": [int(v) for v in origin],
            "tile_shape_zyx": [int(v) for v in ph.shape],
            "phase_sign": float(sign_val),
            "ray_stride": int(cfg.ray_stride),
            "margin": int(margin),
        },
    )


def merge_winding_stores(stores: Iterable[WindingStoreData]) -> WindingStoreData:
    """Concatenate per-tile stores into one verified-format ``WindingStoreData``."""

    kept = [s for s in stores if s is not None and s.num_rays > 0]
    if not kept:
        return _empty_store()
    origins = np.concatenate([np.asarray(s.origin, dtype=np.float32).reshape(-1, 3) for s in kept])
    steps = np.concatenate([np.asarray(s.step, dtype=np.float32).reshape(-1, 3) for s in kept])
    seeds = np.concatenate([np.asarray(s.seed_winding, dtype=np.int16).reshape(-1) for s in kept])
    ts = np.concatenate([np.asarray(s.crossing_t, dtype=np.float32).reshape(-1) for s in kept])
    levels = np.concatenate([np.asarray(s.crossing_level, dtype=np.int16).reshape(-1) for s in kept])
    offsets = [np.array([0], dtype=np.int64)]
    base = 0
    for s in kept:
        local = np.asarray(s.offsets, dtype=np.int64).reshape(-1)
        if local.size != s.num_rays + 1:
            raise ValueError(f"store offsets disagree with num_rays ({local.size} vs {s.num_rays + 1})")
        offsets.append(local[1:] + base)
        base += int(local[-1])
    shard_counts = [int(s.num_rays) for s in kept]
    shard_names = [f"shard_{i}" for i in range(len(kept))]
    raw_scales = [s.root_manifest.get("coord_scale", 1.0) for s in kept]
    if any(sc is None for sc in raw_scales):
        merged_scale: float | None = None
    else:
        uniq_scales = sorted({float(sc) for sc in raw_scales})
        merged_scale = float(uniq_scales[0]) if len(uniq_scales) == 1 else None
    return WindingStoreData(
        origin=origins,
        step=steps,
        seed_winding=seeds,
        crossing_t=ts,
        crossing_level=levels,
        offsets=np.concatenate(offsets),
        shard_ray_counts=shard_counts,
        shard_names=shard_names,
        root_manifest={
            "source": "wsm_v3_bridge_merged",
            "num_rays": int(origins.shape[0]),
            "num_crossings": int(ts.size),
            "num_tiles": int(len(kept)),
            "coord_scale": merged_scale,
        },
        shard_manifests=[dict(s.root_manifest) for s in kept],
    )


# ---------------------------------------------------------------------------
# Sign-invariant coarse-grid Q accumulator
# ---------------------------------------------------------------------------


def _axis_runs(cell_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Start offsets and cell ids of the contiguous equal-index runs along one axis."""

    starts = np.flatnonzero(np.concatenate(([True], cell_idx[1:] != cell_idx[:-1])))
    return starts, cell_idx[starts].astype(np.int64)


def _bin_separable(
    arr: np.ndarray,
    runs: Sequence[tuple[np.ndarray, np.ndarray]],
    grid_shape: tuple[int, int, int],
) -> np.ndarray:
    """Sum ``arr`` into a coarse grid axis by axis (innermost first for cache locality)."""

    out = arr
    for axis in (2, 1, 0):
        starts, ids = runs[axis]
        red = np.add.reduceat(out, starts, axis=axis)
        shape = list(red.shape)
        shape[axis] = int(grid_shape[axis])
        acc = np.zeros(shape, dtype=red.dtype)
        index: list[Any] = [slice(None)] * red.ndim
        index[axis] = ids
        acc[tuple(index)] = red
        out = acc
    return out


_TAPER_CACHE: dict[tuple[tuple[int, int, int], int], np.ndarray] = {}


def _taper_volume(shape: tuple[int, int, int], margin: int) -> np.ndarray:
    """Cached separable raised-cosine taper for a tile shape."""

    key = (tuple(int(v) for v in shape), int(margin))
    cached = _TAPER_CACHE.get(key)
    if cached is None:
        cached = (
            _taper_axis(key[0][0], key[1])[:, None, None]
            * _taper_axis(key[0][1], key[1])[None, :, None]
            * _taper_axis(key[0][2], key[1])[None, None, :]
        ).astype(np.float32)
        if len(_TAPER_CACHE) > 32:
            _TAPER_CACHE.clear()
        _TAPER_CACHE[key] = cached
    return cached


def _taper_axis(n: int, margin: int) -> np.ndarray:
    """Raised-cosine taper that is identically zero on the outer ``margin`` voxels."""

    w = np.ones(n, dtype=np.float64)
    m = min(max(int(margin), 0), n // 2 if n > 1 else 0)
    if m <= 0:
        return w
    w[:m] = 0.0
    w[n - m:] = 0.0
    interior = n - 2 * m
    ramp_len = min(m, interior // 2)
    if ramp_len > 0:
        ramp = 0.5 * (1.0 - np.cos(np.pi * (np.arange(ramp_len, dtype=np.float64) + 0.5) / ramp_len))
        w[m : m + ramp_len] = ramp
        w[n - m - ramp_len : n - m] = ramp[::-1]
    return w


_MAX_ACCUM_CELLS = 1 << 25  # 33,554,432 cells (~1.6 GB for float64 q_sum + w_sum)


def _validate_grid_shape(
    grid_shape: Any,
    *,
    name: str = "grid_shape",
    check_capacity: bool = True,
) -> tuple[int, int, int]:
    """Validate that ``grid_shape`` consists of three exact positive integers within capacity."""

    gs_raw = np.asarray(grid_shape)
    if gs_raw.ndim != 1 or gs_raw.size != 3 or gs_raw.dtype == np.bool_:
        raise ValueError(f"{name} must be three positive ints, got {grid_shape!r}")
    if not np.issubdtype(gs_raw.dtype, np.integer):
        if np.issubdtype(gs_raw.dtype, np.floating):
            # Validate integrality in the ORIGINAL floating precision (e.g. float80/longdouble)
            # without downcasting to float64 so 1 + 2^-60 never truncates to 1.
            if not (np.all(np.isfinite(gs_raw)) and np.all(gs_raw == np.floor(gs_raw))):
                raise ValueError(f"{name} entries must be exact integers, got {grid_shape!r}")
        else:
            for elem in gs_raw.tolist():
                if isinstance(elem, bool) or not isinstance(elem, (int, np.integer)):
                    raise ValueError(f"{name} entries must be exact integers, got {grid_shape!r}")
    grid = tuple(int(v) for v in gs_raw)
    if any(g < 1 for g in grid):
        raise ValueError(f"{name} must be three positive ints, got {grid_shape!r}")
    if check_capacity:
        total_cells = grid[0] * grid[1] * grid[2]
        if total_cells > _MAX_ACCUM_CELLS:
            raise ValueError(
                f"{name}={grid} requires {total_cells} cells ({total_cells * 48 / (1024**3):.2f} GiB), "
                f"exceeding the maximum accumulator capacity ({_MAX_ACCUM_CELLS} cells)"
            )
    return grid


class WSMNormalAccumulator:
    """Sign-invariant binning of per-voxel ``Q`` onto ``solve_winding_field_v4`` cell centres."""

    def __init__(
        self,
        origin_zyx: Sequence[float] | np.ndarray,
        span_zyx: Sequence[float] | np.ndarray,
        grid_shape: Sequence[int],
        coord_scale: float = 1.0,
    ) -> None:
        origin = np.asarray(origin_zyx, dtype=np.float64).reshape(3)
        span = np.asarray(span_zyx, dtype=np.float64).reshape(3)
        grid = _validate_grid_shape(grid_shape, name="grid_shape", check_capacity=True)
        if not np.all(np.isfinite(origin)) or not np.all(np.isfinite(span)):
            raise ValueError("origin_zyx and span_zyx must be finite")
        if np.any(span <= 0.0):
            raise ValueError(f"span_zyx must be strictly positive, got {span!r}")
        scale = float(coord_scale)
        if not np.isfinite(scale) or scale <= 0.0:
            raise ValueError(f"coord_scale must be a positive finite float, got {coord_scale!r}")
        self.origin_zyx = origin
        self.span_zyx = span
        self.grid_shape = grid
        self.coord_scale = scale
        self.q_sum = np.zeros((5,) + grid, dtype=np.float64)
        self.w_sum = np.zeros(grid, dtype=np.float64)
        self._q_exact: dict[tuple[int, int, int, int], Fraction] = {}
        self._w_exact: dict[tuple[int, int, int], Fraction] = {}
        self.tiles_added = 0

    # -- geometry ---------------------------------------------------------
    @property
    def cell_size(self) -> np.ndarray:
        return self.span_zyx / np.asarray(self.grid_shape, dtype=np.float64)

    def cell_centers(self) -> np.ndarray:
        """``(nz, ny, nx, 3)`` cell centres at ``origin + (i + 0.5) * span / n``."""

        axes = [
            self.origin_zyx[a] + (np.arange(self.grid_shape[a], dtype=np.float64) + 0.5) * self.cell_size[a]
            for a in range(3)
        ]
        Z, Y, X = np.meshgrid(*axes, indexing="ij")
        return np.stack((Z, Y, X), axis=-1)

    def _flat_index(self, z: np.ndarray, y: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Exact rational cell indexing matching ``add_tile``: ``floor((v - origin) * n / span)``."""

        raw = [np.asarray(z, dtype=np.float64), np.asarray(y, dtype=np.float64), np.asarray(x, dtype=np.float64)]
        out_shape = np.broadcast_shapes(*(a.shape for a in raw))
        idx: list[np.ndarray] = []
        ok = np.ones(out_shape, dtype=bool)
        for a in range(3):
            ra = np.broadcast_to(raw[a], out_shape)
            gn_i = int(self.grid_shape[a])
            go_f = float(self.origin_zyx[a])
            sp_f = float(self.span_zyx[a])
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                diff_a = ra - go_f
                q_f = (diff_a * float(gn_i)) / sp_f
                q_fl = np.floor(q_f)
            subnormal_sp = sp_f < 1e-300
            fin_ra = np.isfinite(ra)
            q_fin = np.where(np.isfinite(q_f), q_f, 0.0)
            near_or_ext = fin_ra & (
                subnormal_sp
                | (~np.isfinite(q_f))
                | (np.abs(diff_a) > 1e290)
                | (np.abs(q_fin - np.rint(q_fin)) <= 1e-11 * np.maximum(1.0, np.abs(q_fin)))
            )
            in_fast = np.isfinite(q_fl) & (q_fl >= 0.0) & (q_fl < float(gn_i))
            c_arr = np.where(in_fast, q_fl, -1.0).astype(np.int64)
            if np.any(near_or_ext):
                go_fr = Fraction(go_f)
                sp_fr = Fraction(sp_f)
                flat_r = ra.ravel()
                flat_c = c_arr.ravel()
                for ii in np.flatnonzero(near_or_ext.ravel()):
                    v_ex = math.floor(((Fraction(float(flat_r[int(ii)])) - go_fr) * gn_i) / sp_fr)
                    flat_c[int(ii)] = -1 if v_ex < 0 else (gn_i if v_ex >= gn_i else v_ex)
            in_a = (c_arr >= 0) & (c_arr < gn_i)
            ok &= in_a
            idx.append(np.where(in_a, c_arr, 0))
        flat = (idx[0] * self.grid_shape[1] + idx[1]) * self.grid_shape[2] + idx[2]
        return flat, ok

    # -- accumulation -----------------------------------------------------
    def add_tile(
        self,
        Q_tile: np.ndarray,
        band_p_tile: np.ndarray,
        fg_mask: np.ndarray,
        tile_origin_zyx: Sequence[int] | np.ndarray,
        *,
        margin: int = 16,
        q_layout: str = "auto",
    ) -> None:
        """Bin one tile's foreground ``Q`` into overlapping coarse cells (vectorised)."""

        bp_raw_in = np.asarray(band_p_tile, dtype=np.float64)
        fg = np.asarray(fg_mask, dtype=bool)
        if bp_raw_in.ndim != 3 or fg.shape != bp_raw_in.shape:
            raise ValueError(f"Q/band_p/fg_mask shape mismatch: {np.asarray(Q_tile).shape}, {bp_raw_in.shape}, {fg.shape}")
        q = _normalize_q_tile(Q_tile, bp_raw_in.shape, q_layout=q_layout)
        shape = bp_raw_in.shape
        origin = np.asarray(tile_origin_zyx, dtype=np.float64).reshape(3)

        # Cell index per voxel is affine along each axis, so only the in-range slab of each axis
        # needs to be binned; everything outside the accumulator box is dropped up front.
        cell_idx: list[np.ndarray] = []
        slabs: list[slice] = []
        for a in range(3):
            n = int(shape[a])
            # Exact 1D rational axis binning via linear integer recurrence (n <= ~192, <0.03 ms):
            # c[i] = floor(((origin[a] + i) * coord_scale - origin_zyx[a]) * grid_shape[a] / span_zyx[a]).
            sc_fr = Fraction(float(self.coord_scale))
            o_fr = Fraction(float(origin[a]))
            go_fr = Fraction(float(self.origin_zyx[a]))
            sp_fr = Fraction(float(self.span_zyx[a]))
            gn_i = int(self.grid_shape[a])
            base_fr = ((o_fr * sc_fr - go_fr) * gn_i) / sp_fr
            step_fr = (sc_fr * gn_i) / sp_fr
            d_b, d_s = base_fr.denominator, step_fr.denominator
            g_d = math.gcd(d_b, d_s)
            den = (d_b // g_d) * d_s
            num0 = base_fr.numerator * (d_s // g_d)
            dnum = step_fr.numerator * (d_b // g_d)
            # Saturate out-of-range exact rational cell indices before int64 conversion so
            # extreme spans (e.g. span=1e-20 producing index 1e20) discard outside voxels cleanly.
            c_vals: list[int] = []
            for i in range(n):
                v = (num0 + i * dnum) // den
                if v < 0:
                    c_vals.append(-1)
                elif v >= gn_i:
                    c_vals.append(gn_i)
                else:
                    c_vals.append(v)
            c = np.asarray(c_vals, dtype=np.int64)
            inside = (c >= 0) & (c < self.grid_shape[a])
            if not np.any(inside):
                self.tiles_added += 1
                return
            lo = int(np.argmax(inside))
            hi = int(len(inside) - np.argmax(inside[::-1]))
            cell_idx.append(c[lo:hi].astype(np.int32))
            slabs.append(slice(lo, hi))
        sub = tuple(slabs)

        taper = _taper_volume(shape, margin)[sub]
        active_sub = fg[sub] & (taper > 0.0)
        if not np.any(active_sub):
            self.tiles_added += 1
            return
        # Explicitly zero excluded (~fg or zero-taper) voxels before clipping/multiplying so
        # NaN in background Q or band_p can never contaminate foreground bins via 0 * NaN.
        bp_clean = np.where(active_sub, bp_raw_in[sub], 0.0)
        if not np.all(np.isfinite(bp_clean)):
            raise ValueError(
                f"non-finite Q/band_p inside tile at {tile_origin_zyx!r}; refusing to poison the "
                "accumulator grid"
            )
        bp_sub = np.clip(bp_clean, 0.0, 1.0)
        bp_swallowed_sub = active_sub & (bp_sub > 0.0) & ((0.25 + bp_sub) == 0.25)
        has_any_bp_swallowed = bool(np.any(bp_swallowed_sub))

        # Always accumulate BOTH float32 and float64 Q tiles in full float64 precision using
        # L3-cache-friendly z-slabs, tracking per-cell cancellation, dynamic range (max/min_nz),
        # and near-repeated top eigenvalues so exact Fraction(taper*(1/4+bp))*Fraction(q) recovers
        # sub-ULP residuals independently of tile size, taper scale, sign mix, or unrelated cells.
        runs = [_axis_runs(c) for c in cell_idx]
        q_sub_raw = q[(slice(None),) + sub]
        q_bin = np.empty((5,) + self.grid_shape, dtype=np.float64)
        w_bin = np.zeros(self.grid_shape, dtype=np.float64)
        taper_z64 = _taper_axis(int(shape[0]), margin)[sub[0]]
        taper_y64 = _taper_axis(int(shape[1]), margin)[sub[1]]
        taper_x64 = _taper_axis(int(shape[2]), margin)[sub[2]]
        taper_yx64 = taper_y64[:, None] * taper_x64[None, :]
        starts_z, ids_z = runs[0]
        starts_y, ids_y = runs[1]
        starts_x, ids_x = runs[2]
        n_sub_z = int(bp_sub.shape[0])
        n_sub_y = int(bp_sub.shape[1])
        n_sub_x = int(bp_sub.shape[2])
        n_sub_vox = max(1, int(bp_sub.size))
        q_buf = np.empty((n_sub_y, n_sub_x), dtype=np.float64)
        qa_buf = np.empty_like(q_buf)
        w_buf = np.empty_like(q_buf)
        w_f64_done = False
        tile_q_exact: dict[tuple[int, int, int, int], Fraction] = {}
        tile_w_exact: dict[tuple[int, int, int], Fraction] = {}
        z_run_map = {
            int(cid_z): (int(starts_z[i]), int(starts_z[i + 1]) if (i + 1) < len(starts_z) else n_sub_z)
            for i, cid_z in enumerate(ids_z)
        }
        y_run_map = {
            int(cid_y): (int(starts_y[i]), int(starts_y[i + 1]) if (i + 1) < len(starts_y) else n_sub_y)
            for i, cid_y in enumerate(ids_y)
        }
        x_run_map = {
            int(cid_x): (int(starts_x[i]), int(starts_x[i + 1]) if (i + 1) < len(starts_x) else n_sub_x)
            for i, cid_x in enumerate(ids_x)
        }
        exact_w_done: set[tuple[int, int, int]] = set()

        def _recompute_cell_exact(c_i: int, icz: int, icy: int, icx: int) -> None:
            if icz not in z_run_map or icy not in y_run_map or icx not in x_run_map:
                return
            z_a, z_b = z_run_map[icz]
            y_a, y_b = y_run_map[icy]
            x_a, x_b = x_run_map[icx]
            act_c = active_sub[z_a:z_b, y_a:y_b, x_a:x_b]
            if not np.any(act_c):
                q_bin[c_i, icz, icy, icx] = 0.0
                tile_q_exact.pop((c_i, icz, icy, icx), None)
                return
            lz_a, ly_a, lx_a = np.nonzero(act_c)
            bp_c = bp_sub[z_a:z_b, y_a:y_b, x_a:x_b][lz_a, ly_a, lx_a]
            q_c = np.asarray(q_sub_raw[c_i, z_a:z_b, y_a:y_b, x_a:x_b][lz_a, ly_a, lx_a], dtype=np.float64)
            tz_fr_l = [Fraction(float(taper_z64[z_a + int(k)])) for k in range(z_b - z_a)]
            ty_fr_l = [Fraction(float(taper_y64[y_a + int(k)])) for k in range(y_b - y_a)]
            tx_fr_l = [Fraction(float(taper_x64[x_a + int(k)])) for k in range(x_b - x_a)]
            ex_sum = Fraction(0)
            need_w_ex = (icz, icy, icx) not in exact_w_done
            ex_w = Fraction(0)
            quarter = Fraction(1, 4)
            for iz_l, iy_l, ix_l, bp_v, qv in zip(lz_a.tolist(), ly_a.tolist(), lx_a.tolist(), bp_c.tolist(), q_c.tolist()):
                w_fr = tz_fr_l[iz_l] * ty_fr_l[iy_l] * tx_fr_l[ix_l] * (quarter + Fraction(float(bp_v)))
                ex_sum += w_fr * Fraction(float(qv))
                if need_w_ex:
                    ex_w += w_fr
            if need_w_ex:
                exact_w_done.add((icz, icy, icx))
                if abs(ex_w) > _MAX_F64_FR:
                    w_bin[icz, icy, icx] = math.inf
                    tile_w_exact.pop((icz, icy, icx), None)
                else:
                    fw_ex = float(ex_w)
                    w_bin[icz, icy, icx] = fw_ex
                    if Fraction(fw_ex) != ex_w:
                        tile_w_exact[(icz, icy, icx)] = ex_w
                    else:
                        tile_w_exact.pop((icz, icy, icx), None)
            if abs(ex_sum) > _MAX_F64_FR:
                q_bin[c_i, icz, icy, icx] = math.copysign(math.inf, 1.0 if ex_sum > 0 else -1.0)
                tile_q_exact.pop((c_i, icz, icy, icx), None)
            else:
                f_ex = float(ex_sum)
                q_bin[c_i, icz, icy, icx] = f_ex
                if Fraction(f_ex) != ex_sum:
                    tile_q_exact[(c_i, icz, icy, icx)] = ex_sum
                else:
                    tile_q_exact.pop((c_i, icz, icy, icx), None)

        for c in range(5):
            qc_raw = q_sub_raw[c]
            q_lo = float(qc_raw.min())
            q_hi = float(qc_raw.max())
            has_nonfin_bg = not (math.isfinite(q_lo) and math.isfinite(q_hi))
            raw_abs_max = max(abs(q_lo), abs(q_hi)) if not has_nonfin_bg else math.inf
            need_active_scan = has_nonfin_bg or (raw_abs_max > (1e290 / float(n_sub_vox)))
            if need_active_scan:
                act_max = 0.0
                for zz in range(n_sub_z):
                    act_z = active_sub[zz]
                    if not np.any(act_z):
                        continue
                    q_slice = np.asarray(qc_raw[zz], dtype=np.float64)
                    np.copyto(q_buf, q_slice)
                    q_buf[~act_z] = 0.0
                    if not np.all(np.isfinite(q_buf)):
                        raise ValueError(
                            f"non-finite Q/band_p inside tile at {tile_origin_zyx!r}; refusing to poison the "
                            "accumulator grid"
                        )
                    sl_max = float(np.max(np.abs(q_buf)))
                    if sl_max > act_max:
                        act_max = sl_max
                q_abs_max = act_max
            else:
                q_abs_max = raw_abs_max
            k_sc = max(0, math.frexp(q_abs_max)[1] - 900) if q_abs_max > (1e290 / float(n_sub_vox)) else 0
            scale_dn = math.ldexp(1.0, -k_sc) if k_sc > 0 else 1.0
            scale_up = math.ldexp(1.0, k_sc) if k_sc > 0 else 1.0
            mixed_sign = has_nonfin_bg or (q_lo < 0.0 and q_hi > 0.0)
            track_abs = mixed_sign or (k_sc > 0)
            qc_bin = np.zeros(self.grid_shape, dtype=np.float64)
            qc_abs_bin = np.zeros(self.grid_shape, dtype=np.float64) if track_abs else None
            qc_max_bin = np.zeros(self.grid_shape, dtype=np.float64)
            qc_min_bin = np.full(self.grid_shape, np.inf, dtype=np.float64)
            qc_nz_bin = np.zeros(self.grid_shape, dtype=bool) if k_sc > 0 else None
            for rz_i, cid_z in enumerate(ids_z):
                z_a = int(starts_z[rz_i])
                z_b = int(starts_z[rz_i + 1]) if (rz_i + 1) < len(starts_z) else n_sub_z
                acc_yx = np.zeros((int(self.grid_shape[1]), int(self.grid_shape[2])), dtype=np.float64)
                acc_abs_yx = np.zeros_like(acc_yx) if track_abs else None
                acc_max_yx = np.zeros_like(acc_yx)
                acc_min_yx = np.full_like(acc_yx, np.inf)
                acc_nz_yx = np.zeros(acc_yx.shape, dtype=bool) if k_sc > 0 else None
                acc_wyx = np.zeros_like(acc_yx) if not w_f64_done else None
                for zz in range(z_a, z_b):
                    act_z = active_sub[zz]
                    if not np.any(act_z):
                        continue
                    tz_v = float(taper_z64[zz])
                    np.multiply(taper_yx64, tz_v, out=w_buf)
                    bp_z = bp_sub[zz]
                    np.add(bp_z, 0.25, out=qa_buf)
                    w_buf *= qa_buf
                    w_buf[~act_z] = 0.0
                    if acc_wyx is not None:
                        wx = np.add.reduceat(w_buf, starts_x, axis=1)
                        wyx = np.add.reduceat(wx, starts_y, axis=0)
                        acc_wyx[np.ix_(ids_y, ids_x)] += wyx
                    if need_active_scan:
                        q_slice = np.asarray(qc_raw[zz], dtype=np.float64)
                        np.copyto(q_buf, q_slice)
                        q_buf[~act_z] = 0.0
                    else:
                        np.copyto(q_buf, qc_raw[zz], casting="unsafe")
                    if acc_nz_yx is not None:
                        nz_m = act_z & (q_buf != 0.0)
                        if np.any(nz_m):
                            nz_x = np.logical_or.reduceat(nz_m, starts_x, axis=1)
                            nz_yx = np.logical_or.reduceat(nz_x, starts_y, axis=0)
                            acc_nz_yx[np.ix_(ids_y, ids_x)] |= nz_yx
                    if k_sc > 0:
                        q_buf *= scale_dn
                    with np.errstate(over="ignore", invalid="ignore"):
                        q_buf *= w_buf
                        qx = np.add.reduceat(q_buf, starts_x, axis=1)
                        qyx = np.add.reduceat(qx, starts_y, axis=0)
                        acc_yx[np.ix_(ids_y, ids_x)] += qyx
                        np.abs(q_buf, out=qa_buf)
                        if acc_abs_yx is not None:
                            qax = np.add.reduceat(qa_buf, starts_x, axis=1)
                            qayx = np.add.reduceat(qax, starts_y, axis=0)
                            acc_abs_yx[np.ix_(ids_y, ids_x)] += qayx
                        qmx = np.maximum.reduceat(qa_buf, starts_x, axis=1)
                        qmyx = np.maximum.reduceat(qmx, starts_y, axis=0)
                        np.maximum(acc_max_yx[np.ix_(ids_y, ids_x)], qmyx, out=qmyx)
                        acc_max_yx[np.ix_(ids_y, ids_x)] = qmyx
                        qa_nz = np.where(qa_buf > 0.0, qa_buf, np.inf)
                        qnx = np.minimum.reduceat(qa_nz, starts_x, axis=1)
                        qnyx = np.minimum.reduceat(qnx, starts_y, axis=0)
                        np.minimum(acc_min_yx[np.ix_(ids_y, ids_x)], qnyx, out=qnyx)
                        acc_min_yx[np.ix_(ids_y, ids_x)] = qnyx
                if k_sc > 0:
                    with np.errstate(over="ignore", invalid="ignore"):
                        acc_yx *= scale_up
                        if acc_abs_yx is not None:
                            acc_abs_yx *= scale_up
                        acc_max_yx *= scale_up
                        acc_min_yx = np.where(np.isfinite(acc_min_yx), acc_min_yx * scale_up, np.inf)
                qc_bin[int(cid_z)] = acc_yx
                if qc_abs_bin is not None and acc_abs_yx is not None:
                    qc_abs_bin[int(cid_z)] = acc_abs_yx
                qc_max_bin[int(cid_z)] = acc_max_yx
                qc_min_bin[int(cid_z)] = acc_min_yx
                if qc_nz_bin is not None and acc_nz_yx is not None:
                    qc_nz_bin[int(cid_z)] = acc_nz_yx
                if acc_wyx is not None:
                    w_bin[int(cid_z)] = acc_wyx
            w_f64_done = True
            q_bin[c] = qc_bin
            # Cell-local cancellation, dynamic-range (>2^40), underflow, or overflow recovery using
            # exact Fraction(taper*(1/4+bp))*Fraction(q) per affected cell ONLY (100% independent
            # of tile size, taper scale, channel sign mix, and any unrelated/inactive voxels).
            need_ex_cell = ~np.isfinite(qc_bin)
            if qc_abs_bin is not None:
                need_ex_cell |= (~np.isfinite(qc_abs_bin)) | (
                    (qc_abs_bin > 0.0) & (np.abs(qc_bin) <= 1e-6 * qc_abs_bin)
                )
            if qc_nz_bin is not None and qc_abs_bin is not None:
                need_ex_cell |= qc_nz_bin & ((qc_abs_bin == 0.0) | (qc_abs_bin < 1e-250 * scale_up))
            with np.errstate(over="ignore", invalid="ignore"):
                need_ex_cell |= (qc_max_bin > 0.0) & np.isfinite(qc_min_bin) & (qc_max_bin > (2.0**40) * qc_min_bin)
                need_ex_cell |= qc_max_bin > 1e12
            if has_any_bp_swallowed:
                # Preserve exact rational weight residuals (1/4 + bp) before cross-tile addition
                # whenever any active voxel in the cell has nonzero bp swallowed by 0.25 + bp.
                for cid_z_b, (za_b, zb_b) in z_run_map.items():
                    if not np.any(bp_swallowed_sub[za_b:zb_b]):
                        continue
                    for cid_y_b, (ya_b, yb_b) in y_run_map.items():
                        if not np.any(bp_swallowed_sub[za_b:zb_b, ya_b:yb_b]):
                            continue
                        for cid_x_b, (xa_b, xb_b) in x_run_map.items():
                            if np.any(bp_swallowed_sub[za_b:zb_b, ya_b:yb_b, xa_b:xb_b]):
                                need_ex_cell[cid_z_b, cid_y_b, cid_x_b] = True
            if np.any(need_ex_cell):
                ez_i, ey_i, ex_i = np.nonzero(need_ex_cell)
                for cz_v, cy_v, cx_v in zip(ez_i, ey_i, ex_i):
                    _recompute_cell_exact(c, int(cz_v), int(cy_v), int(cx_v))

        # Also recover all 5 channels of any active cell whose float64 binned tensor has near-repeated
        # top eigenvalues (mu1 ~= mu2 > mu3), so within-cell sub-ULP residuals (e.g. (2^60,2^60)+(1,0)
        # at tiny taper weights) are always preserved in exact Fraction shadows before TwoSum/finalize.
        with np.errstate(over="ignore", invalid="ignore"):
            q0_b, q1_b, q2_b, q3_b, q4_b = q_bin[0], q_bin[1], q_bin[2], q_bin[3], q_bin[4]
            q5_b = -(q0_b + q1_b)
            qm_b = np.maximum(
                np.maximum(np.maximum(np.abs(q0_b), np.abs(q1_b)), np.abs(q5_b)),
                np.maximum(np.maximum(np.abs(q2_b), np.abs(q3_b)), np.abs(q4_b)),
            )
            qm_ok = np.isfinite(qm_b) & (qm_b > 0.0) & (w_bin > 0.0)
            qm_s = np.where(qm_ok, qm_b, 1.0)
            s0 = np.where(qm_ok, q0_b / qm_s, 0.0)
            s1 = np.where(qm_ok, q1_b / qm_s, 0.0)
            s2 = np.where(qm_ok, q2_b / qm_s, 0.0)
            s3 = np.where(qm_ok, q3_b / qm_s, 0.0)
            s4 = np.where(qm_ok, q4_b / qm_s, 0.0)
            s5 = -(s0 + s1)
            p_b = 0.5 * (s0 * s0 + s1 * s1 + s5 * s5) + s2 * s2 + s3 * s3 + s4 * s4
            det_b = s0 * (s1 * s5 - s4 * s4) - s2 * (s2 * s5 - s4 * s3) + s3 * (s2 * s4 - s1 * s3)
            near_rep_b = qm_ok & (det_b <= 0.0) & ((4.0 * p_b * p_b * p_b - 27.0 * det_b * det_b) <= 1e-6 * (4.0 * p_b * p_b * p_b))
        if np.any(near_rep_b):
            nz_r, ny_r, nx_r = np.nonzero(near_rep_b)
            for cz_v, cy_v, cx_v in zip(nz_r, ny_r, nx_r):
                icz, icy, icx = int(cz_v), int(cy_v), int(cx_v)
                for c_r in range(5):
                    if (c_r, icz, icy, icx) not in tile_q_exact:
                        _recompute_cell_exact(c_r, icz, icy, icx)

        if not (np.all(np.isfinite(w_bin)) and np.all(np.isfinite(q_bin))):
            raise ValueError(
                f"non-finite Q/band_p inside tile at {tile_origin_zyx!r}; refusing to poison the "
                "accumulator grid"
            )
        new_w, next_w_exact = self._exact_add_arrays(self.w_sum, self._w_exact, w_bin, tile_w_exact)
        new_q, next_q_exact = self._exact_add_arrays(self.q_sum, self._q_exact, q_bin, tile_q_exact)
        if not (np.all(np.isfinite(new_w)) and np.all(np.isfinite(new_q))):
            raise ValueError(
                f"accumulated Q/weight overflowed float64 inside tile at {tile_origin_zyx!r}; "
                "refusing to poison the accumulator grid"
            )
        self.w_sum = new_w
        self.q_sum = new_q
        self._w_exact = next_w_exact
        self._q_exact = next_q_exact
        self.tiles_added += 1

    @staticmethod
    def _exact_add_arrays(
        base_arr: np.ndarray,
        base_exact: dict[tuple[int, ...], Fraction],
        add_arr: np.ndarray,
        add_exact: dict[tuple[int, ...], Fraction],
    ) -> tuple[np.ndarray, dict[tuple[int, ...], Fraction]]:
        """Error-free TwoSum + sparse exact Fraction shadow addition across tiles/ranks."""
        with np.errstate(over="ignore", invalid="ignore"):
            s = base_arr + add_arr
            v = s - base_arr
            err = (base_arr - (s - v)) + (add_arr - v)
        inexact_mask = (err != 0.0) | (~np.isfinite(s)) | (~np.isfinite(err))
        if not np.any(inexact_mask) and not base_exact and not add_exact:
            return s, {}
        next_exact: dict[tuple[int, ...], Fraction] = dict(base_exact)
        keys_to_update: set[tuple[int, ...]] = set(add_exact.keys())
        for key in base_exact:
            if add_arr[key] != 0.0:
                keys_to_update.add(key)
        if np.any(inexact_mask):
            for idx_t in zip(*np.nonzero(inexact_mask)):
                keys_to_update.add(tuple(int(x) for x in idx_t))
        for key in keys_to_update:
            a_fr = base_exact[key] if key in base_exact else Fraction(float(base_arr[key]))
            b_fr = add_exact[key] if key in add_exact else Fraction(float(add_arr[key]))
            tot_fr = a_fr + b_fr
            if abs(tot_fr) > _MAX_F64_FR:
                s[key] = math.copysign(math.inf, 1.0 if tot_fr > 0 else -1.0)
                next_exact.pop(key, None)
            else:
                f_tot = float(tot_fr)
                s[key] = f_tot
                if Fraction(f_tot) == tot_fr:
                    next_exact.pop(key, None)
                else:
                    next_exact[key] = tot_fr
        return s, next_exact

    def add_tiles_batch(self, tiles: Iterable[tuple[np.ndarray, np.ndarray, np.ndarray, Any]], *, margin: int = 16) -> None:
        for q, bp, fg, torigin in tiles:
            self.add_tile(q, bp, fg, torigin, margin=margin)

    def merge_from(self, other: "WSMNormalAccumulator") -> None:
        """Exact sign-invariant atomic merge of raw ``q_sum`` and ``w_sum`` from another rank."""
        if other.grid_shape != self.grid_shape:
            raise ValueError("Cannot merge WSMNormalAccumulator with mismatched grid shape")
        if not (
            np.array_equal(other.origin_zyx, self.origin_zyx)
            and np.array_equal(other.span_zyx, self.span_zyx)
            and float(self.coord_scale) == float(other.coord_scale)
        ):
            raise ValueError("Cannot merge WSMNormalAccumulator with mismatched grid geometry")
        new_q, next_q_exact = self._exact_add_arrays(self.q_sum, self._q_exact, other.q_sum, other._q_exact)
        new_w, next_w_exact = self._exact_add_arrays(self.w_sum, self._w_exact, other.w_sum, other._w_exact)
        if not (np.all(np.isfinite(new_q)) and np.all(np.isfinite(new_w))):
            raise ValueError(
                "Merging WSMNormalAccumulator overflowed float64 (non-finite q_sum/w_sum); "
                "refusing to poison accumulator state"
            )
        self.q_sum = new_q
        self.w_sum = new_w
        self._q_exact = next_q_exact
        self._w_exact = next_w_exact
        self.tiles_added += int(other.tiles_added)

    def save_raw_state_npz(self, path: str | Path) -> Path:
        """Atomically save raw ``q_sum``/``w_sum`` state for multi-GPU rank merging."""
        out = Path(path)
        if out.suffix != ".npz":
            out = out.with_name(out.name + ".npz")
        out.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_str = tempfile.mkstemp(prefix=f".{out.stem}.", suffix=".npz", dir=str(out.parent))
        tmp = Path(tmp_str)
        payload: dict[str, Any] = {
            "q_sum": self.q_sum,
            "w_sum": self.w_sum,
            "origin_zyx": self.origin_zyx,
            "span_zyx": self.span_zyx,
            "grid_shape": np.asarray(self.grid_shape, dtype=np.int64),
            "coord_scale": np.asarray([self.coord_scale], dtype=np.float64),
            "tiles_added": np.asarray([self.tiles_added], dtype=np.int64),
        }
        if self._q_exact:
            q_items = sorted(self._q_exact.items())
            payload["q_exact_keys"] = np.asarray([k for k, _ in q_items], dtype=np.int64)
            payload["q_exact_vals"] = np.asarray(
                [f"{v.numerator}/{v.denominator}".encode("ascii") for _, v in q_items]
            )
        if self._w_exact:
            w_items = sorted(self._w_exact.items())
            payload["w_exact_keys"] = np.asarray([k for k, _ in w_items], dtype=np.int64)
            payload["w_exact_vals"] = np.asarray(
                [f"{v.numerator}/{v.denominator}".encode("ascii") for _, v in w_items]
            )
        try:
            with os.fdopen(fd, "wb") as stream:
                np.savez(stream, **payload)
            os.replace(tmp, out)
        finally:
            if tmp.exists():
                tmp.unlink()
        return out

    @classmethod
    def load_raw_state_npz(cls, path: str | Path) -> "WSMNormalAccumulator":
        import numpy.lib.format as np_fmt

        with np.load(Path(path), allow_pickle=False) as zf:
            # Enforce exact-integral grid_shape AND capacity cap BEFORE decompressing/reading payloads.
            grid = _validate_grid_shape(zf["grid_shape"], name="grid_shape", check_capacity=True)
            # Peek .npy headers inside the archive before materializing q_sum/w_sum so oversized
            # or mismatched payloads never allocate gigabytes before failing validation.
            for key_h, exp_sh in (("q_sum", (5,) + grid), ("w_sum", grid)):
                mem_name = f"{key_h}.npy"
                if mem_name in zf.zip.namelist():
                    with zf.zip.open(mem_name, "r") as fp_h:
                        ver_h = np_fmt.read_magic(fp_h)
                        if ver_h == (1, 0):
                            sh_h, _, _ = np_fmt.read_array_header_1_0(fp_h)
                        elif ver_h == (2, 0):
                            sh_h, _, _ = np_fmt.read_array_header_2_0(fp_h)
                        else:
                            sh_h, _, _ = np_fmt._read_array_header(fp_h, ver_h)
                    if tuple(int(v) for v in sh_h) != exp_sh:
                        raise ValueError(f"{key_h} shape mismatch: expected {exp_sh}, got {sh_h}")
            q_raw = np.asarray(zf["q_sum"], dtype=np.float64)
            w_raw = np.asarray(zf["w_sum"], dtype=np.float64)
            if q_raw.shape != (5,) + grid:
                raise ValueError(f"q_sum shape mismatch: expected {(5,) + grid}, got {q_raw.shape}")
            if w_raw.shape != grid:
                raise ValueError(f"w_sum shape mismatch: expected {grid}, got {w_raw.shape}")
            if not (np.all(np.isfinite(q_raw)) and np.all(np.isfinite(w_raw))):
                raise ValueError("Non-finite q_sum or w_sum in raw accumulator state")
            if np.any(w_raw < 0.0):
                raise ValueError("Negative w_sum in raw accumulator state")
            zero_w = w_raw == 0.0
            if np.any(zero_w) and np.any(q_raw[:, zero_w] != 0.0):
                raise ValueError("Inconsistent raw accumulator state: nonzero q_sum in zero-weight cell")
            ta_arr = np.asarray(zf["tiles_added"]).reshape(-1)
            if ta_arr.size != 1 or ta_arr.dtype == np.bool_ or not (
                np.issubdtype(ta_arr.dtype, np.integer)
                or (math.isfinite(float(ta_arr[0])) and float(ta_arr[0]) == math.floor(float(ta_arr[0])))
            ) or int(ta_arr[0]) < 0:
                raise ValueError(f"tiles_added must be a non-negative integer, got {ta_arr!r}")
            acc = cls(
                zf["origin_zyx"],
                zf["span_zyx"],
                grid,
                coord_scale=float(np.asarray(zf["coord_scale"]).reshape(-1)[0]),
            )
            acc.q_sum[:] = q_raw
            acc.w_sum[:] = w_raw
            acc.tiles_added = int(ta_arr[0])
            def _parse_exact_keys(raw_arr: Any, ncols: int, name: str) -> np.ndarray:
                arr_k = np.asarray(raw_arr)
                if arr_k.ndim != 2 or arr_k.shape[1] != ncols or arr_k.dtype == np.bool_:
                    raise ValueError(f"Invalid {name} shape or dtype: {arr_k.shape}, {arr_k.dtype}")
                if not np.issubdtype(arr_k.dtype, np.integer):
                    if np.issubdtype(arr_k.dtype, np.floating):
                        if not (np.all(np.isfinite(arr_k)) and np.all(arr_k == np.floor(arr_k))):
                            raise ValueError(f"{name} entries must be exact integers")
                    else:
                        raise ValueError(f"{name} entries must be exact integers")
                return arr_k.astype(np.int64)

            if ("q_exact_keys" in zf.files) != ("q_exact_vals" in zf.files):
                raise ValueError("Incomplete q_exact metadata in raw accumulator state")
            if ("w_exact_keys" in zf.files) != ("w_exact_vals" in zf.files):
                raise ValueError("Incomplete w_exact metadata in raw accumulator state")
            if "w_exact_keys" in zf.files:
                wk = _parse_exact_keys(zf["w_exact_keys"], 3, "w_exact_keys")
                wv = zf["w_exact_vals"]
                if wv.shape != (wk.shape[0],):
                    raise ValueError(f"Invalid w_exact_keys/w_exact_vals shape: {wk.shape}, {wv.shape}")
                for k_row, v_raw in zip(wk.tolist(), wv.tolist()):
                    kz, ky, kx = (int(x) for x in k_row)
                    if not (0 <= kz < grid[0] and 0 <= ky < grid[1] and 0 <= kx < grid[2]):
                        raise ValueError(f"Out-of-bounds w_exact key {k_row} for grid {grid}")
                    if (kz, ky, kx) in acc._w_exact:
                        raise ValueError(f"Duplicate w_exact key {k_row}")
                    vs = v_raw.decode("ascii") if isinstance(v_raw, (bytes, bytearray)) else str(v_raw)
                    val_fr = Fraction(vs)
                    if val_fr < 0 or abs(val_fr) > _MAX_F64_FR:
                        raise ValueError("Invalid w_exact value in raw accumulator state")
                    if float(val_fr) != float(w_raw[kz, ky, kx]):
                        raise ValueError(
                            f"Inconsistent raw accumulator state: w_exact[{k_row}]={float(val_fr)!r} "
                            f"does not match w_sum={float(w_raw[kz, ky, kx])!r}"
                        )
                    acc._w_exact[(kz, ky, kx)] = val_fr
            if "q_exact_keys" in zf.files:
                qk = _parse_exact_keys(zf["q_exact_keys"], 4, "q_exact_keys")
                qv = zf["q_exact_vals"]
                if qv.shape != (qk.shape[0],):
                    raise ValueError(f"Invalid q_exact_keys/q_exact_vals shape: {qk.shape}, {qv.shape}")
                for k_row, v_raw in zip(qk.tolist(), qv.tolist()):
                    kc, kz, ky, kx = (int(x) for x in k_row)
                    if not (0 <= kc < 5 and 0 <= kz < grid[0] and 0 <= ky < grid[1] and 0 <= kx < grid[2]):
                        raise ValueError(f"Out-of-bounds q_exact key {k_row} for grid {grid}")
                    if (kc, kz, ky, kx) in acc._q_exact:
                        raise ValueError(f"Duplicate q_exact key {k_row}")
                    vs = v_raw.decode("ascii") if isinstance(v_raw, (bytes, bytearray)) else str(v_raw)
                    val_fr = Fraction(vs)
                    if abs(val_fr) > _MAX_F64_FR:
                        raise ValueError("Out-of-range q_exact value in raw accumulator state")
                    if float(val_fr) != float(q_raw[kc, kz, ky, kx]):
                        raise ValueError(
                            f"Inconsistent raw accumulator state: q_exact[{k_row}]={float(val_fr)!r} "
                            f"does not match q_sum={float(q_raw[kc, kz, ky, kx])!r}"
                        )
                    w_eff = acc._w_exact.get((kz, ky, kx), Fraction(float(w_raw[kz, ky, kx])))
                    if w_eff == 0 and val_fr != 0:
                        raise ValueError("Inconsistent raw accumulator state: nonzero q_exact in zero-weight cell")
                    acc._q_exact[(kc, kz, ky, kx)] = val_fr
            for (kz, ky, kx), w_val in acc._w_exact.items():
                if w_val == 0 and np.any(q_raw[:, kz, ky, kx] != 0.0):
                    raise ValueError("Inconsistent raw accumulator state: nonzero q_sum with zero w_exact")
        return acc

    # -- output -----------------------------------------------------------
    def finalize(self) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(nrm_zyx, coh)`` as float32 arrays matching ``solve_winding_field_v4``."""

        pos = np.isfinite(self.w_sum) & (self.w_sum > 0.0)
        nrm, coh = eigendecomp_q_3x3_numpy(self.q_sum, weights=self.w_sum)
        nrm = np.asarray(nrm, dtype=np.float32)
        coh = np.asarray(coh, dtype=np.float32)
        if self._q_exact or self._w_exact:
            exact_cells: set[tuple[int, int, int]] = set(self._w_exact.keys())
            for _, cz, cy, cx in self._q_exact.keys():
                exact_cells.add((cz, cy, cx))
            for cz, cy, cx in exact_cells:
                w_fr = self._w_exact.get((cz, cy, cx), Fraction(float(self.w_sum[cz, cy, cx])))
                if w_fr <= 0:
                    pos[cz, cy, cx] = False
                    continue
                pos[cz, cy, cx] = True
                qf = [
                    self._q_exact.get((c, cz, cy, cx), Fraction(float(self.q_sum[c, cz, cy, cx])))
                    for c in range(5)
                ]
                Q00, Q11, Q01, Q02, Q12 = qf
                Q22 = -(Q00 + Q11)
                p_fr = (Q00 * Q00 + Q11 * Q11 + Q22 * Q22) / 2 + Q01 * Q01 + Q02 * Q02 + Q12 * Q12
                if p_fr == 0:
                    nrm[cz, cy, cx] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
                    coh[cz, cy, cx] = 0.0
                    continue
                q_det = (
                    Q00 * (Q11 * Q22 - Q12 * Q12)
                    - Q01 * (Q01 * Q22 - Q12 * Q02)
                    + Q02 * (Q01 * Q12 - Q11 * Q02)
                )
                # Whenever mu1 ~= mu2 > mu3 (near-repeated top eigenvalue where float64 q_sum
                # rounding can swallow exact sub-ULP gaps like Qzz=2^60+1 vs Qyy=2^60), recover
                # exact principal eigenvector & coherence directly from exact Fraction shadows.
                disc_fr = 4 * p_fr * p_fr * p_fr - 27 * q_det * q_det
                if q_det <= 0 and disc_fr * 1_000_000 <= 4 * p_fr * p_fr * p_fr:
                    # Scale exact Q to O(1) float64 for initial v3 guess in _exact_near_repeated_q_eigen.
                    m_fr = max(abs(Q00), abs(Q11), abs(Q22), abs(Q01), abs(Q02), abs(Q12))
                    s00, s11, s22 = float(Q00 / m_fr), float(Q11 / m_fr), float(Q22 / m_fr)
                    s01, s02, s12 = float(Q01 / m_fr), float(Q02 / m_fr), float(Q12 / m_fr)
                    p2_s = (s00 * s00 + s11 * s11 + s22 * s22) * 0.5 + s01 * s01 + s02 * s02 + s12 * s12
                    p_s = math.sqrt(p2_s / 3.0)
                    b00, b11, b22 = s00 / p_s, s11 / p_s, s22 / p_s
                    b01, b02, b12 = s01 / p_s, s02 / p_s, s12 / p_s
                    det_b = (
                        b00 * (b11 * b22 - b12 * b12)
                        - b01 * (b01 * b22 - b12 * b02)
                        + b02 * (b01 * b12 - b11 * b02)
                    )
                    r_b = max(-1.0, min(1.0, 0.5 * det_b))
                    phi_b = math.acos(r_b) / 3.0
                    lam3_b = 2.0 * math.cos(phi_b + (2.0 * math.pi / 3.0))
                    v1_ex, coh_ex = _exact_near_repeated_q_eigen(
                        Q00, Q11, Q01, Q02, Q12, b00, b11, b22, b01, b02, b12, lam3_b, weight=w_fr
                    )
                    nrm[cz, cy, cx] = np.asarray(v1_ex, dtype=np.float32)
                    coh[cz, cy, cx] = np.float32(coh_ex)
        empty = ~pos
        if np.any(empty):
            nrm[empty] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
            coh[empty] = 0.0
        coh = np.clip(coh, 0.0, 1.0)
        return nrm, coh

    def save_npz(self, path: str | Path) -> Path:
        """Atomically write the accumulator grid in the ``compute_structure_tensor_cell_centers`` schema."""

        nrm, coh = self.finalize()
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        # Use O_CREAT|O_EXCL temporary file so pre-existing symlinks cannot be truncated.
        fd, tmp_str = tempfile.mkstemp(prefix=f".{out.stem}.", suffix=".npz", dir=str(out.parent))
        tmp = Path(tmp_str)
        try:
            with os.fdopen(fd, "wb") as stream:
                np.savez_compressed(
                    stream,
                    nrm=nrm,
                    coh=coh,
                    origin_zyx=self.origin_zyx,
                    span_zyx=self.span_zyx,
                    grid_shape=np.asarray(self.grid_shape, dtype=np.int64),
                    cache_version=np.asarray([WSM_NORMALS_VERSION], dtype=np.int64),
                    tiles_added=np.asarray([self.tiles_added], dtype=np.int64),
                    w_sum=self.w_sum.astype(np.float32),
                )
            os.replace(tmp, out)
        finally:
            if tmp.exists():
                tmp.unlink()
        return out


def load_wsm_normals_npz(path: str | Path) -> dict[str, Any]:
    """Load an accumulator ``.npz`` (or any ``nrm``/``coh``/``origin``/``span`` cache)."""

    with np.load(Path(path), allow_pickle=False) as zf:
        nrm = np.asarray(zf["nrm"], dtype=np.float32)
        coh = np.asarray(zf["coh"], dtype=np.float32)
        origin = np.asarray(zf["origin_zyx"], dtype=np.float64).reshape(3)
        span = np.asarray(zf["span_zyx"], dtype=np.float64).reshape(3)
        grid = _validate_grid_shape(
            zf["grid_shape"] if "grid_shape" in zf.files else coh.shape,
            name="grid_shape",
            check_capacity=False,
        )
        version = int(np.asarray(zf["cache_version"]).reshape(-1)[0]) if "cache_version" in zf.files else 0
        tiles = int(np.asarray(zf["tiles_added"]).reshape(-1)[0]) if "tiles_added" in zf.files else -1
    if nrm.shape != grid + (3,):
        raise ValueError(f"nrm must have shape {grid + (3,)}, got {nrm.shape}")
    if coh.shape != grid:
        raise ValueError(f"coh must have shape {grid}, got {coh.shape}")
    return {
        "nrm": nrm,
        "coh": coh,
        "origin_zyx": origin,
        "span_zyx": span,
        "grid_shape": grid,
        "cache_version": version,
        "tiles_added": tiles,
    }


# ---------------------------------------------------------------------------
# End-to-end tiled Zarr driver
# ---------------------------------------------------------------------------


class _CT3DView:
    """3D spatial view over a 3D or 4D-with-unique-singleton-channel CT array."""

    def __init__(self, arr: Any, channel_axis: int | None) -> None:
        self._arr = arr
        self._channel_axis = channel_axis
        raw_shape = tuple(int(v) for v in arr.shape)
        if channel_axis is None:
            self.shape = raw_shape
        else:
            self.shape = tuple(s for i, s in enumerate(raw_shape) if i != channel_axis)

    def __getitem__(self, sl: tuple[slice, slice, slice]) -> np.ndarray:
        if self._channel_axis is None:
            return np.asarray(self._arr[sl])
        idx: list[Any] = list(sl)
        idx.insert(self._channel_axis, 0)
        return np.asarray(self._arr[tuple(idx)])


def _open_ct_volume(zarr_path: str | Path) -> _CT3DView:
    import zarr

    node = zarr.open(str(zarr_path), mode="r")
    arr = node
    if not hasattr(node, "shape"):
        keys = [str(k) for k in getattr(node, "array_keys", lambda: [])()]
        if not keys:
            raise ValueError(f"No arrays found inside CT Zarr group: {zarr_path}")
        arr = node[sorted(keys)[0]]
    shape = tuple(int(v) for v in arr.shape)
    if len(shape) == 3:
        return _CT3DView(arr, None)
    if len(shape) == 4:
        singleton_axes = [i for i, s in enumerate(shape) if s == 1]
        if len(singleton_axes) != 1 or singleton_axes[0] not in (0, 3):
            raise ValueError(
                f"4D CT Zarr array must have a unique singleton channel axis at dim 0 or 3, "
                f"got shape {shape} at {zarr_path}"
            )
        return _CT3DView(arr, singleton_axes[0])
    raise ValueError(f"CT Zarr array must be 3D or 4D-with-singleton channel, got {shape} at {zarr_path}")


def _read_ct_tile(arr: Any, z0: int, y0: int, x0: int, size: int) -> tuple[np.ndarray, bool]:
    """Read one (possibly out-of-bounds / clipped) tile with zero-padding; returns ``(cube, clipped)``."""

    if not isinstance(arr, _CT3DView):
        raw_shape = tuple(int(v) for v in arr.shape)
        if len(raw_shape) == 4:
            s_axes = [i for i, s in enumerate(raw_shape) if s == 1]
            if len(s_axes) != 1 or s_axes[0] not in (0, 3):
                raise ValueError(f"Ambiguous 4D CT array shape {raw_shape}")
            arr = _CT3DView(arr, s_axes[0])
        elif len(raw_shape) == 3:
            arr = _CT3DView(arr, None)
        else:
            raise ValueError(f"Expected 3D or 4D CT array, got shape {raw_shape}")

    shape = arr.shape
    starts = (int(z0), int(y0), int(x0))
    cube = np.zeros((size, size, size), dtype=np.float32)
    src_slices: list[slice] = []
    dst_slices: list[slice] = []
    clipped = False
    for a in range(3):
        s_lo = max(0, starts[a])
        s_hi = min(shape[a], starts[a] + size)
        if s_lo != starts[a] or s_hi != starts[a] + size:
            clipped = True
        if s_hi <= s_lo:
            return cube, True
        d_lo = s_lo - starts[a]
        d_hi = d_lo + (s_hi - s_lo)
        src_slices.append(slice(s_lo, s_hi))
        dst_slices.append(slice(d_lo, d_hi))
    raw = np.asarray(arr[tuple(src_slices)], dtype=np.float32)
    cube[tuple(dst_slices)] = raw
    return cube, clipped


def run_wsm_v3_bridge_on_zarr(
    zarr_path: str | Path,
    model: WSMv3Model,
    bbox_zyx: Sequence[int] | np.ndarray,
    umbilicus_fn: Callable[[Any], np.ndarray],
    *,
    tile_size: int = 192,
    stride: int = 144,
    batch_size: int = 2,
    min_fg_frac: float = 0.02,
    cfg: WSMRayConfig | None = None,
    device: str | torch.device = "auto",
    use_bf16: bool = True,
    normal_margin: int | None = None,
    normal_grid_shape: Sequence[int] | None = None,
    normal_spacing: float | None = None,
    normal_origin_zyx: Sequence[float] | np.ndarray | None = None,
    normal_span_zyx: Sequence[float] | np.ndarray | None = None,
    rank: int = 0,
    world_size: int = 1,
    accumulator: WSMNormalAccumulator | None = None,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[WindingStoreData, np.ndarray, np.ndarray, dict[str, Any]]:
    """Run WSM v3 over a CT Zarr bbox and return ``(store, wsm_nrm, wsm_coh, stats)``.

    ``bbox_zyx`` is ``(z0, z1, y0, y1, x0, x1)`` in the *source* array's voxel units.  Ray origins
    and steps are emitted in ``cfg.coord_scale`` target units; normal accumulation happens in the
    same target units.  Tiles are assigned ``tile_index % world_size == rank`` so independent
    ranks cover disjoint tiles and :func:`merge_winding_stores` /
    :meth:`WSMNormalAccumulator.add_tile` merge cleanly afterwards.
    """

    if not (isinstance(bbox_zyx, (list, tuple, np.ndarray)) and len(bbox_zyx) == 6):
        raise ValueError(f"bbox_zyx must be (z0, z1, y0, y1, x0, x1), got {bbox_zyx!r}")
    z0, z1, y0, y1, x0, x1 = (int(v) for v in bbox_zyx)
    if z1 <= z0 or y1 <= y0 or x1 <= x0:
        raise ValueError(f"bbox_zyx must have positive extent, got {bbox_zyx!r}")
    size = int(tile_size)
    step_tile = int(stride)
    if size <= 2:
        raise ValueError(f"tile_size must be > 2, got {tile_size!r}")
    if isinstance(model, WSMv3Model):
        req_div = math.lcm(8, int(model.heads["phasor"].grid))
        if size < req_div or (size % req_div) != 0:
            raise ValueError(
                f"tile_size={size} is incompatible with WSMv3Model "
                f"(must be >= {req_div} and divisible by lcm(8, {model.heads['phasor'].grid})={req_div})"
            )
    if not (0 < step_tile <= size):
        raise ValueError(f"stride must lie in (0, tile_size], got {stride!r}")
    if int(batch_size) < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size!r}")
    if not (0.0 <= float(min_fg_frac) <= 1.0):
        raise ValueError(f"min_fg_frac must lie in [0, 1], got {min_fg_frac!r}")
    ws = int(world_size)
    rk = int(rank)
    if ws < 1:
        raise ValueError(f"world_size must be >= 1, got {world_size!r}")
    if not (0 <= rk < ws):
        raise ValueError(f"rank must lie in [0, world_size), got rank={rank}, world_size={world_size}")
    cfg = cfg or WSMRayConfig()
    scale = float(cfg.coord_scale)
    dev = _resolve_model_device(model, device)
    eff_normal_margin = int(cfg.margin) if normal_margin is None else int(normal_margin)
    if eff_normal_margin < 0:
        raise ValueError(f"normal_margin must be >= 0, got {normal_margin!r}")

    arr = _open_ct_volume(zarr_path)
    # Include leading margin context covering BOTH ray and normal margins, and require stride
    # <= usable interior width so no interior slab of bbox_zyx is silently dropped.
    m_pad = max(int(cfg.margin), eff_normal_margin)
    usable = size - 2 * m_pad
    if usable <= 0:
        raise ValueError(
            f"tile_size={size} is too small for max(cfg.margin={cfg.margin}, normal_margin={eff_normal_margin})={m_pad}"
        )
    if step_tile > usable:
        raise ValueError(
            f"stride={step_tile} exceeds usable interior width {usable} "
            f"(tile_size={size} - 2 * margin={m_pad}); reduce stride for gap-free coverage"
        )

    # Validate scaled bbox geometry, aggregate grid byte budget, AND total tile count BEFORE
    # allocating accumulator storage or enumerating tile_origins.
    _MAX_TILES_ENUM = 10_000_000

    def _tile_axis_count(lo: int, hi: int) -> int:
        start = lo - m_pad
        stop = max(start + 1, hi - m_pad)
        n_base = (stop - start + step_tile - 1) // step_tile
        last_pt = start + (n_base - 1) * step_tile
        if last_pt + size - m_pad < hi and (hi - size + m_pad) > last_pt:
            n_base += 1
        return int(n_base)

    n_tz = _tile_axis_count(z0, z1)
    n_ty = _tile_axis_count(y0, y1)
    n_tx = _tile_axis_count(x0, x1)
    if n_tz * n_ty * n_tx > _MAX_TILES_ENUM:
        raise ValueError(
            f"bbox_zyx={bbox_zyx!r} with stride={step_tile} requires {n_tz * n_ty * n_tx} tiles, "
            f"exceeding the maximum enumerable tile count ({_MAX_TILES_ENUM})"
        )

    if normal_grid_shape is not None:
        validated_ngs: tuple[int, int, int] | None = _validate_grid_shape(
            normal_grid_shape, name="normal_grid_shape", check_capacity=True
        )
    else:
        validated_ngs = None

    if accumulator is not None:
        if float(accumulator.coord_scale) != scale:
            raise ValueError(
                f"Supplied accumulator.coord_scale={accumulator.coord_scale} does not match "
                f"cfg.coord_scale={scale}"
            )
        if validated_ngs is not None and validated_ngs != accumulator.grid_shape:
            raise ValueError(
                f"Supplied normal_grid_shape={validated_ngs} does not match "
                f"accumulator.grid_shape={accumulator.grid_shape}"
            )
        accum = accumulator
    else:
        sc_fr_b = Fraction(float(scale))
        if normal_origin_zyx is not None:
            b_origin = np.asarray(normal_origin_zyx, dtype=np.float64).reshape(3)
        else:
            b_origin = np.empty(3, dtype=np.float64)
            for ax_b, lo_b in enumerate((z0, y0, x0)):
                lo_fr = int(lo_b) * sc_fr_b
                if abs(lo_fr) > _MAX_F64_FR:
                    raise ValueError(
                        f"Scaled bbox origin ({lo_b} * {scale}) exceeds float64 range; "
                        "pass a representable coord_scale or explicit normal_origin_zyx"
                    )
                f_lo = float(lo_fr)
                b_origin[ax_b] = math.nextafter(f_lo, -math.inf) if (scale != 1.0 and Fraction(f_lo) > lo_fr) else f_lo
        if normal_span_zyx is not None:
            b_span = np.asarray(normal_span_zyx, dtype=np.float64).reshape(3)
        else:
            b_span = np.empty(3, dtype=np.float64)
            for ax_b, (lo_b, hi_b) in enumerate(((z0, z1), (y0, y1), (x0, x1))):
                hi_fr = int(hi_b) * sc_fr_b
                req_fr = hi_fr - Fraction(float(b_origin[ax_b]))
                if req_fr <= 0 or req_fr > _MAX_F64_FR:
                    raise ValueError(
                        f"Scaled bbox span ([{lo_b}, {hi_b}] * {scale}) is not representable as a "
                        "positive finite float64; pass a representable coord_scale or explicit normal_span_zyx"
                    )
                f_sp = float(req_fr)
                if Fraction(float(b_origin[ax_b])) + Fraction(f_sp) < hi_fr:
                    f_sp = math.nextafter(f_sp, math.inf)
                if not math.isfinite(f_sp) or f_sp <= 0.0:
                    raise ValueError(f"Scaled bbox span overflowed float64 on axis {ax_b} for coord_scale={scale}")
                b_span[ax_b] = f_sp
        if validated_ngs is not None:
            grid = validated_ngs
        else:
            with np.errstate(over="ignore", invalid="ignore"):
                spacing = float(normal_spacing) if normal_spacing is not None else (32.0 * scale)
            if not math.isfinite(spacing) or spacing <= 0.0:
                raise ValueError(f"normal_spacing must be a positive finite float, got {spacing!r}")
            grid_dims: list[int] = []
            for ax_g, s in enumerate(b_span):
                with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                    n_cells_f = float(s) / spacing
                if not math.isfinite(n_cells_f) or n_cells_f > float(1 << 24):
                    raise ValueError(
                        f"normal_spacing={spacing!r} produces non-representable grid dimension on axis {ax_g} "
                        f"for span={float(s)!r}"
                    )
                grid_dims.append(int(max(math.floor(n_cells_f), 2)) + 1)
            grid = tuple(grid_dims)
        total_grid_cells = grid[0] * grid[1] * grid[2]
        if total_grid_cells > _MAX_ACCUM_CELLS:
            raise ValueError(
                f"normal_spacing={normal_spacing!r} / grid_shape={grid} requires {total_grid_cells} cells "
                f"({total_grid_cells * 48 / (1024**3):.2f} GiB), exceeding accumulator capacity ({_MAX_ACCUM_CELLS})"
            )
        accum = WSMNormalAccumulator(b_origin, b_span, grid, coord_scale=float(cfg.coord_scale))

    def _tile_starts(lo: int, hi: int) -> list[int]:
        start = lo - m_pad
        stop = max(start + 1, hi - m_pad)
        pts = list(range(start, stop, step_tile))
        if pts[-1] + size - m_pad < hi:
            tail = hi - size + m_pad
            if tail > pts[-1]:
                pts.append(tail)
        return pts

    tile_origins: list[tuple[int, int, int]] = [
        (tz, ty, tx)
        for tz in _tile_starts(z0, z1)
        for ty in _tile_starts(y0, y1)
        for tx in _tile_starts(x0, x1)
    ]
    my_tiles = [t for i, t in enumerate(tile_origins) if i % ws == rk]

    batch_n = int(batch_size)
    n_batches = 0
    n_used = 0
    n_skipped = 0
    n_clipped = 0
    stores: list[WindingStoreData] = []
    pending: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    def _flush() -> None:
        nonlocal n_batches, n_used, n_skipped
        if not pending:
            return
        stack = np.stack([p[0] for p in pending], axis=0)
        out = predict_wsm_v3_tile(model, stack, dev, use_bf16=use_bf16)
        n_batches += 1
        for b, (_, fg, shipped_origin) in enumerate(pending):
            tile_phi = out["phi_192"][b]
            tile_q = out["Q"][b]
            tile_bp = out["band_p"][b]
            if bool(np.any(fg)):
                stores.append(
                    extract_rays_from_tile(tile_phi, tile_bp, tile_q, fg, shipped_origin, umbilicus_fn, cfg)
                )
                n_used += 1
            else:
                n_skipped += 1
            accum.add_tile(tile_q, tile_bp, fg, shipped_origin, margin=eff_normal_margin)
        pending.clear()

    for to in my_tiles:
        cube, clipped = _read_ct_tile(arr, to[0], to[1], to[2], size)
        n_clipped += int(clipped)
        # Restrict foreground ownership strictly to the requested bbox_zyx so no out-of-bbox rays
        # or normals are emitted from overhanging border tiles.
        vz = (to[0] + np.arange(size))
        vy = (to[1] + np.arange(size))
        vx = (to[2] + np.arange(size))
        in_bbox = (
            ((vz >= z0) & (vz < z1))[:, None, None]
            & ((vy >= y0) & (vy < y1))[None, :, None]
            & ((vx >= x0) & (vx < x1))[None, None, :]
        )
        fg = (cube > 0.0) & in_bbox
        # Measure foreground occupancy over the tile's in-bbox intersection rather than the full
        # padded cube so valid border/corner overhang tiles are never silently dropped.
        n_in_bbox = int(np.count_nonzero(in_bbox))
        if n_in_bbox == 0 or (float(np.count_nonzero(fg)) / float(n_in_bbox)) < float(min_fg_frac):
            n_skipped += 1
            continue
        # ``extract_rays_from_tile`` applies ``cfg.margin`` itself, so the whole tile is shipped.
        pending.append((cube, fg, np.array(to, dtype=np.float64)))
        if len(pending) >= batch_n:
            _flush()
            if progress_cb is not None:
                progress_cb(
                    {
                        "done_tiles": n_used + n_skipped,
                        "total_tiles": len(my_tiles),
                        "rank": rk,
                        "world_size": ws,
                    }
                )
    _flush()

    store = merge_winding_stores(stores)
    nrm, coh = accum.finalize()
    stats: dict[str, Any] = {
        "source": "wsm_v3_bridge",
        "zarr_path": str(zarr_path),
        "bbox_zyx": [z0, z1, y0, y1, x0, x1],
        "tile_size": size,
        "stride": step_tile,
        "batch_size": batch_n,
        "min_fg_frac": float(min_fg_frac),
        "coord_scale": scale,
        "rank": rk,
        "world_size": ws,
        "num_tiles_total": int(len(tile_origins)),
        "num_tiles_this_rank": int(len(my_tiles)),
        "num_tiles_used": int(n_used),
        "num_tiles_skipped": int(n_skipped),
        "num_tiles_clipped": int(n_clipped),
        "num_inference_batches": int(n_batches),
        "device": str(dev),
        "use_bf16": bool(use_bf16 and dev.type == "cuda"),
        "num_rays": int(store.num_rays),
        "num_crossings": int(store.num_crossings),
        "normals_origin_zyx": [float(v) for v in accum.origin_zyx],
        "normals_span_zyx": [float(v) for v in accum.span_zyx],
        "normals_grid_shape": [int(v) for v in accum.grid_shape],
        "normals_tiles_added": int(accum.tiles_added),
        "normals_coherence_mean": float(np.mean(coh[coh > 0.0])) if np.any(coh > 0.0) else 0.0,
    }
    return store, nrm, coh, stats


def solve_winding_field_from_wsm(
    store: WindingStoreData,
    umbilicus_fn: Callable[[Any], np.ndarray],
    wsm_nrm: np.ndarray,
    wsm_coh: np.ndarray,
    origin_zyx: Sequence[float] | np.ndarray,
    span_zyx: Sequence[float] | np.ndarray,
    *,
    cfg: FieldConfig | None = None,
    v4_cfg: AnisoV4Config | None = None,
    beta_sheet: float = 25.0,
    lam_sina: float = 1.0,
    device: str = "auto",
    force_aniso_cg: bool = True,
    stage1_solver: str | None = None,
) -> FieldSolveResult:
    """Solve a global 3D winding field from WSM v3 rays + neural ``Q`` normals.

    Defaults to the low-threshold directional least-squares ``Aniso-CG`` Stage-1 gate
    (``rho_col_threshold = 1e-6``) by default even when a custom ``v4_cfg`` is provided
    (set ``force_aniso_cg=False`` to keep ``v4_cfg.rho_col_threshold``), avoiding the
    ``cos^2(alpha)`` gradient underestimation of ``sum(u_v) / sum(d_v)`` on
    multi-directional oblique WSM v3 cone rays.

    ``stage1_solver`` explicitly selects the Stage-1 gate: ``"aniso_cg"`` forces
    Aniso-CG even if no cell has enough rays to estimate collinearity,
    ``"poisson"`` forces a threshold of ``1.0``, ``"auto"`` keeps
    ``v4_cfg.rho_col_threshold`` (default ``0.99``), and ``None`` preserves the legacy
    ``force_aniso_cg`` behavior.
    """
    solver_key: str | None = None
    if stage1_solver is not None:
        solver_key = str(stage1_solver).strip().lower()
        if solver_key not in ("aniso_cg", "poisson", "auto"):
            raise ValueError(
                f"stage1_solver must be None, 'aniso_cg', 'poisson', or 'auto', got {stage1_solver!r}"
            )
    if v4_cfg is None:
        if solver_key == "aniso_cg":
            rho_thresh = 1e-6
        elif solver_key == "poisson":
            rho_thresh = 1.0
        elif solver_key == "auto":
            rho_thresh = 0.99
        else:
            rho_thresh = 1e-6 if force_aniso_cg else 0.99
        resolved_v4 = AnisoV4Config(
            lam_sina=float(lam_sina),
            beta_rank1=float(beta_sheet),
            rho_col_threshold=rho_thresh,
            device=device,
        )
    else:
        if solver_key == "aniso_cg":
            resolved_v4 = replace(v4_cfg, rho_col_threshold=1e-6)
        elif solver_key == "poisson":
            resolved_v4 = replace(v4_cfg, rho_col_threshold=1.0)
        elif solver_key == "auto":
            resolved_v4 = v4_cfg
        else:
            resolved_v4 = replace(v4_cfg, rho_col_threshold=1e-6) if force_aniso_cg else v4_cfg
    res = solve_winding_field_v4(
        store,
        umbilicus_fn,
        st_nrm=wsm_nrm,
        st_coh=wsm_coh,
        st_origin_zyx=np.asarray(origin_zyx, dtype=np.float64).reshape(3),
        st_span_zyx=np.asarray(span_zyx, dtype=np.float64).reshape(3),
        cfg=cfg,
        v4_cfg=resolved_v4,
        force_aniso_cg=solver_key == "aniso_cg",
    )
    res.stats["wsm_bridge"] = True
    res.stats["resolved_stage1_solver"] = (
        "aniso_cg" if str(res.stats.get("rank1_gate")) == "aniso_cg" else "poisson"
    )
    res.stats["resolved_beta_rank1"] = float(resolved_v4.beta_rank1)
    res.stats["resolved_lam_sina"] = float(resolved_v4.lam_sina)
    res.stats["resolved_eps_fill_mode"] = str(resolved_v4.eps_fill_mode)
    return res
