"""Offline CPU-only tests for the strictly additive WSM v3 -> WindSync v4 bridge.

Every test here runs without a CT volume, a Zarr store, or the ``winding_surface_model_v3.pt``
checkpoint: synthetic phase/band/normal tiles stand in for the Atlas v14 outputs, and the
``WSMv3Model`` contract is checked through its frozen state-dict fingerprint.
"""
from __future__ import annotations

import dataclasses
import hashlib
import os

import numpy as np
import pytest
import torch

from vesuvius_windsync.aniso_v4 import AnisoV4Config, measure_ray_collinearity, solve_winding_field_v4
from vesuvius_windsync.field import _extract_ray_intervals
from vesuvius_windsync.io import load_winding_store, save_winding_store
from vesuvius_windsync.wsm_bridge import (
    WSMNormalAccumulator,
    WSMRayConfig,
    WSMv3Model,
    eigendecomp_q_3x3_numpy,
    eigendecomp_q_3x3_torch,
    extract_rays_from_tile,
    load_wsm_normals_npz,
    load_wsm_v3,
    merge_winding_stores,
    normalize_zscore_nonzero,
    orient_tile_phase_outward,
    predict_wsm_v3_tile,
    run_wsm_v3_bridge_on_zarr,
    solve_winding_field_from_wsm,
)

# SHA-256 over the sorted ``key:shape`` lines of the Atlas v14 ``ema_model`` state dict as produced
# by the reference implementation (``hololock_wsm_v3_model.py``, 324 tensors).
_FROZEN_STATE_DICT_DIGEST = "3243a031d4f1c274ea3c86e00fce6c65b9b4fe03e1e4cb0441b0f1f829750c68"
_FROZEN_TENSOR_COUNT = 324
_FROZEN_PARAM_COUNT = 73_772_595


# ---------------------------------------------------------------------------
# Synthetic field helpers
# ---------------------------------------------------------------------------


def _q_from_normals(normals: np.ndarray) -> np.ndarray:
    """Pack ``n n^T - I/3`` for ``(..., 3)`` unit normals into the 5-channel ``Q`` layout."""

    n = np.asarray(normals, dtype=np.float64)
    q = n[..., :, None] * n[..., None, :] - np.eye(3) / 3.0
    return np.stack(
        [q[..., 0, 0], q[..., 1, 1], q[..., 0, 1], q[..., 0, 2], q[..., 1, 2]], axis=0
    ).astype(np.float32)


def _umbilicus(cy: float, cx: float):
    def fn(z: np.ndarray | float) -> np.ndarray:
        zz = np.atleast_1d(np.asarray(z, dtype=np.float64))
        return np.stack([np.full(zz.shape, cy), np.full(zz.shape, cx)], axis=1)

    return fn


def _spiral_tile(
    size: int,
    origin: tuple[int, int, int],
    centre_yx: tuple[float, float],
    s_theta: float,
    *,
    dr: float = 8.0,
    c_t: float = 0.0,
    sign_flip: float = 1.0,
    axial: float = 0.0,
    ellipse: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(phi, band_p)`` of an (optionally elliptical) Archimedean scroll tile.

    Local azimuth is unwrapped relative to the tile centre so no artificial branch-cut
    discontinuity slices through the interior of a tile (matching real WSM v3 tiles).
    """

    zz, yy, xx = np.meshgrid(
        np.arange(size), np.arange(size), np.arange(size), indexing="ij"
    )
    cy, cx = centre_yx
    z_global = zz + origin[0]
    dy = yy + origin[1] - cy
    dx = (xx + origin[2] - cx) * ellipse
    r = np.hypot(dy, dx) + 1e-6
    theta = np.arctan2(dy, dx)
    dy0 = (size / 2.0) + origin[1] - cy
    dx0 = ((size / 2.0) + origin[2] - cx) * ellipse
    if abs(dy0) + abs(dx0) > 1e-3:
        th0 = float(np.arctan2(dy0, dx0))
        theta_local = th0 + np.arctan2(np.sin(theta - th0), np.cos(theta - th0))
    else:
        theta_local = theta
    phi = sign_flip * (
        r / dr + s_theta * theta_local / (2.0 * np.pi) + c_t + axial * z_global
    )
    band = np.exp(-10.0 * np.sin(np.pi * phi) ** 2).astype(np.float32)
    return phi.astype(np.float32), band


def _tile_normals(phi: np.ndarray) -> np.ndarray:
    """Unit sheet normals from the numerical gradient of a phase volume."""

    gy, gx = np.gradient(phi.astype(np.float64), axis=(1, 2))
    gz = np.zeros_like(gy)
    n = np.stack([gz, gy, gx], axis=-1)
    return (n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12)).astype(np.float32)


def _state_dict_digest(state: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for key in sorted(state):
        digest.update(f"{key}:{tuple(state[key].shape)}\n".encode())
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# 1. Closed-form Cardano eigendecomposition
# ---------------------------------------------------------------------------


def test_eigendecomp_q_3x3_exact_recovery() -> None:
    normals = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 1.0] / np.sqrt(3.0),
            [1.0, -2.0, 3.0] / np.sqrt(14.0),
            [-1.0, 2.0, -3.0] / np.sqrt(14.0),
            [0.0, 0.0, -1.0],
        ]
    )
    q = _q_from_normals(normals).astype(np.float64)

    n_hat, aniso = eigendecomp_q_3x3_numpy(q)
    assert n_hat.shape == normals.shape
    assert np.allclose(aniso, 1.0, atol=1e-5)
    dots = np.abs(np.sum(n_hat * normals, axis=-1))
    assert np.all(dots > 0.999999), dots

    # Every returned vector is a genuine eigenvector of the 3x3 tensor for the top eigenvalue.
    mats = np.zeros(normals.shape[:1] + (3, 3))
    mats[:, 0, 0] = q[0]
    mats[:, 1, 1] = q[1]
    mats[:, 0, 1] = mats[:, 1, 0] = q[2]
    mats[:, 0, 2] = mats[:, 2, 0] = q[3]
    mats[:, 1, 2] = mats[:, 2, 1] = q[4]
    mats[:, 2, 2] = -(q[0] + q[1])
    residual = np.einsum("nij,nj->ni", mats, n_hat) - (2.0 / 3.0) * n_hat
    assert np.max(np.abs(residual)) < 1e-6

    n_hat_t, aniso_t = eigendecomp_q_3x3_torch(torch.from_numpy(q).unsqueeze(0))
    assert tuple(n_hat_t.shape) == (1, 3, len(normals))
    assert torch.allclose(aniso_t, torch.ones_like(aniso_t), atol=1e-5)
    dots_t = np.abs(np.sum(n_hat_t[0].numpy().T * normals, axis=-1))
    assert np.all(dots_t > 0.999999), dots_t

    # Degenerate (all-zero) tensors are handled without NaN and report zero anisotropy.
    n_zero, aniso_zero = eigendecomp_q_3x3_numpy(np.zeros((5, 2, 3)))
    assert aniso_zero.shape == (2, 3)
    assert np.allclose(aniso_zero, 0.0)
    assert np.allclose(np.linalg.norm(n_zero, axis=-1), 1.0)

    # An isotropic (mean-only) tensor is also anisotropy-free.
    n_iso, aniso_iso = eigendecomp_q_3x3_numpy(np.zeros((5, 4)))
    assert np.allclose(aniso_iso, 0.0) and np.allclose(np.linalg.norm(n_iso, axis=-1), 1.0)


# ---------------------------------------------------------------------------
# 2. Per-tile Z_2 sign resolution
# ---------------------------------------------------------------------------


def test_orient_tile_phase_outward_flips_negative_z2() -> None:
    size = 64
    centre = (32.0, 32.0)
    phi, band = _spiral_tile(size, (0, 0, 0), centre, s_theta=1.0, dr=8.0)
    zz, yy, xx = np.meshgrid(*(np.arange(size),) * 3, indexing="ij")
    radial = np.stack([yy - centre[0], xx - centre[1], np.zeros_like(yy, dtype=np.float64)])
    fg = (np.hypot(yy - centre[0], xx - centre[1]) > 8.0) & (band >= 0.0)
    umb = _umbilicus(*centre)

    phi_pos = phi + 13.7
    phi_neg = -phi - 42.3
    out_pos, sign_pos = orient_tile_phase_outward(phi_pos, band, fg, (0, 0, 0), umb)
    out_neg, sign_neg = orient_tile_phase_outward(phi_neg, band, fg, (0, 0, 0), umb)

    assert sign_pos == 1.0
    assert sign_neg == -1.0
    assert np.allclose(out_pos, phi_pos)
    assert np.allclose(out_neg, phi + 42.3)

    # After orientation, the in-plane gradient of both variants points radially outward.
    for oriented in (out_pos, out_neg):
        gy, gx = np.gradient(oriented, axis=(1, 2))
        proj = gy * radial[0] + gx * radial[1]
        assert float(np.median(proj[fg])) > 0.0

    # A constant phase carries no radial trend: the helper must return it unchanged and finite.
    flat_out, flat_sign = orient_tile_phase_outward(
        np.full((16, 16, 16), 3.0), np.zeros((16, 16, 16)), np.ones((16, 16, 16), bool), (0, 0, 0), umb
    )
    assert flat_sign in (1.0, -1.0)
    assert np.allclose(flat_out, 3.0 * flat_sign)


# ---------------------------------------------------------------------------
# 3. Multi-directional ray extraction
# ---------------------------------------------------------------------------


def test_extract_rays_from_tile_full_rank_and_monotonic(tmp_path) -> None:
    size = 96
    centre = (48.0, 48.0)
    phi, band = _spiral_tile(size, (0, 0, 0), centre, s_theta=1.0, dr=6.0, axial=0.05)
    normals = _tile_normals(phi)
    q = _q_from_normals(normals)
    zz, yy, xx = np.meshgrid(*(np.arange(size),) * 3, indexing="ij")
    r = np.hypot(yy - centre[0], xx - centre[1])
    fg = (r > 12.0) & (r < 44.0)
    umb = _umbilicus(*centre)

    umb_scaled = _umbilicus(centre[0] * 4.0, centre[1] * 4.0)
    cfg = WSMRayConfig(margin=8, coord_scale=4.0)
    store = extract_rays_from_tile(phi, band, q, fg, (0, 0, 0), umb_scaled, cfg)

    assert store.num_rays > 50
    assert store.num_crossings > 3 * store.num_rays
    levels = store.crossing_level
    for ray in range(store.num_rays):
        seg = levels[store.offsets[ray] : store.offsets[ray + 1]]
        assert len(seg) >= cfg.min_crossings_per_ray
        assert seg[0] == 0
        assert np.all(np.diff(seg) == 1)
    assert np.all(store.seed_winding == 0)

    # Every retained ray walks outward: crossing radius is non-decreasing along the ray.
    positions = store.crossing_positions_zyx()
    ray_idx = np.repeat(np.arange(store.num_rays), store.lengths)
    radius = np.hypot(positions[:, 1] - centre[0] * 4.0, positions[:, 2] - centre[1] * 4.0)
    for ray in range(store.num_rays):
        seg = radius[ray_idx == ray]
        assert np.all(np.diff(seg) > -1e-3)

    # ``coord_scale`` scales origins/steps so crossing positions become exactly 4x.
    store_local = extract_rays_from_tile(
        phi, band, q, fg, (0, 0, 0), umb, dataclasses.replace(cfg, coord_scale=1.0)
    )
    assert store_local.num_rays == store.num_rays
    assert np.allclose(
        store.crossing_positions_zyx(), 4.0 * store_local.crossing_positions_zyx(), atol=1e-4
    )
    assert np.allclose(store.origin, 4.0 * store_local.origin, atol=1e-4)
    assert np.allclose(np.linalg.norm(store.step, axis=1), 4.0)

    # Round-trip through the verified store format (SHA-256 manifest check included).
    out = tmp_path / "wsm_store"
    save_winding_store(out, store)
    reloaded = load_winding_store(out, verify=True)
    assert reloaded.num_rays == store.num_rays
    assert reloaded.num_crossings == store.num_crossings
    assert np.allclose(reloaded.crossing_t, store.crossing_t)
    assert np.array_equal(reloaded.crossing_level, store.crossing_level)
    assert np.allclose(reloaded.origin, store.origin, atol=1e-5)

    # A 9-direction bundle per seed is far from rank-1 collinear.
    geom = _extract_ray_intervals(store, umb)
    mids = geom["mid"]
    span = np.maximum(mids.max(axis=0) - mids.min(axis=0), 1.0)
    collin = measure_ray_collinearity(geom, mids.min(axis=0), span, (3, 3, 3))
    assert collin["rho_col_p50"] < 0.99, collin
    assert collin["n_occ_cells"] > 0

    # A 192^3 tile (the production tile size) stays inside the CPU budget.
    big = 192
    big_phi, big_band = _spiral_tile(big, (0, 0, 0), (96.0, 96.0), s_theta=1.0, dr=8.0)
    big_q = _q_from_normals(_tile_normals(big_phi))
    zb, yb, xb = np.meshgrid(*(np.arange(big),) * 3, indexing="ij")
    big_fg = (np.hypot(yb - 96.0, xb - 96.0) > 16.0) & (np.hypot(yb - 96.0, xb - 96.0) < 80.0)
    import os
    import time

    start = time.perf_counter()
    big_store = extract_rays_from_tile(
        big_phi, big_band, big_q, big_fg, (0, 0, 0), _umbilicus(96.0, 96.0), WSMRayConfig()
    )
    elapsed = time.perf_counter() - start
    assert big_store.num_rays > 0
    budget = 2.0 if os.environ.get("CI") else 0.5
    assert elapsed < budget, f"extract_rays_from_tile took {elapsed:.3f}s on a 192^3 tile (budget {budget:.1f}s)"


# ---------------------------------------------------------------------------
# 4. Sign-invariant coarse accumulator
# ---------------------------------------------------------------------------


def test_wsm_normal_accumulator_sign_invariant(tmp_path) -> None:
    origin = np.array([0.0, 0.0, 0.0])
    span = np.array([64.0, 64.0, 64.0])
    grid = (2, 2, 2)
    truth = np.array([0.20, 0.92, 0.34])
    truth /= np.linalg.norm(truth)

    acc = WSMNormalAccumulator(origin, span, grid)
    band = np.ones((48, 48, 48), dtype=np.float32)
    fg = np.ones((48, 48, 48), dtype=bool)
    # ``n -> -n`` leaves ``n n^T - I/3`` unchanged, so per-tile Z_2 flips must not cancel out.
    for tile_origin, flip in (((0, 0, 0), 1.0), ((16, 16, 16), -1.0)):
        q = _q_from_normals(flip * truth)
        acc.add_tile(np.broadcast_to(q.reshape(5, 1, 1, 1), (5, 48, 48, 48)), band, fg, tile_origin, margin=0)

    centres = acc.cell_centers()
    assert centres.shape == (2, 2, 2, 3)
    for i in range(2):
        for j in range(2):
            for k in range(2):
                expected = origin + (np.array([i, j, k]) + 0.5) * span / np.array(grid)
                assert np.allclose(centres[i, j, k], expected)

    nrm, coh = acc.finalize()
    assert nrm.shape == (2, 2, 2, 3) and coh.shape == (2, 2, 2)
    assert np.all(coh > 0.9)
    dots = np.abs(np.sum(nrm * truth[None, None, None, :], axis=-1))
    assert np.all(dots > 1.0 - 1e-4)
    assert np.allclose(np.linalg.norm(nrm, axis=-1), 1.0, atol=1e-5)

    path = tmp_path / "wsm_normals.npz"
    acc.save_npz(path)
    loaded = load_wsm_normals_npz(path)
    assert loaded["cache_version"] == 1
    assert loaded["grid_shape"] == grid
    assert np.allclose(loaded["nrm"], nrm)
    assert np.allclose(loaded["coh"], coh)
    assert np.allclose(loaded["origin_zyx"], origin)
    assert np.allclose(loaded["span_zyx"], span)

    # Empty cells stay explicitly uninformative instead of carrying NaNs.
    empty = WSMNormalAccumulator(origin, span, grid)
    nrm_e, coh_e = empty.finalize()
    assert np.all(coh_e == 0.0)
    assert np.allclose(nrm_e, np.array([0.0, 0.0, 1.0]))

    # A 192^3 tile bins inside the CPU budget.
    import time

    big = 192
    normals = np.broadcast_to(truth.reshape(1, 1, 1, 3), (big, big, big, 3))
    big_q = _q_from_normals(normals)
    big_acc = WSMNormalAccumulator([0.0, 0.0, 0.0], [big, big, big], (6, 6, 6))
    start = time.perf_counter()
    big_acc.add_tile(big_q, np.ones((big, big, big), dtype=np.float32), np.ones((big, big, big), bool), (0, 0, 0))
    elapsed = time.perf_counter() - start
    assert elapsed < 0.5, f"add_tile took {elapsed:.3f}s on a 192^3 tile"
    nrm_b, coh_b = big_acc.finalize()
    assert np.all(coh_b > 0.9)
    assert np.all(np.abs(np.sum(nrm_b * truth[None, None, None, :], axis=-1)) > 1.0 - 1e-4)


# ---------------------------------------------------------------------------
# 5. End-to-end bridge into solve_winding_field_v4
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("s_theta", [-1.0, 1.0])
def test_end_to_end_wsm_bridge_into_solve_winding_field_v4(s_theta: float) -> None:
    rng = np.random.default_rng(7)
    centre = (144.0, 144.0)
    tile_size = 96
    dr = 10.0
    umb = _umbilicus(*centre)
    accum = WSMNormalAccumulator([0.0, 0.0, 0.0], [96.0, 288.0, 288.0], (6, 24, 24))
    stores = []
    for oy in (0, 64, 128, 192):
        for ox in (0, 64, 128, 192):
            origin = (0, oy, ox)
            if abs((oy + tile_size // 2) - centre[0]) < 20 and abs((ox + tile_size // 2) - centre[1]) < 20:
                continue
            c_t = float(rng.uniform(-50.0, 50.0))
            flip = float(rng.choice([-1.0, 1.0]))
            phi, band = _spiral_tile(
                tile_size, origin, centre, s_theta, dr=dr, c_t=c_t, sign_flip=flip, ellipse=1.1
            )
            q = _q_from_normals(_tile_normals(phi))
            zz, yy, xx = np.meshgrid(*(np.arange(tile_size),) * 3, indexing="ij")
            dy = yy + oy - centre[0]
            dx = (xx + ox - centre[1]) * 1.1
            r = np.hypot(dy, dx)
            fg = (r > 48.0) & (r < 132.0)
            if not np.any(fg):
                continue
            cfg = WSMRayConfig(margin=8, ray_stride=16, max_ray_length=80)
            stores.append(extract_rays_from_tile(phi, band, q, fg, origin, umb, cfg))
            accum.add_tile(q, band, fg, origin, margin=8)

    merged = merge_winding_stores(stores)
    assert merged.num_rays == sum(s.num_rays for s in stores)
    assert merged.num_rays > 200
    nrm, coh = accum.finalize()
    assert nrm.shape == (6, 24, 24, 3)

    from vesuvius_windsync.field import FieldConfig

    cfg_field = FieldConfig(coarse_spacing=24.0, min_spacing=3.0, max_spacing=40.0)
    cfg_v4 = AnisoV4Config(
        device="cpu",
        lam_sina=0.25,
        refine_spacings=(32.0, 16.0),
        refine_steps=(200, 150),
        refine_lrs=(0.15, 0.05),
        refine_tp_weights=(0.005, 0.002),
    )
    res = solve_winding_field_v4(
        merged,
        umb,
        st_nrm=nrm,
        st_coh=coh,
        st_origin_zyx=accum.origin_zyx,
        st_span_zyx=accum.span_zyx,
        cfg=cfg_field,
        v4_cfg=cfg_v4,
    )
    assert res.field.s_theta == s_theta

    pts = merged.crossing_positions_zyx()
    _, w_tilde, theta = res.field.evaluate(pts, umb)
    dy = pts[:, 1] - centre[0]
    dx = (pts[:, 2] - centre[1]) * 1.1
    theta_ell = np.arctan2(dy, dx)
    dtheta_ell = np.arctan2(np.sin(theta_ell - theta), np.cos(theta_ell - theta))
    truth_tilde = np.hypot(dy, dx) / dr + s_theta * dtheta_ell / (2.0 * np.pi)
    ok = np.isfinite(w_tilde)
    diff = w_tilde[ok] - truth_tilde[ok]
    diff -= np.median(diff)
    assert float(np.mean(np.abs(diff))) < 0.15

    # Verify the first-class WSM wrapper forces Aniso-CG even on full-rank bundles.
    res_wsm = solve_winding_field_from_wsm(
        merged,
        umb,
        nrm,
        coh,
        accum.origin_zyx,
        accum.span_zyx,
        cfg=cfg_field,
        v4_cfg=AnisoV4Config(
            device="cpu",
            lam_sina=0.25,
            beta_rank1=5.0,
            rho_col_threshold=1e-6,
            refine_spacings=(32.0, 16.0),
            refine_steps=(80, 60),
            refine_lrs=(0.12, 0.05),
            refine_tp_weights=(0.005, 0.002),
        ),
    )
    assert res_wsm.stats["rank1_gate"] == "aniso_cg"
    assert res_wsm.stats["wsm_bridge"] is True
    assert res_wsm.field.s_theta == s_theta

    # The ray-only empty-store path is a well-defined no-op, not a crash.
    assert merge_winding_stores([]).num_rays == 0
    assert merge_winding_stores([stores[0], merge_winding_stores([])]).num_rays == stores[0].num_rays


# ---------------------------------------------------------------------------
# 6. Pure-PyTorch Atlas v14 architecture
# ---------------------------------------------------------------------------


def test_wsm_v3_model_architecture_forward_smoke() -> None:
    model = WSMv3Model(pooled_phasor_grid=4).eval()
    ct = torch.zeros(1, 1, 32, 32, 32)
    ct[0, 0, 8:24, 8:24, 8:24] = 5.0
    ct += 0.05 * torch.arange(32, dtype=torch.float32).view(1, 1, 32, 1, 1)

    with torch.no_grad():
        out = model(ct)
    assert set(out) >= {"band_p", "Q", "phi_192"}
    assert tuple(out["band_p"].shape) == (1, 1, 32, 32, 32)
    assert tuple(out["Q"].shape) == (1, 5, 32, 32, 32)
    assert tuple(out["phi_192"].shape) == (1, 1, 32, 32, 32)
    for key in ("band_p", "Q", "phi_192"):
        assert torch.all(torch.isfinite(out[key])), key
    assert float(out["band_p"].min()) >= 0.0 and float(out["band_p"].max()) <= 1.0

    # ``(S, S, S)`` and ``uint8`` inputs are accepted by the inference wrapper.
    pred = predict_wsm_v3_tile(model, (ct[0, 0] * 4).to(torch.uint8).numpy(), "cpu", use_bf16=False)
    assert set(pred) == {"band_p", "Q", "phi_192"}
    assert pred["Q"].shape == (1, 5, 32, 32, 32)
    assert np.all(np.isfinite(pred["phi_192"]))

    norm_ct = normalize_zscore_nonzero(ct)
    zeros = ct == 0
    assert torch.all(norm_ct[zeros] == 0.0)
    nz = norm_ct[~zeros]
    assert abs(float(nz.mean())) < 1e-5
    assert abs(float(nz.std(unbiased=False)) - 1.0) < 1e-4

    # A fully zero cube must not divide by zero.
    assert torch.all(normalize_zscore_nonzero(torch.zeros(1, 1, 8, 8, 8)) == 0.0)


def test_wsm_v3_state_dict_matches_frozen_reference() -> None:
    state = WSMv3Model(pooled_phasor_grid=16, pooled_phasor_max_turns=0.55).state_dict()
    assert len(state) == _FROZEN_TENSOR_COUNT
    assert _state_dict_digest(state) == _FROZEN_STATE_DICT_DIGEST
    assert sum(int(v.numel()) for v in state.values()) == _FROZEN_PARAM_COUNT
    # Training-only tensors must not exist in the inference architecture.
    for banned in (
        "backbone.mask_token",
        "backbone.local_cls_norm.weight",
        "backbone.local_cls_norm.bias",
    ):
        assert banned not in state
    assert not any(".all_modules." in key for key in state)


def test_load_wsm_v3_strict_with_training_only_keys(tmp_path) -> None:
    model = WSMv3Model(pooled_phasor_grid=16)
    clean = model.state_dict()
    training_only = {
        "backbone.mask_token": torch.zeros(1, 1, 480),
        "backbone.local_cls_norm.weight": torch.ones(480),
        "backbone.local_cls_norm.bias": torch.zeros(480),
    }
    raw = {f"_orig_mod.{k}": v.clone() for k, v in clean.items()}
    raw.update(training_only)
    raw["decoder.bottom1.all_modules.0.weight"] = torch.zeros(1)
    ckpt = tmp_path / "winding_surface_model_v3.pt"
    torch.save(
        {
            "ema_model": raw,
            "cfg": {"pooled_phasor_grid": 16, "pooled_phasor_max_turns": 0.55, "ct_norm": "zscore_nonzero"},
            "step": 29000,
            "val": {"extract_recall": 0.91, "wrap_count_exact_acc": 0.77},
        },
        ckpt,
    )
    loaded, meta = load_wsm_v3(ckpt, device="cpu")
    assert meta["source"] == "ema_model"
    assert meta["step"] == 29000
    assert meta["loaded_tensors"] == _FROZEN_TENSOR_COUNT
    assert meta["device"] == "cpu"
    assert pytest.approx(0.91) == meta["val_extract_recall"]
    assert pytest.approx(0.77) == meta["val_wrap_count_exact_acc"]
    for key, value in loaded.state_dict().items():
        assert torch.equal(value, clean[key]), key
    assert not loaded.training

    # ``model`` is accepted as the fallback source when ``ema_model`` is absent.
    fallback = tmp_path / "fallback.pt"
    torch.save({"model": {k: v.clone() for k, v in clean.items()}, "cfg": {}}, fallback)
    loaded2, meta2 = load_wsm_v3(fallback, device=torch.device("cpu"))
    assert meta2["source"] == "model"
    assert loaded2 is not None


# ---------------------------------------------------------------------------
# 7. Tiled Zarr driver (plumbing, sharding, and bf16/CPU parity of the shape contract)
# ---------------------------------------------------------------------------


class _StubWSM(torch.nn.Module):
    """Tile-local spiral that mimics the ``band_p`` / ``Q`` / ``phi_192`` contract."""

    def forward(self, ct: torch.Tensor) -> dict[str, torch.Tensor]:
        batch, _, size, _, _ = ct.shape
        idx = torch.arange(size, dtype=torch.float32)
        zz, yy, xx = torch.meshgrid(idx, idx, idx, indexing="ij")
        dy = yy - (size - 1) / 2.0
        dx = xx - (size - 1) / 2.0
        r = torch.sqrt(dy * dy + dx * dx) + 1e-3
        phi = r / 8.0 + torch.atan2(dy, dx) / (2.0 * torch.pi)
        band = torch.exp(-10.0 * torch.sin(torch.pi * phi) ** 2).view(1, 1, size, size, size)
        n = torch.stack([torch.zeros_like(dy), dy / r, dx / r], dim=-1)
        q = n[..., :, None] * n[..., None, :] - torch.eye(3) / 3.0
        q5 = torch.stack(
            [q[..., 0, 0], q[..., 1, 1], q[..., 0, 1], q[..., 0, 2], q[..., 1, 2]], dim=0
        ).view(1, 5, size, size, size)
        phi5 = phi.view(1, 1, size, size, size)
        return {
            "band_p": band.expand(batch, 1, size, size, size),
            "Q": q5.expand(batch, 5, size, size, size),
            "phi_192": phi5.expand(batch, 1, size, size, size),
        }


def _write_ct_zarr(path, shape: tuple[int, int, int]) -> None:
    zarr = pytest.importorskip("zarr")
    zz, yy, xx = np.meshgrid(*(np.arange(n) for n in shape), indexing="ij")
    r = np.hypot(yy - shape[1] / 2.0, xx - shape[2] / 2.0)
    volume = np.where((r > 8.0) & (r < 30.0), np.uint8(120), np.uint8(0))
    arr = zarr.open_array(str(path), mode="w", shape=shape, dtype="uint8", chunks=(24, 24, 24))
    arr[:] = volume


def test_run_wsm_v3_bridge_on_zarr_sharding_and_outputs(tmp_path) -> None:
    shape = (72, 72, 72)
    zarr_path = tmp_path / "ct.zarr"
    _write_ct_zarr(zarr_path, shape)
    cfg = WSMRayConfig(margin=6, ray_stride=8, max_ray_length=48)
    umb = _umbilicus(shape[1] / 2.0, shape[2] / 2.0)
    model = _StubWSM()
    tiles: list[dict] = []

    store, nrm, coh, stats = run_wsm_v3_bridge_on_zarr(
        zarr_path,
        model,
        (0, shape[0], 0, shape[1], 0, shape[2]),
        umb,
        tile_size=48,
        stride=36,
        batch_size=2,
        cfg=cfg,
        device="cpu",
        normal_grid_shape=(3, 3, 3),
        progress_cb=tiles.append,
    )
    assert store.num_rays > 0
    assert store.num_crossings > store.num_rays
    assert nrm.shape == (3, 3, 3, 3) and coh.shape == (3, 3, 3)
    assert np.all(coh >= 0.0) and np.all(coh <= 1.0)
    assert stats["source"] == "wsm_v3_bridge"
    assert stats["num_tiles_total"] == 8
    assert stats["num_tiles_used"] > 0
    assert stats["num_inference_batches"] >= 1
    assert stats["normals_grid_shape"] == [3, 3, 3]
    assert stats["use_bf16"] is False
    assert tiles and tiles[-1]["rank"] == 0

    # Multi-rank sharding covers disjoint tiles that merge bit-identically back to the single-rank result.
    shards = []
    accs = []
    for rank in (0, 1):
        acc_part = WSMNormalAccumulator(
            [0.0, 0.0, 0.0], [float(shape[0]), float(shape[1]), float(shape[2])], (3, 3, 3), coord_scale=1.0
        )
        s_part, nrm_part, coh_part, st_part = run_wsm_v3_bridge_on_zarr(
            zarr_path,
            model,
            (0, shape[0], 0, shape[1], 0, shape[2]),
            umb,
            tile_size=48,
            stride=36,
            batch_size=1,
            cfg=cfg,
            device="cpu",
            normal_grid_shape=(3, 3, 3),
            rank=rank,
            world_size=2,
            accumulator=acc_part,
        )
        assert st_part["num_tiles_this_rank"] == 4
        shards.append((s_part, nrm_part, coh_part))
        accs.append(acc_part)
    merged = merge_winding_stores([shards[0][0], shards[1][0]])
    assert merged.num_rays == store.num_rays
    order = np.lexsort((merged.origin[:, 2], merged.origin[:, 1], merged.origin[:, 0]))
    base = np.lexsort((store.origin[:, 2], store.origin[:, 1], store.origin[:, 0]))
    assert np.allclose(merged.origin[order], store.origin[base], atol=1e-4)
    accs[0].merge_from(accs[1])
    nrm_merged, coh_merged = accs[0].finalize()
    assert np.allclose(nrm_merged, nrm, atol=1e-5)
    assert np.allclose(coh_merged, coh, atol=1e-5)

    with pytest.raises(ValueError):
        run_wsm_v3_bridge_on_zarr(
            zarr_path, model, (0, shape[0], 0, shape[1], 0, shape[2]), umb, rank=2, world_size=2
        )


def test_wsm_ray_config_and_merge_validation() -> None:
    with pytest.raises(ValueError):
        WSMRayConfig(margin=0)
    with pytest.raises(ValueError):
        WSMRayConfig(min_dphi=0.9, max_dphi=0.5)
    with pytest.raises(ValueError):
        WSMRayConfig(coord_scale=0.0)
    with pytest.raises(ValueError):
        WSMRayConfig(min_spacing_vox=10.0, max_spacing_vox=5.0)
    with pytest.raises(ValueError):
        WSMRayConfig(min_outward_cos=1.5)
    empty = merge_winding_stores([])
    assert empty.num_rays == 0 and empty.num_crossings == 0


def test_cli_force_aniso_cg_and_wsm_normals(tmp_path) -> None:
    import json
    from vesuvius_windsync.cli import main as cli_main

    size = 64
    centre = (32.0, 32.0)
    phi, band = _spiral_tile(size, (0, 0, 0), centre, s_theta=1.0, dr=6.0)
    q = _q_from_normals(_tile_normals(phi))
    zz, yy, xx = np.meshgrid(*(np.arange(size),) * 3, indexing="ij")
    r = np.hypot(yy - centre[0], xx - centre[1])
    fg = (r > 10.0) & (r < 28.0)
    umb = _umbilicus(*centre)
    store = extract_rays_from_tile(phi, band, q, fg, (0, 0, 0), umb, WSMRayConfig(margin=6, ray_stride=12, max_ray_length=48))
    assert store.num_rays > 0

    store_dir = tmp_path / "store"
    save_winding_store(store_dir, store, num_shards=1)
    umb_path = tmp_path / "umbilicus.json"
    umb_path.write_text(json.dumps({
        "control_points": [
            {"z": 0.0, "y": 32.0, "x": 32.0},
            {"z": 64.0, "y": 32.0, "x": 32.0},
        ]
    }))
    acc = WSMNormalAccumulator([0.0, 0.0, 0.0], [64.0, 64.0, 64.0], (3, 3, 3))
    acc.add_tile(q, band, fg, (0, 0, 0), margin=6)
    nrm_path = tmp_path / "wsm_normals.npz"
    acc.save_npz(nrm_path)

    # --force-aniso-cg without --wsm-normals-npz or --ct-zarr must fail loudly, not silently fall back.
    with pytest.raises(SystemExit, match="--force-aniso-cg requires"):
        cli_main([
            "solve",
            "--winding-dir", str(store_dir),
            "--umbilicus", str(umb_path),
            "--out-dir", str(tmp_path / "out_fail"),
            "--force-aniso-cg",
        ])

    # --wsm-normals-npz + --force-aniso-cg must reject conflicting --ct-zarr.
    with pytest.raises(SystemExit, match="cannot be combined"):
        cli_main([
            "solve",
            "--winding-dir", str(store_dir),
            "--umbilicus", str(umb_path),
            "--wsm-normals-npz", str(nrm_path),
            "--ct-zarr", str(tmp_path / "dummy.zarr"),
            "--out-dir", str(tmp_path / "out_conflict"),
        ])

    # Valid --wsm-normals-npz + --force-aniso-cg succeeds and selects Stage-1 aniso_cg.
    out_ok = tmp_path / "out_ok"
    rc = cli_main([
        "solve",
        "--winding-dir", str(store_dir),
        "--umbilicus", str(umb_path),
        "--wsm-normals-npz", str(nrm_path),
        "--force-aniso-cg",
        "--device", "cpu",
        "--num-threads", "4",
        "--out-dir", str(out_ok),
    ])
    assert rc == 0
    stats = json.loads((out_ok / "solve_stats.json").read_text())
    assert stats["rank1_gate"] == "aniso_cg"
    assert (out_ok / "winding_field.npz").is_file()


def test_eigendecomp_q_weak_tensor_scale_invariant() -> None:
    # Weak non-degenerate Q with unique x-principal axis: ||Q|| ~ 1e-5 (p2 ~ 6.7e-11).
    q_np = np.array([-1e-5 / 3.0, -1e-5 / 3.0, 0.0, 0.0, 0.0], dtype=np.float64)[:, None]
    n_np, an_np = eigendecomp_q_3x3_numpy(q_np)
    assert np.allclose(np.abs(n_np[0]), np.array([0.0, 0.0, 1.0]), atol=1e-9)
    assert float(an_np[0]) > 0.0

    q_t = torch.from_numpy(q_np.reshape(1, 5, 1))
    n_t, an_t = eigendecomp_q_3x3_torch(q_t)
    assert np.allclose(np.abs(n_t[0, :, 0].numpy()), np.array([0.0, 0.0, 1.0]), atol=1e-5)
    assert float(an_t[0, 0]) > 0.0


def test_extract_rays_fractional_phase_offset_invariance() -> None:
    # phi = x/8 + 0.5 while band_p = 1 only at multiples of 8; ridge alignment must recover crossings.
    size = 64
    zz, yy, xx = np.meshgrid(np.arange(size), np.arange(size), np.arange(size), indexing="ij")
    phi = (xx / 8.0 + 0.5).astype(np.float32)
    band = np.where((xx % 8) == 0, 1.0, 0.0).astype(np.float32)
    normals = np.broadcast_to(np.array([0.0, 0.0, 1.0], dtype=np.float32), (size, size, size, 3))
    q = _q_from_normals(normals)
    fg = np.ones((size, size, size), dtype=bool)
    umb = _umbilicus(32.0, -100.0)
    cfg = WSMRayConfig(
        margin=6, ray_stride=16, band_thresh=0.5, min_crossings_per_ray=3,
        cone_angles_deg=(0.0,), axial_tilt_deg=0.0, include_radial=False,
    )
    store = extract_rays_from_tile(phi, band, q, fg, (0, 0, 0), umb, cfg)
    assert store.num_rays > 0
    pts = store.crossing_positions_zyx()
    # Every crossing x must align with multiples of 8 (the true sheet ridges).
    rem = np.abs(np.mod(pts[:, 2] + 4.0, 8.0) - 4.0)
    assert float(np.max(rem)) < 0.15


def test_extract_rays_rejects_decreasing_and_splits_reversals() -> None:
    # Pure nonmonotonic reversal WITHOUT repeating any integer level:
    # crossings 1^ (x=3), 2^ (x=6), slight dip 2.4 -> 2.15 at x=7..8 (stays in (2,3)!),
    # then 3^ (x=11), 4^ (x=14). Without break_prefix splitting on dphi < 0, levels [1,2,3,4]
    # would form a 4-crossing ray; with reversal splitting, each half has length 2 < 3 -> 0 rays.
    size = 32
    prof_phi = np.array(
        [0.1, 0.3, 0.7, 1.0, 1.4, 1.7, 2.0, 2.4, 2.15, 2.5, 2.75, 3.0, 3.4, 3.7, 4.0, 4.3]
        + [4.3 + 0.05 * i for i in range(1, size - 15)],
        dtype=np.float32,
    )
    prof_bp = np.zeros(size, dtype=np.float32)
    prof_bp[[3, 6, 11, 14]] = 1.0
    phi = np.broadcast_to(prof_phi.reshape(1, 1, size), (size, size, size)).copy()
    band = np.broadcast_to(prof_bp.reshape(1, 1, size), (size, size, size)).copy()
    normals = np.broadcast_to(np.array([0.0, 0.0, 1.0], dtype=np.float32), (size, size, size, 3))
    q = _q_from_normals(normals)
    fg = np.ones((size, size, size), dtype=bool)
    umb = _umbilicus(16.0, -100.0)
    cfg = WSMRayConfig(
        margin=1, ray_stride=8, band_thresh=0.5, min_crossings_per_ray=3,
        min_spacing_vox=1.0, max_spacing_vox=20.0,
        cone_angles_deg=(0.0,), axial_tilt_deg=0.0, include_radial=False,
    )
    store = extract_rays_from_tile(phi, band, q, fg, (0, 0, 0), umb, cfg)
    assert store.num_rays == 0


def test_zarr_bbox_ownership_channel_first_negative_origin_and_tile_validation(tmp_path) -> None:
    zarr = pytest.importorskip("zarr")
    from vesuvius_windsync.wsm_bridge import _open_ct_volume, _read_ct_tile

    # 1. Foreground strictly outside bbox [0, 32)^3 must emit zero rays and zero normals.
    vol_path = tmp_path / "outside_fg.zarr"
    arr = zarr.open_array(str(vol_path), mode="w", shape=(64, 64, 64), dtype="uint8", chunks=(32, 32, 32))
    vol = np.zeros((64, 64, 64), dtype=np.uint8)
    vol[:, :, 32:] = 150
    arr[:] = vol
    umb = _umbilicus(16.0, 16.0)
    store, nrm, coh, stats = run_wsm_v3_bridge_on_zarr(
        vol_path, _StubWSM(), (0, 32, 0, 32, 0, 32), umb,
        tile_size=48, stride=40, cfg=WSMRayConfig(margin=4, ray_stride=8, max_ray_length=32),
        device="cpu", normal_grid_shape=(2, 2, 2),
    )
    assert store.num_rays == 0
    assert np.all(coh == 0.0)
    assert stats["num_tiles_used"] == 0

    # 2. Channel-first (1, Z, Y, X) singleton CT array reads full spatial extent; ambiguous 4D fails.
    cf_path = tmp_path / "chan_first.zarr"
    cf_arr = zarr.open_array(str(cf_path), mode="w", shape=(1, 48, 48, 48), dtype="uint8", chunks=(1, 24, 24, 24))
    cf_arr[:] = np.full((1, 48, 48, 48), 100, dtype=np.uint8)
    view = _open_ct_volume(cf_path)
    assert view.shape == (48, 48, 48)
    cube, clipped = _read_ct_tile(view, 0, 0, 0, 48)
    assert not clipped and float(cube.mean()) == 100.0

    amb_path = tmp_path / "ambig_4d.zarr"
    zarr.open_array(str(amb_path), mode="w", shape=(1, 1, 16, 16), dtype="uint8", chunks=(1, 1, 16, 16))
    with pytest.raises(ValueError, match="singleton channel"):
        _open_ct_volume(amb_path)

    # 3. Negative origin z0=-1 intersects & zero-pads cleanly without broadcasting error.
    neg_cube, neg_clipped = _read_ct_tile(view, -1, 0, 0, 16)
    assert neg_clipped
    assert neg_cube.shape == (16, 16, 16)
    assert float(neg_cube[0].max()) == 0.0
    assert float(neg_cube[1:].min()) == 100.0

    # 4. Incompatible tile_size=72 with default WSMv3Model (grid=16) raises ValueError pre-inference.
    wsm_real_arch = WSMv3Model(pooled_phasor_grid=16).eval()
    with pytest.raises(ValueError, match=r"lcm\(8, 16\)=16"):
        run_wsm_v3_bridge_on_zarr(
            vol_path, wsm_real_arch, (0, 64, 0, 64, 0, 64), umb, tile_size=72, stride=72, device="cpu"
        )


def test_load_wsm_v3_restricted_default_blocks_untrusted_pickle(tmp_path) -> None:
    # A checkpoint containing a custom non-allowlisted pickled object fails under default weights_only=True.
    from pathlib import PurePosixPath

    bad_ckpt = tmp_path / "non_tensor_meta.pt"
    torch.save({"cfg": {"out": PurePosixPath("/tmp/x")}, "ema_model": {}}, bad_ckpt)
    with pytest.raises(RuntimeError, match="weights_only=True"):
        load_wsm_v3(bad_ckpt, device="cpu")


def test_solve_winding_field_from_wsm_enforces_aniso_cg_with_custom_v4_cfg() -> None:
    size = 64
    centre = (32.0, 32.0)
    phi, band = _spiral_tile(size, (0, 0, 0), centre, s_theta=1.0, dr=6.0)
    q = _q_from_normals(_tile_normals(phi))
    zz, yy, xx = np.meshgrid(*(np.arange(size),) * 3, indexing="ij")
    r = np.hypot(yy - centre[0], xx - centre[1])
    fg = (r > 10.0) & (r < 28.0)
    umb = _umbilicus(*centre)
    store = extract_rays_from_tile(phi, band, q, fg, (0, 0, 0), umb, WSMRayConfig(margin=6, ray_stride=12, max_ray_length=48))
    acc = WSMNormalAccumulator([0.0, 0.0, 0.0], [64.0, 64.0, 64.0], (4, 4, 4))
    acc.add_tile(q, band, fg, (0, 0, 0), margin=6)
    nrm, coh = acc.finalize()

    # Pass a custom AnisoV4Config retaining default rho_col_threshold=0.99; wrapper must still enforce Aniso-CG.
    custom_cfg = AnisoV4Config(
        device="cpu",
        refine_spacings=(32.0,),
        refine_steps=(20,),
        refine_lrs=(0.05,),
        refine_tp_weights=(0.002,),
    )
    assert custom_cfg.rho_col_threshold == 0.99
    res = solve_winding_field_from_wsm(
        store, umb, nrm, coh, acc.origin_zyx, acc.span_zyx, v4_cfg=custom_cfg
    )
    assert res.stats["rho_col_p50"] < 0.99
    assert res.stats["rank1_gate"] == "aniso_cg"


def test_v3_edge_case_regressions(tmp_path) -> None:
    zarr = pytest.importorskip("zarr")

    # 1. Ambiguous circular mean (band=1 at multiples of 4 with phi=x/8) + huge 2^24 phase shift.
    size = 64
    _, _, xx = np.meshgrid(np.arange(size), np.arange(size), np.arange(size), indexing="ij")
    band_half = np.where((xx % 4) == 0, 1.0, 0.0).astype(np.float32)
    q_x = _q_from_normals(np.broadcast_to(np.array([0.0, 0.0, 1.0], np.float32), (size, size, size, 3)))
    fg = np.ones((size, size, size), dtype=bool)
    umb_x = _umbilicus(32.0, -100.0)
    cfg_x = WSMRayConfig(
        margin=6, ray_stride=16, band_thresh=0.5, min_crossings_per_ray=3,
        cone_angles_deg=(0.0,), axial_tilt_deg=0.0, include_radial=False,
    )
    s0 = extract_rays_from_tile(xx / 8.0, band_half, q_x, fg, (0, 0, 0), umb_x, cfg_x)
    s_shift = extract_rays_from_tile(xx / 8.0 + 0.25, band_half, q_x, fg, (0, 0, 0), umb_x, cfg_x)
    s_huge = extract_rays_from_tile(xx / 8.0 + float(2**24), band_half, q_x, fg, (0, 0, 0), umb_x, cfg_x)
    assert s0.num_rays > 0 and s_shift.num_rays == s0.num_rays and s_huge.num_rays == s0.num_rays

    # 2. Low band_thresh=0.2 with band_p=0.25 must still orient phi=-x/8 outward.
    band_low = np.where((xx % 8) == 0, 0.25, 0.0).astype(np.float32)
    cfg_low = WSMRayConfig(
        margin=6, ray_stride=16, band_thresh=0.2, min_crossings_per_ray=3,
        cone_angles_deg=(0.0,), axial_tilt_deg=0.0, include_radial=False,
    )
    s_neg = extract_rays_from_tile(-(xx / 8.0), band_low, q_x, fg, (0, 0, 0), umb_x, cfg_low)
    assert s_neg.num_rays > 0

    # 3. Bracket 0.0005 -> 1.0 right at seed x=4 -> 5 with max_dphi=1.0 locates level 1 inside [0, 1].
    prof_br = np.array([max(0.0, 0.0005 + 0.9995 * (i - 4)) for i in range(size)], dtype=np.float64)
    phi_br = np.broadcast_to(prof_br.reshape(1, 1, size), (size, size, size)).copy()
    band_br = np.ones((size, size, size), dtype=np.float32)
    cfg_br = WSMRayConfig(
        margin=4, ray_stride=16, band_thresh=0.5, min_crossings_per_ray=3,
        min_dphi=0.01, max_dphi=1.0, min_spacing_vox=0.5, max_spacing_vox=10.0,
        cone_angles_deg=(0.0,), axial_tilt_deg=0.0, include_radial=False,
    )
    s_br = extract_rays_from_tile(phi_br, band_br, q_x, fg, (0, 0, 0), umb_x, cfg_br)
    assert s_br.num_rays > 0 and float(s_br.crossing_t.min()) >= 0.0

    # 4. include_radial=False with orthogonal +y normal and +x radial must NOT fabricate radial rays.
    q_y = _q_from_normals(np.broadcast_to(np.array([0.0, 1.0, 0.0], np.float32), (size, size, size, 3)))
    cfg_no_rad = WSMRayConfig(
        margin=6, ray_stride=16, band_thresh=0.5, min_crossings_per_ray=3,
        cone_angles_deg=(0.0, -20.0, 20.0), axial_tilt_deg=0.0, include_radial=False, min_outward_cos=0.5,
    )
    assert extract_rays_from_tile(xx / 8.0, band_br, q_y, fg, (0, 0, 0), umb_x, cfg_no_rad).num_rays == 0

    # 5. grid=12 with tile_size=36 rejected by lcm(8, 12)=24 validation; grid=1 rejected at init.
    with pytest.raises(ValueError, match="even grid >= 2"):
        WSMv3Model(pooled_phasor_grid=1)
    m12 = WSMv3Model(pooled_phasor_grid=12).eval()
    vol_p = tmp_path / "v36.zarr"
    zarr.open_array(str(vol_p), mode="w", shape=(64, 64, 64), dtype="uint8", chunks=(32, 32, 32))[:] = 100
    with pytest.raises(ValueError, match="lcm"):
        run_wsm_v3_bridge_on_zarr(vol_p, m12, (0, 64, 0, 64, 0, 64), umb_x, tile_size=36, stride=36, device="cpu")

    # 6. Repeated principal eigenvalue Q=diag(-0.25, 0.125, 0.125) returns vector in (y,x) eigenspace, never z.
    q_rep = np.array([-0.25, 0.125, 0.0, 0.0, 0.0], dtype=np.float64)[:, None]
    n_rep, an_rep = eigendecomp_q_3x3_numpy(q_rep)
    assert abs(float(n_rep[0, 0])) < 1e-9 and abs(float(an_rep[0])) < 1e-9
    n_rep_t, an_rep_t = eigendecomp_q_3x3_torch(torch.from_numpy(q_rep.reshape(1, 5, 1)))
    assert abs(float(n_rep_t[0, 0, 0])) < 1e-6 and abs(float(an_rep_t[0, 0])) < 1e-6

    # 7. Supplied accumulator coord_scale mismatch raises ValueError.
    bad_acc = WSMNormalAccumulator([0.0, 0.0, 0.0], [256.0, 256.0, 256.0], (4, 4, 4), coord_scale=1.0)
    with pytest.raises(ValueError, match="coord_scale"):
        run_wsm_v3_bridge_on_zarr(
            vol_p, _StubWSM(), (0, 64, 0, 64, 0, 64), umb_x,
            tile_size=48, stride=36, cfg=WSMRayConfig(margin=6, coord_scale=4.0),
            device="cpu", accumulator=bad_acc,
        )

    # 8. Nested merge of mixed-scale stores preserves coord_scale=None without TypeError.
    s_c4 = extract_rays_from_tile(xx / 8.0, band_half, q_x, fg, (0, 0, 0), _umbilicus(128.0, -400.0), dataclasses.replace(cfg_x, coord_scale=4.0))
    m_mix1 = merge_winding_stores([s0, s_c4])
    assert m_mix1.root_manifest["coord_scale"] is None
    m_mix2 = merge_winding_stores([m_mix1, s0])
    assert m_mix2.root_manifest["coord_scale"] is None and m_mix2.num_rays == 2 * s0.num_rays + s_c4.num_rays

    # 9. Non-bool weights_only=None is rejected with TypeError.
    with pytest.raises(TypeError, match="weights_only must be a bool"):
        load_wsm_v3(tmp_path / "missing.pt", device="cpu", weights_only=None)  # type: ignore[arg-type]

    # 10. Atomic NPZ write via mkstemp does not follow or truncate a pre-existing symlink at legacy name.
    victim = tmp_path / "victim.txt"
    victim.write_text("KEEP")
    target = tmp_path / "out_nrm.npz"
    legacy_tmp = target.with_name(f".{target.stem}.tmp{os.getpid()}.npz")
    legacy_tmp.symlink_to(victim)
    acc_ok = WSMNormalAccumulator([0.0, 0.0, 0.0], [32.0, 32.0, 32.0], (2, 2, 2))
    acc_ok.save_npz(target)
    assert victim.read_text() == "KEEP"
    assert target.is_file()


def test_v4_edge_case_regressions(tmp_path) -> None:
    zarr = pytest.importorskip("zarr")
    from vesuvius_windsync.wsm_bridge import _CompassRoPE, _resolve_model_device, _taper_axis

    # 1. Odd-z-only ridge evidence in a 96^3 tile must trigger full-res retry and orient phi=-x/8.
    s96 = 96
    zz96, _, xx96 = np.meshgrid(np.arange(s96), np.arange(s96), np.arange(s96), indexing="ij")
    odd_z = (zz96 % 2) == 1
    phi_odd = np.where(odd_z, -(xx96 / 8.0), 0.0)
    band_odd = np.where(odd_z & ((xx96 % 8) == 0), 1.0, 0.0).astype(np.float32)
    fg96 = np.ones((s96, s96, s96), dtype=bool)
    _, sign_odd = orient_tile_phase_outward(phi_odd, band_odd, fg96, (0, 0, 0), _umbilicus(48.0, -100.0))
    assert sign_odd == -1.0

    # 2. Huge 2^49 phase offset + small 1/16-turn ridge offset preserves exact crossing positions.
    sz = 64
    _, _, xx = np.meshgrid(np.arange(sz), np.arange(sz), np.arange(sz), indexing="ij")
    band_01 = np.where((xx % 8 == 0) | (xx % 8 == 1), 1.0, 0.0).astype(np.float32)
    q_x = _q_from_normals(np.broadcast_to(np.array([0.0, 0.0, 1.0], np.float32), (sz, sz, sz, 3)))
    fg64 = np.ones((sz, sz, sz), dtype=bool)
    umb_x = _umbilicus(32.0, -100.0)
    cfg_x = WSMRayConfig(
        margin=6, ray_stride=16, band_thresh=0.5, min_crossings_per_ray=3,
        cone_angles_deg=(0.0,), axial_tilt_deg=0.0, include_radial=False,
    )
    st_base = extract_rays_from_tile(xx / 8.0, band_01, q_x, fg64, (0, 0, 0), umb_x, cfg_x)
    st_2p49 = extract_rays_from_tile(xx / 8.0 + float(2**49), band_01, q_x, fg64, (0, 0, 0), umb_x, cfg_x)
    assert st_base.num_rays > 0 and st_2p49.num_rays == st_base.num_rays
    assert np.allclose(st_2p49.crossing_positions_zyx(), st_base.crossing_positions_zyx(), atol=1e-3)

    # 3. max_dphi > 1.0 is rejected upfront.
    with pytest.raises(ValueError, match="max_dphi <= 1.0"):
        WSMRayConfig(max_dphi=2.0)

    # 4. NaN inside phase breaks monotonic ray runs while preserving valid rays after x=12.
    phi_nan = (xx / 8.0).astype(np.float64)
    phi_nan[:, :, 12] = np.nan
    band_8 = np.where((xx % 8) == 0, 1.0, 0.0).astype(np.float32)
    st_nan = extract_rays_from_tile(phi_nan, band_8, q_x, fg64, (0, 0, 0), umb_x, cfg_x)
    assert st_nan.num_rays > 0
    pts_nan = st_nan.crossing_positions_zyx()
    ridx_nan = np.repeat(np.arange(st_nan.num_rays), st_nan.lengths)
    for ri in range(st_nan.num_rays):
        xs = pts_nan[ridx_nan == ri, 2]
        assert not (float(xs.min()) < 12.0 and float(xs.max()) > 12.0)

    # 5. Narrow leading bbox [0, 16) x [0, 64) x [0, 64) with margin=8 yields BOTH rays AND normals.
    vol_p = tmp_path / "narrow.zarr"
    zarr.open_array(str(vol_p), mode="w", shape=(16, 64, 64), dtype="uint8", chunks=(16, 32, 32))[:] = 120
    st_nar, _, coh_nar, _ = run_wsm_v3_bridge_on_zarr(
        vol_p, _StubWSM(), (0, 16, 0, 64, 0, 64), _umbilicus(32.0, 32.0),
        tile_size=48, stride=32, cfg=WSMRayConfig(margin=8, ray_stride=8, max_ray_length=32),
        device="cpu", normal_grid_shape=(2, 8, 8),
    )
    assert st_nar.num_rays > 0 and float(coh_nar.max()) > 0.5

    # 6. _taper_axis has exact zero weight on outer margin voxels (margin=1 -> w[0] == w[-1] == 0.0).
    w_tap = _taper_axis(16, 1)
    assert float(w_tap[0]) == 0.0 and float(w_tap[-1]) == 0.0

    # 7. merge_from rejects disjoint unit-span grids at large origin (z=100000 vs z=100001).
    a1 = WSMNormalAccumulator([100000.0, 0.0, 0.0], [1.0, 1.0, 1.0], (2, 2, 2))
    a2 = WSMNormalAccumulator([100001.0, 0.0, 0.0], [1.0, 1.0, 1.0], (2, 2, 2))
    with pytest.raises(ValueError, match="mismatched grid geometry"):
        a1.merge_from(a2)

    # 8. save_raw_state_npz uses atomic replace (does not truncate symlink) and returns real .npz path.
    vic = tmp_path / "raw_victim.txt"
    vic.write_text("SAFE")
    sym = tmp_path / "rank0.npz"
    sym.symlink_to(vic)
    written = a1.save_raw_state_npz(tmp_path / "rank0")
    assert written == sym and written.is_file() and not written.is_symlink()
    assert vic.read_text() == "SAFE"

    # 9. _resolve_model_device honours model's CPU placement when device="auto".
    cpu_mod = torch.nn.Linear(2, 2).to("cpu")
    assert _resolve_model_device(cpu_mod, "auto") == torch.device("cpu")

    # 10. _CompassRoPE invalidates cache when weights are loaded after an initial forward pass.
    rope = _CompassRoPE(head_dim=8, num_heads=2)
    sin0, cos0 = rope((2, 2, 2))
    sd = rope.state_dict()
    sd["radii"] = torch.ones_like(sd["radii"])
    sd["angles"] = torch.full_like(sd["angles"], 0.7)
    rope.load_state_dict(sd)
    sin1, cos1 = rope((2, 2, 2))
    assert not torch.allclose(sin0, sin1)


def test_v5_edge_case_regressions(tmp_path) -> None:
    zarr = pytest.importorskip("zarr")
    from vesuvius_windsync.wsm_bridge import _CompassRoPE

    # 1. Stride exceeding usable interior width (tile_size=192, stride=192, margin=16) is rejected.
    vol_p = tmp_path / "gap.zarr"
    zarr.open_array(str(vol_p), mode="w", shape=(64, 64, 64), dtype="uint8", chunks=(32, 32, 32))[:] = 100
    with pytest.raises(ValueError, match="exceeds usable interior width"):
        run_wsm_v3_bridge_on_zarr(
            vol_p, _StubWSM(), (0, 64, 0, 64, 0, 64), _umbilicus(32.0, 32.0),
            tile_size=48, stride=48, cfg=WSMRayConfig(margin=8), device="cpu",
        )

    # 2. Stray NaN at phi[0,0,0] must NOT poison the centering anchor or destroy interior rays.
    sz = 64
    _, _, xx = np.meshgrid(np.arange(sz), np.arange(sz), np.arange(sz), indexing="ij")
    phi_c = (xx / 8.0).astype(np.float64)
    phi_c[0, 0, 0] = np.nan
    band_c = np.where((xx % 8) == 0, 1.0, 0.0).astype(np.float32)
    q_x = _q_from_normals(np.broadcast_to(np.array([0.0, 0.0, 1.0], np.float32), (sz, sz, sz, 3)))
    fg64 = np.ones((sz, sz, sz), dtype=bool)
    cfg_x = WSMRayConfig(
        margin=6, ray_stride=16, band_thresh=0.5, min_crossings_per_ray=3,
        cone_angles_deg=(0.0,), axial_tilt_deg=0.0, include_radial=False,
    )
    st_c = extract_rays_from_tile(phi_c, band_c, q_x, fg64, (0, 0, 0), _umbilicus(32.0, -100.0), cfg_x)
    assert st_c.num_rays > 0

    # 3. Double-crossing float32-rounding bracket (-2^-26 -> 1.0) at max_dphi=1.0 is rejected in float64.
    prof_dbl = np.array([-(2.0**-26) if i % 2 == 0 else 1.0 for i in range(sz)], dtype=np.float64)
    phi_dbl = np.broadcast_to(prof_dbl.reshape(1, 1, sz), (sz, sz, sz)).copy()
    cfg_dbl = WSMRayConfig(
        margin=4, ray_stride=16, band_thresh=0.5, min_crossings_per_ray=2,
        min_dphi=0.01, max_dphi=1.0, min_spacing_vox=0.1, max_spacing_vox=10.0,
        cone_angles_deg=(0.0,), axial_tilt_deg=0.0, include_radial=False,
    )
    st_dbl = extract_rays_from_tile(phi_dbl, np.ones_like(band_c), q_x, fg64, (0, 0, 0), _umbilicus(32.0, -100.0), cfg_dbl)
    assert st_dbl.num_rays == 0

    # 4. _CompassRoPE constructed and run inside torch.inference_mode() must not fail on _version.
    with torch.inference_mode():
        rope_inf = _CompassRoPE(head_dim=8, num_heads=2)
        s_a, c_a = rope_inf((2, 2, 2))
        s_b, c_b = rope_inf((2, 2, 2))
        assert torch.equal(s_a, s_b) and torch.equal(c_a, c_b)


def test_v6_edge_case_regressions(tmp_path) -> None:
    zarr = pytest.importorskip("zarr")

    # 1. Single weak ridge voxel band_p=0.505 with band_thresh=0.6 must not crash with stale w_vals.
    sz12 = 12
    _, _, xx12 = np.meshgrid(np.arange(sz12), np.arange(sz12), np.arange(sz12), indexing="ij")
    q_x12 = _q_from_normals(np.broadcast_to(np.array([0.0, 0.0, 1.0], np.float32), (sz12, sz12, sz12, 3)))
    fg12 = np.ones((sz12, sz12, sz12), dtype=bool)
    bp_weak = np.zeros((sz12, sz12, sz12), dtype=np.float32)
    bp_weak[2, 2, 2] = 0.505
    cfg_hi = WSMRayConfig(
        margin=1, ray_stride=4, band_thresh=0.6, min_crossings_per_ray=2,
        cone_angles_deg=(0.0,), axial_tilt_deg=0.0, include_radial=False,
    )
    st_weak = extract_rays_from_tile(xx12 / 4.0, bp_weak, q_x12, fg12, (0, 0, 0), _umbilicus(6.0, -100.0), cfg_hi)
    assert st_weak.num_rays == 0

    # 2. Float64 phase sampling rejects genuine double-crossing bracket [-1, -2^-26, 1, 1.25, ...].
    prof_v6 = np.array([-1.0, -(2.0**-26), 1.0] + [1.0 + 0.25 * k for k in range(1, sz12 - 2)], dtype=np.float64)
    phi_v6 = np.broadcast_to(prof_v6.reshape(1, 1, sz12), (sz12, sz12, sz12)).copy()
    bp_v6 = np.full((sz12, sz12, sz12), 0.4, dtype=np.float32)
    bp_v6[:, :, 0] = 1.0
    cfg_v6 = WSMRayConfig(
        margin=1, ray_stride=4, band_thresh=0.35, min_crossings_per_ray=3,
        min_dphi=0.01, max_dphi=1.0, min_spacing_vox=0.5, max_spacing_vox=10.0,
        cone_angles_deg=(0.0,), axial_tilt_deg=0.0, include_radial=False,
    )
    st_v6 = extract_rays_from_tile(phi_v6, bp_v6, q_x12, fg12, (0, 0, 0), _umbilicus(6.0, -100.0), cfg_v6)
    assert st_v6.num_rays == 0

    # 3. Single zero-gradient decoy ridge at [0,0,0] must NOT suppress full-res retry on odd-z ridges.
    s96 = 96
    zz96, _, xx96 = np.meshgrid(np.arange(s96), np.arange(s96), np.arange(s96), indexing="ij")
    odd_z = (zz96 % 2) == 1
    phi_odd = np.where(odd_z, -(xx96 / 8.0), 0.0)
    band_odd = np.where(odd_z & ((xx96 % 8) == 0), 1.0, 0.0).astype(np.float32)
    band_odd[0, 0, 0] = 1.0
    _, sign_odd = orient_tile_phase_outward(
        phi_odd, band_odd, np.ones((s96, s96, s96), dtype=bool), (0, 0, 0), _umbilicus(48.0, -100.0)
    )
    assert sign_odd == -1.0

    # 4. Corner overhang tile whose in-bbox intersection is 100% fg (but < min_fg_frac of full tile) is NOT skipped.
    vol_c = tmp_path / "corner.zarr"
    zarr.open_array(str(vol_c), mode="w", shape=(33, 33, 33), dtype="uint8", chunks=(33, 33, 33))[:] = 120
    _, _, coh_c, stats_c = run_wsm_v3_bridge_on_zarr(
        vol_c, _StubWSM(), (0, 33, 0, 33, 0, 33), _umbilicus(16.0, 16.0),
        tile_size=32, stride=24, min_fg_frac=0.15,
        cfg=WSMRayConfig(margin=4, ray_stride=8, max_ray_length=24),
        device="cpu", normal_grid_shape=(4, 4, 4),
    )
    assert stats_c["num_tiles_skipped"] == 0
    assert float(coh_c[-1, -1, -1]) > 0.0

    # 5. Half-open floor fg sampling keeps oblique ray crossings strictly inside requested [0, 24)^3 bbox.
    class _ObliqueStub(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
            b, _, s, _, _ = x.shape
            xx = torch.arange(s, dtype=torch.float32, device=x.device).view(1, 1, 1, 1, s).expand(b, 1, s, s, s)
            # Tile origin is (-4, -4, -4), so global_x = local_x - 4.
            phi = (xx - 4.0) / 4.0
            bp = torch.ones_like(phi)
            n = np.array([0.0, -1.0, 8.0], dtype=np.float32)
            n /= np.linalg.norm(n)
            q_np = _q_from_normals(np.broadcast_to(n, (s, s, s, 3)))
            q_t = torch.from_numpy(q_np).to(x.device).unsqueeze(0).expand(b, -1, -1, -1, -1).contiguous()
            return {"band_p": bp, "Q": q_t, "phi_192": phi}

    vol_b = tmp_path / "bbox24.zarr"
    zarr.open_array(str(vol_b), mode="w", shape=(24, 24, 24), dtype="uint8", chunks=(24, 24, 24))[:] = 120
    st_b, _, _, _ = run_wsm_v3_bridge_on_zarr(
        vol_b, _ObliqueStub(), (0, 24, 0, 24, 0, 24), _umbilicus(1.0, -100.0),
        tile_size=32, stride=24, normal_margin=4,
        cfg=WSMRayConfig(
            margin=1, ray_stride=4, band_thresh=0.5, min_crossings_per_ray=3,
            min_spacing_vox=1.0, max_spacing_vox=10.0,
            cone_angles_deg=(0.0,), axial_tilt_deg=0.0, include_radial=False,
        ),
        device="cpu", normal_grid_shape=(2, 2, 2),
    )
    assert st_b.num_rays > 0
    pts_b = st_b.crossing_positions_zyx()
    assert float(pts_b[:, 0].min()) >= 0.0 and float(pts_b[:, 0].max()) < 24.0
    assert float(pts_b[:, 1].min()) >= 0.0 and float(pts_b[:, 1].max()) < 24.0
    assert float(pts_b[:, 2].min()) >= 0.0 and float(pts_b[:, 2].max()) < 24.0


def test_v7_edge_case_regressions() -> None:
    # 1. Full-resolution orient_tile_phase_outward defeats even-stride gradient aliasing.
    s96 = 96
    zz96, _, xx96 = np.meshgrid(np.arange(s96), np.arange(s96), np.arange(s96), indexing="ij")
    phi_alias = -(xx96 / 8.0) + np.where(((zz96 % 2) == 0) & ((xx96 % 8) == 6), 1.0, 0.0)
    band_alias = np.where((xx96 % 8) == 4, 1.0, 0.0).astype(np.float32)
    _, sign_alias = orient_tile_phase_outward(
        phi_alias, band_alias, np.ones((s96, s96, s96), dtype=bool), (0, 0, 0), _umbilicus(48.0, -100.0)
    )
    assert sign_alias == -1.0

    # 2. Stored float32 WindingStoreData crossing reconstruction must respect half-open fg (x < 5).
    s16 = 16
    zz16, yy16, xx16 = np.meshgrid(np.arange(s16), np.arange(s16), np.arange(s16), indexing="ij")
    q_zero = np.zeros((5, s16, s16, s16), dtype=np.float32)
    fg_x5 = xx16 < 5
    phi_f32 = 2.0 * np.maximum(yy16 - 1.0, 0.0) / 3.0
    bp_f32 = np.full((s16, s16, s16), 0.4, dtype=np.float32)
    bp_f32[:, 0, :] = 1.0
    dx = 0.79999999
    dy = float(np.sqrt(1.0 - dx * dx))
    cfg_f32 = WSMRayConfig(
        margin=1, ray_stride=16, band_thresh=0.35, min_crossings_per_ray=2,
        min_spacing_vox=1.0, max_spacing_vox=20.0,
    )
    st_f32 = extract_rays_from_tile(phi_f32, bp_f32, q_zero, fg_x5, (0, 0, 0), _umbilicus(1.0 - dy, 1.0 - dx), cfg_f32)
    if st_f32.num_rays > 0:
        assert float(st_f32.crossing_positions_zyx()[:, 2].max()) < 5.0
    else:
        assert st_f32.num_rays == 0

    # 3. 3D DDA break_step catches a single diagonal background voxel (y=4, x=6) between integer samples.
    fg_hole = np.ones((s16, s16, s16), dtype=bool)
    fg_hole[:, 4, 6] = False
    bp_hole = np.full((s16, s16, s16), 0.4, dtype=np.float32)
    bp_hole[:, :, 0] = 1.0
    cfg_hole = WSMRayConfig(margin=1, ray_stride=16, band_thresh=0.35, min_crossings_per_ray=3)
    st_hole = extract_rays_from_tile(xx16 / 4.0, bp_hole, q_zero, fg_hole, (0, 0, 0), _umbilicus(-2.0, -3.0), cfg_hole)
    assert st_hole.num_rays == 0

    # 4. Zero-weight adjacent NaN plane (z=2) must NOT poison trilinear sampling on z=1.
    fg_z1 = zz16 == 1
    phi_z1 = (xx16 / 4.0).astype(np.float64)
    phi_z1[2, :, :] = np.nan
    bp_z1 = np.where((xx16 % 4) == 0, 1.0, 0.0).astype(np.float32)
    q_x16 = _q_from_normals(np.broadcast_to(np.array([0.0, 0.0, 1.0], np.float32), (s16, s16, s16, 3)))
    cfg_z1 = WSMRayConfig(
        margin=1, ray_stride=16, band_thresh=0.5, min_crossings_per_ray=3,
        cone_angles_deg=(0.0,), axial_tilt_deg=0.0, include_radial=False,
    )
    st_z1 = extract_rays_from_tile(phi_z1, bp_z1, q_x16, fg_z1, (0, 0, 0), _umbilicus(1.0, -100.0), cfg_z1)
    assert st_z1.num_rays > 0


def test_v8_edge_case_regressions() -> None:
    s16 = 16
    zz16, yy16, xx16 = np.meshgrid(np.arange(s16), np.arange(s16), np.arange(s16), indexing="ij")
    q_zero = np.zeros((5, s16, s16, s16), dtype=np.float32)
    bp_0 = np.full((s16, s16, s16), 0.4, dtype=np.float32)
    bp_0[:, :, 0] = 1.0
    cfg_3 = WSMRayConfig(margin=1, ray_stride=16, band_thresh=0.35, min_crossings_per_ray=3)

    # 1. Exact integer DDA catches sub-1e-12 open background traversal fg[:,6,5]=False (and float32-resolved 1e-6).
    from vesuvius_windsync.wsm_bridge import _segment_fg_ok

    fg_tiny = np.ones((s16, s16, s16), dtype=bool)
    fg_tiny[:, 6, 5] = False
    fg_x2 = fg_tiny[:, :, :-1] & fg_tiny[:, :, 1:]
    fg_xy2 = fg_x2[:, :-1, :] & fg_x2[:, 1:, :]
    fg_cube_tiny = fg_xy2[:-1, :, :] & fg_xy2[1:, :, :]
    d_tiny = np.array([0.0, 1.0 + 1e-13, 1.0], dtype=np.float64)
    d_tiny /= np.linalg.norm(d_tiny)
    p0_t = (np.array([1.0, 1.0, 1.0]) + 7.0 * d_tiny).reshape(1, 1, 3)
    p1_t = (np.array([1.0, 1.0, 1.0]) + 8.0 * d_tiny).reshape(1, 1, 3)
    assert not bool(
        _segment_fg_ok(
            fg_tiny.ravel(), fg_cube_tiny, (s16, s16, s16), p0_t, p1_t,
            np.ones((1, 1), dtype=bool), np.ones((1, 1), dtype=bool),
        )[0, 0]
    )
    st_tiny = extract_rays_from_tile(xx16 / 4.0, bp_0, q_zero, fg_tiny, (0, 0, 0), _umbilicus(-1e-6, 0.0), cfg_3)
    assert st_tiny.num_rays == 0

    # 2. Quantizing ray direction to stored float32 catches hole fg[:,4,4]=False along stored ray.
    fg_f32_hole = np.ones((s16, s16, s16), dtype=bool)
    fg_f32_hole[:, 4, 4] = False
    st_f32_hole = extract_rays_from_tile(
        xx16 / 4.0, bp_0, q_zero, fg_f32_hole, (0, 0, 0), _umbilicus(0.400000001, 0.19999999925), cfg_3
    )
    assert st_f32_hole.num_rays == 0

    # 3. Piecewise-cubic check catches BOTH intermediate trilinear dip (-2) and NaN at [:,4,7].
    fg_all = np.ones((s16, s16, s16), dtype=bool)
    phi_dip = (xx16 / 4.0).astype(np.float64)
    phi_dip[:, 4, 7] = -2.0
    assert extract_rays_from_tile(phi_dip, bp_0, q_zero, fg_all, (0, 0, 0), _umbilicus(-2.0, -3.0), cfg_3).num_rays == 0
    phi_nan = (xx16 / 4.0).astype(np.float64)
    phi_nan[:, 4, 7] = np.nan
    assert extract_rays_from_tile(phi_nan, bp_0, q_zero, fg_all, (0, 0, 0), _umbilicus(-2.0, -3.0), cfg_3).num_rays == 0

    # 4. orient_tile_phase_outward ignores zero-weight dy==0 even when adjacent y=2 plane is NaN.
    fg_y1 = yy16 == 1
    phi_y1 = -(xx16 / 4.0).astype(np.float64)
    phi_y1[:, 2, :] = np.nan
    bp_y1 = np.where((xx16 % 4) == 0, 1.0, 0.0).astype(np.float32)
    _, sign_y1 = orient_tile_phase_outward(phi_y1, bp_y1, fg_y1, (0, 0, 0), _umbilicus(1.0, -100.0))
    assert sign_y1 == -1.0
    q_x16 = _q_from_normals(np.broadcast_to(np.array([0.0, 0.0, 1.0], np.float32), (s16, s16, s16, 3)))
    cfg_y1 = WSMRayConfig(
        margin=1, ray_stride=16, band_thresh=0.5, min_crossings_per_ray=3,
        cone_angles_deg=(0.0,), axial_tilt_deg=0.0, include_radial=False,
    )
    assert extract_rays_from_tile(phi_y1, bp_y1, q_x16, fg_y1, (0, 0, 0), _umbilicus(1.0, -100.0), cfg_y1).num_rays > 0


def test_v9_edge_case_regressions() -> None:
    from vesuvius_windsync.wsm_bridge import _sample_trilinear, _segment_phi_monotone_ok

    s16 = 16
    _, yy16, xx16 = np.meshgrid(np.arange(s16), np.arange(s16), np.arange(s16), indexing="ij")
    q_zero = np.zeros((5, s16, s16, s16), dtype=np.float32)
    fg_all = np.ones((s16, s16, s16), dtype=bool)
    bp_0 = np.full((s16, s16, s16), 0.4, dtype=np.float32)
    bp_0[:, :, 0] = 1.0
    cfg_3 = WSMRayConfig(margin=1, ray_stride=16, band_thresh=0.35, min_crossings_per_ray=3)

    # 1. Zero-projection plane (x=0 with ux=0) must NOT drown out nonzero ridge projections.
    bp_dom = np.zeros((s16, s16, s16), dtype=np.float32)
    bp_dom[:, :, 0] = 1.0
    bp_dom[1, 1, [4, 8, 12]] = 0.4
    st_pos = extract_rays_from_tile(xx16 / 4.0, bp_dom, q_zero, fg_all, (0, 0, 0), _umbilicus(1.0, 0.0), cfg_3)
    st_neg = extract_rays_from_tile(-(xx16 / 4.0), bp_dom, q_zero, fg_all, (0, 0, 0), _umbilicus(1.0, 0.0), cfg_3)
    assert st_pos.num_rays == 1 and st_neg.num_rays == 1

    # 2. Exact trilinear root finder locates true level crossing & rejects max_spacing_vox=5.8 (true ~5.9722).
    phi_nl = (xx16 / 4.0).astype(np.float64)
    phi_nl[:, :, 2] = 0.625
    for xk in range(4, 8):
        phi_nl[:, :, xk] = 1.875 + (xk - 4.0) / 32.0
    st_nl = extract_rays_from_tile(phi_nl, bp_0, q_zero, fg_all, (0, 0, 0), _umbilicus(-2.0, -3.0), cfg_3)
    assert st_nl.num_rays == 1
    pts_nl = st_nl.crossing_positions_zyx()
    vals_nl = _sample_trilinear(phi_nl.ravel(), (s16, s16, s16), pts_nl)
    assert np.allclose(vals_nl, np.rint(vals_nl), atol=1e-5)
    cfg_58 = dataclasses.replace(cfg_3, max_spacing_vox=5.8)
    assert extract_rays_from_tile(phi_nl, bp_0, q_zero, fg_all, (0, 0, 0), _umbilicus(-2.0, -3.0), cfg_58).num_rays == 0

    # 3. Exact analytical cubic derivative rejects tiny 2^-42 reversal AND non-strict plateau at x=6..7.
    phi_tiny_rev = (xx16 / 4.0).astype(np.float64)
    phi_tiny_rev[:, :, 7] = 1.5 - 2.0**-42
    assert extract_rays_from_tile(phi_tiny_rev, bp_0, q_zero, fg_all, (0, 0, 0), _umbilicus(-2.0, -3.0), cfg_3).num_rays == 0
    phi_plat = (xx16 / 4.0).astype(np.float64)
    phi_plat[:, :, 7] = 1.5
    assert extract_rays_from_tile(phi_plat, bp_0, q_zero, fg_all, (0, 0, 0), _umbilicus(-2.0, -3.0), cfg_3).num_rays == 0

    # 4. Global-first floor check rejects crossings with negative global y (-1e-18) when origin=(0,-1,0), fg=(y>=1).
    fg_yge1 = yy16 >= 1
    st_neg_g = extract_rays_from_tile(
        xx16 / 4.0, bp_0, q_zero, fg_yge1, (0, -1, 0), _umbilicus(1e-16, -99.0), cfg_3
    )
    if st_neg_g.num_rays > 0:
        assert float(st_neg_g.crossing_positions_zyx()[:, 1].min()) >= 0.0
    else:
        assert st_neg_g.num_rays == 0

    # 5. Opposite-sign simultaneous plane crossing at exact point (y=6, x=8) catches fg[:,6,8]=False.
    fg_diag = np.ones((s16, s16, s16), dtype=bool)
    fg_diag[:, 6, 8] = False
    bp_y0 = np.full((s16, s16, s16), 0.4, dtype=np.float32)
    bp_y0[:, 0, :] = 1.0
    cfg_12 = WSMRayConfig(margin=1, ray_stride=12, band_thresh=0.35, min_crossings_per_ray=3)
    st_diag = extract_rays_from_tile(yy16 / 4.0, bp_y0, q_zero, fg_diag, (0, 0, 0), _umbilicus(0.0, 14.0), cfg_12)
    assert st_diag.num_rays == 0

    # 6. Exact integer-cell active-corner NaN check catches NaN at [:,33,31] on a 2^-48 wide cell.
    s36 = 36
    _, _, xx36 = np.meshgrid(np.arange(s36), np.arange(s36), np.arange(s36), indexing="ij")
    phi_36 = (xx36 / 4.0).astype(np.float64)
    phi_36[:, 33, 31] = np.nan
    p0_36 = np.array([[1.0, 31.75 + 2.0**-48, 31.75]], dtype=np.float64)
    p1_36 = np.array([[1.0 + float(np.sqrt(0.5)), 32.25, 32.25]], dtype=np.float64)
    assert not bool(_segment_phi_monotone_ok(phi_36.ravel(), (s36, s36, s36), False, p0_36, p1_36)[0])


def test_v10_edge_case_regressions() -> None:
    from vesuvius_windsync.wsm_bridge import _segment_fg_ok, _segment_phi_monotone_ok

    s16 = 16
    _, _, xx16 = np.meshgrid(np.arange(s16), np.arange(s16), np.arange(s16), indexing="ij")
    q_zero = np.zeros((5, s16, s16, s16), dtype=np.float32)
    fg_all = np.ones((s16, s16, s16), dtype=bool)
    bp_0 = np.full((s16, s16, s16), 0.4, dtype=np.float32)
    bp_0[:, :, 0] = 1.0
    cfg_3 = WSMRayConfig(margin=1, ray_stride=16, band_thresh=0.35, min_crossings_per_ray=3)

    # 1. Shallow 2^-44 slope converges by bracket width (true spacing ~2.667 < min_spacing_vox=3 -> rejected).
    eps = 2.0**-44
    prof = [0.0, 1.0 - 9.0 * eps, 1.0 + eps, 1.5, 2.5, 2.75, 3.25] + [3.25] * (s16 - 7)
    phi_sh = np.broadcast_to(np.array(prof, dtype=np.float64).reshape(1, 1, s16), (s16, s16, s16)).copy()
    assert extract_rays_from_tile(phi_sh, bp_0, q_zero, fg_all, (0, 0, 0), _umbilicus(-3.0, -2.0), cfg_3).num_rays == 0

    # 2. Global-space ray marching catches sub-ULP negative y=-1e-18*t hitting local fg[:,0,6]=False or NaN.
    fg_y06 = np.ones((s16, s16, s16), dtype=bool)
    fg_y06[:, 0, 6] = False
    assert extract_rays_from_tile(xx16 / 4.0, bp_0, q_zero, fg_y06, (0, -1, 0), _umbilicus(1e-16, -99.0), cfg_3).num_rays == 0
    phi_y06 = (xx16 / 4.0).astype(np.float64)
    phi_y06[:, 0, 6] = np.nan
    assert extract_rays_from_tile(phi_y06, bp_0, q_zero, fg_all, (0, -1, 0), _umbilicus(1e-16, -99.0), cfg_3).num_rays == 0

    # 3. Rational DDA tie-breaker separates binary64-colliding ratios at (1.5, 1.5+2^-52) -> (2.0625, 2.0625).
    p0_tie = np.array([[[1.5, 1.5, 1.5 + 2.0**-52]]], dtype=np.float64)
    p1_tie = np.array([[[1.5, 2.0625, 2.0625]]], dtype=np.float64)
    fg_tie = np.ones((6, 6, 6), dtype=bool)
    fg_tie[:, 1, 2] = False
    fg_x2 = fg_tie[:, :, :-1] & fg_tie[:, :, 1:]
    fg_xy2 = fg_x2[:, :-1, :] & fg_x2[:, 1:, :]
    fg_cube_tie = fg_xy2[:-1, :, :] & fg_xy2[1:, :, :]
    assert not bool(
        _segment_fg_ok(
            fg_tie.ravel(), fg_cube_tie, (6, 6, 6), p0_tie, p1_tie,
            np.ones((1, 1), dtype=bool), np.ones((1, 1), dtype=bool),
        )[0, 0]
    )
    _, _, xx6 = np.meshgrid(np.arange(6), np.arange(6), np.arange(6), indexing="ij")
    phi_tie = (xx6 / 4.0).astype(np.float64)
    phi_tie[:, 1, 3] = np.nan
    assert not bool(_segment_phi_monotone_ok(phi_tie.ravel(), (6, 6, 6), False, p0_tie[0], p1_tie[0])[0])

    # 4. Exact rational derivative catches binary64-cancelling -2^-56 initial reversal in a 2x2x2 cell.
    cell = np.array([0.0, -1.0, -(2.0**-56), -1.0, 1.0, 0.0, 2.0, 1.0], dtype=np.float64)
    p0_c = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
    p1_c = np.array([[0.5, float(np.sqrt(0.5)), 0.5]], dtype=np.float64)
    assert not bool(_segment_phi_monotone_ok(cell, (2, 2, 2), True, p0_c, p1_c)[0])


def test_v11_edge_case_regressions() -> None:
    from vesuvius_windsync.wsm_bridge import (
        _find_trilinear_crossing_frac,
        _segment_fg_ok,
        _segment_phi_monotone_ok,
    )

    s16 = 16
    _, yy16, xx16 = np.meshgrid(np.arange(s16), np.arange(s16), np.arange(s16), indexing="ij")
    q_zero = np.zeros((5, s16, s16, s16), dtype=np.float32)
    bp_0 = np.full((s16, s16, s16), 0.4, dtype=np.float32)
    bp_0[:, :, 0] = 1.0
    cfg_3 = WSMRayConfig(margin=1, ray_stride=16, band_thresh=0.35, min_crossings_per_ray=3)

    # 1. orient_tile_phase_outward broadcasts dx along x (not y): y<8, x>8 with umbilicus=(8,8) gives +1.
    fg_q1 = (yy16 < 8) & (xx16 > 8)
    _, sign_q1 = orient_tile_phase_outward(
        xx16.astype(np.float64), np.ones((s16, s16, s16), dtype=np.float32), fg_q1, (0, 0, 0), _umbilicus(8.0, 8.0)
    )
    assert sign_q1 == 1.0

    # 2. Anchor-relative marching catches sub-ULP dy=-2.22e-18 at nonzero anchor y=1 (origin=(0,0,0)).
    fg_y06 = np.ones((s16, s16, s16), dtype=bool)
    fg_y06[:, 0, 6] = False
    st_sub = extract_rays_from_tile(
        xx16 / 4.0, bp_0, q_zero, fg_y06, (0, 0, 0), _umbilicus(1.0 + 2.0**-52, -99.0), cfg_3
    )
    assert st_sub.num_rays == 0

    # 3. No rounded anti-diagonal shortcut: p0=(1,3.5,1.5-2^-52) -> p1=(1,4.0625,0.9375) visits [:,3,0].
    p0_ad = np.array([[[1.0, 3.5, 1.5 - 2.0**-52]]], dtype=np.float64)
    p1_ad = np.array([[[1.0, 4.0625, 0.9375]]], dtype=np.float64)
    fg_ad = np.ones((6, 6, 6), dtype=bool)
    fg_ad[:, 3, 0] = False
    fg_x2 = fg_ad[:, :, :-1] & fg_ad[:, :, 1:]
    fg_xy2 = fg_x2[:, :-1, :] & fg_x2[:, 1:, :]
    fg_cube_ad = fg_xy2[:-1, :, :] & fg_xy2[1:, :, :]
    assert not bool(
        _segment_fg_ok(
            fg_ad.ravel(), fg_cube_ad, (6, 6, 6), p0_ad, p1_ad,
            np.ones((1, 1), dtype=bool), np.ones((1, 1), dtype=bool),
        )[0, 0]
    )
    _, yy6, _ = np.meshgrid(np.arange(6), np.arange(6), np.arange(6), indexing="ij")
    phi_ad = yy6.astype(np.float64)
    phi_ad[:, 3, 0] = np.nan
    assert not bool(_segment_phi_monotone_ok(phi_ad.ravel(), (6, 6, 6), False, p0_ad[0], p1_ad[0])[0])

    # 4. Endpoint-rounded ratio (u_y -> 1.0 when plane_g_y != p1_y=-2^-56) still triggers exact DDA.
    p0_ep = np.array([[[1.0, 0.5, 1.5]]], dtype=np.float64)
    p1_ep = np.array([[[1.0, -(2.0**-56), 2.0]]], dtype=np.float64)
    osh_ep = np.array([0, -1, 0], dtype=np.int64)
    fg_ep = np.ones((6, 6, 6), dtype=bool)
    fg_ep[:, 0, 1] = False
    fg_x2 = fg_ep[:, :, :-1] & fg_ep[:, :, 1:]
    fg_xy2 = fg_x2[:, :-1, :] & fg_x2[:, 1:, :]
    fg_cube_ep = fg_xy2[:-1, :, :] & fg_xy2[1:, :, :]
    assert not bool(
        _segment_fg_ok(
            fg_ep.ravel(), fg_cube_ep, (6, 6, 6), p0_ep, p1_ep,
            np.ones((1, 1), dtype=bool), np.ones((1, 1), dtype=bool), origin_shift=osh_ep,
        )[0, 0]
    )
    phi_ep = np.broadcast_to(np.arange(6, dtype=np.float64).reshape(1, 1, 6), (6, 6, 6)).copy()
    phi_ep[:, 0, 1] = np.nan
    assert not bool(_segment_phi_monotone_ok(phi_ep.ravel(), (6, 6, 6), False, p0_ep[0], p1_ep[0], origin_shift=osh_ep)[0])

    # 5. Exact rational residual check in _find_trilinear_crossing_frac finds 256/513 (not rounded 0.5).
    e45 = 2.0**-45
    _, _, xx2 = np.meshgrid(np.arange(2), np.arange(2), np.arange(2), indexing="ij")
    phi_r = (1.0 - e45) + (4.0 * e45 + 2.0**-52) * xx2.astype(np.float64)
    p0_r = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
    dp_r = np.array([[0.0, float(np.sqrt(0.75)), 0.5]], dtype=np.float64)
    u_r = _find_trilinear_crossing_frac(
        phi_r.ravel(), (2, 2, 2), True, p0_r, dp_r,
        np.array([1.0 - e45]), np.array([1.0 + e45]), np.array([1.0]),
    )
    assert abs(float(u_r[0]) - (256.0 / 513.0)) < 1e-9


def test_v12_edge_case_regressions() -> None:
    from vesuvius_windsync.wsm_bridge import _find_trilinear_crossing_frac, _segment_fg_ok

    s16 = 16
    _, yy16, xx16 = np.meshgrid(np.arange(s16), np.arange(s16), np.arange(s16), indexing="ij")
    q_zero = np.zeros((5, s16, s16, s16), dtype=np.float32)
    fg_all = np.ones((s16, s16, s16), dtype=bool)
    bp_0 = np.full((s16, s16, s16), 0.4, dtype=np.float32)
    bp_0[:, :, 0] = 1.0
    cfg_3 = WSMRayConfig(margin=1, ray_stride=16, band_thresh=0.35, min_crossings_per_ray=3)

    # 1. Monotonicity checked on raw unshifted ph preserves -2^-56 reversal on phi = x/4 - 1.5.
    phi_rev = (xx16 / 4.0) - 1.5
    phi_rev[:, 6, 7] = -(2.0**-56)
    assert extract_rays_from_tile(phi_rev, bp_0, q_zero, fg_all, (0, 0, 0), _umbilicus(-1.0, -1.0), cfg_3).num_rays == 0

    # 2. Exact rational endpoint check rejects nonexistent level-3 root when rounded interpolation reports 3.
    phi_no3 = np.minimum(xx16, 12).astype(np.float64) / 4.0
    phi_no3[:, 0, :] *= 0.5
    assert (
        extract_rays_from_tile(phi_no3, bp_0, q_zero, fg_all, (0, 0, 0), _umbilicus(1.0 + 2.0**-52, -99.0), cfg_3).num_rays
        == 0
    )

    # 3. IVT cancellation-band guard finds exact u = 3/5 (not rounded 2/3) on 2^-52 volume.
    e52 = 2.0**-52
    vol_e = np.broadcast_to(np.array([[[1.0, -1.0 - 3.0 * e52], [e52, e52]]], dtype=np.float64), (2, 2, 2)).copy()
    u_e = _find_trilinear_crossing_frac(
        vol_e.ravel(), (2, 2, 2), True,
        np.array([[0.0, 0.0, 0.5]]), np.array([[0.0, 1.0, 0.0]]),
        np.array([-2.0 * e52]), np.array([e52]), np.array([0.0]),
    )
    assert abs(float(u_e[0]) - 0.6) < 1e-9

    # 4. Divide-after-multiply target stepping hits exact (25, 18) with coord_scale=25 and rejects fg[:,25,18]=False.
    s32 = 32
    _, yy32, _ = np.meshgrid(np.arange(s32), np.arange(s32), np.arange(s32), indexing="ij")
    q32 = np.zeros((5, s32, s32, s32), dtype=np.float32)
    fg32 = np.ones((s32, s32, s32), dtype=bool)
    fg32[:, 25, 18] = False
    bp32 = np.full((s32, s32, s32), 0.4, dtype=np.float32)
    bp32[:, 0, :] = 1.0
    cfg_25 = WSMRayConfig(margin=1, ray_stride=24, band_thresh=0.35, min_crossings_per_ray=3, coord_scale=25.0)
    st32 = extract_rays_from_tile(yy32 / 4.0, bp32, q32, fg32, (0, 0, 0), _umbilicus(-23.0, 639.0), cfg_25)
    # Ray from (1,1,25) hits fg[:,25,18]=False at t=25 and must NOT stitch y=28 across the hole.
    if st32.num_rays > 0:
        pts32 = st32.crossing_positions_zyx()
        ridx32 = np.repeat(np.arange(st32.num_rays), st32.lengths)
        for ri in range(st32.num_rays):
            if abs(float(st32.origin[ri, 1]) - 25.0) < 1e-3 and abs(float(st32.origin[ri, 2]) - 625.0) < 1e-3:
                ys = pts32[ridx32 == ri, 1]
                assert not (float(ys.min()) < 25.0 * 25.0 and float(ys.max()) > 25.0 * 25.0)

    # 5. Rational DDA corrects false rejection when rounded simultaneous ratios fabricate a visit to fg[:,4,1]=False.
    p0_ad = np.array([[[1.0, 3.5, 1.5 - 2.0**-52]]], dtype=np.float64)
    p1_ad = np.array([[[1.0, 4.0625, 0.9375]]], dtype=np.float64)
    fg_ok = np.ones((6, 6, 6), dtype=bool)
    fg_ok[:, 4, 1] = False
    fg_x2 = fg_ok[:, :, :-1] & fg_ok[:, :, 1:]
    fg_xy2 = fg_x2[:, :-1, :] & fg_x2[:, 1:, :]
    fg_cube_ok = fg_xy2[:-1, :, :] & fg_xy2[1:, :, :]
    assert bool(
        _segment_fg_ok(
            fg_ok.ravel(), fg_cube_ok, (6, 6, 6), p0_ad, p1_ad,
            np.ones((1, 1), dtype=bool), np.ones((1, 1), dtype=bool),
        )[0, 0]
    )

    # 6. Split integer+frac spacing preserves exact spacing == 3.0 (never 2.9999999999999996 < min_spacing_vox=3).
    prof_3 = [0.0]
    for n_i in range(5):
        prof_3.extend([n_i - 0.125, n_i + 0.25, n_i + 0.5])
    phi_sp3 = np.broadcast_to(np.array(prof_3[:s16], dtype=np.float64).reshape(1, 1, s16), (s16, s16, s16)).copy()
    st_sp3 = extract_rays_from_tile(phi_sp3, bp_0, q_zero, fg_all, (0, 0, 0), _umbilicus(1.0, -99.0), cfg_3)
    assert st_sp3.num_rays == 1


def test_v13_edge_case_regressions(monkeypatch) -> None:
    import vesuvius_windsync.wsm_bridge as _wb
    from vesuvius_windsync.wsm_bridge import _find_trilinear_crossing_frac

    s16 = 16
    _, _, xx16 = np.meshgrid(np.arange(s16), np.arange(s16), np.arange(s16), indexing="ij")
    q_zero = np.zeros((5, s16, s16, s16), dtype=np.float32)
    fg_all = np.ones((s16, s16, s16), dtype=bool)
    bp_0 = np.full((s16, s16, s16), 0.4, dtype=np.float32)
    bp_0[:, :, 0] = 1.0
    cfg_3 = WSMRayConfig(margin=1, ray_stride=16, band_thresh=0.35, min_crossings_per_ray=3)

    # 1. Exact rational residual on raw unshifted ph rejects nonexistent level-3 root when raw phi < 0.
    phi_neg = np.minimum(xx16, 12).astype(np.float64) / 4.0 - 3.0
    phi_neg[:, :, 12:] = -(2.0**-56)
    assert extract_rays_from_tile(phi_neg, bp_0, q_zero, fg_all, (0, 0, 0), _umbilicus(1.0, -99.0), cfg_3).num_rays == 0

    # 2. Rounded left-endpoint recovery retains all 3 genuine crossings when phi_a rounds up to integer.
    phi_rec = (xx16 / 4.0).astype(np.float64)
    phi_rec[:, 2, :] = xx16[:, 2, :] / 8.0
    st_rec = extract_rays_from_tile(
        phi_rec, bp_0, q_zero, fg_all, (0, 0, 0), _umbilicus(1.0 - 2.0**-52, -99.0), cfg_3
    )
    assert st_rec.num_rays == 1 and st_rec.num_crossings == 3

    # 3. Corner-scaled eps_z finds exact root 0.6 even when 2^-52 volume is scaled by 4096 with kk=0.
    e52 = 2.0**-52
    vol_4k = (
        4096.0
        * np.broadcast_to(np.array([[[1.0, -1.0 - 3.0 * e52], [e52, e52]]], dtype=np.float64), (2, 2, 2)).copy()
    )
    u_4k = _find_trilinear_crossing_frac(
        vol_4k.ravel(), (2, 2, 2), True,
        np.array([[0.0, 0.0, 0.5]]), np.array([[0.0, 1.0, 0.0]]),
        np.array([-2.0 * 4096.0 * e52]), np.array([4096.0 * e52]), np.array([0.0]),
    )
    assert abs(float(u_4k[0]) - 0.6) < 1e-9

    # 4. Exact rational target-space endpoints catch simultaneous crossing of fg[:,4,9]=False at t=7.25 (scale=29).
    s20 = 20
    _, yy20, _ = np.meshgrid(np.arange(s20), np.arange(s20), np.arange(s20), indexing="ij")
    n29 = np.array([21.0, 12.0, -16.0], dtype=np.float32) / 29.0
    q20 = _q_from_normals(np.broadcast_to(n29, (s20, s20, s20, 3)))
    fg20 = np.ones((s20, s20, s20), dtype=bool)
    fg20[:, 4, 9] = False
    bp20 = np.full((s20, s20, s20), 0.4, dtype=np.float32)
    bp20[:, 0, :] = 1.0
    cfg_29 = WSMRayConfig(
        margin=1, ray_stride=12, band_thresh=0.35, min_crossings_per_ray=3,
        coord_scale=29.0, cone_angles_deg=(0.0,), axial_tilt_deg=0.0, include_radial=False,
    )
    st29 = extract_rays_from_tile(yy20 / 3.0, bp20, q20, fg20, (0, 0, 0), _umbilicus(17.0, 393.0), cfg_29)
    assert st29.num_rays == 0

    # 5. Discriminating scale=29 exact_ray phi-DDA test: NaNs at phi[:,5,10] and phi[:,3,8] lie
    # ONLY on the zero-width cells (4,9) and (3,8) fabricated by binary64 /scale rounding at t=7.25;
    # exact rational target-space traversal skips both zero-width cells and retains the 3-crossing ray.
    phi20_z = (yy20 / 3.0).astype(np.float64)
    phi20_z[:, 5, 10] = np.nan
    phi20_z[:, 3, 8] = np.nan
    st29_z = extract_rays_from_tile(
        phi20_z, bp20, q20, np.ones((s20, s20, s20), dtype=bool), (0, 0, 0), _umbilicus(17.0, 393.0), cfg_29
    )
    assert st29_z.num_rays == 1 and st29_z.num_crossings == 3
    _orig_mono = _wb._segment_phi_monotone_ok
    monkeypatch.setattr(_wb, "_segment_phi_monotone_ok", lambda *a, **kw: _orig_mono(*a, **{**kw, "exact_ray_rows": None}))
    st29_z_off = extract_rays_from_tile(
        phi20_z, bp20, q20, np.ones((s20, s20, s20), dtype=bool), (0, 0, 0), _umbilicus(17.0, 393.0), cfg_29
    )
    monkeypatch.setattr(_wb, "_segment_phi_monotone_ok", _orig_mono)
    assert st29_z_off.num_rays == 0

    # 6. Rounded left-endpoint recovery also holds under non-unit coord_scale=29.0.
    st_rec_29 = extract_rays_from_tile(
        phi_rec, bp_0, q_zero, fg_all, (0, 0, 0), _umbilicus((1.0 - 2.0**-52) * 29.0, -99.0 * 29.0),
        dataclasses.replace(cfg_3, coord_scale=29.0),
    )
    assert st_rec_29.num_rays == 1 and st_rec_29.num_crossings == 3


def test_v14_edge_case_regressions() -> None:
    # 0. WSMRayConfig axial_tilt_deg bound and error message agree ([0, 90]).
    with pytest.raises(ValueError, match=r"\[0, 90\]"):
        WSMRayConfig(axial_tilt_deg=-15.0)
    with pytest.raises(ValueError, match=r"\[0, 90\]"):
        WSMRayConfig(axial_tilt_deg=-0.5)

    # 1. Scale-invariant _has_near_u_tie catches forbidden fg[:,6,37]=False at t=65.25 on 64^3 (scale=29).
    s64 = 64
    _, _, xx64 = np.meshgrid(np.arange(s64), np.arange(s64), np.arange(s64), indexing="ij")
    n64 = np.array([21.0, -12.0, 16.0], dtype=np.float64) / 29.0
    q64 = _q_from_normals(np.broadcast_to(n64.astype(np.float32), (s64, s64, s64, 3)))
    fg64 = np.ones((s64, s64, s64), dtype=bool)
    fg64[:, 6, 37] = False
    bp64 = np.full((s64, s64, s64), 0.4, dtype=np.float32)
    bp64[:, :, 0] = 1.0
    cfg_64 = WSMRayConfig(
        margin=1, ray_stride=32, band_thresh=0.35, min_crossings_per_ray=3,
        coord_scale=29.0, cone_angles_deg=(0.0,), axial_tilt_deg=0.0, include_radial=False,
    )
    st64 = extract_rays_from_tile(xx64 / 4.0, bp64, q64, fg64, (0, 0, 0), _umbilicus(969.0, 13.0), cfg_64)
    if st64.num_rays > 0:
        pts64 = st64.crossing_positions_zyx()
        ridx64 = np.repeat(np.arange(st64.num_rays), st64.lengths)
        for ri in range(st64.num_rays):
            if abs(float(st64.origin[ri, 1]) - 33.0 * 29.0) < 1e-2 and abs(float(st64.origin[ri, 2]) - 29.0) < 1e-2:
                xs = pts64[ridx64 == ri, 2]
                assert not (float(xs.min()) < 37.0 * 29.0 and float(xs.max()) > 37.0 * 29.0)

    # 2. Exact rational floor(8.0 / 1.6) == 4 < margin=5 rejects background ray at y=8 (fg[:,4,:]=False).
    s32 = 32
    _, _, xx32 = np.meshgrid(np.arange(s32), np.arange(s32), np.arange(s32), indexing="ij")
    q32 = np.zeros((5, s32, s32, s32), dtype=np.float32)
    fg32 = np.ones((s32, s32, s32), dtype=bool)
    fg32[:, 4, :] = False
    bp32 = np.full((s32, s32, s32), 0.4, dtype=np.float32)
    bp32[:, :, 0] = 1.0
    cfg_16 = WSMRayConfig(
        margin=5, ray_stride=32, band_thresh=0.35, min_crossings_per_ray=3, coord_scale=1.6,
    )
    st_16 = extract_rays_from_tile(xx32 / 4.0, bp32, q32, fg32, (0, 0, 0), _umbilicus(8.0, -100.0), cfg_16)
    assert st_16.num_rays == 0

    # 3. Two-sided near-integer reconciliation recovers level-2 crossing at t=12 (1.9999999999999998) with scale=5.
    s16 = 16
    _, _, xx16 = np.meshgrid(np.arange(s16), np.arange(s16), np.arange(s16), indexing="ij")
    q16 = np.zeros((5, s16, s16, s16), dtype=np.float32)
    fg16 = np.ones((s16, s16, s16), dtype=bool)
    bp16 = np.full((s16, s16, s16), 0.4, dtype=np.float32)
    bp16[:, :, 0] = 1.0
    prof_s5 = np.array(
        [0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1, 1.125, 1.625, 2.25, 2.5, 2.875, 3.375, 3.5],
        dtype=np.float64,
    )
    phi_s5 = np.broadcast_to(prof_s5.reshape(1, 1, s16), (s16, s16, s16)).copy()
    cfg_s5 = WSMRayConfig(margin=1, ray_stride=16, band_thresh=0.35, min_crossings_per_ray=3, coord_scale=5.0)
    st_s5 = extract_rays_from_tile(phi_s5, bp16, q16, fg16, (0, 0, 0), _umbilicus(2.0, 1.0), cfg_s5)
    assert st_s5.num_rays == 1 and st_s5.num_crossings == 3

    # 4. Raw rational check prevents centering-rounded zero diff (phi[:,:,7]=2^-56) from splitting a monotone ray.
    phi_inc = (xx16 / 4.0) - 1.5
    phi_inc[:, :, 7] = 2.0**-56
    cfg_1 = WSMRayConfig(margin=1, ray_stride=16, band_thresh=0.35, min_crossings_per_ray=3)
    st_inc = extract_rays_from_tile(phi_inc, bp16, q16, fg16, (0, 0, 0), _umbilicus(1.0, -99.0), cfg_1)
    assert st_inc.num_rays == 1 and st_inc.num_crossings == 3

    # 5. Exact algebraic root-difference check accepts exact spacing == 3.0 despite shallow first bracket (e=2^-12).
    e12 = 2.0**-12
    prof_sp = [0.0, 1.0 - e12, 1.0 + 2.0 * e12, 1.5, 1.875, 2.25, 2.5, 2.875, 3.25]
    prof_sp.extend([3.25] * (s16 - len(prof_sp)))
    phi_sp = np.broadcast_to(np.array(prof_sp, dtype=np.float64).reshape(1, 1, s16), (s16, s16, s16)).copy()
    cfg_sp = WSMRayConfig(
        margin=1, ray_stride=16, band_thresh=0.35, min_crossings_per_ray=3, min_dphi=0.0, min_spacing_vox=3.0
    )
    st_sp = extract_rays_from_tile(phi_sp, bp16, q16, fg16, (0, 0, 0), _umbilicus(1.0, -99.0), cfg_sp)
    assert st_sp.num_rays == 1 and st_sp.num_crossings == 3


def test_v15_edge_case_regressions() -> None:
    import math
    from fractions import Fraction
    from vesuvius_windsync.wsm_bridge import (
        _exact_cell_cubic_monotone_fraction,
        _exact_cell_residual_poly,
        _exact_root_diff_cmp,
        _poly_gcd,
    )

    # 1. Exact endpoint floor reconciliation in _segment_fg_ok catches fg[:,6,7]=False at t=8.5
    #    with origin=(-1,-1,-1), scale=1.6 (8/1.6 rounds up to 5 in float64 while exact floor is 4).
    s16 = 16
    _, _, xx16 = np.meshgrid(np.arange(s16), np.arange(s16), np.arange(s16), indexing="ij")
    q16 = np.zeros((5, s16, s16, s16), dtype=np.float32)
    fg16_h = np.ones((s16, s16, s16), dtype=bool)
    fg16_h[:, 6, 7] = False
    bp16 = np.full((s16, s16, s16), 0.4, dtype=np.float32)
    bp16[:, :, 0] = 1.0
    cfg_16_1 = WSMRayConfig(margin=1, ray_stride=16, band_thresh=0.35, min_crossings_per_ray=3, coord_scale=1.6)
    st_fg = extract_rays_from_tile(
        xx16 / 4.25, bp16, q16, fg16_h, (-1, -1, -1), _umbilicus(-5.0, -math.sqrt(39.0)), cfg_16_1
    )
    assert st_fg.num_rays == 0

    # 2. Active NaN exposed by exact rational 1.5/0.3 > 5 returns invalid sample instead of ValueError.
    s32 = 32
    _, _, xx32 = np.meshgrid(np.arange(s32), np.arange(s32), np.arange(s32), indexing="ij")
    phi_nan3 = (xx32 / 5.0).astype(np.float64)
    phi_nan3[:, 6, :] = np.nan
    bp32 = np.full((s32, s32, s32), 0.4, dtype=np.float32)
    bp32[:, :, 0] = 1.0
    cfg_03 = WSMRayConfig(margin=5, ray_stride=32, band_thresh=0.35, min_crossings_per_ray=3, coord_scale=0.3)
    st_nan3 = extract_rays_from_tile(
        phi_nan3, bp32, np.zeros((5, s32, s32, s32), dtype=np.float32), np.ones((s32, s32, s32), dtype=bool),
        (0, 0, 0), _umbilicus(1.5, -100.0), cfg_03,
    )
    assert st_nan3.num_rays == 0

    # 3. Near-axis seed (dist=2^-21 <= 1e-6) must NOT emit an unnormalized barren radial ray.
    cfg_ax = WSMRayConfig(
        margin=1, ray_stride=16, max_ray_length=16, band_thresh=0.35, min_crossings_per_ray=3, min_spacing_vox=3.0
    )
    st_ax = extract_rays_from_tile(
        xx16 * float(2**19), bp16, q16, np.ones((s16, s16, s16), dtype=bool),
        (0, 0, 0), _umbilicus(1.0, 1.0 - 2.0**-21), cfg_ax,
    )
    assert st_ax.num_rays == 0

    # 4. Exact raw slope check rejects increment 0.25 + 2^-56 when max_dphi=0.25.
    phi_sl = (xx16 / 4.0) - 1.0
    phi_sl[:, :, 4] = 2.0**-56
    cfg_sl = WSMRayConfig(
        margin=1, ray_stride=16, band_thresh=0.35, min_crossings_per_ray=3, max_dphi=0.25
    )
    st_sl = extract_rays_from_tile(
        phi_sl, bp16, q16, np.ones((s16, s16, s16), dtype=bool), (0, 0, 0), _umbilicus(1.0, -99.0), cfg_sl
    )
    assert st_sl.num_rays == 0

    # 5. Strictly increasing cubic (2s-1)^3 with isolated midpoint derivative zero is accepted,
    #    while constant plateaus are still rejected.
    zz2, yy2, xx2 = np.meshgrid(np.arange(2), np.arange(2), np.arange(2), indexing="ij")
    c_cub = tuple(float(v) for v in ((3.0 * zz2 - 0.5) * (1.5 * yy2 - 0.5) * (1.5 * xx2 - 0.5)).ravel())
    assert _exact_cell_cubic_monotone_fraction(
        c_cub, Fraction(0), Fraction(0), Fraction(0), Fraction(1, 3), Fraction(2, 3), Fraction(2, 3)
    )
    assert not _exact_cell_cubic_monotone_fraction(
        (1.0,) * 8, Fraction(0), Fraction(0), Fraction(0), Fraction(1, 3), Fraction(2, 3), Fraction(2, 3)
    )

    # 6. _exact_root_diff_cmp restricts polynomial GCD to the intersected root interval:
    #    two bilinear cells sharing an EXACT out-of-cell root v=-e/(1-e) (e=2^-10, 4-e^2 exact in float64)
    #    must NOT falsely compare equal.
    e10 = 2.0**-10
    vol_gcd1 = np.zeros((2, 3, 3), dtype=np.float64)
    vol_gcd2 = np.zeros((2, 3, 3), dtype=np.float64)
    for yi in (0, 1):
        for xi in (0, 1):
            vol_gcd1[:, yi, xi] = (1.0 + 2.0 * yi) * (3.0 * e10 + 2.0 * (1.0 - e10) * (xi - 1.0))
            vol_gcd2[:, yi, xi] = -10.0 + (yi + xi)
    for yi in (1, 2):
        for xi in (1, 2):
            ly, lx = yi - 1, xi - 1
            vol_gcd2[:, yi, xi] = 4.0 * ly * lx - (e10 * e10) * (3.0 - 2.0 * ly) * (3.0 - 2.0 * lx)
            if not (yi == 1 and xi == 1):
                vol_gcd1[:, yi, xi] = 10.0 + (ly + lx)
    p0_g = np.array([0.0, 0.5, 0.5], dtype=np.float64)
    dp_g = np.array([0.0, 1.0, 1.0], dtype=np.float64)
    osh0 = np.zeros(3, dtype=np.int64)
    vol_both = np.zeros((2, 6, 3), dtype=np.float64)
    vol_both[:, 0:3, :] = vol_gcd1
    vol_both[:, 3:6, :] = vol_gcd2
    p1_g = _exact_cell_residual_poly(
        vol_both.ravel(), (2, 6, 3), p0_g, dp_g, Fraction(1, 4), 0.0, osh0,
        phase_sign=1.0, raw_shift=0.0, c_ridge=0.0, exact_ray=None,
    )
    p2_g = _exact_cell_residual_poly(
        vol_both.ravel(), (2, 6, 3), np.array([0.0, 3.5, 0.5], dtype=np.float64), dp_g, Fraction(3, 4), 0.0, osh0,
        phase_sign=1.0, raw_shift=0.0, c_ridge=0.0, exact_ray=None,
    )
    assert p1_g is not None and p2_g is not None and len(_poly_gcd(p1_g, p2_g)) == 2
    rt_g1 = (p0_g, dp_g, 0.0, osh0, None)
    rt_g2 = (np.array([0.0, 3.5, 0.5], dtype=np.float64), dp_g, 0.0, osh0, None)
    assert _exact_root_diff_cmp(
        vol_both.ravel(), (2, 6, 3), rt_g1, rt_g2, Fraction(0),
        phase_sign=1.0, raw_shift=0.0, c_ridge=0.0,
    ) == 1

    # 7. _exact_root_diff_cmp has NO 256-iteration cap: roots separated by < 2^-256 (e=2^-300) separate cleanly.
    # Bilinear p1(y, x) = 0.25*y*x - 0.5*(1-y)*(1-x) and p2(y, x) = p1 - 2^-300 * y * (1-x) along y=x=u in [0,1].
    # At corner (yi=1, xi=0), p1 is 0.0 so -2^-300 is exact in binary64, giving p2(t) < p1(t) on (0, 1) => u2 > u1.
    e300 = 2.0**-300
    vol_sep = np.zeros((2, 4, 2), dtype=np.float64)
    for yi in (0, 1):
        for xi in (0, 1):
            p1_v = 0.25 * yi * xi - 0.5 * (1 - yi) * (1 - xi)
            vol_sep[:, yi, xi] = p1_v
            vol_sep[:, yi + 2, xi] = p1_v - (e300 if (yi == 1 and xi == 0) else 0.0)
    rt_s1 = (np.array([0.0, 0.0, 0.0]), np.array([0.0, 1.0, 1.0]), 0.0, osh0, None)
    rt_s2 = (np.array([0.0, 2.0, 0.0]), np.array([0.0, 1.0, 1.0]), 0.0, osh0, None)
    assert _exact_root_diff_cmp(
        vol_sep.ravel(), (2, 4, 2), rt_s1, rt_s2, Fraction(0),
        phase_sign=1.0, raw_shift=0.0, c_ridge=0.0,
    ) == 1


def test_v16_edge_case_regressions() -> None:
    s16 = 16
    _, _, xx16 = np.meshgrid(np.arange(s16), np.arange(s16), np.arange(s16), indexing="ij")
    q16 = np.zeros((5, s16, s16, s16), dtype=np.float32)
    bp16 = np.full((s16, s16, s16), 0.4, dtype=np.float32)
    bp16[:, :, 0] = 1.0
    fg16 = np.ones((s16, s16, s16), dtype=bool)

    # 1. Disabling ident shortcut for scale != 1 catches forbidden fg[:,6,5]=False hidden by rounded y==x tie.
    fg_t1 = fg16.copy()
    fg_t1[:, 6, 5] = False
    cfg_t1 = WSMRayConfig(margin=1, ray_stride=16, band_thresh=0.35, min_crossings_per_ray=3, coord_scale=0.3)
    assert (
        extract_rays_from_tile(xx16 / 4.0, bp16, q16, fg_t1, (0, 4, -1), _umbilicus(0.5, -1.0), cfg_t1).num_rays
        == 0
    )

    # 2. Exact rational active-corner check in _exact_dda_phi_row catches phi[6,11,11]=NaN when z=1.5/0.3 > 5,
    #    and _exact_cell_residual_poly / _exact_root_diff_cmp safely reject active NaN without ValueError.
    s32 = 32
    _, _, xx32 = np.meshgrid(np.arange(s32), np.arange(s32), np.arange(s32), indexing="ij")
    q32 = np.zeros((5, s32, s32, s32), dtype=np.float32)
    fg32 = np.ones((s32, s32, s32), dtype=bool)
    bp32 = np.full((s32, s32, s32), 0.4, dtype=np.float32)
    bp32[:, :, 0] = 1.0
    cfg_03 = WSMRayConfig(margin=5, ray_stride=32, band_thresh=0.35, min_crossings_per_ray=3, coord_scale=0.3)
    phi_z5 = (xx32 / 5.0).astype(np.float64)
    phi_z5[6, 11, 11] = np.nan
    st_z5 = extract_rays_from_tile(phi_z5, bp32, q32, fg32, (0, -5, -5), _umbilicus(-3.0, -4.0), cfg_03)
    # Active NaN at t=8.5 splits off t=6.25 so only the 3 clean post-NaN crossings [12.5, 18.75, 25.0] survive.
    assert st_z5.num_rays == 1 and st_z5.num_crossings == 3 and float(st_z5.crossing_t.min()) > 9.0
    phi_z5b = np.where(xx32 > 0, (xx32 + 0.25) / 4.0, 0.0).astype(np.float64)
    phi_z5b[6, 11, 11] = np.nan
    cfg_03b = dataclasses.replace(cfg_03, min_spacing_vox=1.2 / float(np.float32(0.24)))
    st_z5b = extract_rays_from_tile(phi_z5b, bp32, q32, fg32, (0, -5, -5), _umbilicus(-3.0, -4.0), cfg_03b)
    assert st_z5b.num_rays == 0

    # 3. Corner-scaled amb_slope catches true increment > 0.250000001 caused by phi[:,0,1:]=2^30 & dy=-2^-59.
    phi_c30 = np.where(xx16 == 0, 0.0, xx16 / 4.0 + 0.125).astype(np.float64)
    phi_c30[:, 0, 1:] = float(2**30)
    cfg_c30 = WSMRayConfig(
        margin=1, ray_stride=16, max_ray_length=16, band_thresh=0.35,
        min_crossings_per_ray=3, min_spacing_vox=3.0, max_dphi=0.250000001,
    )
    assert (
        extract_rays_from_tile(phi_c30, bp16, q16, fg16, (0, 0, 0), _umbilicus(1.0 + 2.0**-52, -127.0), cfg_c30).num_rays
        == 0
    )

    # 4. Exact rational anchor remainder anc_frac_t + corner-scaled sp_tol catches true spacing > 4.0 at origin y=999999.
    phi_a4 = np.where(xx16 == 0, 0.0, xx16 / 4.0 + 0.125).astype(np.float64)
    phi_a4[:, 2, 1:6] += 4096.0
    cfg_a4 = WSMRayConfig(
        margin=1, ray_stride=16, band_thresh=0.35, min_crossings_per_ray=3, coord_scale=0.3, max_spacing_vox=4.0
    )
    assert (
        extract_rays_from_tile(phi_a4, bp16, q16, fg16, (-1, 999999, -1), _umbilicus(300000.0, -1.0), cfg_a4).num_rays
        == 0
    )


def test_v17_edge_case_regressions() -> None:
    import math
    from vesuvius_windsync.wsm_bridge import _exact_dda_phi_row, _find_trilinear_crossing_frac

    s16 = 16
    zz16, yy16, xx16 = np.meshgrid(np.arange(s16), np.arange(s16), np.arange(s16), indexing="ij")
    q16 = np.zeros((5, s16, s16, s16), dtype=np.float32)
    fg16 = np.ones((s16, s16, s16), dtype=bool)
    bp16_y0 = np.full((s16, s16, s16), 0.4, dtype=np.float32)
    bp16_y0[:, 0, :] = 1.0

    # 1. Exact near-plane scaled phase & cmax reconciliation catches huge corner -2^52 at y=5 when 8/1.6 rounds to 5.
    phi_h = np.where(yy16 < 5, 0.0, np.where(yy16 == 5, -float(2**52), 0.875 + 0.5 * (yy16 - 6))).astype(np.float64)
    cfg_h = WSMRayConfig(
        margin=1, ray_stride=16, max_ray_length=17, band_thresh=0.35,
        min_crossings_per_ray=3, coord_scale=1.6, max_dphi=0.85,
    )
    assert (
        extract_rays_from_tile(phi_h, bp16_y0, q16, fg16, (-1, -1, -1), _umbilicus(-5.0, -math.sqrt(39.0)), cfg_h).num_rays
        == 0
    )

    # 2. Alternating secant+bisection converges kinked bracket within 1e-10 (not stalling at 5.66e-5).
    d_k = float(np.float32(1.058808 / 1.157216))
    vol_k = np.broadcast_to(
        np.array([1.0 - 2.0**-18, 1.0, 1.25], dtype=np.float64).reshape(1, 1, 3), (2, 2, 3)
    ).copy()
    u_k, ok_k, w_k = _find_trilinear_crossing_frac(
        vol_k.ravel(), (2, 2, 3), True,
        np.array([[0.0, 0.0, d_k]]), np.array([[0.0, 0.0, d_k]]),
        np.array([1.0 - 2.0**-18 * (1.0 - d_k)]), np.array([1.0 + 0.25 * (2.0 * d_k - 1.0)]),
        np.array([1.0]), return_valid=True, return_width=True,
    )
    assert bool(ok_k[0]) and float(w_k[0]) <= 1e-10 and abs(float(u_k[0]) - (1.0 / d_k - 1.0)) < 1e-9

    # 3. Stationary axis in _exact_dda_breakpoints_rat preserves actual coordinate P0=(1,2) (rejects plateau at z=0.5).
    phi_st = np.full((2, 2, 2), np.nan, dtype=np.float64)
    phi_st[:, :, 0] = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    assert not _exact_dda_phi_row(
        phi_st.ravel(), (2, 2, 2),
        np.array([0.5, 0.0, 0.0]), np.array([0.5, 1.0, 0.0]),
        np.zeros(3, dtype=np.int64), all_finite=False,
    )

    # 4. Exact rational half-integer nearest-band ownership selects y=4 (band=0) not y=3 (band=0.4) at t=6 (0.75/0.3 > 2.5).
    phi_nb = np.where(yy16 == 0, 0.0, yy16 / 2.0 + 0.125).astype(np.float64)
    bp_nb = np.zeros((s16, s16, s16), dtype=np.float32)
    bp_nb[:, 0, :] = 1.0
    bp_nb[:, 3, :] = 0.4
    bp_nb[:, 6, :] = 0.4
    cfg_nb = WSMRayConfig(
        margin=1, ray_stride=16, max_ray_length=13, band_thresh=0.35, min_crossings_per_ray=2, coord_scale=0.3
    )
    assert (
        extract_rays_from_tile(phi_nb, bp_nb, q16, fg16, (-1, -1, -1), _umbilicus(-5.0, -math.sqrt(119.0)), cfg_nb).num_rays
        == 0
    )

    # 5. Exact rational accumulator cell-boundary check bins z=3*0.3 into cell 1 (not cell 0) for origin=0.6, span=0.6, grid=2.
    acc_b = WSMNormalAccumulator((0.6, 0.0, 0.0), (0.6, 1.0, 1.0), (2, 1, 1), coord_scale=0.3)
    q_b = _q_from_normals(np.broadcast_to(np.array([1.0, 0.0, 0.0], np.float32), (2, 1, 1, 3)))
    acc_b.add_tile(q_b, np.ones((2, 1, 1), dtype=np.float32), np.ones((2, 1, 1), dtype=bool), (2, 0, 0), margin=0)
    assert float(acc_b.w_sum[0, 0, 0]) > 0.0 and float(acc_b.w_sum[1, 0, 0]) > 0.0

    # 6. min_outward_cos=0.0 still requires strictly positive outward radial projection (rejects z-normal with xy radial).
    q_z = _q_from_normals(np.broadcast_to(np.array([1.0, 0.0, 0.0], np.float32), (s16, s16, s16, 3)))
    bp_z0 = np.full((s16, s16, s16), 0.4, dtype=np.float32)
    bp_z0[0, :, :] = 1.0
    cfg_z0 = WSMRayConfig(
        margin=1, ray_stride=16, band_thresh=0.35, min_crossings_per_ray=3,
        cone_angles_deg=(0.0,), axial_tilt_deg=0.0, include_radial=False, min_outward_cos=0.0,
    )
    assert (
        extract_rays_from_tile(zz16 / 4.0, bp_z0, q_z, fg16, (0, 0, 0), _umbilicus(1.0, -99.0), cfg_z0).num_rays == 0
    )

    # 7. Long monotonic ray (>32768 crossings) splits cleanly without int16 crossing_level wrap-around.
    nx_big = 32772
    phi_big = np.broadcast_to(np.arange(nx_big, dtype=np.float64).reshape(1, 1, nx_big), (4, 4, nx_big))
    bp_big = np.ones((4, 4, nx_big), dtype=np.float32)
    q_big = np.zeros((5, 4, 4, nx_big), dtype=np.float32)
    fg_big = np.ones((4, 4, nx_big), dtype=bool)
    cfg_big = WSMRayConfig(
        margin=1, ray_stride=40000, max_ray_length=32770, band_thresh=0.35,
        min_crossings_per_ray=2, max_dphi=1.0, min_spacing_vox=0.5,
    )
    st_big = extract_rays_from_tile(phi_big, bp_big, q_big, fg_big, (0, 0, 0), _umbilicus(1.0, -99.0), cfg_big)
    assert st_big.num_rays == 2 and st_big.num_crossings == 32769
    assert int(st_big.crossing_level.min()) == 0 and int(st_big.crossing_level.max()) <= 32767
    for ri in range(st_big.num_rays):
        lv = st_big.crossing_level[st_big.offsets[ri] : st_big.offsets[ri + 1]]
        assert np.array_equal(lv, np.arange(lv.size, dtype=np.int16))


def test_v18_edge_case_regressions(tmp_path) -> None:
    zarr = pytest.importorskip("zarr")
    from vesuvius_windsync.wsm_bridge import _find_trilinear_crossing_frac

    # 1. Odd-symmetric circular centering makes phi=+x/4 and phi=-x/4 bit-equivariant (same rays & crossings).
    s12 = 12
    _, _, xx12 = np.meshgrid(np.arange(s12), np.arange(s12), np.arange(s12), indexing="ij")
    q12 = np.zeros((5, s12, s12, s12), dtype=np.float32)
    fg12 = np.ones((s12, s12, s12), dtype=bool)
    bp12 = np.where((xx12 % 4) == 1, 1.0, 0.0).astype(np.float32)
    cfg12 = WSMRayConfig(margin=1, ray_stride=16, band_thresh=0.35, min_crossings_per_ray=3)
    st_pos = extract_rays_from_tile(xx12 / 4.0, bp12, q12, fg12, (0, 0, 0), _umbilicus(1.0, -99.0), cfg12)
    st_neg = extract_rays_from_tile(-(xx12 / 4.0), bp12, q12, fg12, (0, 0, 0), _umbilicus(1.0, -99.0), cfg12)
    assert st_pos.num_rays == st_neg.num_rays and st_pos.num_crossings == st_neg.num_crossings
    assert np.allclose(st_pos.crossing_positions_zyx(), st_neg.crossing_positions_zyx(), atol=1e-6)

    # 2. Post-quantization outward projection check rejects directions whose float32 step becomes perpendicular.
    s16 = 16
    _, _, xx16 = np.meshgrid(np.arange(s16), np.arange(s16), np.arange(s16), indexing="ij")
    fg16 = np.ones((s16, s16, s16), dtype=bool)
    bp16 = np.full((s16, s16, s16), 0.4, dtype=np.float32)
    bp16[:, :, 0] = 1.0
    v_q = np.array([0.0, 1.0, 1.0 + 1e-8], dtype=np.float64)
    v_q /= np.linalg.norm(v_q)
    q_d = np.broadcast_to(
        np.array([
            v_q[0] * v_q[0] - 1.0 / 3.0,
            v_q[1] * v_q[1] - 1.0 / 3.0,
            v_q[0] * v_q[1],
            v_q[0] * v_q[2],
            v_q[1] * v_q[2],
        ], dtype=np.float64).reshape(5, 1, 1, 1),
        (5, s16, s16, s16),
    ).copy()
    cfg_q = WSMRayConfig(
        margin=1, ray_stride=16, band_thresh=0.35, min_crossings_per_ray=3,
        cone_angles_deg=(0.0,), axial_tilt_deg=0.0, include_radial=False, min_outward_cos=0.0,
    )
    assert extract_rays_from_tile(xx16 / 4.0, bp16, q_d, fg16, (0, 0, 0), _umbilicus(2.0, 0.0), cfg_q).num_rays == 0

    # 3. Default scaled accumulator in run_wsm_v3_bridge_on_zarr retains bbox z=5 at coord_scale=0.3 (5*0.3 < 1.5).
    vol_p = tmp_path / "z5.zarr"
    zarr.open_array(str(vol_p), mode="w", shape=(16, 16, 16), dtype="uint8", chunks=(16, 16, 16))[:] = 120
    _, _, coh_z5, _ = run_wsm_v3_bridge_on_zarr(
        vol_p, _StubWSM(), (5, 6, 0, 14, 0, 14), _umbilicus(7.0 * 0.3, 7.0 * 0.3),
        tile_size=16, stride=14, cfg=WSMRayConfig(margin=1, ray_stride=8, max_ray_length=12, coord_scale=0.3),
        device="cpu",
    )
    assert float(coh_z5.max()) > 0.5

    # 4. Exact 1D rational axis binning in WSMNormalAccumulator.add_tile places z=4000001 into cell 0 at origin=1200000.
    acc_hi = WSMNormalAccumulator((1200000.0, 0.0, 0.0), (0.6, 1.0, 1.0), (2, 1, 1), coord_scale=0.3)
    q_one = _q_from_normals(np.broadcast_to(np.array([1.0, 0.0, 0.0], np.float32), (1, 1, 1, 3)))
    acc_hi.add_tile(q_one, np.ones((1, 1, 1), dtype=np.float32), np.ones((1, 1, 1), dtype=bool), (4000001, 0, 0), margin=0)
    assert float(acc_hi.w_sum[0, 0, 0]) > 0.0 and float(acc_hi.w_sum[1, 0, 0]) == 0.0

    # 5. Robust median centering ignores single outlier phi[0,0,0]=-2^53 and preserves all 3 crossings.
    phi_out = (xx16 / 4.0).astype(np.float64)
    phi_out[0, 0, 0] = -float(2**53)
    q16 = np.zeros((5, s16, s16, s16), dtype=np.float32)
    cfg16 = WSMRayConfig(margin=1, ray_stride=16, band_thresh=0.35, min_crossings_per_ray=3)
    st_out = extract_rays_from_tile(phi_out, bp16, q16, fg16, (0, 0, 0), _umbilicus(1.0, -99.0), cfg16)
    assert st_out.num_rays == 1 and st_out.num_crossings == 3

    # 6. IVT shortcut preserves nonzero certified bracket width <= 1e-10 for inexact root 1/3 (never reports width=0).
    vol_third = np.broadcast_to(
        np.array([-1.0, 2.0], dtype=np.float64).reshape(1, 1, 2), (2, 2, 2)
    ).copy()
    u_t, ok_t, w_t = _find_trilinear_crossing_frac(
        vol_third.ravel(), (2, 2, 2), True,
        np.array([[0.0, 0.0, 0.0]]), np.array([[0.0, 0.0, 1.0]]),
        np.array([-1.0]), np.array([2.0]), np.array([0.0]),
        return_valid=True, return_width=True,
    )
    assert bool(ok_t[0]) and 0.0 < float(w_t[0]) <= 1e-10 and abs(float(u_t[0]) - 1.0 / 3.0) <= float(w_t[0])


def test_v19_edge_case_regressions(tmp_path) -> None:
    zarr = pytest.importorskip("zarr")
    from vesuvius_windsync.wsm_bridge import _find_trilinear_crossing_frac

    s16 = 16
    zz16, _, xx16 = np.meshgrid(np.arange(s16), np.arange(s16), np.arange(s16), indexing="ij")
    q16 = np.zeros((5, s16, s16, s16), dtype=np.float32)
    fg16 = np.ones((s16, s16, s16), dtype=bool)
    cfg16 = WSMRayConfig(margin=1, ray_stride=16, band_thresh=0.35, min_crossings_per_ray=3)

    # 1. Exact 50/50 vote tie breaks sign-equivariantly so phi and -phi emit identical crossings.
    phi_tie = np.where(zz16 < 8, xx16 / 4.0, -(xx16 / 4.0)).astype(np.float64)
    bp_x0 = np.where((xx16 % 4) == 0, 1.0, 0.0).astype(np.float32)
    st_t_pos = extract_rays_from_tile(phi_tie, bp_x0, q16, fg16, (0, 0, 0), _umbilicus(1.0, -99.0), cfg16)
    st_t_neg = extract_rays_from_tile(-phi_tie, bp_x0, q16, fg16, (0, 0, 0), _umbilicus(1.0, -99.0), cfg16)
    assert st_t_pos.num_rays == 1 and st_t_neg.num_rays == 1
    assert np.allclose(st_t_pos.crossing_positions_zyx(), st_t_neg.crossing_positions_zyx(), atol=1e-6)

    # 2. Integer-rounded raw_shift + float64 circular centering preserves constant-offset invariance at +2^50.
    bp_x1 = np.where((xx16 % 4) == 1, 1.0, 0.0).astype(np.float32)
    st_off0 = extract_rays_from_tile(xx16 / 4.0, bp_x1, q16, fg16, (0, 0, 0), _umbilicus(1.0, -99.0), cfg16)
    st_off50 = extract_rays_from_tile(
        xx16 / 4.0 + float(2**50), bp_x1, q16, fg16, (0, 0, 0), _umbilicus(1.0, -99.0), cfg16
    )
    assert st_off0.num_rays == st_off50.num_rays and st_off0.num_crossings == st_off50.num_crossings
    assert np.allclose(st_off0.crossing_positions_zyx(), st_off50.crossing_positions_zyx(), atol=1e-6)

    # 3. Sparse foreground on 64^3 with single outlier phi[0,0,0]=-2^53 uses exact fg median and keeps all 3 crossings.
    s64 = 64
    _, _, xx64 = np.meshgrid(np.arange(s64), np.arange(s64), np.arange(s64), indexing="ij")
    fg64_sp = np.zeros((s64, s64, s64), dtype=bool)
    fg64_sp[1, 1, 0:16] = True
    fg64_sp[0, 0, 0] = True
    phi64_sp = (xx64 / 4.0).astype(np.float64)
    phi64_sp[0, 0, 0] = -float(2**53)
    bp64_sp = np.where((xx64 % 4) == 0, 1.0, 0.0).astype(np.float32)
    q64_sp = np.zeros((5, s64, s64, s64), dtype=np.float32)
    cfg64_sp = WSMRayConfig(margin=1, ray_stride=64, band_thresh=0.35, min_crossings_per_ray=3)
    st64_sp = extract_rays_from_tile(phi64_sp, bp64_sp, q64_sp, fg64_sp, (0, 0, 0), _umbilicus(1.0, -99.0), cfg64_sp)
    assert st64_sp.num_rays == 1 and st64_sp.num_crossings == 3

    # 4. Exact unnormalized rational radial dot rejects perpendicular serialized step (0,3,4) at scale=5, umb=(1,8).
    s32 = 32
    _, yy32, _ = np.meshgrid(np.arange(s32), np.arange(s32), np.arange(s32), indexing="ij")
    v34 = np.array([0.0, 3.0 + 1e-8, 4.0], dtype=np.float64)
    v34 /= np.linalg.norm(v34)
    q34 = np.broadcast_to(
        np.array([
            v34[0] * v34[0] - 1.0 / 3.0, v34[1] * v34[1] - 1.0 / 3.0,
            v34[0] * v34[1], v34[0] * v34[2], v34[1] * v34[2],
        ], dtype=np.float64).reshape(5, 1, 1, 1),
        (5, s32, s32, s32),
    ).copy()
    bp32_y0 = np.where((yy32 % 4) == 0, 1.0, 0.0).astype(np.float32)
    cfg34 = WSMRayConfig(
        margin=1, ray_stride=32, band_thresh=0.35, min_crossings_per_ray=3,
        coord_scale=5.0, cone_angles_deg=(0.0,), axial_tilt_deg=0.0, include_radial=False, min_outward_cos=0.0,
    )
    assert (
        extract_rays_from_tile(
            yy32 / 4.0, bp32_y0, q34, np.ones((s32, s32, s32), dtype=bool), (0, 0, 0), _umbilicus(1.0, 8.0), cfg34
        ).num_rays
        == 0
    )

    # 5. Direct O(1) rational span computation in run_wsm_v3_bridge_on_zarr finishes instantly when normal_origin_zyx=(0,0,0).
    vol_s2 = tmp_path / "s2.zarr"
    zarr.open_array(str(vol_s2), mode="w", shape=(16, 16, 16), dtype="uint8", chunks=(16, 16, 16))[:] = 120
    _, _, coh_s2, stats_s2 = run_wsm_v3_bridge_on_zarr(
        vol_s2, _StubWSM(), (1, 2, 0, 16, 0, 16), _umbilicus(16.0, 16.0),
        tile_size=16, stride=14, cfg=WSMRayConfig(margin=1, ray_stride=8, max_ray_length=12, coord_scale=2.0),
        device="cpu", normal_origin_zyx=(0.0, 0.0, 0.0),
    )
    assert float(coh_s2.max()) > 0.5 and float(stats_s2["normals_span_zyx"][0]) >= 4.0

    # 6. IVT probe +/-4e-11 guarantees certified width <= 1e-10 around u=0.5 (never stalls at 1.00000008e-10).
    vol_mid = np.broadcast_to(np.array([-0.5, 0.5], dtype=np.float64).reshape(1, 1, 2), (2, 2, 2)).copy()
    u_m, ok_m, w_m = _find_trilinear_crossing_frac(
        vol_mid.ravel(), (2, 2, 2), True,
        np.array([[0.0, 0.0, 0.0]]), np.array([[0.0, 0.0, 1.0]]),
        np.array([-0.5]), np.array([0.5]), np.array([0.0]),
        return_valid=True, return_width=True,
    )
    assert bool(ok_m[0]) and float(w_m[0]) <= 1e-10 and abs(float(u_m[0]) - 0.5) <= float(w_m[0])

    # 7. Re-centering p0_loc = p0 - floor(p0) preserves full 53-bit precision at p0=(0,0,2^24), origin_shift=p0.
    vol_24 = np.broadcast_to(np.array([-0.25, 0.5], dtype=np.float64).reshape(1, 1, 2), (2, 2, 2)).copy()
    p24 = np.array([[0.0, 0.0, float(2**24)]], dtype=np.float64)
    o24 = np.array([[0, 0, 2**24]], dtype=np.int64)
    u_24, ok_24, w_24 = _find_trilinear_crossing_frac(
        vol_24.ravel(), (2, 2, 2), True,
        p24, np.array([[0.0, 0.0, 1.0]]),
        np.array([-0.25]), np.array([0.5]), np.array([0.0]),
        origin_shift=o24, return_valid=True, return_width=True,
    )
    assert bool(ok_24[0]) and float(w_24[0]) <= 1e-10 and abs(float(u_24[0]) - 1.0 / 3.0) <= float(w_24[0])

    # 8. WSMNormalAccumulator.merge_from rejects shifted origins (0 vs 1e-7) with incompatible bin boundaries.
    m1 = WSMNormalAccumulator((0.0, 0.0, 0.0), (2.0, 1.0, 1.0), (2, 1, 1))
    m2 = WSMNormalAccumulator((1e-7, 0.0, 0.0), (2.0, 1.0, 1.0), (2, 1, 1))
    with pytest.raises(ValueError, match="mismatched grid geometry"):
        m1.merge_from(m2)

    # 9. Serialized float32 origin quantization below bbox/fg lower bound (7*0.3 -> 2.0999999 < 7*0.3) is rejected.
    _, _, xx32 = np.meshgrid(np.arange(s32), np.arange(s32), np.arange(s32), indexing="ij")
    fg32_b = np.zeros((s32, s32, s32), dtype=bool)
    fg32_b[7:25, 7:25, 7:25] = True
    bp32_x0 = np.where((xx32 % 4) == 0, 1.0, 0.0).astype(np.float32)
    q32 = np.zeros((5, s32, s32, s32), dtype=np.float32)
    cfg32_o = WSMRayConfig(margin=7, ray_stride=32, band_thresh=0.35, min_crossings_per_ray=3, coord_scale=0.3)
    st_oob = extract_rays_from_tile(
        xx32 / 4.0, bp32_x0, q32, fg32_b, (-7, -7, 0), _umbilicus(0.0, -100.0), cfg32_o
    )
    assert st_oob.num_rays == 0


def test_v20_edge_case_regressions(tmp_path) -> None:
    zarr = pytest.importorskip("zarr")
    from vesuvius_windsync.wsm_bridge import _find_trilinear_crossing_frac, _segment_phi_monotone_ok

    s16 = 16
    zz16, yy16, xx16 = np.meshgrid(np.arange(s16), np.arange(s16), np.arange(s16), indexing="ij")
    q16 = np.zeros((5, s16, s16, s16), dtype=np.float32)
    fg16 = np.ones((s16, s16, s16), dtype=bool)
    cfg16 = WSMRayConfig(margin=1, ray_stride=16, band_thresh=0.35, min_crossings_per_ray=3)

    # 1. Exact half-turn sin(±pi)=0, cos(±pi)=-1 preserves integer-offset invariance (phi vs phi+1).
    fg_x12 = xx16 <= 12
    bp_half = np.where(np.isin(xx16, [0, 2, 4, 8, 12]), 1.0, 0.4).astype(np.float32)
    st_h0 = extract_rays_from_tile(xx16 / 4.0, bp_half, q16, fg_x12, (0, 0, 0), _umbilicus(1.0, -99.0), cfg16)
    st_h1 = extract_rays_from_tile(xx16 / 4.0 + 1.0, bp_half, q16, fg_x12, (0, 0, 0), _umbilicus(1.0, -99.0), cfg16)
    assert st_h0.num_rays == st_h1.num_rays and st_h0.num_crossings == st_h1.num_crossings

    # 2. Zero-weight centering fallback (band_thresh=0, bp=0) is shift-invariant (phi vs phi+0.5).
    bp_zero = np.zeros((s16, s16, s16), dtype=np.float32)
    cfg_z = dataclasses.replace(cfg16, band_thresh=0.0)
    st_z0 = extract_rays_from_tile(xx16 / 4.0, bp_zero, q16, fg16, (0, 0, 0), _umbilicus(1.0, -99.0), cfg_z)
    st_z5 = extract_rays_from_tile(xx16 / 4.0 + 0.5, bp_zero, q16, fg16, (0, 0, 0), _umbilicus(1.0, -99.0), cfg_z)
    assert st_z0.num_rays == st_z5.num_rays and st_z0.num_crossings == st_z5.num_crossings
    assert np.allclose(st_z0.crossing_positions_zyx(), st_z5.crossing_positions_zyx(), atol=1e-6)

    # 3. Pure-axial phi=±z/4 (zero radial votes) breaks sign equivariantly so phi and -phi match identically.
    q_z_only = _q_from_normals(np.broadcast_to(np.array([1.0, 0.0, 0.0], np.float32), (s16, s16, s16, 3)))
    bp_z4 = np.where((zz16 % 4) == 0, 1.0, 0.4).astype(np.float32)
    st_zp = extract_rays_from_tile(zz16 / 4.0, bp_z4, q_z_only, fg16, (0, 0, 0), _umbilicus(1.0, -99.0), cfg16)
    st_zn = extract_rays_from_tile(-(zz16 / 4.0), bp_z4, q_z_only, fg16, (0, 0, 0), _umbilicus(1.0, -99.0), cfg16)
    assert st_zp.num_rays == st_zn.num_rays and st_zp.num_crossings == st_zn.num_crossings
    if st_zp.num_rays > 0:
        assert np.allclose(st_zp.crossing_positions_zyx(), st_zn.crossing_positions_zyx(), atol=1e-6)

    # 4. Sterbenz recentering (|p0| >= 2 only) preserves sub-ULP negative p0_y=-2^-56 and finds exact root ~0.25.
    vol_sub = np.empty((2, 3, 2), dtype=np.float64)
    vol_sub[:, 0, :] = float(2**54)
    vol_sub[:, 1, :] = [-0.5, 0.5]
    vol_sub[:, 2, :] = [-0.5, 0.5]
    u_sub, ok_sub = _find_trilinear_crossing_frac(
        vol_sub.ravel(), (2, 3, 2), True,
        np.array([[0.0, -(2.0**-56), 0.0]]), np.array([[0.0, 0.0, 1.0]]),
        np.array([-0.25]), np.array([0.75]), np.array([0.0]),
        origin_shift=np.array([[0, -1, 0]], dtype=np.int64), return_valid=True,
    )
    assert bool(ok_sub[0]) and abs(float(u_sub[0]) - 0.25) < 1e-6

    # 5. _segment_phi_monotone_ok Sterbenz recentering catches reversal at large Y=2^24, origin_shift=(0,Y,0).
    Y24 = 2**24
    _, y_m, x_m = np.meshgrid(np.arange(2), np.arange(2), np.arange(3), indexing="ij")
    phi_m = (y_m + np.maximum(x_m - 1, 0) * (y_m - 5.0 / 6.0 - 2.0**-32)).astype(np.float64)
    assert not bool(
        _segment_phi_monotone_ok(
            phi_m.ravel(), (2, 2, 3), True,
            np.array([[0.0, float(Y24), 0.75]]), np.array([[0.0, float(Y24) + 0.5, 1.5]]),
            origin_shift=np.array([[0, Y24, 0]], dtype=np.int64),
        )[0]
    )

    # 6. Float32 crossing_t serialization never emits consecutive levels at identical float32 times (5.0 == 5.0).
    phi_dup = (
        1.0 + (yy16 - 4.0) / 64.0
        + float(2**22) * np.maximum(yy16 - 4.0, 0.0)
        - 3145728.25 * np.maximum(xx16 - 5.0, 0.0)
    ).astype(np.float64)
    bp_dup = np.full((s16, s16, s16), 0.4, dtype=np.float32)
    bp_dup[:, 4, 1] = 1.0
    cfg_dup = dataclasses.replace(cfg16, max_ray_length=7, min_crossings_per_ray=2, min_spacing_vox=0.0)
    st_dup = extract_rays_from_tile(phi_dup, bp_dup, q16, fg16, (0, 0, 0), _umbilicus(-5.0000004, -6.9999997), cfg_dup)
    for ri in range(st_dup.num_rays):
        ts_r = st_dup.crossing_t[st_dup.offsets[ri] : st_dup.offsets[ri + 1]]
        assert np.all(np.diff(ts_r) > 0.0)

    # 7. Astronomical phase background 2^64 with valid ray phi[1,1,:]=x/4 never raises OverflowError.
    phi_64 = np.full((s16, s16, s16), float(2**64), dtype=np.float64)
    phi_64[1, 1, :] = np.arange(s16, dtype=np.float64) / 4.0
    bp_x0 = np.where(xx16 == 0, 1.0, 0.4).astype(np.float32)
    st_64 = extract_rays_from_tile(phi_64, bp_x0, q16, fg16, (0, 0, 0), _umbilicus(1.0, -99.0), cfg16)
    assert st_64.num_rays == 1 and st_64.num_crossings == 3

    # 8. run_wsm_v3_bridge_on_zarr requires exact supplied accumulator coord_scale equality (rejects 1 - 2^-31).
    vol_sc = tmp_path / "sc.zarr"
    zarr.open_array(str(vol_sc), mode="w", shape=(16, 16, 16), dtype="uint8", chunks=(16, 16, 16))[:] = 120
    acc_bad = WSMNormalAccumulator((1.0, 1.0, 1.0), (1.0, 1.0, 1.0), (1, 1, 1), coord_scale=1.0 - 2.0**-31)
    with pytest.raises(ValueError, match="coord_scale"):
        run_wsm_v3_bridge_on_zarr(
            vol_sc, _StubWSM(), (1, 2, 1, 2, 1, 2), _umbilicus(8.0, 8.0),
            tile_size=16, stride=14, cfg=WSMRayConfig(margin=1, coord_scale=1.0),
            device="cpu", accumulator=acc_bad,
        )


def test_v21_edge_case_regressions() -> None:
    from vesuvius_windsync.wsm_bridge import _exact_dda_phi_row, _segment_phi_monotone_ok

    s16 = 16
    _, yy16, xx16 = np.meshgrid(np.arange(s16), np.arange(s16), np.arange(s16), indexing="ij")
    q16 = np.zeros((5, s16, s16, s16), dtype=np.float32)
    fg16 = np.ones((s16, s16, s16), dtype=bool)
    cfg16 = WSMRayConfig(margin=1, ray_stride=16, band_thresh=0.35, min_crossings_per_ray=3)

    # 1. Exact int64 levels in [2^53, 2^62) (background 2^56) are never rounded through float64.
    phi_56 = np.full((s16, s16, s16), float(2**56), dtype=np.float64)
    phi_56[1, 1, :] = np.arange(s16, dtype=np.float64) / 4.0
    bp_x0 = np.where(xx16 == 0, 1.0, 0.4).astype(np.float32)
    st_56 = extract_rays_from_tile(phi_56, bp_x0, q16, fg16, (0, 0, 0), _umbilicus(1.0, -99.0), cfg16)
    assert st_56.num_rays == 1 and st_56.num_crossings == 3

    # 2. Exact quadrantal trig (cos(±pi/2)=0, sin(±pi/2)=±1) makes phi=x/4 and phi-0.25 identical.
    fg_x12 = xx16 <= 12
    bp_even = np.where(np.isin(xx16, [0, 2, 4, 6, 8, 10, 12]), 1.0, 0.4).astype(np.float32)
    st_q0 = extract_rays_from_tile(xx16 / 4.0, bp_even, q16, fg_x12, (0, 0, 0), _umbilicus(1.0, -99.0), cfg16)
    st_q25 = extract_rays_from_tile(xx16 / 4.0 - 0.25, bp_even, q16, fg_x12, (0, 0, 0), _umbilicus(1.0, -99.0), cfg16)
    assert st_q0.num_rays == 1 and st_q25.num_rays == 1 and st_q0.num_crossings == st_q25.num_crossings
    assert np.allclose(st_q0.crossing_positions_zyx(), st_q25.crossing_positions_zyx(), atol=1e-6)

    # 3. Direct mod-1 ridge reduction ignores distant raw_shift=2^51 (phi vs phi-1 emit identical crossings).
    phi_51 = np.full((s16, s16, s16), float(2**51) - 0.5, dtype=np.float64)
    phi_51[1, 1, :] = np.arange(s16, dtype=np.float64) / 4.0 - 0.25
    bp_one = np.full((s16, s16, s16), 0.4, dtype=np.float32)
    bp_one[1, 1, 0] = 1.0
    st_51a = extract_rays_from_tile(phi_51, bp_one, q16, fg16, (0, 0, 0), _umbilicus(1.0, -99.0), cfg16)
    st_51b = extract_rays_from_tile(phi_51 - 1.0, bp_one, q16, fg16, (0, 0, 0), _umbilicus(1.0, -99.0), cfg16)
    assert st_51a.num_rays == 1 and st_51b.num_rays == 1
    assert np.allclose(st_51a.crossing_t, st_51b.crossing_t, atol=1e-6)

    # 4. Exact Sterbenz median residual keeps zero-weight centering shift-invariant even at +2^50.
    bp_zero = np.zeros((s16, s16, s16), dtype=np.float32)
    cfg_z0 = dataclasses.replace(cfg16, band_thresh=0.0)
    st_m0 = extract_rays_from_tile(xx16 / 4.0, bp_zero, q16, fg16, (0, 0, 0), _umbilicus(1.0, -99.0), cfg_z0)
    st_m50 = extract_rays_from_tile(
        xx16 / 4.0 + float(2**50), bp_zero, q16, fg16, (0, 0, 0), _umbilicus(1.0, -99.0), cfg_z0
    )
    assert st_m0.num_rays == st_m50.num_rays and st_m0.num_crossings == st_m50.num_crossings
    assert np.allclose(st_m0.crossing_positions_zyx(), st_m50.crossing_positions_zyx(), atol=1e-6)

    # 5. In-plane fallback after zero radial+axial votes makes phi=(2-y)*x/4 on fg=(y==1) sign-equivariant.
    phi_ip = ((2.0 - yy16) * xx16 / 4.0).astype(np.float64)
    fg_y1 = yy16 == 1
    q_x = _q_from_normals(np.broadcast_to(np.array([0.0, 0.0, 1.0], np.float32), (s16, s16, s16, 3)))
    bp_x4 = np.where((xx16 % 4) == 0, 1.0, 0.4).astype(np.float32)
    cfg_ip = dataclasses.replace(cfg16, cone_angles_deg=(0.0,), axial_tilt_deg=0.0, include_radial=False)
    st_ip_p = extract_rays_from_tile(phi_ip, bp_x4, q_x, fg_y1, (0, 0, 0), _umbilicus(0.0, 0.0), cfg_ip)
    st_ip_n = extract_rays_from_tile(-phi_ip, bp_x4, q_x, fg_y1, (0, 0, 0), _umbilicus(0.0, 0.0), cfg_ip)
    assert st_ip_p.num_rays == 1 and st_ip_n.num_rays == 1
    assert np.allclose(st_ip_p.crossing_positions_zyx(), st_ip_n.crossing_positions_zyx(), atol=1e-6)

    # 6. Sterbenz recentering in BOTH scalar _exact_dda_phi_row and batched exact_rows catches 2^-32 reversal at Y=2^24.
    Y24 = 2**24
    _, y_m3, x_m3 = np.meshgrid(np.arange(3), np.arange(2), np.arange(3), indexing="ij")
    phi_m3 = (y_m3 + np.maximum(x_m3 - 1, 0) * (y_m3 - 5.0 / 6.0 - 2.0**-32)).astype(np.float64)
    p0_t = np.array([0.875, float(Y24), 0.75], dtype=np.float64)
    p1_t = np.array([1.25, float(Y24) + 0.5, 1.5], dtype=np.float64)
    o_t = np.array([0, Y24, 0], dtype=np.int64)
    assert not _exact_dda_phi_row(phi_m3.ravel(), (3, 2, 3), p0_t, p1_t, o_t, all_finite=True)
    # Also verify batched exact_rows path (>32 rows).
    p0_b = np.repeat(p0_t[None, :], 40, axis=0)
    p1_b = np.repeat(p1_t[None, :], 40, axis=0)
    o_b = np.repeat(o_t[None, :], 40, axis=0)
    assert not np.any(_segment_phi_monotone_ok(phi_m3.ravel(), (3, 2, 3), True, p0_b, p1_b, origin_shift=o_b))


def test_v22_edge_case_regressions() -> None:
    from vesuvius_windsync.wsm_bridge import _segment_phi_monotone_ok

    s16 = 16
    zz16, yy16, xx16 = np.meshgrid(np.arange(s16), np.arange(s16), np.arange(s16), indexing="ij")
    q16 = np.zeros((5, s16, s16, s16), dtype=np.float32)
    cfg16 = WSMRayConfig(margin=1, ray_stride=16, band_thresh=0.35, min_crossings_per_ray=3)

    # 1. Translation-equivariant circular centering + exact rational offset_fr preserves +13/64 invariance at min_spacing=4.
    fg_x12 = xx16 <= 12
    bp_x0 = np.where(xx16 == 0, 1.0, 0.4).astype(np.float32)
    phi_13 = (xx16 / 4.0).astype(np.float64)
    phi_13[:, :, 7] = 1.875
    cfg_sp4 = dataclasses.replace(cfg16, min_spacing_vox=4.0)
    st_13a = extract_rays_from_tile(phi_13, bp_x0, q16, fg_x12, (0, 0, 0), _umbilicus(1.0, -99.0), cfg_sp4)
    st_13b = extract_rays_from_tile(phi_13 + 13.0 / 64.0, bp_x0, q16, fg_x12, (0, 0, 0), _umbilicus(1.0, -99.0), cfg_sp4)
    assert st_13a.num_rays == 1 and st_13b.num_rays == 1
    assert st_13a.num_crossings == 3 and st_13b.num_crossings == 3
    assert np.allclose(st_13a.crossing_positions_zyx(), st_13b.crossing_positions_zyx(), atol=1e-6)

    # 2. Exact rational median offset_fr keeps zero-weight centering shift-invariant for (0.5, 0.5 + 2^-53) vs -0.5.
    bp_zero = np.zeros((s16, s16, s16), dtype=np.float32)
    cfg_z0 = dataclasses.replace(cfg16, band_thresh=0.0)
    fg_m26 = (zz16 <= 1) & (yy16 == 1) & (xx16 <= 12)
    phi_m26 = (xx16 / 4.0 - 0.5).astype(np.float64)
    phi_m26[0, :, :] = np.where(xx16[0] < 8, 0.5, 0.5 + 2.0**-53)
    st_m26a = extract_rays_from_tile(phi_m26, bp_zero, q16, fg_m26, (0, 0, 0), _umbilicus(1.0, -99.0), cfg_z0)
    st_m26b = extract_rays_from_tile(phi_m26 - 0.5, bp_zero, q16, fg_m26, (0, 0, 0), _umbilicus(1.0, -99.0), cfg_z0)
    assert st_m26a.num_rays == st_m26b.num_rays and st_m26a.num_crossings == st_m26b.num_crossings

    # 3. Zero-vote sign fallback scans active non-foreground interpolation neighbors so fg=(y==1), phi=4*(y!=1) is sign-equivariant.
    bp_one = np.ones((s16, s16, s16), dtype=np.float32)
    fg_y1 = yy16 == 1
    phi_y1 = (4.0 * (yy16 != 1)).astype(np.float64)
    st_y1p = extract_rays_from_tile(phi_y1, bp_one, q16, fg_y1, (0, 0, 0), _umbilicus(0.0, -15.0), cfg16)
    st_y1n = extract_rays_from_tile(-phi_y1, bp_one, q16, fg_y1, (0, 0, 0), _umbilicus(0.0, -15.0), cfg16)
    assert st_y1p.num_rays == 1 and st_y1n.num_rays == 1
    assert st_y1p.num_crossings == 3 and st_y1n.num_crossings == 3
    assert np.allclose(st_y1p.crossing_positions_zyx(), st_y1n.crossing_positions_zyx(), atol=1e-6)
    # Also verify -1 neighbor only (phi nonzero only at y==0 while fg=(y==1)).
    phi_y0 = (4.0 * (yy16 == 0)).astype(np.float64)
    st_y0p = extract_rays_from_tile(phi_y0, bp_one, q16, fg_y1, (0, 0, 0), _umbilicus(2.0, -15.0), cfg16)
    st_y0n = extract_rays_from_tile(-phi_y0, bp_one, q16, fg_y1, (0, 0, 0), _umbilicus(2.0, -15.0), cfg16)
    assert st_y0p.num_rays == st_y0n.num_rays and st_y0p.num_crossings == st_y0n.num_crossings
    if st_y0p.num_rays > 0:
        assert np.allclose(st_y0p.crossing_positions_zyx(), st_y0n.crossing_positions_zyx(), atol=1e-6)

    # 4. Pre-recentering coordinate magnitude in _has_near_u_tie catches active NaN corner when rounded endpoints reverse x/y planes.
    O_r = np.array([0.0, 0.0, 2.0**-40], dtype=np.float64)
    D_r = np.array([21.0, 12.0, 16.0], dtype=np.float64)
    sc_r = 29.0
    p0_r = ((O_r + 5807.0 * D_r) / sc_r)[None, :]
    p1_r = ((O_r + 5808.0 * D_r) / sc_r)[None, :]
    osh_r = np.array([[4205, 2402, 3203]], dtype=np.int64)
    _, _, xx_r = np.meshgrid(np.arange(2), np.arange(3), np.arange(3), indexing="ij")
    phi_r = xx_r.astype(np.float64)
    phi_r[:, 0, 2] = np.nan
    ok_r = _segment_phi_monotone_ok(
        phi_r.ravel(), (2, 3, 3), False, p0_r, p1_r,
        origin_shift=osh_r,
        exact_ray_rows=(O_r[None, :], D_r[None, :], sc_r, np.array([5807], dtype=np.int64)),
    )
    assert not bool(ok_r[0])


def test_v23_edge_case_regressions() -> None:
    from vesuvius_windsync.wsm_bridge import (
        _find_trilinear_crossing_frac,
        _sample_trilinear,
        _segment_phi_monotone_ok,
    )

    s16 = 16
    _, yy16, xx16 = np.meshgrid(np.arange(s16), np.arange(s16), np.arange(s16), indexing="ij")
    q16 = np.zeros((5, s16, s16, s16), dtype=np.float32)
    cfg16 = WSMRayConfig(margin=1, ray_stride=16, band_thresh=0.35, min_crossings_per_ray=3)

    # 1. Error-free TwoDiff mod-1 ridge centering preserves exact translation invariance across +/-0.5 boundary.
    fg_x12 = xx16 <= 12
    phi_ht = (xx16 / 4.0 + 0.5).astype(np.float64)
    phi_ht[0, 0, 1] = -(2.0**-54)
    bp_ht = np.full((s16, s16, s16), 0.4, dtype=np.float32)
    bp_ht[0, 0, [0, 1, 4]] = 1.0
    st_ht0 = extract_rays_from_tile(phi_ht, bp_ht, q16, fg_x12, (0, 0, 0), _umbilicus(1.0, -99.0), cfg16)
    st_ht25 = extract_rays_from_tile(phi_ht + 0.25, bp_ht, q16, fg_x12, (0, 0, 0), _umbilicus(1.0, -99.0), cfg16)
    assert st_ht0.num_rays == st_ht25.num_rays and st_ht0.num_crossings == st_ht25.num_crossings
    if st_ht0.num_rays > 0:
        assert np.allclose(st_ht0.crossing_positions_zyx(), st_ht25.crossing_positions_zyx(), atol=1e-6)

    # 2. Scaled-ray plane uncertainty tau_row escalates grazing y-crossing (dy=2^-25, scale=1+2^-27) to exact DDA.
    O_g = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    D_g = np.array([-float(np.float32(0.6)), 2.0**-25, -float(np.float32(0.8))], dtype=np.float64)
    sc_g = 1.0 + 2.0**-27
    p0_g = (O_g / sc_g)[None, :]
    p1_g = ((O_g + D_g) / sc_g)[None, :]
    t_star = 0.25 + 2.0**-30
    zg, yg, xg = np.meshgrid(np.arange(2), np.arange(3), np.arange(2), indexing="ij")
    phi_g = (
        (zg - (1.0 + t_star * D_g[0]) / sc_g) * (xg - (1.0 + t_star * D_g[2]) / sc_g)
        + float(2**24) * np.minimum(yg - 1.0, 0.0)
    ).astype(np.float64)
    ok_g = _segment_phi_monotone_ok(
        phi_g.ravel(), (2, 3, 2), True, p0_g, p1_g,
        exact_ray_rows=(O_g[None, :], D_g[None, :], sc_g, np.array([0], dtype=np.int64)),
    )
    assert not bool(ok_g[0])

    # 3. Scaled-ray coordinate uncertainty prevents IVT shortcut from certifying a shifted root bracket.
    O_iv = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    D_iv = np.array([0.0, 3.0, 4.0], dtype=np.float64)
    sc_iv = 5.0
    s_iv = 20481
    p0_iv = ((O_iv + s_iv * D_iv) / sc_iv)[None, :]
    p1_iv = ((O_iv + (s_iv + 1) * D_iv) / sc_iv)[None, :]
    dp_iv = p1_iv - p0_iv
    osh_iv = np.array([[0, 12288, 16384]], dtype=np.int64)
    _, y_iv, x_iv = np.meshgrid(np.arange(2), np.arange(3), np.arange(3), indexing="ij")
    phi_iv = (y_iv - (95.0 * x_iv + 1.0) / 128.0).astype(np.float64)
    pa_iv = _sample_trilinear(phi_iv.ravel(), (2, 3, 3), p0_iv, all_finite=True, origin_shift=osh_iv)
    pb_iv = _sample_trilinear(phi_iv.ravel(), (2, 3, 3), p1_iv, all_finite=True, origin_shift=osh_iv)
    u_iv, ok_iv, w_iv = _find_trilinear_crossing_frac(
        phi_iv.ravel(), (2, 3, 3), True, p0_iv, dp_iv, pa_iv, pb_iv, np.array([0], dtype=np.int64),
        origin_shift=osh_iv, return_valid=True, return_width=True,
        raw_phi_vol=phi_iv.ravel(),
        exact_ray_rows=(O_iv[None, :], D_iv[None, :], sc_iv, np.array([s_iv], dtype=np.int64)),
    )
    assert bool(ok_iv[0]) and float(w_iv[0]) <= 1e-10
    assert abs(float(u_iv[0]) - 0.25) <= 0.5 * float(w_iv[0]) + 1e-15

    # 4. Outward one-sided fg fallback preserves outward -x ray when inactive y==2 NaN kills central diff.
    fg_y1 = yy16 == 1
    phi_nan_y2 = (-xx16 / 4.0).astype(np.float64)
    phi_nan_y2[:, 2, :] = np.nan
    q_x = _q_from_normals(np.broadcast_to(np.array([0.0, 0.0, 1.0], np.float32), (s16, s16, s16, 3)))
    bp_x4 = np.where((xx16 % 4) == 0, 1.0, 0.4).astype(np.float32)
    cfg_nan_y2 = WSMRayConfig(
        margin=1, ray_stride=12, band_thresh=0.35, min_crossings_per_ray=3,
        cone_angles_deg=(0.0,), axial_tilt_deg=0.0, include_radial=False,
    )
    st_ny2 = extract_rays_from_tile(phi_nan_y2, bp_x4, q_x, fg_y1, (0, 0, 0), _umbilicus(2.0, 100.0), cfg_nan_y2)
    st_ny2_neg = extract_rays_from_tile(-phi_nan_y2, bp_x4, q_x, fg_y1, (0, 0, 0), _umbilicus(2.0, 100.0), cfg_nan_y2)
    assert st_ny2.num_rays == 2 and st_ny2.num_crossings == 6
    assert st_ny2_neg.num_rays == 2 and st_ny2_neg.num_crossings == 6
    assert np.allclose(st_ny2.crossing_positions_zyx(), st_ny2_neg.crossing_positions_zyx(), atol=1e-6)

    # 5. _exact_median_anchor derives raw_shift from exact med_fr so +/-2^1023 tile never overflows.
    from fractions import Fraction
    from vesuvius_windsync.wsm_bridge import _exact_median_anchor

    rs_ext, mf_ext = _exact_median_anchor(np.array([-float(2**1023), float(2**1023)], dtype=np.float64))
    assert rs_ext == 0.0 and mf_ext == Fraction(0)
    s64 = 64
    zz64, _, xx64 = np.meshgrid(np.arange(s64), np.arange(s64), np.arange(s64), indexing="ij")
    bp_ext = np.where(xx64 == 0, 1.0, 0.4).astype(np.float32)
    q_ext = np.zeros((5, s64, s64, s64), dtype=np.float32)
    fg_ext = np.ones((s64, s64, s64), dtype=bool)
    cfg_ext = WSMRayConfig(margin=1, ray_stride=64, band_thresh=0.35, min_crossings_per_ray=3)
    phi_ext_neg = np.where(zz64 < 32, -float(2**1023), float(2**1023)).astype(np.float64)
    phi_ext_neg[1, 1, :] = -np.arange(s64, dtype=np.float64) / 4.0
    st_ext_neg = extract_rays_from_tile(phi_ext_neg, bp_ext, q_ext, fg_ext, (0, 0, 0), _umbilicus(1.0, -99.0), cfg_ext)
    assert st_ext_neg.num_rays == 1 and st_ext_neg.num_crossings >= 3
    phi_ext_pos = np.where(zz64 < 32, float(2**1023), -float(2**1023)).astype(np.float64)
    phi_ext_pos[1, 1, :] = np.arange(s64, dtype=np.float64) / 4.0
    st_ext_pos = extract_rays_from_tile(phi_ext_pos, bp_ext, q_ext, fg_ext, (0, 0, 0), _umbilicus(1.0, -99.0), cfg_ext)
    assert st_ext_pos.num_rays == 1 and st_ext_pos.num_crossings >= 3


def test_v24_edge_case_regressions() -> None:
    import math
    from vesuvius_windsync.wsm_bridge import (
        _exact_dda_phi_row,
        _find_trilinear_crossing_frac,
        _segment_fg_ok,
        _segment_phi_monotone_ok,
    )

    # 1. Inactive non-foreground neighbors (phi[:,2,:]=64-x/4) never poison foreground radial sign votes.
    s16 = 16
    _, yy16, xx16 = np.meshgrid(np.arange(s16), np.arange(s16), np.arange(s16), indexing="ij")
    fg_y1 = yy16 == 1
    phi_inact = (-xx16 / 4.0).astype(np.float64)
    phi_inact[:, 2, :] = 64.0 - xx16[:, 2, :] / 4.0
    q_x = _q_from_normals(np.broadcast_to(np.array([0.0, 0.0, 1.0], np.float32), (s16, s16, s16, 3)))
    bp_x4 = np.where((xx16 % 4) == 0, 1.0, 0.4).astype(np.float32)
    cfg_inact = WSMRayConfig(
        margin=1, ray_stride=12, band_thresh=0.35, min_crossings_per_ray=3,
        cone_angles_deg=(0.0,), axial_tilt_deg=0.0, include_radial=False,
    )
    st_inact = extract_rays_from_tile(phi_inact, bp_x4, q_x, fg_y1, (0, 0, 0), _umbilicus(2.0, 100.0), cfg_inact)
    assert st_inact.num_rays == 2 and st_inact.num_crossings == 6

    # 2. Non-finite Q (NaN) is rejected by ambig_q and never fabricates a z-axis normal direction.
    s32 = 32
    _, yy32, xx32 = np.meshgrid(np.arange(s32), np.arange(s32), np.arange(s32), indexing="ij")
    bp32_y0 = np.where(yy32 == 0, 1.0, 0.4).astype(np.float32)
    q_nan = np.full((5, s32, s32, s32), np.nan, dtype=np.float32)
    cfg_nan_q = WSMRayConfig(
        margin=1, ray_stride=32, band_thresh=0.35, min_crossings_per_ray=3,
        cone_angles_deg=(-20.0,), axial_tilt_deg=0.0, include_radial=False,
    )
    st_nan_q = extract_rays_from_tile(
        yy32 / 2.0, bp32_y0, q_nan, np.ones((s32, s32, s32), dtype=bool), (0, 0, 0), _umbilicus(-99.0, 1.0), cfg_nan_q
    )
    assert st_nan_q.num_rays == 0

    # 3. Overflow-prone T=2^1023 cubic reversal routes to exact rational verification in scalar & batched paths.
    T_big = float(2**1023)
    zz2, yy2, xx2 = np.meshgrid(np.arange(2), np.arange(2), np.arange(2), indexing="ij")
    phi_ov = np.where(xx2 == 0, zz2.astype(np.float64), T_big * (zz2 * yy2 - 5.0 * yy2 / 8.0 + 1.0 / 16.0))
    p0_ov = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    p1_ov = np.array([0.5, 0.5, math.sqrt(0.5)], dtype=np.float64)
    osh0 = np.zeros(3, dtype=np.int64)
    assert not _exact_dda_phi_row(phi_ov.ravel(), (2, 2, 2), p0_ov, p1_ov, osh0, all_finite=True)
    assert not bool(_segment_phi_monotone_ok(phi_ov.ravel(), (2, 2, 2), True, p0_ov[None, :], p1_ov[None, :])[0])
    assert not np.any(
        _segment_phi_monotone_ok(
            phi_ov.ravel(), (2, 2, 2), True, np.repeat(p0_ov[None, :], 40, axis=0), np.repeat(p1_ov[None, :], 40, axis=0)
        )
    )

    # 4. Zero-weight inactive extreme row (-2^1023, +2^1023) never creates NaN in _sample_trilinear; root converges to 1/3.
    phi_zr = np.zeros((2, 2, 2), dtype=np.float64)
    phi_zr[0, 0, :] = [-0.25, 0.5]
    phi_zr[0, 1, :] = [-T_big, T_big]
    u_zr, ok_zr, w_zr = _find_trilinear_crossing_frac(
        phi_zr.ravel(), (2, 2, 2), True,
        np.array([[0.0, 0.0, 0.0]]), np.array([[0.0, 0.0, 1.0]]),
        np.array([-0.25]), np.array([0.5]), np.array([0.0]),
        return_valid=True, return_width=True, raw_phi_vol=phi_zr.ravel(),
    )
    assert bool(ok_zr[0]) and float(w_zr[0]) <= 1e-10 and abs(float(u_zr[0]) - 1.0 / 3.0) <= 1e-9

    # 5. _exact_trilinear_values(return_cmax=True) handles centered magnitude 2^1024 > DBL_MAX without OverflowError.
    from fractions import Fraction
    from vesuvius_windsync.wsm_bridge import _exact_trilinear_values

    phi_cmax = np.full((s16, s16, s16), -T_big, dtype=np.float64)
    phi_cmax[1, 1, :] = np.arange(s16, dtype=np.float64) / 4.0
    phi_cmax[2, 1, :] = T_big
    ex_cm = _exact_trilinear_values(
        phi_cmax.ravel(), (s16, s16, s16), np.array([1.0, 1.0, 1.0]), np.zeros(3), 0.0, np.zeros(3, dtype=np.int64),
        phase_sign=1.0, offset_fr=Fraction(-T_big), return_cmax=True,
    )
    assert ex_cm is not None and math.isinf(ex_cm[2])
    bp16_x0 = np.where(xx16 == 0, 1.0, 0.4).astype(np.float32)
    q16 = np.zeros((5, s16, s16, s16), dtype=np.float32)
    cfg_sc2 = WSMRayConfig(margin=1, ray_stride=16, band_thresh=0.35, min_crossings_per_ray=3, coord_scale=2.0)
    st_cmax = extract_rays_from_tile(
        phi_cmax, bp16_x0, q16, np.ones((s16, s16, s16), dtype=bool), (0, 0, 0), _umbilicus(2.0, -198.0), cfg_sc2
    )
    assert st_cmax.origin.shape[1] == 3 and st_cmax.num_crossings == int(st_cmax.offsets[-1])

    # 6. Moving z-dependent umbilicus(z)=(0, 2*z-9) rejects/splits rays whose radial distance shrinks along z.
    zz32, _, xx32_u = np.meshgrid(np.arange(s32), np.arange(s32), np.arange(s32), indexing="ij")
    phi_uz = ((zz32 + xx32_u) / 8.0).astype(np.float64)
    n_zx = np.array([1.0, 0.0, 1.0], dtype=np.float32) / math.sqrt(2.0)
    q_zx = _q_from_normals(np.broadcast_to(n_zx, (s32, s32, s32, 3)))
    bp_zx = np.where((zz32 == 4) & (xx32_u == 4), 1.0, 0.4).astype(np.float32)
    cfg_uz = WSMRayConfig(
        margin=1, ray_stride=32, band_thresh=0.35, min_crossings_per_ray=3,
        cone_angles_deg=(0.0,), axial_tilt_deg=0.0, include_radial=False,
    )
    def _moving_umb(z):
        za = np.asarray(z, dtype=np.float64)
        return np.stack((np.zeros_like(za), 2.0 * za - 9.0), axis=-1)
    st_uz = extract_rays_from_tile(
        phi_uz, bp_zx, q_zx, np.ones((s32, s32, s32), dtype=bool), (0, 0, 0), _moving_umb, cfg_uz
    )
    assert st_uz.num_rays == 0

    # 7. _segment_fg_ok with shared 1D origin_shift handles multiple near-integer scaled endpoints without IndexError.
    fg4 = np.ones((4, 4, 4), dtype=bool)
    fg4_c = np.ones((3, 3, 3), dtype=bool)
    p0_fg = np.array([[[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]], [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]], dtype=np.float64)
    p1_fg = p0_fg + np.array([[[0.0, 0.0, 0.5], [0.0, 0.5, 0.5]], [[0.0, 0.0, 0.5], [0.0, 0.5, 0.5]]], dtype=np.float64)
    er_fg = (np.array([[2.0, 2.0, 2.0], [2.0, 2.0, 2.0]]), np.array([[0.0, 1.0, 1.0], [0.0, 1.0, 1.0]]), 2.0)
    ok_fg = _segment_fg_ok(
        fg4.ravel(), fg4_c, (4, 4, 4), p0_fg, p1_fg,
        np.ones((2, 2), dtype=bool), np.ones((2, 2), dtype=bool),
        origin_shift=np.zeros(3, dtype=np.int64), exact_ray_blk=er_fg,
    )
    assert ok_fg.shape == (2, 2) and np.all(ok_fg)


def test_v25_edge_case_regressions() -> None:
    import math
    from vesuvius_windsync.wsm_bridge import _segment_phi_monotone_ok

    # 1. Continuous integer-z radial monotonicity catches inward dip between z=6 and z=7 even when integer t increases.
    s32 = 32
    zz32, _, xx32 = np.meshgrid(np.arange(s32), np.arange(s32), np.arange(s32), indexing="ij")
    phi_uz = ((zz32 + xx32) / 8.0).astype(np.float64)
    n_zx = np.array([1.0, 0.0, 1.0], dtype=np.float32) / math.sqrt(2.0)
    q_zx = _q_from_normals(np.broadcast_to(n_zx, (s32, s32, s32, 3)))
    bp_zx = np.where((zz32 == 4) & (xx32 == 4), 1.0, 0.4).astype(np.float32)
    cfg_uz = WSMRayConfig(
        margin=1, ray_stride=32, band_thresh=0.35, min_crossings_per_ray=3,
        cone_angles_deg=(0.0,), axial_tilt_deg=0.0, include_radial=False,
    )
    def _kink_umb(z):
        za = np.asarray(z, dtype=np.float64)
        return np.stack((np.ones_like(za), -10.0 + 1.05 * np.clip(za - 6.0, 0.0, 1.0)), axis=-1)
    st_kink = extract_rays_from_tile(
        phi_uz, bp_zx, q_zx, np.ones((s32, s32, s32), dtype=bool), (0, 0, 0), _kink_umb, cfg_uz
    )
    # The inward dip on z in [6, 7] splits off the z=4 crossing so no retained segment spans [6, 7].
    assert st_kink.num_rays == 1 and float(st_kink.crossing_positions_zyx()[:, 0].min()) > 7.5
    # On a 16^3 tile (crossings only at z=4,8,12), splitting at 4->8 leaves <3 crossings and drops the ray.
    st_kink16 = extract_rays_from_tile(
        phi_uz[:16, :16, :16], bp_zx[:16, :16, :16], q_zx[:, :16, :16, :16],
        np.ones((16, 16, 16), dtype=bool), (0, 0, 0), _kink_umb,
        dataclasses.replace(cfg_uz, ray_stride=16),
    )
    assert st_kink16.num_rays == 0

    # 2. Foreground-only axial z-edges take priority over unvisited non-foreground y=2 plane.
    s16 = 16
    zz16, yy16, xx16 = np.meshgrid(np.arange(s16), np.arange(s16), np.arange(s16), indexing="ij")
    fg_y1 = yy16 == 1
    bp_z4 = np.where((zz16 % 4) == 0, 1.0, 0.4).astype(np.float32)
    q_zx16 = _q_from_normals(np.broadcast_to(n_zx, (s16, s16, s16, 3)))
    cfg_z16 = WSMRayConfig(
        margin=1, ray_stride=16, band_thresh=0.35, min_crossings_per_ray=3,
        cone_angles_deg=(0.0,), axial_tilt_deg=0.0, include_radial=False,
    )
    phi_bg_p = (zz16 / 4.0).astype(np.float64)
    phi_bg_p[:, 2, :] = zz16[:, 2, :] / 4.0 + 1.0
    phi_bg_m = (zz16 / 4.0).astype(np.float64)
    phi_bg_m[:, 2, :] = zz16[:, 2, :] / 4.0 - 1.0
    st_bgp = extract_rays_from_tile(phi_bg_p, bp_z4, q_zx16, fg_y1, (0, 0, 0), _umbilicus(0.0, -99.0), cfg_z16)
    st_bgm = extract_rays_from_tile(phi_bg_m, bp_z4, q_zx16, fg_y1, (0, 0, 0), _umbilicus(0.0, -99.0), cfg_z16)
    assert st_bgp.num_rays == 1 and st_bgm.num_rays == 1
    assert st_bgp.num_crossings == 3 and st_bgm.num_crossings == 3
    assert np.allclose(st_bgp.crossing_positions_zyx(), st_bgm.crossing_positions_zyx(), atol=1e-6)

    # 3. Ridge-anchored raw_shift + exact raw recovery preserves cancelled +/-2^1023 extreme-corner crossings.
    T_big = float(2**1023)
    phi_can = np.full((s16, s16, s16), -T_big, dtype=np.float64)
    phi_can[1, 1, :] = np.arange(s16, dtype=np.float64) / 4.0
    phi_can[2, 2, :] = np.arange(s16, dtype=np.float64) / 4.0
    phi_can[1, 2, :] = T_big
    bp_can = np.zeros((s16, s16, s16), dtype=np.float32)
    bp_can[1, 1, :] = 0.4
    bp_can[1, 1, 0] = 1.0
    q16 = np.zeros((5, s16, s16, s16), dtype=np.float32)
    cfg_can = WSMRayConfig(margin=1, ray_stride=16, band_thresh=0.35, min_crossings_per_ray=3, coord_scale=0.3)
    st_can = extract_rays_from_tile(
        phi_can, bp_can, q16, np.ones((s16, s16, s16), dtype=bool), (0, 0, 0), _umbilicus(0.3, -99.0), cfg_can
    )
    assert st_can.num_rays == 1 and st_can.num_crossings == 3

    # 4. Overflow-free vertex formula C + 0.5*B*s* handles phi=2^600*(z-yx+zyx) under np.errstate(over='raise').
    z2, y2, x2 = np.meshgrid(np.arange(2), np.arange(2), np.arange(2), indexing="ij")
    phi_600 = (float(2**600) * (z2 - y2 * x2 + z2 * y2 * x2)).astype(np.float64)
    p0_6 = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
    p1_6 = np.array([[0.5, 0.5, 0.5]], dtype=np.float64)
    with np.errstate(over="raise", invalid="raise"):
        ok_6a = _segment_phi_monotone_ok(phi_600.ravel(), (2, 2, 2), True, p0_6, p1_6)
        ok_6b = _segment_phi_monotone_ok(
            phi_600.ravel(), (2, 2, 2), True, np.repeat(p0_6, 40, axis=0), np.repeat(p1_6, 40, axis=0)
        )
    assert bool(ok_6a[0]) and np.all(ok_6b)

    # 5. WSMNormalAccumulator.add_tile explicitly masks background NaN Q so 0 * NaN never poisons foreground bins.
    acc_bg = WSMNormalAccumulator((0.0, 0.0, 0.0), (2.0, 2.0, 2.0), (1, 1, 1))
    q_bg = _q_from_normals(np.broadcast_to(np.array([0.0, 0.0, 1.0], np.float32), (2, 2, 2, 3))).copy()
    q_bg[:, 0, 0, 0] = np.nan
    fg_bg = np.ones((2, 2, 2), dtype=bool)
    fg_bg[0, 0, 0] = False
    acc_bg.add_tile(q_bg, np.ones((2, 2, 2), dtype=np.float32), fg_bg, (0, 0, 0), margin=0)
    assert np.isfinite(acc_bg.w_sum[0, 0, 0]) and float(acc_bg.w_sum[0, 0, 0]) > 0.0
    assert np.all(np.isfinite(acc_bg.q_sum))

    # 6. Channel-last Q of shape (5, 16, 16, 5) for phi shape (5, 16, 16) dispatches by full shape (not reshaped).
    _, _, xx5 = np.meshgrid(np.arange(5), np.arange(16), np.arange(16), indexing="ij")
    phi_5 = (xx5 / 4.0).astype(np.float64)
    bp_5 = np.where((xx5 % 4) == 0, 1.0, 0.4).astype(np.float32)
    q_ch_first = _q_from_normals(np.broadcast_to(np.array([0.0, 0.0, 1.0], np.float32), (5, 16, 16, 3)))
    q_ch_last = np.moveaxis(q_ch_first, 0, -1)
    assert q_ch_last.shape == (5, 16, 16, 5)
    cfg_5 = WSMRayConfig(
        margin=1, ray_stride=16, band_thresh=0.35, min_crossings_per_ray=3,
        cone_angles_deg=(0.0,), axial_tilt_deg=0.0, include_radial=False,
    )
    st_5 = extract_rays_from_tile(
        phi_5, bp_5, q_ch_last, np.ones((5, 16, 16), dtype=bool), (0, 0, 0), _umbilicus(1.0, -99.0), cfg_5
    )
    assert st_5.num_rays == 1 and st_5.num_crossings == 3
    acc_5 = WSMNormalAccumulator((0.0, 0.0, 0.0), (5.0, 16.0, 16.0), (1, 1, 1))
    acc_5.add_tile(q_ch_last, bp_5, np.ones((5, 16, 16), dtype=bool), (0, 0, 0), margin=0)
    assert float(acc_5.w_sum[0, 0, 0]) > 0.0
    with pytest.raises(ValueError, match="Q must have shape"):
        extract_rays_from_tile(
            phi_5, bp_5, np.zeros((5, 8, 32, 5), dtype=np.float32),
            np.ones((5, 16, 16), dtype=bool), (0, 0, 0), _umbilicus(1.0, -99.0), cfg_5,
        )


def test_v26_edge_case_regressions() -> None:
    import math
    from vesuvius_windsync.wsm_bridge import _segment_phi_monotone_ok

    s16 = 16
    zz16, yy16, xx16 = np.meshgrid(np.arange(s16), np.arange(s16), np.arange(s16), indexing="ij")
    n_zx = np.array([1.0, 0.0, 1.0], dtype=np.float32) / math.sqrt(2.0)
    q_zx16 = _q_from_normals(np.broadcast_to(n_zx, (s16, s16, s16, 3)))
    phi_uz16 = ((zz16 + xx16) / 8.0).astype(np.float64)
    bp_zx16 = np.where((zz16 == 4) & (xx16 == 4), 1.0, 0.4).astype(np.float32)
    fg16 = np.ones((s16, s16, s16), dtype=bool)
    cfg_uz16 = WSMRayConfig(
        margin=1, ray_stride=16, band_thresh=0.35, min_crossings_per_ray=3,
        cone_angles_deg=(0.0,), axial_tilt_deg=0.0, include_radial=False,
    )

    # 1. Quarter-slice checkpoints catch U(z)=(1, -10 + sin^2(2*pi*z)) dip at z=6.25 (not skipped by 0.5-probe).
    def _sin2_umb(z):
        za = np.asarray(z, dtype=np.float64)
        return np.stack((np.ones_like(za), -10.0 + np.sin(2.0 * math.pi * za) ** 2), axis=-1)
    assert extract_rays_from_tile(phi_uz16, bp_zx16, q_zx16, fg16, (0, 0, 0), _sin2_umb, cfg_uz16).num_rays == 0

    # 2. Chunked integer-z knot check catches narrow spike at z=24576 under coord_scale=4096 (no 4096-point cap).
    def _spike_umb(z):
        za = np.asarray(z, dtype=np.float64)
        return np.stack((np.full_like(za, 4096.0), -40960.0 + 3.0 * np.maximum(0.0, 1.0 - np.abs(za - 24576.0))), axis=-1)
    cfg_sc4096 = dataclasses.replace(cfg_uz16, coord_scale=4096.0)
    assert extract_rays_from_tile(phi_uz16, bp_zx16, q_zx16, fg16, (0, 0, 0), _spike_umb, cfg_sc4096).num_rays == 0

    # 3. Exact Fraction radial derivative fallback catches U(z)=(7-clip(z-6,0,1), 2^-52) negative dot at z=6.
    q_ex = np.broadcast_to(
        np.array([1.0 / 6.0, -1.0 / 3.0, 0.0, 0.5, 0.0], dtype=np.float64).reshape(5, 1, 1, 1),
        (5, s16, s16, s16),
    ).copy()
    def _subulp_umb(z):
        za = np.asarray(z, dtype=np.float64)
        return np.stack((7.0 - np.clip(za - 6.0, 0.0, 1.0), np.full_like(za, 2.0**-52)), axis=-1)
    cfg_oc05 = dataclasses.replace(cfg_uz16, min_outward_cos=0.05)
    assert extract_rays_from_tile(phi_uz16, bp_zx16, q_ex, fg16, (0, 0, 0), _subulp_umb, cfg_oc05).num_rays == 0

    # 4. Serialized float32 crossing_t overhang beyond z=6 into decreasing radius is certified and rejected.
    phi_ovh = ((zz16 - 1.0) / 2.0 + 2.0**-27).astype(np.float64)
    phi_ovh[0, :, :] = -1.0
    bp_z0 = np.where(zz16 == 0, 1.0, 0.4).astype(np.float32)
    def _kink2_umb(z):
        za = np.asarray(z, dtype=np.float64)
        return np.stack((np.ones_like(za), -10.0 + 2.0 * np.clip(za - 6.0, 0.0, 1.0)), axis=-1)
    cfg_ovh = dataclasses.replace(cfg_uz16, min_spacing_vox=2.0, max_ray_length=10)
    assert extract_rays_from_tile(phi_ovh, bp_z0, q_ex, fg16, (-1, 0, -1), _kink2_umb, cfg_ovh).num_rays == 0

    # 5. Foreground diagonal edges (fg=(y==1)&(z==x)) take priority over unvisited background y=2 plane.
    fg_diag = (yy16 == 1) & (zz16 == xx16)
    bp_z4 = np.where((zz16 % 4) == 0, 1.0, 0.4).astype(np.float32)
    phi_dp = (zz16 / 4.0).astype(np.float64)
    phi_dp[:, 2, :] = zz16[:, 2, :] / 4.0 + 1.0
    phi_dm = (zz16 / 4.0).astype(np.float64)
    phi_dm[:, 2, :] = zz16[:, 2, :] / 4.0 - 1.0
    st_dp = extract_rays_from_tile(phi_dp, bp_z4, q_ex, fg_diag, (0, 0, 0), _umbilicus(0.0, -99.0), cfg_uz16)
    st_dm = extract_rays_from_tile(phi_dm, bp_z4, q_ex, fg_diag, (0, 0, 0), _umbilicus(0.0, -99.0), cfg_uz16)
    assert st_dp.num_rays == 1 and st_dm.num_rays == 1
    assert st_dp.num_crossings == 3 and st_dm.num_crossings == 3

    # 6. Collapsed dp==0 on exact-reconciled floor jump in _segment_fg_ok escalates without 0/0 RuntimeWarning.
    q16_0 = np.zeros((5, s16, s16, s16), dtype=np.float32)
    cfg_dp0 = WSMRayConfig(margin=1, ray_stride=1, band_thresh=0.35, min_crossings_per_ray=3, coord_scale=1.6)
    with np.errstate(divide="raise", invalid="raise"):
        st_dp0 = extract_rays_from_tile(
            xx16 / 4.0, np.where((xx16 % 4) == 0, 1.0, 0.4).astype(np.float32),
            q16_0, zz16 == 1, (-1, 3, -1), _umbilicus(8.0 - 2.0**-48, -102.4), cfg_dp0,
        )
    assert st_dp0.num_rays >= 1

    # 7. Adjacent +/-2^1023 samples at x=13,14 never emit overflow RuntimeWarning and preserve earlier 3 crossings.
    T_big = float(2**1023)
    phi_ovd = (xx16 / 4.0).astype(np.float64)
    phi_ovd[:, :, 13] = -T_big
    phi_ovd[:, :, 14] = T_big
    bp_x0 = np.where(xx16 == 0, 1.0, 0.4).astype(np.float32)
    cfg16 = WSMRayConfig(margin=1, ray_stride=16, band_thresh=0.35, min_crossings_per_ray=3)
    st_ovd = extract_rays_from_tile(phi_ovd, bp_x0, q16_0, fg16, (0, 0, 0), _umbilicus(1.0, -99.0), cfg16)
    assert st_ovd.num_rays == 1 and st_ovd.num_crossings == 3

    # 8. Single -DBL_MAX ridge outlier at [0,0,0] is ignored by ridge-median centering, preserving all 3 crossings.
    phi_dmax = (xx16 / 4.0).astype(np.float64)
    phi_dmax[0, 0, 0] = -float(np.finfo(np.float64).max)
    st_dmax = extract_rays_from_tile(phi_dmax, bp_x0, q16_0, fg16, (0, 0, 0), _umbilicus(1.0, -99.0), cfg16)
    assert st_dmax.num_rays == 1 and st_dmax.num_crossings == 3

    # 9. Zero-band vote median in orient_tile_phase_outward uses exact Fraction median without overflow on 0.5/1.5*2^1023.
    phi_zm = np.array([[[0.0, T_big]]], dtype=np.float64)
    _, sgn_zm = orient_tile_phase_outward(
        phi_zm, np.zeros_like(phi_zm, dtype=np.float32), np.ones_like(phi_zm, dtype=bool),
        (0, 0, 0), _umbilicus(0.0, -0.5),
    )
    assert sgn_zm == 1.0

    # 10. Ambiguous (5,5,5,5) Q layout raises ValueError in auto mode and succeeds with explicit q_layout='channel_last'.
    acc555 = WSMNormalAccumulator((0.0, 0.0, 0.0), (5.0, 5.0, 5.0), (1, 1, 1))
    q555_cf = _q_from_normals(np.broadcast_to(np.array([0.0, 0.0, 1.0], np.float32), (5, 5, 5, 3)))
    q555_cl = np.moveaxis(q555_cf, 0, -1)
    fg555 = np.zeros((5, 5, 5), dtype=bool)
    fg555[2, 2, 2] = True
    bp555 = np.ones((5, 5, 5), dtype=np.float32)
    with pytest.raises(ValueError, match="Ambiguous Q shape"):
        acc555.add_tile(q555_cl, bp555, fg555, (0, 0, 0), margin=0)
    acc555.add_tile(q555_cl, bp555, fg555, (0, 0, 0), margin=0, q_layout="channel_last")
    _, coh555 = acc555.finalize()
    assert float(coh555[0, 0, 0]) > 0.99

    # 11. Batched exact_rows (>32 near-tie rows) on phi=2^600*(z - (y-1)+(x-1)+...) runs qmin_b overflow-free under over='raise'.
    z3, y3, x3 = np.meshgrid(np.arange(2), np.arange(3), np.arange(3), indexing="ij")
    yl, xl = np.maximum(y3 - 1, 0), np.maximum(x3 - 1, 0)
    phi_600_3 = (float(2**600) * (z3 - yl * xl + z3 * yl * xl)).astype(np.float64)
    p0_b40 = np.repeat(np.array([[0.0, 0.5, 0.5]], dtype=np.float64), 40, axis=0)
    p1_b40 = np.repeat(np.array([[0.5, 1.5, 1.5 + 1e-14]], dtype=np.float64), 40, axis=0)
    with np.errstate(over="raise", invalid="raise"):
        ok_b40 = _segment_phi_monotone_ok(phi_600_3.ravel(), (2, 3, 3), True, p0_b40, p1_b40)
    assert ok_b40.shape == (40,) and np.all(ok_b40)


def test_v27_edge_case_regressions() -> None:
    s16 = 16
    zz16, yy16, xx16 = np.meshgrid(np.arange(s16), np.arange(s16), np.arange(s16), indexing="ij")
    fg16 = np.ones((s16, s16, s16), dtype=bool)
    q16_0 = np.zeros((5, s16, s16, s16), dtype=np.float32)
    q_ex = np.broadcast_to(
        np.array([1.0 / 6.0, -1.0 / 3.0, 0.0, 0.5, 0.0], dtype=np.float64).reshape(5, 1, 1, 1),
        (5, s16, s16, s16),
    ).copy()
    phi_uz16 = ((zz16 + xx16) / 8.0).astype(np.float64)
    bp_zx16 = np.where((zz16 == 4) & (xx16 == 4), 1.0, 0.4).astype(np.float32)
    cfg_uz16 = WSMRayConfig(
        margin=1, ray_stride=16, band_thresh=0.35, min_crossings_per_ray=3,
        cone_angles_deg=(0.0,), axial_tilt_deg=0.0, include_radial=False,
    )

    # 1. Exact integer-knot rational umbilicus interpolation catches -2^-42 derivative lost in quarter-slice rounding.
    def _knot_round_umb(z):
        za = np.asarray(z, dtype=np.float64)
        return np.stack((49.0 - (0.125 + 2.0**-47) * np.clip(za - 6.0, 0.0, 1.0), np.full_like(za, -(2.0**-43))), axis=-1)
    assert (
        extract_rays_from_tile(
            phi_uz16, bp_zx16, q_ex, fg16, (0, 0, 0), _knot_round_umb, dataclasses.replace(cfg_uz16, min_outward_cos=0.01)
        ).num_rays
        == 0
    )

    # 2. Split oz = oz_int + oz_rem preserves float32 crossing_t overhang beyond z = 2^32 + 6 at origin_z = 2^32 - 1.
    z_base = float(2**32)
    phi_ovh = ((zz16 - 1.0) / 2.0 + 2.0**-27).astype(np.float64)
    phi_ovh[0, :, :] = -1.0
    bp_z0 = np.where(zz16 == 0, 1.0, 0.4).astype(np.float32)
    def _kink_hi_umb(z):
        za = np.asarray(z, dtype=np.float64)
        return np.stack((np.ones_like(za), -10.0 + 2.0 * np.clip(za - (z_base + 6.0), 0.0, 1.0)), axis=-1)
    cfg_ovh = dataclasses.replace(cfg_uz16, min_spacing_vox=2.0, max_ray_length=10)
    assert extract_rays_from_tile(phi_ovh, bp_z0, q_ex, fg16, (2**32 - 1, 0, -1), _kink_hi_umb, cfg_ovh).num_rays == 0

    # 3. Sole -DBL_MAX ridge voxel (bp[0,0,0]=1, 0.4 elsewhere) falls back to representable fg median, keeping 3 crossings.
    phi_sole = (xx16 / 4.0).astype(np.float64)
    phi_sole[0, 0, 0] = -float(np.finfo(np.float64).max)
    bp_sole = np.full((s16, s16, s16), 0.4, dtype=np.float32)
    bp_sole[0, 0, 0] = 1.0
    cfg16 = WSMRayConfig(margin=1, ray_stride=16, band_thresh=0.35, min_crossings_per_ray=3)
    st_sole = extract_rays_from_tile(phi_sole, bp_sole, q16_0, fg16, (0, 0, 0), _umbilicus(1.0, -99.0), cfg16)
    assert st_sole.num_rays == 1 and st_sole.num_crossings == 3

    # 4. Active +inf corner in _segment_phi_monotone_ok is masked before polynomial arithmetic (no inf*0 warning).
    phi_inf = (yy16 / 2.0).astype(np.float64)
    phi_inf[:, 3, 1] = np.inf
    bp_y0 = np.where(yy16 == 0, 1.0, 0.4).astype(np.float32)
    cfg_inf = WSMRayConfig(margin=1, ray_stride=16, band_thresh=0.35, min_crossings_per_ray=3, min_spacing_vox=2.0)
    with np.errstate(invalid="raise", over="raise"):
        st_inf = extract_rays_from_tile(phi_inf, bp_y0, q16_0, fg16, (0, 0, 0), _umbilicus(-3.0, -2.0), cfg_inf)
    assert st_inf.num_rays >= 0

    # 5. Extreme projection phi=1e288*x with distant umbilicus U=(1,-1e21) never overflows to inf in _orient_tile_phase_sign.
    phi_1e288 = (1e288 * xx16).astype(np.float64)
    bp_zero = np.zeros((s16, s16, s16), dtype=np.float32)
    cfg_z0 = WSMRayConfig(margin=1, ray_stride=16, band_thresh=0.0, min_crossings_per_ray=3)
    with np.errstate(over="raise", invalid="raise"):
        _, sgn_288 = orient_tile_phase_outward(phi_1e288, bp_zero, fg16, (0, 0, 0), _umbilicus(1.0, -1e21), band_thresh=0.0)
        st_288 = extract_rays_from_tile(phi_1e288, bp_zero, q16_0, fg16, (0, 0, 0), _umbilicus(1.0, -1e21), cfg_z0)
    assert sgn_288 == 1.0 and st_288.num_rays == 0


def test_v28_edge_case_regressions() -> None:
    import math
    import torch

    s16 = 16
    zz16, yy16, xx16 = np.meshgrid(np.arange(s16), np.arange(s16), np.arange(s16), indexing="ij")
    fg16 = np.ones((s16, s16, s16), dtype=bool)
    q16_0 = np.zeros((5, s16, s16, s16), dtype=np.float32)
    z_base = float(2**32)
    bp_z0 = np.where(zz16 == 0, 1.0, 0.4).astype(np.float32)
    n_30 = np.array([0.5, 0.0, math.sqrt(3.0) / 2.0], dtype=np.float64)
    q_30_1 = np.array(
        [
            n_30[0] * n_30[0] - 1.0 / 3.0,
            n_30[1] * n_30[1] - 1.0 / 3.0,
            n_30[0] * n_30[1],
            n_30[0] * n_30[2],
            n_30[1] * n_30[2],
        ],
        dtype=np.float64,
    ).reshape(5, 1, 1, 1)
    q_30 = np.broadcast_to(q_30_1, (5, s16, s16, s16)).copy()
    cfg_30 = WSMRayConfig(
        margin=1, ray_stride=16, band_thresh=0.35, min_crossings_per_ray=3,
        cone_angles_deg=(0.0,), axial_tilt_deg=0.0, include_radial=False,
        min_spacing_vox=2.0, max_ray_length=14,
    )

    # 1. Exact knot tracking preserves actual crossing endpoint t=12+2^-44 past z=2^32+6 without snapping it back to 12.
    phi_k1 = ((zz16 - 1.0) / 2.0 - 2.0**-46).astype(np.float64)
    phi_k1[0, :, :] = -1.0
    phi_k1[1, :, :] = 0.0
    def _kink_hi_2(z):
        za = np.asarray(z, dtype=np.float64)
        return np.stack((np.ones_like(za), -10.0 + 2.0 * np.clip(za - (z_base + 6.0), 0.0, 1.0)), axis=-1)
    assert extract_rays_from_tile(phi_k1, bp_z0, q_30, fg16, (2**32 - 1, 0, -1), _kink_hi_2, cfg_30).num_rays == 0

    # 2. Global-z rounding uncertainty * umbilicus slope catches negative radial derivative at t=12.25+2^-22.
    phi_k2 = ((zz16 - 1.0) / 2.0 - (1.0 / 16.0 + 2.0**-24)).astype(np.float64)
    phi_k2[0, :, :] = -1.0
    phi_k2[1, :, :] = 0.0
    def _kink_hi_slope(z):
        za = np.asarray(z, dtype=np.float64)
        return np.stack((np.ones_like(za), -10.0 + 1.732051 * np.clip(za - (z_base + 6.0), 0.0, 1.0)), axis=-1)
    assert extract_rays_from_tile(phi_k2, bp_z0, q_30, fg16, (2**32 - 1, 0, -1), _kink_hi_slope, cfg_30).num_rays == 0

    # 3. Extreme opposite-sign phases [2^1023, -2^1023] orient strictly outward-decreasing phase to -1 without overflow.
    T_big = float(2**1023)
    phi_ext = np.array([[[T_big, -T_big]]], dtype=np.float64)
    with np.errstate(over="raise", invalid="raise"):
        _, sgn_ext = orient_tile_phase_outward(
            phi_ext, np.ones_like(phi_ext, dtype=np.float32), np.ones_like(phi_ext, dtype=bool),
            (0, 0, 0), _umbilicus(0.0, -1.0),
        )
    assert sgn_ext == -1.0

    # 4. Diagonal r_proj with (-1e308, -1e308) umbilicus normalizes before addition (zero overflow warning, exact sign).
    phi_diag_ov = np.zeros((1, 2, 2), dtype=np.float64)
    phi_diag_ov[0, 1, 1] = 1.0
    fg_diag_ov = np.zeros((1, 2, 2), dtype=bool)
    fg_diag_ov[0, 0, 0] = True
    fg_diag_ov[0, 1, 1] = True
    with np.errstate(over="raise", invalid="raise"):
        _, sgn_dov = orient_tile_phase_outward(
            phi_diag_ov, np.ones((1, 2, 2), dtype=np.float32), fg_diag_ov,
            (0, 0, 0), _umbilicus(-1e308, -1e308),
        )
    assert sgn_dov == 1.0

    # 5. Huge umbilicus (1, -1e21) and (1, -1e200) preserve all 3 valid x/4 crossings without r^2 cancellation or overflow.
    phi_x4 = (xx16 / 4.0).astype(np.float64)
    bp_x0 = np.where(xx16 == 0, 1.0, 0.4).astype(np.float32)
    cfg16 = WSMRayConfig(margin=1, ray_stride=16, band_thresh=0.35, min_crossings_per_ray=3)
    with np.errstate(over="raise", invalid="raise"):
        st_u21 = extract_rays_from_tile(phi_x4, bp_x0, q16_0, fg16, (0, 0, 0), _umbilicus(1.0, -1e21), cfg16)
        st_u200 = extract_rays_from_tile(phi_x4, bp_x0, q16_0, fg16, (0, 0, 0), _umbilicus(1.0, -1e200), cfg16)
    assert st_u21.num_rays == 1 and st_u21.num_crossings == 3
    assert st_u200.num_rays == 1 and st_u200.num_crossings == 3

    # 6. eigendecomp_q_3x3_numpy & eigendecomp_q_3x3_torch pre-scale extreme Q=(2^600,0,0,0,0) -> aniso=1, zero warnings.
    q_600 = np.array([float(2**600), 0.0, 0.0, 0.0, 0.0], dtype=np.float64).reshape(5, 1)
    with np.errstate(over="raise", invalid="raise"):
        n_np, a_np = eigendecomp_q_3x3_numpy(q_600)
    assert np.all(np.isfinite(n_np)) and abs(float(a_np[0]) - 1.0) <= 1e-12
    assert abs(abs(float(n_np[0, 0])) - 1.0) <= 1e-12
    n_th, a_th = eigendecomp_q_3x3_torch(torch.from_numpy(q_600[None, ...]))
    assert torch.isfinite(n_th).all() and abs(float(a_th[0, 0]) - 1.0) <= 1e-6

    # 7. Representability checks reject float32 g_recon_32 overflow (scale=2^127) and >2^52 tilted knots (scale=2^64) cleanly.
    cfg_s127 = WSMRayConfig(margin=1, ray_stride=16, band_thresh=0.35, min_crossings_per_ray=3, coord_scale=float(2**127))
    with np.errstate(over="raise", invalid="raise"):
        st_s127 = extract_rays_from_tile(phi_x4, bp_x0, q16_0, fg16, (0, 0, 0), _umbilicus(float(2**127), 0.0), cfg_s127)
    assert st_s127.num_rays == 0
    q_ex = np.broadcast_to(
        np.array([1.0 / 6.0, -1.0 / 3.0, 0.0, 0.5, 0.0], dtype=np.float64).reshape(5, 1, 1, 1),
        (5, s16, s16, s16),
    ).copy()
    cfg_s64 = dataclasses.replace(cfg_30, coord_scale=float(2**64))
    phi_uz16 = ((zz16 + xx16) / 8.0).astype(np.float64)
    bp_zx16 = np.where((zz16 == 4) & (xx16 == 4), 1.0, 0.4).astype(np.float32)
    with np.errstate(over="raise", invalid="raise"):
        st_s64 = extract_rays_from_tile(phi_uz16, bp_zx16, q_ex, fg16, (0, 0, 0), _umbilicus(float(2**64), 0.0), cfg_s64)
    assert st_s64.num_rays == 0

    # 8. WSMNormalAccumulator.add_tile saturates out-of-range cell index ~1e20 (span=1e-20) without OverflowError.
    acc_tiny = WSMNormalAccumulator((0.0, 0.0, 0.0), (1e-20, 1.0, 1.0), (1, 1, 1))
    q_211 = _q_from_normals(np.broadcast_to(np.array([0.0, 0.0, 1.0], np.float32), (2, 1, 1, 3)))
    acc_tiny.add_tile(q_211, np.ones((2, 1, 1), dtype=np.float32), np.ones((2, 1, 1), dtype=bool), (0, 0, 0), margin=0)
    assert acc_tiny.tiles_added == 1 and np.isfinite(acc_tiny.w_sum[0, 0, 0]) and float(acc_tiny.w_sum[0, 0, 0]) > 0.0


def test_v29_edge_case_regressions() -> None:
    import math
    import torch
    from vesuvius_windsync.wsm_bridge import _find_trilinear_crossing_frac, _radial_hat

    s16 = 16
    zz16, yy16, xx16 = np.meshgrid(np.arange(s16), np.arange(s16), np.arange(s16), indexing="ij")
    fg16 = np.ones((s16, s16, s16), dtype=bool)
    q16_0 = np.zeros((5, s16, s16, s16), dtype=np.float32)
    z_base = float(2**32)
    bp_z0 = np.where(zz16 == 0, 1.0, 0.4).astype(np.float32)
    n_30 = np.array([0.5, 0.0, math.sqrt(3.0) / 2.0], dtype=np.float64)
    q_30_1 = np.array(
        [
            n_30[0] * n_30[0] - 1.0 / 3.0,
            n_30[1] * n_30[1] - 1.0 / 3.0,
            n_30[0] * n_30[1],
            n_30[0] * n_30[2],
            n_30[1] * n_30[2],
        ],
        dtype=np.float64,
    ).reshape(5, 1, 1, 1)
    q_30 = np.broadcast_to(q_30_1, (5, s16, s16, s16)).copy()
    cfg_30 = WSMRayConfig(
        margin=1, ray_stride=16, band_thresh=0.35, min_crossings_per_ray=3,
        cone_angles_deg=(0.0,), axial_tilt_deg=0.0, include_radial=False,
        min_spacing_vox=2.0, max_ray_length=14,
    )

    # 1. Quantized large-magnitude Ux = -2^54 + 2*clip(z-(z_base+6), 0, 1) escalates to exact integer-knot slope.
    phi_k2 = ((zz16 - 1.0) / 2.0 - (1.0 / 16.0 + 2.0**-24)).astype(np.float64)
    phi_k2[0, :, :] = -1.0
    phi_k2[1, :, :] = 0.0
    def _quant_ux_umb(z):
        za = np.asarray(z, dtype=np.float64)
        return np.stack((np.ones_like(za), -(2.0**54) + 2.0 * np.clip(za - (z_base + 6.0), 0.0, 1.0)), axis=-1)
    assert extract_rays_from_tile(phi_k2, bp_z0, q_30, fg16, (2**32 - 1, 0, -1), _quant_ux_umb, cfg_30).num_rays == 0

    # 2. Sub-ULP root overhang t = 12 + 6/(2^52+3) whose midpoint rounds to 12 is still certified via [u_lo, u_hi].
    phi_sub = ((zz16 - 7.0) / 2.0).astype(np.float64)
    phi_sub[7, :, :] = -3.0 * (2.0**-53)
    phi_sub[15, :, :] = 0.0
    bp_z15 = np.where(zz16 == 15, 1.0, 0.4).astype(np.float32)
    def _kink_hi_2(z):
        za = np.asarray(z, dtype=np.float64)
        return np.stack((np.ones_like(za), -10.0 + 2.0 * np.clip(za - (z_base + 6.0), 0.0, 1.0)), axis=-1)
    assert extract_rays_from_tile(phi_sub, bp_z15, q_30, fg16, (2**32 - 1, 0, -1), _kink_hi_2, cfg_30).num_rays == 0

    # 3. Common per-voxel scaling across (dphi_y, dphi_x) preserves +1.25*T sign when only dphi_y overflows.
    T_big = float(2**1023)
    phi_cs = np.array([[[-T_big, -1.75 * T_big], [T_big, 0.0]]], dtype=np.float64)
    bp_cs = np.zeros((1, 2, 2), dtype=np.float32)
    bp_cs[0, 0, 0] = 1.0
    with np.errstate(over="raise", invalid="raise"):
        _, sgn_cs = orient_tile_phase_outward(
            phi_cs, bp_cs, np.ones((1, 2, 2), dtype=bool), (0, 0, 0), _umbilicus(-1.0, -1.0), band_thresh=0.5
        )
    assert sgn_cs == 1.0

    # 4. Broadcast overflow mask in _safe_diff_sign_preserving handles 1D vs 2D operands without IndexError.
    phi_const = np.zeros((1, 2, 1), dtype=np.float64)
    with np.errstate(over="raise", invalid="raise"):
        _, sgn_bc = orient_tile_phase_outward(
            phi_const, np.ones((1, 2, 1), dtype=np.float32), np.ones((1, 2, 1), dtype=bool),
            (0, 0, 0), _umbilicus(-T_big, 0.0), coord_scale=T_big,
        )
    assert sgn_bc in (-1.0, 1.0)

    # 5. eigendecomp_q_3x3_numpy handles q=(DBL_MAX,0,0,0,0) with zero eager-multiply overflow warning.
    dmax = float(np.finfo(np.float64).max)
    q_dmax = np.array([dmax, 0.0, 0.0, 0.0, 0.0], dtype=np.float64).reshape(5, 1)
    with np.errstate(over="raise", invalid="raise"):
        n_dm, a_dm = eigendecomp_q_3x3_numpy(q_dmax)
    assert np.all(np.isfinite(n_dm)) and abs(float(a_dm[0]) - 1.0) <= 1e-12

    # 6. Near-repeated large tensor Q=(2^60, 2^60, 0.25, 0, 0) recovers exact gap 0.5 in both NumPy and Torch.
    q_nr = np.array([float(2**60), float(2**60), 0.25, 0.0, 0.0], dtype=np.float64).reshape(5, 1)
    with np.errstate(over="raise", invalid="raise"):
        n_nr_np, a_nr_np = eigendecomp_q_3x3_numpy(q_nr)
    assert abs(float(a_nr_np[0]) - 0.5) <= 1e-12
    assert abs(abs(float(n_nr_np[0, 0])) - math.sqrt(0.5)) <= 1e-12
    n_nr_th, a_nr_th = eigendecomp_q_3x3_torch(torch.from_numpy(q_nr[None, ...]))
    assert abs(float(a_nr_th[0, 0]) - 0.5) <= 1e-6

    # 7. _radial_hat, rad_ok_q, and _scaled_outward_bad handle U=(-1.5e308, -1.5e308) with zero overflow warning.
    phi_x4 = (xx16 / 4.0).astype(np.float64)
    bp_x0 = np.where(xx16 == 0, 1.0, 0.4).astype(np.float32)
    cfg16 = WSMRayConfig(margin=1, ray_stride=16, band_thresh=0.35, min_crossings_per_ray=3)
    with np.errstate(over="raise", invalid="raise"):
        rh = _radial_hat(np.array([[0.0, 0.0, 0.0]]), _umbilicus(-1.5e308, -1.5e308))
        st_308 = extract_rays_from_tile(phi_x4, bp_x0, q16_0, fg16, (0, 0, 0), _umbilicus(-1.5e308, -1.5e308), cfg16)
    assert np.all(np.isfinite(rh)) and abs(float(np.linalg.norm(rh[0])) - 1.0) <= 1e-12
    assert st_308.num_rays >= 0

    # 8. coord_scale=2^1023 and huge origin=(2^90+2^65, 0, 0) reject unsupported geometry cleanly without warnings.
    cfg_huge_sc = dataclasses.replace(cfg16, coord_scale=T_big)
    with np.errstate(over="raise", invalid="raise"):
        st_hsc = extract_rays_from_tile(phi_x4, bp_x0, q16_0, fg16, (0, 0, 0), _umbilicus(0.0, -10.0), cfg_huge_sc)
        st_hor = extract_rays_from_tile(
            phi_x4, bp_x0, q16_0, fg16, (float(2**90) + float(2**65), 0.0, 0.0), _umbilicus(1.0, -1e21), cfg16
        )
    assert st_hsc.num_rays == 0 and st_hor.num_rays == 0

    # 9. _find_trilinear_crossing_frac handles coord_err*c_scale overflow and [-2^1023, +2^1023] bracket warning-free.
    phi_ov_c = phi_x4.copy()
    phi_ov_c[2, :, 1:] = T_big
    cfg_sc2 = dataclasses.replace(cfg16, coord_scale=2.0)
    with np.errstate(over="raise", invalid="raise"):
        st_ov_c = extract_rays_from_tile(
            phi_ov_c, bp_x0, q16_0, fg16, (2**48 - 1, 0, 0), _umbilicus(2.0, -198.0), cfg_sc2
        )
    assert st_ov_c.num_rays == 1 and st_ov_c.num_crossings == 3
    phi_br = np.zeros((2, 2, 2), dtype=np.float64)
    phi_br[:, :, 0] = -T_big
    phi_br[:, :, 1] = T_big
    with np.errstate(over="raise", invalid="raise"):
        u_br, ok_br = _find_trilinear_crossing_frac(
            phi_br.ravel(), (2, 2, 2), True,
            np.array([[0.0, 0.0, 0.0]]), np.array([[0.0, 0.0, 1.0]]),
            np.array([-T_big]), np.array([T_big]), np.array([0.0]),
            return_valid=True, raw_phi_vol=phi_br.ravel(),
        )
    assert bool(ok_br[0]) and abs(float(u_br[0]) - 0.5) <= 1e-9

    # 10. WSMNormalAccumulator.add_tile accumulates Qzz=FLT_MAX and Qzz=2^600 in float64 without overflow.
    for q_val in (float(np.finfo(np.float32).max), float(2**600)):
        acc_bigq = WSMNormalAccumulator((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), (1, 1, 1))
        q_big = np.zeros((5, 1, 1, 1), dtype=np.float64)
        q_big[0, 0, 0, 0] = q_val
        with np.errstate(over="raise", invalid="raise"):
            acc_bigq.add_tile(q_big, np.ones((1, 1, 1), dtype=np.float32), np.ones((1, 1, 1), dtype=bool), (0, 0, 0), margin=0)
            n_bq, c_bq = acc_bigq.finalize()
        assert np.all(np.isfinite(n_bq)) and abs(float(c_bq[0, 0, 0]) - 1.0) <= 1e-6

    # 11. WSMNormalAccumulator._flat_index matches exact add_tile binning (span=1.6,grid=8,z=1 -> 4) & subnormal span=2^-1074.
    acc_16 = WSMNormalAccumulator((0.0, 0.0, 0.0), (1.6, 1.0, 1.0), (8, 1, 1))
    fi_16, ok_16 = acc_16._flat_index(np.array([1.0]), np.array([0.0]), np.array([0.0]))
    assert bool(ok_16[0]) and int(fi_16[0]) == 4
    acc_sub = WSMNormalAccumulator((0.0, 0.0, 0.0), (2.0**-1074, 1.0, 1.0), (2, 1, 1))
    with np.errstate(divide="raise", over="raise", invalid="raise"):
        fi_sub, ok_sub = acc_sub._flat_index(np.array([0.0, 2.0**-1074]), np.array([0.0, 0.0]), np.array([0.0, 0.0]))
    assert bool(ok_sub[0]) and int(fi_sub[0]) == 0 and (not bool(ok_sub[1]))


def test_v30_edge_case_regressions(tmp_path) -> None:
    import math
    import torch
    import zarr
    from vesuvius_windsync.wsm_bridge import _find_trilinear_crossing_frac, _sample_trilinear

    s16 = 16
    zz16, yy16, xx16 = np.meshgrid(np.arange(s16), np.arange(s16), np.arange(s16), indexing="ij")
    fg16 = np.ones((s16, s16, s16), dtype=bool)
    bp_z0 = np.where(zz16 == 0, 1.0, 0.4).astype(np.float32)

    def _q64_from_n(n_vec: np.ndarray) -> np.ndarray:
        q1 = np.array(
            [
                n_vec[0] * n_vec[0] - 1.0 / 3.0,
                n_vec[1] * n_vec[1] - 1.0 / 3.0,
                n_vec[0] * n_vec[1],
                n_vec[0] * n_vec[2],
                n_vec[1] * n_vec[2],
            ],
            dtype=np.float64,
        ).reshape(5, 1, 1, 1)
        return np.broadcast_to(q1, (5, s16, s16, s16)).copy()

    cfg_30 = WSMRayConfig(
        margin=1, ray_stride=16, band_thresh=0.35, min_crossings_per_ray=3,
        cone_angles_deg=(0.0,), axial_tilt_deg=0.0, include_radial=False,
        min_spacing_vox=2.0, max_ray_length=14,
    )

    # 1. Global-y quantization at origin_y=2^42-2, dy=-2^-17 still catches inward radial dot on z=3..4.
    phi_z = ((zz16 - 1.0) / 2.0).astype(np.float64)
    phi_z[0, :, :] = -1.0
    n_y42 = np.array([0.5, -(2.0**-17), math.sqrt(0.75 - 2.0**-34)], dtype=np.float64)
    def _u_y42(z):
        za = np.asarray(z, dtype=np.float64)
        return np.stack((np.zeros_like(za), -(2.0**26) + np.clip(za - 3.0, 0.0, 1.0)), axis=-1)
    assert (
        extract_rays_from_tile(
            phi_z, bp_z0, _q64_from_n(n_y42), fg16, (-1, 2**42 - 2, -1), _u_y42,
            dataclasses.replace(cfg_30, min_outward_cos=0.0),
        ).num_rays
        == 0
    )

    # 2. Serialized float32 z rounding from B+6 to B+8 (B=2^26) certifies and catches inward interval B+7..B+8.
    n_30 = np.array([0.5, 0.0, math.sqrt(3.0) / 2.0], dtype=np.float64)
    B26 = float(2**26)
    def _u_b26(z):
        za = np.asarray(z, dtype=np.float64)
        return np.stack((np.ones_like(za), -10.0 + 2.0 * np.clip(za - (B26 + 7.0), 0.0, 1.0)), axis=-1)
    assert (
        extract_rays_from_tile(phi_z, bp_z0, _q64_from_n(n_30), fg16, (2**26 - 1, 0, -1), _u_b26, cfg_30).num_rays
        == 0
    )

    # 3. Valid ray whose exact final root lands at z=5 (t=20/3) is NOT falsely rejected by IVT u_hi overshoot.
    n_34 = np.array([0.75, 0.0, math.sqrt(7.0) / 4.0], dtype=np.float64)
    phi_z1 = (zz16 - 1.0).astype(np.float64)
    def _u_z5(z):
        za = np.asarray(z, dtype=np.float64)
        return np.stack((np.ones_like(za), -10.0 + 2.0 * np.clip(za - 5.0, 0.0, 1.0)), axis=-1)
    cfg_z5 = dataclasses.replace(cfg_30, max_ray_length=8, min_crossings_per_ray=5, min_spacing_vox=1.0)
    st_z5 = extract_rays_from_tile(phi_z1, bp_z0, _q64_from_n(n_34), fg16, (-1, 0, -1), _u_z5, cfg_z5)
    assert st_z5.num_rays == 1 and st_z5.num_crossings == 5

    # 4. Diagonal fallback applies common 0.25 scaling across (ry_g, rx_g) so 2T - T > 0 gives +1.
    T_big = float(2**1023)
    phi_d4 = np.zeros((1, 2, 2), dtype=np.float64)
    phi_d4[0, 1, 1] = 1.0
    fg_d4 = np.zeros((1, 2, 2), dtype=bool)
    fg_d4[0, 0, 0] = True
    fg_d4[0, 1, 1] = True
    with np.errstate(over="raise", invalid="raise"):
        _, sgn_d4 = orient_tile_phase_outward(
            phi_d4, np.ones((1, 2, 2), dtype=np.float32), fg_d4, (0.0, T_big, 0.0), _umbilicus(-T_big, T_big)
        )
    assert sgn_d4 == 1.0

    # 5. Cancellation-sensitive ridge projection -e^2 (e=2^-52) resolves via exact Fraction -> sign -1.
    eps52 = 2.0**-52
    phi_c5 = np.array([[[0.0, -1.0], [1.0 - eps52, 0.0]]], dtype=np.float64)
    fg_c5 = np.array([[[True, True], [True, False]]], dtype=bool)
    bp_c5 = np.array([[[1.0, 0.0], [0.125, 0.0]]], dtype=np.float32)
    _, sgn_c5 = orient_tile_phase_outward(phi_c5, bp_c5, fg_c5, (0, 0, 0), _umbilicus(-1.0 - eps52, -1.0), band_thresh=0.5)
    assert sgn_c5 == -1.0

    # 6. Near-repeated unit-scale Q=(1, 1, 2^-34, 0, 0) recovers exact gap 2^-33 & (1,1,0)/sqrt(2) in NumPy & Torch.
    q_u34 = np.array([1.0, 1.0, 2.0**-34, 0.0, 0.0], dtype=np.float64).reshape(5, 1)
    n_u34_np, a_u34_np = eigendecomp_q_3x3_numpy(q_u34)
    assert abs(float(a_u34_np[0]) - 2.0**-33) <= 1e-18
    assert abs(abs(float(n_u34_np[0, 0])) - math.sqrt(0.5)) <= 1e-12
    n_u34_th, a_u34_th = eigendecomp_q_3x3_torch(torch.from_numpy(q_u34[None, ...]))
    assert abs(float(a_u34_th[0, 0]) - 2.0**-33) <= 1e-15
    assert abs(abs(float(n_u34_th[0, 0, 0])) - math.sqrt(0.5)) <= 1e-6

    # 7. _exact_near_repeated_q_eigen resolves Q=(16,16,0,2^-200,0) -> z-vector & Q=(16,16,2^-600,0,0) -> gap 2^-599.
    q_200 = np.array([16.0, 16.0, 0.0, 2.0**-200, 0.0], dtype=np.float64).reshape(5, 1)
    n_200, a_200 = eigendecomp_q_3x3_numpy(q_200)
    assert abs(abs(float(n_200[0, 0])) - 1.0) <= 1e-12
    q_600s = np.array([16.0, 16.0, 2.0**-600, 0.0, 0.0], dtype=np.float64).reshape(5, 1)
    n_600s, a_600s = eigendecomp_q_3x3_numpy(q_600s)
    assert abs(float(a_600s[0]) - 2.0**-599) <= 2.0**-640
    assert abs(abs(float(n_600s[0, 0])) - math.sqrt(0.5)) <= 1e-12

    # 8. _flat_index with subnormal span=2^-1074 and z=1 (q_f=inf) never evaluates inf-inf warning.
    acc_sub2 = WSMNormalAccumulator((0.0, 0.0, 0.0), (2.0**-1074, 1.0, 1.0), (2, 1, 1))
    with np.errstate(divide="raise", over="raise", invalid="raise"):
        fi_s2, ok_s2 = acc_sub2._flat_index(np.array([1.0]), np.array([0.0]), np.array([0.0]))
    assert not bool(ok_s2[0])

    # 9. merge_from atomically rejects float64 overflow when merging two valid 1e308 accumulators.
    acc_m1 = WSMNormalAccumulator((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), (1, 1, 1))
    acc_m2 = WSMNormalAccumulator((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), (1, 1, 1))
    q_1e308 = np.zeros((5, 1, 1, 1), dtype=np.float64)
    q_1e308[0, 0, 0, 0] = 1e308
    acc_m1.add_tile(q_1e308, np.ones((1, 1, 1), dtype=np.float32), np.ones((1, 1, 1), dtype=bool), (0, 0, 0), margin=0)
    acc_m2.add_tile(q_1e308, np.ones((1, 1, 1), dtype=np.float32), np.ones((1, 1, 1), dtype=bool), (0, 0, 0), margin=0)
    prev_q = acc_m1.q_sum.copy()
    with np.errstate(over="raise", invalid="raise"), pytest.raises(ValueError, match="overflowed float64"):
        acc_m1.merge_from(acc_m2)
    assert np.array_equal(acc_m1.q_sum, prev_q) and acc_m1.tiles_added == 1

    # 10. finalize() divides by actual positive weight (~3e-13 on 384^3 margin=96 corner), returning coh=1.0.
    acc_tinyw = WSMNormalAccumulator((96.0, 96.0, 96.0), (1.0, 1.0, 1.0), (1, 1, 1))
    q_384 = np.broadcast_to(
        np.array([-1.0 / 3.0, -1.0 / 3.0, 0.0, 0.0, 0.0], dtype=np.float32).reshape(5, 1, 1, 1),
        (5, 384, 384, 384),
    )
    bp_384 = np.full((384, 384, 384), 0.75, dtype=np.float32)
    fg_384 = np.zeros((384, 384, 384), dtype=bool)
    fg_384[96, 96, 96] = True
    acc_tinyw.add_tile(q_384, bp_384, fg_384, (0, 0, 0), margin=96)
    assert 0.0 < float(acc_tinyw.w_sum[0, 0, 0]) < 1e-12
    _, coh_tw = acc_tinyw.finalize()
    assert abs(float(coh_tw[0, 0, 0]) - 1.0) <= 1e-5

    # 11. _sample_trilinear & _find_trilinear_crossing_frac promote float32 volumes to float64 before subtraction.
    f32_max = float(np.finfo(np.float32).max)
    vol_f32_ext = np.zeros((2, 2, 2), dtype=np.float32)
    vol_f32_ext[:, :, 0] = -f32_max
    vol_f32_ext[:, :, 1] = f32_max
    with np.errstate(over="raise", invalid="raise"):
        mid_v = _sample_trilinear(vol_f32_ext.ravel(), (2, 2, 2), np.array([[0.0, 0.0, 0.5]]), all_finite=True)
    assert np.isfinite(mid_v[0]) and abs(float(mid_v[0])) <= 1e-12
    vol_f32_sl = np.zeros((2, 2, 2), dtype=np.float32)
    vol_f32_sl[:, :, 0] = np.float32(-1.0)
    vol_f32_sl[:, :, 1] = np.float32(3.0 + 2.0**-22)
    u_f32, ok_f32 = _find_trilinear_crossing_frac(
        vol_f32_sl.ravel(), (2, 2, 2), True,
        np.array([[0.0, 0.0, 0.0]]), np.array([[0.0, 0.0, 1.0]]),
        np.array([-1.0]), np.array([float(np.float32(3.0 + 2.0**-22))]), np.array([0.0]),
        return_valid=True,
    )
    true_u = 1.0 / (1.0 + float(np.float32(3.0 + 2.0**-22)))
    assert bool(ok_f32[0]) and abs(float(u_f32[0]) - true_u) <= 1e-10

    # 12. run_wsm_v3_bridge_on_zarr raises clean ValueError (not OverflowError) when bbox * coord_scale > DBL_MAX.
    zp = tmp_path / "ct16.zarr"
    zarr.open_array(str(zp), mode="w", shape=(16, 16, 16), chunks=(16, 16, 16), dtype=np.uint8)[:] = 1
    with pytest.raises(ValueError, match="float64"):
        run_wsm_v3_bridge_on_zarr(
            zp, torch.nn.Module(), (0, 16, 0, 16, 0, 16), _umbilicus(8.0, 8.0),
            tile_size=16, stride=14, cfg=WSMRayConfig(margin=1, coord_scale=T_big),
        )


def test_v31_edge_case_regressions(tmp_path) -> None:
    import math
    import torch
    import zarr
    from vesuvius_windsync.wsm_bridge import _sample_trilinear, _segment_phi_monotone_ok

    s16 = 16
    zz16, yy16, xx16 = np.meshgrid(np.arange(s16), np.arange(s16), np.arange(s16), indexing="ij")
    fg16 = np.ones((s16, s16, s16), dtype=bool)
    bp_z0 = np.where(zz16 == 0, 1.0, 0.4).astype(np.float32)
    phi_z = ((zz16 - 1.0) / 2.0).astype(np.float64)
    phi_z[0, :, :] = -1.0

    def _q64_from_n(n_vec: np.ndarray) -> np.ndarray:
        q1 = np.array(
            [
                n_vec[0] * n_vec[0] - 1.0 / 3.0,
                n_vec[1] * n_vec[1] - 1.0 / 3.0,
                n_vec[0] * n_vec[1],
                n_vec[0] * n_vec[2],
                n_vec[1] * n_vec[2],
            ],
            dtype=np.float64,
        ).reshape(5, 1, 1, 1)
        return np.broadcast_to(q1, (5, s16, s16, s16)).copy()

    cfg_31 = WSMRayConfig(
        margin=1, ray_stride=16, band_thresh=0.35, min_crossings_per_ray=3,
        cone_angles_deg=(0.0,), axial_tilt_deg=0.0, include_radial=False,
        min_spacing_vox=2.0, max_ray_length=14,
    )

    # 1. Serialized float32 z-jump B -> B+8 between t=8 and t=9 with slope=1 decreases radius -> rejected.
    n_30 = np.array([0.5, 0.0, math.sqrt(3.0) / 2.0], dtype=np.float64)
    B26 = float(2**26)
    def _u_b26_s1(z):
        za = np.asarray(z, dtype=np.float64)
        return np.stack((np.ones_like(za), -10.0 + 1.0 * np.clip(za - (B26 + 7.0), 0.0, 1.0)), axis=-1)
    assert (
        extract_rays_from_tile(phi_z, bp_z0, _q64_from_n(n_30), fg16, (2**26 - 1, 0, -1), _u_b26_s1, cfg_31).num_rays
        == 0
    )

    # 2. _pair_radius_non_increasing preserves y-increment & g_ey when rounded float64 g1_y == g0_y (dy=+2^-17).
    # Use phase along the float32-resolved x axis (origin_x=-1) so serialized crossings reconstruct
    # strictly increasing phase while z32 stays constant at 2^28 and rounded float64 g1_y == g0_y.
    n_y42p = np.array([0.5, 2.0**-17, math.sqrt(0.75 - 2.0**-34)], dtype=np.float64)
    phi_x_y42p = ((xx16 - 1.0) / (4.0 * float(n_y42p[2]))).astype(np.float64)
    bp_x0_y42p = np.where(xx16 == 0, 1.0, 0.4).astype(np.float32)
    def _u_y42p(z):
        za = np.asarray(z, dtype=np.float64)
        return np.stack((np.zeros_like(za), -(2.0**26) + 2.25 * np.clip(za - (float(2**28) + 2.0), 0.0, 2.0)), axis=-1)
    st_y42p = extract_rays_from_tile(
        phi_x_y42p, bp_x0_y42p, _q64_from_n(n_y42p), fg16, (2**28 - 1, 2**42 - 2, -1), _u_y42p,
        dataclasses.replace(cfg_31, min_outward_cos=0.0),
    )
    assert st_y42p.num_rays == 1 and st_y42p.num_crossings == 3

    # 3. _orient_tile_phase_sign one-sided fallback resolves exact -2^-104 projection via Fraction -> -1.
    eps52 = 2.0**-52
    phi_c5 = np.array([[[0.0, -1.0], [1.0 - eps52, 0.0]]], dtype=np.float64)
    fg_c5_1 = np.array([[[True, False], [False, False]]], dtype=bool)
    bp_c5_1 = np.array([[[1.0, 0.0], [0.0, 0.0]]], dtype=np.float32)
    _, sgn_os = orient_tile_phase_outward(phi_c5, bp_c5_1, fg_c5_1, (0, 0, 0), _umbilicus(-1.0 - eps52, -1.0), band_thresh=0.5)
    assert sgn_os == -1.0

    # 4. _orient_tile_phase_sign diagonal fallback resolves exact -4 projection against U=(-2^56, 2^56) -> -1.
    phi_d4 = np.zeros((1, 2, 2), dtype=np.float64)
    phi_d4[0, 1, 1] = 1.0
    fg_d4 = np.zeros((1, 2, 2), dtype=bool)
    fg_d4[0, 0, 0] = True
    fg_d4[0, 1, 1] = True
    _, sgn_d56 = orient_tile_phase_outward(
        phi_d4, np.ones((1, 2, 2), dtype=np.float32), fg_d4, (0, 0, -4), _umbilicus(-(2.0**56), 2.0**56)
    )
    assert sgn_d56 == -1.0

    # 5. _exact_near_repeated_q_eigen detects exact multiplicity via 4*p^3 == 27*q^2 on Q=2^600*(10,7,0,0,-9) -> aniso=0.
    q_rep600 = (float(2**600) * np.array([10.0, 7.0, 0.0, 0.0, -9.0], dtype=np.float64)).reshape(5, 1)
    with np.errstate(over="raise", invalid="raise"):
        _, a_rep600_np = eigendecomp_q_3x3_numpy(q_rep600)
        _, a_rep600_th = eigendecomp_q_3x3_torch(torch.from_numpy(q_rep600[None, ...]))
    assert float(a_rep600_np[0]) == 0.0 and float(a_rep600_th[0, 0]) == 0.0

    # 6. Both eigendecomp_q_3x3 implementations preserve weak nonzero Q=(0,0,2^-42,0,0) -> (1,1,0)/sqrt(2), gap=2^-42.
    q_w42 = np.array([0.0, 0.0, 2.0**-42, 0.0, 0.0], dtype=np.float64).reshape(5, 1)
    n_w42_np, a_w42_np = eigendecomp_q_3x3_numpy(q_w42)
    assert abs(float(a_w42_np[0]) - 2.0**-42) <= 1e-22
    assert abs(abs(float(n_w42_np[0, 0])) - math.sqrt(0.5)) <= 1e-12
    assert abs(abs(float(n_w42_np[0, 1])) - math.sqrt(0.5)) <= 1e-12
    n_w42_th, a_w42_th = eigendecomp_q_3x3_torch(torch.from_numpy(q_w42[None, ...]))
    assert abs(float(a_w42_th[0, 0]) - 2.0**-42) <= 1e-18
    assert abs(abs(float(n_w42_th[0, 0, 0])) - math.sqrt(0.5)) <= 1e-6

    # 7. WSMNormalAccumulator.add_tile retains full float64 precision on 41^3 tile with Q=(2^30+1, 2^30, 0, 0, 0).
    acc_41 = WSMNormalAccumulator((0.0, 0.0, 0.0), (41.0, 41.0, 41.0), (1, 1, 1))
    q_41 = np.broadcast_to(
        np.array([float(2**30 + 1), float(2**30), 0.0, 0.0, 0.0], dtype=np.float64).reshape(5, 1, 1, 1),
        (5, 41, 41, 41),
    ).copy()
    acc_41.add_tile(q_41, np.full((41, 41, 41), 0.75, dtype=np.float32), np.ones((41, 41, 41), dtype=bool), (0, 0, 0), margin=0)
    _, coh_41 = acc_41.finalize()
    assert abs(float(coh_41[0, 0, 0]) - 1.0) <= 1e-6

    # 8. WSMNormalAccumulator.finalize handles q_sum/w_sum overflow (Qzz=DBL_MAX, w_sum=0.75) without inf poisoning.
    acc_ovf = WSMNormalAccumulator((0.0, 0.0, 0.0), (2.0, 1.0, 1.0), (1, 1, 1))
    q_ovf = np.zeros((5, 2, 1, 1), dtype=np.float64)
    q_ovf[0, :, 0, 0] = float(np.finfo(np.float64).max)
    bp_ovf = np.array([[[0.25]], [[2.0**-54]]], dtype=np.float32)
    with np.errstate(over="raise", invalid="raise"):
        acc_ovf.add_tile(q_ovf, bp_ovf, np.ones((2, 1, 1), dtype=bool), (0, 0, 0), margin=0)
        n_ovf, c_ovf = acc_ovf.finalize()
    assert np.all(np.isfinite(n_ovf)) and abs(float(c_ovf[0, 0, 0]) - 1.0) <= 1e-6

    # 9. _sample_trilinear preserves exact x=1 endpoint on [2^60, 1] without cancellation.
    vol_ep = np.zeros((2, 2, 2), dtype=np.float32)
    vol_ep[:, :, 0] = np.float32(2.0**60)
    vol_ep[:, :, 1] = np.float32(1.0)
    val_ep = _sample_trilinear(vol_ep.ravel(), (2, 2, 2), np.array([[0.0, 0.0, 1.0]]), all_finite=True)
    assert float(val_ep[0]) == 1.0

    # 10. _segment_phi_monotone_ok promotes float32 corners to float64 before differencing (rejects decreasing flat_z).
    plane_32 = np.array([[0.0, float(2**26)], [0.0, -2.0]], dtype=np.float32)
    vol_m32 = np.stack((plane_32, plane_32), axis=0)
    ok_m32 = _segment_phi_monotone_ok(
        vol_m32.ravel(), (2, 2, 2), True,
        np.array([[0.0, 1.0 - 2.0**-26, 0.0]]),
        np.array([[0.0, 1.0 - 2.0**-26, 1.0]]),
        phi_bounded=True,
    )
    assert not bool(ok_m32[0])

    # 11. run_wsm_v3_bridge_on_zarr rejects huge bbox (0, 2^70) & subnormal normal_spacing=2^-1074 with ValueError.
    zp = tmp_path / "ct16_v31.zarr"
    zarr.open_array(str(zp), mode="w", shape=(16, 16, 16), chunks=(16, 16, 16), dtype=np.uint8)[:] = 1
    with pytest.raises(ValueError):
        run_wsm_v3_bridge_on_zarr(
            zp, torch.nn.Module(), (0, 2**70, 0, 16, 0, 16), _umbilicus(8.0, 8.0),
            tile_size=16, stride=14, cfg=WSMRayConfig(margin=1, coord_scale=float(2**1023)),
        )
    with pytest.raises(ValueError, match="normal_spacing"):
        run_wsm_v3_bridge_on_zarr(
            zp, torch.nn.Module(), (0, 16, 0, 16, 0, 16), _umbilicus(8.0, 8.0),
            tile_size=16, stride=14, cfg=WSMRayConfig(margin=1), normal_spacing=2.0**-1074,
        )

    # 12. WSMNormalAccumulator.load_raw_state_npz rejects mismatched q_sum/w_sum shapes instead of broadcasting.
    bad_raw = tmp_path / "bad_raw_state.npz"
    np.savez(
        bad_raw,
        q_sum=np.zeros((5, 1, 1, 1), dtype=np.float64),
        w_sum=np.ones((1, 1, 1), dtype=np.float64),
        origin_zyx=np.zeros(3, dtype=np.float64),
        span_zyx=np.ones(3, dtype=np.float64),
        grid_shape=np.array([2, 1, 1], dtype=np.int64),
        coord_scale=np.array([1.0], dtype=np.float64),
        tiles_added=np.array([1], dtype=np.int64),
    )
    with pytest.raises(ValueError, match="shape mismatch"):
        WSMNormalAccumulator.load_raw_state_npz(bad_raw)


def test_v32_edge_case_regressions(tmp_path) -> None:
    import math
    import time
    import torch
    import zarr
    from vesuvius_windsync.wsm_bridge import _sample_trilinear, _segment_phi_monotone_ok

    s16 = 16
    zz16, yy16, xx16 = np.meshgrid(np.arange(s16), np.arange(s16), np.arange(s16), indexing="ij")
    fg16 = np.ones((s16, s16, s16), dtype=bool)
    bp_z0 = np.where(zz16 == 0, 1.0, 0.4).astype(np.float32)
    phi_z = ((zz16 - 1.0) / 2.0).astype(np.float64)
    phi_z[0, :, :] = -1.0

    def _q64_from_n(n_vec: np.ndarray) -> np.ndarray:
        q1 = np.array(
            [
                n_vec[0] * n_vec[0] - 1.0 / 3.0,
                n_vec[1] * n_vec[1] - 1.0 / 3.0,
                n_vec[0] * n_vec[1],
                n_vec[0] * n_vec[2],
                n_vec[1] * n_vec[2],
            ],
            dtype=np.float64,
        ).reshape(5, 1, 1, 1)
        return np.broadcast_to(q1, (5, s16, s16, s16)).copy()

    cfg_32 = WSMRayConfig(
        margin=1, ray_stride=16, band_thresh=0.35, min_crossings_per_ray=3,
        cone_angles_deg=(0.0,), axial_tilt_deg=0.0, include_radial=False,
        min_spacing_vox=2.0, max_ray_length=14,
    )

    # 1. Serialized float32 radial step drop at B=2^17 (ULP=0.015625 < 0.05*0.6) is caught with no ULP heuristic.
    B17 = float(2**17)
    n_68 = np.array([0.6, 0.0, 0.8], dtype=np.float64)
    def _u_b17(z):
        za = np.asarray(z, dtype=np.float64)
        return np.stack((np.ones_like(za), -10.0 + (85.0 / 64.0) * (za - B17)), axis=-1)
    assert (
        extract_rays_from_tile(phi_z, bp_z0, _q64_from_n(n_68), fg16, (2**17 - 1, 0, -1), _u_b17, cfg_32).num_rays
        == 0
    )

    # 2. Vectorized exact_rows fallback (>32 rows) promotes float32 corners to float64 before differencing.
    plane_32 = np.array([[0.0, float(2**26)], [0.0, -2.0]], dtype=np.float32)
    vol_3p = np.stack((plane_32, plane_32, plane_32), axis=0)
    p0_33 = np.repeat(np.array([[1.0 - 2.0**-12, 1.0 - 2.0**-26, 0.0]], dtype=np.float64), 33, axis=0)
    p1_33 = np.repeat(np.array([[1.0 + 2.0**-12, 1.0 - 2.0**-26, 0.5]], dtype=np.float64), 33, axis=0)
    ok_33 = _segment_phi_monotone_ok(vol_3p.ravel(), (3, 2, 2), True, p0_33, p1_33, phi_bounded=True)
    assert not np.any(ok_33)

    # 3. _orient_tile_phase_sign one-sided fallback resolves uncertain rounded radial-coordinate zero (3*0.1).
    phi_os3 = np.array([[[-1.0, 0.0], [0.0, 2.0**-56]]], dtype=np.float64)
    fg_os3 = np.zeros((1, 2, 2), dtype=bool)
    fg_os3[0, 1, 0] = True
    _, sgn_os3 = orient_tile_phase_outward(
        phi_os3, np.ones((1, 2, 2), dtype=np.float32), fg_os3, (0, 2, 0),
        _umbilicus(0.30000000000000004, -1.0), coord_scale=0.1,
    )
    assert sgn_os3 == -1.0

    # 4. _sample_trilinear preserves sub-ULP upper-endpoint displacement (origin_shift=(0,0,-1), x=-2^-56 -> exact 1.0).
    vol_sub = np.zeros((2, 2, 2), dtype=np.float64)
    vol_sub[:, :, 0] = float(2**56)
    vol_sub[:, :, 1] = 0.0
    val_sub = _sample_trilinear(
        vol_sub.ravel(), (2, 2, 2), np.array([[0.0, 0.0, -(2.0**-56)]]),
        all_finite=True, origin_shift=np.array([0, 0, -1], dtype=np.int64),
    )
    assert float(val_sub[0]) == 1.0

    # 5. WSMNormalAccumulator.add_tile accumulates float32 cancelling triple [2^26, 1, -2^26] in float64 -> coh=1/3.
    acc_c32 = WSMNormalAccumulator((0.0, 0.0, 0.0), (3.0, 1.0, 1.0), (1, 1, 1))
    q_c32 = np.zeros((5, 3, 1, 1), dtype=np.float32)
    q_c32[2, :, 0, 0] = np.array([float(2**26), 1.0, -float(2**26)], dtype=np.float32)
    acc_c32.add_tile(q_c32, np.full((3, 1, 1), 0.75, dtype=np.float32), np.ones((3, 1, 1), dtype=bool), (0, 0, 0), margin=0)
    _, coh_c32 = acc_c32.finalize()
    assert abs(float(coh_c32[0, 0, 0]) - (1.0 / 3.0)) <= 1e-6

    # 6. WSMNormalAccumulator.finalize derives exact multiplicity from unrounded q_sum before applying w_sum.
    for exp_q, w_val in ((600, 10.0), (1020, 0.5)):
        acc_m = WSMNormalAccumulator((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), (1, 1, 1))
        acc_m.q_sum[:, 0, 0, 0] = float(2**exp_q) * np.array([10.0, 7.0, 0.0, 0.0, -9.0], dtype=np.float64)
        acc_m.w_sum[0, 0, 0] = w_val
        with np.errstate(over="raise", invalid="raise"):
            n_m, c_m = acc_m.finalize()
        assert np.all(np.isfinite(n_m)) and float(c_m[0, 0, 0]) == 0.0

    # 7. WSMNormalAccumulator.add_tile cancels [[2^1023, 2^1023]] + [[-2^1023, -2^1023]] to 0 with zero overflow warning.
    acc_cx = WSMNormalAccumulator((0.0, 0.0, 0.0), (2.0, 1.0, 2.0), (1, 1, 1))
    q_cx = np.zeros((5, 2, 1, 2), dtype=np.float64)
    q_cx[0, 0, 0, :] = float(2**1023)
    q_cx[0, 1, 0, :] = -float(2**1023)
    with np.errstate(over="raise", invalid="raise"):
        acc_cx.add_tile(q_cx, np.full((2, 1, 2), 0.75, dtype=np.float32), np.ones((2, 1, 2), dtype=bool), (0, 0, 0), margin=0)
    assert float(acc_cx.q_sum[0, 0, 0, 0]) == 0.0

    # 8. eigendecomp_q_3x3_numpy & _torch handle Q=(inf,0,0,0,0) with zero RuntimeWarning.
    q_inf = np.array([math.inf, 0.0, 0.0, 0.0, 0.0], dtype=np.float64).reshape(5, 1)
    with np.errstate(over="raise", invalid="raise"):
        n_inf_np, a_inf_np = eigendecomp_q_3x3_numpy(q_inf)
    assert np.all(np.isfinite(n_inf_np)) and float(a_inf_np[0]) == 0.0
    n_inf_th, a_inf_th = eigendecomp_q_3x3_torch(torch.from_numpy(q_inf[None, ...]))
    assert bool(torch.isfinite(n_inf_th).all()) and float(a_inf_th[0, 0]) == 0.0

    # 9. load_raw_state_npz rejects non-integral grid_shape=[1.9,1,1] and zero-weight nonzero-q_sum cells before alloc.
    bad_gs = tmp_path / "bad_gs_float.npz"
    np.savez(
        bad_gs,
        q_sum=np.zeros((5, 1, 1, 1), dtype=np.float64),
        w_sum=np.ones((1, 1, 1), dtype=np.float64),
        origin_zyx=np.zeros(3, dtype=np.float64),
        span_zyx=np.ones(3, dtype=np.float64),
        grid_shape=np.array([1.9, 1.0, 1.0], dtype=np.float64),
        coord_scale=np.array([1.0], dtype=np.float64),
        tiles_added=np.array([1], dtype=np.int64),
    )
    with pytest.raises(ValueError, match="exact integers"):
        WSMNormalAccumulator.load_raw_state_npz(bad_gs)

    bad_zw = tmp_path / "bad_zero_weight.npz"
    q_zw = np.zeros((5, 1, 1, 1), dtype=np.float64)
    q_zw[0, 0, 0, 0] = 1.0
    np.savez(
        bad_zw,
        q_sum=q_zw,
        w_sum=np.zeros((1, 1, 1), dtype=np.float64),
        origin_zyx=np.zeros(3, dtype=np.float64),
        span_zyx=np.ones(3, dtype=np.float64),
        grid_shape=np.array([1, 1, 1], dtype=np.int64),
        coord_scale=np.array([1.0], dtype=np.float64),
        tiles_added=np.array([1], dtype=np.int64),
    )
    with pytest.raises(ValueError, match="zero-weight"):
        WSMNormalAccumulator.load_raw_state_npz(bad_zw)

    # 10. run_wsm_v3_bridge_on_zarr rejects aggregate 131073^3 grid (normal_spacing=2^-13) before allocation.
    zp = tmp_path / "ct16_v32.zarr"
    zarr.open_array(str(zp), mode="w", shape=(16, 16, 16), chunks=(16, 16, 16), dtype=np.uint8)[:] = 1
    with pytest.raises(ValueError, match="capacity"):
        run_wsm_v3_bridge_on_zarr(
            zp, torch.nn.Module(), (0, 16, 0, 16, 0, 16), _umbilicus(8.0, 8.0),
            tile_size=16, stride=14, cfg=WSMRayConfig(margin=1), normal_spacing=2.0**-13,
        )

    # 11. Explicit 192^3 float64 WSMNormalAccumulator.add_tile CPU budget guard (< 0.5s).
    big = 192
    q_f64_192 = np.broadcast_to(
        np.array([2.0 / 3.0, -1.0 / 3.0, 0.0, 0.0, 0.0], dtype=np.float64).reshape(5, 1, 1, 1),
        (5, big, big, big),
    ).copy()
    acc_192_f64 = WSMNormalAccumulator([0.0, 0.0, 0.0], [big, big, big], (6, 6, 6))
    t0 = time.perf_counter()
    acc_192_f64.add_tile(q_f64_192, np.ones((big, big, big), dtype=np.float32), np.ones((big, big, big), bool), (0, 0, 0))
    el_f64 = time.perf_counter() - t0
    assert el_f64 < 0.5, f"float64 192^3 add_tile took {el_f64:.3f}s"


def test_v33_edge_case_regressions(tmp_path) -> None:
    import math
    import torch
    import zarr

    s16 = 16
    zz16, yy16, xx16 = np.meshgrid(np.arange(s16), np.arange(s16), np.arange(s16), indexing="ij")
    fg16 = np.ones((s16, s16, s16), dtype=bool)
    bp_z0 = np.where(zz16 == 0, 1.0, 0.4).astype(np.float32)
    phi_z = ((zz16 - 1.0) / 2.0).astype(np.float64)
    phi_z[0, :, :] = -1.0

    def _q64_from_n(n_vec: np.ndarray) -> np.ndarray:
        q1 = np.array(
            [
                n_vec[0] * n_vec[0] - 1.0 / 3.0,
                n_vec[1] * n_vec[1] - 1.0 / 3.0,
                n_vec[0] * n_vec[1],
                n_vec[0] * n_vec[2],
                n_vec[1] * n_vec[2],
            ],
            dtype=np.float64,
        ).reshape(5, 1, 1, 1)
        return np.broadcast_to(q1, (5, s16, s16, s16)).copy()

    cfg_33 = WSMRayConfig(
        margin=1, ray_stride=16, band_thresh=0.35, min_crossings_per_ray=3,
        cone_angles_deg=(0.0,), axial_tilt_deg=0.0, include_radial=False,
        min_spacing_vox=2.0, max_ray_length=14,
    )

    # 1. Large-median centering (2^60 + 128 rounding to raw_shift=2^60) preserves c_ridge=128 -> exact t=[4,8,12].
    phi_60 = (float(2**60) + 256.0 * (yy16 >= 2)).astype(np.float64)
    bp_y12 = np.where((yy16 == 1) | (yy16 == 2), 1.0, 0.4).astype(np.float32)
    st_60 = extract_rays_from_tile(
        phi_60, bp_y12, np.zeros((5, s16, s16, s16), dtype=np.float64), fg16,
        (0, 0, 0), _umbilicus(0.0, 1.0 - math.sqrt(float(2**20 - 1))),
        WSMRayConfig(margin=1, ray_stride=16, band_thresh=0.5, min_crossings_per_ray=3),
    )
    assert st_60.num_rays == 1 and st_60.num_crossings >= 3
    t_r60 = st_60.crossing_t[st_60.offsets[0] : st_60.offsets[1]]
    assert np.allclose(t_r60[:3], [4.0, 8.0, 12.0], atol=1e-4)

    # 2. Constant-z serialized radial decrease (x stuck at 2^24+4 while y approaches U_y=20) is rejected.
    n_cz = np.array([0.2, math.sqrt(0.32), 0.8], dtype=np.float64)
    phi_x4 = (xx16 / 4.0).astype(np.float64)
    bp_x0 = np.where(xx16 == 0, 1.0, 0.4).astype(np.float32)
    cfg_cz = dataclasses.replace(cfg_33, max_ray_length=16)
    assert (
        extract_rays_from_tile(
            phi_x4, bp_x0, _q64_from_n(n_cz), fg16,
            (2**26 - 1, 0, 2**24 - 1), _umbilicus(20.0, float(2**24 - 100)), cfg_cz,
        ).num_rays
        == 0
    )

    # 3. Sub-integer serialized z jump B -> B+8 between t=8 and t=8.25 with slope=0.5 is rejected.
    n_30 = np.array([0.5, 0.0, math.sqrt(3.0) / 2.0], dtype=np.float64)
    B26 = float(2**26)
    def _u_b26_s05(z):
        za = np.asarray(z, dtype=np.float64)
        return np.stack((np.ones_like(za), -10.0 + 0.5 * np.clip(za - (B26 + 7.0), 0.0, 1.0)), axis=-1)
    assert (
        extract_rays_from_tile(phi_z, bp_z0, _q64_from_n(n_30), fg16, (2**26 - 1, 0, -1), _u_b26_s05, cfg_33).num_rays
        == 0
    )

    # 4. _orient_tile_phase_sign main slab resolves uncertain rounded dy=0 (3*0.1 == 0.30000000000000004) -> -1.
    phi_os3 = np.array([[[-1.0, 0.0], [0.0, 2.0**-56]]], dtype=np.float64)
    bp_m4 = np.zeros((1, 2, 2), dtype=np.float32)
    bp_m4[0, 1, 0] = 1.0
    _, sgn_m4 = orient_tile_phase_outward(
        phi_os3, bp_m4, np.ones((1, 2, 2), dtype=bool), (0, 2, 0),
        _umbilicus(0.30000000000000004, -1.0), coord_scale=0.1, band_thresh=0.5,
    )
    assert sgn_m4 == -1.0

    # 5. eigendecomp_q_3x3_numpy weighted path handles subnormal d=2^-1074 without underflow or RuntimeWarning.
    d_sub = 2.0**-1074
    q_sub = np.array([d_sub, d_sub, 0.0, d_sub, 0.0], dtype=np.float64).reshape(5, 1)
    w_sub = np.array([d_sub], dtype=np.float64)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        _, a_sub = eigendecomp_q_3x3_numpy(q_sub, weights=w_sub)
        _, a_zsub = eigendecomp_q_3x3_numpy(np.zeros((5, 1), dtype=np.float64), weights=w_sub)
    expected_gap = (math.sqrt(13.0) - 3.0) / 2.0
    assert abs(float(a_sub[0]) - expected_gap) <= 1e-12
    assert float(a_zsub[0]) == 0.0

    # 6. WSMNormalAccumulator.add_tile derives extreme scaling strictly from active voxels (not excluded 2^1023).
    acc_wk = WSMNormalAccumulator((0.0, 0.0, 0.0), (1.0, 1.0, 2.0), (1, 1, 1))
    q_wk = np.zeros((5, 1, 1, 2), dtype=np.float64)
    q_wk[0, 0, 0, 0] = 2.0**-1000
    q_wk[0, 0, 0, 1] = float(2**1023)
    q_wk[1, 0, 0, 0] = 2.0**-1001
    fg_wk = np.array([[[True, False]]], dtype=bool)
    acc_wk.add_tile(q_wk, np.full((1, 1, 2), 0.75, dtype=np.float32), fg_wk, (0, 0, 0), margin=0)
    n_wk, _ = acc_wk.finalize()
    assert abs(float(n_wk[0, 0, 0, 0])) > 0.99

    # 7. run_wsm_v3_bridge_on_zarr(normal_grid_shape) & load_wsm_normals_npz reject non-integral [1.9, 1, 1].
    zp = tmp_path / "ct16_v33.zarr"
    zarr.open_array(str(zp), mode="w", shape=(16, 16, 16), chunks=(16, 16, 16), dtype=np.uint8)[:] = 1
    with pytest.raises(ValueError, match="exact integers"):
        run_wsm_v3_bridge_on_zarr(
            zp, torch.nn.Module(), (0, 16, 0, 16, 0, 16), _umbilicus(8.0, 8.0),
            tile_size=16, stride=14, cfg=WSMRayConfig(margin=1), normal_grid_shape=[1.9, 1, 1],  # type: ignore[list-item]
        )
    bad_nrm = tmp_path / "bad_nrm_gs.npz"
    np.savez(
        bad_nrm,
        nrm=np.zeros((1, 1, 1, 3), dtype=np.float32),
        coh=np.zeros((1, 1, 1), dtype=np.float32),
        origin_zyx=np.zeros(3, dtype=np.float64),
        span_zyx=np.ones(3, dtype=np.float64),
        grid_shape=np.array([1.9, 1.0, 1.0], dtype=np.float64),
    )
    with pytest.raises(ValueError, match="exact integers"):
        load_wsm_normals_npz(bad_nrm)

    # 8. load_raw_state_npz rejects oversized grid_shape=(512,512,512) BEFORE reading/decompressing payloads.
    bad_big = tmp_path / "bad_big_grid.npz"
    np.savez(
        bad_big,
        q_sum=np.zeros((5, 1, 1, 1), dtype=np.float64),
        w_sum=np.ones((1, 1, 1), dtype=np.float64),
        origin_zyx=np.zeros(3, dtype=np.float64),
        span_zyx=np.ones(3, dtype=np.float64),
        grid_shape=np.array([512, 512, 512], dtype=np.int64),
        coord_scale=np.array([1.0], dtype=np.float64),
        tiles_added=np.array([1], dtype=np.int64),
    )
    with pytest.raises(ValueError, match="capacity"):
        WSMNormalAccumulator.load_raw_state_npz(bad_big)


def test_v34_edge_case_regressions(tmp_path) -> None:
    import math
    import torch
    import zarr
    from vesuvius_windsync.wsm_bridge import _orient_tile_phase_sign

    s16 = 16
    zz16, yy16, xx16 = np.meshgrid(np.arange(s16), np.arange(s16), np.arange(s16), indexing="ij")
    fg16 = np.ones((s16, s16, s16), dtype=bool)
    bp_z0 = np.where(zz16 == 0, 1.0, 0.4).astype(np.float32)
    bp_x0 = np.where(xx16 == 0, 1.0, 0.4).astype(np.float32)

    def _q64_from_n(n_vec: np.ndarray) -> np.ndarray:
        q1 = np.array(
            [
                n_vec[0] * n_vec[0] - 1.0 / 3.0,
                n_vec[1] * n_vec[1] - 1.0 / 3.0,
                n_vec[0] * n_vec[1],
                n_vec[0] * n_vec[2],
                n_vec[1] * n_vec[2],
            ],
            dtype=np.float64,
        ).reshape(5, 1, 1, 1)
        return np.broadcast_to(q1, (5, s16, s16, s16)).copy()

    cfg_cz = WSMRayConfig(
        margin=1, ray_stride=16, band_thresh=0.35, min_crossings_per_ray=3,
        cone_angles_deg=(0.0,), axial_tilt_deg=0.0, include_radial=False,
        min_spacing_vox=2.0, max_ray_length=16,
    )

    # 1. _orient_tile_phase_sign across 18 z slices with compute_centering=True resolves rounded dy=0 on z=16:18 -> -1.
    phi_18 = np.repeat(np.array([[[-1.0, 0.0], [0.0, 2.0**-56]]], dtype=np.float64), 18, axis=0)
    bp_18 = np.zeros((18, 2, 2), dtype=np.float32)
    bp_18[0, 0, 0] = 1.0
    bp_18[16:18, 1, 0] = 1.0
    sgn_18 = _orient_tile_phase_sign(
        phi_18, bp_18, np.ones((18, 2, 2), dtype=bool), np.array([0.0, 2.0, 0.0]),
        _umbilicus(0.30000000000000004, -1.0), 0.1, 0.5, compute_centering=True,
    )[0]
    assert sgn_18 == -1.0

    # 2. gain_q_c/proved_c uses actual shorter endpoint step [3.740234375, 3.75] and catches serialized drop.
    B19 = float(2**19)
    n_068 = np.array([0.0, 0.6, 0.8], dtype=np.float64)
    phi_ep = np.where(xx16 > 0, xx16 / 4.0 + 1.0 / 512.0, 0.0).astype(np.float64)
    assert (
        extract_rays_from_tile(
            phi_ep, bp_x0, _q64_from_n(n_068), fg16, (0, 0, 2**19 - 1), _umbilicus(20.0, B19 - 100.0), cfg_cz
        ).num_rays
        == 0
    )

    # 3. Tilted ray at B=32768 with gentle moving umbilicus (slope=0.5, dr/dt > 0 across every
    #    continuous knot and every 0.25-voxel quarter-step) is RETAINED under the unified continuous +
    #    crossing + quarter-step contract (1-ULP float32 staircase rejection would drop valid real-scroll rays).
    B15 = 32768.0
    n_30 = np.array([0.5, 0.0, math.sqrt(3.0) / 2.0], dtype=np.float64)
    phi_b15 = (2.0 * (zz16 - 1.0) / 3.0).astype(np.float64)
    phi_b15[0, :, :] = -1.0
    def _u_b15(z):
        za = np.asarray(z, dtype=np.float64)
        return np.stack((np.ones_like(za), -10.0 + 0.5 * (za - B15)), axis=-1)
    cfg_b15 = dataclasses.replace(cfg_cz, min_crossings_per_ray=2, max_ray_length=8)
    assert (
        extract_rays_from_tile(phi_b15, bp_z0, _q64_from_n(n_30), fg16, (32768 - 3, 0, -1), _u_b15, cfg_b15).num_rays
        == 1
    )

    # 4. WSMNormalAccumulator.add_tile isolates extreme 2^1023 cell from weak 2^-1000 cell (grid=(1,1,2)).
    acc_2c = WSMNormalAccumulator((0.0, 0.0, 0.0), (1.0, 1.0, 2.0), (1, 1, 2))
    q_2c = np.zeros((5, 1, 1, 2), dtype=np.float64)
    q_2c[0, 0, 0, 0] = 2.0**-1000
    q_2c[0, 0, 0, 1] = float(2**1023)
    q_2c[1, 0, 0, 0] = 2.0**-1001
    acc_2c.add_tile(q_2c, np.full((1, 1, 2), 0.75, dtype=np.float32), np.ones((1, 1, 2), dtype=bool), (0, 0, 0), margin=0)
    n_2c, _ = acc_2c.finalize()
    assert abs(float(n_2c[0, 0, 0, 0])) > 0.99

    # 5. eigendecomp_q_3x3_numpy lt_w branch preserves subnormal gap d=2^-1074 on Q=(-d,-d,0,0,0), weight=3.
    d_sub = 2.0**-1074
    q_lt = np.array([-d_sub, -d_sub, 0.0, 0.0, 0.0], dtype=np.float64).reshape(5, 1)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        _, a_lt = eigendecomp_q_3x3_numpy(q_lt, weights=np.array([3.0], dtype=np.float64))
    assert float(a_lt[0]) == d_sub

    # 6. load_wsm_normals_npz rejects 2D coh/nrm archive without grid_shape.
    bad_2d = tmp_path / "bad_2d_nrm.npz"
    np.savez(
        bad_2d,
        nrm=np.zeros((2, 2, 3), dtype=np.float32),
        coh=np.zeros((2, 2), dtype=np.float32),
        origin_zyx=np.zeros(3, dtype=np.float64),
        span_zyx=np.ones(3, dtype=np.float64),
    )
    with pytest.raises(ValueError, match="three positive ints"):
        load_wsm_normals_npz(bad_2d)

    # 7. run_wsm_v3_bridge_on_zarr validates normal_grid_shape=[1.9,1,1] even when accumulator is supplied.
    zp = tmp_path / "ct16_v34.zarr"
    zarr.open_array(str(zp), mode="w", shape=(16, 16, 16), chunks=(16, 16, 16), dtype=np.uint8)[:] = 1
    acc_sup = WSMNormalAccumulator((0.0, 0.0, 0.0), (16.0, 16.0, 16.0), (1, 1, 1))
    with pytest.raises(ValueError, match="exact integers"):
        run_wsm_v3_bridge_on_zarr(
            zp, torch.nn.Module(), (0, 16, 0, 16, 0, 16), _umbilicus(8.0, 8.0),
            tile_size=16, stride=14, cfg=WSMRayConfig(margin=1),
            accumulator=acc_sup, normal_grid_shape=[1.9, 1, 1],  # type: ignore[list-item]
        )


def test_v35_edge_case_regressions(tmp_path) -> None:
    import math
    from vesuvius_windsync.wsm_bridge import _validate_grid_shape

    s16 = 16
    zz16, yy16, xx16 = np.meshgrid(np.arange(s16), np.arange(s16), np.arange(s16), indexing="ij")
    fg16 = np.ones((s16, s16, s16), dtype=bool)
    bp_z0 = np.where(zz16 == 0, 1.0, 0.4).astype(np.float32)
    bp_x0 = np.where(xx16 == 0, 1.0, 0.4).astype(np.float32)
    phi_z = ((zz16 - 1.0) / 2.0).astype(np.float64)
    phi_z[0, :, :] = -1.0

    def _q64_from_n(n_vec: np.ndarray) -> np.ndarray:
        q1 = np.array(
            [
                n_vec[0] * n_vec[0] - 1.0 / 3.0,
                n_vec[1] * n_vec[1] - 1.0 / 3.0,
                n_vec[0] * n_vec[1],
                n_vec[0] * n_vec[2],
                n_vec[1] * n_vec[2],
            ],
            dtype=np.float64,
        ).reshape(5, 1, 1, 1)
        return np.broadcast_to(q1, (5, s16, s16, s16)).copy()

    cfg_35 = WSMRayConfig(
        margin=1, ray_stride=16, band_thresh=0.35, min_crossings_per_ray=3,
        cone_angles_deg=(0.0,), axial_tilt_deg=0.0, include_radial=False,
        min_spacing_vox=2.0, max_ray_length=14,
    )

    # 1. Steep moving-U reversal at B=16384 (slope=2.0 > dx/dz=sqrt(3)) is rejected by continuous & quarter-step checks,
    #    while gentle slope=0.5 (strictly outward at all knots and quarter-steps) is retained.
    B14 = 16384.0
    n_30 = np.array([0.5, 0.0, math.sqrt(3.0) / 2.0], dtype=np.float64)
    phi_b14 = (2.0 * (zz16 - 1.0) / 3.0).astype(np.float64)
    phi_b14[0, :, :] = -1.0
    def _u_b14_bad(z):
        za = np.asarray(z, dtype=np.float64)
        return np.stack((np.ones_like(za), -10.0 + 2.0 * (za - B14)), axis=-1)
    def _u_b14_ok(z):
        za = np.asarray(z, dtype=np.float64)
        return np.stack((np.ones_like(za), -10.0 + 0.5 * (za - B14)), axis=-1)
    cfg_b14 = dataclasses.replace(cfg_35, min_crossings_per_ray=2, max_ray_length=8)
    assert extract_rays_from_tile(phi_b14, bp_z0, _q64_from_n(n_30), fg16, (16384 - 3, 0, -1), _u_b14_bad, cfg_b14).num_rays == 0
    assert extract_rays_from_tile(phi_b14, bp_z0, _q64_from_n(n_30), fg16, (16384 - 3, 0, -1), _u_b14_ok, cfg_b14).num_rays == 1

    # 2. Moving-U coarse z-jump on oblique ray (n=(0.5,0.5,sqrt(0.5))) uses float32-resolved x-phase
    #    (so bad_phi_c32 passes) and catches the quarter-step serialized reversal across t=7.75 -> 8.0.
    phi_x35 = ((xx16 - 1.0) / 3.0).astype(np.float64)
    phi_x35[:, :, 0] = -1.0
    n_c2 = np.array([0.5, 0.5, math.sqrt(0.5)], dtype=np.float64)
    B26 = float(2**26)
    def _u_c2_mv(z):
        za = np.asarray(z, dtype=np.float64)
        return np.stack((np.full_like(za, 20.0), -36.0 + 0.5 * np.clip(za - (B26 + 7.0), 0.0, 1.0)), axis=-1)
    assert (
        extract_rays_from_tile(
            phi_x35, bp_x0, _q64_from_n(n_c2), fg16, (2**26 - 1, 0, 63), _u_c2_mv, cfg_35
        ).num_rays
        == 0
    )

    # 3. Coarse-z moving-U jump exceeding quarter-step radial gain (0.5 jump on dz=0.5+2^-24 across 7.75->8)
    #    is rejected by quarter-step certification using float32-resolved x-phase (bad_phi_c32 passes).
    dz_a3 = 0.5 + 2.0**-24
    n_a3 = np.array([dz_a3, 0.0, math.sqrt(1.0 - dz_a3 * dz_a3)], dtype=np.float64)
    def _u_a3(z):
        za = np.asarray(z, dtype=np.float64)
        return np.stack((np.ones_like(za), -10.0 + 0.5 * np.clip(za - (B26 + 7.0), 0.0, 1.0)), axis=-1)
    assert (
        extract_rays_from_tile(phi_x35, bp_x0, _q64_from_n(n_a3), fg16, (2**26 - 1, 0, -1), _u_a3, cfg_35).num_rays
        == 0
    )

    # 4. Reconstructed serialized phase progression rejects collapsed x32 == 2^28 across 3 levels.
    n_068 = np.array([0.0, 0.6, 0.8], dtype=np.float64)
    phi_ep = np.where(xx16 > 0, xx16 / 4.0 + 1.0 / 512.0, 0.0).astype(np.float64)
    assert (
        extract_rays_from_tile(
            phi_ep, bp_x0, _q64_from_n(n_068), fg16, (0, 0, 2**28 - 1), _umbilicus(1.0, float(2**28 - 100)),
            dataclasses.replace(cfg_35, max_ray_length=16),
        ).num_rays
        == 0
    )

    # 5. _orient_tile_phase_sign diagonal fallback recovers uncertain single-axis (1,0,1) projection -3 -> -1.
    phi_d1 = np.zeros((2, 1, 8), dtype=np.float64)
    phi_d1[1, 0, 6] = 1.0
    fg_d1 = np.zeros((2, 1, 8), dtype=bool)
    fg_d1[0, 0, 5] = True
    fg_d1[1, 0, 6] = True
    _, sgn_d1 = orient_tile_phase_outward(
        phi_d1, np.ones((2, 1, 8), dtype=np.float32), fg_d1, (0, 0, 2**55), _umbilicus(1.0, float(2**55 + 8))
    )
    assert sgn_d1 == -1.0

    # 6. _orient_tile_phase_sign recovers subnormal central-difference halving underflow (2^-1074 * 0.5 == 0) -> -1.
    phi_cd = np.array([[[0.0, -1.0, 2.0**-1074]]], dtype=np.float64)
    bp_cd = np.array([[[0.25, 1.0, 0.0]]], dtype=np.float32)
    _, sgn_cd = orient_tile_phase_outward(
        phi_cd, bp_cd, np.ones((1, 1, 3), dtype=bool), (0, 0, 0), _umbilicus(0.0, 3.0), band_thresh=0.5
    )
    assert sgn_cd == -1.0

    # 7. WSMNormalAccumulator.add_tile cell cancellation [2^400, 1, -2^400] -> coh=1/3 independent of unrelated cell.
    for other_val in (0.0, float(2**1023)):
        acc_ind = WSMNormalAccumulator((0.0, 0.0, 0.0), (3.0, 1.0, 2.0), (1, 1, 2))
        q_ind = np.zeros((5, 3, 1, 2), dtype=np.float64)
        q_ind[2, :, 0, 0] = np.array([float(2**400), 1.0, -float(2**400)], dtype=np.float64)
        q_ind[0, 0, 0, 1] = other_val
        acc_ind.add_tile(
            q_ind, np.full((3, 1, 2), 0.75, dtype=np.float32), np.ones((3, 1, 2), dtype=bool), (0, 0, 0), margin=0
        )
        _, coh_ind = acc_ind.finalize()
        assert abs(float(coh_ind[0, 0, 0]) - (1.0 / 3.0)) <= 1e-6

    # 8. eigendecomp_q_3x3_numpy masks zero-weight extreme Q=(2^600,0,0,0,0) before squaring (zero RuntimeWarning).
    q_zw6 = np.array([float(2**600), 0.0, 0.0, 0.0, 0.0], dtype=np.float64).reshape(5, 1)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        n_zw6, a_zw6 = eigendecomp_q_3x3_numpy(q_zw6, weights=np.array([0.0], dtype=np.float64))
    assert np.all(np.isfinite(n_zw6)) and float(a_zw6[0]) == 0.0

    # 9. _validate_grid_shape validates integrality in original extended precision (longdouble 1 + 2^-60 rejected).
    ld_eps = np.longdouble(1.0) + np.ldexp(np.longdouble(1.0), -60)
    if ld_eps != np.longdouble(1.0):
        with pytest.raises(ValueError, match="exact integers"):
            _validate_grid_shape(np.array([ld_eps, np.longdouble(1.0), np.longdouble(1.0)], dtype=np.longdouble))


def test_v36_edge_case_regressions(tmp_path) -> None:
    import math

    s16 = 16
    zz16, yy16, xx16 = np.meshgrid(np.arange(s16), np.arange(s16), np.arange(s16), indexing="ij")
    fg16 = np.ones((s16, s16, s16), dtype=bool)
    bp_z0 = np.where(zz16 == 0, 1.0, 0.4).astype(np.float32)
    bp_x0 = np.where(xx16 == 0, 1.0, 0.4).astype(np.float32)
    phi_z = ((zz16 - 1.0) / 2.0).astype(np.float64)
    phi_z[0, :, :] = -1.0

    def _q64_from_n(n_vec: np.ndarray, shape: tuple[int, int, int] = (s16, s16, s16)) -> np.ndarray:
        q1 = np.array(
            [
                n_vec[0] * n_vec[0] - 1.0 / 3.0,
                n_vec[1] * n_vec[1] - 1.0 / 3.0,
                n_vec[0] * n_vec[1],
                n_vec[0] * n_vec[2],
                n_vec[1] * n_vec[2],
            ],
            dtype=np.float64,
        ).reshape(5, 1, 1, 1)
        return np.broadcast_to(q1, (5,) + shape).copy()

    cfg_36 = WSMRayConfig(
        margin=1, ray_stride=16, band_thresh=0.35, min_crossings_per_ray=3,
        cone_angles_deg=(0.0,), axial_tilt_deg=0.0, include_radial=False,
        min_spacing_vox=2.0, max_ray_length=14,
    )

    # 1. Localized spike on coord_scale=1024 (2048->4096): genuine continuous reversal (slope 2.0 > dx/dz=sqrt(3))
    #    at [2049, 2050] is caught by exhaustive integer-z knot certification, while gentle sub-slope 1.5 is retained.
    n_30 = np.array([0.5, 0.0, math.sqrt(3.0) / 2.0], dtype=np.float64)
    def _u_spike_bad(z):
        za = np.asarray(z, dtype=np.float64)
        return np.stack((np.full_like(za, 1024.0), -10240.0 + 2.0 * np.maximum(0.0, 1.0 - np.abs(za - 2050.0))), axis=-1)
    def _u_spike_ok(z):
        za = np.asarray(z, dtype=np.float64)
        return np.stack((np.full_like(za, 1024.0), -10240.0 + 1.5 * np.maximum(0.0, 1.0 - np.abs(za - 2050.0))), axis=-1)
    assert (
        extract_rays_from_tile(
            phi_z, bp_z0, _q64_from_n(n_30), fg16, (-1, 0, -1), _u_spike_bad,
            dataclasses.replace(cfg_36, coord_scale=1024.0),
        ).num_rays
        == 0
    )
    assert (
        extract_rays_from_tile(
            phi_z, bp_z0, _q64_from_n(n_30), fg16, (-1, 0, -1), _u_spike_ok,
            dataclasses.replace(cfg_36, coord_scale=1024.0),
        ).num_rays
        == 1
    )

    # 2. Constant-U contract symmetry between constant serialized z (2^28) and stepping z (2^26),
    #    while quarter-step serialized XY drops on constant serialized z are still rejected.
    n_c2 = np.array([0.5, 0.5, math.sqrt(0.5)], dtype=np.float64)
    phi_x4 = (xx16 / 4.0).astype(np.float64)
    st_cz_28 = extract_rays_from_tile(
        phi_x4, bp_x0, _q64_from_n(n_c2), fg16, (2**28 - 1, 0, 63), _umbilicus(20.0, -36.0),
        dataclasses.replace(cfg_36, max_ray_length=17),
    )
    st_cz_26 = extract_rays_from_tile(
        phi_x4, bp_x0, _q64_from_n(n_c2), fg16, (2**26 - 1, 0, 63), _umbilicus(20.0, -36.0),
        dataclasses.replace(cfg_36, max_ray_length=17),
    )
    assert st_cz_28.num_rays == st_cz_26.num_rays == 1
    # Coarse x32 at 2^28 freezes across quarter-steps while y32 moves inward -> rejected.
    assert (
        extract_rays_from_tile(
            phi_x4, bp_x0, _q64_from_n(n_c2), fg16, (2**28 - 1, 0, 2**28 - 1),
            _umbilicus(20.0, float(2**28 - 100)), dataclasses.replace(cfg_36, max_ray_length=17),
        ).num_rays
        == 0
    )

    # 3. bad_phi_c32 measures drift in source voxel units so coord_scale=2^-20 still rejects collapsed x32 == 256.
    n_068 = np.array([0.0, 0.6, 0.8], dtype=np.float64)
    phi_ep = np.where(xx16 > 0, xx16 / 4.0 + 1.0 / 512.0, 0.0).astype(np.float64)
    sc_tiny = 2.0**-20
    assert (
        extract_rays_from_tile(
            phi_ep, bp_x0, _q64_from_n(n_068), fg16, (0, 0, 2**28 - 1),
            _umbilicus(1.0 * sc_tiny, float(2**28 - 100) * sc_tiny),
            dataclasses.replace(cfg_36, coord_scale=sc_tiny, max_ray_length=16),
        ).num_rays
        == 0
    )

    # 4. bad_phi_c32 exact recovery uses exact rational g_c32/scale - origin (1.5/0.3 > 5) and preserves 4 crossings.
    s32 = 32
    _, yy32, xx32 = np.meshgrid(np.arange(s32), np.arange(s32), np.arange(s32), indexing="ij")
    fg32 = np.ones((s32, s32, s32), dtype=bool)
    q_z32 = np.zeros((5, s32, s32, s32), dtype=np.float64)
    phi_s03 = (float(2**50) * np.maximum(xx32 - 5, 0) * (yy32 >= 6)).astype(np.float64)
    bp_s03 = np.where(xx32 == 5, 1.0, 0.4).astype(np.float32)
    cfg_s03 = WSMRayConfig(margin=5, ray_stride=32, coord_scale=0.3)
    st_s03 = extract_rays_from_tile(phi_s03, bp_s03, q_z32, fg32, (-5, 0, -5), _umbilicus(1.5, -100.0), cfg_s03)
    assert st_s03.num_rays == 1 and st_s03.num_crossings == 4

    # 5. _orient_tile_phase_sign recovers inexact subnormal central-diff halving (3*2^-1074 * 0.5 -> 2*d) -> -1.
    d_sub = 2.0**-1074
    phi_sh = np.array([[[0.0, 0.0, 3.0 * d_sub], [0.0, -d_sub, 0.0]]], dtype=np.float64)
    bp_sh = np.zeros((1, 2, 3), dtype=np.float32)
    bp_sh[0, 0, 1] = 1.0
    _, sgn_sh = orient_tile_phase_outward(
        phi_sh, bp_sh, np.ones((1, 2, 3), dtype=bool), (0, 0, 0), _umbilicus(-7.0, -3.0), band_thresh=0.5
    )
    assert sgn_sh == -1.0

    # 6. _orient_tile_phase_sign diagonal fallback recovers combined coordinate-rounding cancellation (-2 vs +1) -> -1.
    phi_d6 = np.zeros((1, 2, 8), dtype=np.float64)
    phi_d6[0, 1, 6] = 1.0
    fg_d6 = np.zeros((1, 2, 8), dtype=bool)
    fg_d6[0, 0, 5] = True
    fg_d6[0, 1, 6] = True
    _, sgn_d6 = orient_tile_phase_outward(
        phi_d6, np.ones((1, 2, 8), dtype=np.float32), fg_d6, (0, 0, 2**55),
        _umbilicus(float(-(2**22) - 1), float(2**55 + 2**22 + 8)),
    )
    assert sgn_d6 == -1.0

    # 7. WSMNormalAccumulator.add_tile on 41^3 tile (>65536 voxels) with 3 cancelling active voxels -> coh=1/3.
    acc_41 = WSMNormalAccumulator((0.0, 0.0, 0.0), (41.0, 41.0, 41.0), (1, 1, 1))
    q_41 = np.zeros((5, 41, 41, 41), dtype=np.float64)
    fg_41 = np.zeros((41, 41, 41), dtype=bool)
    q_41[2, :3, 0, 0] = np.array([float(2**400), 1.0, -float(2**400)], dtype=np.float64)
    fg_41[:3, 0, 0] = True
    acc_41.add_tile(q_41, np.full((41, 41, 41), 0.75, dtype=np.float32), fg_41, (0, 0, 0), margin=0)
    _, coh_41 = acc_41.finalize()
    assert abs(float(coh_41[0, 0, 0]) - (1.0 / 3.0)) <= 1e-6

    # 8. WSMNormalAccumulator.add_tile cell independence for Qzy=[2^49, 1/32, -2^49] regardless of unrelated cell.
    for other_v in (0.0, float(2**60), float(2**1023)):
        acc_c8 = WSMNormalAccumulator((0.0, 0.0, 0.0), (3.0, 1.0, 2.0), (1, 1, 2))
        q_c8 = np.zeros((5, 3, 1, 2), dtype=np.float64)
        q_c8[2, :, 0, 0] = np.array([float(2**49), 1.0 / 32.0, -float(2**49)], dtype=np.float64)
        q_c8[2, 0, 0, 1] = other_v
        acc_c8.add_tile(
            q_c8, np.full((3, 1, 2), 0.75, dtype=np.float32), np.ones((3, 1, 2), dtype=bool), (0, 0, 0), margin=0
        )
        _, coh_c8 = acc_c8.finalize()
        assert abs(float(coh_c8[0, 0, 0]) - (1.0 / 96.0)) <= 1e-6

    # 9. Exact weighted product sum for Qzy=[2^54+4, -3*2^52-4], band=[0.5, 0.75] -> exact sum -1, coh=4/7.
    acc_w9 = WSMNormalAccumulator((0.0, 0.0, 0.0), (2.0, 1.0, 1.0), (1, 1, 1))
    q_w9 = np.zeros((5, 2, 1, 1), dtype=np.float64)
    q_w9[2, 0, 0, 0] = float(2**54 + 4)
    q_w9[2, 1, 0, 0] = float(-3 * (2**52) - 4)
    bp_w9 = np.array([[[0.5]], [[0.75]]], dtype=np.float32)
    acc_w9.add_tile(q_w9, bp_w9, np.ones((2, 1, 1), dtype=bool), (0, 0, 0), margin=0)
    _, coh_w9 = acc_w9.finalize()
    assert abs(float(coh_w9[0, 0, 0]) - (4.0 / 7.0)) <= 1e-6

    # 10. Cross-tile, cross-rank, and disk round-trip exact cancellation for [2^400, 1, -2^400] -> coh=1/3.
    vals_10 = (float(2**400), 1.0, -float(2**400))
    acc_seq = WSMNormalAccumulator((0.0, 0.0, 0.0), (3.0, 1.0, 1.0), (1, 1, 1))
    ranks_10 = []
    for i_t, vv in enumerate(vals_10):
        qt = np.zeros((5, 1, 1, 1), dtype=np.float64)
        qt[2, 0, 0, 0] = vv
        bpt = np.full((1, 1, 1), 0.75, dtype=np.float32)
        fgt = np.ones((1, 1, 1), dtype=bool)
        acc_seq.add_tile(qt, bpt, fgt, (i_t, 0, 0), margin=0)
        rk = WSMNormalAccumulator((0.0, 0.0, 0.0), (3.0, 1.0, 1.0), (1, 1, 1))
        rk.add_tile(qt, bpt, fgt, (i_t, 0, 0), margin=0)
        ranks_10.append(rk)
    _, coh_seq = acc_seq.finalize()
    assert abs(float(coh_seq[0, 0, 0]) - (1.0 / 3.0)) <= 1e-6

    ranks_10[0].merge_from(ranks_10[1])
    p_raw = tmp_path / "rank01_v36.npz"
    ranks_10[0].save_raw_state_npz(p_raw)
    reloaded_01 = WSMNormalAccumulator.load_raw_state_npz(p_raw)
    reloaded_01.merge_from(ranks_10[2])
    _, coh_mg = reloaded_01.finalize()
    assert abs(float(coh_mg[0, 0, 0]) - (1.0 / 3.0)) <= 1e-6

    # Same-sign [2^400, +1] in tile 1 followed by [-2^400] in tile 2 also preserves +1 -> coh=1/3.
    acc_ss = WSMNormalAccumulator((0.0, 0.0, 0.0), (3.0, 1.0, 1.0), (1, 1, 1))
    q_ss1 = np.zeros((5, 2, 1, 1), dtype=np.float64)
    q_ss1[2, :, 0, 0] = np.array([float(2**400), 1.0], dtype=np.float64)
    acc_ss.add_tile(q_ss1, np.full((2, 1, 1), 0.75, dtype=np.float32), np.ones((2, 1, 1), dtype=bool), (0, 0, 0), margin=0)
    q_ss2 = np.zeros((5, 1, 1, 1), dtype=np.float64)
    q_ss2[2, 0, 0, 0] = -float(2**400)
    acc_ss.add_tile(q_ss2, np.full((1, 1, 1), 0.75, dtype=np.float32), np.ones((1, 1, 1), dtype=bool), (2, 0, 0), margin=0)
    _, coh_ss = acc_ss.finalize()
    assert abs(float(coh_ss[0, 0, 0]) - (1.0 / 3.0)) <= 1e-6


def test_v37_edge_case_regressions(tmp_path) -> None:
    s16 = 16
    _, yy16, xx16 = np.meshgrid(np.arange(s16), np.arange(s16), np.arange(s16), indexing="ij")
    fg16 = np.ones((s16, s16, s16), dtype=bool)

    # 1. bad_phi_c32 catches sub-ULP anchor-relative drift (dy=2^-60 where both g_c64 and g_c32 round y to 1).
    phi_dy60 = ((yy16 - 1.0) * float(2**58)).astype(np.float64)
    bp_y1 = np.where(yy16 == 1, 1.0, 0.4).astype(np.float32)
    q_z16 = np.zeros((5, s16, s16, s16), dtype=np.float64)
    cfg_dy60 = WSMRayConfig(margin=1, ray_stride=16)
    assert (
        extract_rays_from_tile(
            phi_dy60, bp_y1, q_z16, fg16, (0, 0, 0), _umbilicus(1.0 - 2.0**-53, -127.0), cfg_dy60
        ).num_rays
        == 0
    )

    # 2. proved_q_c includes intermediate float32 product rounding (t*step) prior to origin addition.
    n_068 = np.array([0.0, 0.6, 0.8], dtype=np.float64)
    q_068 = np.broadcast_to(
        np.array(
            [
                n_068[0] ** 2 - 1.0 / 3.0,
                n_068[1] ** 2 - 1.0 / 3.0,
                n_068[0] * n_068[1],
                n_068[0] * n_068[2],
                n_068[1] * n_068[2],
            ],
            dtype=np.float64,
        ).reshape(5, 1, 1, 1),
        (5, s16, s16, s16),
    ).copy()
    phi_pq = np.where(xx16 > 0, (xx16 - 1.0) * (5.0 / 16.0) + (7.0 / 16.0) + 2.0**-22, 0.0).astype(np.float64)
    bp_pq = np.where(xx16 == 0, 1.0, np.where(xx16 >= 9, 0.4, 0.0)).astype(np.float32)
    cfg_pq = WSMRayConfig(
        margin=1, ray_stride=16, min_crossings_per_ray=2,
        cone_angles_deg=(0.0,), axial_tilt_deg=0.0, include_radial=False,
    )
    assert (
        extract_rays_from_tile(phi_pq, bp_pq, q_068, fg16, (0, -7, -9), _umbilicus(1.0, -108.0), cfg_pq).num_rays
        == 0
    )

    # 3. _orient_tile_phase_sign recovers nonzero y projection when unused x-axis U_x=2^1000 would underflow dy_u.
    phi_u3 = np.array([[[0.0], [1.0]]], dtype=np.float64)
    _, sgn_u3 = orient_tile_phase_outward(
        phi_u3, np.ones((1, 2, 1), dtype=np.float32), np.ones((1, 2, 1), dtype=bool),
        (0, 0, 0), _umbilicus(2.0**-99, float(2**1000)), coord_scale=2.0**-100,
    )
    assert sgn_u3 == -1.0

    # 4. WSMNormalAccumulator.add_tile preserves residual +1 in [2^60, 1, -2^59] + tile[-2^59] -> coh=1/4,
    #    and preserves [2^60, 1] + tile[-2^60] -> coh=1/3 even with an inactive negative voxel.
    acc_m4 = WSMNormalAccumulator((0.0, 0.0, 0.0), (4.0, 1.0, 1.0), (1, 1, 1))
    q_m4a = np.zeros((5, 3, 1, 1), dtype=np.float64)
    q_m4a[2, :, 0, 0] = np.array([float(2**60), 1.0, -float(2**59)], dtype=np.float64)
    acc_m4.add_tile(q_m4a, np.full((3, 1, 1), 0.75, dtype=np.float32), np.ones((3, 1, 1), dtype=bool), (0, 0, 0), margin=0)
    q_m4b = np.zeros((5, 1, 1, 1), dtype=np.float64)
    q_m4b[2, 0, 0, 0] = -float(2**59)
    acc_m4.add_tile(q_m4b, np.full((1, 1, 1), 0.75, dtype=np.float32), np.ones((1, 1, 1), dtype=bool), (3, 0, 0), margin=0)
    _, coh_m4 = acc_m4.finalize()
    assert abs(float(coh_m4[0, 0, 0]) - 0.25) <= 1e-6

    acc_bg4 = WSMNormalAccumulator((0.0, 0.0, 0.0), (4.0, 1.0, 1.0), (1, 1, 1))
    q_bg4a = np.zeros((5, 3, 1, 1), dtype=np.float64)
    q_bg4a[2, :, 0, 0] = np.array([float(2**60), 1.0, -1.0], dtype=np.float64)
    fg_bg4a = np.array([[[True]], [[True]], [[False]]], dtype=bool)
    acc_bg4.add_tile(q_bg4a, np.full((3, 1, 1), 0.75, dtype=np.float32), fg_bg4a, (0, 0, 0), margin=0)
    q_bg4b = np.zeros((5, 1, 1, 1), dtype=np.float64)
    q_bg4b[2, 0, 0, 0] = -float(2**60)
    acc_bg4.add_tile(q_bg4b, np.full((1, 1, 1), 0.75, dtype=np.float32), np.ones((1, 1, 1), dtype=bool), (3, 0, 0), margin=0)
    _, coh_bg4 = acc_bg4.finalize()
    assert abs(float(coh_bg4[0, 0, 0]) - (1.0 / 3.0)) <= 1e-6

    # 5. WSMNormalAccumulator.finalize incorporates _q_exact shadows: (2^60,2^60)+(1,0) -> coh=0.5, nrm=[1,0,0].
    acc_f5 = WSMNormalAccumulator((0.0, 0.0, 0.0), (2.0, 1.0, 1.0), (1, 1, 1))
    q_f5a = np.zeros((5, 1, 1, 1), dtype=np.float64)
    q_f5a[0, 0, 0, 0] = float(2**60)
    q_f5a[1, 0, 0, 0] = float(2**60)
    q_f5b = np.zeros((5, 1, 1, 1), dtype=np.float64)
    q_f5b[0, 0, 0, 0] = 1.0
    acc_f5.add_tile(q_f5a, np.full((1, 1, 1), 0.75, dtype=np.float32), np.ones((1, 1, 1), dtype=bool), (0, 0, 0), margin=0)
    acc_f5.add_tile(q_f5b, np.full((1, 1, 1), 0.75, dtype=np.float32), np.ones((1, 1, 1), dtype=bool), (1, 0, 0), margin=0)
    nrm_f5, coh_f5 = acc_f5.finalize()
    assert abs(float(coh_f5[0, 0, 0]) - 0.5) <= 1e-6
    assert abs(float(nrm_f5[0, 0, 0, 0])) > 0.999

    # 6. load_raw_state_npz rejects inconsistent w_exact (w_sum=1 vs w_exact=0/1) and incomplete exact metadata.
    bad_wex = tmp_path / "bad_w_exact.npz"
    q_bad = np.zeros((5, 1, 1, 1), dtype=np.float64)
    q_bad[2, 0, 0, 0] = 1.0
    np.savez(
        bad_wex,
        q_sum=q_bad,
        w_sum=np.ones((1, 1, 1), dtype=np.float64),
        origin_zyx=np.zeros(3, dtype=np.float64),
        span_zyx=np.ones(3, dtype=np.float64),
        grid_shape=np.array([1, 1, 1], dtype=np.int64),
        coord_scale=np.array([1.0], dtype=np.float64),
        tiles_added=np.array([1], dtype=np.int64),
        w_exact_keys=np.array([[0, 0, 0]], dtype=np.int64),
        w_exact_vals=np.array([b"0/1"]),
    )
    with pytest.raises(ValueError, match="Inconsistent raw accumulator state"):
        WSMNormalAccumulator.load_raw_state_npz(bad_wex)
    bad_inc = tmp_path / "bad_incomplete_exact.npz"
    np.savez(
        bad_inc,
        q_sum=np.zeros((5, 1, 1, 1), dtype=np.float64),
        w_sum=np.ones((1, 1, 1), dtype=np.float64),
        origin_zyx=np.zeros(3, dtype=np.float64),
        span_zyx=np.ones(3, dtype=np.float64),
        grid_shape=np.array([1, 1, 1], dtype=np.int64),
        coord_scale=np.array([1.0], dtype=np.float64),
        tiles_added=np.array([1], dtype=np.int64),
        q_exact_keys=np.array([[0, 0, 0, 0]], dtype=np.int64),
    )
    with pytest.raises(ValueError, match="Incomplete q_exact metadata"):
        WSMNormalAccumulator.load_raw_state_npz(bad_inc)


def test_v38_edge_case_regressions(tmp_path) -> None:
    import math

    s16 = 16
    zz16, yy16, xx16 = np.meshgrid(np.arange(s16), np.arange(s16), np.arange(s16), indexing="ij")
    fg16 = np.ones((s16, s16, s16), dtype=bool)
    q_z16 = np.zeros((5, s16, s16, s16), dtype=np.float64)

    # 1. bad_phi_c32 includes binary64 global-to-local division/subtraction uncertainty (B=2^52, scale=3):
    #    exact local y=4/3 gives negative phase slope -1/512 vs float64 y=1.25 giving +1/512 -> rejected.
    B52 = 2**52
    k52 = (B52 - 1) // 3
    phi_b52 = ((yy16 - 1.0) + (31.0 / 8.0 - 3.0 * yy16) * xx16 / 64.0).astype(np.float64)
    bp_x0 = np.where(xx16 == 0, 1.0, 0.4).astype(np.float32)
    cfg_b52 = WSMRayConfig(
        margin=1, ray_stride=16, max_ray_length=11, min_spacing_vox=1.0, coord_scale=3.0
    )
    assert (
        extract_rays_from_tile(
            phi_b52, bp_x0, q_z16, fg16, (k52 - 1, k52 - 1, 0), _umbilicus(float(B52 - 4), -1.0), cfg_b52
        ).num_rays
        == 0
    )

    # 2. Strictly outward moving-U tilted ray with >65,536 float32 z-levels is certified and retained.
    phi_out = ((zz16 + yy16 + xx16) / 12.0).astype(np.float64)
    q_out = np.zeros((5, s16, s16, s16), dtype=np.float64)
    q_out[2:] = 1.0 / 3.0
    bp_out = np.full((s16, s16, s16), 0.4, dtype=np.float32)
    bp_out[4, 4, 4] = 1.0
    def _u_out(z):
        za = np.asarray(z, dtype=np.float64)
        return np.stack((-10.0 - za, -10.0 - za), axis=-1)
    cfg_out = WSMRayConfig(
        margin=1, ray_stride=16, cone_angles_deg=(0.0,), axial_tilt_deg=0.0, include_radial=False
    )
    st_out = extract_rays_from_tile(phi_out, bp_out, q_out, fg16, (0, 0, 0), _u_out, cfg_out)
    assert st_out.num_rays == 1 and st_out.num_crossings == 3

    # 3. proved_q_c rejects tilted ray whose XY freezes across quarter-steps (t=4.5, 4.75) while Z advances.
    n_zx = np.array([math.sqrt(0.5), 0.0, math.sqrt(0.5)], dtype=np.float64)
    q_zx = np.broadcast_to(
        np.array(
            [
                n_zx[0] ** 2 - 1.0 / 3.0,
                n_zx[1] ** 2 - 1.0 / 3.0,
                n_zx[0] * n_zx[1],
                n_zx[0] * n_zx[2],
                n_zx[1] * n_zx[2],
            ],
            dtype=np.float64,
        ).reshape(5, 1, 1, 1),
        (5, s16, s16, s16),
    ).copy()
    phi_z4 = (zz16 / 4.0).astype(np.float64)
    bp_z0 = np.where(zz16 == 0, 1.0, 0.4).astype(np.float32)
    cfg_zx = WSMRayConfig(
        margin=1, ray_stride=16, cone_angles_deg=(0.0,), axial_tilt_deg=0.0, include_radial=False,
        min_crossings_per_ray=2, max_ray_length=14,
    )
    assert (
        extract_rays_from_tile(
            phi_z4, bp_z0, q_zx, fg16, (0, 0, 2**24 - 1), _umbilicus(1.0, float(2**24 - 100)), cfg_zx
        ).num_rays
        == 0
    )

    # 4. WSMNormalAccumulator.add_tile preserves (2^60,2^60)+(1,0) residual under margin=16 taper (<1e12 weighted) -> coh=0.5.
    acc_64 = WSMNormalAccumulator((0.0, 0.0, 0.0), (64.0, 64.0, 64.0), (1, 1, 1))
    q_64 = np.zeros((5, 64, 64, 64), dtype=np.float64)
    fg_64 = np.zeros((64, 64, 64), dtype=bool)
    q_64[0, 16, 16, 16] = float(2**60)
    q_64[1, 16, 16, 16] = float(2**60)
    q_64[0, 47, 16, 16] = 1.0
    fg_64[16, 16, 16] = True
    fg_64[47, 16, 16] = True
    acc_64.add_tile(q_64, np.full((64, 64, 64), 0.75, dtype=np.float32), fg_64, (0, 0, 0), margin=16)
    nrm_64, coh_64 = acc_64.finalize()
    assert abs(float(coh_64[0, 0, 0]) - 0.5) <= 1e-6
    assert abs(float(nrm_64[0, 0, 0, 0])) > 0.999

    # 5. WSMNormalAccumulator.add_tile builds exact rational weights (1/4 + bp) before rounding:
    #    Qzy=[2^59, -2^59], band=[2^-60, 0] -> exact weighted sum 1/2, total weight ~1/2 -> coh ~= 1.0.
    acc_w5 = WSMNormalAccumulator((0.0, 0.0, 0.0), (2.0, 1.0, 1.0), (1, 1, 1))
    q_w5 = np.zeros((5, 2, 1, 1), dtype=np.float64)
    q_w5[2, 0, 0, 0] = float(2**59)
    q_w5[2, 1, 0, 0] = -float(2**59)
    bp_w5 = np.array([[[2.0**-60]], [[0.0]]], dtype=np.float64)
    acc_w5.add_tile(q_w5, bp_w5, np.ones((2, 1, 1), dtype=bool), (0, 0, 0), margin=0)
    _, coh_w5 = acc_w5.finalize()
    assert float(coh_w5[0, 0, 0]) > 0.999

    # 6. load_raw_state_npz rejects non-integral float exact keys like q_exact_keys=[[-0.5, 0, 0, 0]].
    bad_fk = tmp_path / "bad_float_exact_key.npz"
    q_fk = np.zeros((5, 1, 1, 1), dtype=np.float64)
    q_fk[0, 0, 0, 0] = float(2**60)
    q_fk[1, 0, 0, 0] = float(2**60)
    np.savez(
        bad_fk,
        q_sum=q_fk,
        w_sum=np.ones((1, 1, 1), dtype=np.float64),
        origin_zyx=np.zeros(3, dtype=np.float64),
        span_zyx=np.ones(3, dtype=np.float64),
        grid_shape=np.array([1, 1, 1], dtype=np.int64),
        coord_scale=np.array([1.0], dtype=np.float64),
        tiles_added=np.array([1], dtype=np.int64),
        q_exact_keys=np.array([[-0.5, 0.0, 0.0, 0.0]], dtype=np.float64),
        q_exact_vals=np.array([b"1152921504606846977/1"]),
    )
    with pytest.raises(ValueError, match="exact integers"):
        WSMNormalAccumulator.load_raw_state_npz(bad_fk)


def test_v39_edge_case_regressions() -> None:
    import time

    s16 = 16
    zz16, yy16, xx16 = np.meshgrid(np.arange(s16), np.arange(s16), np.arange(s16), indexing="ij")
    fg16 = np.ones((s16, s16, s16), dtype=bool)
    q_z16 = np.zeros((5, s16, s16, s16), dtype=np.float64)

    # 1. Real-scroll gentle moving umbilicus U(z) = (-10 + 0.01*z, -10) retains strictly outward tilted
    #    rays in BOTH +z and mirrored -z directions (1 ray / 3 crossings each).
    phi_p = ((zz16 + yy16 + xx16) / 12.0).astype(np.float64)
    q_p = np.zeros((5, s16, s16, s16), dtype=np.float64)
    q_p[2:] = 1.0 / 3.0
    bp_p = np.full((s16, s16, s16), 0.4, dtype=np.float32)
    bp_p[4, 4, 4] = 1.0
    def _u_drift(z):
        za = np.asarray(z, dtype=np.float64)
        return np.stack((-10.0 + 0.01 * za, np.full_like(za, -10.0)), axis=-1)
    cfg_m = WSMRayConfig(
        margin=1, ray_stride=16, cone_angles_deg=(0.0,), axial_tilt_deg=0.0, include_radial=False
    )
    st_p = extract_rays_from_tile(phi_p, bp_p, q_p, fg16, (0, 0, 0), _u_drift, cfg_m)
    assert st_p.num_rays == 1 and st_p.num_crossings == 3

    # Mirrored -z ray (n = (-1, 1, 1)/sqrt(3)) starting at z=14 walking down to z=2.
    phi_m = (((15.0 - zz16) + yy16 + xx16) / 12.0).astype(np.float64)
    q_m = np.zeros((5, s16, s16, s16), dtype=np.float64)
    q_m[2] = -1.0 / 3.0
    q_m[3] = -1.0 / 3.0
    q_m[4] = 1.0 / 3.0
    bp_m = np.full((s16, s16, s16), 0.4, dtype=np.float32)
    bp_m[11, 4, 4] = 1.0
    # Seed at (14, 1, 1) via margin=1, stride=13 (1, 14 along z; use stride=13 and fg only at z=14?
    # Simpler: reverse z origin so seed (1, 1, 1) in a tile with -z ray needs z >= 12 -> seed at (14, 1, 1)).
    fg_m = np.ones((s16, s16, s16), dtype=bool)
    fg_m[1, 1, 1] = False
    cfg_mm = WSMRayConfig(
        margin=1, ray_stride=13, cone_angles_deg=(0.0,), axial_tilt_deg=0.0, include_radial=False
    )
    st_m = extract_rays_from_tile(phi_m, bp_m, q_m, fg_m, (0, 0, 0), _u_drift, cfg_mm)
    assert st_m.num_rays >= 1 and int(st_m.lengths[0]) == 3

    # 2. Real-coordinate tile at origin z~5000 with piecewise-linear umbilicus (slope ~0.01) retains
    #    tilted rays across ALL 4 azimuth quadrants AND stays well under the CPU budget (<0.50s).
    sz96 = 96
    orig5k = (5000, 5000, 5000)
    c5k = (5048.0, 5048.0)
    phi5k, bp5k = _spiral_tile(sz96, (0, 0, 0), (48.0, 48.0), s_theta=1.0, dr=6.0, axial=0.05)
    q5k = _q_from_normals(_tile_normals(phi5k))
    _, yy96, xx96 = np.meshgrid(*(np.arange(sz96),) * 3, indexing="ij")
    r96 = np.hypot(yy96 - 48.0, xx96 - 48.0)
    fg96 = (r96 > 12.0) & (r96 < 44.0)
    def _u_5k(z):
        za = np.asarray(z, dtype=np.float64)
        return np.stack((c5k[0] + 0.01 * (za - 5000.0), c5k[1] - 0.008 * (za - 5000.0)), axis=-1)
    t0 = time.perf_counter()
    st_5k = extract_rays_from_tile(phi5k, bp5k, q5k, fg96, orig5k, _u_5k, WSMRayConfig(margin=8))
    dt_5k = time.perf_counter() - t0
    assert dt_5k < 0.5, f"real-coordinate z=5000 tile took {dt_5k:.3f}s"
    tilted_m = np.abs(st_5k.step[:, 0]) > 1e-3
    assert int(tilted_m.sum()) > 100
    t_orig = st_5k.origin[tilted_m]
    t_u = _u_5k(t_orig[:, 0])
    ry_t = t_orig[:, 1] - t_u[:, 0]
    rx_t = t_orig[:, 2] - t_u[:, 1]
    assert np.any((ry_t > 0) & (rx_t > 0))
    assert np.any((ry_t > 0) & (rx_t < 0))
    assert np.any((ry_t < 0) & (rx_t > 0))
    assert np.any((ry_t < 0) & (rx_t < 0))

    # 3. Direct bad_phi_c32 catches serialized drift into neighboring cell containing +2^24 corner.
    phi_nb = ((xx16 - 1.5) / 4.0).astype(np.float64)
    phi_nb[:, :, 0] = 0.0
    phi_nb[:, 6, 5:7] += float(2**24)
    bp_nb = np.where(xx16 == 0, 1.0, 0.4).astype(np.float32)
    cfg_nb = WSMRayConfig(
        margin=1, ray_stride=6, max_ray_length=11, min_crossings_per_ray=2, coord_scale=0.3
    )
    st_nb = extract_rays_from_tile(
        phi_nb, bp_nb, q_z16, fg16, (-1, 0, -1), _umbilicus(2.1 - 13.0 * (2.0**-29), -0.3), cfg_nb
    )
    # Seed (1, 7, 1) must not emit the inverted serialized crossings (6.33 -> 2.0).
    for ri in range(st_nb.num_rays):
        assert not (
            abs(float(st_nb.origin[ri, 0])) < 1e-4
            and abs(float(st_nb.origin[ri, 1]) - 2.1) < 1e-4
            and abs(float(st_nb.origin[ri, 2])) < 1e-4
        )

    # 4. WSMNormalAccumulator.add_tile preserves sub-ULP weight residual (band=2^-60) across two 64^3
    #    margin=16 tiles whose weighted magnitudes are below 1e12 -> coh ~= 1.0.
    acc_sw = WSMNormalAccumulator((0.0, 0.0, 0.0), (64.0, 64.0, 64.0), (1, 1, 1))
    fg_sw = np.zeros((64, 64, 64), dtype=bool)
    fg_sw[16, 16, 16] = True
    q_sw1 = np.zeros((5, 64, 64, 64), dtype=np.float64)
    q_sw1[2, 16, 16, 16] = float(2**59)
    bp_sw1 = np.zeros((64, 64, 64), dtype=np.float64)
    bp_sw1[16, 16, 16] = 2.0**-60
    acc_sw.add_tile(q_sw1, bp_sw1, fg_sw, (0, 0, 0), margin=16)
    q_sw2 = np.zeros((5, 64, 64, 64), dtype=np.float64)
    q_sw2[2, 16, 16, 16] = -float(2**59)
    bp_sw2 = np.zeros((64, 64, 64), dtype=np.float64)
    acc_sw.add_tile(q_sw2, bp_sw2, fg_sw, (0, 0, 0), margin=16)
    _, coh_sw = acc_sw.finalize()
    assert float(coh_sw[0, 0, 0]) > 0.999

    # 5. extract_rays_from_tile preserves float64 band_p precision (0.5 - 2^-30 < 0.5 -> 0 rays).
    phi_bp = (xx16 / 4.0).astype(np.float64)
    bp_f64 = np.where((xx16 % 4) == 0, 0.5 - 2.0**-30, 0.0).astype(np.float64)
    cfg_bp = WSMRayConfig(margin=1, ray_stride=16, band_thresh=0.5)
    assert (
        extract_rays_from_tile(phi_bp, bp_f64, q_z16, fg16, (0, 0, 0), _umbilicus(1.0, -99.0), cfg_bp).num_rays
        == 0
    )
