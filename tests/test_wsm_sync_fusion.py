"""Unit & synthetic regression tests for vesuvius-windsync v4.2."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from vesuvius_windsync import (
    AnisoV4Config,
    FieldConfig,
    WindingField,
    WSMFusionConfig,
    WSMSyncConfig,
    WSMTileData,
    audit_raw_tile_circulation,
    build_overlap_graph,
    evaluate_fused_volume,
    fuse_untwisted_chunk,
    lift_tile_angles,
    raised_cosine_taper_3d,
    screened_poisson_polish_chunk,
    solve_grounded_offsets,
    solve_winding_field_from_wsm,
    split_high_residual_tiles,
    stream_fused_to_zarr,
    synchronize_wsm_tiles,
    untwist_tile_phase,
    weighted_huber_location,
)
from vesuvius_windsync.aniso_v4 import solve_fullrank_aniso_cg


def _umb_flat(cy: float, cx: float):
    def fn(z):
        zz = np.atleast_1d(np.asarray(z, dtype=np.float64))
        return np.stack(
            [np.full(zz.shape, float(cy), dtype=np.float64), np.full(zz.shape, float(cx), dtype=np.float64)],
            axis=-1,
        )

    return fn


# ---------------------------------------------------------------------------
# 1. P0 Aniso-CG config propagation, stats, and penalization direction
# ---------------------------------------------------------------------------


def test_aniso_cg_respects_custom_cfg_and_records_stats() -> None:
    origin = np.array([0.0, 0.0, 0.0])
    span = np.array([40.0, 40.0, 40.0])
    grid = (4, 4, 4)
    nrm = np.zeros(grid + (3,), dtype=np.float32)
    nrm[..., 2] = 1.0
    coh = np.ones(grid, dtype=np.float32)
    rng = np.random.default_rng(0)
    # 60 intervals at spacing 10 (kept by default) and 60 at spacing 160 (kept only with custom max_spacing).
    mid_lo = rng.uniform(2.0, 38.0, size=(60, 3))
    mid_hi = rng.uniform(2.0, 38.0, size=(60, 3))
    mid = np.concatenate([mid_lo, mid_hi], axis=0)
    n = len(mid)
    geom = {
        "pos": mid,
        "mid": mid,
        "d_iv": np.concatenate([np.full(60, 10.0), np.full(60, 160.0)]),
        "iv_r": np.arange(n, dtype=np.int64),
        "sign_r": np.ones(n, dtype=np.float64),
        "runit": np.tile(np.array([[0.0, 0.0, 1.0]]), (n, 1)),
        "trend": np.ones(n, dtype=np.float64),
    }
    umb = _umb_flat(50.0, 50.0)
    _f_def, stats_def = solve_fullrank_aniso_cg(
        geom, umb, nrm, coh, origin, span, grid, beta_sheet=1.0, s_theta=0.0, device="cpu"
    )
    _f_cus, stats_cus = solve_fullrank_aniso_cg(
        geom,
        umb,
        nrm,
        coh,
        origin,
        span,
        grid,
        beta_sheet=1.0,
        s_theta=0.0,
        device="cpu",
        cfg=FieldConfig(max_spacing=200.0),
    )
    assert stats_def["intervals_total"] == 120
    assert stats_def["intervals_kept"] == 60
    assert stats_def["max_spacing_used"] == 40.0
    assert stats_def["intervals_kept_frac"] == pytest.approx(0.5)
    assert stats_cus["intervals_kept"] == 120
    assert stats_cus["max_spacing_used"] == 200.0
    assert stats_cus["min_spacing_used"] == 4.0
    assert stats_cus["min_abs_trend_used"] == 0.35

    # Directional penalty: gradient parallel to n gets zero penalty, perpendicular gets penalized.
    # Rays along z with sheet normal z: gradient along z is normal-parallel (zero tangential penalty).
    zc, yc, xc = np.meshgrid(
        np.arange(4) * 10.0 + 5.0, np.arange(4) * 10.0 + 5.0, np.arange(4) * 10.0 + 5.0, indexing="ij"
    )
    mids = np.stack([zc.ravel(), yc.ravel(), xc.ravel()], axis=-1)
    m = len(mids)
    for runit, expected_zero in (
        (np.tile([0.0, 0.0, 1.0], (m, 1)), True),
        (np.tile([1.0, 0.0, 0.0], (m, 1)), False),
    ):
        geom_dir = {
            "pos": mids,
            "mid": mids,
            "d_iv": np.full(m, 5.0),
            "iv_r": np.arange(m, dtype=np.int64),
            "sign_r": np.ones(m, dtype=np.float64),
            "runit": runit,
            "trend": np.ones(m, dtype=np.float64),
        }
        # beta_sheet=5 with n=z: parallel (z) zero tangential energy; perpendicular (x) > 0.
        # Feed a nonzero target gradient along x/z by using y/x-varying slope? Use field's own
        # solution with b_ray = runit: G W matches runit, so tangential energy is 0 for parallel
        # and > 0 for perpendicular (X gradient) only when consistency is broken by a second ray.
        f_dir, st_dir = solve_fullrank_aniso_cg(
            geom_dir, umb, nrm, coh, origin, span, grid, beta_sheet=4.0, s_theta=0.0, device="cpu"
        )
        assert np.all(np.isfinite(f_dir.w_tilde))
        if expected_zero:
            assert st_dir["energy_aniso"] < 1e-3
        else:
            assert st_dir["energy_aniso"] > 1e-3


# ---------------------------------------------------------------------------
# 2. support_aware eps_fill + skip_coarser_refine_levels
# ---------------------------------------------------------------------------


def test_support_aware_eps_and_skip_coarser_refine_levels() -> None:
    from tests.test_v4_sina import (
        _elliptical_radial_store,
        _heldout_radial_slope,
        _sheet_coherence,
        _sheet_normals,
        _st_grid,
        _umb_flat as _umb4,
    )
    from vesuvius_windsync import solve_winding_field_v4

    store = _elliptical_radial_store(s_theta=-1.0, n_z=3, n_ang=16)
    nrm, coh, origin, span = _st_grid(_sheet_normals, _sheet_coherence, spacing=12.0)
    base = dict(
        coarse_spacing=16.0,
        refine_spacings=(32.0, 6.0, 4.0),
        refine_steps=(200, 200, 200),
        refine_lrs=(0.15, 0.08, 0.04),
        refine_batch_size=8000,
        num_adj_pairs=6000,
        num_multi_pairs=6000,
        max_multi_delta=4,
        s_theta=-1.0,
        min_spacing=4.0,
        max_spacing=40.0,
        min_voxel_count=1,
        num_threads=2,
    )
    v4_cfg = AnisoV4Config(
        eps_fill_mode="support_aware",
        skip_coarser_refine_levels=True,
        refine_spacings=(32.0, 6.0, 4.0),
        refine_steps=(200, 200, 200),
        refine_lrs=(0.15, 0.08, 0.04),
        refine_tp_weights=(0.005, 0.003, 0.002),
        refine_batch_size=8000,
        device="cpu",
    )
    res = solve_winding_field_v4(
        store, _umb4, st_nrm=nrm, st_coh=coh, st_origin_zyx=origin, st_span_zyx=span,
        cfg=FieldConfig(**base), v4_cfg=v4_cfg,
    )
    assert res.stats["rank1_gate"] == "aniso_cg"
    assert res.stats["max_spacing_used"] == 40.0
    levels = res.stats["levels"]
    # Target 32 is strictly coarser than the Stage-1 input mean spacing (~8.33) and skipped.
    assert bool(levels[0].get("skipped", False)) is True
    assert any(lv["steps"] > 0 for lv in levels[1:])
    assert np.all(np.isfinite(res.field.w_tilde))
    # Near-unit slope on held-out radial rays (support-aware fill keeps slope in [0.8, 1.2]).
    slope = _heldout_radial_slope(res.field, _umb4)
    assert 0.80 <= slope <= 1.20, slope


# ---------------------------------------------------------------------------
# 3. WSM bridge stage1_solver dispatch
# ---------------------------------------------------------------------------


def test_wsm_bridge_stage1_solver_dispatch() -> None:
    from tests.test_wsm_bridge import _q_from_normals, _spiral_tile, _tile_normals, _umbilicus
    from vesuvius_windsync import WSMRayConfig, WSMNormalAccumulator, extract_rays_from_tile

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
    v4_cfg = AnisoV4Config(
        device="cpu",
        refine_spacings=(32.0,),
        refine_steps=(8,),
        refine_lrs=(0.05,),
        refine_tp_weights=(0.002,),
        refine_batch_size=4000,
    )
    for solver, gate in (("aniso_cg", "aniso_cg"), ("poisson", "stage1_poisson"), ("auto", "stage1_poisson")):
        res = solve_winding_field_from_wsm(
            store, umb, nrm, coh, acc.origin_zyx, acc.span_zyx, v4_cfg=v4_cfg, stage1_solver=solver
        )
        assert res.stats["rank1_gate"] == gate
        assert res.stats["resolved_beta_rank1"] == 5.0
        assert res.stats["resolved_lam_sina"] == 0.25
        assert res.stats["resolved_eps_fill_mode"] == "uniform"
        assert res.stats["resolved_stage1_solver"] in ("aniso_cg", "poisson")
    with pytest.raises(ValueError):
        solve_winding_field_from_wsm(
            store, umb, nrm, coh, acc.origin_zyx, acc.span_zyx, v4_cfg=v4_cfg, stage1_solver="invalid"
        )


# ---------------------------------------------------------------------------
# 4. Synthetic 360-degree closed-loop Archimedean spiral ring
# ---------------------------------------------------------------------------


def _make_ring_tiles(
    s_theta: float,
    rng: np.random.Generator,
    *,
    n_tiles: int = 16,
    radius: float = 400.0,
    tile_n: int = 64,
    step: float = 4.0,
    umb_y: float = 50.0,
    umb_x: float = 50.0,
    tilt: float = 0.0,
    fault_pos: int | None = None,
):
    def umb(z):
        zz = np.atleast_1d(np.asarray(z, dtype=np.float64))
        return np.stack([umb_y + tilt * zz, np.full_like(zz, umb_x)], axis=-1)

    tiles: list[WSMTileData] = []
    truths: list[tuple[int, float]] = []
    for t in range(n_tiles):
        ang = 2.0 * math.pi * (t + 0.5) / n_tiles
        cy = round((umb_y + radius * math.sin(ang)) / step) * step
        cx = round((umb_x + radius * math.cos(ang)) / step) * step
        oy = round((cy - 0.5 * (tile_n - 1) * step) / step) * step
        ox = round((cx - 0.5 * (tile_n - 1) * step) / step) * step
        origin = (0.0, float(oy), float(ox))
        thl, _valid, _ = lift_tile_angles(
            origin, (tile_n, tile_n, tile_n), (step, step, step), umb, umb_exclude_radius=0.0
        )
        z = origin[0] + np.arange(tile_n) * step
        y = origin[1] + np.arange(tile_n) * step
        x = origin[2] + np.arange(tile_n) * step
        Z, Y, X = np.meshgrid(z, y, x, indexing="ij")
        u = np.hypot(Y - (umb_y + tilt * Z), X - umb_x) / 100.0
        W = u + s_theta * thl / (2.0 * math.pi)
        sigma = -1 if rng.random() < 0.5 else 1
        k = float(rng.uniform(-20.0, 20.0))
        phi = sigma * (W + k)
        if fault_pos is not None and t == 1:
            phi[:, :, fault_pos:] -= 1.0
        tiles.append(
            WSMTileData(
                origin_zyx=origin,
                phi=phi.astype(np.float32),
                band_p=np.ones((tile_n, tile_n, tile_n), dtype=np.float32),
                fg_mask=np.ones((tile_n, tile_n, tile_n), dtype=bool),
                step_zyx=(step, step, step),
                tile_id=t,
            )
        )
        truths.append((sigma, k))
    return tiles, truths, umb


@pytest.mark.parametrize("s_theta", [-1.0, 1.0])
def test_synthetic_360_ring_recovers_exact_signs_and_untwisted_potential(s_theta: float) -> None:
    rng = np.random.default_rng(7 if s_theta < 0 else 11)
    tiles, truths, umb = _make_ring_tiles(s_theta, rng)
    cfg = WSMSyncConfig(enable_octant_split=False)
    res = synchronize_wsm_tiles(tiles, umb, s_theta=s_theta, cfg=cfg)
    assert res.tiles and len(res.tiles) == len(tiles)
    assert np.array_equal(res.signs, np.array([s for s, _k in truths], dtype=np.int8))
    assert res.z2_stats["frustrated"] == 0
    assert res.offset_stats["edge_residual_abs_max"] < 1e-4
    # Untwisted potential is recovered to machine precision around the full 360 ring.
    lo = np.min([np.array(t.origin_zyx) for t in tiles], axis=0)
    hi = np.max([np.array(t.origin_zyx) + np.array(t.shape_zyx) * 4.0 for t in tiles], axis=0)
    shape = tuple(int(round(v / 4.0)) for v in (hi - lo))
    fused = fuse_untwisted_chunk(
        tiles, res.signs, res.offsets, umb, s_theta=s_theta,
        chunk_origin_zyx=tuple(lo), chunk_shape_zyx=shape, step_zyx=(4.0, 4.0, 4.0),
        cfg=WSMFusionConfig(taper_margin=4),
    )
    ang = np.linspace(-math.pi, math.pi, 96, endpoint=False)
    pts = np.stack([np.full_like(ang, 14.0), 50.0 + 400.0 * np.sin(ang), 50.0 + 400.0 * np.cos(ang)], axis=-1)
    w_total, u_tilde, theta = evaluate_fused_volume(fused, pts, umb, s_theta=s_theta)
    u_true = np.hypot(pts[:, 1] - 50.0, pts[:, 2] - 50.0) / 100.0
    resid = u_tilde - u_true
    resid -= np.median(resid)
    assert float(np.max(np.abs(resid))) < 1e-4
    # Total winding W = U + s_theta * theta / (2*pi) is single-valued and continuous across the cut.
    w_true = u_true + s_theta * theta / (2.0 * math.pi)
    w_err = w_total - w_true
    w_err -= np.median(w_err)
    assert float(np.max(np.abs(w_err))) < 1e-4


@pytest.mark.parametrize("s_theta", [-1.0, 1.0])
def test_audit_raw_tile_circulation_measures_s_theta(s_theta: float) -> None:
    rng = np.random.default_rng(7 if s_theta < 0 else 11)
    tiles, truths, umb = _make_ring_tiles(s_theta, rng)
    res = synchronize_wsm_tiles(tiles, umb, s_theta=s_theta, cfg=WSMSyncConfig(enable_octant_split=False))
    audit = audit_raw_tile_circulation(res.tiles, res.signs, umb, z_slice=14.0, radii=(400.0,), n_angles=48)
    assert audit["coverage_frac"] > 0.99
    assert abs(audit["median_circulation"] - s_theta) < 0.05


def test_rotated_umbilicus_and_tile_order_preserve_untwisted_potential() -> None:
    rng = np.random.default_rng(23)
    tiles, truths, umb = _make_ring_tiles(-1.0, rng, tilt=0.02)
    cfg = WSMSyncConfig(enable_octant_split=False)
    res_a = synchronize_wsm_tiles(tiles, umb, s_theta=-1.0, cfg=cfg)
    res_b = synchronize_wsm_tiles(list(reversed(tiles)), umb, s_theta=-1.0, cfg=cfg)
    assert np.array_equal(res_a.signs, res_b.signs[::-1])
    # Evaluate both reconstructions on physical points of one tile; compare up to gauge constant.
    base = tiles[1]
    origin = base.origin_zyx
    shape = (8, 8, 8)
    fa = fuse_untwisted_chunk(
        res_a.tiles, res_a.signs, res_a.offsets, umb, s_theta=-1.0,
        chunk_origin_zyx=origin, chunk_shape_zyx=shape, step_zyx=(8.0, 8.0, 8.0),
        cfg=WSMFusionConfig(taper_margin=2),
    )
    fb = fuse_untwisted_chunk(
        res_b.tiles[::-1], res_b.signs[::-1], res_b.offsets[::-1], umb, s_theta=-1.0,
        chunk_origin_zyx=origin, chunk_shape_zyx=shape, step_zyx=(8.0, 8.0, 8.0),
        cfg=WSMFusionConfig(taper_margin=2),
    )
    diff = fa["u_tilde"].astype(np.float64) - fb["u_tilde"].astype(np.float64)
    mask = (fa["weight"] > 0.5) & (fb["weight"] > 0.5)
    assert np.any(mask)
    d = diff[mask]
    assert float(np.max(np.abs(d - np.median(d)))) < 1e-4


# ---------------------------------------------------------------------------
# 5. Hodge Ground Node anchoring on disconnected islands
# ---------------------------------------------------------------------------


def test_hodge_ground_anchor_links_disconnected_islands() -> None:
    step = 4.0

    def umb(z):
        zz = np.atleast_1d(np.asarray(z, dtype=np.float64))
        return np.stack([np.full_like(zz, 50.0), np.full_like(zz, 50.0)], axis=-1)

    def mk(origin, shape, k, sigma):
        z = origin[0] + np.arange(shape[0]) * step
        y = origin[1] + np.arange(shape[1]) * step
        x = origin[2] + np.arange(shape[2]) * step
        Z, Y, X = np.meshgrid(z, y, x, indexing="ij")
        thl, _v, _ = lift_tile_angles(origin, shape, (step, step, step), umb, umb_exclude_radius=0.0)
        u = np.hypot(Y - 50.0, X - 50.0) / 100.0
        phi = sigma * (u + (-1.0) * thl / (2.0 * math.pi) + k)
        return WSMTileData(
            origin_zyx=origin, phi=phi.astype(np.float32),
            band_p=np.ones(shape, dtype=np.float32), fg_mask=np.ones(shape, dtype=bool),
            step_zyx=(step, step, step),
        )

    a1 = mk((0.0, 0.0, 300.0), (16, 16, 16), k=3.0, sigma=1.0)
    a2 = mk((0.0, 0.0, 340.0), (16, 16, 16), k=-2.0, sigma=-1.0)
    b1 = mk((0.0, 0.0, 900.0), (16, 16, 16), k=7.0, sigma=1.0)
    b2 = mk((0.0, 0.0, 940.0), (16, 16, 16), k=4.0, sigma=-1.0)
    cfg = WSMSyncConfig(enable_octant_split=False, taper_margin=2)
    res_unanchored = synchronize_wsm_tiles([a1, a2, b1, b2], umb, s_theta=-1.0, cfg=cfg)
    assert np.all(np.isfinite(res_unanchored.offsets))
    # Within island A, true offsets are c = -sigma*k (+gauge), so c(A2) - c(A1) = 2 - (-3) = 5.
    assert res_unanchored.offsets[1] - res_unanchored.offsets[0] == pytest.approx(5.0, abs=1e-3)
    # Island B is disconnected from A, so its relative gauge is arbitrary (no cross-island info).
    assert np.isfinite(res_unanchored.offsets[2]) and np.isfinite(res_unanchored.offsets[3])
    # True relative offsets up to a constant: c = -sigma*k (+gauge).
    # B1 - A1 relative = (-7) - (-3) = -4.0.
    assert res_unanchored.offsets[2] - res_unanchored.offsets[0] == pytest.approx(0.0, abs=1e-2)

    # Now provide a global WindingField ground anchor across both islands.
    origin = np.array([0.0, 0.0, 0.0])
    span = np.array([60.0, 1200.0, 1200.0])
    nz, ny, nx = 4, 48, 48
    z = origin[0] + (np.arange(nz) + 0.5) * (span[0] / nz)
    y = origin[1] + (np.arange(ny) + 0.5) * (span[1] / ny)
    x = origin[2] + (np.arange(nx) + 0.5) * (span[2] / nx)
    Z, Y, X = np.meshgrid(z, y, x, indexing="ij")
    u_ref = (np.hypot(Y - 50.0, X - 50.0) / 100.0).astype(np.float32)
    gf = WindingField(
        w_tilde=u_ref,
        origin_zyx=origin,
        span_zyx=span,
        s_theta=-1.0,
        curl_defect=np.zeros((2, 2, 2), dtype=np.float32),
        residual_defect=np.zeros((2, 2, 2), dtype=np.float32),
        coarse_origin_zyx=origin,
        coarse_spacing=30.0,
        metadata={},
    )
    res_anchored = synchronize_wsm_tiles([a1, a2, b1, b2], umb, s_theta=-1.0, global_field=gf, cfg=cfg)
    assert res_anchored.offset_stats["num_anchored"] == 4
    rel = float(res_anchored.offsets[2] - res_anchored.offsets[0])
    assert rel == pytest.approx(-4.0, abs=0.25)
    assert abs(rel - float(res_unanchored.offsets[2] - res_unanchored.offsets[0])) > 3.0


# ---------------------------------------------------------------------------
# 6. Corrupted overlap edge robustness
# ---------------------------------------------------------------------------


def test_huber_irls_is_robust_to_one_five_wrap_outlier() -> None:
    rng = np.random.default_rng(3)
    n = 20
    edge_u: list[int] = []
    edge_v: list[int] = []
    edge_w: list[float] = []
    for i in range(n):
        for j in range(i + 1, n):
            edge_u.append(i)
            edge_v.append(j)
            edge_w.append(float(rng.uniform(0.5, 1.5)))
    true_off = rng.uniform(-20.0, 20.0, size=n)
    delta = np.array([true_off[u] - true_off[v] for u, v in zip(edge_u, edge_v)])
    delta_bad = delta.copy()
    delta_bad[3] += 5.0
    anchor = np.full(n, np.nan)
    anchor[0] = true_off[0]
    c, edge_res, _a = solve_grounded_offsets(
        n, edge_u, edge_v, delta_bad, edge_w,
        anchor_vals=anchor, anchor_sigmas=np.full(n, 0.2),
        huber=0.15, iterations=20,
    )
    assert float(np.max(np.abs(c - true_off))) < 0.02
    # The single corrupted edge absorbs the outlier residual instead of corrupting the rest.
    assert abs(edge_res[3]) > 4.0


def test_weighted_huber_location_ignores_outliers_and_handles_empty() -> None:
    rng = np.random.default_rng(4)
    diff = rng.normal(loc=-2.5, scale=0.05, size=500)
    diff[:5] += 5.0
    w = np.ones_like(diff)
    assert weighted_huber_location(diff, w, beta=0.15) == pytest.approx(-2.5, abs=0.03)
    assert weighted_huber_location(np.array([]), np.array([])) == 0.0
    assert weighted_huber_location(np.array([np.nan]), np.array([1.0])) == 0.0


# ---------------------------------------------------------------------------
# 7. Faulty-tile octant splitting
# ---------------------------------------------------------------------------


def test_faulty_tile_octant_splitting_reduces_error_over_3x() -> None:
    rng = np.random.default_rng(7)
    tiles, truths, umb = _make_ring_tiles(-1.0, rng, fault_pos=32)
    base = tiles[1]
    step = 4.0
    z = base.origin_zyx[0] + np.arange(64) * step
    y = base.origin_zyx[1] + np.arange(64) * step
    x = base.origin_zyx[2] + np.arange(64) * step
    ZZ, YY, XX = np.meshgrid(z, y, x, indexing="ij")
    u_true = np.hypot(YY - 50.0, XX - 50.0) / 100.0
    xi = np.arange(64)[None, None, :]

    def _tile_err(split: bool) -> tuple[int, float]:
        cfg = WSMSyncConfig(
            enable_octant_split=split,
            split_residual_thresh=0.5,
            octant_overlap_vox=1,
            taper_margin=4,
        )
        res = synchronize_wsm_tiles(tiles, umb, s_theta=-1.0, cfg=cfg)
        sel = [i for i, t in enumerate(res.tiles) if t.tile_id == 1 or t.parent_id == 1]
        fused = fuse_untwisted_chunk(
            [res.tiles[i] for i in sel],
            res.signs[sel],
            res.offsets[sel],
            umb,
            s_theta=-1.0,
            chunk_origin_zyx=base.origin_zyx,
            chunk_shape_zyx=(64, 64, 64),
            step_zyx=(step, step, step),
            cfg=WSMFusionConfig(taper_margin=4),
        )
        w = fused["weight"].astype(np.float64)
        mask = w > 0.5
        err = fused["u_tilde"].astype(np.float64) - u_true
        ref = np.median(err[mask & (xi < 28)])
        e = err[mask] - ref
        return int(res.split_stats["n_split"]), float(np.sqrt(np.mean(e ** 2)))

    n_unsplit, err_unsplit = _tile_err(False)
    n_split, err_split = _tile_err(True)
    assert n_unsplit == 0
    assert n_split >= 1
    assert err_unsplit / max(err_split, 1e-9) > 3.0, (err_unsplit, err_split)


# ---------------------------------------------------------------------------
# 8. Screened Poisson seam polish
# ---------------------------------------------------------------------------


def test_screened_poisson_polish_reduces_seam_and_preserves_slope() -> None:
    nz, ny, nx = 3, 8, 128
    x = np.arange(nx, dtype=np.float64)
    ov = np.clip((x - 48.0) / 16.0, 0.0, 1.0) * np.clip((80.0 - x) / 16.0, 0.0, 1.0)
    u_blend = np.broadcast_to((x + 0.4 * ov)[None, None, :], (nz, ny, nx)).copy()
    valid = np.ones((nz, ny, nx), dtype=bool)
    grad = np.zeros((3, nz, ny, nx), dtype=np.float64)
    grad[2] = 1.0

    def seam(u: np.ndarray) -> np.ndarray:
        return np.abs(np.gradient(u, axis=2) - grad[2])

    polished = screened_poisson_polish_chunk(
        u_blend, grad, valid, screening_length_cells=8.0, n_cg_iters=250, tol=1e-8
    )
    before = float(np.sqrt(np.mean(seam(u_blend) ** 2)))
    after = float(np.sqrt(np.mean(seam(polished) ** 2)))
    assert after < 0.7 * before, (before, after)
    # Interior slopes preserve unit slope within 2%.
    slope_left = float(np.polyfit(np.arange(4, 40), polished[1, 4, 4:40], 1)[0])
    slope_right = float(np.polyfit(np.arange(88, 124), polished[1, 4, 88:124], 1)[0])
    assert abs(slope_left - 1.0) < 0.02
    assert abs(slope_right - 1.0) < 0.02
    # All-invalid mask is a clean no-op.
    out_empty = screened_poisson_polish_chunk(u_blend, grad, np.zeros_like(valid))
    assert np.array_equal(out_empty, u_blend)


# ---------------------------------------------------------------------------
# 9. Streaming Zarr vs in-memory parity
# ---------------------------------------------------------------------------


def test_stream_fused_to_zarr_matches_single_chunk(tmp_path: Path) -> None:
    zarr = pytest.importorskip("zarr")
    step = 4.0

    def umb(z):
        zz = np.atleast_1d(np.asarray(z, dtype=np.float64))
        return np.stack([np.full_like(zz, 50.0), np.full_like(zz, 50.0)], axis=-1)

    def mk(origin, shape, k, sigma):
        z = origin[0] + np.arange(shape[0]) * step
        y = origin[1] + np.arange(shape[1]) * step
        x = origin[2] + np.arange(shape[2]) * step
        Z, Y, X = np.meshgrid(z, y, x, indexing="ij")
        thl, _v, _ = lift_tile_angles(origin, shape, (step, step, step), umb, umb_exclude_radius=0.0)
        u = np.hypot(Y - 50.0, X - 50.0) / 100.0
        phi = sigma * (u + (-1.0) * thl / (2.0 * math.pi) + k)
        return WSMTileData(
            origin_zyx=origin, phi=phi.astype(np.float32),
            band_p=np.ones(shape, dtype=np.float32), fg_mask=np.ones(shape, dtype=bool),
            step_zyx=(step, step, step),
        )

    t1 = mk((0.0, 0.0, 300.0), (16, 16, 16), k=3.0, sigma=1.0)
    t2 = mk((0.0, 0.0, 340.0), (16, 16, 16), k=-2.0, sigma=-1.0)
    cfg = WSMSyncConfig(enable_octant_split=False, taper_margin=2)
    res = synchronize_wsm_tiles([t1, t2], umb, s_theta=-1.0, cfg=cfg)
    origin = (0.0, 280.0, 280.0)
    shape = (16, 17, 32)
    fused = fuse_untwisted_chunk(
        res.tiles, res.signs, res.offsets, umb, s_theta=-1.0,
        chunk_origin_zyx=origin, chunk_shape_zyx=shape, step_zyx=(step, step, step),
        cfg=WSMFusionConfig(taper_margin=2),
    )
    out_zarr = tmp_path / "fused.zarr"
    fcfg = WSMFusionConfig(taper_margin=2, chunk_shape=(6, 7, 10))
    stats = stream_fused_to_zarr(
        res.tiles, res.signs, res.offsets, umb, s_theta=-1.0,
        out_zarr_path=out_zarr, grid_origin_zyx=origin, grid_shape_zyx=shape,
        step_zyx=(step, step, step), cfg=fcfg,
    )
    assert stats["n_chunks"] > 1
    group = zarr.open_group(str(out_zarr), mode="r")
    assert float(group.attrs["s_theta"]) == -1.0
    u_zarr = group["u_tilde"][:]
    w_zarr = group["w_total"][:]
    assert u_zarr.shape == shape
    assert float(np.max(np.abs(u_zarr - fused["u_tilde"]))) < 1e-5
    assert float(np.max(np.abs(w_zarr - fused["w_total"]))) < 1e-5
    # Evaluate fused points against WindingField-like interface.
    pts = np.array([[10.0, 280.0, 320.0], [20.0, 300.0, 300.0]])
    w_total, u_tilde, theta = evaluate_fused_volume(fused, pts, umb, s_theta=-1.0)
    assert w_total.shape == (2,) and u_tilde.shape == (2,) and theta.shape == (2,)


# ---------------------------------------------------------------------------
# 10. Edge cases
# ---------------------------------------------------------------------------


def test_edge_cases_zero_gradient_invalid_mask_umbilicus_and_unit_invariance() -> None:
    step = 4.0

    def umb(z):
        zz = np.atleast_1d(np.asarray(z, dtype=np.float64))
        return np.stack([np.full_like(zz, 50.0), np.full_like(zz, 50.0)], axis=-1)

    # Constant-phase tile: zero gradient, no top-level sign alignment, finite output.
    const_tile = WSMTileData(
        origin_zyx=(0.0, 0.0, 300.0),
        phi=np.full((8, 16, 16), 2.0, dtype=np.float32),
        band_p=np.ones((8, 16, 16), dtype=np.float32),
        fg_mask=np.ones((8, 16, 16), dtype=bool),
        step_zyx=(step, step, step),
    )
    res_const = synchronize_wsm_tiles(
        [const_tile], umb, s_theta=-1.0, cfg=WSMSyncConfig(enable_octant_split=False, taper_margin=2)
    )
    assert res_const.signs.dtype == np.int8 and res_const.signs[0] in (-1, 1)
    assert np.all(np.isfinite(res_const.offsets))

    # Empty/invalid band mask: no overlap edges, clean fallback to zero offsets.
    fg_off = WSMTileData(
        origin_zyx=(0.0, 0.0, 300.0),
        phi=np.zeros((8, 16, 16), dtype=np.float32),
        band_p=np.zeros((8, 16, 16), dtype=np.float32),
        fg_mask=np.zeros((8, 16, 16), dtype=bool),
        step_zyx=(step, step, step),
    )
    fg_off2 = WSMTileData(
        origin_zyx=(0.0, 0.0, 340.0),
        phi=np.ones((8, 16, 16), dtype=np.float32),
        band_p=np.zeros((8, 16, 16), dtype=np.float32),
        fg_mask=np.zeros((8, 16, 16), dtype=bool),
        step_zyx=(step, step, step),
    )
    res_empty = synchronize_wsm_tiles(
        [fg_off, fg_off2], umb, s_theta=-1.0,
        cfg=WSMSyncConfig(enable_octant_split=False, taper_margin=2),
    )
    assert res_empty.offset_stats["num_edges"] == 0
    assert np.all(np.isfinite(res_empty.offsets))

    # Tile enclosing the umbilicus: crosses_umbilicus=True and angular valid mask excludes axis.
    theta_lifted, valid, crosses = lift_tile_angles(
        (0.0, 0.0, 0.0), (8, 32, 32), (step, step, step), umb, umb_exclude_radius=16.0
    )
    assert crosses is True
    assert bool(valid.min()) is False and bool(valid.max()) is True
    assert theta_lifted.shape == (8, 32, 32)

    # Physical unit invariance: step=2 (unit 2) vs step=8 (unit 8) on identical off-axis physical spiral.
    def make_scaled_tile(scale: float):
        s = 2.0 * scale  # physical spacing
        n = 33
        cx_p, cy_p = 300.0, 300.0
        origin = (0.0, cy_p - 16.0 * s, cx_p - 16.0 * s)
        thl, _v, _ = lift_tile_angles(origin, (n, n, n), (s, s, s), umb, umb_exclude_radius=32.0)
        z = origin[0] + np.arange(n) * s
        y = origin[1] + np.arange(n) * s
        x = origin[2] + np.arange(n) * s
        Z, Y, X = np.meshgrid(z, y, x, indexing="ij")
        r = np.hypot(Y - 50.0, X - 50.0)
        phi = r / 100.0 + (-1.0) * thl / (2.0 * math.pi)
        return WSMTileData(
            origin_zyx=origin, phi=phi.astype(np.float32),
            band_p=np.ones((n, n, n), dtype=np.float32), fg_mask=np.ones((n, n, n), dtype=bool),
            step_zyx=(s, s, s),
        )

    t_lo = make_scaled_tile(1.0)   # step 2
    t_hi = make_scaled_tile(4.0)   # step 8
    f_lo = fuse_untwisted_chunk(
        [t_lo], [1], [0.0], umb, s_theta=-1.0,
        chunk_origin_zyx=t_lo.origin_zyx, chunk_shape_zyx=(33, 33, 33), step_zyx=(2.0, 2.0, 2.0),
        cfg=WSMFusionConfig(taper_margin=2),
    )
    f_hi = fuse_untwisted_chunk(
        [t_hi], [1], [0.0], umb, s_theta=-1.0,
        chunk_origin_zyx=t_hi.origin_zyx, chunk_shape_zyx=(33, 33, 33), step_zyx=(8.0, 8.0, 8.0),
        cfg=WSMFusionConfig(taper_margin=2),
    )
    # Sample the same physical grid points present in both lattices (multiples of 8 from center).
    xs = 300.0 + np.arange(-1, 2) * 16.0
    pts = np.stack([np.full_like(xs, 24.0), np.full_like(xs, 300.0), xs], axis=-1)
    w_lo, u_lo, _ = evaluate_fused_volume(f_lo, pts, umb, s_theta=-1.0)
    w_hi, u_hi, _ = evaluate_fused_volume(f_hi, pts, umb, s_theta=-1.0)
    # On shared lattice points both physical-unit reconstructions agree to float32 precision.
    assert float(np.max(np.abs(u_lo - u_hi))) < 1e-3
    u_true = np.hypot(pts[:, 1] - 50.0, pts[:, 2] - 50.0) / 100.0
    assert float(np.max(np.abs((u_lo - u_true) - np.median(u_lo - u_true)))) < 1e-3
    assert np.all(np.isfinite(w_lo)) and np.all(np.isfinite(w_hi))


def test_screened_poisson_preserves_slope_at_nonunit_physical_steps() -> None:
    """Physical gradient units must multiply by step_zyx in screened Poisson CG (step=2 and step=8)."""
    for step_val in (2.0, 8.0):
        step = (step_val, step_val, step_val)
        shape = (12, 16, 16)
        z = np.arange(shape[0], dtype=np.float64) * step_val
        y = np.arange(shape[1], dtype=np.float64) * step_val
        x = np.arange(shape[2], dtype=np.float64) * step_val
        ZZ, YY, XX = np.meshgrid(z, y, x, indexing="ij")
        u_true = 0.01 * ZZ + 0.05 * YY + 0.08 * XX + 3.0
        g_true = np.stack(
            [np.full(shape, 0.01), np.full(shape, 0.05), np.full(shape, 0.08)],
            axis=0,
        )
        valid = np.ones(shape, dtype=bool)
        # 1. Exact linear field must be a fixed point (zero gradient shrinkage at step=2 and step=8!)
        pol_exact = screened_poisson_polish_chunk(
            u_true, g_true, valid, step_zyx=step, screening_length_cells=8.0, n_cg_iters=120, tol=1e-8
        )
        gx_exact = np.gradient(pol_exact, step_val, axis=2)[2:-2, 2:-2, 2:-2]
        assert np.max(np.abs(gx_exact - 0.08)) < 1e-5
        # 2. A +0.3 wrap seam step must be strongly smoothed while preserving global gradient within 8%
        u_pert = u_true.copy()
        u_pert[:, :, 8:] += 0.3
        pol = screened_poisson_polish_chunk(
            u_pert, g_true, valid, step_zyx=step, screening_length_cells=8.0, n_cg_iters=120, tol=1e-7
        )
        jump_before = float(np.median(u_pert[:, :, 8] - u_pert[:, :, 7])) - 0.08 * step_val
        jump_after = float(np.median(pol[:, :, 8] - pol[:, :, 7])) - 0.08 * step_val
        assert abs(jump_after) < 0.35 * abs(jump_before)
        gx_pol = np.gradient(pol, step_val, axis=2)[2:-2, 2:-2, 2:-2]
        assert abs(float(np.median(gx_pol)) - 0.08) / 0.08 < 0.08


def test_octant_split_ignores_unmasked_air_background_noise() -> None:
    """Garbage phase in fg_mask=False background must never trigger spurious octant splitting."""
    rng = np.random.default_rng(99)
    tiles, _truths, umb = _make_ring_tiles(-1.0, rng, fault_pos=None)
    air_mask = np.zeros(tiles[0].shape_zyx, dtype=bool)
    air_mask[:, :8, :] = True
    tiles[0].fg_mask = ~air_mask
    tiles[0].phi = tiles[0].phi.copy()
    tiles[0].phi[air_mask] = 50.0
    cfg = WSMSyncConfig(enable_octant_split=True, split_residual_thresh=0.5, taper_margin=4)
    res = synchronize_wsm_tiles(tiles, umb, s_theta=-1.0, cfg=cfg)
    assert int(res.split_stats["n_split"]) == 0


def test_real_wsm_stride80_shape96_margin8_has_live_overlap_edges() -> None:
    """Regression: exact WSM v3 96^3 stride-80 (16-vox overlap) with margin=8 MUST have live edges."""
    taper = raised_cosine_taper_3d((96, 96, 96), margin=8)
    ov_prod = taper[:, :, 80:96] * taper[:, :, 0:16]
    assert float(np.sum(ov_prod)) > 10000.0
    assert float(np.min(ov_prod)) > 0.0

    umb = lambda z: np.column_stack([np.full(len(z), 0.0), np.full(len(z), 0.0)])
    # Two adjacent 96x96x96 tiles at stride 80 (step=2 => physical stride 160, overlap 16 vox)
    tiles = []
    for k, ox in enumerate((400.0, 560.0)):
        shape = (16, 16, 96)
        z = 100.0 + np.arange(shape[0]) * 2.0
        y = 400.0 + np.arange(shape[1]) * 2.0
        x = ox + np.arange(shape[2]) * 2.0
        Z, Y, X = np.meshgrid(z, y, x, indexing="ij")
        r = np.hypot(Y, X)
        th = np.arctan2(Y, X)
        w_true = r / 30.0 - th / (2.0 * np.pi)
        shift = 3.7 if k == 1 else -1.2
        sign = -1 if k == 1 else 1
        phi = (sign * (w_true + shift)).astype(np.float32)
        tiles.append(
            WSMTileData(
                origin_zyx=(100.0, 400.0, ox),
                phi=phi,
                band_p=np.full(shape, 0.9, dtype=np.float32),
                fg_mask=np.ones(shape, dtype=bool),
                step_zyx=(2.0, 2.0, 2.0),
                tile_id=k,
            )
        )
    res = synchronize_wsm_tiles(tiles, umb, s_theta=-1.0, cfg=WSMSyncConfig(taper_margin=8, enable_octant_split=False))
    assert res.offset_stats["num_edges"] == 1
    assert int(res.signs[0]) == 1 and int(res.signs[1]) == -1
    assert abs((res.offsets[1] - res.offsets[0]) - (-3.7 - 1.2)) < 1e-3


def test_z2_component_ground_majority_beats_single_noisy_tile() -> None:
    """One adversarial noisy tile with max ground weight must NOT flip a tile-connected component."""
    from vesuvius_windsync.wsm_sync import _solve_z2_from_edges

    # 8 tiles (nodes 1..8) strongly connected with positive pairwise edges (weight=10000)
    edges = [(i, i + 1, 1, 10000.0) for i in range(1, 8)]
    # 7 tiles vote +1 to ground (weight=0.45 each, total 3.15); 1 noisy tile votes -1 (weight=0.49)
    for i in range(1, 8):
        edges.append((0, i, 1, 0.45))
    edges.append((0, 8, -1, 0.49))
    signs, _stats = _solve_z2_from_edges(9, edges)
    assert np.all(signs[1:] == 1)


def test_theta_ref_consistency_straddling_pi_ray() -> None:
    """Sync and fusion must share identical full-grid theta_ref even on tiles straddling theta=+-pi."""
    umb = lambda z: np.column_stack([np.full(len(z), 93.5), np.full(len(z), 0.0)])
    # Exact failing geometry from frontier-gate: 96^3 tile, step=2, origin=(0,0,-400), umb=(93.5, 0)
    # Full grid y in [0..190] has mean dy=+1.5 (near +pi); 4x subgrid y in [0..188] had mean dy=-1.5 (near -pi)!
    shape_straddle = (8, 96, 96)
    origin_a = (0.0, 0.0, -400.0)
    origin_b = (0.0, 160.0, -400.0)  # overlapping neighbor strictly in dy > 0

    def _make_tile(orig, shape, shift, tid):
        z = orig[0] + np.arange(shape[0]) * 2.0
        y = orig[1] + np.arange(shape[1]) * 2.0
        x = orig[2] + np.arange(shape[2]) * 2.0
        Z, Y, X = np.meshgrid(z, y, x, indexing="ij")
        r = np.hypot(Y - 93.5, X)
        thl, _v, _c = lift_tile_angles(orig, shape, (2.0, 2.0, 2.0), umb, umb_exclude_radius=32.0)
        phi = (r / 40.0 + (-1.0) * thl / (2.0 * math.pi) + shift).astype(np.float32)
        return WSMTileData(orig, phi, np.ones(shape, dtype=np.float32), np.ones(shape, dtype=bool), (2.0, 2.0, 2.0), tid)

    t_a = _make_tile(origin_a, shape_straddle, 2.5, 0)
    t_b = _make_tile(origin_b, (8, 32, 96), -1.3, 1)
    sync = synchronize_wsm_tiles([t_a, t_b], umb, s_theta=-1.0, cfg=WSMSyncConfig(taper_margin=8, enable_octant_split=False))
    assert sync.theta_refs is not None and len(sync.theta_refs) == 2

    # Fuse BOTH with explicit theta_refs AND with default (None) -> must agree to <1e-3 with ZERO 1-wrap jump!
    for trefs in (sync.theta_refs, None):
        fused = fuse_untwisted_chunk(
            sync.tiles, sync.signs, sync.offsets, umb,
            s_theta=-1.0, chunk_origin_zyx=(0.0, 0.0, -400.0), chunk_shape_zyx=(8, 112, 96),
            step_zyx=(2.0, 2.0, 2.0), cfg=WSMFusionConfig(taper_margin=8), theta_refs=trefs,
        )
        # Compare fused u_tilde against smooth truth r/40 across y=[10..108] spanning BOTH tiles & theta=+-pi!
        ys = np.arange(10, 108) * 2.0
        pts = np.stack([np.full_like(ys, 6.0), ys, np.full_like(ys, -300.0)], axis=-1)
        _w, u_est, _th = evaluate_fused_volume(fused, pts, umb, s_theta=-1.0)
        u_true = np.hypot(ys - 93.5, -300.0) / 40.0
        err = u_est - u_true
        assert float(np.max(np.abs(err - np.median(err)))) < 1e-2


def test_umbilicus_crossing_tile_excluded_from_sync_and_fusion() -> None:
    """A tile enclosing the umbilicus must not leak a 2*pi lifted-angle cut into sync or fusion."""
    umb = lambda z: np.column_stack([np.full(len(z), 50.0), np.full(len(z), 50.0)])
    # Tile enclosing umbilicus (y, x in [0, 100]) with constant phi and s_theta=+1.0
    t_umb = WSMTileData(
        origin_zyx=(0.0, 0.0, 0.0),
        phi=np.full((8, 26, 26), 5.0, dtype=np.float32),
        band_p=np.ones((8, 26, 26), dtype=np.float32),
        fg_mask=np.ones((8, 26, 26), dtype=bool),
        step_zyx=(4.0, 4.0, 4.0),
        tile_id=0,
    )
    sync = synchronize_wsm_tiles([t_umb], umb, s_theta=+1.0, cfg=WSMSyncConfig(umb_exclude_radius=16.0, enable_octant_split=False))
    assert sync.offset_stats["n_umbilicus_excluded"] == 1
    assert sync.offset_stats["num_edges"] == 0

    # Without fallback, umbilicus-crossing tile contributes zero weight (no 1-wrap branch cut enters u_tilde!)
    fused = fuse_untwisted_chunk(
        [t_umb], [1], [0.0], umb, s_theta=+1.0,
        chunk_origin_zyx=(0.0, 0.0, 0.0), chunk_shape_zyx=(8, 26, 26), step_zyx=(4.0, 4.0, 4.0),
        cfg=WSMFusionConfig(umb_exclude_radius=16.0, exclude_umbilicus_crossing=True, global_fallback_weight=0.0),
    )
    assert float(np.max(fused["weight"])) == 0.0
    assert float(np.max(fused["seam_grad_mag"])) == 0.0


def test_global_fallback_vertex_centered_alignment_and_gradient() -> None:
    """_global_field_arrays must match WindingField's vertex-centered grid & contribute eta*grad(ug) to gnum."""
    from vesuvius_windsync.field import WindingField

    umb = lambda z: np.column_stack([np.full(len(z), -500.0), np.full(len(z), -500.0)])
    # Exact failing geometry: origin=(0,0,0), span=(24,24,24), shape=(3,3,3) -> nodes at 0, 12, 24!
    coords = np.linspace(0.0, 24.0, 3)
    Z, Y, X = np.meshgrid(coords, coords, coords, indexing="ij")
    w_tilde = (0.15 * X + 0.07 * Y + 2.0).astype(np.float64)
    gf = WindingField(
        w_tilde=w_tilde,
        origin_zyx=np.array([0.0, 0.0, 0.0]),
        span_zyx=np.array([24.0, 24.0, 24.0]),
        curl_defect=np.zeros((2, 2, 2), dtype=np.float32),
        residual_defect=np.zeros((2, 2, 2), dtype=np.float32),
        coarse_origin_zyx=np.array([0.0, 0.0, 0.0]),
        coarse_spacing=12.0,
        s_theta=0.0,
    )

    # 1) Fallback-only chunk (0 tiles): exact value at origin (0,0,0), interior, and corner (24,24,24),
    #    ZERO outer-half-cell NaN, and near-zero seam_grad_mag both with & without Poisson!
    for use_p in (False, True):
        fused = fuse_untwisted_chunk(
            [], [], [], umb, s_theta=0.0,
            chunk_origin_zyx=(0.0, 0.0, 0.0), chunk_shape_zyx=(13, 13, 13), step_zyx=(2.0, 2.0, 2.0),
            global_field=gf,
            cfg=WSMFusionConfig(global_fallback_weight=1e-2, enable_screened_poisson=use_p, halo_cells=0),
        )
        assert float(np.min(fused["weight"])) > 0.0
        # Check exact values at origin (0,0,0), midpoint (12,12,12), and corner (24,24,24)
        assert abs(float(fused["u_tilde"][0, 0, 0]) - 2.0) < 1e-4
        assert abs(float(fused["u_tilde"][6, 6, 6]) - (0.15 * 12.0 + 0.07 * 12.0 + 2.0)) < 1e-4
        assert abs(float(fused["u_tilde"][12, 12, 12]) - (0.15 * 24.0 + 0.07 * 24.0 + 2.0)) < 1e-4
        assert float(np.max(fused["seam_grad_mag"])) < 1e-4

    # 2) Partial-coverage chunk: tile covers left half only, global fallback fills right half seamlessly!
    z_t = np.arange(13) * 2.0
    y_t = np.arange(13) * 2.0
    x_t = np.arange(7) * 2.0
    Zt, Yt, Xt = np.meshgrid(z_t, y_t, x_t, indexing="ij")
    tile = WSMTileData(
        origin_zyx=(0.0, 0.0, 0.0),
        phi=(0.15 * Xt + 0.07 * Yt + 2.0).astype(np.float32),
        band_p=np.ones((13, 13, 7), dtype=np.float32),
        fg_mask=np.ones((13, 13, 7), dtype=bool),
        step_zyx=(2.0, 2.0, 2.0),
    )
    fused_part = fuse_untwisted_chunk(
        [tile], [1], [0.0], umb, s_theta=0.0,
        chunk_origin_zyx=(0.0, 0.0, 0.0), chunk_shape_zyx=(13, 13, 13), step_zyx=(2.0, 2.0, 2.0),
        global_field=gf,
        cfg=WSMFusionConfig(taper_margin=2, global_fallback_weight=1e-2, enable_screened_poisson=True, halo_cells=0),
    )
    assert float(np.max(fused_part["seam_grad_mag"])) < 1e-3


def test_masked_seam_grad_ignores_uncovered_air_boundary_and_halo0_poisson() -> None:
    """Covered-to-air boundaries must not inject huge seam_grad_mag spikes, and halo_cells=0 must still run Poisson."""
    umb = lambda z: np.column_stack([np.full(len(z), -500.0), np.full(len(z), -500.0)])
    shape = (8, 12, 12)
    z = 4.0 + np.arange(shape[0]) * 2.0
    y = 4.0 + np.arange(shape[1]) * 2.0
    x = 4.0 + np.arange(shape[2]) * 2.0
    Z, Y, X = np.meshgrid(z, y, x, indexing="ij")
    # High-offset smooth field (~30 wraps) surrounded by uncovered air (weight=0) inside larger chunk!
    tile = WSMTileData(
        origin_zyx=(4.0, 4.0, 4.0),
        phi=(30.0 + 0.05 * X).astype(np.float32),
        band_p=np.ones(shape, dtype=np.float32),
        fg_mask=np.ones(shape, dtype=bool),
        step_zyx=(2.0, 2.0, 2.0),
    )
    for use_p in (False, True):
        fused = fuse_untwisted_chunk(
            [tile], [1], [0.0], umb, s_theta=0.0,
            chunk_origin_zyx=(0.0, 0.0, 0.0), chunk_shape_zyx=(12, 16, 16), step_zyx=(2.0, 2.0, 2.0),
            cfg=WSMFusionConfig(taper_margin=2, global_fallback_weight=0.0, enable_screened_poisson=use_p, halo_cells=0),
        )
        # Without masking, 30.0 -> 0.0 air jump produced seam_grad ~ 15.0; masked seam must be < 1e-3!
        assert float(np.max(fused["seam_grad_mag"])) < 1e-3

    # Verify enable_screened_poisson=True with halo_cells=0 actually runs Poisson and reduces a real step seam!
    t_left = WSMTileData((0.0, 0.0, 0.0), (0.05 * np.broadcast_to(np.arange(16) * 2.0, (6, 8, 16))).astype(np.float32),
                         np.ones((6, 8, 16), dtype=np.float32), np.ones((6, 8, 16), dtype=bool), (2.0, 2.0, 2.0), 0)
    t_right = WSMTileData((0.0, 0.0, 20.0), (0.05 * np.broadcast_to(20.0 + np.arange(16) * 2.0, (6, 8, 16)) + 0.6).astype(np.float32),
                          np.ones((6, 8, 16), dtype=np.float32), np.ones((6, 8, 16), dtype=bool), (2.0, 2.0, 2.0), 1)
    f_raw = fuse_untwisted_chunk(
        [t_left, t_right], [1, 1], [0.0, 0.0], umb, s_theta=0.0,
        chunk_origin_zyx=(0.0, 0.0, 0.0), chunk_shape_zyx=(6, 8, 26), step_zyx=(2.0, 2.0, 2.0),
        cfg=WSMFusionConfig(taper_margin=4, global_fallback_weight=0.0, enable_screened_poisson=False),
    )
    f_pol = fuse_untwisted_chunk(
        [t_left, t_right], [1, 1], [0.0, 0.0], umb, s_theta=0.0,
        chunk_origin_zyx=(0.0, 0.0, 0.0), chunk_shape_zyx=(6, 8, 26), step_zyx=(2.0, 2.0, 2.0),
        cfg=WSMFusionConfig(taper_margin=4, global_fallback_weight=0.0, enable_screened_poisson=True, halo_cells=0),
    )
    assert float(np.mean(f_pol["seam_grad_mag"])) < 0.7 * float(np.mean(f_raw["seam_grad_mag"]))


def test_single_plane_touching_tiles_do_not_crash_z2_gradient() -> None:
    """Two tiles sharing only a 1-voxel plane (stride=N-1) must never raise ValueError in np.gradient."""
    umb = lambda z: np.column_stack([np.full(len(z), -500.0), np.full(len(z), -500.0)])
    sh = (8, 8, 16)
    x0 = np.broadcast_to(np.arange(16) * 2.0, sh)
    t0 = WSMTileData((0.0, 0.0, 0.0), (0.1 * x0).astype(np.float32), np.ones(sh, dtype=np.float32), np.ones(sh, dtype=bool), (2.0, 2.0, 2.0), 0)
    # Stride = 15 voxels (30.0 physical) -> shares exactly 1 plane along x!
    t1 = WSMTileData((0.0, 0.0, 30.0), (0.1 * (30.0 + x0)).astype(np.float32), np.ones(sh, dtype=np.float32), np.ones(sh, dtype=bool), (2.0, 2.0, 2.0), 1)
    res = synchronize_wsm_tiles([t0, t1], umb, s_theta=0.0, cfg=WSMSyncConfig(taper_margin=2, enable_octant_split=False))
    assert np.all(np.isfinite(res.offsets))
    # Also test estimate_tile_signs directly with a 1-voxel overlap list
    from vesuvius_windsync import estimate_tile_signs
    ov1 = build_overlap_graph([t0, t1], min_overlap_vox=1)
    assert len(ov1) == 1
    signs, _st = estimate_tile_signs([t0, t1], ov1, umbilicus_fn=umb, cfg=WSMSyncConfig(taper_margin=2))
    assert signs.shape == (2,)


def test_overlap_slices_rejects_mismatched_step_and_subvoxel_origin() -> None:
    """_overlap_slices / build_overlap_graph must reject mismatched steps or half-voxel shifted grids."""
    sh = (8, 8, 8)
    ones_f = np.ones(sh, dtype=np.float32)
    ones_b = np.ones(sh, dtype=bool)
    t_base = WSMTileData((0.0, 0.0, 0.0), ones_f, ones_f, ones_b, (1.0, 1.0, 1.0), 0)
    t_half = WSMTileData((0.0, 0.0, 0.5), ones_f, ones_f, ones_b, (1.0, 1.0, 1.0), 1)
    t_step2 = WSMTileData((0.0, 0.0, 0.0), ones_f, ones_f, ones_b, (2.0, 2.0, 2.0), 2)
    t_aligned = WSMTileData((0.0, 0.0, 4.0), ones_f, ones_f, ones_b, (1.0, 1.0, 1.0), 3)

    assert build_overlap_graph([t_base, t_half], min_overlap_vox=2) == []
    assert build_overlap_graph([t_base, t_step2], min_overlap_vox=2) == []
    ov_ok = build_overlap_graph([t_base, t_aligned], min_overlap_vox=2)
    assert len(ov_ok) == 1


def test_estimate_tile_signs_excludes_umbilicus_crossing_tiles() -> None:
    """Umbilicus-crossing tiles must not inject ground edges into estimate_tile_signs."""
    from vesuvius_windsync import estimate_tile_signs

    umb = lambda z: np.column_stack([np.full(len(z), 50.0), np.full(len(z), 50.0)])
    sh = (8, 26, 26)
    z = np.arange(sh[0], dtype=np.float32) * 4.0
    y = np.arange(sh[1], dtype=np.float32) * 4.0
    x = np.arange(sh[2], dtype=np.float32) * 4.0
    _Z, Y, X = np.meshgrid(z, y, x, indexing="ij")
    # Encloses umbilicus at (50, 50) with radial slope (would produce a strong ground edge if not excluded)
    r_umb = np.hypot(Y - 50.0, X - 50.0).astype(np.float32)
    t_umb = WSMTileData((0.0, 0.0, 0.0), r_umb, np.ones(sh, dtype=np.float32), np.ones(sh, dtype=bool), (4.0, 4.0, 4.0), 0)

    # Far tile away from umbilicus (x in [200, 300]) should produce 1 ground edge
    x_far = 200.0 + x
    _Zf, Yf, Xf = np.meshgrid(z, y, x_far, indexing="ij")
    r_far = np.hypot(Yf - 50.0, Xf - 50.0).astype(np.float32)
    t_far = WSMTileData((0.0, 0.0, 200.0), r_far, np.ones(sh, dtype=np.float32), np.ones(sh, dtype=bool), (4.0, 4.0, 4.0), 1)

    _s_only_umb, st_umb = estimate_tile_signs([t_umb], [], umbilicus_fn=umb, cfg=WSMSyncConfig(umb_exclude_radius=16.0))
    assert st_umb["ground_edges"] == 0

    s_both, st_both = estimate_tile_signs([t_umb, t_far], [], umbilicus_fn=umb, cfg=WSMSyncConfig(umb_exclude_radius=16.0))
    assert st_both["ground_edges"] == 1
    assert int(s_both[1]) == 1


def test_global_field_arrays_zslab_matches_direct_interp() -> None:
    """Z-slabbed _global_field_arrays must match direct WindingField._get_w_interp() bit-identically."""
    from vesuvius_windsync.field import WindingField
    from vesuvius_windsync.wsm_fusion import _global_field_arrays

    coords = np.linspace(0.0, 32.0, 5)
    Z, Y, X = np.meshgrid(coords, coords, coords, indexing="ij")
    w_tilde = (0.2 * Z + 0.15 * Y - 0.1 * X + 3.5).astype(np.float64)
    gf = WindingField(
        w_tilde=w_tilde,
        origin_zyx=np.array([0.0, 0.0, 0.0]),
        span_zyx=np.array([32.0, 32.0, 32.0]),
        curl_defect=np.zeros((4, 4, 4), dtype=np.float32),
        residual_defect=np.zeros((4, 4, 4), dtype=np.float32),
        coarse_origin_zyx=np.array([0.0, 0.0, 0.0]),
        coarse_spacing=8.0,
        s_theta=0.0,
    )
    origin = np.array([0.0, 0.0, 0.0])
    shape = (17, 9, 9)
    step = np.array([2.0, 4.0, 4.0])
    arr_slab = _global_field_arrays(gf, origin, shape, step, z_slab=4)
    z = origin[0] + np.arange(shape[0], dtype=np.float64) * step[0]
    y = origin[1] + np.arange(shape[1], dtype=np.float64) * step[1]
    x = origin[2] + np.arange(shape[2], dtype=np.float64) * step[2]
    zg, yg, xg = np.meshgrid(z, y, x, indexing="ij")
    pts = np.stack([zg.ravel(), yg.ravel(), xg.ravel()], axis=-1)
    direct = np.asarray(gf._get_w_interp()(pts), dtype=np.float32).reshape(shape)
    assert arr_slab is not None
    assert np.array_equal(arr_slab, direct)



