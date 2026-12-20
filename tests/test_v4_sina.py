"""Unit tests for vesuvius-windsync v4.0: SINA, rank-conditioned Aniso-CG, Hodge CT auto-chirality.

All fixtures are synthetic and small so the whole file stays within a few seconds, and every
solver call uses an explicit (short) refinement schedule rather than production defaults.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import scipy.ndimage
import torch

from vesuvius_windsync import (
    AnisoV4Config,
    FieldConfig,
    WindingStoreData,
    cli,
    compute_structure_tensor_cell_centers,
    estimate_hodge_chirality_with_st,
    measure_ray_collinearity,
    save_winding_store,
    separable_gauss3d,
    solve_winding_field,
    solve_winding_field_v4,
)
from vesuvius_windsync.field import _extract_ray_intervals

_CTR_Y = 150.0
_CTR_X = 150.0
_ASPECT = 1.6  # crushed ellipse: sheets are 1.6x wider along y than x
_D_SHEET = 9.0
_RAY_R0 = 40.0
_RAY_R1 = 88.0


def _umb_flat(z: np.ndarray | float) -> np.ndarray:
    zz = np.atleast_1d(np.asarray(z, dtype=np.float64))
    return np.tile(np.array([_CTR_Y, _CTR_X], dtype=np.float64), (len(zz), 1))


def _elliptic_radius(pts_zyx: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts_zyx, dtype=np.float64)
    return np.hypot((pts[:, 1] - _CTR_Y) / _ASPECT, pts[:, 2] - _CTR_X)


def _w_true(pts_zyx: np.ndarray, s_theta: float) -> np.ndarray:
    pts = np.asarray(pts_zyx, dtype=np.float64)
    th = np.arctan2(pts[:, 1] - _CTR_Y, pts[:, 2] - _CTR_X)
    return _elliptic_radius(pts) / _D_SHEET + s_theta * (th / (2.0 * np.pi))


def _sheet_normals(pts_zyx: np.ndarray, s_theta: float = -1.0) -> np.ndarray:
    """Analytical sheet normals of the elliptical spiral scroll.

    Sheets are iso-surfaces of ``W = rho / _D_SHEET + s_theta * theta / (2 pi)``, so their normal is

        ``grad(W) = grad(rho) / _D_SHEET + s_theta * [0, dx, -dy] / (2 pi r^2)``

    normalized to unit length.  The azimuthal term is what makes an ellipse chiral: without it a
    purely elliptic ``grad(rho)`` carries zero circulation (``c_harm = 0``).
    """

    pts = np.asarray(pts_zyx, dtype=np.float64)
    dy_c = pts[:, 1] - _CTR_Y
    dx_c = pts[:, 2] - _CTR_X
    rho = np.maximum(_elliptic_radius(pts), 1e-6)
    n = np.stack(
        [
            np.zeros_like(dy_c),
            dy_c / (_ASPECT * _ASPECT * rho * _D_SHEET),
            dx_c / (rho * _D_SHEET),
        ],
        axis=-1,
    )
    r2 = np.maximum(dx_c * dx_c + dy_c * dy_c, 200.0)
    n[:, 1] += float(s_theta) * dx_c / (2.0 * np.pi * r2)
    n[:, 2] -= float(s_theta) * dy_c / (2.0 * np.pi * r2)
    norm = np.linalg.norm(n, axis=-1, keepdims=True)
    return np.where(norm > 1e-12, n / np.maximum(norm, 1e-12), np.array([0.0, 0.0, 1.0]))


def _make_store(rays: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]) -> WindingStoreData:
    """Build a store from ``(origin, step, t, levels)`` tuples."""

    origins = np.stack([r[0] for r in rays]).astype(np.float32)
    steps = np.stack([r[1] for r in rays]).astype(np.float32)
    ts = np.concatenate([r[2] for r in rays]).astype(np.float32)
    levels = np.concatenate([r[3] for r in rays]).astype(np.int16)
    offsets = np.concatenate([[0], np.cumsum([len(r[2]) for r in rays], dtype=np.int64)])
    return WindingStoreData(
        origin=origins,
        step=steps,
        seed_winding=np.zeros(len(rays), dtype=np.int16),
        crossing_t=ts,
        crossing_level=levels,
        offsets=offsets,
        shard_ray_counts=[len(rays)],
        shard_names=["shard_0"],
    )


def _elliptical_radial_store(
    *,
    s_theta: float = -1.0,
    n_z: int = 3,
    n_ang: int = 32,
    z_center: float = 100.0,
    z_half: float = 4.0,
    seed: int = 5,
) -> WindingStoreData:
    """Radial-only rays through a crushed elliptical spiral scroll (rank-1 bundle)."""

    rng = np.random.default_rng(seed)
    t_dense = np.linspace(0.0, _RAY_R1 - _RAY_R0, 500)
    rays = []
    for z in np.linspace(z_center - z_half, z_center + z_half, n_z):
        for ang in np.linspace(-np.pi + 0.04, np.pi - 0.04, n_ang, endpoint=False):
            dir_yx = np.array([np.sin(ang), np.cos(ang)], dtype=np.float64)
            step = np.array([0.0, dir_yx[0], dir_yx[1]], dtype=np.float64)
            origin = np.array([
                z + rng.normal(0.0, 0.05),
                _CTR_Y + _RAY_R0 * dir_yx[0] + rng.normal(0.0, 0.1),
                _CTR_X + _RAY_R0 * dir_yx[1] + rng.normal(0.0, 0.1),
            ])
            pts = origin[None, :] + t_dense[:, None] * step[None, :]
            w = _w_true(pts, s_theta)
            if not np.all(np.diff(w) > 0.0):
                continue
            targets = np.arange(int(np.ceil(w.min())), int(np.floor(w.max())) + 1, dtype=np.float64)
            if len(targets) < 3:
                continue
            t_cross = np.interp(targets, w, t_dense)
            rays.append((origin, step, t_cross, np.arange(len(t_cross), dtype=np.int16)))
    assert len(rays) >= 12
    return _make_store(rays)


def _st_grid(
    nrm_fn,
    coh_fn,
    *,
    spacing: float = 8.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build analytical structure-tensor arrays on a cubic cell-centre grid around the scroll."""

    origin = np.array([100.0 - 6.0, _CTR_Y - _RAY_R1, _CTR_X - _RAY_R1], dtype=np.float64)
    span = np.array([12.0, 2.0 * _RAY_R1, 2.0 * _RAY_R1], dtype=np.float64)
    grid = tuple(max(int(round(s / spacing)), 3) + 1 for s in span)
    axes = [origin[a] + (np.arange(grid[a]) + 0.5) * (span[a] / grid[a]) for a in range(3)]
    Zg, Yg, Xg = np.meshgrid(*axes, indexing="ij")
    pts = np.stack([Zg.ravel(), Yg.ravel(), Xg.ravel()], axis=-1)
    nrm = nrm_fn(pts).reshape(grid + (3,)).astype(np.float32)
    coh = coh_fn(pts).reshape(grid).astype(np.float32)
    return nrm, coh, origin, span


def _sheet_coherence(pts_zyx: np.ndarray) -> np.ndarray:
    rho = _elliptic_radius(pts_zyx)
    return np.clip((rho - _RAY_R0 / _ASPECT) / 4.0, 0.0, 1.0).astype(np.float32)


def _within_sheet_std(field, umb_fn, sheets: tuple[float, ...], n_phi: int = 24) -> float:
    """Mean residual spread (std after removing each sheet's median) along spiral sheets."""

    stds = []
    for c in sheets:
        phi = np.linspace(-np.pi + 0.02, np.pi - 0.02, n_phi)
        rho = _D_SHEET * (c + phi / (2.0 * np.pi))  # s_theta = -1 spiral sheet
        keep = rho > 1e-6
        phi, rho = phi[keep], rho[keep]
        pts = np.stack(
            [
                np.full_like(phi, 100.0),
                _CTR_Y + _ASPECT * rho * np.sin(phi),
                _CTR_X + rho * np.cos(phi),
            ],
            axis=-1,
        )
        w_pred = field.evaluate(pts, umb_fn)[0]
        ok = np.isfinite(w_pred)
        if int(np.count_nonzero(ok)) < 6:
            continue
        resid = w_pred[ok] - _w_true(pts[ok], -1.0)
        stds.append(float(np.std(resid - np.median(resid))))
    assert stds, "no valid within-sheet samples were produced"
    return float(np.mean(stds))


def _heldout_radial_slope(field, umb_fn, n_ang: int = 12, seed: int = 11) -> float:
    """Slope (predicted vs true relative winding) on rays that were never in the store."""

    rng = np.random.default_rng(seed)
    angles = rng.uniform(-np.pi + 0.15, np.pi - 0.15, size=n_ang)
    z = rng.uniform(97.0, 103.0, size=n_ang)
    dirs = np.stack([np.zeros_like(angles), np.sin(angles), np.cos(angles)], axis=-1)
    p1 = np.stack([z, _CTR_Y + _RAY_R0 * dirs[:, 1], _CTR_X + _RAY_R0 * dirs[:, 2]], axis=-1)
    r2 = _RAY_R0 + 40.0
    p2 = np.stack([z, _CTR_Y + r2 * dirs[:, 1], _CTR_X + r2 * dirs[:, 2]], axis=-1)
    dw_pred = field.predict_relative(p1, p2, umb_fn)
    dw_true = _w_true(p2, -1.0) - _w_true(p1, -1.0)
    ok = np.isfinite(dw_pred)
    return float(np.dot(dw_true[ok], dw_pred[ok]) / np.dot(dw_true[ok], dw_true[ok]))


# ---------------------------------------------------------------------------
# 1. SINA is provably scale invariant (zero radial shrinkage)
# ---------------------------------------------------------------------------


def test_sina_euler_zero_radial_shrinkage() -> None:
    """``g . grad_g(1 - (n.g)^2 / |g|^2) == 0``: the SINA loss cannot shrink the field."""

    gen = torch.Generator().manual_seed(1234)
    g = torch.randn(1000, 3, dtype=torch.float64, generator=gen, requires_grad=True)
    n = torch.randn(1000, 3, dtype=torch.float64, generator=gen)
    n = n / n.norm(dim=1, keepdim=True)
    g_sq = (g * g).sum(dim=1, keepdim=True)
    n_dot_g = (n * g).sum(dim=1, keepdim=True)
    loss = (1.0 - n_dot_g * n_dot_g / (g_sq + 1e-12)).sum()
    (grad,) = torch.autograd.grad(loss, g)
    radial = (g * grad).sum(dim=1)
    assert float(radial.detach().abs().max()) < 1e-5

    # Sanity: the penalty really is directional (a normal-aligned gradient scores ~0).
    aligned = torch.tensor([[0.0, 0.0, 2.5]], dtype=torch.float64, requires_grad=True)
    normal = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float64)
    pen = 1.0 - (normal * aligned).sum() ** 2 / ((aligned * aligned).sum() + 1e-12)
    assert float(pen.detach()) < 1e-12


# ---------------------------------------------------------------------------
# 2. Separable Gaussian matches scipy on replicate ("nearest") boundaries
# ---------------------------------------------------------------------------


def test_separable_gauss3d_matches_scipy() -> None:
    rng = np.random.default_rng(0)
    vol = rng.normal(size=(22, 18, 16)).astype(np.float32)
    tensor = torch.from_numpy(vol)
    for sigma in (1.0, 2.0):
        got = separable_gauss3d(tensor, sigma).numpy()
        ref = scipy.ndimage.gaussian_filter(vol.astype(np.float64), sigma, mode="nearest")
        assert float(np.max(np.abs(got - ref))) < 1e-3
    assert torch.allclose(separable_gauss3d(tensor, 0.0), tensor)
    with pytest.raises(ValueError):
        separable_gauss3d(tensor[0], 1.0)


# ---------------------------------------------------------------------------
# 3. Rank-1 collinearity gate separates radial-only from 3D bundles
# ---------------------------------------------------------------------------


def _ray_bundle_store(
    directions: np.ndarray,
    *,
    n_cross: int = 8,
    spacing: float = 7.0,
    n_rays: int = 40,
    half_width: float = 5.0,
    seed: int = 3,
) -> WindingStoreData:
    """Rays sharing a common region, with per-ray directions drawn from ``directions``."""

    rng = np.random.default_rng(seed)
    rays = []
    for i in range(n_rays):
        direction = np.asarray(directions[i % len(directions)], dtype=np.float64)
        direction = direction / np.linalg.norm(direction)
        origin = np.array([100.0, 100.0, 100.0], dtype=np.float64) - 0.5 * (n_cross + 1) * spacing * direction
        origin = origin + rng.normal(0.0, half_width, size=3) * np.array([0.1, 1.0, 1.0])
        t = np.arange(1, n_cross + 1, dtype=np.float64) * spacing
        rays.append((origin, direction, t, np.arange(n_cross, dtype=np.int16)))
    return _make_store(rays)


def test_collinearity_gate_3d_vs_radial() -> None:
    origin = np.array([60.0, 50.0, 50.0])
    span = np.array([80.0, 100.0, 100.0])
    grid = (3, 3, 3)

    store_r = _ray_bundle_store(np.array([[0.0, 0.0, 1.0]]), half_width=5.0)
    geom_r = _extract_ray_intervals(store_r, _umb_flat)
    stats_r = measure_ray_collinearity(geom_r, origin, span, grid)
    assert stats_r["n_occ_cells"] > 0
    assert stats_r["rho_col_p50"] > 0.99

    rng = np.random.default_rng(8)
    dirs = rng.normal(size=(24, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    store_3d = _ray_bundle_store(dirs, n_cross=10, spacing=6.0, n_rays=120, half_width=2.0, seed=9)
    geom_3d = _extract_ray_intervals(store_3d, _umb_flat)
    stats_3d = measure_ray_collinearity(geom_3d, origin, span, grid)
    assert stats_3d["n_occ_cells"] > 0
    assert stats_3d["rho_col_p50"] < 0.85

    empty = measure_ray_collinearity(
        {"mid": np.empty((0, 3)), "d_iv": np.empty((0,)), "iv_r": np.empty((0,), dtype=np.int64), "sign_r": np.empty((0,)), "runit": np.empty((0, 3))},
        origin,
        span,
        grid,
    )
    assert empty == {"n_occ_cells": 0.0, "rho_col_p25": 0.0, "rho_col_p50": 0.0, "rho_col_p75": 0.0}


# ---------------------------------------------------------------------------
# 4. Hodge auto-chirality with CT completion recovers CW and ACW with zero labels
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("s_true", [-1.0, 1.0])
def test_hodge_chirality_with_st_cw_and_acw(s_true: float) -> None:
    store = _elliptical_radial_store(s_theta=s_true)
    geom = _extract_ray_intervals(store, _umb_flat)
    nrm, coh, origin, span = _st_grid(
        lambda p: _sheet_normals(p, s_true),
        lambda p: np.ones(_elliptic_radius(p).shape, dtype=np.float32),
    )
    grid = coh.shape
    cfg = FieldConfig(coarse_spacing=16.0, cg_rtol=1e-6, cg_maxiter=600, min_voxel_count=1, min_spacing=4.0, max_spacing=40.0)

    out = estimate_hodge_chirality_with_st(geom, _umb_flat, nrm, coh, origin, span, grid, cfg)
    assert out["s_theta"] == pytest.approx(s_true)
    assert out["source"] in ("ray_hodge", "st_hodge")
    assert np.isfinite(out["c_harm_ray"]) and np.isfinite(out["c_harm_st_hodge"])
    assert out["c_harm_ray"] * s_true > 0.0 or out["c_harm_st_hodge"] * s_true > 0.0
    assert out["n_intervals_used"] > 0

    # Explicit shape validation keeps the contract honest.
    with pytest.raises(ValueError):
        estimate_hodge_chirality_with_st(geom, _umb_flat, nrm[:-1], coh, origin, span, grid, cfg)


# ---------------------------------------------------------------------------
# 5. v4 Aniso-CG + SINA beats v3 on a crushed elliptical radial-only scroll
# ---------------------------------------------------------------------------


def test_v4_elliptical_radial_only_beats_v3_without_scale_collapse() -> None:
    store = _elliptical_radial_store(s_theta=-1.0, n_z=6, n_ang=64)
    nrm, coh, origin, span = _st_grid(_sheet_normals, _sheet_coherence, spacing=12.0)
    base = dict(
        coarse_spacing=16.0,
        refine_spacings=(16.0, 12.0),
        refine_steps=(45, 45),
        refine_lrs=(0.10, 0.05),
        refine_batch_size=8000,
        num_adj_pairs=12000,
        num_multi_pairs=12000,
        max_multi_delta=6,
        s_theta=-1.0,
        min_spacing=4.0,
        max_spacing=40.0,
        min_voxel_count=1,
        num_threads=4,
    )
    cfg_v3 = FieldConfig(**base, refine_reg_weights=(0.015, 0.008), refine_reg_every=(1, 1))
    res_v3 = solve_winding_field(store, _umb_flat, cfg_v3)

    v4_cfg = AnisoV4Config(
        refine_spacings=(16.0, 12.0),
        refine_steps=(80, 60),
        refine_lrs=(0.10, 0.05),
        refine_tp_weights=(0.005, 0.002),
        refine_batch_size=8000,
        device="cpu",
    )
    cfg_v4 = FieldConfig(**base)
    res_v4 = solve_winding_field_v4(
        store,
        _umb_flat,
        st_nrm=nrm,
        st_coh=coh,
        st_origin_zyx=origin,
        st_span_zyx=span,
        cfg=cfg_v4,
        v4_cfg=v4_cfg,
    )

    assert res_v4.stats["rank1_gate"] == "aniso_cg"
    assert res_v4.stats["rho_col_p50"] > 0.99
    assert res_v4.stats["s_theta"] == pytest.approx(-1.0)
    assert res_v4.stats["cg_iterations"] > 0
    assert np.all(np.isfinite(res_v4.stage1_field.w_tilde))

    sheets = (4.0, 4.5, 5.0)
    std_v3 = _within_sheet_std(res_v3.field, _umb_flat, sheets)
    std_v4 = _within_sheet_std(res_v4.field, _umb_flat, sheets)
    assert std_v4 * 2.5 <= std_v3, f"v4 within-sheet std {std_v4:.4f} did not beat v3 {std_v3:.4f} by 2.5x"

    slope_v3 = _heldout_radial_slope(res_v3.field, _umb_flat)
    slope_v4 = _heldout_radial_slope(res_v4.field, _umb_flat)
    assert 0.92 <= slope_v4 <= 1.08, f"v4 held-out ray origin slope {slope_v4:.3f} left [0.92, 1.08]"
    assert 0.92 <= slope_v3 <= 1.08, f"v3 held-out ray origin slope {slope_v3:.3f} left [0.92, 1.08]"

    # Stage 3 still runs end to end on the v4 path and produces a coherent result object.
    assert res_v4.purified_store.num_rays > 0
    assert res_v4.interval_residuals.shape == (store.num_crossings - store.num_rays,)
    assert res_v4.ray_flip_mask.shape == (store.num_rays,)
    assert res_v4.field.residual_defect.shape == res_v4.field.curl_defect.shape
    assert res_v4.field.w_tilde.ndim == 3


# ---------------------------------------------------------------------------
# 6. CLI smoke test: solve with --ct-zarr on a tiny synthetic OME-Zarr level
# ---------------------------------------------------------------------------


def _write_ct_level(path: Path, shape: tuple[int, int, int], scale: float) -> Path:
    zarr = pytest.importorskip("zarr")
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = zarr.open(str(path), mode="w", shape=shape, chunks=tuple(max(4, s // 2) for s in shape), dtype="f4")
    zz, yy, xx = np.meshgrid(
        np.arange(shape[0], dtype=np.float64),
        np.arange(shape[1], dtype=np.float64),
        np.arange(shape[2], dtype=np.float64),
        indexing="ij",
    )
    rho = np.hypot((yy * scale - _CTR_Y) / _ASPECT, xx * scale - _CTR_X)
    arr[...] = np.sin(2.0 * np.pi * rho / (4.0 * _D_SHEET)).astype(np.float32)
    return path


def test_cli_solve_with_ct_zarr_smoke(tmp_path: Path) -> None:
    pytest.importorskip("zarr")
    ctr_y, ctr_x = 52.0, 52.0
    ct_path = _write_ct_level(tmp_path / "ct.zarr" / "2", (22, 28, 28), scale=4.0)

    store = _make_store(
        [
            (
                np.array([80.0, ctr_y + 5.0 * np.sin(a), ctr_x + 5.0 * np.cos(a)]),
                np.array([0.0, np.sin(a), np.cos(a)]),
                np.arange(1, 7, dtype=np.float64) * 7.0,
                np.arange(6, dtype=np.int16),
            )
            for a in np.linspace(-np.pi + 0.2, np.pi - 0.2, 18, endpoint=False)
        ]
    )
    store_dir = tmp_path / "store"
    save_winding_store(store_dir, store, num_shards=1)
    umb_path = tmp_path / "umbilicus.json"
    umb_path.write_text(
        json.dumps({"control_points": [{"z": 0.0, "y": ctr_y, "x": ctr_x}, {"z": 200.0, "y": ctr_y, "x": ctr_x}]})
    )

    st_cache = tmp_path / "st_cache.npz"
    out_dir = tmp_path / "out"
    rc = cli.main(
        [
            "solve",
            "--winding-dir", str(store_dir),
            "--umbilicus", str(umb_path),
            "--out-dir", str(out_dir),
            "--spiral-sense", "cw",
            "--num-threads", "2",
            "--ct-zarr", str(ct_path),
            "--ct-scale", "4",
            "--ct-downsample", "1",
            "--lam-sina", "0.25",
            "--beta-rank1", "5.0",
            "--st-cache", str(st_cache),
            "--device", "cpu",
        ]
    )
    assert rc == 0
    assert (out_dir / "winding_field.npz").is_file()
    assert (out_dir / "purified_winding_inference" / "manifest.json").is_file()
    assert (out_dir / "windsync_same_windings.json").is_file()
    stats = json.loads((out_dir / "solve_stats.json").read_text())
    assert stats["pipeline"] == "v4_sina"
    assert stats["s_theta"] == pytest.approx(-1.0)
    assert stats["rank1_gate"] in ("aniso_cg", "stage1_poisson")
    assert st_cache.is_file()

    with np.load(st_cache, allow_pickle=False) as zf:
        nrm = np.asarray(zf["nrm"], dtype=np.float32)
        coh = np.asarray(zf["coh"], dtype=np.float32)
        grid = tuple(int(v) for v in np.asarray(zf["grid_shape"]).reshape(3))
        cached_origin = np.asarray(zf["origin_zyx"], dtype=np.float64).reshape(3)
        cached_span = np.asarray(zf["span_zyx"], dtype=np.float64).reshape(3)
    assert nrm.shape == grid + (3,)
    assert coh.shape == grid
    assert np.all(coh >= 0.0) and np.all(coh <= 1.0)
    assert np.all(np.isfinite(nrm))

    # Cache hit returns the identical arrays for the same region, and normals are unit length.
    nrm2, coh2 = compute_structure_tensor_cell_centers(
        ct_path, cached_origin, cached_span, grid, cache_path=st_cache
    )
    np.testing.assert_array_equal(nrm2, nrm)
    np.testing.assert_array_equal(coh2, coh)
    live = coh > 1e-3
    if np.any(live):
        np.testing.assert_allclose(np.linalg.norm(nrm[live], axis=-1), 1.0, atol=1e-4)

    # A different region against the same cache file must be rejected rather than silently reused.
    with pytest.raises(ValueError):
        compute_structure_tensor_cell_centers(ct_path, cached_origin + 1.0, cached_span, grid, cache_path=st_cache)
    with pytest.raises(FileNotFoundError):
        compute_structure_tensor_cell_centers(tmp_path / "missing.zarr", np.zeros(3), np.ones(3) * 8.0, (2, 2, 2))
    with pytest.raises(ValueError):
        AnisoV4Config(refine_steps=(240, 140))


def test_sina_finite_eps_radial_derivative_nonpositive_and_bounded() -> None:
    """Verify exact finite-SINA_EPS radial autograd derivative <= 0 and closed-form match."""
    from vesuvius_windsync.aniso_v4 import SINA_ACTIVE_EPS, SINA_EPS, _central_gradient, _sina_penalty

    rng = np.random.default_rng(42)
    shape = (7, 7, 7)
    w = torch.tensor(rng.normal(scale=0.5, size=shape), dtype=torch.float64, requires_grad=True)
    n_raw = rng.normal(size=(3,) + shape)
    n_raw /= np.linalg.norm(n_raw, axis=0, keepdims=True)
    n_t = torch.tensor(n_raw, dtype=torch.float64)
    coh_t = torch.tensor(rng.uniform(0.2, 1.0, size=shape), dtype=torch.float64)
    gth_cell = torch.zeros((3,) + shape, dtype=torch.float64)
    spacing = (2.0, 2.0, 2.0)

    # Differentiate w.r.t. w, then check directional radial scaling d/d(alpha) L(alpha * w)|_{alpha=1}
    loss = _sina_penalty(w, n_t, coh_t, spacing, gth_cell)
    (grad_w,) = torch.autograd.grad(loss, w)
    radial_autograd = float(torch.sum(w.detach() * grad_w))

    # Closed-form radial derivative holding detached active weight fixed:
    # g . dL/dg = -2 * sum(coh * active * SINA_EPS * (n.g)^2 / (||g||^2 + SINA_EPS)^2) / sum(coh)
    with torch.no_grad():
        g = [_central_gradient(w, axis, spacing[axis]) for axis in range(3)]
        g_sq = g[0] * g[0] + g[1] * g[1] + g[2] * g[2]
        n_dot_g = n_t[0] * g[0] + n_t[1] * g[1] + n_t[2] * g[2]
        active = g_sq / (g_sq + SINA_ACTIVE_EPS)
        radial_analytic = float(
            (-2.0 * coh_t * active * SINA_EPS * (n_dot_g * n_dot_g) / (g_sq + SINA_EPS).pow(2)).sum()
            / coh_t.sum().clamp_min(1.0)
        )

    assert SINA_EPS == pytest.approx(1e-8)
    assert radial_autograd <= 0.0
    assert radial_autograd == pytest.approx(radial_analytic, rel=1e-5, abs=1e-12)
    assert abs(radial_autograd) < 1e-5

    # Nonzero angular gradient gth_cell != 0: total-gradient scaling (g_tot -> alpha * g_tot via scaling both w and gth_cell
    # at fixed detached activity) matches the exact non-positive closed form, distinct from scaling w alone (which rotates g_tot).
    gth_nz = torch.tensor(rng.normal(scale=0.3, size=(3,) + shape), dtype=torch.float64, requires_grad=True)
    w_nz = torch.tensor(rng.normal(scale=0.5, size=shape), dtype=torch.float64, requires_grad=True)
    loss_nz = _sina_penalty(w_nz, n_t, coh_t, spacing, gth_nz)
    grad_w_nz, grad_gth_nz = torch.autograd.grad(loss_nz, (w_nz, gth_nz))
    radial_tot_nz = float(torch.sum(w_nz.detach() * grad_w_nz) + torch.sum(gth_nz.detach() * grad_gth_nz))
    radial_w_only_nz = float(torch.sum(w_nz.detach() * grad_w_nz))
    with torch.no_grad():
        g_nz = [_central_gradient(w_nz, axis, spacing[axis]) + gth_nz[axis] for axis in range(3)]
        g_sq_nz = g_nz[0] * g_nz[0] + g_nz[1] * g_nz[1] + g_nz[2] * g_nz[2]
        ndg_nz = n_t[0] * g_nz[0] + n_t[1] * g_nz[1] + n_t[2] * g_nz[2]
        act_nz = g_sq_nz / (g_sq_nz + SINA_ACTIVE_EPS)
        radial_analytic_nz = float(
            (-2.0 * coh_t * act_nz * SINA_EPS * (ndg_nz * ndg_nz) / (g_sq_nz + SINA_EPS).pow(2)).sum()
            / coh_t.sum().clamp_min(1.0)
        )
    assert radial_tot_nz <= 0.0
    assert radial_tot_nz == pytest.approx(radial_analytic_nz, rel=1e-5, abs=1e-12)
    assert abs(radial_w_only_nz - radial_tot_nz) > 1e-4


def test_refine_stage2_sina_handles_partial_remainder_and_empty_pairs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression test: Stage-2 batching visits partial remainder pairs and handles n_tot == 0."""
    from vesuvius_windsync import aniso_v4

    store = _elliptical_radial_store(s_theta=-1.0, n_z=3, n_ang=16)
    nrm, coh, origin, span = _st_grid(_sheet_normals, _sheet_coherence, spacing=20.0)
    w_init = np.zeros((5, 5, 5), dtype=np.float32)
    stage1 = aniso_v4.WindingField(
        w_tilde=w_init,
        origin_zyx=origin.copy(),
        span_zyx=span.copy(),
        s_theta=-1.0,
        curl_defect=np.full(coh.shape, np.nan, dtype=np.float32),
        residual_defect=np.full(coh.shape, np.nan, dtype=np.float32),
        coarse_origin_zyx=origin.copy(),
        coarse_spacing=20.0,
        metadata={"stage": "stage1_test"},
    )
    cfg = FieldConfig(refine_batch_size=10, num_threads=2)
    v4_cfg = AnisoV4Config(
        refine_spacings=(20.0,),
        refine_steps=(4,),
        refine_lrs=(0.05,),
        refine_tp_weights=(0.002,),
        refine_batch_size=10,
        device="cpu",
    )

    # Case 1: 23 pairs with batch size 10 -> steps must visit sizes 10, 10, 3, 10 (covering remainder 3)
    rng = np.random.default_rng(7)
    n_pairs = 23
    p1 = origin[None, :] + rng.uniform(0.1, 0.9, size=(n_pairs, 3)) * span[None, :]
    p2 = origin[None, :] + rng.uniform(0.1, 0.9, size=(n_pairs, 3)) * span[None, :]
    dw = np.ones(n_pairs, dtype=np.float64)
    dth = np.zeros(n_pairs, dtype=np.float64)
    seen_batch_sizes: list[int] = []
    orig_grid_sample = aniso_v4.F.grid_sample

    def _spy_grid_sample(inp, grid, *args, **kwargs):
        seen_batch_sizes.append(int(grid.shape[3]))
        return orig_grid_sample(inp, grid, *args, **kwargs)

    monkeypatch.setattr(aniso_v4, "_sample_refine_pairs", lambda *a, **k: (p1, p2, dw, dth))
    monkeypatch.setattr(aniso_v4.F, "grid_sample", _spy_grid_sample)
    refined, stats = aniso_v4.refine_stage2_sina(stage1, store, _umb_flat, nrm, coh, origin, span, cfg=cfg, v4_cfg=v4_cfg)
    assert stats["num_train_pairs"] == 23
    assert np.all(np.isfinite(refined.w_tilde))
    # 2 grid_sample calls per step: sizes [10,10, 10,10, 3,3, 10,10]
    assert 3 in seen_batch_sizes

    # Case 2: 0 pairs -> completes cleanly without crashing on .view
    empty_pts = np.empty((0, 3), dtype=np.float64)
    empty_1d = np.empty((0,), dtype=np.float64)
    monkeypatch.setattr(aniso_v4, "_sample_refine_pairs", lambda *a, **k: (empty_pts, empty_pts, empty_1d, empty_1d))
    refined0, stats0 = aniso_v4.refine_stage2_sina(stage1, store, _umb_flat, nrm, coh, origin, span, cfg=cfg, v4_cfg=v4_cfg)
    assert stats0["num_train_pairs"] == 0
    assert np.all(np.isfinite(refined0.w_tilde))


def test_theta_gradient_axial_derivative_and_aniso_cg_curl_defect() -> None:
    """Verify 3D theta gradient axial derivative, discrete curl exactness, and solver-level curl_defect."""
    from vesuvius_windsync.aniso_v4 import _cell_center_theta_gradient, _discrete_plaquette_curl, solve_fullrank_aniso_cg

    def tilted_umb(z):
        z_arr = np.asarray(z, dtype=np.float64)
        return np.stack([100.0 + 0.15 * z_arr, 110.0 - 0.10 * z_arr], axis=-1)

    origin = np.array([20.0, 40.0, 40.0])
    span = np.array([40.0, 120.0, 120.0])
    shape = (9, 9, 9)
    s_th = -1.0
    gth = _cell_center_theta_gradient(origin, span, shape, tilted_umb, s_th)

    # Check interior point (iz=4, iy=7, ix=6) far from umbilicus against central finite difference in z, y, x
    iz, iy, ix = 4, 7, 6
    z0 = origin[0] + iz * (span[0] / (shape[0] - 1))
    y0 = origin[1] + iy * (span[1] / (shape[1] - 1))
    x0 = origin[2] + ix * (span[2] / (shape[2] - 1))
    eps = 1e-4

    def f_th(z, y, x):
        u = tilted_umb(z)
        return s_th * np.arctan2(y - u[0], x - u[1]) / (2.0 * np.pi)

    fd_z = (f_th(z0 + eps, y0, x0) - f_th(z0 - eps, y0, x0)) / (2.0 * eps)
    fd_y = (f_th(z0, y0 + eps, x0) - f_th(z0, y0 - eps, x0)) / (2.0 * eps)
    fd_x = (f_th(z0, y0, x0 + eps) - f_th(z0, y0, x0 - eps)) / (2.0 * eps)
    assert abs(gth[0, iz, iy, ix]) > 1e-5
    assert gth[0, iz, iy, ix] == pytest.approx(fd_z, rel=1e-4)
    assert gth[1, iz, iy, ix] == pytest.approx(fd_y, rel=1e-4)
    assert gth[2, iz, iy, ix] == pytest.approx(fd_x, rel=1e-4)

    # 1. Helper exactness: discrete plaquette curl vanishes on nonlinear conservative potential & hits exact 2*h^2 on solid rotation
    dz, dy, dx = 1.5, 2.0, 2.5
    zz, yy, xx = np.meshgrid(np.arange(8) * dz, np.arange(8) * dy, np.arange(8) * dx, indexing="ij")
    phi = np.sin(0.4 * yy) * np.cos(0.3 * xx) + 0.05 * zz * zz + 0.1 * zz * yy
    g_cons = np.stack(
        [
            (phi[1:, :-1, :-1] - phi[:-1, :-1, :-1]) / dz,
            (phi[:-1, 1:, :-1] - phi[:-1, :-1, :-1]) / dy,
            (phi[:-1, :-1, 1:] - phi[:-1, :-1, :-1]) / dx,
        ],
        axis=-1,
    )
    assert float(np.max(_discrete_plaquette_curl(g_cons, (dz, dy, dx)))) < 1e-12
    g_rot = np.stack([np.zeros_like(xx), -xx, yy], axis=-1)
    h_mean = (dz + dy + dx) / 3.0
    assert np.allclose(_discrete_plaquette_curl(g_rot, (dz, dy, dx)), 2.0 * h_mean * h_mean, rtol=1e-12)

    # 2. Solver-level curl_defect: conservative constant-gradient ray field gives ~0; injected rotational defect gives large positive curl
    o_box = np.array([0.0, 0.0, 0.0])
    sp_box = np.array([40.0, 40.0, 40.0])
    grid_box = (4, 4, 4)
    nrm_box = np.zeros(grid_box + (3,), dtype=np.float32)
    nrm_box[..., 2] = 1.0
    coh_box = np.ones(grid_box, dtype=np.float32)
    zc, yc, xc = np.meshgrid(np.arange(4) * 10.0 + 5.0, np.arange(4) * 10.0 + 5.0, np.arange(4) * 10.0 + 5.0, indexing="ij")
    mids = np.stack([zc.ravel(), yc.ravel(), xc.ravel()], axis=-1)
    n_pts = len(mids)
    # Conservative constant x-gradient (s_theta = 0): curl must vanish identically (< 1e-6)
    geom_cons = {
        "pos": mids,
        "mid": mids,
        "d_iv": np.full(n_pts, 5.0, dtype=np.float64),
        "iv_r": np.arange(n_pts, dtype=np.int64),
        "sign_r": np.ones(n_pts, dtype=np.float64),
        "runit": np.tile(np.array([[0.0, 0.0, 1.0]]), (n_pts, 1)),
        "trend": np.ones(n_pts, dtype=np.float64),
    }
    f_cons, _ = solve_fullrank_aniso_cg(geom_cons, _umb_flat, nrm_box, coh_box, o_box, sp_box, grid_box, beta_sheet=1.0, s_theta=0.0, device="cpu")
    c_cons = f_cons.curl_defect[np.isfinite(f_cons.curl_defect)]
    assert c_cons.size == 27  # (4-1)^3 interior plaquettes
    assert float(np.max(c_cons)) < 1e-6

    # Rotational vector field: g_y = -(x - 20)/200, g_x = +(y - 20)/200 (curl_z = 2/200 = 0.01 -> curl*h^2 = 1.0 wrap/plaquette)
    vy = -(mids[:, 2] - 20.0)
    vx = mids[:, 1] - 20.0
    mag = np.hypot(vy, vx)
    mag_safe = np.maximum(mag, 1.0)
    u_rot = np.stack([np.zeros(n_pts), vy / mag_safe, vx / mag_safe], axis=-1)
    d_rot = np.where(mag > 1.0, 200.0 / mag, 1e6)
    geom_rot = {
        "pos": mids,
        "mid": mids,
        "d_iv": d_rot,
        "iv_r": np.arange(n_pts, dtype=np.int64),
        "sign_r": np.ones(n_pts, dtype=np.float64),
        "runit": u_rot,
        "trend": np.ones(n_pts, dtype=np.float64),
    }
    f_rot, _ = solve_fullrank_aniso_cg(geom_rot, _umb_flat, nrm_box, coh_box, o_box, sp_box, grid_box, beta_sheet=0.0, s_theta=0.0, device="cpu")
    c_rot = f_rot.curl_defect[np.isfinite(f_rot.curl_defect)]
    assert c_rot.size == 27
    # Exact analytical curl*h^2 = (2/200) * 10^2 = 1.0 on all interior plaquettes (none hit the origin since cell centers are at 5,15,25,35)
    assert np.allclose(c_rot, 1.0, atol=1e-4)
