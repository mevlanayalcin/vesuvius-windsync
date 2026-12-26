"""Numerical and support invariants of the optimized CPU fusion path."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.interpolate import RegularGridInterpolator

from vesuvius_windsync import wsm_fusion as fusion
from vesuvius_windsync.wsm_sync import WSMTileData, _tile_crosses_umbilicus, compute_tile_theta_ref


def test_separable_exclusion_matches_full_native_grid():
    shape = (5, 4, 6)
    step = (0.5, 2.0, 3.0)
    arr = np.ones(shape, dtype=np.float32)

    def umb(z):
        return np.column_stack((z, 0.5 * z))

    for origin in ((0, -1, -1), (0, 5, 5), (0, 6, -7)):
        tile = WSMTileData(origin, arr, arr, arr > 0, step)
        for radius in (0, 1, 4, 5, 6, 40):
            _, full = compute_tile_theta_ref(origin, shape, step, umb, umb_exclude_radius=radius)
            assert _tile_crosses_umbilicus(tile, umb, radius) == full


def test_cartesian_global_sampling_matches_scipy_at_boundaries():
    origin = np.array([0.25, 1.5, -3.0])
    span = np.array([3.5, 2.5, 8.0])
    field = SimpleNamespace(
        w_tilde=np.random.default_rng(11).normal(size=(3, 5, 4)),
        origin_zyx=origin,
        span_zyx=span,
    )
    grid = [np.linspace(lo, lo + s, n) for lo, s, n in zip(origin, span, field.w_tilde.shape)]
    interp = RegularGridInterpolator(grid, field.w_tilde, bounds_error=False, fill_value=np.nan)
    step = span / [4, 8, 16]
    start = origin - step
    shape = (7, 11, 19)
    pts = np.meshgrid(*(lo + h * np.arange(n) for lo, h, n in zip(start, step, shape)), indexing="ij")
    expected = interp(np.stack(pts, axis=-1)).astype(np.float32)
    actual = fusion._global_field_arrays(field, start, shape, step, z_slab=2)
    np.testing.assert_array_equal(actual, expected)


def test_cpu_poisson_matches_dense_masked_system():
    shape = (3, 1, 5)
    rng = np.random.default_rng(72)
    u = rng.normal(size=shape)
    grad = rng.normal(size=(3,) + shape)
    mask = np.ones(shape, dtype=bool)
    mask[:, :, 2] = False
    mask[0, 0, 1] = False
    step = (0.75, 1.25, 2.0)
    rhs = u.ravel() / 4.0
    matrix = np.eye(u.size) / 4.0
    for p in np.ndindex(shape):
        if not mask[p]:
            continue
        for axis, h in enumerate(step):
            q = list(p)
            q[axis] += 1
            if q[axis] >= shape[axis] or not mask[tuple(q)]:
                continue
            edge = np.zeros(u.size)
            edge[np.ravel_multi_index(p, shape)] = -1.0
            edge[np.ravel_multi_index(tuple(q), shape)] = 1.0
            matrix += np.outer(edge, edge)
            rhs += edge * (0.5 * h) * (grad[axis][p] + grad[axis][tuple(q)])
    orig_u, orig_grad = u.copy(), grad.copy()
    actual = fusion.screened_poisson_polish_chunk(
        u, grad, mask, step_zyx=step, screening_length_cells=2.0, tol=1e-13
    )
    np.testing.assert_allclose(actual.ravel(), np.linalg.solve(matrix, rhs), rtol=0, atol=1e-11)
    np.testing.assert_array_equal(actual[~mask], u[~mask])
    np.testing.assert_array_equal(u, orig_u)
    np.testing.assert_array_equal(grad, orig_grad)


def test_stream_tile_index_includes_halo_and_preserves_order(tmp_path, monkeypatch):
    zarr = pytest.importorskip("zarr")
    step = (1.0, 2.0, 0.5)
    origin = np.array([1.25, 50.5, 80.5])
    shape = (3, 4, 11)
    cfg = fusion.WSMFusionConfig(chunk_shape=(3, 4, 4), enable_screened_poisson=True, halo_cells=2)
    rng = np.random.default_rng(19)
    tiles = []
    for i, x in enumerate((4, -1, 3, 10, 200)):
        phi = rng.normal(size=(3, 4, 4)).astype(np.float32)
        placement = tuple(origin + [0, 0, step[2] * x])
        tiles.append(WSMTileData(placement, phi, np.ones_like(phi), phi > -2, step, tile_id=i))

    def umb(z):
        return np.zeros((len(z), 2))

    args = (tiles, [1, -1, 1, 1, 1], np.arange(len(tiles)) * 0.2, umb)
    refs = [compute_tile_theta_ref(t.origin_zyx, t.shape_zyx, step, umb)[0] for t in tiles]
    kwargs = dict(step_zyx=step, s_theta=1.0, cfg=cfg, theta_refs=refs)
    calls = []
    accumulate = fusion._tile_accumulate

    def tracked(tile, *a, **kw):
        calls.append(tile.tile_id)
        return accumulate(tile, *a, **kw)

    monkeypatch.setattr(fusion, "_tile_accumulate", tracked)
    path = tmp_path / "stream.zarr"
    stats = fusion.stream_fused_to_zarr(
        *args, grid_origin_zyx=origin, grid_shape_zyx=shape, out_zarr_path=path, **kwargs
    )
    # Padded chunks [-2,5], [2,9] and [6,12], including tiles outside the core.
    assert calls == [0, 1, 2, 0, 1, 2, 0, 2, 3]
    assert stats["peak_chunk_tiles"] == 2
    group = zarr.open_group(str(path), mode="r")
    for x in (0, 4, 8):
        size = min(4, shape[2] - x)
        ref = fusion.fuse_untwisted_chunk(
            *args, chunk_origin_zyx=origin + [0, 0, step[2] * x], chunk_shape_zyx=(3, 4, size), **kwargs
        )
        for name in ("u_tilde", "w_total", "weight", "seam_grad_mag"):
            np.testing.assert_array_equal(group[name][:, :, x:x + size], ref[name])


@pytest.mark.parametrize("polish", [False, True])
def test_parallel_fusion_preserves_serial_chunks_and_summary(tmp_path, polish):
    import zarr

    shape = (5, 8, 11)
    phi = np.random.default_rng(3).normal(size=shape).astype(np.float32)
    tile = WSMTileData((1, 50, 100), phi, np.ones(shape), phi > -1)
    cfg = fusion.WSMFusionConfig(
        chunk_shape=(4, 4, 5), enable_screened_poisson=polish, halo_cells=2,
    )

    def run(workers):
        return fusion.stream_fused_to_zarr(
            [tile], [-1], [2.5], lambda z: np.zeros((len(z), 2)),
            s_theta=1.0, grid_origin_zyx=tile.origin_zyx, grid_shape_zyx=shape,
            out_zarr_path=tmp_path / str(workers), cfg=cfg, workers=workers,
        )

    assert run(1) == run(3)
    for key in ("u_tilde", "w_total", "weight", "seam_grad_mag"):
        serial = zarr.open_group(str(tmp_path / "1"), mode="r")
        parallel = zarr.open_group(str(tmp_path / "3"), mode="r")
        np.testing.assert_array_equal(serial[key][:], parallel[key][:])
    with pytest.raises(ValueError, match="workers"):
        run(0)
    assert not (tmp_path / "0").exists()
