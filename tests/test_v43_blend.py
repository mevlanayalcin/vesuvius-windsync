"""Streaming overlap invariants, including real screened Poisson solves."""

from dataclasses import replace
from itertools import product

import numpy as np
import pytest
import zarr

from vesuvius_windsync import WSMTileData, wsm_fusion as fusion


FIELDS = ("u_tilde", "w_total", "weight", "seam_grad_mag")
ORIGIN = np.array([1.5, 60.0, -120.0])
STEP = np.array([0.5, 1.5, 2.0])


def _umb(z):
    return np.column_stack((59.0 + z, 0.5 * z))


def _stream(path, shape, cfg, tiles=(), workers=1, s_theta=-1.0):
    stats = fusion.stream_fused_to_zarr(
        tiles, [1] * len(tiles), [0.0] * len(tiles), _umb,
        grid_origin_zyx=ORIGIN, grid_shape_zyx=shape, step_zyx=STEP, s_theta=s_theta,
        cfg=cfg, out_zarr_path=path, workers=workers,
    )
    group = zarr.open_group(str(path), mode="r")
    return stats, {name: group[name][:] for name in FIELDS}


@pytest.mark.parametrize("size,chunk,margin", [(1, 1, 3), (16, 8, 1), (32, 8, 4), (25, 8, 3)])
def test_axis_partition_half_cell_cosine_and_clipped_tail(size, chunk, margin):
    total = np.zeros(size)
    for start in range(0, size, chunk):
        stop = min(start + chunk, size)
        lo, hi = max(0, start - margin), min(size, stop + margin)
        w = fusion._blend_axis_weights(start, stop, size, margin)
        positions = np.arange(lo, hi) + 0.5
        expected = np.ones(hi - lo)
        if start:
            t = np.clip((positions - start + margin) / (2 * margin), 0, 1)
            expected *= np.sin(t * np.pi / 2) ** 2
        if stop < size:
            t = np.clip((positions - stop + margin) / (2 * margin), 0, 1)
            expected *= np.cos(t * np.pi / 2) ** 2
        np.testing.assert_allclose(w, expected, atol=5e-16, rtol=0)
        total[lo:hi] += w
    np.testing.assert_array_equal(total, np.ones(size))


def test_negative_margin_rejected():
    with pytest.raises(ValueError, match="chunk_blend_margin"):
        fusion.WSMFusionConfig(chunk_blend_margin=-1)


@pytest.mark.parametrize("chunk", [(3, 4, 4), (4, 3, 4), (4, 4, 3)])
def test_wide_margin_rejected_before_zarr_creation(tmp_path, chunk):
    path = tmp_path / "invalid"
    with pytest.raises(ValueError, match="chunk_blend_margin"):
        _stream(path, (5, 5, 5), fusion.WSMFusionConfig(chunk_shape=chunk, chunk_blend_margin=2))
    assert not path.exists()


def test_eight_way_overlap_distinguishes_air_and_weight_from_coverage(tmp_path, monkeypatch):
    # Two logical chunks per axis, including a one-cell tail and a clipped ramp.
    shape = (5, 6, 7)
    cfg = fusion.WSMFusionConfig(chunk_shape=(4, 4, 4), chunk_blend_margin=2)
    starts = set()

    def fake_chunk(*args, chunk_origin_zyx, chunk_shape_zyx, **kwargs):
        low = tuple(((chunk_origin_zyx - ORIGIN) / STEP).astype(int))
        starts.add(low)
        expected_shape = tuple(min(n, 6) if a == 0 else n - 2 for n, a in zip(shape, low))
        assert chunk_shape_zyx == expected_shape
        i = sum((a > 0) * (1 << axis) for axis, a in enumerate(low))
        # Chunk zero reports air, chunk seven reports a real zero. All chunks
        # have a shared hole. Positive weights vary independently of the ramps.
        w = np.full(expected_shape, i, dtype=np.float32)
        w[tuple(3 - a for a in low)] = 0
        return {
            "u_tilde": np.where(w > 0, 7 - i, 0).astype(np.float32),
            "weight": w,
            "seam_grad_mag": w * 2,
            "w_total": np.full_like(w, -999),  # Must recompute from blended u.
        }

    monkeypatch.setattr(fusion, "fuse_untwisted_chunk", fake_chunk)
    stats, data = _stream(tmp_path / "masked", shape, cfg)
    assert starts == set(product((0, 2), repeat=3))
    assert stats["n_chunks"] == 8

    # Independent dense oracle for the tiny grid, using one function per axis.
    indices = np.indices(shape)
    right = np.sin(np.clip((indices - 1.5) / 4, 0, 1) * np.pi / 2) ** 2
    den, expected_u, expected_w = np.zeros((3,) + shape)
    for i in range(1, 8):
        alpha = np.prod([r if i & (1 << a) else 1 - r for a, r in enumerate(right)], axis=0)
        alpha[3, 3, 3] = 0
        den += alpha
        expected_u += alpha * (7 - i)
        expected_w += alpha * i
    safe_den = np.where(den > 0, den, 1.0)
    np.testing.assert_allclose(data["weight"], expected_w, rtol=1e-6)
    np.testing.assert_allclose(data["u_tilde"], expected_u / safe_den, rtol=1e-6)
    np.testing.assert_allclose(data["seam_grad_mag"], 2 * expected_w / safe_den, rtol=1e-6)
    z, y, x = ORIGIN[:, None, None, None] + indices * STEP[:, None, None, None]
    theta = np.arctan2(y - (59.0 + z), x - 0.5 * z)
    expected_total = data["u_tilde"] - theta / (2 * np.pi)
    np.testing.assert_array_equal(data["w_total"], expected_total.astype(np.float32))


def test_index_extends_past_margin_by_poisson_halo(tmp_path, monkeypatch):
    cfg = fusion.WSMFusionConfig(
        chunk_shape=(3, 2, 6), chunk_blend_margin=2, enable_screened_poisson=True, halo_cells=2,
    )
    # Left solve reaches x=9 only via margin + halo. Right solve similarly reaches x=2.
    one = np.ones((1, 1, 1), dtype=np.float32)
    tiles = [
        WSMTileData(tuple(ORIGIN + [0, 0, STEP[2] * x]), one, one, one > 0, tuple(STEP), tile_id=x)
        for x in (9, 0, 2, 10)
    ]
    calls = []
    accumulate = fusion._tile_accumulate

    def track(tile, *args, **kwargs):
        calls.append(tile.tile_id)
        return accumulate(tile, *args, **kwargs)

    monkeypatch.setattr(fusion, "_tile_accumulate", track)
    _stream(tmp_path / "index", (3, 2, 12), cfg, tiles)
    assert calls == [9, 0, 2, 9, 2, 10]


def test_bounded_z_slab_flushes_before_next_solve_and_writes_each_voxel_once(tmp_path, monkeypatch):
    shape = (43, 3, 2)
    cfg = fusion.WSMFusionConfig(chunk_shape=(4, 3, 2), chunk_blend_margin=2)
    writes = {name: np.zeros(shape, dtype=np.int32) for name in FIELDS}

    class Sink:
        def __init__(self, name):
            self.name = name

        def __setitem__(self, key, value):
            assert self.name in FIELDS
            assert value.shape[0] <= 8
            writes[self.name][key] += 1

    class Group:
        attrs = {}

        def create_array(self, name, **kwargs):
            return Sink(name)

    monkeypatch.setattr(zarr, "open_group", lambda *args, **kwargs: Group())
    solve = fusion.fuse_untwisted_chunk
    accumulate = fusion._accumulate_blend
    calls = []

    def check_slab(slab, *args, **kwargs):
        for array in slab:
            assert array.shape[0] <= cfg.chunk_shape[0] + 2 * cfg.chunk_blend_margin
        return accumulate(slab, *args, **kwargs)

    def track(*args, chunk_origin_zyx, chunk_shape_zyx, **kwargs):
        first = int((chunk_origin_zyx[0] - ORIGIN[0]) / STEP[0])
        calls.append(first)
        assert chunk_shape_zyx[0] <= 8
        for counts in writes.values():
            assert np.all(counts[:first] == 1)
            assert not counts[first:].any()
        return solve(*args, chunk_origin_zyx=chunk_origin_zyx, chunk_shape_zyx=chunk_shape_zyx, **kwargs)

    monkeypatch.setattr(fusion, "_accumulate_blend", check_slab)
    monkeypatch.setattr(fusion, "fuse_untwisted_chunk", track)
    fusion.stream_fused_to_zarr(
        [], [], [], _umb, grid_origin_zyx=ORIGIN, grid_shape_zyx=shape,
        step_zyx=STEP, s_theta=1, out_zarr_path=tmp_path / "sink", cfg=cfg,
    )
    assert calls == [max(0, z - 2) for z in range(0, shape[0], 4)]
    for counts in writes.values():
        assert np.all(counts == 1)


@pytest.mark.parametrize("poisson", [False, True])
def test_margin_zero_exact_disjoint_fusion_and_parallel_blend(tmp_path, poisson):
    shape = (9, 7, 8)
    chunk = (4, 4, 4)
    cfg = fusion.WSMFusionConfig(chunk_shape=chunk, halo_cells=1, enable_screened_poisson=poisson)
    assert cfg.chunk_blend_margin == 0
    phi = np.random.default_rng(217).normal(size=shape).astype(np.float32)
    tiles = [WSMTileData(tuple(ORIGIN), phi, np.ones_like(phi), phi > -1.0, tuple(STEP))]
    _, disjoint = _stream(tmp_path / "zero", shape, replace(cfg, chunk_blend_margin=0), tiles)
    for starts in product(*(range(0, n, c) for n, c in zip(shape, chunk))):
        sl = tuple(slice(a, min(a + c, n)) for a, c, n in zip(starts, chunk, shape))
        expected = fusion.fuse_untwisted_chunk(
            tiles, [1], [0.0], _umb, s_theta=-1.0, step_zyx=STEP, cfg=cfg,
            chunk_origin_zyx=ORIGIN + STEP * starts,
            chunk_shape_zyx=tuple(s.stop - s.start for s in sl),
        )
        for name in FIELDS:
            assert disjoint[name][sl].tobytes() == expected[name].tobytes()
    blended = replace(cfg, chunk_blend_margin=2)
    stats, serial = _stream(tmp_path / "one", shape, blended, tiles)
    other_stats, parallel = _stream(tmp_path / "three", shape, blended, tiles, workers=3)
    assert stats == other_stats
    for name in FIELDS:
        assert serial[name].tobytes() == parallel[name].tobytes()
    np.testing.assert_array_equal(serial["weight"], disjoint["weight"])
    if not poisson:
        np.testing.assert_array_equal(serial["u_tilde"], disjoint["u_tilde"])


def test_blend_reduces_real_poisson_interface_jumps_on_every_axis(tmp_path):
    # Two constant potentials with complementary confidence ramps. The source
    # gradient is zero but independent screened solves prefer different means.
    shape = (16, 16, 16)
    ones = np.ones(shape, dtype=np.float32)
    ramp = 0.1 + np.indices(shape, dtype=np.float32).sum(axis=0) * (0.8 / 45)
    tiles = [
        WSMTileData(tuple(ORIGIN), 0 * ones, 1 - ramp, ones > 0, tuple(STEP)),
        WSMTileData(tuple(ORIGIN), ones, ramp, ones > 0, tuple(STEP), tile_id=1),
    ]
    cfg = fusion.WSMFusionConfig(
        chunk_shape=(8, 8, 8), taper_margin=0, halo_cells=1,
        enable_screened_poisson=True, screening_length_cells=12,
    )
    _, raw = _stream(tmp_path / "raw", shape, cfg, tiles, s_theta=0)
    _, smooth = _stream(tmp_path / "smooth", shape, replace(cfg, chunk_blend_margin=3), tiles, s_theta=0)
    np.testing.assert_array_equal(smooth["weight"], ones)
    def cut(field, axis):
        jumps = np.abs(np.diff(field["u_tilde"], axis=axis))
        return np.percentile(np.take(jumps, 7, axis=axis), 95)

    for axis in range(3):
        assert cut(raw, axis) > 0.05
        assert cut(smooth, axis) < 0.35 * cut(raw, axis)
