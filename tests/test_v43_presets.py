"""Strict checks for the opt-in solver presets, support masking and audit statistics."""

from concurrent.futures import ThreadPoolExecutor
import json
import sys
import threading

import numpy as np
import pytest

from scripts import benchmark_wsm_v42_two_scrolls as benchmark
from vesuvius_windsync import (
    WindingField,
    WSMFusionConfig,
    WSMSyncConfig,
    WSMTileData,
    evaluate_fused_volume,
    raised_cosine_taper_3d,
    synchronize_wsm_tiles,
    wsm_sync,
)


def _umb(z):
    return np.zeros((len(z), 2))


def test_strong_sync_preset_preserves_defaults_and_uses_solver_field():
    strong = WSMSyncConfig.strong_preset()
    assert strong == WSMSyncConfig(anchor_sigma=0.002, irls_iterations=60)
    assert strong.offset_irls_iters == 60
    assert not strong.enable_octant_split
    assert WSMSyncConfig().anchor_sigma == 0.20
    assert WSMSyncConfig().irls_iterations == 12


def test_strong_sync_preset_overrides():
    custom = WSMSyncConfig.strong_preset(anchor_sigma=0.01, enable_octant_split=True, offset_irls_iters=51)
    assert custom == WSMSyncConfig(anchor_sigma=0.01, enable_octant_split=True, irls_iterations=51)
    assert WSMSyncConfig.strong_preset(irls_iterations=7).irls_iterations == 7
    with pytest.raises(TypeError, match="only one"):
        WSMSyncConfig.strong_preset(offset_irls_iters=33, irls_iterations=22)


def test_strong_poisson_preset_and_overrides():
    assert WSMFusionConfig.strong_poisson_preset() == WSMFusionConfig(
        enable_screened_poisson=True, screening_length_cells=12.0, halo_cells=24,
        poisson_cg_iters=60, chunk_blend_margin=16, poisson_device="auto",
    )
    custom = WSMFusionConfig.strong_poisson_preset(poisson_device="cpu", chunk_blend_margin=0, halo_cells=11)
    assert (custom.poisson_device, custom.chunk_blend_margin, custom.halo_cells) == ("cpu", 0, 11)
    assert not WSMFusionConfig().enable_screened_poisson
    assert WSMFusionConfig().chunk_blend_margin == 0


def test_taper_cache_concurrent_cold_miss_reuses_one_result(monkeypatch):
    monkeypatch.setattr(wsm_sync, "_TAPER_CACHE", {})
    ready = threading.Barrier(8)

    def taper(_):
        ready.wait(timeout=20)
        return raised_cosine_taper_3d((17, 23, 31), 4)

    with ThreadPoolExecutor(max_workers=8) as pool:
        arrays = list(pool.map(taper, range(8)))
    assert all(array is arrays[0] for array in arrays)
    assert 0 < arrays[0][0, 0, 0] < arrays[0][8, 11, 15] == 1


def _anchor_fixture():
    field = WindingField(
        w_tilde=np.ones((2, 2, 2)), origin_zyx=np.full(3, -20.0), span_zyx=np.full(3, 200.0),
        s_theta=0.0, curl_defect=np.zeros((2, 2, 2)), residual_defect=np.zeros((2, 2, 2)),
        coarse_origin_zyx=np.zeros(3), coarse_spacing=4.0,
    )
    shape = (5, 5, 5)
    origins = [(0, 60, 60), (0, -4, -4), (0, 100, 100)]
    tiles = [
        WSMTileData(origin, np.zeros(shape), np.ones(shape), np.full(shape, i != 2), tile_id=i)
        for i, origin in enumerate(origins)
    ]
    return field, tiles


def test_anchor_wraps_exclude_umbilicus_and_empty_foreground():
    field, tiles = _anchor_fixture()
    cfg = WSMSyncConfig(anchor_sigma=0.2, prior_weight=1.0)
    sync = synchronize_wsm_tiles(tiles, _umb, s_theta=0.0, global_field=field, cfg=cfg)
    # One valid unit-valued anchor with weight 1 / sigma**2 and a unit prior.
    assert sync.offset_stats["num_anchored"] == 1
    assert sync.offset_stats["n_umbilicus_excluded"] == 1
    assert sync.offset_stats["anchor_residual_abs_median_wraps"] == pytest.approx(1 / 26)
    assert sync.offset_stats["anchor_residual_abs_median"] == 0.0
    one = synchronize_wsm_tiles(tiles[:1], _umb, s_theta=0.0, global_field=field, cfg=cfg)
    assert one.offset_stats["anchor_residual_abs_median"] == pytest.approx((1 / 26) / 0.2)


def test_unanchored_residual_wraps_empty_is_zero():
    _, tiles = _anchor_fixture()
    result = synchronize_wsm_tiles(tiles, _umb, s_theta=0.0)
    assert result.offset_stats["num_anchored"] == 0
    assert result.offset_stats["anchor_residual_abs_median_wraps"] == 0.0


def _volume():
    return {
        "origin_zyx": np.array([1.0, 2.0, 3.0]),
        "step_zyx": np.array([2.0, 3.0, 4.0]),
        "u_tilde": np.arange(27, dtype=np.float32).reshape(3, 3, 3),
        "weight": np.ones((3, 3, 3), dtype=np.float32),
    }


@pytest.mark.parametrize("bad_weight", [0.0, -1.0, np.nan, np.inf])
def test_mask_rejects_single_bad_corner_even_near_opposite_corner(bad_weight):
    fused = _volume()
    fused["weight"][0, 0, 0] = bad_weight
    pts = np.array([[2.99, 4.99, 6.99], [4, 6.5, 9], [5, 8, 11]])
    masked = evaluate_fused_volume(fused, pts, _umb, s_theta=-1.0, mask_uncovered=True)
    legacy = evaluate_fused_volume(fused, pts, _umb, s_theta=-1.0)
    for strict, default in zip(masked, legacy):
        assert np.isfinite(default).all()
        assert np.isnan(strict[0])
        np.testing.assert_array_equal(strict[1:], default[1:])
    assert masked[1][2] == 26.0
    assert np.isfinite(fused["u_tilde"]).all()


def test_mask_without_weight_checks_bounds_before_evaluating_umbilicus():
    fused = _volume()
    del fused["weight"]
    pts = np.array([[0, 2, 3], [1, 2, 3], [5, 8.01, 11], [5, 8, 11], [np.nan, 2, 3]])

    def bounded(z):
        assert np.all((1 <= z) & (z <= 5))
        return _umb(z)

    values = evaluate_fused_volume(fused, pts, bounded, s_theta=1, mask_uncovered=True)
    for array in values:
        np.testing.assert_array_equal(np.isfinite(array), [False, True, False, True, False])
    _, default, _ = evaluate_fused_volume(fused, pts[:4], _umb, s_theta=1)
    np.testing.assert_array_equal(default, [0, 0, 26, 26])


def test_mask_all_uncovered_and_empty_queries():
    fused = _volume()
    fused["weight"].fill(0)
    for pts in (np.empty((0, 3)), np.array([[1.5, 2.5, 3.5]])):
        w, u, theta = evaluate_fused_volume(fused, pts, _umb, s_theta=1, mask_uncovered=True)
        for array in (w, u, theta):
            assert array.shape == (len(pts),)
            assert np.isnan(array).all()


@pytest.mark.parametrize("options,expected", [
    ([], (0, "auto")),
    (["--chunk-blend-margin", "16", "--poisson-device", "cpu"], (16, "cpu")),
])
def test_benchmark_cli_forwards_poisson_options(tmp_path, monkeypatch, options, expected):
    meta = {"roi_zyx": [0, 1, 0, 1, 0, 1], "z_vis": 0}
    (tmp_path / "cache_meta.json").write_text(json.dumps(meta))
    monkeypatch.setattr(benchmark, "load_segments", lambda *a, **kw: [])
    monkeypatch.setattr(benchmark, "load_umbilicus", lambda *a: _umb)
    seen = []

    def capture(scroll, **kwargs):
        seen.append((kwargs["chunk_blend_margin"], kwargs["poisson_device"]))
        return {}

    monkeypatch.setattr(benchmark, "run_scroll_benchmark", capture)
    monkeypatch.setattr(sys, "argv", [
        "bench", "--scroll", "PHerc0139", "--cache-dir", str(tmp_path), "--output-dir", str(tmp_path),
        "--skip-hf", "--strong-anchor-only", "--screening-length", "12", *options,
    ])
    benchmark.main()
    assert seen == [expected]
