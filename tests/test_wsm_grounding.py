"""Huber anchor scaling and absolute winding on a grounded, tilted ring."""

import numpy as np
import pytest

from tests.test_wsm_sync_fusion import _make_ring_tiles
from vesuvius_windsync import (
    WSMSyncConfig,
    WindingField,
    solve_grounded_offsets,
    synchronize_wsm_tiles,
)


@pytest.mark.parametrize("sigma", [0.2, 0.002])
def test_saturated_anchor_force_balances_quadratic_overlap(sigma: float) -> None:
    # Symmetry gives c = (+x, -x). In this regime the edge derivative
    # 2 * weight * x must balance the clipped anchor derivative beta / sigma.
    beta, weight = 0.35, 10_000.0
    x = beta / (2 * weight * sigma)
    assert 2 * x < 0.15 and 1 - x > beta * sigma
    offsets, edge, anchors = solve_grounded_offsets(
        2, [0], [1], [0.0], [weight],
        anchor_vals=[1.0, -1.0],
        anchor_sigmas=[sigma, sigma],
        huber=0.15,
        anchor_huber=beta,
        iterations=60,
        prior_weight=0.0,
    )
    np.testing.assert_allclose(offsets, [x, -x], rtol=1e-8, atol=1e-11)
    np.testing.assert_allclose(edge, [2 * x], rtol=1e-8)
    np.testing.assert_allclose(anchors, np.array([x - 1, 1 - x]) / sigma, rtol=1e-8)


@pytest.mark.parametrize("s_theta", [-1.0, 1.0])
def test_strong_ground_recovers_absolute_gauge_around_tilted_ring(s_theta: float) -> None:
    tiles, truth, umb = _make_ring_tiles(
        s_theta, np.random.default_rng(42), radius=140.0, tile_n=24, tilt=0.02,
    )
    # Put the analytic untwisted potential on the same vertex lattice as the tiles.
    step = np.asarray(tiles[0].step_zyx)
    origins = np.array([t.origin_zyx for t in tiles])
    lo = origins.min(axis=0)
    span = origins.max(axis=0) - lo + (np.array(tiles[0].shape_zyx) - 1) * step
    z, y, x = [a + h * np.arange(round(d / h) + 1) for a, h, d in zip(lo, step, span)]
    centers = umb(z)
    radius = np.hypot(
        y[None, :, None] - centers[:, 0, None, None],
        x[None, None, :] - centers[:, 1, None, None],
    )
    gauge = 8.25
    field = WindingField(
        w_tilde=(radius / 100.0 + gauge).astype(np.float32),
        origin_zyx=lo,
        span_zyx=span,
        s_theta=s_theta,
        curl_defect=np.zeros((2, 2, 2)),
        residual_defect=np.zeros((2, 2, 2)),
        coarse_origin_zyx=lo,
        coarse_spacing=4.0,
    )
    result = synchronize_wsm_tiles(
        tiles, umb, s_theta=s_theta, global_field=field,
        cfg=WSMSyncConfig(anchor_sigma=0.002, irls_iterations=60, enable_octant_split=False),
    )
    assert result.offset_stats["num_anchored"] == len(tiles)
    assert result.offset_stats["num_edges"] >= len(tiles)
    np.testing.assert_array_equal(result.signs, [sign for sign, _ in truth])
    np.testing.assert_allclose(result.offsets, [gauge - k for _, k in truth], atol=1e-5, rtol=0)
