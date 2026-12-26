"""Shared-support seam comparisons and canonical tile-angle regressions."""

import numpy as np
import pytest

from scripts.wsm_seam_metrics import covered_stencil_mid, matched_seam_stats, tile_foreground_mid
from vesuvius_windsync.wsm_sync import (
    WSMTileData, _tile_crosses_umbilicus, compute_tile_theta_ref, lift_tile_angles,
)


def _tile(origin, shape):
    data = np.ones(shape, dtype=np.float32)
    return WSMTileData(origin, data, data, data.astype(bool))


def test_foreground_stencil_spans_tiles_and_excludes_air():
    tiles = [_tile((0, 0, 0), (3, 5, 3)), _tile((0, 0, 6), (3, 5, 3))]
    mask = tile_foreground_mid(tiles, (0, 0, 0), (3, 5, 6), 1)
    expected = np.zeros((5, 6), dtype=bool)
    expected[1:-1, 1:-1] = True
    np.testing.assert_array_equal(mask, expected)
    tiles[1].fg_mask[0, 2, 0] = False
    expected[2, 3] = False
    np.testing.assert_array_equal(tile_foreground_mid(tiles, (0, 0, 0), (3, 5, 6), 1), expected)
    weight = np.ones((3, 5, 6), dtype=np.float32)
    weight[2, 2, 3] = 1e-3
    np.testing.assert_array_equal(covered_stencil_mid(weight, 1e-3), expected)
    assert not tile_foreground_mid(tiles, (0, 0, 0), (3, 5, 6), 0).any()
    with pytest.raises(ValueError, match="stride-2"):
        tile_foreground_mid(tiles, (0, 0, 0.5), (3, 5, 6), 1)


def test_seam_comparison_intersects_finite_support():
    a = np.array([[1, 200, np.nan, 100]])
    b = np.array([[0.5, np.nan, 100, 0]])
    m = np.array([[True, True, True, False]])
    assert matched_seam_stats(a, b, m) == {
        "n_valid": 1, "upstream_p95": 1., "candidate_p95": 0.5, "relative_change_pct": -50.,
    }
    assert matched_seam_stats(a, b, m & False)["candidate_p95"] is None
    assert matched_seam_stats(a * 0, b, m)["relative_change_pct"] is None
    with pytest.raises(ValueError, match="2-D"):
        matched_seam_stats(a, b, m.T)


@pytest.mark.parametrize("center,radius", [
    ((1., 3.), 0.), ((40., 44.), 32.), ((-3., -4.), 5.),
    ((-3., -4.), np.nextafter(5., np.inf)), ((0., 0.), 100.),
])
def test_fast_exclusion_and_lift_match_full_grid(center, radius):
    t = _tile((0., 0., 0.), (4, 5, 7))

    def umb(z):
        return np.stack([center[0] - z, center[1] + z], axis=1)

    z, y, x = np.indices(t.shape_zyx) * 2.
    dy, dx = y - (center[0] - z), x - (center[1] + z)
    th = np.arctan2(dy, dx)
    valid = np.hypot(dy, dx) >= radius
    line = umb(z[:, 0, 0])
    inside = np.any(((line >= 0) & (line <= [8, 12])).all(axis=1))
    expected_cross = bool(inside or not valid.all())
    assert _tile_crosses_umbilicus(t, umb, radius) == expected_cross
    args = t.origin_zyx, t.shape_zyx, t.step_zyx, umb
    ref, crosses = compute_tile_theta_ref(*args, umb_exclude_radius=radius)
    lift, valid_out, crosses_lift = lift_tile_angles(*args, umb_exclude_radius=radius)
    assert crosses == crosses_lift == expected_cross
    np.testing.assert_array_equal(valid_out, valid)
    tv = th[valid] if valid.any() else th
    expected = np.arctan2(np.sin(tv).mean(), np.cos(tv).mean())
    assert ref == pytest.approx(expected, abs=1e-15)
    np.testing.assert_array_equal(lift, ref + np.arctan2(np.sin(th - ref), np.cos(th - ref)))
