"""Regression checks for standalone two-scroll benchmark measurements."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path
import subprocess
import sys

import numpy as np
import scipy.ndimage

from scripts.benchmark_wsm_v42_two_scrolls import eval_stitched_phi_at_zyx, eval_supported_fused, mask_uncovered_voxels
from scripts.wsm_benchmark_inputs import HFV4ContinuousCache, _list_objects
from scripts.wsm_benchmark_metrics import (
    eval_ray_scale_and_accuracy, measure_branch_cut_jump, paired_segment_delta, sample_segments,
)
from tests.test_zarr_export import _make_synthetic_field
from vesuvius_windsync.io import WindingStoreData
from vesuvius_windsync.wsm_sync import WSMTileData
from vesuvius_windsync.zarr_export import export_vc3d_ome_zarr


def test_benchmark_direct_cli_from_other_directory(tmp_path):
    bench = Path(__file__).resolve().parents[1] / "scripts/benchmark_wsm_v42_two_scrolls.py"
    result = subprocess.run(
        [sys.executable, "-W", "error", str(bench), "--help"],
        cwd=tmp_path, capture_output=True, text=True, check=True,
    )
    for option in ("--cache-dir", "--checkpoint", "--skip-hf", "--strong-anchor-only", "--workers",
                   "--screening-length"):
        assert option in result.stdout


def test_experimental_length_cannot_replace_standard_results(tmp_path):
    bench = Path(__file__).resolve().parents[1] / "scripts/benchmark_wsm_v42_two_scrolls.py"
    result = subprocess.run(
        [sys.executable, str(bench), "--scroll", "PHerc0139", "--cache-dir", str(tmp_path),
         "--screening-length", "12"],
        cwd=tmp_path, capture_output=True, text=True,
    )
    assert result.returncode == 2
    assert "requires --strong-anchor-only" in result.stderr
    assert not (tmp_path / "v42_two_scroll_out").exists()


def test_paired_scores_intersect_before_connected_component_selection():
    grid = np.zeros((5, 14, 3))
    grid[..., 2] = np.arange(14)
    segs = [("sheet", grid, np.ones((5, 14), bool))]

    def evaluator(gap, extra):
        def evaluate(pts):
            x = pts[:, 2]
            # The largest common island is x=4..9. Each standalone largest
            # component contains one of the two incompatible outer islands.
            w = np.where(x == gap, np.nan, np.where(x == extra, 200.0, x))
            return w, np.zeros(len(pts))
        return evaluate

    a = sample_segments(evaluator(3, 13), segs)
    b = sample_segments(evaluator(10, 0), segs)
    paired = paired_segment_delta(a, b, segs, s_theta_a=1, s_theta_b=1)
    assert paired["n_paired"] == 1
    assert paired["total_pts"] == 30
    assert paired["upstream"] == paired["candidate"]
    assert paired["median_delta_std"] == 0
    assert paired["bootstrap_ci95_median_delta"] == [0, 0]
    assert paired["b_better_count"] == 0


def test_pooled_ray_score_counts_exact_k5_and_adjacent_pairs():
    n = 120
    # The short rays have three crossings, so they can contribute only to k=1.
    lengths = np.repeat([3, 6], n)
    levels = np.concatenate([np.arange(k) for k in lengths])
    store = WindingStoreData(
        origin=np.zeros((2 * n, 3)), step=np.tile([0, 0, 1], (2 * n, 1)),
        seed_winding=np.zeros(2 * n), crossing_t=levels, crossing_level=levels,
        offsets=np.r_[0, np.cumsum(lengths)], shard_ray_counts=[2 * n], shard_names=["both"],
    )
    def predict(p, q):
        d = (q - p)[:, 2]
        return np.where(d == 5, 10, d)

    scored = eval_ray_scale_and_accuracy(predict, store, max_pairs=300)
    assert scored["adj_k1"]["n_pairs"] == 300
    assert scored["multi_k5"]["n_pairs"] == 120
    assert scored["pooled_k1_k5"]["n_pairs"] == 420
    assert scored["pooled_k1_k5"]["origin_slope"] == round((300 + 120 * 50) / (300 + 120 * 25), 4)


def test_theta0_requires_both_probes_on_tile_foreground():
    mask = np.ones((2, 17, 32), dtype=bool)
    mask[:, 0, :] = False
    tile = WSMTileData((0, -8, 0), np.zeros_like(mask), np.ones_like(mask), mask, step_zyx=(1, 1, 1))
    def audit():
        return measure_branch_cut_jump(
            lambda p: 0.125 * p[:, 1], 0.5, (0, 0), tiles=[tile], r_min=0, r_max=31,
        )

    assert audit() == {"n_probed": 240, "n_foreground": 0, "n_valid": 0}
    mask[:, 0, :16] = True
    result = audit()
    assert 100 < result["n_valid"] < 130
    assert result["jump_median"] == 2
    assert result["phase_seam_mismatch_median_wraps"] == 0


def test_sparse_stitch_sampler_matches_dense_finite_weight_reference():
    rng = np.random.default_rng(8)
    phi = rng.normal(size=(10, 10, 10)).astype(np.float32)
    phi[2:5, 4, 6] = np.nan
    idx = rng.uniform(0, 8.99, (4096, 3))
    idx[:2] = [[2, 4, 6], [2, 4, 5.004]]
    origin = np.array([2, 4, 9])
    xyz = (idx + origin) * 2 + 0.5
    reference = scipy.ndimage.map_coordinates(np.nan_to_num(phi), idx.T, order=1)
    mass = scipy.ndimage.map_coordinates(np.isfinite(phi).astype(np.float32), idx.T, order=1)
    reference[mass < 0.99] = np.nan
    values = eval_stitched_phi_at_zyx({"phi_96": phi, "origin_96_zyx": origin}, xyz)
    np.testing.assert_array_equal(values, reference)


def test_baseline_samples_l2_vertices_from_repo_export(tmp_path):
    field, umb = _make_synthetic_field(s_theta=1, w_shift=-3.5)
    out = tmp_path / "test.ome.zarr"
    export_vc3d_ome_zarr(
        field, umb, out, full_shape_zyx=(68, 100, 100), levels=(2,), chunk_size=16, compression="zlib",
    )
    cache = HFV4ContinuousCache(str(out), (0, 68, 0, 100, 0, 100), umb, s_theta=1)
    pts = np.array([[8, 44, 36], [24, 56, 40], [28, 60, 72]], dtype=float)
    np.testing.assert_allclose(cache.eval_w_total(pts), field.evaluate(pts, umb)[0], atol=1 / 512 + 1e-6)


def test_mesh_listing_follows_token_and_decodes_xml(monkeypatch):
    pages = [
        b'<ListBucketResult xmlns="http://s3"><Contents><Key>a&amp;b</Key></Contents>'
        b'<NextContinuationToken>1+2=</NextContinuationToken></ListBucketResult>',
        b'<ListBucketResult xmlns="http://s3"><Contents><Key>c</Key></Contents></ListBucketResult>',
    ]
    calls = []
    def fetch(url, timeout):
        calls.append(url)
        return BytesIO(pages.pop(0))

    monkeypatch.setattr("urllib.request.urlopen", fetch)
    assert list(_list_objects("a/")) == ["a&b", "c"]
    assert "continuation-token=1%2B2%3D" in calls[-1]


def test_out_of_volume_queries_are_missing_not_clamped():
    fused = {
        "u_tilde": np.zeros((3, 3, 3), dtype=np.float32),
        "origin_zyx": np.array([0.5, 0.5, 0.5]),
        "step_zyx": np.array([2.0, 2.0, 2.0]),
    }
    pts = np.array([[0.4, 1.0, 2.0], [2.0, 4.5, 2.0], [3.0, 1.5, 4.6]])
    w, u, _ = eval_supported_fused(fused, pts, lambda z: np.zeros((len(z), 2)), s_theta=1.0)
    np.testing.assert_array_equal(np.isfinite(w), [False, True, False])
    np.testing.assert_array_equal(np.isfinite(u), [False, True, False])


def test_uncovered_interpolation_does_not_fabricate_gauge_dependent_residuals():
    weights = np.ones((66, 3, 3), dtype=np.float32)
    weights[64, 0, 0] = 0
    weights[65, 0, 0] = np.nan
    pts = np.array([[63.75, 0.5, 0.5], [64.75, 0.5, 0.5], [64.25, 1.5, 1.5]])
    for shift in (0.0, 50.0):
        u = np.zeros_like(weights)
        u[weights > 0] = 1 + shift
        mask_uncovered_voxels(u, weights)
        fused = {"u_tilde": u, "origin_zyx": np.zeros(3), "step_zyx": np.ones(3)}
        _, values, _ = eval_supported_fused(fused, pts, lambda z: np.zeros((len(z), 2)), s_theta=1.0)
        np.testing.assert_array_equal(values - shift, [np.nan, np.nan, 1.0])
