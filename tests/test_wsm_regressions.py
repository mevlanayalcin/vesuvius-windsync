"""Boundary cases for the WSM overlap graph and Aniso-CG defect atlas."""
import json

import numpy as np

from vesuvius_windsync.aniso_v4 import AnisoV4Config, solve_fullrank_aniso_cg
from vesuvius_windsync.field import FieldConfig, WindingField, _extract_ray_intervals, purify_store_with_field
from vesuvius_windsync.io import WindingStoreData
from vesuvius_windsync.torch_supervision import WindingFieldSupervision
from vesuvius_windsync.wsm_bridge import solve_winding_field_from_wsm
from vesuvius_windsync.wsm_sync import (
    WSMSyncConfig,
    WSMTileData,
    build_overlap_graph,
    estimate_tile_signs,
    split_high_residual_tiles,
    weighted_huber_location,
)
from vesuvius_windsync.zarr_export import _write_defect_zarr_store


def _tile(x=0.0, dx=1.0, width=16):
    shape = (16, 16, width)
    phase = np.broadcast_to(np.arange(width, dtype=np.float32), shape)
    return WSMTileData((0, 0, x), phase, np.ones(shape, np.float32), np.ones(shape, bool), (1, 1, dx))


def test_duplicate_default_ids_do_not_merge_octant_sibling_groups():
    tiles = [_tile(), _tile(4)]
    children, signs, stats = split_high_residual_tiles(
        tiles, [1, -1], [0, 0], build_overlap_graph(tiles), {(0, 1): 1.0},
        cfg=WSMSyncConfig(enable_octant_split=True),
    )
    assert len(children) == 16
    assert len(set(stats["split_parent_ids"])) == 2
    for i, parent in enumerate(stats["split_parent_ids"]):
        sl = slice(i * 8, (i + 1) * 8)
        assert {t.parent_id for t in children[sl]} == {parent}
        assert np.all(signs[sl] == (1 if i == 0 else -1))


def test_overlap_allows_submillivoxel_jitter_but_rejects_accumulated_drift():
    large = _tile(width=96)
    jitter = _tile(x=5.0005, width=80)
    drift = _tile(x=5.0005, dx=1.00009, width=80)
    # The first voxel is within tolerance in both cases. The last drifts
    # by 0.00761 voxels in the second, even though the steps are close.
    for reverse in (False, True):
        pair = [large, jitter]
        if reverse:
            pair.reverse()
        (_, _, sl1, sl2), = build_overlap_graph(pair)
        inner, outer = (sl1, sl2) if reverse else (sl2, sl1)
        assert inner[-1] == slice(0, 80)
        assert outer[-1] == slice(5, 85)
        pair[0 if reverse else 1] = drift
        assert build_overlap_graph(pair) == []


def test_thinning_cannot_erase_all_positive_overlap_weights():
    weights = np.zeros(32770)
    weights[1::2] = 1.0
    assert weighted_huber_location(np.full(weights.size, 3.5), weights) == 3.5


def _umb(z):
    return np.full((len(z), 2), -100.0)


def test_nonoverlapping_global_field_does_not_create_phantom_ground_edges():
    data = np.zeros((2, 2, 2), np.float32)
    origin = np.full(3, 100.0)
    field = WindingField(data, origin, np.ones(3), 0.0, data, data, origin, 1.0)
    signs, stats = estimate_tile_signs([_tile()], [], global_field=field, umbilicus_fn=_umb)
    assert signs.tolist() == [1]
    assert stats["ground_edges"] == stats["edges"] == 0


def _one_interval_per_cell():
    shape = (2, 3, 4)
    step = np.array([20.0, 10.0, 5.0])
    origin = np.array([20.0, 30.0, 40.0])
    centers = origin + (np.indices(shape).reshape(3, -1).T + 0.5) * step
    n = len(centers)
    ray = np.array([0, 0, 1], np.float32)
    levels = np.arange(1, n + 1, dtype=np.int16)
    store = WindingStoreData(
        origin=(centers - 2 * ray).astype(np.float32),
        step=np.tile(ray, (n, 1)),
        seed_winding=np.zeros(n, np.int16),
        crossing_t=np.tile(np.array([0.0, 4.0], np.float32), n),
        crossing_level=np.column_stack([np.zeros_like(levels), levels]).ravel(),
        offsets=np.arange(0, 2 * n + 1, 2),
        shard_ray_counts=[n],
        shard_names=["rays"],
    )
    return store, origin, step, np.broadcast_to(ray, shape + (3,)), centers


def test_force_aniso_even_if_no_cell_has_enough_intervals_for_rank_estimate():
    store, origin, step, normals, _ = _one_interval_per_cell()
    shape = normals.shape[:3]
    for solver, expected in (("aniso_cg", "aniso_cg"), ("auto", "poisson"), ("poisson", "poisson")):
        result = solve_winding_field_from_wsm(
            store, _umb, normals, np.ones(shape), origin, step * shape,
            cfg=FieldConfig(s_theta=0.0, min_voxel_count=1, num_threads=2),
            v4_cfg=AnisoV4Config(
                device="cpu", refine_spacings=(10.0,), refine_steps=(1,),
                refine_lrs=(0.02,), refine_tp_weights=(0.002,),
            ),
            stage1_solver=solver,
        )
        assert result.stats["n_occ_cells"] == 0
        assert result.stats["resolved_stage1_solver"] == expected
        if solver == "aniso_cg":
            np.testing.assert_array_equal(result.field.metadata["defect_spacing_zyx"], step)


def test_aniso_defects_share_cell_centers_across_purification_and_export(tmp_path):
    store, origin, step, normals, centers = _one_interval_per_cell()
    shape = normals.shape[:3]
    levels = store.crossing_level[1::2]
    field, _ = solve_fullrank_aniso_cg(
        _extract_ray_intervals(store, _umb), _umb, normals,
        np.ones(shape), origin, step * shape, shape, s_theta=0.0, device="cpu",
    )
    # A zero potential makes each expected RMS equal to that ray's level jump.
    field.w_tilde.fill(0)
    purify_store_with_field(store, field, _umb, FieldConfig(min_voxel_count=1))
    np.testing.assert_array_equal(field.residual_defect, levels.reshape(shape))
    np.testing.assert_array_equal(field.coarse_origin_zyx, origin + 0.5 * step)
    path = tmp_path / "field.npz"
    field.save(path)
    loaded = WindingField.load(path)
    res, curl = loaded.evaluate_defect(centers)
    np.testing.assert_array_equal(res, levels)
    assert np.any(np.isfinite(curl))
    np.testing.assert_array_equal(curl, field.curl_defect.ravel())
    dest = tmp_path / "defect.zarr"
    _write_defect_zarr_store(dest, loaded, compression="none")
    attrs = json.loads((dest / ".zattrs").read_text())
    np.testing.assert_array_equal(attrs["coarse_origin_zyx"], centers[0])
    np.testing.assert_array_equal(attrs["defect_spacing_zyx"], step)

    # The first cell is the unique minimum. Vertices on its upper faces
    # already belong to the next cell, including exact half-step ties.
    umb_path = tmp_path / "umb.json"
    umb_path.write_text(json.dumps({"control_points": [{"z": z, "y": -100, "x": -100} for z in (0, 100)]}))
    sup = WindingFieldSupervision(path, umb_path, device="cpu", max_defect_quantile=0.0)
    np.testing.assert_array_equal(sup.valid_points.numpy(), origin[None])
    empty = WindingFieldSupervision(path, umb_path, device="cpu", z_range=(0.0, 5.0))
    assert not len(empty.valid_points)


def test_existing_saved_aniso_fields_keep_legacy_defect_grid(tmp_path):
    data = np.arange(8, dtype=np.float32).reshape(2, 2, 2)
    origin = np.ones(3)
    field = WindingField(
        data, origin, np.full(3, 12.0), 0.0, data, data, origin, 4.0,
        metadata={"solver": "aniso_cg", "node_spacing": [2.0, 4.0, 6.0]},
    )
    path = tmp_path / "legacy.npz"
    field.save(path)
    residual, curl = WindingField.load(path).evaluate_defect([origin + 4])
    np.testing.assert_array_equal(residual, [7.0])
    np.testing.assert_array_equal(curl, [7.0])
