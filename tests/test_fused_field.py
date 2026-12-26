"""Round trip from WSM fusion to query, VC3D encoding and spiral supervision."""
from __future__ import annotations

import json

import numpy as np
import pytest
import torch
import zarr

from vesuvius_windsync import (
    WindingField, WSMFusionConfig, WSMTileData, load_umbilicus, stream_fused_to_zarr,
)
from vesuvius_windsync.cli import main
from vesuvius_windsync.torch_supervision import WindingFieldSupervision


@pytest.fixture
def fused(tmp_path):
    umb_path = tmp_path / "umb.json"
    umb_path.write_text(json.dumps({"control_points": [
        {"z": z, "y": 16.0, "x": 70.0} for z in [0, 64]
    ]}))
    umb = load_umbilicus(umb_path)
    origin = (4, 8, 12)
    step = (2, 4, 2)
    iz, iy, ix = np.indices((5, 5, 7))
    # Cross the +/-pi branch at y=16, with an isolated coverage hole.
    theta = np.arctan2(8 + 4 * iy - 16, 12 + 2 * ix - 70) % (2 * np.pi)
    u = -2 + 0.05 * iz + 0.01 * iy + 0.4 * ix
    phi = (u - theta / (2 * np.pi)).astype(np.float32)
    fg = np.ones_like(u, dtype=bool)
    fg[2, 2, 2] = False
    tile = WSMTileData(origin, phi, np.ones_like(phi), fg, step)
    path = tmp_path / "fused.zarr"
    stream_fused_to_zarr(
        [tile], [1], [0], umb, s_theta=-1, out_zarr_path=path,
        grid_origin_zyx=origin, grid_shape_zyx=u.shape, step_zyx=step,
        cfg=WSMFusionConfig(chunk_shape=(3, 4, 5)), theta_refs=[np.pi],
    )
    return path, umb_path, u


def test_import_fused_geometry_and_holes(fused):
    path, umb_path, u = fused
    umb = load_umbilicus(umb_path)
    field = WindingField.from_fused_zarr(path, crop=(1, 5, 0, 5, 2, 7), stride=2)
    np.testing.assert_array_equal(field.origin_zyx, [6, 8, 16])
    np.testing.assert_array_equal(field.span_zyx, [4, 16, 8])
    np.testing.assert_allclose(field.w_tilde, u[1:5:2, ::2, 2::2], atol=4e-7)

    field = WindingField.from_fused_zarr(path)
    pts = np.array([[8, 16, 14], [8, 16, 15], [8, 16, 16], [8, 16, 24.01]])
    w, wt, theta = field.evaluate(pts, umb)
    assert wt[0] == pytest.approx(u[2, 2, 1], abs=4e-7)
    assert theta[0] == pytest.approx(np.pi)
    assert w[0] == pytest.approx(wt[0] - 0.5)
    assert np.isnan(w[1:]).all()
    assert np.isnan(field.evaluate_defect(pts)).all()
    with pytest.raises(ValueError, match="stride"):
        WindingField.from_fused_zarr(path, stride=0)
    with pytest.raises(ValueError, match="crop"):
        WindingField.from_fused_zarr(path, crop=(-1, 2, 1, 2, 1, 2))
    with pytest.raises(ValueError, match="covered"):
        WindingField.from_fused_zarr(path, crop=(2, 3, 2, 3, 2, 3))
    zarr.open_group(str(path), mode="a").attrs["step_zyx"] = [1.0, 0.0, 1.0]
    with pytest.raises(ValueError, match="geometry"):
        WindingField.from_fused_zarr(path)


def test_fused_cli_export_and_supervision(tmp_path, fused):
    path, umb_path, _ = fused
    npz = tmp_path / "field.npz"
    assert main(["import-fused", "--fused-zarr", str(path), "--out-field", str(npz)]) == 0
    field = WindingField.load(npz)
    umb = load_umbilicus(umb_path)
    sup = WindingFieldSupervision(npz, umb_path, device="cpu", z_range=(6, 10))
    assert len(sup.valid_points) == 2 * 5 * 7 - 1
    p = torch.tensor([[8., 15., 14.], [8., 16., 14.], [8., 16., 15.]])
    q = torch.tensor([[8., 17., 14.], [8., 16., 18.], [8., 16., 18.]])
    diff = sup.predict_relative(p, q).numpy()
    np.testing.assert_allclose(diff, field.predict_relative(p.numpy(), q.numpy(), umb), atol=2e-6)
    assert abs(diff[0]) < 0.02 and np.isfinite(diff[1]) and np.isnan(diff[2])
    assert len(WindingFieldSupervision(npz, umb_path, "cpu", z_range=(13, 20)).valid_points) == 0

    out = tmp_path / "out.ome.zarr"
    assert main(["export-zarr", "--field", str(npz), "--umbilicus", str(umb_path),
                 "--out-zarr", str(out), "--full-shape", "15", "26", "29",
                 "--chunk-size", "5", "--compression", "zlib"]) == 0
    group = zarr.open_group(str(out), mode="r")
    assert group.attrs["complete"] is True and group.attrs["s_theta"] == -1
    enc = group.attrs["encoding"]
    for level in (0, 1, 2):
        encoded = np.asarray(group[str(level)])
        pts = np.indices(encoded.shape).reshape(3, -1).T * (1 << level)
        expected = field.evaluate(pts, umb)[0].reshape(encoded.shape)
        valid = np.isfinite(expected)
        np.testing.assert_array_equal(encoded > 0, valid)
        decoded = encoded[valid] * enc["scale"] + enc["offset"]
        np.testing.assert_allclose(decoded, expected[valid], atol=1/512 + 1e-6)


def test_sparse_supervision_exact_vertices_do_not_touch_holes(tmp_path, fused):
    path, umb_path, _ = fused
    field = WindingField.from_fused_zarr(path)
    # A native 96-wide WSM axis cannot round-trip exactly through normalized
    # float32 coordinates. Make every alternate vertex a coverage boundary.
    field.w_tilde = np.ones((1, 1, 96), dtype=np.float32)
    field.w_tilde[..., 1::2] = np.nan
    field.span_zyx = np.array([0, 0, 190], dtype=float)
    npz = field.save(tmp_path / "sparse.npz")
    sup = WindingFieldSupervision(npz, umb_path, "cpu")
    assert len(sup.valid_points) == 48
    assert torch.all(sup._sample_w_tilde(sup.valid_points) == 1)
    assert torch.isnan(sup._sample_w_tilde(sup.valid_points + torch.tensor([0, 0, 1]))).all()


def test_fused_thin_crop_between_l2_planes(tmp_path, fused):
    path, umb_path, _ = fused
    npz = tmp_path / "plane.npz"
    assert main(["import-fused", "--fused-zarr", str(path), "--out-field", str(npz),
                 "--crop", "1", "2", "0", "5", "0", "7"]) == 0
    out = tmp_path / "plane.ome.zarr"
    assert main(["export-zarr", "--field", str(npz), "--umbilicus", str(umb_path),
                 "--out-zarr", str(out), "--full-shape", "15", "26", "29",
                 "--z-band", "6", "7", "--chunk-size", "5"]) == 0
    group = zarr.open_group(str(out), mode="r")
    for level, z_index in [("0", 6), ("1", 3)]:
        vol = np.asarray(group[level])
        assert np.count_nonzero(vol) == np.count_nonzero(vol[z_index]) > 0
    assert not np.asarray(group["2"]).any()
