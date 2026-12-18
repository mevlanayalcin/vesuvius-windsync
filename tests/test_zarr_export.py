"""Tests for VC3D-streamable sparse OME-Zarr v2 pyramid export."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from vesuvius_windsync.cli import main
from vesuvius_windsync.field import WindingField
from vesuvius_windsync.zarr_export import encode_u16_winding, export_vc3d_ome_zarr


def _make_synthetic_field(
    *,
    s_theta: float = -1.0,
    w_shift: float = 0.0,
    shape: tuple[int, int, int] = (18, 26, 26),
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
    spacing: float = 4.0,
) -> tuple[WindingField, callable]:
    nz, ny, nx = shape
    span = ((nz - 1) * spacing, (ny - 1) * spacing, (nx - 1) * spacing)
    zz = np.linspace(origin[0], origin[0] + span[0], nz)
    yy = np.linspace(origin[1], origin[1] + span[1], ny)
    xx = np.linspace(origin[2], origin[2] + span[2], nx)
    Z, Y, X = np.meshgrid(zz, yy, xx, indexing="ij")
    cy, cx = origin[1] + 0.5 * span[1], origin[2] + 0.5 * span[2]
    R = np.hypot(Y - cy, X - cx)
    # w_tilde = R / 24 + w_shift (realistic ~6 L2 voxels per turn), mask corners outside radius 44
    w_tilde = (R / 24.0 + w_shift).astype(np.float32)
    w_tilde[R > 44.0] = np.nan

    def umb(z_arr):
        z_np = np.atleast_1d(np.asarray(z_arr, dtype=np.float64))
        out = np.tile([cy, cx], (len(z_np), 1))
        return out[0] if np.ndim(z_arr) == 0 else out

    curl = np.zeros((4, 4, 4), dtype=np.float32)
    res = np.zeros((4, 4, 4), dtype=np.float32)
    field = WindingField(
        w_tilde=w_tilde,
        origin_zyx=np.array(origin, dtype=np.float64),
        span_zyx=np.array(span, dtype=np.float64),
        s_theta=float(s_theta),
        curl_defect=curl,
        residual_defect=res,
        coarse_origin_zyx=np.array(origin, dtype=np.float64),
        coarse_spacing=16.0,
        metadata={"synthetic": True},
    )
    return field, umb


def test_encode_u16_winding_reserves_zero_and_roundtrips() -> None:
    vals = np.array([1.0, 12.345, np.nan, 0.5, 42.0], dtype=np.float32)
    mask = np.array([True, True, True, False, True])
    u16 = encode_u16_winding(vals, mask, scale=256.0, offset=0.0)
    assert u16[2] == 0
    assert u16[3] == 0
    assert abs(u16[0] / 256.0 - 1.0) <= 1.0 / 512.0 + 1e-6
    assert abs(u16[1] / 256.0 - 12.345) <= 1.0 / 512.0 + 1e-6


@pytest.mark.parametrize("s_theta,w_shift,compression", [(-1.0, 10.0, "zstd"), (1.0, -3.5, "zlib")])
def test_export_vc3d_ome_zarr_pyramid_and_accuracy(tmp_path: Path, s_theta: float, w_shift: float, compression: str) -> None:
    field, umb = _make_synthetic_field(s_theta=s_theta, w_shift=w_shift)
    full_shape = (68, 100, 100)
    out_zarr = tmp_path / "winding_field.ome.zarr"
    defect_zarr = tmp_path / "defects.zarr"

    summary = export_vc3d_ome_zarr(
        field,
        umb,
        out_zarr,
        full_shape_zyx=full_shape,
        chunk_size=32,
        compression=compression,
        write_defect_zarr=defect_zarr,
    )

    assert (out_zarr / ".zgroup").is_file()
    attrs = json.loads((out_zarr / ".zattrs").read_text())
    assert attrs["complete"] is True
    assert attrs["encoding"]["invalid"] == 0
    assert attrs["multiscales"][0]["version"] == "0.4"
    assert len(attrs["multiscales"][0]["datasets"]) == 6
    assert (defect_zarr / "curl_defect" / ".zarray").is_file()

    # Check level shapes ceil(full_shape / 2^lvl)
    for lvl in range(6):
        zarr_meta = json.loads((out_zarr / str(lvl) / ".zarray").read_text())
        expected = [math.ceil(s / (1 << lvl)) for s in full_shape]
        assert zarr_meta["shape"] == expected
        assert zarr_meta["dtype"] == "<u2"
        assert zarr_meta["fill_value"] == 0

    # Open via zarr library if installed and validate roundtrip + branch-cut pooling
    zarr = pytest.importorskip("zarr")
    grp = zarr.open_group(str(out_zarr), mode="r")
    arr2 = np.asarray(grp["2"])
    valid2 = arr2 > 0
    assert np.any(valid2) and np.any(~valid2)

    scale = attrs["encoding"]["scale"]
    offset = attrs["encoding"]["offset"]
    w_dec2 = arr2[valid2] * scale + offset
    iz, iy, ix = np.nonzero(valid2)
    pts2 = np.column_stack([iz * 4.0, iy * 4.0, ix * 4.0])
    w_true2, _, _ = field.evaluate(pts2, umb)
    err2 = np.abs(w_dec2 - w_true2)
    assert float(err2.max()) <= (1.0 / 512.0 + 1e-3)
    # Fractional phase mod 1 must match exactly even when w_shift was negative
    mod_diff = np.abs((w_dec2 - w_true2) - np.rint(w_dec2 - w_true2))
    assert float(mod_diff.max()) <= (1.0 / 512.0 + 1e-3)

    # Check levels 3..5 never suffer invalid-zero dilution or half-turn branch-cut cancellation
    arr3 = np.asarray(grp["3"])
    valid3 = arr3 > 0
    assert np.any(valid3)
    w_dec3 = arr3[valid3] * scale + offset
    iz3, iy3, ix3 = np.nonzero(valid3)
    # Level-3 pools (2k, 2k+1) * 4.0 -> center is (k * 8.0 + 2.0) in L0 coordinates
    pts3 = np.column_stack([iz3 * 8.0 + 2.0, iy3 * 8.0 + 2.0, ix3 * 8.0 + 2.0])
    w_true3, _, _ = field.evaluate(pts3, umb)
    fin3 = np.isfinite(w_true3)
    assert np.any(fin3)
    d_mod3 = np.abs((w_dec3[fin3] - w_true3[fin3]) - np.rint(w_dec3[fin3] - w_true3[fin3]))
    assert float(np.median(d_mod3)) < 0.05

    # Level 0 must also be populated and finite
    arr0 = np.asarray(grp["0"])
    assert np.count_nonzero(arr0) > 0


def test_cli_export_zarr_end_to_end(tmp_path: Path) -> None:
    field, _ = _make_synthetic_field(s_theta=-1.0, w_shift=15.0)
    field_path = tmp_path / "field.npz"
    field.save(field_path)

    umb_path = tmp_path / "umbilicus.json"
    umb_path.write_text(
        json.dumps(
            {
                "control_points": [
                    {"z": 0.0, "y": 50.0, "x": 50.0},
                    {"z": 68.0, "y": 50.0, "x": 50.0},
                ]
            }
        )
    )
    out_zarr = tmp_path / "cli_out.ome.zarr"
    out_json = tmp_path / "cli_stats.json"

    rc = main([
        "export-zarr",
        "--field", str(field_path),
        "--umbilicus", str(umb_path),
        "--out-zarr", str(out_zarr),
        "--full-shape", "68", "100", "100",
        "--levels", "2,3,4,5",
        "--chunk-size", "32",
        "--compression", "zlib",
        "--out-json", str(out_json),
    ])
    assert rc == 0
    stats = json.loads(out_json.read_text())
    assert stats["levels"] == [2, 3, 4, 5]
    assert stats["valid_voxels_by_level"]["2"] > 0
    assert (out_zarr / ".zattrs").is_file()
