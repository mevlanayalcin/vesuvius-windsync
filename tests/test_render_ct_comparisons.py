"""Unit tests for scripts/render_ct_comparisons.py: zarr slab reader, branch-cut-free contours, rendering."""
from __future__ import annotations

import gzip
import json
import math
from pathlib import Path
import sys
import types
import zlib

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
for candidate in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if candidate not in sys.path:
        sys.path.insert(0, candidate)

import render_ct_comparisons as rcc  # noqa: E402


# --------------------------------------------------------------------------------------
# Synthetic zarr writers
# --------------------------------------------------------------------------------------


def _encode_chunk(block: np.ndarray, compressor: dict | None) -> bytes:
    raw = np.ascontiguousarray(block).tobytes()
    if compressor is None:
        return raw
    if compressor["id"] == "zlib":
        return zlib.compress(raw)
    if compressor["id"] == "gzip":
        return gzip.compress(raw)
    raise AssertionError(f"unsupported test compressor {compressor}")


def write_zarr_array(
    root: Path,
    data: np.ndarray,
    *,
    chunks: tuple[int, int, int],
    dimension_separator: str = ".",
    compressor: dict | None = None,
    skip_chunks: tuple[tuple[int, int, int], ...] = (),
) -> Path:
    """Write a v2 ``.zarray`` directory the way zarr-python would, minus the dependency."""
    root.mkdir(parents=True, exist_ok=True)
    (root / ".zarray").write_text(
        json.dumps(
            {
                "zarr_format": 2,
                "shape": list(data.shape),
                "chunks": list(chunks),
                "dtype": "|u1",
                "compressor": compressor,
                "fill_value": 0,
                "order": "C",
                "filters": None,
                "dimension_separator": dimension_separator,
            }
        )
    )
    counts = [math.ceil(size / chunk) for size, chunk in zip(data.shape, chunks)]
    for iz in range(counts[0]):
        for iy in range(counts[1]):
            for ix in range(counts[2]):
                if (iz, iy, ix) in skip_chunks:
                    continue
                block = data[
                    iz * chunks[0] : (iz + 1) * chunks[0],
                    iy * chunks[1] : (iy + 1) * chunks[1],
                    ix * chunks[2] : (ix + 1) * chunks[2],
                ]
                key = dimension_separator.join(str(i) for i in (iz, iy, ix))
                path = root / key
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(_encode_chunk(block, compressor))
    return root


def write_ome_zarr(root: Path, levels: dict[str, np.ndarray], *, chunks: tuple[int, int, int]) -> Path:
    """Write a multiscale group: ``root/.zgroup`` + ``root/.zattrs`` + one array per level."""
    root.mkdir(parents=True, exist_ok=True)
    (root / ".zgroup").write_text(json.dumps({"zarr_format": 2}))
    (root / ".zattrs").write_text(
        json.dumps({"multiscales": [{"version": "0.4", "datasets": [{"path": name} for name in levels]}]})
    )
    for name, data in levels.items():
        write_zarr_array(root / name, data, chunks=chunks)
    return root


def ramp_volume(shape: tuple[int, int, int]) -> np.ndarray:
    """Exact linear ramp, so trilinear interpolation has a closed form."""
    z, y, x = np.meshgrid(*[np.arange(size) for size in shape], indexing="ij")
    return (4 * z + 2 * y + x).astype(np.uint8)


# --------------------------------------------------------------------------------------
# ZarrVolumeSlabReader
# --------------------------------------------------------------------------------------


def test_reader_reads_dot_separated_chunks(tmp_path: Path) -> None:
    data = np.random.default_rng(0).integers(0, 256, size=(10, 20, 20), dtype=np.uint8)
    path = write_zarr_array(tmp_path / "ct", data, chunks=(4, 8, 8))

    reader = rcc.ZarrVolumeSlabReader(path)

    assert reader.shape == (10, 20, 20)
    assert reader.chunks == (4, 8, 8)
    assert reader.array_dir == path
    full = reader.read_slice_zyx(7, 0, 20, 0, 20)
    np.testing.assert_array_equal(full, data[7].astype(np.float32))
    window = reader.read_slice_zyx(3, 5, 17, 2, 13)
    np.testing.assert_array_equal(window, data[3, 5:17, 2:13].astype(np.float32))


def test_reader_reads_slash_separated_chunks(tmp_path: Path) -> None:
    data = np.random.default_rng(1).integers(0, 256, size=(6, 12, 12), dtype=np.uint8)
    path = write_zarr_array(tmp_path / "ct", data, chunks=(2, 5, 5), dimension_separator="/")

    assert (path / "1" / "2" / "1").is_file()
    reader = rcc.ZarrVolumeSlabReader(path)

    np.testing.assert_array_equal(reader.read_slice_zyx(5, 0, 12, 0, 12), data[5].astype(np.float32))


def test_reader_missing_chunk_reads_zero(tmp_path: Path) -> None:
    data = np.full((4, 8, 8), 7, dtype=np.uint8)
    path = write_zarr_array(tmp_path / "ct", data, chunks=(2, 4, 4), skip_chunks=((1, 1, 0),))

    reader = rcc.ZarrVolumeSlabReader(path)
    plane = reader.read_slice_zyx(2, 0, 8, 0, 8)

    np.testing.assert_array_equal(plane[4:8, 0:4], np.zeros((4, 4), dtype=np.float32))
    np.testing.assert_array_equal(plane[0:4, 0:4], np.full((4, 4), 7.0, dtype=np.float32))


def test_reader_handles_empty_chunk_file(tmp_path: Path) -> None:
    data = np.full((2, 4, 4), 3, dtype=np.uint8)
    path = write_zarr_array(tmp_path / "ct", data, chunks=(2, 4, 4))
    (path / "0.0.0").write_bytes(b"")

    reader = rcc.ZarrVolumeSlabReader(path)

    np.testing.assert_array_equal(reader.read_slice_zyx(0, 0, 4, 0, 4), np.zeros((4, 4), dtype=np.float32))


def test_reader_decodes_zlib_chunks(tmp_path: Path) -> None:
    data = np.arange(4 * 6 * 6, dtype=np.uint8).reshape(4, 6, 6)
    path = write_zarr_array(tmp_path / "ct", data, chunks=(2, 3, 3), compressor={"id": "zlib", "level": 1})

    reader = rcc.ZarrVolumeSlabReader(path)

    np.testing.assert_array_equal(reader.read_slice_zyx(1, 0, 6, 0, 6), data[1].astype(np.float32))


def test_reader_decodes_gzip_chunks(tmp_path: Path) -> None:
    data = np.arange(4 * 6 * 6, dtype=np.uint8).reshape(4, 6, 6)
    path = write_zarr_array(tmp_path / "ct", data, chunks=(2, 3, 3), compressor={"id": "gzip", "level": 1})

    reader = rcc.ZarrVolumeSlabReader(path)

    np.testing.assert_array_equal(reader.read_slice_zyx(1, 0, 6, 0, 6), data[1].astype(np.float32))


def test_reader_truncated_chunk_pads_missing_values_with_zero(tmp_path: Path) -> None:
    data = np.arange(2 * 4 * 4, dtype=np.uint8).reshape(2, 4, 4)
    path = write_zarr_array(tmp_path / "ct", data, chunks=(2, 4, 4))
    (path / "0.0.0").write_bytes((path / "0.0.0").read_bytes()[:5])

    reader = rcc.ZarrVolumeSlabReader(path)
    plane = reader.read_slice_zyx(0, 0, 4, 0, 4)

    expected = np.zeros(16, dtype=np.float32)
    expected[:5] = data[0].reshape(-1)[:5].astype(np.float32)
    np.testing.assert_array_equal(plane, expected.reshape(4, 4))


def test_reader_selects_preferred_ome_scale(tmp_path: Path) -> None:
    fine = np.zeros((4, 32, 32), dtype=np.uint8)
    coarse = np.ones((2, 8, 8), dtype=np.uint8)
    root = write_ome_zarr(tmp_path / "ome", {"0": fine, "2": coarse}, chunks=(2, 8, 8))

    default = rcc.ZarrVolumeSlabReader(root)
    fine_reader = rcc.ZarrVolumeSlabReader(root, preferred_scales=("0",))

    assert default.shape == (2, 8, 8)
    assert default.read_slice_zyx(0, 0, 8, 0, 8).max() == 1.0
    assert fine_reader.shape == (4, 32, 32)


def test_reader_rejects_missing_zarray(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        rcc.ZarrVolumeSlabReader(tmp_path / "absent")


def test_trilinear_matches_analytic_ramp(tmp_path: Path) -> None:
    data = ramp_volume((8, 16, 16))
    reader = rcc.ZarrVolumeSlabReader(write_zarr_array(tmp_path / "ct", data, chunks=(3, 5, 7)))
    rng = np.random.default_rng(3)
    points = np.stack(
        [
            rng.uniform(0.0, 7.0, 64),
            rng.uniform(0.0, 15.0, 64),
            rng.uniform(0.0, 15.0, 64),
        ],
        axis=1,
    )

    sampled = reader.sample_trilinear(points)

    expected = 4.0 * points[:, 0] + 2.0 * points[:, 1] + points[:, 2]
    np.testing.assert_allclose(sampled, expected, atol=1e-3)


def test_trilinear_voxel_centres_and_outside(tmp_path: Path) -> None:
    data = ramp_volume((4, 6, 6))
    reader = rcc.ZarrVolumeSlabReader(write_zarr_array(tmp_path / "ct", data, chunks=(2, 4, 4)))

    assert float(reader.sample_trilinear(np.array([1.0, 2.0, 3.0]))) == float(data[1, 2, 3])
    assert float(reader.sample_trilinear(np.array([0.0, 0.0, 5.0]))) == float(data[0, 0, 5])
    assert float(reader.sample_trilinear(np.array([-3.0, 2.0, 2.0]))) == 0.0
    assert float(reader.sample_trilinear(np.array([1.0, 2.0, 99.0]))) == 0.0


def test_trilinear_non_finite_coordinates_sample_zero(tmp_path: Path) -> None:
    data = ramp_volume((4, 6, 6))
    reader = rcc.ZarrVolumeSlabReader(write_zarr_array(tmp_path / "ct", data, chunks=(2, 4, 4)))

    sampled = reader.sample_trilinear(np.array([[np.nan, 2.0, 3.0], [1.0, 2.0, 3.0]]))

    np.testing.assert_array_equal(sampled, np.array([0.0, float(data[1, 2, 3])], dtype=np.float32))


def test_read_slice_pads_outside_volume(tmp_path: Path) -> None:
    data = np.full((3, 5, 5), 9, dtype=np.uint8)
    reader = rcc.ZarrVolumeSlabReader(write_zarr_array(tmp_path / "ct", data, chunks=(2, 3, 3)))

    padded = reader.read_slice_zyx(1, -2, 7, -1, 6)

    assert padded.shape == (9, 7)
    np.testing.assert_array_equal(padded[2:7, 1:6], np.full((5, 5), 9.0, dtype=np.float32))
    assert float(padded[0, 0]) == 0.0


# --------------------------------------------------------------------------------------
# Branch-cut-free integer winding contours
# --------------------------------------------------------------------------------------


def spiral_winding_field(
    shape: tuple[int, int],
    *,
    dr: float,
    centre: tuple[float, float],
) -> np.ndarray:
    """Analytic shifted-radius winding field ``W = (r - theta * dr / 2pi) / dr``."""
    ys, xs = np.meshgrid(np.arange(shape[0], dtype=np.float64), np.arange(shape[1], dtype=np.float64), indexing="ij")
    dy, dx = ys - centre[0], xs - centre[1]
    theta = np.arctan2(dy, dx) % (2.0 * np.pi)
    return (np.hypot(dy, dx) - theta * dr / (2.0 * np.pi)) / dr


def test_integer_level_mask_selects_integers_not_half_windings() -> None:
    values = np.array([0.0, 1.0, 2.0, 0.5, 1.5, 2.5, 0.25, 1.0 + 1e-9])

    mask = rcc.integer_level_mask(values, tol=1e-6)

    np.testing.assert_array_equal(mask, [True, True, True, False, False, False, False, True])


def test_extract_contours_matches_analytic_spiral_without_branch_cut_ticks() -> None:
    dr, centre = 12.0, (60.0, 60.0)
    field = spiral_winding_field((120, 120), dr=dr, centre=centre)

    contours = rcc.extract_integer_winding_contours(field, level_tol=0.1)

    assert contours, "expected integer level contours"
    assert min(contours) >= 0
    for level, segments in contours.items():
        for segment in segments:
            assert segment.ndim == 2 and segment.shape[1] == 2
            sampled = rcc.sample_field_bilinear(field, segment[:, 0], segment[:, 1])
            np.testing.assert_allclose(sampled, np.full(sampled.shape, float(level)), atol=0.02)
            # A branch-cut artifact is a purely radial tick: near-constant angle, wide radius.
            radius = np.hypot(segment[:, 0] - centre[1], segment[:, 1] - centre[0])
            angle = np.unwrap(np.arctan2(segment[:, 1] - centre[0], segment[:, 0] - centre[1]))
            assert not (np.ptp(angle) < 1e-3 and np.ptp(radius) > 2.0)


def test_extract_contours_circles_for_radial_field() -> None:
    dr, centre = 10.0, (50.0, 50.0)
    ys, xs = np.meshgrid(np.arange(100.0), np.arange(100.0), indexing="ij")
    radial = np.hypot(ys - centre[0], xs - centre[1]) / dr

    contours = rcc.extract_integer_winding_contours(radial, level_tol=0.1)

    for level in (1, 2, 3, 4):
        assert level in contours
    for level, segments in contours.items():
        for segment in segments:
            radius = np.hypot(segment[:, 0] - centre[1], segment[:, 1] - centre[0])
            np.testing.assert_allclose(radius, np.full(radius.shape, level * dr), atol=0.35)


def test_extract_contours_respects_level_range_and_min_points() -> None:
    field = spiral_winding_field((100, 100), dr=12.0, centre=(50.0, 50.0))

    limited = rcc.extract_integer_winding_contours(field, level_range=(1, 2))
    strict = rcc.extract_integer_winding_contours(field, min_points=10_000)

    assert sorted(limited) == [1, 2]
    assert strict == {}


def test_extract_contours_rejects_non_2d_and_handles_empty() -> None:
    with pytest.raises(ValueError):
        rcc.extract_integer_winding_contours(np.zeros((3, 3, 3)))
    assert rcc.extract_integer_winding_contours(np.zeros((0, 0))) == {}
    assert rcc.extract_integer_winding_contours(np.full((4, 4), np.nan)) == {}


def test_winding_phase_field_is_periodic_across_branch_cut() -> None:
    left = rcc.winding_phase_field(np.array([3.0 - 1e-9]))
    right = rcc.winding_phase_field(np.array([4.0 + 1e-9]))

    np.testing.assert_allclose(left, right, atol=1e-6)


# --------------------------------------------------------------------------------------
# Spiral helpers, crop statistics
# --------------------------------------------------------------------------------------


class _SyntheticSliceTransform:
    """Inverse of :class:`_SyntheticSpiralTransform`: spiral ``(z, y, x)`` back to volume zyx."""

    def __init__(self, owner: "_SyntheticSpiralTransform") -> None:
        self._owner = owner

    def __call__(self, spiral_zyx: torch.Tensor) -> torch.Tensor:
        centre_y, centre_x = self._owner.centre(spiral_zyx[..., 0])
        offset_x = -spiral_zyx[..., 2] if self._owner.flip_x else spiral_zyx[..., 2]
        return torch.stack(
            [spiral_zyx[..., 0], spiral_zyx[..., 1] + centre_y, offset_x + centre_x], dim=-1
        )


class _SyntheticSpiralTransform:
    """Offset-only umbilicus transform with a z-dependent centre: fast, exact, pyro-free."""

    def __init__(self, *, centre_yx: tuple[float, float], wobble: float = 25.0, flip_x: bool = False) -> None:
        self._centre_y, self._centre_x = centre_yx
        self._wobble = wobble
        self.flip_x = bool(flip_x)

    def centre(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            self._centre_y + self._wobble * torch.sin(z / 50.0),
            torch.full_like(z, self._centre_x),
        )

    def __call__(self, zyx: torch.Tensor) -> torch.Tensor:
        centre_y, centre_x = self.centre(zyx[..., 0])
        offset_x = zyx[..., 2] - centre_x
        if self.flip_x:
            offset_x = -offset_x
        return torch.stack([zyx[..., 0], zyx[..., 1] - centre_y, offset_x], dim=-1)

    @property
    def inv(self) -> _SyntheticSliceTransform:
        return _SyntheticSliceTransform(self)


def synthetic_spiral_fitting() -> dict:
    """Mirror of ``sample_spiral.get_theta_and_radii`` without importing upstream."""

    def get_theta_and_radii(relative_yx: torch.Tensor, dr_per_winding: torch.Tensor):
        theta = torch.atan2(relative_yx[..., 0], relative_yx[..., 1]) % (2.0 * np.pi)
        radius = torch.linalg.norm(relative_yx, dim=-1)
        return theta, radius, (radius - theta / (2.0 * np.pi) * dr_per_winding).clamp(min=0.0)

    return {"get_theta_and_radii": get_theta_and_radii}


def synthetic_model(
    *, label: str = "baseline", dr: float = 12.0, centre_yx=(160.0, 150.0), flip_x: bool = False
) -> rcc.SpiralModel:
    return rcc.SpiralModel(
        label=label,
        checkpoint=Path(f"{label}.ckpt"),
        sf=synthetic_spiral_fitting(),
        transform=_SyntheticSpiralTransform(centre_yx=centre_yx, flip_x=flip_x),
        dr_per_winding=dr,
        z_begin=0.0,
        z_end=39.0,
        theta_yx_order="sin_cos",
    )


def synthetic_ct_volume(shape: tuple[int, int, int], *, dr: float, centre_yx=(160.0, 150.0)) -> np.ndarray:
    """Papyrus-like volume: bright sheet centre lines with fibre texture along theta."""
    model = synthetic_model(dr=dr, centre_yx=centre_yx)
    z, y, x = np.meshgrid(
        np.arange(shape[0], dtype=np.float32),
        np.arange(shape[1], dtype=np.float32),
        np.arange(shape[2], dtype=np.float32),
        indexing="ij",
    )
    centre_y, centre_x = model.transform.centre(torch.from_numpy(z))
    dy, dx = y - centre_y.numpy(), x - centre_x.numpy()
    theta = (np.arctan2(dy, dx) % (2.0 * np.pi)).astype(np.float32)
    winding = (np.hypot(dy, dx) - theta * dr / (2.0 * np.pi)) / dr
    sheets = np.clip(1.0 - np.abs(winding - np.rint(winding)) / 0.22, 0.0, 1.0)
    fibres = 0.55 + 0.45 * np.sin(0.55 * z + 2.0 * theta)
    gain = 0.35 + 0.65 * np.exp(-(((winding - 4.0) / 1.0) ** 2))
    return np.clip(255.0 * sheets * fibres * gain, 0.0, 255.0).astype(np.uint8)


def test_verify_theta_order_detects_sin_cos_convention() -> None:
    model = synthetic_model()
    probes = rcc.spiral_probe_points(
        lambda z: np.stack([np.full(np.size(z), 160.0), np.full(np.size(z), 150.0)], axis=-1),
        [4.0, 12.0],
        radius=120.0,
    )

    order, errors = rcc.verify_theta_order(model, probes, torch.device("cpu"))

    assert order == "sin_cos"
    assert errors["sin_cos"] < 1e-3
    assert errors["cos_sin"] > 10.0


def test_relative_yx_matches_upstream_get_winding_xy_flip() -> None:
    theta = np.linspace(-1.0, 3.0, 17)
    radius = np.linspace(10.0, 60.0, 17)
    cos_sin = np.stack([np.cos(theta), np.sin(theta)], axis=-1) * radius[:, None]

    np.testing.assert_allclose(
        rcc.relative_yx_from_theta(theta, radius, order="sin_cos"), cos_sin[..., ::-1], atol=1e-12
    )
    np.testing.assert_allclose(
        rcc.relative_yx_from_theta(theta, radius, order="cos_sin"), cos_sin, atol=1e-12
    )


def test_verify_theta_order_and_inverse_round_trip_handle_anticlockwise_flip() -> None:
    model = synthetic_model(flip_x=True)
    probes = rcc.spiral_probe_points(
        lambda z: np.stack([np.full(np.size(z), 160.0), np.full(np.size(z), 150.0)], axis=-1),
        [4.0, 12.0],
        radius=120.0,
    )

    order, errors = rcc.verify_theta_order(model, probes, torch.device("cpu"))
    spiral = rcc.build_spiral_grid(np.array([7.0]), np.linspace(0.1, 2.0, 9), 2.0, model.dr_per_winding)
    sample = rcc.spiral_quantities(
        model, rcc.spiral_points_to_slice(model, spiral, torch.device("cpu")), torch.device("cpu")
    )

    assert order == "sin_cos"
    assert errors["sin_cos"] < 1e-3
    assert errors["cos_sin"] > 10.0
    np.testing.assert_allclose(sample.winding, 2.0, atol=1e-4)
    np.testing.assert_allclose(sample.theta, np.linspace(0.1, 2.0, 9), atol=1e-4)


def test_build_spiral_grid_matches_radius_formula() -> None:
    grid = rcc.build_spiral_grid(np.array([5.0, 6.0]), np.array([0.0, np.pi / 2]), 3.0, 12.0)

    assert grid.shape == (4, 3)
    theta = np.array([[0.0, np.pi / 2]])
    radius = (3.0 + theta / (2.0 * np.pi)) * 12.0
    np.testing.assert_allclose(grid.reshape(2, 2, 3)[0, :, 1], np.sin(theta[0]) * radius[0])
    np.testing.assert_allclose(grid.reshape(2, 2, 3)[0, :, 2], np.cos(theta[0]) * radius[0])
    np.testing.assert_allclose(grid.reshape(2, 2, 3)[:, :, 0], np.array([[5.0, 5.0], [6.0, 6.0]]))


def test_build_spiral_grid_is_continuous_across_theta_branch_cut() -> None:
    grid = rcc.build_spiral_grid(np.array([5.0]), np.array([-1e-9, 1e-9, 2.0 * np.pi - 1e-9, 2.0 * np.pi + 1e-9]), 3.0, 12.0)

    np.testing.assert_allclose(grid[0], grid[1], atol=1e-6)
    np.testing.assert_allclose(grid[2], grid[3], atol=1e-6)


def test_spiral_points_to_slice_round_trips() -> None:
    model = synthetic_model()
    spiral = rcc.build_spiral_grid(np.array([7.0]), np.linspace(0.1, 2.0, 5), 2.0, model.dr_per_winding)
    world = rcc.spiral_points_to_slice(model, spiral, torch.device("cpu"))
    sample = rcc.spiral_quantities(model, world, torch.device("cpu"))

    np.testing.assert_allclose(world[:, 0], 7.0, atol=1e-4)
    np.testing.assert_allclose(sample.winding, 2.0, atol=1e-4)


def test_relative_pair_residuals_excludes_branch_cut_pairs() -> None:
    theta_first = np.array([0.10, 6.20, 0.10])
    theta_second = np.array([0.20, 0.15, 2.90])
    winding_first = np.array([2.00, 2.00, 2.00])
    winding_second = np.array([2.05, 2.05, 2.50])
    gt_delta = np.array([0.06, 0.05, 0.50])

    residuals, cut_pairs = rcc.relative_pair_residuals(theta_first, theta_second, winding_first, winding_second, gt_delta)

    assert cut_pairs == 1
    np.testing.assert_allclose(residuals, np.array([0.01, 0.0]))


def test_winding_jump_fraction_counts_seam_only() -> None:
    smooth = np.linspace(0.0, 0.3, 12).reshape(3, 4)
    torn = smooth.copy()
    torn[:, 2:] += 1.0

    assert rcc.winding_jump_fraction(smooth) == 0.0
    assert 0.0 < rcc.winding_jump_fraction(torn) < 0.5
    assert rcc.winding_jump_fraction(np.zeros((1, 1))) == 0.0


def test_crop_winding_stats_is_zero_for_a_consistent_sheet() -> None:
    model = synthetic_model(dr=12.0)
    centre_y, centre_x = (float(value) for value in model.transform.centre(torch.tensor([10.0])))
    points = []
    for angle in (0.3, 1.1, 2.4):
        radius = (3.0 + angle / (2.0 * np.pi)) * 12.0
        points.append(
            rcc.GroundTruthPoint(
                zyx=(10.0, centre_y + radius * np.sin(angle), centre_x + radius * np.cos(angle)),
                winding=3.0,
                collection="sheet_a",
            )
        )
    grid = np.linspace(0.0, 1.0, 8).reshape(2, 4) + 3.0

    stats = rcc.crop_winding_stats(model, winding_grid=grid, points=points, device=torch.device("cpu"))

    assert stats.pairs == 3
    assert stats.median_abs_residual < 1e-4
    assert "jumps" in stats.title()


def test_load_ground_truth_points_and_nearby_filter(tmp_path: Path) -> None:
    payload = {
        "vc_pointcollections_json_version": "1",
        "collections": {
            "sheet_a": {
                "points": {
                    "p0": {"p": [150.0, 160.0, 10.0], "wind_a": 3.0},
                    "p1": {"p": [151.0, 160.0, 10.5], "wind_a": 3.0},
                }
            }
        },
    }
    path = tmp_path / "relative_windings.json"
    path.write_text(json.dumps(payload))

    points = rcc.load_ground_truth_points(path)
    nearby = rcc.nearby_ground_truth(points, z=10.0, z_tol=1.0, bounds=(155.0, 165.0, 145.0, 155.0))
    distant = rcc.nearby_ground_truth(points, z=100.0, z_tol=1.0, bounds=(155.0, 165.0, 145.0, 155.0))

    assert len(points) == 2
    assert points[0].zyx == (10.0, 160.0, 150.0)
    assert rcc.collection_pairs(points) == [(0, 1)]
    assert len(nearby) == 2
    assert distant == []

    same_path = tmp_path / "same_windings.json"
    same_path.write_text(json.dumps({
        "collections": {
            "sheet_b": {
                "points": {
                    "q0": {"p": [150.0, 160.0, 10.0], "wind_a": None},
                    "q1": {"p": [152.0, 160.0, 10.0], "wind_a": None},
                }
            }
        }
    }))
    same_pts = rcc.load_ground_truth_points(same_path)
    assert len(same_pts) == 2 and same_pts[0].winding == 0.0 and same_pts[1].winding == 0.0


def test_load_ground_truth_line_points_converts_l0_and_skips_malformed(tmp_path: Path) -> None:
    path = tmp_path / "slice_lines.json"
    # ``load_ground_truth_points`` subsamples ``line_points[::20]``.
    line_points = (
        [{"position": [4.0, 8.0, 12.0]}]
        + [[0.0, 0.0, 0.0]] * 19
        + [[8.0, 16.0, 24.0]]
        + [[0.0, 0.0, 0.0]] * 19
        + [{"missing": 1}]
    )
    path.write_text(json.dumps({"name": "line_a", "line_points": line_points}))

    points = rcc.load_ground_truth_points(path)

    assert [point.zyx for point in points] == [(3.0, 2.0, 1.0), (6.0, 4.0, 2.0)]
    assert {point.collection for point in points} == {"line_a"}


def test_crop_bounds_stays_inside_volume_for_off_centre_and_tiny_radii() -> None:
    y0, y1, x0, x1 = rcc.crop_bounds((500.0, -10.0), 50, (4, 20, 30))
    assert 0 <= y0 < y1 <= 20
    assert 0 <= x0 < x1 <= 30

    y0, y1, x0, x1 = rcc.crop_bounds((10.0, 10.0), 0, (4, 20, 30))
    assert (y0, y1, x0, x1) == (10, 11, 10, 11)


def test_strip_z_window_clamps_to_ct_depth(tmp_path: Path) -> None:
    data = np.zeros((40, 8, 8), dtype=np.uint8)
    reader = rcc.ZarrVolumeSlabReader(write_zarr_array(tmp_path / "ct", data, chunks=(8, 8, 8)))

    window = rcc.strip_z_window(reader, z_centre=38.0, half_z=6.0)
    middle = rcc.strip_z_window(reader, z_centre=20.0, half_z=4.0)
    beyond = rcc.strip_z_window(reader, z_centre=500.0, half_z=6.0)

    assert window.max() == 39.0
    np.testing.assert_allclose(middle, np.arange(16.0, 25.0))
    assert beyond.size > 0
    assert beyond.min() >= 0.0
    assert beyond.max() == 39.0


def test_sample_unrolled_strip_prefers_sheet_centre(tmp_path: Path) -> None:
    data = synthetic_ct_volume((40, 320, 320), dr=12.0)
    reader = rcc.ZarrVolumeSlabReader(write_zarr_array(tmp_path / "ct", data, chunks=(8, 128, 128)))
    model = synthetic_model(dr=12.0)
    theta = np.linspace(0.2, 2.0, 64)

    on_sheet = rcc.sample_unrolled_strip(
        reader, model, z_values=np.arange(10.0, 13.0), theta_values=theta, winding=4.0, device=torch.device("cpu")
    )
    between = rcc.sample_unrolled_strip(
        reader, model, z_values=np.arange(10.0, 13.0), theta_values=theta, winding=4.5, device=torch.device("cpu")
    )

    assert on_sheet.shape == (3, 64)
    assert float(on_sheet.mean()) > 20.0
    assert float(between.mean()) < 0.25 * float(on_sheet.mean())
    assert abs(rcc.auto_winding(reader, model, z_centre=11.0, device=torch.device("cpu"), candidates=np.arange(0.0, 8.0)) - 4.0) <= 0.05


# --------------------------------------------------------------------------------------
# End-to-end rendering (stub transform + synthetic CT, no GPU, no upstream repo)
# --------------------------------------------------------------------------------------


def test_render_figures_end_to_end(tmp_path: Path) -> None:
    dr = 12.0
    centre = (160.0, 150.0)
    data = synthetic_ct_volume((40, 320, 320), dr=dr, centre_yx=centre)
    reader = rcc.ZarrVolumeSlabReader(write_zarr_array(tmp_path / "ct", data, chunks=(8, 128, 128)))
    models = [
        synthetic_model(label="Baseline", dr=dr, centre_yx=centre),
        synthetic_model(label="WindSync", dr=dr + 0.6, centre_yx=centre),
    ]
    umbilicus_path = tmp_path / "umbilicus.json"
    umbilicus_path.write_text(
        json.dumps({"control_points": [{"z": 0.0, "y": 160.0, "x": 150.0}, {"z": 39.0, "y": 160.0, "x": 150.0}]})
    )
    umbilicus = rcc.load_umbilicus(umbilicus_path)
    gt_path = tmp_path / "relative_windings.json"
    gt_path.write_text(
        json.dumps(
            {
                "collections": {
                    "sheet_a": {
                        "points": {
                            f"p{index}": {
                                "p": [
                                    centre[1] + ((3.0 + angle / (2.0 * np.pi)) * dr) * np.cos(angle),
                                    centre[0] + ((3.0 + angle / (2.0 * np.pi)) * dr) * np.sin(angle),
                                    12.0,
                                ],
                                "wind_a": 3.0,
                            }
                            for index, angle in enumerate((0.4, 1.2, 2.0))
                        }
                    }
                }
            }
        )
    )
    device = torch.device("cpu")

    xy_path = rcc.render_xy_figure(
        models=models,
        reader=reader,
        umbilicus=umbilicus,
        z_slices=[12.0, 24.0],
        gt_points=rcc.load_ground_truth_points(gt_path),
        crop_radius=90,
        field_stride=4,
        gt_z_tol=4.0,
        out_path=tmp_path / "xy.png",
        dpi=250,
        device=device,
    )
    unwrap_path = rcc.render_unwrap_figure(
        models=models,
        reader=reader,
        z_centres=[12.0, 24.0],
        out_path=tmp_path / "unwrap.png",
        dpi=250,
        device=device,
        uwindings=[3.0],
        theta_centre=None,
        theta_window=float(np.pi),
        theta_samples=120,
        half_z=5.0,
        z_samples=12,
        winding_search=8,
    )

    for path in (xy_path, unwrap_path):
        assert path.is_file()
        assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        assert path.stat().st_size > 20_000


def test_render_unwrap_figure_reuses_one_window_for_both_checkpoints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    reader = types.SimpleNamespace(shape=(40, 8, 8))
    models = [synthetic_model(label="Baseline"), synthetic_model(label="WindSync", dr=13.0)]
    calls: list[tuple[str, np.ndarray, np.ndarray, float]] = []

    def fake_sample(_reader, model, *, z_values, theta_values, winding, device):
        calls.append((model.label, np.array(z_values), np.array(theta_values), float(winding)))
        return np.full((len(z_values), len(theta_values)), 0.5, dtype=np.float32)

    monkeypatch.setattr(rcc, "sample_unrolled_strip", fake_sample)
    rcc.render_unwrap_figure(
        models=models,
        reader=reader,
        z_centres=[12.0, 30.0],
        out_path=tmp_path / "unwrap.png",
        dpi=120,
        device=torch.device("cpu"),
        uwindings=[3.0],
        theta_centre=1.0,
        theta_window=1.0,
        theta_samples=8,
        half_z=4.0,
        z_samples=4,
        winding_search=8,
    )

    assert [call[0] for call in calls] == ["Baseline", "WindSync", "Baseline", "WindSync"]
    for baseline, windsync in zip(calls[::2], calls[1::2]):
        np.testing.assert_array_equal(baseline[1], windsync[1])
        np.testing.assert_array_equal(baseline[2], windsync[2])
        assert baseline[3] == windsync[3]


def test_cli_parser_accepts_required_arguments(tmp_path: Path) -> None:
    parser = rcc.build_arg_parser()
    args = parser.parse_args(
        [
            "--baseline-ckpt",
            "b.ckpt",
            "--windsync-ckpt",
            "w.ckpt",
            "--umbilicus",
            "u.json",
            "--spiral-fitting-dir",
            "sf",
            "--ct-zarr",
            "ct.zarr",
            "--out-xy",
            str(tmp_path / "xy.png"),
            "--out-unwrap",
            str(tmp_path / "unwrap.png"),
            "--z-slices",
            "1000,2000",
            "3000",
            "--gt-json",
            "relative_windings.json",
        ]
    )

    assert rcc.parse_float_list(args.z_slices) == [1000.0, 2000.0, 3000.0]
    assert args.crop_radius == 650
    assert args.baseline_label == "Baseline"
    assert args.windsync_label == "WindSync"
    assert args.unwrap_reference == "baseline"
    assert 250 <= args.dpi <= 300

    ws_args = parser.parse_args(
        [
            "--baseline-ckpt",
            "b.ckpt",
            "--windsync-ckpt",
            "w.ckpt",
            "--umbilicus",
            "u.json",
            "--spiral-fitting-dir",
            "sf",
            "--ct-zarr",
            "ct.zarr",
            "--out-xy",
            str(tmp_path / "xy.png"),
            "--out-unwrap",
            str(tmp_path / "unwrap.png"),
            "--z-slices",
            "1000",
            "--unwrap-reference",
            "windsync",
        ]
    )
    assert ws_args.unwrap_reference == "windsync"


def test_cli_parser_rejects_out_of_range_dpi(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        rcc.build_arg_parser().parse_args(
            [
                "--baseline-ckpt",
                "b.ckpt",
                "--windsync-ckpt",
                "w.ckpt",
                "--umbilicus",
                "u.json",
                "--spiral-fitting-dir",
                "sf",
                "--ct-zarr",
                "ct.zarr",
                "--out-xy",
                str(tmp_path / "xy.png"),
                "--out-unwrap",
                str(tmp_path / "unwrap.png"),
                "--z-slices",
                "1000",
                "--dpi",
                "120",
            ]
        )
