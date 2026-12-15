"""Focused tests for the frozen PHerc0332 slice-line and anchor-fiber scoring."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_SPEC = importlib.util.spec_from_file_location(
    "eval_pherc0332", ROOT / "scripts" / "eval_pherc0332.py"
)
assert _SPEC is not None and _SPEC.loader is not None
eval_pherc0332 = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(eval_pherc0332)


def _theta_and_radii(relative_yx, dr_per_winding):
    """Villa's `sample_spiral.get_theta_and_radii`, kept in sync for the fakes."""
    y = relative_yx[..., 0]
    x = torch.where(relative_yx[..., 1].abs() < 1e-10, 1e-10, relative_yx[..., 1])
    theta = torch.arctan2(y, x) % (2 * np.pi)
    radius = torch.linalg.norm(relative_yx, dim=-1)
    shifted = radius - theta / (2 * np.pi) * dr_per_winding
    return theta, radius, shifted.clamp(min=0.0)


class _SliceTransform(torch.nn.Module):
    """Map zyx to a spiral whose winding is W0 plus per-z bands."""

    def __init__(self, dr: float, w0: float = 5.0, bands=()):
        super().__init__()
        self.dr = float(dr)
        self.w0 = float(w0)
        self.bands = tuple(bands)

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        z = points[:, 0]
        radius = torch.full_like(z, self.w0 * self.dr)
        for threshold, delta in self.bands:
            radius = torch.where(
                z >= threshold, torch.full_like(z, (self.w0 + delta) * self.dr), radius
            )
        out = torch.empty_like(points)
        out[:, 0] = z
        out[:, 1] = 0.0
        out[:, 2] = radius
        return out


class _AnchorTransform(torch.nn.Module):
    """Encode q in the L2 x input: spiral yx = (0, q * dr)."""

    def __init__(self, dr: float):
        super().__init__()
        self.dr = float(dr)

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        q = points[:, 2]
        radius = q * self.dr
        out = torch.empty_like(points)
        out[:, 0] = points[:, 0]
        out[:, 1] = 0.0
        out[:, 2] = torch.where(
            q >= 0.0, radius, torch.full_like(radius, float("nan"))
        )
        return out


def _spiral_line(
    centre_yx: tuple[float, float],
    n: int,
    revs: float,
    dr_per_rev: float,
    z0: float = 1500.0,
) -> np.ndarray:
    theta = np.linspace(0.0, 2.0 * np.pi * revs, n)
    radius = 100.0 + dr_per_rev * theta / (2.0 * np.pi)
    x = centre_yx[1] + radius * np.cos(theta)
    y = centre_yx[0] + radius * np.sin(theta)
    z = np.linspace(z0, z0 + 10.0, n)
    return np.column_stack([x, y, z])


L0_SCALE = 0.25


def _write_lines(directory: Path, centre_yx: tuple[float, float]) -> None:
    valid = _spiral_line(centre_yx, 200, revs=2.0, dr_per_rev=20.0) / L0_SCALE
    (directory / "valid_list_0001.json").write_text(
        json.dumps({"line_points": valid.tolist()})
    )

    valid_dict = _spiral_line(centre_yx, 160, revs=1.5, dr_per_rev=15.0, z0=1510.0) / L0_SCALE
    (directory / "valid_dict_0002.json").write_text(
        json.dumps({"line_points": [{"position": p} for p in valid_dict.tolist()]})
    )

    sweeping = _spiral_line(centre_yx, 160, revs=2.0, dr_per_rev=400.0) / L0_SCALE
    (directory / "degenerate_sweep_0003.json").write_text(
        json.dumps({"line_points": sweeping.tolist()})
    )

    short = _spiral_line(centre_yx, 160, revs=0.5, dr_per_rev=20.0) / L0_SCALE
    (directory / "degenerate_short_0004.json").write_text(
        json.dumps({"line_points": short.tolist()})
    )


def test_load_slice_lines_converts_l0_to_l2_and_drops_degenerate(tmp_path: Path):
    centre_yx = (150.0, 200.0)
    _write_lines(tmp_path, centre_yx)
    scale = 0.25

    def umbilicus_fn(z):
        z = np.atleast_1d(z)
        return np.broadcast_to(np.asarray([[centre_yx[0], centre_yx[1]]]), (len(z), 2))

    lines = eval_pherc0332.load_slice_lines(
        tmp_path, umbilicus_fn, step=8, l0_to_l2_scale=scale
    )

    loaded = dict(lines)
    assert set(loaded) == {"0001", "0002"}
    expected = _spiral_line(centre_yx, 200, revs=2.0, dr_per_rev=20.0)[::8]
    np.testing.assert_allclose(loaded["0001"], expected[:, ::-1], atol=1e-9)
    assert loaded["0001"].shape == (25, 3)

    expected_dict = _spiral_line(centre_yx, 160, revs=1.5, dr_per_rev=15.0, z0=1510.0)[::8]
    np.testing.assert_allclose(loaded["0002"], expected_dict[:, ::-1], atol=1e-9)


def test_load_slice_lines_handles_nested_dot_json_subdirectory(tmp_path: Path):
    centre_yx = (150.0, 200.0)
    nested = tmp_path / "PHerc0332_vcslices.volpkg.json"
    nested.mkdir()
    _write_lines(nested, centre_yx)

    def umbilicus_fn(z):
        z = np.atleast_1d(z)
        return np.broadcast_to(np.asarray([[centre_yx[0], centre_yx[1]]]), (len(z), 2))

    # Passing parent directory containing a `.json` subdirectory must not raise IsADirectoryError.
    lines = eval_pherc0332.load_slice_lines(tmp_path, umbilicus_fn, step=8, l0_to_l2_scale=L0_SCALE)
    assert set(dict(lines)) == {"0001", "0002"}


def _zyx_line(n: int, z0: float, z1: float) -> np.ndarray:
    return np.column_stack([np.linspace(z0, z1, n), np.zeros(n), np.zeros(n)])


def _jump_line() -> np.ndarray:
    def block(n: int, z0: float, z1: float) -> np.ndarray:
        return _zyx_line(n, z0, z1)

    return np.vstack(
        [
            block(20, 999.0, 999.19),  # outside the modelled z range
            block(300, 1500.0, 1502.99),  # one sheet, W = 5
            block(100, 1503.0, 1503.99),  # adjacent sheet, W = 6
            block(10, 1504.0, 1504.09),  # off model, W = 9
        ]
    )


def test_score_slice_lines_ideal_single_sheet_and_one_winding_jump():
    dr = 10.0
    sf = {"get_theta_and_radii": _theta_and_radii}

    ideal_line = _zyx_line(400, 1500.0, 1505.0)
    ideal = eval_pherc0332.score_slice_lines(
        sf,
        _SliceTransform(dr),
        dr,
        [("ideal", ideal_line)],
        1000.0,
        2000.0,
        windows={},
    )
    assert list(ideal) == ["all"]
    stats = ideal["all"]
    assert stats["f025"] == 1.0
    assert stats["f025_cens"] == 1.0
    assert stats["f05"] == 1.0
    assert stats["f05_cens"] == 1.0
    assert stats["med_abs"] == 0.0
    assert stats["p90_abs"] == 0.0
    assert stats["jumps_per_1k"] == 0.0
    assert stats["line_med_f025"] == 1.0
    assert stats["lines_used"] == 1
    assert stats["points_scored"] == 400
    assert stats["off_model"] == 0
    assert stats["outside"] == 0

    with_defaults = eval_pherc0332.score_slice_lines(
        sf, _SliceTransform(dr), dr, [("ideal", ideal_line)], 1000.0, 2000.0
    )
    assert set(with_defaults) == {
        "all",
        "z1900_2900",
        "z2902_5098",
        "z3350_4300",
    }
    assert with_defaults["all"]["f025"] == 1.0

    subset = eval_pherc0332.score_slice_lines(
        sf,
        _SliceTransform(dr),
        dr,
        [("ideal", ideal_line)],
        1000.0,
        2000.0,
        windows=["z1900_2900"],
    )
    assert set(subset) == {"all", "z1900_2900"}
    assert subset["all"]["f025"] == 1.0

    jump = eval_pherc0332.score_slice_lines(
        sf,
        _SliceTransform(dr, bands=((1503.0, 1.0), (1504.0, 4.0))),
        dr,
        [("jump", _jump_line())],
        1000.0,
        2000.0,
        windows={},
    )["all"]
    assert jump["points"] == 430
    assert jump["outside"] == 20
    assert jump["off_model"] == 10
    assert jump["points_scored"] == 400
    assert jump["lines_used"] == 1
    assert jump["f025"] == pytest.approx(300 / 400)
    assert jump["f05"] == pytest.approx(300 / 400)
    assert jump["f025_cens"] == pytest.approx(300 / 430)
    assert jump["f05_cens"] == pytest.approx(300 / 430)
    assert jump["med_abs"] == 0.0
    assert jump["p90_abs"] == 1.0
    assert jump["jumps_per_1k"] == pytest.approx(1000.0 / 400)
    assert jump["line_med_f025"] == pytest.approx(300 / 400)

    # Negative residuals must use |res| inside `n025`/`n05`: one point sits one
    # winding below the line median, which must not count as an inlier.
    negative = eval_pherc0332.score_slice_lines(
        sf,
        _SliceTransform(dr, bands=((1504.0, -1.0),)),
        dr,
        [("negative", _zyx_line(5, 1500.0, 1505.0))],
        1000.0,
        2000.0,
        windows={},
        min_points=1,
    )["all"]
    assert negative["points_scored"] == 5
    assert negative["f025"] == pytest.approx(4 / 5)
    assert negative["f05"] == pytest.approx(4 / 5)
    assert negative["med_abs"] == 0.0

    windowed = eval_pherc0332.score_slice_lines(
        sf,
        _SliceTransform(dr, bands=((1503.0, 1.0), (1504.0, 4.0))),
        dr,
        [("jump", _jump_line())],
        1000.0,
        2000.0,
        windows={"z1500_1503p5": (1500.0, 1503.5)},
    )["z1500_1503p5"]
    assert windowed["points"] == 350
    assert windowed["outside"] == 0
    assert windowed["off_model"] == 0
    assert windowed["points_scored"] == 350
    assert windowed["f025"] == pytest.approx(300 / 350)
    assert windowed["f025_cens"] == pytest.approx(300 / 350)
    assert windowed["jumps_per_1k"] == pytest.approx(1000.0 / 350)
    assert windowed["z"] == [1500.0, 1503.5]


def test_scaled_umbilicus_rewrites_control_points_without_touching_source(tmp_path: Path):
    umbilicus = tmp_path / "umbilicus.json"
    umbilicus.write_text(
        json.dumps(
            {
                "control_points": [
                    {"z": 1000.0, "y": 600.0, "x": 800.0},
                    {"z": 2000.0, "y": 620.0, "x": 820.0},
                ]
            }
        )
    )

    same, temporary = eval_pherc0332._scaled_umbilicus(umbilicus, 1.0)
    assert same == umbilicus
    assert temporary is None

    scaled, temporary = eval_pherc0332._scaled_umbilicus(umbilicus, 0.25)
    assert temporary is not None
    try:
        points = json.loads(scaled.read_text())["control_points"]
        assert [p["z"] for p in points] == [250.0, 500.0]
        assert [p["y"] for p in points] == [150.0, 155.0]
        assert [p["x"] for p in points] == [200.0, 205.0]
        assert json.loads(umbilicus.read_text())["control_points"][0]["z"] == 1000.0
    finally:
        temporary.cleanup()
    assert not scaled.exists()


def test_score_anchor_fibers_t_rho_and_off_rule(tmp_path: Path):
    dr = 10.0
    sf = {"get_theta_and_radii": _theta_and_radii}
    transform = _AnchorTransform(dr)

    t, rho, accepted, off, nonfinite, rejected = eval_pherc0332._anchor_rule(
        [0.0, 0.0, 0.0], [5.0, 5.0, 5.0], [5.05, 5.5, 5.62]
    )
    np.testing.assert_allclose(t, [5.0, 6.0, 6.0])
    np.testing.assert_allclose(rho, [0.05, -0.5, -0.38], atol=1e-6)
    np.testing.assert_array_equal(accepted, [True, False, True])
    np.testing.assert_array_equal(off, [False, True, True])
    np.testing.assert_array_equal(nonfinite, [False, False, False])
    np.testing.assert_array_equal(rejected, [False, True, False])

    records = [
        {"source_fiber": "alpha", "p": [5.0, 0.0, 1500.0], "wind_a": 5, "phi_ref": 0.0, "w_cont": 5.05},
        {"source_fiber": "alpha", "p": [5.0, 0.0, 1500.0], "wind_a": 5, "phi_ref": 0.0, "w_cont": 5.5},
        {"source_fiber": "beta", "p": [5.0, 0.0, 1500.0], "wind_a": 5, "phi_ref": 0.0, "w_cont": 5.0},
        {"source_fiber": "beta", "p": [5.0, 0.0, 1500.0], "wind_a": 5, "phi_ref": 0.0, "w_cont": 5.62},
        {"source_fiber": "beta", "p": [5.0, 0.0, 2500.0], "wind_a": 5, "phi_ref": 0.0, "w_cont": 5.0},
        {"source_fiber": "gamma", "p": [-1.0, 0.0, 1500.0], "wind_a": 5, "phi_ref": 0.0, "w_cont": 5.0},
    ]
    path = tmp_path / "anchors.json"
    path.write_text(json.dumps(records))

    result = eval_pherc0332.score_anchor_fibers(
        sf, transform, dr, path, z_begin=1000.0, z_end=2000.0
    )
    assert result["n_fibers"] == 3
    assert result["evaluated"] == 5
    assert result["off"] == 3
    assert result["rejected"] == 1
    assert result["nonfinite"] == 1
    assert result["outside_z"] == 1
    assert result["pooled_off_rate"] == pytest.approx(3 / 5)
    assert result["correct_fraction"] == pytest.approx(2 / 5)
    assert result["equal_fiber_off_rate"] == pytest.approx((0.5 + 0.5 + 1.0) / 3)
    assert result["legacy_median_centred"] == 1.0

    assert result["fibers"]["alpha"] == {
        "records": 2,
        "outside_z": 0,
        "evaluated": 2,
        "off": 1,
        "rejected": 1,
        "nonfinite": 0,
    }
    assert result["fibers"]["beta"] == {
        "records": 3,
        "outside_z": 1,
        "evaluated": 2,
        "off": 1,
        "rejected": 0,
        "nonfinite": 0,
    }
    assert result["fibers"]["gamma"] == {
        "records": 1,
        "outside_z": 0,
        "evaluated": 1,
        "off": 1,
        "rejected": 0,
        "nonfinite": 1,
    }
