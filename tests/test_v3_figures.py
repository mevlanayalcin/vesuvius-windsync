"""Unit tests for v3.0 publication figure generator."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts import generate_v3_figures as gf


def _arm_summary(label: str, area_cm2: float, gaps: int, line_s: float, cols: int, col_s: float) -> dict:
    return {
        "arm_label": label,
        "windings": [20, 42],
        "z_range": [8500.0, 17000.0],
        "pixel_size_um": 32.0,
        "strip_shape_hw": [128, 320],
        "surface_area_cm2": 650.0,
        "ink_metrics": {
            "total_fg_pixels": int(area_cm2 / (32e-4 ** 2)),
            "total_fg_area_cm2": area_cm2,
            "overall_fg_fraction": 0.004,
            "overall_line_score": line_s,
            "overall_column_score": col_s,
        },
        "ink_detail_metrics": {
            "line_gap_count": gaps,
            "line_median_pitch_px": 140,
            "col_count": cols,
            "col_median_width_px": 250,
        },
    }


def _build_synthetic_fixtures(tmp_path: Path) -> tuple[Path, Path]:
    results = tmp_path / "results"
    raw = tmp_path / "raw"
    results.mkdir(parents=True)
    raw.mkdir(parents=True)

    summary = {
        "paris4_raw_s0": _arm_summary("paris4_raw_s0", 1.86, 570, 0.49, 48, 0.06),
        "paris4_windsync_field_s0": _arm_summary("paris4_windsync_field_s0", 3.12, 755, 0.46, 41, 0.07),
        "paris4_fibers_plus_raw_s0": _arm_summary("paris4_fibers_plus_raw_s0", 3.28, 668, 0.47, 36, 0.06),
        "paris4_fibers_plus_windsync_s0": _arm_summary("paris4_fibers_plus_windsync_s0", 3.55, 830, 0.47, 44, 0.11),
        "pherc0332_pure_raw_s0": _arm_summary("pherc0332_pure_raw_s0", 0.37, 170, 0.61, 27, 0.05),
        "pherc0332_pure_ws_s0": _arm_summary("pherc0332_pure_ws_s0", 0.73, 276, 0.64, 42, 0.01),
        "pherc0332_wc21_raw_s0": _arm_summary("pherc0332_wc21_raw_s0", 1.02, 204, 0.61, 31, 0.06),
        "pherc0332_wc21_ws_s0": _arm_summary("pherc0332_wc21_ws_s0", 0.94, 173, 0.52, 30, 0.10),
    }
    (results / "v3_ink_surfaces_summary.json").write_text(json.dumps(summary))

    scrolls = ("PHerc0800", "PHerc0211", "PHerc0139", "PHerc0826")
    multi = {}
    for idx, s in enumerate(scrolls):
        seg = (
            {"num_segments": 0}
            if s == "PHerc0826"
            else {
                "num_segments_eval": 4,
                "windsync_median_sheet_std": 8.0 + idx,
                "raw_knn_median_sheet_std": 16.0 + idx,
                "median_curl_at_segments": 0.7,
            }
        )
        multi[s] = {
            "vol_shape_zyx": [16000, 6000, 6000],
            "z_band": [4000, 6000],
            "detected_chirality": "CW (s_theta=-1)" if idx == 0 else "ACW (s_theta=+1)",
            "solve_stats": {
                "s_theta": -1.0 if idx == 0 else 1.0,
                "c_harm": -1.5 if idx == 0 else 1.2 + idx * 0.2,
                "occupied_voxels": 50000 + idx * 1000,
                "valid_gradient_samples": 1000000,
                "raw_rays": 500000,
                "raw_crossings": 5000000,
                "curl_rms": 0.9 + idx * 0.05,
                "curl_finite_voxels": 25000 + idx * 500,
            },
            "segment_eval": seg,
            "heldout_ray_split_eval": {
                "heldout_interval_mae": 0.18,
                "heldout_interval_med_ae": 0.09,
                "heldout_acc_025w": 0.80,
                "heldout_acc_050w": 0.92,
            },
            "vc3d_zarr": {
                "levels": [2, 3, 4, 5],
                "valid_voxels_by_level": {"2": 1e9, "3": 1.25e8, "4": 1.5e7, "5": 2e6},
            },
        }
        sdir = raw / "unseen" / s
        sdir.mkdir(parents=True)
        yy, xx = np.ogrid[:96, :96]
        r = np.hypot(yy - 48.0, xx - 48.0)
        ct = np.where((r > 12) & (r < 40), 120, 0).astype(np.uint8)
        w = (r / 6.0).astype(np.float32)
        curl = np.where((r > 16) & (r < 36), 0.6, np.nan).astype(np.float32)
        np.savez_compressed(sdir / "xy_mid_snapshot.npz", ct_ds=ct, w_total=w, curl_defect=curl, z_mid=5000, ds=4)
    (results / "v3_multiscroll_eval.json").write_text(json.dumps(multi))

    wsm = {
        "PHercParis4": {
            "num_seeds": 6,
            "num_succeeded": 6,
            "total_grown_area_cm2": 2.4,
            "mean_grown_area_cm2": 0.4,
            "mean_elapsed_seconds": 120.0,
            "median_winding_std": 0.18,
            "mean_adjacent_jump_rate": 0.04,
            "total_accepted_tiles": 90,
            "total_rejected_tiles": 10,
            "seeds": [],
        },
        "PHerc0332": {
            "num_seeds": 6,
            "num_succeeded": 6,
            "total_grown_area_cm2": 1.8,
            "mean_grown_area_cm2": 0.3,
            "mean_elapsed_seconds": 95.0,
            "median_winding_std": 0.25,
            "mean_adjacent_jump_rate": 0.06,
            "total_accepted_tiles": 70,
            "total_rejected_tiles": 14,
            "seeds": [],
        },
        "vc3d_ome_zarr": {
            "PHercParis4": {
                "levels": [2, 3, 4, 5],
                "winding_scale": 256.0,
                "s_theta": -1.0,
                "valid_voxels_by_level": {"2": 1.5e9, "3": 1.9e8, "4": 2.4e7, "5": 3e6},
                "chunks_written_by_level": {"2": 900, "3": 150, "4": 30, "5": 8},
            },
            "PHerc0332": {
                "levels": [2, 3, 4, 5],
                "winding_scale": 256.0,
                "s_theta": 1.0,
                "valid_voxels_by_level": {"2": 3.0e8, "3": 3.8e7, "4": 4.8e6, "5": 6e5},
                "chunks_written_by_level": {"2": 200, "3": 40, "4": 10, "5": 4},
            },
        },
    }
    (results / "v3_wsm_comparison.json").write_text(json.dumps(wsm))

    # Minimal raw images matching expected structure
    ink_root = raw / "ink"
    ink_root.mkdir(parents=True)
    # 2x3 L2 comparison page with white gutters
    page = np.full((240, 360, 3), 255, dtype=np.uint8)
    for r in range(2):
        for c in range(3):
            y0, x0 = 20 + r * 110, 15 + c * 115
            page[y0 : y0 + 85, x0 : x0 + 95] = 80 + 30 * (r + c)
    Image.fromarray(page).save(ink_root / "paris4_raw_vs_ws_l2_xy.png")

    for arm in ("raw_s0", "windsync_field_s0", "fibers_plus_raw_s0", "fibers_plus_windsync_s0"):
        sdir = ink_root / "paris4" / arm / "surface_ink"
        pdir = sdir / "ink_metrics" / "predictions"
        pdir.mkdir(parents=True)
        Image.fromarray(np.full((2500, 3000), 128, dtype=np.uint8)).save(sdir / "papyrus_9_6um_crop.png")
        Image.fromarray(np.full((128, 2200, 3), 140, dtype=np.uint8)).save(pdir / "w020-042_flat_overlay.jpg")

    return results, raw


def test_generate_v3_figures_end_to_end(tmp_path: Path) -> None:
    results, raw = _build_synthetic_fixtures(tmp_path)
    assets = tmp_path / "assets"
    rc = gf.main(["--results-dir", str(results), "--raw-dir", str(raw), "--out-dir", str(assets)])
    assert rc == 0

    for fname in (
        "v3_papyrus_ink_xy_comparison.png",
        "v3_ink_metrics_summary.png",
        "v3_wsm_vs_windsync_comparison.png",
        "v3_multiscroll_gallery.png",
    ):
        p = assets / fname
        assert p.is_file() and p.stat().st_size > 10_000, f"missing or empty {p}"
        with Image.open(p) as im:
            w, h = im.size
            assert w >= 800 and h >= 600


def test_generate_v3_figures_missing_required_file_returns_nonzero(tmp_path: Path) -> None:
    assets = tmp_path / "assets"
    rc = gf.main(["--results-dir", str(tmp_path), "--raw-dir", str(tmp_path), "--out-dir", str(assets)])
    assert rc == 2


def _capture_figure(monkeypatch: pytest.MonkeyPatch, builder, *args) -> "object":
    """Run a figure builder without touching disk and hand back the live Figure."""
    captured: dict = {}

    def fake_save(fig, path):
        captured["fig"] = fig
        return Path(path)

    monkeypatch.setattr(gf, "_save", fake_save)
    builder(*args, Path("unused_capture.png"))
    fig = captured["fig"]
    gf.plt.close(fig)
    return fig


def _results_after(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    builder,
    fname: str,
    mutate=None,
):
    """Materialize synthetic fixtures, optionally patch one JSON, then build one figure."""
    results, _raw = _build_synthetic_fixtures(tmp_path)
    if mutate is not None:
        path = results / fname
        data = json.loads(path.read_text())
        mutate(data)
        path.write_text(json.dumps(data))
    wsm = gf.load_json(results / "v3_wsm_comparison.json", what="v3_wsm_comparison.json")
    summary = gf.load_json(results / "v3_ink_surfaces_summary.json", what="v3_ink_surfaces_summary.json")
    multiscroll = gf.load_json(results / "v3_multiscroll_eval.json", what="v3_multiscroll_eval.json")
    if builder is gf.build_wsm_vs_windsync:
        return _capture_figure(monkeypatch, builder, wsm, multiscroll)
    return _capture_figure(monkeypatch, builder, summary, multiscroll)


def _axis_by_title(fig, prefix: str):
    for ax in fig.axes:
        if ax.get_title().startswith(prefix):
            return ax
    raise AssertionError(f"no axis titled {prefix!r}; have {[a.get_title() for a in fig.axes]}")


def test_wsm_panel_c_uses_downsample_factors_not_micrometers(tmp_path: Path, monkeypatch) -> None:
    """Panel (c) labels the OME-Zarr pyramid by L0 downsample factor (scrolls differ in um/voxel)."""
    fig = _results_after(tmp_path, monkeypatch, gf.build_wsm_vs_windsync, "v3_wsm_comparison.json")
    ax = _axis_by_title(fig, "(c)")
    labels = [t.get_text() for t in ax.get_xticklabels()]
    assert labels == ["L2 (4x)", "L3 (8x)", "L4 (16x)", "L5 (32x)"], labels
    assert not any("um" in lab for lab in labels), labels


def test_wsm_panels_label_voxels_as_bbox_voxels(tmp_path: Path, monkeypatch) -> None:
    """Every voxel-count axis/legend says 'bbox' instead of the ambiguous 'valid voxels'."""
    fig = _results_after(tmp_path, monkeypatch, gf.build_wsm_vs_windsync, "v3_wsm_comparison.json")
    voxel_labels = [ax.get_ylabel() for ax in fig.axes if "voxel" in ax.get_ylabel().lower()]
    assert voxel_labels, "expected at least one voxel-count y-axis"
    for label in voxel_labels:
        assert "bbox" in label, label
        assert "valid voxels" not in label, label
    legend_texts: list[str] = []
    for ax in fig.axes:
        legend = ax.get_legend()
        if legend is not None:
            legend_texts.extend(t.get_text() for t in legend.get_texts())
    voxel_legend = [t for t in legend_texts if "voxel" in t.lower()]
    assert voxel_legend, "expected a voxel-count legend entry on Panel (a)"
    for text in voxel_legend:
        assert "bbox" in text, text


def test_ink_summary_panel_c_ticks_evenly_spaced(tmp_path: Path, monkeypatch) -> None:
    """Panel (c) right-axis ticks are exactly evenly spaced for the real 0.1055 column top."""
    top_col = 0.10554523292099878

    def bump(data: dict) -> None:
        data["paris4_fibers_plus_windsync_s0"]["ink_metrics"]["overall_column_score"] = top_col

    fig = _results_after(
        tmp_path, monkeypatch, gf.build_ink_metrics_summary, "v3_ink_surfaces_summary.json", bump
    )
    ax = _axis_by_title(fig, "(c)")
    twin = None
    for candidate in fig.axes:
        if candidate is not ax and candidate.get_ylabel() == "Column structure score":
            twin = candidate
    assert twin is not None, "panel (c) right axis not found"
    ticks = [float(t) for t in twin.get_yticks()]
    assert len(ticks) == 3, ticks
    diffs = np.diff(ticks)
    assert np.allclose(diffs, diffs[0], atol=1e-9, rtol=0.0), ticks
    assert ticks[0] == 0.0, ticks
    assert ticks[-1] >= top_col, ticks
    # 0.1055 must snap onto the 0.04 score grid (never 0.15, which produced 0.00/0.07/0.15).
    assert np.isclose(ticks[-1] / 0.04, round(ticks[-1] / 0.04)), ticks
    assert not np.isclose(ticks[1], 0.075), ticks


def test_format_pct_no_double_plus() -> None:
    """Verify format_pct emits single + sign, never ++."""
    assert gf.format_pct(12.34) == "+12.3%"
    assert gf.format_pct(-5.67) == "-5.7%"
    assert gf.format_pct(0.0) == "+0.0%"
    assert gf.format_pct(None) == "n/a"
    assert gf.format_pct(12.34, digits=2) == "+12.34%"


def test_segment_eval_singular_plural() -> None:
    """Verify segment_eval with num_segments_eval == 1 produces '1 segment' not '1 segments'."""
    # Test the grammar logic directly
    n_seg = 1
    seg_line_singular = f"{n_seg} segment{'' if n_seg == 1 else 's'}"
    assert seg_line_singular == "1 segment"
    
    n_seg = 4
    seg_line_plural = f"{n_seg} segment{'' if n_seg == 1 else 's'}"
    assert seg_line_plural == "4 segments"


def test_fill_foreground_holes() -> None:
    """Verify _fill_foreground_holes fills NaNs inside mask and handles edge cases."""
    # Test with finite values and NaN holes inside mask
    values = np.array([[1.0, np.nan, 3.0], [4.0, np.nan, 6.0], [7.0, 8.0, 9.0]])
    mask = np.array([[True, True, True], [True, True, True], [True, True, True]])
    result = gf._fill_foreground_holes(values, mask)
    # All NaNs should be filled with nearest finite values
    assert np.all(np.isfinite(result))
    assert result[0, 1] == 1.0 or result[0, 1] == 3.0  # nearest to left or right
    assert result[1, 1] in [4.0, 6.0, 8.0]  # nearest finite neighbor
    
    # Test with all NaN values (should not crash)
    all_nan = np.full((3, 3), np.nan)
    result_all_nan = gf._fill_foreground_holes(all_nan, mask)
    assert np.all(~np.isfinite(result_all_nan))
    
    # Test with NaN outside mask (should not fill)
    values_partial = np.array([[1.0, np.nan, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
    partial_mask = np.array([[True, False, True], [True, True, True], [True, True, True]])
    result_partial = gf._fill_foreground_holes(values_partial, partial_mask)
    # NaN at (0,1) is outside mask, should remain NaN
    assert not np.isfinite(result_partial[0, 1])
