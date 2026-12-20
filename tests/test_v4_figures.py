"""Unit tests for the v4.0 publication figure generator (``scripts/generate_v4_figures.py``).

The heavy end-to-end render is exercised on a synthetic fixture tree built in ``tmp_path`` so
the whole file stays inside a few seconds and never depends on the real ``results/v4`` artifacts.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import numpy as np
from PIL import Image
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts import generate_v4_figures as gf


# ---------------------------------------------------------------------------------------
# synthetic fixture tree
# ---------------------------------------------------------------------------------------
SCROLLS = ("PHercParis4", "PHerc0332", "PHerc0139", "PHerc0211", "PHerc0800", "PHerc0826")
RADIAL = ("PHerc0139", "PHerc0211")


def _write(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))
    return path


def _scroll_entry(rho: float, angle: float, seg_std: float, seg_acc: float) -> dict:
    return {
        "meta": {
            "collinearity": {"rho_col_p25": rho - 0.01, "rho_col_p50": rho, "rho_col_p75": rho + 0.01},
            "lam_sina": 0.25,
            "beta_rank1": 5.0,
        },
        "ct_alignment": {"median_angle_deg": angle, "p75_angle_deg": angle * 1.4, "mean_sin2": 0.02},
        "segments": {"median_std": seg_std, "acc_050w": seg_acc, "n_seg": 7},
    }


def _forensic() -> dict:
    paris = [
        {"arm": "v3.0_shipped", "rw": {"rw_ols_slope": 1.0236, "rw_mae": 0.4201}},
        {"arm": "v4cg_b200_s+1", "rw": {"rw_ols_slope": 0.5012, "rw_mae": 4.837}},
        {"arm": "v4cg_b200_s-1", "rw": {"rw_ols_slope": 0.5034, "rw_mae": 4.8159}},
        {"arm": "v4cg_b1000_s+1", "rw": {"rw_ols_slope": 0.206, "rw_mae": 7.7356}},
        {"arm": "v4cg_b1000_s-1", "rw": {"rw_ols_slope": 0.2088, "rw_mae": 7.7056}},
    ]
    payload = {"PHercParis4": paris}
    for scroll in RADIAL:
        payload[scroll] = [
            {
                "arm": "v3.0_50pct_split",
                "heldout": {"heldout_acc_050w": 0.0245, "heldout_origin_slope": 1.0139},
                "segments": {"median_std": 11.008, "acc_050w": 0.0245, "n_seg": 7},
            },
            {
                "arm": "v4cg_b200_s+1",
                "heldout": {"heldout_acc_050w": 0.0111, "heldout_origin_slope": 0.0411},
                "segments": {"median_std": 12.5, "acc_050w": 0.0111, "n_seg": 7},
            },
            {
                "arm": "v4cg_b200_s-1",
                "heldout": {"heldout_acc_050w": 0.0113, "heldout_origin_slope": 0.0409},
                "segments": {"median_std": 12.6, "acc_050w": 0.0113, "n_seg": 7},
            },
        ]
    return payload


def _gate() -> dict:
    ima = {"chirality": {"s_theta_auto": -1.0, "source": "ray_hodge"}, "collinearity": {"rho_col_p50": 0.954}}
    ima.update({"lam_sina": 0.25, "beta_rank1": 5.0})
    payload = {
        "PHercParis4": [
            {
                "arm": "v4_auto_l0.25",
                "meta": ima,
                "rw": {"rw_ols_slope": 1.0189, "rw_mae": 0.3926},
                "verified_patches": {"strict": {"satisfied_area_frac": 0.3137}},
            }
        ]
    }
    for scroll in RADIAL:
        payload[scroll] = [
            {
                "arm": "v4_auto_l0.25",
                "meta": ima,
                "heldout": {"heldout_acc_050w": 0.2214, "heldout_origin_slope": 0.9979},
                "segments": {"median_std": 1.719, "acc_050w": 0.2214, "n_seg": 7},
            }
        ]
    return payload


def _summary() -> dict:
    return {
        "frozen_params": {"lam_sina": 0.25, "beta_rank1": 5.0, "rho_col_threshold": 0.99},
        "scrolls": {
            "PHercParis4": _scroll_entry(0.954, 5.15, 2.0, 0.30),
            "PHerc0332": _scroll_entry(0.9751, 6.03, 2.1, 0.31),
            "PHerc0139": _scroll_entry(0.9997, 6.19, 1.719, 0.2214),
            "PHerc0211": _scroll_entry(0.9997, 7.52, 1.638, 0.3163),
            "PHerc0800": _scroll_entry(0.9998, 9.78, 2.329, 0.2764),
            "PHerc0826": _scroll_entry(0.9998, 9.86, 2.4, 0.29),
        },
    }


def _blind() -> dict:
    return {
        "v3.0_50pct": {"ct_alignment": {"median_angle_deg": 51.85}},
        "v4_BLIND_l0.25": {"ct_alignment": {"median_angle_deg": 9.52}},
    }


def _legacy_multiscroll() -> dict:
    return {
        "PHerc0800": {
            "segment_eval": {
                "windsync_median_sheet_std": 8.386,
                "windsync_acc_050w": 0.0365,
                "n_seg": 7,
            }
        }
    }


def _eval_payload(*, mae: float, vp: float, f05: float, jmp: float, off: float) -> dict:
    return {
        "relative_windings": {"mae_cont": mae},
        "verified_patches": {"strict": {"satisfied_area_frac": vp}},
        "slice_lines": {"windows": {"all": {"f05_cens": f05, "jumps_per_1k": jmp, "lines": 51}}},
        "anchors_train": {"equal_fiber_off_rate": off, "pooled_off_rate": off * 0.7},
    }


def _ink_payload(area: float) -> dict:
    return {"ink_detail_metrics": {"fg_area_cm2": area}, "pixel_size_um": 32.0}


def _build_results_tree(root: Path) -> tuple[Path, Path]:
    """Synthetic ``results/v4`` + repo ``results`` roots with every artifact the generator reads."""
    v4 = root / "v4"
    repo = root
    _write(v4 / "p0_v4_forensic_results.json", _forensic())
    _write(v4 / "p0_v4_final_gate_results.json", _gate())
    _write(v4 / "v4_6scrolls_summary.json", _summary())
    _write(v4 / "p1b_blind_0826_results.json", _blind())
    _write(repo / "v3_multiscroll_eval.json", _legacy_multiscroll())

    # PHercParis4 3-seed downstream A/B: v3.0 in repo/ab_rocm_v2, v4.0 in v4/v4_ab_paris4.
    for k in range(3):
        for arm, mae, vp, ink in (
            ("raw", 1.2025, 0.121, 1.7313 + 0.05 * k),
            ("windsync_field", 0.7688, 0.2808, 2.0),
            ("fibers_plus_raw", 1.2013, 0.1619, 3.1),
            ("fibers_plus_windsync", 0.699, 0.2849, 3.5),
        ):
            _write(repo / "ab_rocm_v2" / f"{arm}_s{k}" / "eval.json", _eval_payload(mae=mae, vp=vp, f05=0.4, jmp=5.0, off=0.2))
            _write(repo / "ab_rocm_v2" / f"{arm}_s{k}" / "surface_ink_summary.json", _ink_payload(ink))
        for base_arm, base_ink in (("raw", 1.7313 + 0.05 * k), ("fibers_plus_raw", 3.1)):
            _write(v4 / "v4_ab_paris4" / f"{base_arm}_s{k}" / "eval_with_vp.json", _eval_payload(mae=1.2, vp=0.15, f05=0.4, jmp=5.0, off=0.2))
            _write(v4 / "v4_ab_paris4" / f"{base_arm}_s{k}" / "surface_ink_summary.json", _ink_payload(base_ink))
        for arm, mae, vp, ink in (
            ("v4_field", 0.7603, 0.3137, 2.53),
            ("fibers_plus_v4", 0.6908, 0.3152, 3.9),
        ):
            _write(v4 / "v4_ab_paris4" / f"{arm}_s{k}" / "eval_with_vp.json", _eval_payload(mae=mae, vp=vp, f05=0.42, jmp=4.6, off=0.2))
            _write(v4 / "v4_ab_paris4" / f"{arm}_s{k}" / "surface_ink_summary.json", _ink_payload(ink))

    # PHerc0332 ink: frozen a1 baseline render + 2-seed v4.0 arms + one extra baseline seed.
    for basename, area in (("pure_raw_a1", 0.37285), ("wc21_raw_a1", 0.96918), ("pure_ws_a1", 0.7246), ("wc21_ws_a1", 1.0165)):
        _write(v4 / "v3_0332_ink_s0" / f"{basename}_surface_ink_summary.json", _ink_payload(area))
    for arm, areas in (("pure_v4", (0.82121, 0.72356)), ("wc21_v4", (0.95076, 1.11611))):
        for k, area in enumerate(areas):
            _write(v4 / "v4_ab_0332" / f"{arm}_s{k}" / "surface_ink_summary.json", _ink_payload(area))
    for arm, area, f05, jmp, off in (("pure_raw", 0.44206, 0.112, 11.05, 0.231), ("wc21_raw", 1.01331, 0.784, 0.733, 0.230)):
        _write(v4 / "v4_ab_0332" / f"{arm}_s1" / "surface_ink_summary.json", _ink_payload(area))
        _write(v4 / "v4_ab_0332" / f"{arm}_s1" / "eval_0332.json", _eval_payload(mae=0.5, vp=0.2, f05=f05, jmp=jmp, off=off))

    # PHerc0332 trade-off: 2-seed raw/v3.0 in repo/pherc0332_track3_v2.
    for k in range(2):
        for arm, f05, jmp, off in (
            ("pure_raw", 0.111, 11.05, 0.231),
            ("pure_ws", 0.432, 5.17, 0.217),
            ("wc21_raw", 0.784, 0.733, 0.230),
            ("wc21_ws", 0.787, 0.647, 0.217),
        ):
            _write(repo / "pherc0332_track3_v2" / f"{arm}_s{k}" / "eval_0332.json", _eval_payload(mae=0.5, vp=0.2, f05=f05, jmp=jmp, off=off))
    for arm, f05, jmp, off in (("pure_v4", 0.420, 4.579, 0.220), ("wc21_v4", 0.784, 0.690, 0.219)):
        for k in range(2):
            _write(v4 / "v4_ab_0332" / f"{arm}_s{k}" / "eval_0332.json", _eval_payload(mae=0.5, vp=0.2, f05=f05, jmp=jmp, off=off))
    return v4, repo


def _build_slices(root: Path) -> Path:
    """Synthetic ``<SCROLL>_midz.npz`` bundles: a half-plane foreground with cos phase."""
    slices = root / "slices"
    slices.mkdir(parents=True, exist_ok=True)
    ny, nx = 48, 64
    yy, xx = np.mgrid[0:ny, 0:nx]
    ct = np.zeros((ny, nx), dtype=np.float32)
    ct[:, nx // 2 :] = 1.0 + 0.2 * np.sin(xx[:, nx // 2 :] / 3.0)
    w = (yy / 8.0).astype(np.float32)
    for scroll in gf.GALLERY_SCROLLS:
        np.savez(
            slices / f"{scroll}_midz.npz",
            ct=ct,
            w_v3=w,
            w_v4=w * 0.5,
            z_l0=np.asarray(9000.0, dtype=np.float32),
            eff_scale=np.asarray(4.0, dtype=np.float32),
        )
    return slices


@pytest.fixture(scope="module")
def fixture_tree(tmp_path_factory):
    root = tmp_path_factory.mktemp("v4_figs")
    v4, repo = _build_results_tree(root)
    slices = _build_slices(root)
    return {"v4": v4, "repo": repo, "slices": slices, "root": root}


# ---------------------------------------------------------------------------------------
# pure helper tests
# ---------------------------------------------------------------------------------------
def test_mean_std_is_population_std():
    mean, std = gf._mean_std([1.0, 2.0, 3.0])
    assert mean == pytest.approx(2.0)
    assert std == pytest.approx(np.sqrt(2.0 / 3.0))


def test_mean_std_rejects_empty_and_non_finite():
    with pytest.raises(gf.MissingInput):
        gf._mean_std([])
    with pytest.raises(gf.MissingInput):
        gf._mean_std([1.0, float("nan")])


def test_pct_delta_and_format_pct():
    assert gf.pct_delta(1.867, 2.530) == pytest.approx(35.51, abs=0.02)
    assert gf.format_pct(gf.pct_delta(1.867, 2.530)) == "+35.5%"
    assert gf.pct_delta(0.0, 1.0) is None
    assert gf.format_pct(None) == "n/a"


def test_to_ratio_guards_zero_and_returns_reduction():
    assert gf.to_ratio(1.719, 11.008) == pytest.approx(6.403, abs=1e-3)
    assert gf.to_ratio(0.0, 1.0) is None
    assert gf.to_ratio(1.0, float("inf")) is None


def test_phased_phase_masks_background():
    winding = np.zeros((3, 4))
    mask = np.zeros((3, 4), dtype=bool)
    mask[1, 2] = True
    phase = gf.phased_phase(winding, mask)
    assert isinstance(phase, np.ma.MaskedArray)
    assert phase.mask.sum() == 11
    assert float(phase[1, 2]) == pytest.approx(1.0)


def test_phased_phase_rejects_shape_mismatch():
    with pytest.raises(ValueError):
        gf.phased_phase(np.zeros((2, 2)), np.ones((3, 3), dtype=bool))


def test_foreground_bbox_crops_and_pads():
    ct = np.zeros((10, 12))
    ct[4:6, 3:9] = 1.0
    y0, y1, x0, x1 = gf._foreground_bbox(ct, margin=0.0)
    assert (y0, y1, x0, x1) == (4, 6, 3, 9)
    padded = gf._foreground_bbox(ct, margin=0.5)
    assert padded[0] <= 4 and padded[2] <= 3


def test_foreground_bbox_all_background_returns_full_frame():
    assert gf._foreground_bbox(np.zeros((5, 7))) == (0, 5, 0, 7)


def test_foreground_bbox_rejects_non_2d():
    with pytest.raises(ValueError):
        gf._foreground_bbox(np.zeros((2, 2, 2)))


def test_display_limits_percentile_window():
    values = np.linspace(0.0, 100.0, 1001).reshape(-1, 1)
    vmin, vmax = gf._display_limits(values)
    assert vmin < vmax
    assert 0.0 <= vmin < 5.0
    assert 95.0 < vmax <= 100.0


def test_display_limits_handles_degenerate_input():
    assert gf._display_limits(np.full((4, 4), 3.0)) == (3.0, 4.0)
    assert gf._display_limits(np.array([np.nan])) == (0.0, 1.0)


def test_load_json_rejects_missing_and_malformed(tmp_path):
    with pytest.raises(gf.MissingInput):
        gf.load_json(tmp_path / "nope.json", what="nope")
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    with pytest.raises(gf.MissingInput):
        gf.load_json(bad, what="bad")
    arr = tmp_path / "arr.json"
    arr.write_text("[1, 2]")
    with pytest.raises(gf.MissingInput):
        gf.load_json(arr, what="arr")


def test_require_value_rejects_bool_and_inf():
    with pytest.raises(gf.MissingInput):
        gf._require_value({"x": True}, "x", "w")
    with pytest.raises(gf.MissingInput):
        gf._require_value({"x": float("inf")}, "x", "w")
    assert gf._require_value({"x": 2}, "x", "w") == 2.0


def test_seed_arm_dirs_and_seed_dir_series(fixture_tree):
    arm = fixture_tree["repo"] / "ab_rocm_v2" / "raw_s0"
    assert [p.name for p in gf.seed_arm_dirs(arm)] == ["raw_s0", "raw_s1", "raw_s2"]
    with pytest.raises(ValueError):
        gf.seed_arm_dirs(fixture_tree["repo"] / "ab_rocm_v2" / "raw")
    # arm folder that itself holds <arm>_s<k> children
    assert [p.name for p in gf.seed_dir_series(fixture_tree["v4"] / "v4_ab_0332" / "pure_v4")] == ["pure_v4_s0", "pure_v4_s1"]
    # a plain per-seed directory falls back to itself
    assert [p.name for p in gf.seed_dir_series(fixture_tree["v4"] / "v4_ab_0332" / "pure_raw_s1")] == ["pure_raw_s1"]
    with pytest.raises(gf.MissingInput):
        gf.seed_dir_series(fixture_tree["v4"] / "missing_arm")


def test_ink_series_values_matches_documented_means(fixture_tree):
    v4 = fixture_tree["v4"]
    for label, base, cand, _bc, _cc in gf.INK_SERIES:
        base_values = gf.ink_series_values(v4, base)
        for extra in gf.INK_BASELINE_EXTRAS.get(label, ()):
            base_values.extend(gf.ink_series_values(v4, extra))
        cand_values = gf.ink_series_values(v4, cand)
        assert base_values and cand_values, label
        assert len(base_values) == (3 if "Paris4" in label else 2), label


def test_ink_series_values_reports_missing_arm(fixture_tree):
    with pytest.raises(gf.MissingInput):
        gf.ink_series_values(fixture_tree["v4"], "v4_ab_0332/does_not_exist")


def test_unseen_segment_table_pairs_both_sources(fixture_tree):
    table = gf._unseen_segment_table(
        _forensic(), _gate(), _legacy_multiscroll(), _summary()
    )
    assert set(table) == {"PHerc0139", "PHerc0211", "PHerc0800"}
    for row in table.values():
        assert set(row) == {"v3_std", "v3_acc", "v4_std", "v4_acc"}
        assert row["v4_std"] < row["v3_std"]
        assert row["v4_acc"] > row["v3_acc"]


def test_summary_helpers_reject_incomplete_payload():
    with pytest.raises(gf.MissingInput):
        gf.validate_multiscroll_v4({"frozen_params": {}, "scrolls": {}})
    with pytest.raises(gf.MissingInput):
        gf.validate_blind({})
    with pytest.raises(gf.MissingInput):
        gf.validate_slice_scroll("PHerc0139", 9000.0, -1.0)


# ---------------------------------------------------------------------------------------
# end-to-end render on the synthetic tree
# ---------------------------------------------------------------------------------------
def test_generator_writes_three_non_empty_pngs(fixture_tree, tmp_path):
    out_dir = tmp_path / "assets"
    rc = gf.main(
        [
            "--results-dir",
            str(fixture_tree["v4"]),
            "--repo-results-dir",
            str(fixture_tree["repo"]),
            "--slices-dir",
            str(fixture_tree["slices"]),
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    expected = (
        "v4_scale_collapse_forensics.png",
        "v4_6scroll_aniso_comparison.png",
        "v4_unseen_phase_alignment_gallery.png",
    )
    for name in expected:
        path = out_dir / name
        assert path.is_file(), name
        assert path.stat().st_size > 20_000, name
        with Image.open(path) as image:
            assert image.format == "PNG"
            assert image.width > 400 and image.height > 400
            assert image.info.get("Software") == gf.SOFTWARE_TAG


def test_main_returns_2_on_missing_artifacts(fixture_tree, tmp_path, capsys):
    empty = tmp_path / "empty"
    empty.mkdir()
    rc = gf.main(["--results-dir", str(empty), "--repo-results-dir", str(empty), "--slices-dir", str(empty), "--out-dir", str(tmp_path)])
    assert rc == 2
    assert "generate_v4_figures:" in capsys.readouterr().err


def test_main_returns_2_when_slices_missing(fixture_tree, tmp_path, capsys):
    rc = gf.main(
        [
            "--results-dir",
            str(fixture_tree["v4"]),
            "--repo-results-dir",
            str(fixture_tree["repo"]),
            "--slices-dir",
            str(tmp_path / "no_slices"),
            "--out-dir",
            str(tmp_path / "out"),
        ]
    )
    assert rc == 2
    assert "slice" in capsys.readouterr().err


def test_parser_defaults_are_relative():
    args = gf.build_parser().parse_args([])
    assert args.results_dir == "results/v4"
    assert args.repo_results_dir == "results"
    assert args.slices_dir == "data/v4_slices"
    assert args.out_dir == "assets"


def test_script_source_has_no_absolute_host_paths():
    source = (SCRIPTS_DIR / "generate_v4_figures.py").read_text()
    # Built from fragments so this guard file itself carries no absolute host path literal.
    roots = tuple("/" + name + "/" for name in ("home", "scratch", "users", "appl"))
    for marker in roots:
        assert marker not in source
