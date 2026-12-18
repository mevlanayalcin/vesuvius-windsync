"""Unit tests for v3.0 evaluation, Z-slab surface rendering, WSM unwrapping, and multiscroll helpers."""
from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import types
from typing import Any

import numpy as np
from PIL import Image
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts import eval_ink_and_surfaces as eis
from scripts import render_ct_comparisons as rcc
from scripts import run_multiscroll_eval as rme
from tests.test_render_ct_comparisons import ramp_volume, write_zarr_array
from tests.test_zarr_export import _make_synthetic_field
from vesuvius_windsync.io import WindingStoreData


def _write_tifxyz(seg_dir: Path, zyx: np.ndarray, *, invalid_mask: np.ndarray | None = None) -> Path:
    seg_dir.mkdir(parents=True, exist_ok=True)
    for ax, fname in ((2, "x.tif"), (1, "y.tif"), (0, "z.tif")):
        arr = zyx[..., ax].astype(np.float32, copy=True)
        if invalid_mask is not None:
            arr[invalid_mask] = -1.0
        Image.fromarray(arr, mode="F").save(str(seg_dir / fname))
    (seg_dir / "meta.json").write_text(json.dumps({"format": "tifxyz", "scale": [1.0, 1.0]}))
    return seg_dir


class _BranchCutField:
    """Synthetic sheet whose raw winding jumps at atan2's cut but unwraps to 10."""

    s_theta = -1.0

    # Cut at the seam of the full-turn patch (just below its first azimuth pi-0.5), not at theta=0:
    # phi must be the patch's true continuous azimuth, otherwise wt itself carries a spurious 1-wrap
    # that no theta-unwrapping can remove. Kept 0.05 rad off the first grid node (~1.2 voxels at
    # radius 24) so float32 .tifxyz round-trips cannot flip a whole column onto the other side.
    cut_theta = float(np.pi - 0.55)

    def evaluate(self, pts_zyx: np.ndarray, umb: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pts = np.asarray(pts_zyx, dtype=np.float64)
        centre = np.asarray(umb(pts[:, 0]), dtype=np.float64).reshape(-1, 2)
        th = np.arctan2(pts[:, 1] - centre[:, 0], pts[:, 2] - centre[:, 1])
        phi = np.where(th >= self.cut_theta, th, th + 2.0 * np.pi)
        wt = 10.0 - self.s_theta * phi / (2.0 * np.pi)
        return wt + self.s_theta * th / (2.0 * np.pi), wt, th

    def evaluate_defect(self, pts_zyx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = len(pts_zyx)
        return np.zeros(n, dtype=np.float64), np.full(n, 0.12, dtype=np.float64)

    def predict_relative(self, p1_zyx: np.ndarray, p2_zyx: np.ndarray, umb: Any) -> np.ndarray:
        _, wt1, th1 = self.evaluate(p1_zyx, umb)
        _, wt2, th2 = self.evaluate(p2_zyx, umb)
        dth = np.arctan2(np.sin(th2 - th1), np.cos(th2 - th1))
        return wt2 - wt1 + self.s_theta * dth / (2.0 * np.pi)


def _constant_umb(z: np.ndarray | float) -> np.ndarray:
    z_arr = np.atleast_1d(np.asarray(z, dtype=np.float64))
    out = np.tile([50.0, 50.0], (len(z_arr), 1))
    return out[0] if np.ndim(z) == 0 else out


def _branch_cut_grid(*, rows: int = 6, cols: int = 24) -> tuple[np.ndarray, np.ndarray]:
    z_g = np.linspace(16.0, 48.0, rows)
    # endpoint=False: a full-turn patch must not duplicate the seam column, otherwise the
    # wrap-around column is a second (different-W) copy of the first azimuth.
    phi_g = np.linspace(np.pi - 0.5, 3.0 * np.pi - 0.5, cols, endpoint=False)
    Zg, Phi = np.meshgrid(z_g, phi_g, indexing="ij")
    radius = 24.0
    zyx = np.stack([Zg, 50.0 + radius * np.sin(Phi), 50.0 + radius * np.cos(Phi)], axis=-1)
    return zyx, Phi


def test_zarr_reader_chunked_sample_trilinear_matches_small(tmp_path: Path) -> None:
    data = ramp_volume((12, 48, 48))
    zpath = write_zarr_array(tmp_path / "vol", data, chunks=(4, 16, 16))
    reader = rcc.ZarrVolumeSlabReader(zpath)

    rng = np.random.default_rng(7)
    base = np.column_stack([
        rng.uniform(0.2, 10.8, size=1024),
        rng.uniform(0.2, 46.8, size=1024),
        rng.uniform(0.2, 46.8, size=1024),
    ])
    big = np.tile(base, (270, 1))  # 276,480 > 262,144 chunk boundary
    assert len(big) > 262_144

    small_vals = reader.sample_trilinear(base)
    big_vals = reader.sample_trilinear(big)
    np.testing.assert_array_equal(big_vals, np.tile(small_vals, 270))


@pytest.mark.parametrize("order", ["sin_cos", "cos_sin"])
@pytest.mark.parametrize("step", [1.0, 32.0 / 9.6])
def test_adjacent_windings_keep_one_sample_at_seam(monkeypatch, order, step):
    model = types.SimpleNamespace(dr_per_winding=8.0, theta_yx_order=order)
    monkeypatch.setattr(eis, "spiral_points_to_slice", lambda model, points, device: points)
    strips = [
        eis._prepare_winding_arc(
            model, winding=w, z_mid=0.0, arc_step_vox=step, device=eis.torch.device("cpu"),
        )
        for w in range(20, 43)
    ]
    # A missing angular sector makes the gap too wide. Duplicating the endpoint makes it zero.
    for left, right in zip(strips, strips[1:]):
        assert np.linalg.norm(right[0] - left[-1]) == pytest.approx(step, rel=0.01)


@pytest.mark.parametrize("order", ["sin_cos", "cos_sin"])
@pytest.mark.parametrize("step", [1.0, 32.0 / 9.6])
def test_corrugated_turn_spacing(monkeypatch, order, step):
    model = types.SimpleNamespace(dr_per_winding=32.0, theta_yx_order=order)

    def corrugate(model, points, device):
        out = points.copy()
        y, x = points[:, 1:].T
        angle = np.arctan2(y, x) if order == "sin_cos" else np.arctan2(x, y)
        out[:, 1:] *= (1 + 0.02 * np.sin(16 * angle))[:, None]
        return out

    monkeypatch.setattr(eis, "spiral_points_to_slice", corrugate)
    yx = eis._prepare_winding_arc(model, winding=25, z_mid=0., arc_step_vox=step, device=None)
    end = [0., 832.] if order == "sin_cos" else [832., 0.]
    pts = np.column_stack([np.zeros(len(yx) + 1), np.vstack([yx, end])])
    spacing = np.linalg.norm(np.diff(corrugate(model, pts, None), axis=0), axis=1)
    assert np.percentile(np.abs(spacing / step - 1), 95) < 0.001


def test_arc_handles_collapsed_interval(monkeypatch):
    model = types.SimpleNamespace(dr_per_winding=8.0, theta_yx_order="sin_cos")

    def collapse(model, points, device):
        out = points.copy()
        out[2] = out[1]
        return out

    monkeypatch.setattr(eis, "spiral_points_to_slice", collapse)
    yx = eis._prepare_winding_arc(model, winding=20, z_mid=0., arc_step_vox=1., device=None)
    assert np.isfinite(yx).all()
    assert np.all(np.diff(np.unwrap(np.arctan2(yx[:, 0], yx[:, 1]))) > 0)


def test_eval_ink_zslab_matches_single_strip_and_apex_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data = ramp_volume((24, 96, 96))
    zpath = write_zarr_array(tmp_path / "vol", data, chunks=(8, 32, 32))
    reader = rcc.ZarrVolumeSlabReader(zpath, max_cached_chunks=512)

    cx, cy = 48.0, 48.0
    model = types.SimpleNamespace(dr_per_winding=8.0, theta_yx_order="sin_cos")
    monkeypatch.setattr(
        eis,
        "spiral_points_to_slice",
        lambda _m, sp, _dev: sp + np.array([[0.0, cy, cx]], dtype=np.float64),
    )

    z_vals = np.linspace(2.0, 18.0, 13, dtype=np.float64)
    offs = (-1.0, 0.0, 1.0)
    dev = eis.torch.device("cpu")

    singles = [
        eis._sample_single_winding_strip(
            model, reader, winding=w, z_values_l0=z_vals,
            arc_step_vox=1.5, coord_scale=1.0, normal_offsets_vox=offs, device=dev,
        )
        for w in (1, 2)
    ]
    zslab_comps, zslab_pts, widths = eis._sample_winding_band_zslab(
        model, reader, windings=(1, 2), z_values_l0=z_vals,
        arc_step_vox=1.5, coord_scale=1.0, normal_offsets_vox=offs, device=dev,
        z_slab_rows=5, return_pts=True,
    )

    assert len(zslab_comps) == 2
    assert set(widths.keys()) == {1, 2}
    for idx, (sc, sp) in enumerate(singles):
        np.testing.assert_array_equal(zslab_comps[idx], sc)
        np.testing.assert_array_equal(zslab_pts[idx], sp)

    # A real importable apex module proves the module-top sys.modules guard is what blocks it.
    guard_dir = tmp_path / "guard"
    guard_dir.mkdir()
    (guard_dir / "apex.py").write_text("AVAILABLE = True\n")
    env = os.environ.copy()
    python_path = [str(guard_dir), str(REPO_ROOT)]
    if env.get("PYTHONPATH"):
        python_path.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(python_path)
    proc = subprocess.run(
        [sys.executable, "-c", (
            "import scripts.eval_ink_and_surfaces; "
            "exec('try:\\n    import apex\\nexcept ImportError:\\n    print(\"APEX_GUARD_OK\")\\n"
            "else:\\n    raise SystemExit(\"apex guard missing\")')"
        )],
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert "APEX_GUARD_OK" in proc.stdout

    # Verify --skip-if-done early exit
    done_dir = tmp_path / "done_ink"
    (done_dir / "ink_metrics").mkdir(parents=True)
    (done_dir / "surface_ink_summary.json").write_text("{}\n")
    (done_dir / "ink_metrics" / "metrics.json").write_text("{}\n")
    rc = eis.main([
        "--ckpt", str(tmp_path / "missing.ckpt"),
        "--arm-label", "test_arm",
        "--umbilicus", str(tmp_path / "missing.json"),
        "--ct-l3-zarr", str(zpath),
        "--spiral-fitting-dir", str(tmp_path),
        "--ink-model-dir", str(tmp_path),
        "--out-dir", str(done_dir),
        "--skip-if-done",
    ])
    assert rc == 0


def test_wsm_seeds_and_branch_cut_unwrapping(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Stub optional vesuvius and zarr dependencies when running in minimal CI environments
    ves_names = [
        "vesuvius",
        "vesuvius.neural_tracing",
        "vesuvius.neural_tracing.winding_models",
        "vesuvius.neural_tracing.winding_models.legacy",
        "vesuvius.neural_tracing.winding_models.legacy.winding_surface_v4",
        "vesuvius.neural_tracing.winding_models.legacy.winding_surface_v4.patch_grow",
    ]
    for name in ves_names:
        mod = types.ModuleType(name)
        if name.endswith("patch_grow"):
            mod.GrowConfig = object
            mod.grow_surface_from_seed = lambda *a, **k: None
            mod.load_surface_model = lambda *a, **k: None
        monkeypatch.setitem(sys.modules, name, mod)
    if "zarr" not in sys.modules:
        monkeypatch.setitem(sys.modules, "zarr", types.ModuleType("zarr"))

    ewsm = importlib.import_module("scripts.eval_winding_surface_model")

    sl_dir = tmp_path / "slice_lines"
    sl_dir.mkdir()
    pts_list = [[400.0 + i, 400.0, 8800.0] for i in range(25)]
    pts_dict = [{"position": [400.0 + i, 400.0, 9200.0]} for i in range(25)]
    (sl_dir / "a.json").write_text(json.dumps({"line_points": pts_list}))
    (sl_dir / "b.json").write_text(json.dumps({"line_points": pts_dict}))

    seeds = ewsm._pherc0332_seeds(sl_dir, 1800.0, 4500.0, 6)
    assert len(seeds) == 2
    assert abs(seeds[0]["zyx"][0] - 2200.0) < 1e-6
    assert abs(seeds[1]["zyx"][0] - 2300.0) < 1e-6

    # Raw W jumps by one at theta=+-pi; the grown-mesh statistic must use continuous windings.
    field = _BranchCutField()
    zyx, _phi = _branch_cut_grid()
    valid = np.ones(zyx.shape[:2], dtype=bool)
    raw, wt, th = field.evaluate(zyx[valid], _constant_umb)
    # The raw total winding spans a full unwrap unit across atan2's cut (a std threshold would
    # depend on the arbitrary cut azimuth, so assert the exact jump magnitude instead).
    assert float(np.ptp(raw)) > 0.9
    assert np.array_equal(np.unique(np.round(raw, 6)), np.array([10.0, 11.0]))
    w_unw = ewsm._unwrap_patch_windings(
        wt.reshape(valid.shape), th.reshape(valid.shape), valid, field.s_theta,
    )
    assert float(np.std(w_unw)) < 0.05

    grown = types.SimpleNamespace(valid=valid, pts_zyx=zyx, tiles=[], loop_closures=[])
    monkeypatch.setattr(ewsm, "GrowConfig", lambda **kwargs: kwargs)
    monkeypatch.setattr(ewsm, "grow_surface_from_seed", lambda *args, **kwargs: grown)
    summary = ewsm._run_scroll_wsm(
        "synthetic", object(), object(),
        [{"seed_id": "seam", "zyx": zyx[0, 0].tolist(), "normal_zyx": None}],
        field, _constant_umb, tmp_path / "wsm_out", 9.6, 4, 81, "cpu",
    )
    assert summary["seeds"][0]["status"] == "ok"
    assert summary["seeds"][0]["winding_std"] < 0.05

    # Preview tifxyz export (>400 vertices) uses module-level vc_reader.tifxyz.write(path, surf).
    zyx_big, _ = _branch_cut_grid(rows=24, cols=24)
    valid_big = np.ones(zyx_big.shape[:2], dtype=bool)
    written: list[tuple[str, object, bool]] = []
    vc_reader_mod = types.ModuleType("vc_reader")
    tifxyz_mod = types.ModuleType("vc_reader.tifxyz")
    tifxyz_mod.write = lambda p, s, overwrite=False: written.append((p, s, overwrite))
    vc_reader_mod.tifxyz = tifxyz_mod
    monkeypatch.setitem(sys.modules, "vc_reader", vc_reader_mod)
    monkeypatch.setitem(sys.modules, "vc_reader.tifxyz", tifxyz_mod)
    surf_obj = types.SimpleNamespace(id="stub_surf")
    grown_big = types.SimpleNamespace(
        valid=valid_big, pts_zyx=zyx_big, tiles=[], loop_closures=[],
        to_tifxyz=lambda uuid="": surf_obj,
    )
    monkeypatch.setattr(ewsm, "grow_surface_from_seed", lambda *args, **kwargs: grown_big)
    vol_stub = np.full((64, 64, 64), 120, dtype=np.uint8)
    s_big = ewsm._run_scroll_wsm(
        "synthetic", object(), vol_stub,
        [{"seed_id": "tile_001.tifxyz", "zyx": zyx_big[0, 0].tolist(), "normal_zyx": None}],
        field, _constant_umb, tmp_path / "wsm_out_big", 9.6, 4, 81, "cpu",
    )
    assert s_big["seeds"][0]["status"] == "ok"
    assert written == [(str(tmp_path / "wsm_out_big" / "wsm_grown_tile_001.tifxyz"), surf_obj, True)]
    assert (tmp_path / "wsm_out_big" / "wsm_surface_preview.png").is_file()


def test_multiscroll_polar_rays_segment_unwrapping_and_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    umb_path = tmp_path / "umb.json"
    umb_path.write_text(json.dumps({
        "control_points": [{"z": 0.0, "y": 600.0, "x": 600.0}, {"z": 200.0, "y": 600.0, "x": 600.0}]
    }))
    rays_npz = rme.build_polar_seed_rays(umb_path, (300, 1200, 1200), (64, 256))
    seed_xyz = np.load(rays_npz)["seed_xyz"]
    assert np.allclose(np.unique(seed_xyz[:, 2]), np.array([128.0, 192.0]))
    assert len(seed_xyz) == 36  # 64-row Z spacing, 240-row radii, and 260-voxel arc spacing

    # >4000 valid points catch accidental defect-atlas subsampling; only raw kNN may subsample.
    field = _BranchCutField()
    defect_sizes: list[int] = []
    real_defect = field.evaluate_defect

    def recording_defect(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        defect_sizes.append(len(pts))
        return real_defect(pts)

    monkeypatch.setattr(field, "evaluate_defect", recording_defect)
    zyx, _phi = _branch_cut_grid(rows=130, cols=64)
    inv = np.zeros(zyx.shape[:2], dtype=bool)
    inv[0, 0] = True
    seg_root = tmp_path / "segments"
    _write_tifxyz(seg_root / "w_full_turn", zyx, invalid_mask=inv)

    raw_store = WindingStoreData(
        origin=np.array([[32.0, 50.0, 50.0]], dtype=np.float32),
        step=np.array([[0.0, 0.0, 1.0]], dtype=np.float32),
        seed_winding=np.array([10], dtype=np.int16),
        crossing_t=np.array([12.0, 36.0], dtype=np.float32),
        crossing_level=np.array([0, 1], dtype=np.int16),
        offsets=np.array([0, 2], dtype=np.int64),
        shard_ray_counts=[1],
        shard_names=["shard_0"],
    )
    seg_eval = rme._evaluate_segments(seg_root, field, _constant_umb, raw_store, (0, 68))
    assert seg_eval["num_segments_eval"] == 1
    assert seg_eval["windsync_median_sheet_std"] < 0.05
    assert seg_eval["windsync_acc_025w"] > 0.99
    assert abs(seg_eval["median_curl_at_segments"] - 0.12) < 1e-4
    assert defect_sizes == [int(zyx.size // 3 - inv.sum())]

    # Verify multiscroll_scroll_done.json resume path skips compute completely
    unseen_root = tmp_path / "unseen"
    (unseen_root / "PHerc0800" / "vol.zarr" / "0").mkdir(parents=True)
    out_dir = tmp_path / "ms_out"
    s_out = out_dir / "PHerc0800"
    (s_out / "winding_field_vc3d.ome.zarr").mkdir(parents=True)
    (s_out / "winding_field_vc3d.ome.zarr" / ".zattrs").write_text("{}")
    (s_out / "xy_mid_snapshot.npz").write_bytes(b"stub")
    sentinel = {"detected_chirality": "CW (s_theta=-1)", "reused": True}
    (s_out / "multiscroll_scroll_done.json").write_text(json.dumps(sentinel))

    rc = rme.main([
        "--unseen-root", str(unseen_root),
        "--scrolls", "PHerc0800",
        "--villa-dir", str(tmp_path),
        "--model-9um-ckpt", str(tmp_path / "missing.pth"),
        "--out-dir", str(out_dir),
    ])
    assert rc == 0
    merged = json.loads((out_dir / "multiscroll_eval.json").read_text())
    assert merged["PHerc0800"] == sentinel


def test_atomic_json_write_preserves_completed_scroll_on_interruption(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "multiscroll_scroll_done.json"
    target.write_text('{"old": true}\n')
    real_write_text = Path.write_text

    def interrupted_write(self: Path, data: str, *args: Any, **kwargs: Any) -> int:
        if self != target and self.parent == target.parent and self.name.startswith(target.name):
            real_write_text(self, data[:7], *args, **kwargs)
            raise OSError("injected interrupted write")
        return real_write_text(self, data, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", interrupted_write)
    with pytest.raises(OSError, match="injected"):
        rme._write_json_atomic(target, {"new": True})
    assert target.read_text() == '{"old": true}\n'
    assert not list(tmp_path.glob(f"{target.name}*.tmp"))


def test_multiscroll_eval_only_finite_curl_and_missing_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    sdir = tmp_path / "unseen" / "PHerc0800"
    (sdir / "vol.zarr" / "0").mkdir(parents=True)
    (sdir / "vol.zarr" / "0" / ".zarray").write_text(json.dumps({"shape": [12800, 8, 8]}))
    (sdir / "umbilicus.json").write_text(json.dumps({
        "control_points": [{"z": 0.0, "y": 4.0, "x": 4.0}, {"z": 20000.0, "y": 4.0, "x": 4.0}],
    }))
    out_dir = tmp_path / "eval_out"
    wi_dir = out_dir / "PHerc0800" / "winding_inference"
    wi_dir.mkdir(parents=True)
    (wi_dir / "manifest.json").write_text("{}\n")

    raw_store = WindingStoreData(
        origin=np.array([[32.0, 4.0, 4.0]], dtype=np.float32),
        step=np.array([[0.0, 0.0, 1.0]], dtype=np.float32),
        seed_winding=np.array([10], dtype=np.int16),
        crossing_t=np.array([1.0, 2.0], dtype=np.float32),
        crossing_level=np.array([0, 1], dtype=np.int16),
        offsets=np.array([0, 2], dtype=np.int64),
        shard_ray_counts=[1],
        shard_names=["shard_0"],
    )
    field, _umb = _make_synthetic_field(s_theta=-1.0, w_shift=10.0)
    field.curl_defect = np.full((4, 4, 4), np.nan, dtype=np.float32)
    field.curl_defect.reshape(-1)[:4] = [3.0, 4.0, np.nan, np.inf]
    result = types.SimpleNamespace(field=field, purified_store=raw_store, stats={"kept": True})

    monkeypatch.setattr(rme, "load_winding_store", lambda *args, **kwargs: raw_store)
    monkeypatch.setattr(rme, "_load_any_winding_store", lambda *args, **kwargs: raw_store)
    monkeypatch.setattr(rme, "solve_winding_field", lambda *args, **kwargs: result)
    monkeypatch.setattr(rme, "save_winding_store", lambda *args, **kwargs: None)
    monkeypatch.setattr(rme, "generate_vc3d_constraints", lambda *args, **kwargs: ([], []))
    monkeypatch.setattr(rme, "export_point_collections", lambda *args, **kwargs: None)
    monkeypatch.setattr(rme, "export_vc3d_ome_zarr", lambda *args, **kwargs: {"complete": True})

    class _FakeVolume:
        def __getitem__(self, z: int) -> np.ndarray:
            assert z == 11776  # mid of the PHerc0800 z_band (10752, 12800)
            return np.zeros((8, 8), dtype=np.uint8)

    fake_zarr = types.ModuleType("zarr")
    fake_zarr.open = lambda *args, **kwargs: _FakeVolume()
    monkeypatch.setitem(sys.modules, "zarr", fake_zarr)
    argv = [
        "--unseen-root", str(sdir.parent),
        "--scrolls", "PHerc0800",
        "--villa-dir", str(tmp_path),
        "--model-9um-ckpt", str(tmp_path / "missing.pth"),
        "--out-dir", str(out_dir),
        "--eval-only",
    ]
    assert rme.main(argv) == 0
    done = json.loads((out_dir / "PHerc0800" / "multiscroll_scroll_done.json").read_text())
    assert done["solve_stats"]["kept"] is True
    assert done["solve_stats"]["curl_rms"] == pytest.approx(float(np.sqrt((9.0 + 16.0) / 2.0)))
    assert done["solve_stats"]["curl_finite_voxels"] == 2
    assert "curl_rms=3.5355" in capsys.readouterr().out

    missing_argv = argv.copy()
    missing_argv[missing_argv.index("--out-dir") + 1] = str(tmp_path / "missing_out")
    with pytest.raises(FileNotFoundError, match="--eval-only"):
        rme.main(missing_argv)


def test_multiscroll_points_strips_conversion_and_ct_fg_filter(tmp_path: Path) -> None:
    # 1. Verify _points_strips_to_winding_store filters len<2 & degenerate strips and preserves exact ZYX points
    pts_xyz = np.array([
        [90.0, 50.0, 32.0],   # strip 0 (len=1, dropped)
        [70.0, 50.0, 32.0],   # strip 1 (len=3, valid)
        [86.0, 50.0, 32.0],
        [102.0, 50.0, 32.0],
        [60.0, 60.0, 32.0],   # strip 2 (len=2, zero-length degenerate, dropped)
        [60.0, 60.0, 32.0],
        [50.0, 80.0, 40.0],   # strip 3 (len=2, diagonal y+x valid)
        [50.0, 96.0, 40.0],
    ], dtype=np.float32)
    pts_w = np.array([5, 10, 11, 12, 3, 4, 2, 3], dtype=np.int16)
    offsets = np.array([0, 1, 4, 6, 8], dtype=np.int64)

    store = rme._points_strips_to_winding_store(pts_xyz, pts_w, offsets)
    assert store.num_rays == 2
    assert store.num_crossings == 5
    np.testing.assert_array_equal(store.seed_winding, np.array([10, 2], dtype=np.int16))
    expected_zyx = np.concatenate([pts_xyz[1:4, ::-1], pts_xyz[6:8, ::-1]], axis=0)
    np.testing.assert_allclose(store.crossing_positions_zyx(), expected_zyx, atol=1e-4)

    # 2. Verify CT foreground filter retains shell annulus and drops outer empty air
    ct = np.zeros((16, 128, 128), dtype=np.uint8)
    yy, xx = np.ogrid[:128, :128]
    r_grid = np.hypot(yy - 64.0, xx - 64.0)
    # Place papyrus shell only in r in [24, 36] at scale-1/2 (L0 r in [240, 360] when shape=4x)
    ct[:, (r_grid >= 24.0) & (r_grid <= 36.0)] = 150
    vol_root = tmp_path / "fg_vol.zarr"
    write_zarr_array(vol_root / "2", ct, chunks=(8, 64, 64))
    umb_path = tmp_path / "umb_fg.json"
    umb_path.write_text(json.dumps({
        "control_points": [{"z": 0.0, "y": 512.0, "x": 512.0}, {"z": 256.0, "y": 512.0, "x": 512.0}]
    }))
    rays_npz = rme.build_polar_seed_rays(
        umb_path, (128, 1024, 1024), (0, 128),
        z_spacing=64.0, r_min=200.0, r_step=100.0, arc_step=200.0,
        fg_zarr_path=vol_root, fg_threshold=50.0,
    )
    arr = np.load(rays_npz)["seed_xyz"]
    r_kept = np.hypot(arr[:, 0] - 512.0, arr[:, 1] - 512.0)
    assert len(r_kept) > 0
    assert float(r_kept.max()) <= 310.0


def test_eval_ink_reuse_renders_and_cudnn_benchmark_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    guard = tmp_path / "g"
    guard.mkdir()
    (guard / "sitecustomize.py").write_text(
        "import torch\n"
        "type(torch.backends.cudnn).benchmark = property(lambda s: False, lambda s, v: None)\n"
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{guard}{os.pathsep}{env.get('PYTHONPATH', '')}"
    proc = subprocess.run(
        [sys.executable, "-c", "import torch; torch.backends.cudnn.benchmark = True; assert torch.backends.cudnn.benchmark is False; print('CUDNN_GUARD_OK')"],
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert "CUDNN_GUARD_OK" in proc.stdout

    # Verify --reuse-renders skips Z-slab sampling and builds valid summary from existing renders
    out_dir = tmp_path / "reuse_out"
    (out_dir / "ink").mkdir(parents=True)
    Image.fromarray(np.zeros((100, 120), dtype=np.uint8)).save(str(out_dir / "ink" / "w020-022_flat.000.jpg"))
    Image.fromarray(np.zeros((100, 80), dtype=np.uint8)).save(str(out_dir / "ink" / "w020-022_flat.001.jpg"))
    Image.fromarray(np.zeros((64, 128), dtype=np.uint8)).save(str(out_dir / "strip_32um_preview.png"))

    data = ramp_volume((16, 64, 64))
    zpath = write_zarr_array(tmp_path / "vol", data, chunks=(8, 32, 32))
    umb_path = tmp_path / "u.json"
    umb_path.write_text(json.dumps({"control_points": [{"z": 0.0, "y": 32.0, "x": 32.0}, {"z": 64.0, "y": 32.0, "x": 32.0}]}))
    fake_model = types.SimpleNamespace(z_begin=0.0, z_end=16.0, dr_per_winding=16.0, theta_yx_order="sin_cos")
    monkeypatch.setattr(eis, "_import_spiral_fitting", lambda _d: {})
    monkeypatch.setattr(eis, "load_spiral_model", lambda *_a, **_k: fake_model)
    monkeypatch.setattr(eis, "verify_theta_order", lambda *_a, **_k: ("sin_cos", 0.0))
    monkeypatch.setattr(eis, "_sample_winding_band_zslab", lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("should reuse renders")))

    rc = eis.main([
        "--ckpt", str(tmp_path / "dummy.ckpt"),
        "--arm-label", "reuse_test",
        "--umbilicus", str(umb_path),
        "--ct-l3-zarr", str(zpath),
        "--spiral-fitting-dir", str(tmp_path),
        "--ink-model-dir", str(tmp_path),
        "--windings", "20:22",
        "--skip-ink",
        "--reuse-renders",
        "--out-dir", str(out_dir),
    ])
    assert rc == 0
    s = json.loads((out_dir / "surface_ink_summary.json").read_text())
    assert s["strip_shape_hw"] == [100, 200]




@pytest.mark.parametrize("samples,expected", [(1, 0.), (2, 1.5), (3, 4. / 3.)])
def test_arc_samples_average_after_maximum(samples, expected):
    # The brighter depth swaps across the pixel. Taking max after averaging
    # would produce zero at all sample counts.
    reader = types.SimpleNamespace(sample_trilinear=lambda p: p[:, 0] * p[:, 2])
    points = np.zeros((2, 4, 3))
    out = eis._project_arc_pixels(reader, points, np.array([0., 0., 6.]),
                                  np.array([1., 0., 0.]), (-1., 1.), 1., samples)
    np.testing.assert_allclose(out, np.full((2, 4), expected))


def test_arc_samples_protect_existing_output(tmp_path):
    frozen = tmp_path / "surface_ink_summary.json"
    frozen.write_text("{}")
    with pytest.raises(SystemExit) as exc:
        eis.main(["--ckpt", "unused", "--arm-label", "pure", "--umbilicus", "unused",
                  "--ct-l3-zarr", "unused", "--spiral-fitting-dir", "unused",
                  "--ink-model-dir", "unused", "--out-dir", str(tmp_path), "--arc-samples", "3"])
    assert exc.value.code == 2
    assert frozen.read_text() == "{}"
