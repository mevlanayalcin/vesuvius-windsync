"""Unit & integration tests for vesuvius-windsync (Stage 1/2/3 + VC3D + CLI + WindingInferenceStore parity)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

import numpy as np
import pytest

from vesuvius_windsync import (
    FieldConfig,
    WindingField,
    WindingStoreData,
    cli,
    export_point_collections,
    generate_vc3d_constraints,
    load_point_collections,
    load_umbilicus,
    load_winding_field,
    load_winding_store,
    save_winding_field,
    save_winding_store,
    solve_stage1_poisson,
    solve_winding_field,
)
from vesuvius_windsync.graph import compute_ray_geometry


def _make_synthetic_spiral_store(
    *,
    s_true: float = 1.0,
    inject_defects: bool = True,
    seed: int = 7,
) -> tuple[WindingStoreData, object, np.ndarray, np.ndarray, object, dict[str, list[np.ndarray]]]:
    """Generate a spatially varying 3D spiral scroll with exact crossings & optional defects."""
    rng = np.random.default_rng(seed)
    center_yx = np.array([150.0, 150.0], dtype=np.float64)
    umb_fn = lambda z: np.broadcast_to(center_yx, (len(np.atleast_1d(z)), 2)).astype(np.float64)

    def w_true_fn(pts_zyx: np.ndarray) -> np.ndarray:
        z = pts_zyx[:, 0]
        dy = pts_zyx[:, 1] - center_yx[0]
        dx = pts_zyx[:, 2] - center_yx[1]
        r = np.hypot(dy, dx)
        th = np.arctan2(dy, dx)
        d_local = 13.0 + 0.6 * np.sin(0.05 * z)
        return (r - 20.0) / d_local + s_true * (th / (2.0 * np.pi))

    def _ray_crossings(orig: np.ndarray, step_vec: np.ndarray, t_grid: np.ndarray) -> np.ndarray:
        pts = orig[None, :] + t_grid[:, None] * step_vec[None, :]
        dy = pts[:, 1] - center_yx[0]
        dx = pts[:, 2] - center_yx[1]
        r = np.hypot(dy, dx)
        th = np.unwrap(np.arctan2(dy, dx))
        d_local = 13.0 + 0.6 * np.sin(0.05 * pts[:, 0])
        w = (r - 20.0) / d_local + s_true * (th / (2.0 * np.pi))
        w_min = int(np.ceil(w.min()))
        w_max = int(np.floor(w.max()))
        targets = np.arange(max(1, w_min), w_max + 1, dtype=np.float64)
        if len(targets) < 3 or not np.all(np.diff(w) > 0):
            return np.empty((0,), dtype=np.float64)
        return np.interp(targets, w, t_grid)

    origins, steps, seeds, ts_list, lvls_list = [], [], [], [], []
    clean_zone_pts, crushed_zone_pts = [], []
    rescued_blind_pts, rescued_strong_pts = [], []

    z_vals = np.linspace(40.0, 160.0, 13)
    angles = np.linspace(-np.pi + 0.12, np.pi - 0.12, 36, endpoint=False)
    t_dense = np.linspace(25.0, 135.0, 400)

    for zi, z in enumerate(z_vals):
        for ai, ang in enumerate(angles):
            phi_tilt = 0.0 if (ai % 2 == 0) else (0.45 if ai % 4 == 1 else -0.45)
            ray_ang = ang + phi_tilt
            z_tilt = 0.0 if (ai % 4 != 0) else 0.45
            dir_yx = np.array([np.sin(ray_ang), np.cos(ray_ang)], dtype=np.float64)
            step_vec = np.array([
                z_tilt,
                dir_yx[0] * np.sqrt(1.0 - z_tilt * z_tilt),
                dir_yx[1] * np.sqrt(1.0 - z_tilt * z_tilt),
            ], dtype=np.float64)
            step_vec /= np.linalg.norm(step_vec)
            orig = np.array([
                z - 12.0 * z_tilt,
                center_yx[0] + 22.0 * np.sin(ang) + rng.normal(0.0, 0.2),
                center_yx[1] + 22.0 * np.cos(ang) + rng.normal(0.0, 0.2),
            ], dtype=np.float64)

            t_vals = _ray_crossings(orig, step_vec, t_dense)
            if len(t_vals) < 3:
                continue
            pts_ray = orig[None, :] + t_vals[:, None] * step_vec[None, :]
            lvls = np.arange(len(t_vals), dtype=np.int16)

            is_crushed = inject_defects and (abs(z - 120.0) <= 15.0) and (0.2 < ang < 1.1) and (ai % 2 == 0)
            is_flipped_blind = inject_defects and (ai % 8 == 0) and (zi == 1) and not is_crushed
            is_flipped_strong = inject_defects and (ai % 12 == 2) and (zi == 2) and not is_crushed and not is_flipped_blind

            if is_flipped_blind:
                # Reverse step with z_tilt=0.90 kept strictly inside populated [z=53..152, r=51..100] -> trend=-0.436 in [-0.5, 0) blind spot
                zt_b = 0.90
                dir_b = np.array([np.sin(ang), np.cos(ang)], dtype=np.float64)
                sv_b = np.array([zt_b, dir_b[0] * np.sqrt(1.0 - zt_b**2), dir_b[1] * np.sqrt(1.0 - zt_b**2)])
                orig_b = np.array([40.0, center_yx[0] + 45.0 * np.sin(ang), center_yx[1] + 45.0 * np.cos(ang)], dtype=np.float64)
                t_b = _ray_crossings(orig_b, sv_b, np.linspace(15.0, 125.0, 400))
                if len(t_b) >= 3:
                    orig = orig_b
                    step_vec = -sv_b
                    t_vals = -t_b[::-1]
                    lvls = np.arange(len(t_vals), dtype=np.int16)
                    rescued_blind_pts.append(orig[None, :] + t_vals[:, None] * step_vec[None, :])
            elif is_flipped_strong:
                # Outward ray with |trend| > 0.5 (trend=+1.0) and negated levels
                lvls = -np.arange(len(t_vals), dtype=np.int16)
                rescued_strong_pts.append(pts_ray)
            elif is_crushed and len(t_vals) >= 6:
                keep = np.ones(len(t_vals), dtype=bool)
                mid_idx = len(t_vals) // 2
                keep[mid_idx] = False
                keep[mid_idx + 1] = False
                t_vals = t_vals[keep]
                lvls = np.arange(len(t_vals), dtype=np.int16)
                crushed_zone_pts.append(pts_ray[mid_idx])
            else:
                if abs(z - 70.0) <= 10.0 and (-2.0 < ang < -0.8):
                    clean_zone_pts.append(pts_ray[len(pts_ray) // 2])

            origins.append(orig.astype(np.float32))
            steps.append(step_vec.astype(np.float32))
            seeds.append(0)
            ts_list.append(t_vals.astype(np.float32))
            lvls_list.append(lvls)

    offsets = np.concatenate([[0], np.cumsum([len(x) for x in ts_list], dtype=np.int64)])
    store = WindingStoreData(
        origin=np.stack(origins),
        step=np.stack(steps),
        seed_winding=np.asarray(seeds, dtype=np.int16),
        crossing_t=np.concatenate(ts_list),
        crossing_level=np.concatenate(lvls_list),
        offsets=offsets,
        shard_ray_counts=[len(origins)],
        shard_names=["shard_0"],
    )
    return (
        store,
        umb_fn,
        np.asarray(clean_zone_pts),
        np.asarray(crushed_zone_pts),
        w_true_fn,
        {
            "blind": rescued_blind_pts,
            "strong": rescued_strong_pts,
        },
    )


def test_stage1_chirality_and_length_weighted_slope():
    rng = np.random.default_rng(12)
    ang = rng.uniform(-np.pi + 0.05, np.pi - 0.05, size=250)
    z = rng.uniform(55.0, 145.0, size=250)
    r = rng.uniform(65.0, 120.0, size=250)
    pts = np.stack([z, 150.0 + r * np.sin(ang), 150.0 + r * np.cos(ang)], axis=-1)
    p1 = np.stack([z, 150.0 + 62.0 * np.sin(ang), 150.0 + 62.0 * np.cos(ang)], axis=-1)
    p2 = np.stack([z, 150.0 + 112.0 * np.sin(ang), 150.0 + 112.0 * np.cos(ang)], axis=-1)

    for sense, wrong_sense, s_true in (("cw", "acw", -1.0), ("ccw", "cw", 1.0), ("acw", "cw", 1.0)):
        store, umb_fn, _, _, w_true_fn, _ = _make_synthetic_spiral_store(s_true=s_true, inject_defects=False, seed=11)
        s1_cfg = FieldConfig(
            coarse_spacing=16.0,
            s_theta=sense,
            min_spacing=4.0,
            max_spacing=35.0,
            min_voxel_count=1,
            eps_fill=0.05,
        )
        s1, stats = solve_stage1_poisson(store, umb_fn, s1_cfg)
        assert stats["s_theta"] == pytest.approx(s_true)
        assert stats["cg_info"] == 0

        w_pred, _, _ = s1.evaluate(pts, umb_fn)
        w_gt = w_true_fn(pts)
        ok = np.isfinite(w_pred)
        shift = float(np.median(w_gt[ok] - w_pred[ok]))
        abs_mae = float(np.mean(np.abs((w_pred[ok] + shift) - w_gt[ok])))
        assert abs_mae < 0.28

        # Opposite chirality incurs branch-cut mismatch across [-pi, pi]
        s1_wrong, _ = solve_stage1_poisson(store, umb_fn, FieldConfig(coarse_spacing=16.0, s_theta=wrong_sense, min_spacing=4.0, max_spacing=35.0, min_voxel_count=1))
        w_w, _, _ = s1_wrong.evaluate(pts, umb_fn)
        ok_w = np.isfinite(w_w)
        sh_w = float(np.median(w_gt[ok_w] - w_w[ok_w]))
        wrong_mae = float(np.mean(np.abs((w_w[ok_w] + sh_w) - w_gt[ok_w])))
        assert wrong_mae > abs_mae * 1.5

        # Stage 2 reduces Stage 1 oblique-ray cos^2 shrinkage
        s2_cfg = FieldConfig(
            coarse_spacing=16.0,
            refine_spacings=(16.0, 12.0),
            refine_steps=(45, 45),
            refine_lrs=(0.10, 0.05),
            refine_reg_weights=(0.015, 0.008),
            refine_reg_every=(1, 1),
            refine_batch_size=8000,
            num_adj_pairs=12000,
            num_multi_pairs=12000,
            max_multi_delta=6,
            s_theta=sense,
            min_spacing=4.0,
            max_spacing=35.0,
            min_voxel_count=1,
            num_threads=4,
        )
        res = solve_winding_field(store, umb_fn, s2_cfg)
        w2, _, _ = res.field.evaluate(pts, umb_fn)
        ok2 = np.isfinite(w2)
        sh2 = float(np.median(w_gt[ok2] - w2[ok2]))
        abs_mae_s2 = float(np.mean(np.abs((w2[ok2] + sh2) - w_gt[ok2])))
        assert abs_mae_s2 < 0.25 and abs_mae_s2 < abs_mae

        dw_pred = res.field.predict_relative(p1, p2, umb_fn)
        dw_true = w_true_fn(p2) - w_true_fn(p1)
        slope = float(np.dot(dw_true, dw_pred) / np.dot(dw_true, dw_true))
        assert 0.96 <= slope <= 1.04


def test_full_pipeline_defects_rescue_and_accuracy():
    store, umb_fn, clean_pts, crushed_pts, w_true_fn, flipped_groups = _make_synthetic_spiral_store(s_true=1.0, inject_defects=True, seed=7)
    cfg = FieldConfig(
        coarse_spacing=18.0,
        refine_spacings=(18.0, 12.0),
        refine_steps=(45, 45),
        refine_lrs=(0.10, 0.05),
        refine_reg_weights=(0.015, 0.008),
        refine_reg_every=(1, 1),
        refine_batch_size=8000,
        num_adj_pairs=12000,
        num_multi_pairs=12000,
        max_multi_delta=6,
        s_theta="acw",
        min_spacing=4.0,
        max_spacing=40.0,
        min_voxel_count=1,
        interval_residual_threshold=0.60,
        num_threads=4,
    )
    res = solve_winding_field(store, umb_fn, cfg)

    rng = np.random.default_rng(19)
    ang = rng.uniform(-2.0, -0.5, size=250)
    z = rng.uniform(55.0, 145.0, size=250)
    r1 = rng.uniform(62.0, 82.0, size=250)
    r2 = r1 + rng.uniform(20.0, 48.0, size=250)
    p1 = np.stack([z, 150.0 + r1 * np.sin(ang), 150.0 + r1 * np.cos(ang)], axis=-1)
    p2 = np.stack([z, 150.0 + r2 * np.sin(ang), 150.0 + r2 * np.cos(ang)], axis=-1)
    dw_pred = res.field.predict_relative(p1, p2, umb_fn)
    dw_true = w_true_fn(p2) - w_true_fn(p1)
    mae = float(np.nanmean(np.abs(dw_pred - dw_true)))
    assert mae < 0.20

    clean_res, _ = res.field.evaluate_defect(clean_pts)
    crush_res, _ = res.field.evaluate_defect(crushed_pts)
    assert np.nanmedian(crush_res) > 3.0 * max(np.nanmedian(clean_res), 1e-4)
    assert res.stats["rays_reoriented"] >= 1
    assert res.stats["corrupted_intervals_split"] >= 1

    # Verify flipped rays (both blind-band |trend| < 0.5 and strong-trend |trend| > 0.5) survive with corrected polarity
    pur_pos, pur_ridx, _, _, pur_trend = compute_ray_geometry(res.purified_store, umb_fn)
    pur_sign = np.where(pur_trend < -0.5, -1.0, 1.0)
    for kind, expected_rays in flipped_groups.items():
        assert len(expected_rays) >= 1, f"Expected synthetic {kind} flipped rays"
        matched_rays = 0
        for pts_expected in expected_rays:
            # Find purified ray containing nearly all crossings of this injected ray
            dists = np.linalg.norm(pur_pos[:, None, :] - pts_expected[None, :, :], axis=-1).min(axis=1)
            hit_r = pur_ridx[dists < 1e-3]
            if len(hit_r) == 0:
                continue
            r_id = int(np.bincount(hit_r).argmax())
            c0, c1 = int(res.purified_store.offsets[r_id]), int(res.purified_store.offsets[r_id + 1])
            surv_ratio = float((hit_r == r_id).sum()) / float(len(pts_expected))
            assert surv_ratio >= 0.85, f"Flipped {kind} ray lost crossings: {surv_ratio:.2f}"
            p_ray = pur_pos[c0:c1].astype(np.float64)
            l_ray = res.purified_store.crossing_level[c0:c1].astype(np.float64)
            dw_pur = pur_sign[r_id] * np.diff(l_ray)
            dw_true_iv = np.diff(w_true_fn(p_ray))
            assert np.all(dw_pur * dw_true_iv > 0.0), f"Rescued {kind} ray kept inverted polarity"
            assert float(np.mean(np.abs(dw_pur - dw_true_iv))) < 0.35
            matched_rays += 1
        assert matched_rays == len(expected_rays), f"Only {matched_rays}/{len(expected_rays)} {kind} flipped rays survived in purified store"

    # Verify every surviving purified ray/segment has consistent sign polarity against w_true_fn
    for r_id in range(res.purified_store.num_rays):
        c0, c1 = int(res.purified_store.offsets[r_id]), int(res.purified_store.offsets[r_id + 1])
        p_seg = pur_pos[c0:c1].astype(np.float64)
        l_seg = res.purified_store.crossing_level[c0:c1].astype(np.float64)
        dw_seg = pur_sign[r_id] * (l_seg[-1] - l_seg[0])
        dy, dx = p_seg[:, 1] - 150.0, p_seg[:, 2] - 150.0
        th_u = np.unwrap(np.arctan2(dy, dx))
        r_seg = np.hypot(dy, dx)
        d_loc = 13.0 + 0.6 * np.sin(0.05 * p_seg[:, 0])
        w_unwrapped = (r_seg - 20.0) / d_loc + (th_u / (2.0 * np.pi))
        dw_gt = float(w_unwrapped[-1] - w_unwrapped[0])
        if abs(dw_gt) >= 1.0 and abs(dw_seg) >= 1.0:
            assert dw_seg * dw_gt > 0.0, f"Purified ray/segment {r_id} has inverted sign (dw_seg={dw_seg}, dw_gt={dw_gt:.2f})"


def test_store_roundtrip_vc3d_field_io_and_cli(tmp_path: Path):
    store, umb_fn, _, _, _, _ = _make_synthetic_spiral_store(s_true=1.0, inject_defects=False, seed=21)
    in_store_dir = tmp_path / "raw_store"
    save_winding_store(in_store_dir, store, num_shards=2)

    loaded = load_winding_store(in_store_dir, verify=True)
    assert loaded.num_rays == store.num_rays
    assert loaded.num_crossings == store.num_crossings

    ref_dir = Path(__file__).resolve().parents[1] / "reference"
    has_ref = (ref_dir / "winding_supervision.py").is_file()
    if os.environ.get("CI", "").lower() == "true":
        assert has_ref, "CI must fetch reference/winding_supervision.py so upstream parity tests never skip"
    if has_ref:
        sys.path.insert(0, str(ref_dir))
        try:
            from winding_supervision import WindingInferenceStore
            up_store = WindingInferenceStore(in_store_dir, "cpu", verify=True, z_to_umbilicus_yx=umb_fn)
            assert len(up_store.origin) == store.num_rays
            adj = up_store.sample_adjacent(64)
            rel = up_store.sample_relative(64, 2, 4)
            assert adj["points"].shape == (64, 2, 3)
            assert rel["points"].shape == (64, 2, 3)
        finally:
            if str(ref_dir) in sys.path:
                sys.path.remove(str(ref_dir))

    umb_path = tmp_path / "umbilicus.json"
    umb_path.write_text(json.dumps({
        "control_points": [{"z": 0.0, "y": 150.0, "x": 150.0}, {"z": 200.0, "y": 150.0, "x": 150.0}]
    }))

    cfg = FieldConfig(
        coarse_spacing=20.0,
        refine_spacings=(20.0, 14.0),
        refine_steps=(25, 25),
        refine_batch_size=4000,
        num_adj_pairs=6000,
        num_multi_pairs=6000,
        max_multi_delta=4,
        min_voxel_count=1,
        num_threads=2,
    )
    res = solve_winding_field(loaded, load_umbilicus(umb_path), cfg)

    field_path = tmp_path / "field.npz"
    save_winding_field(field_path, res.field)
    reloaded_field = load_winding_field(field_path)
    q_pts = np.array([[100.0, 150.0, 210.0], [100.0, 150.0, 240.0]])
    wt1, _, _ = res.field.evaluate(q_pts, umb_fn)
    wt2, _, _ = reloaded_field.evaluate(q_pts, umb_fn)
    np.testing.assert_allclose(wt1, wt2, atol=1e-5)

    same_cols, rel_cols = generate_vc3d_constraints(reloaded_field, umb_fn, num_same_collections=6, num_relative_collections=6)
    assert len(same_cols) >= 1
    assert len(rel_cols) >= 1
    sw_out = tmp_path / "same.json"
    rw_out = tmp_path / "rel.json"
    export_point_collections(sw_out, same_cols)
    export_point_collections(rw_out, rel_cols)
    sw_doc = load_point_collections(sw_out)
    rw_doc = load_point_collections(rw_out)
    for doc in (sw_doc, rw_doc):
        assert doc["vc_pointcollections_json_version"] == "1"
        for ckey, cval in doc["collections"].items():
            assert int(ckey) >= 0 and str(int(ckey)) == ckey
            assert isinstance(cval["name"], str) and len(cval["color"]) == 3
            assert isinstance(cval["metadata"]["winding_is_absolute"], bool)
            if "autoFillMode" in cval:
                assert isinstance(cval["autoFillMode"], int) and 0 <= cval["autoFillMode"] <= 3
                assert isinstance(cval["autoFillConstant"], (int, float))
            for pkey, pt in cval["points"].items():
                assert int(pkey) >= 0 and str(int(pkey)) == pkey
                assert len(pt["p"]) == 3 and np.all(np.isfinite(pt["p"]))
                assert pt["wind_a"] is None or isinstance(pt["wind_a"], float)
    sw_loaded = sw_doc["collections"]
    rw_loaded = rw_doc["collections"]
    first_rw = next(iter(rw_loaded.values()))
    assert first_rw["metadata"]["winding_is_absolute"] is False
    first_pt = next(iter(first_rw["points"].values()))
    assert len(first_pt["p"]) == 3 and isinstance(first_pt["wind_a"], float)
    assert len(sw_loaded) == len(same_cols)

    pts_json = tmp_path / "q.json"
    pts_with_oob = np.vstack([q_pts, np.array([[9999.0, 9999.0, 9999.0]])])
    pts_json.write_text(json.dumps(pts_with_oob.tolist()))
    q_out = tmp_path / "q_out.json"
    assert cli.main(["query", "--field", str(field_path), "--umbilicus", str(umb_path), "--points-json", str(pts_json), "--out-json", str(q_out)]) == 0
    q_text = q_out.read_text()
    assert "NaN" not in q_text and "Infinity" not in q_text
    q_payload = json.loads(q_text)
    assert len(q_payload["w_total"]) == 3
    assert isinstance(q_payload["w_total"][0], float) and q_payload["w_total"][2] is None

    cli_out_dir = tmp_path / "cli_out"
    assert cli.main([
        "solve",
        "--winding-dir", str(in_store_dir),
        "--umbilicus", str(umb_path),
        "--out-dir", str(cli_out_dir),
        "--spiral-sense", "auto",
        "--num-threads", "2",
    ]) == 0
    assert (cli_out_dir / "winding_field.npz").is_file()
    assert (cli_out_dir / "purified_winding_inference" / "manifest.json").is_file()
    assert (cli_out_dir / "windsync_same_windings.json").is_file()
    assert (cli_out_dir / "windsync_relative_windings.json").is_file()
    assert load_point_collections(cli_out_dir / "windsync_same_windings.json")["vc_pointcollections_json_version"] == "1"
    assert load_point_collections(cli_out_dir / "windsync_relative_windings.json")["vc_pointcollections_json_version"] == "1"
    assert (cli_out_dir / "solve_stats.json").is_file()
    if has_ref:
        sys.path.insert(0, str(ref_dir))
        try:
            from winding_supervision import WindingInferenceStore
            up_pur = WindingInferenceStore(cli_out_dir / "purified_winding_inference", "cpu", verify=True, z_to_umbilicus_yx=umb_fn)
            assert up_pur.num_z_eligible_rays > 0
            assert up_pur.sample_adjacent(32)["points"].shape == (32, 2, 3)
        finally:
            if str(ref_dir) in sys.path:
                sys.path.remove(str(ref_dir))


def test_generate_vc3d_constraints_azimuthal_arcs():
    store, umb_fn, _, _, _, _ = _make_synthetic_spiral_store(s_true=1.0, inject_defects=False, seed=31)
    cfg = FieldConfig(
        coarse_spacing=20.0,
        refine_spacings=(20.0, 14.0),
        refine_steps=(20, 20),
        refine_batch_size=4000,
        num_adj_pairs=6000,
        num_multi_pairs=6000,
        max_multi_delta=4,
        min_voxel_count=1,
        num_threads=2,
    )
    res = solve_winding_field(store, umb_fn, cfg)
    same_cols, rel_cols = generate_vc3d_constraints(
        res.field,
        umb_fn,
        num_same_collections=8,
        num_relative_collections=6,
    )
    assert len(same_cols) >= 1
    assert len(rel_cols) >= 1

    finite_def = res.field.residual_defect[np.isfinite(res.field.residual_defect)]
    def_thresh = float(np.quantile(finite_def, 0.5)) if len(finite_def) else np.inf
    for col in same_cols.values():
        pts_list = list(col["points"].values())
        assert 5 <= len(pts_list) <= 48
        pts_zyx = np.array([[p["p"][2], p["p"][1], p["p"][0]] for p in pts_list], dtype=np.float64)
        assert np.all(np.isfinite(pts_zyx))
        w_tot, _, th = res.field.evaluate(pts_zyx, umb_fn)
        d_res, _ = res.field.evaluate_defect(pts_zyx)
        assert np.all(np.isfinite(w_tot))
        assert np.all(np.isfinite(d_res))
        assert np.all(d_res <= def_thresh + 1e-12)
        assert np.ptp(w_tot) <= 0.6
        assert np.all(np.diff(th) >= -1e-6)

    # Tiny-domain fallback branch: all finite, (6, 4, 4) grid gives 4 (<6) points per Z window, 20 (>=5) total across za[1:6]
    tiny_field = WindingField(
        w_tilde=np.full((6, 4, 4), 3.0, dtype=np.float64),
        origin_zyx=np.array([0.0, 0.0, 0.0]),
        span_zyx=np.array([500.0, 80.0, 80.0]),
        s_theta=0.0,
        curl_defect=np.zeros((2, 2, 2), dtype=np.float64),
        residual_defect=np.zeros((2, 2, 2), dtype=np.float64),
        coarse_origin_zyx=np.array([0.0, 0.0, 0.0]),
        coarse_spacing=500.0,
    )
    flat_umb = lambda z: np.tile(np.array([[200.0, 40.0]], dtype=np.float64), (len(np.atleast_1d(z)), 1))
    same_tiny, _ = generate_vc3d_constraints(tiny_field, flat_umb, num_same_collections=4, num_relative_collections=2)
    assert len(same_tiny) == 1
    tiny_pts = np.array([[p["p"][2], p["p"][1], p["p"][0]] for p in same_tiny["1"]["points"].values()], dtype=np.float64)
    assert len(tiny_pts) == 20
    _, _, tiny_th = tiny_field.evaluate(tiny_pts, flat_umb)
    assert np.all(np.diff(tiny_th) >= -1e-6)


def test_auto_chirality_detects_cw_ccw_and_none():
    umb_fn = lambda z: np.broadcast_to([150.0, 150.0], (len(np.atleast_1d(z)), 2)).astype(np.float64)
    td = np.linspace(0.0, 80.0, 400)
    for s_true in (1.0, -1.0, 0.0):
        origins, steps, seeds, ts_l, lv_l = [], [], [], [], []
        for z in np.linspace(40.0, 160.0, 13):
            for ang in np.linspace(-np.pi, np.pi, 48, endpoint=False):
                for r0, ptilt in ((30.0, 0.0), (50.0, 0.9), (50.0, -0.9), (90.0, 0.9), (90.0, -0.9)):
                    ra = ang + ptilt
                    sv = np.array([0.0, np.sin(ra), np.cos(ra)])
                    orig = np.array([z, 150.0 + r0 * np.sin(ang), 150.0 + r0 * np.cos(ang)])
                    pts = orig[None, :] + td[:, None] * sv[None, :]
                    dy, dx = pts[:, 1] - 150.0, pts[:, 2] - 150.0
                    w = (np.hypot(dy, dx) - 20.0) / 13.0 + s_true * (np.unwrap(np.arctan2(dy, dx)) / (2.0 * np.pi))
                    if not np.all(np.diff(w) > 0):
                        continue
                    targs = np.arange(int(np.ceil(w.min())), int(np.floor(w.max())) + 1)
                    if len(targs) < 3:
                        continue
                    origins.append(orig)
                    steps.append(sv)
                    seeds.append(1)
                    ts_l.append(np.interp(targs, w, td))
                    lv_l.append(np.arange(len(targs), dtype=np.int16))
        off = np.zeros(len(origins) + 1, dtype=np.int64)
        for i, t in enumerate(ts_l):
            off[i + 1] = off[i] + len(t)
        store = WindingStoreData(
            np.array(origins, np.float32),
            np.array(steps, np.float32),
            np.array(seeds, np.int16),
            np.concatenate(ts_l).astype(np.float32),
            np.concatenate(lv_l),
            off,
            [len(origins)],
            ["s0"],
        )
        cfg = FieldConfig(
            coarse_spacing=8.0,  # forces 2*H=16.0 coarse probe when spiral gaps leak circulation
            s_theta="auto",
            min_spacing=2.0,
            max_spacing=40.0,
            min_abs_trend=0.2,
            min_voxel_count=2,
            num_threads=2,
        )
        s1, stats = solve_stage1_poisson(store, umb_fn, cfg)
        assert stats["s_theta"] == pytest.approx(s_true)
        assert s1.s_theta == pytest.approx(s_true)
