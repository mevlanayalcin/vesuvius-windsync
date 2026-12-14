"""Evaluation suite on external human winding benchmarks & auto-traced fibers."""
from __future__ import annotations

import glob
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy.spatial import cKDTree

from vesuvius_windsync.field import INWARD_RAY_TREND, FieldSolveResult, WindingField
from vesuvius_windsync.graph import compute_ray_geometry
from vesuvius_windsync.io import WindingStoreData, load_point_collections, load_umbilicus


def _subvoxel_ray_phase(
    points_zyx: np.ndarray,
    nearest_cross_idx: np.ndarray,
    pos_zyx: np.ndarray,
    store: WindingStoreData,
    ray_idx: np.ndarray,
    ray_unit: np.ndarray,
    sign_r: np.ndarray,
) -> np.ndarray:
    """Linearly project a 3D query point along its matched ray onto continuous crossing level."""
    r = ray_idx[nearest_cross_idx]
    base_lvl = store.crossing_level[nearest_cross_idx].astype(np.float64)
    delta_t = np.sum((points_zyx - pos_zyx[nearest_cross_idx]) * ray_unit[r], axis=-1)

    c0 = store.offsets[r]
    c1 = store.offsets[r + 1] - 1
    nxt = np.minimum(nearest_cross_idx + 1, c1)
    prv = np.maximum(nearest_cross_idx - 1, c0)
    use_prev = (delta_t < 0) & (nearest_cross_idx > c0) | (nearest_cross_idx == c1)
    ia = np.where(use_prev, prv, nearest_cross_idx)
    ib = np.where(use_prev, nearest_cross_idx, nxt)

    dt = (store.crossing_t[ib].astype(np.float64) - store.crossing_t[ia].astype(np.float64)) * np.linalg.norm(
        store.step[r].astype(np.float64), axis=-1
    )
    dl = store.crossing_level[ib].astype(np.float64) - store.crossing_level[ia].astype(np.float64)
    frac = np.where(np.abs(dt) > 1e-6, delta_t * (dl / dt), 0.0)
    frac = np.clip(frac, -0.95, 0.95)
    return sign_r[r] * (base_lvl + frac)


def evaluate_same_ray_rw(
    store: WindingStoreData,
    umbilicus_fn: Callable[[np.ndarray | float], np.ndarray],
    rw_collections: dict[str, Any],
    *,
    radii: tuple[float, ...] = (8.0, 12.0),
) -> dict[str, Any]:
    """Evaluate baseline discrete & sub-voxel same-ray matching on relative_windings.json."""
    pos, ridx, _lk, runit, trend = compute_ray_geometry(store, umbilicus_fn)
    sign_r = np.where(trend < INWARD_RAY_TREND, -1.0, 1.0)
    pos64 = pos.astype(np.float64)
    tree = cKDTree(pos64)

    pts_list, col_items = [], []
    total_pairs = 0
    for cid, c in rw_collections.items():
        items = []
        for pt in c["points"].values():
            x, y, z = pt["p"]
            items.append((len(pts_list), float(pt["wind_a"])))
            pts_list.append([z, y, x])
        col_items.append((cid, items))
        total_pairs += len(items) * (len(items) - 1) // 2
    pts_arr = np.asarray(pts_list, dtype=np.float64)

    out: dict[str, Any] = {"total_human_pairs": int(total_pairs), "discrete": {}, "subvoxel": {}}
    max_r = max(radii)
    dists, idxs = tree.query(pts_arr, k=1, distance_upper_bound=max_r, workers=-1)

    for rad in radii:
        ok = dists <= rad
        bt_d, bp_d, bp_s = [], [], []
        valid_pts = np.flatnonzero(ok)
        sub_phase = np.zeros(len(pts_arr), dtype=np.float64)
        if len(valid_pts):
            sub_phase[valid_pts] = _subvoxel_ray_phase(
                pts_arr[valid_pts], idxs[valid_pts], pos64, store, ridx, runit.astype(np.float64), sign_r
            )
        for _cid, items in col_items:
            for i in range(len(items)):
                gia, wa = items[i]
                if not ok[gia]:
                    continue
                ca = int(idxs[gia])
                ra = int(ridx[ca])
                for j in range(i + 1, len(items)):
                    gib, wb = items[j]
                    if not ok[gib]:
                        continue
                    cb = int(idxs[gib])
                    if int(ridx[cb]) != ra:
                        continue
                    dw_t = wb - wa
                    dw_disc = float(sign_r[ra] * (int(store.crossing_level[cb]) - int(store.crossing_level[ca])))
                    dw_sub = float(sub_phase[gib] - sub_phase[gia])
                    bt_d.append(dw_t)
                    bp_d.append(dw_disc)
                    bp_s.append(dw_sub)

        rk = f"r_{int(rad)}"
        if not bt_d:
            empty = {"pairs": 0, "coverage": 0.0}
            out["discrete"][rk] = empty
            out["subvoxel"][rk] = empty
            continue

        bt = np.asarray(bt_d, dtype=np.float64)
        bpd = np.asarray(bp_d, dtype=np.float64)
        bps = np.asarray(bp_s, dtype=np.float64)
        bps_r = np.round(bps)
        out["discrete"][rk] = {
            "pairs": int(len(bt)),
            "coverage": float(len(bt) / max(total_pairs, 1)),
            "exact_round_acc": float(np.mean(np.abs(np.round(bpd) - bt) < 0.5)),
            "within_1_acc": float(np.mean(np.abs(np.round(bpd) - bt) <= 1.5)),
            "mae_cont": float(np.mean(np.abs(bpd - bt))),
            "pearson_r": float(np.corrcoef(bt, bpd)[0, 1]) if len(bt) >= 3 and np.std(bpd) > 0 else 0.0,
        }
        out["subvoxel"][rk] = {
            "pairs": int(len(bt)),
            "coverage": float(len(bt) / max(total_pairs, 1)),
            "exact_round_acc": float(np.mean(np.abs(bps_r - bt) < 0.5)),
            "within_1_acc": float(np.mean(np.abs(bps_r - bt) <= 1.5)),
            "mae_cont": float(np.mean(np.abs(bps - bt))),
            "pearson_r": float(np.corrcoef(bt, bps)[0, 1]) if len(bt) >= 3 and np.std(bps) > 0 else 0.0,
        }
    return out


def evaluate_field_benchmarks(
    field: WindingField,
    umbilicus_fn: Callable[[np.ndarray | float], np.ndarray],
    data_dir: str | Path,
) -> dict[str, Any]:
    """Evaluate continuous WindingField on relative_windings, abs_winding, same_windings, and eval_fibers."""
    root = Path(data_dir)
    rw_cols = load_point_collections(root / "relative_windings.json")["collections"]
    sw_cols = load_point_collections(root / "same_windings.json")["collections"]
    aw_cols = load_point_collections(root / "abs_winding.json")["collections"]

    # 1. relative_windings.json
    rw_pts, rw_groups = [], []
    total_rw_pairs = 0
    for cid, c in rw_cols.items():
        items = []
        for pt in c["points"].values():
            x, y, z = pt["p"]
            items.append((len(rw_pts), float(pt["wind_a"])))
            rw_pts.append([z, y, x])
        rw_groups.append((cid, items))
        total_rw_pairs += len(items) * (len(items) - 1) // 2
    rw_arr = np.asarray(rw_pts, dtype=np.float64)
    _, wt_rw, th_rw = field.evaluate(rw_arr, umbilicus_fn)
    def_res_rw, def_curl_rw = field.evaluate_defect(rw_arr)

    bt_l, bp_l, p_res_l, p_curl_l = [], [], [], []
    for _cid, items in rw_groups:
        for i in range(len(items)):
            gia, wa = items[i]
            if not np.isfinite(wt_rw[gia]):
                continue
            for j in range(i + 1, len(items)):
                gib, wb = items[j]
                if not np.isfinite(wt_rw[gib]):
                    continue
                dth = np.arctan2(np.sin(th_rw[gib] - th_rw[gia]), np.cos(th_rw[gib] - th_rw[gia]))
                dw_p = (wt_rw[gib] - wt_rw[gia]) + field.s_theta * (dth / (2.0 * np.pi))
                bt_l.append(wb - wa)
                bp_l.append(dw_p)
                r_a, r_b = def_res_rw[gia], def_res_rw[gib]
                r_pair = max(r_a, r_b) if (np.isfinite(r_a) and np.isfinite(r_b)) else (r_a if np.isfinite(r_a) else (r_b if np.isfinite(r_b) else np.nan))
                c_a, c_b = def_curl_rw[gia], def_curl_rw[gib]
                c_pair = max(c_a, c_b) if (np.isfinite(c_a) and np.isfinite(c_b)) else (c_a if np.isfinite(c_a) else (c_b if np.isfinite(c_b) else np.nan))
                p_res_l.append(r_pair)
                p_curl_l.append(c_pair)

    bt = np.asarray(bt_l, dtype=np.float64)
    bp = np.asarray(bp_l, dtype=np.float64)
    bpr = np.round(bp)
    p_res = np.asarray(p_res_l, dtype=np.float64)
    p_curl = np.asarray(p_curl_l, dtype=np.float64)

    def _pair_stats(mask: np.ndarray) -> dict[str, Any]:
        if not np.any(mask):
            return {"pairs": 0}
        t_m, p_m, pr_m = bt[mask], bp[mask], bpr[mask]
        ae = np.abs(p_m - t_m)
        return {
            "pairs": int(mask.sum()),
            "exact_round_acc": float(np.mean(np.abs(pr_m - t_m) < 0.5)),
            "within_1_acc": float(np.mean(np.abs(pr_m - t_m) <= 1.5)),
            "mae_cont": float(np.mean(ae)),
            "median_ae": float(np.median(ae)),
        }

    dw_bins = {}
    abs_bt = np.abs(bt)
    for bname, lo, hi in (("1_to_2", 0.5, 2.5), ("3_to_5", 2.5, 5.5), ("6_to_15", 5.5, 15.5), ("gt_15", 15.5, 1e9)):
        dw_bins[bname] = _pair_stats((abs_bt >= lo) & (abs_bt < hi))

    defect_quartiles: list[dict[str, Any]] = []
    ok_def = np.isfinite(p_res)
    if np.any(ok_def):
        qs = np.nanpercentile(p_res[ok_def], [0.0, 25.0, 50.0, 75.0, 100.0])
        for qi in range(4):
            lo = float(qs[qi])
            hi = float(qs[qi + 1]) + (1e-9 if qi == 3 else 0.0)
            m = ok_def & (p_res >= lo) & (p_res < hi)
            st = _pair_stats(m)
            st["quartile"] = f"Q{qi + 1}"
            st["res_rms_min"] = lo
            st["res_rms_max"] = float(qs[qi + 1])
            defect_quartiles.append(st)

    rw_summary = {
        "total_human_pairs": int(total_rw_pairs),
        "covered_pairs": int(len(bt)),
        "coverage": float(len(bt) / max(total_rw_pairs, 1)),
        "exact_round_acc": float(np.mean(np.abs(bpr - bt) < 0.5)) if len(bt) else 0.0,
        "within_1_acc": float(np.mean(np.abs(bpr - bt) <= 1.5)) if len(bt) else 0.0,
        "mae_cont": float(np.mean(np.abs(bp - bt))) if len(bt) else 0.0,
        "median_ae": float(np.median(np.abs(bp - bt))) if len(bt) else 0.0,
        "pearson_r": float(np.corrcoef(bt, bp)[0, 1]) if len(bt) >= 3 else 0.0,
        "slope": float(np.dot(bt, bp) / max(float(np.dot(bt, bt)), 1e-12)) if len(bt) else 0.0,
        "by_delta_w": dw_bins,
        "by_defect_quartile": defect_quartiles,
    }

    # 2. abs_winding.json
    aw_pts, aw_w = [], []
    for c in aw_cols.values():
        for pt in c["points"].values():
            x, y, z = pt["p"]
            aw_pts.append([z, y, x])
            aw_w.append(float(pt["wind_a"]))
    aw_arr = np.asarray(aw_pts, dtype=np.float64)
    aw_true = np.asarray(aw_w, dtype=np.float64)
    w_aw, _wt_aw, _th_aw = field.evaluate(aw_arr, umbilicus_fn)
    ok_aw = np.isfinite(w_aw)
    if np.any(ok_aw):
        p_aw = w_aw[ok_aw]
        t_aw = aw_true[ok_aw]
        shift_aw = float(np.median(t_aw - p_aw))
        ae_aw = np.abs((p_aw + shift_aw) - t_aw)
        slope_aw = float(np.polyfit(t_aw, p_aw + shift_aw, 1)[0]) if len(t_aw) >= 2 else 0.0
        abs_summary = {
            "total_points": int(len(aw_true)),
            "covered_points": int(ok_aw.sum()),
            "coverage": float(ok_aw.mean()),
            "mae_cont": float(np.mean(ae_aw)),
            "median_ae": float(np.median(ae_aw)),
            "max_err": float(np.max(ae_aw)),
            "pearson_r": float(np.corrcoef(t_aw, p_aw)[0, 1]) if len(t_aw) >= 3 else 0.0,
            "slope": slope_aw,
            "global_offset": shift_aw,
            "gt_min": float(np.min(t_aw)),
            "gt_max": float(np.max(t_aw)),
        }
    else:
        abs_summary = {"total_points": int(len(aw_true)), "covered_points": 0, "coverage": 0.0}

    # 3. same_windings.json
    sw_pts, sw_groups = [], {}
    for cid, c in sw_cols.items():
        for pt in c["points"].values():
            x, y, z = pt["p"]
            sw_groups.setdefault(cid, []).append(len(sw_pts))
            sw_pts.append([z, y, x])
    sw_arr = np.asarray(sw_pts, dtype=np.float64)
    _, wt_sw, th_sw = field.evaluate(sw_arr, umbilicus_fn)
    sw_devs = []
    sw_cols_cov = 0
    for idxs in sw_groups.values():
        ok_i = [k for k in idxs if np.isfinite(wt_sw[k])]
        if len(ok_i) < 2:
            continue
        sw_cols_cov += 1
        ref_th = th_sw[ok_i[0]]
        w_vals = np.asarray([
            wt_sw[k] + field.s_theta * (np.arctan2(np.sin(th_sw[k] - ref_th), np.cos(th_sw[k] - ref_th)) / (2.0 * np.pi))
            for k in ok_i
        ])
        sw_devs.extend(np.abs(w_vals - np.median(w_vals)).tolist())
    sw_devs_arr = np.asarray(sw_devs, dtype=np.float64)
    same_summary = {
        "total_collections": int(len(sw_groups)),
        "covered_collections": int(sw_cols_cov),
        "total_points": int(len(sw_arr)),
        "evaluated_points": int(len(sw_devs_arr)),
        "median_dev": float(np.median(sw_devs_arr)) if len(sw_devs_arr) else 0.0,
        "within_0_5_frac": float(np.mean(sw_devs_arr < 0.5)) if len(sw_devs_arr) else 0.0,
        "within_1_0_frac": float(np.mean(sw_devs_arr < 1.0)) if len(sw_devs_arr) else 0.0,
    }

    # 4. eval_fibers/ (unlabelled auto-traced fibers; optional)
    fib_summary: dict[str, Any] = {"available": False}
    fib_dir = root / "eval_fibers"
    if fib_dir.is_dir():
        fiber_files = sorted(glob.glob(str(fib_dir / "*.json")))
        pts_blocks, fib_meta = [], []
        for ff in fiber_files:
            fd = json.loads(Path(ff).read_text())
            lp = fd.get("line_points", [])
            if len(lp) < 25:
                continue
            pts = np.asarray(lp[::25], dtype=np.float64) * 0.25  # scale-0 2.4um -> 9.6um
            zyx = pts[:, [2, 1, 0]]
            tag = str(fd.get("hv_classification", {}).get("automatic_tag", ""))
            pts_blocks.append(zyx)
            fib_meta.append((len(zyx), tag))
        if pts_blocks:
            all_fb = np.concatenate(pts_blocks, axis=0)
            _, wt_fb, th_fb = field.evaluate(all_fb, umbilicus_fn)
            h_stds, v_stds, drifts_1k = [], [], []
            cur = 0
            for n_pts, tag in fib_meta:
                wt_f = wt_fb[cur : cur + n_pts]
                th_f = th_fb[cur : cur + n_pts]
                pts_f = all_fb[cur : cur + n_pts]
                cur += n_pts
                ok = np.isfinite(wt_f)
                if ok.sum() < 5:
                    continue
                th_u = np.unwrap(th_f[ok])
                w_f = wt_f[ok] + field.s_theta * (th_u / (2.0 * np.pi))
                ds = float(np.sum(np.linalg.norm(np.diff(pts_f[ok], axis=0), axis=1)))
                if ds > 200.0:
                    drifts_1k.append(abs(float(w_f[-1] - w_f[0])) / (ds / 1000.0))
                if tag == "H":
                    h_stds.append(float(np.std(w_f)))
                elif tag == "V":
                    v_stds.append(float(np.std(w_f)))
            fib_summary = {
                "available": True,
                "total_files": int(len(fiber_files)),
                "evaluated_fibers": int(len(drifts_1k)),
                "h_fibers": int(len(h_stds)),
                "v_fibers": int(len(v_stds)),
                "h_median_within_std": float(np.median(h_stds)) if h_stds else None,
                "v_median_within_std": float(np.median(v_stds)) if v_stds else None,
                "median_drift_per_1k_voxels": float(np.median(drifts_1k)) if drifts_1k else None,
            }

    return {
        "relative_windings": rw_summary,
        "abs_winding": abs_summary,
        "same_windings": same_summary,
        "eval_fibers": fib_summary,
    }


def run_full_evaluation(
    raw_store: WindingStoreData,
    res: FieldSolveResult,
    umbilicus_fn: Callable[[np.ndarray | float], np.ndarray],
    data_dir: str | Path,
) -> dict[str, Any]:
    """Run complete multi-stage benchmark comparing baselines, Stage 1 Poisson, Stage 2 Huber, and Stage 3 purified store."""
    root = Path(data_dir)
    rw_cols = load_point_collections(root / "relative_windings.json")["collections"]
    return {
        "solve_stats": res.stats,
        "baseline_same_ray": evaluate_same_ray_rw(raw_store, umbilicus_fn, rw_cols),
        "stage1_poisson": evaluate_field_benchmarks(res.stage1_field, umbilicus_fn, root),
        "stage2_huber_field": evaluate_field_benchmarks(res.field, umbilicus_fn, root),
        "stage3_purified_same_ray": evaluate_same_ray_rw(res.purified_store, umbilicus_fn, rw_cols),
    }
