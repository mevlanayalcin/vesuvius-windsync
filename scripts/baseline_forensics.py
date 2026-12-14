"""Phase 0 baseline forensics on PHercParis4 winding_inference + human evaluation benchmarks."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reference"))
from umbilicus import json_umbilicus_z_to_yx
from winding_supervision import ray_orientation

DATA = Path(__import__("os").environ.get("PHercParis4_DIR", "./data/PHercParis4"))
t0 = time.perf_counter()

# 1. Load all 7 shards directly
wroot = DATA / "winding_inference"
manifest = json.loads((wroot / "manifest.json").read_text())
origins, steps, ts, levels, offsets = [], [], [], [], [np.array([0], dtype=np.int64)]
base_off = 0
for sh in manifest["shards"]:
    sr = wroot / sh["name"]
    ar = sh["arrays"]
    origins.append(np.load(sr / ar["ray_origin_zyx"]["file"], allow_pickle=False))
    steps.append(np.load(sr / ar["ray_step_zyx"]["file"], allow_pickle=False))
    ts.append(np.load(sr / ar["crossing_t"]["file"], allow_pickle=False))
    levels.append(np.load(sr / ar["crossing_level"]["file"], allow_pickle=False))
    lo = np.load(sr / ar["crossing_offsets"]["file"], allow_pickle=False)
    offsets.append(lo[1:].astype(np.int64) + base_off)
    base_off += int(lo[-1])

origin = np.concatenate(origins).astype(np.float64)
step = np.concatenate(steps).astype(np.float64)
ct = np.concatenate(ts).astype(np.float64)
lvl = np.concatenate(levels).astype(np.int32)
off = np.concatenate(offsets)
n_rays = len(origin)
n_cross = len(ct)
print(f"Loaded {n_rays:,} rays, {n_cross:,} crossings across {len(manifest['shards'])} shards in {time.perf_counter()-t0:.2f}s")

# Expand ray_id per crossing & crossing_zyx
lengths = np.diff(off)
ray_idx = np.repeat(np.arange(n_rays, dtype=np.int32), lengths)
c_zyx = (origin[ray_idx] + ct[:, None] * step[ray_idx]).astype(np.float32)

umb_fn = json_umbilicus_z_to_yx(str(DATA / "umbilicus.json"))
orient_base = ray_orientation(origin, step, ct, off, umb_fn)

# Compute trend distribution identically to winding_supervision.ray_orientation
first = off[:-1]
last = off[1:] - 1
step_norm = np.linalg.norm(step, axis=-1)
def _rad(pts):
    c = umb_fn(pts[:, 0])
    return np.linalg.norm(pts[:, 1:] - c, axis=-1)

r_first = _rad(origin + ct[first, None] * step)
r_last = _rad(origin + ct[last, None] * step)
span = np.maximum((ct[last] - ct[first]) * step_norm, 1e-9)
trend = (r_last - r_first) / span
print("Ray step norm percentiles (p5,p50,p95):", np.percentile(step_norm, [5, 50, 95]))
print("Ray lengths (crossings/ray) percentiles (min,p10,p50,p90,max):", np.percentile(lengths, [0, 10, 50, 90, 100]))
print(
    f"Trend bins: trend<-0.5: {(trend < -0.5).sum():,} ({100*(trend<-0.5).mean():.2f}%), "
    f"[-0.5,0): {((trend>=-0.5)&(trend<0)).sum():,} ({100*((trend>=-0.5)&(trend<0)).mean():.2f}%), "
    f"[0,0.5]: {((trend>=0)&(trend<=0.5)).sum():,} ({100*((trend>=0)&(trend<=0.5)).mean():.2f}%), "
    f">0.5: {(trend>0.5).sum():,} ({100*(trend>0.5).mean():.2f}%)"
)

# Inter-crossing spacing & level steps inside rays
adj_mask = ray_idx[1:] == ray_idx[:-1]
dt_adj = (ct[1:][adj_mask] - ct[:-1][adj_mask]) * step_norm[ray_idx[:-1][adj_mask]]
dl_adj = lvl[1:][adj_mask] - lvl[:-1][adj_mask]
u_dl, c_dl = np.unique(dl_adj, return_counts=True)
print("Adjacent spacing voxels percentiles (min,p5,p10,p25,p50,p75,p90,p99):",
      np.round(np.percentile(dt_adj, [0, 5, 10, 25, 50, 75, 90, 99]), 3))
print("Adjacent level step counts:", dict(zip(u_dl.tolist(), c_dl.tolist())))

# 2. Coordinate bounding box comparison across all ground-truth datasets
print("BBox crossing zyx min/max:", c_zyx.min(axis=0).round(1).tolist(), c_zyx.max(axis=0).round(1).tolist())

rw = json.loads((DATA / "relative_windings.json").read_text())["collections"]
sw = json.loads((DATA / "same_windings.json").read_text())["collections"]
aw = json.loads((DATA / "abs_winding.json").read_text())["collections"]

def pts_from_cols(cols):
    out = []
    for cid, c in cols.items():
        for pid, pt in c["points"].items():
            x, y, z = pt["p"]
            out.append((cid, pid, np.array([z, y, x], dtype=np.float64), pt.get("wind_a")))
    return out

rw_pts = pts_from_cols(rw)
sw_pts = pts_from_cols(sw)
aw_pts = pts_from_cols(aw)
print("BBox relative_windings zyx:", np.min([p[2] for p in rw_pts], 0).round(1).tolist(), np.max([p[2] for p in rw_pts], 0).round(1).tolist())
print("BBox same_windings     zyx:", np.min([p[2] for p in sw_pts], 0).round(1).tolist(), np.max([p[2] for p in sw_pts], 0).round(1).tolist())
print("BBox abs_winding       zyx:", np.min([p[2] for p in aw_pts], 0).round(1).tolist(), np.max([p[2] for p in aw_pts], 0).round(1).tolist())

# Verify wind_a radial direction cleanly
corrs = []
sign_agreements = [0, 0]
for cid, c in rw.items():
    pts = list(c["points"].values())
    if len(pts) < 2:
        continue
    zyx = np.array([[p["p"][2], p["p"][1], p["p"][0]] for p in pts], dtype=np.float64)
    w = np.array([p["wind_a"] for p in pts], dtype=np.float64)
    rad = _rad(zyx)
    if np.std(rad) > 1 and np.std(w) > 0:
        corrs.append(np.corrcoef(rad, w)[0, 1])
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            dw = w[j] - w[i]
            dr = rad[j] - rad[i]
            if abs(dw) >= 1 and abs(dr) > 5:
                sign_agreements[0 if dw * dr > 0 else 1] += 1
print(f"relative_windings radial vs wind_a: mean corr={np.mean(corrs):.4f}, (+dw with +dr)={sign_agreements[0]} vs opposite={sign_agreements[1]}")

# 3. Build cKDTree over all 22.7M crossings (parallel workers) for baseline error evaluation
t_kd = time.perf_counter()
tree = cKDTree(c_zyx, leafsize=32)
print(f"Built cKDTree over {n_cross:,} crossings in {time.perf_counter()-t_kd:.2f}s")

# Metric 1: relative_windings.json same-ray evaluation
all_rw_zyx = np.array([p[2] for p in rw_pts], dtype=np.float32)
dists_list, idx_list = tree.query(all_rw_zyx, k=16, distance_upper_bound=12.0, workers=16)

# Map (cid, pt_idx) -> global index in rw_pts
col_indices = {}
for gi, (cid, pid, zyx, w) in enumerate(rw_pts):
    col_indices.setdefault(cid, []).append((gi, float(w)))

for rad_thr in (4.0, 6.0, 8.0, 12.0):
    errs, trues, preds, trend_a, same_ray_pairs = [], [], [], [], 0
    best_per_pair_errs, best_trues, best_preds, best_trends = [], [], [], []
    # Precompute map from rw point -> candidate (ray_id -> best (dist, level))
    pt_ray_map = []
    for gi in range(len(rw_pts)):
        drow = dists_list[gi]
        irow = idx_list[gi]
        m = np.isfinite(drow) & (drow <= rad_thr) & (irow < n_cross)
        rmap = {}
        for d_val, c_id in zip(drow[m], irow[m]):
            r_id = int(ray_idx[c_id])
            if r_id not in rmap or d_val < rmap[r_id][0]:
                rmap[r_id] = (float(d_val), int(lvl[c_id]), float(orient_base[r_id]), float(trend[r_id]))
        pt_ray_map.append(rmap)

    for cid, items in col_indices.items():
        for i in range(len(items)):
            gi_a, wa = items[i]
            ma = pt_ray_map[gi_a]
            if not ma:
                continue
            for j in range(i + 1, len(items)):
                gi_b, wb = items[j]
                mb = pt_ray_map[gi_b]
                common = set(ma.keys()) & set(mb.keys())
                if not common:
                    continue
                same_ray_pairs += 1
                dw_true = wb - wa
                best_r = min(common, key=lambda r: max(ma[r][0], mb[r][0]))
                _, la, oa, ta = ma[best_r]
                _, lb, _, _ = mb[best_r]
                dw_pred = oa * (lb - la)
                best_trues.append(dw_true)
                best_preds.append(dw_pred)
                best_trends.append(ta)
                best_per_pair_errs.append(dw_pred - dw_true)
                for r in common:
                    _, la2, oa2, ta2 = ma[r]
                    _, lb2, _, _ = mb[r]
                    dp = oa2 * (lb2 - la2)
                    trues.append(dw_true)
                    preds.append(dp)
                    trend_a.append(ta2)
                    errs.append(dp - dw_true)

    bt = np.array(best_trues, dtype=np.float64)
    bp = np.array(best_preds, dtype=np.float64)
    be = np.array(best_per_pair_errs, dtype=np.float64)
    btr = np.array(best_trends, dtype=np.float64)
    et = np.array(trues, dtype=np.float64)
    ep = np.array(preds, dtype=np.float64)
    ee = np.array(errs, dtype=np.float64)
    etr = np.array(trend_a, dtype=np.float64)
    if len(be):
        sf_best = np.mean((np.abs(bt) >= 2) & (bt * bp < 0)) if np.any(np.abs(bt) >= 2) else 0.0
        sf_all = np.mean((np.abs(et) >= 2) & (et * ep < 0)) if np.any(np.abs(et) >= 2) else 0.0
        ambig = np.abs(etr) <= 0.5
        print(
            f"[RW r<={rad_thr:4.1f}] human_pairs={len(be):,} (all_ray_hits={len(ee):,}): "
            f"exact={100*np.mean(np.abs(be)<0.5):.2f}% (all={100*np.mean(np.abs(ee)<0.5):.2f}%), "
            f"within1={100*np.mean(np.abs(be)<=1.5):.2f}%, MAE={np.mean(np.abs(be)):.3f}, "
            f"catastrophic(|e|>=2)={100*np.mean(np.abs(be)>=1.5):.2f}%, "
            f"sign_flip(|true|>=2)={100*sf_best:.2f}% (all={100*sf_all:.2f}%, ambig_exact={100*np.mean(np.abs(ee[ambig])<0.5) if np.any(ambig) else -1:.2f}%)"
        )

# Metric 2: same_windings & eval_fibers false jump rate (same-ray hits where dw != 0)
sw_zyx = np.array([p[2] for p in sw_pts], dtype=np.float32)
d_sw, i_sw = tree.query(sw_zyx, k=8, distance_upper_bound=6.0, workers=16)
sw_col = {}
for gi, (cid, pid, zyx, _) in enumerate(sw_pts):
    sw_col.setdefault(cid, []).append(gi)
sw_ray_map = []
for gi in range(len(sw_pts)):
    m = np.isfinite(d_sw[gi]) & (d_sw[gi] <= 6.0) & (i_sw[gi] < n_cross)
    rm = {}
    for dv, ci in zip(d_sw[gi][m], i_sw[gi][m]):
        rid = int(ray_idx[ci])
        if rid not in rm or dv < rm[rid][0]:
            rm[rid] = (float(dv), int(lvl[ci]))
    sw_ray_map.append(rm)
sw_total, sw_nonzero = 0, 0
for cid, idxs in sw_col.items():
    for a in range(len(idxs)):
        ma = sw_ray_map[idxs[a]]
        for b in range(a + 1, len(idxs)):
            mb = sw_ray_map[idxs[b]]
            for r in (set(ma) & set(mb)):
                sw_total += 1
                if ma[r][1] != mb[r][1]:
                    sw_nonzero += 1
print(f"[same_windings r<=6.0] same-ray point pairs={sw_total:,}, false non-zero jump={sw_nonzero:,} ({100*sw_nonzero/max(1,sw_total):.2f}%)")

# eval_fibers (scale 0.25 to 9.6um)
ef_files = sorted((DATA / "eval_fibers").glob("*.json"))
ef_sample_zyx = []
ef_groups = []
for fi, p in enumerate(ef_files):
    d = json.loads(p.read_text())
    pts = d.get("control_points", [])
    if len(pts) < 2:
        continue
    start = len(ef_sample_zyx)
    for cp in pts:
        x, y, z = cp["position"]
        ef_sample_zyx.append([0.25 * z, 0.25 * y, 0.25 * x])
    ef_groups.append((start, len(ef_sample_zyx)))
ef_arr = np.array(ef_sample_zyx, dtype=np.float32)
print("BBox eval_fibers (0.25x scaled) zyx:", ef_arr.min(0).round(1).tolist(), ef_arr.max(0).round(1).tolist())
d_ef, i_ef = tree.query(ef_arr, k=4, distance_upper_bound=5.0, workers=16)
ef_same_ray, ef_jump = 0, 0
for s_i, e_i in ef_groups:
    ray_levels = {}
    for pi in range(s_i, e_i):
        m = np.isfinite(d_ef[pi]) & (d_ef[pi] <= 5.0) & (i_ef[pi] < n_cross)
        for ci in i_ef[pi][m]:
            rid = int(ray_idx[ci])
            ray_levels.setdefault(rid, set()).add(int(lvl[ci]))
    for rid, s_lv in ray_levels.items():
        ef_same_ray += 1
        if len(s_lv) > 1:
            ef_jump += 1
print(f"[eval_fibers r<=5.0] fiber-ray overlaps={ef_same_ray:,}, rays with winding jump along same fiber={ef_jump:,} ({100*ef_jump/max(1,ef_same_ray):.2f}%)")

# Metric 3: Unsupervised cross-ray holonomy / sign-disagreement on sampled spatial window or full volume
# Use fine 5x5x5 voxel grid on middle Z slab (or full volume vectorized)
cell = np.floor(c_zyx / 5.0).astype(np.int64)
ckey = cell[:, 0] * 1_000_000_000 + cell[:, 1] * 1_000_000 + cell[:, 2]
order = np.argsort(ckey)
ckey_s = ckey[order]
ray_s = ray_idx[order]
lvl_s = lvl[order]
split = np.flatnonzero(ckey_s[1:] != ckey_s[:-1]) + 1
starts = np.concatenate([[0], split])
ends = np.concatenate([split, [len(ckey_s)]])
sizes = ends - starts
multi = np.flatnonzero((sizes >= 2) & (sizes <= 16))
print(f"5x5x5 voxel cells total={len(starts):,}, multi-crossing cells (2..16)={len(multi):,}")

# Build ray co-visitations via sampling up to 200,000 multi-crossing cells (fast exact probe)
rng = np.random.default_rng(42)
pick = multi if len(multi) <= 250_000 else rng.choice(multi, size=250_000, replace=False)
pairs_dict = {}  # (r_lo, r_hi) -> list of (l_lo, l_hi)
for ci in pick:
    a, b = int(starts[ci]), int(ends[ci])
    rs = ray_s[a:b]
    ls = lvl_s[a:b]
    for p in range(len(rs)):
        rp, lp = int(rs[p]), int(ls[p])
        for q in range(p + 1, len(rs)):
            rq, lq = int(rs[q]), int(ls[q])
            if rp == rq:
                continue
            key = (rp, rq) if rp < rq else (rq, rp)
            val = (lp, lq) if rp < rq else (lq, lp)
            pairs_dict.setdefault(key, []).append(val)

n_covis, n_sign_flip, n_exact_agree, n_ge2_disagree = 0, 0, 0, 0
step_unit = step / np.maximum(step_norm[:, None], 1e-9)
for (r1, r2), obs in pairs_dict.items():
    if len(obs) < 2:
        continue
    # Compare first vs last distinct level observation along the pair
    l1_vals = [x[0] for x in obs]
    l2_vals = [x[1] for x in obs]
    dw1_raw = max(l1_vals) - min(l1_vals)
    # Match paired indices for max separation
    i_min = int(np.argmin(l1_vals))
    i_max = int(np.argmax(l1_vals))
    dw1 = int(l1_vals[i_max] - l1_vals[i_min])
    dw2 = int(l2_vals[i_max] - l2_vals[i_min])
    if dw1 == 0 and dw2 == 0:
        continue
    s1 = orient_base[r1]
    s2 = orient_base[r2]
    pred1 = s1 * dw1
    pred2 = s2 * dw2
    n_covis += 1
    if pred1 == pred2:
        n_exact_agree += 1
    if abs(pred1) >= 1 and abs(pred2) >= 1 and pred1 * pred2 < 0:
        n_sign_flip += 1
    if abs(pred1 - pred2) >= 2:
        n_ge2_disagree += 1

print(
    f"[Unsupervised Cross-Ray 5^3 sample] multi-cell pairs={n_covis:,}: "
    f"exact_agree={100*n_exact_agree/max(1,n_covis):.2f}%, "
    f"sign_flip={100*n_sign_flip/max(1,n_covis):.2f}%, "
    f"|diff|>=2={100*n_ge2_disagree/max(1,n_covis):.2f}%"
)
print(f"Done in {time.perf_counter()-t0:.2f}s")
