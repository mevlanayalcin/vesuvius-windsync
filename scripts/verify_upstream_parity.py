"""Verify upstream WindingInferenceStore parity and VC3D PointCollections::loadFromJSON schema & Q50 filter."""
from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
import sys

import numpy as np

from vesuvius_windsync import WindingField, load_umbilicus


def _validate_vc3d_document(doc: dict) -> tuple[int, np.ndarray]:
    """Validate JSON against ScrollPrize/villa PointCollections.cpp::loadFromJSON & from_json."""
    assert doc.get("vc_pointcollections_json_version") == "1", f"Bad version: {doc.get('vc_pointcollections_json_version')!r}"
    cols = doc.get("collections")
    assert isinstance(cols, dict) and len(cols) > 0
    pts_xyz: list[list[float]] = []
    for col_key, col in cols.items():
        col_id = int(col_key)
        assert str(col_id) == str(col_key) and 0 <= col_id < 2**64
        assert isinstance(col.get("name"), str)
        pts = col.get("points")
        assert isinstance(pts, dict) and len(pts) > 0
        meta = col.get("metadata")
        assert isinstance(meta, dict) and isinstance(meta.get("winding_is_absolute"), bool)
        color = col.get("color")
        assert isinstance(color, list) and len(color) == 3 and all(isinstance(v, (int, float)) and np.isfinite(v) for v in color)
        if "autoFillMode" in col:
            assert isinstance(col["autoFillMode"], int) and 0 <= col["autoFillMode"] <= 3
            assert isinstance(col.get("autoFillConstant"), (int, float)) and np.isfinite(col["autoFillConstant"])
        for pt_key, pt in pts.items():
            pt_id = int(pt_key)
            assert str(pt_id) == str(pt_key) and 0 <= pt_id < 2**64
            p = pt.get("p")
            assert isinstance(p, list) and len(p) == 3 and all(isinstance(v, (int, float)) and np.isfinite(v) for v in p)
            wa = pt.get("wind_a")
            assert wa is None or (isinstance(wa, (int, float)) and np.isfinite(wa))
            pts_xyz.append(p)
    return len(cols), np.asarray(pts_xyz, dtype=np.float64)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Check purified store with ScrollPrize WindingInferenceStore & VC3D Q50 filter.")
    ap.add_argument("--purified-dir", required=True)
    ap.add_argument("--umbilicus", required=True)
    ap.add_argument("--villa-spiral-dir", required=True, help="Directory containing upstream winding_supervision.py")
    ap.add_argument("--field-npz", required=True)
    ap.add_argument("--vc3d-dir", required=True)
    args = ap.parse_args(argv)

    spiral_dir = Path(args.villa_spiral_dir).resolve()
    sys.path.insert(0, str(spiral_dir))
    try:
        from winding_supervision import WindingInferenceStore
    finally:
        if str(spiral_dir) in sys.path:
            sys.path.remove(str(spiral_dir))

    print("WindingInferenceStore.__init__ sig:", inspect.signature(WindingInferenceStore.__init__))
    umb = load_umbilicus(args.umbilicus)
    store = WindingInferenceStore(
        str(args.purified_dir),
        device="cpu",
        verify=True,
        z_to_umbilicus_yx=umb,
    )
    adj = store.sample_adjacent(1024)
    rel = store.sample_relative(1024, 1, 10)
    adj_pts_ok = tuple(adj["points"].shape) == (1024, 2, 3) and bool(adj["points"].isfinite().all().item())
    adj_tgt_ok = tuple(adj["target"].shape) == (1024,) and bool(adj["target"].isfinite().all().item())
    rel_pts_ok = tuple(rel["points"].shape) == (1024, 2, 3) and bool(rel["points"].isfinite().all().item())
    rel_tgt_ok = tuple(rel["target"].shape) == (1024,) and bool(rel["target"].isfinite().all().item())
    assert adj_pts_ok and adj_tgt_ok and rel_pts_ok and rel_tgt_ok
    print(
        "Upstream store loaded: z_eligible_rays=", store.num_z_eligible_rays,
        "origin_shape=", tuple(store.origin.shape),
        "crossings=", int(store.crossing_t.numel()),
        "adj_points_shape=", tuple(adj["points"].shape),
        "adj_target_shape=", tuple(adj["target"].shape),
        "finite_adj_points=", adj_pts_ok,
        "finite_adj_target=", adj_tgt_ok,
        "rel_points_shape=", tuple(rel["points"].shape),
        "rel_target_shape=", tuple(rel["target"].shape),
        "finite_rel_points=", rel_pts_ok,
        "finite_rel_target=", rel_tgt_ok,
    )

    field = WindingField.load(args.field_npz)
    fin = field.residual_defect[np.isfinite(field.residual_defect)]
    q50 = float(np.median(fin))
    print(f"Field residual_defect finite={fin.size}/{field.residual_defect.size}, Q50={q50:.6f}")

    vc3d_dir = Path(args.vc3d_dir)
    for fname in ("windsync_same_windings.json", "windsync_relative_windings.json"):
        d = json.loads((vc3d_dir / fname).read_text())
        n_cols, pts_xyz = _validate_vc3d_document(d)
        pts_zyx = pts_xyz[:, ::-1]
        res_vals, _ = field.evaluate_defect(pts_zyx)
        n_nan = int(np.sum(~np.isfinite(res_vals)))
        max_res = float(np.max(res_vals))
        n_above = int(np.sum(res_vals > q50 + 1e-6))
        col_vals = list(d["collections"].values())
        first_pt_keys = list(next(iter(col_vals[0]["points"].values())).keys())
        print(
            f"VC3D {fname}: version={d['vc_pointcollections_json_version']!r}, top_keys={list(d.keys())}, "
            f"collections={n_cols}, total_points={len(pts_xyz)}, first_col_keys={list(col_vals[0].keys())}, "
            f"first_pt_keys={first_pt_keys}, n_nan={n_nan}, max_point_residual_defect={max_res:.6f}, "
            f"Q50={q50:.6f}, n_above_q50={n_above}"
        )
        assert n_nan == 0 and n_above == 0 and max_res <= q50 + 1e-5

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
