"""Exact PHerc0332 scoring for a fitted `spiral-fitting` checkpoint.

This is the portable form of the frozen PHerc0332 evaluation scripts
(`slice_eval.py`, `slice_eval_frozen.py` and `s1/s1_score.py`): the same slice-line
filter, the same continuous winding residual, the same censored windows and the
same anchor-fiber rule.  Checkpoint loading, the slice-to-spiral forward pass and
verified-patch scoring are reused from `scripts/eval_spiral_checkpoint.py`; the
umbilicus is read with `vesuvius_windsync.io.load_umbilicus`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile
from typing import Any

import numpy as np
import torch

_SCRIPT_DIR = Path(__file__).resolve().parent
# `scripts/` supplies the sibling eval helpers; the repo root supplies the
# `vesuvius_windsync` package when the CLI runs without an editable install.
for _import_root in (_SCRIPT_DIR, _SCRIPT_DIR.parent):
    if str(_import_root) not in sys.path:
        sys.path.insert(0, str(_import_root))

from eval_spiral_checkpoint import (  # noqa: E402
    _eval_verified_patches,
    _forward_points,
    _import_spiral_fitting,
    _summarize_history,
)
from vesuvius_windsync.io import load_umbilicus  # noqa: E402

TWO_PI = 2.0 * np.pi
RHO_MAX = 0.4
MIN_POINTS = 200

# Frozen s1_score windows.  "all" is always scored in addition to these.
PHERC0332_WINDOWS: dict[str, tuple[float, float]] = {
    "z1900_2900": (1900.0, 2900.0),
    "z2902_5098": (2902.0, 5098.0),
    "z3350_4300": (3350.0, 4300.0),
}


def _finite_or_none(value: Any) -> float | None:
    if value is None:
        return None
    number = float(value)
    return number if np.isfinite(number) else None


def _transform_device(transform) -> torch.device:
    try:
        return next(transform.parameters()).device
    except (AttributeError, StopIteration, TypeError):
        candidate = getattr(transform, "device", None)
        return torch.device(candidate) if candidate is not None else torch.device("cpu")


def _eval_device(dr, transform) -> torch.device:
    """The fitted `dr` tensor is the reliable device source for a pyro transform."""
    if isinstance(dr, torch.Tensor):
        return dr.device
    return _transform_device(transform)


def _dr_float(dr) -> float:
    if isinstance(dr, torch.Tensor):
        return float(dr.detach().cpu())
    return float(dr)


def _dr_tensor(dr, device: torch.device) -> torch.Tensor:
    if isinstance(dr, torch.Tensor):
        return dr.detach().to(device=device, dtype=torch.float32)
    return torch.tensor(float(dr), dtype=torch.float32, device=device)


def load_slice_lines(
    lines_dir: str | Path,
    umbilicus_fn,
    step: int = 8,
    max_dr_per_rev: float = 60.0,
    min_revs: float = 1.0,
    l0_to_l2_scale: float = 0.25,
) -> list[tuple[str, np.ndarray]]:
    """Load frozen slice lines as `(seq, zyx_l2)`.

    Each `*.json` file has `line_points` entries that are either `[x, y, z]` or
    `{"position": [x, y, z]}` in L0 voxels.  Points are subsampled with
    `[::step]`, converted to L2 by multiplying with `l0_to_l2_scale` (the
    frozen L0 -> L2 factor is 0.25) and then filtered independently of any fit:
    a line is dropped when it spans fewer than `min_revs` revolutions or when
    its umbilicus radius changes by more than `max_dr_per_rev` voxels per
    revolution.  The returned coordinates are zyx, as the checkpoint transform
    expects.
    """
    if step < 1:
        raise ValueError("step must be >= 1")
    if l0_to_l2_scale <= 0.0:
        raise ValueError("l0_to_l2_scale must be positive")

    root_dir = Path(lines_dir)
    json_files = sorted(p for p in root_dir.glob("*.json") if p.is_file())
    if not json_files:
        json_files = sorted(p for p in root_dir.rglob("*.json") if p.is_file())
    out: list[tuple[str, np.ndarray]] = []
    for path in json_files:
        payload = json.loads(path.read_text())
        raw = payload.get("line_points")
        if not raw:
            continue
        points = np.asarray(
            [p["position"] if isinstance(p, dict) else p for p in raw],
            dtype=np.float64,
        )
        if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2:
            continue

        l2 = points[::step] * l0_to_l2_scale
        z = l2[:, 2]
        centre_yx = np.asarray(umbilicus_fn(z), dtype=np.float64).reshape(-1, 2)
        if len(centre_yx) != len(l2):
            raise ValueError(
                f"umbilicus_fn returned {len(centre_yx)} centres for {len(l2)} points of {path}"
            )
        dx = l2[:, 0] - centre_yx[:, 1]
        dy = l2[:, 1] - centre_yx[:, 0]
        theta = np.unwrap(np.arctan2(dy, dx))
        radius = np.hypot(dx, dy)
        revs = float((theta.max() - theta.min()) / TWO_PI)
        slope = (
            abs(float(np.polyfit(theta / TWO_PI, radius, 1)[0]))
            if revs > 0.1
            else float("inf")
        )
        if revs < min_revs or slope > max_dr_per_rev:
            continue

        seq = path.stem.rsplit("_", 1)[-1]
        out.append((seq, np.ascontiguousarray(l2[:, ::-1])))
    return out


def _slice_stats(rows: list[dict[str, Any]], min_points: int) -> dict[str, Any]:
    """Pool slice-line rows exactly as the frozen `slice_window` / `slice_stats`."""
    used = [row for row in rows if row["inside"] >= min_points]
    points = sum(row["points"] for row in rows)
    scored = sum(row["scored"] for row in rows)
    scored_used = sum(row["scored"] for row in used)
    abs_res = [row["_abs_res"] for row in rows if len(row["_abs_res"])]
    pooled = np.concatenate(abs_res) if abs_res else np.empty((0,), dtype=np.float64)
    line_f025 = [row["_f025_scored"] for row in used if np.isfinite(row["_f025_scored"])]

    return {
        "lines": len(rows),
        "lines_used": len(used),
        "points": int(points),
        "points_scored": int(scored),
        "points_scored_used": int(scored_used),
        "outside": int(sum(row["outside"] for row in rows)),
        "off_model": int(sum(row["off_model"] for row in rows)),
        "f025": _finite_or_none(sum(row["n025"] for row in used) / scored_used)
        if scored_used
        else None,
        "f025_cens": _finite_or_none(sum(row["n025"] for row in rows) / points)
        if points
        else None,
        "f05": _finite_or_none(sum(row["n05"] for row in used) / scored_used)
        if scored_used
        else None,
        "f05_cens": _finite_or_none(sum(row["n05"] for row in rows) / points)
        if points
        else None,
        "med_abs": _finite_or_none(np.median(pooled)) if len(pooled) else None,
        "p90_abs": _finite_or_none(np.percentile(pooled, 90)) if len(pooled) else None,
        "jumps_per_1k": _finite_or_none(
            1000.0 * sum(row["jumps"] for row in used) / scored_used
        )
        if scored_used
        else None,
        "line_med_f025": _finite_or_none(np.median(line_f025)) if line_f025 else None,
    }


def score_slice_lines(
    sf: dict[str, Any],
    transform,
    dr,
    lines: list[tuple[str, np.ndarray]],
    z_begin: float,
    z_end: float,
    *,
    windows: dict[str, tuple[float, float]] | list[str] | tuple[str, ...] | None = None,
    min_points: int = MIN_POINTS,
) -> dict[str, dict[str, Any] | None]:
    """Score the slice lines with the frozen PHerc0332 rules.

    `"all"` is always returned.  By default the three frozen windows are added;
    pass an empty mapping for `"all"` alone.  For every window:

    * `points` / `outside`: points in the window and points in the window but
      outside the modelled z range `[z_begin + 2, z_end - 2)`.
    * `off_model`: inside points the fit maps more than 3 windings from the
      line median.  They are counted, not scored.
    * `f025` / `f05`: pooled over `points_scored_used` for lines with at least
      `min_points` inside points (`slice_eval.py`).
    * `f025_cens` / `f05_cens`: pooled over every window point, so off-model and
      outside-z points are failures (`slice_eval_frozen.py`).
    * `jumps_per_1k`: `|diff(W)| > 0.5` between consecutive scored points.
    """
    dr_float = _dr_float(dr)
    device = _eval_device(dr, transform)
    dr_tensor = _dr_tensor(dr, device)
    if windows is None:
        window_map = dict(PHERC0332_WINDOWS)
    elif isinstance(windows, dict):
        window_map = dict(windows)
    else:
        window_map = {name: PHERC0332_WINDOWS[name] for name in windows}
    if "all" in window_map:
        raise ValueError("windows must not contain the implicit 'all' key")
    specs: list[tuple[str, tuple[float, float]]] = [("all", (-np.inf, np.inf))]
    specs.extend((name, (float(bounds[0]), float(bounds[1]))) for name, bounds in window_map.items())
    rows: dict[str, list[dict[str, Any]]] = {name: [] for name, _ in specs}

    for seq, zyx in lines:
        zyx = np.asarray(zyx, dtype=np.float64)
        if len(zyx) == 0:
            continue
        in_model = (zyx[:, 0] >= z_begin + 2) & (zyx[:, 0] < z_end - 2)
        theta_full: np.ndarray | None = None
        radius_full: np.ndarray | None = None
        if int(in_model.sum()) >= 2:
            spiral = _forward_points(transform, zyx[in_model], device)
            theta, radius, _shifted = sf["get_theta_and_radii"](spiral[..., 1:], dr_tensor)
            theta_full = np.full(len(zyx), np.nan, dtype=np.float64)
            radius_full = np.full(len(zyx), np.nan, dtype=np.float64)
            theta_full[in_model] = theta.detach().cpu().numpy()
            radius_full[in_model] = radius.detach().cpu().numpy()

        for name, (z0f, z1f) in specs:
            in_window = (zyx[:, 0] >= z0f) & (zyx[:, 0] < z1f)
            n_points = int(in_window.sum())
            if n_points == 0:
                continue
            window_index = np.flatnonzero(in_window)
            inside = in_model[window_index]
            n_inside = int(inside.sum())

            residual = np.full(n_points, np.inf, dtype=np.float64)
            scored = np.zeros(n_points, dtype=bool)
            winding_window = np.full(n_points, np.nan, dtype=np.float64)
            if n_inside >= 2 and theta_full is not None and radius_full is not None:
                # Unwrap inside the window only: `score_frozen` transforms and
                # unwraps the window's own points, so a non-contiguous window
                # must not inherit the full line's branch offsets.
                line_theta = theta_full[window_index[inside]]
                line_radius = radius_full[window_index[inside]]
                line_winding = (
                    line_radius - np.unwrap(line_theta) / TWO_PI * dr_float
                ) / dr_float
                line_residual = line_winding - np.median(line_winding)
                off = np.abs(line_residual) > 3.0
                residual[inside] = np.where(off, np.inf, line_residual)
                scored[inside] = ~off
                winding_window[inside] = line_winding

            jumps = 0
            if scored.any():
                consecutive = scored[1:] & scored[:-1]
                if np.any(consecutive):
                    jumps = int(
                        np.sum(np.abs(np.diff(winding_window))[consecutive] > 0.5)
                    )
            abs_res = np.abs(residual[scored])
            rows[name].append(
                {
                    "seq": seq,
                    "points": n_points,
                    "inside": n_inside,
                    "outside": n_points - n_inside,
                    "scored": int(scored.sum()),
                    "off_model": (n_inside if n_inside >= 2 else 0) - int(scored.sum()),
                    "n025": int(np.sum(np.abs(residual) < 0.25)),
                    "n05": int(np.sum(np.abs(residual) < 0.5)),
                    "jumps": jumps,
                    "_abs_res": abs_res,
                    "_f025_scored": float(np.mean(abs_res < 0.25)) if len(abs_res) else float("nan"),
                }
            )

    result: dict[str, dict[str, Any] | None] = {}
    for name, (z0f, z1f) in specs:
        window_rows = rows[name]
        if not window_rows:
            result[name] = None
            continue
        stats = _slice_stats(window_rows, min_points)
        stats["z"] = [
            None if not np.isfinite(z0f) else z0f,
            None if not np.isfinite(z1f) else z1f,
        ]
        result[name] = stats
    return result


def _anchor_rule(
    phi,
    q,
    w_cont,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Frozen section-2 anchor rule: `(t, rho, accepted, off, nonfinite, rejected)`.

    `phi` and `q` are converted to float32 first, exactly as the fitter sees
    them; `t` / `rho` are then computed in float64 from that float32 angle.
    """
    phi = np.asarray(phi, dtype=np.float32).astype(np.float64)
    q = np.asarray(q, dtype=np.float32).astype(np.float64)
    w_cont = np.asarray(w_cont, dtype=np.float64)
    nonfinite = ~(np.isfinite(phi) & np.isfinite(q) & np.isfinite(w_cont))
    with np.errstate(invalid="ignore"):
        x = w_cont - phi / TWO_PI
        t = np.round(x)
        rho = x - t
        accepted = ~nonfinite & (np.abs(rho) <= RHO_MAX)
        off = ~accepted | (np.abs(q - t) >= 0.5)
    rejected = ~nonfinite & ~accepted
    return t, rho, accepted, off, nonfinite, rejected


def score_anchor_fibers(
    sf: dict[str, Any],
    transform,
    dr,
    records_json_path: str | Path,
    z_begin: float,
    z_end: float,
) -> dict[str, Any]:
    """Score frozen anchor records exactly as frozen `s1_score.score_anchors`.

    A record is accepted when `|rho| <= 0.4` with
    `rho = w_cont - phi / (2*pi) - round(w_cont - phi / (2*pi))`, and is off when
    it is non-finite, not accepted, or maps to a different integer winding
    (`|q - t| >= 0.5`).  Records whose L2 z is outside `[z_begin, z_end)` are
    counted per fiber as `outside_z` and never evaluated.
    """
    payload = json.loads(Path(records_json_path).read_text())
    records = payload.get("records") if isinstance(payload, dict) else payload
    if records is None:
        raise ValueError(f"anchor records missing from {records_json_path}")
    records = list(records)
    if not records:
        return {
            "fibers": {},
            "n_fibers": 0,
            "evaluated": 0,
            "rejected": 0,
            "nonfinite": 0,
            "outside_z": 0,
            "equal_fiber_off_rate": None,
            "pooled_off_rate": None,
            "correct_fraction": None,
            "legacy_median_centred": None,
        }

    names = np.asarray([str(r["source_fiber"]) for r in records])
    in_zone = np.asarray(
        [z_begin <= float(r["p"][2]) < z_end for r in records], dtype=bool
    )
    device = _eval_device(dr, transform)
    dr_tensor = _dr_tensor(dr, device)
    zyx = np.asarray([r["p"][::-1] for r in records], dtype=np.float32)[in_zone]
    if len(zyx):
        spiral = _forward_points(transform, zyx, device)
        phi_tensor, _radius, shifted_tensor = sf["get_theta_and_radii"](
            spiral[..., 1:], dr_tensor
        )
        phi = phi_tensor.detach().cpu().numpy()
        q = (shifted_tensor / dr_tensor).detach().cpu().numpy()
    else:
        phi = np.empty((0,), dtype=np.float32)
        q = np.empty((0,), dtype=np.float32)
    w_cont = np.asarray([r["w_cont"] for r in records], dtype=np.float64)[in_zone]

    _t, _rho, accepted, off, nonfinite, rejected = _anchor_rule(phi, q, w_cont)
    evaluated_names = names[in_zone]

    fibers: dict[str, dict[str, int]] = {}
    for fiber in sorted(set(names.tolist())):
        selected = evaluated_names == fiber
        fibers[fiber] = {
            "records": int(np.sum(names == fiber)),
            "outside_z": int(np.sum(names == fiber) - selected.sum()),
            "evaluated": int(selected.sum()),
            "off": int(off[selected].sum()),
            "rejected": int(rejected[selected].sum()),
            "nonfinite": int(nonfinite[selected].sum()),
        }

    active = [f for f in fibers.values() if f["evaluated"] > 0]
    n_evaluated = sum(f["evaluated"] for f in active)
    n_off = sum(f["off"] for f in active)
    finite = np.isfinite(q) & np.isfinite(w_cont)
    deviation = q.astype(np.float64)[finite] - w_cont[finite]

    return {
        "fibers": fibers,
        "n_fibers": len(active),
        "evaluated": int(n_evaluated),
        "off": int(n_off),
        "rejected": int(sum(f["rejected"] for f in active)),
        "nonfinite": int(sum(f["nonfinite"] for f in active)),
        "outside_z": int(sum(f["outside_z"] for f in fibers.values())),
        "equal_fiber_off_rate": _finite_or_none(
            float(np.mean([f["off"] / f["evaluated"] for f in active]))
        )
        if active
        else None,
        "pooled_off_rate": _finite_or_none(n_off / n_evaluated) if n_evaluated else None,
        "correct_fraction": _finite_or_none(1.0 - n_off / n_evaluated)
        if n_evaluated
        else None,
        "legacy_median_centred": _finite_or_none(
            float(np.mean(np.abs(deviation - np.median(deviation)) < 0.5))
        )
        if len(deviation)
        else None,
    }


def _scaled_umbilicus(
    umbilicus_path: Path, coordinate_scale: float
) -> tuple[Path, tempfile.TemporaryDirectory | None]:
    """Return a umbilicus path in L2 for villa's `_build_model`.

    `_build_model` always builds the umbilicus with `coordinate_scale=1.0`, so a
    non-L2 control-point file is scaled into a temporary copy first.
    """
    if coordinate_scale == 1.0:
        return umbilicus_path, None
    if coordinate_scale <= 0.0:
        raise ValueError("umbilicus scale must be positive")
    payload = json.loads(umbilicus_path.read_text())
    payload["control_points"] = [
        {
            **point,
            "z": float(point["z"]) * coordinate_scale,
            "y": float(point["y"]) * coordinate_scale,
            "x": float(point["x"]) * coordinate_scale,
        }
        for point in payload["control_points"]
    ]
    temporary = tempfile.TemporaryDirectory(prefix="pherc0332_umbilicus_")
    scaled = Path(temporary.name) / umbilicus_path.name
    scaled.write_text(json.dumps(payload))
    return scaled, temporary


def evaluate_checkpoint(
    ckpt_path: Path,
    *,
    umbilicus_path: Path,
    spiral_fitting_dir: Path,
    slice_lines_dir: Path | None = None,
    held_records: Path | None = None,
    train_records: Path | None = None,
    patches_dir: Path | None = None,
    metrics_history: Path | None = None,
    device_str: str = "auto",
    step: int = 8,
    min_points: int = MIN_POINTS,
    umbilicus_scale: float = 1.0,
    l0_to_l2_scale: float = 0.25,
    windows: dict[str, tuple[float, float]] | list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    sf = _import_spiral_fitting(spiral_fitting_dir)
    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)
    ckpt = sf["load_checkpoint_cpu"](str(ckpt_path))
    # `_import_spiral_fitting` has put the spiral-fitting tree on sys.path.
    from flatten_spiral_checkpoint import _checkpoint_config  # type: ignore

    cfg = _checkpoint_config(ckpt)
    model_path, temporary = _scaled_umbilicus(umbilicus_path, umbilicus_scale)
    try:
        model = sf["_build_model"](ckpt, cfg, model_path, device)
    finally:
        if temporary is not None:
            temporary.cleanup()
    transform = model.get_slice_to_spiral_transform()
    dr = model.get_dr_per_winding()
    z_begin = float(ckpt["z_begin"])
    z_end = float(ckpt["z_end"])

    slice_report = None
    if slice_lines_dir is not None:
        if not slice_lines_dir.is_dir():
            raise FileNotFoundError(f"slice-lines directory not found: {slice_lines_dir}")
        umbilicus_fn = load_umbilicus(umbilicus_path, coordinate_scale=umbilicus_scale)
        lines = load_slice_lines(
            slice_lines_dir,
            umbilicus_fn,
            step=step,
            l0_to_l2_scale=l0_to_l2_scale,
        )
        slice_report = {
            "lines_dir": str(slice_lines_dir),
            "step": step,
            "min_points": min_points,
            "l0_to_l2_scale": l0_to_l2_scale,
            "num_lines": len(lines),
            "windows": score_slice_lines(
                sf,
                transform,
                dr,
                lines,
                z_begin,
                z_end,
                windows=windows,
                min_points=min_points,
            ),
        }

    return {
        "checkpoint": str(ckpt_path),
        "umbilicus": str(umbilicus_path),
        "umbilicus_scale": umbilicus_scale,
        "completed_iterations": int(ckpt.get("completed_iterations", 0)),
        "z_begin": z_begin,
        "z_end": z_end,
        "dr_per_winding": _dr_float(dr),
        "spiral_outward_sense": ckpt.get("spiral_outward_sense"),
        "winding_inference_fingerprint": cfg.get("winding_inference_fingerprint")
        or ckpt.get("winding_inference_fingerprint"),
        "slice_lines": slice_report,
        "anchors_train": score_anchor_fibers(
            sf, transform, dr, train_records, z_begin, z_end
        )
        if train_records is not None
        else None,
        "anchors_held": score_anchor_fibers(
            sf, transform, dr, held_records, z_begin, z_end
        )
        if held_records is not None
        else None,
        "verified_patches": _eval_verified_patches(
            sf, transform, dr, patches_dir, z_begin, z_end, device
        ),
        "training_history": _summarize_history(metrics_history),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Score a fitted spiral checkpoint with the exact frozen PHerc0332 rules."
    )
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--umbilicus", required=True)
    ap.add_argument("--spiral-fitting-dir", required=True)
    ap.add_argument("--slice-lines-dir", default="")
    ap.add_argument("--held-records", default="")
    ap.add_argument("--train-records", default="")
    ap.add_argument("--patches-dir", default="")
    ap.add_argument("--step", type=int, default=8)
    ap.add_argument("--min-points", type=int, default=MIN_POINTS)
    ap.add_argument("--umbilicus-scale", type=float, default=1.0)
    ap.add_argument("--l0-to-l2-scale", type=float, default=0.25)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--metrics-history", default="")
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args(argv)

    report = evaluate_checkpoint(
        Path(args.ckpt),
        umbilicus_path=Path(args.umbilicus),
        spiral_fitting_dir=Path(args.spiral_fitting_dir),
        slice_lines_dir=Path(args.slice_lines_dir) if args.slice_lines_dir else None,
        held_records=Path(args.held_records) if args.held_records else None,
        train_records=Path(args.train_records) if args.train_records else None,
        patches_dir=Path(args.patches_dir) if args.patches_dir else None,
        metrics_history=Path(args.metrics_history) if args.metrics_history else None,
        device_str=args.device,
        step=args.step,
        min_points=args.min_points,
        umbilicus_scale=args.umbilicus_scale,
        l0_to_l2_scale=args.l0_to_l2_scale,
    )
    def _json_sanitize(obj: object) -> object:
        if isinstance(obj, float):
            return obj if np.isfinite(obj) else None
        if isinstance(obj, dict):
            return {k: _json_sanitize(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_json_sanitize(v) for v in obj]
        return obj

    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(_json_sanitize(report), indent=2, allow_nan=False) + "\n"
    out.write_text(encoded)
    print(encoded, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
