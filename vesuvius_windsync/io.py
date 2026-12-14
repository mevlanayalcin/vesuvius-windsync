"""Drop-in I/O matching ScrollPrize/villa WindingInferenceStore, VC3D PointCollections, and WindingField NPZ."""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
import scipy.interpolate

ARTIFACT_TYPE = "winding_inference_crossings"
FORMAT_VERSION = 1


def canonical_digest(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass
class WindingStoreData:
    origin: np.ndarray          # (R, 3) float32 zyx
    step: np.ndarray            # (R, 3) float32 zyx
    seed_winding: np.ndarray    # (R,) int16
    crossing_t: np.ndarray      # (C,) float32
    crossing_level: np.ndarray  # (C,) int16
    offsets: np.ndarray         # (R + 1,) int64
    shard_ray_counts: list[int]
    shard_names: list[str]
    root_manifest: dict[str, Any] = field(default_factory=dict)
    shard_manifests: list[dict[str, Any]] = field(default_factory=list)

    @property
    def num_rays(self) -> int:
        return int(len(self.origin))

    @property
    def num_crossings(self) -> int:
        return int(len(self.crossing_t))

    @property
    def lengths(self) -> np.ndarray:
        return np.diff(self.offsets)

    def crossing_positions_zyx(self) -> np.ndarray:
        ray_idx = np.repeat(np.arange(self.num_rays, dtype=np.int32), self.lengths)
        return self.origin[ray_idx] + self.crossing_t[:, None] * self.step[ray_idx]


def load_winding_store(root: str | Path, *, verify: bool = True, max_shards: int | None = None) -> WindingStoreData:
    root = Path(root)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"winding-inference manifest missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("artifact_type") != ARTIFACT_TYPE:
        raise ValueError(f"Unsupported artifact_type: {manifest.get('artifact_type')!r}")
    if int(manifest.get("format_version", -1)) != FORMAT_VERSION:
        raise ValueError(f"Unsupported format_version: {manifest.get('format_version')!r}")
    if manifest.get("coordinate_order") != "zyx":
        raise ValueError(f"Expected zyx coordinate_order, got {manifest.get('coordinate_order')!r}")

    if verify:
        identity_view = copy.deepcopy(manifest)
        claimed = identity_view.pop("fingerprint", None)
        identity_view.pop("elapsed_seconds", None)
        identity_view.pop("export_workers", None)
        identity_view.pop("rays_per_task", None)
        for sh in identity_view.get("shards", []):
            sh.pop("elapsed_seconds", None)
        if claimed != canonical_digest(identity_view):
            raise ValueError("winding-inference manifest fingerprint mismatch")

    origins, steps, seeds, ts, levels = [], [], [], [], []
    offsets = [np.array([0], dtype=np.int64)]
    shard_ray_counts, shard_names, shard_manifests = [], [], []
    crossing_base = 0
    shards = manifest["shards"][:max_shards] if max_shards is not None else manifest["shards"]

    for sh in shards:
        sroot = root / sh["name"]
        ar = sh["arrays"]

        def _rd(key: str) -> np.ndarray:
            desc = ar[key]
            p = sroot / desc["file"]
            if verify and sha256_file(p) != desc["sha256"]:
                raise ValueError(f"SHA256 mismatch on {p}")
            arr = np.load(p, allow_pickle=False)
            if list(arr.shape) != list(desc["shape"]) or np.dtype(arr.dtype).str != str(desc["dtype"]):
                raise ValueError(f"Array metadata mismatch on {p}")
            return arr

        o = _rd("ray_origin_zyx").astype(np.float32, copy=False)
        st = _rd("ray_step_zyx").astype(np.float32, copy=False)
        sw = _rd("seed_winding").astype(np.int16, copy=False)
        ct = _rd("crossing_t").astype(np.float32, copy=False)
        cl = _rd("crossing_level").astype(np.int16, copy=False)
        lo = _rd("crossing_offsets").astype(np.int64, copy=False)

        origins.append(o)
        steps.append(st)
        seeds.append(sw)
        ts.append(ct)
        levels.append(cl)
        offsets.append(lo[1:] + crossing_base)
        crossing_base += int(lo[-1])
        shard_ray_counts.append(len(o))
        shard_names.append(sh["name"])
        sm_p = sroot / "manifest.json"
        shard_manifests.append(json.loads(sm_p.read_text()) if sm_p.is_file() else {})

    return WindingStoreData(
        origin=np.concatenate(origins) if origins else np.empty((0, 3), dtype=np.float32),
        step=np.concatenate(steps) if steps else np.empty((0, 3), dtype=np.float32),
        seed_winding=np.concatenate(seeds) if seeds else np.empty((0,), dtype=np.int16),
        crossing_t=np.concatenate(ts) if ts else np.empty((0,), dtype=np.float32),
        crossing_level=np.concatenate(levels) if levels else np.empty((0,), dtype=np.int16),
        offsets=np.concatenate(offsets),
        shard_ray_counts=shard_ray_counts,
        shard_names=shard_names,
        root_manifest=manifest,
        shard_manifests=shard_manifests,
    )


def save_winding_store(
    out_root: str | Path,
    data: WindingStoreData,
    *,
    num_shards: int | None = None,
) -> dict[str, Any]:
    """Write a verified format_version=1 store compatible with ScrollPrize WindingInferenceStore."""
    out = Path(out_root)
    out.mkdir(parents=True, exist_ok=True)
    lengths = data.lengths
    if np.any(lengths < 2):
        raise ValueError("All retained rays must contain at least 2 crossings.")

    n_rays = data.num_rays
    if num_shards is None:
        num_shards = max(1, len(data.shard_names))
    num_shards = min(num_shards, max(1, n_rays))
    splits = np.linspace(0, n_rays, num_shards + 1, dtype=np.int64)

    root_manifest = {
        "anchor_sample": data.root_manifest.get("anchor_sample", 192),
        "artifact_type": ARTIFACT_TYPE,
        "center_native_column": data.root_manifest.get("center_native_column", 64),
        "center_transverse_sample": data.root_manifest.get("center_transverse_sample", 64),
        "coordinate_order": "zyx",
        "coordinate_space": data.root_manifest.get("coordinate_space", "reference zarr scale-0 voxels"),
        "edge_margin": data.root_manifest.get("edge_margin", 8),
        "edge_trim": data.root_manifest.get("edge_trim", 2),
        "format_version": FORMAT_VERSION,
        "num_crossings": int(data.num_crossings),
        "num_rays": int(n_rays),
        "shards": [],
    }

    for si in range(num_shards):
        r0, r1 = int(splits[si]), int(splits[si + 1])
        sname = f"shard_{si}"
        sdir = out / sname
        sdir.mkdir(parents=True, exist_ok=True)
        c0, c1 = int(data.offsets[r0]), int(data.offsets[r1])
        local_off = (data.offsets[r0 : r1 + 1] - c0).astype(np.int64)

        arrays_to_write = {
            "ray_origin_zyx": ("ray_origin_zyx.npy", np.ascontiguousarray(data.origin[r0:r1], dtype=np.float32)),
            "ray_step_zyx": ("ray_step_zyx.npy", np.ascontiguousarray(data.step[r0:r1], dtype=np.float32)),
            "seed_winding": ("seed_winding.npy", np.ascontiguousarray(data.seed_winding[r0:r1], dtype=np.int16)),
            "crossing_t": ("crossing_t.npy", np.ascontiguousarray(data.crossing_t[c0:c1], dtype=np.float32)),
            "crossing_level": ("crossing_level.npy", np.ascontiguousarray(data.crossing_level[c0:c1], dtype=np.int16)),
            "crossing_offsets": ("crossing_offsets.npy", np.ascontiguousarray(local_off, dtype=np.int64)),
        }
        arrays_meta = {}
        for k, (fn, arr) in arrays_to_write.items():
            p = sdir / fn
            np.save(p, arr, allow_pickle=False)
            arrays_meta[k] = {
                "file": fn,
                "shape": list(arr.shape),
                "dtype": np.dtype(arr.dtype).str,
                "bytes": int(p.stat().st_size),
                "sha256": sha256_file(p),
            }
        slens = np.diff(local_off)
        smanifest = {
            "arrays": arrays_meta,
            "crossings_per_ray": {
                "min": int(slens.min()) if len(slens) else 0,
                "max": int(slens.max()) if len(slens) else 0,
                "median": float(np.median(slens)) if len(slens) else 0.0,
            },
            "name": sname,
            "num_crossings": int(c1 - c0),
            "num_retained_rays": int(r1 - r0),
        }
        (sdir / "manifest.json").write_text(json.dumps(smanifest, indent=2) + "\n")
        root_manifest["shards"].append({
            "arrays": arrays_meta,
            "name": sname,
            "num_crossings": int(c1 - c0),
            "num_retained_rays": int(r1 - r0),
        })

    root_manifest["fingerprint"] = canonical_digest(root_manifest)
    (out / "manifest.json").write_text(json.dumps(root_manifest, indent=2) + "\n")
    return root_manifest


def load_umbilicus(path: str | Path, *, coordinate_scale: float = 1.0) -> Callable[[np.ndarray | float], np.ndarray]:
    data = json.loads(Path(path).read_text())
    pts = sorted(data["control_points"], key=lambda p: p["z"])
    zs = np.asarray([p["z"] for p in pts], dtype=np.float32) * coordinate_scale
    yxs = np.asarray([(p["y"], p["x"]) for p in pts], dtype=np.float32) * coordinate_scale
    return scipy.interpolate.interp1d(zs, yxs, axis=0, fill_value="extrapolate")


def load_point_collections(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


def export_point_collections(
    path: str | Path,
    collections: dict[str, dict[str, Any]],
) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "vc_pointcollections_json_version": "1",
        "collections": collections,
    }
    Path(path).write_text(json.dumps(payload, indent=2) + "\n")


def save_winding_field_npz(
    path: str | Path,
    *,
    w_tilde: np.ndarray,
    origin_zyx: np.ndarray,
    span_zyx: np.ndarray,
    s_theta: float,
    curl_defect: np.ndarray,
    residual_defect: np.ndarray,
    coarse_origin_zyx: np.ndarray,
    coarse_spacing: float,
    metadata: dict[str, Any],
) -> Path:
    """Save a WindingField volume and defect atlases to a compressed NPZ archive."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        w_tilde=np.asarray(w_tilde, dtype=np.float32),
        origin_zyx=np.asarray(origin_zyx, dtype=np.float64),
        span_zyx=np.asarray(span_zyx, dtype=np.float64),
        s_theta=np.asarray([float(s_theta)], dtype=np.float64),
        curl_defect=np.asarray(curl_defect, dtype=np.float32),
        residual_defect=np.asarray(residual_defect, dtype=np.float32),
        coarse_origin_zyx=np.asarray(coarse_origin_zyx, dtype=np.float64),
        coarse_spacing=np.asarray([float(coarse_spacing)], dtype=np.float64),
        metadata_json=np.asarray([json.dumps(metadata, sort_keys=True)]),
    )
    return out


def load_winding_field_npz(path: str | Path) -> dict[str, Any]:
    """Load raw WindingField arrays and metadata from a compressed NPZ archive."""
    with np.load(Path(path), allow_pickle=False) as zf:
        return {
            "w_tilde": np.asarray(zf["w_tilde"], dtype=np.float32),
            "origin_zyx": np.asarray(zf["origin_zyx"], dtype=np.float64),
            "span_zyx": np.asarray(zf["span_zyx"], dtype=np.float64),
            "s_theta": float(zf["s_theta"][0]),
            "curl_defect": np.asarray(zf["curl_defect"], dtype=np.float32),
            "residual_defect": np.asarray(zf["residual_defect"], dtype=np.float32),
            "coarse_origin_zyx": np.asarray(zf["coarse_origin_zyx"], dtype=np.float64),
            "coarse_spacing": float(zf["coarse_spacing"][0]),
            "metadata": json.loads(str(zf["metadata_json"][0])),
        }
