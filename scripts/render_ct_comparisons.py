"""Render baseline-vs-WindSync comparative CT cross-sections and unrolled papyrus strips.

Figure 1 (``--out-xy``) shows raw CT XY cross-sections at several Z values for both
checkpoints side by side (rows = checkpoints, columns = Z) with branch-cut-free integer
winding iso-contours, the umbilicus and nearby human same-sheet points overlaid, and
per-crop winding residual / jump statistics in the subplot titles.

Figure 2 (``--out-unwrap``) unrolls the papyrus sheet itself: it samples the CT volume
along the inverse spiral transform at identical ``(z, W, theta)`` windows for both
checkpoints, so continuous papyrus fibres and torn / sheet-jumped unwraps can be
compared directly.

The CT volume is read straight from an OME-Zarr multiscale directory or a raw chunked
``.zarray`` directory, with no reconstruction and no GPU requirement.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
from dataclasses import dataclass, replace
import gzip
import importlib
import json
from pathlib import Path
import sys
from typing import Any, Callable, Sequence
import zlib

import matplotlib
matplotlib.use("Agg")
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np
from contourpy import contour_generator
import torch

_SCRIPTS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPTS_DIR.parent
for _path in (_REPO_ROOT, _SCRIPTS_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from eval_spiral_checkpoint import _forward_points, _import_spiral_fitting  # noqa: E402
from vesuvius_windsync.io import load_point_collections, load_umbilicus  # noqa: E402

DEFAULT_PREFERRED_SCALES = ("2", "1", "0")
CONTOUR_COLOR = "#7dd3fc"
UMBILICUS_COLOR = "#fb7185"
GT_COLORS = ("#facc15", "#22d3ee", "#f472b6", "#a3e635", "#fb923c", "#c084fc")


# --------------------------------------------------------------------------------------
# Zarr volume reader
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ZarrArraySpec:
    """Resolved on-disk layout of one 3D CT array."""

    array_dir: Path
    shape: tuple[int, int, int]
    chunks: tuple[int, int, int]
    dtype: np.dtype
    dimension_separator: str
    compressor: dict[str, Any] | None


def _optional_module(*names: str) -> Any | None:
    for name in names:
        try:
            return importlib.import_module(name)
        except ImportError:
            continue
    return None


def resolve_zarr_array_dir(path: str | Path, *, preferred_scales: Sequence[str] = DEFAULT_PREFERRED_SCALES) -> Path:
    """Return the directory that holds ``.zarray`` for an OME-Zarr multiscale or array directory."""
    root = Path(path)
    if (root / ".zarray").is_file():
        return root
    if not root.is_dir():
        raise FileNotFoundError(f"no such zarr path: {root}")

    candidates: list[str] = [str(scale) for scale in preferred_scales]
    attrs_path = root / ".zattrs"
    if attrs_path.is_file():
        try:
            attrs = json.loads(attrs_path.read_text())
        except json.JSONDecodeError:
            attrs = {}
        for multiscale in attrs.get("multiscales", []) or []:
            for dataset in multiscale.get("datasets", []) or []:
                name = str(dataset.get("path", "")).strip()
                if name and name not in candidates:
                    candidates.append(name)

    for name in candidates:
        if (root / name / ".zarray").is_file():
            return root / name
    for child in sorted(p for p in root.iterdir() if p.is_dir()):
        if (child / ".zarray").is_file():
            return child
    raise FileNotFoundError(f"no .zarray found under {root} (looked in {candidates})")


def load_zarr_array_spec(array_dir: str | Path) -> ZarrArraySpec:
    """Parse and validate a v2 ``.zarray`` metadata document for a 3D volume."""
    directory = Path(array_dir)
    meta = json.loads((directory / ".zarray").read_text())
    shape = tuple(int(v) for v in meta["shape"])
    chunks = tuple(int(v) for v in meta["chunks"])
    if len(shape) != 3 or len(chunks) != 3:
        raise ValueError(f"expected a 3D array, got shape={shape} chunks={chunks}")
    if any(v <= 0 for v in shape) or any(v <= 0 for v in chunks):
        raise ValueError(f"invalid zarr shape={shape} chunks={chunks}")
    if str(meta.get("order", "C")).upper() != "C":
        raise ValueError(f"only C-order zarr arrays are supported, got order={meta.get('order')!r}")
    if meta.get("filters") is not None:
        raise NotImplementedError("zarr filters are not supported; compressor must be None or zlib/gzip/zstd/blosc")
    separator = str(meta.get("dimension_separator", "."))
    if separator not in (".", "/"):
        raise ValueError(f"unsupported dimension_separator {separator!r}")
    compressor = meta.get("compressor")
    if compressor is not None and not isinstance(compressor, dict):
        raise ValueError(f"unsupported compressor descriptor {compressor!r}")
    return ZarrArraySpec(
        array_dir=directory,
        shape=(shape[0], shape[1], shape[2]),
        chunks=(chunks[0], chunks[1], chunks[2]),
        dtype=np.dtype(meta["dtype"]),
        dimension_separator=separator,
        compressor=compressor,
    )


def _decompress_payload(payload: bytes, compressor: dict[str, Any] | None) -> bytes:
    """Decode one chunk payload; optional codecs are imported lazily."""
    if compressor is None:
        return payload
    codec = str(compressor.get("id", "")).lower()
    if codec == "zlib":
        return zlib.decompress(payload)
    if codec == "gzip":
        return gzip.decompress(payload)
    if codec in {"zstd", "zstandard"}:
        module = _optional_module("zstandard", "zstd")
        if module is None:
            raise RuntimeError("zstd-compressed chunks require the 'zstandard' package")
        decompressor = getattr(module, "ZstdDecompressor", None)
        return decompressor().decompress(payload) if decompressor is not None else module.decompress(payload)
    if codec in {"blosc", "blosc2"}:
        module = _optional_module("blosc2", "blosc")
        if module is None:
            raise RuntimeError("blosc-compressed chunks require the 'blosc2' or 'blosc' package")
        decoded = module.decompress(payload)
        return decoded.tobytes() if isinstance(decoded, np.ndarray) else decoded
    raise ValueError(f"unsupported zarr compressor id {codec!r}")


class ZarrVolumeSlabReader:
    """Dependency-light reader for one OME-Zarr / raw ``.zarray`` CT slab.

    Missing (HTTP-404-style empty) chunk files, and chunks outside the declared shape,
    read back as zeros, so a partially uploaded volume still renders.
    """

    def __init__(
        self,
        zarr_path: str | Path,
        *,
        preferred_scales: Sequence[str] = DEFAULT_PREFERRED_SCALES,
        max_cached_chunks: int = 256,
    ) -> None:
        self.spec = load_zarr_array_spec(resolve_zarr_array_dir(zarr_path, preferred_scales=preferred_scales))
        self._cache: OrderedDict[tuple[int, int, int], np.ndarray] = OrderedDict()
        self._max_cached_chunks = max(1, int(max_cached_chunks))

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.spec.shape

    @property
    def chunks(self) -> tuple[int, int, int]:
        return self.spec.chunks

    @property
    def array_dir(self) -> Path:
        return self.spec.array_dir

    def _chunk_shape_at(self, index: tuple[int, int, int]) -> tuple[int, int, int]:
        sides = [
            max(0, min(chunk, size - i * chunk))
            for chunk, size, i in zip(self.spec.chunks, self.spec.shape, index)
        ]
        return (int(sides[0]), int(sides[1]), int(sides[2]))

    def _chunk_key_candidates(self, index: tuple[int, int, int]) -> list[str]:
        separator = self.spec.dimension_separator
        keys = [separator.join(str(i) for i in index)]
        if any(size == 1 for size in self.spec.shape):
            # Some writers drop singleton dimensions from the chunk key entirely.
            trimmed = separator.join(str(i) for i, size in zip(index, self.spec.shape) if size != 1)
            if trimmed and trimmed != keys[0]:
                keys.append(trimmed)
        return keys

    def read_chunk(self, index: tuple[int, int, int]) -> np.ndarray:
        """Return one decoded chunk, cached LRU; missing or empty chunks read as zeros."""
        key = (int(index[0]), int(index[1]), int(index[2]))
        cached = self._cache.get(key)
        if cached is not None:
            self._cache.move_to_end(key)
            return cached
        shape = self._chunk_shape_at(key)
        chunk = self._load_chunk_payload(key, shape) if all(side > 0 for side in shape) else np.zeros(
            shape, dtype=self.spec.dtype
        )
        self._cache[key] = chunk
        while len(self._cache) > self._max_cached_chunks:
            self._cache.popitem(last=False)
        return chunk

    def _load_chunk_payload(self, key: tuple[int, int, int], shape: tuple[int, int, int]) -> np.ndarray:
        for name in self._chunk_key_candidates(key):
            try:
                payload = (self.spec.array_dir / name).read_bytes()
            except FileNotFoundError:
                continue
            except OSError:
                return np.zeros(shape, dtype=self.spec.dtype)
            if not payload:
                return np.zeros(shape, dtype=self.spec.dtype)
            raw = _decompress_payload(payload, self.spec.compressor)
            values = np.frombuffer(raw, dtype=self.spec.dtype)
            expected = int(np.prod(shape))
            if values.size < expected:
                # A truncated chunk (interrupted upload) fills the gap with zeros.
                padded = np.zeros(expected, dtype=self.spec.dtype)
                padded[: values.size] = values
                return np.array(padded.reshape(shape))
            return np.array(values[:expected].reshape(shape))
        return np.zeros(shape, dtype=self.spec.dtype)

    def _read_region(self, z0: int, z1: int, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
        out = np.zeros((max(0, z1 - z0), max(0, y1 - y0), max(0, x1 - x0)), dtype=self.spec.dtype)
        if out.size == 0:
            return out
        chunk_z, chunk_y, chunk_x = self.spec.chunks
        for iz in range(z0 // chunk_z, (z1 - 1) // chunk_z + 1):
            sz0, sz1 = max(z0, iz * chunk_z), min(z1, (iz + 1) * chunk_z)
            for iy in range(y0 // chunk_y, (y1 - 1) // chunk_y + 1):
                sy0, sy1 = max(y0, iy * chunk_y), min(y1, (iy + 1) * chunk_y)
                for ix in range(x0 // chunk_x, (x1 - 1) // chunk_x + 1):
                    sx0, sx1 = max(x0, ix * chunk_x), min(x1, (ix + 1) * chunk_x)
                    chunk = self.read_chunk((iz, iy, ix))
                    out[sz0 - z0 : sz1 - z0, sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = chunk[
                        sz0 - iz * chunk_z : sz1 - iz * chunk_z,
                        sy0 - iy * chunk_y : sy1 - iy * chunk_y,
                        sx0 - ix * chunk_x : sx1 - ix * chunk_x,
                    ]
        return out

    def read_slice_zyx(self, z: float, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
        """XY plane at the nearest integer ``z`` over ``[y0, y1) x [x0, x1)``.

        Windows that reach outside the volume are zero-padded; the result is always
        ``(y1 - y0, x1 - x0)`` float32.
        """
        zi = int(round(float(z)))
        depth, height, width = self.spec.shape
        if not 0 <= zi < depth:
            raise IndexError(f"z={zi} outside the CT slab [0, {depth})")
        cy0, cy1 = max(0, min(int(y0), height)), max(0, min(int(y1), height))
        cx0, cx1 = max(0, min(int(x0), width)), max(0, min(int(x1), width))
        out = np.zeros((max(0, int(y1) - int(y0)), max(0, int(x1) - int(x0))), dtype=np.float32)
        if out.size == 0 or cy1 <= cy0 or cx1 <= cx0:
            return out
        out[cy0 - int(y0) : cy1 - int(y0), cx0 - int(x0) : cx1 - int(x0)] = self._read_region(
            zi, zi + 1, cy0, cy1, cx0, cx1
        )[0]
        return out

    def _gather_voxels(self, indices: np.ndarray) -> np.ndarray:
        """Nearest-voxel gather for integer ``(N, 3)`` zyx indices, grouped per chunk."""
        idx = np.asarray(indices, dtype=np.int64)
        out = np.zeros((idx.shape[0],), dtype=np.float32)
        if idx.shape[0] == 0:
            return out
        chunk = np.asarray(self.spec.chunks, dtype=np.int64)
        cidx = idx // chunk
        c0 = cidx.min(axis=0)
        rel = cidx - c0
        sy = int(rel[:, 1].max()) + 1
        sx = int(rel[:, 2].max()) + 1
        flat_cid = (rel[:, 0] * sy + rel[:, 1]) * sx + rel[:, 2]
        order = np.argsort(flat_cid, kind="mergesort")
        sorted_cid = flat_cid[order]
        breaks = np.flatnonzero(sorted_cid[1:] != sorted_cid[:-1]) + 1
        starts = np.r_[0, breaks]
        ends = np.r_[breaks, len(sorted_cid)]
        for start, end in zip(starts, ends):
            selection = order[start:end]
            key = cidx[selection[0]]
            kz, ky, kx = int(key[0]), int(key[1]), int(key[2])
            values = self.read_chunk((kz, ky, kx))
            local = np.minimum(idx[selection] - key * chunk, np.asarray(values.shape, dtype=np.int64) - 1)
            out[selection] = values[local[:, 0], local[:, 1], local[:, 2]]
        return out

    def sample_trilinear(self, zyx: np.ndarray) -> np.ndarray:
        """Trilinearly sample the volume at float ``(N, 3)`` zyx coordinates.

        Coordinates more than half a voxel outside the volume sample as 0; a single
        ``(3,)`` coordinate returns a scalar array.
        """
        points = np.asarray(zyx, dtype=np.float64)
        single = points.ndim == 1
        points = np.atleast_2d(points)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError(f"expected (N, 3) zyx coordinates, got shape {points.shape}")
        if points.shape[0] == 0:
            return np.zeros((0,), dtype=np.float32)
        if not single and points.shape[0] > 262_144:
            out = np.empty((points.shape[0],), dtype=np.float32)
            for start in range(0, points.shape[0], 262_144):
                end = min(points.shape[0], start + 262_144)
                out[start:end] = self.sample_trilinear(points[start:end])
            return out

        shape = np.asarray(self.spec.shape, dtype=np.int64)
        upper = (shape - 1.0).astype(np.float64)
        finite = np.all(np.isfinite(points), axis=1)
        safe = np.where(finite[:, None], points, 0.0)
        inside = finite & np.all((safe >= -0.5) & (safe <= upper + 0.5), axis=1)
        clipped = np.clip(safe, 0.0, upper)
        base = np.maximum(np.minimum(np.floor(clipped).astype(np.int64), np.maximum(shape - 2, 0)), 0)
        frac = clipped - base

        accumulated = np.zeros(points.shape[0], dtype=np.float64)
        for dz in (0, 1):
            weight_z = frac[:, 0] if dz else 1.0 - frac[:, 0]
            for dy in (0, 1):
                weight_y = frac[:, 1] if dy else 1.0 - frac[:, 1]
                for dx in (0, 1):
                    weight_x = frac[:, 2] if dx else 1.0 - frac[:, 2]
                    values = self._gather_voxels(base + np.array([dz, dy, dx], dtype=np.int64))
                    accumulated += weight_z * weight_y * weight_x * values
        accumulated[~inside] = 0.0
        result = accumulated.astype(np.float32)
        return result[0] if single else result


# --------------------------------------------------------------------------------------
# Branch-cut-free integer winding contours
# --------------------------------------------------------------------------------------


def winding_phase_field(winding: np.ndarray) -> np.ndarray:
    """``sin(2 * pi * W)``: 1-periodic in ``W``, hence continuous across the branch cut."""
    return np.sin(2.0 * np.pi * np.asarray(winding, dtype=np.float64))


def integer_level_mask(winding: np.ndarray, *, tol: float = 1e-6) -> np.ndarray:
    """True where ``sin(2*pi*W) == 0`` and ``cos(2*pi*W) > 0``, i.e. on an integer winding level.

    ``sin(2*pi*W)`` vanishes at every half winding; only the ``cos > 0`` subset are the
    integer level sets the overlays want.
    """
    values = np.asarray(winding, dtype=np.float64)
    return (np.abs(winding_phase_field(values)) <= float(tol)) & (np.cos(2.0 * np.pi * values) > 0.0)


def sample_field_bilinear(field: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Bilinearly sample a 2D ``field[row, col]`` at float ``(xs, ys)`` pixel coordinates."""
    rows, cols = field.shape
    px = np.clip(np.asarray(xs, dtype=np.float64), 0.0, cols - 1.0)
    py = np.clip(np.asarray(ys, dtype=np.float64), 0.0, rows - 1.0)
    x0 = np.floor(px).astype(np.int64)
    y0 = np.floor(py).astype(np.int64)
    x1 = np.minimum(x0 + 1, cols - 1)
    y1 = np.minimum(y0 + 1, rows - 1)
    fx, fy = px - x0, py - y0
    return (
        field[y0, x0] * (1 - fx) * (1 - fy)
        + field[y0, x1] * fx * (1 - fy)
        + field[y1, x0] * (1 - fx) * fy
        + field[y1, x1] * fx * fy
    )


def extract_integer_winding_contours(
    winding: np.ndarray,
    *,
    level_range: tuple[int, int] | None = None,
    level_tol: float = 0.1,
    min_points: int = 3,
) -> dict[int, list[np.ndarray]]:
    """Integer winding iso-contours of a 2D winding field as ``{level: [(x, y), ...]}``.

    Contouring ``W`` directly interpolates across the spiral branch cut, where ``W``
    jumps by exactly one winding, so every level picks up a spurious radial tick at the
    cut. ``sin(2*pi*W)`` is continuous there, so the phase is contoured instead; its
    zeros are then classified with :func:`integer_level_mask` (at the equivalent ``sin``
    tolerance) to drop the half-winding zeros and to split polylines that run on into
    the next level across the cut into per-level arcs.

    Coordinates are grid-pixel ``(x=column, y=row)`` positions.
    """
    field = np.asarray(winding, dtype=np.float64)
    if field.ndim != 2:
        raise ValueError(f"expected a 2D winding field, got shape {field.shape}")
    if field.size == 0:
        return {}
    phase = np.where(np.isfinite(field), winding_phase_field(field), np.nan)
    sin_tol = float(np.sin(2.0 * np.pi * float(level_tol)))
    contours: dict[int, list[np.ndarray]] = {}
    for segment in contour_generator(z=phase).lines(0.0):
        if len(segment) < min_points:
            continue
        vertex_winding = sample_field_bilinear(field, segment[:, 0], segment[:, 1])
        on_level = integer_level_mask(vertex_winding, tol=sin_tol) & np.isfinite(vertex_winding)
        for coords, level in _split_level_runs(segment, vertex_winding, on_level, min_points=min_points):
            if level_range is not None and not level_range[0] <= level <= level_range[1]:
                continue
            contours.setdefault(level, []).append(coords)
    return contours


def _split_level_runs(
    segment: np.ndarray,
    vertex_winding: np.ndarray,
    on_level: np.ndarray,
    *,
    min_points: int,
) -> list[tuple[np.ndarray, int]]:
    """Split a phase contour into maximal runs lying on one integer winding level."""
    runs: list[tuple[np.ndarray, int]] = []
    current: list[tuple[float, float]] = []
    current_level: int | None = None
    for coords, winding_value, keep in zip(segment, vertex_winding, on_level):
        level = int(round(float(winding_value))) if keep else None
        if level != current_level:
            if current_level is not None and len(current) >= min_points:
                runs.append((np.asarray(current, dtype=np.float64), current_level))
            current, current_level = [], level
        if level is not None:
            current.append((float(coords[0]), float(coords[1])))
    if current_level is not None and len(current) >= min_points:
        runs.append((np.asarray(current, dtype=np.float64), current_level))
    return runs


# --------------------------------------------------------------------------------------
# Spiral checkpoint models
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SpiralSample:
    """Spiral-space coordinates of a batch of slice points."""

    spiral_zyx: np.ndarray
    theta: np.ndarray
    radius: np.ndarray
    shifted_radius: np.ndarray
    winding: np.ndarray


@dataclass(frozen=True)
class SpiralModel:
    """One loaded fit_spiral checkpoint plus its verified spiral convention."""

    label: str
    checkpoint: Path
    sf: dict[str, Any]
    transform: Any
    dr_per_winding: float
    z_begin: float
    z_end: float
    theta_yx_order: str


def spiral_quantities(model: SpiralModel, slice_zyx: np.ndarray, device: torch.device) -> SpiralSample:
    """Map slice-space ``zyx`` points to theta / radius / shifted radius / winding."""
    points = np.asarray(slice_zyx, dtype=np.float64).reshape(-1, 3)
    dr = torch.as_tensor(model.dr_per_winding, dtype=torch.float32, device=device)
    spiral = _forward_points(model.transform, points, device)
    theta, radius, shifted = model.sf["get_theta_and_radii"](spiral[..., 1:], dr)
    shifted_np = shifted.detach().double().cpu().numpy()
    return SpiralSample(
        spiral_zyx=spiral.detach().double().cpu().numpy(),
        theta=theta.detach().double().cpu().numpy(),
        radius=radius.detach().double().cpu().numpy(),
        shifted_radius=shifted_np,
        winding=shifted_np / float(model.dr_per_winding),
    )


def relative_yx_from_theta(theta: np.ndarray, radius: np.ndarray, *, order: str) -> np.ndarray:
    """Rebuild slice-space relative ``(y, x)`` from polar ``theta`` / ``radius``.

    ``sample_spiral.get_theta`` computes ``atan2(relative_yx[..., 0], relative_yx[..., 1])``,
    so the ``(y, x)`` pair is ``(sin(theta), cos(theta)) * radius``. ``get_winding_xy``
    returns that same pair as ``(cos, sin)`` and upstream callers flip it with
    ``get_winding_xy(...).flip(-1)``. ``order="cos_sin"`` is kept so the convention can be
    measured per checkpoint instead of assumed.
    """
    angle = np.asarray(theta, dtype=np.float64)
    length = np.asarray(radius, dtype=np.float64)
    if order == "sin_cos":
        return np.stack([np.sin(angle), np.cos(angle)], axis=-1) * length[..., None]
    if order == "cos_sin":
        return np.stack([np.cos(angle), np.sin(angle)], axis=-1) * length[..., None]
    raise ValueError(f"unknown theta/YX order {order!r}")


def verify_theta_order(
    model: SpiralModel,
    probe_zyx: np.ndarray,
    device: torch.device,
) -> tuple[str, dict[str, float]]:
    """Pick the theta/YX order whose ``transform.inv(transform(p))`` round trip reproduces ``p``.

    Both candidates are measured so clockwise and anticlockwise checkpoints (the ACW
    transform flips the slice x axis) work without a hard-coded assumption.
    """
    points = np.asarray(probe_zyx, dtype=np.float64).reshape(-1, 3)
    if points.shape[0] == 0:
        return "sin_cos", {"sin_cos": 0.0, "cos_sin": float("inf")}
    sample = spiral_quantities(model, points, device)
    errors: dict[str, float] = {}
    for order in ("sin_cos", "cos_sin"):
        spiral = np.concatenate(
            [sample.spiral_zyx[:, :1], relative_yx_from_theta(sample.theta, sample.radius, order=order)],
            axis=-1,
        )
        restored = _forward_points(model.transform.inv, spiral, device).detach().double().cpu().numpy()
        errors[order] = float(np.median(np.linalg.norm(restored - points, axis=1)))
    return min(errors, key=errors.__getitem__), errors


def load_spiral_model(
    sf: dict[str, Any],
    checkpoint: str | Path,
    *,
    label: str,
    umbilicus_path: str | Path,
    device: torch.device,
) -> SpiralModel:
    """Load one checkpoint through the shared ``eval_spiral_checkpoint`` helpers."""
    ckpt = sf["load_checkpoint_cpu"](str(checkpoint))
    cfg = dict(ckpt["cfg"])
    cfg["model_num_flow_integration_steps"] = max(24, int(cfg.get("model_num_flow_integration_steps", 3)))
    model = sf["_build_model"](ckpt, cfg, Path(umbilicus_path), device)
    return SpiralModel(
        label=label,
        checkpoint=Path(checkpoint),
        sf=sf,
        transform=model.get_slice_to_spiral_transform(),
        dr_per_winding=float(model.get_dr_per_winding().detach().cpu().item()),
        z_begin=float(ckpt["z_begin"]),
        z_end=float(ckpt["z_end"]),
        theta_yx_order="sin_cos",
    )


def build_spiral_grid(
    z_values: np.ndarray,
    theta_values: np.ndarray,
    winding: float,
    dr_per_winding: float,
    *,
    theta_yx_order: str = "sin_cos",
) -> np.ndarray:
    """``(n_z * n_theta, 3)`` spiral-space points at fixed winding over a (z, theta) window."""
    depths = np.asarray(z_values, dtype=np.float64).reshape(-1, 1)
    thetas = np.asarray(theta_values, dtype=np.float64).reshape(1, -1)
    grid_shape = (depths.shape[0], thetas.shape[1])
    theta_grid = np.broadcast_to(thetas, grid_shape)
    radius = np.clip((float(winding) + theta_grid / (2.0 * np.pi)) * float(dr_per_winding), 0.0, None)
    relative_yx = relative_yx_from_theta(theta_grid, radius, order=theta_yx_order)
    z_plane = np.broadcast_to(depths, grid_shape)
    return np.stack([z_plane, relative_yx[..., 0], relative_yx[..., 1]], axis=-1).reshape(-1, 3)


def spiral_points_to_slice(model: SpiralModel, spiral_zyx: np.ndarray, device: torch.device) -> np.ndarray:
    """Invert the slice-to-spiral transform: spiral ``(z, y, x)`` back to volume ``zyx``."""
    spiral = np.asarray(spiral_zyx, dtype=np.float64).reshape(-1, 3)
    return _forward_points(model.transform.inv, spiral, device).detach().double().cpu().numpy()


# --------------------------------------------------------------------------------------
# Ground truth
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class GroundTruthPoint:
    """One human winding annotation in volume ``zyx``."""

    zyx: tuple[float, float, float]
    winding: float
    collection: str


def _iter_point_payloads(path: Path) -> list[dict[str, Any]]:
    if path.is_dir():
        payloads = [load_point_collections(child) for child in sorted(path.glob("*.json"))]
        if not payloads:
            raise FileNotFoundError(f"no JSON files under {path}")
        return payloads
    return [load_point_collections(path)]


def load_ground_truth_points(path: str | Path) -> list[GroundTruthPoint]:
    """Load VC3D ``PointCollections`` or hand-traced ``line_points`` JSON as winding points."""
    points: list[GroundTruthPoint] = []
    for idx, payload in enumerate(_iter_point_payloads(Path(path))):
        collections = payload.get("collections", {}) if isinstance(payload, dict) else {}
        if collections:
            for name, collection in collections.items():
                entries = collection.get("points", {}) if isinstance(collection, dict) else {}
                if not isinstance(entries, dict):
                    continue
                is_same_sheet = bool(entries) and all(
                    isinstance(entry, dict) and entry.get("wind_a") is None and entry.get("winding") is None
                    for entry in entries.values()
                )
                for key, entry in entries.items():
                    if not isinstance(entry, dict):
                        continue
                    coordinate = entry.get("p")
                    if coordinate is None or len(coordinate) != 3:
                        continue
                    raw_w = entry.get("wind_a")
                    if raw_w is None:
                        raw_w = entry.get("winding")
                    if raw_w is None:
                        winding = 0.0 if is_same_sheet else float("nan")
                    else:
                        winding = float(raw_w)
                    x, y, z = (float(value) for value in coordinate)
                    points.append(
                        GroundTruthPoint(zyx=(z, y, x), winding=winding, collection=str(name) or str(key))
                    )
        elif isinstance(payload, dict) and payload.get("line_points"):
            cname = str(payload.get("name") or payload.get("id") or f"line_{idx}")
            for pt in payload["line_points"][::20]:
                coord = pt.get("position") if isinstance(pt, dict) else pt
                if coord is None or len(coord) != 3:
                    continue
                # Frozen slice lines are L0 (2.4 um) points; the CT slab is L2 (9.6 um).
                x, y, z = (float(v) * 0.25 for v in coord)
                points.append(GroundTruthPoint(zyx=(z, y, x), winding=0.0, collection=cname))
    return points


def nearby_ground_truth(
    points: Sequence[GroundTruthPoint],
    *,
    z: float,
    z_tol: float,
    bounds: tuple[float, float, float, float],
) -> list[GroundTruthPoint]:
    """Keep annotations within ``z_tol`` of ``z`` and inside the ``(y0, y1, x0, x1)`` crop."""
    y0, y1, x0, x1 = bounds
    return [
        point
        for point in points
        if abs(point.zyx[0] - z) <= z_tol and y0 <= point.zyx[1] <= y1 and x0 <= point.zyx[2] <= x1
    ]


def collection_pairs(points: Sequence[GroundTruthPoint]) -> list[tuple[int, int]]:
    """Index pairs ``(i, j)`` of points that belong to the same collection."""
    by_collection: dict[str, list[int]] = {}
    for index, point in enumerate(points):
        by_collection.setdefault(point.collection, []).append(index)
    return [
        (i, j)
        for members in by_collection.values()
        for position, i in enumerate(members)
        for j in members[position + 1 :]
    ]


# --------------------------------------------------------------------------------------
# Crop statistics
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class CropWindingStats:
    """Per-crop winding agreement and smoothness diagnostics."""

    pairs: int
    cut_pairs: int
    median_abs_residual: float
    jump_fraction: float

    def title(self) -> str:
        residual = f"{self.median_abs_residual:.3f}" if self.pairs else "n/a"
        return f"W res {residual} (n={self.pairs}, cut={self.cut_pairs}) | jumps {self.jump_fraction:.2%}"


def winding_jump_fraction(winding: np.ndarray, *, threshold: float = 0.5) -> float:
    """Fraction of 4-neighbour winding pairs that jump by at least ``threshold`` windings."""
    field = np.asarray(winding, dtype=np.float64)
    if field.ndim != 2 or min(field.shape) < 2:
        return 0.0
    deltas = [np.abs(np.diff(field, axis=axis)).reshape(-1) for axis in (0, 1)]
    flat = np.concatenate(deltas)
    finite = flat[np.isfinite(flat)]
    if finite.size == 0:
        return 0.0
    return float(np.mean(finite >= float(threshold)))


def relative_pair_residuals(
    theta_first: np.ndarray,
    theta_second: np.ndarray,
    winding_first: np.ndarray,
    winding_second: np.ndarray,
    gt_delta_winding: np.ndarray,
) -> tuple[np.ndarray, int]:
    """``|predicted - human|`` relative winding for same-collection pairs.

    Pairs whose theta straddles the model branch cut (``|dtheta| > pi``) are excluded
    because ``W`` itself jumps by one winding there; the excluded count is returned so
    the bias is visible in the crop title instead of silently entering the residual.
    """
    delta_winding = np.asarray(winding_second, dtype=np.float64) - np.asarray(winding_first, dtype=np.float64)
    delta_theta = np.asarray(theta_second, dtype=np.float64) - np.asarray(theta_first, dtype=np.float64)
    gt_delta = np.asarray(gt_delta_winding, dtype=np.float64)
    straddles_cut = np.abs(delta_theta) > np.pi
    usable = np.isfinite(delta_winding) & np.isfinite(gt_delta) & ~straddles_cut
    return np.abs(delta_winding[usable] - gt_delta[usable]), int(np.sum(straddles_cut))


def crop_winding_stats(
    model: SpiralModel,
    *,
    winding_grid: np.ndarray,
    points: Sequence[GroundTruthPoint],
    device: torch.device,
) -> CropWindingStats:
    """Residual and jump diagnostics for one XY crop."""
    jump_fraction = winding_jump_fraction(winding_grid)
    pairs = collection_pairs(points) if len(points) >= 2 else []
    if not pairs:
        return CropWindingStats(pairs=0, cut_pairs=0, median_abs_residual=0.0, jump_fraction=jump_fraction)
    sample = spiral_quantities(model, np.asarray([point.zyx for point in points], dtype=np.float64), device)
    first = np.asarray([i for i, _ in pairs], dtype=np.int64)
    second = np.asarray([j for _, j in pairs], dtype=np.int64)
    gt_delta = np.asarray([points[j].winding - points[i].winding for i, j in pairs], dtype=np.float64)
    residuals, cut_pairs = relative_pair_residuals(
        sample.theta[first], sample.theta[second], sample.winding[first], sample.winding[second], gt_delta
    )
    return CropWindingStats(
        pairs=int(residuals.size),
        cut_pairs=cut_pairs,
        median_abs_residual=float(np.median(residuals)) if residuals.size else 0.0,
        jump_fraction=jump_fraction,
    )


# --------------------------------------------------------------------------------------
# Shared rendering helpers
# --------------------------------------------------------------------------------------


def stretch_contrast(image: np.ndarray, *, low: float = 1.0, high: float = 99.5) -> np.ndarray:
    """Percentile-stretch an image into ``[0, 1]`` for ``imshow``."""
    values = np.asarray(image, dtype=np.float64)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return np.zeros_like(values)
    vmin, vmax = np.percentile(finite, [low, high])
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
        vmax = vmin + 1.0
    return np.clip((values - vmin) / (vmax - vmin), 0.0, 1.0)


def umbilicus_yx(umbilicus: Callable[[np.ndarray], np.ndarray], z: float) -> tuple[float, float]:
    """Umbilicus ``(y, x)`` at one ``z`` from the shared interpolator."""
    centre = np.asarray(umbilicus(np.asarray([float(z)], dtype=np.float64)), dtype=np.float64)
    return float(np.reshape(centre, (2,))[0]), float(np.reshape(centre, (2,))[1])


def crop_centre_yx(
    umbilicus: Callable[[np.ndarray], np.ndarray],
    *,
    z: float,
    z_tol: float,
    points: Sequence[GroundTruthPoint],
) -> tuple[float, float]:
    """Umbilicus position, averaged with the centroid of any nearby human sheet points."""
    base = umbilicus_yx(umbilicus, z)
    nearby = [point for point in points if abs(point.zyx[0] - z) <= z_tol and np.isfinite(point.winding)]
    if not nearby:
        return base
    centroid = np.mean([[point.zyx[1], point.zyx[2]] for point in nearby], axis=0)
    return 0.5 * (base[0] + float(centroid[0])), 0.5 * (base[1] + float(centroid[1]))


def crop_bounds(centre: tuple[float, float], radius: int, shape: tuple[int, int, int]) -> tuple[int, int, int, int]:
    """Integer ``(y0, y1, x0, x1)`` crop around ``centre``, clipped to the volume."""
    centre_y, centre_x = centre
    height, width = int(shape[1]), int(shape[2])
    y0 = int(np.clip(round(centre_y - radius), 0, max(height - 1, 0)))
    x0 = int(np.clip(round(centre_x - radius), 0, max(width - 1, 0)))
    y1 = int(np.clip(max(round(centre_y + radius), y0 + 1), y0 + 1, max(height, 1)))
    x1 = int(np.clip(max(round(centre_x + radius), x0 + 1), x0 + 1, max(width, 1)))
    return y0, y1, x0, x1


def plot_winding_contours(
    ax: plt.Axes,
    contours: dict[int, list[np.ndarray]],
    *,
    x_origin: float,
    y_origin: float,
    stride: int,
) -> int:
    """Draw grid-space contour polylines in volume pixel coordinates; returns the arc count."""
    drawn = 0
    for _level, segments in sorted(contours.items()):
        for segment in segments:
            ax.plot(
                x_origin + segment[:, 0] * stride,
                y_origin + segment[:, 1] * stride,
                color=CONTOUR_COLOR,
                linewidth=0.55,
                alpha=0.92,
                zorder=4,
            )
            drawn += 1
    return drawn


def plot_ground_truth(ax: plt.Axes, points: Sequence[GroundTruthPoint]) -> None:
    """Draw nearby human points, joining points of the same collection (same sheet)."""
    for slot, name in enumerate(sorted({point.collection for point in points})):
        members = [point for point in points if point.collection == name]
        colour = GT_COLORS[slot % len(GT_COLORS)]
        xs = [point.zyx[2] for point in members]
        ys = [point.zyx[1] for point in members]
        if len(members) >= 2:
            ax.plot(xs, ys, color=colour, linewidth=0.8, alpha=0.65, zorder=5)
        ax.scatter(xs, ys, s=22, marker="o", facecolor=colour, edgecolor="white", linewidth=0.5, zorder=6)


# --------------------------------------------------------------------------------------
# Figure 1: XY cross-sections
# --------------------------------------------------------------------------------------


def render_xy_figure(
    *,
    models: Sequence[SpiralModel],
    reader: ZarrVolumeSlabReader,
    umbilicus: Callable[[np.ndarray], np.ndarray],
    z_slices: Sequence[float],
    gt_points: Sequence[GroundTruthPoint],
    crop_radius: int,
    field_stride: int,
    gt_z_tol: float,
    out_path: Path,
    dpi: int,
    device: torch.device,
) -> Path:
    """Render the paired XY CT cross-section figure (rows = checkpoints, columns = Z)."""
    columns = [float(z) for z in z_slices]
    if not models:
        raise ValueError("render_xy_figure needs at least one checkpoint")
    if not columns:
        raise ValueError("render_xy_figure needs at least one Z slice")
    stride = max(1, int(field_stride))
    fig, axes = plt.subplots(
        len(models),
        len(columns),
        figsize=(4.4 * len(columns), 5.35 * len(models) + 0.55),
        dpi=dpi,
        squeeze=False,
    )
    fig.patch.set_facecolor("white")

    for col, z in enumerate(columns):
        z_index = int(round(z))
        if not 0 <= z_index < reader.shape[0]:
            raise IndexError(f"z={z_index} outside the CT slab [0, {reader.shape[0]})")
        centre = crop_centre_yx(umbilicus, z=z, z_tol=gt_z_tol, points=gt_points)
        y0, y1, x0, x1 = crop_bounds(centre, crop_radius, reader.shape)
        displayed = stretch_contrast(reader.read_slice_zyx(z_index, y0, y1, x0, x1))
        ys = np.arange(y0, y1, stride)
        xs = np.arange(x0, x1, stride)
        grid_y, grid_x = np.meshgrid(ys, xs, indexing="ij")
        crop_points = np.stack(
            [
                np.full(grid_y.size, float(z_index)),
                grid_y.reshape(-1).astype(np.float64),
                grid_x.reshape(-1).astype(np.float64),
            ],
            axis=-1,
        )
        nearby = nearby_ground_truth(gt_points, z=z, z_tol=gt_z_tol, bounds=(y0, y1, x0, x1))

        for row, model in enumerate(models):
            ax = axes[row][col]
            winding_grid = spiral_quantities(model, crop_points, device).winding.reshape(grid_y.shape)
            contours = extract_integer_winding_contours(winding_grid)
            stats = crop_winding_stats(model, winding_grid=winding_grid, points=nearby, device=device)

            ax.imshow(
                displayed,
                cmap="gray",
                origin="upper",
                extent=(x0, x1, y1, y0),
                vmin=0.0,
                vmax=1.0,
                interpolation="nearest",
                zorder=1,
            )
            arcs = plot_winding_contours(ax, contours, x_origin=float(xs[0]), y_origin=float(ys[0]), stride=stride)
            if nearby:
                plot_ground_truth(ax, nearby)
            centre_y, centre_x = centre
            ax.plot(
                centre_x,
                centre_y,
                marker="*",
                markersize=12,
                color=UMBILICUS_COLOR,
                markeredgecolor="white",
                markeredgewidth=0.5,
                zorder=7,
            )
            ax.set_xlim(x0, x1)
            ax.set_ylim(y1, y0)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(
                f"{model.label}  z={z_index}\n{stats.title()} | levels {len(contours)} ({arcs} arcs)",
                fontsize=7.6,
                pad=4,
            )
            for spine in ax.spines.values():
                spine.set_color("#334155")
                spine.set_linewidth(0.6)

    legend_handles = [
        Line2D([0], [0], color=CONTOUR_COLOR, linewidth=1.4, label="Predicted integer W iso-contours"),
        Line2D(
            [0],
            [0],
            marker="*",
            color="none",
            markerfacecolor=UMBILICUS_COLOR,
            markeredgecolor="white",
            markeredgewidth=0.6,
            markersize=10,
            label="Umbilicus",
        ),
    ]
    if gt_points:
        legend_handles.append(
            Line2D(
                [0],
                [0],
                marker="o",
                color=GT_COLORS[0],
                linewidth=1.1,
                markerfacecolor=GT_COLORS[0],
                markeredgecolor="white",
                markeredgewidth=0.5,
                markersize=6,
                label="Human same-sheet chains (color = sheet)",
            )
        )
    fig.suptitle(
        "XY CT cross-sections: branch-cut-free integer winding iso-contours, umbilicus, and human same-sheet points",
        fontsize=11.0,
        fontweight="bold",
        y=0.982,
    )
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        ncol=len(legend_handles),
        frameon=True,
        framealpha=0.92,
        fontsize=8.8,
        bbox_to_anchor=(0.5, 0.946),
    )
    fig.tight_layout(rect=(0.005, 0.01, 0.995, 0.902), h_pad=2.5, w_pad=0.6)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path


# --------------------------------------------------------------------------------------
# Figure 2: unrolled papyrus strips
# --------------------------------------------------------------------------------------


def strip_z_window(reader: ZarrVolumeSlabReader, *, z_centre: float, half_z: float) -> np.ndarray:
    """Integer slice indices in ``[z_centre - half_z, z_centre + half_z]``, clamped to the CT.

    The window depends only on the CT depth, so both checkpoints are sampled over exactly
    the same slices even when their fitted ``z`` ranges differ.
    """
    depth = int(reader.shape[0])
    if depth <= 0:
        return np.empty((0,), dtype=np.float64)
    centre = float(np.clip(float(z_centre), 0.0, float(depth - 1)))
    low = max(0.0, centre - float(half_z))
    high = min(float(depth - 1), centre + float(half_z))
    if high - low < 2.0:
        low = max(0.0, centre - 1.0)
        high = min(float(depth - 1), centre + 1.0)
    return np.arange(low, high + 1e-9, 1.0)


def sample_unrolled_strip(
    reader: ZarrVolumeSlabReader,
    model: SpiralModel,
    *,
    z_values: np.ndarray,
    theta_values: np.ndarray,
    winding: float,
    device: torch.device,
) -> np.ndarray:
    """Sample the CT along the spiral inverse at ``(z, W, theta)``, returning ``(n_z, n_theta)``."""
    spiral = build_spiral_grid(
        z_values,
        theta_values,
        winding,
        model.dr_per_winding,
        theta_yx_order=model.theta_yx_order,
    )
    return reader.sample_trilinear(spiral_points_to_slice(model, spiral, device)).reshape(
        len(z_values), len(theta_values)
    )


def _strip_rows(model: SpiralModel, reader: ZarrVolumeSlabReader, z_centre: float) -> np.ndarray:
    rows = [float(z_centre) - 4.0, float(z_centre), float(z_centre) + 4.0]
    return np.clip(np.asarray(rows), 0.0, float(reader.shape[0] - 1))


def auto_theta_centre(
    reader: ZarrVolumeSlabReader,
    model: SpiralModel,
    *,
    z_centre: float,
    winding: float,
    device: torch.device,
    samples: int = 96,
    window_width: float = float(np.pi),
) -> float:
    """Centre of the brightest void-free angular window around a full turn."""
    theta = np.linspace(0.0, 2.0 * np.pi, samples, endpoint=False)
    strip = sample_unrolled_strip(
        reader, model, z_values=_strip_rows(model, reader, z_centre), theta_values=theta, winding=winding, device=device
    )
    profile = np.nan_to_num(strip.mean(axis=0))
    if float(profile.max()) <= 0.0:
        return 0.0
    win = max(3, min(samples, int(round(samples * float(window_width) / (2.0 * np.pi)))))
    best_idx = 0
    best_score = -np.inf
    for idx in range(samples):
        cols = [(idx + k) % samples for k in range(win)]
        sub = strip[:, cols]
        score = float(np.mean(sub) + 0.35 * np.percentile(sub, 15.0))
        if score > best_score:
            best_score = score
            best_idx = idx
    centre = float(theta[best_idx]) + 0.5 * float(window_width)
    return float(np.arctan2(np.sin(centre), np.cos(centre)))


def auto_winding(
    reader: ZarrVolumeSlabReader,
    model: SpiralModel,
    *,
    z_centre: float,
    device: torch.device,
    candidates: Sequence[float],
) -> float:
    """Pick the winding whose unrolled strip is brightest, i.e. the sheet that is present."""
    theta = np.linspace(0.0, np.pi, 48, endpoint=False)
    rows = _strip_rows(model, reader, z_centre)
    best, best_score = float(candidates[0]), -np.inf
    for winding in candidates:
        strip = sample_unrolled_strip(
            reader, model, z_values=rows, theta_values=theta, winding=float(winding), device=device
        )
        score = float(np.mean(strip))
        if np.isfinite(score) and score > best_score:
            best, best_score = float(winding), score
    return best


def render_unwrap_figure(
    *,
    models: Sequence[SpiralModel],
    reader: ZarrVolumeSlabReader,
    z_centres: Sequence[float],
    out_path: Path,
    dpi: int,
    device: torch.device,
    uwindings: Sequence[float] | None,
    theta_centre: float | None,
    theta_window: float,
    theta_samples: int,
    half_z: float,
    z_samples: int,
    winding_search: int = 40,
    reference_index: int = 0,
) -> Path:
    """Render the unrolled papyrus strip comparison (rows = checkpoint x winding, columns = Z).

    The ``(z, W, theta)`` window of each column is chosen once with the reference
    checkpoint and reused for every checkpoint, so the panels show the same
    sheet rather than independently auto-selected windows.
    """
    centres = [float(z) for z in z_centres]
    if not models:
        raise ValueError("render_unwrap_figure needs at least one checkpoint")
    if not centres:
        raise ValueError("render_unwrap_figure needs at least one Z centre")
    reference = models[int(np.clip(reference_index, 0, len(models) - 1))]
    n_windings = max(1, len(uwindings) if uwindings else 1)
    fig, axes = plt.subplots(
        len(models) * n_windings,
        len(centres),
        figsize=(5.6 * len(centres), 2.3 * len(models) * n_windings),
        dpi=dpi,
        squeeze=False,
    )
    fig.patch.set_facecolor("white")

    for col, z_centre in enumerate(centres):
        z_values = strip_z_window(reader, z_centre=z_centre, half_z=half_z)
        if z_values.size > z_samples > 0:
            z_values = np.linspace(float(z_values[0]), float(z_values[-1]), int(z_samples))
        chosen = list(uwindings) if uwindings else [
            auto_winding(
                reader,
                reference,
                z_centre=z_centre,
                device=device,
                candidates=np.arange(0.0, float(winding_search), 1.0),
            )
        ]
        for slot, winding in enumerate(chosen):
            centre = (
                float(theta_centre)
                if theta_centre is not None
                else auto_theta_centre(
                    reader,
                    reference,
                    z_centre=z_centre,
                    winding=float(winding),
                    device=device,
                    window_width=float(theta_window),
                )
            )
            theta_values = np.linspace(
                centre - 0.5 * float(theta_window), centre + 0.5 * float(theta_window), max(2, int(theta_samples))
            )
            for index, model in enumerate(models):
                strip = sample_unrolled_strip(
                    reader,
                    model,
                    z_values=z_values,
                    theta_values=theta_values,
                    winding=float(winding),
                    device=device,
                )
                ax = axes[index * n_windings + slot][col]
                ax.imshow(
                    stretch_contrast(strip),
                    cmap="gray",
                    origin="lower",
                    aspect="auto",
                    extent=(float(theta_values[0]), float(theta_values[-1]), float(z_values[0]), float(z_values[-1])),
                    vmin=0.0,
                    vmax=1.0,
                    interpolation="nearest",
                )
                ax.set_title(
                    f"{model.label}  z={z_centre:.0f}  W={float(winding):.2f}"
                    f"\ntheta [{float(theta_values[0]):.2f}, {float(theta_values[-1]):.2f}] rad"
                    f" | mean I {float(np.mean(strip)):.1f}",
                    fontsize=7.6,
                    pad=4,
                )
                ax.set_ylabel("z (slice index)", fontsize=8.0)
                ax.set_xlabel("theta (rad)", fontsize=8.0)
                ax.tick_params(labelsize=7.0)
                for spine in ax.spines.values():
                    spine.set_color("#334155")
                    spine.set_linewidth(0.6)

    fig.suptitle(
        "Unrolled papyrus strips sampled along the spiral inverse at identical (z, W, theta) windows",
        fontsize=11.0,
        fontweight="bold",
        y=0.998,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.975))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------


def parse_float_list(values: Sequence[str]) -> list[float]:
    """Parse ``"100,200"`` / ``["100", "200"]`` style argument lists."""
    parsed: list[float] = []
    for value in values:
        for part in str(value).split(","):
            if part.strip():
                parsed.append(float(part))
    return parsed


def resolve_device(spec: str) -> torch.device:
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(spec)


def _dpi_type(value: str) -> int:
    """High-DPI comparative figures are pinned to the 250-300 dpi range."""
    dpi = int(value)
    if not 250 <= dpi <= 300:
        raise argparse.ArgumentTypeError(f"DPI must be between 250 and 300, got {dpi}")
    return dpi


def spiral_probe_points(
    umbilicus: Callable[[np.ndarray], np.ndarray],
    z_values: Sequence[float],
    *,
    radius: float = 256.0,
) -> np.ndarray:
    """Ring of probe points around the umbilicus, used to verify the theta convention."""
    angles = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
    probes: list[list[float]] = []
    for z in z_values:
        centre_y, centre_x = umbilicus_yx(umbilicus, z)
        for angle in angles:
            probes.append([float(z), centre_y + radius * np.sin(angle), centre_x + radius * np.cos(angle)])
    return np.asarray(probes, dtype=np.float64)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render baseline-vs-WindSync CT XY cross-sections and unrolled papyrus strips.",
    )
    parser.add_argument("--baseline-ckpt", required=True, help="Baseline fit_spiral checkpoint.")
    parser.add_argument("--windsync-ckpt", required=True, help="WindSync-supervised fit_spiral checkpoint.")
    parser.add_argument("--baseline-label", default="Baseline")
    parser.add_argument("--windsync-label", default="WindSync")
    parser.add_argument("--umbilicus", required=True, help="umbilicus.json shared by both checkpoints.")
    parser.add_argument("--spiral-fitting-dir", required=True, help="Path to ScrollPrize/villa/spiral-fitting.")
    parser.add_argument("--ct-zarr", required=True, help="OME-Zarr multiscale directory or a .zarray directory.")
    parser.add_argument("--out-xy", required=True, help="Output path for the XY cross-section figure.")
    parser.add_argument("--out-unwrap", required=True, help="Output path for the unrolled strip figure.")
    parser.add_argument("--z-slices", required=True, nargs="+", help="Comma or space separated Z values.")
    parser.add_argument("--gt-json", default="", help="relative_windings.json or a directory of PointCollections JSON.")
    parser.add_argument("--gt-z-tol", type=float, default=12.0, help="Z tolerance (slices) for nearby human points.")
    parser.add_argument("--crop-radius", type=int, default=650, help="Half-width of each XY crop around the umbilicus.")
    parser.add_argument("--field-stride", type=int, default=4, help="Stride of the winding-field grid inside a crop.")
    parser.add_argument("--dpi", type=_dpi_type, default=280, help="Figure DPI (250-300 recommended).")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--unwrap-windings", default="", help="Comma separated windings to unroll (default: auto).")
    parser.add_argument("--unwrap-theta-centre", type=float, default=None, help="Theta window centre in rad (default: auto).")
    parser.add_argument("--unwrap-theta-window", type=float, default=float(np.pi), help="Width of the theta window in rad.")
    parser.add_argument("--unwrap-theta-samples", type=int, default=720)
    parser.add_argument("--unwrap-half-z", type=float, default=16.0, help="Half-height of the Z window in slices.")
    parser.add_argument("--unwrap-z-samples", type=int, default=48)
    parser.add_argument(
        "--unwrap-reference",
        choices=("baseline", "windsync"),
        default="baseline",
        help="Checkpoint used for automatic unwrap (W, theta) window selection.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    device = resolve_device(args.device)
    umbilicus = load_umbilicus(Path(args.umbilicus))
    reader = ZarrVolumeSlabReader(args.ct_zarr)
    z_slices = parse_float_list(args.z_slices)
    if not z_slices:
        raise SystemExit("--z-slices must contain at least one Z value")
    gt_points: list[GroundTruthPoint] = []
    if args.gt_json:
        for gt_entry in str(args.gt_json).split(","):
            if gt_entry.strip():
                gt_points.extend(load_ground_truth_points(Path(gt_entry.strip())))

    sf = _import_spiral_fitting(Path(args.spiral_fitting_dir))
    probes = spiral_probe_points(umbilicus, z_slices[:2] or [0.0])
    models: list[SpiralModel] = []
    for label, checkpoint in (
        (args.baseline_label, args.baseline_ckpt),
        (args.windsync_label, args.windsync_ckpt),
    ):
        loaded = load_spiral_model(sf, checkpoint, label=label, umbilicus_path=Path(args.umbilicus), device=device)
        order, errors = verify_theta_order(loaded, probes, device)
        models.append(replace(loaded, theta_yx_order=order))
        print(
            f"[render] {label}: dr={loaded.dr_per_winding:.3f} "
            f"z=[{loaded.z_begin:.0f}, {loaded.z_end:.0f}) theta/YX order={order} "
            f"(round-trip median error sin_cos={errors['sin_cos']:.3e} cos_sin={errors['cos_sin']:.3e})"
        )

    render_xy_figure(
        models=models,
        reader=reader,
        umbilicus=umbilicus,
        z_slices=z_slices,
        gt_points=gt_points,
        crop_radius=args.crop_radius,
        field_stride=args.field_stride,
        gt_z_tol=args.gt_z_tol,
        out_path=Path(args.out_xy),
        dpi=args.dpi,
        device=device,
    )
    render_unwrap_figure(
        models=models,
        reader=reader,
        z_centres=z_slices,
        out_path=Path(args.out_unwrap),
        dpi=args.dpi,
        device=device,
        uwindings=parse_float_list([args.unwrap_windings]) if args.unwrap_windings else None,
        theta_centre=args.unwrap_theta_centre,
        theta_window=args.unwrap_theta_window,
        theta_samples=args.unwrap_theta_samples,
        half_z=args.unwrap_half_z,
        z_samples=args.unwrap_z_samples,
        reference_index=1 if args.unwrap_reference == "windsync" else 0,
    )
    print(f"[render] wrote {args.out_xy} and {args.out_unwrap}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
