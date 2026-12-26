"""VC3D-streamable sparse OME-Zarr v2 pyramid exporter for WindingField volumes."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from itertools import chain, product
import json
import math
from pathlib import Path
import shutil
from typing import Any, Callable, Sequence
import zlib

import numpy as np
import torch
import torch.nn.functional as F

from vesuvius_windsync.field import WindingField

try:
    import numcodecs  # type: ignore
except ImportError:  # pragma: no cover - optional at runtime, covered via zlib fallback
    numcodecs = None  # type: ignore

LEVELS = 6
DEFAULT_CHUNK = 128


def ome_multiscales(
    *,
    name: str = "winding_field",
    levels: int = LEVELS - 1,
    factors: Sequence[int] = (2, 2, 2),
    scale: Sequence[float] = (1.0, 1.0, 1.0),
    reduction: str = "mean",
    axes: Sequence[str] = ("z", "y", "x"),
) -> dict[str, Any]:
    """Build an OME-NGFF 0.4 multiscales metadata entry."""
    datasets = []
    cur_scale = [float(s) for s in scale]
    for lvl in range(int(levels) + 1):
        datasets.append({
            "path": str(lvl),
            "coordinateTransformations": [
                {"type": "scale", "scale": list(cur_scale)},
            ],
        })
        cur_scale = [s * float(f) for s, f in zip(cur_scale, factors)]
    return {
        "axes": [{"name": str(ax), "type": "space"} for ax in axes],
        "datasets": datasets,
        "name": str(name),
        "type": str(reduction),
        "version": "0.4",
    }


def encode_u16_winding(
    values: np.ndarray,
    valid_mask: np.ndarray,
    *,
    scale: float = 256.0,
    offset: float = 0.0,
) -> np.ndarray:
    """Encode continuous winding values to uint16 (`0` reserved strictly for invalid)."""
    arr = np.asarray(values, dtype=np.float64)
    mask = np.asarray(valid_mask, dtype=bool) & np.isfinite(arr)
    safe = np.where(mask, (arr + float(offset)) * float(scale), 0.0)
    q = np.clip(np.rint(safe), 1.0, 65535.0).astype(np.uint16)
    q[~mask] = 0
    return q


def _unwrap_valid_mean_2x2x2(field: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """2x2x2 valid-only masked mean downsample, unwrapping ±pi branch-cut blocks."""
    nz, ny, nx = field.shape
    pz, py, px = nz % 2, ny % 2, nx % 2
    if pz or py or px:
        f_pad = np.pad(field, ((0, pz), (0, py), (0, px)), mode="constant", constant_values=np.nan)
        m_pad = np.pad(mask, ((0, pz), (0, py), (0, px)), mode="constant", constant_values=False)
    else:
        f_pad, m_pad = field, mask

    oz, oy, ox = f_pad.shape[0] // 2, f_pad.shape[1] // 2, f_pad.shape[2] // 2
    # Reshape into (oz, oy, ox, 8)
    fb = f_pad.reshape(oz, 2, oy, 2, ox, 2).transpose(0, 2, 4, 1, 3, 5).reshape(oz, oy, ox, 8)
    mb = m_pad.reshape(oz, 2, oy, 2, ox, 2).transpose(0, 2, 4, 1, 3, 5).reshape(oz, oy, ox, 8)

    out_mask = mb.any(axis=-1)
    out_val = np.full((oz, oy, ox), np.nan, dtype=np.float64)
    if not np.any(out_mask):
        return out_val.astype(np.float32), out_mask

    f_v = fb[out_mask]
    m_v = mb[out_mask]
    f_clean = np.where(m_v, f_v, 0.0)
    # Use the first valid child per block as local branch reference
    first_idx = np.argmax(m_v, axis=-1)
    ref = f_clean[np.arange(len(f_clean)), first_idx][:, None]
    delta = f_clean - ref
    # If spread across a 2x2x2 cell exceeds 0.75 wraps (a true +-pi branch cut), unwrap children onto the reference sheet
    f_min = np.where(m_v, f_clean, np.inf).min(axis=-1)
    f_max = np.where(m_v, f_clean, -np.inf).max(axis=-1)
    has_cut = (f_max - f_min) > 0.75
    if np.any(has_cut):
        d_cut = delta[has_cut]
        delta[has_cut] = d_cut - np.rint(d_cut)
    unwrapped = ref + delta
    counts = m_v.sum(axis=-1).astype(np.float64)
    out_val[out_mask] = np.where(m_v, unwrapped, 0.0).sum(axis=-1) / np.maximum(counts, 1.0)
    return out_val.astype(np.float32), out_mask


def _resolve_compressor(compression: str, level: int) -> tuple[dict[str, Any] | None, Callable[[bytes], bytes]]:
    comp = str(compression).strip().lower()
    if comp == "none":
        return None, lambda b: b
    if comp == "zstd" and numcodecs is not None and hasattr(numcodecs, "Zstd"):
        codec = numcodecs.Zstd(level=int(level))
        return {"id": "zstd", "level": int(level)}, lambda b: bytes(codec.encode(b))
    if comp == "blosc" and numcodecs is not None and hasattr(numcodecs, "Blosc"):
        codec = numcodecs.Blosc(cname="zstd", clevel=int(level), shuffle=0)
        return {"id": "blosc", "cname": "zstd", "clevel": int(level), "shuffle": 0, "blocksize": 0}, lambda b: bytes(codec.encode(b))
    z_lvl = max(1, min(9, int(level)))
    return {"id": "zlib", "level": z_lvl}, lambda b: zlib.compress(b, level=z_lvl)


class _ZarrV2PyramidStore:
    """Minimal dependency-free OME-Zarr v2 sparse pyramid writer readable by VC3D and zarr v2/v3."""

    def __init__(
        self,
        root: Path,
        *,
        full_shape_zyx: tuple[int, int, int],
        chunk_size: int,
        root_attrs: dict[str, Any],
        compression: str = "zstd",
        compression_level: int = 5,
        num_levels: int = LEVELS,
    ) -> None:
        self.root = Path(root)
        if self.root.exists():
            attrs_p = self.root / ".zattrs"
            kind = None
            if attrs_p.is_file():
                try:
                    kind = json.loads(attrs_p.read_text()).get("kind")
                except Exception:
                    kind = None
            if kind not in ("vesuvius_windsync_field", "winding_field_merge"):
                raise RuntimeError(f"Refusing to overwrite non-windsync directory: {self.root}")
            shutil.rmtree(self.root)
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / ".zgroup").write_text(json.dumps({"zarr_format": 2}, indent=2) + "\n")
        self.root_attrs = dict(root_attrs)
        (self.root / ".zattrs").write_text(json.dumps(self.root_attrs, indent=2) + "\n")

        self.chunk = int(chunk_size)
        self.num_levels = int(num_levels)
        self.level_shapes = [
            tuple(-(-int(s) // (1 << lvl)) for s in full_shape_zyx)
            for lvl in range(self.num_levels)
        ]
        self.comp_meta, self.encode_bytes = _resolve_compressor(compression, compression_level)

        for lvl, shape in enumerate(self.level_shapes):
            ldir = self.root / str(lvl)
            ldir.mkdir(parents=True, exist_ok=True)
            zarray = {
                "chunks": [self.chunk, self.chunk, self.chunk],
                "compressor": self.comp_meta,
                "dimension_separator": "/",
                "dtype": "<u2",
                "fill_value": 0,
                "filters": None,
                "order": "C",
                "shape": list(shape),
                "zarr_format": 2,
            }
            (ldir / ".zarray").write_text(json.dumps(zarray, indent=2) + "\n")
            lattrs: dict[str, Any] = {"_ARRAY_DIMENSIONS": ["z", "y", "x"]}
            if lvl > 0:
                lattrs["downsampling_method"] = "mean"
            (ldir / ".zattrs").write_text(json.dumps(lattrs, indent=2) + "\n")

        self.chunks_written: dict[int, int] = {lvl: 0 for lvl in range(self.num_levels)}
        self._pool = ThreadPoolExecutor(max_workers=8)
        self._futures: list[Any] = []

    def _write_chunk_sync(self, lvl: int, cz: int, cy: int, cx: int, chunk_u16: np.ndarray) -> None:
        raw = np.ascontiguousarray(chunk_u16, dtype="<u2").tobytes(order="C")
        payload = self.encode_bytes(raw)
        cpath = self.root / str(lvl) / str(cz) / str(cy) / str(cx)
        cpath.parent.mkdir(parents=True, exist_ok=True)
        cpath.write_bytes(payload)

    def write_block(self, lvl: int, origin_zyx: tuple[int, int, int], block_u16: np.ndarray) -> None:
        c = self.chunk
        oz, oy, ox = (int(v) for v in origin_zyx)
        bz, by, bx = block_u16.shape
        cz0, cz1 = oz // c, -(-(oz + bz) // c)
        cy0, cy1 = oy // c, -(-(oy + by) // c)
        cx0, cx1 = ox // c, -(-(ox + bx) // c)
        for cz in range(cz0, cz1):
            for cy in range(cy0, cy1):
                for cx in range(cx0, cx1):
                    clo = np.array([cz * c, cy * c, cx * c], dtype=np.int64)
                    c_lo = np.maximum(clo, [oz, oy, ox])
                    c_hi = np.minimum(clo + c, [oz + bz, oy + by, ox + bx])
                    if np.any(c_hi <= c_lo):
                        continue
                    src = block_u16[
                        c_lo[0] - oz : c_hi[0] - oz,
                        c_lo[1] - oy : c_hi[1] - oy,
                        c_lo[2] - ox : c_hi[2] - ox,
                    ]
                    if not np.any(src):
                        continue
                    chunk_buf = np.zeros((c, c, c), dtype=np.uint16)
                    chunk_buf[
                        c_lo[0] - clo[0] : c_hi[0] - clo[0],
                        c_lo[1] - clo[1] : c_hi[1] - clo[1],
                        c_lo[2] - clo[2] : c_hi[2] - clo[2],
                    ] = src
                    self.chunks_written[lvl] += 1
                    self._futures.append(self._pool.submit(self._write_chunk_sync, lvl, cz, cy, cx, chunk_buf))
        while len(self._futures) > 128:
            self._futures.pop(0).result()

    def finalize(self, extra_attrs: dict[str, Any] | None = None) -> None:
        while self._futures:
            self._futures.pop(0).result()
        self._pool.shutdown(wait=True)
        if extra_attrs:
            self.root_attrs.update(extra_attrs)
        self.root_attrs["complete"] = True
        (self.root / ".zattrs").write_text(json.dumps(self.root_attrs, indent=2) + "\n")


def _write_defect_zarr_store(
    defect_path: Path,
    field: WindingField,
    *,
    compression: str = "zstd",
    compression_level: int = 5,
) -> None:
    """Write coarse 3D curl_defect and residual_defect volumes as a Zarr v2 group."""
    defect_path = Path(defect_path)
    if defect_path.exists():
        shutil.rmtree(defect_path)
    defect_path.mkdir(parents=True, exist_ok=True)
    comp_meta, encode_bytes = _resolve_compressor(compression, compression_level)
    (defect_path / ".zgroup").write_text(json.dumps({"zarr_format": 2}, indent=2) + "\n")
    (defect_path / ".zattrs").write_text(
        json.dumps(
            {
                "kind": "vesuvius_windsync_defect_atlas",
                "coarse_origin_zyx": [float(v) for v in field.coarse_origin_zyx],
                "coarse_spacing": float(field.coarse_spacing),
                **({"defect_spacing_zyx": field.metadata["defect_spacing_zyx"]}
                   if "defect_spacing_zyx" in field.metadata else {}),
                "s_theta": float(field.s_theta),
            },
            indent=2,
        )
        + "\n"
    )
    for name, arr in (("curl_defect", field.curl_defect), ("residual_defect", field.residual_defect)):
        a = np.ascontiguousarray(arr, dtype="<f4")
        adir = defect_path / name
        adir.mkdir(parents=True, exist_ok=True)
        (adir / ".zarray").write_text(
            json.dumps(
                {
                    "chunks": list(a.shape),
                    "compressor": comp_meta,
                    "dimension_separator": "/",
                    "dtype": "<f4",
                    "fill_value": 0.0,
                    "filters": None,
                    "order": "C",
                    "shape": list(a.shape),
                    "zarr_format": 2,
                },
                indent=2,
            )
            + "\n"
        )
        (adir / ".zattrs").write_text(json.dumps({"_ARRAY_DIMENSIONS": ["z", "y", "x"]}, indent=2) + "\n")
        cfile = adir / "0" / "0" / "0"
        cfile.parent.mkdir(parents=True, exist_ok=True)
        cfile.write_bytes(encode_bytes(a.tobytes(order="C")))


def _eval_field_on_grid_box(
    field: WindingField,
    umbilicus_fn: Callable[[np.ndarray | float], np.ndarray],
    coords_z: np.ndarray,
    coords_y: np.ndarray,
    coords_x: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate (w_total, valid_mask) on a separable 3D L0 coordinate box cleanly."""
    nz, ny, nx = len(coords_z), len(coords_y), len(coords_x)
    if nz == 0 or ny == 0 or nx == 0:
        return np.empty((nz, ny, nx), dtype=np.float32), np.zeros((nz, ny, nx), dtype=bool)

    wt_interp = field._get_w_interp()
    uyx = np.asarray(umbilicus_fn(coords_z), dtype=np.float64)
    if uyx.ndim == 1:
        uyx = uyx[None, :]

    w_out = np.full((nz, ny, nx), np.nan, dtype=np.float32)
    mask_out = np.zeros((nz, ny, nx), dtype=bool)
    yy, xx = np.meshgrid(coords_y, coords_x, indexing="ij")
    for iz, zv in enumerate(coords_z):
        pts = np.column_stack([
            np.full(ny * nx, float(zv), dtype=np.float64),
            yy.ravel(),
            xx.ravel(),
        ])
        wt = wt_interp(pts).reshape(ny, nx)
        valid = np.isfinite(wt)
        if not np.any(valid):
            continue
        th = np.arctan2(yy - uyx[iz, 0], xx - uyx[iz, 1])
        w_tot = wt + float(field.s_theta) * (th / (2.0 * np.pi))
        w_out[iz] = np.where(valid, w_tot, np.nan).astype(np.float32)
        mask_out[iz] = valid
    return w_out, mask_out


def export_vc3d_ome_zarr(
    field: WindingField,
    umbilicus_fn: Callable[[np.ndarray | float], np.ndarray],
    out_zarr_path: str | Path,
    *,
    full_shape_zyx: tuple[int, int, int],
    ds4_grid_spacing: int = 4,
    winding_scale: float = 256.0,
    winding_offset: float | None = None,
    levels: tuple[int, ...] = (0, 1, 2, 3, 4, 5),
    chunk_size: int = DEFAULT_CHUNK,
    compression: str = "zstd",
    compression_level: int = 5,
    z_band: tuple[int, int] | None = None,
    valid_radius_pad: float = 16.0,
    source_label: str = "vesuvius-windsync",
    write_defect_zarr: str | Path | None = None,
) -> dict[str, Any]:
    """Export a WindingField to a VC3D-streamable sparse OME-Zarr v2 pyramid (levels 0..5)."""
    full_shape = (int(full_shape_zyx[0]), int(full_shape_zyx[1]), int(full_shape_zyx[2]))
    if min(full_shape) <= 0:
        raise ValueError(f"full_shape_zyx must be positive, got {full_shape}")
    ds4 = int(ds4_grid_spacing)
    if ds4 <= 0:
        raise ValueError(f"ds4_grid_spacing must be positive, got {ds4}")
    req_levels = sorted({int(lvl) for lvl in levels})
    if any(lvl < 0 or lvl >= LEVELS for lvl in req_levels):
        raise ValueError(f"Requested levels must be in [0, {LEVELS - 1}], got {req_levels}")
    fused = field.metadata.get("source") == "wsm_fused_zarr"
    want_high = [lvl for lvl in (1, 0) if lvl in req_levels]
    if fused and write_defect_zarr is not None:
        raise ValueError("Fused WSM fields have no curl or ray residual defect atlas")

    f_min = field.origin_zyx.astype(np.float64)
    f_max = (field.origin_zyx + field.span_zyx).astype(np.float64)

    if z_band is None:
        z_lo = max(0, int(math.floor(f_min[0] / ds4) * ds4))
        z_hi = min(full_shape[0], int(math.ceil(f_max[0] / ds4) * ds4))
        if fused:
            z_hi = min(full_shape[0], math.floor(f_max[0]) + 1)
    else:
        z_lo = max(0, int(z_band[0]))
        z_hi = min(full_shape[0], int(z_band[1]))
    if z_hi <= z_lo:
        raise ValueError(f"Empty z_band [{z_lo}, {z_hi}) for full_shape {full_shape}")

    shape2 = tuple(-(-s // ds4) for s in full_shape)
    iz_lo = -(-z_lo // ds4) if fused else z_lo // ds4
    iz_hi = min(shape2[0], -(-z_hi // ds4))
    iy_lo = max(0, int(math.floor((f_min[1] - valid_radius_pad) / ds4)))
    iy_hi = min(shape2[1], int(math.ceil((f_max[1] + valid_radius_pad) / ds4)) + 1)
    ix_lo = max(0, int(math.floor((f_min[2] - valid_radius_pad) / ds4)))
    ix_hi = min(shape2[2], int(math.ceil((f_max[2] + valid_radius_pad) / ds4)) + 1)
    if (iz_hi <= iz_lo or iy_hi <= iy_lo or ix_hi <= ix_lo) and not (fused and want_high):
        raise ValueError("Field bounding box does not overlap full_shape_zyx")

    def fused_high_blocks():
        # Resample the untwisted potential at L0/L1 vertex coordinates and
        # restore theta there. Visit each output chunk once, even for crops.
        for lvl in want_high:
            factor = 1 << lvl
            level_shape = [math.ceil(n / factor) for n in full_shape]
            lo = np.maximum(np.ceil(f_min / factor).astype(int), [math.ceil(z_lo / factor), 0, 0])
            hi = np.minimum(np.floor(f_max / factor).astype(int) + 1, level_shape)
            hi[0] = min(hi[0], math.ceil(z_hi / factor))
            ranges = [range(a - a % chunk_size, b, chunk_size) for a, b in zip(lo, hi)]
            for block in product(*ranges):
                start = np.maximum(block, lo)
                end = np.minimum(np.array(block) + chunk_size, hi)
                axes = [np.arange(a, b) * factor for a, b in zip(start, end)]
                values, valid = _eval_field_on_grid_box(field, umbilicus_fn, *axes)
                if valid.any():
                    yield lvl, tuple(start), values, valid

    coords_z = np.arange(iz_lo, iz_hi, dtype=np.float64) * ds4
    coords_y = np.arange(iy_lo, iy_hi, dtype=np.float64) * ds4
    coords_x = np.arange(ix_lo, ix_hi, dtype=np.float64) * ds4

    w2, m2 = _eval_field_on_grid_box(field, umbilicus_fn, coords_z, coords_y, coords_x)
    blocks = fused_high_blocks() if fused else iter(())
    if m2.any():
        w_min, w_max = float(w2[m2].min()), float(w2[m2].max())
    else:
        # A thin crop can intersect L0/L1 yet miss every L2 plane.
        first = next(blocks, None)
        if first is None:
            raise ValueError("No finite winding values landed inside full_shape_zyx")
        blocks = chain([first], blocks)
        w_min, w_max = math.inf, -math.inf
    # At finer levels, the untwisted grid may have extrema absent at L2.
    lower, upper = w_min, w_max
    if fused and want_high:
        lower = float(np.nanmin(field.w_tilde)) - abs(field.s_theta) / 2
        upper = float(np.nanmax(field.w_tilde)) + abs(field.s_theta) / 2
    if winding_offset is None:
        eff_offset = float(max(0, math.ceil(1.0 - lower))) if lower < 0.5 else 0.0
    else:
        eff_offset = float(winding_offset)
    if lower + eff_offset < (0.5 / winding_scale):
        raise ValueError(
            f"winding_offset={eff_offset} yields min shifted winding {lower + eff_offset:.4f} below encoding range"
        )
    if (upper + eff_offset) * winding_scale > 65535.0:
        raise ValueError(
            f"(w_max={upper:.2f} + offset={eff_offset:.2f}) * {winding_scale} exceeds uint16 max 65535"
        )

    root_attrs = {
        "kind": "vesuvius_windsync_field",
        "created": datetime.now(timezone.utc).isoformat(),
        "source": str(source_label),
        "encoding": {
            "scale": 1.0 / float(winding_scale),
            "offset": -float(eff_offset),
            "winding_offset_added": float(eff_offset),
            "invalid": 0,
        },
        "z_band": [int(z_lo), int(z_hi)],
        "s_theta": float(field.s_theta),
        "pyramid": {
            "levels": LEVELS,
            "downsampling_method": "mean",
            "scale_factor_zyx": [2, 2, 2],
        },
        "complete": False,
        "multiscales": [ome_multiscales(name="winding_field", levels=LEVELS - 1)],
        "windsync_metadata": dict(field.metadata),
    }

    writer = _ZarrV2PyramidStore(
        Path(out_zarr_path),
        full_shape_zyx=full_shape,
        chunk_size=chunk_size,
        root_attrs=root_attrs,
        compression=compression,
        compression_level=compression_level,
    )

    valid_voxels_by_level: dict[str, int] = {}

    # Level 2..5 aligned to level-2 bounding box origin so 2x pooling aligns with pyramid coords
    pad_y0 = iy_lo % 8
    pad_x0 = ix_lo % 8
    pad_z0 = iz_lo % 8
    al_z0 = iz_lo - pad_z0
    al_y0 = iy_lo - pad_y0
    al_x0 = ix_lo - pad_x0

    if pad_z0 or pad_y0 or pad_x0:
        cur_w = np.pad(w2, ((pad_z0, 0), (pad_y0, 0), (pad_x0, 0)), mode="constant", constant_values=np.nan)
        cur_m = np.pad(m2, ((pad_z0, 0), (pad_y0, 0), (pad_x0, 0)), mode="constant", constant_values=False)
    else:
        cur_w, cur_m = w2, m2

    ori = [al_z0, al_y0, al_x0]
    for lvl in range(2, LEVELS):
        if lvl in req_levels:
            u16 = encode_u16_winding(cur_w, cur_m, scale=winding_scale, offset=eff_offset)
            valid_voxels_by_level[str(lvl)] = int(np.count_nonzero(u16))
            writer.write_block(lvl, (ori[0], ori[1], ori[2]), u16)
        if lvl + 1 < LEVELS:
            cur_w, cur_m = _unwrap_valid_mean_2x2x2(cur_w, cur_m)
            ori = [o // 2 for o in ori]

    # Levels 1 and 0 via tiled trilinear upsampling from level-2 chunks (only populated tiles)
    for lvl in want_high:
        valid_voxels_by_level[str(lvl)] = 0

    if fused and want_high:
        for lvl, start, values, valid in blocks:
            w_min = min(w_min, float(values[valid].min()))
            w_max = max(w_max, float(values[valid].max()))
            u16 = encode_u16_winding(values, valid, scale=winding_scale, offset=eff_offset)
            valid_voxels_by_level[str(lvl)] += int(np.count_nonzero(u16))
            writer.write_block(lvl, start, u16)
    elif want_high:
        c_step = max(16, int(chunk_size))
        nz2, ny2, nx2 = w2.shape
        # Replace NaNs in w2 with nearest finite fallback inside tile so trilinear never NaN-bleeds edges
        for z0 in range(0, nz2, c_step):
            z1 = min(z0 + c_step, nz2)
            for y0 in range(0, ny2, c_step):
                y1 = min(y0 + c_step, ny2)
                for x0 in range(0, nx2, c_step):
                    x1 = min(x0 + c_step, nx2)
                    t_mask = m2[z0:z1, y0:y1, x0:x1]
                    if not np.any(t_mask):
                        continue
                    lo = (max(0, z0 - 1), max(0, y0 - 1), max(0, x0 - 1))
                    hi = (min(nz2, z1 + 1), min(ny2, y1 + 1), min(nx2, x1 + 1))
                    sub_w = w2[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]].copy()
                    sub_m = m2[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
                    # Avoid NaN propagation on tile boundaries without introducing fake shifts
                    mean_fill = float(np.nanmean(sub_w))
                    sub_w[~sub_m] = mean_fill
                    halo_t = torch.from_numpy(sub_w)[None, None]
                    for lvl in want_high:
                        factor = 4 >> lvl  # lvl=1 -> 2, lvl=0 -> 4
                        up = F.interpolate(halo_t, scale_factor=factor, mode="trilinear", align_corners=False)[0, 0].numpy()
                        sz = (z0 - lo[0]) * factor
                        sy = (y0 - lo[1]) * factor
                        sx = (x0 - lo[2]) * factor
                        block_w = up[
                            sz : sz + (z1 - z0) * factor,
                            sy : sy + (y1 - y0) * factor,
                            sx : sx + (x1 - x0) * factor,
                        ]
                        up_m = np.repeat(np.repeat(np.repeat(t_mask, factor, axis=0), factor, axis=1), factor, axis=2)
                        orig_lvl = (
                            (iz_lo + z0) * factor,
                            (iy_lo + y0) * factor,
                            (ix_lo + x0) * factor,
                        )
                        # Clip to exact level shape
                        lshape = writer.level_shapes[lvl]
                        cz_end = min(block_w.shape[0], lshape[0] - orig_lvl[0])
                        cy_end = min(block_w.shape[1], lshape[1] - orig_lvl[1])
                        cx_end = min(block_w.shape[2], lshape[2] - orig_lvl[2])
                        if cz_end <= 0 or cy_end <= 0 or cx_end <= 0:
                            continue
                        u16 = encode_u16_winding(
                            block_w[:cz_end, :cy_end, :cx_end],
                            up_m[:cz_end, :cy_end, :cx_end],
                            scale=winding_scale,
                            offset=eff_offset,
                        )
                        valid_voxels_by_level[str(lvl)] += int(np.count_nonzero(u16))
                        writer.write_block(lvl, orig_lvl, u16)

    if write_defect_zarr is not None:
        _write_defect_zarr_store(
            Path(write_defect_zarr),
            field,
            compression=compression,
            compression_level=compression_level,
        )

    writer.finalize({
        "valid_voxels_by_level": valid_voxels_by_level,
        "chunks_written_by_level": {str(k): int(v) for k, v in writer.chunks_written.items()},
    })

    return {
        "out_zarr_path": str(out_zarr_path),
        "full_shape_zyx": list(full_shape),
        "z_band": [int(z_lo), int(z_hi)],
        "levels": req_levels,
        "winding_scale": float(winding_scale),
        "winding_offset": float(eff_offset),
        "s_theta": float(field.s_theta),
        "min_winding": w_min,
        "max_winding": w_max,
        "valid_voxels_by_level": valid_voxels_by_level,
        "chunks_written_by_level": {str(k): int(v) for k, v in writer.chunks_written.items()},
    }
