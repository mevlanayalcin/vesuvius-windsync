#!/usr/bin/env python3
"""Render method-neutral real-data side-by-side comparison plates for vesuvius-windsync v4.0.

Produces two publication plates matching the Vesuvius Challenge side-by-side
real-data comparison format:

1. ``v4_paris4_real_data_showcase.png`` -- PHercParis4 (Fibers+Raw vs Fibers+v4.0 SINA,
   matched seed 0): CT XY cross-section at ``z=10343`` (L2 native ``9.6 um`` voxel grid
   matching ``umbilicus.json``, ``same_windings.json``, and ``fit_spiral.py`` coordinates)
   with scroll-masked branch-cut-free integer winding iso-contours and human
   ``same_windings`` markers filtered to visible XY bounds within ``|z - 10343| <= 30``
   slices, matched ``9.6 um`` unrolled papyrus fiber weave crop selected over sampled
   in-bounds candidates (10% horizontal edge margin, 400-px stride) by a strictly
   symmetric/method-neutral weighted score (mean gradient texture + ``25.0 * min_fill``
   for arms meeting >=90% per-arm tissue occupancy, or highest ``(min_fill, mean_tex)``
   among sampled candidates otherwise; shared pixel-coordinate window on independent
   per-arm unrolls without guaranteed 1:1 anatomical registration), and matched
   high-contrast ``32 um`` ``Dataset001_Ink`` detection overlay selected symmetrically
   by highest combined foreground across both arms (shared pixel-coordinate window).
2. ``v4_multiscroll_real_data_showcase.png`` -- Multi-scroll real-data proof across
   PHerc0332 (matched seed ``s1``: ``9.6 um`` fibers + ``32 um`` ink detections, symmetric
   window selection) and radial-only PHerc0139 / PHerc0800 (``v3.0`` isotropic vs ``v4.0``
   CT-guided SINA scroll-masked integer iso-contours overlaid with public reference
   ``.tifxyz`` segment traces).

All benchmark metrics rendered in titles, subtitles, and captions are loaded dynamically from
the evaluation JSON files under ``--results-dir`` / ``--repo-results-dir`` (target CT planes
``z=10343`` on PHercParis4 and ``z=5120`` / ``z=11776`` on PHerc0139 / PHerc0800 are fixed in
this script, while Level-2 pyramid slice indices, symmetric crop windows, and in-frame
annotation counts are derived from the ``--work-root`` OME-Zarr/CT/annotation inputs); no
benchmark metric literal is hardcoded in this script.
"""
from __future__ import annotations

import argparse
import contextlib
from decimal import Decimal
from fractions import Fraction
import json
import math
import struct
import sys
from pathlib import Path
from typing import Sequence
import zlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from PIL import Image
from scipy import ndimage

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.render_ct_comparisons import extract_integer_winding_contours

DPI = 220
SLATE_DARK = "#0f172a"
SLATE = "#334155"
EMERALD = "#059669"
TRUSTED_STRIP_MAX_PIXELS = 200_000_000  # 9.6 um crops are ~85M px (3072 x 27571)

# Authoritative public reference .tifxyz segment manifests matching results/v3_multiscroll_eval.json
# and results/v4/v4_6scrolls_summary.json (16 segments on PHerc0139, 6 segments on PHerc0800).
PUBLIC_TIFXYZ_MANIFEST: dict[str, tuple[str, ...]] = {
    "PHerc0139": (
        "20250108000000-w025_2025010863__20250108000000-on-20250728140407-9.362um.tifxyz",
        "20250108000001-w026_2025010854__20250108000001-on-20250728140407-9.362um.tifxyz",
        "20250108000002-w027_2025010845__20250108000002-on-20250728140407-9.362um.tifxyz",
        "20250108000003-w028_2025010836__20250108000003-on-20250728140407-9.362um.tifxyz",
        "20250108000004-w029_2025010827__20250108000004-on-20250728140407-9.362um.tifxyz",
        "20250108000005-w030_2025010818__20250108000005-on-20250728140407-9.362um.tifxyz",
        "20250223000000-w059_2025022312__20250223000000-on-20250728140407-9.362um.tifxyz",
        "20250831000000-w040_2025083102__20250831000000-on-20250728140407-9.362um.tifxyz",
        "20251226000000-w055_2025122611__20251226000000-on-20250728140407-9.362um.tifxyz",
        "20260108000000-w041_2026010816__20260108000000-on-20250728140407-9.362um.tifxyz",
        "20260112000000-w043_2026011217__20260112000000-on-20250728140407-9.362um.tifxyz",
        "20260115000000-w044_2026011522__20260115000000-on-20250728140407-9.362um.tifxyz",
        "20260115000001-w056_2026011514__20260115000001-on-20250728140407-9.362um.tifxyz",
        "20260126000000-w045_2026012619__20260126000000-on-20250728140407-9.362um.tifxyz",
        "20260127000000-w057_2026012713__20260127000000-on-20250728140407-9.362um.tifxyz",
        "20260130000000-w031_2026013019__20260130000000-on-20250728140407-9.362um.tifxyz",
    ),
    "PHerc0800": (
        "20251028213516-auto_grown_20251028213516907__20251028213516-on-20250521135224-8.64um.tifxyz",
        "20251028220042-auto_grown_20251028220042762__20251028220042-on-20250521135224-8.64um.tifxyz",
        "20251028220955-auto_grown_20251028220955262__20251028220955-on-20250521135224-8.64um.tifxyz",
        "20251028222030-auto_grown_20251028222030940__20251028222030-on-20250521135224-8.64um.tifxyz",
        "20251028225813-auto_grown_20251028225813045__20251028225813-on-20250521135224-8.64um.tifxyz",
        "20251029010146-auto_grown_20251029010146642__20251029010146-on-20250521135224-8.64um.tifxyz",
    ),
}


@contextlib.contextmanager
def _scoped_pillow_limit(max_pixels: int = TRUSTED_STRIP_MAX_PIXELS):
    """Temporarily bound Pillow's pixel limit without disabling it globally at import."""
    if int(max_pixels) < 1:
        raise ValueError(f"max_pixels must be >= 1, got {max_pixels!r}")
    prev = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = int(max_pixels)
    try:
        yield
    finally:
        Image.MAX_IMAGE_PIXELS = prev


def open_trusted_image_array(
    path: Path,
    *,
    mode: str | None = None,
    max_pixels: int = TRUSTED_STRIP_MAX_PIXELS,
) -> np.ndarray:
    """Open a trusted local strip/mask image with bounded pixel-count validation."""
    with _scoped_pillow_limit(max_pixels):
        with Image.open(path) as im:
            w, h = im.size
            if int(w) * int(h) > int(max_pixels):
                raise ValueError(f"Image {path} exceeds bounded limit {max_pixels}: {w}x{h}")
            if mode is not None:
                return np.array(im.convert(mode))
            return np.array(im)


def pct_norm(img: np.ndarray, lo: float = 2.0, hi: float = 98.5) -> np.ndarray:
    arr = np.asarray(img, dtype=np.float32)
    nz = arr[arr > 0]
    if nz.size < 16:
        nz = arr.ravel()
    a, b = np.percentile(nz, [lo, hi])
    if b <= a:
        return np.zeros_like(arr)
    return np.clip((arr - a) / (b - a), 0.0, 1.0)


def umb_yx(umb, z: float) -> tuple[float, float]:
    val = np.asarray(umb(float(z)), dtype=np.float64).reshape(-1)
    return float(val[0]), float(val[1])


def scroll_foreground_mask(ct_slice: np.ndarray, threshold: float = 18.0, dilate_px: int = 8) -> np.ndarray:
    """Filled foreground mask of the papyrus scroll cross-section (excludes empty air)."""
    raw = ct_slice > threshold
    closed = ndimage.binary_closing(raw, iterations=4)
    filled = ndimage.binary_fill_holes(closed)
    labeled, n = ndimage.label(filled)
    if n > 0:
        sizes = np.bincount(labeled.ravel())
        sizes[0] = 0
        keep = sizes >= max(200, int(0.02 * sizes.max()))
        filled = keep[labeled]
    if dilate_px > 0:
        filled = ndimage.binary_dilation(filled, iterations=dilate_px)
    return filled


_MAX_EXACT_FLOAT64_INT = 1 << 53
_MAX_COORD_ABS_ERR = Fraction(1, 10**9)
_MAX_SCALE_REL_ERR = Fraction(1, 10**12)
_MAX_DECIMAL_DIGITS = 1100


def _fmt_fraction_safe(frac: Fraction) -> str:
    try:
        return f"{float(frac):.6g}"
    except OverflowError:
        sign = "-" if frac < 0 else ""
        n = abs(frac.numerator)
        d = frac.denominator
        if d == 1:
            return f"{sign}{n}"
        return f"{sign}{n}/{d}"


def _to_exact_fraction(v: object, field: str, label: str, *, reject_lossy_int: bool = False) -> Fraction:
    if isinstance(v, bool):
        raise ValueError(f"Invalid {field} element type for {label}: {v!r}")
    if isinstance(v, Fraction):
        return v
    if isinstance(v, Decimal):
        if not v.is_finite():
            raise ValueError(f"Invalid {field} value for {label}: {v!r}")
        if v != 0 and (v.adjusted() > 308 or v.adjusted() < -324):
            raise ValueError(f"{field} value exceeds float64 exponent range for {label}: {v!r}")
        tup = v.as_tuple()
        if len(tup.digits) > _MAX_DECIMAL_DIGITS or (isinstance(tup.exponent, int) and abs(tup.exponent) > _MAX_DECIMAL_DIGITS):
            raise ValueError(f"{field} literal precision exceeds supported bound for {label}: {v!r}")
        return Fraction(v)
    if isinstance(v, int):
        if reject_lossy_int and abs(v) > _MAX_EXACT_FLOAT64_INT:
            raise ValueError(f"{field} integer exceeds exact float64 precision for {label}: {v!r}")
        return Fraction(v, 1)
    if isinstance(v, float):
        if not np.isfinite(v):
            raise ValueError(f"Invalid {field} value for {label}: {v!r}")
        return Fraction(v)
    raise ValueError(f"Invalid {field} element type for {label}: {v!r}")


def _validate_fraction_float64(
    frac: Fraction,
    field: str,
    label: str,
    *,
    require_positive: bool = False,
    overflow_msg: str | None = None,
) -> float:
    if require_positive and frac <= 0:
        raise ValueError(f"Invalid OME-Zarr {field} value for {label}: {frac!r}")
    try:
        fv = float(frac)
    except OverflowError as exc:
        raise ValueError(overflow_msg or f"OME-Zarr {field} value exceeds float64 range for {label}: {frac}") from exc
    if not np.isfinite(fv) or (require_positive and fv <= 0.0):
        raise ValueError(overflow_msg or f"Invalid OME-Zarr {field} value for {label}: {frac}")
    if frac != 0 and fv == 0.0:
        raise ValueError(overflow_msg or f"OME-Zarr {field} value underflowed to zero for {label}")
    abs_err = abs(Fraction(fv) - frac)
    if abs_err > _MAX_COORD_ABS_ERR:
        raise ValueError(f"OME-Zarr {field} value loses float64 precision (err={_fmt_fraction_safe(abs_err)}) for {label}")
    if frac != 0 and abs_err / abs(frac) > _MAX_SCALE_REL_ERR:
        raise ValueError(f"OME-Zarr {field} value loses relative float64 precision for {label}")
    return fv


def _parse_json_fraction3(
    raw: object, field: str, label: str, *, require_positive: bool = False
) -> tuple[Fraction, Fraction, Fraction]:
    if not isinstance(raw, list) or len(raw) != 3:
        raise ValueError(f"Invalid OME-Zarr {field} for {label}: {raw!r}")
    out: list[Fraction] = []
    for v in raw:
        frac = _to_exact_fraction(v, f"OME-Zarr {field}", label)
        _validate_fraction_float64(frac, field, label, require_positive=require_positive)
        out.append(frac)
    return (out[0], out[1], out[2])


def _parse_coordinate_transformations(
    tfs: object,
    label: str,
    *,
    require_scale: bool,
    allow_empty: bool = False,
) -> tuple[tuple[Fraction, Fraction, Fraction], tuple[Fraction, Fraction, Fraction]]:
    if not isinstance(tfs, list) or (not allow_empty and not tfs):
        raise ValueError(f"Invalid or missing coordinateTransformations for {label}: {tfs!r}")
    scale: tuple[Fraction, Fraction, Fraction] | None = None
    translation: tuple[Fraction, Fraction, Fraction] | None = None
    for tf in tfs:
        if not isinstance(tf, dict):
            raise ValueError(f"Invalid coordinateTransformation entry for {label}: {tf!r}")
        ttype = tf.get("type")
        if ttype == "scale":
            if scale is not None or translation is not None:
                raise ValueError(f"Ambiguous transform sequence (duplicate or post-translation scale) for {label}: {tfs!r}")
            scale = _parse_json_fraction3(tf.get("scale"), "scale", label, require_positive=True)
        elif ttype == "translation":
            if translation is not None:
                raise ValueError(f"Ambiguous duplicate translation transform for {label}: {tfs!r}")
            translation = _parse_json_fraction3(tf.get("translation"), "translation", label, require_positive=False)
        else:
            raise ValueError(f"Unsupported OME-Zarr coordinateTransformation type {ttype!r} for {label}")
    if require_scale and scale is None:
        raise ValueError(f"Missing explicit scale transform for {label}")
    one = Fraction(1, 1)
    zero = Fraction(0, 1)
    return (one, one, one) if scale is None else scale, (zero, zero, zero) if translation is None else translation


def _parse_dataset_transform(ds: dict, label: str) -> tuple[tuple[Fraction, Fraction, Fraction], tuple[Fraction, Fraction, Fraction]]:
    return _parse_coordinate_transformations(ds.get("coordinateTransformations"), label, require_scale=True, allow_empty=False)


def _reject_duplicate_json_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    out: dict[str, object] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"Duplicate JSON key {k!r} in OME-Zarr metadata")
        out[k] = v
    return out


def load_ome_zarr_level_transform_exact(
    zarr_root: Path, level_path: str = "2", ref_level_path: str = "0"
) -> tuple[tuple[Fraction, Fraction, Fraction], tuple[Fraction, Fraction, Fraction]]:
    """Return exact rational ``(scale_zyx, translation_zyx)`` mapping ``level_path`` voxels to ``ref_level_path`` (L0) voxels.

    Parses JSON numeric literals as exact ``Decimal`` -> ``Fraction`` values before validation
    (preventing silent float64 rounding of literals such as ``9007199254740993.0``), resolves both
    string-path datasets within a single unambiguous ``multiscales`` entry, validates spatial
    ``[z, y, x]`` axis-array ordering whenever ``axes`` is present (rejecting explicit ``null`` and
    non-spatial axis types), validates any multiscale-level ``coordinateTransformations`` AND their
    composed physical scales/translations against float64 finiteness and precision bounds, and
    returns exact ``Fraction`` relative transforms suitable for exact reference-plane resolution.
    """
    attrs_path = Path(zarr_root) / ".zattrs"
    attrs = json.loads(
        attrs_path.read_text(),
        parse_float=Decimal,
        parse_int=Decimal,
        parse_constant=Decimal,
        object_pairs_hook=_reject_duplicate_json_keys,
    )
    if not isinstance(attrs, dict):
        raise ValueError(f"Invalid .zattrs root object in {attrs_path}")
    multiscales = attrs.get("multiscales")
    if not isinstance(multiscales, list) or not multiscales:
        raise ValueError(f"Missing multiscales metadata in {attrs_path}")

    matches: list[tuple[dict, dict, dict]] = []
    for ms in multiscales:
        if not isinstance(ms, dict):
            continue
        datasets = ms.get("datasets")
        if not isinstance(datasets, list):
            continue
        ds_by_path: dict[str, dict] = {}
        for ds in datasets:
            if not isinstance(ds, dict):
                raise ValueError(f"Invalid dataset descriptor in {attrs_path}: {ds!r}")
            raw_path = ds.get("path")
            if not isinstance(raw_path, str) or not raw_path:
                raise ValueError(f"Dataset path must be a non-empty string in {attrs_path}, got {raw_path!r}")
            if raw_path in ds_by_path:
                raise ValueError(f"Duplicate dataset path {raw_path!r} in multiscale of {attrs_path}")
            ds_by_path[raw_path] = ds
        if str(level_path) in ds_by_path and str(ref_level_path) in ds_by_path:
            matches.append((ms, ds_by_path[str(level_path)], ds_by_path[str(ref_level_path)]))

    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly 1 multiscale containing levels ({level_path!r}, {ref_level_path!r}) in {attrs_path}, found {len(matches)}"
        )

    ms, ds_lvl, ds_ref = matches[0]
    if "axes" in ms:
        axes = ms["axes"]
        if not isinstance(axes, list):
            raise ValueError(f"OME-Zarr axes must be a JSON array in {attrs_path}, got {type(axes).__name__}")
        axis_names: list[str] = []
        for a in axes:
            if isinstance(a, dict) and isinstance(a.get("name"), str):
                if "type" in a:
                    atype = a["type"]
                    if not isinstance(atype, str) or atype.lower() != "space":
                        raise ValueError(f"Expected spatial OME-Zarr axis type 'space' in {attrs_path}, got {a!r}")
                axis_names.append(a["name"].lower())
            elif isinstance(a, str):
                axis_names.append(a.lower())
            else:
                raise ValueError(f"Invalid axis descriptor in {attrs_path}: {a!r}")
        if axis_names != ["z", "y", "x"]:
            raise ValueError(f"Expected ZYX axis ordering in {attrs_path}, got {axis_names!r}")

    s_ms: tuple[Fraction, Fraction, Fraction] = (Fraction(1, 1), Fraction(1, 1), Fraction(1, 1))
    t_ms: tuple[Fraction, Fraction, Fraction] = (Fraction(0, 1), Fraction(0, 1), Fraction(0, 1))
    if "coordinateTransformations" in ms:
        s_ms, t_ms = _parse_coordinate_transformations(
            ms["coordinateTransformations"],
            f"multiscale ({attrs_path})",
            require_scale=False,
            allow_empty=True,
        )

    s_lvl, t_lvl = _parse_dataset_transform(ds_lvl, f"level {level_path}")
    s_ref, t_ref = _parse_dataset_transform(ds_ref, f"ref level {ref_level_path}")

    # Validate composed global (multiscale o dataset) physical transforms for finiteness, positivity, AND float64 precision.
    for lbl, s_ds, t_ds in ((f"level {level_path}", s_lvl, t_lvl), (f"ref level {ref_level_path}", s_ref, t_ref)):
        for i in range(3):
            s_phys = s_ms[i] * s_ds[i]
            t_phys = s_ms[i] * t_ds[i] + t_ms[i]
            _validate_fraction_float64(
                s_phys,
                "composed physical scale",
                lbl,
                require_positive=True,
                overflow_msg=f"Composed physical scale overflowed/underflowed for {lbl}",
            )
            _validate_fraction_float64(
                t_phys,
                "composed physical translation",
                lbl,
                require_positive=False,
                overflow_msg=f"Composed physical translation is non-finite for {lbl}",
            )

    scale_rel = (s_lvl[0] / s_ref[0], s_lvl[1] / s_ref[1], s_lvl[2] / s_ref[2])
    trans_rel = (
        (t_lvl[0] - t_ref[0]) / s_ref[0],
        (t_lvl[1] - t_ref[1]) / s_ref[1],
        (t_lvl[2] - t_ref[2]) / s_ref[2],
    )
    # Check relative scale/translation do not overflow/underflow float64 range (exact Fraction precision preserved for Z resolution)
    for i in range(3):
        try:
            sf = float(scale_rel[i])
        except OverflowError as exc:
            raise ValueError(f"Composed relative scale overflowed/underflowed for levels ({level_path}, {ref_level_path})") from exc
        if not np.isfinite(sf) or sf <= 0.0:
            raise ValueError(f"Composed relative scale overflowed/underflowed for levels ({level_path}, {ref_level_path})")
        try:
            tf = float(trans_rel[i])
        except OverflowError as exc:
            raise ValueError(f"Composed relative translation is non-finite for levels ({level_path}, {ref_level_path})") from exc
        if not np.isfinite(tf):
            raise ValueError(f"Composed relative translation is non-finite for levels ({level_path}, {ref_level_path})")
        if trans_rel[i] != 0 and tf == 0.0:
            raise ValueError(f"Composed relative translation underflowed to zero for levels ({level_path}, {ref_level_path})")
    return scale_rel, trans_rel


def load_ome_zarr_level_transform(
    zarr_root: Path, level_path: str = "2", ref_level_path: str = "0"
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Return float64 relative ``(scale_zyx, translation_zyx)`` verified within bounded float64 conversion error (``<= 1e-9`` absolute, ``<= 1e-12`` relative)."""
    scale_ex, trans_ex = load_ome_zarr_level_transform_exact(zarr_root, level_path=level_path, ref_level_path=ref_level_path)
    lbl = f"levels ({level_path}, {ref_level_path})"
    scale_f = tuple(
        _validate_fraction_float64(
            scale_ex[i],
            "composed relative scale",
            lbl,
            require_positive=True,
            overflow_msg=f"Composed relative scale overflowed/underflowed for {lbl}",
        )
        for i in range(3)
    )
    trans_f = tuple(
        _validate_fraction_float64(
            trans_ex[i],
            "composed relative translation",
            lbl,
            require_positive=False,
            overflow_msg=f"Composed relative translation is non-finite for {lbl}",
        )
        for i in range(3)
    )
    return (scale_f[0], scale_f[1], scale_f[2]), (trans_f[0], trans_f[1], trans_f[2])


def resolve_exact_level_z_index(
    z_l0: float | int | Decimal | Fraction,
    sz: float | int | Decimal | Fraction,
    tz: float | int | Decimal | Fraction,
    depth_lvl: int,
    *,
    tol: float | Decimal | Fraction = 1e-6,
    ref_tol: float | Decimal | Fraction = 1e-6,
) -> int:
    """Map an L0 Z coordinate to an exact in-bounds integer slice index at a pyramid level.

    Performs all coordinate arithmetic in exact ``Fraction`` precision (preserving exact relative
    transforms from ``load_ome_zarr_level_transform_exact`` without intermediate float64 rounding),
    and rejects non-finite/overflowing/lossy Z parameters, fractional Z mappings in the
    pyramid-level frame (``|z_f - z_i| > tol``), reference-frame plane discrepancies
    (``|(z_i * sz + tz) - z_l0| > ref_tol``), and out-of-bounds indices.
    """
    if isinstance(depth_lvl, bool) or not isinstance(depth_lvl, int) or depth_lvl <= 0:
        raise ValueError(f"Invalid depth_lvl: {depth_lvl!r}")
    f_z = _to_exact_fraction(z_l0, "Z transform parameter z_l0", "resolve_exact_level_z_index", reject_lossy_int=True)
    f_sz = _to_exact_fraction(sz, "Z transform parameter sz", "resolve_exact_level_z_index", reject_lossy_int=True)
    f_tz = _to_exact_fraction(tz, "Z transform parameter tz", "resolve_exact_level_z_index", reject_lossy_int=True)
    f_tol = _to_exact_fraction(tol, "Z transform parameter tol", "resolve_exact_level_z_index", reject_lossy_int=True)
    f_ref_tol = _to_exact_fraction(ref_tol, "Z transform parameter ref_tol", "resolve_exact_level_z_index", reject_lossy_int=True)
    if f_sz <= 0 or f_tol < 0 or f_ref_tol < 0:
        raise ValueError(f"Invalid Z transform parameters: z_l0={z_l0}, sz={sz}, tz={tz}, tol={tol}, ref_tol={ref_tol}")
    try:
        sz_f = float(f_sz)
        tz_f = float(f_tz)
        z_f_in = float(f_z)
    except OverflowError as exc:
        raise ValueError(f"Invalid Z transform parameters (overflow): z_l0={z_l0}, sz={sz}, tz={tz}") from exc
    if not np.isfinite(sz_f) or sz_f <= 0.0 or not np.isfinite(tz_f) or not np.isfinite(z_f_in):
        raise ValueError(f"Invalid Z transform parameters: z_l0={z_l0}, sz={sz}, tz={tz}, tol={tol}, ref_tol={ref_tol}")

    z_f = (f_z - f_tz) / f_sz
    try:
        z_f_float = float(z_f)
    except OverflowError as exc:
        raise ValueError(f"Resolved level Z coordinate overflowed to non-finite value (z_l0={z_l0}, sz={sz}, tz={tz})") from exc
    if not np.isfinite(z_f_float):
        raise ValueError(
            f"Resolved level Z coordinate overflowed to non-finite value {z_f_float} (z_l0={z_l0}, sz={sz}, tz={tz})"
        )
    if abs(z_f) > Fraction(10**15, 1):
        raise ValueError(f"Resolved level Z index {z_f_float} out of bounds [0, {depth_lvl})")
    z_i = int(round(z_f))
    if abs(z_f - z_i) > f_tol:
        raise ValueError(
            f"Requested z_l0={z_l0} maps to fractional level index {z_f_float:.6f} (nearest {z_i}, tol={tol}); "
            "choose an exact plane so CT slice and winding evaluation match identically."
        )
    z_ref_reconstructed = z_i * f_sz + f_tz
    ref_discrepancy = abs(z_ref_reconstructed - f_z)
    if ref_discrepancy > f_ref_tol:
        raise ValueError(
            f"Requested z_l0={z_l0} maps to level index {z_i} whose reconstructed reference-frame plane "
            f"is {_fmt_fraction_safe(z_ref_reconstructed)} "
            f"(discrepancy {_fmt_fraction_safe(ref_discrepancy)} > ref_tol={ref_tol})."
        )
    if not (0 <= z_i < depth_lvl):
        raise ValueError(f"Resolved level Z index {z_i} out of bounds [0, {depth_lvl})")
    return z_i


def build_xy_eval_grid(
    y2_0: int,
    y2_1: int,
    x2_0: int,
    x2_1: int,
    *,
    sy: float | Fraction,
    sx: float | Fraction,
    ty: float | Fraction,
    tx: float | Fraction,
    n_y: int = 360,
    n_x: int = 360,
) -> tuple[np.ndarray, np.ndarray, float, float, float, float]:
    """Construct validated ``float64`` XY evaluation coordinates and L0 bounds, rejecting collapsed grids."""
    if y2_1 - y2_0 < 2 or x2_1 - x2_0 < 2:
        raise ValueError(f"XY crop must span at least 2x2 voxels, got y=[{y2_0},{y2_1}), x=[{x2_0},{x2_1})")
    if n_y < 2 or n_x < 2:
        raise ValueError(f"XY evaluation grid must have at least 2x2 samples, got ({n_y}, {n_x})")
    f_sy = _to_exact_fraction(sy, "sy", "build_xy_eval_grid")
    f_sx = _to_exact_fraction(sx, "sx", "build_xy_eval_grid")
    f_ty = _to_exact_fraction(ty, "ty", "build_xy_eval_grid")
    f_tx = _to_exact_fraction(tx, "tx", "build_xy_eval_grid")
    if f_sy <= 0 or f_sx <= 0:
        raise ValueError(f"XY scales must be positive, got sy={sy}, sx={sx}")
    try:
        y0_ex = f_ty + y2_0 * f_sy
        y1_ex = f_ty + y2_1 * f_sy
        y_last_ex = f_ty + (y2_1 - 1) * f_sy
        y_ext_lo_ex = y0_ex - f_sy / 2
        y_ext_hi_ex = y1_ex - f_sy / 2
        x0_ex = f_tx + x2_0 * f_sx
        x1_ex = f_tx + x2_1 * f_sx
        x_last_ex = f_tx + (x2_1 - 1) * f_sx
        x_ext_lo_ex = x0_ex - f_sx / 2
        x_ext_hi_ex = x1_ex - f_sx / 2
        y0, y1, y_last = float(y0_ex), float(y1_ex), float(y_last_ex)
        y_ext_lo, y_ext_hi = float(y_ext_lo_ex), float(y_ext_hi_ex)
        x0, x1, x_last = float(x0_ex), float(x1_ex), float(x_last_ex)
        x_ext_lo, x_ext_hi = float(x_ext_lo_ex), float(x_ext_hi_ex)
        sy_f, sx_f = float(f_sy), float(f_sx)
    except OverflowError as exc:
        raise ValueError("XY evaluation grid bounds overflowed float64") from exc
    if not all(np.isfinite(v) for v in (y0, y1, y_last, y_ext_lo, y_ext_hi, x0, x1, x_last, x_ext_lo, x_ext_hi, sy_f, sx_f)):
        raise ValueError("XY evaluation grid bounds are non-finite")
    if sy_f <= 0.0 or sx_f <= 0.0:
        raise ValueError("XY scales underflowed in float64")
    # Every native CT pixel center and half-pixel extent edge across the crop must be representable
    # to <= 0.5e-6 native pixels in IEEE-754 float64 (compared in exact Fraction arithmetic so
    # subnormal scales cannot slip past float64 rounding of sy_f * 1e-6).
    max_y_mag = max(abs(y0), abs(y1), abs(y_ext_lo), abs(y_ext_hi))
    max_x_mag = max(abs(x0), abs(x1), abs(x_ext_lo), abs(x_ext_hi))
    if Fraction(math.ulp(max_y_mag)) > f_sy / Fraction(1_000_000, 1):
        raise ValueError(
            f"Native Y pixel centers/extents cannot be represented to sub-pixel precision in float64 "
            f"(ulp={math.ulp(max_y_mag):.3e}, sy={sy_f:.3e})"
        )
    if Fraction(math.ulp(max_x_mag)) > f_sx / Fraction(1_000_000, 1):
        raise ValueError(
            f"Native X pixel centers/extents cannot be represented to sub-pixel precision in float64 "
            f"(ulp={math.ulp(max_x_mag):.3e}, sx={sx_f:.3e})"
        )
    if not (y0 < y_last < y1) or not (x0 < x_last < x1):
        raise ValueError("XY evaluation grid bounds collapsed in float64 precision")
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        spans = (
            float(y1 - y0),
            float(y_last - y0),
            float(y_ext_hi - y_ext_lo),
            float(x1 - x0),
            float(x_last - x0),
            float(x_ext_hi - x_ext_lo),
        )
    if not all(np.isfinite(s) and s > 0.0 for s in spans):
        raise ValueError("XY coordinate or extent span overflowed float64")
    # Compute every grid sample in exact rational arithmetic before rounding ONCE to float64,
    # guaranteeing <= 0.5 ULP (<= 0.5e-6 native pixels) error on every sample and extent edge.
    y_step_ex = (y_last_ex - y0_ex) / Fraction(n_y - 1, 1)
    x_step_ex = (x_last_ex - x0_ex) / Fraction(n_x - 1, 1)
    ys = np.array([float(y0_ex + i * y_step_ex) for i in range(n_y)], dtype=np.float64)
    xs = np.array([float(x0_ex + i * x_step_ex) for i in range(n_x)], dtype=np.float64)
    if not np.all(np.isfinite(ys)) or not np.all(np.diff(ys) > 0.0):
        raise ValueError("Y evaluation grid coordinates collapsed or became non-monotonic in float64")
    if not np.all(np.isfinite(xs)) or not np.all(np.diff(xs) > 0.0):
        raise ValueError("X evaluation grid coordinates collapsed or became non-monotonic in float64")
    return ys, xs, y0, y1, x0, x1


def pixel_center_extent(
    x0: float | Fraction,
    x1: float | Fraction,
    y0: float | Fraction,
    y1: float | Fraction,
    scale_x: float | Fraction = 1.0,
    scale_y: float | Fraction | None = None,
) -> list[float]:
    """Return Matplotlib ``imshow(..., origin='upper')`` extent placing pixel ``(i, j)`` center at ``(y0 + i*scale_y, x0 + j*scale_x)``.

    Matplotlib maps ``(H, W)`` pixel centers to ``left + (j + 0.5) * pixel_w`` and
    ``top + (i + 0.5) * pixel_h``, so shifting outer edges by ``-0.5 * scale`` in exact rational
    arithmetic before rounding once to ``float64`` aligns zero-indexed CT voxel centers identically
    with ``umbilicus``, ``same_windings``, ``.tifxyz`` traces, and contour grids.
    """
    f_x0 = _to_exact_fraction(x0, "x0", "pixel_center_extent", reject_lossy_int=True)
    f_x1 = _to_exact_fraction(x1, "x1", "pixel_center_extent", reject_lossy_int=True)
    f_y0 = _to_exact_fraction(y0, "y0", "pixel_center_extent", reject_lossy_int=True)
    f_y1 = _to_exact_fraction(y1, "y1", "pixel_center_extent", reject_lossy_int=True)
    f_sx = _to_exact_fraction(scale_x, "scale_x", "pixel_center_extent", reject_lossy_int=True)
    f_sy = f_sx if scale_y is None else _to_exact_fraction(scale_y, "scale_y", "pixel_center_extent", reject_lossy_int=True)
    if f_sx <= 0 or f_sy <= 0:
        raise ValueError(f"pixel_center_extent scales must be positive, got scale_x={scale_x}, scale_y={scale_y}")
    if f_x1 <= f_x0 or f_y1 <= f_y0:
        raise ValueError(f"pixel_center_extent requires x1 > x0 and y1 > y0, got x=[{x0},{x1}], y=[{y0},{y1}]")
    try:
        fx0, fx1, fy0, fy1 = float(f_x0), float(f_x1), float(f_y0), float(f_y1)
        edges = [
            float(f_x0 - f_sx / 2),
            float(f_x1 - f_sx / 2),
            float(f_y1 - f_sy / 2),
            float(f_y0 - f_sy / 2),
        ]
    except OverflowError as exc:
        raise ValueError("pixel_center_extent edges overflowed float64") from exc
    if not all(np.isfinite(v) for v in (*edges, fx0, fx1, fy0, fy1)):
        raise ValueError(f"pixel_center_extent produced non-finite edges: {edges}")
    max_x_mag = max(abs(fx0), abs(fx1), abs(edges[0]), abs(edges[1]))
    max_y_mag = max(abs(fy0), abs(fy1), abs(edges[2]), abs(edges[3]))
    if Fraction(math.ulp(max_x_mag)) > f_sx / Fraction(1_000_000, 1):
        raise ValueError("pixel_center_extent X pixel centers/edges cannot be represented to sub-pixel precision in float64")
    if Fraction(math.ulp(max_y_mag)) > f_sy / Fraction(1_000_000, 1):
        raise ValueError("pixel_center_extent Y pixel centers/edges cannot be represented to sub-pixel precision in float64")
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        x_span = float(edges[1] - edges[0])
        y_span = float(edges[2] - edges[3])
    if not np.isfinite(x_span) or x_span <= 0.0 or not np.isfinite(y_span) or y_span <= 0.0:
        raise ValueError(f"pixel_center_extent span overflowed or collapsed in float64: x_span={x_span}, y_span={y_span}")
    return edges


def _coords_1d_to_float64_exact(arr_like: object, name: str) -> np.ndarray:
    arr = np.asarray(arr_like)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name} must be a non-empty 1D coordinate array, got shape {arr.shape}")
    if arr.dtype == np.bool_:
        raise ValueError(f"{name} must not have boolean dtype")
    if np.issubdtype(arr.dtype, np.integer):
        if np.issubdtype(arr.dtype, np.unsignedinteger):
            if np.any(arr > _MAX_EXACT_FLOAT64_INT):
                raise ValueError(f"{name} integer coordinate exceeds exact float64 precision (> 2^53)")
        else:
            if np.any((arr > _MAX_EXACT_FLOAT64_INT) | (arr < -_MAX_EXACT_FLOAT64_INT)):
                raise ValueError(f"{name} integer coordinate exceeds exact float64 precision (|v| > 2^53)")
        out = arr.astype(np.float64)
    elif arr.dtype in (np.float16, np.float32, np.float64):
        out = arr.astype(np.float64, copy=False)
    else:
        raise ValueError(f"Unsupported or potentially lossy coordinate dtype for {name}: {arr.dtype}")
    if not np.all(np.isfinite(out)):
        raise ValueError(f"Non-finite {name} passed to sample_mask_pixel_centers")
    return out


def _nearest_mask_indices_1d(coords: np.ndarray, origin: Fraction, scale: Fraction, size: int) -> np.ndarray:
    idx = np.empty(coords.size, dtype=np.int64)
    limit = Fraction(10**15, 1)
    for k, c in enumerate(coords.tolist()):
        q = (Fraction(float(c)) - origin) / scale
        if abs(q) > limit:
            raise ValueError("Mask coordinate index exceeds safe integer range in sample_mask_pixel_centers")
        r = int(round(q))
        if r < 0:
            idx[k] = 0
        elif r >= size:
            idx[k] = size - 1
        else:
            idx[k] = r
    return idx


def sample_mask_uniform_grid(mask: np.ndarray, n_y: int, n_x: int) -> np.ndarray:
    """Nearest-neighbor sample a 2D boolean mask at ``n_y x n_x`` exact rational pixel-center positions spanning ``[0, H-1] x [0, W-1]``.

    Because any affine transform ``y(i) = ty + (y2_0 + q_i) * sy`` maps uniform grid index ``i``
    to exact rational crop coordinate ``q_i = Fraction(i * (H - 1), n_y - 1)`` identically,
    deriving mask indices directly from ``q_i`` eliminates float64 coordinate rounding at
    half-pixel ties for arbitrary decimal origins and scales.
    """
    m = np.asarray(mask, dtype=bool)
    if m.ndim != 2 or m.shape[0] < 2 or m.shape[1] < 2:
        raise ValueError(f"mask must be a 2D array with shape >= (2, 2), got {m.shape}")
    if (
        isinstance(n_y, bool)
        or isinstance(n_x, bool)
        or not isinstance(n_y, int)
        or not isinstance(n_x, int)
        or n_y < 2
        or n_x < 2
    ):
        raise ValueError(f"n_y and n_x must be integers >= 2, got ({n_y!r}, {n_x!r})")
    ny, nx = m.shape
    iy = np.array([int(round(Fraction(i * (ny - 1), n_y - 1))) for i in range(n_y)], dtype=np.int64)
    ix = np.array([int(round(Fraction(j * (nx - 1), n_x - 1))) for j in range(n_x)], dtype=np.int64)
    return m[np.ix_(iy, ix)]


def sample_mask_pixel_centers(
    mask: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    *,
    x0: float | int | Fraction,
    y0: float | int | Fraction,
    scale_x: float | int | Fraction = 1.0,
    scale_y: float | int | Fraction | None = None,
) -> np.ndarray:
    """Nearest-neighbor sample a 2D boolean mask whose pixel ``(i, j)`` center sits at ``(y0 + i*scale_y, x0 + j*scale_x)``."""
    f_x0 = _to_exact_fraction(x0, "x0", "sample_mask_pixel_centers", reject_lossy_int=True)
    f_y0 = _to_exact_fraction(y0, "y0", "sample_mask_pixel_centers", reject_lossy_int=True)
    f_sx = _to_exact_fraction(scale_x, "scale_x", "sample_mask_pixel_centers", reject_lossy_int=True)
    f_sy = f_sx if scale_y is None else _to_exact_fraction(scale_y, "scale_y", "sample_mask_pixel_centers", reject_lossy_int=True)
    if f_sx <= 0 or f_sy <= 0:
        raise ValueError(f"Invalid mask sampling transform: x0={x0}, y0={y0}, scale_x={scale_x}, scale_y={scale_y}")
    try:
        sx, sy, fx0, fy0 = float(f_sx), float(f_sy), float(f_x0), float(f_y0)
    except OverflowError as exc:
        raise ValueError("Mask sampling transform overflowed float64") from exc
    if not all(np.isfinite(v) for v in (sx, sy, fx0, fy0)) or sx <= 0.0 or sy <= 0.0:
        raise ValueError(f"Invalid mask sampling transform: x0={x0}, y0={y0}, scale_x={sx}, scale_y={sy}")
    m = np.asarray(mask, dtype=bool)
    if m.ndim != 2 or m.shape[0] == 0 or m.shape[1] == 0:
        raise ValueError(f"mask must be a non-empty 2D array, got shape {m.shape}")
    ny, nx = m.shape
    xs_arr = _coords_1d_to_float64_exact(xs, "xs")
    ys_arr = _coords_1d_to_float64_exact(ys, "ys")
    max_x_mag = max(abs(fx0), float(np.max(np.abs(xs_arr))))
    max_y_mag = max(abs(fy0), float(np.max(np.abs(ys_arr))))
    if Fraction(math.ulp(max_x_mag)) > f_sx / Fraction(1_000_000, 1):
        raise ValueError("X coordinates cannot be represented to sub-pixel precision in float64 for mask sampling")
    if Fraction(math.ulp(max_y_mag)) > f_sy / Fraction(1_000_000, 1):
        raise ValueError("Y coordinates cannot be represented to sub-pixel precision in float64 for mask sampling")
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        ix_chk = (xs_arr - fx0) / sx
        iy_chk = (ys_arr - fy0) / sy
    if not np.all(np.isfinite(iy_chk)) or not np.all(np.isfinite(ix_chk)):
        raise ValueError("Non-finite intermediate coordinate index in sample_mask_pixel_centers (span overflow)")
    ix = _nearest_mask_indices_1d(xs_arr, f_x0, f_sx, nx)
    iy = _nearest_mask_indices_1d(ys_arr, f_y0, f_sy, ny)
    return m[np.ix_(iy, ix)]


@contextlib.contextmanager
def _scoped_disable_apex():
    """Temporarily block optional ``apex`` probe during ROCm spiral-fitting import, then restore ``sys.modules``."""
    had_apex = "apex" in sys.modules
    prev_apex = sys.modules.get("apex")
    if not had_apex:
        sys.modules["apex"] = None  # type: ignore[assignment]
    try:
        yield
    finally:
        if had_apex:
            sys.modules["apex"] = prev_apex  # type: ignore[assignment]
        else:
            sys.modules.pop("apex", None)


def eval_spiral_xy_grid(
    sf,
    ckpt_path: Path,
    umb_path: Path,
    z_l0: float,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    step: int = 8,
):
    import torch
    from scripts.render_ct_comparisons import load_spiral_model, spiral_quantities

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_spiral_model(sf, ckpt_path, label=ckpt_path.parent.name, umbilicus_path=umb_path, device=device)
    ys = np.arange(y0, y1, step, dtype=np.float64)
    xs = np.arange(x0, x1, step, dtype=np.float64)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    pts = np.stack([np.full_like(yy, z_l0), yy, xx], axis=-1).reshape(-1, 3)

    w_out = np.empty(pts.shape[0], dtype=np.float32)
    bs = 65536
    with torch.no_grad():
        for i in range(0, pts.shape[0], bs):
            samp = spiral_quantities(model, pts[i : i + bs], device)
            w_out[i : i + bs] = samp.winding.astype(np.float32)
    return ys, xs, w_out.reshape(yy.shape)


def extract_masked_integer_contours(
    xs: np.ndarray,
    ys: np.ndarray,
    w_grid: np.ndarray,
    fg_mask_grid: np.ndarray | None = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Extract branch-cut-free, crossing-aware integer winding iso-contours in world (x, y).

    Contours unmasked ``sin(2*pi*W) == 0`` via :func:`extract_integer_winding_contours`
    (never pre-masking grid vertices with ``cos(2*pi*W) > 0`` before interpolation, which
    would drop genuine crossings near steep cells or introduce spurious artifacts),
    classifies interpolated vertices to integer winding levels only, and splits polylines
    outside ``fg_mask_grid`` after extraction.
    """
    xs_arr = np.asarray(xs, dtype=np.float64)
    ys_arr = np.asarray(ys, dtype=np.float64)
    w_arr = np.asarray(w_grid, dtype=np.float64)
    if xs_arr.ndim != 1 or ys_arr.ndim != 1 or xs_arr.size < 2 or ys_arr.size < 2:
        raise ValueError(f"xs and ys must be 1D arrays with >=2 coordinates, got {xs_arr.shape}, {ys_arr.shape}")
    if not np.all(np.isfinite(xs_arr)) or not np.all(np.diff(xs_arr) > 0.0):
        raise ValueError("xs coordinates must be finite and strictly increasing")
    if not np.all(np.isfinite(ys_arr)) or not np.all(np.diff(ys_arr) > 0.0):
        raise ValueError("ys coordinates must be finite and strictly increasing")
    if w_arr.shape != (ys_arr.size, xs_arr.size):
        raise ValueError(f"w_grid shape {w_arr.shape} != ({ys_arr.size}, {xs_arr.size})")

    raw_contours = extract_integer_winding_contours(w_arr, min_points=2)
    mask_arr = None
    if fg_mask_grid is not None:
        mask_arr = np.asarray(fg_mask_grid, dtype=bool)
        if mask_arr.shape != w_arr.shape:
            raise ValueError(f"fg_mask_grid shape {mask_arr.shape} != w_grid shape {w_arr.shape}")
    ny, nx = w_arr.shape
    x_idx = np.arange(nx, dtype=np.float64)
    y_idx = np.arange(ny, dtype=np.float64)

    polylines: list[tuple[np.ndarray, np.ndarray]] = []
    for segs in raw_contours.values():
        for seg in segs:
            px = seg[:, 0]
            py = seg[:, 1]
            if mask_arr is not None:
                iy = np.clip(np.round(py).astype(np.int64), 0, ny - 1)
                ix = np.clip(np.round(px).astype(np.int64), 0, nx - 1)
                keep = mask_arr[iy, ix]
                if not np.any(keep):
                    continue
                # Split into contiguous in-mask runs of length >= 2
                idx = np.flatnonzero(keep)
                splits = np.flatnonzero(np.diff(idx) > 1) + 1
                runs = np.split(idx, splits)
            else:
                runs = [np.arange(len(px))]

            for run in runs:
                if run.size < 2:
                    continue
                wx = np.interp(px[run], x_idx, xs_arr)
                wy = np.interp(py[run], y_idx, ys_arr)
                polylines.append((wx, wy))
    return polylines


def draw_iso_contours(ax, xs, ys, w_grid, fg_mask_grid=None, color_main="#22d3ee", lw=1.05, alpha=0.92):
    """Plot crossing-aware, branch-cut-free integer winding iso-contours masked to scroll tissue."""
    for wx, wy in extract_masked_integer_contours(xs, ys, w_grid, fg_mask_grid=fg_mask_grid):
        ax.plot(wx, wy, color=color_main, linewidth=lw, alpha=alpha, solid_capstyle="round")


def _inspect_png_ihdr(path: Path) -> tuple[int, int]:
    """Return ``(bit_depth, color_type)`` from a validated 13-byte PNG IHDR chunk with CRC32 check."""
    with open(path, "rb") as fh:
        hdr = fh.read(33)
    if not hdr.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError(f"Expected PNG binary ink mask (missing PNG signature) in {path}")
    if len(hdr) < 33:
        raise ValueError(f"Truncated PNG IHDR header in {path}")
    ihdr_len = struct.unpack(">I", hdr[8:12])[0]
    if ihdr_len != 13 or hdr[12:16] != b"IHDR":
        raise ValueError(f"Malformed PNG IHDR chunk in {path} (len={ihdr_len}, type={hdr[12:16]!r})")
    expected_crc = struct.unpack(">I", hdr[29:33])[0]
    actual_crc = zlib.crc32(hdr[12:29]) & 0xFFFFFFFF
    if actual_crc != expected_crc:
        raise ValueError(f"Corrupt PNG IHDR CRC32 in {path}: got 0x{actual_crc:08x}, expected 0x{expected_crc:08x}")
    width, height = struct.unpack(">II", hdr[16:24])
    if width == 0 or height == 0:
        raise ValueError(f"Invalid zero PNG dimensions ({width}x{height}) in {path}")
    compression, filt, interlace = hdr[26], hdr[27], hdr[28]
    if compression != 0 or filt != 0 or interlace not in (0, 1):
        raise ValueError(
            f"Unsupported PNG IHDR flags (compression={compression}, filter={filt}, interlace={interlace}) in {path}"
        )
    return int(hdr[24]), int(hdr[25])


def decode_binary_ink_mask(
    mask_png_path: Path,
    *,
    max_pixels: int = TRUSTED_STRIP_MAX_PIXELS,
) -> np.ndarray:
    """Decode a binary ink mask PNG into a 2D boolean array across supported encodings.

    Requires a valid PNG signature and inspects PNG ``IHDR`` bit depth and color type before
    Pillow decoding (explicitly rejecting non-PNG files, 16-bit multichannel PNGs that Pillow
    truncates to 8-bit, non-binary 2/4-bit depths, and PNG ``tRNS`` transparency metadata).
    Supports 1-bit grayscale, 8-bit ``0/1`` or ``0/255`` (grayscale, grayscale-identical ``RGB``,
    and opaque ``RGBA``/``LA``), and 16-bit grayscale ``0/1`` or ``0/65535`` (including Pillow
    ``mode='I'`` / ``I;16*``), rejecting ambiguous inputs.
    """
    bit_depth, color_type = _inspect_png_ihdr(mask_png_path)
    is_16bit_gray = False
    if color_type == 0:
        if bit_depth not in (1, 8, 16):
            raise ValueError(
                f"Unsupported grayscale PNG bit depth {bit_depth} in {mask_png_path} (expected 1, 8, or 16)"
            )
        is_16bit_gray = bit_depth == 16
    elif color_type in (2, 4, 6):
        if bit_depth != 8:
            raise ValueError(
                f"Unsupported {bit_depth}-bit multichannel PNG (color_type={color_type}) in {mask_png_path}; "
                "Pillow truncates >8-bit multichannel PNGs to 8-bit"
            )
    else:
        raise ValueError(f"Unsupported PNG color_type={color_type} in {mask_png_path}")

    with _scoped_pillow_limit(max_pixels):
        with Image.open(mask_png_path) as img:
            if img.format != "PNG":
                raise ValueError(f"Expected PNG binary ink mask in {mask_png_path}, got format {img.format!r}")
            w, h = img.size
            if w * h > max_pixels:
                raise ValueError(f"Mask {mask_png_path} exceeds trusted pixel bound ({w}x{h} > {max_pixels})")
            if "transparency" in img.info:
                raise ValueError(f"Ambiguous PNG transparency metadata (tRNS) in {mask_png_path}")
            mode = img.mode
            arr = np.asarray(img)

    if mode == "1":
        if arr.ndim != 2:
            raise ValueError(f"Unexpected 1-bit mask shape {arr.shape} in {mask_png_path}")
        return arr.astype(bool, copy=False)

    if mode in ("L", "I", "I;16", "I;16B", "I;16L", "I;16N"):
        ch = arr
    elif mode == "RGB":
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"Unexpected RGB mask shape {arr.shape} in {mask_png_path}")
        if not (np.array_equal(arr[..., 0], arr[..., 1]) and np.array_equal(arr[..., 0], arr[..., 2])):
            raise ValueError(f"Ambiguous non-grayscale RGB ink mask in {mask_png_path}")
        ch = arr[..., 0]
    elif mode == "RGBA":
        if arr.ndim != 3 or arr.shape[2] != 4:
            raise ValueError(f"Unexpected RGBA mask shape {arr.shape} in {mask_png_path}")
        if not np.all(arr[..., 3] == 255):
            raise ValueError(f"Ambiguous non-opaque RGBA ink mask in {mask_png_path}")
        if not (np.array_equal(arr[..., 0], arr[..., 1]) and np.array_equal(arr[..., 0], arr[..., 2])):
            raise ValueError(f"Ambiguous non-grayscale RGBA ink mask in {mask_png_path}")
        ch = arr[..., 0]
    elif mode == "LA":
        if arr.ndim != 3 or arr.shape[2] != 2:
            raise ValueError(f"Unexpected LA mask shape {arr.shape} in {mask_png_path}")
        if not np.all(arr[..., 1] == 255):
            raise ValueError(f"Ambiguous non-opaque LA ink mask in {mask_png_path}")
        ch = arr[..., 0]
    else:
        raise ValueError(f"Unsupported ink mask image mode {mode!r} in {mask_png_path}")

    if ch.ndim != 2 or not np.issubdtype(ch.dtype, np.integer):
        raise ValueError(f"Unsupported ink mask array shape/dtype {ch.shape}/{ch.dtype} in {mask_png_path}")
    uniq = set(np.unique(ch).tolist())
    if uniq <= {0}:
        return np.zeros(ch.shape, dtype=bool)
    if uniq <= {0, 1}:
        return ch == 1
    if is_16bit_gray:
        if uniq <= {0, 65535}:
            return ch == 65535
    else:
        if uniq <= {0, 255}:
            return ch == 255
    raise ValueError(f"Ambiguous or unsupported ink mask pixel encoding in {mask_png_path}: unique={sorted(uniq)[:10]}")


def render_high_contrast_ink(strip_jpg_path: Path, mask_png_path: Path, ix0: int, ix1: int) -> np.ndarray:
    """Darkened CT papyrus strip + high-contrast red/gold Dataset001_Ink foreground detections."""
    bg_full = open_trusted_image_array(strip_jpg_path, mode="L")
    ink_full = decode_binary_ink_mask(mask_png_path)
    if bg_full.shape != ink_full.shape:
        raise ValueError(f"Full papyrus strip shape {bg_full.shape} != full ink mask shape {ink_full.shape}")
    width = int(bg_full.shape[1])
    if isinstance(ix0, bool) or isinstance(ix1, bool) or not isinstance(ix0, int) or not isinstance(ix1, int):
        raise ValueError(f"Ink crop bounds ix0/ix1 must be integers, got ({ix0!r}, {ix1!r})")
    if not (0 <= ix0 < ix1 <= width):
        raise ValueError(f"Ink crop bounds [{ix0}, {ix1}) out of range for full width {width}")
    bg = bg_full[:, ix0:ix1]
    ink_bin = ink_full[:, ix0:ix1]

    bg_n = pct_norm(bg, 2.0, 99.0) * 0.72
    rgb = np.stack([bg_n, bg_n, bg_n], axis=-1)

    halo = ndimage.binary_dilation(ink_bin, iterations=2) & (~ink_bin)
    rgb[halo] = np.clip(rgb[halo] * 0.35 + np.array([1.0, 0.72, 0.05]) * 0.65, 0.0, 1.0)
    rgb[ink_bin] = np.array([1.0, 0.22, 0.12])
    return (rgb * 255).astype(np.uint8)


def select_symmetric_ink_window(mask_a: Path, mask_b: Path, win_w: int = 3800) -> tuple[int, int]:
    """Method-neutral window selection: maximizes total combined foreground (mask_a + mask_b)."""
    if isinstance(win_w, bool) or not isinstance(win_w, int) or win_w < 1:
        raise ValueError(f"win_w must be a positive integer, got {win_w!r}")
    ma = decode_binary_ink_mask(mask_a)
    mb = decode_binary_ink_mask(mask_b)
    w = min(ma.shape[1], mb.shape[1])
    if w <= win_w:
        return 0, w
    # Strictly symmetric in (a, b): swapping arms yields the exact same window.
    col_comb = ma[:, :w].sum(axis=0, dtype=np.int64) + mb[:, :w].sum(axis=0, dtype=np.int64)
    cs = np.cumsum(np.insert(col_comb, 0, 0))
    sums = cs[win_w:] - cs[:-win_w]
    best_x = int(np.argmax(sums))
    return best_x, best_x + win_w


def select_symmetric_fiber_window(
    pap_a: np.ndarray, pap_b: np.ndarray, crop_h: int = 1100, crop_w: int = 2400, min_fill_thresh: float = 0.90
) -> tuple[int, int, int, int]:
    """Method-neutral window selection over sampled in-bounds candidates.

    Evaluates shared pixel-coordinate windows at horizontal offsets sampled with a 10%
    edge margin (``margin = min(pw // 10, max_x // 2)``) and 400-px stride inside
    ``[0, pw - cw]`` (strictly symmetric under swapping ``pap_a`` and ``pap_b``).
    Sampled candidates meeting ``min(fill_a, fill_b) >= min_fill_thresh`` (default
    ``0.90`` per arm) are ranked by ``0.5 * (tex_a + tex_b) + 25.0 * min_fill``; if no
    sampled candidate reaches ``min_fill_thresh``, falls back explicitly to the sampled
    in-bounds candidate maximizing ``(min_fill, mean_tex)``.
    """
    ph = min(pap_a.shape[0], pap_b.shape[0])
    pw = min(pap_a.shape[1], pap_b.shape[1])
    ch, cw = min(crop_h, ph), min(crop_w, pw)
    cy0 = max(0, (ph - ch) // 2)
    max_x = max(0, pw - cw)
    if max_x == 0:
        return cy0, ch, 0, cw

    margin = min(pw // 10, max_x // 2)
    xs = list(range(margin, max_x - margin + 1, 400))
    if not xs:
        xs = [0, max_x] if max_x > 0 else [0]

    best_qual: tuple[float, int] | None = None
    best_fallback: tuple[float, float, int] | None = None
    for cx in xs:
        pa = pap_a[cy0 : cy0 + ch, cx : cx + cw].astype(np.float32)
        pb = pap_b[cy0 : cy0 + ch, cx : cx + cw].astype(np.float32)
        min_fill = min(float((pa > 20).mean()), float((pb > 20).mean()))
        tex_a = float(np.std(np.diff(pa, axis=1)) + np.std(np.diff(pa, axis=0)))
        tex_b = float(np.std(np.diff(pb, axis=1)) + np.std(np.diff(pb, axis=0)))
        mean_tex = 0.5 * (tex_a + tex_b)
        fb = (min_fill, mean_tex, -cx)
        if best_fallback is None or fb > best_fallback:
            best_fallback = fb
        if min_fill >= min_fill_thresh:
            score = mean_tex + 25.0 * min_fill
            cand = (score, -cx)
            if best_qual is None or cand > best_qual:
                best_qual = cand

    if best_qual is not None:
        return cy0, ch, -best_qual[1], cw
    assert best_fallback is not None
    return cy0, ch, -best_fallback[2], cw


def load_tifxyz_slice_traces(
    seg_dir: Path,
    z_target: float,
    z_tol: float = 18.0,
    max_segs: int | None = None,
    *,
    expected_seg_count: int | None = None,
    expected_seg_names: Sequence[str] | None = None,
) -> list[tuple[np.ndarray, np.ndarray, str]]:
    """Load every public reference ``.tifxyz`` segment with >=1 finite vertex in ``|z - z_target| <= z_tol``.

    Validates that the segment directory is non-empty, matches any authoritative manifest
    (``expected_seg_count`` and/or ``expected_seg_names``), and contains complete ``z.tif``,
    ``y.tif``, and ``x.tif`` components in every non-hidden segment subdirectory.
    """
    seg_root = Path(seg_dir)
    if not seg_root.is_dir():
        raise ValueError(f"Missing .tifxyz reference segment directory: {seg_root}")
    seg_dirs = [sd for sd in sorted(seg_root.iterdir()) if sd.is_dir() and not sd.name.startswith(".")]
    if not seg_dirs:
        raise ValueError(f"Empty .tifxyz reference segment inventory in {seg_root}")
    if expected_seg_names is not None:
        exp_set = set(expected_seg_names)
        if len(exp_set) != len(expected_seg_names):
            raise ValueError("Duplicate entries in expected_seg_names manifest")
        found_set = {sd.name for sd in seg_dirs}
        missing_dirs = sorted(exp_set - found_set)
        unexpected_dirs = sorted(found_set - exp_set)
        if missing_dirs or unexpected_dirs:
            parts = []
            if missing_dirs:
                parts.append(f"missing={', '.join(missing_dirs)}")
            if unexpected_dirs:
                parts.append(f"unexpected={', '.join(unexpected_dirs)}")
            raise ValueError(f"Reference segment identity mismatch in {seg_root}: {'; '.join(parts)}")
    if expected_seg_count is not None:
        if isinstance(expected_seg_count, bool) or not isinstance(expected_seg_count, int) or expected_seg_count < 1:
            raise ValueError(f"Invalid expected_seg_count: {expected_seg_count!r}")
        if len(seg_dirs) != expected_seg_count:
            raise ValueError(
                f"Reference segment inventory mismatch in {seg_root}: found {len(seg_dirs)}, expected {expected_seg_count}"
            )
    for sd in seg_dirs:
        missing = [fname for fname in ("z.tif", "y.tif", "x.tif") if not (sd / fname).is_file()]
        if missing:
            raise ValueError(f"Incomplete .tifxyz reference segment {sd}: missing {', '.join(missing)}")

    import tifffile

    traces = []
    for sd in seg_dirs:
        zp, yp, xp = sd / "z.tif", sd / "y.tif", sd / "x.tif"
        z = tifffile.imread(str(zp)).astype(np.float64)
        y = tifffile.imread(str(yp)).astype(np.float64)
        x = tifffile.imread(str(xp)).astype(np.float64)
        if not (z.shape == y.shape == x.shape):
            raise ValueError(f"Mismatched .tifxyz shapes in {sd}: z={z.shape}, y={y.shape}, x={x.shape}")
        valid = np.isfinite(z) & np.isfinite(y) & np.isfinite(x) & (z > 0)
        if not np.any(valid):
            continue
        if np.nanmin(z[valid]) > z_target + z_tol or np.nanmax(z[valid]) < z_target - z_tol:
            continue
        hit = valid & (np.abs(z - z_target) <= z_tol)
        if not np.any(hit):
            continue
        traces.append((x[hit], y[hit], sd.name))
        if max_segs is not None and len(traces) >= max_segs:
            break
    return traces


def filter_in_frame_traces(
    traces: list[tuple[np.ndarray, np.ndarray, str]],
    x0: float | int | Fraction,
    x1: float | int | Fraction,
    y0: float | int | Fraction,
    y1: float | int | Fraction,
) -> list[tuple[np.ndarray, np.ndarray, str]]:
    """Clip trace vertices to the exact visible XY frame ``[x0, x1) x [y0, y1)``, keeping every trace with >=1 visible point."""
    f_x0 = _to_exact_fraction(x0, "x0", "filter_in_frame_traces", reject_lossy_int=True)
    f_x1 = _to_exact_fraction(x1, "x1", "filter_in_frame_traces", reject_lossy_int=True)
    f_y0 = _to_exact_fraction(y0, "y0", "filter_in_frame_traces", reject_lossy_int=True)
    f_y1 = _to_exact_fraction(y1, "y1", "filter_in_frame_traces", reject_lossy_int=True)
    if f_x1 <= f_x0 or f_y1 <= f_y0:
        raise ValueError(f"filter_in_frame_traces requires x1 > x0 and y1 > y0, got x=[{x0},{x1}], y=[{y0},{y1}]")
    try:
        fx0, fx1, fy0, fy1 = float(f_x0), float(f_x1), float(f_y0), float(f_y1)
    except OverflowError as exc:
        raise ValueError("filter_in_frame_traces bounds overflowed float64") from exc
    if not all(np.isfinite(v) for v in (fx0, fx1, fy0, fy1)):
        raise ValueError("filter_in_frame_traces bounds are non-finite")
    x0_lo, x0_hi = math.nextafter(fx0, -math.inf), math.nextafter(fx0, math.inf)
    x1_lo, x1_hi = math.nextafter(fx1, -math.inf), math.nextafter(fx1, math.inf)
    y0_lo, y0_hi = math.nextafter(fy0, -math.inf), math.nextafter(fy0, math.inf)
    y1_lo, y1_hi = math.nextafter(fy1, -math.inf), math.nextafter(fy1, math.inf)
    visible: list[tuple[np.ndarray, np.ndarray, str]] = []
    for tx, ty, name in traces:
        tx_arr = np.asarray(tx, dtype=np.float64)
        ty_arr = np.asarray(ty, dtype=np.float64)
        finite = np.isfinite(tx_arr) & np.isfinite(ty_arr)
        definitely_in = finite & (tx_arr > x0_hi) & (tx_arr < x1_lo) & (ty_arr > y0_hi) & (ty_arr < y1_lo)
        definitely_out = (~finite) | (tx_arr < x0_lo) | (tx_arr > x1_hi) | (ty_arr < y0_lo) | (ty_arr > y1_hi)
        ambig = np.nonzero((~definitely_in) & (~definitely_out))[0]
        vis = definitely_in.copy()
        for idx in ambig.tolist():
            fx = Fraction(float(tx_arr[idx]))
            fy = Fraction(float(ty_arr[idx]))
            if f_x0 <= fx < f_x1 and f_y0 <= fy < f_y1:
                vis[idx] = True
        if np.any(vis):
            visible.append((tx_arr[vis], ty_arr[vis], name))
    return visible


def load_paris4_3seed_means(results_v4_dir: Path, repo_results_dir: Path) -> dict[str, float]:
    """Load exact paired 3-seed means dynamically from committed results JSONs."""
    def mean_arm(prefix: str) -> dict[str, float]:
        rws, vps, inks, gaps = [], [], [], []
        for s in (0, 1, 2):
            ev = json.loads((results_v4_dir / f"v4_ab_paris4/{prefix}_s{s}/eval_with_vp.json").read_text())
            sk = json.loads((results_v4_dir / f"v4_ab_paris4/{prefix}_s{s}/surface_ink_summary.json").read_text())
            rws.append(float(ev["relative_windings"]["mae_cont"]))
            vps.append(100.0 * float(ev["verified_patches"]["strict"]["satisfied_area_frac"]))
            inks.append(float(sk["ink_detail_metrics"]["fg_area_cm2"]))
            gaps.append(float(sk["ink_detail_metrics"]["line_gap_count"]))
        return {
            "rw": float(np.mean(rws)),
            "vp": float(np.mean(vps)),
            "ink": float(np.mean(inks)),
            "gaps": float(np.mean(gaps)),
        }

    m_raw = mean_arm("fibers_plus_raw")
    m_v4 = mean_arm("fibers_plus_v4")
    # Note: v3.0 released the unchanged v2 isotropic winding solver (README Section 5 & Section 5 of v4.0),
    # so results/phercparis4_v2_ablations.json is the canonical 3-seed paired v3.0 fit_spiral.py baseline.
    v3_v2 = json.loads((repo_results_dir / "phercparis4_v2_ablations.json").read_text())
    v3_vp = 100.0 * float(v3_v2["summary_by_arm"]["fibers_plus_windsync"]["vp_strict_area_frac"]["mean"])
    return {
        "raw_rw": m_raw["rw"],
        "v4_rw": m_v4["rw"],
        "raw_vp": m_raw["vp"],
        "v3_vp": v3_vp,
        "v4_vp": m_v4["vp"],
        "raw_ink": m_raw["ink"],
        "v4_ink": m_v4["ink"],
        "ink_pct": 100.0 * (m_v4["ink"] / m_raw["ink"] - 1.0),
        "raw_gaps": m_raw["gaps"],
        "v4_gaps": m_v4["gaps"],
        "gaps_pct": 100.0 * (m_v4["gaps"] / m_raw["gaps"] - 1.0),
    }


def load_0332_2seed_means(results_v4_dir: Path, repo_results_dir: Path) -> dict[str, float]:
    """Load 2-seed PHerc0332 Pure summary means from committed results JSONs.

    Note on baseline provenance (matches README v4.0 Section 6): raw fixed-turn ink combines
    seed 0 from ``v3_0332_ink_s0/pure_raw_a1_surface_ink_summary.json`` and seed 1 from
    ``v4_ab_0332/pure_raw_s1/surface_ink_summary.json`` (cross-run baseline re-renders of the
    same raw winding geometry), while raw jump rates come from ``pherc0332_track3_v2/pure_raw_s{0,1}``.
    """
    r0_ink = json.loads((results_v4_dir / "v3_0332_ink_s0/pure_raw_a1_surface_ink_summary.json").read_text())
    r1_ink = json.loads((results_v4_dir / "v4_ab_0332/pure_raw_s1/surface_ink_summary.json").read_text())
    v0_ink = json.loads((results_v4_dir / "v4_ab_0332/pure_v4_s0/surface_ink_summary.json").read_text())
    v1_ink = json.loads((results_v4_dir / "v4_ab_0332/pure_v4_s1/surface_ink_summary.json").read_text())
    raw_ink = 0.5 * (float(r0_ink["ink_detail_metrics"]["fg_area_cm2"]) + float(r1_ink["ink_detail_metrics"]["fg_area_cm2"]))
    v4_ink = 0.5 * (float(v0_ink["ink_detail_metrics"]["fg_area_cm2"]) + float(v1_ink["ink_detail_metrics"]["fg_area_cm2"]))

    raw_j = [
        float(json.loads((repo_results_dir / f"pherc0332_track3_v2/pure_raw_s{s}/eval_0332.json").read_text())["slice_lines"]["windows"]["all"]["jumps_per_1k"])
        for s in (0, 1)
    ]
    v4_j = [
        float(json.loads((results_v4_dir / f"v4_ab_0332/pure_v4_s{s}/eval_0332.json").read_text())["slice_lines"]["windows"]["all"]["jumps_per_1k"])
        for s in (0, 1)
    ]
    rj_mean = float(np.mean(raw_j))
    vj_mean = float(np.mean(v4_j))
    return {
        "raw_ink": raw_ink,
        "v4_ink": v4_ink,
        "ink_pct": 100.0 * (v4_ink / raw_ink - 1.0),
        "raw_jumps": rj_mean,
        "v4_jumps": vj_mean,
        "jumps_pct": 100.0 * (vj_mean / rj_mean - 1.0),
    }


def format_same_windings_legend_label(z_proj_tol: float, n_pts_plotted: int, n_collections: int) -> str:
    return f"same_windings (|Δz|≤{int(z_proj_tol)}, in-frame: {int(n_pts_plotted)} pts, {int(n_collections)} collections)"


def format_ref_segments_legend_label(z_trace_tol: float, in_frame_traces: int) -> str:
    return f"Public ref .tifxyz (|Δz|≤{int(z_trace_tol)}: {int(in_frame_traces)} ref segs)"


def build_plate1_paris4(
    work_root: Path,
    results_v4_dir: Path,
    repo_results_dir: Path,
    spiral_fitting_dir: Path,
    out_path: Path,
) -> None:
    import zarr
    from scripts.eval_spiral_checkpoint import _import_spiral_fitting
    from vesuvius_windsync.io import load_umbilicus

    with _scoped_disable_apex():
        sf = _import_spiral_fitting(spiral_fitting_dir)
    umb_path = work_root / "data/PHercParis4/umbilicus.json"
    umb = load_umbilicus(umb_path)
    # Level 2 of PHercParis4_20260411134726.zarr has shape [18946, 8174, 8174] (~9.6 um),
    # which is the exact 1:1 coordinate frame of umbilicus.json, same_windings.json, and fit_spiral.py.
    ct_z = zarr.open(str(work_root / "data/v3_volumes/PHercParis4_20260411134726.zarr/2"), mode="r")

    ckpt_raw = work_root / "out/v4_ab_paris4/fibers_plus_raw_s0/checkpoint_fitted.ckpt"
    ckpt_v4 = work_root / "out/v4_ab_paris4/fibers_plus_v4_s0/checkpoint_fitted.ckpt"

    sw_pts = {}
    sw = json.loads((work_root / "data/PHercParis4/same_windings.json").read_text())
    for cid, cobj in sw["collections"].items():
        pts = cobj.get("points", {})
        arr = []
        for p in (pts.values() if isinstance(pts, dict) else pts):
            pos = p.get("p")
            if pos and len(pos) == 3:
                arr.append([pos[2], pos[1], pos[0]])  # [z, y, x]
        if arr:
            sw_pts[cid] = np.array(arr, dtype=np.float64)

    z_slice = 10343
    z_proj_tol = 30.0
    uy, ux = umb_yx(umb, z_slice)
    half = 1650
    y0, y1 = max(0, int(uy - half)), min(ct_z.shape[1], int(uy + half))
    x0, x1 = max(0, int(ux - half)), min(ct_z.shape[2], int(ux + half))
    ct_xy = np.asarray(ct_z[z_slice, y0:y1, x0:x1])
    ct_xy_norm = pct_norm(ct_xy) * 0.85
    fg_xy = scroll_foreground_mask(ct_xy, threshold=18.0, dilate_px=12)

    step = 8
    ys_r, xs_r, w_raw = eval_spiral_xy_grid(sf, ckpt_raw, umb_path, float(z_slice), y0, y1, x0, x1, step=step)
    ys_v, xs_v, w_v4 = eval_spiral_xy_grid(sf, ckpt_v4, umb_path, float(z_slice), y0, y1, x0, x1, step=step)
    fg_grid = sample_mask_pixel_centers(fg_xy, xs_r, ys_r, x0=float(x0), y0=float(y0), scale_x=1.0, scale_y=1.0)
    p1_extent = pixel_center_extent(float(x0), float(x1), float(y0), float(y1), scale_x=1.0, scale_y=1.0)

    # Symmetric / method-neutral 9.6 um fiber crop selection
    pap_raw_full = open_trusted_image_array(work_root / "out/v4_ab_paris4/fibers_plus_raw_s0/surface_ink/papyrus_9_6um_crop.png")
    pap_v4_full = open_trusted_image_array(work_root / "out/v4_ab_paris4/fibers_plus_v4_s0/surface_ink/papyrus_9_6um_crop.png")
    cy0, ch, best_cx, cw = select_symmetric_fiber_window(pap_raw_full, pap_v4_full, crop_h=1100, crop_w=2400)
    print(f"Plate1 fiber inputs raw={pap_raw_full.shape} v4={pap_v4_full.shape} -> crop y={cy0}..{cy0+ch} x={best_cx}..{best_cx+cw}")
    pap_raw_crop = pct_norm(pap_raw_full[cy0 : cy0 + ch, best_cx : best_cx + cw], 1.5, 98.5)
    pap_v4_crop = pct_norm(pap_v4_full[cy0 : cy0 + ch, best_cx : best_cx + cw], 1.5, 98.5)

    # Symmetric / method-neutral 32 um ink window selection (maximizes raw + v4 combined ink)
    jpg_raw = work_root / "out/v4_ab_paris4/fibers_plus_raw_s0/surface_ink/ink/w020-042_flat.000.jpg"
    jpg_v4 = work_root / "out/v4_ab_paris4/fibers_plus_v4_s0/surface_ink/ink/w020-042_flat.000.jpg"
    mk_raw = work_root / "out/v4_ab_paris4/fibers_plus_raw_s0/surface_ink/ink_metrics/predictions/w020-042_flat_mask.000.png"
    mk_v4 = work_root / "out/v4_ab_paris4/fibers_plus_v4_s0/surface_ink/ink_metrics/predictions/w020-042_flat_mask.000.png"
    ix0, ix1 = select_symmetric_ink_window(mk_raw, mk_v4, win_w=4200)
    print(f"Plate1 ink window x={ix0}..{ix1}")
    ov_raw_crop = render_high_contrast_ink(jpg_raw, mk_raw, ix0, ix1)
    ov_v4_crop = render_high_contrast_ink(jpg_v4, mk_v4, ix0, ix1)

    s_raw = json.loads((results_v4_dir / "v4_ab_paris4/fibers_plus_raw_s0/surface_ink_summary.json").read_text())
    s_v4 = json.loads((results_v4_dir / "v4_ab_paris4/fibers_plus_v4_s0/surface_ink_summary.json").read_text())
    e_raw = json.loads((results_v4_dir / "v4_ab_paris4/fibers_plus_raw_s0/eval_with_vp.json").read_text())
    e_v4 = json.loads((results_v4_dir / "v4_ab_paris4/fibers_plus_v4_s0/eval_with_vp.json").read_text())
    agg = load_paris4_3seed_means(results_v4_dir, repo_results_dir)

    fig = plt.figure(figsize=(16.0, 14.8), dpi=DPI, facecolor="white")
    gs = fig.add_gridspec(
        3,
        2,
        height_ratios=[1.25, 0.85, 0.90],
        hspace=0.30,
        wspace=0.07,
        left=0.025,
        right=0.985,
        top=0.885,
        bottom=0.025,
    )

    fig.suptitle(
        "PHercParis4 Real-Data Side-by-Side: Baseline (Fibers + Raw Winding Model) vs. WindSync v4.0 SINA (Fibers + v4.0)",
        fontsize=13.5,
        fontweight="bold",
        color=SLATE_DARK,
        y=0.972,
    )
    fig.text(
        0.5,
        0.934,
        f"Unmodified ScrollPrize/villa fit_spiral.py (seed 0; symmetric crop selection)  |  3-seed means: strict verified_patches "
        f"{agg['raw_vp']:.2f}% -> {agg['v4_vp']:.2f}% ({agg['v4_vp']-agg['raw_vp']:+.2f} pp vs raw; {agg['v4_vp']-agg['v3_vp']:+.2f} pp vs v3.0)\n"
        f"RW MAE {agg['raw_rw']:.3f} -> {agg['v4_rw']:.3f}w  |  32 µm Dataset001_Ink {agg['raw_ink']:.3f} -> {agg['v4_ink']:.3f} cm² "
        f"({agg['ink_pct']:+.1f}% vs raw)  |  Detected text-line gaps {agg['raw_gaps']:.1f} -> {agg['v4_gaps']:.1f} ({agg['gaps_pct']:+.1f}%)",
        ha="center",
        va="center",
        fontsize=9.0,
        color=SLATE,
        linespacing=1.35,
    )

    palette = ["#fde047", "#f472b6", "#fb923c", "#c084fc", "#facc15"]
    for col, (label, w_grid, ev, c_line, accent) in enumerate(
        [
            ("Baseline: Fibers + Raw Winding Model (s0)", w_raw, e_raw, "#38bdf8", "#94a3b8"),
            ("WindSync v4.0 SINA: Fibers + v4.0 Field (s0)", w_v4, e_v4, "#34d399", EMERALD),
        ]
    ):
        ax = fig.add_subplot(gs[0, col])
        ax.imshow(
            ct_xy_norm,
            cmap="gray",
            origin="upper",
            extent=p1_extent,
            interpolation="bilinear",
            vmin=0.0,
            vmax=1.0,
        )
        draw_iso_contours(
            ax,
            xs_r if col == 0 else xs_v,
            ys_r if col == 0 else ys_v,
            w_grid,
            fg_mask_grid=fg_grid,
            color_main=c_line,
            lw=1.0,
            alpha=0.90,
        )
        ax.plot([ux], [uy], marker="+", markersize=10, markeredgewidth=2.0, color="#f43f5e", zorder=6)

        n_pts_plotted = 0
        ci = 0
        for _cid, pts in sorted(sw_pts.items()):
            in_z = np.abs(pts[:, 0] - z_slice) <= z_proj_tol
            in_xy = (
                (pts[:, 1] >= p1_extent[3])
                & (pts[:, 1] < p1_extent[2])
                & (pts[:, 2] >= p1_extent[0])
                & (pts[:, 2] < p1_extent[1])
            )
            m = in_z & in_xy
            if np.any(m):
                ax.scatter(
                    pts[m, 2],
                    pts[m, 1],
                    s=18,
                    c=palette[ci % len(palette)],
                    edgecolors="black",
                    linewidths=0.45,
                    zorder=5,
                )
                n_pts_plotted += int(m.sum())
                ci += 1
        if col == 0:
            print(
                f"Plate1 same_windings z={z_slice} |dz|<={int(z_proj_tol)} rendered in-frame: "
                f"{n_pts_plotted} pts across {ci} collections"
            )

        rw_mae = ev["relative_windings"]["mae_cont"]
        vp_area = 100.0 * ev["verified_patches"]["strict"]["satisfied_area_frac"]
        sw_med = ev["same_windings"]["median_abs_dw"]
        ax.set_title(
            f"{label}\nCT XY z={z_slice}  |  RW MAE={rw_mae:.3f}w  |  Same-sheet med={sw_med:.3f}w  |  Strict Patch={vp_area:.2f}%",
            fontsize=9.3,
            fontweight="bold",
            color=EMERALD if col == 1 else SLATE_DARK,
            pad=7,
        )
        ax.set_xlim(p1_extent[0], p1_extent[1])
        ax.set_ylim(p1_extent[2], p1_extent[3])
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(accent)
            sp.set_linewidth(2.0 if col == 1 else 1.1)

        handles = [
            Line2D([0], [0], color=c_line, lw=1.8, label="Integer W iso-contours (scroll-masked)"),
            Line2D(
                [0],
                [0],
                marker="o",
                color="w",
                markerfacecolor="#fde047",
                markeredgecolor="black",
                markersize=6.5,
                label=format_same_windings_legend_label(z_proj_tol, n_pts_plotted, ci),
            ),
            Line2D(
                [0],
                [0],
                marker="+",
                color="none",
                markeredgecolor="#f43f5e",
                markeredgewidth=2.0,
                markersize=8,
                label="Umbilicus",
            ),
        ]
        ax.legend(
            handles=handles,
            loc="lower right",
            fontsize=7.8,
            framealpha=0.88,
            facecolor="#0f172a",
            labelcolor="white",
            edgecolor="#334155",
        )

    for col, (label, img, accent) in enumerate(
        [
            (
                f"9.6 µm Unrolled Surface — Fibers + Raw (shared px window x={best_cx}..{best_cx+cw}, ~{(cw*9.6/1000):.1f} mm)",
                pap_raw_crop,
                "#94a3b8",
            ),
            (
                "9.6 µm Unrolled Surface — Fibers + v4.0 SINA (same px window; visible papyrus fibers)",
                pap_v4_crop,
                EMERALD,
            ),
        ]
    ):
        ax = fig.add_subplot(gs[1, col])
        ax.imshow(img, cmap="gray", aspect="auto", interpolation="bilinear")
        ax.set_title(label, fontsize=9.6, fontweight="bold", color=EMERALD if col == 1 else SLATE_DARK, pad=6)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(accent)
            sp.set_linewidth(2.0 if col == 1 else 1.1)

    for col, (label, img, summ, accent) in enumerate(
        [
            (f"32 µm Dataset001_Ink Detections — Fibers + Raw (s0, shared px window x={ix0}..{ix1})", ov_raw_crop, s_raw, "#94a3b8"),
            ("32 µm Dataset001_Ink Detections — Fibers + v4.0 SINA (s0, same px window)", ov_v4_crop, s_v4, EMERALD),
        ]
    ):
        ax = fig.add_subplot(gs[2, col])
        ax.imshow(img, aspect="auto", interpolation="bilinear")
        im = summ["ink_detail_metrics"]
        ax.set_title(
            f"{label}\nFull-strip ink: {im['fg_area_cm2']:.3f} cm²  |  Detected text-line gaps (higher=better): {im['line_gap_count']}  |  Line score: {im['line_score']:.3f}",
            fontsize=9.4,
            fontweight="bold",
            color=EMERALD if col == 1 else SLATE_DARK,
            pad=6,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(accent)
            sp.set_linewidth(2.0 if col == 1 else 1.1)

    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)


def build_plate2_multiscroll(
    work_root: Path,
    results_v4_dir: Path,
    repo_results_dir: Path,
    out_path: Path,
) -> None:
    import zarr
    from vesuvius_windsync.field import WindingField
    from vesuvius_windsync.io import load_umbilicus

    z_trace_tol = 18.0
    v4_summ_doc = json.loads((results_v4_dir / "v4_6scrolls_summary.json").read_text())
    v4_summ = v4_summ_doc["scrolls"]
    fp = v4_summ_doc["frozen_params"]
    v3_ms = json.loads((repo_results_dir / "v3_multiscroll_eval.json").read_text())
    agg0332 = load_0332_2seed_means(results_v4_dir, repo_results_dir)

    fig = plt.figure(figsize=(16.5, 15.5), dpi=DPI, facecolor="white")
    gs = fig.add_gridspec(
        3,
        2,
        height_ratios=[1.02, 1.05, 1.05],
        hspace=0.31,
        wspace=0.07,
        left=0.025,
        right=0.985,
        top=0.885,
        bottom=0.025,
    )

    fig.suptitle(
        "Multi-Scroll Real-Data Comparisons: PHerc0332 (Matched Seed s1) & Radial-Only PHerc0139 / PHerc0800 (v3.0 vs. v4.0 SINA)",
        fontsize=13.0,
        fontweight="bold",
        color=SLATE_DARK,
        y=0.972,
    )
    fig.text(
        0.5,
        0.934,
        f"Frozen hyperparameters across all 6 scrolls (lam_sina={fp['lam_sina']}, beta_rank1={fp['beta_rank1']}, rho_col={fp['rho_col_threshold']}); symmetric crop selection.\n"
        f"Bottom 2 rows overlay all public reference .tifxyz segment traces (yellow, |Δz|≤{int(z_trace_tol)}) on scroll-masked integer winding iso-contours.",
        ha="center",
        va="center",
        fontsize=9.3,
        color=SLATE,
        linespacing=1.35,
    )

    pap_0332_raw = open_trusted_image_array(work_root / "out/v4_ab_0332/pure_raw_s1/surface_ink/papyrus_9_6um_crop.png")
    pap_0332_v4 = open_trusted_image_array(work_root / "out/v4_ab_0332/pure_v4_s1/surface_ink/papyrus_9_6um_crop.png")
    jpg_0332_raw = work_root / "out/v4_ab_0332/pure_raw_s1/surface_ink/ink/w016-036_flat.000.jpg"
    jpg_0332_v4 = work_root / "out/v4_ab_0332/pure_v4_s1/surface_ink/ink/w016-036_flat.000.jpg"
    mk_0332_raw = work_root / "out/v4_ab_0332/pure_raw_s1/surface_ink/ink_metrics/predictions/w016-036_flat_mask.000.png"
    mk_0332_v4 = work_root / "out/v4_ab_0332/pure_v4_s1/surface_ink/ink_metrics/predictions/w016-036_flat_mask.000.png"
    s0332_raw = json.loads((results_v4_dir / "v4_ab_0332/pure_raw_s1/surface_ink_summary.json").read_text())
    s0332_v4 = json.loads((results_v4_dir / "v4_ab_0332/pure_v4_s1/surface_ink_summary.json").read_text())

    cy0, ch, cx, cw = select_symmetric_fiber_window(pap_0332_raw, pap_0332_v4, crop_h=900, crop_w=2200)
    ix0, ix1 = select_symmetric_ink_window(mk_0332_raw, mk_0332_v4, win_w=3600)
    print(f"Plate2 0332 fiber inputs raw={pap_0332_raw.shape} v4={pap_0332_v4.shape} -> crop y={cy0}..{cy0+ch} x={cx}..{cx+cw}, ink x={ix0}..{ix1}")
    ov_0332_raw = render_high_contrast_ink(jpg_0332_raw, mk_0332_raw, ix0, ix1)
    ov_0332_v4 = render_high_contrast_ink(jpg_0332_v4, mk_0332_v4, ix0, ix1)

    for col, (title_prefix, pap_img, ov_img, summ, accent) in enumerate(
        [
            (
                f"PHerc0332 Pure Raw (seed s1; 2-seed mean {agg0332['raw_ink']:.3f} cm², jumps {agg0332['raw_jumps']:.2f}/1k)",
                pap_0332_raw,
                ov_0332_raw,
                s0332_raw,
                "#94a3b8",
            ),
            (
                f"PHerc0332 Pure + v4.0 SINA (seed s1; 2-seed mean {agg0332['v4_ink']:.3f} cm² [{agg0332['ink_pct']:+.1f}%], jumps {agg0332['v4_jumps']:.2f}/1k [{agg0332['jumps_pct']:+.1f}%])",
                pap_0332_v4,
                ov_0332_v4,
                s0332_v4,
                EMERALD,
            ),
        ]
    ):
        sub = gs[0, col].subgridspec(2, 1, height_ratios=[0.46, 0.54], hspace=0.06)
        ax_top = fig.add_subplot(sub[0, 0])
        ax_bot = fig.add_subplot(sub[1, 0])
        ax_top.imshow(pct_norm(pap_img[cy0 : cy0 + ch, cx : cx + cw], 1.5, 98.5), cmap="gray", aspect="auto")
        im = summ["ink_detail_metrics"]
        ax_top.set_title(
            f"{title_prefix}\nTop: 9.6 µm fiber crop  |  Bottom: 32 µm ink crop (full-strip: {im['fg_area_cm2']:.3f} cm², {im['line_gap_count']} line gaps)",
            fontsize=8.5,
            fontweight="bold",
            color=EMERALD if col == 1 else SLATE_DARK,
            pad=6,
        )
        ax_bot.imshow(ov_img, aspect="auto")
        for ax in (ax_top, ax_bot):
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor(accent)
                sp.set_linewidth(1.8 if col == 1 else 1.0)

    scroll_slices = [("PHerc0139", 5120), ("PHerc0800", 11776)]
    for row_idx, (scroll, z_l0) in enumerate(scroll_slices, start=1):
        umb = load_umbilicus(work_root / f"data/v3_unseen/{scroll}/umbilicus.json")
        vol_root = work_root / f"data/v3_unseen/{scroll}/vol.zarr"
        (sz_ex, sy_ex, sx_ex), (tz_ex, ty_ex, tx_ex) = load_ome_zarr_level_transform_exact(vol_root, "2")
        ct_l2 = zarr.open(str(vol_root / "2"), mode="r")
        v3_seg = v3_ms[scroll]["segment_eval"]
        v3_std = float(v3_seg["windsync_median_sheet_std"])
        v3_acc = 100.0 * float(v3_seg["windsync_acc_050w"])
        n_segs_v3 = int(v3_seg["num_segments_eval"])
        v4_seg = v4_summ[scroll]["segments"]
        n_segs_v4 = int(v4_seg["n_seg"])
        if n_segs_v3 != n_segs_v4:
            raise ValueError(f"{scroll} segment-count mismatch: v3={n_segs_v3} vs v4={n_segs_v4}")

        z_l2 = resolve_exact_level_z_index(z_l0, sz_ex, tz_ex, int(ct_l2.shape[0]))
        ct_slice = np.asarray(ct_l2[z_l2])
        fg_l2 = scroll_foreground_mask(ct_slice, threshold=18.0, dilate_px=4)
        ct_norm = pct_norm(ct_slice) * 0.78
        h2, w2 = ct_slice.shape

        nz_y, nz_x = np.nonzero(fg_l2)
        if nz_y.size == 0 or nz_x.size == 0:
            y2_0, y2_1, x2_0, x2_1 = 0, h2, 0, w2
        else:
            y2_0, y2_1 = max(0, int(nz_y.min()) - 18), min(h2, int(nz_y.max()) + 18)
            x2_0, x2_1 = max(0, int(nz_x.min()) - 18), min(w2, int(nz_x.max()) + 18)
        ct_crop = ct_norm[y2_0:y2_1, x2_0:x2_1]
        fg_crop = fg_l2[y2_0:y2_1, x2_0:x2_1]
        # Pixel-center convention derived directly from OME-Zarr .zattrs (scale, translation),
        # evaluated in full float64 with strict monotonicity verification against coordinate collapse.
        ys, xs, y0, y1, x0, x1 = build_xy_eval_grid(
            y2_0, y2_1, x2_0, x2_1, sy=sy_ex, sx=sx_ex, ty=ty_ex, tx=tx_ex, n_y=360, n_x=360
        )
        yy, xx = np.meshgrid(ys, xs, indexing="ij")
        pts = np.stack([np.full_like(yy, float(z_l0)), yy, xx], axis=-1).reshape(-1, 3)

        fg_grid = sample_mask_uniform_grid(fg_crop, n_y=360, n_x=360)
        x_ext_lo_ex = tx_ex + x2_0 * sx_ex - sx_ex / 2
        x_ext_hi_ex = tx_ex + x2_1 * sx_ex - sx_ex / 2
        y_ext_lo_ex = ty_ex + y2_0 * sy_ex - sy_ex / 2
        y_ext_hi_ex = ty_ex + y2_1 * sy_ex - sy_ex / 2
        p2_extent = pixel_center_extent(
            tx_ex + x2_0 * sx_ex,
            tx_ex + x2_1 * sx_ex,
            ty_ex + y2_0 * sy_ex,
            ty_ex + y2_1 * sy_ex,
            scale_x=sx_ex,
            scale_y=sy_ex,
        )
        print(
            f"Plate2 {scroll} L2 transform from .zattrs: "
            f"scale=({_fmt_fraction_safe(sz_ex)},{_fmt_fraction_safe(sy_ex)},{_fmt_fraction_safe(sx_ex)}), "
            f"translation=({_fmt_fraction_safe(tz_ex)},{_fmt_fraction_safe(ty_ex)},{_fmt_fraction_safe(tx_ex)}), "
            f"z_l2={z_l2}"
        )

        f_v3 = WindingField.load(work_root / f"out/v3_multiscroll_dense/{scroll}/winding_field.npz")
        f_v4 = WindingField.load(work_root / f"out/v4_scrolls/{scroll}/winding_field.npz")
        w_v3, _, _ = f_v3.evaluate(pts, umb)
        w_v4, _, _ = f_v4.evaluate(pts, umb)
        w_v3 = w_v3.reshape(yy.shape)
        w_v4 = w_v4.reshape(yy.shape)

        manifest_names = PUBLIC_TIFXYZ_MANIFEST[scroll]
        if len(manifest_names) != n_segs_v4:
            raise ValueError(f"{scroll} manifest length {len(manifest_names)} != n_segs_v4={n_segs_v4}")
        traces = load_tifxyz_slice_traces(
            work_root / f"data/v3_unseen/{scroll}/segments",
            float(z_l0),
            z_tol=z_trace_tol,
            expected_seg_count=n_segs_v4,
            expected_seg_names=manifest_names,
        )
        vis_traces = filter_in_frame_traces(traces, x_ext_lo_ex, x_ext_hi_ex, y_ext_lo_ex, y_ext_hi_ex)
        print(
            f"Plate2 {scroll} z={z_l0} uncapped traces intersecting |dz|<={int(z_trace_tol)}: "
            f"total={len(traces)}, rendered_in_frame={len(vis_traces)}"
        )
        uy, ux = umb_yx(umb, float(z_l0))

        for col, (tag, w_grid, seg_std, seg_acc, n_segs_arm, line_col, accent) in enumerate(
            [
                (f"{scroll} v3.0 Isotropic (ray-only)", w_v3, v3_std, v3_acc, n_segs_v3, "#38bdf8", "#94a3b8"),
                (f"{scroll} v4.0 CT-Guided SINA + Rank-1 Aniso-CG", w_v4, float(v4_seg["median_std"]), 100.0 * float(v4_seg["acc_050w"]), n_segs_v4, "#22c55e", EMERALD),
            ]
        ):
            ax = fig.add_subplot(gs[row_idx, col])
            ax.imshow(
                ct_crop,
                cmap="gray",
                origin="upper",
                extent=p2_extent,
                interpolation="bilinear",
                vmin=0.0,
                vmax=1.0,
            )
            draw_iso_contours(ax, xs, ys, w_grid, fg_mask_grid=fg_grid, color_main=line_col, lw=1.15, alpha=0.94)
            for tx, ty, _name in vis_traces:
                ax.scatter(tx, ty, s=5.5, c="#fde047", alpha=0.95, linewidths=0, zorder=5)
            in_frame_traces = len(vis_traces)
            ax.plot([ux], [uy], marker="+", markersize=9, markeredgewidth=1.8, color="#f43f5e", zorder=6)
            ax.set_title(
                f"{tag}  (z={z_l0}, {n_segs_arm} ref segs)\nSEG median std = {seg_std:.2f} wraps  |  SEG acc@0.5w = {seg_acc:.2f}%",
                fontsize=9.8,
                fontweight="bold",
                color=EMERALD if col == 1 else SLATE_DARK,
                pad=6,
            )
            ax.set_xlim(p2_extent[0], p2_extent[1])
            ax.set_ylim(p2_extent[2], p2_extent[3])
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor(accent)
                sp.set_linewidth(2.0 if col == 1 else 1.1)

            handles = [
                Line2D([0], [0], color=line_col, lw=1.8, label="v3.0 iso-contours" if col == 0 else "v4.0 SINA iso-contours"),
                Line2D(
                    [0],
                    [0],
                    marker="o",
                    color="w",
                    markerfacecolor="#fde047",
                    markeredgecolor="none",
                    markersize=5.5,
                    label=format_ref_segments_legend_label(z_trace_tol, in_frame_traces),
                ),
                Line2D(
                    [0],
                    [0],
                    marker="+",
                    color="none",
                    markeredgecolor="#f43f5e",
                    markeredgewidth=1.8,
                    markersize=7.5,
                    label="Umbilicus",
                ),
            ]
            ax.legend(
                handles=handles,
                loc="lower right",
                fontsize=7.8,
                framealpha=0.88,
                facecolor="#0f172a",
                labelcolor="white",
                edgecolor="#334155",
            )

    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-root", type=Path, required=True, help="Root directory containing data/ and out/ artifacts")
    parser.add_argument("--results-dir", type=Path, default=REPO_ROOT / "results/v4", help="Committed v4 results JSON root")
    parser.add_argument("--repo-results-dir", type=Path, default=REPO_ROOT / "results", help="Committed repo results JSON root")
    parser.add_argument("--spiral-fitting-dir", type=Path, required=True, help="Path to ScrollPrize/villa/spiral-fitting")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "assets", help="Output PNG directory")
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    build_plate1_paris4(
        args.work_root,
        args.results_dir,
        args.repo_results_dir,
        args.spiral_fitting_dir,
        args.out_dir / "v4_paris4_real_data_showcase.png",
    )
    build_plate2_multiscroll(
        args.work_root,
        args.results_dir,
        args.repo_results_dir,
        args.out_dir / "v4_multiscroll_real_data_showcase.png",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
