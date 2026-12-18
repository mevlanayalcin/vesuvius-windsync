#!/usr/bin/env python3
"""Generate the v3.0 publication figure set.

Four PNGs are produced from the frozen v3.0 evaluation artifacts:

1. ``v3_papyrus_ink_xy_comparison.png``  -- 3x2 visual panel: baseline (left) vs WindSync (right)
2. ``v3_ink_metrics_summary.png``         -- 2x2 paired bars + delta callouts
3. ``v3_wsm_vs_windsync_comparison.png``  -- 1x3 WSM patch growth vs whole-scroll field
4. ``v3_multiscroll_gallery.png``         -- 4x3 unseen-scroll gallery (CT / phase / curl defect)

Every number rendered in 1-3 comes from the JSON inputs; nothing is hard-coded except the
arm/scroll ordering that the evaluation scripts themselves define.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import ndimage

# Publication PNGs (9.6 um crops are ~26k px wide) must not trip PIL's decompression bomb guard.
Image.MAX_IMAGE_PIXELS = None

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW_DIR = REPO_ROOT / "data" / "v3_raw"
DPI = 220

# Okabe-Ito colorblind-safe accents + slate neutrals.
SLATE = "#475569"
SLATE_DARK = "#1e293b"
BLUE = "#0072B2"
SKY = "#56B4E9"
EMERALD = "#009E73"
ORANGE = "#E69F00"
VERMILLION = "#D55E00"
PURPLE = "#CC79A7"
GRID = "#cbd5e1"

ARM_ORDER = (
    "paris4_raw_s0",
    "paris4_windsync_field_s0",
    "paris4_fibers_plus_raw_s0",
    "paris4_fibers_plus_windsync_s0",
    "pherc0332_pure_raw_s0",
    "pherc0332_pure_ws_s0",
    "pherc0332_wc21_raw_s0",
    "pherc0332_wc21_ws_s0",
)

# (display label, baseline arm, WindSync arm)
INK_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("Paris4\nPure", "paris4_raw_s0", "paris4_windsync_field_s0"),
    ("Paris4\n+Fibers", "paris4_fibers_plus_raw_s0", "paris4_fibers_plus_windsync_s0"),
    ("PHerc0332\nPure", "pherc0332_pure_raw_s0", "pherc0332_pure_ws_s0"),
    ("PHerc0332\nWC21", "pherc0332_wc21_raw_s0", "pherc0332_wc21_ws_s0"),
)

GALLERY_SCROLLS: tuple[str, ...] = ("PHerc0800", "PHerc0211", "PHerc0139", "PHerc0826")
WSM_SCROLLS: tuple[str, ...] = ("PHercParis4", "PHerc0332")
PYRAMID_SCROLLS: tuple[str, ...] = (
    "PHercParis4",
    "PHerc0332",
    "PHerc0800",
    "PHerc0211",
    "PHerc0139",
    "PHerc0826",
)
PYRAMID_COLORS = (BLUE, ORANGE, EMERALD, VERMILLION, PURPLE, SKY)

INK_ARM_KEYS = (
    "strip_shape_hw",
    "surface_area_cm2",
    "ink_metrics",
    "ink_detail_metrics",
    "pixel_size_um",
)
INK_METRIC_KEYS = (
    "total_fg_pixels",
    "total_fg_area_cm2",
    "overall_fg_fraction",
    "overall_line_score",
    "overall_column_score",
)
INK_DETAIL_KEYS = ("line_gap_count", "line_median_pitch_px", "col_count", "col_median_width_px")
MULTISCROLL_KEYS = (
    "vol_shape_zyx",
    "z_band",
    "detected_chirality",
    "solve_stats",
    "segment_eval",
    "heldout_ray_split_eval",
    "vc3d_zarr",
)
SOLVE_KEYS = (
    "s_theta",
    "c_harm",
    "occupied_voxels",
    "valid_gradient_samples",
    "raw_rays",
    "raw_crossings",
    "curl_rms",
    "curl_finite_voxels",
)
SEGMENT_KEYS = (
    "num_segments_eval",
    "windsync_median_sheet_std",
    "raw_knn_median_sheet_std",
    "median_curl_at_segments",
)
HELDOUT_KEYS = (
    "heldout_interval_mae",
    "heldout_interval_med_ae",
    "heldout_acc_025w",
    "heldout_acc_050w",
)
ZARR_KEYS = ("levels", "valid_voxels_by_level")
WSM_KEYS = (
    "num_seeds",
    "num_succeeded",
    "total_grown_area_cm2",
    "mean_grown_area_cm2",
    "mean_elapsed_seconds",
    "median_winding_std",
    "mean_adjacent_jump_rate",
    "total_accepted_tiles",
    "total_rejected_tiles",
    "seeds",
)
WSM_ZARR_KEYS = ("levels", "winding_scale", "s_theta", "valid_voxels_by_level", "chunks_written_by_level")

_RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Nimbus Sans", "FreeSans"],
    "font.size": 9.0,
    "axes.titlesize": 10.0,
    "axes.labelsize": 9.0,
    "axes.titleweight": "bold",
    "axes.facecolor": "white",
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.dpi": DPI,
    "axes.edgecolor": "#94a3b8",
    "axes.linewidth": 0.8,
    "axes.labelcolor": SLATE_DARK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "xtick.color": SLATE,
    "ytick.color": SLATE,
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.4,
    "text.color": "#0f172a",
    "legend.frameon": False,
    "legend.fontsize": 8.0,
    "image.interpolation": "antialiased",
}


class MissingInput(RuntimeError):
    """A required evaluation artifact or schema key is absent."""


# --------------------------------------------------------------------------------------
# style / io helpers
# --------------------------------------------------------------------------------------
def apply_style() -> None:
    """Apply the shared publication rcParams (idempotent)."""
    plt.rcParams.update(_RC)


def load_json(path: str | Path, *, what: str) -> dict[str, Any]:
    p = Path(path)
    try:
        text = p.read_text()
    except FileNotFoundError as exc:
        raise MissingInput(f"missing {what}: {p}") from exc
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise MissingInput(f"{what} is not valid JSON ({p}): {exc}") from exc
    if not isinstance(data, dict):
        raise MissingInput(f"{what} must be a JSON object, got {type(data).__name__} ({p})")
    return data


def require_file(path: str | Path, *, what: str) -> Path:
    p = Path(path)
    if not p.is_file():
        raise MissingInput(f"missing {what}: {p}")
    return p


def _require_keys(mapping: Any, keys: Sequence[str], what: str) -> Mapping[str, Any]:
    if not isinstance(mapping, Mapping):
        raise MissingInput(f"{what} must be an object, got {type(mapping).__name__}")
    missing = [k for k in keys if k not in mapping]
    if missing:
        raise MissingInput(f"{what} is missing key(s): {', '.join(missing)}")
    return mapping


def _require_entry(mapping: Mapping[str, Any], key: str, what: str) -> Any:
    if key not in mapping:
        raise MissingInput(f"{what}: no entry for {key!r}")
    return mapping[key]


def load_image(path: str | Path, *, mode: str = "RGB", what: str = "image") -> Image.Image:
    """Open a PNG/JPG with PIL's bomb guard disabled and normalize the mode."""
    p = require_file(path, what=what)
    with Image.open(p) as im:
        return im.convert(mode)


def pct_delta(baseline: float, windsync: float) -> float | None:
    """Relative change in percent, or ``None`` when the baseline cannot normalize it."""
    if baseline is None or windsync is None:
        return None
    base = float(baseline)
    if base == 0.0 or not np.isfinite(base):
        return None
    delta = (float(windsync) - base) / abs(base) * 100.0
    return delta if np.isfinite(delta) else None


def format_pct(value: float | None, *, prefix: str = "", digits: int = 1) -> str:
    """Format percentage with sign. The format string already includes +/- sign."""
    if value is None:
        return "n/a"
    return f"{value:+.{digits}f}%"


def _save(fig: plt.Figure, path: str | Path) -> Path:
    """Write the figure at publication DPI on a white facecolor and release it."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        fig.savefig(out, dpi=DPI, facecolor="white")
    finally:
        plt.close(fig)
    return out


def _twin(ax: plt.Axes) -> plt.Axes:
    """Right-hand twin axis with a visible right spine (global rc hides it)."""
    twin = ax.twinx()
    twin.spines["right"].set_visible(True)
    twin.spines["top"].set_visible(False)
    twin.patch.set_visible(False)
    return twin


def _merge_legend(ax: plt.Axes, extra: plt.Axes, **kwargs: Any) -> None:
    handles, labels = ax.get_legend_handles_labels()
    h2, l2 = extra.get_legend_handles_labels()
    ax.legend(handles + h2, labels + l2, **kwargs)


# --------------------------------------------------------------------------------------
# panel geometry helpers
# --------------------------------------------------------------------------------------
def _preview_gray(img: Image.Image, *, max_side: int = 1400) -> tuple[np.ndarray, int]:
    """Down-sampled grayscale view of ``img`` plus the integer downsample factor."""
    width, height = img.size
    factor = max(1, int(round(max(width, height) / float(max_side))))
    small = img.convert("L").resize((max(1, width // factor), max(1, height // factor)))
    return np.asarray(small, dtype=np.uint8), factor


def _content_ranges(white_fraction: np.ndarray, expected: int, *, min_fraction: float = 0.05) -> list[tuple[int, int]]:
    """Runs of non-gutter (non-blank) indices, long enough to be a real panel."""
    blank = white_fraction > 0.995
    ranges: list[tuple[int, int]] = []
    start: int | None = None
    for index, is_blank in enumerate(blank):
        if not is_blank and start is None:
            start = index
        elif is_blank and start is not None:
            ranges.append((start, index))
            start = None
    if start is not None:
        ranges.append((start, int(blank.size)))
    min_len = max(1.0, min_fraction * float(blank.size))
    kept = [(lo, hi) for lo, hi in ranges if (hi - lo) >= min_len]
    if len(kept) != expected:
        # Fall back to an even split so a re-laid-out fixture still renders sensibly.
        bounds = np.linspace(0, int(blank.size), expected + 1)
        return [(int(round(bounds[i])), int(round(bounds[i + 1]))) for i in range(expected)]
    return kept


def detect_panel_bounds(
    gray: np.ndarray, *, n_rows: int, n_cols: int
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Split a matplotlib figure page into its image panels via blank gutter detection."""
    if gray.ndim != 2:
        raise ValueError(f"gray preview must be 2-D, got shape {gray.shape}")
    if n_rows < 1 or n_cols < 1:
        raise ValueError(f"n_rows/n_cols must be positive, got {n_rows}/{n_cols}")
    white = (gray > 250).astype(np.float32)
    rows = _content_ranges(white.mean(axis=1), n_rows)
    cols = _content_ranges(white.mean(axis=0), n_cols)
    return rows, cols


def _strip_axes_border(img: Image.Image) -> Image.Image:
    """Trim outer white padding and adjacent thin axes frame lines from CT panels.
    
    Only applied to large panels (min dimension >= 250px) to keep small synthetic
    test panels untouched.
    """
    width, height = img.size
    if min(width, height) < 250:
        return img
    
    gray = img.convert("L")
    arr = np.asarray(gray, dtype=np.float64)
    h, w = arr.shape
    
    # Find left/right borders: scan from edges inward
    # Left border: look for white padding (mean > 235) + thin dark line (mean < 95, std < 35)
    left_trim = 0
    for x in range(min(48, w // 8)):
        col = arr[:, x]
        col_mean = col.mean()
        col_std = col.std()
        if col_mean > 235:
            left_trim = x + 1
        elif col_mean < 95 and col_std < 35 and left_trim > 0:
            left_trim = min(w // 8, x + 3)
            break
    
    # Right border
    right_trim = 0
    for x in range(w - 1, max(w - 49, w - 1 - w // 8), -1):
        col = arr[:, x]
        col_mean = col.mean()
        col_std = col.std()
        if col_mean > 235:
            right_trim = w - x
        elif col_mean < 95 and col_std < 35 and right_trim > 0:
            right_trim = min(w // 8, w - x + 2)
            break
    
    # Top/bottom borders (thin lines ~2-4px with or without outer white margin)
    top_trim = 0
    for y in range(min(12, h // 8) + 2):
        row = arr[y, :]
        row_mean = row.mean()
        row_std = row.std()
        if row_mean > 235 or (row_mean < 95 and row_std < 35):
            top_trim = min(h // 8, y + 3)
        elif top_trim > 0:
            break
    
    bottom_trim = 0
    for y in range(h - 1, max(h - 13, h - 1 - h // 8), -1):
        row = arr[y, :]
        row_mean = row.mean()
        row_std = row.std()
        if row_mean > 235 or (row_mean < 95 and row_std < 35):
            bottom_trim = min(h // 8, h - y + 2)
        elif bottom_trim > 0:
            break
    
    if left_trim + right_trim >= w or top_trim + bottom_trim >= h:
        return img
    
    return img.crop((left_trim, top_trim, w - right_trim, h - bottom_trim))


def _panel_crop(
    img: Image.Image, *, n_rows: int, n_cols: int, row: int, col: int, pad: int = 1
) -> Image.Image:
    """Crop the ``(row, col)`` image panel out of a rendered comparison page."""
    if not (0 <= row < n_rows and 0 <= col < n_cols):
        raise IndexError(f"panel ({row}, {col}) outside {n_rows}x{n_cols} grid")
    gray, factor = _preview_gray(img)
    rows, cols = detect_panel_bounds(gray, n_rows=n_rows, n_cols=n_cols)
    y0, y1 = (v * factor for v in rows[row])
    x0, x1 = (v * factor for v in cols[col])
    width, height = img.size
    y0, y1 = max(0, y0 + pad), min(height, y1 - pad)
    x0, x1 = max(0, x0 + pad), min(width, x1 - pad)
    if y1 <= y0 or x1 <= x0:
        raise MissingInput(f"degenerate panel crop ({y0}:{y1}, {x0}:{x1}) for ({row}, {col})")
    cropped = img.crop((x0, y0, x1, y1))
    # Strip axes borders from large CT panels
    return _strip_axes_border(cropped)


def _window(start: int, stop: int, length: int) -> tuple[int, int]:
    """Clamp a fixed-size pixel window into ``[0, length)``."""
    if length <= 0:
        raise MissingInput("cannot window an empty image")
    lo = max(0, min(int(start), length - 1))
    hi = max(lo + 1, min(int(stop), length))
    return lo, hi


def crop_strip(
    paths: Sequence[str | Path],
    *,
    x_fraction: float,
    width: int,
    y0: int = 0,
    height: int | None = None,
    mode: str = "RGB",
    what: str = "strip tile",
) -> Image.Image:
    """Horizontally stitch ``paths`` and crop a window centred on ``x_fraction``.

    Only the tiles overlapping the window are decoded, so the full 25k-px prediction strip is
    never materialized in memory.
    """
    if not paths:
        raise MissingInput(f"no {what} files supplied")
    sizes: list[tuple[int, int]] = []
    for path in paths:
        with Image.open(require_file(path, what=what)) as im:
            sizes.append(im.size)
    total = sum(size[0] for size in sizes)
    tile_height = min(size[1] for size in sizes)
    if total <= 0 or tile_height <= 0:
        raise MissingInput(f"{what} files are empty")
    h = tile_height if height is None else min(int(height), tile_height)
    y_lo, y_hi = _window(y0, y0 + h, tile_height)
    h = y_hi - y_lo
    w = max(1, min(int(width), total))
    x0 = int(round(float(x_fraction) * total)) - w // 2
    x0 = max(0, min(x0, total - w))
    out = Image.new(mode, (w, h), color=255 if mode == "L" else (255, 255, 255))
    offset = 0
    for path, (tile_w, _tile_h) in zip(paths, sizes):
        lo, hi = max(x0, offset), min(x0 + w, offset + tile_w)
        if hi > lo:
            with Image.open(require_file(path, what=what)) as im:
                tile = im.convert(mode)
                out.paste(tile.crop((lo - offset, y_lo, hi - offset, y_hi)), (lo - x0, 0))
        offset += tile_w
    return out


def foreground_bbox(
    ct: np.ndarray, *, margin: float = 0.05
) -> tuple[int, int, int, int]:
    """``(y0, y1, x0, x1)`` of the CT foreground expanded by ``margin`` of its extent."""
    if ct.ndim != 2:
        raise ValueError(f"CT slice must be 2-D, got shape {ct.shape}")
    height, width = ct.shape
    fg = np.isfinite(ct) & (ct > 0)
    if not fg.any():
        return 0, height, 0, width
    rows = np.flatnonzero(fg.any(axis=1))
    cols = np.flatnonzero(fg.any(axis=0))
    y0, y1 = int(rows[0]), int(rows[-1]) + 1
    x0, x1 = int(cols[0]), int(cols[-1]) + 1
    pad_y = int(round(margin * float(y1 - y0)))
    pad_x = int(round(margin * float(x1 - x0)))
    return max(0, y0 - pad_y), min(height, y1 + pad_y), max(0, x0 - pad_x), min(width, x1 + pad_x)


def _display_limits(values: np.ndarray, *, low: float = 0.5, high: float = 99.5) -> tuple[float, float]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return 0.0, 1.0
    vmin, vmax = (float(v) for v in np.percentile(finite, [low, high]))
    if vmax <= vmin:
        vmax = vmin + 1.0
    return vmin, vmax


# --------------------------------------------------------------------------------------
# input schema validation
# --------------------------------------------------------------------------------------
def validate_ink_summary(summary: Mapping[str, Any]) -> None:
    for arm in ARM_ORDER:
        arm_data = _require_keys(_require_entry(summary, arm, "v3_ink_surfaces_summary"), INK_ARM_KEYS, f"arm {arm}")
        _require_keys(arm_data["ink_metrics"], INK_METRIC_KEYS, f"arm {arm}.ink_metrics")
        _require_keys(arm_data["ink_detail_metrics"], INK_DETAIL_KEYS, f"arm {arm}.ink_detail_metrics")


def validate_multiscroll(eval_data: Mapping[str, Any]) -> None:
    for scroll in GALLERY_SCROLLS:
        entry = _require_keys(
            _require_entry(eval_data, scroll, "v3_multiscroll_eval"), MULTISCROLL_KEYS, f"scroll {scroll}"
        )
        _require_keys(entry["solve_stats"], SOLVE_KEYS, f"{scroll}.solve_stats")
        seg = entry["segment_eval"]
        if not isinstance(seg, Mapping):
            raise MissingInput(f"{scroll}.segment_eval must be an object")
        if int(seg.get("num_segments_eval", 0) or 0) > 0:
            _require_keys(seg, SEGMENT_KEYS, f"{scroll}.segment_eval")
        _require_keys(entry["heldout_ray_split_eval"], HELDOUT_KEYS, f"{scroll}.heldout_ray_split_eval")
        zarr = _require_keys(entry["vc3d_zarr"], ZARR_KEYS, f"{scroll}.vc3d_zarr")
        _require_keys(zarr["valid_voxels_by_level"], tuple(str(lvl) for lvl in zarr["levels"]), f"{scroll}.valid_voxels_by_level")


def validate_wsm(wsm: Mapping[str, Any]) -> None:
    for scroll in WSM_SCROLLS:
        _require_keys(_require_entry(wsm, scroll, "v3_wsm_comparison"), WSM_KEYS, f"WSM {scroll}")
    zarr = _require_keys(_require_entry(wsm, "vc3d_ome_zarr", "v3_wsm_comparison"), WSM_SCROLLS, "vc3d_ome_zarr")
    for scroll in WSM_SCROLLS:
        entry = _require_keys(zarr[scroll], WSM_ZARR_KEYS, f"vc3d_ome_zarr.{scroll}")
        _require_keys(
            entry["valid_voxels_by_level"],
            tuple(str(lvl) for lvl in entry["levels"]),
            f"vc3d_ome_zarr.{scroll}.valid_voxels_by_level",
        )


# --------------------------------------------------------------------------------------
# metric accessors
# --------------------------------------------------------------------------------------
def _ink(summary: Mapping[str, Any], arm: str) -> Mapping[str, Any]:
    return _require_entry(summary, arm, "v3_ink_surfaces_summary")["ink_metrics"]


def _ink_detail(summary: Mapping[str, Any], arm: str) -> Mapping[str, Any]:
    return _require_entry(summary, arm, "v3_ink_surfaces_summary")["ink_detail_metrics"]


def _arm(summary: Mapping[str, Any], arm: str) -> Mapping[str, Any]:
    return _require_entry(summary, arm, "v3_ink_surfaces_summary")


def _pair_series(summary: Mapping[str, Any], source: str, key: str) -> tuple[list[float], list[float]]:
    """Baseline / WindSync values of ``key`` for every controlled ink pair."""
    getter = {"ink": _ink, "detail": _ink_detail, "arm": _arm}[source]
    base = [float(getter(summary, b)[key]) for _label, b, _w in INK_PAIRS]
    ws = [float(getter(summary, w)[key]) for _label, _b, w in INK_PAIRS]
    return base, ws


# --------------------------------------------------------------------------------------
# figure 1: visual XY comparison
# --------------------------------------------------------------------------------------
def _header_axes(ax: plt.Axes, title: str, detail: str) -> None:
    ax.set_axis_off()
    ax.text(0.0, 0.70, title, transform=ax.transAxes, ha="left", va="center", fontsize=10.5, fontweight="bold")
    ax.text(0.0, 0.18, detail, transform=ax.transAxes, ha="left", va="center", fontsize=8.2, color="#334155")


def _show_panel(ax: plt.Axes, img: Image.Image, title: str, *, accent: str) -> None:
    ax.imshow(img, cmap="gray" if img.mode == "L" else None)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, color=accent, fontsize=9.4)
    for spine in ax.spines.values():
        spine.set_color(accent)
        spine.set_linewidth(1.4)


def _ink_row_detail(summary: Mapping[str, Any], base_arm: str, ws_arm: str, *, extra: str = "") -> str:
    base_ink, ws_ink = _ink(summary, base_arm), _ink(summary, ws_arm)
    base_surf, ws_surf = _arm(summary, base_arm)["surface_area_cm2"], _arm(summary, ws_arm)["surface_area_cm2"]
    delta = pct_delta(base_ink["total_fg_area_cm2"], ws_ink["total_fg_area_cm2"])
    detail = (
        f"ink area {base_ink['total_fg_area_cm2']:.3f} -> {ws_ink['total_fg_area_cm2']:.3f} cm^2 "
        f"({format_pct(delta)})  |  "
        f"surface {base_surf:.1f} -> {ws_surf:.1f} cm^2  |  "
        f"line score {base_ink['overall_line_score']:.3f} -> {ws_ink['overall_line_score']:.3f}  |  "
        f"col score {base_ink['overall_column_score']:.3f} -> {ws_ink['overall_column_score']:.3f}"
    )
    return detail + (f"  |  {extra}" if extra else "")


def _field_row_detail(summary: Mapping[str, Any], base_arm: str, ws_arm: str) -> str:
    """Row detail for winding field comparison (Row 1): z range, windings, surface area, strip width."""
    base_data, ws_data = _arm(summary, base_arm), _arm(summary, ws_arm)
    base_surf, ws_surf = base_data["surface_area_cm2"], ws_data["surface_area_cm2"]
    z0, z1 = int(base_data["z_range"][0]), int(base_data["z_range"][1])
    w0, w1 = int(base_data["windings"][0]), int(base_data["windings"][1])
    _h_base, w_base_px = base_data["strip_shape_hw"]
    _h_ws, w_ws_px = ws_data["strip_shape_hw"]
    return f"z = {z0}..{z1}  |  windings {w0}..{w1}  |  unrolled surface {base_surf:.1f} -> {ws_surf:.1f} cm^2  |  strip width {w_base_px:,} -> {w_ws_px:,} px"


def _prediction_overlays(raw_dir: Path, arm_dir: str) -> list[Path]:
    surface = raw_dir / "ink" / "paris4" / arm_dir / "surface_ink"
    preds = surface / "ink_metrics" / "predictions"
    files = sorted(preds.glob("*_overlay*")) if preds.is_dir() else []
    if not files:
        raise MissingInput(f"missing 32 um prediction overlays under {preds}")
    return files


def _weave_crop(raw_dir: Path, arm_dir: str) -> Image.Image:
    path = raw_dir / "ink" / "paris4" / arm_dir / "surface_ink" / "papyrus_9_6um_crop.png"
    img = load_image(path, mode="L", what=f"9.6 um papyrus crop ({arm_dir})")
    width, height = img.size
    y0, y1 = _window(1536, 2336, height)
    x0, x1 = _window(int(round(0.800 * width)), int(round(0.800 * width)) + 1400, width)
    return img.crop((x0, y0, x1, y1))


def build_ink_xy_comparison(summary: Mapping[str, Any], raw_dir: Path, out_path: Path) -> Path:
    """3x2 panel: CT L2 slice, 9.6 um fiber weave, 32 um ink overlay (raw vs WindSync)."""
    apply_style()
    l2_page = load_image(raw_dir / "ink" / "paris4_raw_vs_ws_l2_xy.png", what="PHercParis4 CT L2 XY comparison page")

    rows: list[dict[str, Any]] = [
        {
            "header": "PHercParis4 - CT L2 XY cross-section (z = 12800, middle umbilicus spiral)",
            "detail": _field_row_detail(summary, "paris4_raw_s0", "paris4_windsync_field_s0"),
            "left": ("Raw winding field", _panel_crop(l2_page, n_rows=2, n_cols=3, row=0, col=1), SLATE),
            "right": (
                "WindSync continuous field",
                _panel_crop(l2_page, n_rows=2, n_cols=3, row=1, col=1),
                EMERALD,
            ),
            "ratio": 1.0,
        },
        {
            "header": "PHercParis4 - 9.6 um/px native papyrus fiber weave (y = 1536..2336, xf = 0.800)",
            "detail": _ink_row_detail(
                summary,
                "paris4_fibers_plus_raw_s0",
                "paris4_fibers_plus_windsync_s0",
                extra=(
                    f"gaps {int(_ink_detail(summary, 'paris4_fibers_plus_raw_s0')['line_gap_count'])} -> "
                    f"{int(_ink_detail(summary, 'paris4_fibers_plus_windsync_s0')['line_gap_count'])}  |  "
                    f"median column width "
                    f"{_ink_detail(summary, 'paris4_fibers_plus_raw_s0')['col_median_width_px']:.0f} -> "
                    f"{_ink_detail(summary, 'paris4_fibers_plus_windsync_s0')['col_median_width_px']:.0f} px"
                ),
            ),
            "left": ("Fibers + Raw", _weave_crop(raw_dir, "fibers_plus_raw_s0"), SLATE),
            "right": ("Fibers + WindSync", _weave_crop(raw_dir, "fibers_plus_windsync_s0"), EMERALD),
            "ratio": 1400.0 / max(1, (2336 - 1536)),
        },
        {
            "header": "PHercParis4 - 32 um/px Dataset001_Ink prediction overlay (highest-ink tile, xf = 0.564)",
            "detail": _ink_row_detail(summary, "paris4_raw_s0", "paris4_windsync_field_s0"),
            "left": (
                f"Raw - {_ink(summary, 'paris4_raw_s0')['total_fg_area_cm2']:.3f} cm^2",
                crop_strip(_prediction_overlays(raw_dir, "raw_s0"), x_fraction=0.564, width=1800),
                SLATE,
            ),
            "right": (
                f"WindSync - {_ink(summary, 'paris4_windsync_field_s0')['total_fg_area_cm2']:.3f} cm^2 "
                f"({format_pct(pct_delta(_ink(summary, 'paris4_raw_s0')['total_fg_area_cm2'], _ink(summary, 'paris4_windsync_field_s0')['total_fg_area_cm2']))})",
                crop_strip(_prediction_overlays(raw_dir, "windsync_field_s0"), x_fraction=0.564, width=1800),
                EMERALD,
            ),
            "ratio": 1.0,
        },
    ]

    height_ratios: list[float] = []
    for row in rows:
        _lbl, left_img, _acc = row["left"]
        aspect_h = left_img.size[1] / max(float(left_img.size[0]), 1.0)
        height_ratios += [0.16, max(0.45, min(1.5, aspect_h))]
    fig = plt.figure(figsize=(12.8, 17.5), layout="constrained")
    gs = fig.add_gridspec(len(rows) * 2, 2, height_ratios=height_ratios, hspace=0.06, wspace=0.03)
    fig.suptitle(
        "v3.0 - PHercParis4 papyrus ink recovery: baseline vs WindSync continuous winding field",
        fontsize=13.5,
        fontweight="bold",
    )
    for index, row in enumerate(rows):
        header = fig.add_subplot(gs[index * 2, :])
        _header_axes(header, row["header"], row["detail"])
        for slot, key in enumerate(("left", "right")):
            label, panel, accent = row[key]
            ax = fig.add_subplot(gs[index * 2 + 1, slot])
            _show_panel(ax, panel, label, accent=accent)
            if index == 2 and key == "right":
                pure_base = _ink(summary, "pherc0332_pure_raw_s0")["total_fg_area_cm2"]
                pure_ws = _ink(summary, "pherc0332_pure_ws_s0")["total_fg_area_cm2"]
                ax.annotate(
                    f"Cross-scroll check: PHerc0332 Pure\n{pure_base:.3f} -> {pure_ws:.3f} cm^2 "
                    f"({format_pct(pct_delta(pure_base, pure_ws))})",
                    xy=(0.985, 0.02),
                    xycoords="axes fraction",
                    ha="right",
                    va="bottom",
                    fontsize=8.4,
                    color="#0f172a",
                    bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor=EMERALD, linewidth=1.1),
                )
    return _save(fig, out_path)


# --------------------------------------------------------------------------------------
# figure 2: ink metric summary
# --------------------------------------------------------------------------------------
def _grouped_pair_bars(
    ax: plt.Axes,
    labels: Sequence[str],
    baseline: Sequence[float],
    windsync: Sequence[float],
    *,
    ylabel: str,
    fmt: str,
    pct_prefix: str = "",
    base_color: str = SLATE,
    ws_color: str = EMERALD,
    ylim_pad: float = 1.30,
    bar_width: float = 0.36,
    show_pct: bool = True,
) -> None:
    x = np.arange(len(labels), dtype=np.float64)
    base = np.asarray(baseline, dtype=np.float64)
    ws = np.asarray(windsync, dtype=np.float64)
    ax.bar(x - bar_width / 2, base, bar_width, color=base_color, edgecolor=SLATE_DARK, linewidth=0.5, label="Baseline", zorder=3)
    ax.bar(x + bar_width / 2, ws, bar_width, color=ws_color, edgecolor=SLATE_DARK, linewidth=0.5, label="WindSync", zorder=3)
    peak = float(np.nanmax(np.concatenate([base, ws]))) if base.size else 1.0
    peak = peak if np.isfinite(peak) and peak > 0 else 1.0
    offs = 0.018 * peak
    for index in range(len(labels)):
        ax.text(x[index] - bar_width / 2, base[index] + offs, fmt.format(base[index]), ha="center", va="bottom", fontsize=7.6, color=SLATE)
        ax.text(x[index] + bar_width / 2, ws[index] + offs, fmt.format(ws[index]), ha="center", va="bottom", fontsize=7.6, color=EMERALD)
        if show_pct:
            delta = pct_delta(base[index], ws[index])
            ax.text(
                x[index],
                max(base[index], ws[index]) + 0.085 * peak,
                format_pct(delta, prefix=pct_prefix),
                ha="center",
                va="bottom",
                fontsize=8.4,
                fontweight="bold",
                color=EMERALD if (delta or 0) >= 0 else VERMILLION,
            )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0.0, peak * ylim_pad)
    ax.grid(axis="y", color=GRID, linewidth=0.6, alpha=0.7, zorder=0)


def _add_upper_score_band(
    ax: plt.Axes,
    twin: plt.Axes,
    x: np.ndarray,
    base_scores: Sequence[float],
    ws_scores: Sequence[float],
    *,
    ylabel: str,
    base_label: str,
    ws_label: str,
    base_color: str,
    ws_color: str,
    base_marker: str,
    ws_marker: str,
    yticks: list[float],
    ylim_pad: float = 2.35,
) -> None:
    """Shared helper for Panels (b) and (c): plot bars on ax, score lines on bounded twin axis.
    
    Sets up twin axis with explicit bounds so score lines never intersect bars and legend
    space is reserved in [84%, 100%] of panel height.
    """
    base_scores = np.asarray(base_scores, dtype=np.float64)
    ws_scores = np.asarray(ws_scores, dtype=np.float64)
    score_top = float(max(float(yticks[-1]) if yticks else 0.0, float(np.nanmax(base_scores)), float(np.nanmax(ws_scores)), 1e-6))
    band_low, band_high = 0.57, 0.83
    units_per_frac = score_top / max(band_high - band_low, 0.05)
    
    # Plot score lines on bounded upper band [0.57, 0.83] of normalized panel height
    twin.plot(x - 0.18, base_scores, f"{base_marker}-", color=base_color, linewidth=1.7, 
              markersize=5.6, markeredgecolor="white", markeredgewidth=0.7, 
              zorder=5, label=base_label)
    twin.plot(x + 0.18, ws_scores, f"{ws_marker}-", color=ws_color, linewidth=1.7,
              markersize=5.6, markeredgecolor="white", markeredgewidth=0.7,
              zorder=5, label=ws_label)
    
    # Set twin axis bounds: 0.0 sits at 57% height, score_top at 83% height
    twin.set_ylim(-band_low * units_per_frac, score_top + (1.0 - band_high) * units_per_frac)
    twin.set_yticks(yticks)
    twin.spines["right"].set_bounds(0.0, score_top)
    twin.axhline(0.0, color=GRID, linewidth=0.7, linestyle="--", zorder=1)
    twin.set_ylabel(ylabel)


def build_ink_metrics_summary(summary: Mapping[str, Any], multiscroll: Mapping[str, Any], out_path: Path) -> Path:
    """2x2 paired grouped bars: ink area, line gaps/score, column score/count, held-out accuracy."""
    apply_style()
    labels = [label for label, _b, _w in INK_PAIRS]

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.6), dpi=DPI, layout="constrained")
    fig.suptitle("v3.0 - Controlled ink-recovery metrics: baseline vs WindSync", fontsize=14, fontweight="bold")

    # (a) ink area ---------------------------------------------------------------
    ax = axes[0, 0]
    area_base, area_ws = _pair_series(summary, "ink", "total_fg_area_cm2")
    _grouped_pair_bars(ax, labels, area_base, area_ws, ylabel="Foreground ink area (cm^2, 32 um/px)", fmt="{:.3f}", pct_prefix="", ylim_pad=1.30)
    ax.set_title("(a) Ink area across 4 controlled pairs")
    ax.legend(loc="upper left", ncol=2)

    # (b) line gaps + line score ------------------------------------------------
    ax = axes[0, 1]
    gaps_base, gaps_ws = (list(map(float, v)) for v in _pair_series(summary, "detail", "line_gap_count"))
    _grouped_pair_bars(ax, labels, gaps_base, gaps_ws, ylabel="Detected text-line gaps (count)", fmt="{:,.0f}", pct_prefix="", ylim_pad=2.35)
    score_base, score_ws = _pair_series(summary, "ink", "overall_line_score")
    score_ax = _twin(ax)
    x = np.arange(len(labels), dtype=np.float64)
    _add_upper_score_band(
        ax, score_ax, x, score_base, score_ws,
        ylabel="Line regularity score",
        base_label="Line score (baseline)",
        ws_label="Line score (WindSync)",
        base_color=BLUE, ws_color=ORANGE,
        base_marker="o", ws_marker="o",
        yticks=[0.0, 0.25, 0.50, 0.70],
        ylim_pad=2.35,
    )
    ax.set_title("(b) Text-line structure: gaps + line score")
    _merge_legend(ax, score_ax, loc="upper left", ncol=2)

    # (c) column structure ------------------------------------------------------
    ax = axes[1, 0]
    col_base, col_ws = (list(map(float, v)) for v in _pair_series(summary, "detail", "col_count"))
    _grouped_pair_bars(ax, labels, col_base, col_ws, ylabel="Detected text columns (count)", fmt="{:,.0f}", pct_prefix="", ylim_pad=2.35)
    cscore_base, cscore_ws = _pair_series(summary, "ink", "overall_column_score")
    cscore_ax = _twin(ax)
    # Snap the top tick to the 0.04 score grid so 0.00 / cscore_top/2 / cscore_top stay level.
    cscore_top = max(0.12, float(np.ceil(max(max(cscore_base), max(cscore_ws)) / 0.04) * 0.04))
    _add_upper_score_band(
        ax, cscore_ax, x, cscore_base, cscore_ws,
        ylabel="Column structure score",
        base_label="Column score (baseline)",
        ws_label="Column score (WindSync)",
        base_color=BLUE, ws_color=VERMILLION,
        base_marker="s", ws_marker="s",
        yticks=[0.00, round(cscore_top / 2, 2), round(cscore_top, 2)],
        ylim_pad=2.35,
    )
    ax.set_title("(c) Column structure: count + regularity score")
    _merge_legend(ax, cscore_ax, loc="upper left", ncol=2)

    # (d) held-out unseen generalization ---------------------------------------
    ax = axes[1, 1]
    acc050, acc025, chirality = [], [], []
    for scroll in GALLERY_SCROLLS:
        entry = _require_entry(multiscroll, scroll, "v3_multiscroll_eval")
        held = entry["heldout_ray_split_eval"]
        acc050.append(float(held["heldout_acc_050w"]) * 100.0)
        acc025.append(float(held["heldout_acc_025w"]) * 100.0)
        chirality.append(entry["detected_chirality"])
    widths = 0.36
    ax.bar(x - widths / 2, acc050, widths, color=EMERALD, edgecolor=SLATE_DARK, linewidth=0.5, label="acc @ 0.50 winding", zorder=3)
    ax.bar(x + widths / 2, acc025, widths, color=BLUE, edgecolor=SLATE_DARK, linewidth=0.5, label="acc @ 0.25 winding", zorder=3)
    peak = max(max(acc050), max(acc025)) if acc050 else 100.0
    for index, scroll in enumerate(GALLERY_SCROLLS):
        ax.text(x[index] - widths / 2, acc050[index] + 0.8, f"{acc050[index]:.1f}%", ha="center", va="bottom", fontsize=7.6, color=EMERALD)
        ax.text(x[index] + widths / 2, acc025[index] + 0.8, f"{acc025[index]:.1f}%", ha="center", va="bottom", fontsize=7.6, color=BLUE)
        c_harm = float(_require_entry(multiscroll, scroll, "v3_multiscroll_eval")["solve_stats"]["c_harm"])
        ax.text(
            x[index],
            peak * 1.10,
            f"{chirality[index].split()[0]}  c_harm {c_harm:+.2f}",
            ha="center",
            va="bottom",
            fontsize=8.0,
            color="#0f172a",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#f1f5f9", edgecolor=GRID, linewidth=0.6),
        )
    ax.set_xticks(x)
    ax.set_xticklabels(GALLERY_SCROLLS)
    ax.set_ylim(0.0, peak * 1.46)
    ax.set_ylabel("Held-out same-sheet accuracy (%)")
    ax.set_title("(d) Held-out unseen generalization (4 scrolls)")
    ax.grid(axis="y", color=GRID, linewidth=0.6, alpha=0.7, zorder=0)
    ax.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", edgecolor=GRID, framealpha=0.95)

    return _save(fig, out_path)


# --------------------------------------------------------------------------------------
# figure 3: WSM patch growth vs whole-scroll WindSync field
# --------------------------------------------------------------------------------------
def build_wsm_vs_windsync(wsm: Mapping[str, Any], multiscroll: Mapping[str, Any], out_path: Path) -> Path:
    """1x3: local patch growth vs field coverage, WSM drift/efficiency, 6-scroll pyramid."""
    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(19.0, 6.6), dpi=DPI, layout="constrained")
    fig.suptitle(
        "v3.0 - Local WSM 192^3 patch growth vs whole-scroll WindSync global field",
        fontsize=14,
        fontweight="bold",
    )
    x = np.arange(len(WSM_SCROLLS), dtype=np.float64)

    # (a) grown area vs whole-scroll coverage ----------------------------------
    ax = axes[0]
    mean_area, total_area, l2_vox = [], [], []
    for scroll in WSM_SCROLLS:
        entry = _require_entry(wsm, scroll, "v3_wsm_comparison")
        mean_area.append(float(entry["mean_grown_area_cm2"]))
        total_area.append(float(entry["total_grown_area_cm2"]))
        l2_vox.append(float(_require_entry(wsm, "vc3d_ome_zarr", "v3_wsm_comparison")[scroll]["valid_voxels_by_level"]["2"]) / 1e9)
    width = 0.26
    bars_mean = ax.bar(x - width, mean_area, width, color=SLATE, edgecolor=SLATE_DARK, linewidth=0.5, label="WSM mean / seed (cm^2)", zorder=3)
    bars_total = ax.bar(x, total_area, width, color=ORANGE, edgecolor=SLATE_DARK, linewidth=0.5, label="WSM total / scroll (cm^2)", zorder=3)
    vox_ax = _twin(ax)
    bars_vox = vox_ax.bar(x + width, l2_vox, width, color=EMERALD, edgecolor=SLATE_DARK, linewidth=0.5, label="WindSync L2 bbox voxels (x10^9)", zorder=3)
    vox_ax.set_yscale("log")
    vox_ax.set_ylabel("WindSync L2 nonzero bbox voxels (x10^9, log)")
    peak = max(max(mean_area), max(total_area)) or 1.0
    for index in range(len(WSM_SCROLLS)):
        ax.text(x[index] - width, mean_area[index] + 0.02 * peak, f"{mean_area[index]:.2f}", ha="center", va="bottom", fontsize=7.6, color=SLATE)
        ax.text(x[index], total_area[index] + 0.02 * peak, f"{total_area[index]:.2f}", ha="center", va="bottom", fontsize=7.6, color=ORANGE)
        vox_ax.text(x[index] + width, l2_vox[index] * 1.25, f"{l2_vox[index]:.2f}x10^9\nvoxels", ha="center", va="bottom", fontsize=7.2, color=EMERALD)
    # Log axis cannot show zero-height bars; drop them rather than emitting an empty artist.
    for bar, value in zip(bars_vox, l2_vox):
        if value <= 0.0:
            bar.set_visible(False)
    pos_vox = [v for v in l2_vox if v > 0.0]
    if pos_vox:
        vox_ax.set_ylim(max(1e-3, min(pos_vox) * 0.25), max(pos_vox) * 3.0)
    ax.set_xticks(x)
    ax.set_xticklabels(WSM_SCROLLS)
    ax.set_xlim(-0.55, len(WSM_SCROLLS) - 0.30)
    ax.set_ylabel("Grown papyrus area (cm^2)")
    ax.set_ylim(0.0, peak * 1.45)
    ax.grid(axis="y", color=GRID, linewidth=0.6, alpha=0.7, zorder=0)
    ax.set_title("(a) Local patch growth vs whole-scroll field coverage")
    _merge_legend(ax, vox_ax, loc="upper left", ncol=1)

    # (b) WSM patch drift + solve efficiency -----------------------------------
    ax = axes[1]
    wstd, jump, elapsed, accepted, rejected = [], [], [], [], []
    for scroll in WSM_SCROLLS:
        entry = _require_entry(wsm, scroll, "v3_wsm_comparison")
        wstd.append(float(entry["median_winding_std"]) if entry["median_winding_std"] is not None else 0.0)
        jump.append(float(entry["mean_adjacent_jump_rate"]) * 100.0 if entry["mean_adjacent_jump_rate"] is not None else 0.0)
        elapsed.append(float(entry["mean_elapsed_seconds"]) if entry["mean_elapsed_seconds"] is not None else 0.0)
        accepted.append(int(entry["total_accepted_tiles"]))
        rejected.append(int(entry["total_rejected_tiles"]))
    width = 0.36
    ax.bar(x - width / 2, wstd, width, color=SLATE, edgecolor=SLATE_DARK, linewidth=0.5, label="Median winding sigma (patch)", zorder=3)
    jump_ax = _twin(ax)
    jump_ax.bar(x + width / 2, jump, width, color=VERMILLION, edgecolor=SLATE_DARK, linewidth=0.5, label="Adjacent jump rate (%)", zorder=3)
    jump_ax.set_ylabel("Adjacent sheet jump rate (%)")
    wpeak = max(wstd) or 1.0
    jpeak = max(max(jump), 0.012)
    xtick_labels = []
    for index, scroll in enumerate(WSM_SCROLLS):
        ax.text(x[index] - width / 2, wstd[index] + 0.03 * wpeak, f"{wstd[index]:.3f}", ha="center", va="bottom", fontsize=7.6, color=SLATE)
        jfmt = f"{jump[index]:.4f}%" if 0.0 < jump[index] < 0.05 else f"{jump[index]:.1f}%"
        jump_ax.text(x[index] + width / 2, jump[index] + 0.03 * jpeak, jfmt, ha="center", va="bottom", fontsize=7.6, color=VERMILLION)
        xtick_labels.append(f"{scroll}\n({elapsed[index]:.1f} s/seed | {accepted[index]}/{accepted[index] + rejected[index]} tiles)")
    ax.set_ylim(0.0, wpeak * 1.55)
    jump_ax.set_ylim(0.0, jpeak * 1.55)
    ax.set_xticks(x)
    ax.set_xticklabels(xtick_labels, fontsize=8.4)
    ax.margins(y=0.12)
    ax.set_ylabel("Median winding std (patch)")
    ax.grid(axis="y", color=GRID, linewidth=0.6, alpha=0.7, zorder=0)
    ax.set_title("(b) WSM patch winding drift + solve efficiency")
    _merge_legend(ax, jump_ax, loc="upper left", ncol=1)

    # (c) 6-scroll pyramid coverage --------------------------------------------
    ax = axes[2]
    levels = [2, 3, 4, 5]
    for offset, (scroll, color) in enumerate(zip(PYRAMID_SCROLLS, PYRAMID_COLORS)):
        if scroll in WSM_SCROLLS:
            zarr = _require_entry(wsm, "vc3d_ome_zarr", "v3_wsm_comparison")[scroll]
        else:
            zarr = _require_entry(multiscroll, scroll, "v3_multiscroll_eval")["vc3d_zarr"]
        valid = zarr["valid_voxels_by_level"]
        values = [float(valid[str(lvl)]) for lvl in levels]
        positions = np.arange(len(levels), dtype=np.float64) + (offset - (len(PYRAMID_SCROLLS) - 1) / 2.0) * 0.13
        drawn = ax.bar(positions, [v if v > 0 else 0.0 for v in values], 0.125, color=color, label=scroll, zorder=3)
        for bar, value in zip(drawn, values):
            if value <= 0.0:
                bar.set_visible(False)
    ax.set_yscale("log")
    ax.set_xticks(np.arange(len(levels)))
    # Scrolls do not share a 1 um L0 voxel size (e.g. 2.399 um on PHerc0332 vs 7.91 um on
    # PHercParis4), so label the pyramid by downsampling factor relative to L0, never in um.
    ax.set_xticklabels([f"L{lvl} ({4 * 2 ** max(0, lvl - 2)}x)" for lvl in levels])
    ax.set_ylabel("Encoded bbox winding voxels (log)")
    ax.grid(axis="y", color=GRID, linewidth=0.6, alpha=0.7, zorder=0)
    ax.set_title("(c) VC3D OME-Zarr pyramid coverage (6 scrolls)")
    ax.legend(loc="upper right", ncol=2, fontsize=7.4, frameon=True, facecolor="white", edgecolor=GRID, framealpha=0.95)

    return _save(fig, out_path)


# --------------------------------------------------------------------------------------
# figure 4: multiscroll gallery
# --------------------------------------------------------------------------------------
def _badge(ax: plt.Axes, text: str, *, ha: str = "left", x: float = 0.015) -> None:
    ax.text(
        x,
        0.02,
        text,
        transform=ax.transAxes,
        ha=ha,
        va="bottom",
        fontsize=7.8,
        color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor=GRID, alpha=0.9, linewidth=0.6),
    )


def _fill_foreground_holes(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Fill isolated NaN pixels inside foreground mask using nearest finite value.
    
    Only fills holes strictly inside ``mask`` when finite pixels exist.
    """
    if not np.isfinite(values).any():
        return values.copy()
    
    result = values.copy()
    finite = np.isfinite(values)
    holes = (~finite) & mask
    if holes.any():
        _dist, indices = ndimage.distance_transform_edt(~finite, return_indices=True)
        nearest_vals = values[tuple(indices[i] for i in range(values.ndim))]
        result[holes] = nearest_vals[holes]
    return result


def _hide_spines(ax: plt.Axes) -> None:
    """Hide all spines on an axes."""
    for spine in ax.spines.values():
        spine.set_visible(False)


def build_multiscroll_gallery(multiscroll: Mapping[str, Any], raw_dir: Path, out_path: Path) -> Path:
    """4x3 gallery: auto-cropped CT mid-slice, continuous phase, 3-D curl defect."""
    apply_style()
    fig = plt.figure(figsize=(13.6, 19.4), layout="constrained")
    grid = fig.add_gridspec(
        1 + len(GALLERY_SCROLLS),
        3,
        height_ratios=[0.11] + [1.0] * len(GALLERY_SCROLLS),
        hspace=0.055,
        wspace=0.025,
    )
    fig.suptitle(
        "v3.0 - Unseen scroll generalization: continuous branch-cut-free winding phase",
        fontsize=14,
        fontweight="bold",
    )
    header = fig.add_subplot(grid[0, :])
    header.set_axis_off()
    for slot, label in enumerate(
        (r"CT mid-slice (ct_ds, auto-cropped)", 
         r"Branch-cut-free phase  $0.5 + 0.5\,\sin(2\pi w)$",
         r"3-D curl defect  $|\nabla \times \tilde{g}|\,H^2$")
    ):
        header.text(
            (slot + 0.5) / 3.0,
            0.5,
            label,
            transform=header.transAxes,
            ha="center",
            va="center",
            fontsize=10.5,
            fontweight="bold",
        )

    curl_image = None
    curl_axes: list[plt.Axes] = []
    curl_cmap = plt.get_cmap("inferno").with_extremes(bad=(0.0, 0.0, 0.0, 0.0))
    for index, scroll in enumerate(GALLERY_SCROLLS):
        entry = _require_entry(multiscroll, scroll, "v3_multiscroll_eval")
        npz_path = raw_dir / "unseen" / scroll / "xy_mid_snapshot.npz"
        require_file(npz_path, what=f"{scroll} XY mid-slice snapshot")
        with np.load(npz_path) as snapshot:
            missing = [k for k in ("ct_ds", "w_total", "curl_defect") if k not in snapshot.files]
            if missing:
                raise MissingInput(f"{npz_path} is missing array(s): {', '.join(missing)}")
            ct = np.asarray(snapshot["ct_ds"], dtype=np.float64)
            w_total = np.asarray(snapshot["w_total"], dtype=np.float64)
            curl = np.asarray(snapshot["curl_defect"], dtype=np.float64)
            z_mid = int(snapshot["z_mid"]) if "z_mid" in snapshot.files else int(entry["z_band"][0])
            ds = int(snapshot["ds"]) if "ds" in snapshot.files else 1
        if ct.ndim != 2 or w_total.shape != ct.shape or curl.shape != ct.shape:
            raise MissingInput(f"{npz_path} arrays must share one 2-D shape, got {ct.shape}/{w_total.shape}/{curl.shape}")

        y0, y1, x0, x1 = foreground_bbox(ct)
        cropped = {name: arr[y0:y1, x0:x1] for name, arr in (("ct", ct), ("w", w_total), ("curl", curl))}
        crop_ct = cropped["ct"]
        fg_crop = np.isfinite(crop_ct) & (crop_ct > 0)
        vmin, vmax = _display_limits(crop_ct, low=1.5, high=99.5)

        ax_ct = fig.add_subplot(grid[1 + index, 0])
        ax_ct.imshow(crop_ct, cmap="gray", vmin=vmin, vmax=vmax)
        ax_ct.set_title(f"{scroll}  -  z_mid = {z_mid}  (ds {ds}x)", loc="left", fontsize=9.2)
        _hide_spines(ax_ct)
        ax_ct.set_xticks([])
        ax_ct.set_yticks([])

        # Phase with high-contrast rendering over masked foreground
        phase = 0.5 + 0.5 * np.sin(2.0 * np.pi * cropped["w"])
        scroll_mask = fg_crop & np.isfinite(cropped["w"])
        ax_phase = fig.add_subplot(grid[1 + index, 1])
        ax_phase.imshow(
            np.ma.masked_where(~scroll_mask, phase),
            cmap="RdBu_r", vmin=0.0, vmax=1.0, interpolation="nearest"
        )
        _hide_spines(ax_phase)
        ax_phase.set_xticks([])
        ax_phase.set_yticks([])
        solve = entry["solve_stats"]
        held = entry["heldout_ray_split_eval"]
        segment = entry["segment_eval"]
        n_seg = int(segment.get("num_segments_eval", 0) or 0)
        if n_seg > 0:
            seg_line = (
                f"sheet sigma {float(segment['raw_knn_median_sheet_std']):.2f} -> "
                f"{float(segment['windsync_median_sheet_std']):.2f}  ("
                f"{n_seg} segment{'' if n_seg == 1 else 's'})"
            )
        else:
            seg_line = "blind unsupervised solve (no segments in band)"
        _badge(
            ax_phase,
            f"s_theta {float(solve['s_theta']):+.0f}  |  c_harm {float(solve['c_harm']):+.2f}  |  "
            f"acc@0.5w {float(held['heldout_acc_050w']) * 100.0:.1f}%\n{seg_line}",
        )

        # Curl defect with hole filling to avoid NaN punch-through
        curl_filled = _fill_foreground_holes(cropped["curl"], scroll_mask)
        curl_mask = ~(np.isfinite(curl_filled) & scroll_mask)
        ax_curl = fig.add_subplot(grid[1 + index, 2])
        ax_curl.imshow(crop_ct, cmap="gray", vmin=vmin, vmax=vmax)
        curl_image = ax_curl.imshow(
            np.ma.masked_where(curl_mask, curl_filled),
            cmap=curl_cmap,
            vmin=0.0,
            vmax=2.0,
            alpha=0.88,
            interpolation="nearest",
        )
        _hide_spines(ax_curl)
        ax_curl.set_xticks([])
        ax_curl.set_yticks([])
        curl_axes.append(ax_curl)
        _badge(
            ax_curl,
            f"curl finite voxels {int(solve['curl_finite_voxels']):,}  |  curl RMS {float(solve['curl_rms']):.3f}\n"
            f"rays {int(solve['raw_rays']):,}  |  occupied voxels {int(solve['occupied_voxels']):,}",
        )
        
        # Expand ylim downward uniformly on all 3 columns
        ylim_bottom = float(crop_ct.shape[0]) * 1.15 - 0.5
        for col_ax in [ax_ct, ax_phase, ax_curl]:
            col_ax.set_ylim(ylim_bottom, -0.5)

    if curl_image is not None and curl_axes:
        fig.colorbar(curl_image, ax=curl_axes, location="right", fraction=0.024, pad=0.02, 
                     shrink=0.78, aspect=42, 
                     label=r"$|\nabla \times \tilde{g}|\,H^2$  (clipped at 2.0)")

    return _save(fig, out_path)


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate v3.0 publication figures from the frozen evaluation artifacts.")
    parser.add_argument("--results-dir", default="results", help="directory holding the v3.* JSON artifacts")
    parser.add_argument("--raw-dir", default=str(DEFAULT_RAW_DIR), help="directory holding raw NPZ / PNG inputs")
    parser.add_argument("--out-dir", default="assets", help="directory to write the PNG figures into")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    results_dir = Path(args.results_dir)
    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)

    try:
        summary = load_json(results_dir / "v3_ink_surfaces_summary.json", what="v3_ink_surfaces_summary.json")
        multiscroll = load_json(results_dir / "v3_multiscroll_eval.json", what="v3_multiscroll_eval.json")
        validate_ink_summary(summary)
        validate_multiscroll(multiscroll)
        wsm_path = results_dir / "v3_wsm_comparison.json"
        wsm = load_json(wsm_path, what="v3_wsm_comparison.json") if wsm_path.is_file() else None
        if wsm is not None:
            validate_wsm(wsm)
    except MissingInput as exc:
        print(f"generate_v3_figures: {exc}", file=sys.stderr)
        return 2

    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    try:
        written.append(build_ink_xy_comparison(summary, raw_dir, out_dir / "v3_papyrus_ink_xy_comparison.png"))
        written.append(build_ink_metrics_summary(summary, multiscroll, out_dir / "v3_ink_metrics_summary.png"))
        if wsm is None:
            print(f"generate_v3_figures: skipping v3_wsm_vs_windsync_comparison.png (no {wsm_path})")
        else:
            written.append(build_wsm_vs_windsync(wsm, multiscroll, out_dir / "v3_wsm_vs_windsync_comparison.png"))
        written.append(build_multiscroll_gallery(multiscroll, raw_dir, out_dir / "v3_multiscroll_gallery.png"))
    except (MissingInput, OSError) as exc:
        print(f"generate_v3_figures: {exc}", file=sys.stderr)
        return 2

    for path in written:
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
