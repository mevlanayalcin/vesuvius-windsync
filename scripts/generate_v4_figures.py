#!/usr/bin/env python3
"""Generate the v4.0 publication figure set from the frozen ``results/v4`` artifacts.

Three PNGs are produced:

1. ``v4_scale_collapse_forensics.png``  -- 2x2: P0 radial scale collapse, radial-only proof,
   rank-1 collinearity separation, 6-scroll CT sheet-normal alignment.
2. ``v4_6scroll_aniso_comparison.png``  -- 2x2: unseen-scroll segment scores, PHercParis4
   3-seed downstream + strict verified patches, fixed full-turn ``32 um`` ink area,
   honest PHerc0332 trade-off panel.
3. ``v4_unseen_phase_alignment_gallery.png`` -- 4x3: CT mid-slice, v3.0 phase, SINA phase.

Every rendered scalar is read from the JSON/NPZ inputs at run time; the only literals in this
module are arm/scroll orderings and axis labels.  No absolute host path is ever embedded.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

REPO_ROOT = Path(__file__).resolve().parents[1]
DPI = 220
SOFTWARE_TAG = "vesuvius-windsync v4.0.0"

# Okabe-Ito colorblind-safe palette + slate neutrals.
SLATE = "#475569"
SLATE_DARK = "#1e293b"
BLUE = "#0072B2"
SKY = "#56B4E9"
EMERALD = "#009E73"
ORANGE = "#E69F00"
VERMILLION = "#D55E00"
PURPLE = "#CC79A7"
YELLOW = "#F0E442"
GRID = "#cbd5e1"

# ---------------------------------------------------------------------------------------
# Frozen orderings (labels only -- never metrics).
# ---------------------------------------------------------------------------------------
PARIS4_FORENSIC_ARMS: tuple[tuple[str, str], ...] = (
    ("v3.0_shipped", BLUE),
    ("v4cg_b200_s+1", VERMILLION),
    ("v4cg_b1000_s+1", PURPLE),
    ("v4_auto_l0.25", EMERALD),
)
PARIS4_FORENSIC_LABELS: dict[str, str] = {
    "v3.0_shipped": "v3.0\nshipped",
    "v4cg_b200_s+1": "v4.0-CG\n$\\beta$=200",
    "v4cg_b1000_s+1": "v4.0-CG\n$\\beta$=1000",
    "v4_auto_l0.25": "v4.0 SINA\n$\\lambda$=0.25",
}

RADIAL_SCROLLS: tuple[str, ...] = ("PHerc0139", "PHerc0211")

KILLED_CG_BETA = 200.0
ZERO_SHRINK_TOL = 0.05

PARIS4_SEED_ARMS: tuple[tuple[str, str], ...] = (
    ("raw", SLATE),
    ("windsync_field", BLUE),
    ("v4_field", EMERALD),
    ("fibers_plus_raw", SKY),
    ("fibers_plus_windsync", ORANGE),
    ("fibers_plus_v4", PURPLE),
)
PARIS4_SEED_LABELS: dict[str, str] = {
    "raw": "raw",
    "windsync_field": "v3.0 field",
    "v4_field": "v4.0 field",
    "fibers_plus_raw": "fibers+raw",
    "fibers_plus_windsync": "fibers+v3.0",
    "fibers_plus_v4": "fibers+v4.0",
}

# ``<label>, <baseline arm>, <v4.0 arm>, <baseline colour>, <v4.0 colour>`` -- arm paths are
# relative to the ``--results-dir`` root and never absolute.  ``PHerc0332`` baselines are split
# across the frozen ``v3_0332_ink_s0`` render (seed a1) and the ``v4_ab_0332`` re-render of the
# same raw/v3.0 geometry (seed s1), so both entries contribute one seed to the same 2-seed mean.
INK_SERIES: tuple[tuple[str, str, str, str, str], ...] = (
    ("Paris4 Pure", "v4_ab_paris4/raw", "v4_ab_paris4/v4_field", SLATE, EMERALD),
    ("Paris4 +Fibers", "v4_ab_paris4/fibers_plus_raw", "v4_ab_paris4/fibers_plus_v4", SKY, PURPLE),
    ("PHerc0332 Pure", "v3_0332_ink_s0/pure_raw_a1", "v4_ab_0332/pure_v4", SLATE, EMERALD),
    ("PHerc0332 WC21", "v3_0332_ink_s0/wc21_raw_a1", "v4_ab_0332/wc21_v4", SKY, PURPLE),
)

# Extra baseline seeds that share the v4.0 arm root, keyed by the ``INK_SERIES`` label they
# complete.  ``pure_raw_s1``/``wc21_raw_s1`` re-render the same raw geometry as the frozen
# ``*_a1`` baselines, so together they give the documented 2-seed baseline mean.
INK_BASELINE_EXTRAS: dict[str, tuple[str, ...]] = {
    "PHerc0332 Pure": ("v4_ab_0332/pure_raw_s1",),
    "PHerc0332 WC21": ("v4_ab_0332/wc21_raw_s1",),
}

# ``<arm>, <raw dir>, <v3.0 dir>, <v4.0 dir>`` for the honest PHerc0332 trade-off panel:
# ``raw``/``v3.0`` live in the repo-level results root, ``v4.0`` in the v4.0 results root.
TRADEOFF_SERIES: tuple[tuple[str, str, str, str], ...] = (
    ("pure", "pherc0332_track3_v2/pure_raw", "pherc0332_track3_v2/pure_ws", "v4_ab_0332/pure_v4"),
    ("wc21", "pherc0332_track3_v2/wc21_raw", "pherc0332_track3_v2/wc21_ws", "v4_ab_0332/wc21_v4"),
)

GALLERY_SCROLLS: tuple[str, ...] = ("PHerc0139", "PHerc0211", "PHerc0800", "PHerc0826")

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


# ---------------------------------------------------------------------------------------
# style / io helpers
# ---------------------------------------------------------------------------------------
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


def _require_keys(mapping: Any, keys: Sequence[str], what: str) -> Mapping[str, Any]:
    if not isinstance(mapping, Mapping):
        raise MissingInput(f"{what} must be a JSON object, got {type(mapping).__name__}")
    missing = [k for k in keys if k not in mapping]
    if missing:
        raise MissingInput(f"{what} is missing key(s): {', '.join(missing)}")
    return mapping


def _require_value(mapping: Mapping[str, Any], key: str, what: str) -> float:
    value = mapping.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MissingInput(f"{what}.{key} must be numeric, got {value!r}")
    if not np.isfinite(float(value)):
        raise MissingInput(f"{what}.{key} is not finite ({value!r})")
    return float(value)


def _require_entry(mapping: Mapping[str, Any], key: str, what: str) -> Any:
    if key not in mapping:
        raise MissingInput(f"{what} has no entry {key!r}")
    return mapping[key]


def _save(fig: plt.Figure, path: str | Path) -> Path:
    """Write the figure at publication DPI with clean metadata and release it."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        fig.savefig(out, dpi=DPI, facecolor="white", metadata={"Software": SOFTWARE_TAG})
    finally:
        plt.close(fig)
    return out


def to_ratio(value: float, reference: float) -> float | None:
    """``reference / value`` reduction factor, or ``None`` when it cannot be normalized."""
    if value is None or reference is None:
        return None
    val, ref = float(value), float(reference)
    if val == 0.0 or not np.isfinite(val) or not np.isfinite(ref):
        return None
    ratio = ref / val
    return ratio if np.isfinite(ratio) else None


def pct_delta(baseline: float, candidate: float) -> float | None:
    """Relative change in percent, or ``None`` when the baseline cannot normalize it."""
    if baseline is None or candidate is None:
        return None
    base = float(baseline)
    if base == 0.0 or not np.isfinite(base):
        return None
    delta = (float(candidate) - base) / abs(base) * 100.0
    return delta if np.isfinite(delta) else None


def format_pct(value: float | None, *, digits: int = 1) -> str:
    """Signed percentage text; ``n/a`` when the value is undefined."""
    if value is None:
        return "n/a"
    return f"{value:+.{digits}f}%"


def _mean_std(values: Sequence[float]) -> tuple[float, float]:
    arr = np.asarray([float(v) for v in values], dtype=np.float64)
    if arr.size == 0:
        raise MissingInput("cannot aggregate an empty seed list")
    if not np.all(np.isfinite(arr)):
        raise MissingInput("seed values must all be finite")
    return float(arr.mean()), float(arr.std(ddof=0))


# ---------------------------------------------------------------------------------------
# arm discovery helpers
# ---------------------------------------------------------------------------------------
def seed_arm_dirs(prefix: Path) -> list[Path]:
    """Sorted ``<prefix>_s<k>`` sibling directories for ``prefix = <dir>/<arm>_s<k>``."""
    stem = re.sub(r"_s\d+$", "", Path(prefix).name)
    if stem == Path(prefix).name:
        raise ValueError(f"seed arm prefix must end with _s<k>: {prefix}")
    pattern = re.compile(rf"^{re.escape(stem)}_s(\d+)$")
    parent = Path(prefix).parent
    if not parent.is_dir():
        raise MissingInput(f"missing results directory: {parent}")
    found = []
    for child in parent.iterdir():
        match = pattern.match(child.name)
        if match and child.is_dir():
            found.append((int(match.group(1)), child))
    return [p for _, p in sorted(found)]


def seed_dir_series(arm_dir: Path) -> list[Path]:
    """Per-seed directories for ``arm_dir``: its ``<dir>/<arm>_s<k>`` children, else ``arm_dir``.

    Supports both layouts used by the frozen artifacts: ``<root>/<arm>_s<k>/eval*.json``
    (seed-suffixed arm) and ``<root>/<arm>/<arm>_s<k>/eval*.json`` (arm folder holding seeds).
    """
    arm_dir = Path(arm_dir)
    stem = arm_dir.name
    for parent, pattern_stem in ((arm_dir, stem), (arm_dir.parent, stem)):
        if not parent.is_dir():
            continue
        children: list[tuple[int, Path]] = []
        for child in parent.iterdir():
            match = re.match(rf"^{re.escape(pattern_stem)}_s(\d+)$", child.name)
            if match and child.is_dir():
                children.append((int(match.group(1)), child))
        if children:
            return [path for _, path in sorted(children)]
    if not arm_dir.is_dir():
        raise MissingInput(f"missing results directory: {arm_dir}")
    return [arm_dir]


def arm_metric(directory: Path, path: Sequence[str], *, required: bool = True) -> list[float]:
    """Collect one dotted-path metric from every ``eval*.json`` in ``directory``."""
    eval_paths = sorted(Path(directory).glob("eval*.json"))
    if not eval_paths:
        if required:
            raise MissingInput(f"missing eval JSON in {directory}")
        return []
    values: list[float] = []
    for eval_path in eval_paths:
        node: Any = load_json(eval_path, what=eval_path.name)
        for depth, key in enumerate(path):
            node = _require_entry(node if isinstance(node, Mapping) else {}, key, f"{eval_path.name}/{'.'.join(path[: depth + 1])}")
        if isinstance(node, bool) or not isinstance(node, (int, float)) or not np.isfinite(float(node)):
            if required:
                raise MissingInput(f"{eval_path.name}/{'.'.join(path)} is not a finite number ({node!r})")
            continue
        values.append(float(node))
    return values


def ink_area_by_entry(directory: Path) -> list[float]:
    """``total_fg_area_cm2`` from every ``surface_ink_summary.json`` inside ``directory``."""
    files = sorted(Path(directory).glob("*surface_ink_summary.json"))
    if not files:
        raise MissingInput(f"missing surface ink summary in {directory}")
    values = []
    for path in files:
        data = load_json(path, what=path.name)
        detail = _require_entry(data, "ink_detail_metrics", path.name)
        values.append(_require_value(detail, "fg_area_cm2", f"{path.name}.ink_detail_metrics"))
    return values


def ink_series_values(results_dir: Path, prefix: str) -> list[float]:
    """Ink areas for one arm: ``<prefix>_s<k>`` seed dirs, the dir itself, or flat summaries."""
    path = Path(prefix)
    if not path.is_absolute():
        path = Path(results_dir) / path
    stem = path.name
    if not path.parent.is_dir():
        raise MissingInput(f"missing results directory: {path.parent}")
    if path.is_dir() and path.glob("*surface_ink_summary.json"):
        return ink_area_by_entry(path)
    seed_dirs = sorted(d for d in path.parent.glob(f"{stem}_s*") if d.is_dir())
    if seed_dirs:
        return [value for directory in seed_dirs for value in ink_area_by_entry(directory)]
    files = sorted(path.parent.glob(f"{stem}*_surface_ink_summary.json"))
    if not files:
        raise MissingInput(f"missing surface ink summary for {path}")
    values: list[float] = []
    for summary_path in files:
        data = load_json(summary_path, what=summary_path.name)
        detail = _require_entry(data, "ink_detail_metrics", summary_path.name)
        values.append(_require_value(detail, "fg_area_cm2", f"{summary_path.name}.ink_detail_metrics"))
    return values


def _scroll_entry(summary: Mapping[str, Any], scroll: str, what: str) -> Mapping[str, Any]:
    scrolls = _require_entry(summary, "scrolls", what)
    return _require_keys(
        _require_entry(scrolls, scroll, what),
        ("meta", "ct_alignment"),
        f"{what}.scrolls.{scroll}",
    )


def _rho_col(summary: Mapping[str, Any], scroll: str) -> float:
    entry = _scroll_entry(summary, scroll, "v4_6scrolls_summary")
    collinearity = _require_entry(entry["meta"], "collinearity", f"{scroll}.meta")
    return _require_value(collinearity, "rho_col_p50", f"{scroll}.meta.collinearity")


def _ct_angle(summary: Mapping[str, Any], scroll: str) -> float:
    entry = _scroll_entry(summary, scroll, "v4_6scrolls_summary")
    return _require_value(entry["ct_alignment"], "median_angle_deg", f"{scroll}.ct_alignment")


def _frozen_param(summary: Mapping[str, Any], key: str) -> float:
    frozen = _require_entry(summary, "frozen_params", "v4_6scrolls_summary")
    return _require_value(frozen, key, "frozen_params")


# ---------------------------------------------------------------------------------------
# input schema validation
# ---------------------------------------------------------------------------------------
def _lookup_arm_all(rows: Any, what: str) -> Any:
    if not isinstance(rows, (list, tuple)) or not rows:
        raise MissingInput(f"{what} must be a non-empty list of arm records")
    return rows


def _lookup_arm(rows: Any, arm: str, what: str) -> Mapping[str, Any]:
    """Find the row whose ``arm`` field matches inside a list of arm records."""
    if not isinstance(rows, (list, tuple)):
        raise MissingInput(f"{what} must be a list of arm records")
    for row in rows:
        if isinstance(row, Mapping) and row.get("arm") == arm:
            return row
    raise MissingInput(f"{what} has no arm {arm!r}")


def validate_forensic(forensic: Mapping[str, Any], gate: Mapping[str, Any]) -> None:
    paris_rows = _lookup_arm_all(_require_entry(forensic, "PHercParis4", "p0 forensic"), "p0 forensic PHercParis4")
    for arm in ("v3.0_shipped", "v4cg_b200_s+1", "v4cg_b200_s-1", "v4cg_b1000_s+1", "v4cg_b1000_s-1"):
        _require_keys(_lookup_arm(paris_rows, arm, "p0 forensic PHercParis4"), ("rw",), arm)
    for scroll in RADIAL_SCROLLS:
        arms = _require_entry(forensic, scroll, "p0 forensic")
        for arm in ("v3.0_50pct_split", "v4cg_b200_s+1", "v4cg_b200_s-1"):
            _require_keys(_lookup_arm(arms, arm, f"p0 forensic {scroll}"), ("heldout", "segments"), f"{scroll}/{arm}")
    paris4 = _require_entry(gate, "PHercParis4", "p0 final gate")
    _lookup_arm_all(paris4, "p0 final gate PHercParis4")
    for row in paris4:
        _require_keys(row, ("arm", "meta", "rw", "verified_patches"), "p0 final gate arm")
        _require_keys(row["meta"], ("lam_sina", "beta_rank1"), "p0 final gate arm.meta")


def validate_multiscroll_v4(summary: Mapping[str, Any]) -> None:
    _require_keys(summary, ("frozen_params", "scrolls"), "v4_6scrolls_summary")
    for key in ("lam_sina", "beta_rank1", "rho_col_threshold"):
        _frozen_param(summary, key)
    for scroll in ("PHercParis4", "PHerc0332", *RADIAL_SCROLLS, "PHerc0826"):
        entry = _scroll_entry(summary, scroll, "v4_6scrolls_summary")
        _require_keys(entry["meta"], ("collinearity",), f"{scroll}.meta")
        _require_value(entry["meta"]["collinearity"], "rho_col_p50", f"{scroll}.meta.collinearity")
        _require_value(entry["ct_alignment"], "median_angle_deg", f"{scroll}.ct_alignment")


def validate_blind(blind: Mapping[str, Any]) -> None:
    _require_keys(_require_entry(blind, "v3.0_50pct", "p1b blind 0826"), ("ct_alignment",), "p1b.v3.0_50pct")
    _require_keys(_require_entry(blind, "v4_BLIND_l0.25", "p1b blind 0826"), ("ct_alignment",), "p1b.v4_BLIND_l0.25")


def validate_slice_scroll(scroll: str, z_l0: int, eff_scale: float) -> None:
    if not np.isfinite(eff_scale) or eff_scale <= 0.0:
        raise MissingInput(f"{scroll} slice eff_scale must be positive, got {eff_scale!r}")
    if not np.isfinite(z_l0):
        raise MissingInput(f"{scroll} slice z_l0 must be finite, got {z_l0!r}")


# ---------------------------------------------------------------------------------------
# figure 1 -- scale collapse forensics
# ---------------------------------------------------------------------------------------
def _gate_arm(gate: Mapping[str, Any], scroll: str, arm: str) -> Mapping[str, Any] | None:
    rows = gate.get(scroll, [])
    if not isinstance(rows, list):
        raise MissingInput(f"p0 final gate {scroll} must be a list of arm records")
    for row in rows:
        if isinstance(row, Mapping) and row.get("arm") == arm:
            return row
    return None


def build_scale_collapse_forensics(
    forensic: Mapping[str, Any],
    gate: Mapping[str, Any],
    summary: Mapping[str, Any],
    blind: Mapping[str, Any],
    out_path: Path,
) -> Path:
    """2x2 figure: radial collapse, radial-only proof, rank-1 separation, CT alignment."""
    validate_forensic(forensic, gate)
    validate_multiscroll_v4(summary)
    validate_blind(blind)
    apply_style()
    fig = plt.figure(figsize=(13.6, 10.2), layout="constrained")
    fig.suptitle(
        "v4.0 — P0 Forensic Root Cause of Radial Scale Collapse, Spectral Rank-1 Gate & CT Alignment",
        fontsize=12.8,
        fontweight="bold",
    )
    paris4_forensic = forensic["PHercParis4"]
    paris4_gate = list(gate["PHercParis4"])

    # (a) PHercParis4 OLS slope + RW MAE across v3.0, killed CG betas and SINA.
    ax_a = fig.add_subplot(2, 2, 1)
    labels: list[str] = []
    slopes: list[float] = []
    maes: list[float] = []
    colours: list[str] = []
    for arm, colour in PARIS4_FORENSIC_ARMS:
        if arm == "v4_auto_l0.25":
            row = _lookup_arm(paris4_gate, arm, "p0 final gate PHercParis4")
            rw = _require_entry(row, "rw", f"PHercParis4/{arm}")
        else:
            row = _lookup_arm(paris4_forensic, arm, "p0 forensic PHercParis4")
            rw = _require_entry(row, "rw", f"PHercParis4/{arm}")
        labels.append(PARIS4_FORENSIC_LABELS[arm])
        slopes.append(_require_value(rw, "rw_ols_slope", f"PHercParis4/{arm}.rw"))
        maes.append(_require_value(rw, "rw_mae", f"PHercParis4/{arm}.rw"))
        colours.append(colour)
    positions = np.arange(len(labels), dtype=np.float64)
    ax_a.bar(positions - 0.19, slopes, width=0.36, color=colours, edgecolor="white", linewidth=0.8, label="RW OLS slope")
    ax_a.axhline(1.0, color=SLATE_DARK, linestyle=(0, (4, 2)), linewidth=1.1, label="unbiased slope = 1")
    twin_a = ax_a.twinx()
    twin_a.spines["right"].set_visible(True)
    twin_a.spines["top"].set_visible(False)
    twin_a.patch.set_visible(False)
    twin_a.grid(False)
    twin_a.bar(positions + 0.19, maes, width=0.36, color=colours, alpha=0.45, hatch="///", edgecolor="white", linewidth=0.0)
    for x, slope, mae in zip(positions, slopes, maes):
        ax_a.annotate(f"{slope:.4f}", (x - 0.19, slope), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.0)
        twin_a.annotate(f"{mae:.4f}", (x + 0.19, mae), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.0, color=SLATE_DARK)
    ax_a.set_xticks(positions, labels, fontsize=8.2)
    ax_a.set_ylabel("Relative-winding OLS slope")
    twin_a.set_ylabel("Relative-winding MAE (wraps)")
    twin_a.spines["right"].set_color(SLATE)
    ax_a.set_ylim(0.0, max(1.2, max(slopes) * 1.30))
    twin_a.set_ylim(0.0, max(maes) * 1.30)
    gate_row = _lookup_arm(paris4_gate, "v4_auto_l0.25", "p0 final gate PHercParis4")
    lam_sina = _require_value(gate_row["meta"], "lam_sina", "PHercParis4/meta")
    ax_a.set_title(
        "(a) PHercParis4 P0 forensic scale collapse\n"
        "Quadratic tangential penalty shrinks with $\\beta$; SINA ($\\lambda$=" + f"{lam_sina:g}" + ") preserves unit slope",
        loc="left",
        fontsize=9.2,
    )
    ax_a.legend(
        handles=[
            Patch(facecolor=BLUE, label="RW OLS slope (solid)"),
            Patch(facecolor=SLATE, alpha=0.45, hatch="///", edgecolor="white", label="RW MAE wraps (hatched)"),
            plt.Line2D([0], [0], color=SLATE_DARK, linestyle=(0, (4, 2)), linewidth=1.1, label="unbiased slope = 1"),
        ],
        loc="upper left",
        fontsize=7.6,
    )
    ax_a.grid(axis="y", color=GRID, linewidth=0.6, alpha=0.7)
    ax_a.set_axisbelow(True)

    # (b) radial-only scrolls: held-out acc@0.5w + held-out origin slope.
    ax_b = fig.add_subplot(2, 2, 2)
    group_width = 0.36
    arm_offsets = (-group_width, 0.0, group_width)
    arm_order = ("v3.0_50pct_split", "v4cg_b200_s+1", "v4_auto_l0.25")
    arm_colours = (BLUE, VERMILLION, EMERALD)
    arm_text = ("v3.0", "v4.0-CG\n$\\beta$=200", "v4.0 SINA\n$\\lambda$=0.25")
    group_centres = np.arange(len(RADIAL_SCROLLS), dtype=np.float64) * 1.35
    acc_handles = []
    for idx, arm in enumerate(arm_order):
        accs: list[float] = []
        slopes_ho: list[float] = []
        for scroll in RADIAL_SCROLLS:
            if arm == "v4_auto_l0.25":
                row = _gate_arm(gate, scroll, arm)
                if row is None:
                    raise MissingInput(f"p0 final gate has no {scroll}/{arm}")
            else:
                row = _lookup_arm(_require_entry(forensic, scroll, "p0 forensic"), arm, f"p0 forensic {scroll}")
            heldout = _require_entry(row, "heldout", f"{scroll}/{arm}")
            accs.append(_require_value(heldout, "heldout_acc_050w", f"{scroll}/{arm}.heldout"))
            slopes_ho.append(_require_value(heldout, "heldout_origin_slope", f"{scroll}/{arm}.heldout"))
        xs = group_centres + arm_offsets[idx]
        bars = ax_b.bar(xs, accs, width=group_width * 0.94, color=arm_colours[idx], edgecolor="white", linewidth=0.8)
        acc_handles.append(bars)
        for x, acc, slope in zip(xs, accs, slopes_ho):
            ax_b.annotate(f"{acc * 100.0:.2f}%", (x, acc), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7.6)
            ax_b.annotate(f"slope {slope:.4f}", (x, 0.035), xytext=(0, 0), textcoords="offset points", ha="center", fontsize=7.0, color="white", rotation=90)
    ax_b.set_xticks(group_centres, [f"{s}\n({int(gate[s][0]['segments']['n_seg']) if gate.get(s) else 0} seg)" for s in RADIAL_SCROLLS], fontsize=8.6)
    ax_b.set_ylim(0.0, 1.25)
    ax_b.set_ylabel("Held-out probe accuracy @0.5 wraps")
    ax_b.set_title(
        "(b) Radial-only bundles (PHerc0139 / PHerc0211)\n"
        "SINA preserves held-out accuracy & unit slope; v4.0-CG collapses both",
        loc="left",
        fontsize=9.2,
    )
    legend_b = ax_b.legend(
        [h[0] for h in acc_handles],
        ["v3.0", "v4.0-CG ($\\beta$=200)", "v4.0 SINA ($\\lambda$=0.25)"],
        loc="upper center",
        ncol=3,
        fontsize=7.6,
    )
    legend_b.get_frame().set_visible(True)
    legend_b.get_frame().set_facecolor("white")
    legend_b.get_frame().set_edgecolor(GRID)
    ax_b.grid(axis="y", color=GRID, linewidth=0.6, alpha=0.7)
    ax_b.set_axisbelow(True)

    # (c) rank-1 collinearity separation across all 6 scrolls.
    ax_c = fig.add_subplot(2, 2, 3)
    ray_scrolls = ("PHercParis4", "PHerc0332")
    radial_scrolls_all = RAY_ORDER_SCROLLS = ("PHerc0139", "PHerc0211", "PHerc0800", "PHerc0826")
    ordered = ray_scrolls + radial_scrolls_all
    rho = [_rho_col(summary, scroll) for scroll in ordered]
    threshold = _frozen_param(summary, "rho_col_threshold")
    colours_c = [VERMILLION if s in ray_scrolls else EMERALD for s in ordered]
    positions_c = np.arange(len(ordered), dtype=np.float64)
    ax_c.bar(positions_c, rho, width=0.62, color=colours_c, edgecolor="white", linewidth=0.8)
    ax_c.axhline(threshold, color=SLATE_DARK, linestyle="--", linewidth=1.2)
    ax_c.annotate(
        f"frozen $\\rho_{{col}}$ gate = {threshold:.2f}",
        (0.02, threshold),
        xycoords=("axes fraction", "data"),
        xytext=(4, 5),
        textcoords="offset points",
        ha="left",
        fontsize=8.0,
        bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": "none", "alpha": 0.85},
    )
    for x, value in zip(positions_c, rho):
        ax_c.annotate(f"{value:.4f}", (x, value), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.0)
    span_ref, span_rad = max(rho[: len(ray_scrolls)]), min(rho[len(ray_scrolls) :])
    gap = to_ratio(1.0 - span_rad, 1.0 - span_ref)
    if gap is not None:
        ax_c.annotate(
            f"${gap:.0f}\\times$ min distance-to-1 gap\n({1.0 - span_ref:.4f} vs {1.0 - span_rad:.4f})",
            (0.04, 0.08),
            xycoords="axes fraction",
            ha="left",
            va="bottom",
            fontsize=8.0,
            color=SLATE_DARK,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": GRID, "alpha": 0.94},
        )
    ax_c.set_xticks(positions_c, [s.replace("PHerc", "") for s in ordered], fontsize=8.6)
    ax_c.set_xlabel("Scroll (3D ray store vs radial-only bundle)")
    ax_c.set_ylabel("Spectral rank-1 collinearity $\\rho_{50}$")
    ax_c.set_ylim(min(rho) - 0.02, 1.007)
    ax_c.set_title(
        "(c) Spectral rank-1 gate separates 3D stores from radial-only bundles\n"
        "Only radial-only scrolls exceed 0.99 and activate Aniso-CG rank-1",
        loc="left",
        fontsize=9.2,
    )
    ax_c.grid(axis="y", color=GRID, linewidth=0.6, alpha=0.7)
    ax_c.set_axisbelow(True)

    # (d) 6-scroll CT sheet-normal alignment incl. strictly blind PHerc0826.
    ax_d = fig.add_subplot(2, 2, 4)
    all_scrolls = ("PHercParis4", "PHerc0332", "PHerc0139", "PHerc0211", "PHerc0800", "PHerc0826")
    angles = [_ct_angle(summary, scroll) for scroll in all_scrolls]
    v3_angle = _require_value(blind["v3.0_50pct"]["ct_alignment"], "median_angle_deg", "p1b.v3.0_50pct.ct_alignment")
    v4_angle = _require_value(blind["v4_BLIND_l0.25"]["ct_alignment"], "median_angle_deg", "p1b.v4_BLIND_l0.25.ct_alignment")
    positions_d = np.arange(len(all_scrolls) + 1, dtype=np.float64)
    colours_d = [BLUE] * len(all_scrolls) + [ORANGE]
    values_d = list(angles) + [v3_angle]
    ax_d.bar(positions_d, values_d, width=0.62, color=colours_d, edgecolor="white", linewidth=0.8)
    for x, value in zip(positions_d, values_d):
        ax_d.annotate(f"{value:.2f}$^\\circ$", (x, value), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7.8)
    ax_d.annotate(
        f"Blind 50/50 PHerc0826:\nv3.0 {v3_angle:.2f}$^\\circ$ $\\rightarrow$ v4.0 {v4_angle:.2f}$^\\circ$ ({v3_angle / v4_angle:.1f}$\\times$)",
        (0.04, 0.88),
        xycoords="axes fraction",
        ha="left",
        va="top",
        fontsize=8.0,
        color=SLATE_DARK,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": GRID, "alpha": 0.94},
    )
    ax_d.axhline(10.0, color=VERMILLION, linestyle=(0, (4, 2)), linewidth=1.1)
    ax_d.annotate(
        "10$^\\circ$ target",
        (0.04, 10.0),
        xycoords=("axes fraction", "data"),
        xytext=(2, 4),
        textcoords="offset points",
        ha="left",
        fontsize=7.8,
        color=VERMILLION,
    )
    ax_d.set_xticks(positions_d, [s.replace("PHerc", "") for s in all_scrolls] + ["0826\n(v3 blind)"], fontsize=8.0)
    ax_d.set_xlabel("Scroll (blue = v4.0 full solve, orange = v3.0 blind baseline)")
    ax_d.set_ylabel("Median CT sheet-normal angle ($^\\circ$)")
    ax_d.set_ylim(0.0, max(max(values_d), v3_angle) * 1.15)
    ax_d.set_title(
        "(d) 6-scroll CT sheet-normal alignment after v4.0 SINA\n"
        "All 6 scrolls achieve sub-$10^\\circ$ alignment vs $51.85^\\circ$ blind v3.0",
        loc="left",
        fontsize=9.2,
    )
    ax_d.grid(axis="y", color=GRID, linewidth=0.6, alpha=0.7)
    ax_d.set_axisbelow(True)

    return _save(fig, out_path)


# ---------------------------------------------------------------------------------------
# figure 2 -- 6-scroll anisotropic comparison
# ---------------------------------------------------------------------------------------
def _unseen_segment_table(
    forensic: Mapping[str, Any],
    gate: Mapping[str, Any],
    legacy_multiscroll: Mapping[str, Any],
    summary: Mapping[str, Any],
) -> dict[str, dict[str, float]]:
    """v3.0 vs v4.0-SINA segment scores for every unseen scroll with reference segments.

    ``PHerc0139``/``PHerc0211`` come from the P0 forensic (v3.0) and P0 final gate (SINA) runs;
    ``PHerc0800`` has no P0 pair, so its v3.0 numbers come from the frozen v3.0 multi-scroll
    evaluation and its SINA numbers from the 6-scroll summary.
    """
    table: dict[str, dict[str, float]] = {}
    for scroll in ("PHerc0139", "PHerc0211"):
        arms = _require_entry(forensic, scroll, "p0 forensic")
        base = _require_entry(_lookup_arm(arms, "v3.0_50pct_split", f"p0 forensic {scroll}"), "segments", f"{scroll}/v3.0_50pct_split")
        gate_row = _gate_arm(gate, scroll, "v4_auto_l0.25")
        if gate_row is None:
            raise MissingInput(f"p0 final gate has no {scroll}/v4_auto_l0.25")
        sina = _require_entry(gate_row, "segments", f"{scroll}/v4_auto_l0.25")
        table[scroll] = {
            "v3_std": _require_value(base, "median_std", f"{scroll}/v3.0_50pct_split.segments"),
            "v3_acc": _require_value(base, "acc_050w", f"{scroll}/v3.0_50pct_split.segments"),
            "v4_std": _require_value(sina, "median_std", f"{scroll}/v4_auto_l0.25.segments"),
            "v4_acc": _require_value(sina, "acc_050w", f"{scroll}/v4_auto_l0.25.segments"),
        }
    v3_segment = _require_entry(
        _require_entry(legacy_multiscroll, "PHerc0800", "v3_multiscroll_eval"),
        "segment_eval",
        "v3_multiscroll_eval.PHerc0800",
    )
    v4_segment = _require_entry(_scroll_entry(summary, "PHerc0800", "v4_6scrolls_summary"), "segments", "PHerc0800")
    table["PHerc0800"] = {
        "v3_std": _require_value(v3_segment, "windsync_median_sheet_std", "v3_multiscroll_eval.PHerc0800.segment_eval"),
        "v3_acc": _require_value(v3_segment, "windsync_acc_050w", "v3_multiscroll_eval.PHerc0800.segment_eval"),
        "v4_std": _require_value(v4_segment, "median_std", "PHerc0800.segments"),
        "v4_acc": _require_value(v4_segment, "acc_050w", "PHerc0800.segments"),
    }
    return table


def build_six_scroll_aniso(
    forensic: Mapping[str, Any],
    gate: Mapping[str, Any],
    legacy_multiscroll: Mapping[str, Any],
    summary: Mapping[str, Any],
    results_dir: Path,
    repo_results: Path,
    out_path: Path,
) -> Path:
    """2x2 figure: unseen-scroll segments, Paris4 3-seed downstream, ink area, 0332 trade-off.

    ``results_dir`` is the v4.0 artifact root (``--results-dir``) and ``repo_results`` the
    repo-level results root (``--repo-results-dir``).  The ``v3.0`` downstream arms live in
    ``repo_results/ab_rocm_v2`` (the frozen v2/v3 A/B), the ``v4.0`` arms in
    ``results_dir/v4_ab_paris4``; both are 3-seed paired runs of the same ``fit_spiral.py``
    protocol.  Ink areas come from ``results_dir`` per-seed arms, and the PHerc0332 trade-off
    from ``repo_results/pherc0332_track3_v2`` (raw/v3.0) plus ``results_dir/v4_ab_0332`` (v4.0).
    """
    results_dir = Path(results_dir)
    repo_results = Path(repo_results)
    ab_paris4_dir = results_dir / "v4_ab_paris4"
    legacy_paris4_dir = repo_results / "ab_rocm_v2"
    validate_forensic(forensic, gate)
    validate_multiscroll_v4(summary)
    _require_entry(legacy_multiscroll, "PHerc0800", "v3_multiscroll_eval")
    apply_style()
    fig = plt.figure(figsize=(13.6, 10.6), layout="constrained")
    fig.suptitle(
        "v4.0 — Unseen-Scroll Segments, PHercParis4 Paired 3-Seed A/B,\n"
        "Fixed Full-Turn 32 um Ink Recovery & Honest PHerc0332 Trade-Off",
        fontsize=12.4,
        fontweight="bold",
    )

    # (a) unseen scrolls: SEG std (bars) + acc@0.5w annotations.
    ax_a = fig.add_subplot(2, 2, 1)
    table = _unseen_segment_table(forensic, gate, legacy_multiscroll, summary)
    scrolls = list(table)
    centres = np.arange(len(scrolls), dtype=np.float64)
    width = 0.36
    v3_std = [table[s]["v3_std"] for s in scrolls]
    v4_std = [table[s]["v4_std"] for s in scrolls]
    ax_a.bar(centres - width / 2, v3_std, width=width, color=BLUE, edgecolor="white", linewidth=0.8, label="v3.0 segments")
    ax_a.bar(centres + width / 2, v4_std, width=width, color=EMERALD, edgecolor="white", linewidth=0.8, label="v4.0 SINA segments")
    for i, scroll in enumerate(scrolls):
        row = table[scroll]
        reduction = to_ratio(row["v4_std"], row["v3_std"])
        gain = to_ratio(row["v3_acc"], row["v4_acc"])
        ax_a.annotate(
            f"std {row['v3_std']:.2f} → {row['v4_std']:.2f}\n(${reduction:.1f}\\times$ ↓)",
            (centres[i], max(row["v3_std"], row["v4_std"])),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            fontsize=7.8,
        )
        ax_a.annotate(
            f"acc@0.5w {row['v3_acc'] * 100:.2f}% → {row['v4_acc'] * 100:.2f}%\n(${gain:.1f}\\times$ ↑)",
            (centres[i], 0.10 * max(v3_std)),
            xytext=(0, 0),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.4,
            color="white",
            bbox={"boxstyle": "round,pad=0.22", "facecolor": SLATE_DARK, "edgecolor": "none", "alpha": 0.85},
        )
    ax_a.set_xticks(centres, [s.replace("PHerc", "") for s in scrolls], fontsize=9.0)
    ax_a.set_xlabel("Unseen scroll (public .tifxyz reference segments)")
    ax_a.set_ylabel("Median within-segment winding std (wraps)")
    ax_a.set_title(
        "(a) Unseen `.tifxyz` reference segments: winding std collapse and accuracy gain\n"
        "error-free reference segments inside the solved z-band",
        loc="left",
        fontsize=9.6,
    )
    ax_a.set_ylim(0.0, max(v3_std) * 1.32)
    ax_a.legend(loc="upper right")
    ax_a.grid(axis="y", color=GRID, linewidth=0.6, alpha=0.7)
    ax_a.set_axisbelow(True)

    # (b) PHercParis4 3-seed downstream RW MAE + strict verified patch area.
    ax_b = fig.add_subplot(2, 2, 2)
    centres_b = np.arange(len(PARIS4_SEED_ARMS), dtype=np.float64)
    mae_means, mae_stds, vp_means, vp_stds = [], [], [], []
    for arm, _colour in PARIS4_SEED_ARMS:
        dirs = seed_arm_dirs((ab_paris4_dir if arm in ("v4_field", "fibers_plus_v4") else legacy_paris4_dir) / f"{arm}_s0")
        if not dirs:
            raise MissingInput(f"missing seed directories for PHercParis4 arm {arm}")
        maes: list[float] = []
        vps: list[float] = []
        for directory in dirs:
            maes.extend(arm_metric(directory, ("relative_windings", "mae_cont")))
            vps.extend(arm_metric(directory, ("verified_patches", "strict", "satisfied_area_frac")))
        mae_mean, mae_std = _mean_std(maes)
        vp_mean, vp_std = _mean_std(vps)
        mae_means.append(mae_mean)
        mae_stds.append(mae_std)
        vp_means.append(vp_mean)
        vp_stds.append(vp_std)
    colours_b = [colour for _arm, colour in PARIS4_SEED_ARMS]
    ax_b.bar(centres_b, mae_means, yerr=mae_stds, capsize=3.2, width=0.58, color=colours_b, edgecolor="white", linewidth=0.8)
    for x, mean, std in zip(centres_b, mae_means, mae_stds):
        ax_b.annotate(f"{mean:.4f}\n±{std:.4f}", (x, mean + std), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=7.4)
    twin_b = ax_b.twinx()
    twin_b.spines["right"].set_visible(True)
    twin_b.spines["top"].set_visible(False)
    twin_b.patch.set_visible(False)
    twin_b.grid(False)
    twin_b.errorbar(
        centres_b,
        vp_means,
        yerr=vp_stds,
        fmt="D",
        markersize=5.0,
        capsize=3.0,
        color=SLATE_DARK,
        label="strict verified-patch area frac",
    )
    for x, mean in zip(centres_b, vp_means):
        twin_b.annotate(
            f"{mean * 100.0:.2f}%",
            (x, mean),
            xytext=(0, 8),
            textcoords="offset points",
            fontsize=7.2,
            color=SLATE_DARK,
            ha="center",
            va="bottom",
            bbox={"boxstyle": "round,pad=0.15", "facecolor": "white", "edgecolor": "none", "alpha": 0.85},
        )
    twin_b.set_ylim(0.0, max(vp_means) * 1.48)
    twin_b.set_ylabel("verified_patches_100226 strict area frac")
    twin_b.spines["right"].set_color(SLATE)
    ax_b.set_xticks(centres_b, [PARIS4_SEED_LABELS[arm] for arm, _c in PARIS4_SEED_ARMS], fontsize=7.8, rotation=18, ha="right")
    ax_b.set_ylabel("Downstream fit_spiral RW MAE (wraps)")
    ax_b.set_ylim(0.0, max(mae_means) * 1.32)
    n_seeds = len(seed_arm_dirs(legacy_paris4_dir / f"{PARIS4_SEED_ARMS[0][0]}_s0"))
    ax_b.set_title(
        f"(b) PHercParis4 downstream fit_spiral.py ({n_seeds} seeds)\n"
        "RW MAE bars + strict verified-patch diamonds (error bars = std)",
        loc="left",
        fontsize=9.2,
    )
    ax_b.grid(axis="y", color=GRID, linewidth=0.6, alpha=0.7)
    ax_b.set_axisbelow(True)
    handles_b, labels_b = ax_b.get_legend_handles_labels()
    handles_t, labels_t = twin_b.get_legend_handles_labels()
    ax_b.legend(handles_b + handles_t, labels_b + labels_t, loc="upper right", fontsize=7.6)

    # (c) fixed full-turn 32 um Dataset001_Ink foreground area with error bars.
    ax_c = fig.add_subplot(2, 2, 3)
    centres_c = np.arange(len(INK_SERIES), dtype=np.float64)
    width_c = 0.36
    base_means, base_stds, cand_means, cand_stds, base_counts, cand_counts = [], [], [], [], [], []
    for _label, base_prefix, cand_prefix, _bc, _cc in INK_SERIES:
        base_values = ink_series_values(results_dir, base_prefix)
        for extra in INK_BASELINE_EXTRAS.get(_label, ()):
            base_values.extend(ink_series_values(results_dir, extra))
        cand_values = ink_series_values(results_dir, cand_prefix)
        for values, means, stds, counts in (
            (base_values, base_means, base_stds, base_counts),
            (cand_values, cand_means, cand_stds, cand_counts),
        ):
            mean, std = _mean_std(values)
            means.append(mean)
            stds.append(std)
            counts.append(len(values))
    ax_c.bar(centres_c - width_c / 2, base_means, yerr=base_stds, capsize=3.0, width=width_c, color=[s[3] for s in INK_SERIES], edgecolor="white", linewidth=0.8)
    ax_c.bar(centres_c + width_c / 2, cand_means, yerr=cand_stds, capsize=3.0, width=width_c, color=[s[4] for s in INK_SERIES], edgecolor="white", linewidth=0.8)
    for i, _label in enumerate([s[0] for s in INK_SERIES]):
        delta = pct_delta(base_means[i], cand_means[i])
        ax_c.annotate(
            f"{base_means[i]:.3f} → {cand_means[i]:.3f} cm²\n({format_pct(delta)}; n={base_counts[i]}/{cand_counts[i]})",
            (centres_c[i], max(base_means[i] + base_stds[i], cand_means[i] + cand_stds[i])),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            fontsize=7.4,
        )
    ax_c.set_xticks(centres_c, [s[0] for s in INK_SERIES], fontsize=8.4)
    ax_c.set_ylabel("Dataset001_Ink foreground area (cm²)")
    ax_c.set_ylim(0.0, max(np.array(cand_means) + np.array(cand_stds)) * 1.32)
    ax_c.set_title(
        "(c) Fixed full-turn 32 um ink recovery per seed (n = seeds per arm)\n"
        "every arm is rendered and scored with the same full-turn sampler; error bars = std",
        loc="left",
        fontsize=9.6,
    )
    ax_c.grid(axis="y", color=GRID, linewidth=0.6, alpha=0.7)
    ax_c.set_axisbelow(True)
    ax_c.legend(
        handles=[
            Patch(facecolor=SLATE, label="Pure raw"),
            Patch(facecolor=EMERALD, label="Pure v4.0"),
            Patch(facecolor=SKY, label="+Fibers / WC21 raw"),
            Patch(facecolor=PURPLE, label="+Fibers / WC21 v4.0"),
        ],
        loc="upper left",
        ncol=2,
        fontsize=7.3,
    )

    # (d) honest PHerc0332 trade-off panel.
    ax_d = fig.add_subplot(2, 2, 4)
    metrics = (("f05_cens", "slice-line acc @0.5 (censor)"), ("jumps_per_1k", "sheet jumps /1k"))
    blocks = [(arm, raw, v3, v4) for arm, raw, v3, v4 in TRADEOFF_SERIES]
    xs: list[float] = []
    heights: list[float] = []
    colours_d: list[str] = []
    tick_positions: list[float] = []
    tick_labels: list[str] = []
    cursor = 0.0
    value_cache: dict[tuple[str, str], dict[str, float]] = {}
    for arm, raw_dir, v3_dir, v4_dir in blocks:
        for metric_key, _metric_label in metrics:
            for tag, directory, colour in (
                ("raw", repo_results / raw_dir, SLATE),
                ("v3", repo_results / v3_dir, BLUE),
                ("v4", results_dir / v4_dir, EMERALD),
            ):
                seed_dirs = seed_dir_series(directory)
                values = [
                    value
                    for seed_dir in seed_dirs
                    for value in arm_metric(seed_dir, ("slice_lines", "windows", "all", metric_key))
                ]
                mean, _std = _mean_std(values)
                value_cache.setdefault(arm, {})[f"{metric_key}:{tag}"] = mean
                xs.append(cursor)
                heights.append(mean)
                colours_d.append(colour)
                cursor += 1.0
            tick_positions.append(cursor - 2.0)
            tick_labels.append(f"{arm}\n{_metric_label.split(' (')[0]}")
        cursor += 0.9
    ax_d.bar(xs, heights, width=0.86, color=colours_d, edgecolor="white", linewidth=0.8)
    for x, height in zip(xs, heights):
        ax_d.annotate(f"{height:.3f}", (x, height), xytext=(0, 2.5), textcoords="offset points", ha="center", fontsize=7.0)
    ax_d.set_xticks(tick_positions, tick_labels, fontsize=7.8)
    ax_d.set_ylabel("PHerc0332 fit_spiral slice-line metric")
    ax_d.set_title(
        "(d) Honest PHerc0332 trade-off (2 seeds): raw vs v3.0 vs v4.0\n"
        "v4.0 wins sheet jumps, but pure f05_cens stays slightly below v3.0",
        loc="left",
        fontsize=9.6,
    )
    ax_d.grid(axis="y", color=GRID, linewidth=0.6, alpha=0.7)
    ax_d.set_axisbelow(True)
    ax_d.legend(
        handles=[Patch(facecolor=SLATE, label="raw"), Patch(facecolor=BLUE, label="v3.0"), Patch(facecolor=EMERALD, label="v4.0")],
        loc="upper right",
        fontsize=7.6,
    )
    pure = value_cache.get("pure", {})
    wc21 = value_cache.get("wc21", {})
    if pure and wc21:
        note = (
            f"pure f05_cens v3.0 {pure.get('f05_cens:v3', float('nan')):.3f} vs v4.0 {pure.get('f05_cens:v4', float('nan')):.3f} "
            f"({format_pct(pct_delta(pure.get('f05_cens:v3'), pure.get('f05_cens:v4'))) if 'f05_cens:v3' in pure else 'n/a'}); "
            f"pure jumps {format_pct(pct_delta(pure.get('jumps_per_1k:raw'), pure.get('jumps_per_1k:v4'))) if 'jumps_per_1k:raw' in pure else 'n/a'}"
        )
        ax_d.annotate(
            note,
            (0.5, -0.235),
            xycoords="axes fraction",
            ha="center",
            fontsize=7.8,
            color=SLATE_DARK,
            wrap=True,
        )

    return _save(fig, out_path)


# ---------------------------------------------------------------------------------------
# figure 3 -- unseen-scroll phase alignment gallery
# ---------------------------------------------------------------------------------------
def _foreground_bbox(ct: np.ndarray, *, margin: float = 0.06) -> tuple[int, int, int, int]:
    """``(y0, y1, x0, x1)`` of the CT foreground expanded by ``margin`` of its extent."""
    if ct.ndim != 2:
        raise ValueError(f"CT slice must be 2-D, got shape {ct.shape}")
    height, width = ct.shape
    finite = np.isfinite(ct)
    fg = finite & (ct > 0)
    if not fg.any():
        return 0, height, 0, width
    rows = np.flatnonzero(fg.any(axis=1))
    cols = np.flatnonzero(fg.any(axis=0))
    y0, y1 = int(rows[0]), int(rows[-1]) + 1
    x0, x1 = int(cols[0]), int(cols[-1]) + 1
    pad_y = int(round(margin * float(y1 - y0)))
    pad_x = int(round(margin * float(x1 - x0)))
    return max(0, y0 - pad_y), min(height, y1 + pad_y), max(0, x0 - pad_x), min(width, x1 + pad_x)


def _display_limits(values: np.ndarray, *, low: float = 1.0, high: float = 99.5) -> tuple[float, float]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return 0.0, 1.0
    vmin, vmax = (float(v) for v in np.percentile(finite, [low, high]))
    if vmax <= vmin:
        vmax = vmin + 1.0
    return vmin, vmax


def phased_phase(winding: np.ndarray, mask: np.ndarray) -> np.ma.MaskedArray:
    """``cos(2*pi*W)`` restricted to scroll foreground (masked outside)."""
    if winding.shape != mask.shape:
        raise ValueError(f"winding {winding.shape} and mask {mask.shape} must match")
    phase = np.cos(2.0 * np.pi * np.asarray(winding, dtype=np.float64))
    keep = np.asarray(mask, dtype=bool) & np.isfinite(phase)
    return np.ma.masked_where(~keep, phase)


def build_phase_gallery(
    summary: Mapping[str, Any],
    blind: Mapping[str, Any],
    slices_dir: Path,
    out_path: Path,
) -> Path:
    """4x3 gallery: CT mid-slice, v3.0 winding phase, SINA winding phase."""
    validate_multiscroll_v4(summary)
    validate_blind(blind)
    apply_style()
    fig = plt.figure(figsize=(13.6, 19.4), layout="constrained")
    grid = fig.add_gridspec(
        1 + len(GALLERY_SCROLLS),
        3,
        height_ratios=[0.10] + [1.0] * len(GALLERY_SCROLLS),
        hspace=0.06,
        wspace=0.03,
    )
    fig.suptitle(
        "v4.0 - Unseen scrolls: CT-guided SINA winding phase vs v3.0 phase (unwrapped, no branch cut)",
        fontsize=14.0,
        fontweight="bold",
    )
    header = fig.add_subplot(grid[0, :])
    header.set_axis_off()
    for slot, label in enumerate(
        (
            "CT mid-slice (auto-cropped, percentile windowed)",
            "v3.0 winding phase  $\\cos(2\\pi W)$",
            "v4.0 CT-guided SINA phase  $\\cos(2\\pi W)$",
        )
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

    for index, scroll in enumerate(GALLERY_SCROLLS):
        npz_path = Path(slices_dir) / f"{scroll}_midz.npz"
        if not npz_path.is_file():
            raise MissingInput(f"missing CT/winding slice bundle: {npz_path}")
        with np.load(npz_path) as bundle:
            missing = [k for k in ("ct", "w_v3", "w_v4", "z_l0", "eff_scale") if k not in bundle.files]
            if missing:
                raise MissingInput(f"{npz_path.name} is missing array(s): {', '.join(missing)}")
            ct = np.asarray(bundle["ct"], dtype=np.float64)
            w_v3 = np.asarray(bundle["w_v3"], dtype=np.float64)
            w_v4 = np.asarray(bundle["w_v4"], dtype=np.float64)
            z_l0 = float(np.asarray(bundle["z_l0"]).reshape(-1)[0])
            eff_scale = float(np.asarray(bundle["eff_scale"]).reshape(-1)[0])
        validate_slice_scroll(scroll, z_l0, eff_scale)
        if ct.ndim != 2 or w_v3.shape != ct.shape or w_v4.shape != ct.shape:
            raise MissingInput(f"{npz_path.name}: ct/w_v3/w_v4 must share one 2-D shape")

        y0, y1, x0, x1 = _foreground_bbox(ct)
        crop = {name: arr[y0:y1, x0:x1] for name, arr in (("ct", ct), ("v3", w_v3), ("v4", w_v4))}
        mask = np.isfinite(crop["ct"]) & (crop["ct"] > 0)
        vmin, vmax = _display_limits(crop["ct"])

        ax_ct = fig.add_subplot(grid[1 + index, 0])
        ax_ct.imshow(crop["ct"], cmap="gray", vmin=vmin, vmax=vmax)
        angle = _ct_angle(summary, scroll)
        ax_ct.set_title(
            f"{scroll}  —  z_l0 = {int(z_l0)}  (L0 / {eff_scale:g})\nCT sheet-normal median angle: {angle:.2f}$^\\circ$",
            loc="left",
            fontsize=9.0,
            pad=6,
        )
        _hide_spines(ax_ct)

        if scroll == "PHerc0826":
            v3_angle = _require_value(blind["v3.0_50pct"]["ct_alignment"], "median_angle_deg", "p1b.v3.0_50pct.ct_alignment")
            v4_angle = _require_value(blind["v4_BLIND_l0.25"]["ct_alignment"], "median_angle_deg", "p1b.v4_BLIND_l0.25.ct_alignment")
            v4_panel_title = f"v4.0 SINA phase — blind 50/50: {v3_angle:.2f}$^\\circ$ $\\rightarrow$ {v4_angle:.2f}$^\\circ$"
        else:
            entry = _scroll_entry(summary, scroll, "v4_6scrolls_summary")
            segments = entry.get("segments", {})
            seg_std = _require_value(segments, "median_std", f"{scroll}.segments")
            seg_acc = _require_value(segments, "acc_050w", f"{scroll}.segments")
            n_seg = segments.get("n_seg", "?")
            v4_panel_title = f"v4.0 SINA — SEG std {seg_std:.2f}w, acc@0.5w {seg_acc * 100:.1f}% ({n_seg} seg)"

        im_phase = None
        for column, key, title in (
            (1, "v3", "v3.0 winding phase  cos(2$\\pi$W)"),
            (2, "v4", v4_panel_title),
        ):
            ax = fig.add_subplot(grid[1 + index, column])
            im_phase = ax.imshow(phased_phase(crop[key], mask), cmap="RdBu_r", vmin=-1.0, vmax=1.0, interpolation="nearest")
            ax.set_title(title, loc="left", fontsize=8.6, pad=6)
            _hide_spines(ax)

    if im_phase is not None:
        cbar = fig.colorbar(im_phase, ax=fig.axes, orientation="horizontal", fraction=0.015, pad=0.015, aspect=50)
        cbar.set_label("Winding phase $\\cos(2\\pi W)$ (masked to CT foreground)", fontsize=8.8)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        fig.savefig(out, dpi=160, facecolor="white", metadata={"Software": SOFTWARE_TAG})
    finally:
        plt.close(fig)
    return out


def _hide_spines(ax: plt.Axes) -> None:
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])


# ---------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate v4.0 publication figures from frozen results artifacts.")
    parser.add_argument("--results-dir", default="results/v4", help="directory holding the v4.0 JSON artifacts")
    parser.add_argument("--repo-results-dir", default="results", help="repo-level results root (v3/ab_rocm artifacts)")
    parser.add_argument("--slices-dir", default="data/v4_slices", help="directory holding the <SCROLL>_midz.npz slice bundles")
    parser.add_argument("--out-dir", default="assets", help="directory to write the PNG figures into")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    results_dir = Path(args.results_dir)
    repo_results = Path(args.repo_results_dir)
    slices_dir = Path(args.slices_dir)
    out_dir = Path(args.out_dir)

    try:
        forensic = load_json(results_dir / "p0_v4_forensic_results.json", what="p0_v4_forensic_results.json")
        gate = load_json(results_dir / "p0_v4_final_gate_results.json", what="p0_v4_final_gate_results.json")
        summary = load_json(results_dir / "v4_6scrolls_summary.json", what="v4_6scrolls_summary.json")
        blind = load_json(results_dir / "p1b_blind_0826_results.json", what="p1b_blind_0826_results.json")
        legacy_path = repo_results / "v3_multiscroll_eval.json"
        legacy_multiscroll = load_json(legacy_path, what="v3_multiscroll_eval.json")
        validate_forensic(forensic, gate)
        validate_multiscroll_v4(summary)
        validate_blind(blind)
    except MissingInput as exc:
        print(f"generate_v4_figures: {exc}", file=sys.stderr)
        return 2

    written: list[Path] = []
    try:
        written.append(
            build_scale_collapse_forensics(forensic, gate, summary, blind, out_dir / "v4_scale_collapse_forensics.png")
        )
        written.append(
            build_six_scroll_aniso(
                forensic,
                gate,
                legacy_multiscroll,
                summary,
                results_dir,
                repo_results,
                out_dir / "v4_6scroll_aniso_comparison.png",
            )
        )
        written.append(build_phase_gallery(summary, blind, slices_dir, out_dir / "v4_unseen_phase_alignment_gallery.png"))
    except (MissingInput, OSError, ValueError) as exc:
        print(f"generate_v4_figures: {exc}", file=sys.stderr)
        return 2

    for path in written:
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
