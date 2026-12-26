"""Compare mid-plane seam residuals on identical foreground stencils."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from vesuvius_windsync.wsm_sync import WSMTileData


def tile_foreground_mid(
    tiles: Sequence[WSMTileData],
    grid_origin_zyx: Sequence[float],
    grid_shape_zyx: Sequence[int],
    z_index: int,
) -> np.ndarray:
    """Require foreground at the center and all six central-difference neighbors.

    Union the original tile masks before testing the stencil. A foreground
    neighbor may belong to a different tile across a seam. Global infill alone
    never establishes coverage. Only three planes of the stride-2 grid are kept.
    """
    nz, ny, nx = grid_shape_zyx
    if not 0 <= z_index < nz:
        raise ValueError("mid-plane index outside the grid")
    origin = np.asarray(grid_origin_zyx, dtype=np.float64)
    fg = np.zeros((3, ny, nx), dtype=bool)
    for tile in tiles:
        pos = (np.asarray(tile.origin_zyx) - origin) / 2.0
        if not np.allclose(pos, np.rint(pos), rtol=0, atol=1e-6) or not np.all(
            np.asarray(tile.step_zyx) == 2.0
        ):
            raise ValueError("all WSM tiles must lie on the same stride-2 grid")
        z, y, x = np.rint(pos).astype(int)
        dz, dy, dx = tile.shape_zyx
        if min(z, y, x) < 0 or z + dz > nz or y + dy > ny or x + dx > nx:
            raise ValueError("tile outside benchmark grid")
        for i, local in enumerate(range(z_index - 1 - z, z_index + 2 - z)):
            if 0 <= local < dz:
                fg[i, y:y + dy, x:x + dx] |= np.asarray(tile.fg_mask[local], dtype=bool)

    return _stencil_mask(fg)


def covered_stencil_mid(weight_slab: np.ndarray, fallback: float) -> np.ndarray:
    """Exclude stencils with infill-only neighbors in the candidate volume."""
    if weight_slab.ndim != 3 or weight_slab.shape[0] != 3:
        raise ValueError("expected three consecutive weight planes")
    return _stencil_mask(np.isfinite(weight_slab) & (weight_slab > np.float32(fallback)))


def _stencil_mask(fg: np.ndarray) -> np.ndarray:
    mid = fg[1]
    mask = np.zeros_like(mid)
    mask[1:-1, 1:-1] = (
        fg[:, 1:-1, 1:-1].all(axis=0)
        & mid[:-2, 1:-1] & mid[2:, 1:-1] & mid[1:-1, :-2] & mid[1:-1, 2:]
    )
    return mask


def matched_seam_stats(
    upstream: np.ndarray, candidate: np.ndarray, foreground_mask: np.ndarray
) -> dict[str, int | float | None]:
    """Report the two residual p95s on common finite sites and their relative change."""
    if upstream.ndim != 2 or upstream.shape != candidate.shape or upstream.shape != foreground_mask.shape:
        raise ValueError("seam planes and foreground mask must share a 2-D shape")
    valid = np.asarray(foreground_mask, dtype=bool) & np.isfinite(upstream) & np.isfinite(candidate)
    n = int(valid.sum())
    a = float(np.percentile(upstream[valid], 95)) if n else None
    b = float(np.percentile(candidate[valid], 95)) if n else None
    return {
        "n_valid": n,
        "upstream_p95": a,
        "candidate_p95": b,
        "relative_change_pct": 100 * (b / a - 1) if a else None,
    }
