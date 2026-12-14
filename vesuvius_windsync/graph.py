"""Shared ray-geometry helpers for winding_inference stores."""
from __future__ import annotations

import numpy as np

from vesuvius_windsync.io import WindingStoreData


def compute_ray_geometry(
    data: WindingStoreData,
    umbilicus_fn,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return crossing_zyx (C, 3), ray_idx (C,), local_k (C,), ray_unit (R, 3), and radial trend (R,)."""
    n_rays = data.num_rays
    lengths = data.lengths
    ray_idx = np.repeat(np.arange(n_rays, dtype=np.int32), lengths)
    c_idx = np.arange(data.num_crossings, dtype=np.int64)
    local_k = (c_idx - data.offsets[ray_idx]).astype(np.int16)

    pos = (
        data.origin[ray_idx].astype(np.float64)
        + data.crossing_t[:, None].astype(np.float64) * data.step[ray_idx].astype(np.float64)
    ).astype(np.float32)

    step64 = data.step.astype(np.float64)
    step_norm = np.linalg.norm(step64, axis=-1)
    ray_unit = (step64 / np.maximum(step_norm[:, None], 1e-9)).astype(np.float32)

    if n_rays == 0:
        return pos, ray_idx, local_k, ray_unit, np.empty((0,), dtype=np.float32)

    first = data.offsets[:-1]
    last = data.offsets[1:] - 1
    p_first = data.origin.astype(np.float64) + data.crossing_t[first, None].astype(np.float64) * step64
    p_last = data.origin.astype(np.float64) + data.crossing_t[last, None].astype(np.float64) * step64
    r_first = np.linalg.norm(p_first[:, 1:] - umbilicus_fn(p_first[:, 0]), axis=-1)
    r_last = np.linalg.norm(p_last[:, 1:] - umbilicus_fn(p_last[:, 0]), axis=-1)
    span = np.maximum((data.crossing_t[last].astype(np.float64) - data.crossing_t[first].astype(np.float64)) * step_norm, 1e-9)
    trend = ((r_last - r_first) / span).astype(np.float32)
    return pos, ray_idx, local_k, ray_unit, trend
