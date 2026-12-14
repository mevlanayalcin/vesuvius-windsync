"""Unit tests for optional PyTorch WindingFieldSupervision adapter."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vesuvius_windsync import FieldConfig, save_winding_field, solve_winding_field
from vesuvius_windsync.torch_supervision import WindingFieldSupervision
from tests.test_windsync import _make_synthetic_spiral_store


def test_torch_supervision_matches_cpu_field_and_backprops(tmp_path: Path):
    store, umb_fn, _, _, w_true_fn, _ = _make_synthetic_spiral_store(s_true=1.0, inject_defects=False, seed=31)
    cfg = FieldConfig(
        coarse_spacing=20.0,
        refine_spacings=(20.0, 14.0),
        refine_steps=(25, 25),
        refine_batch_size=4000,
        num_adj_pairs=6000,
        num_multi_pairs=6000,
        max_multi_delta=4,
        min_voxel_count=1,
        num_threads=2,
    )
    res = solve_winding_field(store, umb_fn, cfg)
    field_path = tmp_path / "winding_field.npz"
    save_winding_field(field_path, res.field)

    umb_path = tmp_path / "umbilicus.json"
    umb_path.write_text(json.dumps({
        "control_points": [{"z": 0.0, "y": 150.0, "x": 150.0}, {"z": 200.0, "y": 150.0, "x": 150.0}]
    }))

    sup = WindingFieldSupervision(field_path, umb_path, device="cpu", z_range=(50.0, 150.0))
    assert len(sup.valid_points) > 100

    batch = sup.sample_pairs(128)
    assert batch["points"].shape == (128, 2, 3)
    p1 = batch["points"][:, 0].numpy()
    p2 = batch["points"][:, 1].numpy()
    cpu_dw = res.field.predict_relative(p1, p2, umb_fn)
    np.testing.assert_allclose(batch["target"].numpy(), cpu_dw, atol=1e-4)

    # Differentiable transform sanity check
    scale = torch.tensor(1.05, requires_grad=True)
    dr = torch.tensor(13.0)

    def _dummy_transform(pts_zyx: torch.Tensor) -> torch.Tensor:
        center = torch.tensor([0.0, 150.0, 150.0], dtype=pts_zyx.dtype)
        rel = pts_zyx - center
        return torch.stack([pts_zyx[:, 0], rel[:, 1] * scale, rel[:, 2] * scale], dim=-1)

    loss = sup.pair_huber_loss(_dummy_transform, dr, count=64)
    assert torch.isfinite(loss)
    loss.backward()
    assert scale.grad is not None and torch.isfinite(scale.grad)

    # Windowed + shell-filtered supervision check
    class _DummyShell:
        def lookup(self, pts: torch.Tensor):
            sh = torch.full(pts.shape[:-1], 5000.0, device=pts.device, dtype=pts.dtype)
            sr = torch.full(pts.shape[:-1], 100.0, device=pts.device, dtype=pts.dtype)
            conf = torch.ones_like(sh)
            valid = torch.ones(pts.shape[:-1], device=pts.device, dtype=torch.bool)
            return sh, sr, conf, valid

    local_b = sup.sample_pairs(32, min_abs_dw=0.0, max_dz=25.0, max_abs_dw=3.0, max_abs_dtheta=1.8)
    assert len(local_b["points"]) > 0
    dz = torch.abs(local_b["points"][:, 0, 0] - local_b["points"][:, 1, 0])
    assert torch.all(dz <= 25.0 + 1e-4)
    assert torch.all(local_b["target"].abs() <= 3.0 + 1e-4)

    shell_loss, metrics = sup.pair_huber_loss_with_shell(
        _dummy_transform, dr, _DummyShell(), local_count=32, global_count=32, with_metrics=True
    )
    assert torch.isfinite(shell_loss)
    assert "windsync_field_valid_fraction" in metrics and metrics["windsync_field_valid_fraction"] > 0.5
