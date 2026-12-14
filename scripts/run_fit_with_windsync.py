"""Run unmodified ScrollPrize/villa/spiral-fitting/fit_spiral.py with continuous WindingField 3D supervision."""
from __future__ import annotations

import argparse
from pathlib import Path
import runpy
import sys
from typing import Any

from vesuvius_windsync.torch_supervision import WindingFieldSupervision


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Launch unmodified fit_spiral.py with continuous 3D WindingField supervision.")
    ap.add_argument("--windsync-field", required=True, help="Path to solved winding_field.npz.")
    ap.add_argument("--windsync-umbilicus", required=True, help="Path to umbilicus.json.")
    ap.add_argument("--spiral-fitting-dir", required=True, help="Path to ScrollPrize/villa/spiral-fitting.")
    ap.add_argument("--windsync-scale", type=float, default=1.0, help="Relative weight factor added to dense_spacing_winding_model_relative.")
    ap.add_argument("--windsync-local-pairs", type=int, default=24000, help="Cross-ray near-Z pairs sampled per step.")
    ap.add_argument("--windsync-global-pairs", type=int, default=24000, help="Global 3D pairs sampled per step.")
    ap.add_argument("--windsync-max-defect-quantile", type=float, default=0.80, help="Max residual-defect quantile kept for supervision points.")
    args, remaining = ap.parse_known_args(argv)

    spiral_dir = Path(args.spiral_fitting_dir).resolve()
    fit_script = spiral_dir / "fit_spiral.py"
    if not fit_script.is_file():
        raise FileNotFoundError(f"fit_spiral.py not found under {spiral_dir}")

    if str(spiral_dir) not in sys.path:
        sys.path.insert(0, str(spiral_dir))

    import winding_supervision

    orig_get_losses = winding_supervision.get_winding_inference_losses
    state: dict[str, WindingFieldSupervision | None] = {"sup": None}

    def _wrapped_get_losses(
        slice_to_spiral_transform: Any,
        dr_per_winding: Any,
        store: Any,
        shell_map: Any,
        cfg: Any,
        z_begin: float,
        z_end: float,
        *,
        generator: Any = None,
        with_metrics: bool = True,
    ):
        sup = state["sup"]
        if sup is None:
            sup = WindingFieldSupervision(
                args.windsync_field,
                args.windsync_umbilicus,
                device=dr_per_winding.device,
                z_range=(float(z_begin), float(z_end)),
                max_defect_quantile=float(args.windsync_max_defect_quantile),
                seed=int(cfg["optimizer_random_seed"]) if "optimizer_random_seed" in cfg else 42,
            )
            state["sup"] = sup
            print(
                f"vesuvius-windsync continuous 3D field adapter active: "
                f"{len(sup.valid_points):,} device points, scale={args.windsync_scale}, "
                f"pairs=({args.windsync_local_pairs}+{args.windsync_global_pairs})/step",
                flush=True,
            )

        losses, metrics = orig_get_losses(
            slice_to_spiral_transform,
            dr_per_winding,
            store,
            shell_map,
            cfg,
            z_begin,
            z_end,
            generator=generator,
            with_metrics=with_metrics,
        )
        field_loss, field_metrics = sup.pair_huber_loss_with_shell(
            slice_to_spiral_transform,
            dr_per_winding,
            shell_map,
            local_count=int(args.windsync_local_pairs),
            global_count=int(args.windsync_global_pairs),
            huber_delta=float(cfg["winding_model_huber_delta"]),
            with_metrics=bool(with_metrics),
            generator=generator,
        )
        losses = dict(losses)
        losses["dense_spacing_winding_model_relative"] = (
            losses["dense_spacing_winding_model_relative"] + float(args.windsync_scale) * field_loss
        )
        metrics = dict(metrics)
        metrics.update(field_metrics)
        return losses, metrics

    winding_supervision.get_winding_inference_losses = _wrapped_get_losses
    sys.argv = [str(fit_script), *remaining]
    runpy.run_path(str(fit_script), run_name="__main__")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
