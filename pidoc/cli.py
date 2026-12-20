"""Command-line interface for running PIDOC and deterministic control baselines."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict

import numpy as np

from pidoc.config import ControlTheoryConfig, PidocConfig, TargetSignalConfig
from pidoc.controllers import DeterministicControlSimulator
from pidoc.dynamics import VanDerPolSimulator
from pidoc.metrics import PidocMetrics
from pidoc.plotting import PidocPlotter
from pidoc.solver import PidocSolver


class PidocRunner:
    """Command-line entry point for PIDOC and deterministic control benchmarks."""

    @staticmethod
    def build_parser() -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(
            description="Run PIDOC (PyTorch 2) or deterministic FF/FB/C van der Pol controllers."
        )
        parser.add_argument("--data", type=Path, default=None, help="Optional .mat training file")
        parser.add_argument("--state-key", type=str, default=None, help="Optional state array key in .mat file")
        parser.add_argument("--mu", type=float, default=1.0, help="van der Pol nonlinearity parameter mu")
        parser.add_argument("--t-end", type=float, default=30.0, help="Simulation end time (30 in paper, 50 in report)")
        parser.add_argument("--points", type=int, default=3000, help="Number of time samples N")
        parser.add_argument("--x0", type=float, default=1.0, help="Initial position x(0)")
        parser.add_argument("--xdot0", type=float, default=0.0, help="Initial velocity x'(0)")
        parser.add_argument("--noise-level", type=float, default=0.0, help="Multiplicative Gaussian noise level")
        parser.add_argument("--layers", type=int, default=6, help="Number of hidden layers")
        parser.add_argument("--neurons", type=int, default=30, help="Neurons per hidden layer")
        parser.add_argument("--control-weight", type=float, default=1.0, help="Lagrangian multiplier lambda (use 'inf' for control-only)")
        parser.add_argument("--amplitude", type=float, default=2.0, help="Desired sinusoidal amplitude Lambda")
        parser.add_argument("--omega", type=float, default=1.0, help="Desired angular frequency omega")
        parser.add_argument(
            "--amplitude-scale-mode",
            choices=["natural", "direct", "none"],
            default="natural",
            help="Data-loss amplitude scaling mode matching Eq. (11)",
        )
        parser.add_argument("--reduction", choices=["sum", "mean"], default="sum")
        parser.add_argument("--adam-steps", type=int, default=200)
        parser.add_argument("--lbfgs-maxiter", type=int, default=1000)
        parser.add_argument("--dtype", choices=["float64", "float32"], default="float64")
        parser.add_argument("--device", default="auto")
        parser.add_argument("--seed", type=int, default=1234)
        parser.add_argument(
            "--compare-deterministic",
            action="store_true",
            help="Also run idealized nonlinear FF, LQR FB, and combined C baselines",
        )
        parser.add_argument("--save-pred", type=Path, default=None, help="Optional path to save x_pred")
        parser.add_argument("--save-fig", type=Path, default=None, help="Optional path to save Fig. 4 style plot")
        return parser

    def execute(self, args: argparse.Namespace) -> Dict[str, object]:
        if args.data is not None:
            t_arr, x_arr = VanDerPolSimulator.load_mat_series(
                args.data,
                state_key=args.state_key,
                max_points=args.points,
                t_end=args.t_end,
            )
            xdot_inherent = np.gradient(x_arr.ravel(), t_arr.ravel()).reshape(-1, 1)
        else:
            sim = VanDerPolSimulator(mu=args.mu).simulate(
                t_span=(0.0, args.t_end),
                y0=(args.x0, args.xdot0),
                n_points=args.points,
            )
            t_arr, x_arr, xdot_inherent = sim["t"], sim["x"], sim["xdot"]

        if args.noise_level > 0.0:
            x_arr = VanDerPolSimulator.add_gaussian_noise(x_arr, noise_level=args.noise_level, seed=args.seed)

        cfg = PidocConfig(
            hidden_layers=tuple([int(args.neurons)] * int(args.layers)),
            control_weight=float(args.control_weight),
            initial_position=float(x_arr[0, 0]),
            amplitude_scale_mode=args.amplitude_scale_mode,
            reduction=args.reduction,
            adam_steps=args.adam_steps,
            lbfgs_maxiter=args.lbfgs_maxiter,
            dtype=args.dtype,
            seed=args.seed,
            device=args.device,
            target=TargetSignalConfig(amplitude=args.amplitude, omega=args.omega),
        )
        solver = PidocSolver(cfg, float(t_arr.min()), float(t_arr.max()))
        result = solver.fit(t_arr, x_arr)

        if args.save_pred is not None:
            args.save_pred.parent.mkdir(parents=True, exist_ok=True)
            np.savetxt(args.save_pred, result.x_pred.ravel())

        if args.save_fig is not None:
            PidocPlotter().plot_benchmark_result(result, x_arr, xdot_inherent, out_path=args.save_fig)

        metrics = PidocMetrics.summarize_trajectory(
            result.x_pred,
            result.x_target,
            loss_history=result.loss_history,
            elapsed_s=result.elapsed_s,
        )
        summary: Dict[str, object] = {
            "initial_loss": result.initial_loss,
            "final_loss": result.final_loss,
            "ic_error": float(abs(result.x_pred[0, 0] - cfg.initial_position)),
            **metrics,
        }

        if args.compare_deterministic:
            ctrl_cfg = ControlTheoryConfig(
                mu=args.mu,
                target=cfg.target,
                y0=(float(x_arr[0, 0]), float(xdot_inherent[0, 0])),
                t_span=(float(t_arr.min()), float(t_arr.max())),
                n_points=len(t_arr),
            )
            det_runs = DeterministicControlSimulator(ctrl_cfg).simulate_all()
            summary["deterministic"] = {
                mode: PidocMetrics.summarize_trajectory(run.x, run.x_target, elapsed_s=run.elapsed_s)
                for mode, run in det_runs.items()
            }

        return summary


if __name__ == "__main__":
    runner = PidocRunner()
    parsed = runner.build_parser().parse_args()
    print(json.dumps(runner.execute(parsed), indent=2))
