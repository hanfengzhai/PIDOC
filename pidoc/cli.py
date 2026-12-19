from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from pidoc.config import PidocConfig, TargetSignalConfig
from pidoc.dynamics import VanDerPolSimulator
from pidoc.solver import PidocSolver


class PidocRunner:
    """Command-line entry point for PIDOC."""

    @staticmethod
    def build_parser() -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(description="Run PIDOC van der Pol control in PyTorch 2.")
        parser.add_argument("--data", type=Path, default=None, help="Optional .mat training file")
        parser.add_argument("--mu", type=float, default=1.0, help="van der Pol nonlinearity parameter")
        parser.add_argument("--points", type=int, default=400)
        parser.add_argument("--control-weight", type=float, default=1.0)
        parser.add_argument("--amplitude", type=float, default=2.0)
        parser.add_argument("--omega", type=float, default=1.0)
        parser.add_argument("--adam-steps", type=int, default=300)
        parser.add_argument("--lbfgs-maxiter", type=int, default=100)
        parser.add_argument("--device", default="auto")
        parser.add_argument("--save-pred", type=Path, default=None)
        return parser

    def execute(self, args: argparse.Namespace) -> dict[str, float]:
        if args.data is not None:
            t_arr, x_arr = VanDerPolSimulator.load_mat_series(args.data, max_points=args.points)
        else:
            sim = VanDerPolSimulator(mu=args.mu).simulate(n_points=args.points)
            t_arr, x_arr = sim["t"], sim["x"]

        cfg = PidocConfig(
            control_weight=args.control_weight,
            initial_position=float(x_arr[0, 0]),
            adam_steps=args.adam_steps,
            lbfgs_maxiter=args.lbfgs_maxiter,
            device=args.device,
            target=TargetSignalConfig(amplitude=args.amplitude, omega=args.omega),
        )
        solver = PidocSolver(cfg, float(t_arr.min()), float(t_arr.max()))
        result = solver.fit(t_arr, x_arr)
        if args.save_pred is not None:
            args.save_pred.parent.mkdir(parents=True, exist_ok=True)
            np.savetxt(args.save_pred, result.x_pred.ravel())
        return {
            "initial_loss": result.initial_loss,
            "final_loss": result.final_loss,
            "ic_error": float(abs(result.x_pred[0, 0] - cfg.initial_position)),
        }


if __name__ == "__main__":
    runner = PidocRunner()
    parsed = runner.build_parser().parse_args()
    summary = runner.execute(parsed)
    print(json.dumps(summary, indent=2))
