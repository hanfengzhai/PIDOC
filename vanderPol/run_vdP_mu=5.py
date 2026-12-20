#!/usr/bin/env python3
"""Run PIDOC on the van der Pol oscillator with high nonlinearity mu=5 (Manuscript Sec. 4.2.3 & 4.3.1)."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from pidoc.config import PidocConfig, TargetSignalConfig
from pidoc.dynamics import VanDerPolSimulator
from pidoc.metrics import PidocMetrics
from pidoc.solver import DeepvdP, PidocSolver


def parse_args() -> argparse.Namespace:
    default_mat = Path(__file__).resolve().parents[1] / "data" / "PINC_mu5.mat"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=default_mat)
    parser.add_argument("--points", type=int, default=3000)
    parser.add_argument("--layers", type=int, default=6, help="Number of hidden layers (6, 9, 15, 30, or 50 in Table 5)")
    parser.add_argument("--neurons", type=int, default=30)
    parser.add_argument("--amplitude", type=float, default=2.0)
    parser.add_argument("--control-weight", type=float, default=1.0)
    parser.add_argument("--adam-steps", type=int, default=200)
    parser.add_argument("--lbfgs-maxiter", type=int, default=1000)
    parser.add_argument("--output", type=Path, default=Path("prediction_mu5.txt"))
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    t_train, x_train = VanDerPolSimulator.load_mat_series(args.data, state_key="x", max_points=args.points)
    cfg = PidocConfig(
        hidden_layers=tuple([args.neurons] * args.layers),
        control_weight=args.control_weight,
        initial_position=float(x_train[0, 0]),
        adam_steps=args.adam_steps,
        lbfgs_maxiter=args.lbfgs_maxiter,
        target=TargetSignalConfig(amplitude=args.amplitude, omega=1.0),
    )
    solver = PidocSolver(cfg, float(t_train.min()), float(t_train.max()))
    res = solver.fit(t_train, x_train)
    np.savetxt(args.output, res.x_pred.ravel())
    stats = PidocMetrics.summarize_trajectory(res.x_pred, res.x_target, res.loss_history, res.elapsed_s)
    print(
        f"PIDOC (mu=5, {args.layers}x{args.neurons}) finished in {res.elapsed_s:.2f}s | "
        f"loss {res.initial_loss:.3e} -> {res.final_loss:.3e} | "
        f"RMSE={stats['rmse']:.4f} | rel_L2={stats['rel_l2_error']:.4f}"
    )
