#!/usr/bin/env python3
"""Generate unforced van der Pol training data with scipy.integrate.odeint (Manuscript Sec. 2.2)."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import numpy as np
import scipy.io

from pidoc.dynamics import VanDerPolSimulator


def run_vanderpol(
    yinit: Tuple[float, float] = (1.0, 0.0),
    tfinal: float = 30.0,
    mu: float = 1.0,
    n_points: int = 3000,
) -> Tuple[np.ndarray, np.ndarray]:
    """Simulate the unforced van der Pol oscillator and return (states [N,2], times [N])."""
    sim = VanDerPolSimulator(mu=mu).simulate(
        t_span=(0.0, float(tfinal)),
        y0=(float(yinit[0]), float(yinit[1])),
        n_points=int(n_points),
        method="odeint",
        rtol=1e-6,
        atol=1e-10,
    )
    states = np.hstack([sim["x"], sim["xdot"]])
    return states, sim["t"].ravel()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mu", type=float, default=1.0)
    parser.add_argument("--tfinal", type=float, default=30.0)
    parser.add_argument("--points", type=int, default=3000)
    parser.add_argument("--x0", type=float, default=1.0)
    parser.add_argument("--xdot0", type=float, default=0.0)
    parser.add_argument("--out-dir", type=Path, default=Path("."))
    parser.add_argument("--mat-out", type=Path, default=None, help="Optional MATLAB .mat output path")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    states, times = run_vanderpol((args.x0, args.xdot0), tfinal=args.tfinal, mu=args.mu, n_points=args.points)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.savetxt(args.out_dir / "t.txt", times)
    np.savetxt(args.out_dir / "x.txt", states[:, 0])
    np.savetxt(args.out_dir / "xdot.txt", states[:, 1])
    if args.mat_out is not None:
        args.mat_out.parent.mkdir(parents=True, exist_ok=True)
        scipy.io.savemat(
            str(args.mat_out),
            {"t": times.reshape(-1, 1), "x": states[:, 0:1], "xdot": states[:, 1:2]},
        )
    print(f"Generated {len(times)} samples for mu={args.mu} on [0, {args.tfinal}].")
