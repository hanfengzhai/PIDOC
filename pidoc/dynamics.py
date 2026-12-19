from __future__ import annotations

from pathlib import Path

import numpy as np
import scipy.io
from scipy.integrate import solve_ivp


class VanDerPolSimulator:
    """Integrate the uncontrolled van der Pol oscillator and load MATLAB training sets."""

    def __init__(self, mu: float = 1.0) -> None:
        self.mu = float(mu)

    def rhs(self, _t: float, state: np.ndarray) -> list[float]:
        x_val, x_dot = float(state[0]), float(state[1])
        return [x_dot, self.mu * (1.0 - x_val * x_val) * x_dot - x_val]

    def simulate(
        self,
        t_span: tuple[float, float] = (0.0, 20.0),
        y0: tuple[float, float] = (1.0, 0.0),
        n_points: int = 3000,
    ) -> dict[str, np.ndarray]:
        if n_points < 2:
            raise ValueError("n_points must be at least 2")
        if t_span[1] <= t_span[0]:
            raise ValueError("t_span end must exceed start")
        t_eval = np.linspace(t_span[0], t_span[1], n_points, dtype=np.float64)
        sol = solve_ivp(self.rhs, t_span, list(y0), t_eval=t_eval, method="RK45", rtol=1e-8, atol=1e-10)
        if not sol.success:
            raise RuntimeError(f"van der Pol integration failed: {sol.message}")
        return {
            "t": sol.t.reshape(-1, 1),
            "x": sol.y[0].reshape(-1, 1),
            "xdot": sol.y[1].reshape(-1, 1),
        }

    @staticmethod
    def load_mat_series(
        mat_path: str | Path,
        state_key: str | None = None,
        max_points: int | None = 3000,
    ) -> tuple[np.ndarray, np.ndarray]:
        path = Path(mat_path)
        if not path.is_file():
            raise ValueError(f"Training file not found: {path}")
        raw = scipy.io.loadmat(str(path))
        if "t" not in raw:
            raise ValueError(f"Missing 't' array in {path}")
        if state_key is None:
            for candidate in ("x", "x_10"):
                if candidate in raw:
                    state_key = candidate
                    break
        if state_key is None or state_key not in raw:
            raise ValueError(f"Could not find state array in {path}")
        t_arr = np.asarray(raw["t"], dtype=np.float64).reshape(-1, 1)
        x_arr = np.asarray(raw[state_key], dtype=np.float64).reshape(-1, 1)
        if max_points is not None:
            t_arr = t_arr[:max_points]
            x_arr = x_arr[:max_points]
        return t_arr, x_arr
