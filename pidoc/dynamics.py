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
    def _to_column_1d(arr: np.ndarray, name: str) -> np.ndarray:
        a = np.squeeze(np.asarray(arr, dtype=np.float64))
        if a.ndim != 1:
            raise ValueError(f"Expected 1D array for {name!r}, got shape {arr.shape}")
        return a.reshape(-1, 1)

    @classmethod
    def load_mat_series(
        cls,
        mat_path: str | Path,
        state_key: str | None = None,
        max_points: int | None = 3000,
    ) -> tuple[np.ndarray, np.ndarray]:
        path = Path(mat_path)
        if not path.is_file():
            raise ValueError(f"Training file not found: {path}")
        raw = scipy.io.loadmat(str(path), squeeze_me=True)
        t_key = next((k for k in ("t", "t_10", "time") if k in raw), None)
        if t_key is None:
            raise ValueError(f"Missing time array ('t') in {path}")
        if state_key is None:
            state_key = next((k for k in ("x", "x_10") if k in raw), None)
        if state_key is None or state_key not in raw:
            raise ValueError(f"Could not find state array in {path}")

        t_arr = cls._to_column_1d(raw[t_key], t_key)
        x_arr = cls._to_column_1d(raw[state_key], state_key)
        if t_arr.shape != x_arr.shape:
            raise ValueError(f"Mismatched lengths in {path}: t={t_arr.shape}, {state_key}={x_arr.shape}")

        order = np.argsort(t_arr[:, 0])
        t_arr = t_arr[order]
        x_arr = x_arr[order]
        if max_points is not None:
            t_arr = t_arr[:max_points]
            x_arr = x_arr[:max_points]
        return t_arr, x_arr
