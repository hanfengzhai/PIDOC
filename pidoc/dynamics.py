"""Uncontrolled van der Pol simulator, noise injection, and MATLAB dataset loader."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import scipy.io
from scipy.integrate import odeint, solve_ivp


class VanDerPolSimulator:
    """Integrate the unforced van der Pol oscillator x'' - mu*(1 - x^2)*x' + x = 0 (Eq. 1)."""

    def __init__(self, mu: float = 1.0) -> None:
        self.mu = float(mu)

    def rhs(self, _t: float, state: np.ndarray) -> list[float]:
        """First-order state derivative [x', x'']."""
        x_val, x_dot = float(state[0]), float(state[1])
        return [x_dot, self.mu * (1.0 - x_val * x_val) * x_dot - x_val]

    def acceleration(self, x: np.ndarray, x_dot: np.ndarray) -> np.ndarray:
        """Compute exact analytical acceleration x'' = mu*(1 - x^2)*x' - x."""
        return self.mu * (1.0 - x * x) * x_dot - x

    def simulate(
        self,
        t_span: Tuple[float, float] = (0.0, 30.0),
        y0: Tuple[float, float] = (1.0, 0.0),
        n_points: int = 3000,
        method: str = "odeint",
        rtol: float = 1e-6,
        atol: float = 1e-10,
    ) -> Dict[str, np.ndarray]:
        """Simulate the unforced van der Pol oscillator (defaults match Manuscript Sec. 2.2)."""
        if n_points < 2:
            raise ValueError("n_points must be at least 2.")
        if t_span[1] <= t_span[0]:
            raise ValueError("t_span end must exceed start.")
        t_eval = np.linspace(t_span[0], t_span[1], n_points, dtype=np.float64)

        solver_name = method.strip().lower()
        if solver_name == "odeint":
            sol = odeint(
                lambda y, t: self.rhs(t, y),
                list(y0),
                t_eval,
                rtol=rtol,
                atol=atol,
            )
            x_arr = sol[:, 0].reshape(-1, 1)
            xdot_arr = sol[:, 1].reshape(-1, 1)
        elif solver_name in ("rk45", "radau", "bdf", "dop853", "lsoda"):
            sol_ivp = solve_ivp(
                self.rhs,
                t_span,
                list(y0),
                t_eval=t_eval,
                method=method.upper() if solver_name != "radau" else "Radau",
                rtol=rtol,
                atol=atol,
            )
            if not sol_ivp.success:
                raise RuntimeError(f"van der Pol integration failed: {sol_ivp.message}")
            x_arr = sol_ivp.y[0].reshape(-1, 1)
            xdot_arr = sol_ivp.y[1].reshape(-1, 1)
        else:
            raise ValueError(f"Unsupported integration method {method!r}.")

        xddot_arr = self.acceleration(x_arr, xdot_arr)
        return {
            "t": t_eval.reshape(-1, 1),
            "x": x_arr,
            "xdot": xdot_arr,
            "xddot": xddot_arr,
        }

    @staticmethod
    def add_gaussian_noise(
        x: np.ndarray,
        noise_level: float = 0.0,
        seed: Optional[int] = 1234,
    ) -> np.ndarray:
        """Apply multiplicative Gaussian disturbance x*(1 + n*randn) (Review Reply Q3, Eq. 1)."""
        if noise_level < 0.0:
            raise ValueError("noise_level must be non-negative.")
        arr = np.asarray(x, dtype=np.float64)
        if noise_level == 0.0:
            return arr.copy()
        rng = np.random.default_rng(seed)
        return arr * (1.0 + float(noise_level) * rng.standard_normal(arr.shape))

    @staticmethod
    def _to_column_1d(arr: np.ndarray, name: str) -> np.ndarray:
        a = np.squeeze(np.asarray(arr, dtype=np.float64))
        if a.ndim != 1:
            raise ValueError(f"Expected 1D array for {name!r}, got shape {arr.shape}.")
        return a.reshape(-1, 1)

    @classmethod
    def load_mat_series(
        cls,
        mat_path: str | Path,
        state_key: Optional[str] = None,
        max_points: Optional[int] = 3000,
        t_end: Optional[float] = 30.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Load a (t, x) training series from any shipped MATLAB .mat file."""
        path = Path(mat_path)
        if not path.is_file():
            raise FileNotFoundError(f"Training file not found: {path}")
        raw = scipy.io.loadmat(str(path), squeeze_me=True)

        t_key = next((k for k in ("t", "tt", "t_10", "time") if k in raw), None)
        if t_key is None:
            raise ValueError(f"Missing time array ('t') in {path}.")

        if state_key is None:
            state_key = next((k for k in ("x", "xx", "x_1", "x_5", "x_10") if k in raw), None)
        if state_key is None or state_key not in raw:
            raise ValueError(f"Could not find state array in {path}.")

        t_arr = cls._to_column_1d(raw[t_key], t_key)
        x_arr = cls._to_column_1d(raw[state_key], state_key)
        if t_arr.shape != x_arr.shape:
            raise ValueError(f"Mismatched lengths in {path}: {t_key}={t_arr.shape}, {state_key}={x_arr.shape}.")

        order = np.argsort(t_arr[:, 0])
        t_arr = t_arr[order]
        x_arr = x_arr[order]
        if t_end is not None:
            mask = t_arr[:, 0] <= float(t_end) + 1e-12
            if int(np.sum(mask)) >= 2:
                t_arr = t_arr[mask]
                x_arr = x_arr[mask]
        if max_points is not None:
            if max_points < 2:
                raise ValueError("max_points must be at least 2.")
            if max_points < len(t_arr):
                idx = np.linspace(0, len(t_arr) - 1, int(max_points), dtype=int)
                t_arr = t_arr[idx]
                x_arr = x_arr[idx]
        return t_arr, x_arr
