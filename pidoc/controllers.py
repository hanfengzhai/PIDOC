"""Deterministic control baselines for the forced van der Pol system (Report Sec. 3.2, Eqs. 8-16).

Implements:
- Idealized nonlinear feed-forward control (FF, Eq. 15)
- Linearized LQR PD feedback control (FB, Eqs. 9-14)
- Combined feed-forward + feedback control (C, Eq. 16)
"""
from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Dict, Tuple

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import solve_continuous_are

from pidoc.config import ControlTheoryConfig


@dataclass
class DeterministicControlResult:
    """Simulated state trajectory and diagnostics for a deterministic controller."""

    mode: str
    t: np.ndarray
    x: np.ndarray
    xdot: np.ndarray
    xddot: np.ndarray
    x_target: np.ndarray
    xdot_target: np.ndarray
    xddot_target: np.ndarray
    kp: float
    kd: float
    elapsed_s: float


class DeterministicControlSimulator:
    """Pure-Python equivalent of the deterministic control baselines in the comparison report."""

    def __init__(self, config: ControlTheoryConfig) -> None:
        config.validate()
        self.config = config
        self.kp, self.kd = self.compute_lqr_gains(config.mu, config.lqr_q, config.lqr_r)

    @staticmethod
    def compute_lqr_gains(
        mu: float,
        q_diag: Tuple[float, float] = (1.0, 1.0),
        r_weight: float = 1.0,
    ) -> Tuple[float, float]:
        """Solve the continuous algebraic Riccati equation (Report Eqs. 9-13) for (Kp, Kd)."""
        a_mat = np.array([[0.0, 1.0], [-1.0, float(mu)]], dtype=np.float64)
        b_mat = np.array([[0.0], [1.0]], dtype=np.float64)
        q_mat = np.diag([float(q_diag[0]), float(q_diag[1])])
        r_mat = np.array([[float(r_weight)]], dtype=np.float64)
        s_mat = solve_continuous_are(a_mat, b_mat, q_mat, r_mat)
        k_gain = (np.linalg.inv(r_mat) @ b_mat.T @ s_mat).ravel()
        return float(k_gain[0]), float(k_gain[1])

    def desired_state(self, t: float | np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate desired sinusoidal trajectory (x_d, x_d', x_d'')."""
        amp = self.config.target.amplitude
        omega = self.config.target.omega
        x_d = amp * np.sin(omega * t)
        xdot_d = amp * omega * np.cos(omega * t)
        xddot_d = -amp * (omega ** 2) * np.sin(omega * t)
        return x_d, xdot_d, xddot_d

    def control_force(self, t: float, x: float, xdot: float, mode: str) -> float:
        """Compute forcing input F(t) for 'feedforward' (FF), 'feedback' (FB), or 'combined' (C)."""
        x_d, xdot_d, xddot_d = self.desired_state(t)
        mu = self.config.mu

        f_ff = float(xddot_d - mu * (1.0 - x_d * x_d) * xdot_d + x_d)
        f_fb = float(self.kp * (x_d - x) + self.kd * (xdot_d - xdot))

        key = mode.strip().lower()
        if key in ("ff", "feedforward"):
            return f_ff
        if key in ("fb", "feedback"):
            return f_fb
        if key in ("c", "combined"):
            return f_ff + f_fb
        raise ValueError(f"Unknown deterministic control mode {mode!r}; expected 'FF', 'FB', or 'C'.")

    def simulate(self, mode: str = "FF", rtol: float = 1e-6, atol: float = 1e-10) -> DeterministicControlResult:
        """Integrate the forced van der Pol system x'' - mu*(1 - x^2)*x' + x = F(t)."""
        t_eval = np.linspace(self.config.t_span[0], self.config.t_span[1], self.config.n_points, dtype=np.float64)
        mu = self.config.mu

        def ode_rhs(t_val: float, state: np.ndarray) -> list[float]:
            x_val, xdot_val = float(state[0]), float(state[1])
            force = self.control_force(t_val, x_val, xdot_val, mode)
            xddot_val = mu * (1.0 - x_val * x_val) * xdot_val - x_val + force
            return [xdot_val, xddot_val]

        t0 = time.perf_counter()
        sol = solve_ivp(
            ode_rhs,
            self.config.t_span,
            list(self.config.y0),
            t_eval=t_eval,
            method="Radau" if abs(mu) >= 5.0 else "RK45",
            rtol=rtol,
            atol=atol,
        )
        elapsed_s = time.perf_counter() - t0
        if not sol.success:
            raise RuntimeError(f"Deterministic control integration ({mode}) failed: {sol.message}")

        x_arr = sol.y[0].reshape(-1, 1)
        xdot_arr = sol.y[1].reshape(-1, 1)
        t_col = sol.t.reshape(-1, 1)
        xddot_arr = np.array(
            [
                mu * (1.0 - x_arr[i, 0] ** 2) * xdot_arr[i, 0]
                - x_arr[i, 0]
                + self.control_force(float(t_col[i, 0]), float(x_arr[i, 0]), float(xdot_arr[i, 0]), mode)
                for i in range(t_col.shape[0])
            ],
            dtype=np.float64,
        ).reshape(-1, 1)

        x_d, xdot_d, xddot_d = self.desired_state(t_col)
        return DeterministicControlResult(
            mode=mode.upper(),
            t=t_col,
            x=x_arr,
            xdot=xdot_arr,
            xddot=xddot_arr,
            x_target=x_d,
            xdot_target=xdot_d,
            xddot_target=xddot_d,
            kp=self.kp,
            kd=self.kd,
            elapsed_s=elapsed_s,
        )

    def simulate_all(self) -> Dict[str, DeterministicControlResult]:
        """Run FF, FB, and Combined C baselines under identical settings."""
        return {mode: self.simulate(mode) for mode in ("FF", "FB", "C")}
