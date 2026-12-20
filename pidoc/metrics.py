"""Evaluation metrics matching Manuscript Eqs. (12)-(15) and Report Eq. (17)."""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np


class PidocMetrics:
    """Compute trajectory accuracy, derivative errors, mean loss, and normalized runtime."""

    @staticmethod
    def rmse(x_pred: np.ndarray, x_target: np.ndarray) -> float:
        """Root mean square position tracking error."""
        p = np.asarray(x_pred, dtype=np.float64).ravel()
        d = np.asarray(x_target, dtype=np.float64).ravel()
        return float(np.sqrt(np.mean((p - d) ** 2)))

    @staticmethod
    def relative_l2_error(x_pred: np.ndarray, x_target: np.ndarray) -> float:
        """Relative L2 trajectory tracking error ||x_pred - x_D||_2 / ||x_D||_2."""
        p = np.asarray(x_pred, dtype=np.float64).ravel()
        d = np.asarray(x_target, dtype=np.float64).ravel()
        denom = float(np.linalg.norm(d))
        if denom == 0.0:
            return float("inf")
        return float(np.linalg.norm(p - d) / denom)

    @staticmethod
    def mean_relative_error(
        x_pred: np.ndarray,
        x_target: np.ndarray,
        eps: float = 1e-2,
    ) -> float:
        """Mean absolute relative error away from zero crossings (Eq. 12 / Report Eq. 17)."""
        p = np.asarray(x_pred, dtype=np.float64).ravel()
        d = np.asarray(x_target, dtype=np.float64).ravel()
        mask = np.abs(d) > eps
        if not np.any(mask):
            return float("nan")
        return float(np.mean(np.abs((p[mask] - d[mask]) / d[mask])))

    @staticmethod
    def mean_loss(loss_history: Sequence[float]) -> float:
        """Mean objective value L_bar across optimization iterations (Eq. 13)."""
        arr = np.asarray(loss_history, dtype=np.float64)
        if arr.size == 0:
            return float("nan")
        return float(np.mean(arr))

    @staticmethod
    def normalized_time_per_iter(
        elapsed_s: float,
        n_iters: int,
        benchmark_time_per_iter: float,
    ) -> float:
        """Normalized per-iteration training time T_tilde = (T / M) / T_hat_dagger (Eq. 14)."""
        if n_iters <= 0 or benchmark_time_per_iter <= 0.0:
            return float("nan")
        return float((elapsed_s / n_iters) / benchmark_time_per_iter)

    @staticmethod
    def derivative_errors(
        x_dot_pred: np.ndarray,
        x_ddot_pred: np.ndarray,
        x_dot_target: np.ndarray,
        x_ddot_target: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Velocity and acceleration tracking errors E_xdot and E_xddot (Eq. 15)."""
        e_dot = np.asarray(x_dot_target, dtype=np.float64) - np.asarray(x_dot_pred, dtype=np.float64)
        e_ddot = np.asarray(x_ddot_target, dtype=np.float64) - np.asarray(x_ddot_pred, dtype=np.float64)
        return e_dot, e_ddot

    @classmethod
    def summarize_trajectory(
        cls,
        x_pred: np.ndarray,
        x_target: np.ndarray,
        loss_history: Optional[Sequence[float]] = None,
        elapsed_s: Optional[float] = None,
    ) -> Dict[str, float]:
        """Return standard summary metrics for a controlled trajectory."""
        summary: Dict[str, float] = {
            "rmse": cls.rmse(x_pred, x_target),
            "rel_l2_error": cls.relative_l2_error(x_pred, x_target),
            "mean_rel_error": cls.mean_relative_error(x_pred, x_target),
        }
        if loss_history is not None:
            summary["mean_loss"] = cls.mean_loss(loss_history)
            summary["n_iters"] = float(len(loss_history))
        if elapsed_s is not None:
            summary["elapsed_s"] = float(elapsed_s)
        return summary
