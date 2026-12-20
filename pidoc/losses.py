"""Signal-encoded physics-informed control loss (Manuscript Eqs. 6-11, Report Eqs. 4-7)."""
from __future__ import annotations

import math
from typing import Dict, Tuple

import torch

from pidoc.config import TargetSignalConfig


class PidocLoss:
    """Composite PIDOC objective: L = MSE_NN + MSE_I + lambda * MSE_D.

    Supports:
    - Amplitude-scaled data loss (Eq. 11 / Report Eq. 7):
      * 'natural': scales x_pred by natural_amplitude / Lambda (= 2 / Lambda,
        matching the published experiments across Lambda = 1..9 and identity at Lambda = 2).
      * 'direct': scales x_pred by 1 / Lambda (literal Eq. 11 notation).
      * 'none': unscaled (x_data - x_pred).
    - lambda = 0 (pure data + IC fitting, Manuscript Fig. 10).
    - lambda = math.inf (control-only MSE_D mode, Manuscript Sec. 4.3.2 & Table 6).
    - 'sum' reduction (matching the original TensorFlow implementation) or 'mean' reduction.
    """

    def __init__(
        self,
        target: TargetSignalConfig,
        control_weight: float = 1.0,
        initial_position: float = 1.0,
        amplitude_scale_mode: str = "natural",
        natural_amplitude: float = 2.0,
        reduction: str = "sum",
    ) -> None:
        target.validate()
        if math.isnan(control_weight) or control_weight < 0.0:
            raise ValueError("control_weight must be non-negative (or math.inf).")
        if amplitude_scale_mode not in ("natural", "direct", "none"):
            raise ValueError(f"Invalid amplitude_scale_mode: {amplitude_scale_mode!r}.")
        if reduction not in ("sum", "mean"):
            raise ValueError(f"Invalid reduction: {reduction!r}.")

        self.target = target
        self.control_weight = float(control_weight)
        self.initial_position = float(initial_position)
        self.amplitude_scale_mode = amplitude_scale_mode
        self.natural_amplitude = float(natural_amplitude)
        self.reduction = reduction

    def target_signals(self, t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return desired trajectory (x_D, x_dot_D, x_ddot_D) from Eq. (10)."""
        amp = self.target.amplitude
        omega = self.target.omega
        x_d = amp * torch.sin(omega * t)
        x_d_dot = amp * omega * torch.cos(omega * t)
        x_d_ddot = -amp * (omega ** 2) * torch.sin(omega * t)
        return x_d, x_d_dot, x_d_ddot

    def _data_scale(self) -> float:
        if self.amplitude_scale_mode == "natural":
            return self.natural_amplitude / self.target.amplitude
        if self.amplitude_scale_mode == "direct":
            return 1.0 / self.target.amplitude
        return 1.0

    def _reduce(self, sq_err: torch.Tensor) -> torch.Tensor:
        if self.reduction == "mean":
            return torch.mean(sq_err)
        return torch.sum(sq_err)

    def evaluate(
        self,
        t: torch.Tensor,
        x_data: torch.Tensor,
        x_pred: torch.Tensor,
        x_dd_pred: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Evaluate total loss and individual MSE_NN, MSE_I, and MSE_D components."""
        x_d, _, x_dd_d = self.target_signals(t)
        control_residual = (x_d - x_pred) + (x_dd_d - x_dd_pred)
        t0_idx = int(torch.argmin(t.detach()).item())
        ic_residual = x_pred[t0_idx] - self.initial_position
        data_residual = x_data - (x_pred * self._data_scale())

        loss_control = self._reduce(control_residual ** 2)
        loss_ic = torch.sum(ic_residual ** 2)
        loss_data = self._reduce(data_residual ** 2)

        if math.isinf(self.control_weight):
            total = loss_control
        elif self.control_weight == 0.0:
            total = loss_data + loss_ic
        else:
            total = loss_data + loss_ic + self.control_weight * loss_control

        return {
            "total": total,
            "control": loss_control,
            "initial": loss_ic,
            "data": loss_data,
        }
