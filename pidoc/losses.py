from __future__ import annotations

import torch

from pidoc.config import TargetSignalConfig


class PidocLoss:
    """Signal-encoded constrained control loss matching the published PIDOC formulation."""

    def __init__(
        self,
        target: TargetSignalConfig,
        control_weight: float = 1.0,
        initial_position: float = 1.0,
    ) -> None:
        target.validate()
        if control_weight < 0.0:
            raise ValueError("control_weight must be non-negative")
        self.target = target
        self.control_weight = float(control_weight)
        self.initial_position = float(initial_position)

    def target_signals(self, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        amp = self.target.amplitude
        omega = self.target.omega
        x_c = amp * torch.sin(omega * t)
        x_dd_c = -amp * (omega ** 2) * torch.sin(omega * t)
        return x_c, x_dd_c

    def evaluate(
        self,
        t: torch.Tensor,
        x_data: torch.Tensor,
        x_pred: torch.Tensor,
        x_dd_pred: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        x_c, x_dd_c = self.target_signals(t)
        control_residual = (x_c - x_pred) + (x_dd_c - x_dd_pred)
        t0_idx = int(torch.argmin(t.detach()).item())
        ic_residual = x_pred[t0_idx] - self.initial_position

        loss_control = torch.sum(control_residual ** 2)
        loss_ic = torch.sum(ic_residual ** 2)
        loss_data = torch.sum((x_data - x_pred) ** 2)
        total = self.control_weight * loss_control + loss_ic + loss_data
        return {
            "total": total,
            "control": loss_control,
            "initial": loss_ic,
            "data": loss_data,
        }
