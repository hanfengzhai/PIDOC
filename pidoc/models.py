"""Fully connected tanh neural network for PIDOC."""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn


class PidocNetwork(nn.Module):
    """Tanh MLP mapping normalized time t in [-1, 1] to controlled displacement x(t) (Eqs. 3-4)."""

    def __init__(
        self,
        hidden_layers: Tuple[int, ...],
        t_min: float,
        t_max: float,
        dtype: torch.dtype = torch.float64,
    ) -> None:
        super().__init__()
        span = float(t_max - t_min)
        if abs(span) < 1e-12:
            span = 1.0
        self.register_buffer("t_min", torch.tensor([[float(t_min)]], dtype=dtype))
        self.register_buffer("t_span", torch.tensor([[span]], dtype=dtype))

        dims = [1, *hidden_layers, 1]
        layers: list[nn.Module] = []
        for idx in range(len(dims) - 1):
            linear = nn.Linear(dims[idx], dims[idx + 1], dtype=dtype)
            nn.init.xavier_normal_(linear.weight)
            nn.init.zeros_(linear.bias)
            layers.append(linear)
            if idx < len(dims) - 2:
                layers.append(nn.Tanh())
        self.network = nn.Sequential(*layers)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """Predict displacement x_pred(t)."""
        scaled = 2.0 * (t - self.t_min) / self.t_span - 1.0
        return self.network(scaled)

    def derivatives(self, t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute (x_pred, dx_pred/dt, d2x_pred/dt2) via automatic differentiation."""
        x_pred = self.forward(t)
        ones = torch.ones_like(x_pred)
        dx_dt = torch.autograd.grad(
            x_pred,
            t,
            grad_outputs=ones,
            create_graph=True,
            retain_graph=True,
        )[0]
        d2x_dt2 = torch.autograd.grad(
            dx_dt,
            t,
            grad_outputs=ones,
            create_graph=True,
            retain_graph=True,
        )[0]
        return x_pred, dx_dt, d2x_dt2
