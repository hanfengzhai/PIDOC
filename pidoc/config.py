"""Configuration dataclasses matching Zhai & Sands (Mathematics 2022) and the comparison report."""
from __future__ import annotations

from dataclasses import dataclass, field
import math


@dataclass(frozen=True)
class TargetSignalConfig:
    """Desired sinusoidal trajectory x_D(t) = amplitude * sin(omega * t) (Eq. 10)."""

    amplitude: float = 2.0
    omega: float = 1.0

    def validate(self) -> None:
        if self.amplitude <= 0.0:
            raise ValueError(f"amplitude must be positive, got {self.amplitude}.")
        if self.omega <= 0.0:
            raise ValueError(f"omega must be positive, got {self.omega}.")


@dataclass(frozen=True)
class PidocConfig:
    """Hyperparameters for Physics-Informed Deep Operator Control (PIDOC).

    Defaults match the benchmark configuration in Zhai & Sands (Mathematics 2022):
    6x30 tanh MLP, desired amplitude Lambda=2, initial position x(0)=1,
    Lagrangian multiplier lambda=1, and L-BFGS-B optimization in float64.
    """

    hidden_layers: tuple[int, ...] = (30, 30, 30, 30, 30, 30)
    control_weight: float = 1.0
    initial_position: float = 1.0
    amplitude_scale_mode: str = "natural"
    natural_amplitude: float = 2.0
    reduction: str = "sum"
    adam_steps: int = 200
    adam_lr: float = 1e-3
    lbfgs_maxiter: int = 2000
    lbfgs_maxcor: int = 50
    lbfgs_maxls: int = 50
    dtype: str = "float64"
    seed: int = 1234
    device: str = "auto"
    target: TargetSignalConfig = field(default_factory=TargetSignalConfig)

    def validate(self) -> None:
        if not self.hidden_layers or any(w <= 0 for w in self.hidden_layers):
            raise ValueError("hidden_layers must contain positive integers.")
        if math.isnan(self.control_weight) or self.control_weight < 0.0:
            raise ValueError("control_weight must be non-negative (or math.inf for control-only mode).")
        if self.amplitude_scale_mode not in ("natural", "direct", "none"):
            raise ValueError(
                f"amplitude_scale_mode must be 'natural', 'direct', or 'none', got {self.amplitude_scale_mode!r}."
            )
        if self.natural_amplitude <= 0.0:
            raise ValueError("natural_amplitude must be positive.")
        if self.reduction not in ("sum", "mean"):
            raise ValueError(f"reduction must be 'sum' or 'mean', got {self.reduction!r}.")
        if self.adam_steps < 0 or self.lbfgs_maxiter < 0:
            raise ValueError("adam_steps and lbfgs_maxiter must be non-negative.")
        if self.adam_lr <= 0.0:
            raise ValueError("adam_lr must be positive.")
        if self.dtype not in ("float32", "float64"):
            raise ValueError(f"dtype must be 'float32' or 'float64', got {self.dtype!r}.")
        self.target.validate()

    @property
    def is_control_only(self) -> bool:
        """Return True when lambda = inf (keep only MSE_D, as in Manuscript Sec. 4.3.2)."""
        return math.isinf(self.control_weight) and self.control_weight > 0.0


@dataclass(frozen=True)
class ControlTheoryConfig:
    """Parameters for deterministic van der Pol controllers (FF, FB, and Combined C)."""

    mu: float = 1.0
    target: TargetSignalConfig = field(default_factory=lambda: TargetSignalConfig(amplitude=5.0, omega=1.0))
    y0: tuple[float, float] = (1.0, 0.0)
    t_span: tuple[float, float] = (0.0, 50.0)
    n_points: int = 5000
    lqr_q: tuple[float, float] = (1.0, 1.0)
    lqr_r: float = 1.0

    def validate(self) -> None:
        self.target.validate()
        if self.n_points < 2:
            raise ValueError("n_points must be at least 2.")
        if self.t_span[1] <= self.t_span[0]:
            raise ValueError("t_span end must exceed start.")
        if any(q < 0.0 for q in self.lqr_q) or self.lqr_r <= 0.0:
            raise ValueError("LQR weights require Q >= 0 and R > 0.")
