from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class TargetSignalConfig:
    """Sinusoidal target state x_c(t) = amplitude * sin(omega * t)."""

    amplitude: float = 2.0
    omega: float = 1.0

    def validate(self) -> None:
        if self.omega <= 0.0:
            raise ValueError("omega must be positive")


@dataclass(frozen=True)
class PidocConfig:
    """Hyperparameters for the PIDOC van der Pol controller."""

    hidden_layers: tuple[int, ...] = (30, 30, 30, 30, 30, 30)
    control_weight: float = 1.0
    initial_position: float = 1.0
    adam_steps: int = 500
    adam_lr: float = 1e-3
    lbfgs_maxiter: int = 200
    seed: int = 1234
    device: str = "auto"
    target: TargetSignalConfig = field(default_factory=TargetSignalConfig)

    def validate(self) -> None:
        if not self.hidden_layers or any(w <= 0 for w in self.hidden_layers):
            raise ValueError("hidden_layers must contain positive integers")
        if self.control_weight < 0.0:
            raise ValueError("control_weight must be non-negative")
        if self.adam_steps < 0 or self.lbfgs_maxiter < 0:
            raise ValueError("adam_steps and lbfgs_maxiter must be non-negative")
        if self.adam_lr <= 0.0:
            raise ValueError("adam_lr must be positive")
        self.target.validate()
