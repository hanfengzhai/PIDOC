"""PIDOC: Signal-encoded physics-informed deep learning for nonlinear van der Pol control."""
from __future__ import annotations

import importlib
from typing import Any

from pidoc.config import (
    ControlTheoryConfig,
    PidocConfig,
    TargetSignalConfig,
)

__version__ = "2.2.0"

_LAZY_EXPORTS = {
    "DeepvdP": ("pidoc.solver", "DeepvdP"),
    "DeterministicControlResult": ("pidoc.controllers", "DeterministicControlResult"),
    "DeterministicControlSimulator": ("pidoc.controllers", "DeterministicControlSimulator"),
    "PidocLoss": ("pidoc.losses", "PidocLoss"),
    "PidocMetrics": ("pidoc.metrics", "PidocMetrics"),
    "PidocNetwork": ("pidoc.models", "PidocNetwork"),
    "PidocPlotter": ("pidoc.plotting", "PidocPlotter"),
    "PidocResult": ("pidoc.solver", "PidocResult"),
    "PidocSolver": ("pidoc.solver", "PidocSolver"),
    "VanDerPolSimulator": ("pidoc.dynamics", "VanDerPolSimulator"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        module_name, attr_name = _LAZY_EXPORTS[name]
        module = importlib.import_module(module_name)
        return getattr(module, attr_name)
    raise AttributeError(f"module 'pidoc' has no attribute {name!r}")


__all__ = [
    "ControlTheoryConfig",
    "DeepvdP",
    "DeterministicControlResult",
    "DeterministicControlSimulator",
    "PidocConfig",
    "PidocLoss",
    "PidocMetrics",
    "PidocNetwork",
    "PidocPlotter",
    "PidocResult",
    "PidocSolver",
    "TargetSignalConfig",
    "VanDerPolSimulator",
    "__version__",
]
