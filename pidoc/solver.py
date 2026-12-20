"""PyTorch 2 + SciPy L-BFGS-B solver for PIDOC and backward-compatible DeepvdP adapter."""
from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import List, Tuple

import numpy as np
from scipy.optimize import minimize
import torch

from pidoc.config import PidocConfig, TargetSignalConfig
from pidoc.losses import PidocLoss
from pidoc.models import PidocNetwork


@dataclass
class PidocResult:
    """Outputs and diagnostics from a PIDOC optimization run."""

    initial_loss: float
    final_loss: float
    t: np.ndarray
    x_pred: np.ndarray
    x_dot_pred: np.ndarray
    x_ddot_pred: np.ndarray
    x_target: np.ndarray
    x_dot_target: np.ndarray
    x_ddot_target: np.ndarray
    loss_history: List[float] = field(default_factory=list)
    elapsed_s: float = 0.0


class PidocSolver:
    """Train PIDOC via optional Adam warm-up followed by SciPy L-BFGS-B optimization."""

    def __init__(self, config: PidocConfig, t_min: float, t_max: float) -> None:
        config.validate()
        self.config = config
        self.device = (
            torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if config.device == "auto"
            else torch.device(config.device)
        )
        self.torch_dtype = torch.float64 if config.dtype == "float64" else torch.float32
        torch.manual_seed(config.seed)
        np.random.seed(config.seed)

        self.model = PidocNetwork(
            config.hidden_layers,
            t_min,
            t_max,
            dtype=self.torch_dtype,
        ).to(self.device)
        self.criterion = PidocLoss(
            target=config.target,
            control_weight=config.control_weight,
            initial_position=config.initial_position,
            amplitude_scale_mode=config.amplitude_scale_mode,
            natural_amplitude=config.natural_amplitude,
            reduction=config.reduction,
        )

    def _pack_parameters(self) -> np.ndarray:
        parts = [p.detach().cpu().numpy().ravel() for p in self.model.parameters()]
        return np.concatenate(parts).astype(np.float64)

    def _unpack_parameters(self, vector: np.ndarray) -> None:
        offset = 0
        with torch.no_grad():
            for p in self.model.parameters():
                numel = p.numel()
                chunk = vector[offset : offset + numel].reshape(p.shape)
                p.copy_(torch.from_numpy(chunk).to(device=p.device, dtype=p.dtype))
                offset += numel

    def _loss_and_grad(self, t_tensor: torch.Tensor, x_tensor: torch.Tensor) -> Tuple[float, np.ndarray]:
        self.model.zero_grad()
        t_req = t_tensor.detach().requires_grad_(True)
        x_pred, _, x_dd_pred = self.model.derivatives(t_req)
        total = self.criterion.evaluate(t_req, x_tensor, x_pred, x_dd_pred)["total"]
        total.backward()
        grads = [
            (p.grad.detach().cpu().numpy().ravel() if p.grad is not None else np.zeros(p.numel()))
            for p in self.model.parameters()
        ]
        return float(total.detach().cpu().item()), np.concatenate(grads).astype(np.float64)

    def fit(self, t: np.ndarray, x_data: np.ndarray) -> PidocResult:
        """Fit the PIDOC neural controller to training data (t, x_data)."""
        np_dtype = np.float64 if self.torch_dtype == torch.float64 else np.float32
        t_arr = np.asarray(t, dtype=np_dtype).reshape(-1, 1)
        x_arr = np.asarray(x_data, dtype=np_dtype).reshape(-1, 1)
        if t_arr.shape != x_arr.shape:
            raise ValueError(f"t shape {t_arr.shape} does not match x_data shape {x_arr.shape}.")

        t_tensor = torch.from_numpy(t_arr).to(self.device)
        x_tensor = torch.from_numpy(x_arr).to(self.device)

        t_start = time.perf_counter()
        initial_loss, _ = self._loss_and_grad(t_tensor, x_tensor)
        best_loss = initial_loss
        best_vec = self._pack_parameters()
        loss_history: List[float] = [initial_loss]

        if self.config.adam_steps > 0:
            optimizer = torch.optim.Adam(self.model.parameters(), lr=self.config.adam_lr)
            for _ in range(self.config.adam_steps):
                optimizer.zero_grad()
                t_req = t_tensor.detach().requires_grad_(True)
                x_pred, _, x_dd_pred = self.model.derivatives(t_req)
                loss = self.criterion.evaluate(t_req, x_tensor, x_pred, x_dd_pred)["total"]
                loss.backward()
                optimizer.step()
                cur_loss = float(loss.detach().cpu().item())
                if np.isfinite(cur_loss):
                    loss_history.append(cur_loss)
                    if cur_loss < best_loss:
                        best_loss = cur_loss
                        best_vec = self._pack_parameters()

        if self.config.lbfgs_maxiter > 0:
            self._unpack_parameters(best_vec)

            def objective(vec: np.ndarray) -> Tuple[float, np.ndarray]:
                self._unpack_parameters(vec)
                val, grad = self._loss_and_grad(t_tensor, x_tensor)
                if np.isfinite(val):
                    loss_history.append(val)
                return val, grad

            opt_res = minimize(
                objective,
                best_vec,
                method="L-BFGS-B",
                jac=True,
                options={
                    "maxiter": self.config.lbfgs_maxiter,
                    "maxfun": max(self.config.lbfgs_maxiter * 3, 200),
                    "maxcor": self.config.lbfgs_maxcor,
                    "maxls": self.config.lbfgs_maxls,
                    "ftol": float(np.finfo(np.float64).eps),
                },
            )
            if np.isfinite(opt_res.fun) and float(opt_res.fun) <= best_loss:
                best_loss = float(opt_res.fun)
                best_vec = np.asarray(opt_res.x, dtype=np.float64)

        elapsed_s = time.perf_counter() - t_start
        self._unpack_parameters(best_vec)
        x_pred_np, x_dot_np, x_ddot_np = self.predict_with_derivatives(t_arr)

        amp = self.config.target.amplitude
        omega = self.config.target.omega
        t_f64 = t_arr.astype(np.float64)
        x_target = amp * np.sin(omega * t_f64)
        x_dot_target = amp * omega * np.cos(omega * t_f64)
        x_ddot_target = -amp * (omega ** 2) * np.sin(omega * t_f64)

        return PidocResult(
            initial_loss=initial_loss,
            final_loss=best_loss,
            t=t_f64,
            x_pred=x_pred_np,
            x_dot_pred=x_dot_np,
            x_ddot_pred=x_ddot_np,
            x_target=x_target,
            x_dot_target=x_dot_target,
            x_ddot_target=x_ddot_target,
            loss_history=loss_history,
            elapsed_s=elapsed_s,
        )

    def predict(self, t: np.ndarray) -> np.ndarray:
        """Evaluate controlled displacement x_pred(t)."""
        np_dtype = np.float64 if self.torch_dtype == torch.float64 else np.float32
        t_arr = np.asarray(t, dtype=np_dtype).reshape(-1, 1)
        self.model.eval()
        with torch.no_grad():
            t_tensor = torch.from_numpy(t_arr).to(self.device)
            return self.model(t_tensor).cpu().numpy().astype(np.float64)

    def predict_with_derivatives(self, t: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate (x_pred, x_dot_pred, x_ddot_pred) via exact automatic differentiation."""
        np_dtype = np.float64 if self.torch_dtype == torch.float64 else np.float32
        t_arr = np.asarray(t, dtype=np_dtype).reshape(-1, 1)
        self.model.eval()
        t_tensor = torch.from_numpy(t_arr).to(self.device).requires_grad_(True)
        x_pred, x_dot, x_ddot = self.model.derivatives(t_tensor)
        return (
            x_pred.detach().cpu().numpy().astype(np.float64),
            x_dot.detach().cpu().numpy().astype(np.float64),
            x_ddot.detach().cpu().numpy().astype(np.float64),
        )


class DeepvdP:
    """Backward-compatible adapter preserving the original vanderPol/*.py interface in PyTorch 2."""

    def __init__(
        self,
        x: np.ndarray,
        t: np.ndarray,
        layers: list[int] | tuple[int, ...],
        control_weight: float = 1.0,
        amplitude: float = 2.0,
        omega: float = 1.0,
        device: str = "auto",
    ) -> None:
        self.t = np.asarray(t, dtype=np.float64).reshape(-1, 1)
        self.x = np.asarray(x, dtype=np.float64).reshape(-1, 1)
        hidden = tuple(int(w) for w in layers[1:-1]) if len(layers) > 2 else (30,)
        t0_idx = int(np.argmin(self.t))
        self.base_config = PidocConfig(
            hidden_layers=hidden,
            control_weight=control_weight,
            initial_position=float(self.x[t0_idx, 0]),
            adam_steps=0,
            lbfgs_maxiter=0,
            device=device,
            target=TargetSignalConfig(amplitude=amplitude, omega=omega),
        )
        self.solver = PidocSolver(self.base_config, float(self.t.min()), float(self.t.max()))

    def train(self, n_iter: int = 1000, adam_steps: int = 100) -> PidocResult:
        """Train the underlying PyTorch 2 PIDOC solver."""
        self.solver.config = PidocConfig(
            hidden_layers=self.base_config.hidden_layers,
            control_weight=self.base_config.control_weight,
            initial_position=self.base_config.initial_position,
            amplitude_scale_mode=self.base_config.amplitude_scale_mode,
            natural_amplitude=self.base_config.natural_amplitude,
            reduction=self.base_config.reduction,
            adam_steps=int(adam_steps),
            lbfgs_maxiter=int(n_iter),
            device=self.base_config.device,
            target=self.base_config.target,
        )
        return self.solver.fit(self.t, self.x)

    def predict(self, t_star: np.ndarray) -> np.ndarray:
        """Predict controlled displacement at t_star."""
        return self.solver.predict(t_star)
