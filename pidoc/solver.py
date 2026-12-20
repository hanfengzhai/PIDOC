from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.optimize import minimize

from pidoc.config import PidocConfig
from pidoc.losses import PidocLoss
from pidoc.models import PidocNetwork


@dataclass
class PidocResult:
    initial_loss: float
    final_loss: float
    t: np.ndarray
    x_pred: np.ndarray
    x_target: np.ndarray


class PidocSolver:
    """Train PIDOC using Adam warm-up followed by SciPy L-BFGS-B optimization."""

    def __init__(self, config: PidocConfig, t_min: float, t_max: float) -> None:
        config.validate()
        self.config = config
        self.device = (
            torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if config.device == "auto"
            else torch.device(config.device)
        )
        torch.manual_seed(config.seed)
        np.random.seed(config.seed)
        self.model = PidocNetwork(config.hidden_layers, t_min, t_max).to(self.device)
        self.criterion = PidocLoss(
            target=config.target,
            control_weight=config.control_weight,
            initial_position=config.initial_position,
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

    def _loss_and_grad(self, t_tensor: torch.Tensor, x_tensor: torch.Tensor) -> tuple[float, np.ndarray]:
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
        t_arr = np.asarray(t, dtype=np.float32).reshape(-1, 1)
        x_arr = np.asarray(x_data, dtype=np.float32).reshape(-1, 1)
        if t_arr.shape != x_arr.shape:
            raise ValueError(f"t shape {t_arr.shape} does not match x_data shape {x_arr.shape}")

        t_tensor = torch.from_numpy(t_arr).to(self.device)
        x_tensor = torch.from_numpy(x_arr).to(self.device)

        initial_loss, _ = self._loss_and_grad(t_tensor, x_tensor)
        best_loss = initial_loss
        best_vec = self._pack_parameters()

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
                if np.isfinite(cur_loss) and cur_loss < best_loss:
                    best_loss = cur_loss
                    best_vec = self._pack_parameters()

        if self.config.lbfgs_maxiter > 0:
            def objective(vec: np.ndarray) -> tuple[float, np.ndarray]:
                self._unpack_parameters(vec)
                return self._loss_and_grad(t_tensor, x_tensor)

            opt_res = minimize(
                objective,
                best_vec,
                method="L-BFGS-B",
                jac=True,
                options={"maxiter": self.config.lbfgs_maxiter},
            )
            if np.isfinite(opt_res.fun) and float(opt_res.fun) <= best_loss:
                best_loss = float(opt_res.fun)
                best_vec = np.asarray(opt_res.x, dtype=np.float64)

        self._unpack_parameters(best_vec)
        x_pred_np = self.predict(t_arr)
        x_target_np = self.config.target.amplitude * np.sin(self.config.target.omega * t_arr)
        return PidocResult(
            initial_loss=initial_loss,
            final_loss=best_loss,
            t=t_arr,
            x_pred=x_pred_np,
            x_target=x_target_np,
        )

    def predict(self, t: np.ndarray) -> np.ndarray:
        t_arr = np.asarray(t, dtype=np.float32).reshape(-1, 1)
        self.model.eval()
        with torch.no_grad():
            t_tensor = torch.from_numpy(t_arr).to(self.device)
            return self.model(t_tensor).cpu().numpy()


class DeepvdP:
    """Backward-compatible adapter matching vanderPol/main.py in PyTorch 2."""

    def __init__(
        self,
        x: np.ndarray,
        t: np.ndarray,
        layers: list[int] | tuple[int, ...],
        control_weight: float = 1.0,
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
        )
        self.solver = PidocSolver(self.base_config, float(self.t.min()), float(self.t.max()))

    def train(self, n_iter: int = 200, adam_steps: int = 50) -> PidocResult:
        self.solver.config = PidocConfig(
            hidden_layers=self.base_config.hidden_layers,
            control_weight=self.base_config.control_weight,
            initial_position=self.base_config.initial_position,
            adam_steps=int(adam_steps),
            lbfgs_maxiter=int(n_iter),
            device=self.base_config.device,
        )
        return self.solver.fit(self.t, self.x)

    def predict(self, t_star: np.ndarray) -> np.ndarray:
        return self.solver.predict(t_star)
