from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from pidoc.config import PidocConfig, TargetSignalConfig
from pidoc.dynamics import VanDerPolSimulator
from pidoc.losses import PidocLoss
from pidoc.models import PidocNetwork
from pidoc.solver import DeepvdP, PidocSolver


def test_van_der_pol_linear_limit_matches_cosine() -> None:
    sim = VanDerPolSimulator(mu=0.0).simulate(t_span=(0.0, 2.0 * np.pi), y0=(1.0, 0.0), n_points=200)
    assert np.allclose(sim["x"].ravel(), np.cos(sim["t"].ravel()), atol=1e-5)


def test_exact_second_derivative_via_autograd() -> None:
    net = PidocNetwork((16, 16), 0.0, 2.0).double()
    t = torch.linspace(0.0, 2.0, 11, dtype=torch.float64).reshape(-1, 1).requires_grad_(True)
    x_pred, dx_dt, d2x_dt2 = net.derivatives(t)
    eps = 1e-4
    with torch.no_grad():
        fd2 = (net(t.detach() + eps) - 2.0 * net(t.detach()) + net(t.detach() - eps)) / (eps ** 2)
    assert torch.allclose(d2x_dt2.detach(), fd2, atol=1e-5, rtol=1e-4)
    assert x_pred.shape == dx_dt.shape == d2x_dt2.shape


def test_exact_zero_loss_even_on_unsorted_time_grid() -> None:
    target = TargetSignalConfig(amplitude=2.0, omega=1.5)
    t = torch.tensor([[1.0], [0.0], [2.0]])
    x_c = target.amplitude * torch.sin(target.omega * t)
    x_dd_c = -target.amplitude * (target.omega ** 2) * torch.sin(target.omega * t)
    criterion = PidocLoss(target=target, control_weight=1.0, initial_position=0.0)
    terms = criterion.evaluate(t, x_c, x_c, x_dd_c)
    assert terms["total"].item() == pytest.approx(0.0, abs=1e-12)


def test_solver_and_legacy_deepvdp_converge() -> None:
    sim = VanDerPolSimulator(mu=1.0).simulate(t_span=(0.0, 4.0), y0=(1.0, 0.0), n_points=60)
    cfg = PidocConfig(
        hidden_layers=(16, 16),
        control_weight=1.0,
        initial_position=1.0,
        adam_steps=30,
        adam_lr=1e-2,
        lbfgs_maxiter=20,
        device="cpu",
    )
    solver = PidocSolver(cfg, float(sim["t"].min()), float(sim["t"].max()))
    res = solver.fit(sim["t"], sim["x"])
    assert np.isfinite(res.final_loss) and res.final_loss < 0.25 * res.initial_loss

    legacy = DeepvdP(sim["x"], sim["t"], layers=[1, 12, 12, 1], device="cpu")
    res_leg = legacy.train(n_iter=10, adam_steps=15)
    assert res_leg.final_loss < res_leg.initial_loss
    assert legacy.predict(sim["t"]).shape == sim["x"].shape


def test_loads_both_repo_train_mat_files() -> None:
    for rel in ("vanderPol/train.mat", "vanderPol/train_10.mat"):
        mat_path = Path(rel)
        if not mat_path.is_file():
            continue
        t_arr, x_arr = VanDerPolSimulator.load_mat_series(mat_path, max_points=100)
        assert t_arr.shape == (100, 1) and x_arr.shape == (100, 1)
