"""Core physics, autograd, loss formulation, and PIDOC optimization tests."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from pidoc.config import PidocConfig, TargetSignalConfig
from pidoc.dynamics import VanDerPolSimulator
from pidoc.losses import PidocLoss
from pidoc.metrics import PidocMetrics
from pidoc.models import PidocNetwork
from pidoc.solver import DeepvdP, PidocSolver


def test_van_der_pol_linear_limit_odeint_and_rk45() -> None:
    for method in ("odeint", "RK45"):
        sim = VanDerPolSimulator(mu=0.0).simulate(
            t_span=(0.0, 2.0 * np.pi),
            y0=(1.0, 0.0),
            n_points=200,
            method=method,
            rtol=1e-8,
            atol=1e-10,
        )
        assert np.allclose(sim["x"].ravel(), np.cos(sim["t"].ravel()), atol=1e-5)
        assert np.allclose(sim["xdot"].ravel(), -np.sin(sim["t"].ravel()), atol=1e-5)
        assert np.allclose(sim["xddot"].ravel(), -np.cos(sim["t"].ravel()), atol=1e-5)


def test_multiplicative_gaussian_disturbance() -> None:
    clean = np.ones((2000, 1), dtype=np.float64)
    noisy = VanDerPolSimulator.add_gaussian_noise(clean, noise_level=0.10, seed=42)
    assert noisy.shape == clean.shape
    assert abs(float(np.mean(noisy)) - 1.0) < 0.02
    assert 0.08 < float(np.std(noisy)) < 0.12
    assert np.array_equal(VanDerPolSimulator.add_gaussian_noise(clean, noise_level=0.0), clean)


def test_exact_first_and_second_derivatives_via_autograd() -> None:
    net = PidocNetwork((16, 16), 0.0, 2.0, dtype=torch.float64)
    t = torch.linspace(0.0, 2.0, 11, dtype=torch.float64).reshape(-1, 1).requires_grad_(True)
    x_pred, dx_dt, d2x_dt2 = net.derivatives(t)
    eps = 1e-4
    with torch.no_grad():
        fd1 = (net(t.detach() + eps) - net(t.detach() - eps)) / (2.0 * eps)
        fd2 = (net(t.detach() + eps) - 2.0 * net(t.detach()) + net(t.detach() - eps)) / (eps ** 2)
    assert torch.allclose(dx_dt.detach(), fd1, atol=1e-6, rtol=1e-5)
    assert torch.allclose(d2x_dt2.detach(), fd2, atol=1e-5, rtol=1e-4)
    assert x_pred.shape == dx_dt.shape == d2x_dt2.shape


def test_loss_amplitude_scaling_and_lambda_extremes() -> None:
    target = TargetSignalConfig(amplitude=5.0, omega=1.0)
    t = torch.tensor([[1.0], [0.0], [2.0]], dtype=torch.float64)
    x_d = 5.0 * torch.sin(t)
    x_dd_d = -5.0 * torch.sin(t)
    # Natural-amplitude training data matching amplitude 2
    x_data = 2.0 * torch.sin(t)

    # Natural scaling (2/5) gives exact zero total loss at x_pred = 5*sin(t)
    loss_nat = PidocLoss(target=target, control_weight=1.0, initial_position=0.0, amplitude_scale_mode="natural")
    terms_nat = loss_nat.evaluate(t, x_data, x_d, x_dd_d)
    assert terms_nat["total"].item() == pytest.approx(0.0, abs=1e-12)

    # lambda = 0 drops MSE_D completely
    loss_zero = PidocLoss(target=target, control_weight=0.0, initial_position=0.0, amplitude_scale_mode="natural")
    terms_zero = loss_zero.evaluate(t, x_data, x_d, x_dd_d + 10.0)
    assert terms_zero["total"].item() == pytest.approx(0.0, abs=1e-12)

    # lambda = inf keeps ONLY MSE_D (Manuscript Sec. 4.3.2 & Table 6)
    loss_inf = PidocLoss(target=target, control_weight=math.inf, initial_position=99.0, amplitude_scale_mode="natural")
    terms_inf = loss_inf.evaluate(t, x_data + 50.0, x_d, x_dd_d)
    assert terms_inf["total"].item() == pytest.approx(0.0, abs=1e-12)


def test_solver_converges_for_benchmark_and_scaled_amplitude() -> None:
    sim = VanDerPolSimulator(mu=1.0).simulate(t_span=(0.0, 6.0), y0=(1.0, 0.0), n_points=80)
    t_flat = sim["t"].ravel()
    x_flat = sim["x"].ravel()
    peaks = {}
    for amp in (2.0, 5.0):
        scale = 2.0 / amp
        design = np.vstack([np.column_stack([scale * np.cos(t_flat), scale * np.sin(t_flat)]), [[1.0, 0.0]]])
        rhs = np.concatenate([x_flat, [1.0]])
        ab, *_ = np.linalg.lstsq(design, rhs, rcond=None)
        harmonic_pred = ab[0] * np.cos(t_flat) + ab[1] * np.sin(t_flat)
        exact_harmonic_bound = float(np.sum((x_flat - scale * harmonic_pred) ** 2) + (ab[0] - 1.0) ** 2)

        cfg = PidocConfig(
            hidden_layers=(16, 16),
            control_weight=1.0,
            initial_position=1.0,
            adam_steps=40,
            adam_lr=1e-2,
            lbfgs_maxiter=80,
            device="cpu",
            target=TargetSignalConfig(amplitude=amp, omega=1.0),
        )
        solver = PidocSolver(cfg, float(sim["t"].min()), float(sim["t"].max()))
        res = solver.fit(sim["t"], sim["x"])
        assert np.isfinite(res.final_loss)
        assert res.final_loss < 0.15 * res.initial_loss
        assert res.final_loss <= 1.05 * exact_harmonic_bound
        assert len(res.loss_history) > 10
        assert res.x_dot_pred.shape == res.x_ddot_pred.shape == sim["x"].shape
        metrics = PidocMetrics.summarize_trajectory(res.x_pred, res.x_target, res.loss_history, res.elapsed_s)
        assert np.isfinite(metrics["rmse"]) and metrics["mean_loss"] > 0.0
        peaks[amp] = float(np.max(np.abs(res.x_pred)))

    assert peaks[5.0] > 2.0 * peaks[2.0]

    # Control-only limit (lambda = inf, Manuscript Sec. 4.3.2 & Table 6) drives MSE_D near zero
    cfg_inf = PidocConfig(
        hidden_layers=(16, 16),
        control_weight=math.inf,
        initial_position=1.0,
        adam_steps=30,
        adam_lr=1e-2,
        lbfgs_maxiter=60,
        device="cpu",
        target=TargetSignalConfig(amplitude=2.0, omega=1.0),
    )
    res_inf = PidocSolver(cfg_inf, float(sim["t"].min()), float(sim["t"].max())).fit(sim["t"], sim["x"])
    assert res_inf.final_loss < 1e-4

    legacy = DeepvdP(sim["x"], sim["t"], layers=[1, 12, 12, 1], device="cpu")
    res_leg = legacy.train(n_iter=20, adam_steps=20)
    assert res_leg.final_loss < res_leg.initial_loss
    assert legacy.predict(sim["t"]).shape == sim["x"].shape
