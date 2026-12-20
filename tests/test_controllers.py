"""Verify deterministic control baselines (FF, LQR FB, Combined C) from the comparison report."""
from __future__ import annotations

import numpy as np

from pidoc.config import ControlTheoryConfig, TargetSignalConfig
from pidoc.controllers import DeterministicControlSimulator
from pidoc.metrics import PidocMetrics


def test_lqr_riccati_gains_stabilize_linearized_vdp() -> None:
    kp, kd = DeterministicControlSimulator.compute_lqr_gains(mu=1.0, q_diag=(1.0, 1.0), r_weight=1.0)
    a_cl = np.array([[0.0, 1.0], [-(1.0 + kp), 1.0 - kd]], dtype=np.float64)
    eigvals = np.linalg.eigvals(a_cl)
    assert np.all(np.real(eigvals) < 0.0)


def test_idealized_nonlinear_feedforward_exact_on_orbit_and_convergent() -> None:
    # Exact invariance when initialized on the target circle x(0)=0, x'(0)=Lambda
    cfg_exact = ControlTheoryConfig(
        mu=1.0,
        target=TargetSignalConfig(amplitude=5.0, omega=1.0),
        y0=(0.0, 5.0),
        t_span=(0.0, 20.0),
        n_points=1000,
    )
    res_exact = DeterministicControlSimulator(cfg_exact).simulate("FF")
    assert PidocMetrics.rmse(res_exact.x, res_exact.x_target) < 1e-4

    # Converges from arbitrary benchmark initial point (1, 0) as in Report Sec. 4.1
    cfg_bench = ControlTheoryConfig(
        mu=1.0,
        target=TargetSignalConfig(amplitude=5.0, omega=1.0),
        y0=(1.0, 0.0),
        t_span=(0.0, 30.0),
        n_points=1500,
    )
    runs = DeterministicControlSimulator(cfg_bench).simulate_all()
    assert set(runs.keys()) == {"FF", "FB", "C"}
    tail_rmse_ff = PidocMetrics.rmse(runs["FF"].x[1000:], runs["FF"].x_target[1000:])
    assert tail_rmse_ff < 0.05
    for res in runs.values():
        assert np.all(np.isfinite(res.x))
        assert res.x.shape == res.xdot.shape == res.xddot.shape
