"""Verify archived .mat dataset loading, manuscript table consistency, and headless figure rebuilds."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import scipy.io

from pidoc.dynamics import VanDerPolSimulator
from pidoc.plotting import PidocPlotter

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_load_all_primary_training_mat_files() -> None:
    expected = [
        ("vanderPol/train.mat", "x"),
        ("vanderPol/train_10.mat", "x_10"),
        ("data/train.mat", "x"),
        ("data/train_1.mat", "x_1"),
        ("data/train_5.mat", "x_5"),
        ("data/train_10.mat", "x_10"),
        ("data/PINC_mu3.mat", "x"),
        ("data/PINC_mu5.mat", "x"),
        ("data/PINC_mu7.mat", "x"),
        ("data/PINC_mu9.mat", "x"),
        ("data/train_ic05.mat", "x"),
        ("data/train_ic5.mat", "x"),
    ]
    for rel, key in expected:
        mat_path = REPO_ROOT / rel
        assert mat_path.is_file(), f"Missing dataset: {rel}"
        t_arr, x_arr = VanDerPolSimulator.load_mat_series(mat_path, state_key=key, max_points=100)
        assert t_arr.shape == (100, 1) and x_arr.shape == (100, 1)
        assert np.all(np.isfinite(t_arr)) and np.all(np.isfinite(x_arr))


def test_archived_mat_metrics_match_manuscript_tables_1_and_6() -> None:
    rad = scipy.io.loadmat(str(REPO_ROOT / "data/radius_data.mat"), squeeze_me=True)
    # Table 1 mean loss L_bar for Lambda = 1..5
    expected_l_bar = [2363.0, 1056.2, 1133.6, 1481.2, 1692.0]
    assert np.allclose(rad["loss_raiuds"], expected_l_bar, rtol=1e-3)

    lam = scipy.io.loadmat(str(REPO_ROOT / "data/PIDOC_lam.mat"), squeeze_me=True)
    # Table 6 mean loss L_bar for lambda = 0, 1, 10, 1e3, inf
    expected_lam_loss = [415.1019, 5835.0830, 2419.3699, 45516.0465, 3.7753]
    assert np.allclose(lam["loss_bar"], expected_lam_loss, rtol=1e-4)


def test_headless_figure_rebuilds(tmp_path: Path) -> None:
    plotter = PidocPlotter(out_dir=tmp_path, dpi=150)
    outputs = [
        plotter.plot_inherent_phase_portrait(mu=1.0),
        plotter.plot_archived_amplitude_sweep(data_dir=REPO_ROOT / "data"),
        plotter.plot_archived_lambda_sweep(data_dir=REPO_ROOT / "data"),
        plotter.plot_deterministic_comparison(mu=1.0, amplitude=5.0),
    ]
    for out in outputs:
        assert out.is_file() and out.stat().st_size > 10000
