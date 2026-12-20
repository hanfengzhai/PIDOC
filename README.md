# PIDOC: Physics-Informed Deep Operator Control

Signal-encoded physics-informed deep learning and deterministic control baselines for the nonlinear van der Pol oscillator.

This repository accompanies:

1. **Manuscript:** H. Zhai and T. Sands, *Controlling Chaos in Van Der Pol Dynamics Using Signal-Encoded Deep Learning*, **Mathematics**, 10(3), 453 (2022). [DOI](https://doi.org/10.3390/math10030453) (preprint in `doc/PIDOC_manuscript.pdf` and peer-review response in `doc/Reply_Review_PIDOC_Jan21.pdf`)
2. **Comparison Report:** H. Zhai and T. Sands, *Comparison of Physics-Informed Deep Learning and Deterministic Control Algorithms for Nonlinear Van Der Pol Dynamics Control* (2022, `doc/deep_learning_control_theory_comparison.pdf`)

![PIDOC schematic](doc/PINC_schematic.jpg)

## Problem Formulation

The unforced van der Pol oscillator is governed by:

ẍ − μ(1 − x²)ẋ + x = 0

PIDOC drives the state toward a circular phase-space target x<sub>D</sub>(t) = Λ sin(ωt) (with ẍ<sub>D</sub>(t) = −Λω² sin(ωt)) by embedding the control signal and initial position directly into the neural network loss:

L = L<sub>NN</sub> + L<sub>I</sub> + λ L<sub>D</sub>

where:

- **Data loss (`L_NN`):** ∑ (x<sub>train</sub> − (2/Λ) x<sub>pred</sub>)² (amplitude scaling aligns desired radius Λ with the natural limit-cycle amplitude 2, reducing to (x<sub>train</sub> − x<sub>pred</sub>)² at the benchmark Λ = 2, configurable via `--amplitude-scale-mode`)
- **Initial condition loss (`L_I`):** (x<sub>pred</sub>(0) − x<sub>0</sub>)²
- **Control signal loss (`L_D`):** ∑ [(x<sub>D</sub> − x<sub>pred</sub>) + (ẍ<sub>D</sub> − ẍ<sub>pred</sub>)]²
- **Lagrangian multiplier (`λ`):** controls target enforcement (`λ = 0` for pure data + IC fitting, `λ = 1` benchmark default, `λ = inf` for control-only `L_D`)

For comparison with classical control theory (Section 3.2 of the comparison report), `pidoc.controllers` implements the forced van der Pol system ẍ − μ(1 − x²)ẋ + x = F(t) under three deterministic laws:

- **Idealized nonlinear feed-forward (`FF`):** F<sub>FF</sub>(t) = ẍ<sub>D</sub> − μ(1 − x<sub>D</sub>²)ẋ<sub>D</sub> + x<sub>D</sub>
- **Linearized LQR PD feedback (`FB`):** gains (K<sub>p</sub>, K<sub>d</sub>) from the continuous algebraic Riccati equation
- **Combined control (`C`):** F<sub>C</sub>(t) = F<sub>FF</sub>(t) + F<sub>FB</sub>(t)

## Benchmark Settings

| Parameter | Manuscript Default | Comparison Report Sweep |
| --- | --- | --- |
| Time domain & samples | t ∈ [0, 30], N = 3000 (`odeint`, `rtol=1e-6`, `atol=1e-10`) | t ∈ [0, 50], N = 5000 |
| Network architecture | 6 × 30 `tanh` MLP (Xavier normal) | 6 × 30 `tanh` MLP |
| Desired amplitude Λ | `2` (sweep `1..5`) | `5` (sweep `1, 3, 5, 7, 9`) |
| Nonlinearity μ | `1` (sweep `1, 3, 5, 7, 9`) | `1` (sweep `1, 3, 5, 7, 9, 10`) |
| Initial state (x<sub>0</sub>, ẋ<sub>0</sub>) | `(1, 0)` (also `(5, 0)`, `(0, 5)`) | `(1, 0)` |
| Lagrangian multiplier λ | `1` (sweep `0, 1, 10, 10³, ∞`) | `1` |
| Optimizer | Adam warm-up + SciPy `L-BFGS-B` (`float64`) | `L-BFGS-B` vs Simulink / SciPy ODE |

## Installation

Python 3.9+ with PyTorch 2, NumPy, SciPy, and Matplotlib:

```bash
pip install -e ".[dev]"
```

## Quick Start

Run the benchmark problem (`μ = 1, Λ = 2, I = (1, 0), 6 × 30`):

```bash
python -m pidoc.cli --data vanderPol/train.mat --points 3000 --amplitude 2.0 --adam-steps 200 --lbfgs-maxiter 1000
```

Generate a fresh van der Pol trajectory and compare PIDOC against deterministic `FF`, `FB`, and `C` controllers:

```bash
python -m pidoc.cli --mu 1.0 --amplitude 5.0 --t-end 30.0 --points 1000 --compare-deterministic --save-fig figures/fig4_live.png
```

Test disturbance robustness with multiplicative Gaussian noise (Review Response Q3) or pure control-only mode (`λ = ∞`, Table 6):

```bash
python -m pidoc.cli --mu 1.0 --amplitude 2.0 --noise-level 0.10
python -m pidoc.cli --mu 1.0 --amplitude 2.0 --control-weight inf
```

Reproduce manuscript and report figures headlessly from the archived `.mat` datasets and deterministic baselines:

```bash
python -m pidoc.plotting --figure all --out-dir figures
```

## Verification Tests

```bash
pytest -v
```

## Repository Structure

| Path | Role |
| --- | --- |
| `pidoc/` | PyTorch 2 + SciPy package (`config`, `dynamics`, `models`, `losses`, `metrics`, `solver`, `controllers`, `plotting`, `cli`) |
| `vanderPol/` | Modernized experiment scripts (`main.py`, `benchmark_main.py`, `run_vdP_mu=3.py`, `run_vdP_mu=5.py`, `data_generation.py`), PyTorch 2 Fig. 4 notebook, and training `.mat` files |
| `tests/` | Automated CPU test suite verifying ODE integration, autograd derivatives, loss equations, amplitude scaling, deterministic `FF`/`FB`/`C` controllers, archived `.mat` metrics, and figure generation |
| `data/` | Archived MATLAB `.mat` datasets from the manuscript and comparison report |
| `traditional_control_theory/` | Original MATLAB Simulink reference model (`VanDerPol.slx`) |
| `doc/` | Manuscript, comparison report, reviewer response, and PIDOC schematic |

## Citation

```bibtex
@article{Zhai2022PIDOC,
  author  = {Hanfeng Zhai and Timothy Sands},
  title   = {Controlling Chaos in Van Der Pol Dynamics Using Signal-Encoded Deep Learning},
  journal = {Mathematics},
  volume  = {10},
  number  = {3},
  pages   = {453},
  year    = {2022},
  doi     = {10.3390/math10030453}
}
```
