# PIDOC: Physics-Informed Deep Operator Control

> **Note:** This project grew out of a course paper for [MAE 6280](https://classes.cornell.edu/browse/roster/FA20/class/MAE/6280) and was published in [Mathematics (Zhai & Sands, 2022)](https://doi.org/10.3390/math10030453).

![PIDOC schematic](/doc/PINC_schematic.jpg)

## Overview

PIDOC uses a physics-informed neural network to control the nonlinear van der Pol oscillator by embedding the desired signal x<sub>c</sub>(t) and its second derivative ẍ<sub>c</sub>(t) directly into the training loss:

L = λ ∑ [(x<sub>c</sub> - x<sub>pred</sub>) + (ẍ<sub>c</sub> - ẍ<sub>pred</sub>)]² + (x<sub>pred</sub>(0) - x<sub>0</sub>)² + ∑ (x<sub>data</sub> - x<sub>pred</sub>)²

where λ controls the strength of the target signal enforcement and x<sub>0</sub> is the initial position.

## Modern PyTorch 2 Package

The repository now includes an installable PyTorch 2 and SciPy package (`pidoc/`) that replaces the legacy TensorFlow 1.15 dependency while preserving the original scripts and `.mat` data files in `vanderPol/`, `data/`, and `traditional_control_theory/`.

### Installation

```bash
pip install -e .
```

### Quick Start

```bash
python -m pidoc.cli --data vanderPol/train.mat --points 500 --adam-steps 300 --lbfgs-maxiter 100
```

You can also generate fresh van der Pol data with `scipy.integrate.solve_ivp` by omitting `--data`:

```bash
python -m pidoc.cli --mu 1.0 --points 400 --control-weight 1.0
```

### Run Tests

```bash
pytest -v
```

## Repository Layout

- `pidoc/`: modern PyTorch 2 package (`config.py`, `dynamics.py`, `models.py`, `losses.py`, `solver.py`, `cli.py`).
- `tests/`: automated unit tests covering van der Pol integration, second-order autograd verification, loss identities, and Adam plus L-BFGS-B optimization.
- `vanderPol/`: archival TensorFlow 1 scripts, notebook, and `.mat` training data.
- `data/`: saved benchmark `.mat` files from the paper.
- `traditional_control_theory/`: Simulink reference model (`VanDerPol.slx`).
- `doc/`: manuscript and reference PDFs.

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
