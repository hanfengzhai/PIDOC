# van der Pol Scripts and Benchmark Notebook

Modernized PyTorch 2 scripts reproducing the experiments in [Zhai & Sands (*Mathematics*, 2022)](https://doi.org/10.3390/math10030453) and the deterministic-control comparison report (`doc/deep_learning_control_theory_comparison.pdf`).

| File | Experiment |
| --- | --- |
| `main.py` | Benchmark van der Pol control (`mu=1`, `Lambda=2`, `I=(1,0)`, `6x30` tanh) |
| `benchmark_main.py` | Noisy-data robustness benchmark (`10%` Gaussian disturbance, `data/train_10.mat`) |
| `run_vdP_mu=3.py` | Nonlinearity study at `mu=3` (`data/PINC_mu3.mat`) |
| `run_vdP_mu=5.py` | High-nonlinearity study at `mu=5` (`data/PINC_mu5.mat`) |
| `data_generation.py` | Generate unforced van der Pol trajectories with `scipy.integrate.odeint` |
| `vanderPol_Fig4_benchmark.ipynb` | End-to-end PyTorch 2 Jupyter/Colab notebook reproducing Figure 4 |

All scripts delegate to the installable `pidoc` package at the repository root.
