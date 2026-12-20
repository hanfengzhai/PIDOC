"""Unified headless publication plotting module and CLI for PIDOC manuscript and report figures."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
import scipy.io

from pidoc.config import ControlTheoryConfig, TargetSignalConfig
from pidoc.controllers import DeterministicControlSimulator
from pidoc.dynamics import VanDerPolSimulator
from pidoc.solver import PidocResult


class PidocPlotter:
    """Headless Figure/FigureCanvasAgg plotter with uniform serif typography and black ink."""

    FONT_PT: float = 12.0
    INK: str = "#000000"

    def __init__(self, out_dir: str | Path = "figures", dpi: int = 300) -> None:
        self.out_dir = Path(out_dir)
        self.dpi = int(dpi)

    @classmethod
    def _style_context(cls):
        return mpl.rc_context(
            {
                "font.family": "serif",
                "font.serif": ["cmr10", "DejaVu Serif", "Computer Modern Roman"],
                "axes.formatter.use_mathtext": True,
                "mathtext.fontset": "cm",
                "font.size": cls.FONT_PT,
                "axes.titlesize": cls.FONT_PT,
                "axes.labelsize": cls.FONT_PT,
                "xtick.labelsize": cls.FONT_PT,
                "ytick.labelsize": cls.FONT_PT,
                "legend.fontsize": cls.FONT_PT,
                "text.color": cls.INK,
                "axes.labelcolor": cls.INK,
                "xtick.color": cls.INK,
                "ytick.color": cls.INK,
            }
        )

    @classmethod
    def _style_axis(cls, ax) -> None:
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color(cls.INK)
            spine.set_linewidth(1.0)
        ax.tick_params(colors=cls.INK, labelsize=cls.FONT_PT, direction="in")
        for obj in (
            [ax.xaxis.label, ax.yaxis.label, ax.title]
            + list(ax.get_xticklabels())
            + list(ax.get_yticklabels())
        ):
            obj.set_fontfamily("serif")
            obj.set_color(cls.INK)
        leg = ax.get_legend()
        if leg is not None:
            for obj in leg.get_texts():
                obj.set_fontfamily("serif")
                obj.set_color(cls.INK)

    def _save(self, fig: Figure, out_path: str | Path) -> Path:
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with self._style_context():
            fig.savefig(dest, dpi=self.dpi, bbox_inches="tight", pad_inches=0.08, facecolor="white")
        return dest

    def plot_inherent_phase_portrait(
        self,
        mu: float = 1.0,
        out_path: Optional[str | Path] = None,
    ) -> Path:
        """Reproduce Manuscript Figure 2: inherent van der Pol limit cycle from 6 initial conditions."""
        sim = VanDerPolSimulator(mu=mu)
        ics = [(1, 0), (2, 0), (3, 0), (0, 1), (0, 2), (0, 3)]
        colors = ["darkblue", "darkred", "darkgreen", "darkorange", "purple", "teal"]

        with self._style_context():
            fig = Figure(figsize=(5.8, 6.2), facecolor="white")
            FigureCanvasAgg(fig)
            ax = fig.add_subplot(1, 1, 1)
            for y0, col in zip(ics, colors):
                res = sim.simulate(t_span=(0.0, 25.0), y0=y0, n_points=2500)
                ax.plot(res["x"], res["xdot"], ls="--", lw=1.2, color=col, label=rf"$I=({y0[0]},{y0[1]})$")
            ax.set_xlim(-2.4, 3.3)
            ax.set_ylim(-3.1, 5.2)
            ax.set_xlabel(r"$x(t)$", fontsize=self.FONT_PT)
            ax.set_ylabel(r"$\dot{x}(t)$", fontsize=self.FONT_PT)
            ax.set_aspect("equal", adjustable="box")
            ax.legend(
                loc="upper center",
                ncol=2,
                frameon=True,
                facecolor="white",
                edgecolor="#cccccc",
                columnspacing=1.2,
                handlelength=1.8,
                fontsize=self.FONT_PT,
            )
            self._style_axis(ax)
            fig.tight_layout()
        return self._save(fig, out_path or self.out_dir / "fig2_vdp_phase_portrait.png")

    def plot_benchmark_result(
        self,
        result: PidocResult,
        inherent_x: np.ndarray,
        inherent_xdot: np.ndarray,
        out_path: Optional[str | Path] = None,
    ) -> Path:
        """Plot Manuscript Figure 4 layout: phase portrait, x(t), and x''(t) from a live PidocResult."""
        t = result.t.ravel()
        r_max = float(
            max(
                np.max(np.abs(inherent_x)),
                np.max(np.abs(inherent_xdot)),
                np.max(np.abs(result.x_target)),
                np.max(np.abs(result.x_dot_target)),
                np.max(np.abs(result.x_pred)),
                np.max(np.abs(result.x_dot_pred)),
                1.0,
            )
        )
        y_max = float(max(np.max(np.abs(result.x_target)), np.max(np.abs(result.x_pred)), 1.0))
        a_max = float(max(np.max(np.abs(result.x_ddot_target)), np.max(np.abs(result.x_ddot_pred)), 1.0))

        with self._style_context():
            fig = Figure(figsize=(13.6, 4.4), facecolor="white")
            FigureCanvasAgg(fig)
            axes = fig.subplots(1, 3, gridspec_kw={"width_ratios": [1.0, 1.15, 1.15]})

            ax0 = axes[0]
            ax0.plot(inherent_x.ravel(), inherent_xdot.ravel(), color="darkblue", ls=":", lw=1.1, label="vdP")
            ax0.plot(result.x_target.ravel(), result.x_dot_target.ravel(), color=self.INK, lw=1.5, label="Desired")
            ax0.plot(result.x_pred.ravel(), result.x_dot_pred.ravel(), color="darkred", ls="--", lw=1.5, label="PIDOC")
            ax0.set_xlim(-1.15 * r_max, 1.15 * r_max)
            ax0.set_ylim(-1.15 * r_max, 1.58 * r_max)
            ax0.set_xlabel(r"$x(t)$", fontsize=self.FONT_PT)
            ax0.set_ylabel(r"$\dot{x}(t)$", fontsize=self.FONT_PT)
            ax0.set_title("(a) Phase portrait", fontsize=self.FONT_PT)
            ax0.set_aspect("equal", adjustable="box")
            ax0.legend(
                loc="upper center",
                ncol=3,
                frameon=True,
                facecolor="white",
                edgecolor="#cccccc",
                columnspacing=0.8,
                handlelength=1.4,
                handletextpad=0.4,
                fontsize=self.FONT_PT,
            )
            self._style_axis(ax0)

            ax1 = axes[1]
            ax1.plot(t, result.x_target.ravel(), color=self.INK, lw=1.4, label="Desired")
            ax1.plot(t, result.x_pred.ravel(), color="darkred", ls="--", lw=1.5, label="PIDOC")
            ax1.set_ylim(-1.15 * y_max, 1.48 * y_max)
            ax1.set_xlabel(r"$t$", fontsize=self.FONT_PT)
            ax1.set_ylabel(r"$x(t)$", fontsize=self.FONT_PT)
            ax1.set_title("(b) Position", fontsize=self.FONT_PT)
            ax1.legend(
                loc="upper center",
                ncol=2,
                frameon=True,
                facecolor="white",
                edgecolor="#cccccc",
                columnspacing=1.2,
                fontsize=self.FONT_PT,
            )
            self._style_axis(ax1)

            ax2 = axes[2]
            ax2.plot(t, result.x_ddot_target.ravel(), color=self.INK, lw=1.4, label="Desired")
            ax2.plot(t, result.x_ddot_pred.ravel(), color="darkred", ls="--", lw=1.3, label="PIDOC")
            ax2.set_ylim(-1.15 * a_max, 1.48 * a_max)
            ax2.set_xlabel(r"$t$", fontsize=self.FONT_PT)
            ax2.set_ylabel(r"$\ddot{x}(t)$", fontsize=self.FONT_PT)
            ax2.set_title("(c) Acceleration", fontsize=self.FONT_PT)
            ax2.legend(
                loc="upper center",
                ncol=2,
                frameon=True,
                facecolor="white",
                edgecolor="#cccccc",
                columnspacing=1.2,
                fontsize=self.FONT_PT,
            )
            self._style_axis(ax2)

            fig.tight_layout(w_pad=1.6)
        return self._save(fig, out_path or self.out_dir / "fig4_benchmark.png")

    def plot_archived_amplitude_sweep(
        self,
        data_dir: str | Path = "data",
        out_path: Optional[str | Path] = None,
    ) -> Path:
        """Reproduce Manuscript Figure 5 directly from data/radius_data.mat (Lambda = 1..5)."""
        mat = scipy.io.loadmat(str(Path(data_dir) / "radius_data.mat"), squeeze_me=True)
        with self._style_context():
            fig = Figure(figsize=(11.2, 5.2), facecolor="white")
            FigureCanvasAgg(fig)
            ax0, ax1 = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.0, 1.15]})

            ax0.plot(mat["xx"], mat["xd"], color="gray", lw=1.1, ls=":", label="vdP")
            palette = ["darkblue", "darkred", "darkgreen", "darkorange", "purple"]
            for idx, col in enumerate(palette, start=1):
                xc = mat[f"x_control_r{idx}"]
                xcd = mat[f"x_control_d_r{idx}"]
                xp = mat[f"x_desire_r{idx}"][:-1]
                xpd = mat[f"diff_x_d_r{idx}"]
                ax0.plot(xc, xcd, color=self.INK, lw=1.0, alpha=0.65)
                ax0.plot(xp, xpd, color=col, ls="--", lw=1.3, label=rf"$\Lambda={idx}$")

                loss = mat[f"r{idx}_loss"]
                ax1.semilogy(np.arange(1, len(loss) + 1), loss, color=col, lw=1.5, label=rf"$\Lambda={idx}$")

            ax0.set_xlim(-5.8, 5.8)
            ax0.set_ylim(-5.8, 8.4)
            ax0.set_xlabel(r"$x(t)$", fontsize=self.FONT_PT)
            ax0.set_ylabel(r"$\dot{x}(t)$", fontsize=self.FONT_PT)
            ax0.set_title("(a) Controlled phase portraits", fontsize=self.FONT_PT)
            ax0.set_aspect("equal", adjustable="box")
            ax0.legend(
                loc="upper center",
                ncol=3,
                frameon=True,
                facecolor="white",
                edgecolor="#cccccc",
                columnspacing=0.8,
                handlelength=1.5,
                handletextpad=0.4,
                fontsize=self.FONT_PT,
            )
            self._style_axis(ax0)

            ax1.set_xlabel("Iteration", fontsize=self.FONT_PT)
            ax1.set_ylabel("Loss", fontsize=self.FONT_PT)
            ax1.set_title("(b) Training loss histories", fontsize=self.FONT_PT)
            ax1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=self.FONT_PT)
            self._style_axis(ax1)
            fig.tight_layout(w_pad=1.8)
        return self._save(fig, out_path or self.out_dir / "fig5_amplitude_sweep.png")

    def plot_archived_lambda_sweep(
        self,
        data_dir: str | Path = "data",
        out_path: Optional[str | Path] = None,
    ) -> Path:
        """Reproduce Manuscript Figure 10 directly from data/PIDOC_lam.mat (lambda = 0, 1, 10, 1e3, inf)."""
        mat = scipy.io.loadmat(str(Path(data_dir) / "PIDOC_lam.mat"), squeeze_me=True)
        t = mat["tt"]
        specs = [
            ("lam_0", r"$\lambda=0$", "tab:red", "-."),
            ("lam_1", r"$\lambda=1$", "darkblue", "-"),
            ("lam_10", r"$\lambda=10$", "darkgreen", "--"),
            ("lam_1e3", r"$\lambda=10^3$", "darkorange", ":"),
            ("lam_inf", r"$\lambda=\infty$", "purple", "-."),
        ]
        with self._style_context():
            fig = Figure(figsize=(11.6, 5.1), facecolor="white")
            FigureCanvasAgg(fig)
            ax0, ax1 = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.0, 1.35]})

            ax0.plot(mat["x_control_r2"], mat["x_control_d_r2"], color=self.INK, lw=1.4, label="Desired")
            ax1.plot(t, mat["x_control_r2"], color=self.INK, lw=1.4, label="Desired")
            for key, lbl, col, ls in specs:
                xp = mat[f"x_pred_{key}"]
                xpd = mat[f"diff_x_d_{key}"]
                ax0.plot(xp[:-1], xpd, color=col, ls=ls, lw=1.4, label=lbl)
                ax1.plot(t, xp, color=col, ls=ls, lw=1.4, label=lbl)

            ax0.set_xlim(-2.6, 2.6)
            ax0.set_ylim(-3.0, 5.4)
            ax0.set_xlabel(r"$x(t)$", fontsize=self.FONT_PT)
            ax0.set_ylabel(r"$\dot{x}(t)$", fontsize=self.FONT_PT)
            ax0.set_title(r"(a) Phase portrait across $\lambda$", fontsize=self.FONT_PT)
            ax0.set_aspect("equal", adjustable="box")
            ax0.legend(
                loc="upper center",
                ncol=2,
                frameon=True,
                facecolor="white",
                edgecolor="#cccccc",
                columnspacing=0.9,
                handlelength=1.5,
                handletextpad=0.4,
                fontsize=self.FONT_PT,
            )
            self._style_axis(ax0)

            ax1.set_ylim(-2.3, 3.3)
            ax1.set_xlabel(r"$t$", fontsize=self.FONT_PT)
            ax1.set_ylabel(r"$x(t)$", fontsize=self.FONT_PT)
            ax1.set_title(r"(b) Displacement $x(t)$", fontsize=self.FONT_PT)
            ax1.legend(
                loc="upper center",
                ncol=3,
                frameon=True,
                facecolor="white",
                edgecolor="#cccccc",
                columnspacing=1.0,
                handlelength=1.6,
                fontsize=self.FONT_PT,
            )
            self._style_axis(ax1)
            fig.tight_layout(w_pad=1.8)
        return self._save(fig, out_path or self.out_dir / "fig10_lambda_sweep.png")

    def plot_deterministic_comparison(
        self,
        mu: float = 1.0,
        amplitude: float = 5.0,
        out_path: Optional[str | Path] = None,
    ) -> Path:
        """Plot Report Figure 4 deterministic baselines (FF, FB, Combined C) vs unforced vdP."""
        cfg = ControlTheoryConfig(
            mu=mu,
            target=TargetSignalConfig(amplitude=amplitude, omega=1.0),
            y0=(1.0, 0.0),
            t_span=(0.0, 30.0),
            n_points=3000,
        )
        ctrl = DeterministicControlSimulator(cfg)
        runs = ctrl.simulate_all()
        vdp = VanDerPolSimulator(mu=mu).simulate(t_span=(0.0, 30.0), y0=(1.0, 0.0), n_points=3000)

        with self._style_context():
            fig = Figure(figsize=(12.0, 5.4), facecolor="white")
            FigureCanvasAgg(fig)
            ax0, ax1 = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.05, 1.45]})

            ax0.plot(vdp["x"], vdp["xdot"], color="gray", ls=":", lw=1.2, label="vdP")
            ax0.plot(runs["FF"].x_target, runs["FF"].xdot_target, color=self.INK, lw=1.5, label="Desired")
            ax0.plot(runs["FF"].x, runs["FF"].xdot, color="darkblue", ls="--", lw=1.5, label="FF")
            ax0.plot(runs["FB"].x, runs["FB"].xdot, color="darkred", ls="-.", lw=1.4, label="FB")
            ax0.plot(runs["C"].x, runs["C"].xdot, color="darkgreen", ls=":", lw=1.6, label="C (FF+FB)")
            ax0.set_xlim(-8.8, 8.8)
            ax0.set_ylim(-11.4, 18.6)
            ax0.set_xlabel(r"$x(t)$", fontsize=self.FONT_PT)
            ax0.set_ylabel(r"$\dot{x}(t)$", fontsize=self.FONT_PT)
            ax0.set_title("(a) Phase portrait", fontsize=self.FONT_PT)
            ax0.set_aspect("equal", adjustable="box")
            ax0.legend(
                loc="upper center",
                ncol=2,
                frameon=True,
                facecolor="white",
                edgecolor="#cccccc",
                columnspacing=0.8,
                handlelength=1.4,
                handletextpad=0.35,
                fontsize=self.FONT_PT,
            )
            self._style_axis(ax0)

            ax1.plot(runs["FF"].t, runs["FF"].x_target, color=self.INK, lw=1.5, label="Desired")
            ax1.plot(runs["FF"].t, runs["FF"].x, color="darkblue", ls="--", lw=1.5, label="FF")
            ax1.plot(runs["FB"].t, runs["FB"].x, color="darkred", ls="-.", lw=1.4, label="FB")
            ax1.plot(runs["C"].t, runs["C"].x, color="darkgreen", ls=":", lw=1.6, label="C (FF+FB)")
            ax1.set_ylim(-5.6, 7.4)
            ax1.set_xlabel(r"$t$", fontsize=self.FONT_PT)
            ax1.set_ylabel(r"$x(t)$", fontsize=self.FONT_PT)
            ax1.set_title("(b) Controlled displacement", fontsize=self.FONT_PT)
            ax1.legend(
                loc="upper center",
                ncol=4,
                frameon=True,
                facecolor="white",
                edgecolor="#cccccc",
                columnspacing=0.9,
                handlelength=1.5,
                handletextpad=0.35,
                fontsize=self.FONT_PT,
            )
            self._style_axis(ax1)
            fig.tight_layout(w_pad=1.8)
        return self._save(fig, out_path or self.out_dir / "report_fig4_deterministic.png")


def run_plotting_cli() -> None:
    """Command-line entry point to generate PIDOC manuscript and report figures."""
    parser = argparse.ArgumentParser(description="Generate PIDOC figures.")
    parser.add_argument(
        "--figure",
        choices=["fig2_vdp", "fig5_amplitude", "fig10_lambda", "report_deterministic", "all"],
        default="all",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("figures"))
    parser.add_argument("--mu", type=float, default=1.0)
    parser.add_argument("--amplitude", type=float, default=5.0)
    args = parser.parse_args()

    plotter = PidocPlotter(out_dir=args.out_dir)
    if args.figure in ("fig2_vdp", "all"):
        print(f"Saved {plotter.plot_inherent_phase_portrait(mu=args.mu)}")
    if args.figure in ("fig5_amplitude", "all"):
        print(f"Saved {plotter.plot_archived_amplitude_sweep(data_dir=args.data_dir)}")
    if args.figure in ("fig10_lambda", "all"):
        print(f"Saved {plotter.plot_archived_lambda_sweep(data_dir=args.data_dir)}")
    if args.figure in ("report_deterministic", "all"):
        print(f"Saved {plotter.plot_deterministic_comparison(mu=args.mu, amplitude=args.amplitude)}")


if __name__ == "__main__":
    run_plotting_cli()
