"""Shared publication figure style for the herding paper.

The module keeps semantic colors and geometry in one place so that the
evaluation plots and trajectory figures use the same visual language.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D

from plot_config import PlotConfig, apply_axis_style, save_figure, setup_matplotlib


ROOT = Path(__file__).resolve().parents[2]
FONT = Path.home() / ".local/share/fonts/Arial.ttf"

# Semantic colors used throughout the paper.
BLUE = "#367DB0"
ORANGE = "#E8832A"
BLUE_MUTED = "#9CBBD2"
ORANGE_MUTED = "#EFC39E"
BLUE_PALE = "#DCE8F1"
ORANGE_PALE = "#F7E4D2"
GRAY = "#5B6168"
GRAY_LIGHT = "#B7BEC6"
INK = "#20262D"
RED = "#B84A43"

METHOD_ORDER = ("ours", "hpg", "outmost", "single_mixed", "strombom")
METHOD_LABELS = {
    "ours": "Ours",
    "hpg": "HPG",
    "outmost": "Outmost Push",
    "single_mixed": "Single Mixed PPO",
    "strombom": "Strombom Rule",
}

# Baselines remain distinguishable while staying within the blue/orange/gray
# palette. Line style carries the second visual encoding.
METHOD_STYLE = {
    "ours": (BLUE, "-"),
    "hpg": (BLUE_MUTED, "--"),
    "outmost": (GRAY_LIGHT, ":"),
    "single_mixed": (ORANGE_MUTED, "-."),
    "strombom": (GRAY, (0, (5, 2))),
}


def configure(font_size: float = 7.5) -> None:
    """Configure Arial, compact axes, vector-safe export, and white background."""

    if FONT.exists():
        font_manager.fontManager.addfont(str(FONT))
    setup_matplotlib()
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": font_size,
            "axes.titlesize": font_size + 0.7,
            "axes.labelsize": font_size + 0.2,
            "xtick.labelsize": font_size - 0.4,
            "ytick.labelsize": font_size - 0.4,
            "legend.fontsize": font_size - 0.4,
            "axes.linewidth": 0.7,
            "axes.edgecolor": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    PlotConfig.OUTPUT_DPI = 600


def clean_axes(ax: plt.Axes, *, equal: bool = False) -> None:
    """Apply the common axis treatment used by all generated figures."""

    apply_axis_style(ax)
    ax.grid(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", pad=2, length=3.0, width=0.7)
    if equal:
        ax.set_aspect("equal", adjustable="box")


def panel_label(ax: plt.Axes, label: str, *, x: float = 0.0, y: float = 1.08) -> None:
    ax.text(x, y, label, transform=ax.transAxes, fontsize=9.0, color=INK, va="top")


def legend_handles(order: Iterable[str] = METHOD_ORDER) -> list[Line2D]:
    return [
        Line2D(
            [], [], color=METHOD_STYLE[key][0], linestyle=METHOD_STYLE[key][1],
            linewidth=1.55 if key == "ours" else 1.15, label=METHOD_LABELS[key],
        )
        for key in order
    ]


def blend_color(color: str, progress: np.ndarray, early_white: float = 0.88) -> np.ndarray:
    """Return colors that progress from a pale version to the semantic color."""

    base = np.asarray(to_rgba(color), dtype=float)
    white = np.ones(4, dtype=float)
    start = early_white * white + (1.0 - early_white) * base
    progress = np.asarray(progress, dtype=float).reshape(-1, 1)
    return start[None, :] + progress * (base - start)[None, :]


def add_gradient_trajectory(
    ax: plt.Axes,
    points: np.ndarray,
    color: str,
    *,
    linewidth: float = 0.8,
    early_white: float = 0.88,
    zorder: int = 3,
) -> None:
    """Draw an unsmoothed trajectory whose later segments are darker."""

    points = np.asarray(points, dtype=float)
    points = points[np.isfinite(points).all(axis=1)]
    if len(points) < 2:
        return
    segments = np.stack([points[:-1], points[1:]], axis=1)
    progress = np.linspace(0.0, 1.0, len(segments))
    ax.add_collection(
        LineCollection(
            segments,
            colors=blend_color(color, progress, early_white),
            linewidths=linewidth,
            capstyle="butt",
            joinstyle="miter",
            zorder=zorder,
        )
    )


def save_publication_figure(fig: plt.Figure, output: Path, *, formats=("png", "svg")) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    save_figure(fig, str(output), formats=formats)
    if "pdf" not in formats:
        fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.04)
