#!/usr/bin/env python3
"""Shared matplotlib style settings for compact blue-orange scientific plots."""

from pathlib import Path

import matplotlib.pyplot as plt


class PlotConfig:
    """Reusable plot configuration values."""

    # Figure and axes size, in inches.
    AXES_WIDTH = 1.5
    AXES_HEIGHT = 1.5
    AXES_ASPECT = 1.0
    FIG_WIDTH = 2.2
    FIG_HEIGHT = 2.2

    # Line widths, in points.
    MAIN_LINE_WIDTH = 1.0
    AXIS_LINE_WIDTH = 0.75
    MINOR_LINE_WIDTH = 0.5

    # Fonts.
    FONT_FAMILY = ["Arial", "Arial Unicode MS", "DejaVu Sans"]
    TITLE_FONTSIZE = 10
    TITLE_FONTWEIGHT = "normal"
    LABEL_FONTSIZE = 10
    LABEL_FONTWEIGHT = "normal"
    TICK_FONTSIZE = 9
    LEGEND_FONTSIZE = 9

    # Axis label spacing, in multiples of label font size.
    XLABEL_PAD = 0.5
    YLABEL_PAD = 0.5

    # Ticks.
    TICK_LENGTH_MAJOR = 2.5
    TICK_LENGTH_MINOR = 1.5
    TICK_WIDTH = MINOR_LINE_WIDTH

    # Blue-orange palette with neutral gray secondary methods.
    DEFAULT_PALETTE = "blue-orange"
    COLORS = {
        "Primary": "#367DB0",
        "Secondary": "#9CBBD2",
        "Accent": "#E8832A",
        "Warning": "#EFC39E",
        "Danger": "#B84A43",
        "Purple": "#5B6168",
    }
    COLOR_LIST = ["#367DB0", "#9CBBD2", "#E8832A", "#EFC39E", "#5B6168", "#B7BEC6"]
    PALETTES = {
        "blue-orange": COLOR_LIST,
        "blue-green": COLOR_LIST,
        "nature": ["#E64B35", "#4DBBD5", "#00A087", "#3C5488", "#F39B7F", "#8491B4", "#91D1C2", "#DC0000"],
        "npg": ["#E64B35", "#4DBBD5", "#00A087", "#3C5488", "#F39B7F", "#8491B4", "#91D1C2", "#DC0000"],
        "jama": ["#374E55", "#DF8F44", "#00A1D5", "#B24745", "#79AF97", "#6A6599", "#80796B"],
        "lancet": ["#00468B", "#ED0000", "#42B540", "#0099B4", "#925E9F", "#FDAF91", "#AD002A", "#ADB6B6"],
        "nejm": ["#BC3C29", "#0072B5", "#E18727", "#20854E", "#7876B1", "#6F99AD", "#FFDC91", "#EE4C97"],
        "okabe-ito": ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#000000"],
        "tableau": ["#4E79A7", "#F28E2B", "#59A14F", "#E15759", "#76B7B2", "#B07AA1", "#EDC948", "#9C755F"],
        "gray": ["#252525", "#525252", "#737373", "#969696", "#BDBDBD", "#D9D9D9"],
    }
    COLOR_PRIMARY = "#367DB0"
    COLOR_SECONDARY = "#9DC7DD"
    COLOR_ACCENT = "#E8832A"
    COLOR_WARNING = "#EFC39E"
    COLOR_DANGER = "#B84A43"
    COLOR_PURPLE = "#5B6168"
    COLOR_BLACK = "black"
    COLOR_GRAY = "#666666"

    # Stable colors for two-condition comparisons.
    PAIR_COLOR_A = COLOR_PRIMARY
    PAIR_COLOR_B = COLOR_ACCENT

    # Scatter plots.
    SCATTER_SIZE = 30
    SCATTER_ALPHA = 0.75
    SCATTER_EDGE_COLOR = "none"
    SCATTER_EDGE_WIDTH = 0
    SCATTER_JITTER = 0.06

    # Markers on point-line plots may keep a darker edge.
    LINE_MARKER_EDGE_DARKEN_FACTOR = 0.65

    # Mean lines.
    MEAN_LINE_WIDTH = MAIN_LINE_WIDTH
    MEAN_LINE_EXTENSION = 0.25

    # Bar charts.
    BAR_WIDTH = 0.26
    BAR_WIDTH_SINGLE = 0.34
    BAR_PAIR_CENTER_DISTANCE = 0.62
    BAR_X_MARGIN = 0.36
    BAR_ALPHA = 0.8
    BAR_EDGE_COLOR = "black"
    BAR_EDGE_WIDTH = MINOR_LINE_WIDTH
    BAR_AXIS_LINE_WIDTH = MINOR_LINE_WIDTH
    BAR_COLOR_POSITIVE = COLOR_ACCENT
    BAR_COLOR_NEGATIVE = COLOR_PRIMARY

    # Error bars.
    ERROR_BAR_CAPSIZE = 3
    ERROR_BAR_LINEWIDTH = MINOR_LINE_WIDTH
    ERROR_BAR_COLOR = "black"

    # Line plots.
    LINE_WIDTH = MAIN_LINE_WIDTH
    LINE_MARKER_SIZE = 4
    LINE_MARKER_EDGE_WIDTH = MINOR_LINE_WIDTH

    # Grid.
    GRID_ALPHA = 0.3
    GRID_LINESTYLE = "--"
    GRID_LINEWIDTH = 0.8
    GRID_ENABLED = False

    # Output.
    OUTPUT_DPI = 300
    OUTPUT_FORMAT_PNG = "png"
    OUTPUT_FORMAT_SVG = "svg"
    SAVE_PAD_INCHES = 0.1


def setup_matplotlib():
    """Apply global matplotlib defaults for this style."""
    plt.rcParams["font.sans-serif"] = PlotConfig.FONT_FAMILY
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["svg.fonttype"] = "none"
    plt.rcParams["mathtext.fontset"] = "custom"
    plt.rcParams["mathtext.rm"] = "Arial"
    plt.rcParams["mathtext.it"] = "Arial:italic"
    plt.rcParams["mathtext.bf"] = "Arial:bold"


def apply_axis_style(ax):
    """Apply axis, tick, spine, and grid defaults to an Axes object."""
    ax.tick_params(
        axis="both",
        which="major",
        length=PlotConfig.TICK_LENGTH_MAJOR,
        width=PlotConfig.TICK_WIDTH,
        labelsize=PlotConfig.TICK_FONTSIZE,
    )
    ax.tick_params(
        axis="both",
        which="minor",
        length=PlotConfig.TICK_LENGTH_MINOR,
        width=PlotConfig.TICK_WIDTH,
    )

    for spine in ax.spines.values():
        spine.set_linewidth(PlotConfig.AXIS_LINE_WIDTH)

    if PlotConfig.GRID_ENABLED:
        ax.grid(
            True,
            alpha=PlotConfig.GRID_ALPHA,
            linestyle=PlotConfig.GRID_LINESTYLE,
            linewidth=PlotConfig.GRID_LINEWIDTH,
        )
    else:
        ax.grid(False)


def set_xlabel(ax, label):
    """Set an x-axis label using the configured style."""
    ax.set_xlabel(
        label,
        fontsize=PlotConfig.LABEL_FONTSIZE,
        fontweight=PlotConfig.LABEL_FONTWEIGHT,
        labelpad=PlotConfig.XLABEL_PAD * PlotConfig.LABEL_FONTSIZE,
    )


def set_ylabel(ax, label):
    """Set a y-axis label using the configured style."""
    ax.set_ylabel(
        label,
        fontsize=PlotConfig.LABEL_FONTSIZE,
        fontweight=PlotConfig.LABEL_FONTWEIGHT,
        labelpad=PlotConfig.YLABEL_PAD * PlotConfig.LABEL_FONTSIZE,
    )


def save_figure(fig, filename_base, formats=("png", "svg")):
    """Save a figure to one or more formats and return the written paths."""
    base = Path(filename_base)
    if base.parent != Path("."):
        base.parent.mkdir(parents=True, exist_ok=True)

    saved_files = []
    for fmt in formats:
        filepath = base.with_suffix(f".{fmt}")
        if fmt == "png":
            fig.savefig(
                filepath,
                dpi=PlotConfig.OUTPUT_DPI,
                bbox_inches="tight",
                pad_inches=PlotConfig.SAVE_PAD_INCHES,
            )
        else:
            fig.savefig(
                filepath,
                format=fmt,
                bbox_inches="tight",
                pad_inches=PlotConfig.SAVE_PAD_INCHES,
            )
        saved_files.append(str(filepath))
    return saved_files
