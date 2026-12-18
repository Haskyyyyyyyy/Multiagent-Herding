#!/usr/bin/env python3
"""Plot current lock90 evaluation metrics by flock size.

The script intentionally accepts incomplete result availability: it plots the
finished methods it can find now, and automatically adds the slower baselines
once their episode_results.csv files exist.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


RELEASE = Path(__file__).resolve().parents[2]
FIG_DIR = RELEASE / "evaluation" / "figures" / "lock90_current_metrics_by_flock_size"
DATA_DIR = FIG_DIR / "data"
SKILL_STYLE = Path(__file__).resolve().parents[1] / "../scripts/paper_plot_style"
SKILL_STYLE = SKILL_STYLE.resolve()
FONT = Path.home() / ".local/share/fonts/Arial.ttf"
sys.path.insert(0, str(SKILL_STYLE))
from plot_config import PlotConfig, apply_axis_style, save_figure, setup_matplotlib  # noqa: E402
from paper_style import BLUE, BLUE_MUTED, GRAY, GRAY_LIGHT, INK, ORANGE_MUTED, configure as configure_style  # noqa: E402


ORANGE = "#E8832A"

ORDER = ["ours", "hpg", "outmost", "single_mixed", "strombom"]
LABELS = {
    "ours": "Ours",
    "hpg": "HPG",
    "outmost": "Outmost Push",
    "single_mixed": "Single Mixed PPO",
    "strombom": "Strombom Rule",
}
STYLE = {
    "ours": (BLUE, "-"),
    "hpg": (BLUE_MUTED, "--"),
    "outmost": (GRAY_LIGHT, ":"),
    "single_mixed": (ORANGE_MUTED, "-."),
    "strombom": (GRAY, (0, (6, 2))),
}

SOURCES = [
    (
        "ours",
        RELEASE / "evaluation/results/owner_once_conf005_lock90_full_outmost_r50_20260828/episode_results.csv",
        "classifier_topk_target_policy",
    ),
    (
        "outmost",
        RELEASE / "evaluation/results/owner_once_conf005_lock90_full_outmost_r50_20260828/episode_results.csv",
        "outmost_push_rule",
    ),
    (
        "hpg",
        RELEASE / "evaluation/results/lock90_baselines_hpg_mixed_strombom_r20_20260828/episode_results.csv",
        "hpg_shepherding_policy",
    ),
    (
        "single_mixed",
        RELEASE / "evaluation/results/lock90_baselines_hpg_mixed_strombom_r20_20260828/episode_results.csv",
        "single_mixed_policy",
    ),
    (
        "strombom",
        RELEASE / "evaluation/results/lock90_baselines_hpg_mixed_strombom_r20_20260828/episode_results.csv",
        "strombom_rule",
    ),
]


def configure() -> None:
    if FONT.exists():
        font_manager.fontManager.addfont(str(FONT))
    setup_matplotlib()
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": 8.0,
            "axes.titlesize": 8.7,
            "axes.labelsize": 8.2,
            "xtick.labelsize": 7.1,
            "ytick.labelsize": 7.1,
            "legend.fontsize": 7.1,
            "axes.linewidth": 0.75,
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


def clean_axis(ax: plt.Axes) -> None:
    apply_axis_style(ax)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(False)
    ax.tick_params(direction="out", pad=2, length=3.0, width=0.75)


def panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(-0.18, 1.10, label, transform=ax.transAxes, fontsize=9.4, color=INK, va="top")


def mean_ci(values: pd.Series) -> tuple[float, float, int]:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return np.nan, np.nan, 0
    if arr.size == 1:
        return float(arr.mean()), 0.0, int(arr.size)
    return float(arr.mean()), float(1.96 * arr.std(ddof=1) / np.sqrt(arr.size)), int(arr.size)


def load_available_results() -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for key, path, raw_method in SOURCES:
        if not path.exists():
            continue
        frame = pd.read_csv(path)
        frame = frame.loc[frame["method"].eq(raw_method)].copy()
        if frame.empty:
            continue
        frame["method_key"] = key
        if "success_within_500" not in frame.columns:
            frame["success_within_500"] = frame["success"].astype(bool) & frame["steps"].le(500)
        frames.append(frame)
    if not frames:
        raise FileNotFoundError("No finished episode_results.csv files were found.")
    data = pd.concat(frames, ignore_index=True, sort=False)
    data = data.loc[data["num_sheep"].isin([10, 20, 30, 40, 50])].copy()
    return data


def aggregate(data: pd.DataFrame) -> pd.DataFrame:
    metrics = {
        "success_rate": "success",
        "success_within_500_rate": "success_within_500",
        "episode_length": "steps",
        "residual_outliers": "final_outlier_count",
        "final_flock_radius": "final_max_radius",
        "final_goal_distance": "final_goal_dist",
    }
    rows: list[dict[str, object]] = []
    for (method, sheep), group in data.groupby(["method_key", "num_sheep"], sort=False):
        for metric_key, column in metrics.items():
            mean, ci, n = mean_ci(group[column])
            scale = 100.0 if metric_key in {"success_rate", "success_within_500_rate"} else 1.0
            rows.append(
                {
                    "method_key": method,
                    "num_sheep": int(sheep),
                    "metric": metric_key,
                    "mean": mean * scale,
                    "ci95": ci * scale,
                    "n": n,
                }
            )
    return pd.DataFrame(rows)


def plot(summary: pd.DataFrame) -> None:
    panels = [
        ("success_rate", "Success rate (%)"),
        ("success_within_500_rate", "Completed within 500 steps (%)"),
        ("episode_length", "Episode length (steps)"),
        ("residual_outliers", "Residual outliers"),
        ("final_flock_radius", "Final flock radius"),
        ("final_goal_distance", "Final goal distance"),
    ]
    x_values = np.array([10, 20, 30, 40, 50], dtype=float)
    available_order = [method for method in ORDER if method in set(summary["method_key"])]

    fig, axes = plt.subplots(2, 3, figsize=(7.25, 4.25))
    for ax, (metric, ylabel), letter in zip(axes.flat, panels, "abcdef"):
        for method in available_order:
            part = summary.loc[summary["method_key"].eq(method) & summary["metric"].eq(metric)].set_index("num_sheep")
            means = np.array([part.loc[x, "mean"] if x in part.index else np.nan for x in x_values])
            cis = np.array([part.loc[x, "ci95"] if x in part.index else np.nan for x in x_values])
            color, linestyle = STYLE[method]
            ax.plot(
                x_values,
                means,
                color=color,
                linestyle=linestyle,
                linewidth=1.75 if method == "ours" else 1.25,
                zorder=5 if method == "ours" else 3,
            )
            ax.fill_between(x_values, means - cis, means + cis, color=color, alpha=0.11, linewidth=0, zorder=1)
        ax.set_xlabel("Flock size")
        ax.set_ylabel(ylabel)
        ax.set_xticks(x_values)
        if metric in {"success_rate", "success_within_500_rate"}:
            ax.set_ylim(0, 101)
        clean_axis(ax)
        panel_label(ax, letter)

    handles = [
        Line2D([], [], color=STYLE[key][0], linestyle=STYLE[key][1], linewidth=1.7 if key == "ours" else 1.25, label=LABELS[key])
        for key in available_order
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.015), ncol=len(handles), frameon=False, columnspacing=1.0)
    fig.subplots_adjust(left=0.085, right=0.995, bottom=0.12, top=0.88, hspace=0.50, wspace=0.42)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    save_figure(fig, str(FIG_DIR / "lock90_metrics_by_flock_size_current"), formats=("png", "svg"))
    fig.savefig(FIG_DIR / "lock90_metrics_by_flock_size_current.pdf", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def main() -> None:
    configure()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    data = load_available_results()
    data.to_csv(DATA_DIR / "lock90_metric_plot_episode_source.csv", index=False)
    summary = aggregate(data)
    summary.to_csv(DATA_DIR / "lock90_metrics_by_flock_size_current.csv", index=False)
    plot(summary)
    methods = ", ".join(LABELS[m] for m in ORDER if m in set(summary["method_key"]))
    print(f"Plotted methods: {methods}")
    print(FIG_DIR / "lock90_metrics_by_flock_size_current.png")


if __name__ == "__main__":
    main()
