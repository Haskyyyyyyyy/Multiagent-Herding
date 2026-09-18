#!/usr/bin/env python3
"""Analyze matched +/-10% parameter perturbations and draw the paper figure."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy import stats


OUT = Path(__file__).resolve().parents[1]
RESULTS = OUT / "results" / "robustness_r50"
DATA = OUT / "data"
FIGURES = OUT / "figures"
METADATA = OUT / "metadata"
PLOT_SKILL = Path("/home/im3group/.codex/skills/blue-green-plot/scripts")
FONT = Path("/home/im3group/.local/share/fonts/Arial.ttf")
sys.path.insert(0, str(PLOT_SKILL))
from plot_config import PlotConfig, apply_axis_style, save_figure, setup_matplotlib  # noqa: E402


BLUE = "#367DB0"
ORANGE = "#E8832A"
INK = "#1F252C"
LIGHT_GRAY = "#B8BDC5"
METHOD = "classifier_topk_target_policy"
PAIR_KEYS = ["num_herders", "num_sheep", "num_outliers", "repeat_idx", "episode_seed"]
CONDITION_KEYS = ["num_herders", "num_sheep", "num_outliers"]
PERTURBATIONS = [
    ("Alert distance", "alert_minus10", "alert_plus10"),
    ("Cohesion", "cohesion_minus10", "cohesion_plus10"),
    ("Threat noise", "noise_minus10", "noise_plus10"),
    ("Flee speed", "speed_minus10", "speed_plus10"),
]


def configure() -> None:
    if not FONT.exists():
        raise FileNotFoundError(f"Arial font is required at {FONT}")
    font_manager.fontManager.addfont(str(FONT))
    setup_matplotlib()
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial"],
            "font.size": 8.0,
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
    ax.tick_params(direction="out", pad=2)


def load_nominal() -> pd.DataFrame:
    frame = pd.read_csv(RESULTS / "dynamics_profiles" / "current" / "episode_results.csv")
    frame = frame.loc[frame["method"].eq(METHOD)].copy()
    if len(frame) != 600:
        raise RuntimeError(f"Expected 600 nominal episodes, found {len(frame)}")
    return frame


def analyze_setting(
    nominal: pd.DataFrame,
    parameter: str,
    parameter_index: int,
    setting: str,
    change_percent: int,
    rng: np.random.Generator,
    bootstrap_count: int = 10000,
) -> tuple[dict[str, object], pd.DataFrame]:
    perturbed = pd.read_csv(
        RESULTS / "parameter_perturbations_10pct" / setting / "episode_results.csv"
    )
    perturbed = perturbed.loc[perturbed["method"].eq(METHOD)].copy()
    paired = nominal[PAIR_KEYS + ["success"]].merge(
        perturbed[PAIR_KEYS + ["success"]],
        on=PAIR_KEYS,
        suffixes=("_original", "_perturbed"),
        validate="one_to_one",
    )
    if len(paired) != 600:
        raise RuntimeError(f"Incomplete paired data for {setting}: {len(paired)}")
    paired["success_delta_pp"] = 100.0 * (
        paired["success_perturbed"].astype(float) - paired["success_original"].astype(float)
    )
    blocks = [group["success_delta_pp"].to_numpy(float) for _, group in paired.groupby(CONDITION_KEYS)]
    if len(blocks) != 12 or any(len(values) != 50 for values in blocks):
        raise RuntimeError(f"Expected 12 condition blocks x 50 episodes for {setting}")

    estimate = float(np.mean([values.mean() for values in blocks]))
    bootstrap = np.zeros(bootstrap_count, dtype=float)
    for values in blocks:
        indices = rng.integers(0, len(values), size=(bootstrap_count, len(values)))
        bootstrap += values[indices].mean(axis=1) / len(blocks)
    ci_low, ci_high = np.quantile(bootstrap, [0.025, 0.975]).astype(float)

    original = paired["success_original"].astype(bool)
    changed = paired["success_perturbed"].astype(bool)
    lost = int((original & ~changed).sum())
    gained = int((~original & changed).sum())
    discordant = lost + gained
    mcnemar_p = float(stats.binomtest(min(lost, gained), discordant, 0.5).pvalue) if discordant else 1.0

    paired.insert(0, "change_percent", change_percent)
    paired.insert(0, "parameter", parameter)
    summary = {
        "parameter": parameter,
        "parameter_index": parameter_index,
        "change_percent": change_percent,
        "original_success_percent": 100.0 * float(original.mean()),
        "perturbed_success_percent": 100.0 * float(changed.mean()),
        "delta_success_pp": estimate,
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
        "lost_successes": lost,
        "gained_successes": gained,
        "mcnemar_exact_p": mcnemar_p,
        "matched_episodes": len(paired),
        "condition_blocks": len(blocks),
        "bootstrap_samples": bootstrap_count,
    }
    return summary, paired


def draw(summary: pd.DataFrame) -> None:
    y_base = np.arange(len(PERTURBATIONS) - 1, -1, -1, dtype=float)
    offsets = {-10: 0.105, 10: -0.105}
    colors = {-10: BLUE, 10: ORANGE}
    labels = {-10: "-10%", 10: "+10%"}

    fig, ax = plt.subplots(figsize=(4.85, 2.55))
    ax.axvline(0.0, color=LIGHT_GRAY, ls="--", lw=0.9, zorder=0)
    for change in [-10, 10]:
        part = summary.loc[summary["change_percent"].eq(change)].sort_values("parameter_index")
        estimates = part["delta_success_pp"].to_numpy(float)
        low = part["ci95_low"].to_numpy(float)
        high = part["ci95_high"].to_numpy(float)
        y = y_base + offsets[change]
        ax.errorbar(
            estimates,
            y,
            xerr=np.vstack([estimates - low, high - estimates]),
            fmt="o",
            ms=4.0,
            mfc=colors[change],
            mec=colors[change],
            mew=0,
            color=colors[change],
            ecolor=colors[change],
            elinewidth=1.05,
            capsize=2.2,
            zorder=3,
        )
        for x, lo, hi, yy in zip(estimates, low, high, y):
            pad = 0.28
            label_x = hi + pad if x >= 0 else lo - pad
            alignment = "left" if x >= 0 else "right"
            value = 0.0 if abs(x) < 0.005 else x
            ax.text(
                label_x,
                yy,
                f"{value:+.1f}",
                ha=alignment,
                va="center",
                fontsize=6.6,
                color=INK,
                zorder=4,
            )

    ax.set_yticks(y_base, [item[0] for item in PERTURBATIONS])
    ax.set_xlabel("Change from original success rate (percentage points)")
    ax.set_xlim(-9.5, 4.2)
    ax.margins(y=0.20)
    clean_axis(ax)
    handles = [
        Line2D([], [], color=colors[change], marker="o", markersize=4.0, lw=1.0, label=labels[change])
        for change in [-10, 10]
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.59, 1.01),
        ncol=2,
        frameon=False,
        columnspacing=1.2,
        handletextpad=0.45,
    )
    fig.subplots_adjust(left=0.235, right=0.985, bottom=0.24, top=0.86)

    FIGURES.mkdir(parents=True, exist_ok=True)
    output = FIGURES / "fig05_parameter_sensitivity_10pct_success"
    save_figure(fig, str(output), formats=("png", "svg"))
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def draw_absolute_success(summary: pd.DataFrame) -> None:
    """Show robustness on the full success-rate scale without magnifying deltas."""
    y_base = np.arange(len(PERTURBATIONS) - 1, -1, -1, dtype=float)
    offsets = {-10: 0.11, 10: -0.11}
    colors = {-10: BLUE, 10: ORANGE}
    labels = {-10: "-10%", 10: "+10%"}
    nominal = float(summary["original_success_percent"].iloc[0])

    # A square, single-column panel keeps the useful 80--100% range legible.
    fig, ax = plt.subplots(figsize=(3.45, 3.35))
    ax.axvline(nominal, color=LIGHT_GRAY, ls="--", lw=0.9, zorder=0)

    for change in [-10, 10]:
        part = summary.loc[summary["change_percent"].eq(change)].sort_values("parameter_index")
        success = part["perturbed_success_percent"].to_numpy(float)
        delta_low = part["ci95_low"].to_numpy(float)
        delta_high = part["ci95_high"].to_numpy(float)
        low = nominal + delta_low
        high = nominal + delta_high
        y = y_base + offsets[change]
        ax.errorbar(
            success,
            y,
            xerr=np.vstack([success - low, high - success]),
            fmt="o",
            ms=4.2,
            mfc=colors[change],
            mec=colors[change],
            mew=0,
            color=colors[change],
            ecolor=colors[change],
            elinewidth=1.05,
            capsize=2.2,
            zorder=3,
        )
    ax.set_yticks(y_base, [item[0] for item in PERTURBATIONS])
    ax.set_xlabel("Success rate (%)")
    ax.set_xlim(80.0, 100.0)
    ax.set_xticks(np.arange(80, 101, 5))
    ax.margins(y=0.20)
    clean_axis(ax)
    handles = [
        Line2D([], [], color=colors[change], marker="o", markersize=4.2, lw=1.0, label=labels[change])
        for change in [-10, 10]
    ]
    handles.append(
        Line2D([], [], color=LIGHT_GRAY, ls="--", lw=0.9, label=f"Original ({nominal:.1f}%)")
    )
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.57, 1.005),
        ncol=3,
        frameon=False,
        columnspacing=1.0,
        handletextpad=0.4,
    )
    fig.subplots_adjust(left=0.29, right=0.985, bottom=0.18, top=0.84)

    output = FIGURES / "fig05_parameter_sensitivity_10pct_absolute_success"
    save_figure(fig, str(output), formats=("png", "svg"))
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def main() -> None:
    configure()
    DATA.mkdir(parents=True, exist_ok=True)
    METADATA.mkdir(parents=True, exist_ok=True)
    nominal = load_nominal()
    rng = np.random.default_rng(20260822)
    summaries: list[dict[str, object]] = []
    paired_tables: list[pd.DataFrame] = []
    for index, (parameter, minus, plus) in enumerate(PERTURBATIONS):
        for change, setting in [(-10, minus), (10, plus)]:
            summary, paired = analyze_setting(nominal, parameter, index, setting, change, rng)
            summaries.append(summary)
            paired_tables.append(paired)

    summary_frame = pd.DataFrame(summaries)
    summary_frame.to_csv(DATA / "parameter_sensitivity_10pct_summary.csv", index=False)
    pd.concat(paired_tables, ignore_index=True).to_csv(
        DATA / "parameter_sensitivity_10pct_paired_episodes.csv", index=False
    )
    draw(summary_frame)
    draw_absolute_success(summary_frame)
    manifest = {
        "design": "matched local sensitivity analysis",
        "original_setting": "current dynamics profile",
        "perturbation": "+/-10% one parameter at a time",
        "matched_episodes_per_setting": 600,
        "condition_blocks": 12,
        "episodes_per_block": 50,
        "bootstrap_samples": 10000,
        "uncertainty": "stratified paired bootstrap 95% confidence interval",
        "font": str(FONT),
        "outputs": [
            "figures/fig05_parameter_sensitivity_10pct_success.png",
            "figures/fig05_parameter_sensitivity_10pct_success.pdf",
            "figures/fig05_parameter_sensitivity_10pct_success.svg",
            "figures/fig05_parameter_sensitivity_10pct_absolute_success.png",
            "figures/fig05_parameter_sensitivity_10pct_absolute_success.pdf",
            "figures/fig05_parameter_sensitivity_10pct_absolute_success.svg",
            "data/parameter_sensitivity_10pct_summary.csv",
            "data/parameter_sensitivity_10pct_paired_episodes.csv",
        ],
    }
    (METADATA / "parameter_sensitivity_10pct_analysis_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(summary_frame.to_string(index=False))


if __name__ == "__main__":
    main()
