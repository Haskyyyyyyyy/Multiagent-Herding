#!/usr/bin/env python3
"""Generate paper figures for the accepted owner-target assignment model."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
import matplotlib.patheffects as path_effects
import numpy as np
import pandas as pd
from scipy import stats


LAB = Path(__file__).resolve().parents[3]
OUT = LAB / "experiments" / "paper_final_new_head_8.22"
DATA = OUT / "data"
FIG = OUT / "figures"
OLD_FINAL = LAB / "experiments" / "paper_final_8.21"
OLD_RESULTS = LAB / "experiments" / "paper_todo_8.05" / "results"
ROBUSTNESS_R50 = OUT / "results" / "robustness_r50"
SKILL = Path("/home/im3group/.codex/skills/blue-green-plot/scripts")
FONT = Path("/home/im3group/.local/share/fonts/Arial.ttf")
sys.path.insert(0, str(SKILL))
from plot_config import PlotConfig, apply_axis_style, save_figure, setup_matplotlib  # noqa: E402


BLUE = "#367DB0"
GREEN = "#2A9D78"
PURPLE = "#8A6BB8"
ORANGE = "#E8832A"
GRAY = "#50545A"
LIGHT_GRAY = "#B8BDC5"
INK = "#1F252C"
RED = "#C9423A"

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
    "hpg": (GREEN, "--"),
    "outmost": (PURPLE, ":"),
    "single_mixed": (ORANGE, "-."),
    "strombom": (GRAY, (0, (6, 2))),
}
OLD_METHODS = {
    "hpg_shepherding_policy": "hpg",
    "outmost_push_rule": "outmost",
    "single_mixed_policy": "single_mixed",
    "strombom_rule": "strombom",
}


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
            "axes.titlesize": 8.7,
            "axes.titleweight": "normal",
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


def clean(ax: plt.Axes) -> None:
    apply_axis_style(ax)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(False)
    ax.tick_params(direction="out", pad=2)


def panel(ax: plt.Axes, letter: str, x: float = -0.16, y: float = 1.08) -> None:
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=9.5, fontweight="bold", color=INK, va="top")


def save(fig: plt.Figure, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    target = FIG / name
    save_figure(fig, str(target), formats=("png", "svg"))
    fig.savefig(target.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def mean_ci(values: pd.Series | np.ndarray) -> tuple[float, float]:
    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    if len(array) < 2:
        return float(np.mean(array)), 0.0
    return float(np.mean(array)), float(1.96 * np.std(array, ddof=1) / np.sqrt(len(array)))


def condition_summary(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.groupby(["method_key", "num_herders", "num_sheep", "num_outliers"], as_index=False).agg(
        success_rate=("success", "mean"),
        success_within_500_rate=("success_within_500", "mean"),
        mean_steps=("steps", "mean"),
        mean_final_outliers=("final_outlier_count", "mean"),
        mean_final_radius=("final_max_radius", "mean"),
        mean_final_goal_dist=("final_goal_dist", "mean"),
    )


def plot_main_metric_curves() -> None:
    cells = pd.read_csv(DATA / "all_baseline_condition_summary_r50.csv")
    metrics = [
        ("success_rate", "Success rate (%)", 100.0),
        ("success_within_500_rate", "Completed within 500 steps (%)", 100.0),
        ("mean_steps", "Episode length (steps)", 1.0),
        ("mean_final_outliers", "Residual outliers", 1.0),
        ("mean_final_radius", "Final flock radius", 1.0),
        ("mean_final_goal_dist", "Final goal distance", 1.0),
    ]
    x_values = [10, 20, 30, 40, 50]
    fig, axes = plt.subplots(2, 3, figsize=(7.25, 4.25))
    curve_rows: list[dict[str, object]] = []
    for ax, (metric, ylabel, scale), letter in zip(axes.flat, metrics, "abcdef"):
        for method in ORDER:
            method_data = cells.loc[cells["method_key"].eq(method)]
            means, errors = [], []
            for sheep in x_values:
                mean, error = mean_ci(method_data.loc[method_data["num_sheep"].eq(sheep), metric])
                means.append(mean * scale)
                errors.append(error * scale)
                curve_rows.append(
                    {"method": method, "metric": metric, "num_sheep": sheep, "mean": mean * scale, "ci95": error * scale}
                )
            color, linestyle = STYLE[method]
            linewidth = 1.65 if method == "ours" else 1.2
            zorder = 4 if method == "ours" else 2
            ax.plot(x_values, means, color=color, ls=linestyle, lw=linewidth, label=LABELS[method], zorder=zorder)
            ax.fill_between(
                x_values,
                np.asarray(means) - np.asarray(errors),
                np.asarray(means) + np.asarray(errors),
                color=color,
                alpha=0.10,
                linewidth=0,
                zorder=1,
            )
        ax.set_xlabel("Flock size")
        ax.set_ylabel(ylabel)
        ax.set_xticks(x_values)
        if metric in {"success_rate", "success_within_500_rate"}:
            ax.set_ylim(0, 101)
        clean(ax)
        panel(ax, letter, x=-0.17, y=1.10)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.015), ncol=5, frameon=False, columnspacing=1.0)
    fig.subplots_adjust(left=0.085, right=0.995, bottom=0.12, top=0.88, hspace=0.50, wspace=0.42)
    save(fig, "fig01_main_performance_curves")
    pd.DataFrame(curve_rows).to_csv(DATA / "main_metric_curves.csv", index=False)


def plot_generalization() -> None:
    cells = pd.read_csv(DATA / "all_baseline_condition_summary_r50.csv")
    factors = [
        ("num_sheep", [10, 20, 30, 40, 50], "Flock size"),
        ("num_outliers", [0, 1, 2, 3], "Initial outlier groups"),
        ("num_herders", [1, 2, 3], "Number of Herders"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(7.25, 2.35))
    for ax, (factor, levels, xlabel), letter in zip(axes, factors, "abc"):
        for method in ORDER:
            part = cells.loc[cells["method_key"].eq(method)]
            means, errors = [], []
            for level in levels:
                mean, error = mean_ci(part.loc[part[factor].eq(level), "success_rate"])
                means.append(100.0 * mean)
                errors.append(100.0 * error)
            color, linestyle = STYLE[method]
            ax.plot(levels, means, color=color, ls=linestyle, lw=1.65 if method == "ours" else 1.2, zorder=4 if method == "ours" else 2)
            ax.fill_between(levels, np.asarray(means) - errors, np.asarray(means) + errors, color=color, alpha=0.10, linewidth=0)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Success rate (%)")
        ax.set_xticks(levels)
        ax.set_ylim(15, 101)
        clean(ax)
        panel(ax, letter, x=-0.16, y=1.14)
    handles = [Line2D([], [], color=STYLE[key][0], ls=STYLE[key][1], lw=1.6, label=LABELS[key]) for key in ORDER]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=5, frameon=False, columnspacing=1.05)
    fig.subplots_adjust(left=0.075, right=0.995, bottom=0.22, top=0.76, wspace=0.35)
    save(fig, "fig02_generalization_hso")


def load_scale_data() -> pd.DataFrame:
    new = pd.read_csv(OUT / "results" / "scale_extrapolation" / "episode_results.csv")
    new["method_key"] = "ours"
    old = pd.read_csv(OLD_RESULTS / "scale_extrapolation_s60_80_100" / "episode_results.csv")
    old = old.loc[old["method"].isin(OLD_METHODS)].copy()
    old["method_key"] = old["method"].map(OLD_METHODS)
    data = pd.concat([new, old], ignore_index=True, sort=False)
    if data.groupby("method_key").size().min() != 720:
        raise RuntimeError("Scale extrapolation requires 720 episodes per method")
    return data


def plot_scale_extrapolation() -> None:
    data = condition_summary(load_scale_data())
    fig, axes = plt.subplots(1, 3, figsize=(7.25, 2.35), sharey=True)
    for ax, herders, letter in zip(axes, [1, 2, 3], "abc"):
        for method in ORDER:
            part = data.loc[(data["method_key"].eq(method)) & (data["num_herders"].eq(herders))]
            means, errors = [], []
            for sheep in [60, 80, 100]:
                mean, error = mean_ci(part.loc[part["num_sheep"].eq(sheep), "success_rate"])
                means.append(100.0 * mean)
                errors.append(100.0 * error)
            color, linestyle = STYLE[method]
            ax.plot([60, 80, 100], means, color=color, ls=linestyle, lw=1.65 if method == "ours" else 1.2)
            ax.fill_between([60, 80, 100], np.asarray(means) - errors, np.asarray(means) + errors, color=color, alpha=0.10, linewidth=0)
        ax.set_title(f"{herders} Herder" if herders == 1 else f"{herders} Herders", pad=4)
        ax.set_xlabel("Flock size")
        ax.set_xticks([60, 80, 100])
        ax.set_ylim(0, 101)
        clean(ax)
        panel(ax, letter, x=-0.16, y=1.15)
    axes[0].set_ylabel("Success rate (%)")
    handles = [Line2D([], [], color=STYLE[key][0], ls=STYLE[key][1], lw=1.6, label=LABELS[key]) for key in ORDER]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.10), ncol=5, frameon=False, columnspacing=1.0)
    fig.subplots_adjust(left=0.075, right=0.995, bottom=0.22, top=0.72, wspace=0.20)
    save(fig, "fig03_scale_extrapolation")


def load_profile(profile: str) -> pd.DataFrame:
    r50 = ROBUSTNESS_R50 / "dynamics_profiles" / profile / "episode_results.csv"
    if r50.exists():
        data = pd.read_csv(r50)
        data["method_key"] = data["method"].map(
            {
                "classifier_topk_target_policy": "ours",
                "hpg_shepherding_policy": "hpg",
                "outmost_push_rule": "outmost",
                "single_mixed_policy": "single_mixed",
                "strombom_rule": "strombom",
            }
        )
        if data["method_key"].isna().any():
            raise RuntimeError(f"Unknown method in matched r50 profile data: {profile}")
        return data
    ours = pd.read_csv(OUT / "results" / "dynamics_profiles" / profile / "episode_results.csv")
    ours["method_key"] = "ours"
    old = pd.read_csv(OLD_RESULTS / "dynamics_profiles" / profile / "episode_results.csv")
    old = old.loc[
        old["method"].isin(OLD_METHODS)
        & old["num_sheep"].isin([20, 50])
        & old["num_outliers"].isin([0, 1])
    ].copy()
    old["method_key"] = old["method"].map(OLD_METHODS)
    return pd.concat([ours, old], ignore_index=True, sort=False)


def plot_dynamics_profiles() -> None:
    names = ["current", "mild_jitter", "pressure_sensitive", "jitter_pressure"]
    display = ["Current", "Mild\njitter", "Pressure\nsensitive", "Both"]
    frames = []
    for name in names:
        frame = load_profile(name)
        frame["profile"] = name
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    metrics = [
        ("success", "Success rate (%)", 100.0),
        ("steps", "Episode length (steps)", 1.0),
        ("final_outlier_count", "Residual outliers", 1.0),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(7.25, 2.45))
    for ax, (metric, ylabel, scale), letter in zip(axes, metrics, "abc"):
        for method in ORDER:
            means, errors = [], []
            for name in names:
                part = data.loc[(data["profile"].eq(name)) & (data["method_key"].eq(method))]
                per_condition = part.groupby(["num_herders", "num_sheep", "num_outliers"])[metric].mean()
                mean, error = mean_ci(per_condition)
                means.append(mean * scale)
                errors.append(error * scale)
            color, linestyle = STYLE[method]
            ax.plot(range(4), means, color=color, ls=linestyle, lw=1.65 if method == "ours" else 1.2)
            ax.fill_between(range(4), np.asarray(means) - errors, np.asarray(means) + errors, color=color, alpha=0.10, linewidth=0)
        ax.set_xticks(range(4), display)
        ax.set_ylabel(ylabel)
        if metric == "success":
            ax.set_ylim(0, 101)
        clean(ax)
        panel(ax, letter, x=-0.17, y=1.12)
    handles = [Line2D([], [], color=STYLE[key][0], ls=STYLE[key][1], lw=1.6, label=LABELS[key]) for key in ORDER]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=5, frameon=False, columnspacing=1.0)
    fig.subplots_adjust(left=0.08, right=0.995, bottom=0.24, top=0.76, wspace=0.38)
    save(fig, "fig04_dynamics_profiles_all_methods")


def parameter_frames() -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    ours: dict[str, pd.DataFrame] = {}
    baselines: dict[str, pd.DataFrame] = {}
    current = load_profile("current")
    ours["current"] = current.loc[current["method_key"].eq("ours")].copy()
    baselines["current"] = current.loc[current["method_key"].ne("ours")].copy()
    for name in [
        "alert_minus20", "alert_plus20", "cohesion_minus20", "cohesion_plus20",
        "noise_minus20", "noise_plus20", "speed_minus20", "speed_plus20",
    ]:
        r50 = ROBUSTNESS_R50 / "parameter_perturbations" / name / "episode_results.csv"
        if r50.exists():
            matched = pd.read_csv(r50)
            matched["method_key"] = matched["method"].map(
                {
                    "classifier_topk_target_policy": "ours",
                    "hpg_shepherding_policy": "hpg",
                    "outmost_push_rule": "outmost",
                    "single_mixed_policy": "single_mixed",
                    "strombom_rule": "strombom",
                }
            )
            if matched["method_key"].isna().any():
                raise RuntimeError(f"Unknown method in matched r50 perturbation data: {name}")
            ours[name] = matched.loc[matched["method_key"].eq("ours")].copy()
            baselines[name] = matched.loc[matched["method_key"].ne("ours")].copy()
            continue
        ours[name] = pd.read_csv(OUT / "results" / "parameter_perturbations" / name / "episode_results.csv")
        old = pd.read_csv(OLD_RESULTS / "parameter_perturbations" / name / "episode_results.csv")
        old = old.loc[
            old["method"].isin(OLD_METHODS)
            & old["num_sheep"].isin([20, 50])
            & old["num_outliers"].isin([0, 1])
        ].copy()
        old["method_key"] = old["method"].map(OLD_METHODS)
        baselines[name] = old
    return ours, baselines


def plot_parameter_sensitivity() -> None:
    ours, _ = parameter_frames()
    parameters = [
        ("Alert distance", "alert_minus20", "alert_plus20"),
        ("Cohesion", "cohesion_minus20", "cohesion_plus20"),
        ("Threat noise", "noise_minus20", "noise_plus20"),
        ("Flee speed", "speed_minus20", "speed_plus20"),
    ]
    metrics = [
        ("success", "Success rate", "Change from original\n(percentage points)", 100.0, 1),
        ("steps", "Episode length", "Change from original\n(steps)", 1.0, 0),
        ("final_outlier_count", "Residual outliers", "Change from original\n(count)", 1.0, 2),
    ]
    keys = ["num_herders", "num_sheep", "num_outliers", "repeat_idx", "episode_seed"]
    condition_keys = ["num_herders", "num_sheep", "num_outliers"]
    current = ours["current"]
    rng = np.random.default_rng(20260822)
    bootstrap_count = 5000
    rows: list[dict[str, object]] = []
    paired_rows: list[pd.DataFrame] = []
    for parameter_index, (parameter, minus, plus) in enumerate(parameters):
        for change, setting in [(-20, minus), (20, plus)]:
            perturbation = ours[setting]
            for metric, _, _, scale, _ in metrics:
                paired = current[keys + [metric]].merge(
                    perturbation[keys + [metric]],
                    on=keys,
                    suffixes=("_current", "_perturbed"),
                    validate="one_to_one",
                )
                if len(paired) != len(current):
                    raise RuntimeError(f"Incomplete matched parameter data: {parameter} {change:+d}% {metric}")
                paired["delta"] = scale * (
                    pd.to_numeric(paired[f"{metric}_perturbed"], errors="coerce").astype(float)
                    - pd.to_numeric(paired[f"{metric}_current"], errors="coerce").astype(float)
                )
                blocks = [group["delta"].to_numpy(float) for _, group in paired.groupby(condition_keys)]
                block_means = np.asarray([values.mean() for values in blocks], dtype=float)
                estimate = float(block_means.mean())
                bootstrap = np.zeros(bootstrap_count, dtype=float)
                for values in blocks:
                    indices = rng.integers(0, len(values), size=(bootstrap_count, len(values)))
                    bootstrap += values[indices].mean(axis=1) / len(blocks)
                low, high = np.quantile(bootstrap, [0.025, 0.975]).astype(float)
                rows.append(
                    {
                        "parameter": parameter,
                        "parameter_index": parameter_index,
                        "change_percent": change,
                        "metric": metric,
                        "delta_mean": estimate,
                        "ci95_low": low,
                        "ci95_high": high,
                        "matched_episodes": len(paired),
                    }
                )
                export = paired[keys + ["delta"]].copy()
                export.insert(0, "metric", metric)
                export.insert(0, "change_percent", change)
                export.insert(0, "parameter", parameter)
                paired_rows.append(export)

    summary = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 3, figsize=(7.25, 2.85), sharey=True)
    y_base = np.arange(len(parameters) - 1, -1, -1, dtype=float)
    offsets = {-20: 0.11, 20: -0.11}
    colors = {-20: BLUE, 20: ORANGE}
    labels = {-20: "-20%", 20: "+20%"}
    for ax, (metric, title, xlabel, _, digits), letter in zip(axes, metrics, "abc"):
        metric_rows = summary.loc[summary["metric"].eq(metric)].copy()
        for change in [-20, 20]:
            part = metric_rows.loc[metric_rows["change_percent"].eq(change)].sort_values("parameter_index")
            y = y_base + offsets[change]
            estimate = part["delta_mean"].to_numpy(float)
            low = part["ci95_low"].to_numpy(float)
            high = part["ci95_high"].to_numpy(float)
            ax.errorbar(
                estimate,
                y,
                xerr=np.vstack([estimate - low, high - estimate]),
                fmt="o",
                ms=3.5,
                color=colors[change],
                ecolor=colors[change],
                elinewidth=1.0,
                capsize=2.0,
                markeredgewidth=0,
                label=labels[change],
                zorder=3,
            )
        extent_low = float(metric_rows["ci95_low"].min())
        extent_high = float(metric_rows["ci95_high"].max())
        span = max(extent_high - extent_low, 1e-6)
        pad = 0.035 * span
        for item in metric_rows.itertuples(index=False):
            y = y_base[int(item.parameter_index)] + offsets[int(item.change_percent)]
            value = float(item.delta_mean)
            if abs(value) < 0.5 * (10.0 ** (-digits)):
                value = 0.0
            low = float(item.ci95_low)
            high = float(item.ci95_high)
            if value >= 0:
                x, ha = high + pad, "left"
            else:
                x, ha = low - pad, "right"
            value_label = f"{value:.{digits}f}" if value == 0.0 else f"{value:+.{digits}f}"
            ax.text(x, y, value_label, ha=ha, va="center", fontsize=6.0, color=INK)
        ax.axvline(0, color=LIGHT_GRAY, ls="--", lw=0.85, zorder=0)
        ax.set_title(title, pad=5)
        ax.set_xlabel(xlabel)
        ax.set_yticks(y_base, [item[0] for item in parameters])
        ax.margins(x=0.22, y=0.18)
        clean(ax)
        panel(ax, letter, x=-0.18, y=1.15)
    handles = [
        Line2D([], [], color=colors[change], marker="o", markersize=3.5, lw=1.0, label=labels[change])
        for change in [-20, 20]
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.53, 1.025), ncol=2, frameon=False)
    fig.subplots_adjust(left=0.18, right=0.995, bottom=0.23, top=0.78, wspace=0.36)
    save(fig, "fig05_parameter_sensitivity")
    summary.to_csv(DATA / "parameter_sensitivity_summary.csv", index=False)
    pd.concat(paired_rows, ignore_index=True).to_csv(DATA / "parameter_sensitivity_paired_deltas.csv", index=False)


def strongest_baseline_margins(ours: pd.DataFrame, baseline: pd.DataFrame) -> pd.DataFrame:
    keys = ["num_herders", "num_sheep", "num_outliers"]
    ours_cells = ours.groupby(keys, as_index=False)["success"].mean().rename(columns={"success": "ours"})
    baseline_cells = baseline.groupby(["method_key", *keys], as_index=False)["success"].mean()
    strongest = baseline_cells.groupby(keys, as_index=False)["success"].max().rename(columns={"success": "baseline"})
    result = ours_cells.merge(strongest, on=keys, validate="one_to_one")
    result["margin"] = 100.0 * (result["ours"] - result["baseline"])
    return result


def stratified_margin_bootstrap(
    ours: pd.DataFrame,
    baseline: pd.DataFrame,
    *,
    seed: int,
    bootstrap_count: int = 5000,
) -> tuple[np.ndarray, pd.DataFrame]:
    condition_keys = ["num_herders", "num_sheep", "num_outliers"]
    episode_keys = [*condition_keys, "repeat_idx", "episode_seed"]
    baseline_cells = baseline.groupby(["method_key", *condition_keys], as_index=False)["success"].mean()
    winners = (
        baseline_cells.sort_values([*condition_keys, "success", "method_key"], ascending=[True, True, True, False, True])
        .groupby(condition_keys, as_index=False)
        .head(1)
        .rename(columns={"method_key": "strongest_baseline", "success": "baseline_cell_success"})
    )
    selected = baseline.merge(
        winners[[*condition_keys, "strongest_baseline"]],
        left_on=[*condition_keys, "method_key"],
        right_on=[*condition_keys, "strongest_baseline"],
        validate="many_to_one",
    )
    paired = ours[episode_keys + ["success"]].merge(
        selected[episode_keys + ["success", "strongest_baseline"]],
        on=episode_keys,
        suffixes=("_ours", "_baseline"),
        validate="one_to_one",
    )
    if len(paired) != 600:
        raise RuntimeError(f"Matched r50 robustness bootstrap requires 600 episodes, found {len(paired)}")
    paired["delta_pp"] = 100.0 * (
        paired["success_ours"].astype(float) - paired["success_baseline"].astype(float)
    )
    condition_rows = (
        paired.groupby([*condition_keys, "strongest_baseline"], as_index=False)
        .agg(
            episodes=("delta_pp", "size"),
            margin_pp=("delta_pp", "mean"),
            ours_success=("success_ours", "mean"),
            baseline_success=("success_baseline", "mean"),
        )
    )
    if len(condition_rows) != 12 or condition_rows["episodes"].min() != 50:
        raise RuntimeError("Robustness bootstrap requires 12 conditions x 50 paired episodes")
    rng = np.random.default_rng(seed)
    per_condition = [group["delta_pp"].to_numpy(float) for _, group in paired.groupby(condition_keys, sort=True)]
    bootstrap = np.zeros(bootstrap_count, dtype=float)
    for values in per_condition:
        indices = rng.integers(0, len(values), size=(bootstrap_count, len(values)))
        bootstrap += values[indices].mean(axis=1) / len(per_condition)
    return bootstrap, condition_rows


def plot_robustness_violin() -> None:
    ours_param, baseline_param = parameter_frames()
    entries: list[tuple[str, str, pd.DataFrame, pd.DataFrame]] = []
    for profile, label in [
        ("current", "Current"),
        ("mild_jitter", "Mild jitter"),
        ("pressure_sensitive", "Pressure sensitive"),
        ("jitter_pressure", "Jitter + pressure"),
    ]:
        full = load_profile(profile)
        entries.append(
            (
                label,
                "Dynamics profile",
                full.loc[full["method_key"].eq("ours")],
                full.loc[full["method_key"].ne("ours")],
            )
        )
    for name, label in [
        ("alert_minus20", "Alert -20%"), ("alert_plus20", "Alert +20%"),
        ("cohesion_minus20", "Cohesion -20%"), ("cohesion_plus20", "Cohesion +20%"),
        ("noise_minus20", "Noise -20%"), ("noise_plus20", "Noise +20%"),
        ("speed_minus20", "Speed -20%"), ("speed_plus20", "Speed +20%"),
    ]:
        entries.append((label, "Parameter perturbation", ours_param[name], baseline_param[name]))

    distributions = []
    condition_tables = []
    bootstrap_tables = []
    for index, (label, family, ours, baseline) in enumerate(entries):
        distribution, conditions = stratified_margin_bootstrap(
            ours,
            baseline,
            seed=20260822 + index,
        )
        distributions.append(distribution)
        conditions.insert(0, "family", family)
        conditions.insert(0, "condition", label)
        condition_tables.append(conditions)
        bootstrap_tables.append(
            pd.DataFrame({"condition": label, "family": family, "bootstrap_margin_pp": distribution})
        )
    labels = [entry[0] for entry in entries]
    colors = [BLUE if entry[1] == "Dynamics profile" else ORANGE for entry in entries]
    positions = np.arange(len(entries))[::-1]
    fig, ax = plt.subplots(figsize=(7.1, 6.2))
    ax.axvline(0.0, color=LIGHT_GRAY, ls="--", lw=0.9, zorder=0)
    violins = ax.violinplot(distributions, positions=positions, vert=False, widths=0.70, showmeans=False, showmedians=False, showextrema=False)
    summary_rows = []
    for body, values, color, position, entry in zip(violins["bodies"], distributions, colors, positions, entries):
        body.set_facecolor(color)
        body.set_edgecolor(color)
        body.set_alpha(0.24)
        q1, median, q3 = np.quantile(values, [0.25, 0.5, 0.75])
        mean = float(np.mean(values))
        ci_low, ci_high = np.quantile(values, [0.025, 0.975])
        ax.hlines(position, q1, q3, color=color, lw=2.1, zorder=4)
        ax.plot(median, position, marker="o", ms=3.3, color=color, zorder=5)
        ax.errorbar(
            mean,
            position,
            xerr=np.asarray([[mean - ci_low], [ci_high - mean]]),
            fmt="D",
            ms=3.8,
            mfc="white",
            mec=color,
            mew=0.9,
            ecolor=color,
            capsize=2.0,
            lw=0.8,
            zorder=6,
        )
        summary_rows.append(
            {
                "condition": entry[0],
                "family": entry[1],
                "mean_margin": mean,
                "ci95_low": float(ci_low),
                "ci95_high": float(ci_high),
                "median_margin": float(median),
                "paired_episodes": 600,
                "bootstrap_samples": len(values),
            }
        )
    ax.axhline(positions[3] - 0.5, color="#D4D7DB", lw=0.8, zorder=0)
    ax.set_yticks(positions, labels)
    ax.set_xlabel("Success-rate margin over strongest baseline (percentage points)")
    ax.set_title("Robustness across environment variations", pad=7)
    clean(ax)
    handles = [
        Line2D([], [], marker="s", color=BLUE, markerfacecolor=BLUE, alpha=0.8, linestyle="none", label="Dynamics profile"),
        Line2D([], [], marker="s", color=ORANGE, markerfacecolor=ORANGE, alpha=0.8, linestyle="none", label="Parameter perturbation"),
        Line2D([], [], marker="D", color=INK, markerfacecolor="white", linestyle="none", label="Mean (95% CI)"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.005), ncol=3, frameon=False, columnspacing=1.2)
    fig.subplots_adjust(left=0.25, right=0.99, bottom=0.13, top=0.94)
    save(fig, "fig06_robustness_margin_violin")
    pd.DataFrame(summary_rows).to_csv(DATA / "robustness_margin_summary.csv", index=False)
    pd.concat(condition_tables, ignore_index=True).to_csv(DATA / "robustness_condition_margins_r50.csv", index=False)
    pd.concat(bootstrap_tables, ignore_index=True).to_csv(DATA / "robustness_margin_bootstrap_r50.csv", index=False)


def paired_variant(dynamic: pd.DataFrame, variant: str, herders: list[int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    keys = ["num_herders", "num_sheep", "num_outliers", "repeat_idx", "episode_seed"]
    full = dynamic.loc[(dynamic["variant"].eq("full")) & dynamic["num_herders"].isin(herders)].copy()
    other = dynamic.loc[(dynamic["variant"].eq(variant)) & dynamic["num_herders"].isin(herders)].copy()
    return full, other


def bar_ci(values: np.ndarray) -> tuple[float, float]:
    return mean_ci(np.asarray(values, dtype=float))


def add_p_bracket(ax: plt.Axes, left: float, right: float, height: float, text_value: str, span: float) -> None:
    tick = 0.035 * span
    ax.plot([left, left, right, right], [height - tick, height, height, height - tick], color=INK, lw=0.7, clip_on=False)
    ax.text((left + right) / 2.0, height + 0.01 * span, text_value, ha="center", va="bottom", fontsize=6.7, color=INK)


def plot_ablations() -> None:
    source = OUT / "results" / "ablations_r50_h123" / "episode_results.csv"
    if not source.exists():
        return
    dynamic = pd.read_csv(source)
    specs = [
        {
            "variant": "classifier_roleonly",
            "metric": "success",
            "scale": 100.0,
            "ylabel": "Success rate (%)",
            "title": "Behavior-aware assignment",
            "labels": ["Full", "Random roles"],
        },
        {
            "variant": "head_all_visible",
            "metric": "steps",
            "scale": 1.0,
            "ylabel": "Episode length (steps)",
            "title": "Multi-Herder assignment",
            "labels": ["Learned assignment", "All visible"],
        },
    ]
    fig, axes = plt.subplots(1, 2, figsize=(7.05, 2.75))
    rng = np.random.default_rng(20260822)
    summary_rows = []
    pair_keys = ["num_herders", "num_sheep", "num_outliers", "repeat_idx", "episode_seed"]
    for ax, spec, letter in zip(axes, specs, "ab"):
        x = np.arange(3, dtype=float)
        width = 0.31
        all_heights = []
        for variant_index, (variant, color, legend_label) in enumerate(
            [("full", BLUE, spec["labels"][0]), (spec["variant"], ORANGE, spec["labels"][1])]
        ):
            means, errors = [], []
            for herders in [1, 2, 3]:
                frame = dynamic.loc[
                    dynamic["variant"].eq(variant) & dynamic["num_herders"].eq(herders)
                ].copy()
                frame["value"] = pd.to_numeric(frame[str(spec["metric"])], errors="coerce") * float(spec["scale"])
                points = frame.groupby(["num_sheep", "num_outliers"])["value"].mean().to_numpy(float)
                mean, error = bar_ci(points)
                means.append(mean)
                errors.append(error)
                xpos = x[herders - 1] + (-width / 2 if variant_index == 0 else width / 2)
                jitter = rng.uniform(-0.055, 0.055, len(points))
                ax.scatter(np.full(len(points), xpos) + jitter, points, s=8, color=INK, alpha=0.28, linewidths=0, zorder=5)
            positions = x + (-width / 2 if variant_index == 0 else width / 2)
            ax.bar(positions, means, width=width, color=color, alpha=0.84, edgecolor="none", label=legend_label, zorder=2)
            ax.errorbar(positions, means, yerr=errors, fmt="none", ecolor=INK, elinewidth=0.75, capsize=2.2, zorder=4)
            all_heights.append(np.asarray(means) + np.asarray(errors))

        span = max(float(np.max(np.concatenate(all_heights))), 1.0)
        top = float(np.max(np.concatenate(all_heights)))
        for herders in [1, 2, 3]:
            full = dynamic.loc[dynamic["variant"].eq("full") & dynamic["num_herders"].eq(herders)]
            other = dynamic.loc[dynamic["variant"].eq(spec["variant"]) & dynamic["num_herders"].eq(herders)]
            paired = full[pair_keys + [str(spec["metric"])]].merge(
                other[pair_keys + [str(spec["metric"])]],
                on=pair_keys,
                suffixes=("_full", "_other"),
                validate="one_to_one",
            )
            if spec["metric"] == "success":
                full_success = paired["success_full"].astype(bool).to_numpy()
                other_success = paired["success_other"].astype(bool).to_numpy()
                full_only = int(np.sum(full_success & ~other_success))
                other_only = int(np.sum(~full_success & other_success))
                discordant = full_only + other_only
                p_value = float(stats.binomtest(full_only, n=discordant, p=0.5).pvalue) if discordant else 1.0
            else:
                difference = paired[f"{spec['metric']}_other"].to_numpy(float) - paired[f"{spec['metric']}_full"].to_numpy(float)
                p_value = float(stats.wilcoxon(difference, alternative="greater").pvalue) if np.any(np.abs(difference) > 0) else 1.0
            height = top + (0.08 + 0.10 * (herders - 1)) * span
            add_p_bracket(
                ax,
                x[herders - 1] - width / 2,
                x[herders - 1] + width / 2,
                height,
                "p < 0.001" if p_value < 0.001 else f"p = {p_value:.3f}",
                span,
            )
            full_mean = float(paired[f"{spec['metric']}_full"].mean() * float(spec["scale"]))
            other_mean = float(paired[f"{spec['metric']}_other"].mean() * float(spec["scale"]))
            summary_rows.extend(
                [
                    {"panel": letter, "num_herders": herders, "variant": spec["labels"][0], "mean": full_mean, "p_value": p_value},
                    {"panel": letter, "num_herders": herders, "variant": spec["labels"][1], "mean": other_mean, "p_value": p_value},
                ]
            )
        ax.set_ylim(0, top + 0.42 * span)
        ax.set_xticks(x, ["1", "2", "3"])
        ax.set_xlabel("Number of Herders")
        ax.set_ylabel(str(spec["ylabel"]))
        ax.set_title(str(spec["title"]), pad=5)
        ax.legend(frameon=False, loc="upper left")
        clean(ax)
        panel(ax, letter, x=-0.17, y=1.15)
    fig.subplots_adjust(left=0.09, right=0.995, bottom=0.20, top=0.83, wspace=0.30)
    save(fig, "fig07_classifier_and_assignment_ablations")
    pd.DataFrame(summary_rows).to_csv(DATA / "ablation_figure_summary.csv", index=False)


def plot_ablation_trial_steps() -> None:
    source = OUT / "results" / "ablations_r50_h123" / "episode_results.csv"
    if not source.exists():
        return
    dynamic = pd.read_csv(source)
    specs = [
        {
            "variant": "classifier_roleonly",
            "title": "Behavior-aware assignment",
            "labels": ("Full model", "Random roles"),
        },
        {
            "variant": "head_all_visible",
            "title": "Multi-Herder assignment",
            "labels": ("Learned assignment", "All visible"),
        },
    ]
    fig, axes = plt.subplots(1, 2, figsize=(7.05, 2.85))
    rng = np.random.default_rng(20260822)
    pair_keys = ["num_herders", "num_sheep", "num_outliers", "repeat_idx", "episode_seed"]
    summary_rows = []
    x = np.arange(3, dtype=float)
    width = 0.32
    offsets = (-0.18, 0.18)

    for ax, spec, letter in zip(axes, specs, "ab"):
        for variant_index, (variant, color, label) in enumerate(
            [("full", BLUE, spec["labels"][0]), (spec["variant"], ORANGE, spec["labels"][1])]
        ):
            means, errors = [], []
            for herders in [1, 2, 3]:
                frame = dynamic.loc[
                    dynamic["variant"].eq(variant) & dynamic["num_herders"].eq(herders)
                ].copy()
                values = frame["steps"].to_numpy(float)
                condition_means = (
                    frame.groupby(["num_sheep", "num_outliers"], as_index=False)["steps"]
                    .mean()["steps"]
                    .to_numpy(float)
                )
                mean, error = mean_ci(condition_means)
                means.append(float(np.mean(values)))
                errors.append(error)
                xpos = x[herders - 1] + offsets[variant_index]
                jitter = rng.uniform(-0.135, 0.135, len(values))
                ax.scatter(
                    np.full(len(values), xpos) + jitter,
                    values,
                    s=4.2,
                    color=color,
                    alpha=0.20,
                    edgecolors="none",
                    linewidths=0,
                    rasterized=True,
                    zorder=3,
                )
                summary_rows.append(
                    {
                        "panel": letter,
                        "num_herders": herders,
                        "variant": label,
                        "episodes": len(values),
                        "mean_steps": float(np.mean(values)),
                        "condition_block_ci95": error,
                    }
                )

            positions = x + offsets[variant_index]
            ax.bar(
                positions,
                means,
                width=width,
                color=color,
                alpha=0.18,
                edgecolor=color,
                linewidth=0.85,
                label=label,
                zorder=1,
            )
            ax.errorbar(
                positions,
                means,
                yerr=errors,
                fmt="none",
                ecolor=color,
                elinewidth=1.0,
                capsize=2.5,
                capthick=0.9,
                zorder=5,
            )
            for xpos, mean in zip(positions, means):
                text_artist = ax.text(
                    xpos,
                    mean + 24,
                    f"{mean:.0f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.8,
                    fontweight="bold",
                    color=color,
                    zorder=7,
                )
                text_artist.set_path_effects([path_effects.withStroke(linewidth=1.7, foreground="white")])
                ax.hlines(mean, xpos - 0.105, xpos + 0.105, color=color, linewidth=1.5, zorder=6)

        for herders in [1, 2, 3]:
            full = dynamic.loc[dynamic["variant"].eq("full") & dynamic["num_herders"].eq(herders)]
            other = dynamic.loc[
                dynamic["variant"].eq(spec["variant"]) & dynamic["num_herders"].eq(herders)
            ]
            paired = full[pair_keys + ["steps"]].merge(
                other[pair_keys + ["steps"]],
                on=pair_keys,
                suffixes=("_full", "_other"),
                validate="one_to_one",
            )
            differences = paired["steps_other"].to_numpy(float) - paired["steps_full"].to_numpy(float)
            p_value = (
                float(stats.wilcoxon(differences, alternative="greater").pvalue)
                if np.any(np.abs(differences) > 0)
                else 1.0
            )
            add_p_bracket(
                ax,
                x[herders - 1] + offsets[0],
                x[herders - 1] + offsets[1],
                875.0,
                "p < 0.001" if p_value < 0.001 else f"p = {p_value:.3f}",
                1000.0,
            )
            for row in summary_rows[-6:]:
                if row["panel"] == letter and row["num_herders"] == herders:
                    row["paired_wilcoxon_one_sided_p"] = p_value

        ax.axhline(800, color=LIGHT_GRAY, linewidth=0.8, linestyle=(0, (3, 2)), zorder=0)
        ax.text(
            2.48,
            812,
            "800-step evaluation limit",
            ha="right",
            va="bottom",
            fontsize=6.6,
            color=GRAY,
        )
        ax.set_ylim(0, 1000)
        ax.set_yticks([0, 200, 400, 600, 800, 1000])
        ax.set_xticks(x, ["1", "2", "3"])
        ax.set_xlabel("Number of Herders")
        ax.set_ylabel("Episode length (steps)")
        ax.set_title(str(spec["title"]), y=1.14, pad=0)
        ax.legend(
            frameon=False,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.01),
            ncol=2,
            columnspacing=0.8,
            handlelength=1.5,
        )
        clean(ax)
        panel(ax, letter, x=-0.16, y=1.22)

    fig.subplots_adjust(left=0.085, right=0.995, bottom=0.19, top=0.72, wspace=0.28)
    save(fig, "fig07_ablation_all_trial_steps")
    pd.DataFrame(summary_rows).to_csv(DATA / "ablation_all_trial_steps_summary.csv", index=False)


def plot_assignment_coordination_metrics() -> None:
    source = OUT / "results" / "ablations_r50_h123" / "episode_results.csv"
    if not source.exists():
        return
    dynamic = pd.read_csv(source)
    dynamic = dynamic.loc[dynamic["variant"].isin(["full", "head_all_visible"])].copy()
    specs = [
        {
            "metric": "collect_ratio",
            "scale": 100.0,
            "title": "Collect activity",
            "ylabel": "Collect-active time (%)",
            "ylim": (0.0, 100.0),
            "yticks": [0, 20, 40, 60, 80, 100],
            "bracket": 91.0,
            "mean_format": ".1f",
        },
        {
            "metric": "switches",
            "scale": 1.0,
            "title": "Role stability",
            "ylabel": "Team skill-mode switches",
            "ylim": (0.0, 30.0),
            "yticks": [0, 5, 10, 15, 20, 25, 30],
            "bracket": 27.0,
            "mean_format": ".2f",
        },
    ]
    pair_keys = ["num_herders", "num_sheep", "num_outliers", "repeat_idx", "episode_seed"]
    raw_tests = []
    for spec in specs:
        for herders in [1, 2, 3]:
            full = dynamic.loc[dynamic["variant"].eq("full") & dynamic["num_herders"].eq(herders)]
            other = dynamic.loc[
                dynamic["variant"].eq("head_all_visible") & dynamic["num_herders"].eq(herders)
            ]
            paired = full[pair_keys + [str(spec["metric"])]].merge(
                other[pair_keys + [str(spec["metric"])]],
                on=pair_keys,
                suffixes=("_full", "_other"),
                validate="one_to_one",
            )
            difference = (
                paired[f"{spec['metric']}_other"].to_numpy(float)
                - paired[f"{spec['metric']}_full"].to_numpy(float)
            )
            p_value = (
                float(stats.wilcoxon(difference, alternative="two-sided").pvalue)
                if np.any(np.abs(difference) > 0)
                else 1.0
            )
            raw_tests.append(
                {
                    "metric": str(spec["metric"]),
                    "num_herders": herders,
                    "p_value": p_value,
                }
            )

    ordered = sorted(range(len(raw_tests)), key=lambda idx: raw_tests[idx]["p_value"])
    previous = 0.0
    for rank, index in enumerate(ordered):
        adjusted = min(1.0, raw_tests[index]["p_value"] * (len(raw_tests) - rank))
        adjusted = max(previous, adjusted)
        raw_tests[index]["p_holm"] = adjusted
        previous = adjusted
    p_lookup = {(row["metric"], row["num_herders"]): row for row in raw_tests}

    fig, axes = plt.subplots(1, 2, figsize=(7.05, 2.85))
    rng = np.random.default_rng(20260822)
    x = np.arange(3, dtype=float)
    width = 0.32
    offsets = (-0.18, 0.18)
    summary_rows = []
    for ax, spec, letter in zip(axes, specs, "ab"):
        for variant_index, (variant, color, label) in enumerate(
            [("full", BLUE, "Full model"), ("head_all_visible", ORANGE, "No selective assignment")]
        ):
            means, errors = [], []
            for herders in [1, 2, 3]:
                frame = dynamic.loc[
                    dynamic["variant"].eq(variant) & dynamic["num_herders"].eq(herders)
                ].copy()
                values = frame[str(spec["metric"])].to_numpy(float) * float(spec["scale"])
                condition_values = (
                    frame.assign(value=frame[str(spec["metric"])] * float(spec["scale"]))
                    .groupby(["num_sheep", "num_outliers"], as_index=False)["value"]
                    .mean()["value"]
                    .to_numpy(float)
                )
                mean = float(np.mean(values))
                _, error = mean_ci(condition_values)
                means.append(mean)
                errors.append(error)
                xpos = x[herders - 1] + offsets[variant_index]
                jitter = rng.uniform(-0.135, 0.135, len(values))
                ax.scatter(
                    np.full(len(values), xpos) + jitter,
                    values,
                    s=4.2,
                    color=color,
                    alpha=0.18,
                    edgecolors="none",
                    linewidths=0,
                    rasterized=True,
                    zorder=3,
                )
                summary_rows.append(
                    {
                        "metric": str(spec["metric"]),
                        "num_herders": herders,
                        "variant": label,
                        "episodes": len(values),
                        "mean": mean,
                        "condition_block_ci95": error,
                        "paired_wilcoxon_two_sided_p_holm": p_lookup[(str(spec["metric"]), herders)]["p_holm"],
                    }
                )
            positions = x + offsets[variant_index]
            ax.bar(
                positions,
                means,
                width=width,
                color=color,
                alpha=0.18,
                edgecolor=color,
                linewidth=0.85,
                label=label,
                zorder=1,
            )
            ax.errorbar(
                positions,
                means,
                yerr=errors,
                fmt="none",
                ecolor=color,
                elinewidth=1.0,
                capsize=2.5,
                capthick=0.9,
                zorder=5,
            )
            label_offset = 0.018 * (float(spec["ylim"][1]) - float(spec["ylim"][0]))
            for xpos, mean in zip(positions, means):
                text_artist = ax.text(
                    xpos,
                    mean + label_offset,
                    format(mean, str(spec["mean_format"])),
                    ha="center",
                    va="bottom",
                    fontsize=6.8,
                    fontweight="bold",
                    color=color,
                    zorder=7,
                )
                text_artist.set_path_effects([path_effects.withStroke(linewidth=1.7, foreground="white")])
                ax.hlines(mean, xpos - 0.105, xpos + 0.105, color=color, linewidth=1.5, zorder=6)

        span = float(spec["ylim"][1]) - float(spec["ylim"][0])
        for herders in [1, 2, 3]:
            p_value = float(p_lookup[(str(spec["metric"]), herders)]["p_holm"])
            add_p_bracket(
                ax,
                x[herders - 1] + offsets[0],
                x[herders - 1] + offsets[1],
                float(spec["bracket"]),
                "p < 0.001" if p_value < 0.001 else f"p = {p_value:.3f}",
                span,
            )
        ax.set_ylim(*spec["ylim"])
        ax.set_yticks(spec["yticks"])
        ax.set_xticks(x, ["1", "2", "3"])
        ax.set_xlabel("Number of Herders")
        ax.set_ylabel(str(spec["ylabel"]))
        ax.set_title(str(spec["title"]), y=1.14, pad=0)
        ax.legend(
            frameon=False,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.01),
            ncol=2,
            columnspacing=0.8,
            handlelength=1.5,
        )
        clean(ax)
        panel(ax, letter, x=-0.16, y=1.22)

    fig.subplots_adjust(left=0.085, right=0.995, bottom=0.19, top=0.72, wspace=0.28)
    save(fig, "fig07_assignment_head_coordination_ablation")
    pd.DataFrame(summary_rows).to_csv(DATA / "assignment_head_coordination_ablation_summary.csv", index=False)


def plot_two_module_ablations() -> None:
    source = OUT / "results" / "ablations_r50_h123" / "episode_results.csv"
    if not source.exists():
        return
    dynamic = pd.read_csv(source)
    specs = [
        {
            "variant": "classifier_roleonly",
            "metric": "steps",
            "scale": 1.0,
            "title": "Classifier-driven roles",
            "ylabel": "Episode length (steps)",
            "labels": ("Full model", "Random roles"),
            "ylim_scatter": (0.0, 1000.0),
            "yticks_scatter": [0, 200, 400, 600, 800, 1000],
            "bracket_scatter": 875.0,
            "ylim_bar": (0.0, 1000.0),
            "yticks_bar": [0, 200, 400, 600, 800, 1000],
            "bracket_bar": 875.0,
            "mean_format": ".0f",
        },
        {
            "variant": "head_all_visible",
            "metric": "switches",
            "scale": 1.0,
            "title": "Assignment head",
            "ylabel": "Team skill-mode switches",
            "labels": ("Learned assignment", "No selective assignment"),
            "ylim_scatter": (0.0, 30.0),
            "yticks_scatter": [0, 5, 10, 15, 20, 25, 30],
            "bracket_scatter": 27.0,
            "ylim_bar": (0.0, 7.5),
            "yticks_bar": [0, 1, 2, 3, 4, 5, 6, 7],
            "bracket_bar": 6.5,
            "mean_format": ".2f",
        },
    ]
    pair_keys = ["num_herders", "num_sheep", "num_outliers", "repeat_idx", "episode_seed"]
    tests = []
    for spec in specs:
        for herders in [1, 2, 3]:
            full = dynamic.loc[dynamic["variant"].eq("full") & dynamic["num_herders"].eq(herders)]
            other = dynamic.loc[
                dynamic["variant"].eq(spec["variant"]) & dynamic["num_herders"].eq(herders)
            ]
            paired = full[pair_keys + [str(spec["metric"])]].merge(
                other[pair_keys + [str(spec["metric"])]],
                on=pair_keys,
                suffixes=("_full", "_other"),
                validate="one_to_one",
            )
            difference = (
                paired[f"{spec['metric']}_other"].to_numpy(float)
                - paired[f"{spec['metric']}_full"].to_numpy(float)
            )
            p_value = (
                float(stats.wilcoxon(difference, alternative="two-sided").pvalue)
                if np.any(np.abs(difference) > 0)
                else 1.0
            )
            tests.append(
                {
                    "metric": str(spec["metric"]),
                    "num_herders": herders,
                    "p_value": p_value,
                }
            )
    ordered = sorted(range(len(tests)), key=lambda idx: tests[idx]["p_value"])
    previous = 0.0
    for rank, index in enumerate(ordered):
        adjusted = min(1.0, tests[index]["p_value"] * (len(tests) - rank))
        adjusted = max(previous, adjusted)
        tests[index]["p_holm"] = adjusted
        previous = adjusted
    p_lookup = {(row["metric"], row["num_herders"]): row for row in tests}

    def draw(with_points: bool, output_name: str) -> list[dict]:
        fig, axes = plt.subplots(1, 2, figsize=(7.05, 2.85))
        rng = np.random.default_rng(20260822)
        x = np.arange(3, dtype=float)
        width = 0.32
        offsets = (-0.18, 0.18)
        rows = []
        for ax, spec, letter in zip(axes, specs, "ab"):
            for variant_index, (variant, color, label) in enumerate(
                [("full", BLUE, spec["labels"][0]), (spec["variant"], ORANGE, spec["labels"][1])]
            ):
                means, errors = [], []
                for herders in [1, 2, 3]:
                    frame = dynamic.loc[
                        dynamic["variant"].eq(variant) & dynamic["num_herders"].eq(herders)
                    ].copy()
                    values = frame[str(spec["metric"])].to_numpy(float) * float(spec["scale"])
                    condition_values = (
                        frame.assign(value=frame[str(spec["metric"])] * float(spec["scale"]))
                        .groupby(["num_sheep", "num_outliers"], as_index=False)["value"]
                        .mean()["value"]
                        .to_numpy(float)
                    )
                    mean = float(np.mean(values))
                    _, error = mean_ci(condition_values)
                    means.append(mean)
                    errors.append(error)
                    xpos = x[herders - 1] + offsets[variant_index]
                    if with_points:
                        jitter = rng.uniform(-0.135, 0.135, len(values))
                        ax.scatter(
                            np.full(len(values), xpos) + jitter,
                            values,
                            s=4.2,
                            color=color,
                            alpha=0.19,
                            edgecolors="none",
                            linewidths=0,
                            rasterized=True,
                            zorder=3,
                        )
                    rows.append(
                        {
                            "figure": output_name,
                            "panel": letter,
                            "metric": str(spec["metric"]),
                            "num_herders": herders,
                            "variant": label,
                            "episodes": len(values),
                            "mean": mean,
                            "condition_block_ci95": error,
                            "paired_wilcoxon_two_sided_p_holm": p_lookup[(str(spec["metric"]), herders)]["p_holm"],
                        }
                    )
                positions = x + offsets[variant_index]
                ax.bar(
                    positions,
                    means,
                    width=width,
                    color=color,
                    alpha=0.20 if with_points else 0.84,
                    edgecolor=color if with_points else "none",
                    linewidth=0.85 if with_points else 0.0,
                    label=label,
                    zorder=1,
                )
                ax.errorbar(
                    positions,
                    means,
                    yerr=errors,
                    fmt="none",
                    ecolor=color if with_points else INK,
                    elinewidth=1.0,
                    capsize=2.5,
                    capthick=0.9,
                    zorder=5,
                )
                active_ylim = spec["ylim_scatter"] if with_points else spec["ylim_bar"]
                label_offset = 0.018 * (float(active_ylim[1]) - float(active_ylim[0]))
                for value_index, (xpos, mean) in enumerate(zip(positions, means)):
                    text_y = mean + label_offset
                    if not with_points:
                        text_y = mean + float(errors[value_index]) + label_offset
                    text_artist = ax.text(
                        xpos,
                        text_y,
                        format(mean, str(spec["mean_format"])),
                        ha="center",
                        va="bottom",
                        fontsize=6.8,
                        fontweight="bold",
                        color=color if with_points else INK,
                        zorder=7,
                    )
                    if with_points:
                        text_artist.set_path_effects([path_effects.withStroke(linewidth=1.7, foreground="white")])
                        ax.hlines(mean, xpos - 0.105, xpos + 0.105, color=color, linewidth=1.5, zorder=6)

            active_ylim = spec["ylim_scatter"] if with_points else spec["ylim_bar"]
            active_ticks = spec["yticks_scatter"] if with_points else spec["yticks_bar"]
            bracket_height = spec["bracket_scatter"] if with_points else spec["bracket_bar"]
            span = float(active_ylim[1]) - float(active_ylim[0])
            for herders in [1, 2, 3]:
                p_value = float(p_lookup[(str(spec["metric"]), herders)]["p_holm"])
                add_p_bracket(
                    ax,
                    x[herders - 1] + offsets[0],
                    x[herders - 1] + offsets[1],
                    float(bracket_height),
                    "p < 0.001" if p_value < 0.001 else f"p = {p_value:.3f}",
                    span,
                )
            if str(spec["metric"]) == "steps":
                ax.axhline(800, color=LIGHT_GRAY, linewidth=0.8, linestyle=(0, (3, 2)), zorder=0)
                ax.text(
                    2.48,
                    812,
                    "800-step evaluation limit",
                    ha="right",
                    va="bottom",
                    fontsize=6.6,
                    color=GRAY,
                )
            ax.set_ylim(*active_ylim)
            ax.set_yticks(active_ticks)
            ax.set_xticks(x, ["1", "2", "3"])
            ax.set_xlabel("Number of Herders")
            ax.set_ylabel(str(spec["ylabel"]))
            ax.set_title(str(spec["title"]), y=1.14, pad=0)
            ax.legend(
                frameon=False,
                loc="lower center",
                bbox_to_anchor=(0.5, 1.01),
                ncol=2,
                columnspacing=0.8,
                handlelength=1.5,
            )
            clean(ax)
            panel(ax, letter, x=-0.16, y=1.22)
        fig.subplots_adjust(left=0.085, right=0.995, bottom=0.19, top=0.72, wspace=0.28)
        save(fig, output_name)
        return rows

    rows = draw(True, "fig07_two_module_ablations_with_trials")
    rows.extend(draw(False, "fig07_two_module_ablations_means_only"))
    pd.DataFrame(rows).to_csv(DATA / "two_module_ablation_summary.csv", index=False)


def plot_seed_stability() -> None:
    frames = []
    names = ["seed_offset_0", "seed_offset_1000000", "seed_offset_2000000"]
    for index, name in enumerate(names, start=1):
        frame = pd.read_csv(OUT / "results" / "seed_stability" / name / "episode_results.csv")
        frame["seed_index"] = index
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    metrics = [
        ("success", "Success rate (%)", 100.0),
        ("success_within_500", "Completed within 500 steps (%)", 100.0),
        ("steps", "Episode length (steps)", 1.0),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.35))
    rng = np.random.default_rng(20260822)
    rows = []
    for ax, (metric, ylabel, scale), letter in zip(axes, metrics, "abc"):
        for seed_index in [1, 2, 3]:
            part = data.loc[data["seed_index"].eq(seed_index)]
            values = part.groupby(["num_herders", "num_sheep", "num_outliers"])[metric].mean().to_numpy(float) * scale
            mean, error = mean_ci(values)
            jitter = rng.uniform(-0.09, 0.09, len(values))
            ax.scatter(np.full(len(values), seed_index) + jitter, values, s=11, color=BLUE, alpha=0.30, linewidths=0)
            ax.errorbar(seed_index, mean, yerr=error, fmt="none", color=BLUE, capsize=2.5, lw=0.9, zorder=4)
            ax.hlines(mean, seed_index - 0.16, seed_index + 0.16, color=BLUE, lw=1.8, zorder=5)
            rows.append({"seed": seed_index, "metric": metric, "mean": mean, "ci95": error})
        ax.set_xticks([1, 2, 3], ["Seed 1", "Seed 2", "Seed 3"])
        ax.set_ylabel(ylabel)
        if metric in {"success", "success_within_500"}:
            ax.set_ylim(0, 101)
        clean(ax)
        panel(ax, letter, x=-0.17, y=1.13)
    fig.subplots_adjust(left=0.085, right=0.995, bottom=0.22, top=0.91, wspace=0.42)
    save(fig, "fig08_evaluation_seed_stability")
    pd.DataFrame(rows).to_csv(DATA / "seed_stability_summary.csv", index=False)


def pca2(features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    features = np.asarray(features, dtype=float)
    centered = features - features.mean(axis=0, keepdims=True)
    _, singular, vectors = np.linalg.svd(centered, full_matrices=False)
    projected = centered @ vectors[:2].T
    variance = singular * singular / max(len(centered) - 1, 1)
    return projected, variance[:2] / variance.sum()


def plot_classifier_selected_pca() -> None:
    raw = pd.read_csv(DATA / "pca_raw_real_windows.csv")
    latent = pd.read_csv(DATA / "pca_classifier_real_windows.csv")
    skills = pd.read_csv(DATA / "current_independent_skill_latent_features.csv")
    threshold = 0.5
    selected = skills.loc[
        ((skills["true_policy"].eq("drive")) & skills["p_collect"].lt(threshold))
        | ((skills["true_policy"].eq("collect")) & skills["p_collect"].ge(threshold))
    ].copy()
    keep = int(selected.groupby("true_policy").size().min())
    rng = np.random.default_rng(20260822)
    selected = pd.concat(
        [
            group.iloc[np.sort(rng.choice(len(group), size=keep, replace=False))]
            for _, group in selected.groupby("true_policy", sort=False)
        ],
        ignore_index=True,
    )
    zcols = [f"z{index}" for index in range(192)]
    xy, ratio = pca2(selected[zcols].to_numpy(float))
    selected["pca1"] = xy[:, 0]
    selected["pca2"] = xy[:, 1]
    selected.to_csv(DATA / "pca_classifier_selected_skill_segments.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.58))
    for behavior, color in [("drive", BLUE), ("collect", ORANGE)]:
        part = raw.loc[raw["label"].eq(behavior)]
        axes[0].scatter(part["pca1"], part["pca2"], s=9, color=color, alpha=0.50, linewidths=0, rasterized=True)
    axes[0].set_title("Before learning\nraw trajectory features", pad=4)
    axes[0].set_xlabel("PC1 (37.9%)")
    axes[0].set_ylabel("PC2 (14.2%)")
    for behavior, color in [("drive", BLUE), ("collect", ORANGE)]:
        part = latent.loc[latent["pred_label"].eq(behavior)]
        axes[1].scatter(part["pca1"], part["pca2"], s=9, color=color, alpha=0.50, linewidths=0, rasterized=True)
    wrong = latent["true_label"].ne(latent["pred_label"])
    axes[1].scatter(
        latent.loc[wrong, "pca1"], latent.loc[wrong, "pca2"], s=34,
        facecolors="none", edgecolors=RED, linewidths=0.9, zorder=4,
    )
    accuracy = float((~wrong).mean())
    axes[1].set_title(f"Classifier latent space\naccuracy = {accuracy * 100:.1f}%", pad=4)
    axes[1].set_xlabel("PC1 (56.9%)")
    axes[1].set_ylabel("PC2 (13.7%)")
    for behavior, color in [("drive", BLUE), ("collect", ORANGE)]:
        part = selected.loc[selected["true_policy"].eq(behavior)]
        axes[2].scatter(part["pca1"], part["pca2"], s=8, color=color, alpha=0.50, linewidths=0, rasterized=True)
    axes[2].set_title("Classifier-selected\ncurrent skill segments", pad=4)
    axes[2].set_xlabel(f"PC1 ({ratio[0] * 100:.1f}%)")
    axes[2].set_ylabel(f"PC2 ({ratio[1] * 100:.1f}%)")
    for ax, letter in zip(axes, "abc"):
        clean(ax)
        panel(ax, letter)
    handles = [
        Line2D([], [], marker="o", linestyle="none", markersize=4.6, markerfacecolor=BLUE, markeredgewidth=0, label="drive"),
        Line2D([], [], marker="o", linestyle="none", markersize=4.6, markerfacecolor=ORANGE, markeredgewidth=0, label="collect"),
        Line2D([], [], marker="o", linestyle="none", markersize=6.2, markerfacecolor="none", markeredgecolor=RED, label="mismatch"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.04), ncol=3, frameon=False, columnspacing=1.25)
    fig.subplots_adjust(left=0.075, right=0.995, bottom=0.20, top=0.76, wspace=0.34)
    save(fig, "fig09_classifier_selected_skill_pca")
    (OUT / "metadata" / "selected_skill_pca_manifest.json").write_text(
        json.dumps(
            {
                "selection_threshold": threshold,
                "points_per_behavior": keep,
                "classifier_accuracy": accuracy,
                "interpretation": "Classifier-selected visualization; not an unbiased evaluation of all rollout frames.",
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def regenerate_unchanged_evidence() -> None:
    path = OLD_FINAL / "scripts" / "make_final_paper_figures.py"
    spec = importlib.util.spec_from_file_location("old_paper_figures", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.OUT = OUT
    module.DATA = DATA
    module.FIG = FIG
    module.configure()
    module.plot_pca()
    plot_classifier_selected_pca()
    module.plot_real_classifier_evidence()
    module.plot_trajectory_grid()
    module.plot_behavior_phase_comparison()


def main() -> None:
    configure()
    plot_main_metric_curves()
    plot_generalization()
    plot_scale_extrapolation()
    plot_dynamics_profiles()
    plot_parameter_sensitivity()
    plot_robustness_violin()
    plot_ablations()
    plot_ablation_trial_steps()
    plot_assignment_coordination_metrics()
    plot_two_module_ablations()
    plot_seed_stability()
    regenerate_unchanged_evidence()
    manifest = {
        "figures": sorted(path.name for path in FIG.glob("*.png")),
        "font": str(FONT),
        "style": "blue-green paper plot; Arial; no background grid",
        "classifier_decision_threshold": 0.5,
        "selected_skill_pca_note": (
            "The supplementary selected-segment panel is a visualization, not an "
            "unbiased skill-distribution test."
        ),
    }
    (OUT / "metadata" / "figure_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
