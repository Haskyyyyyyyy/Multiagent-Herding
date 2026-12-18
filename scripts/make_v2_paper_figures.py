#!/usr/bin/env python3
"""Create paper-style figures for the locked 2.0 package."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


PKG = Path(__file__).resolve().parents[1]
RELEASE = PKG
LEGACY = PKG / "evaluation"
OLD_RESULTS = PKG / "evaluation" / "additional_data"
DATA = PKG / "evaluation" / "data"
FIG = PKG / "evaluation" / "figures"
SKILL_STYLE = PKG / "scripts" / "paper_plot_style"
sys.path.insert(0, str(SKILL_STYLE))
from paper_style import (  # noqa: E402
    BLUE,
    BLUE_MUTED,
    ORANGE,
    ORANGE_MUTED,
    GRAY,
    INK,
    METHOD_LABELS,
    METHOD_ORDER,
    METHOD_STYLE,
    clean_axes,
    configure as configure_style,
    legend_handles,
    panel_label,
    save_publication_figure,
)


ORDER = list(METHOD_ORDER)
LABELS = METHOD_LABELS
STYLE = METHOD_STYLE
RAW_TO_KEY = {
    "classifier_topk_target_policy": "ours",
    "hpg_shepherding_policy": "hpg",
    "outmost_push_rule": "outmost",
    "single_mixed_policy": "single_mixed",
    "strombom_rule": "strombom",
}


def configure() -> None:
    configure_style(font_size=8.0)


def clean(ax: plt.Axes) -> None:
    clean_axes(ax)


def panel(ax: plt.Axes, letter: str, x: float = 0.0, y: float = 1.08) -> None:
    panel_label(ax, letter, x=x, y=y)


def save(fig: plt.Figure, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    save_publication_figure(fig, FIG / name, formats=("png", "svg"))
    plt.close(fig)


def mean_ci(values: pd.Series | np.ndarray) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan"), float("nan")
    if arr.size == 1:
        return float(arr.mean()), 0.0
    return float(arr.mean()), float(1.96 * arr.std(ddof=1) / np.sqrt(arr.size))


def condition_summary(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.groupby(["method_key", "num_herders", "num_sheep", "num_outliers"], as_index=False).agg(
        success_rate=("success", "mean"),
        success_within_500_rate=("success_within_500", "mean"),
        mean_steps=("steps", "mean"),
        mean_final_outliers=("final_outlier_count", "mean"),
        mean_final_radius=("final_max_radius", "mean"),
        mean_final_goal_dist=("final_goal_dist", "mean"),
    )


def build_main_data() -> pd.DataFrame:
    main = PKG / "evaluation" / "results" / "main_ours_outmost_r50_groups_seed99150" / "episode_results.csv"
    if not main.exists():
        raise FileNotFoundError(f"missing main v2 result: {main}")
    v2 = pd.read_csv(main)
    v2["method_key"] = v2["method"].map(RAW_TO_KEY)
    legacy = pd.read_csv(PKG / "evaluation/data/all_baseline_episode_results_r50.csv")
    baselines = legacy.loc[legacy["method_key"].isin(["hpg", "single_mixed", "strombom"])].copy()
    combined = pd.concat(
        [
            v2.loc[v2["method_key"].isin(["ours", "outmost"])],
            baselines,
        ],
        ignore_index=True,
        sort=False,
    )
    if "success_within_500" not in combined.columns:
        combined["success_within_500"] = combined["success"].astype(bool) & combined["steps"].le(500)
    DATA.mkdir(parents=True, exist_ok=True)
    combined.to_csv(DATA / "all_baseline_episode_results_r50.csv", index=False)
    summary = condition_summary(combined)
    summary.to_csv(DATA / "all_baseline_condition_summary_r50.csv", index=False)
    overall = combined.groupby("method_key", as_index=False).agg(
        episodes=("success", "size"),
        success_rate=("success", "mean"),
        success_within_500_rate=("success_within_500", "mean"),
        mean_steps=("steps", "mean"),
        mean_final_outliers=("final_outlier_count", "mean"),
        mean_final_radius=("final_max_radius", "mean"),
        mean_final_goal_dist=("final_goal_dist", "mean"),
    )
    overall.to_csv(DATA / "all_baseline_overall_summary_r50.csv", index=False)
    return summary


def plot_main_curves(cells: pd.DataFrame) -> None:
    panels = [
        ("num_sheep", [10, 20, 30, 40, 50], "Flock size", "success_rate", "Success rate (%)", 100.0),
        ("num_sheep", [10, 20, 30, 40, 50], "Flock size", "success_within_500_rate", "Success within 500 steps (%)", 100.0),
        ("num_sheep", [10, 20, 30, 40, 50], "Flock size", "mean_steps", "Episode length (steps)", 1.0),
        ("num_sheep", [10, 20, 30, 40, 50], "Flock size", "mean_final_outliers", "Residual outliers", 1.0),
        ("num_sheep", [10, 20, 30, 40, 50], "Flock size", "mean_final_radius", "Final flock radius", 1.0),
        ("num_sheep", [10, 20, 30, 40, 50], "Flock size", "mean_final_goal_dist", "Final goal distance", 1.0),
        ("num_outliers", [0, 1, 2, 3], "Initial outlier groups", "success_rate", "Success rate (%)", 100.0),
        ("num_herders", [1, 2, 3], "Number of Herders", "success_rate", "Success rate (%)", 100.0),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(7.25, 4.55))
    rows: list[dict[str, object]] = []
    for ax, (factor, x_values, xlabel, metric, ylabel, scale), letter in zip(axes.flat, panels, "abcdefgh"):
        for method in ORDER:
            part = cells.loc[cells["method_key"].eq(method)]
            means, errors = [], []
            for level in x_values:
                mean, err = mean_ci(part.loc[part[factor].eq(level), metric])
                means.append(mean * scale)
                errors.append(err * scale)
                rows.append({"method": method, "metric": metric, "factor": factor, "level": level, "mean": mean * scale, "ci95": err * scale})
            color, linestyle = STYLE[method]
            ax.plot(x_values, means, color=color, linestyle=linestyle, linewidth=1.75 if method == "ours" else 1.25, zorder=5 if method == "ours" else 3)
            ax.fill_between(x_values, np.asarray(means) - np.asarray(errors), np.asarray(means) + np.asarray(errors), color=color, alpha=0.11, linewidth=0)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x_values)
        if metric in {"success_rate", "success_within_500_rate"}:
            ax.set_ylim(0, 101)
        clean(ax)
        panel(ax, letter)
    fig.legend(handles=legend_handles(), loc="upper center", bbox_to_anchor=(0.5, 1.015), ncol=5, frameon=False, columnspacing=0.8)
    fig.subplots_adjust(left=0.075, right=0.995, bottom=0.13, top=0.88, hspace=0.55, wspace=0.48)
    pd.DataFrame(rows).to_csv(DATA / "main_metric_curves.csv", index=False)
    save(fig, "fig01_main_performance_curves_v2")


def plot_generalization(cells: pd.DataFrame) -> None:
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
                mean, err = mean_ci(part.loc[part[factor].eq(level), "success_rate"])
                means.append(100.0 * mean)
                errors.append(100.0 * err)
            color, linestyle = STYLE[method]
            ax.plot(levels, means, color=color, linestyle=linestyle, linewidth=1.65 if method == "ours" else 1.2)
            ax.fill_between(levels, np.asarray(means) - np.asarray(errors), np.asarray(means) + np.asarray(errors), color=color, alpha=0.10, linewidth=0)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Success rate (%)")
        ax.set_xticks(levels)
        ax.set_ylim(0, 101)
        clean(ax)
        panel(ax, letter, y=1.10)
    handles = [Line2D([], [], color=STYLE[k][0], linestyle=STYLE[k][1], linewidth=1.6, label=LABELS[k]) for k in ORDER]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=5, frameon=False, columnspacing=1.05)
    fig.subplots_adjust(left=0.075, right=0.995, bottom=0.22, top=0.76, wspace=0.35)
    save(fig, "fig02_generalization_hso_v2")


def build_ablation_data() -> pd.DataFrame | None:
    names = {
        "full": "Full",
        "classifier_random_p05_committed": "No classifier\nrandom p=0.5",
        "assignment_head_removed_all_visible": "No assignment\nhead",
        "classifier_only_no_target_head": "Classifier only\nno target head",
    }
    frames = []
    for key, label in names.items():
        path = PKG / "evaluation" / "results" / f"ablation_{key}_r50_groups_seed99150" / "episode_results.csv"
        if not path.exists():
            continue
        frame = pd.read_csv(path)
        frame["variant_key"] = key
        frame["variant_label"] = label
        frames.append(frame)
    if not frames:
        return None
    data = pd.concat(frames, ignore_index=True, sort=False)
    if "success_within_500" not in data.columns:
        data["success_within_500"] = data["success"].astype(bool) & data["steps"].le(500)
    data.to_csv(DATA / "ablation_episode_results_r50.csv", index=False)
    summary = data.groupby("variant_key", as_index=False).agg(
        variant_label=("variant_label", "first"),
        episodes=("success", "size"),
        success_rate=("success", "mean"),
        success_within_500_rate=("success_within_500", "mean"),
        mean_steps=("steps", "mean"),
        mean_final_outliers=("final_outlier_count", "mean"),
    )
    summary.to_csv(DATA / "ablation_overall_summary_r50.csv", index=False)
    return summary


def plot_ablation(summary: pd.DataFrame | None) -> None:
    if summary is None or summary.empty:
        return
    order = ["full", "classifier_random_p05_committed", "assignment_head_removed_all_visible", "classifier_only_no_target_head"]
    summary = summary.set_index("variant_key").loc[[x for x in order if x in set(summary["variant_key"])]].reset_index()
    x = np.arange(len(summary))
    vals = 100.0 * summary["success_rate"].to_numpy(float)
    colors = [BLUE, ORANGE, BLUE_MUTED, GRAY][: len(summary)]
    fig, ax = plt.subplots(figsize=(4.4, 2.55))
    ax.bar(x, vals, width=0.62, color=colors, alpha=0.88, edgecolor="none")
    ax.set_xticks(x)
    ax.set_xticklabels(summary["variant_label"].tolist())
    ax.set_ylabel("Success rate (%)")
    ax.set_ylim(0, 101)
    clean(ax)
    for i, v in enumerate(vals):
        ax.text(i, v + 2.0, f"{v:.1f}", ha="center", va="bottom", fontsize=7.2, color=INK)
    if "full" in set(summary["variant_key"]) and "classifier_random_p05_committed" in set(summary["variant_key"]):
        full = float(summary.loc[summary["variant_key"].eq("full"), "success_rate"].iloc[0])
        abl = float(summary.loc[summary["variant_key"].eq("classifier_random_p05_committed"), "success_rate"].iloc[0])
        ax.set_title(f"Classifier contribution: +{100.0 * (full - abl):.1f} pp", pad=4)
    fig.subplots_adjust(left=0.16, right=0.98, bottom=0.27, top=0.86)
    save(fig, "fig07_v2_module_ablation")


def load_extra_ours(rel: str) -> pd.DataFrame | None:
    path = PKG / "evaluation" / "results" / rel / "episode_results.csv"
    if not path.exists():
        return None
    frame = pd.read_csv(path)
    frame["method_key"] = "ours"
    if "success_within_500" not in frame.columns:
        frame["success_within_500"] = frame["success"].astype(bool) & frame["steps"].le(500)
    return frame


def plot_scale_extrapolation() -> None:
    ours = load_extra_ours("scale_extrapolation")
    if ours is None:
        return
    old_path = OLD_RESULTS / "scale_extrapolation_baselines_episode_results.csv"
    if not old_path.exists():
        return
    old = pd.read_csv(old_path)
    old = old.loc[old["method"].isin(RAW_TO_KEY)].copy()
    old["method_key"] = old["method"].map(RAW_TO_KEY)
    old = old.loc[old["method_key"].ne("ours")]
    if "success_within_500" not in old.columns:
        old["success_within_500"] = old["success"].astype(bool) & old["steps"].le(500)
    data = condition_summary(pd.concat([ours, old], ignore_index=True, sort=False))
    fig, axes = plt.subplots(1, 3, figsize=(7.25, 2.35), sharey=True)
    for ax, herders, letter in zip(axes, [1, 2, 3], "abc"):
        for method in ORDER:
            part = data.loc[data["method_key"].eq(method) & data["num_herders"].eq(herders)]
            if part.empty:
                continue
            means, errors = [], []
            for sheep in [60, 80, 100]:
                mean, err = mean_ci(part.loc[part["num_sheep"].eq(sheep), "success_rate"])
                means.append(100.0 * mean)
                errors.append(100.0 * err)
            color, linestyle = STYLE[method]
            ax.plot([60, 80, 100], means, color=color, linestyle=linestyle, linewidth=1.65 if method == "ours" else 1.2)
            ax.fill_between([60, 80, 100], np.asarray(means) - np.asarray(errors), np.asarray(means) + np.asarray(errors), color=color, alpha=0.10, linewidth=0)
        ax.set_title(f"{herders} Herder" if herders == 1 else f"{herders} Herders", pad=4)
        ax.set_xlabel("Flock size")
        ax.set_xticks([60, 80, 100])
        ax.set_ylim(0, 101)
        clean(ax)
        panel(ax, letter, y=1.10)
    axes[0].set_ylabel("Success rate (%)")
    handles = [Line2D([], [], color=STYLE[k][0], linestyle=STYLE[k][1], linewidth=1.6, label=LABELS[k]) for k in ORDER]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.10), ncol=5, frameon=False, columnspacing=1.0)
    fig.subplots_adjust(left=0.075, right=0.995, bottom=0.22, top=0.72, wspace=0.20)
    save(fig, "fig03_scale_extrapolation_v2")


def plot_dynamics_and_parameter() -> None:
    profile_names = ["current", "mild_jitter", "pressure_sensitive", "jitter_pressure"]
    profile_rows = []
    for name in profile_names:
        frame = load_extra_ours(f"dynamics_profiles/{name}")
        if frame is not None:
            profile_rows.append({"name": name.replace("_", " "), "success_rate": float(frame["success"].mean())})
    if profile_rows:
        df = pd.DataFrame(profile_rows)
        df.to_csv(DATA / "dynamics_profile_summary_v2.csv", index=False)
        fig, ax = plt.subplots(figsize=(3.3, 2.25))
        x = np.arange(len(df))
        ax.bar(x, 100.0 * df["success_rate"].to_numpy(float), color=BLUE, alpha=0.86, edgecolor="none")
        ax.set_xticks(x)
        ax.set_xticklabels(df["name"].tolist(), rotation=20, ha="right")
        ax.set_ylabel("Success rate (%)")
        ax.set_ylim(0, 101)
        clean(ax)
        fig.subplots_adjust(left=0.17, right=0.98, bottom=0.32, top=0.96)
        save(fig, "fig04_dynamics_profiles_v2")

    perturb_rows = []
    for path in sorted((PKG / "evaluation" / "results" / "parameter_perturbations").glob("*/episode_results.csv")):
        frame = pd.read_csv(path)
        perturb_rows.append({"name": path.parent.name.replace("_", " "), "success_rate": float(frame["success"].mean())})
    if perturb_rows:
        df = pd.DataFrame(perturb_rows)
        df.to_csv(DATA / "parameter_perturbation_summary_v2.csv", index=False)
        fig, ax = plt.subplots(figsize=(4.8, 2.35))
        x = np.arange(len(df))
        ax.bar(x, 100.0 * df["success_rate"].to_numpy(float), color=ORANGE_MUTED, alpha=0.84, edgecolor="none")
        ax.axhline(100.0 * float(df["success_rate"].mean()), color=INK, linestyle=":", linewidth=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels(df["name"].tolist(), rotation=28, ha="right")
        ax.set_ylabel("Success rate (%)")
        ax.set_ylim(0, 101)
        clean(ax)
        fig.subplots_adjust(left=0.12, right=0.99, bottom=0.38, top=0.96)
        save(fig, "fig05_parameter_sensitivity_v2")


def plot_seed_stability() -> None:
    rows = []
    for path in sorted((PKG / "evaluation" / "results" / "seed_stability").glob("seed_offset_*/episode_results.csv")):
        frame = pd.read_csv(path)
        rows.append({"seed_offset": path.parent.name.replace("seed_offset_", ""), "success_rate": float(frame["success"].mean())})
    if not rows:
        return
    df = pd.DataFrame(rows)
    df.to_csv(DATA / "seed_stability_summary_v2.csv", index=False)
    fig, ax = plt.subplots(figsize=(3.0, 2.2))
    x = np.arange(len(df))
    ax.plot(x, 100.0 * df["success_rate"].to_numpy(float), color=BLUE, marker="o", linewidth=1.6)
    ax.set_xticks(x)
    ax.set_xticklabels(df["seed_offset"].tolist())
    ax.set_xlabel("Seed offset")
    ax.set_ylabel("Success rate (%)")
    ax.set_ylim(0, 101)
    clean(ax)
    fig.subplots_adjust(left=0.18, right=0.98, bottom=0.24, top=0.96)
    save(fig, "fig08_seed_stability_v2")


def copy_static_assets() -> None:
    """Copy model-independent/current-skill evidence figures into the v2 package."""
    import shutil

    source_fig = RELEASE / "evaluation" / "figures"
    source_data = RELEASE / "evaluation" / "data"
    for pattern in [
        "fig04_classifier_pca_current_skills.*",
        "fig05_real_classifier_evidence.*",
        "fig06_real_and_current_skill_trajectories.*",
        "fig07_behavior_phase_comparison_current_skills.*",
        "fig09_classifier_selected_skill_pca.*",
        "bc_cf_comparison_training_curves_drive.*",
        "bc_cf_comparison_training_curves_collect.*",
    ]:
        for src in source_fig.glob(pattern):
            target = FIG / src.name
            if src.resolve() != target.resolve():
                shutil.copy2(src, target)
    for folder in ["accepted_skill_training_20260827", "skill_ablation_speed_20260827", "stage_matched_bc_cf_20260827"]:
        src_dir = source_fig / folder
        if src_dir.exists():
            dst_dir = FIG / folder
            dst_dir.mkdir(parents=True, exist_ok=True)
            for src in src_dir.glob("*"):
                if src.is_file():
                    target = dst_dir / src.name
                    if src.resolve() != target.resolve():
                        shutil.copy2(src, target)
    for pattern in [
        "pca_*.csv",
        "real_classifier_*.csv",
        "current_independent_skill_latent_features.csv",
        "pca_classifier_selected_skill_segments.csv",
    ]:
        for src in source_data.glob(pattern):
            target = DATA / src.name
            if src.resolve() != target.resolve():
                shutil.copy2(src, target)


def plot_diagnostics(output: Path) -> None:
    """Rebuild per-run plots from the archived episodes without running a policy."""
    sys.path.insert(0, str(PKG / "src"))
    from herding_classifier_router_eval import save_pairwise_comparison, save_plots

    results = PKG / "evaluation" / "results"
    # Aggregated tables without a pairwise comparison combine different runs.
    for table in sorted(results.rglob("pairwise_win_rate.csv")):
        relative = table.parent.relative_to(results)
        folder = output / relative
        folder.mkdir(parents=True, exist_ok=True)
        episodes = pd.read_csv(table.with_name("episode_results.csv"))
        save_pairwise_comparison(episodes, str(folder))
        save_plots(episodes, str(folder))
        print(f"Plotted {relative}", flush=True)


def main() -> None:
    global DATA, FIG
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PKG / "runs" / "v2_figures",
                        help="Directory for generated tables and figures")
    parser.add_argument("--diagnostics", action="store_true",
                        help="Regenerate diagnostic plots from per-run episode tables")
    args = parser.parse_args()
    output = args.output.resolve()
    if args.diagnostics:
        plot_diagnostics(output / "diagnostics")
        return
    DATA, FIG = output / "data", output / "figures"
    configure()
    DATA.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    copy_static_assets()
    cells = build_main_data()
    plot_main_curves(cells)
    plot_generalization(cells)
    plot_ablation(build_ablation_data())
    plot_scale_extrapolation()
    plot_dynamics_and_parameter()
    plot_seed_stability()


if __name__ == "__main__":
    main()
