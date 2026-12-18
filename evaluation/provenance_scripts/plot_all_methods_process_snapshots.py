#!/usr/bin/env python3
"""Plot matched process snapshots for all five methods in one paper figure."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch
import numpy as np
import pandas as pd


PKG = Path(__file__).resolve().parents[2]
CASE_DIR = PKG / "evaluation" / "case_study" / "selected_H2_S30_O3_seed15762525"
STYLE_DIR = PKG / "scripts" / "paper_plot_style"
sys.path.insert(0, str(STYLE_DIR))

from paper_style import (  # noqa: E402
    BLUE,
    BLUE_MUTED,
    GRAY,
    GRAY_LIGHT,
    INK,
    ORANGE,
    ORANGE_MUTED,
    RED,
    add_gradient_trajectory,
    clean_axes,
    configure as configure_style,
    save_publication_figure,
)


METHODS = [
    ("classifier_topk_target_policy", "Ours"),
    ("hpg_shepherding_policy", "HPG"),
    ("outmost_push_rule", "Outmost Push"),
    ("single_mixed_policy", "Single Mixed PPO"),
    ("strombom_rule", "Strombom Rule"),
]
DISPLAY_STEPS = [0, 140, 284, 400, 600, 1000]

SHEEP = BLUE_MUTED
SHEEP_TRAJECTORY = GRAY_LIGHT
CORE_TRAJECTORY = GRAY
DRIVE = BLUE
COLLECT = ORANGE
BASELINE = RED
GOAL_FILL = "#F7E4D2"
GOAL_EDGE = ORANGE_MUTED


def configure() -> None:
    configure_style(font_size=7.6)


def raw_gradient(
    ax: plt.Axes,
    points: np.ndarray,
    color: str,
    linewidth: float,
    zorder: int,
    early_white: float,
) -> None:
    add_gradient_trajectory(ax, points, color, linewidth=linewidth, early_white=early_white, zorder=zorder)


def role_gradient(ax: plt.Axes, history: pd.DataFrame) -> None:
    history = history.sort_values("step")
    points = history[["x", "y"]].to_numpy(float)
    if len(points) < 2:
        return
    segments = np.stack([points[:-1], points[1:]], axis=1)
    progress = np.linspace(0.0, 1.0, len(segments))
    skills = history["skill"].to_numpy(int)[:-1]
    colors = np.empty((len(segments), 4), dtype=float)
    for skill in np.unique(skills):
        mask = skills == skill
        color = COLLECT if int(skill) > 0 else DRIVE
        from paper_style import blend_color

        colors[mask] = blend_color(color, progress[mask], early_white=0.88)
    ax.add_collection(
        LineCollection(
            segments,
            colors=colors,
            linewidths=0.82,
            capstyle="butt",
            joinstyle="miter",
            zorder=3,
        )
    )


def style_axis(ax: plt.Axes, xlim: tuple[float, float], ylim: tuple[float, float]) -> None:
    clean_axes(ax, equal=True)
    ax.tick_params(bottom=False, left=False, labelbottom=False, labelleft=False)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.55)
        spine.set_color(INK)


def nearest_step(frame: pd.DataFrame, requested: int) -> int:
    steps = frame["step"].drop_duplicates().to_numpy(int)
    return int(steps[np.argmin(np.abs(steps - requested))])


def plot_grid() -> None:
    traces = pd.read_csv(CASE_DIR / "trajectory_points.csv")
    summary = pd.read_csv(CASE_DIR / "case_study_summary.csv").set_index("method")

    all_points = traces[["x", "y"]].to_numpy(float)
    lo = np.nanmin(all_points, axis=0)
    hi = np.nanmax(all_points, axis=0)
    span = float(np.max(hi - lo))
    margin = max(0.8, 0.045 * span)
    xlim = (float(lo[0] - margin), float(hi[0] + margin))
    ylim = (float(lo[1] - margin), float(hi[1] + margin))

    fig, axes = plt.subplots(5, len(DISPLAY_STEPS), figsize=(10.2, 6.0), constrained_layout=False)
    schedule_rows: list[dict[str, object]] = []

    for row, (method, label) in enumerate(METHODS):
        method_trace = traces.loc[traces["method"].eq(method)].copy()
        result = summary.loc[method]
        total_steps = int(result["steps"])
        goal = (float(result["goal_x"]), float(result["goal_y"]))
        goal_radius = float(result["goal_radius"])

        for col, requested_step in enumerate(DISPLAY_STEPS):
            ax = axes[row, col]
            step = nearest_step(method_trace, int(requested_step))
            frame = method_trace.loc[method_trace["step"].eq(step)]
            history = method_trace.loc[method_trace["step"].le(step)]
            sheep = frame.loc[frame["entity"].eq("sheep")]
            herders = frame.loc[frame["entity"].eq("herder")].sort_values("entity_id")

            ax.add_patch(
                Circle(
                    goal,
                    goal_radius,
                    facecolor=GOAL_FILL,
                    edgecolor=GOAL_EDGE,
                    linewidth=0.45,
                    alpha=0.54,
                    zorder=0,
                )
            )
            for _, sheep_history in history.loc[history["entity"].eq("sheep")].groupby("entity_id", sort=True):
                raw_gradient(
                    ax,
                    sheep_history.sort_values("step")[["x", "y"]].to_numpy(),
                    SHEEP_TRAJECTORY,
                    linewidth=0.22,
                    zorder=1,
                    early_white=0.95,
                )
            core = history.loc[history["entity"].eq("core")].sort_values("step")
            raw_gradient(
                ax,
                core[["x", "y"]].to_numpy(),
                CORE_TRAJECTORY,
                linewidth=0.42,
                zorder=2,
                early_white=0.90,
            )

            current_roles: list[str] = []
            for herder_id, herder_history in history.loc[history["entity"].eq("herder")].groupby("entity_id", sort=True):
                if method == "classifier_topk_target_policy":
                    role_gradient(ax, herder_history)
                else:
                    raw_gradient(
                        ax,
                        herder_history.sort_values("step")[["x", "y"]].to_numpy(),
                        BASELINE,
                        linewidth=0.82,
                        zorder=3,
                        early_white=0.88,
                    )

            ax.scatter(
                sheep["x"],
                sheep["y"],
                s=3.8,
                color=SHEEP,
                edgecolors="none",
                linewidths=0,
                alpha=0.96,
                zorder=4,
            )
            for _, herder in herders.iterrows():
                skill = int(herder["skill"])
                role = "Collect" if skill > 0 else "Drive"
                current_roles.append(role)
                color = (COLLECT if role == "Collect" else DRIVE) if method == "classifier_topk_target_policy" else BASELINE
                ax.scatter(
                    [herder["x"]],
                    [herder["y"]],
                    s=8.0,
                    color=color,
                    edgecolors="none",
                    linewidths=0,
                    zorder=5,
                )

            if row == 0:
                role_text = " + ".join(current_roles)
                ax.set_title(
                    f"Step {requested_step}\n{role_text}" if role_text else f"Step {requested_step}",
                    pad=2.5,
                    color=INK,
                )
            style_axis(ax, xlim, ylim)
            if col == len(DISPLAY_STEPS) - 1:
                outcome_color = "#2F855A" if bool(result["success"]) else RED
                for spine in ax.spines.values():
                    spine.set_color(outcome_color)
                    spine.set_linewidth(1.0)
            schedule_rows.append(
                {
                    "method": label,
                    "requested_step": int(requested_step),
                    "step": step,
                    "roles": "+".join(current_roles) if method == "classifier_topk_target_policy" else "",
                    "success": bool(result["success"]),
                    "total_steps": total_steps,
                }
            )

    fig.subplots_adjust(left=0.105, right=0.995, bottom=0.105, top=0.915, hspace=0.20, wspace=0.06)
    for row, (method, label) in enumerate(METHODS):
        result = summary.loc[method]
        outcome = "success" if bool(result["success"]) else "not completed"
        bbox = axes[row, 0].get_position()
        fig.text(
            0.012,
            (bbox.y0 + bbox.y1) / 2.0,
            f"{label}\n{outcome}\n{int(result['steps'])} steps",
            ha="left",
            va="center",
            color=DRIVE if method == "classifier_topk_target_policy" else INK,
            fontsize=6.8,
            linespacing=1.22,
        )

    legend = [
        Line2D([], [], color=SHEEP_TRAJECTORY, lw=0.7, marker="o", markersize=2.4, markerfacecolor=SHEEP, markeredgewidth=0, label=r"Sheep: early $\rightarrow$ late"),
        Line2D([], [], color=CORE_TRAJECTORY, lw=0.85, label="Flock center"),
        Line2D([], [], color=DRIVE, lw=1.0, marker="o", markersize=2.6, markeredgewidth=0, label="Ours: Drive"),
        Line2D([], [], color=COLLECT, lw=1.0, marker="o", markersize=2.6, markeredgewidth=0, label="Ours: Collect"),
        Line2D([], [], color=BASELINE, lw=1.0, marker="o", markersize=2.6, markeredgewidth=0, label="Other methods: Herder"),
        Patch(facecolor=GOAL_FILL, edgecolor=GOAL_EDGE, label="Goal region"),
    ]
    fig.legend(
        handles=legend,
        loc="lower center",
        bbox_to_anchor=(0.56, 0.012),
        ncol=6,
        frameon=False,
        handlelength=1.55,
        handletextpad=0.38,
        columnspacing=0.72,
    )

    output_base = CASE_DIR / "figures" / "fig12_all_methods_process_snapshots_600step"
    save_publication_figure(fig, output_base, formats=("png",))
    plt.close(fig)
    pd.DataFrame(schedule_rows).to_csv(CASE_DIR / "all_methods_snapshot_schedule.csv", index=False)
    print(f"Wrote {output_base}.[png|pdf]")


def main() -> None:
    configure()
    plot_grid()


if __name__ == "__main__":
    main()
