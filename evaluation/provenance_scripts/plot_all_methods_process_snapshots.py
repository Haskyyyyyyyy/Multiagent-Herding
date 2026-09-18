#!/usr/bin/env python3
"""Plot matched process snapshots for all five methods in one paper figure."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch
import numpy as np
import pandas as pd


LAB = Path(__file__).resolve().parents[3]
CASE_DIR = (
    LAB
    / "experiments"
    / "paper_final_new_head_8.22"
    / "case_study_dynamic_division"
    / "selected_H2_S30_O3_seed15762525"
)
SKILL = Path("/home/im3group/.codex/skills/blue-green-plot/scripts")
FONT = Path("/home/im3group/.local/share/fonts/Arial.ttf")
sys.path.insert(0, str(SKILL))

from plot_config import PlotConfig, apply_axis_style, save_figure, setup_matplotlib  # noqa: E402


METHODS = [
    ("classifier_topk_target_policy", "Ours"),
    ("hpg_shepherding_policy", "HPG"),
    ("outmost_push_rule", "Outmost Push"),
    ("single_mixed_policy", "Single Mixed PPO"),
    ("strombom_rule", "Strombom Rule"),
]
PHASES = [0.20, 0.40, 0.60, 0.90, 1.00]

SHEEP = "#7999C8"
SHEEP_TRAJECTORY = "#82919C"
CORE_TRAJECTORY = "#53616D"
DRIVE = "#27699F"
COLLECT = "#D66F1E"
BASELINE = "#9B3A36"
GOAL_FILL = "#F8D7CD"
GOAL_EDGE = "#EDB9AC"
INK = "#20262D"


def configure() -> None:
    if not FONT.exists():
        raise FileNotFoundError(f"Arial font is required at {FONT}")
    font_manager.fontManager.addfont(str(FONT))
    setup_matplotlib()
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial"],
            "font.size": 7.0,
            "axes.titlesize": 7.2,
            "axes.titleweight": "normal",
            "legend.fontsize": 6.2,
            "axes.linewidth": 0.55,
            "axes.edgecolor": INK,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    PlotConfig.OUTPUT_DPI = 600


def blend(color: str, progress: np.ndarray, early_white: float) -> np.ndarray:
    base = np.asarray(to_rgba(color), dtype=float)
    white = np.ones(4, dtype=float)
    start = early_white * white + (1.0 - early_white) * base
    return start[None, :] + progress[:, None] * (base - start)[None, :]


def raw_gradient(
    ax: plt.Axes,
    points: np.ndarray,
    color: str,
    linewidth: float,
    zorder: int,
    early_white: float,
) -> None:
    points = np.asarray(points, dtype=float)
    points = points[np.isfinite(points).all(axis=1)]
    if len(points) < 2:
        return
    segments = np.stack([points[:-1], points[1:]], axis=1)
    progress = np.linspace(0.0, 1.0, len(segments))
    ax.add_collection(
        LineCollection(
            segments,
            colors=blend(color, progress, early_white),
            linewidths=linewidth,
            capstyle="butt",
            joinstyle="miter",
            zorder=zorder,
        )
    )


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
        colors[mask] = blend(color, progress[mask], early_white=0.88)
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
    apply_axis_style(ax)
    ax.grid(False)
    ax.tick_params(bottom=False, left=False, labelbottom=False, labelleft=False)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal", adjustable="box")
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

    fig, axes = plt.subplots(5, 5, figsize=(7.2, 6.35), constrained_layout=False)
    schedule_rows: list[dict[str, object]] = []

    for row, (method, label) in enumerate(METHODS):
        method_trace = traces.loc[traces["method"].eq(method)].copy()
        result = summary.loc[method]
        total_steps = int(result["steps"])
        goal = (float(result["goal_x"]), float(result["goal_y"]))
        goal_radius = float(result["goal_radius"])

        for col, phase in enumerate(PHASES):
            ax = axes[row, col]
            step = nearest_step(method_trace, int(round(total_steps * phase)))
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
                ax.set_title(f"{int(round(phase * 100))}%\n{role_text}", pad=2.5, color=INK)
            style_axis(ax, xlim, ylim)
            schedule_rows.append(
                {
                    "method": label,
                    "phase_percent": int(round(phase * 100)),
                    "step": step,
                    "roles": "+".join(current_roles) if method == "classifier_topk_target_policy" else "",
                    "success": bool(result["success"]),
                    "total_steps": total_steps,
                }
            )

    fig.subplots_adjust(left=0.135, right=0.995, bottom=0.095, top=0.925, hspace=0.12, wspace=0.08)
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

    output_base = CASE_DIR / "figures" / "fig12_all_methods_process_snapshots"
    save_figure(fig, str(output_base), formats=("png", "svg"))
    fig.savefig(output_base.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    pd.DataFrame(schedule_rows).to_csv(CASE_DIR / "all_methods_snapshot_schedule.csv", index=False)
    print(f"Wrote {output_base}.[png|svg|pdf]")


def main() -> None:
    configure()
    plot_grid()


if __name__ == "__main__":
    main()
