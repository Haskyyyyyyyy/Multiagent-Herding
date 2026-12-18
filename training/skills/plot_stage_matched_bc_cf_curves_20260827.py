#!/usr/bin/env python3
"""Plot stage-matched BC / reward-profile training success curves.

This script is intentionally log-driven so it can be called by the 30-minute
monitor while the long-running skill comparisons continue.
"""

from __future__ import annotations

import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


RELEASE = Path(__file__).resolve().parents[2]
OUT_DIR = RELEASE / "training/skills/output/stage_matched_bc_cf_20260827"
LOG_DIR = OUT_DIR / "logs"
FIG_DIR = RELEASE / "evaluation/figures/stage_matched_bc_cf_20260827"
CSV_PATH = OUT_DIR / "stage_matched_training_curves.csv"
SUMMARY_PATH = OUT_DIR / "stage_matched_training_latest_summary.txt"

STYLE_DIR = RELEASE / "scripts" / "paper_plot_style"
sys.path.insert(0, str(STYLE_DIR))
from plot_config import (  # noqa: E402
    PlotConfig,
    apply_axis_style,
    save_figure,
    set_xlabel,
    set_ylabel,
    setup_matplotlib,
)
from paper_style import BLUE, BLUE_MUTED, GRAY, ORANGE, ORANGE_MUTED, configure as configure_style  # noqa: E402


LINE_RE = re.compile(
    r"Ep\s+(?P<episode>\d+)\s+\|\s+Step\s+(?P<step>\d+).*?"
    r"Rew:\s+(?P<reward>[-+0-9.]+)\s+\|\s+SuccRate:\s+(?P<success>[-+0-9.]+)"
)

METHOD_ORDER = ("BC+CF", "BC+delta", "Scratch+CF", "Scratch+delta")
METHOD_COLORS = {
    "BC+CF": BLUE,
    "BC+delta": ORANGE,
    "Scratch+CF": ORANGE_MUTED,
    "Scratch+delta": GRAY,
}
METHOD_MARKERS = {
    "BC+CF": "o",
    "BC+delta": "s",
    "Scratch+CF": "^",
    "Scratch+delta": "D",
}


def darker(hex_color: str, factor: float = 0.65) -> str:
    hex_color = hex_color.lstrip("#")
    rgb = [max(0, min(255, int(int(hex_color[i : i + 2], 16) * factor))) for i in (0, 2, 4)]
    return "#" + "".join(f"{x:02x}" for x in rgb)


def infer_meta(path: Path) -> dict[str, str]:
    name = path.name
    task = "drive" if name.startswith("drive_") else "collect" if name.startswith("collect_") else "unknown"
    init = "Scratch" if "_scratch_" in name else "BC" if "_bc_" in name else "unknown"
    if "_delta_" in name:
        reward_profile = "delta"
        reward_short = "delta"
    else:
        reward_profile = "counterfactual"
        reward_short = "CF"
    method = f"{init}+{reward_short}"

    stage = "ppo"
    if task == "drive":
        match = re.search(r"20260827_(?P<stage>[^.]+)\.log$", name)
        if match:
            stage = match.group("stage")
    return {
        "task": task,
        "init": init.lower(),
        "reward_profile": reward_profile,
        "method": method,
        "stage": stage,
        "log_path": str(path),
    }


def read_rows() -> list[dict[str, str | int | float]]:
    rows: list[dict[str, str | int | float]] = []
    if not LOG_DIR.exists():
        return rows

    for path in sorted(LOG_DIR.glob("*.log")):
        meta = infer_meta(path)
        if meta["task"] == "unknown":
            continue
        text = path.read_text(errors="ignore")
        for order, match in enumerate(LINE_RE.finditer(text)):
            step = int(match.group("step"))
            rows.append(
                {
                    **meta,
                    "episode": int(match.group("episode")),
                    "step": step,
                    "step_millions": step / 1_000_000.0,
                    "reward": float(match.group("reward")),
                    "success_rate_window": float(match.group("success")),
                    "point_order": order,
                }
            )
    rows.sort(key=lambda r: (str(r["task"]), METHOD_ORDER.index(str(r["method"])) if r["method"] in METHOD_ORDER else 99, int(r["step"]), int(r["point_order"])))
    return rows


def write_csv(rows: list[dict[str, str | int | float]]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fields = [
        "task",
        "method",
        "init",
        "reward_profile",
        "stage",
        "episode",
        "step",
        "step_millions",
        "reward",
        "success_rate_window",
        "point_order",
        "log_path",
    ]
    with CSV_PATH.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def grouped(rows: list[dict[str, str | int | float]], task: str) -> dict[str, list[dict[str, str | int | float]]]:
    groups: dict[str, list[dict[str, str | int | float]]] = defaultdict(list)
    for row in rows:
        if row["task"] == task:
            groups[str(row["method"])].append(row)
    for values in groups.values():
        values.sort(key=lambda r: (int(r["step"]), int(r["point_order"])))
    return groups


def plot_task(rows: list[dict[str, str | int | float]], task: str, output_name: str) -> list[str]:
    data = grouped(rows, task)
    setup_matplotlib()
    fig, ax = plt.subplots(figsize=(PlotConfig.FIG_WIDTH * 1.75, PlotConfig.FIG_HEIGHT * 1.15))
    apply_axis_style(ax)

    for method in METHOD_ORDER:
        values = data.get(method, [])
        if not values:
            continue
        xs = [float(row["step_millions"]) for row in values]
        ys = [float(row["success_rate_window"]) for row in values]
        color = METHOD_COLORS[method]
        ax.plot(
            xs,
            ys,
            label=method,
            color=color,
            linewidth=PlotConfig.LINE_WIDTH,
            marker=METHOD_MARKERS[method],
            markersize=PlotConfig.LINE_MARKER_SIZE,
            markerfacecolor=color,
            markeredgecolor=darker(color),
            markeredgewidth=PlotConfig.LINE_MARKER_EDGE_WIDTH,
        )

    set_xlabel(ax, "Environment steps (M)")
    set_ylabel(ax, "Training success rate")
    ax.set_ylim(-0.03, 1.05)
    if any(data.values()):
        max_x = max(float(row["step_millions"]) for values in data.values() for row in values)
        ax.set_xlim(left=0, right=max(0.12, max_x * 1.04))
    ax.legend(frameon=False, fontsize=PlotConfig.LEGEND_FONTSIZE, loc="best")
    fig.tight_layout()
    return save_figure(fig, str(FIG_DIR / output_name))


def plot_combined(rows: list[dict[str, str | int | float]]) -> list[str]:
    setup_matplotlib()
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(PlotConfig.FIG_WIDTH * 3.4, PlotConfig.FIG_HEIGHT * 1.18),
        sharey=True,
    )
    outputs: list[str] = []
    for ax, task, panel in zip(axes, ("drive", "collect"), ("Drive", "Collect")):
        apply_axis_style(ax)
        data = grouped(rows, task)
        for method in METHOD_ORDER:
            values = data.get(method, [])
            if not values:
                continue
            xs = [float(row["step_millions"]) for row in values]
            ys = [float(row["success_rate_window"]) for row in values]
            color = METHOD_COLORS[method]
            ax.plot(
                xs,
                ys,
                label=method,
                color=color,
                linewidth=PlotConfig.LINE_WIDTH,
                marker=METHOD_MARKERS[method],
                markersize=PlotConfig.LINE_MARKER_SIZE,
                markerfacecolor=color,
                markeredgecolor=darker(color),
                markeredgewidth=PlotConfig.LINE_MARKER_EDGE_WIDTH,
            )
        set_xlabel(ax, f"{panel} steps (M)")
        ax.set_ylim(-0.03, 1.05)
        if any(data.values()):
            max_x = max(float(row["step_millions"]) for values in data.values() for row in values)
            ax.set_xlim(left=0, right=max(0.12, max_x * 1.04))
        else:
            ax.text(0.5, 0.5, "No data yet", transform=ax.transAxes, ha="center", va="center", fontsize=PlotConfig.LEGEND_FONTSIZE)
    set_ylabel(axes[0], "Training success rate")
    axes[1].legend(frameon=False, fontsize=PlotConfig.LEGEND_FONTSIZE, loc="best")
    fig.tight_layout()
    outputs.extend(save_figure(fig, str(FIG_DIR / "stage_matched_bc_cf_success_curves")))
    return outputs


def write_summary(rows: list[dict[str, str | int | float]]) -> str:
    lines = []
    for task in ("drive", "collect"):
        data = grouped(rows, task)
        lines.append(f"[{task}]")
        for method in METHOD_ORDER:
            values = data.get(method, [])
            if not values:
                lines.append(f"{method}: no_points")
                continue
            row = values[-1]
            lines.append(
                f"{method}: step={int(row['step'])} "
                f"succ={float(row['success_rate_window']):.3f} "
                f"reward={float(row['reward']):.2f} "
                f"stage={row['stage']}"
            )
    text = "\n".join(lines) + "\n"
    SUMMARY_PATH.write_text(text)
    return text


def main() -> None:
    rows = read_rows()
    write_csv(rows)
    outputs: list[str] = []
    if rows:
        outputs.extend(plot_task(rows, "drive", "stage_matched_drive_success_curve"))
        outputs.extend(plot_task(rows, "collect", "stage_matched_collect_success_curve"))
        outputs.extend(plot_combined(rows))
    summary = write_summary(rows)
    print(f"rows={len(rows)}")
    print(f"csv={CSV_PATH}")
    for output in outputs:
        print(f"figure={output}")
    print(summary, end="")


if __name__ == "__main__":
    main()
