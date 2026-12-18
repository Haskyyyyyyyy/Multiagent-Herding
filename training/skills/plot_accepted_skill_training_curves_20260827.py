#!/usr/bin/env python3
"""Regenerate training curves for the accepted aligned BC + pure-env skills."""

from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


RELEASE = Path(__file__).resolve().parents[2]
NO_REF_OUT = RELEASE / "training/skills/output/no_ref_bc_ppo_20260826"
LOG_DIR = NO_REF_OUT / "logs"
FIG_DIR = RELEASE / "evaluation/figures/accepted_skill_training_20260827"
CSV_OUT = FIG_DIR / "accepted_drive_ppo_curve.csv"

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

DRIVE_STAGES = [
    (
        "fast",
        "no_ref_targetbc_endpoint_drive_fast_20260826.log",
        0,
        11_943_296,
        BLUE_MUTED,
    ),
    (
        "fullrandom",
        "no_ref_targetbc_endpoint_drive_fullrandom_cont_20260826.log",
        11_943_296,
        23_507_840,
        BLUE,
    ),
    (
        "H2 focus",
        "no_ref_targetbc_endpoint_drive_h2_focus_cont_20260826.log",
        23_507_840,
        34_272_768,
        ORANGE_MUTED,
    ),
    (
        "H2/S40 heavy",
        "no_ref_targetbc_endpoint_drive_h2_s40_heavy_cont2_20260826.log",
        34_272_768,
        44_928_192,
        ORANGE,
    ),
    (
        "final repair",
        "no_ref_targetbc_endpoint_drive_final_repair_cont_20260827.log",
        44_928_192,
        45_790_272,
        GRAY,
    ),
]


def darker(hex_color: str, factor: float = 0.65) -> str:
    hex_color = hex_color.lstrip("#")
    return "#" + "".join(
        f"{max(0, min(255, int(int(hex_color[i:i+2], 16) * factor))):02x}" for i in (0, 2, 4)
    )


def read_drive_rows() -> list[dict[str, float | int | str]]:
    rows: list[dict[str, float | int | str]] = []
    for stage, filename, start_step, end_step, _ in DRIVE_STAGES:
        path = LOG_DIR / filename
        if not path.exists():
            continue
        text = path.read_text(errors="ignore")
        for match in LINE_RE.finditer(text):
            step = int(match.group("step"))
            if start_step <= step <= end_step:
                rows.append(
                    {
                        "stage": stage,
                        "episode": int(match.group("episode")),
                        "step": step,
                        "step_millions": step / 1_000_000,
                        "reward": float(match.group("reward")),
                        "success_rate_window": float(match.group("success")),
                    }
                )
    rows.sort(key=lambda r: int(r["step"]))
    return rows


def write_drive_csv(rows: list[dict[str, float | int | str]]) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    with CSV_OUT.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["stage", "episode", "step", "step_millions", "reward", "success_rate_window"],
        )
        writer.writeheader()
        writer.writerows(rows)


def plot_drive_ppo(rows: list[dict[str, float | int | str]]) -> list[str]:
    configure_style(font_size=8.0)
    fig, ax = plt.subplots(figsize=(PlotConfig.FIG_WIDTH * 1.9, PlotConfig.FIG_HEIGHT * 1.25))
    apply_axis_style(ax)

    for stage, _, _, _, color in DRIVE_STAGES:
        stage_rows = [row for row in rows if row["stage"] == stage]
        if not stage_rows:
            continue
        ax.plot(
            [float(row["step_millions"]) for row in stage_rows],
            [float(row["success_rate_window"]) for row in stage_rows],
            label=stage,
            color=color,
            linewidth=PlotConfig.LINE_WIDTH,
            marker="o",
            markersize=PlotConfig.LINE_MARKER_SIZE,
            markerfacecolor=color,
            markeredgecolor=darker(color),
            markeredgewidth=PlotConfig.LINE_MARKER_EDGE_WIDTH,
        )

    ax.axvline(45.790272, color=PlotConfig.COLOR_GRAY, linewidth=PlotConfig.MINOR_LINE_WIDTH, linestyle="--")
    ax.scatter(
        [45.790272],
        [0.94],
        color=PlotConfig.COLOR_DANGER,
        s=PlotConfig.SCATTER_SIZE,
        edgecolors="none",
        zorder=5,
    )
    set_xlabel(ax, "Environment steps (M)")
    set_ylabel(ax, "Drive training success rate")
    ax.set_xlim(0, 47)
    ax.set_ylim(-0.03, 1.05)
    ax.legend(frameon=False, fontsize=PlotConfig.LEGEND_FONTSIZE, loc="lower right")
    fig.tight_layout()
    return save_figure(fig, str(FIG_DIR / "accepted_drive_ppo_success_curve"))


def plot_bc_heading() -> list[str]:
    drive_csv = NO_REF_OUT / "target_bc_endpoint/models/target_real_drive_train.csv"
    collect_csv = NO_REF_OUT / "target_bc_collect120/models/target_real_collect_train.csv"
    drive = pd.read_csv(drive_csv)
    collect = pd.read_csv(collect_csv)

    setup_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(PlotConfig.FIG_WIDTH * 3.35, PlotConfig.FIG_HEIGHT * 1.15), sharey=True)
    panels = [
        (axes[0], drive, "Drive BC", BLUE),
        (axes[1], collect, "Collect BC", ORANGE),
    ]
    for ax, df, label, color in panels:
        apply_axis_style(ax)
        ax.plot(
            df["epoch"],
            df["val_heading_deg"],
            label=label,
            color=color,
            linewidth=PlotConfig.LINE_WIDTH,
            marker="o",
            markevery=max(1, len(df) // 8),
            markersize=PlotConfig.LINE_MARKER_SIZE,
            markerfacecolor=color,
            markeredgecolor=darker(color),
            markeredgewidth=PlotConfig.LINE_MARKER_EDGE_WIDTH,
        )
        best_idx = int(df["val_loss"].idxmin())
        ax.scatter(
            [df.loc[best_idx, "epoch"]],
            [df.loc[best_idx, "val_heading_deg"]],
            color=PlotConfig.COLOR_DANGER,
            s=PlotConfig.SCATTER_SIZE,
            edgecolors="none",
            zorder=5,
        )
        set_xlabel(ax, "BC epoch")
        ax.legend(frameon=False, fontsize=PlotConfig.LEGEND_FONTSIZE, loc="upper right")
    set_ylabel(axes[0], "Validation heading error (deg)")
    axes[0].set_xlim(1, 120)
    axes[1].set_xlim(1, 120)
    fig.tight_layout()
    return save_figure(fig, str(FIG_DIR / "accepted_bc_heading_curves"))


def main() -> None:
    drive_rows = read_drive_rows()
    write_drive_csv(drive_rows)
    outputs = []
    outputs.extend(plot_drive_ppo(drive_rows))
    outputs.extend(plot_bc_heading())
    print(f"drive_rows={len(drive_rows)}")
    if drive_rows:
        last = drive_rows[-1]
        print(
            "drive_last="
            f"stage={last['stage']} step={int(last['step'])} "
            f"succ={float(last['success_rate_window']):.3f} reward={float(last['reward']):.2f}"
        )
    print(f"csv={CSV_OUT}")
    for output in outputs:
        print(f"figure={output}")


if __name__ == "__main__":
    main()
