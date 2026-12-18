#!/usr/bin/env python3
"""Paper-style skill learning-speed comparison curves.

Requested comparison:
  - Collect: BC-only vs PPO from scratch.
  - Drive: BC+PPO+CF vs PPO+CF without BC vs BC+PPO without CF.
"""

from __future__ import annotations

import csv
import math
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


RELEASE = Path(__file__).resolve().parents[2]
NO_REF_OUT = RELEASE / "training/skills/output/no_ref_bc_ppo_20260826"
STAGE_OUT = RELEASE / "training/skills/output/stage_matched_bc_cf_20260827"
LOG_DIR = STAGE_OUT / "logs"
SUCCESS_DIR = RELEASE / "successful_design/aligned_bc_pure_env_skills_20260827"
FIG_DIR = RELEASE / "evaluation/figures/skill_ablation_speed_20260827"
CSV_DRIVE = FIG_DIR / "drive_skill_ablation_speed_curve.csv"
CSV_COLLECT = FIG_DIR / "collect_skill_ablation_speed_curve.csv"
CSV_DRIVE_STAGEIII = FIG_DIR / "drive_stageiii_full_env_eval.csv"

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

ACCEPTED_DRIVE_STAGES = [
    ("BC+PPO+CF", "no_ref_targetbc_endpoint_drive_fast_20260826.log", 0, 11_943_296),
    ("BC+PPO+CF", "no_ref_targetbc_endpoint_drive_fullrandom_cont_20260826.log", 11_943_296, 23_507_840),
    ("BC+PPO+CF", "no_ref_targetbc_endpoint_drive_h2_focus_cont_20260826.log", 23_507_840, 34_272_768),
    ("BC+PPO+CF", "no_ref_targetbc_endpoint_drive_h2_s40_heavy_cont2_20260826.log", 34_272_768, 44_928_192),
    ("BC+PPO+CF", "no_ref_targetbc_endpoint_drive_final_repair_cont_20260827.log", 44_928_192, 45_790_272),
]

DRIVE_LIVE_METHODS = [
    ("PPO+CF (no BC)", "drive_stagecmp_scratch_cf_20260827_*.log"),
    ("BC+PPO (no CF)", "drive_stagecmp_bc_delta_20260827_*.log"),
]

COLLECT_SCRATCH_PATTERN = "collect_stagecmp_scratch_cf_20260827.log"

METHOD_COLORS = {
    "BC+PPO+CF": BLUE,
    "PPO+CF (no BC)": ORANGE_MUTED,
    "BC+PPO (no CF)": ORANGE,
    "BC-only": BLUE,
    "PPO from scratch": BLUE_MUTED,
}
METHOD_MARKERS = {
    "BC+PPO+CF": "o",
    "PPO+CF (no BC)": "^",
    "BC+PPO (no CF)": "s",
    "BC-only": "o",
    "PPO from scratch": "^",
}

ABLATION_BLUE = BLUE
ABLATION_BLUE_MUTED = BLUE_MUTED
ABLATION_ORANGE_MUTED = ORANGE_MUTED

STAGE_BOUNDARIES_M = [11.943296, 23.507840, 34.272768, 44.928192, 45.790272]
MACRO_STAGES = [
    (0.0, 11.943296, "Stage I"),
    (11.943296, 34.272768, "Stage II"),
    (34.272768, 45.790272, "Stage III"),
]

STAGEIII_EVAL_DIRS = [
    ("BC+PPO+CF", RELEASE / "evaluation/skill_gate_no_ref_drive/drive_stageiii_bc_cf_r50_20260828"),
    ("PPO+CF (no BC)", RELEASE / "evaluation/skill_gate_no_ref_drive/drive_stageiii_no_bc_r50_20260828"),
    ("BC+PPO (no CF)", RELEASE / "evaluation/skill_gate_no_ref_drive/drive_stageiii_no_cf_r50_20260828"),
]


def darker(hex_color: str, factor: float = 0.65) -> str:
    hex_color = hex_color.lstrip("#")
    return "#" + "".join(
        f"{max(0, min(255, int(int(hex_color[i:i+2], 16) * factor))):02x}" for i in (0, 2, 4)
    )


def parse_training_log(path: Path, method: str, *, step_min: int = 0, step_max: int | None = None) -> list[dict[str, float | int | str]]:
    if not path.exists():
        return []
    rows: list[dict[str, float | int | str]] = []
    for match in LINE_RE.finditer(path.read_text(errors="ignore")):
        step = int(match.group("step"))
        if step < step_min:
            continue
        if step_max is not None and step > step_max:
            continue
        rows.append(
            {
                "method": method,
                "episode": int(match.group("episode")),
                "step": step,
                "step_millions": step / 1_000_000.0,
                "reward": float(match.group("reward")),
                "success_rate_window": float(match.group("success")),
                "source_log": str(path),
            }
        )
    return rows


def accepted_drive_rows() -> list[dict[str, float | int | str]]:
    rows: list[dict[str, float | int | str]] = []
    for method, filename, step_min, step_max in ACCEPTED_DRIVE_STAGES:
        rows.extend(
            parse_training_log(
                NO_REF_OUT / "logs" / filename,
                method,
                step_min=step_min,
                step_max=step_max,
            )
        )
    return rows


def live_drive_rows() -> list[dict[str, float | int | str]]:
    rows: list[dict[str, float | int | str]] = []
    for method, pattern in DRIVE_LIVE_METHODS:
        for path in sorted(LOG_DIR.glob(pattern)):
            rows.extend(parse_training_log(path, method))
    return rows


def drive_rows() -> list[dict[str, float | int | str]]:
    rows = accepted_drive_rows() + live_drive_rows()
    rows.sort(key=lambda r: (str(r["method"]), int(r["step"])))
    return rows


def collect_rows() -> tuple[list[dict[str, float | int | str]], float]:
    scratch = parse_training_log(LOG_DIR / COLLECT_SCRATCH_PATTERN, "PPO from scratch")
    eval_csv = SUCCESS_DIR / "eval/collect_bc120_h1o1size1_r50/overall_summary.csv"
    bc_success = float(pd.read_csv(eval_csv)["success_rate"].iloc[0])
    max_step = max([int(row["step"]) for row in scratch] + [1])
    bc_rows = [
        {
            "method": "BC-only",
            "episode": 0,
            "step": 0,
            "step_millions": 0.0,
            "reward": "",
            "success_rate_window": bc_success,
            "source_log": str(eval_csv),
        },
        {
            "method": "BC-only",
            "episode": 0,
            "step": max_step,
            "step_millions": max_step / 1_000_000.0,
            "reward": "",
            "success_rate_window": bc_success,
            "source_log": str(eval_csv),
        },
    ]
    rows = bc_rows + scratch
    rows.sort(key=lambda r: (str(r["method"]), int(r["step"])))
    return rows, bc_success


def write_csv(path: Path, rows: list[dict[str, float | int | str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["method", "episode", "step", "step_millions", "reward", "success_rate_window", "source_log"],
        )
        writer.writeheader()
        writer.writerows(rows)


def read_stageiii_eval() -> tuple[pd.DataFrame, dict[str, float]]:
    rows: list[dict[str, float | int | str]] = []
    success_by_method: dict[str, pd.Series] = {}
    for method, directory in STAGEIII_EVAL_DIRS:
        overall = directory / "overall_summary.csv"
        episodes = directory / "episode_results.csv"
        if not overall.exists():
            continue
        summary = pd.read_csv(overall).iloc[0]
        row = {
            "method": method,
            "episodes": int(summary["episodes"]),
            "success_rate": float(summary["success_rate"]),
            "success_within_500_rate": float(summary["success_within_500_rate"]),
            "avg_steps": float(summary["avg_steps"]),
            "source_dir": str(directory),
        }
        rows.append(row)
        if episodes.exists():
            ep_df = pd.read_csv(episodes)
            ep_df = ep_df.sort_values(["num_herders", "num_sheep", "num_outliers", "repeat_idx", "episode_seed"])
            key = ep_df[["num_herders", "num_sheep", "num_outliers", "repeat_idx", "episode_seed"]].astype(str).agg("-".join, axis=1)
            success_by_method[method] = pd.Series(ep_df["success"].astype(bool).to_numpy(), index=key)

    frame = pd.DataFrame(rows)
    p_values: dict[str, float] = {}
    ref = "BC+PPO+CF"
    if ref in success_by_method:
        for method, _ in STAGEIII_EVAL_DIRS:
            if method == ref or method not in success_by_method:
                continue
            a = success_by_method[ref]
            b = success_by_method[method]
            idx = a.index.intersection(b.index)
            if len(idx) == 0:
                continue
            ref_s = a.loc[idx].astype(bool)
            other_s = b.loc[idx].astype(bool)
            n_ref_only = int((ref_s & ~other_s).sum())
            n_other_only = int((~ref_s & other_s).sum())
            total = n_ref_only + n_other_only
            if total == 0:
                p = 1.0
            else:
                try:
                    from scipy.stats import binomtest

                    p = float(binomtest(min(n_ref_only, n_other_only), total, 0.5, alternative="two-sided").pvalue)
                except Exception:
                    k = min(n_ref_only, n_other_only)
                    cdf = sum(math.comb(total, i) for i in range(k + 1)) / (2**total)
                    p = float(min(1.0, 2.0 * cdf))
            p_values[method] = p

    if len(frame):
        CSV_DRIVE_STAGEIII.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(CSV_DRIVE_STAGEIII, index=False)
    return frame, p_values


def add_p_bracket(ax, x0: float, x1: float, y: float, text: str) -> None:
    ax.plot([x0, x0, x1, x1], [y, y + 0.015, y + 0.015, y], color="#555555", linewidth=0.8, clip_on=False)
    ax.text((x0 + x1) / 2, y + 0.022, text, ha="center", va="bottom", fontsize=8, color="#555555", clip_on=False)


def p_label(p: float) -> str:
    if p < 0.001:
        return "p<0.001"
    return f"p={p:.3f}"


def plot_lines(rows: list[dict[str, float | int | str]], output_base: str, ylabel: str, method_order: list[str], *, accepted_step_m: float | None = None) -> list[str]:
    setup_matplotlib()
    fig, ax = plt.subplots(figsize=(PlotConfig.FIG_WIDTH * 1.9, PlotConfig.FIG_HEIGHT * 1.25))
    apply_axis_style(ax)

    max_x = 0.0
    for method in method_order:
        method_rows = [row for row in rows if row["method"] == method]
        if not method_rows:
            continue
        method_rows.sort(key=lambda r: int(r["step"]))
        xs = [float(row["step_millions"]) for row in method_rows]
        ys = [float(row["success_rate_window"]) for row in method_rows]
        max_x = max(max_x, max(xs))
        color = METHOD_COLORS[method]
        kwargs = {}
        if method == "BC-only":
            kwargs.update({"linestyle": "--"})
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
            **kwargs,
        )

    if accepted_step_m is not None:
        ax.axvline(accepted_step_m, color=PlotConfig.COLOR_GRAY, linewidth=PlotConfig.MINOR_LINE_WIDTH, linestyle="--")

    set_xlabel(ax, "Environment steps (M)")
    set_ylabel(ax, ylabel)
    ax.set_ylim(-0.03, 1.05)
    ax.set_xlim(left=0, right=max(0.5, max_x * 1.04, accepted_step_m or 0))
    ax.legend(frameon=False, fontsize=PlotConfig.LEGEND_FONTSIZE, loc="lower right")
    fig.tight_layout()
    return save_figure(fig, str(FIG_DIR / output_base))


def plot_drive_stage_style(rows: list[dict[str, float | int | str]]) -> list[str]:
    """Wide paper-style drive curve with curriculum-stage boundaries."""
    setup_matplotlib()
    fig, ax = plt.subplots(figsize=(8.2, 3.8))
    apply_axis_style(ax)

    styles = {
        "BC+PPO+CF": {
            "label": "Full: BC+PPO+CF",
            "color": ABLATION_BLUE,
            "linestyle": "-",
            "linewidth": 2.7,
            "alpha": 0.18,
            "smooth_window": 13,
        },
        "BC+PPO (no CF)": {
            "label": "No CF: BC+PPO",
            "color": ABLATION_BLUE_MUTED,
            "linestyle": "--",
            "linewidth": 2.1,
            "alpha": 0.22,
            "smooth_window": 9,
        },
        "PPO+CF (no BC)": {
            "label": "No BC: PPO+CF",
            "color": ABLATION_ORANGE_MUTED,
            "linestyle": "--",
            "linewidth": 2.1,
            "alpha": 0.22,
            "smooth_window": 9,
        },
    }

    max_x = 0.0
    for method in ["BC+PPO+CF", "BC+PPO (no CF)", "PPO+CF (no BC)"]:
        method_rows = [row for row in rows if row["method"] == method]
        if not method_rows:
            continue
        method_rows.sort(key=lambda r: int(r["step"]))
        xs = pd.Series([float(row["step_millions"]) for row in method_rows])
        ys = pd.Series([float(row["success_rate_window"]) for row in method_rows])
        max_x = max(max_x, float(xs.max()))
        st = styles[method]
        ax.scatter(xs, ys, s=18, color=st["color"], alpha=st["alpha"], edgecolors="none", zorder=1)
        smooth = ys.rolling(int(st["smooth_window"]), center=True, min_periods=1).mean()
        ax.plot(
            xs,
            smooth,
            label=st["label"],
            color=st["color"],
            linestyle=st["linestyle"],
            linewidth=st["linewidth"],
            zorder=3 if method == "BC+PPO+CF" else 2,
        )

    for x in STAGE_BOUNDARIES_M:
        ax.axvline(x, color="#BDBDBD", linewidth=0.9, linestyle="--", alpha=0.65, zorder=0)

    for left, right, label in MACRO_STAGES:
        mid = (left + right) / 2.0
        ax.text(
            mid,
            1.025,
            label,
            ha="center",
            va="bottom",
            fontsize=9,
            color="#777777",
            clip_on=False,
        )

    accepted_rows = sorted([row for row in rows if row["method"] == "BC+PPO+CF"], key=lambda r: int(r["step"]))
    if accepted_rows:
        final_row = accepted_rows[-1]
        ax.scatter(
            [float(final_row["step_millions"])],
            [float(final_row["success_rate_window"])],
            s=56,
            color=ABLATION_BLUE,
            edgecolor="white",
            linewidth=0.8,
            label=f"full evaluation = {float(final_row['success_rate_window']):.2f}",
            zorder=5,
        )

    set_xlabel(ax, "Environment steps (M)")
    set_ylabel(ax, "Drive training success rate")
    ax.set_ylim(-0.02, 1.03)
    ax.set_xlim(left=0, right=max(46.2, max_x * 1.015))
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    return save_figure(fig, str(FIG_DIR / "drive_skill_ablation_stage_style_curve"))


def plot_drive_stage_style_with_eval(rows: list[dict[str, float | int | str]]) -> list[str]:
    eval_df, p_values = read_stageiii_eval()
    if eval_df.empty or eval_df["method"].nunique() < 3:
        return []

    setup_matplotlib()
    fig, (ax, bx) = plt.subplots(
        1,
        2,
        figsize=(9.6, 3.8),
        gridspec_kw={"width_ratios": [3.05, 1.0], "wspace": 0.28},
    )
    apply_axis_style(ax)
    apply_axis_style(bx)

    styles = {
        "BC+PPO+CF": {
            "label": "Full: BC+PPO+CF",
            "color": ABLATION_BLUE,
            "linestyle": "-",
            "linewidth": 2.7,
            "alpha": 0.18,
            "smooth_window": 13,
        },
        "BC+PPO (no CF)": {
            "label": "No CF: BC+PPO",
            "color": ABLATION_BLUE_MUTED,
            "linestyle": "--",
            "linewidth": 2.1,
            "alpha": 0.22,
            "smooth_window": 9,
        },
        "PPO+CF (no BC)": {
            "label": "No BC: PPO+CF",
            "color": ABLATION_ORANGE_MUTED,
            "linestyle": "--",
            "linewidth": 2.1,
            "alpha": 0.22,
            "smooth_window": 9,
        },
    }

    max_x = 0.0
    for method in ["BC+PPO+CF", "BC+PPO (no CF)", "PPO+CF (no BC)"]:
        method_rows = [row for row in rows if row["method"] == method]
        if not method_rows:
            continue
        method_rows.sort(key=lambda r: int(r["step"]))
        xs = pd.Series([float(row["step_millions"]) for row in method_rows])
        ys = pd.Series([float(row["success_rate_window"]) for row in method_rows])
        max_x = max(max_x, float(xs.max()))
        st = styles[method]
        ax.scatter(xs, ys, s=16, color=st["color"], alpha=st["alpha"], edgecolors="none", zorder=1)
        smooth = ys.rolling(int(st["smooth_window"]), center=True, min_periods=1).mean()
        ax.plot(
            xs,
            smooth,
            label=st["label"],
            color=st["color"],
            linestyle=st["linestyle"],
            linewidth=st["linewidth"],
            zorder=3 if method == "BC+PPO+CF" else 2,
        )

    for x in STAGE_BOUNDARIES_M:
        ax.axvline(x, color="#BDBDBD", linewidth=0.9, linestyle="--", alpha=0.65, zorder=0)
    for left, right, label in MACRO_STAGES:
        ax.text((left + right) / 2.0, 1.025, label, ha="center", va="bottom", fontsize=9, color="#777777", clip_on=False)

    final_success = float(eval_df.set_index("method").loc["BC+PPO+CF", "success_rate"])
    accepted_rows = sorted([row for row in rows if row["method"] == "BC+PPO+CF"], key=lambda r: int(r["step"]))
    if accepted_rows:
        final_step = float(accepted_rows[-1]["step_millions"])
        ax.scatter(
            [final_step],
            [final_success],
            s=56,
            color=ABLATION_BLUE,
            edgecolor="white",
            linewidth=0.8,
            label=f"full evaluation = {final_success:.2f}",
            zorder=5,
        )

    set_xlabel(ax, "Environment steps (M)")
    set_ylabel(ax, "Drive training success rate")
    ax.set_ylim(-0.02, 1.03)
    ax.set_xlim(left=0, right=max(46.2, max_x * 1.015))
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")

    order = ["BC+PPO+CF", "PPO+CF (no BC)", "BC+PPO (no CF)"]
    label_map = {"BC+PPO+CF": "Full", "PPO+CF (no BC)": "no BC", "BC+PPO (no CF)": "no CF"}
    ev = eval_df.set_index("method").loc[order].reset_index()
    xs = list(range(len(order)))
    ys = ev["success_rate"].astype(float).to_numpy()
    ns = ev["episodes"].astype(float).to_numpy()
    yerr = 1.96 * (ys * (1.0 - ys) / ns) ** 0.5
    colors = [styles[m]["color"] for m in order]
    bx.bar(xs, ys, yerr=yerr, capsize=2.5, color=colors, alpha=0.86, edgecolor="#333333", linewidth=0.6)
    bx.set_xticks(xs)
    bx.set_xticklabels([label_map[m] for m in order], rotation=0)
    set_ylabel(bx, "Stage III full-env success")
    bx.set_ylim(0.0, 1.08)
    bx.set_xlim(-0.55, len(order) - 0.45)

    y_base = min(1.02, float(max(ys + yerr)) + 0.025)
    if "PPO+CF (no BC)" in p_values:
        add_p_bracket(bx, 0, 1, y_base, p_label(p_values["PPO+CF (no BC)"]))
    if "BC+PPO (no CF)" in p_values:
        add_p_bracket(bx, 0, 2, min(1.055, y_base + 0.06), p_label(p_values["BC+PPO (no CF)"]))

    fig.tight_layout()
    return save_figure(fig, str(FIG_DIR / "drive_skill_ablation_stage_curve_with_full_env_eval"))


def main() -> None:
    d_rows = drive_rows()
    c_rows, bc_success = collect_rows()
    write_csv(CSV_DRIVE, d_rows)
    write_csv(CSV_COLLECT, c_rows)
    outputs = []
    outputs.extend(
        plot_lines(
            d_rows,
            "drive_skill_ablation_speed_curve",
            "Drive training success rate",
            ["BC+PPO+CF", "PPO+CF (no BC)", "BC+PPO (no CF)"],
            accepted_step_m=45.790272,
        )
    )
    outputs.extend(plot_drive_stage_style(d_rows))
    outputs.extend(plot_drive_stage_style_with_eval(d_rows))
    outputs.extend(
        plot_lines(
            c_rows,
            "collect_skill_bc_vs_scratch_ppo_curve",
            "Collect success rate",
            ["BC-only", "PPO from scratch"],
        )
    )

    print(f"drive_rows={len(d_rows)} csv={CSV_DRIVE}")
    print(f"collect_rows={len(c_rows)} bc_success={bc_success:.3f} csv={CSV_COLLECT}")
    for output in outputs:
        print(f"figure={output}")


if __name__ == "__main__":
    main()
