#!/usr/bin/env python3
"""Export Fig. 13 with one editable PowerPoint picture per trajectory panel.

Each square trajectory panel is rendered from raw per-step simulator data as
one high-resolution PNG. Titles, row labels, ellipses, and legend labels remain
editable PowerPoint objects. No object uses shadows or other visual effects.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgba
from matplotlib.patches import Circle
import numpy as np
import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt


SCRIPT_DIR = Path(__file__).resolve().parent
RELEASE_DIR = SCRIPT_DIR.parents[1]
CASE_DIR = (
    RELEASE_DIR
    / "evaluation"
    / "case_study"
    / "selected_H2_S30_O3_seed15762525"
)
PAPER_FIGURES = RELEASE_DIR / "paper" / "figures"
PANEL_DIR = PAPER_FIGURES / "fig13_editable_panels"
OUTPUT = PAPER_FIGURES / "fig13_matched_process_timeline_editable.pptx"
MANIFEST = PANEL_DIR / "panel_manifest.csv"

SKILL_DIR = Path("/home/im3group/.codex/skills/blue-green-plot/scripts")
ARIAL = Path("/home/im3group/.local/share/fonts/Arial.ttf")
sys.path.insert(0, str(SKILL_DIR))
from plot_config import setup_matplotlib  # noqa: E402


METHODS = [
    ("classifier_topk_target_policy", "Ours"),
    ("hpg_shepherding_policy", "HPG"),
    ("outmost_push_rule", "Outmost Push"),
    ("single_mixed_policy", "Single Mixed PPO"),
    ("strombom_rule", "Strombom Rule"),
]

STEPS = {
    "classifier_topk_target_policy": [0, 70, 140, 210, 284],
    "hpg_shepherding_policy": [0, 200, 400, 800, 966],
    "outmost_push_rule": [0, 200, 400, 800, 1000],
    "single_mixed_policy": [0, 200, 400, 800, 1000],
    "strombom_rule": [0, 200, 400, 800, 1000],
}

ROLE_LABELS = {
    0: "Drive + Collect",
    70: "Drive + Collect",
    140: "Drive + Collect",
    210: "Drive + Drive",
    284: "Drive + Drive",
}

SHEEP = "#7999C8"
SHEEP_TRACE = "#82919C"
CORE_TRACE = "#53616D"
DRIVE = "#27699F"
COLLECT = "#D66F1E"
BASELINE = "#9B3A36"
GOAL_FILL = "#F8E8E2"
GOAL_EDGE = "#EDB9AC"
INK = "#20262D"
WHITE = "#FFFFFF"

SLIDE_W = 13.333
SLIDE_H = 11.75
LEFT_LABEL = 1.82
RIGHT_MARGIN = 0.14
TOP = 0.50
BOTTOM_LEGEND = 0.68
COL_GAP = 0.10
ROW_GAP = 0.24
PANEL = min(
    (SLIDE_W - LEFT_LABEL - RIGHT_MARGIN - 4 * COL_GAP) / 5,
    (SLIDE_H - TOP - BOTTOM_LEGEND - 4 * ROW_GAP) / 5,
)


def configure_plotting() -> None:
    if not ARIAL.exists():
        raise FileNotFoundError(f"Arial font is required at {ARIAL}")
    font_manager.fontManager.addfont(str(ARIAL))
    setup_matplotlib()
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial"],
            "axes.linewidth": 0.65,
            "axes.edgecolor": INK,
            "figure.facecolor": WHITE,
            "axes.facecolor": WHITE,
            "savefig.facecolor": WHITE,
        }
    )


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
        colors[mask] = blend(COLLECT if int(skill) > 0 else DRIVE, progress[mask], 0.88)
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


def render_panel(
    method: str,
    step: int,
    method_trace: pd.DataFrame,
    result: pd.Series,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    output: Path,
) -> None:
    frame = method_trace.loc[method_trace["step"].eq(step)]
    history = method_trace.loc[method_trace["step"].le(step)]
    sheep = frame.loc[frame["entity"].eq("sheep")]
    herders = frame.loc[frame["entity"].eq("herder")].sort_values("entity_id")

    fig = plt.figure(figsize=(2.2, 2.2), dpi=420)
    ax = fig.add_axes([0.018, 0.018, 0.964, 0.964])
    ax.add_patch(
        Circle(
            (float(result["goal_x"]), float(result["goal_y"])),
            float(result["goal_radius"]),
            facecolor=GOAL_FILL,
            edgecolor=GOAL_EDGE,
            linewidth=0.55,
            zorder=0,
        )
    )

    sheep_history = history.loc[history["entity"].eq("sheep")]
    for _, entity_history in sheep_history.groupby("entity_id", sort=True):
        raw_gradient(
            ax,
            entity_history.sort_values("step")[["x", "y"]].to_numpy(float),
            SHEEP_TRACE,
            linewidth=0.24,
            zorder=1,
            early_white=0.95,
        )

    core = history.loc[history["entity"].eq("core")].sort_values("step")
    raw_gradient(
        ax,
        core[["x", "y"]].to_numpy(float),
        CORE_TRACE,
        linewidth=0.46,
        zorder=2,
        early_white=0.90,
    )

    for _, entity_history in history.loc[history["entity"].eq("herder")].groupby(
        "entity_id", sort=True
    ):
        if method == "classifier_topk_target_policy":
            role_gradient(ax, entity_history)
        else:
            raw_gradient(
                ax,
                entity_history.sort_values("step")[["x", "y"]].to_numpy(float),
                BASELINE,
                linewidth=0.82,
                zorder=3,
                early_white=0.88,
            )

    ax.scatter(
        sheep["x"],
        sheep["y"],
        s=4.2,
        color=SHEEP,
        edgecolors="none",
        linewidths=0,
        zorder=4,
    )
    for _, herder in herders.iterrows():
        skill = int(herder["skill"])
        color = (
            COLLECT if skill > 0 else DRIVE
        ) if method == "classifier_topk_target_policy" else BASELINE
        ax.scatter(
            [herder["x"]],
            [herder["y"]],
            s=9.0,
            color=color,
            edgecolors="none",
            linewidths=0,
            zorder=5,
        )

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(False)
    ax.tick_params(bottom=False, left=False, labelbottom=False, labelleft=False)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.65)
        spine.set_color(INK)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=420, facecolor=WHITE)
    plt.close(fig)


def hex_rgb(color: str) -> RGBColor:
    return RGBColor.from_string(color.lstrip("#"))


def clear_effects(shape) -> None:
    """Remove theme styles and explicitly set an empty effect list."""
    style = shape._element.find(qn("p:style"))
    if style is not None:
        shape._element.remove(style)
    sp_pr = getattr(shape._element, "spPr", None)
    if sp_pr is None:
        return
    effects = sp_pr.find(qn("a:effectLst"))
    if effects is not None:
        sp_pr.remove(effects)
    sp_pr.append(OxmlElement("a:effectLst"))


def name_shape(shape, name: str) -> None:
    element = shape._element
    for attr in ("nvSpPr", "nvPicPr", "nvCxnSpPr"):
        nonvisual = getattr(element, attr, None)
        if nonvisual is not None:
            nonvisual.cNvPr.set("name", name)
            break
    clear_effects(shape)


def add_text(
    slide,
    text: str,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    size: float,
    color: str = INK,
    align=PP_ALIGN.CENTER,
    name: str,
):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    name_shape(box, name)
    frame = box.text_frame
    frame.clear()
    frame.margin_left = 0
    frame.margin_right = 0
    frame.margin_top = 0
    frame.margin_bottom = 0
    frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    paragraph = frame.paragraphs[0]
    paragraph.alignment = align
    paragraph.space_before = 0
    paragraph.space_after = 0
    paragraph.line_spacing = 0.94
    run = paragraph.add_run()
    run.text = text
    run.font.name = "Arial"
    run.font.size = Pt(size)
    run.font.color.rgb = hex_rgb(color)
    return box


def add_legend_line(slide, x: float, y: float, color: str, name: str):
    line = slide.shapes.add_connector(
        MSO_CONNECTOR.STRAIGHT,
        Inches(x),
        Inches(y),
        Inches(x + 0.22),
        Inches(y),
    )
    name_shape(line, name)
    line.line.color.rgb = hex_rgb(color)
    line.line.width = Pt(1.15)
    return line


def add_legend_item(slide, x: float, y: float, kind: str, color: str, text: str, width: float):
    if kind == "goal":
        swatch = slide.shapes.add_shape(
            MSO_SHAPE.RECTANGLE,
            Inches(x),
            Inches(y - 0.055),
            Inches(0.18),
            Inches(0.11),
        )
        name_shape(swatch, "Legend_goal_region")
        swatch.fill.solid()
        swatch.fill.fore_color.rgb = hex_rgb(GOAL_FILL)
        swatch.line.color.rgb = hex_rgb(GOAL_EDGE)
        swatch.line.width = Pt(0.45)
    else:
        add_legend_line(slide, x, y, color, f"Legend_{text.replace(' ', '_')}_line")
        if kind == "sheep":
            dot = slide.shapes.add_shape(
                MSO_SHAPE.OVAL,
                Inches(x + 0.175),
                Inches(y - 0.025),
                Inches(0.05),
                Inches(0.05),
            )
            name_shape(dot, "Legend_sheep_marker")
            dot.fill.solid()
            dot.fill.fore_color.rgb = hex_rgb(SHEEP)
            dot.line.fill.background()
    add_text(
        slide,
        text,
        x + 0.27,
        y - 0.12,
        width - 0.27,
        0.24,
        size=7.4,
        align=PP_ALIGN.LEFT,
        name=f"Legend_{text.replace(' ', '_')}_text",
    )


def export() -> Path:
    configure_plotting()
    traces = pd.read_csv(CASE_DIR / "trajectory_points.csv")
    summary = pd.read_csv(CASE_DIR / "case_study_summary.csv").set_index("method")

    all_points = traces[["x", "y"]].to_numpy(float)
    lo = np.nanmin(all_points, axis=0)
    hi = np.nanmax(all_points, axis=0)
    span = float(np.max(hi - lo))
    margin = max(0.8, 0.045 * span)
    xlim = (float(lo[0] - margin), float(hi[0] + margin))
    ylim = (float(lo[1] - margin), float(hi[1] + margin))

    prs = Presentation()
    prs.slide_width = Inches(SLIDE_W)
    prs.slide_height = Inches(SLIDE_H)
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = hex_rgb(WHITE)

    manifest_rows: list[dict[str, object]] = []
    for row, (method, label) in enumerate(METHODS):
        result = summary.loc[method]
        total_steps = int(result["steps"])
        outcome = "success" if bool(result["success"]) else "not completed"
        panel_y = TOP + row * (PANEL + ROW_GAP)
        add_text(
            slide,
            f"{label}\n{outcome}\n{total_steps} steps",
            0.17,
            panel_y + PANEL * 0.28,
            LEFT_LABEL - 0.34,
            PANEL * 0.44,
            size=10.1,
            color=DRIVE if method == "classifier_topk_target_policy" else INK,
            align=PP_ALIGN.LEFT,
            name=f"Row_{row + 1}_{label.replace(' ', '_')}_label",
        )

        method_trace = traces.loc[traces["method"].eq(method)].copy()
        available_steps = method_trace["step"].drop_duplicates().to_numpy(int)
        method_slug = method.replace("_policy", "").replace("_rule", "")
        for col, requested_step in enumerate(STEPS[method]):
            step = int(available_steps[np.argmin(np.abs(available_steps - requested_step))])
            panel_x = LEFT_LABEL + col * (PANEL + COL_GAP)
            panel_file = PANEL_DIR / f"{row + 1}_{method_slug}_step_{step:04d}.png"
            render_panel(method, step, method_trace, result, xlim, ylim, panel_file)

            title = f"Step {step}"
            title_h = 0.36
            if method == "classifier_topk_target_policy":
                title = f"Step {step}\n{ROLE_LABELS.get(step, '')}"
                title_h = 0.50
            add_text(
                slide,
                title,
                panel_x,
                panel_y - title_h + 0.02,
                PANEL,
                title_h,
                size=9.3,
                name=f"Panel_r{row + 1}_c{col + 1}_title",
            )

            picture = slide.shapes.add_picture(
                str(panel_file),
                Inches(panel_x),
                Inches(panel_y),
                Inches(PANEL),
                Inches(PANEL),
            )
            name_shape(picture, f"Panel_r{row + 1}_c{col + 1}_trajectory_image")
            manifest_rows.append(
                {
                    "row": row + 1,
                    "column": col + 1,
                    "method": label,
                    "step": step,
                    "image": panel_file.name,
                }
            )

        if row > 0:
            add_text(
                slide,
                "...",
                LEFT_LABEL + 3 * PANEL + 2.5 * COL_GAP - 0.13,
                panel_y + PANEL * 0.42,
                0.27,
                0.25,
                size=13.0,
                name=f"Row_{row + 1}_omitted_steps",
            )

    legend_y = SLIDE_H - 0.31
    legend_specs = [
        ("sheep", SHEEP_TRACE, "Sheep trajectories", 1.48),
        ("line", CORE_TRACE, "Flock center", 1.18),
        ("line", DRIVE, "Ours: Drive", 1.15),
        ("line", COLLECT, "Ours: Collect", 1.24),
        ("line", BASELINE, "Baselines: Herder", 1.50),
        ("goal", GOAL_FILL, "Goal region", 1.10),
    ]
    x = (SLIDE_W - sum(item[3] for item in legend_specs)) / 2
    for kind, color, label, item_width in legend_specs:
        add_legend_item(slide, x, legend_y, kind, color, label, item_width)
        x += item_width

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(OUTPUT)
    pd.DataFrame(manifest_rows).to_csv(MANIFEST, index=False)
    return OUTPUT


if __name__ == "__main__":
    print(export())
