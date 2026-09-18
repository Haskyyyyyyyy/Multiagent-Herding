#!/usr/bin/env python3
"""Arrange matched trajectory snapshots on a shared simulation-step axis."""

from __future__ import annotations

import shutil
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
from PIL import Image, ImageDraw
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt


SCRIPT_DIR = Path(__file__).resolve().parent
RELEASE_DIR = SCRIPT_DIR.parents[1]
FIG_DIR = RELEASE_DIR / "paper" / "figures"
SOURCE_PANELS = FIG_DIR / "fig13_editable_panels"
PANEL_DIR = FIG_DIR / "fig13_time_axis_panels"
OUTPUT = FIG_DIR / "fig13_matched_process_time_axis.pptx"
CASE_DIR = RELEASE_DIR / "evaluation" / "case_study" / "selected_H2_S30_O3_seed15762525"
ARIAL = Path("/home/im3group/.local/share/fonts/Arial.ttf")

METHODS = [
    {
        "name": "Ours",
        "result": "284 steps",
        "success": True,
        "panels": [
            (0, "1_classifier_topk_target_step_0000.png", "Drive + Collect"),
            (140, "1_classifier_topk_target_step_0140.png", "Drive + Collect"),
            (284, "1_classifier_topk_target_step_0284.png", "Drive + Drive"),
        ],
    },
    {
        "name": "HPG",
        "result": "966 steps",
        "success": True,
        "panels": [
            (0, "2_hpg_shepherding_step_0000.png", ""),
            (200, "2_hpg_shepherding_step_0200.png", ""),
            (400, "2_hpg_shepherding_step_0400.png", ""),
            (600, None, ""),
            (800, "2_hpg_shepherding_step_0800.png", ""),
            (966, "2_hpg_shepherding_step_0966.png", ""),
        ],
    },
    {
        "name": "Outmost Push",
        "result": "1000-step limit",
        "success": False,
        "panels": [
            (0, "3_outmost_push_step_0000.png", ""),
            (200, "3_outmost_push_step_0200.png", ""),
            (400, "3_outmost_push_step_0400.png", ""),
            (600, None, ""),
            (800, "3_outmost_push_step_0800.png", ""),
            (1000, "3_outmost_push_step_1000.png", ""),
        ],
    },
    {
        "name": "Single Mixed PPO",
        "result": "1000-step limit",
        "success": False,
        "panels": [
            (0, "4_single_mixed_step_0000.png", ""),
            (200, "4_single_mixed_step_0200.png", ""),
            (400, "4_single_mixed_step_0400.png", ""),
            (600, None, ""),
            (800, "4_single_mixed_step_0800.png", ""),
            (1000, "4_single_mixed_step_1000.png", ""),
        ],
    },
    {
        "name": "Strömbom Rule",
        "result": "1000-step limit",
        "success": False,
        "panels": [
            (0, "5_strombom_step_0000.png", ""),
            (200, "5_strombom_step_0200.png", ""),
            (400, "5_strombom_step_0400.png", ""),
            (600, None, ""),
            (800, "5_strombom_step_0800.png", ""),
            (1000, "5_strombom_step_1000.png", ""),
        ],
    },
]

METHOD_KEYS = {
    "Ours": "classifier_topk_target_policy",
    "HPG": "hpg_shepherding_policy",
    "Outmost Push": "outmost_push_rule",
    "Single Mixed PPO": "single_mixed_policy",
    "Strömbom Rule": "strombom_rule",
}

SLIDE_W = 13.333
SLIDE_H = 9.82
AXIS_X0 = 2.38
AXIS_X1 = 12.55
AXIS_Y = 0.47
ROW_Y0 = 1.22
ROW_PITCH = 1.48
PANEL_SIZE = 1.16

INK = "20262D"
MUTED = "69727B"
LIGHT = "C9CED3"
BLUE = "27699F"
ORANGE = "D66F1E"
SHEEP_TRACE = "82919C"
CORE_TRACE = "53616D"
BASELINE = "9B3A36"
GOAL_FILL = "F8E8E2"
GOAL_EDGE = "EDB9AC"
GREEN = "4F875C"
RED = "B5504A"
WHITE = "FFFFFF"


def rgb(value: str) -> RGBColor:
    return RGBColor.from_string(value)


def clear_effects(shape) -> None:
    style = shape._element.find(qn("p:style"))
    if style is not None:
        shape._element.remove(style)
    sp_pr = getattr(shape._element, "spPr", None)
    if sp_pr is None:
        return
    effect_list = sp_pr.find(qn("a:effectLst"))
    if effect_list is not None:
        sp_pr.remove(effect_list)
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
    bold: bool = False,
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
    paragraph.line_spacing = 0.92
    run = paragraph.add_run()
    run.text = text
    run.font.name = "Arial"
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = rgb(color)
    return box


def add_line(
    slide,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    color: str,
    width: float,
    name: str,
):
    line = slide.shapes.add_connector(
        MSO_CONNECTOR.STRAIGHT,
        Inches(x1),
        Inches(y1),
        Inches(x2),
        Inches(y2),
    )
    name_shape(line, name)
    line.line.color.rgb = rgb(color)
    line.line.width = Pt(width)
    return line


def time_x(step: int) -> float:
    return AXIS_X0 + step / 1000.0 * (AXIS_X1 - AXIS_X0)


def configure_panel_rendering() -> None:
    if not ARIAL.exists():
        raise FileNotFoundError(f"Arial font is required at {ARIAL}")
    font_manager.fontManager.addfont(str(ARIAL))
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial"],
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "svg.fonttype": "none",
        }
    )


def blend_color(color: str, progress: np.ndarray, early_white: float) -> np.ndarray:
    base = np.asarray(to_rgba(color), dtype=float)
    white = np.ones(4, dtype=float)
    start = early_white * white + (1.0 - early_white) * base
    return start[None, :] + progress[:, None] * (base - start)[None, :]


def add_raw_gradient(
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
            colors=blend_color(color, progress, early_white),
            linewidths=linewidth,
            capstyle="butt",
            joinstyle="miter",
            zorder=zorder,
        )
    )


def render_missing_panel(
    method: str,
    step: int,
    method_trace: pd.DataFrame,
    result: pd.Series,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    output: Path,
) -> Path:
    frame = method_trace.loc[method_trace["step"].eq(step)]
    history = method_trace.loc[method_trace["step"].le(step)]
    fig = plt.figure(figsize=(2.2, 2.2), dpi=420)
    ax = fig.add_axes([0.018, 0.018, 0.964, 0.964])
    ax.add_patch(
        Circle(
            (float(result["goal_x"]), float(result["goal_y"])),
            float(result["goal_radius"]),
            facecolor="#F8D7CD",
            edgecolor="#EDB9AC",
            linewidth=0.55,
            alpha=0.54,
            zorder=0,
        )
    )

    for _, entity_history in history.loc[history["entity"].eq("sheep")].groupby(
        "entity_id", sort=True
    ):
        add_raw_gradient(
            ax,
            entity_history.sort_values("step")[["x", "y"]].to_numpy(float),
            "#82919C",
            linewidth=0.24,
            zorder=1,
            early_white=0.95,
        )
    core = history.loc[history["entity"].eq("core")].sort_values("step")
    add_raw_gradient(
        ax,
        core[["x", "y"]].to_numpy(float),
        "#53616D",
        linewidth=0.46,
        zorder=2,
        early_white=0.90,
    )
    for _, entity_history in history.loc[history["entity"].eq("herder")].groupby(
        "entity_id", sort=True
    ):
        add_raw_gradient(
            ax,
            entity_history.sort_values("step")[["x", "y"]].to_numpy(float),
            "#9B3A36",
            linewidth=0.82,
            zorder=3,
            early_white=0.88,
        )

    sheep = frame.loc[frame["entity"].eq("sheep")]
    herders = frame.loc[frame["entity"].eq("herder")]
    ax.scatter(sheep["x"], sheep["y"], s=4.2, color="#7999C8", edgecolors="none", zorder=4)
    ax.scatter(herders["x"], herders["y"], s=9.0, color="#9B3A36", edgecolors="none", zorder=5)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(False)
    ax.tick_params(bottom=False, left=False, labelbottom=False, labelleft=False)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.65)
        spine.set_color("#20262D")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=420, facecolor="white")
    plt.close(fig)
    return output


def prepare_panel(source_name: str, output_name: str, border_color: str | None) -> Path:
    source = SOURCE_PANELS / source_name
    output = PANEL_DIR / output_name
    if not source.exists():
        raise FileNotFoundError(source)
    PANEL_DIR.mkdir(parents=True, exist_ok=True)
    if border_color is None:
        shutil.copyfile(source, output)
        return output

    image = Image.open(source).convert("RGB")
    draw = ImageDraw.Draw(image)
    border_px = max(12, round(image.width * 0.017))
    color = f"#{border_color}"
    for offset in range(border_px):
        draw.rectangle(
            [offset, offset, image.width - 1 - offset, image.height - 1 - offset],
            outline=color,
            width=1,
        )
    image.save(output, dpi=(420, 420))
    return output


def add_status_legend(slide, x: float, y: float, color: str, label: str, name: str):
    swatch = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE,
        Inches(x),
        Inches(y),
        Inches(0.18),
        Inches(0.14),
    )
    name_shape(swatch, f"{name}_border")
    swatch.fill.background()
    swatch.line.color.rgb = rgb(color)
    swatch.line.width = Pt(1.8)
    add_text(
        slide,
        label,
        x + 0.25,
        y - 0.04,
        1.25,
        0.22,
        size=10.0,
        align=PP_ALIGN.LEFT,
        name=f"{name}_text",
    )


def add_line_legend(slide, x: float, y: float, color: str, label: str, width: float, name: str):
    add_line(
        slide,
        x,
        y + 0.11,
        x + 0.22,
        y + 0.11,
        color=color,
        width=1.15,
        name=f"{name}_line",
    )
    add_text(
        slide,
        label,
        x + 0.28,
        y,
        width - 0.28,
        0.22,
        size=9.4,
        align=PP_ALIGN.LEFT,
        name=f"{name}_text",
    )


def add_goal_legend(slide, x: float, y: float, label: str, width: float):
    swatch = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE,
        Inches(x),
        Inches(y + 0.04),
        Inches(0.18),
        Inches(0.14),
    )
    name_shape(swatch, "Legend_goal_region_swatch")
    swatch.fill.solid()
    swatch.fill.fore_color.rgb = rgb(GOAL_FILL)
    swatch.line.color.rgb = rgb(GOAL_EDGE)
    swatch.line.width = Pt(0.65)
    add_text(
        slide,
        label,
        x + 0.26,
        y,
        width - 0.26,
        0.22,
        size=9.4,
        align=PP_ALIGN.LEFT,
        name="Legend_goal_region_text",
    )


def export() -> Path:
    configure_panel_rendering()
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
    slide.background.fill.fore_color.rgb = rgb(WHITE)

    add_text(
        slide,
        "Simulation step",
        AXIS_X0,
        0.04,
        AXIS_X1 - AXIS_X0,
        0.25,
        size=12.5,
        bold=True,
        name="Time_axis_label",
    )
    add_line(
        slide,
        AXIS_X0,
        AXIS_Y,
        AXIS_X1,
        AXIS_Y,
        color=MUTED,
        width=0.9,
        name="Time_axis",
    )
    for tick in (0, 200, 400, 600, 800, 1000):
        x = time_x(tick)
        add_line(
            slide,
            x,
            AXIS_Y - 0.055,
            x,
            AXIS_Y + 0.055,
            color=MUTED,
            width=0.8,
            name=f"Time_tick_{tick}",
        )
        add_text(
            slide,
            str(tick),
            x - 0.26,
            AXIS_Y + 0.08,
            0.52,
            0.20,
            size=10.2,
            color=MUTED,
            name=f"Time_tick_{tick}_label",
        )

    for row, method in enumerate(METHODS):
        row_y = ROW_Y0 + row * ROW_PITCH
        label_color = BLUE if method["name"] == "Ours" else INK
        add_text(
            slide,
            f"{method['name']}\n{method['result']}",
            0.16,
            row_y + 0.25,
            1.58,
            0.58,
            size=11.8,
            color=label_color,
            bold=method["name"] == "Ours",
            align=PP_ALIGN.LEFT,
            name=f"Row_{row + 1}_method_label",
        )

        final_index = len(method["panels"]) - 1
        for panel_index, (step, source_name, role) in enumerate(method["panels"]):
            center_x = time_x(step)
            panel_x = center_x - PANEL_SIZE / 2
            final = panel_index == final_index
            border = (GREEN if method["success"] else RED) if final else None
            output_name = f"row_{row + 1}_{method['name'].lower().replace(' ', '_')}_step_{step:04d}.png"
            if source_name is None:
                method_key = METHOD_KEYS[method["name"]]
                method_trace = traces.loc[traces["method"].eq(method_key)].copy()
                panel_file = render_missing_panel(
                    method_key,
                    step,
                    method_trace,
                    summary.loc[method_key],
                    xlim,
                    ylim,
                    PANEL_DIR / output_name,
                )
            else:
                panel_file = prepare_panel(source_name, output_name, border)

            title = f"Step {step}" if not role else f"Step {step}\n{role}"
            title_h = 0.39 if role else 0.24
            add_text(
                slide,
                title,
                panel_x - 0.05,
                row_y - title_h - 0.025,
                PANEL_SIZE + 0.10,
                title_h,
                size=10.5,
                color=INK,
                name=f"Row_{row + 1}_step_{step}_title",
            )
            picture = slide.shapes.add_picture(
                str(panel_file),
                Inches(panel_x),
                Inches(row_y),
                Inches(PANEL_SIZE),
                Inches(PANEL_SIZE),
            )
            name_shape(picture, f"Row_{row + 1}_step_{step}_trajectory_panel")

    trajectory_legend_y = SLIDE_H - 0.92
    legend_items = [
        ("line", SHEEP_TRACE, "Sheep trajectories", 1.68, "Legend_sheep"),
        ("line", CORE_TRACE, "Flock center", 1.37, "Legend_flock_center"),
        ("line", BLUE, "Ours: Drive", 1.34, "Legend_drive"),
        ("line", ORANGE, "Ours: Collect", 1.44, "Legend_collect"),
        ("line", BASELINE, "Baselines: Herder", 1.68, "Legend_baseline"),
        ("goal", GOAL_FILL, "Goal region", 1.18, "Legend_goal"),
    ]
    legend_x = (SLIDE_W - sum(item[3] for item in legend_items)) / 2
    for kind, color, label, item_width, name in legend_items:
        if kind == "goal":
            add_goal_legend(slide, legend_x, trajectory_legend_y, label, item_width)
        else:
            add_line_legend(slide, legend_x, trajectory_legend_y, color, label, item_width, name)
        legend_x += item_width

    status_y = SLIDE_H - 0.42
    add_status_legend(slide, 4.25, status_y, GREEN, "Completed", "Legend_completed")
    add_status_legend(slide, 5.90, status_y, RED, "Not completed", "Legend_not_completed")
    add_text(
        slide,
        "Panels are positioned by their actual simulation step.",
        7.68,
        status_y - 0.04,
        3.95,
        0.22,
        size=9.6,
        color=MUTED,
        align=PP_ALIGN.LEFT,
        name="Timeline_note",
    )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(OUTPUT)
    return OUTPUT


if __name__ == "__main__":
    print(export())
