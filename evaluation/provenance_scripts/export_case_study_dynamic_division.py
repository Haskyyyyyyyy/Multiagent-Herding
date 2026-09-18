#!/usr/bin/env python3
"""Reproduce and plot one matched multi-Herder case study for the paper.

The case is first selected from the accepted r50 evaluation using a matched
Outmost-Push seed, then every displayed method is replayed from exactly the
same reset seed.  This script records raw simulator states only; it does not
smooth, resample, or interpolate trajectories.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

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
OUT = LAB / "experiments" / "paper_final_new_head_8.22" / "case_study_dynamic_division" / "selected_H2_S30_O3_seed15762525"
SKILL = Path("/home/im3group/.codex/skills/blue-green-plot/scripts")
FONT = Path("/home/im3group/.local/share/fonts/Arial.ttf")
sys.path.insert(0, str(SKILL))
sys.path.insert(0, str(LAB))

from plot_config import PlotConfig, apply_axis_style, save_figure, setup_matplotlib  # noqa: E402
import herding_classifier_router_eval as ev  # noqa: E402


CASE = {
    "case_id": 0,
    "repeat_idx": 0,
    "episode_seed": 15762525,
    "num_herders": 2,
    "num_sheep": 30,
    "num_outliers": 3,
    "num_outlier_sheep": 8,
    "num_outlier_groups": 3,
    "outlier_group_sizes": "2,3,3",
}

MODEL = LAB / "successful design" / "dynamic_role_owner_target_accept_8.21" / "models"
DRIVE = MODEL / "drive_ck11370.pt"
COLLECT = MODEL / "checkpoint_960.pt"
CLASSIFIER = MODEL / "real_classifier.pt"
HEAD = MODEL / "best_visibility_assignment_net.pt"

INK = "#1F252C"
SHEEP_EARLY = "#E4E9ED"
SHEEP_LATE = "#758692"
CORE_EARLY = "#D3DCE2"
CORE_LATE = "#5B6974"
DRIVE_BLUE = "#27699F"
COLLECT_ORANGE = "#D66F1E"
HPG_GREEN = "#2A9D78"
OUTMOST_PURPLE = "#8064A2"
MIXED_ORANGE = "#D9862E"
STROMBOM_GRAY = "#555C63"
BASELINE_HERDER = "#9B3A36"

METHODS = [
    ("classifier_topk_target_policy", "Ours", DRIVE_BLUE),
    ("hpg_shepherding_policy", "HPG", HPG_GREEN),
    ("outmost_push_rule", "Outmost Push", OUTMOST_PURPLE),
    ("single_mixed_policy", "Single Mixed PPO", MIXED_ORANGE),
    ("strombom_rule", "Strombom Rule", STROMBOM_GRAY),
]


def configure() -> None:
    if not FONT.exists():
        raise FileNotFoundError(f"Arial font is required at {FONT}")
    font_manager.fontManager.addfont(str(FONT))
    setup_matplotlib()
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial"],
        "font.size": 8.0,
        "axes.titlesize": 8.8,
        "axes.titleweight": "normal",
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "legend.fontsize": 7.2,
        "axes.linewidth": 0.7,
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
    })
    PlotConfig.OUTPUT_DPI = 600


def eval_args() -> SimpleNamespace:
    """Arguments shared with the accepted 8.19 evaluation command."""
    return SimpleNamespace(
        base_sheep=20,
        base_arena_size=15.0,
        base_goal_radius=3.0,
        arena_scale_power=0.5,
        goal_scale_power=0.6,
        goal_radius_extra_per_sheep=0.0,
        max_steps=1000,
        sheep_dynamics_profile="current",
        sheep_dynamics_overrides="",
    )


def make_policies() -> dict[str, object]:
    """Instantiate exactly the five policies used in the case re-evaluation."""
    rule = ev.RulePolicies(
        collect_threshold=1.25,
        behind_distance=1.2,
        outmost_push_distance=0.4,
        outmost_distance_weight=0.36,
        outmost_switching_penalty=0.10,
        outmost_quantile=0.45,
        outmost_hull_bonus=0.0,
        outmost_mode="distributed_local",
        outmost_sensing_radius=3.0,
        outmost_overlap_radius=3.0,
        outmost_overlap_weight=1.0,
        outmost_steering_weight=3.0,
    )
    ours = ev.ClassifierTopKTargetRouterPolicy(
        classifier_script="herding_role_classifier.py",
        classifier_run_dir="role_classifier_runs/unused",
        drive_ckpt=str(DRIVE),
        collect_ckpt=str(COLLECT),
        device="cpu",
        role_encoder_kind="real_entity",
        real_classifier_ckpt=str(CLASSIFIER),
        real_classifier_compat_mode="real_full",
        real_classifier_latent_dim=192,
        real_classifier_outlier_visibility_radius=0.0,
        real_classifier_outlier_visibility_mode="learned_owner",
        real_classifier_learned_visibility_ckpt=str(HEAD),
        real_classifier_sort_visible_outliers_by_distance=True,
        budget_mode="independent_owner_target",
        p_collect_threshold=0.5,
        p_collect_logit_scale=1.0,
        p_collect_bias=0.0,
        no_classifier_p_collect=0.0,
        p_collect_margin_threshold=0.0,
        classifier_update_period=1,
        role_decode="p_collect",
        pca_decoder_ref_steps=180,
        pca_decoder_stride=2,
        gate_mode="none",
        gate_threshold=0.5,
        gate_collect_if="below",
        gate_collect_p=0.5,
        gate_lock_initial=False,
        max_collect=0,
        min_drive_herders=0,
        classifier_shuffle="none",
        score_mode="p_collect",
        scorer_ckpt="",
        gate_scorer_ckpt="",
        gate_feature_profile="full",
        dedup_keep="nearest",
        option_hold_steps=1,
        hold_until_complete=True,
        collect_once_after_complete=False,
        collect_once_min_confidence=0.0,
        collect_complete_dist=1.35,
        max_lock_steps=200,
        target_conditioned_collect=True,
        mask_drive_outlier_inputs=True,
        noinfo_sample_ablation=False,
    )
    hpg = ev.HPGShepherdingPolicy(
        hpg_script=ev.DEFAULT_HPG_SCRIPT,
        driver_ckpt=ev.DEFAULT_HPG_DRIVER_CKPT,
        selector_ckpt=ev.DEFAULT_HPG_SELECTOR_CKPT,
        device="cpu",
        target_hold_steps=20,
        lr=5e-4,
        driver_entropy_coef=0.0,
        driver_init_log_std=-1.0,
        selector_entropy_coef=0.0,
        action_mode="vector",
    )
    mixed = ev.SingleMixedPolicy(str(LAB / ev.DEFAULT_MIXED_CKPT), "cpu")
    return {
        "classifier_topk_target_policy": ours,
        "hpg_shepherding_policy": hpg,
        "outmost_push_rule": rule,
        "single_mixed_policy": mixed,
        "strombom_rule": rule,
    }


def step_policy(method: str, policy: object, env: object, obs: list[dict[str, np.ndarray]]) -> tuple[np.ndarray, str]:
    if method == "outmost_push_rule":
        return policy.outmost_push(env)
    if method == "strombom_rule":
        return policy.strombom(env)
    return policy.act(env, obs)


def policy_reset(policy: object, env: object) -> None:
    if hasattr(policy, "reset"):
        policy.reset(env)


def trace_one(method: str, policy: object, cfg: SimpleNamespace) -> tuple[pd.DataFrame, dict[str, object]]:
    ev.set_seed(CASE["episode_seed"])
    scale, arena_size, goal_radius = ev.compute_scaled_params_from_args(CASE["num_sheep"], cfg)
    env = ev.create_skill_env(CASE["num_herders"], arena_size=arena_size, max_steps=cfg.max_steps)
    obs = ev.reset_env_for_case(env, CASE)
    ev.apply_scaled_env_post_reset(env, arena_size=arena_size, goal_radius=goal_radius)
    ev.apply_sheep_dynamics_overrides(env, cfg)
    policy_reset(policy, env)

    # Match the evaluator exactly: it probes the policy once after reset to
    # initialize stateful target/role selection before applying any action.
    _unused_actions, _first_mode = step_policy(method, policy, env, obs)

    rows: list[dict[str, object]] = []
    done = False
    info: dict[str, object] = {"success": False}
    step = 0
    last_skills = np.zeros((CASE["num_herders"],), dtype=np.int64)
    last_mode = "drive"
    while not done and step < cfg.max_steps:
        summary = ev.get_summary(env)
        part = summary["partition"]
        sheep = np.asarray(part.get("sheep_positions", []), dtype=np.float32).reshape((-1, 2))
        sheep_ids = np.asarray(part.get("sheep_ids", np.arange(len(sheep))), dtype=np.int64).reshape(-1)
        dogs = np.asarray(summary.get("dog_positions", []), dtype=np.float32).reshape((-1, 2))
        core = np.asarray(part.get("core_centroid", np.zeros(2)), dtype=np.float32).reshape(2)

        actions, mode = step_policy(method, policy, env, obs)
        skills = np.asarray(getattr(policy, "last_skill_ids", last_skills), dtype=np.int64).reshape(-1)
        if skills.size != len(dogs):
            skills = np.zeros((len(dogs),), dtype=np.int64)
        p_collect = np.asarray(getattr(policy, "last_p_collect", np.full((len(dogs),), np.nan)), dtype=np.float32).reshape(-1)
        if p_collect.size != len(dogs):
            p_collect = np.full((len(dogs),), np.nan, dtype=np.float32)

        for sheep_id, pos in zip(sheep_ids, sheep):
            rows.append({"method": method, "step": step, "entity": "sheep", "entity_id": int(sheep_id), "x": float(pos[0]), "y": float(pos[1]), "skill": -1, "p_collect": np.nan, "mode": mode})
        rows.append({"method": method, "step": step, "entity": "core", "entity_id": 0, "x": float(core[0]), "y": float(core[1]), "skill": -1, "p_collect": np.nan, "mode": mode})
        for idx, pos in enumerate(dogs):
            rows.append({"method": method, "step": step, "entity": "herder", "entity_id": idx, "x": float(pos[0]), "y": float(pos[1]), "skill": int(skills[idx]), "p_collect": float(p_collect[idx]), "mode": mode})

        obs, _, done, info = env.step(actions)
        step += 1
        last_skills = skills.copy()
        last_mode = mode

    summary = ev.get_summary(env)
    part = summary["partition"]
    sheep = np.asarray(part.get("sheep_positions", []), dtype=np.float32).reshape((-1, 2))
    sheep_ids = np.asarray(part.get("sheep_ids", np.arange(len(sheep))), dtype=np.int64).reshape(-1)
    dogs = np.asarray(summary.get("dog_positions", []), dtype=np.float32).reshape((-1, 2))
    core = np.asarray(part.get("core_centroid", np.zeros(2)), dtype=np.float32).reshape(2)
    for sheep_id, pos in zip(sheep_ids, sheep):
        rows.append({"method": method, "step": step, "entity": "sheep", "entity_id": int(sheep_id), "x": float(pos[0]), "y": float(pos[1]), "skill": -1, "p_collect": np.nan, "mode": last_mode})
    rows.append({"method": method, "step": step, "entity": "core", "entity_id": 0, "x": float(core[0]), "y": float(core[1]), "skill": -1, "p_collect": np.nan, "mode": last_mode})
    for idx, pos in enumerate(dogs):
        rows.append({"method": method, "step": step, "entity": "herder", "entity_id": idx, "x": float(pos[0]), "y": float(pos[1]), "skill": int(last_skills[idx]), "p_collect": np.nan, "mode": last_mode})

    metrics = summary["metrics"]
    result = {
        "method": method,
        "success": bool(info.get("success", False)),
        "steps": int(step),
        "final_goal_dist": float(metrics.get("goal_dist", np.nan)),
        "final_outlier_count": int(metrics.get("outlier_count", -1)),
        "goal_x": float(np.asarray(getattr(env.env, "goal_point", [0.0, 0.0]))[0]),
        "goal_y": float(np.asarray(getattr(env.env, "goal_point", [0.0, 0.0]))[1]),
        "goal_radius": float(goal_radius),
        "arena_size": float(arena_size),
    }
    return pd.DataFrame(rows), result


def blend(color: str, progress: np.ndarray, early_white: float = 0.90) -> np.ndarray:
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
    early_white: float = 0.90,
) -> None:
    points = np.asarray(points, dtype=float)
    points = points[np.isfinite(points).all(axis=1)]
    if len(points) < 2:
        return
    segments = np.stack([points[:-1], points[1:]], axis=1)
    progress = np.linspace(0.0, 1.0, len(segments))
    ax.add_collection(LineCollection(segments, colors=blend(color, progress, early_white), linewidths=linewidth, capstyle="butt", joinstyle="miter", zorder=zorder))


def role_gradient(ax: plt.Axes, frame: pd.DataFrame, zorder: int) -> None:
    points = frame[["x", "y"]].to_numpy(float)
    if len(points) < 2:
        return
    segments = np.stack([points[:-1], points[1:]], axis=1)
    progress = np.linspace(0.0, 1.0, len(segments))
    skills = frame["skill"].to_numpy(int)[:-1]
    colors = np.empty((len(segments), 4), dtype=float)
    for skill_id in np.unique(skills):
        mask = skills == skill_id
        colors[mask] = blend(COLLECT_ORANGE if int(skill_id) > 0 else DRIVE_BLUE, progress[mask], early_white=0.88)
    ax.add_collection(LineCollection(segments, colors=colors, linewidths=1.22, capstyle="butt", joinstyle="miter", zorder=zorder))


def style_map_axis(ax: plt.Axes) -> None:
    apply_axis_style(ax)
    ax.grid(False)
    ax.tick_params(bottom=False, left=False, labelbottom=False, labelleft=False)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.70)
        spine.set_color(INK)
    ax.set_aspect("equal", adjustable="box")


def draw_goal(ax: plt.Axes, goal: np.ndarray, radius: float) -> None:
    ax.add_patch(Circle(goal, radius, facecolor="#F8D7CD", edgecolor="#EDC1B6", lw=0.65, alpha=0.70, zorder=0))


def plot_case_study(traces: pd.DataFrame, summary: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.55), constrained_layout=False)
    all_points = traces.loc[:, ["x", "y"]].to_numpy(float)
    lo = np.nanmin(all_points, axis=0)
    hi = np.nanmax(all_points, axis=0)
    span = float(np.max(hi - lo))
    margin = max(1.0, 0.055 * span)
    xlim = (float(lo[0] - margin), float(hi[0] + margin))
    ylim = (float(lo[1] - margin), float(hi[1] + margin))

    summary_map = summary.set_index("method").to_dict("index")
    method_label = {method: label for method, label, _ in METHODS}
    for index, (ax, (method, _, _)) in enumerate(zip(axes.flat, METHODS)):
        sub = traces.loc[traces.method.eq(method)]
        for _, sheep in sub.loc[sub.entity.eq("sheep")].groupby("entity_id", sort=True):
            raw_gradient(ax, sheep.sort_values("step")[["x", "y"]].to_numpy(), SHEEP_LATE, 0.34, 1, early_white=0.94)
        core = sub.loc[sub.entity.eq("core")].sort_values("step")
        raw_gradient(ax, core[["x", "y"]].to_numpy(), CORE_LATE, 0.68, 2, early_white=0.88)
        for _, herder in sub.loc[sub.entity.eq("herder")].groupby("entity_id", sort=True):
            herder = herder.sort_values("step")
            if method == "classifier_topk_target_policy":
                role_gradient(ax, herder, 4)
            else:
                raw_gradient(ax, herder[["x", "y"]].to_numpy(), BASELINE_HERDER, 1.12, 4, early_white=0.88)
        result = summary_map[method]
        draw_goal(ax, np.asarray([result["goal_x"], result["goal_y"]]), float(result["goal_radius"]))
        outcome = "success" if bool(result["success"]) else "not completed"
        title_color = DRIVE_BLUE if method == "classifier_topk_target_policy" else INK
        ax.set_title(f"{method_label[method]}\n{outcome} | {int(result['steps'])} steps", color=title_color, pad=4)
        if method == "classifier_topk_target_policy":
            ax.text(0.03, 0.035, "Collect $\\rightarrow$ Drive", transform=ax.transAxes, color=INK, fontsize=6.7, va="bottom")
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        style_map_axis(ax)
        ax.text(-0.12, 1.06, "abcde"[index], transform=ax.transAxes, fontsize=10.2, fontweight="bold", color=INK, va="top")

    legend = [
        Line2D([], [], color=SHEEP_LATE, lw=1.0, label="Sheep trajectories: early $\\rightarrow$ late"),
        Line2D([], [], color=CORE_LATE, lw=1.1, label="Flock center"),
        Line2D([], [], color=DRIVE_BLUE, lw=1.35, label="Ours: Drive"),
        Line2D([], [], color=COLLECT_ORANGE, lw=1.35, label="Ours: Collect"),
        Line2D([], [], color=BASELINE_HERDER, lw=1.35, label="Other methods: Herder"),
        Patch(facecolor="#F8D7CD", edgecolor="#EDC1B6", label="Goal region"),
    ]
    legend_ax = axes.flat[5]
    legend_ax.axis("off")
    legend_ax.text(0.04, 0.90, "Matched initial scenario", transform=legend_ax.transAxes, fontsize=8.0, color=INK, va="top")
    legend_ax.legend(handles=legend, loc="upper left", bbox_to_anchor=(0.03, 0.79), frameon=False, handlelength=1.9, labelspacing=0.80, borderaxespad=0.0)
    fig.subplots_adjust(left=0.04, right=0.995, bottom=0.06, top=0.95, hspace=0.34, wspace=0.23)
    base = OUT / "figures" / "fig10_case_study_all_methods"
    base.parent.mkdir(parents=True, exist_ok=True)
    save_figure(fig, str(base), formats=("png", "svg"))
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def summarize_ours_roles(traces: pd.DataFrame) -> list[dict[str, object]]:
    herders = traces.loc[
        traces.method.eq("classifier_topk_target_policy") & traces.entity.eq("herder")
    ].pivot(index="step", columns="entity_id", values="skill").sort_index().fillna(0).astype(int)
    patterns = herders.apply(lambda row: "".join("C" if value > 0 else "D" for value in row), axis=1)
    runs: list[dict[str, object]] = []
    start = int(patterns.index[0])
    current = str(patterns.iloc[0])
    for step, pattern in patterns.iloc[1:].items():
        if str(pattern) != current:
            runs.append({"start_step": start, "end_step": int(step) - 1, "roles": current})
            start = int(step)
            current = str(pattern)
    runs.append({"start_step": start, "end_step": int(patterns.index[-1]), "roles": current})
    return runs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-existing", action="store_true", help="Regenerate the figure from the existing raw trajectory CSV without rerunning policies.")
    args = parser.parse_args()
    configure()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.plot_existing:
        traces = pd.read_csv(OUT / "trajectory_points.csv")
        summary = pd.read_csv(OUT / "case_study_summary.csv")
        plot_case_study(traces, summary)
        print(f"Regenerated figure from existing trajectories in {OUT}")
        return
    cfg = eval_args()
    policies = make_policies()
    trace_frames = []
    results = []
    for method, _, _ in METHODS:
        trace, result = trace_one(method, policies[method], cfg)
        trace_frames.append(trace)
        results.append(result)
        print(f"{method}: success={int(result['success'])}, steps={result['steps']}")
    traces = pd.concat(trace_frames, ignore_index=True)
    summary = pd.DataFrame(results)
    traces.to_csv(OUT / "trajectory_points.csv", index=False)
    summary.to_csv(OUT / "case_study_summary.csv", index=False)
    manifest = {
        "purpose": "Qualitative matched case study only; aggregate r50 evaluation remains the quantitative evidence.",
        "case": CASE,
        "protocol": "All five methods were replayed from the same reset seed and current-dynamics configuration.",
        "accepted_method": {
            "drive": str(DRIVE),
            "collect": str(COLLECT),
            "classifier": str(CLASSIFIER),
            "visibility_head": str(HEAD),
            "p_collect_threshold": 0.5,
            "budget_mode": "independent_owner_target",
            "hold_until_collect_complete": True,
        },
        "trajectory_processing": "Raw simulator positions at every environment step; no smoothing, interpolation, or resampling.",
        "ours_role_runs": summarize_ours_roles(traces),
        "role_key": "Each two-character string is ordered by Herder index; C=Collect and D=Drive.",
        "results": results,
    }
    (OUT / "README.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    plot_case_study(traces, summary)
    print(f"Wrote matched case study to {OUT}")


if __name__ == "__main__":
    main()
