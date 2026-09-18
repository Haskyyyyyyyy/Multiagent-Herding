import argparse
import copy
import itertools
import json
import math
import os
import random
import subprocess
import sys
import traceback
from dataclasses import asdict, dataclass
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import imageio.v2 as imageio
import matplotlib.pyplot as plt
import multiprocessing as mp
import numpy as np
import pandas as pd
import torch

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(_THIS_DIR)
sys.path.append(os.path.dirname(_THIS_DIR))
sys.path.append(os.path.dirname(os.path.dirname(_THIS_DIR)))

def _import_from_candidates(module_name: str, candidates: Sequence[str]):
    import importlib.util
    for path in candidates:
        if os.path.exists(path):
            spec = importlib.util.spec_from_file_location(module_name, path)
            if spec is None or spec.loader is None:
                continue
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    raise FileNotFoundError(f"Could not find any candidate file for {module_name}: {candidates}")


def resolve_file_path(path: str, desc: str = "file") -> str:
    candidates = [
        path,
        os.path.join(_THIS_DIR, path),
        os.path.join(os.path.dirname(_THIS_DIR), path),
        os.path.join(os.path.dirname(os.path.dirname(_THIS_DIR)), path),
    ]
    for candidate in candidates:
        if candidate and os.path.exists(candidate):
            return candidate
    raise FileNotFoundError(f"Cannot find {desc}: {path}. Tried: {candidates}")


skill = _import_from_candidates(
    "herding_marl_sb3_skill_dyn",
    [
        os.path.join(_THIS_DIR, "herding_marl_sb3_skill.py"),
        os.path.join(_THIS_DIR, "herding_marl_sb3_skill(4).py"),
        os.path.join(_THIS_DIR, "herding_marl_sb3_skill(1).py"),
    ],
)

minimal = _import_from_candidates(
    "herding_marl_sb3_minimal_baseline_dyn",
    [
        os.path.join(_THIS_DIR, "herding_marl_sb3_minimal_baseline.py"),
        os.path.join(_THIS_DIR, "herding_marl_sb3_minimal_baseline(8).py"),
        os.path.join(_THIS_DIR, "herding_marl_sb3_minimal_baseline(9).py"),
    ],
)


aligned = _import_from_candidates(
    "herding_marl_sb3_aligned_dyn",
    [
        os.path.join(_THIS_DIR, "herding_marl_sb3_aligned.py"),
        os.path.join(_THIS_DIR, "herding_marl_sb3_aligned(2).py"),
        os.path.join(_THIS_DIR, "herding_marl_sb3_aligned(1).py"),
    ],
)


DEFAULT_DRIVE_CKPT = "models/ours/drive_skill_v2.pt"
DEFAULT_COLLECT_CKPT = "models/ours/collect_skill_v2.pt"
DEFAULT_MIXED_CKPT = "models/baselines/single_mixed_ppo.pt"
DEFAULT_HYBRID_DRIVE_CKPT = DEFAULT_DRIVE_CKPT
DEFAULT_HYBRID_COLLECT_CKPT = DEFAULT_COLLECT_CKPT
DEFAULT_JOINT_ROUTER_CKPT = (
    "router_runs/router_counterfactual_7.28-135p_changed_teacher_cycle_from123c_commitlockH20_h19CollectO23Exact96/"
    "models/joint_router_best_success.pt"
)
DEFAULT_JOINT_ROUTER_SCRIPT = "herding_joint_router_train.py"
DEFAULT_REAL_CLASSIFIER_CKPT = "models/ours/real_behavior_classifier_v2.pt"
DEFAULT_HPG_SCRIPT = "src/herding_hpg_shepherding_train.py"
DEFAULT_HPG_DRIVER_CKPT = "models/baselines/hpg_driver.pt"
DEFAULT_HPG_SELECTOR_CKPT = "models/baselines/hpg_selector_main.pt"

REAL_LABEL_NAMES = ["drive", "collect"]
REAL_TOKEN_NAMES = ["dog", "core", "outlier_0", "outlier_1", "outlier_2", "goal"]
REAL_TOKEN_DIM = 8
VISIBILITY_PAIR_FEATURE_DIM = 16
EPS = 1e-8


class BinaryGateActorCriticEvalAdapter(torch.nn.Module):
    """Adapter for tiny PPO gate checkpoints that output two action logits."""

    def __init__(self, in_dim: int, hidden_dim: int):
        super().__init__()
        self.shared = torch.nn.Sequential(
            torch.nn.Linear(in_dim, hidden_dim),
            torch.nn.LayerNorm(hidden_dim),
            torch.nn.GELU(),
            torch.nn.Linear(hidden_dim, hidden_dim),
            torch.nn.GELU(),
        )
        self.pi = torch.nn.Linear(hidden_dim, 2)
        self.v = torch.nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.pi(self.shared(x))
        return (logits[:, 1] - logits[:, 0]).reshape(-1, 1)


class VisibilityAssignmentNet(torch.nn.Module):
    """Tiny pre-classifier network: score each (outlier group, Herder) pair."""

    def __init__(self, in_dim: int = VISIBILITY_PAIR_FEATURE_DIM, hidden_dim: int = 64):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(int(in_dim), int(hidden_dim)),
            torch.nn.LayerNorm(int(hidden_dim)),
            torch.nn.GELU(),
            torch.nn.Linear(int(hidden_dim), int(hidden_dim)),
            torch.nn.GELU(),
            torch.nn.Linear(int(hidden_dim), 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).reshape(-1)


@dataclass
class EpisodeResult:
    method: str
    case_id: int
    repeat_idx: int
    episode_seed: int
    num_herders: int
    num_sheep: int
    num_outliers: int
    num_outlier_sheep: int
    outlier_group_sizes: str
    scale: float
    arena_size: float
    goal_radius: float
    success: bool
    steps: int
    drive_steps: int
    collect_steps: int
    switches: int
    first_mode: str
    final_goal_dist: float
    final_max_radius: float
    final_outlier_count: int
    collect_ratio: float
    video_path: str
    dynamic_event_step: int = -1
    dynamic_injected_outliers: int = 0
    dynamic_first_collect_latency: int = -1
    dynamic_recovery_latency: int = -1


# =========================================================
# Seed / scaling
# =========================================================
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_scaled_params(
    n_sheep: int,
    base_sheep: int = 20,
    base_arena_size: float = 15.0,
    base_goal_radius: float = 3.0,
    arena_scale_power: float = 0.55,
    goal_scale_power: float = 0.45,
    goal_radius_extra_per_sheep: float = 0.0,
) -> Tuple[float, float, float]:
    ratio = max(float(n_sheep) / float(base_sheep), 1e-6)
    raw_scale = ratio ** float(arena_scale_power)
    scale = max(1.0, float(raw_scale))
    arena_size = float(base_arena_size) * scale
    goal_scale = max(1.0, ratio ** float(goal_scale_power))
    extra_radius = max(0.0, float(n_sheep) - float(base_sheep)) * max(0.0, float(goal_radius_extra_per_sheep))
    goal_radius = float(base_goal_radius) * goal_scale + extra_radius
    return scale, arena_size, goal_radius


def compute_scaled_params_from_args(n_sheep: int, args: SimpleNamespace) -> Tuple[float, float, float]:
    return compute_scaled_params(
        n_sheep,
        base_sheep=args.base_sheep,
        base_arena_size=args.base_arena_size,
        base_goal_radius=args.base_goal_radius,
        arena_scale_power=getattr(args, "arena_scale_power", 0.55),
        goal_scale_power=getattr(args, "goal_scale_power", 0.45),
        goal_radius_extra_per_sheep=getattr(args, "goal_radius_extra_per_sheep", 0.0),
    )


def parse_float_overrides(text: str) -> Dict[str, float]:
    overrides: Dict[str, float] = {}
    for item in str(text or "").split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"bad override '{item}', expected name=value")
        key, value = item.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"bad override '{item}', empty name")
        overrides[key] = float(value.strip())
    return overrides


SHEEP_DYNAMICS_PROFILES: Dict[str, Dict[str, float]] = {
    "current": {},
    # Mild realistic variability: small movement/heading perturbations without
    # making sheep explode. Useful as a robustness check against brittle rules.
    "mild_jitter": {
        "flock_noise_strength_relaxed": 0.014,
        "flock_noise_strength_threat": 0.034,
        "flock_wander_strength": 0.014,
        "flock_pressure_alignment_gain": 1.35,
    },
    # Threat-sensitive flock: herder pressure is stronger and more contagious,
    # while cohesion/retention still prevents complete fragmentation.
    "pressure_sensitive": {
        "flock_alert_dist": 4.8,
        "flock_panic_dist": 1.35,
        "flock_dog_alert_strength": 3.2,
        "flock_dog_panic_strength": 6.4,
        "flock_pressure_wave_gain": 0.95,
        "flock_pressure_away_strength": 0.34,
        "flock_noise_strength_threat": 0.033,
        "flock_threat_cohesion_scale": 4.8,
        "flock_threat_group_retention_strength": 0.36,
    },
    # Stronger disturbance: designed to expose over-pushing behavior, but still
    # bounded by increased flock retention.
    "jitter_pressure": {
        "flock_alert_dist": 4.9,
        "flock_panic_dist": 1.40,
        "flock_dog_alert_strength": 3.25,
        "flock_dog_panic_strength": 6.6,
        "flock_pressure_wave_gain": 1.05,
        "flock_pressure_away_strength": 0.36,
        "flock_pressure_alignment_gain": 1.25,
        "flock_noise_strength_relaxed": 0.014,
        "flock_noise_strength_threat": 0.040,
        "flock_wander_strength": 0.014,
        "flock_threat_cohesion_scale": 5.0,
        "flock_threat_group_retention_strength": 0.40,
    },
}


def get_sheep_dynamics_overrides(args: SimpleNamespace) -> Dict[str, float]:
    profile_name = str(getattr(args, "sheep_dynamics_profile", "current") or "current")
    if profile_name not in SHEEP_DYNAMICS_PROFILES:
        raise ValueError(f"unknown sheep dynamics profile: {profile_name}. Available: {sorted(SHEEP_DYNAMICS_PROFILES)}")
    overrides = dict(SHEEP_DYNAMICS_PROFILES[profile_name])
    overrides.update(parse_float_overrides(getattr(args, "sheep_dynamics_overrides", "")))
    return overrides


def apply_sheep_dynamics_overrides(env: skill.HerdingSkillEnv, args: SimpleNamespace) -> None:
    if getattr(env, "env", None) is None:
        return
    overrides = get_sheep_dynamics_overrides(args)
    for key, value in overrides.items():
        if not hasattr(env.env, key):
            raise AttributeError(f"sheep dynamics override '{key}' does not exist on HerdingEnv")
        setattr(env.env, key, float(value))


# =========================================================
# Geometry
# =========================================================
def norm_vec(v: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < eps:
        return np.zeros_like(v)
    return v / n


def perp_vec(v: np.ndarray) -> np.ndarray:
    return np.array([-v[1], v[0]], dtype=np.float32)


def wrap_angle(angle: float) -> float:
    return float((float(angle) + math.pi) % (2.0 * math.pi) - math.pi)


def angle_of(vec: np.ndarray) -> float:
    return float(math.atan2(float(vec[1]), float(vec[0])))


def angle_in_sector(phi: float, center: float, half_width: float) -> bool:
    return -float(half_width) < wrap_angle(float(phi) - float(center)) <= float(half_width)


def all_active_sheep_positions(summary: Dict[str, Any]) -> np.ndarray:
    part = summary["partition"]
    core = np.asarray(part.get("core_positions", np.zeros((0, 2), dtype=np.float32)), dtype=np.float32).reshape((-1, 2))
    out = np.asarray(part.get("outlier_positions", np.zeros((0, 2), dtype=np.float32)), dtype=np.float32).reshape((-1, 2))
    if core.shape[0] == 0:
        return out.astype(np.float32)
    if out.shape[0] == 0:
        return core.astype(np.float32)
    return np.concatenate([core, out], axis=0).astype(np.float32)


def clip_action(vec: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(vec, dtype=np.float32), -1.0, 1.0).astype(np.float32)


def covariance_ellipse_from_core(core_positions: np.ndarray, n_std: float = 2.0):
    if core_positions.shape[0] < 2:
        return None
    centroid = core_positions.mean(axis=0)
    centered = core_positions - centroid[None, :]
    cov = np.cov(centered.T, bias=True)
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    vals = vals[order]
    vecs = vecs[:, order]
    vals = np.maximum(vals, 1e-8)
    width = 2.0 * n_std * np.sqrt(vals[0])
    height = 2.0 * n_std * np.sqrt(vals[1])
    angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
    return centroid, width, height, angle


def convex_hull_indices_monotonic(points: np.ndarray) -> List[int]:
    if points.shape[0] <= 2:
        return list(range(points.shape[0]))

    order = sorted(range(points.shape[0]), key=lambda idx: (float(points[idx, 0]), float(points[idx, 1])))

    def cross(o: int, a: int, b: int) -> float:
        oa = points[a] - points[o]
        ob = points[b] - points[o]
        return float(oa[0] * ob[1] - oa[1] * ob[0])

    lower: List[int] = []
    for idx in order:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], idx) <= 0.0:
            lower.pop()
        lower.append(idx)

    upper: List[int] = []
    for idx in reversed(order):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], idx) <= 0.0:
            upper.pop()
        upper.append(idx)

    return sorted(set(lower[:-1] + upper[:-1]))


def outmost_push_scores(sheep_positions: np.ndarray, goal: np.ndarray, hull_bonus: float = 0.0) -> np.ndarray:
    if sheep_positions.shape[0] == 0:
        return np.zeros((0,), dtype=np.float32)
    scores = np.linalg.norm(sheep_positions - goal[None, :], axis=1).astype(np.float32)
    if float(hull_bonus) != 0.0:
        for idx in convex_hull_indices_monotonic(sheep_positions):
            scores[idx] += float(hull_bonus)
    return scores


def select_outmost_candidates(
    sheep_positions: np.ndarray,
    goal: np.ndarray,
    goal_radius: float,
    num_dogs: int,
    outmost_quantile: float = 0.45,
    hull_bonus: float = 0.0,
) -> np.ndarray:
    if sheep_positions.shape[0] == 0:
        return np.zeros((0,), dtype=np.int64)

    distances = np.linalg.norm(sheep_positions - goal[None, :], axis=1)
    active = distances > float(goal_radius)
    if not bool(np.any(active)):
        return np.zeros((0,), dtype=np.int64)

    scores = outmost_push_scores(sheep_positions, goal, hull_bonus=hull_bonus)
    threshold = float(np.quantile(scores[active], 1.0 - float(outmost_quantile)))
    candidates = np.flatnonzero(active & (scores >= threshold)).astype(np.int64)

    min_count = min(int(num_dogs), int(np.sum(active)))
    if candidates.shape[0] < min_count:
        order = np.argsort(scores)[::-1]
        candidates = np.asarray([idx for idx in order if active[idx]][:min_count], dtype=np.int64)
    return candidates


def outmost_drive_point(
    sheep_pos: np.ndarray,
    goal: np.ndarray,
    push_distance: float,
    arena_length: float,
    arena_width: float,
    margin: float = 0.30,
) -> np.ndarray:
    radial = norm_vec(sheep_pos - goal)
    if float(np.linalg.norm(radial)) < 1e-8:
        radial = np.array([1.0, 0.0], dtype=np.float32)
    point = sheep_pos + radial * float(push_distance)
    return np.asarray(
        [
            np.clip(point[0], margin, arena_length - margin),
            np.clip(point[1], margin, arena_width - margin),
        ],
        dtype=np.float32,
    )


def auction_outmost_assignment(costs: np.ndarray, candidates: np.ndarray, num_dogs: int) -> np.ndarray:
    assignments = np.full(int(num_dogs), -1, dtype=np.int64)
    if candidates.shape[0] == 0:
        return assignments

    unassigned = set(range(int(num_dogs)))
    available = set(range(int(candidates.shape[0])))
    unique_claims = min(int(num_dogs), int(candidates.shape[0]))

    while unassigned and available and int(np.count_nonzero(assignments >= 0)) < unique_claims:
        proposals: Dict[int, List[Tuple[float, int]]] = {}
        for dog_id in unassigned:
            best_col = min(available, key=lambda c: float(costs[dog_id, c]))
            proposals.setdefault(best_col, []).append((-float(costs[dog_id, best_col]), dog_id))

        winners: List[Tuple[int, int]] = []
        for col, bidders in proposals.items():
            _, winner = max(bidders)
            winners.append((winner, col))

        for winner, col in winners:
            assignments[winner] = int(candidates[col])
            unassigned.discard(winner)
            available.discard(col)

    for dog_id in unassigned:
        best_col = int(np.argmin(costs[dog_id]))
        assignments[dog_id] = int(candidates[best_col])

    return assignments


def distributed_outmost_push_targets(
    dog_positions: np.ndarray,
    sheep_positions: np.ndarray,
    goal: np.ndarray,
    goal_radius: float,
    arena_length: float,
    arena_width: float,
    previous_assignment: Optional[np.ndarray] = None,
    push_distance: float = 1.15,
    distance_weight: float = 0.36,
    switching_penalty: float = 0.10,
    outmost_quantile: float = 0.45,
    hull_bonus: float = 0.0,
) -> Tuple[np.ndarray, str, np.ndarray]:
    num_dogs = int(dog_positions.shape[0])
    if num_dogs == 0:
        return np.zeros((0, 2), dtype=np.float32), "outmost_push", np.zeros((0,), dtype=np.int64)
    if sheep_positions.shape[0] == 0:
        return dog_positions.astype(np.float32), "outmost_push", np.full(num_dogs, -1, dtype=np.int64)

    candidates = select_outmost_candidates(
        sheep_positions,
        goal,
        goal_radius=goal_radius,
        num_dogs=num_dogs,
        outmost_quantile=outmost_quantile,
        hull_bonus=hull_bonus,
    )
    if candidates.shape[0] == 0:
        return dog_positions.astype(np.float32), "outmost_push_done", np.full(num_dogs, -1, dtype=np.int64)

    scores = outmost_push_scores(sheep_positions, goal, hull_bonus=hull_bonus)[candidates]
    candidate_targets = np.stack(
        [
            outmost_drive_point(
                sheep_positions[idx],
                goal,
                push_distance=push_distance,
                arena_length=arena_length,
                arena_width=arena_width,
            )
            for idx in candidates
        ],
        axis=0,
    ).astype(np.float32)

    costs = np.zeros((num_dogs, int(candidates.shape[0])), dtype=np.float32)
    for dog_id in range(num_dogs):
        dists = np.linalg.norm(candidate_targets - dog_positions[dog_id][None, :], axis=1)
        costs[dog_id] = float(distance_weight) * dists - scores
        if previous_assignment is not None and previous_assignment.shape[0] == num_dogs:
            costs[dog_id, candidates != int(previous_assignment[dog_id])] += float(switching_penalty)

    assignments = auction_outmost_assignment(costs, candidates, num_dogs)
    targets = np.zeros((num_dogs, 2), dtype=np.float32)
    for dog_id, sheep_local_idx in enumerate(assignments):
        match = np.flatnonzero(candidates == sheep_local_idx)
        if match.shape[0] == 0:
            targets[dog_id] = dog_positions[dog_id]
        else:
            targets[dog_id] = candidate_targets[int(match[0])]
    return targets, "outmost_push", assignments


def local_distributed_outmost_push_targets(
    dog_positions: np.ndarray,
    sheep_positions: np.ndarray,
    goal: np.ndarray,
    goal_radius: float,
    arena_length: float,
    arena_width: float,
    push_distance: float = 1.15,
    sensing_radius: float = 0.0,
    overlap_radius: float = 1.2,
    overlap_weight: float = 0.35,
) -> Tuple[np.ndarray, str, np.ndarray]:
    """Paper-style distributed outmost push: local FoV, independent decisions."""
    num_dogs = int(dog_positions.shape[0])
    assignments = np.full(num_dogs, -1, dtype=np.int64)
    if num_dogs == 0:
        return np.zeros((0, 2), dtype=np.float32), "outmost_push", assignments
    if sheep_positions.shape[0] == 0:
        return dog_positions.astype(np.float32), "outmost_push", assignments

    active = np.linalg.norm(sheep_positions - goal[None, :], axis=1) > float(goal_radius)
    active_idx = np.flatnonzero(active).astype(np.int64)
    if active_idx.shape[0] == 0:
        return dog_positions.astype(np.float32), "outmost_push_done", assignments

    targets = np.zeros((num_dogs, 2), dtype=np.float32)
    for dog_id in range(num_dogs):
        dog_pos = dog_positions[dog_id]
        d_to_sheep = np.linalg.norm(sheep_positions - dog_pos[None, :], axis=1)
        if float(sensing_radius) > 0.0:
            visible = active & (d_to_sheep <= float(sensing_radius))
        else:
            visible = active.copy()
        if not bool(np.any(visible)):
            # The paper assumes a visible evader initially; use nearest active sheep
            # as a practical fallback for random benchmark initializations.
            nearest_active = active_idx[int(np.argmin(d_to_sheep[active_idx]))]
            visible = np.zeros_like(active, dtype=bool)
            visible[nearest_active] = True

        visible_idx = np.flatnonzero(visible).astype(np.int64)
        goal_dists = np.linalg.norm(sheep_positions[visible_idx] - goal[None, :], axis=1)
        sheep_idx = int(visible_idx[int(np.argmax(goal_dists))])
        assignments[dog_id] = sheep_idx
        targets[dog_id] = outmost_drive_point(
            sheep_positions[sheep_idx],
            goal,
            push_distance=push_distance,
            arena_length=arena_length,
            arena_width=arena_width,
        )

    if num_dogs > 1 and float(overlap_weight) > 0.0 and float(overlap_radius) > 0.0:
        adjusted = targets.copy()
        for dog_id in range(num_dogs):
            avoid = np.zeros((2,), dtype=np.float32)
            for other_id in range(num_dogs):
                if dog_id == other_id:
                    continue
                delta = dog_positions[dog_id] - dog_positions[other_id]
                dist = float(np.linalg.norm(delta))
                if 1e-6 < dist < float(overlap_radius):
                    avoid += (delta / dist) * ((float(overlap_radius) - dist) / float(overlap_radius))
            if float(np.linalg.norm(avoid)) > 0.0:
                adjusted[dog_id] = targets[dog_id] + float(overlap_weight) * avoid
        targets = np.stack(
            [
                np.array(
                    [
                        np.clip(t[0], 0.30, arena_length - 0.30),
                        np.clip(t[1], 0.30, arena_width - 0.30),
                    ],
                    dtype=np.float32,
                )
                for t in adjusted
            ],
            axis=0,
        )
    return targets.astype(np.float32), "outmost_push", assignments


def local_distributed_outmost_push_actions(
    dog_positions: np.ndarray,
    sheep_positions: np.ndarray,
    goal: np.ndarray,
    goal_radius: float,
    push_distance: float = 0.4,
    sensing_radius: float = 3.0,
    overlap_radius: float = 3.0,
    overlap_weight: float = 1.0,
    steering_weight: float = 3.0,
) -> Tuple[np.ndarray, str, np.ndarray]:
    """Distributed outmost push controller from Zhang et al. T-RO 2024.

    Each herder independently selects the active sheep farthest from the goal
    within its local sensing range, moves toward the steering point behind that
    sheep, and adds herder-herder overlap avoidance.
    """
    num_dogs = int(dog_positions.shape[0])
    assignments = np.full(num_dogs, -1, dtype=np.int64)
    if num_dogs == 0:
        return np.zeros((0, 2), dtype=np.float32), "outmost_push", assignments
    if sheep_positions.shape[0] == 0:
        return np.zeros((num_dogs, 2), dtype=np.float32), "outmost_push", assignments

    active = np.linalg.norm(sheep_positions - goal[None, :], axis=1) > float(goal_radius)
    active_idx = np.flatnonzero(active).astype(np.int64)
    if active_idx.shape[0] == 0:
        return np.zeros((num_dogs, 2), dtype=np.float32), "outmost_push_done", assignments

    actions = np.zeros((num_dogs, 2), dtype=np.float32)
    for dog_id in range(num_dogs):
        dog_pos = dog_positions[dog_id].astype(np.float32)
        d_to_sheep = np.linalg.norm(sheep_positions - dog_pos[None, :], axis=1)
        if float(sensing_radius) > 0.0:
            visible = active & (d_to_sheep <= float(sensing_radius))
        else:
            visible = active.copy()
        if not bool(np.any(visible)):
            # The paper assumes at least one evader remains in range; random
            # benchmark resets can violate this, so use the nearest active
            # evader only for this undefined edge case.
            nearest_active = active_idx[int(np.argmin(d_to_sheep[active_idx]))]
            visible = np.zeros_like(active, dtype=bool)
            visible[nearest_active] = True

        visible_idx = np.flatnonzero(visible).astype(np.int64)
        goal_dists = np.linalg.norm(sheep_positions[visible_idx] - goal[None, :], axis=1)
        sheep_idx = int(visible_idx[int(np.argmax(goal_dists))])
        assignments[dog_id] = sheep_idx

        sheep_pos = sheep_positions[sheep_idx].astype(np.float32)
        steering_point = sheep_pos + norm_vec(sheep_pos - goal) * float(push_distance)
        steering_force = float(steering_weight) * (steering_point - dog_pos)

        overlap_force = np.zeros((2,), dtype=np.float32)
        if num_dogs > 1 and float(overlap_weight) != 0.0:
            radius = float(overlap_radius if overlap_radius > 0.0 else sensing_radius)
            for other_id in range(num_dogs):
                if dog_id == other_id:
                    continue
                delta = dog_pos - dog_positions[other_id].astype(np.float32)
                dist = float(np.linalg.norm(delta))
                if dist > 1e-6 and (radius <= 0.0 or dist <= radius):
                    overlap_force += delta / max(dist ** 3, 1e-6)

        actions[dog_id] = steering_force + float(overlap_weight) * overlap_force
    return np.clip(actions, -1.0, 1.0).astype(np.float32), "outmost_push", assignments


def assign_points_greedy(src_points: np.ndarray, dst_points: np.ndarray) -> np.ndarray:
    if src_points.shape[0] == 0:
        return np.zeros((0,), dtype=np.int64)
    remaining = list(range(dst_points.shape[0]))
    assignment = np.full(src_points.shape[0], -1, dtype=np.int64)
    order = np.argsort(src_points[:, 0] + 0.173 * src_points[:, 1])
    for i in order:
        dists = [float(np.linalg.norm(src_points[i] - dst_points[j])) for j in remaining]
        best_local = int(np.argmin(dists))
        assignment[i] = remaining.pop(best_local)
    return assignment


def spread_targets_behind_center(
    dog_positions: np.ndarray,
    core_centroid: np.ndarray,
    goal: np.ndarray,
    max_radius: float,
    behind_distance: float,
) -> np.ndarray:
    num_dogs = dog_positions.shape[0]
    if num_dogs == 0:
        return np.zeros((0, 2), dtype=np.float32)
    goal_dir = norm_vec(goal - core_centroid)
    if float(np.linalg.norm(goal_dir)) < 1e-8:
        goal_dir = np.array([1.0, 0.0], dtype=np.float32)
    lateral = perp_vec(goal_dir)
    dist = max(float(behind_distance), 1.2 * float(max_radius) + 0.6)
    base = core_centroid - goal_dir * dist
    spacing = max(0.75, 0.50 * float(max_radius) + 0.25)
    offsets = (np.arange(num_dogs, dtype=np.float32) - 0.5 * (num_dogs - 1)) * spacing
    targets = np.stack([base + lateral * off for off in offsets], axis=0).astype(np.float32)
    assign = assign_points_greedy(dog_positions, targets)
    return targets[assign]


def spread_targets_behind_sheep(
    dog_positions: np.ndarray,
    sheep_pos: np.ndarray,
    ref_pos: np.ndarray,
    behind_distance: float,
) -> np.ndarray:
    num_dogs = dog_positions.shape[0]
    if num_dogs == 0:
        return np.zeros((0, 2), dtype=np.float32)
    collect_dir = norm_vec(ref_pos - sheep_pos)
    if float(np.linalg.norm(collect_dir)) < 1e-8:
        collect_dir = np.array([1.0, 0.0], dtype=np.float32)
    lateral = perp_vec(collect_dir)
    base = sheep_pos - collect_dir * float(behind_distance)
    spacing = 0.6
    offsets = (np.arange(num_dogs, dtype=np.float32) - 0.5 * (num_dogs - 1)) * spacing
    targets = np.stack([base + lateral * off for off in offsets], axis=0).astype(np.float32)
    assign = assign_points_greedy(dog_positions, targets)
    return targets[assign]


def greedy_outlier_assignment(dog_positions: np.ndarray, outlier_positions: np.ndarray) -> Dict[int, int]:
    mapping: Dict[int, int] = {}
    if dog_positions.shape[0] == 0 or outlier_positions.shape[0] == 0:
        return mapping
    remaining_dogs = set(range(dog_positions.shape[0]))
    remaining_outliers = set(range(outlier_positions.shape[0]))
    while remaining_dogs and remaining_outliers:
        best_pair = None
        best_dist = float("inf")
        for di in remaining_dogs:
            for oi in remaining_outliers:
                dist = float(np.linalg.norm(dog_positions[di] - outlier_positions[oi]))
                if dist < best_dist:
                    best_dist = dist
                    best_pair = (di, oi)
        assert best_pair is not None
        di, oi = best_pair
        mapping[di] = oi
        remaining_dogs.remove(di)
        remaining_outliers.remove(oi)
    return mapping


# =========================================================
# Rendering / videos
# =========================================================
def render_frame(
    env: skill.HerdingSkillEnv,
    step_idx: int,
    method: str,
    mode: str,
    info: Dict[str, Any],
    skill_ids: Optional[Sequence[int]] = None,
    p_collect: Optional[Sequence[float]] = None,
    clean: bool = False,
    no_covariance_ellipse: bool = False,
) -> np.ndarray:
    summary = env._get_state_summary()
    part = summary["partition"]
    metrics = summary["metrics"]
    dog_positions = summary["dog_positions"]
    goal = summary["goal"]
    arena_length = float(env.env.arena_length)
    arena_width = float(env.env.arena_width)

    fig, ax = plt.subplots(figsize=(7, 7), dpi=120)
    ax.set_xlim(0, arena_length)
    ax.set_ylim(0, arena_width)
    ax.set_aspect("equal")
    if clean:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
    else:
        ax.grid(True, linestyle="--", alpha=0.25)

    goal_tol = float(env.env.goal_tolreance)
    circle = plt.Circle((goal[0], goal[1]), goal_tol, fill=False, linestyle="--", linewidth=2.0, edgecolor="green")
    ax.add_patch(circle)

    core_positions = part["core_positions"]
    outlier_positions = part["outlier_positions"]
    if core_positions.shape[0] > 0:
        ax.scatter(core_positions[:, 0], core_positions[:, 1], s=24, marker="o", alpha=0.9, label=None if clean else "core")
    if outlier_positions.shape[0] > 0:
        ax.scatter(outlier_positions[:, 0], outlier_positions[:, 1], s=42, marker="x", linewidths=2.0, alpha=0.95, label=None if clean else "outlier")
    if dog_positions.shape[0] > 0:
        ax.scatter(dog_positions[:, 0], dog_positions[:, 1], s=80, marker="^", alpha=0.95, label=None if clean else "herder")
        if skill_ids is not None and not clean:
            skill_arr = np.asarray(skill_ids, dtype=np.int64).reshape(-1)
            for i, p in enumerate(dog_positions):
                if i >= skill_arr.shape[0]:
                    continue
                sid = int(skill_arr[i])
                if sid <= 0:
                    skill_name = "drive"
                elif sid == 1:
                    skill_name = "collect"
                else:
                    skill_name = f"collect_g{sid}"
                color = "#d62728" if sid > 0 else "#1f77b4"
                ax.text(
                    float(p[0]),
                    float(p[1]),
                    f"H{i}:{skill_name}",
                    fontsize=8,
                    color=color,
                    ha="left",
                    va="bottom",
                    bbox={"facecolor": "white", "edgecolor": color, "alpha": 0.75, "pad": 1.5},
                )

    core_centroid = metrics["core_centroid"]
    ax.scatter([core_centroid[0]], [core_centroid[1]], s=70, marker="*", alpha=0.95, label=None if clean else "core_centroid")

    from matplotlib.patches import Ellipse

    if not no_covariance_ellipse:
        ellipse = covariance_ellipse_from_core(core_positions, n_std=2.0)
        if ellipse is not None:
            centroid, width, height, angle = ellipse
            ax.add_patch(Ellipse(xy=centroid, width=width, height=height, angle=angle, fill=False, linewidth=2.0))
        for group_pos in part.get("outlier_group_positions", []):
            group_pos = np.asarray(group_pos, dtype=np.float32)
            group_ellipse = covariance_ellipse_from_core(group_pos, n_std=2.0)
            if group_ellipse is not None:
                g_centroid, g_width, g_height, g_angle = group_ellipse
                ax.add_patch(Ellipse(
                    xy=g_centroid,
                    width=g_width,
                    height=g_height,
                    angle=g_angle,
                    fill=False,
                    linewidth=1.8,
                    linestyle="--",
                    edgecolor="tab:orange",
                ))
            elif group_pos.shape[0] == 1:
                ax.add_patch(plt.Circle(
                    (float(group_pos[0, 0]), float(group_pos[0, 1])),
                    0.35,
                    fill=False,
                    linestyle="--",
                    linewidth=1.5,
                    edgecolor="tab:orange",
                ))

    if metrics["max_radius"] > 1e-6 and not clean:
        intrusion_radius = float(metrics["max_radius"]) + float(env.intrusion_margin)
        ax.add_patch(plt.Circle((core_centroid[0], core_centroid[1]), intrusion_radius, fill=False, linestyle=":", linewidth=1.5))

    if clean:
        fig.subplots_adjust(left=0.03, right=0.97, bottom=0.03, top=0.97)
    else:
        title = f"{method} | step {step_idx} | mode={mode}"
        if info.get("success", False):
            title += " | success"
        ax.set_title(title)

    text_lines = [
        f"herders: {dog_positions.shape[0]}",
        f"core_count: {core_positions.shape[0]}",
        f"outlier_count: {outlier_positions.shape[0]}",
        f"outlier_groups: {int(metrics.get('outlier_group_count', len(part.get('outlier_group_positions', []))))}",
        f"core_goal_dist: {metrics['goal_dist']:.2f}",
        f"core_max_radius: {metrics['max_radius']:.2f}",
    ]
    if skill_ids is not None:
        skill_arr = np.asarray(skill_ids, dtype=np.int64).reshape(-1)
        p_arr = None if p_collect is None else np.asarray(p_collect, dtype=np.float32).reshape(-1)
        text_lines.append("skills:")
        for i, sid in enumerate(skill_arr.tolist()):
            sid_int = int(sid)
            if sid_int <= 0:
                skill_name = "drive"
            elif sid_int == 1:
                skill_name = "collect"
            else:
                skill_name = f"collect_g{sid_int}"
            if p_arr is not None and i < p_arr.shape[0]:
                text_lines.append(f"  H{i}: {skill_name} p={float(p_arr[i]):.2f}")
            else:
                text_lines.append(f"  H{i}: {skill_name}")
    if "reward_components_raw" in info:
        rc = info["reward_components_raw"]
        text_lines.append(f"reward_total: {rc.get('total', 0.0):.2f}")
        text_lines.append(f"intrusion: {rc.get('mean_intrusion', 0.0):.2f}")

    if not clean:
        ax.text(1.02, 0.98, "\n".join(text_lines), transform=ax.transAxes, va="top", fontsize=9)
        ax.legend(loc="lower right", fontsize=8)
        fig.tight_layout()

    fig.canvas.draw()
    frame = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
    frame = frame.reshape(fig.canvas.get_width_height()[::-1] + (4,))[:, :, :3].copy()
    plt.close(fig)
    return frame


def save_video(frames: List[np.ndarray], filename: str, fps: int) -> None:
    if not frames:
        return
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    first = np.asarray(frames[0])
    height, width = first.shape[:2]
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-s",
        f"{width}x{height}",
        "-pix_fmt",
        "rgb24",
        "-r",
        str(int(fps)),
        "-i",
        "-",
        "-an",
        "-vcodec",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "20",
        "-preset",
        "veryfast",
        filename,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    assert proc.stdin is not None
    try:
        for frame in frames:
            arr = np.asarray(frame)
            if arr.shape[:2] != (height, width):
                raise ValueError(f"video frame shape changed from {(height, width)} to {arr.shape[:2]}")
            if arr.ndim == 3 and arr.shape[2] == 4:
                arr = arr[:, :, :3]
            if arr.dtype != np.uint8:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
            proc.stdin.write(np.ascontiguousarray(arr).tobytes())
        proc.stdin.close()
        rc = proc.wait()
    except Exception:
        proc.kill()
        proc.wait()
        raise
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed while saving {filename}")


# =========================================================
# Skill env helpers
# =========================================================
def create_skill_env(num_herders: int, arena_size: float, max_steps: int, task: str = "drive") -> skill.HerdingSkillEnv:
    return skill.HerdingSkillEnv(
        task=str(task),
        num_herders=int(num_herders),
        arena_size=float(arena_size),
        max_steps=int(max_steps),
    )


def apply_scaled_env_post_reset(env: skill.HerdingSkillEnv, arena_size: float, goal_radius: float) -> None:
    env.arena_size = float(arena_size)
    if getattr(env, "env", None) is None:
        return
    env.env.arena_length = float(arena_size)
    env.env.arena_width = float(arena_size)
    env.env.goal_tolreance = float(goal_radius)

    if getattr(env.env, "goal_point", None) is not None:
        margin = float(getattr(env.env, "arena_threshold", 0.5)) + float(goal_radius)
        gp = np.asarray(env.env.goal_point, dtype=np.float32)
        gp[0] = np.clip(gp[0], margin, float(env.env.arena_length) - margin)
        gp[1] = np.clip(gp[1], margin, float(env.env.arena_width) - margin)
        env.env.goal_point = [float(gp[0]), float(gp[1])]

    if hasattr(env.env, "_ensure_sheep_outside_goal"):
        env.env._ensure_sheep_outside_goal()

    if hasattr(env.env, "arena_length_px") and hasattr(env.env, "scale_factor"):
        env.env.arena_length_px = env.env.arena_length * env.env.scale_factor
    if hasattr(env.env, "arena_width_px") and hasattr(env.env, "scale_factor"):
        env.env.arena_width_px = env.env.arena_width * env.env.scale_factor


def get_summary(env: skill.HerdingSkillEnv) -> Dict[str, Any]:
    return env._get_state_summary()


def build_classifier_gate_feature(
    env: skill.HerdingSkillEnv,
    role_feat: np.ndarray,
    p_collect: np.ndarray,
    max_herders: int = 3,
    latent_take: int = 32,
    profile: str = "full",
) -> np.ndarray:
    """Compact classifier-first feature for the learned collect-enable gate.

    The feature is intentionally small: per-Herder classifier latent/p_collect,
    aggregate classifier statistics, and coarse scene scale/outlier statistics.
    Target assignment is still handled separately by the classifier proposal.
    """
    max_herders = int(max(1, max_herders))
    latent_take = int(max(0, latent_take))
    p = np.asarray(p_collect, dtype=np.float32).reshape(-1)
    feat = np.asarray(role_feat, dtype=np.float32)
    if feat.ndim != 2 or feat.shape[0] != p.shape[0]:
        feat = p[:, None].astype(np.float32)
    if feat.shape[1] > 1:
        z = feat[:, :-1].astype(np.float32)
    else:
        z = np.zeros((p.shape[0], 0), dtype=np.float32)
    z_take = np.zeros((max_herders, latent_take), dtype=np.float32)
    if latent_take > 0 and z.shape[1] > 0 and z.shape[0] > 0:
        take_h = min(max_herders, z.shape[0])
        take_z = min(latent_take, z.shape[1])
        z_take[:take_h, :take_z] = z[:take_h, :take_z]
    p_pad = np.zeros((max_herders,), dtype=np.float32)
    p_mask = np.zeros((max_herders,), dtype=np.float32)
    if p.shape[0] > 0:
        take_h = min(max_herders, p.shape[0])
        p_pad[:take_h] = p[:take_h]
        p_mask[:take_h] = 1.0
    if p.shape[0] > 0:
        p_stats = np.array(
            [
                float(np.mean(p)),
                float(np.std(p)),
                float(np.min(p)),
                float(np.max(p)),
                float(np.sum(p)),
            ],
            dtype=np.float32,
        )
    else:
        p_stats = np.zeros((5,), dtype=np.float32)
    if z.shape[0] > 0 and z.shape[1] > 0:
        z_stats = np.concatenate(
            [
                np.mean(z[:, : min(latent_take, z.shape[1])], axis=0),
                np.std(z[:, : min(latent_take, z.shape[1])], axis=0),
            ],
            axis=0,
        ).astype(np.float32)
        if z_stats.shape[0] < 2 * latent_take:
            z_stats = np.pad(z_stats, (0, 2 * latent_take - z_stats.shape[0]))
    else:
        z_stats = np.zeros((2 * latent_take,), dtype=np.float32)

    profile = str(profile or "full")
    if profile in {"classifier_only", "classifier", "role_only"}:
        out_stats = np.zeros((6,), dtype=np.float32)
        scene = np.zeros((5,), dtype=np.float32)
    elif profile in {"full", "default"}:
        summary = get_summary(env)
        part = summary["partition"]
        metrics = summary["metrics"]
        group_centroids = np.asarray(part.get("outlier_group_centroids", np.zeros((0, 2), dtype=np.float32)), dtype=np.float32).reshape((-1, 2))
        if group_centroids.shape[0] <= 0:
            group_centroids = np.asarray(part.get("outlier_positions", np.zeros((0, 2), dtype=np.float32)), dtype=np.float32).reshape((-1, 2))
        core = np.asarray(part.get("core_centroid", metrics.get("core_centroid", np.zeros(2, dtype=np.float32))), dtype=np.float32).reshape(2)
        goal = np.asarray(summary.get("goal", np.zeros(2, dtype=np.float32)), dtype=np.float32).reshape(2)
        arena = max(float(getattr(env.env, "arena_length", getattr(env, "arena_size", 15.0))), 1e-6)
        if group_centroids.shape[0] > 0:
            d_core = np.linalg.norm(group_centroids - core[None, :], axis=1)
            d_goal = np.linalg.norm(group_centroids - goal[None, :], axis=1)
            out_stats = np.array(
                [
                    float(group_centroids.shape[0]) / 3.0,
                    float(np.mean(d_core)) / arena,
                    float(np.max(d_core)) / arena,
                    float(np.min(d_core)) / arena,
                    float(np.mean(d_goal)) / arena,
                    float(np.min(d_goal)) / arena,
                ],
                dtype=np.float32,
            )
        else:
            out_stats = np.zeros((6,), dtype=np.float32)
        scene = np.array(
            [
                float(len(p)) / float(max_herders),
                float(np.asarray(part.get("sheep_positions", np.zeros((0, 2)))).shape[0]) / 50.0,
                float(metrics.get("goal_dist", 0.0)) / arena,
                float(metrics.get("max_radius", 0.0)) / arena,
                float(metrics.get("outlier_count", 0.0)) / 15.0,
            ],
            dtype=np.float32,
        )
    else:
        raise ValueError(f"unknown classifier gate feature profile: {profile!r}")
    return np.concatenate(
        [
            p_pad,
            p_mask,
            z_take.reshape(-1),
            p_stats,
            z_stats,
            out_stats,
            scene,
        ],
        axis=0,
    ).astype(np.float32)


def build_visibility_pair_features_from_summary(
    summary: Dict[str, Any],
    herder_idx: int,
    group_idx: int,
) -> np.ndarray:
    """Small geometry feature for learned outlier-owner visibility assignment."""
    part = summary["partition"]
    metrics = summary["metrics"]
    dogs = np.asarray(summary["dog_positions"], dtype=np.float32).reshape((-1, 2))
    groups = np.asarray(part.get("outlier_group_centroids", np.zeros((0, 2), dtype=np.float32)), dtype=np.float32).reshape((-1, 2))
    sizes = np.asarray(part.get("outlier_group_sizes", np.ones((groups.shape[0],), dtype=np.float32)), dtype=np.float32).reshape(-1)
    if groups.shape[0] <= 0:
        groups = np.asarray(part.get("outlier_positions", np.zeros((0, 2), dtype=np.float32)), dtype=np.float32).reshape((-1, 2))
        sizes = np.ones((groups.shape[0],), dtype=np.float32)
    h = int(np.clip(int(herder_idx), 0, max(0, dogs.shape[0] - 1)))
    g = int(np.clip(int(group_idx), 0, max(0, groups.shape[0] - 1)))
    dog = dogs[h].astype(np.float32) if dogs.shape[0] > 0 else np.zeros(2, dtype=np.float32)
    group = groups[g].astype(np.float32) if groups.shape[0] > 0 else np.zeros(2, dtype=np.float32)
    core = np.asarray(part.get("core_centroid", metrics.get("core_centroid", np.zeros(2))), dtype=np.float32).reshape(2)
    goal = np.asarray(summary.get("goal", np.zeros(2)), dtype=np.float32).reshape(2)
    n_sheep = int(np.asarray(part.get("sheep_positions", np.zeros((1, 2)))).reshape((-1, 2)).shape[0])
    flock_norm = float(max(n_sheep, 1) ** (2.0 / 3.0))
    arena = float(max(summary.get("arena_size", 0.0) or 0.0, 1.0))
    delta_hg = (group - dog) / max(flock_norm, 1e-6)
    delta_gc = (group - core) / max(flock_norm, 1e-6)
    delta_hc = (core - dog) / max(flock_norm, 1e-6)
    delta_goal = (goal - dog) / max(arena, 1e-6)
    dist_hg = float(np.linalg.norm(group - dog)) / max(flock_norm, 1e-6)
    dist_gc = float(np.linalg.norm(group - core)) / max(flock_norm, 1e-6)
    dog_dists = (
        np.linalg.norm(groups[g].reshape(1, 2) - dogs, axis=1)
        if dogs.shape[0] > 0 and groups.shape[0] > 0
        else np.zeros((1,), dtype=np.float32)
    )
    rank = 0.0
    nearest_margin = 0.0
    if dogs.shape[0] > 1 and h < dog_dists.shape[0]:
        rank = float(np.sum(dog_dists < dog_dists[h] - 1e-6)) / max(float(dogs.shape[0] - 1), 1.0)
        sorted_d = np.sort(dog_dists)
        nearest_margin = float((sorted_d[1] - sorted_d[0]) / max(flock_norm, 1e-6))
    size = float(sizes[g]) / max(float(n_sheep), 1.0) if g < sizes.shape[0] else 0.0
    feat = np.array(
        [
            delta_hg[0], delta_hg[1], dist_hg,
            delta_gc[0], delta_gc[1], dist_gc,
            delta_hc[0], delta_hc[1],
            delta_goal[0], delta_goal[1],
            size,
            float(h) / max(float(max(1, dogs.shape[0] - 1)), 1.0),
            float(g) / max(float(max(1, groups.shape[0] - 1)), 1.0),
            float(dogs.shape[0]) / 3.0,
            rank,
            nearest_margin,
        ],
        dtype=np.float32,
    )
    return np.clip(feat, -50.0, 50.0)


def predict_visibility_owners(
    summary: Dict[str, Any],
    scorer: VisibilityAssignmentNet,
    device: torch.device,
    mean: Optional[np.ndarray] = None,
    std: Optional[np.ndarray] = None,
) -> np.ndarray:
    part = summary["partition"]
    dogs = np.asarray(summary["dog_positions"], dtype=np.float32).reshape((-1, 2))
    groups = np.asarray(part.get("outlier_group_centroids", np.zeros((0, 2), dtype=np.float32)), dtype=np.float32).reshape((-1, 2))
    if groups.shape[0] <= 0:
        groups = np.asarray(part.get("outlier_positions", np.zeros((0, 2), dtype=np.float32)), dtype=np.float32).reshape((-1, 2))
    n_h = int(dogs.shape[0])
    n_g = int(groups.shape[0])
    if n_h <= 0 or n_g <= 0:
        return np.full((n_g,), -1, dtype=np.int64)
    feats = []
    for gi in range(n_g):
        for hi in range(n_h):
            feats.append(build_visibility_pair_features_from_summary(summary, hi, gi))
    x = np.stack(feats, axis=0).astype(np.float32)
    if mean is not None and std is not None:
        m = np.asarray(mean, dtype=np.float32).reshape(1, -1)
        s = np.maximum(np.asarray(std, dtype=np.float32).reshape(1, -1), 1e-6)
        if m.shape[1] == x.shape[1] and s.shape[1] == x.shape[1]:
            x = (x - m) / s
    with torch.no_grad():
        scores = scorer(torch.as_tensor(x, dtype=torch.float32, device=device)).detach().cpu().numpy().reshape(n_g, n_h)
    return np.argmax(scores, axis=1).astype(np.int64)


# =========================================================
# Actors
# =========================================================
def legacy_pooled_teammate_feature(obs: Dict[str, np.ndarray]) -> np.ndarray:
    mates = np.asarray(obs.get("teammates", np.zeros((0, 4), dtype=np.float32)), dtype=np.float32)
    mask = np.asarray(obs.get("mask", np.zeros((mates.shape[0],), dtype=np.float32)), dtype=np.float32)
    if mates.shape[0] == 0 or float(mask.sum()) <= 0.0:
        return np.zeros(4, dtype=np.float32)
    weights = mask[:, None].astype(np.float32)
    return ((mates * weights).sum(axis=0) / max(float(mask.sum()), 1.0)).astype(np.float32)


def legacy_flatten_local_obs(obs: Dict[str, np.ndarray], obs_dim: int) -> np.ndarray:
    outliers = np.asarray(obs.get("outliers", np.zeros((2, 4), dtype=np.float32)), dtype=np.float32).reshape(-1)
    event_ctx = np.asarray(obs.get("event_ctx", np.zeros((1,), dtype=np.float32)), dtype=np.float32).reshape(-1)
    flat = np.concatenate(
        [
            np.asarray(obs["self"], dtype=np.float32).reshape(-1),
            np.asarray(obs["sheep"], dtype=np.float32).reshape(-1),
            outliers,
            np.asarray(obs["cage"], dtype=np.float32).reshape(-1),
            legacy_pooled_teammate_feature(obs),
            event_ctx,
        ],
        axis=0,
    ).astype(np.float32)
    if flat.shape[0] < int(obs_dim):
        flat = np.concatenate([flat, np.zeros((int(obs_dim) - flat.shape[0],), dtype=np.float32)], axis=0)
    return flat[: int(obs_dim)]


class FlatSimpleActor(torch.nn.Module):
    def __init__(self, obs_dim: int, hidden_dim: int = 64, action_dim: int = 2):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(obs_dim, hidden_dim),
            torch.nn.LayerNorm(hidden_dim),
            torch.nn.Tanh(),
            torch.nn.Linear(hidden_dim, hidden_dim),
            torch.nn.Tanh(),
        )
        self.mu = torch.nn.Linear(hidden_dim, action_dim)
        self.log_std = torch.nn.Parameter(torch.zeros(action_dim))

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.net(obs)
        mu = torch.tanh(self.mu(h))
        std = torch.exp(torch.clamp(self.log_std, -2.0, 1.0)).expand_as(mu)
        return mu, std


class PolicyActor:
    def __init__(self, ckpt_path: str, device: torch.device):
        self.ckpt_path = ckpt_path
        self.device = device
        ckpt = torch.load(ckpt_path, map_location=self.device)
        state = ckpt["actor"] if isinstance(ckpt, dict) and "actor" in ckpt else ckpt
        self.obs_dim = int(state["net.0.weight"].shape[1]) if isinstance(state, dict) and "net.0.weight" in state else 0
        self.kind = "flat" if self.obs_dim > 0 else "branched"
        if self.obs_dim > 0:
            self.actor = FlatSimpleActor(obs_dim=self.obs_dim).to(self.device)
            self.actor.load_state_dict(state, strict=True)
            self.flatten_fn = lambda obs: legacy_flatten_local_obs(obs, self.obs_dim)
        else:
            self.actor = skill.BranchedActor().to(self.device)
            self.flatten_fn = None
        if self.obs_dim <= 0 and hasattr(skill, "load_state"):
            skill.load_state(self.actor, state)
        elif self.obs_dim <= 0:
            self.actor.load_state_dict(state)
        self.actor.eval()

    @torch.no_grad()
    def act(self, obs_list: List[Dict[str, np.ndarray]], deterministic: bool = True) -> np.ndarray:
        if len(obs_list) == 0:
            return np.zeros((0, 2), dtype=np.float32)
        if self.kind == "branched":
            obs_self, obs_sheep, obs_out, obs_cage, obs_mates, obs_mask = skill.collate_local_actor_inputs(obs_list, self.device)
            mu, std = self.actor(obs_self, obs_sheep, obs_out, obs_cage, obs_mates, obs_mask)
        else:
            flat = np.stack([self.flatten_fn(o) for o in obs_list], axis=0).astype(np.float32)
            t_obs = torch.tensor(flat, dtype=torch.float32, device=self.device)
            mu, std = self.actor(t_obs)
        if deterministic:
            action = mu
        else:
            dist = torch.distributions.Normal(mu, std)
            action = dist.sample()
        return action.detach().cpu().numpy().astype(np.float32)


# =========================================================
# Rule baselines
# =========================================================
class RulePolicies:
    def __init__(
        self,
        collect_threshold: float = 1.25,
        behind_distance: float = 1.2,
        outmost_push_distance: float = 0.4,
        outmost_distance_weight: float = 0.36,
        outmost_switching_penalty: float = 0.10,
        outmost_quantile: float = 0.45,
        outmost_hull_bonus: float = 0.0,
        outmost_mode: str = "distributed_local",
        outmost_sensing_radius: float = 3.0,
        outmost_overlap_radius: float = 3.0,
        outmost_overlap_weight: float = 1.0,
        outmost_steering_weight: float = 3.0,
    ):
        self.collect_threshold = float(collect_threshold)
        self.behind_distance = float(behind_distance)
        self.outmost_push_distance = float(outmost_push_distance)
        self.outmost_distance_weight = float(outmost_distance_weight)
        self.outmost_switching_penalty = float(outmost_switching_penalty)
        self.outmost_quantile = float(outmost_quantile)
        self.outmost_hull_bonus = float(outmost_hull_bonus)
        self.outmost_mode = str(outmost_mode)
        self.outmost_sensing_radius = float(outmost_sensing_radius)
        self.outmost_overlap_radius = float(outmost_overlap_radius)
        self.outmost_overlap_weight = float(outmost_overlap_weight)
        self.outmost_steering_weight = float(outmost_steering_weight)
        self._outmost_env_id: Optional[int] = None
        self._outmost_previous_assignment: Optional[np.ndarray] = None

    def _action_to_targets(self, dog_positions: np.ndarray, targets: np.ndarray) -> np.ndarray:
        if dog_positions.shape[0] == 0:
            return np.zeros((0, 2), dtype=np.float32)
        acts = []
        for dog_pos, target in zip(dog_positions, targets):
            acts.append(np.clip(norm_vec(target - dog_pos), -1.0, 1.0))
        return np.asarray(acts, dtype=np.float32)

    def assigned_collect_drive_rule(self, env: skill.HerdingSkillEnv) -> Tuple[np.ndarray, str]:
        summary = get_summary(env)
        dog_positions = summary["dog_positions"]
        goal = summary["goal"]
        part = summary["partition"]
        metrics = summary["metrics"]
        core_centroid = metrics["core_centroid"]
        num_dogs = dog_positions.shape[0]
        if num_dogs == 0:
            return np.zeros((0, 2), dtype=np.float32), "drive"

        actions = np.zeros((num_dogs, 2), dtype=np.float32)
        if part["outlier_positions"].shape[0] > 0:
            mapping = greedy_outlier_assignment(dog_positions, part["outlier_positions"])
            drive_targets = spread_targets_behind_center(
                dog_positions,
                core_centroid,
                goal,
                float(metrics["max_radius"]),
                self.behind_distance,
            )
            for di in range(num_dogs):
                if di in mapping:
                    outlier = part["outlier_positions"][mapping[di]]
                    target = spread_targets_behind_sheep(
                        dog_positions[di:di + 1],
                        outlier,
                        core_centroid,
                        self.behind_distance,
                    )[0]
                else:
                    target = drive_targets[di]
                actions[di] = np.clip(norm_vec(target - dog_positions[di]), -1.0, 1.0)
            return actions, "assigned"

        drive_targets = spread_targets_behind_center(
            dog_positions,
            core_centroid,
            goal,
            float(metrics["max_radius"]),
            self.behind_distance,
        )
        return self._action_to_targets(dog_positions, drive_targets), "drive"

    def outmost_push(self, env: skill.HerdingSkillEnv) -> Tuple[np.ndarray, str]:
        summary = get_summary(env)
        dog_positions = summary["dog_positions"]
        goal = summary["goal"]
        part = summary["partition"]
        num_dogs = dog_positions.shape[0]
        if num_dogs == 0:
            return np.zeros((0, 2), dtype=np.float32), "outmost_push"
        if self._outmost_env_id != id(env):
            self._outmost_env_id = id(env)
            self._outmost_previous_assignment = None

        sheep_positions = np.concatenate(
            [part["core_positions"], part["outlier_positions"]],
            axis=0,
        ).astype(np.float32)
        if sheep_positions.shape[0] == 0:
            return np.zeros((num_dogs, 2), dtype=np.float32), "outmost_push"

        arena_length = float(getattr(env.env, "arena_length", getattr(env, "arena_size", 15.0)))
        arena_width = float(getattr(env.env, "arena_width", getattr(env, "arena_size", 15.0)))
        goal_radius = float(getattr(env.env, "goal_tolreance", 2.5))
        if self.outmost_mode == "distributed_local":
            actions, mode, assignments = local_distributed_outmost_push_actions(
                dog_positions,
                sheep_positions,
                goal,
                goal_radius=goal_radius,
                push_distance=self.outmost_push_distance,
                sensing_radius=self.outmost_sensing_radius,
                overlap_radius=self.outmost_overlap_radius,
                overlap_weight=self.outmost_overlap_weight,
                steering_weight=self.outmost_steering_weight,
            )
            self._outmost_previous_assignment = assignments.copy()
            return actions, mode
        else:
            targets, mode, assignments = distributed_outmost_push_targets(
                dog_positions,
                sheep_positions,
                goal,
                goal_radius=goal_radius,
                arena_length=arena_length,
                arena_width=arena_width,
                previous_assignment=self._outmost_previous_assignment,
                push_distance=self.outmost_push_distance,
                distance_weight=self.outmost_distance_weight,
                switching_penalty=self.outmost_switching_penalty,
                outmost_quantile=self.outmost_quantile,
                hull_bonus=self.outmost_hull_bonus,
            )
        self._outmost_previous_assignment = assignments.copy()
        return self._action_to_targets(dog_positions, targets), mode

    def strombom(self, env: skill.HerdingSkillEnv) -> Tuple[np.ndarray, str]:
        summary = get_summary(env)
        dog_positions = summary["dog_positions"]
        goal = summary["goal"]
        part = summary["partition"]
        metrics = summary["metrics"]
        core_centroid = metrics["core_centroid"]
        core_positions = part["core_positions"]
        outlier_positions = part["outlier_positions"]

        collect_mode = False
        if outlier_positions.shape[0] > 0:
            collect_mode = True
        elif core_positions.shape[0] > 0:
            radii = np.linalg.norm(core_positions - core_centroid[None, :], axis=1)
            trigger = self.collect_threshold * max(1e-6, math.sqrt(max(core_positions.shape[0], 1)))
            if float(radii.max()) > trigger:
                collect_mode = True

        if collect_mode:
            if outlier_positions.shape[0] > 0:
                target_sheep = outlier_positions[0]
            else:
                idx = int(np.argmax(np.linalg.norm(core_positions - core_centroid[None, :], axis=1)))
                target_sheep = core_positions[idx]
            targets = spread_targets_behind_sheep(dog_positions, target_sheep, core_centroid, self.behind_distance)
            return self._action_to_targets(dog_positions, targets), "collect"

        targets = spread_targets_behind_center(
            dog_positions,
            core_centroid,
            goal,
            float(metrics["max_radius"]),
            self.behind_distance,
        )
        return self._action_to_targets(dog_positions, targets), "drive"


class AulettaLocalDynamicTargetPolicy:
    """Auletta et al. local dynamic-target shepherding baseline.

    The original MATLAB code uses second-order herder dynamics and several
    search variants. This adapter keeps the peer-to-peer sector target rule and
    local polar tracking target, then maps the commanded herder motion to the
    single-integrator action interface used by this benchmark.
    """

    def __init__(
        self,
        target_offset: float = 0.0,
        target_kp: float = 1.15,
        tangential_gain: float = 0.0,
        goal_margin: float = 0.15,
    ):
        self.target_offset = float(target_offset)
        self.target_kp = float(target_kp)
        self.tangential_gain = float(tangential_gain)
        self.goal_margin = float(goal_margin)

    def reset(self, env: skill.HerdingSkillEnv) -> None:
        return None

    def _source_like_bounds(self, angles: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = int(angles.shape[0])
        if n <= 1:
            return np.asarray([-math.pi], dtype=np.float32), np.asarray([3.0 * math.pi], dtype=np.float32), np.asarray([0], dtype=np.int64)
        order = np.argsort(angles)
        sorted_angles = np.asarray(angles[order], dtype=np.float32)
        lb = np.zeros((n,), dtype=np.float32)
        ub = np.zeros((n,), dtype=np.float32)
        for rank in range(n):
            prev_angle = float(sorted_angles[(rank - 1) % n])
            curr = float(sorted_angles[rank])
            next_angle = float(sorted_angles[(rank + 1) % n])
            angle_with_prev = abs(curr - prev_angle)
            angle_with_next = abs(curr - next_angle)
            lb[rank] = curr - 0.5 * angle_with_prev
            ub[rank] = curr + 0.5 * angle_with_next
            if float(lb[rank]) == float(ub[rank]):
                ub[rank] = lb[rank] + 2.0 * math.pi / float(n)
        bounds_order = np.argsort(lb)
        return lb[bounds_order], ub[bounds_order], order[bounds_order].astype(np.int64)

    def act(self, env: skill.HerdingSkillEnv, obs_list: List[Dict[str, np.ndarray]]) -> Tuple[np.ndarray, str]:
        summary = get_summary(env)
        dog_positions = np.asarray(summary["dog_positions"], dtype=np.float32)
        goal = np.asarray(summary["goal"], dtype=np.float32)
        sheep_positions = all_active_sheep_positions(summary)
        n = int(dog_positions.shape[0])
        if n == 0:
            return np.zeros((0, 2), dtype=np.float32), "drive_auletta_p2p"
        if sheep_positions.shape[0] == 0:
            return np.zeros((n, 2), dtype=np.float32), "drive_auletta_p2p_done"

        goal_radius = float(getattr(env.env, "goal_tolreance", 2.5)) + self.goal_margin
        sheep_rel = sheep_positions - goal[None, :]
        sheep_r = np.linalg.norm(sheep_rel, axis=1)
        active = sheep_r > goal_radius
        active_idx = np.flatnonzero(active).astype(np.int64)
        if active_idx.shape[0] == 0:
            return np.zeros((n, 2), dtype=np.float32), "drive_auletta_p2p_done"
        sheep_phi = np.asarray([(angle_of(v) % (2.0 * math.pi)) for v in sheep_rel], dtype=np.float32)
        gcm_rel = sheep_rel.mean(axis=0).astype(np.float32)
        gcm_r = float(np.linalg.norm(gcm_rel))
        gcm_phi = float(angle_of(gcm_rel) % (2.0 * math.pi))

        dog_rel = dog_positions - goal[None, :]
        dog_angles = np.asarray([(angle_of(v) % (2.0 * math.pi)) for v in dog_rel], dtype=np.float32)
        lb, ub, sector_to_dog = self._source_like_bounds(dog_angles)
        sorted_targets = active_idx[np.argsort(sheep_r[active_idx])[::-1]]
        remaining_phi = sheep_phi.copy()

        actions = np.zeros((n, 2), dtype=np.float32)
        for sector_idx in range(n):
            dog_id = int(sector_to_dog[sector_idx])
            assigned_idx = None
            for target_idx in sorted_targets:
                phi = float(remaining_phi[int(target_idx)])
                if phi < float(ub[sector_idx]) and phi >= float(lb[sector_idx]):
                    assigned_idx = int(target_idx)
                    remaining_phi[int(target_idx)] = 10.0
                    break
            if assigned_idx is not None:
                target_angle = float(sheep_phi[assigned_idx])
                target_radius = float(sheep_r[assigned_idx]) + goal_radius + self.target_offset
                mode = "drive_auletta_p2p_target"
            else:
                target_angle = gcm_phi
                target_radius = gcm_r + goal_radius + self.target_offset
                mode = "drive_auletta_p2p_gcm"

            target = goal + target_radius * np.array([math.cos(target_angle), math.sin(target_angle)], dtype=np.float32)
            drive = self.target_kp * (target - dog_positions[dog_id])
            actions[dog_id] = clip_action(drive)

        return actions.astype(np.float32), mode


class PiersonSchwagerGeometricPolicy:
    """Pierson-Schwager geometric herding controller.

    The paper derives an arc formation behind the herd centroid and a velocity
    dependent angular spacing. This implementation keeps that geometric target
    construction and tracks the target points with the benchmark's velocity
    action interface.
    """

    def __init__(
        self,
        kp: float = 1.15,
        centroid_gain: float = 0.35,
        base_radius: float = 1.25,
        radius_gain: float = 1.15,
        max_arc: float = 1.35,
        min_arc: float = 0.25,
    ):
        self.kp = float(kp)
        self.centroid_gain = float(centroid_gain)
        self.base_radius = float(base_radius)
        self.radius_gain = float(radius_gain)
        self.max_arc = float(max_arc)
        self.min_arc = float(min_arc)

    def reset(self, env: skill.HerdingSkillEnv) -> None:
        return None

    def _arc_offsets(self, n: int, radius: float, desired_speed: float) -> np.ndarray:
        if n <= 1:
            return np.zeros((1,), dtype=np.float32)
        grid = np.linspace(self.min_arc, self.max_arc, 80, dtype=np.float32)
        if n > 1 and radius > 1e-6:
            vals = []
            for delta in grid:
                denom = float(radius ** 2) * math.sin(float(delta) / max(1e-6, 2.0 - 2.0 * float(n)))
                num = math.sin(float(n) * float(delta) / max(1e-6, 2.0 - 2.0 * float(n)))
                vals.append(abs(num / denom) if abs(denom) > 1e-8 else 0.0)
            delta = float(grid[int(np.argmin(np.abs(np.asarray(vals) - float(desired_speed))))])
        else:
            delta = 0.0
        return ((np.arange(n, dtype=np.float32) - 0.5 * (n - 1)) * delta).astype(np.float32)

    def act(self, env: skill.HerdingSkillEnv, obs_list: List[Dict[str, np.ndarray]]) -> Tuple[np.ndarray, str]:
        summary = get_summary(env)
        dog_positions = np.asarray(summary["dog_positions"], dtype=np.float32)
        goal = np.asarray(summary["goal"], dtype=np.float32)
        sheep_positions = all_active_sheep_positions(summary)
        n = int(dog_positions.shape[0])
        if n == 0:
            return np.zeros((0, 2), dtype=np.float32), "drive_pierson_geometric"
        if sheep_positions.shape[0] == 0:
            return np.zeros((n, 2), dtype=np.float32), "drive_pierson_geometric_done"

        centroid = sheep_positions.mean(axis=0).astype(np.float32)
        centered = sheep_positions - centroid[None, :]
        herd_radius = float(np.max(np.linalg.norm(centered, axis=1))) if sheep_positions.shape[0] else 0.0
        direction = norm_vec(goal - centroid)
        if float(np.linalg.norm(direction)) < 1e-8:
            return np.zeros((n, 2), dtype=np.float32), "drive_pierson_geometric_done"

        radius = max(self.base_radius, self.radius_gain * herd_radius + 0.75)
        offset_point = centroid + self.base_radius * direction
        desired_speed = float(np.linalg.norm(-self.centroid_gain * (offset_point - goal)))
        offsets = self._arc_offsets(n, radius, desired_speed)
        base_angle = angle_of(-direction)
        targets = np.stack(
            [
                centroid + radius * np.array([math.cos(base_angle + float(off)), math.sin(base_angle + float(off))], dtype=np.float32)
                for off in offsets
            ],
            axis=0,
        ).astype(np.float32)
        assign = assign_points_greedy(dog_positions, targets)
        targets = targets[assign]
        actions = np.stack([clip_action(self.kp * (targets[i] - dog_positions[i])) for i in range(n)], axis=0)
        return actions.astype(np.float32), "drive_pierson_geometric"


class AdaptiveImplicitControlPolicy:
    """Adaptive multirobot implicit-control baseline.

    The paper controls a virtual herd output via the Jacobian of an inverse
    repulsion model. For this environment we use the active-sheep centroid as
    the controlled output, cage the herd first, then apply the implicit-control
    pseudoinverse law to the actual herder velocity commands.
    """

    def __init__(
        self,
        theta: float = 1.0,
        k_f: float = 0.25,
        k_h: float = 50.0,
        cage_kp: float = 1.10,
        track_kp: float = 1.0,
        min_dist: float = 0.45,
        cage_margin: float = 1.1,
        cage_release_error: float = 0.60,
        max_u_dot: float = 0.4,
        damping: float = 0.001,
        f_tanh_gain: float = 5.0,
        jac_eps: float = 1e-4,
    ):
        self.theta = float(theta)
        self.k_f = float(k_f)
        self.k_h = float(k_h)
        self.cage_kp = float(cage_kp)
        self.track_kp = float(track_kp)
        self.min_dist = float(min_dist)
        self.cage_margin = float(cage_margin)
        self.cage_release_error = float(cage_release_error)
        self.max_u_dot = float(max_u_dot)
        self.damping = float(damping)
        self.f_tanh_gain = float(f_tanh_gain)
        self.jac_eps = float(jac_eps)
        self._released = False

    def reset(self, env: skill.HerdingSkillEnv) -> None:
        self._released = False

    def _herd_stats(self, sheep_positions: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
        centroid = sheep_positions.mean(axis=0).astype(np.float32)
        centered = sheep_positions - centroid[None, :]
        if sheep_positions.shape[0] >= 2:
            cov = np.cov(centered.T, bias=True).astype(np.float32)
        else:
            cov = np.eye(2, dtype=np.float32) * 0.05
        vals, vecs = np.linalg.eigh(cov)
        order = np.argsort(vals)[::-1]
        vals = np.maximum(vals[order], 0.05)
        vecs = vecs[:, order]
        radius = float(np.max(np.linalg.norm(centered, axis=1))) if sheep_positions.shape[0] else 0.0
        return centroid, vecs.astype(np.float32), radius

    def _cage_targets(self, dog_positions: np.ndarray, sheep_positions: np.ndarray, goal: np.ndarray) -> np.ndarray:
        centroid, vecs, radius = self._herd_stats(sheep_positions)
        n = int(dog_positions.shape[0])
        goal_dir = norm_vec(goal - centroid)
        if float(np.linalg.norm(goal_dir)) < 1e-8:
            goal_dir = np.array([1.0, 0.0], dtype=np.float32)
        base_angle = angle_of(-goal_dir)
        span = min(math.pi, 0.75 * math.pi + 0.06 * float(n))
        offsets = (np.arange(n, dtype=np.float32) - 0.5 * (n - 1)) * (span / max(1, n - 1) if n > 1 else 0.0)
        major = max(radius + self.cage_margin, 1.4)
        minor = max(0.7 * radius + 0.65 * self.cage_margin, 1.0)
        targets = []
        for off in offsets:
            local = np.array([major * math.cos(base_angle + float(off)), minor * math.sin(base_angle + float(off))], dtype=np.float32)
            targets.append(centroid + vecs @ local)
        targets_arr = np.asarray(targets, dtype=np.float32)
        assign = assign_points_greedy(dog_positions, targets_arr)
        return targets_arr[assign]

    def _source_f(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        raw = np.zeros((2,), dtype=np.float32)
        for ui in u:
            d = np.asarray(x - ui, dtype=np.float32)
            r = max(float(np.linalg.norm(d)), self.min_dist)
            raw += self.theta * d / (r ** 3)
        return (self.max_u_dot / math.sqrt(2.0) * np.tanh(self.f_tanh_gain * raw)).astype(np.float32)

    def _source_h(self, x: np.ndarray, u: np.ndarray, goal: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        f = self._source_f(x, u)
        h = f + self.k_f * (np.asarray(x, dtype=np.float32) - np.asarray(goal, dtype=np.float32))
        return h.astype(np.float32), f.astype(np.float32)

    def _numeric_jacobians(self, x: np.ndarray, u: np.ndarray, goal: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        eps = max(float(self.jac_eps), 1e-7)
        jx = np.zeros((2, 2), dtype=np.float32)
        ju = np.zeros((2, int(u.shape[0]) * 2), dtype=np.float32)
        for i in range(2):
            v = np.zeros((2,), dtype=np.float32)
            v[i] = eps
            hp, _ = self._source_h(x + v, u, goal)
            hm, _ = self._source_h(x - v, u, goal)
            jx[:, i] = (hp - hm) / (2.0 * eps)
        flat_u = u.reshape(-1).astype(np.float32)
        for i in range(flat_u.shape[0]):
            vp = np.zeros_like(flat_u)
            vp[i] = eps
            hp, _ = self._source_h(x, (flat_u + vp).reshape(u.shape), goal)
            hm, _ = self._source_h(x, (flat_u - vp).reshape(u.shape), goal)
            ju[:, i] = (hp - hm) / (2.0 * eps)
        return jx.astype(np.float32), ju.astype(np.float32)

    def _inverse_model(self, x: np.ndarray, u: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        f = np.zeros((2,), dtype=np.float32)
        jx = np.zeros((2, 2), dtype=np.float32)
        ju = np.zeros((2, int(u.shape[0]) * 2), dtype=np.float32)
        eye = np.eye(2, dtype=np.float32)
        for i, ui in enumerate(u):
            d = np.asarray(x - ui, dtype=np.float32)
            r = max(float(np.linalg.norm(d)), self.min_dist)
            g = d / (r ** 3)
            G = eye / (r ** 3) - 3.0 * np.outer(d, d).astype(np.float32) / (r ** 5)
            f += self.theta * g
            jx += self.theta * G
            ju[:, 2 * i:2 * i + 2] = -self.theta * G
        return f.astype(np.float32), jx.astype(np.float32), ju.astype(np.float32)

    def act(self, env: skill.HerdingSkillEnv, obs_list: List[Dict[str, np.ndarray]]) -> Tuple[np.ndarray, str]:
        summary = get_summary(env)
        dog_positions = np.asarray(summary["dog_positions"], dtype=np.float32)
        goal = np.asarray(summary["goal"], dtype=np.float32)
        sheep_positions = all_active_sheep_positions(summary)
        n = int(dog_positions.shape[0])
        if n == 0:
            return np.zeros((0, 2), dtype=np.float32), "drive_adaptive_implicit"
        if sheep_positions.shape[0] == 0:
            return np.zeros((n, 2), dtype=np.float32), "drive_adaptive_implicit_done"

        if not self._released:
            targets = self._cage_targets(dog_positions, sheep_positions, goal)
            err = float(np.max(np.linalg.norm(targets - dog_positions, axis=1))) if n else 0.0
            if err > self.cage_release_error:
                actions = np.stack([clip_action(self.cage_kp * (targets[i] - dog_positions[i])) for i in range(n)], axis=0)
                return actions.astype(np.float32), "drive_adaptive_cage"
            self._released = True

        x = sheep_positions.mean(axis=0).astype(np.float32)
        h, f = self._source_h(x, dog_positions, goal)
        jx_h, ju_h = self._numeric_jacobians(x, dog_positions, goal)
        h_des = -self.k_h * h
        rhs = h_des - jx_h @ f
        try:
            gram = ju_h @ ju_h.T + self.damping * np.eye(2, dtype=np.float32)
            u_dot_flat = ju_h.T @ (np.linalg.inv(gram) @ rhs)
        except np.linalg.LinAlgError:
            u_dot_flat = np.zeros((2 * n,), dtype=np.float32)
        u_dot = np.asarray(u_dot_flat, dtype=np.float32).reshape((n, 2))
        norms = np.linalg.norm(u_dot, axis=1)
        for i, norm in enumerate(norms):
            if float(norm) > self.max_u_dot:
                u_dot[i] *= self.max_u_dot / max(float(norm), 1e-8)
        actions = np.stack([clip_action(self.track_kp * u_dot[i]) for i in range(n)], axis=0)
        return actions.astype(np.float32), "drive_adaptive_implicit"


# =========================================================
# Learned baselines
# =========================================================
class TwoPhasePolicy:
    def __init__(self, drive_ckpt: str, collect_ckpt: str, device: str, clear_hold_steps: int = 1):
        self.device = torch.device(device if (device.startswith("cpu") or torch.cuda.is_available()) else "cpu")
        self.drive = make_skill_actor(drive_ckpt, str(self.device))
        self.collect = make_skill_actor(collect_ckpt, str(self.device))
        self.release_hold_steps = max(1, int(clear_hold_steps))
        self.no_outlier_mode = "drive"
        self.assignments: Dict[int, int] = {}
        self._missing_steps: Dict[int, int] = {}
        self.last_skill_ids: np.ndarray = np.zeros((0,), dtype=np.int64)

    def reset(self, env: skill.HerdingSkillEnv) -> None:
        self.assignments = {}
        self._missing_steps = {}
        self.last_skill_ids = np.zeros((0,), dtype=np.int64)

    def _refresh_assignments(self, env: skill.HerdingSkillEnv) -> Dict[str, Any]:
        summary = get_summary(env)
        part = summary["partition"]
        dog_positions = summary["dog_positions"]

        current_outlier_ids = [int(x) for x in part["outlier_ids"].tolist()]
        current_outlier_pos = {int(oid): part["outlier_positions"][idx] for idx, oid in enumerate(part["outlier_ids"].tolist())}

        locked_assignments: Dict[int, int] = {}
        new_missing_steps: Dict[int, int] = {}
        for herder_idx, sheep_id in self.assignments.items():
            herder_idx = int(herder_idx)
            sheep_id = int(sheep_id)
            if sheep_id in current_outlier_ids:
                locked_assignments[herder_idx] = sheep_id
                new_missing_steps[herder_idx] = 0
            else:
                miss = int(self._missing_steps.get(herder_idx, 0)) + 1
                if miss < self.release_hold_steps:
                    locked_assignments[herder_idx] = sheep_id
                    new_missing_steps[herder_idx] = miss

        self.assignments = locked_assignments
        self._missing_steps = new_missing_steps

        used_herders = set(self.assignments.keys())
        used_outliers = {int(oid) for oid in self.assignments.values() if int(oid) in current_outlier_ids}
        free_herders = [i for i in range(dog_positions.shape[0]) if i not in used_herders]
        free_outliers = [oid for oid in current_outlier_ids if oid not in used_outliers]

        while free_herders and free_outliers:
            best_pair = None
            best_dist = float("inf")
            for hi in free_herders:
                for oid in free_outliers:
                    dist = float(np.linalg.norm(dog_positions[hi] - current_outlier_pos[oid]))
                    if dist < best_dist:
                        best_dist = dist
                        best_pair = (hi, oid)
            assert best_pair is not None
            hi, oid = best_pair
            hi = int(hi)
            oid = int(oid)
            self.assignments[hi] = oid
            self._missing_steps[hi] = 0
            free_herders.remove(hi)
            free_outliers.remove(oid)

        return summary

    def _build_target_conditioned_obs(
        self,
        env: skill.HerdingSkillEnv,
        obs: Dict[str, np.ndarray],
        summary: Dict[str, Any],
        herder_idx: int,
        target_sheep_id: int,
        force_event_ctx: bool = True,
    ) -> Dict[str, np.ndarray]:
        conditioned = {
            k: (v.copy() if isinstance(v, np.ndarray) else v)
            for k, v in obs.items()
        }

        kmax = int(getattr(skill, "OUTLIER_KMAX", 2))
        slot_dim = int(getattr(skill, "OUTLIER_SLOT_DIM", 4))
        outliers_local = np.zeros((kmax, slot_dim), dtype=np.float32)
        outliers_global = np.zeros((kmax, slot_dim), dtype=np.float32)
        outlier_mask = np.zeros((kmax,), dtype=np.float32)
        event_ctx = np.array([1.0 if force_event_ctx else 0.0], dtype=np.float32)

        part = summary["partition"]
        sheep_ids = np.asarray(part.get("sheep_ids", np.zeros((0,), dtype=np.int64)), dtype=np.int64)
        sheep_positions = np.asarray(part.get("sheep_positions", np.zeros((0, 2), dtype=np.float32)), dtype=np.float32)
        nn_dists = np.asarray(part.get("nn_dists", np.zeros((0,), dtype=np.float32)), dtype=np.float32)
        core_centroid = np.asarray(part.get("core_centroid", summary["metrics"]["core_centroid"]), dtype=np.float32)
        dog_positions = np.asarray(summary["dog_positions"], dtype=np.float32)
        arena_length = float(env.env.arena_length)
        arena_width = float(env.env.arena_width)
        diag = float(np.sqrt(arena_length ** 2 + arena_width ** 2))

        match = np.where(sheep_ids == int(target_sheep_id))[0]
        if match.size > 0 and 0 <= herder_idx < dog_positions.shape[0]:
            idx = int(match[0])
            target_pos = sheep_positions[idx].astype(np.float32)
            dog_pos = dog_positions[herder_idx].astype(np.float32)
            dist_to_core = float(np.linalg.norm(target_pos - core_centroid))
            sev = float(nn_dists[idx]) if idx < len(nn_dists) else dist_to_core

            outliers_global[0] = np.array([
                np.clip((target_pos[0] - core_centroid[0]) / arena_length, -1.0, 1.0),
                np.clip((target_pos[1] - core_centroid[1]) / arena_width, -1.0, 1.0),
                np.clip(dist_to_core / diag, 0.0, 1.0) * 2.0 - 1.0,
                np.clip(sev / diag, 0.0, 1.0) * 2.0 - 1.0,
            ], dtype=np.float32)
            outliers_local[0, 0] = np.clip((target_pos[0] - dog_pos[0]) / arena_length, -1.0, 1.0)
            outliers_local[0, 1] = np.clip((target_pos[1] - dog_pos[1]) / arena_width, -1.0, 1.0)
            outliers_local[0, 2:] = outliers_global[0, 2:]
            outlier_mask[0] = 1.0
            event_ctx[0] = 1.0

        conditioned["outliers"] = outliers_local
        conditioned["outliers_global"] = outliers_global
        conditioned["outlier_mask"] = outlier_mask
        conditioned["event_ctx"] = event_ctx
        return conditioned

    def act(self, env: skill.HerdingSkillEnv, obs_list: List[Dict[str, np.ndarray]]) -> Tuple[np.ndarray, str]:
        summary = self._refresh_assignments(env)
        drive_actions = self.drive.act(obs_list)
        actions = drive_actions.copy()

        num_herders = len(obs_list)
        current_outlier_count = int(summary["metrics"]["outlier_count"])
        mode_list = ["drive"] * num_herders

        collect_indices: List[int] = []
        collect_obs_list: List[Dict[str, np.ndarray]] = []

        for herder_idx, sheep_id in sorted(self.assignments.items()):
            if 0 <= herder_idx < num_herders:
                collect_indices.append(int(herder_idx))
                collect_obs_list.append(
                    self._build_target_conditioned_obs(
                        env,
                        obs_list[herder_idx],
                        summary,
                        herder_idx=int(herder_idx),
                        target_sheep_id=int(sheep_id),
                        force_event_ctx=True,
                    )
                )

        if current_outlier_count <= 0 and len(collect_indices) == 0 and self.no_outlier_mode == "collect":
            collect_indices = list(range(num_herders))
            collect_obs_list = [o for o in obs_list]

        if collect_indices:
            collect_actions = self.collect.act(collect_obs_list)
            for local_idx, herder_idx in enumerate(collect_indices):
                actions[herder_idx] = collect_actions[local_idx]
                mode_list[herder_idx] = "collect"

        n_collect = sum(m == "collect" for m in mode_list)
        self.last_skill_ids = np.asarray([1 if m == "collect" else 0 for m in mode_list], dtype=np.int64)
        if n_collect == 0:
            mode = "drive"
        elif n_collect == num_herders:
            mode = "collect"
        else:
            mode = "hybrid"
        return actions.astype(np.float32), mode


class DriveOnlyPolicy:
    """Evaluate a learned Drive checkpoint as a standalone skill."""

    def __init__(self, drive_ckpt: str, device: str, mask_outlier_inputs: bool = True):
        self.device = torch.device(device if (device.startswith("cpu") or torch.cuda.is_available()) else "cpu")
        self.drive = make_skill_actor(drive_ckpt, str(self.device))
        self.eval_task = "drive"
        self.mask_outlier_inputs = bool(mask_outlier_inputs)
        self.last_skill_ids: np.ndarray = np.zeros((0,), dtype=np.int64)
        self.last_p_collect: np.ndarray = np.zeros((0,), dtype=np.float32)

    def reset(self, env: skill.HerdingSkillEnv) -> None:
        self.last_skill_ids = np.zeros((int(env.num_herders),), dtype=np.int64)
        self.last_p_collect = np.zeros((int(env.num_herders),), dtype=np.float32)

    def act(self, env: skill.HerdingSkillEnv, obs_list: List[Dict[str, np.ndarray]]) -> Tuple[np.ndarray, str]:
        drive_obs = mask_drive_outlier_obs_list(obs_list, enabled=self.mask_outlier_inputs)
        if hasattr(self.drive, "set_context"):
            self.drive.set_context(env, list(range(len(drive_obs))))
        actions = self.drive.act(drive_obs)
        n = len(obs_list)
        self.last_skill_ids = np.zeros((n,), dtype=np.int64)
        self.last_p_collect = np.zeros((n,), dtype=np.float32)
        return actions.astype(np.float32), "drive"


class CollectOnlyPolicy:
    """Evaluate a learned Collect checkpoint as a standalone skill."""

    def __init__(self, collect_ckpt: str, device: str, target_cage_obs: bool = False, target_mode: str = "shared_farthest"):
        self.device = torch.device(device if (device.startswith("cpu") or torch.cuda.is_available()) else "cpu")
        self.collect = make_skill_actor(collect_ckpt, str(self.device))
        self.eval_task = "collect"
        self.target_cage_obs = bool(target_cage_obs)
        self.target_mode = str(target_mode or "shared_farthest")
        self.last_skill_ids: np.ndarray = np.zeros((0,), dtype=np.int64)
        self.last_p_collect: np.ndarray = np.zeros((0,), dtype=np.float32)

    def reset(self, env: skill.HerdingSkillEnv) -> None:
        self.last_skill_ids = np.ones((int(env.num_herders),), dtype=np.int64)
        self.last_p_collect = np.ones((int(env.num_herders),), dtype=np.float32)

    def act(self, env: skill.HerdingSkillEnv, obs_list: List[Dict[str, np.ndarray]]) -> Tuple[np.ndarray, str]:
        collect_obs = obs_list
        if self.target_cage_obs and hasattr(env, "collect_reference_residual_context"):
            try:
                collect_obs, _ = env.collect_reference_residual_context(target_mode=self.target_mode)
            except TypeError:
                collect_obs, _ = env.collect_reference_residual_context()
        if hasattr(self.collect, "set_context"):
            self.collect.set_context(env, list(range(len(collect_obs))))
        actions = self.collect.act(collect_obs)
        n = len(obs_list)
        self.last_skill_ids = np.ones((n,), dtype=np.int64)
        self.last_p_collect = np.ones((n,), dtype=np.float32)
        return actions.astype(np.float32), "collect"


class SingleMixedPolicy:
    def __init__(self, mixed_ckpt: str, device: str):
        self.device = torch.device(device if (device.startswith("cpu") or torch.cuda.is_available()) else "cpu")
        self.policy = PolicyActor(mixed_ckpt, self.device)

    def reset(self, env: skill.HerdingSkillEnv) -> None:
        return None

    def act(self, env: skill.HerdingSkillEnv, obs_list: List[Dict[str, np.ndarray]]) -> Tuple[np.ndarray, str]:
        return self.policy.act(obs_list, deterministic=True), "mixed"


class HPGShepherdingPolicy:
    """HPG reproduction baseline wrapper.

    The HPG training script implements the paper-style low-level driver and
    high-level selector. This wrapper only adapts that implementation to the
    common evaluation loop and keeps the selector's chosen targets for a fixed
    option duration.
    """

    def __init__(
        self,
        hpg_script: str,
        driver_ckpt: str,
        selector_ckpt: str,
        device: str,
        target_hold_steps: int = 20,
        lr: float = 5e-4,
        driver_entropy_coef: float = 0.0,
        driver_init_log_std: float = -1.0,
        selector_entropy_coef: float = 0.0,
        action_mode: str = "vector",
    ):
        self.device_name = str(device)
        if self.device_name.startswith("cuda") and torch.cuda.is_available():
            try:
                torch.cuda.set_device(int(self.device_name.split(":", 1)[1]))
            except Exception:
                torch.cuda.set_device(0)
        self.hpg_mod = _import_from_candidates(
            "herding_hpg_shepherding_eval_dyn",
            [resolve_file_path(hpg_script, "HPG script")],
        )
        self.driver = self.hpg_mod.DriverPPO(
            lr=float(lr),
            entropy_coef=float(driver_entropy_coef),
            init_log_std=float(driver_init_log_std),
        )
        self.driver.load(resolve_file_path(driver_ckpt, "HPG driver checkpoint"), load_optim=False)
        self.selector = self.hpg_mod.SelectorMAPPO(lr=float(lr), entropy_coef=float(selector_entropy_coef))
        self.selector.load(resolve_file_path(selector_ckpt, "HPG selector checkpoint"), load_optim=False)
        self.driver.actor.eval()
        self.driver.critic.eval()
        self.selector.actor.eval()
        self.selector.critic.eval()
        self.target_hold_steps = max(1, int(target_hold_steps))
        self.action_mode = str(action_mode)
        self.target_ids: List[int] = []
        self.hold_remaining = 0
        self.last_skill_ids = np.zeros((0,), dtype=np.int64)
        self.last_p_collect = np.zeros((0,), dtype=np.float32)
        print(
            f"[HPGShepherdingPolicy] loaded selector={selector_ckpt} driver={driver_ckpt} "
            f"on {self.device_name} hold={self.target_hold_steps} action_mode={self.action_mode}",
            flush=True,
        )

    def _set_action_mode(self, env: skill.HerdingSkillEnv) -> None:
        if hasattr(env, "env_config"):
            env.env_config["action_mode"] = self.action_mode
        if getattr(env, "env", None) is not None:
            setattr(env.env, "action_mode", self.action_mode)

    def reset(self, env: skill.HerdingSkillEnv) -> None:
        self._set_action_mode(env)
        self.target_ids = []
        self.hold_remaining = 0
        self.last_skill_ids = np.zeros((int(env.num_herders),), dtype=np.int64)
        self.last_p_collect = np.zeros((int(env.num_herders),), dtype=np.float32)

    def act(self, env: skill.HerdingSkillEnv, obs_list: List[Dict[str, np.ndarray]]) -> Tuple[np.ndarray, str]:
        self._set_action_mode(env)
        num_herders = int(env.num_herders)
        if self.hold_remaining <= 0 or len(self.target_ids) != num_herders:
            obs, mask, _, slots = self.hpg_mod.selector_inputs(env)
            chosen_slots, _, _ = self.selector.act(obs, mask, deterministic=True)
            self.target_ids = [int(slots[i][int(chosen_slots[i])]) for i in range(num_herders)]
            self.hold_remaining = self.target_hold_steps
        actions = self.hpg_mod.low_level_actions(env, self.driver, self.target_ids)
        self.hold_remaining -= 1
        self.last_skill_ids = np.zeros((num_herders,), dtype=np.int64)
        self.last_p_collect = np.zeros((num_herders,), dtype=np.float32)
        return np.asarray(actions, dtype=np.float32), "drive"


# =========================================================
# Model wrappers
# =========================================================
def load_compat(module: torch.nn.Module, state: Dict[str, torch.Tensor]) -> None:
    own = module.state_dict()
    compatible = {}
    for k, v in state.items():
        k2 = k[len("module."):] if k.startswith("module.") else k
        if k2 in own and own[k2].shape == v.shape:
            compatible[k2] = v
    own.update(compatible)
    module.load_state_dict(own)



def safe_torch_load(path: str, map_location: Any):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def load_module_from_file(module_name: str, file_path: str):
    import importlib.util
    if not os.path.exists(file_path):
        raise FileNotFoundError(file_path)
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to load module from {file_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _extract_model_state(ckpt: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    if isinstance(ckpt, dict):
        for k in ["model", "state_dict", "model_state_dict"]:
            if k in ckpt:
                return ckpt[k]
    raise KeyError("Cannot find model state in classifier checkpoint.")


class SourceProbe(torch.nn.Module):
    def __init__(self, latent_dim: int):
        super().__init__()
        self.fc = torch.nn.Linear(latent_dim, 2)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.fc(z)


class DirectFrozenRoleEncoder:
    """Frozen classifier encoder used only to obtain p_collect for direct skill selection."""

    def __init__(self, classifier_script: str, classifier_run_dir: str, device: str):
        self.device = torch.device(device if (device.startswith("cpu") or torch.cuda.is_available()) else "cpu")
        self.module = load_module_from_file("direct_role_classifier_module", classifier_script)
        self.flatten_fn = getattr(self.module, "flatten_policy_obs_wo_event", None)
        if self.flatten_fn is None:
            self.flatten_fn = getattr(self.module, "flatten_local_obs_wo_event", None)
        if self.flatten_fn is None:
            raise AttributeError("Classifier script must define flatten_policy_obs_wo_event or flatten_local_obs_wo_event.")

        ckpt_path = os.path.join(classifier_run_dir, "best_role_encoder.pt")
        ckpt = safe_torch_load(ckpt_path, map_location="cpu")
        state = _extract_model_state(ckpt)
        cls = self.module.RoleLatentModel

        import inspect
        sig = inspect.signature(cls.__init__)
        kwargs = {}
        args_pack = ckpt.get("args", {}) if isinstance(ckpt, dict) else {}
        for name, param in sig.parameters.items():
            if name == "self":
                continue
            if name in ckpt:
                kwargs[name] = ckpt[name]
            elif name in args_pack:
                kwargs[name] = args_pack[name]
            elif param.default is not inspect._empty:
                kwargs[name] = param.default
            else:
                raise TypeError(f"Cannot infer required RoleLatentModel arg: {name}")

        self.model = cls(**kwargs).to(self.device)
        self.model.load_state_dict(state, strict=True)
        self.model.eval()
        for prm in self.model.parameters():
            prm.requires_grad_(False)
        self.latent_dim = int(getattr(self.model, "latent_dim", kwargs.get("latent_dim", 16)))
        self.probe: Optional[SourceProbe] = None

        emb_path = os.path.join(classifier_run_dir, "train_embeddings.pt")
        if os.path.exists(emb_path):
            pack = safe_torch_load(emb_path, map_location="cpu")
            z_train = np.asarray(pack["z"], dtype=np.float32)
            y_train = np.asarray(pack["y"], dtype=np.int64)
            self.probe = self._train_probe(z_train, y_train)
        else:
            print(f"[DirectFrozenRoleEncoder] train_embeddings.pt not found; p_collect will be 0.5: {emb_path}")
        print(f"[DirectFrozenRoleEncoder] loaded {ckpt_path} | latent_dim={self.latent_dim}")

    def _train_probe(self, z_train: np.ndarray, y_train: np.ndarray) -> SourceProbe:
        probe = SourceProbe(z_train.shape[1]).to(self.device)
        opt = torch.optim.AdamW(probe.parameters(), lr=1e-2, weight_decay=1e-4)
        if z_train.shape[0] > 50000:
            rng = np.random.default_rng(0)
            idx = rng.choice(z_train.shape[0], size=50000, replace=False)
            z_train = z_train[idx]
            y_train = y_train[idx]
        x = torch.tensor(z_train, dtype=torch.float32, device=self.device)
        y = torch.tensor(y_train, dtype=torch.long, device=self.device)
        if x.numel() == 0:
            probe.eval()
            return probe
        for _ in range(100):
            logits = probe(x)
            loss = torch.nn.functional.cross_entropy(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        probe.eval()
        for prm in probe.parameters():
            prm.requires_grad_(False)
        return probe

    @torch.no_grad()
    def p_collect(self, obs_list: List[Dict[str, np.ndarray]]) -> np.ndarray:
        if len(obs_list) == 0:
            return np.zeros((0,), dtype=np.float32)
        flat = np.stack([self.flatten_fn(o).astype(np.float32) for o in obs_list], axis=0)
        x = torch.tensor(flat, dtype=torch.float32, device=self.device)
        z = self.model.encode(x)
        if self.probe is None:
            p_collect = torch.full((z.size(0),), 0.5, dtype=torch.float32, device=self.device)
        else:
            p_collect = torch.softmax(self.probe(z), dim=-1)[:, 1]
        return p_collect.detach().cpu().numpy().astype(np.float32)


def _finite2(x: np.ndarray) -> bool:
    return bool(np.all(np.isfinite(x)))


def _real_token_velocity(curr: np.ndarray, prev: Optional[np.ndarray], dt: float) -> np.ndarray:
    if prev is None or not _finite2(curr) or not _finite2(prev):
        return np.zeros(2, dtype=np.float32)
    return ((curr - prev) / max(float(dt), EPS)).astype(np.float32)


def build_real_entity_tokens_for_herder(
    env: skill.HerdingSkillEnv,
    summary: Dict[str, Any],
    prev_summary: Optional[Dict[str, Any]],
    herder_idx: int,
    outlier_visibility_radius: float = 0.0,
    outlier_visibility_mode: str = "radius",
    learned_visibility_owners: Optional[np.ndarray] = None,
    explicit_visible_outlier_indices: Optional[Sequence[int]] = None,
    sort_visible_outliers_by_distance: bool = True,
) -> np.ndarray:
    """Build the real-data entity-token classifier input for one simulated herder."""
    part = summary["partition"]
    metrics = summary["metrics"]
    dogs = np.asarray(summary["dog_positions"], dtype=np.float32)
    dog_i = min(int(herder_idx), max(0, dogs.shape[0] - 1))
    dog = dogs[dog_i].astype(np.float32)
    prev_dog = None
    if prev_summary is not None:
        prev_dogs = np.asarray(prev_summary["dog_positions"], dtype=np.float32)
        if dog_i < prev_dogs.shape[0]:
            prev_dog = prev_dogs[dog_i].astype(np.float32)

    core = np.asarray(metrics["core_centroid"], dtype=np.float32)
    prev_core = None if prev_summary is None else np.asarray(prev_summary["metrics"]["core_centroid"], dtype=np.float32)
    goal = np.asarray(summary["goal"], dtype=np.float32)
    n_sheep = int(np.asarray(part["sheep_positions"]).shape[0])
    flock_norm = float(max(n_sheep, 1) ** (2.0 / 3.0))
    dt = float(getattr(env.env, "flock_dt", 0.05))

    tokens = np.zeros((len(REAL_TOKEN_NAMES), REAL_TOKEN_DIM), dtype=np.float32)
    dog_v = _real_token_velocity(dog, prev_dog, dt) / flock_norm
    core_v = _real_token_velocity(core, prev_core, dt) / flock_norm
    tokens[0] = np.array([0.0, 0.0, dog_v[0], dog_v[1], 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    tokens[1] = np.array(
        [
            (core[0] - dog[0]) / flock_norm,
            (core[1] - dog[1]) / flock_norm,
            core_v[0],
            core_v[1],
            float(metrics["mean_radius"]) / flock_norm,
            float(metrics["max_radius"]) / flock_norm,
            float(np.asarray(part["core_positions"]).shape[0]) / max(float(n_sheep), 1.0),
            1.0,
        ],
        dtype=np.float32,
    )

    group_pos = np.asarray(part.get("outlier_group_centroids", np.zeros((0, 2), dtype=np.float32)), dtype=np.float32)
    group_sizes = np.asarray(part.get("outlier_group_sizes", np.zeros((0,), dtype=np.float32)), dtype=np.float32)
    if group_pos.shape[0] > 0:
        out_pos = group_pos
        out_sizes = group_sizes
    else:
        out_pos = np.asarray(part["outlier_positions"], dtype=np.float32)
        out_sizes = np.ones((out_pos.shape[0],), dtype=np.float32)

    visibility_mode = str(outlier_visibility_mode or "radius")
    if visibility_mode == "all":
        visibility_mode = "radius"
        outlier_visibility_radius = 0.0
    if visibility_mode not in {"radius", "nearest_owner", "nearest_owner_radius", "learned_owner"}:
        raise ValueError(f"unknown outlier_visibility_mode={outlier_visibility_mode!r}")

    if out_pos.shape[0] > 0:
        dists = np.linalg.norm(out_pos.astype(np.float32) - dog.reshape(1, 2), axis=1)
        keep = np.ones((out_pos.shape[0],), dtype=bool)
        if explicit_visible_outlier_indices is not None:
            explicit = {
                int(i)
                for i in np.asarray(list(explicit_visible_outlier_indices), dtype=np.int64).reshape(-1).tolist()
                if 0 <= int(i) < out_pos.shape[0]
            }
            keep[:] = False
            for idx in explicit:
                keep[int(idx)] = True
        else:
            if visibility_mode in {"radius", "nearest_owner_radius"} and float(outlier_visibility_radius) > 0.0:
                keep = dists <= float(outlier_visibility_radius)
            if visibility_mode in {"nearest_owner", "nearest_owner_radius"}:
                all_dogs = dogs.astype(np.float32)
                if all_dogs.shape[0] > 0:
                    owner = np.argmin(
                        np.linalg.norm(out_pos[:, None, :].astype(np.float32) - all_dogs[None, :, :], axis=2),
                        axis=1,
                    ).astype(np.int64)
                    keep = keep & (owner == int(dog_i))
            if visibility_mode == "learned_owner":
                owners = np.asarray(learned_visibility_owners if learned_visibility_owners is not None else [], dtype=np.int64).reshape(-1)
                if owners.shape[0] >= out_pos.shape[0]:
                    keep = keep & (owners[: out_pos.shape[0]] == int(dog_i))
                else:
                    keep[:] = False
        order = np.arange(out_pos.shape[0], dtype=np.int64)
        if bool(sort_visible_outliers_by_distance):
            order = np.argsort(dists).astype(np.int64)
        order = [int(i) for i in order.tolist() if bool(keep[int(i)])]
        out_pos = out_pos[order].astype(np.float32) if order else np.zeros((0, 2), dtype=np.float32)
        if out_sizes.shape[0] > 0:
            out_sizes = out_sizes[order].astype(np.float32) if order else np.zeros((0,), dtype=np.float32)
        else:
            out_sizes = np.ones((out_pos.shape[0],), dtype=np.float32)

    prev_out_pos = None
    if prev_summary is not None:
        prev_part = prev_summary["partition"]
        prev_group_pos = np.asarray(prev_part.get("outlier_group_centroids", np.zeros((0, 2), dtype=np.float32)), dtype=np.float32)
        if prev_group_pos.shape[0] > 0:
            prev_out_pos = prev_group_pos
        else:
            prev_out_pos = np.asarray(prev_part["outlier_positions"], dtype=np.float32)
        if prev_out_pos is not None and prev_out_pos.shape[0] > 0 and out_pos.shape[0] > 0:
            # Previous group ordering may differ after visibility sorting.  Use
            # nearest previous position for velocity, which is robust to hidden
            # groups and avoids leaking currently invisible groups.
            prev_ordered = []
            for p_now in out_pos:
                j = int(np.argmin(np.linalg.norm(prev_out_pos.astype(np.float32) - p_now.reshape(1, 2), axis=1)))
                prev_ordered.append(prev_out_pos[j].astype(np.float32))
            prev_out_pos = np.stack(prev_ordered, axis=0).astype(np.float32)
    for slot in range(min(3, out_pos.shape[0])):
        p = out_pos[slot].astype(np.float32)
        prev_p = None
        if prev_out_pos is not None and slot < prev_out_pos.shape[0]:
            prev_p = prev_out_pos[slot].astype(np.float32)
        out_v = _real_token_velocity(p, prev_p, dt) / flock_norm
        entity_size = float(out_sizes[slot]) if slot < out_sizes.shape[0] else 1.0
        tokens[2 + slot] = np.array(
            [
                (p[0] - dog[0]) / flock_norm,
                (p[1] - dog[1]) / flock_norm,
                out_v[0],
                out_v[1],
                0.0,
                0.0,
                entity_size / max(float(n_sheep), 1.0),
                1.0,
            ],
            dtype=np.float32,
        )

    tokens[-1] = np.array(
        [
            (goal[0] - dog[0]) / flock_norm,
            (goal[1] - dog[1]) / flock_norm,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
        ],
        dtype=np.float32,
    )
    return np.clip(tokens, -50.0, 50.0)


class RealEntityRelationClassifier(torch.nn.Module):
    """Entity-token sequence classifier architecture used by the real-sheep checkpoint."""

    def __init__(
        self,
        seq_len: int,
        num_tokens: int,
        token_dim: int,
        model_dim: int = 96,
        num_heads: int = 4,
        num_layers: int = 2,
        temporal_dim: int = 96,
        dropout: float = 0.10,
    ):
        super().__init__()
        self.seq_len = int(seq_len)
        self.num_tokens = int(num_tokens)
        self.token_dim = int(token_dim)
        self.model_dim = int(model_dim)
        self.token_proj = torch.nn.Sequential(
            torch.nn.Linear(token_dim, model_dim),
            torch.nn.LayerNorm(model_dim),
            torch.nn.SiLU(),
        )
        self.type_embed = torch.nn.Embedding(num_tokens, model_dim)
        self.time_embed = torch.nn.Parameter(torch.randn(seq_len, model_dim) * 0.02)
        enc_layer = torch.nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=num_heads,
            dim_feedforward=model_dim * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.entity_encoder = torch.nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.temporal = torch.nn.GRU(model_dim, temporal_dim, batch_first=True, bidirectional=True)
        self.head = torch.nn.Sequential(
            torch.nn.LayerNorm(temporal_dim * 2),
            torch.nn.Linear(temporal_dim * 2, temporal_dim),
            torch.nn.SiLU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(temporal_dim, 2),
        )

    def encode(self, tokens: torch.Tensor) -> torch.Tensor:
        b, t, k, _ = tokens.shape
        type_ids = torch.arange(k, device=tokens.device)
        x = self.token_proj(tokens) + self.type_embed(type_ids)[None, None, :, :] + self.time_embed[:t][None, :, None, :]
        valid = tokens[..., -1] > -0.5
        x2 = x.reshape(b * t, k, self.model_dim)
        mask = ~valid.reshape(b * t, k)
        x2 = self.entity_encoder(x2, src_key_padding_mask=mask)
        weights = valid.float().reshape(b * t, k, 1)
        frame = (x2 * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        frame = frame.reshape(b, t, self.model_dim)
        h, _ = self.temporal(frame)
        return h.mean(dim=1)

    def forward(self, tokens: torch.Tensor) -> Dict[str, torch.Tensor]:
        z = self.encode(tokens)
        return {"z": z, "logits": self.head(z)}


class RealEntityRoleEncoder:
    """Adapter that feeds the real-data entity classifier to router policies."""

    def __init__(
        self,
        classifier_ckpt: str,
        device: str,
        compat_latent_dim: int = 16,
        compat_mode: str = "zeros",
        outlier_visibility_radius: float = 0.0,
        outlier_visibility_mode: str = "radius",
        learned_visibility_ckpt: str = "",
        visibility_owner_ablation: str = "none",
        sort_visible_outliers_by_distance: bool = True,
    ):
        self.device = torch.device(device if (str(device).startswith("cpu") or torch.cuda.is_available()) else "cpu")
        classifier_ckpt = resolve_file_path(classifier_ckpt, "real entity classifier checkpoint")
        ckpt = safe_torch_load(classifier_ckpt, map_location=self.device)
        metadata = ckpt.get("metadata", {})
        model_args = metadata.get("args", {})
        self.seq_len = int(model_args.get("seq_len", 16))
        self.mean = np.asarray(metadata.get("feature_normalizer", {}).get("mean", np.zeros(REAL_TOKEN_DIM)), dtype=np.float32)
        self.std = np.asarray(metadata.get("feature_normalizer", {}).get("std", np.ones(REAL_TOKEN_DIM)), dtype=np.float32)
        self.model = RealEntityRelationClassifier(
            seq_len=self.seq_len,
            num_tokens=len(REAL_TOKEN_NAMES),
            token_dim=REAL_TOKEN_DIM,
            model_dim=int(model_args.get("model_dim", 96)),
            num_heads=int(model_args.get("num_heads", 4)),
            num_layers=int(model_args.get("num_layers", 2)),
            temporal_dim=int(model_args.get("temporal_dim", 96)),
            dropout=float(model_args.get("dropout", 0.10)),
        ).to(self.device)
        self.model.load_state_dict(ckpt["model"], strict=True)
        self.model.eval()
        for prm in self.model.parameters():
            prm.requires_grad_(False)
        self.real_latent_dim = int(model_args.get("temporal_dim", 96)) * 2
        self.latent_dim = int(max(0, compat_latent_dim))
        self.out_dim = self.latent_dim + 1
        self.compat_mode = str(compat_mode)
        self.outlier_visibility_radius = float(max(0.0, outlier_visibility_radius))
        self.outlier_visibility_mode = str(outlier_visibility_mode or "radius")
        self.learned_visibility_ckpt = str(learned_visibility_ckpt or "")
        self.visibility_owner_ablation = str(visibility_owner_ablation or "none")
        self.visibility_scorer: Optional[VisibilityAssignmentNet] = None
        self.visibility_mean: Optional[np.ndarray] = None
        self.visibility_std: Optional[np.ndarray] = None
        if self.outlier_visibility_mode == "learned_owner":
            if not self.learned_visibility_ckpt:
                raise ValueError("--classifier_topk_real_classifier_learned_visibility_ckpt is required for learned_owner visibility")
            pack = safe_torch_load(resolve_file_path(self.learned_visibility_ckpt, "learned visibility checkpoint"), map_location=self.device)
            in_dim = int(pack.get("in_dim", VISIBILITY_PAIR_FEATURE_DIM) or VISIBILITY_PAIR_FEATURE_DIM)
            hidden_dim = int(pack.get("hidden_dim", 64) or 64)
            self.visibility_scorer = VisibilityAssignmentNet(in_dim=in_dim, hidden_dim=hidden_dim).to(self.device)
            state = pack.get("model", pack)
            if isinstance(state, dict) and any(str(k).startswith("net.") for k in state.keys()):
                self.visibility_scorer.load_state_dict(state, strict=True)
            else:
                self.visibility_scorer.load_state_dict(state, strict=True)
            self.visibility_scorer.eval()
            self.visibility_mean = np.asarray(pack.get("mean", np.zeros((in_dim,), dtype=np.float32)), dtype=np.float32).reshape(-1)
            self.visibility_std = np.maximum(
                np.asarray(pack.get("std", np.ones((in_dim,), dtype=np.float32)), dtype=np.float32).reshape(-1),
                1e-6,
            )
        self.sort_visible_outliers_by_distance = bool(sort_visible_outliers_by_distance)
        self._states: Dict[int, Dict[str, Any]] = {}
        print(
            f"[RealEntityRoleEncoder] loaded {classifier_ckpt} | seq_len={self.seq_len} "
            f"real_latent={self.real_latent_dim} compat_out_dim={self.out_dim} mode={self.compat_mode} "
            f"outlier_visibility_mode={self.outlier_visibility_mode} "
            f"outlier_visibility_radius={self.outlier_visibility_radius}",
            flush=True,
        )

    def reset(self, env: Optional[skill.HerdingSkillEnv] = None) -> None:
        if env is None:
            self._states.clear()
        else:
            self._states.pop(id(env), None)

    def _state_for_env(self, env: skill.HerdingSkillEnv) -> Dict[str, Any]:
        return self._states.setdefault(
            id(env),
            {
                "prev_summary": None,
                "histories": [],
                "last_key": None,
                "last_feat": None,
                "last_visibility_owners": None,
            },
        )

    def _cache_key(self, env: skill.HerdingSkillEnv, n: int) -> Tuple[int, int, int]:
        step = int(getattr(env, "step_count", -1))
        inner_id = id(getattr(env, "env", None))
        return (step, int(n), inner_id)

    def _append_current_tokens(
        self,
        env: skill.HerdingSkillEnv,
        obs_list: List[Dict[str, np.ndarray]],
    ) -> Tuple[Dict[str, Any], int, Tuple[int, int, int]]:
        n = len(obs_list)
        state = self._state_for_env(env)
        cache_key = self._cache_key(env, n)
        if state.get("last_observed_key") == cache_key:
            return state, n, cache_key
        histories: List[List[np.ndarray]] = state["histories"]
        while len(histories) < n:
            histories.append([])
        if len(histories) > n:
            del histories[n:]

        summary = get_summary(env)
        prev_summary = state.get("prev_summary")
        learned_owners = None
        if self.outlier_visibility_mode == "learned_owner":
            assert self.visibility_scorer is not None
            learned_owners = predict_visibility_owners(
                summary,
                self.visibility_scorer,
                self.device,
                mean=self.visibility_mean,
                std=self.visibility_std,
            )
            if self.visibility_owner_ablation == "roll" and n > 1:
                learned_owners = (learned_owners + 1) % int(n)
            elif self.visibility_owner_ablation == "random" and n > 1:
                learned_owners = np.random.randint(0, int(n), size=learned_owners.shape, dtype=np.int64)
            elif self.visibility_owner_ablation not in {"none", "roll", "random"}:
                raise ValueError(f"unknown visibility_owner_ablation={self.visibility_owner_ablation!r}")
        state["last_visibility_owners"] = None if learned_owners is None else learned_owners.copy()
        for i in range(n):
            tok = build_real_entity_tokens_for_herder(
                env,
                summary,
                prev_summary,
                i,
                outlier_visibility_radius=self.outlier_visibility_radius,
                outlier_visibility_mode=self.outlier_visibility_mode,
                learned_visibility_owners=learned_owners,
                sort_visible_outliers_by_distance=self.sort_visible_outliers_by_distance,
            )
            histories[i].append(tok)
        state["prev_summary"] = summary
        state["last_observed_key"] = cache_key
        state["last_key"] = None
        state["last_feat"] = None
        return state, n, cache_key

    def observe_env(self, env: skill.HerdingSkillEnv, obs_list: List[Dict[str, np.ndarray]]) -> None:
        self._append_current_tokens(env, obs_list)

    def _pad_history(self, history: List[np.ndarray]) -> np.ndarray:
        if not history:
            return np.zeros((self.seq_len, len(REAL_TOKEN_NAMES), REAL_TOKEN_DIM), dtype=np.float32)
        seq = np.stack(history[-self.seq_len:], axis=0).astype(np.float32)
        if seq.shape[0] < self.seq_len:
            pad = np.repeat(seq[:1], self.seq_len - seq.shape[0], axis=0)
            seq = np.concatenate([pad, seq], axis=0)
        return seq[-self.seq_len:]

    def _compat_latent(self, z: torch.Tensor, p_collect: torch.Tensor) -> torch.Tensor:
        if self.latent_dim <= 0:
            return torch.zeros((z.size(0), 0), dtype=torch.float32, device=z.device)
        mode = self.compat_mode
        if mode in {"real_first16", "real_full"}:
            if z.size(1) >= self.latent_dim:
                return z[:, : self.latent_dim]
            pad = torch.zeros((z.size(0), self.latent_dim - z.size(1)), dtype=z.dtype, device=z.device)
            return torch.cat([z, pad], dim=-1)
        if mode == "p_repeat":
            return p_collect[:, None].repeat(1, self.latent_dim)
        return torch.zeros((z.size(0), self.latent_dim), dtype=torch.float32, device=z.device)

    @torch.no_grad()
    def encode_from_env(self, env: skill.HerdingSkillEnv, obs_list: List[Dict[str, np.ndarray]]) -> torch.Tensor:
        state, n, cache_key = self._append_current_tokens(env, obs_list)
        if state.get("last_key") == cache_key and state.get("last_feat") is not None:
            return state["last_feat"]
        histories: List[List[np.ndarray]] = state["histories"]

        batch = np.stack([self._pad_history(histories[i]) for i in range(n)], axis=0)
        batch = ((batch - self.mean.reshape(1, 1, 1, -1)) / np.maximum(self.std.reshape(1, 1, 1, -1), 1e-6)).astype(np.float32)
        xt = torch.from_numpy(batch).to(self.device)
        out = self.model(xt)
        probs = torch.softmax(out["logits"], dim=-1)
        p_collect = probs[:, 1]
        if self.compat_mode == "zero_all":
            p_collect = torch.full_like(p_collect, 0.5)
        latent = self._compat_latent(out["z"], p_collect)
        feat = torch.cat([latent, p_collect[:, None]], dim=-1).detach()
        state["last_key"] = cache_key
        state["last_feat"] = feat
        return feat

    def latest_visibility_owners(self, env: skill.HerdingSkillEnv) -> Optional[np.ndarray]:
        """Return the learned group-to-Herder assignment from the latest observation."""
        owners = self._state_for_env(env).get("last_visibility_owners")
        if owners is None:
            return None
        return np.asarray(owners, dtype=np.int64).reshape(-1).copy()

    @torch.no_grad()
    def encode_from_env_with_visibility_owners(
        self,
        env: skill.HerdingSkillEnv,
        obs_list: List[Dict[str, np.ndarray]],
        owners: Sequence[int],
    ) -> torch.Tensor:
        """Encode using an externally supplied outlier_group -> Herder owner map."""
        n = len(obs_list)
        state = self._state_for_env(env)
        step = int(getattr(env, "step_count", -1))
        inner_id = id(getattr(env, "env", None))
        owner_tuple = tuple(int(x) for x in np.asarray(list(owners), dtype=np.int64).reshape(-1).tolist())
        cache_key = (step, int(n), inner_id, owner_tuple)
        if state.get("last_external_owner_key") == cache_key and state.get("last_external_owner_feat") is not None:
            return state["last_external_owner_feat"]
        histories_map: Dict[Tuple[int, ...], List[List[np.ndarray]]] = state.setdefault("external_owner_histories", {})
        histories = histories_map.setdefault(owner_tuple, [])
        while len(histories) < n:
            histories.append([])
        if len(histories) > n:
            del histories[n:]
        summary = get_summary(env)
        prev_summary = state.get("external_owner_prev_summary", state.get("prev_summary"))
        owners_arr = np.asarray(owner_tuple, dtype=np.int64).reshape(-1)
        for i in range(n):
            tok = build_real_entity_tokens_for_herder(
                env,
                summary,
                prev_summary,
                i,
                outlier_visibility_radius=0.0,
                outlier_visibility_mode="learned_owner",
                learned_visibility_owners=owners_arr,
                sort_visible_outliers_by_distance=self.sort_visible_outliers_by_distance,
            )
            histories[i].append(tok)
            if len(histories[i]) > self.seq_len:
                del histories[i][: len(histories[i]) - self.seq_len]
        batch = np.stack([self._pad_history(histories[i]) for i in range(n)], axis=0).astype(np.float32)
        batch = ((batch - self.mean.reshape(1, 1, 1, -1)) / np.maximum(self.std.reshape(1, 1, 1, -1), 1e-6)).astype(np.float32)
        out = self.model(torch.from_numpy(batch).to(self.device))
        probs = torch.softmax(out["logits"], dim=-1)
        p_collect = probs[:, 1]
        if self.compat_mode == "zero_all":
            p_collect = torch.full_like(p_collect, 0.5)
        latent = self._compat_latent(out["z"], p_collect)
        feat = torch.cat([latent, p_collect[:, None]], dim=-1).detach()
        state["external_owner_prev_summary"] = summary
        state["prev_summary"] = summary
        state["last_external_owner_key"] = cache_key
        state["last_external_owner_feat"] = feat
        state["last_visibility_owners"] = owners_arr.copy()
        state["last_key"] = None
        state["last_feat"] = None
        return feat

    @torch.no_grad()
    def score_outlier_group_pairs_from_env(
        self,
        env: skill.HerdingSkillEnv,
        obs_list: List[Dict[str, np.ndarray]],
    ) -> np.ndarray:
        """Return p_collect[herder, outlier_group] with only that group visible.

        This supports an outlier-centric assignment rule: every outlier group
        asks every Herder's frozen classifier "if this is the visible outlier,
        should this Herder collect?", then the policy assigns the group to the
        highest-scoring Herder.
        """
        del obs_list  # obs count is enough; classifier tokens are built from env summary.
        summary = get_summary(env)
        part = summary["partition"]
        group_pos = np.asarray(part.get("outlier_group_centroids", np.zeros((0, 2), dtype=np.float32)), dtype=np.float32)
        if group_pos.shape[0] <= 0:
            group_pos = np.asarray(part.get("outlier_positions", np.zeros((0, 2), dtype=np.float32)), dtype=np.float32).reshape((-1, 2))
        dogs = np.asarray(summary.get("dog_positions", np.zeros((0, 2), dtype=np.float32)), dtype=np.float32).reshape((-1, 2))
        n = int(dogs.shape[0])
        g_count = int(group_pos.shape[0])
        if n <= 0 or g_count <= 0:
            return np.zeros((max(n, 0), max(g_count, 0)), dtype=np.float32)

        state = self._state_for_env(env)
        step = int(getattr(env, "step_count", -1))
        inner_id = id(getattr(env, "env", None))
        pair_key = (step, n, inner_id, g_count)
        if state.get("last_pair_key") == pair_key and state.get("last_pair_p") is not None:
            return np.asarray(state["last_pair_p"], dtype=np.float32).copy()

        pair_histories: Dict[Tuple[int, int], List[np.ndarray]] = state.setdefault("pair_histories", {})
        prev_summary = state.get("pair_prev_summary", state.get("prev_summary"))
        rows: List[np.ndarray] = []
        for herder_idx in range(n):
            for group_idx in range(g_count):
                tok = build_real_entity_tokens_for_herder(
                    env,
                    summary,
                    prev_summary,
                    herder_idx,
                    outlier_visibility_radius=self.outlier_visibility_radius,
                    outlier_visibility_mode=self.outlier_visibility_mode,
                    learned_visibility_owners=None,
                    explicit_visible_outlier_indices=[int(group_idx)],
                    sort_visible_outliers_by_distance=False,
                )
                hist = pair_histories.setdefault((int(herder_idx), int(group_idx)), [])
                hist.append(tok)
                if len(hist) > self.seq_len:
                    del hist[: len(hist) - self.seq_len]
                rows.append(self._pad_history(hist))

        batch = np.stack(rows, axis=0).astype(np.float32)
        batch = ((batch - self.mean.reshape(1, 1, 1, -1)) / np.maximum(self.std.reshape(1, 1, 1, -1), 1e-6)).astype(np.float32)
        out = self.model(torch.from_numpy(batch).to(self.device))
        probs = torch.softmax(out["logits"], dim=-1)[:, 1].detach().cpu().numpy().astype(np.float32)
        p_matrix = np.clip(probs.reshape(n, g_count), 0.0, 1.0).astype(np.float32)
        state["pair_prev_summary"] = summary
        state["prev_summary"] = summary
        state["last_pair_key"] = pair_key
        state["last_pair_p"] = p_matrix.copy()
        state["last_observed_key"] = pair_key[:3]
        state["last_key"] = None
        state["last_feat"] = None
        return p_matrix

    def encode(self, obs_list: List[Dict[str, np.ndarray]]) -> torch.Tensor:
        p_collect = torch.full((len(obs_list), 1), 0.5, dtype=torch.float32, device=self.device)
        latent = torch.zeros((len(obs_list), self.latent_dim), dtype=torch.float32, device=self.device)
        return torch.cat([latent, p_collect], dim=-1)

    def debug_from_role_features(self, role_feat: np.ndarray) -> Dict[str, np.ndarray]:
        arr = np.asarray(role_feat, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None]
        n = int(arr.shape[0])
        p_collect = arr[:, self.latent_dim] if arr.shape[1] > self.latent_dim else np.full((n,), 0.5, dtype=np.float32)
        pc1 = arr[:, 0] if arr.shape[1] > 0 else np.zeros((n,), dtype=np.float32)
        pc2 = arr[:, 1] if arr.shape[1] > 1 else np.zeros((n,), dtype=np.float32)
        return {
            "pc1": np.asarray(pc1, dtype=np.float32),
            "pc2": np.asarray(pc2, dtype=np.float32),
            "p_collect": np.asarray(p_collect, dtype=np.float32),
        }

    def debug_from_obs(self, obs_list: List[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
        n = len(obs_list)
        return {
            "pc1": np.zeros((n,), dtype=np.float32),
            "pc2": np.zeros((n,), dtype=np.float32),
            "p_collect": np.full((n,), 0.5, dtype=np.float32),
        }


def fit_real_classifier_pca_role_decoder(
    role_encoder: RealEntityRoleEncoder,
    drive_actor: Any,
    collect_actor: Any,
    device: torch.device,
    ref_steps: int = 180,
    stride: int = 2,
) -> Dict[str, np.ndarray]:
    """Fit a tiny PCA-centroid decoder from frozen classifier latents.

    This is intentionally not a Router: reference Drive/Collect rollouts only
    define two latent-space prototypes.  Online decisions are per-Herder nearest
    prototype in the classifier latent PCA space.
    """
    del device  # kept for call-site readability; actors/encoder own devices.
    specs = [
        ("drive", 1, 20, 0, 11),
        ("drive", 1, 30, 0, 22),
        ("collect", 2, 20, 1, 2026293101),
        ("collect", 2, 30, 1, 2026303102),
    ]
    zs: List[np.ndarray] = []
    ys: List[int] = []
    ref_steps = int(max(1, ref_steps))
    stride = int(max(1, stride))
    for label, n_herders, n_sheep, n_outliers, seed in specs:
        set_seed(int(seed))
        _, arena_size, goal_radius = compute_scaled_params(
            int(n_sheep),
            arena_scale_power=0.5,
            goal_scale_power=0.6,
        )
        env = create_skill_env(int(n_herders), arena_size=arena_size, max_steps=ref_steps)
        obs_list = env.reset(num_herders=int(n_herders), num_sheep=int(n_sheep), num_outliers=int(n_outliers))
        apply_scaled_env_post_reset(env, arena_size=arena_size, goal_radius=goal_radius)
        role_encoder.reset(env)
        done = False
        step = 0
        while not done and step < ref_steps:
            feat = role_encoder.encode_from_env(env, obs_list).detach().cpu().numpy().astype(np.float32)
            if feat.ndim == 2 and feat.shape[1] > 1 and (step % stride == 0):
                latent = feat[:, :-1].astype(np.float32)
                zs.append(latent)
                ys.extend([1 if label == "collect" else 0] * int(latent.shape[0]))
            if label == "drive":
                actions = drive_actor.act(mask_drive_outlier_obs_list(obs_list, enabled=True))
            else:
                actions = collect_actor.act(obs_list)
            obs_list, _, done, _ = env.step(np.clip(actions, -1.0, 1.0).astype(np.float32))
            step += 1
    role_encoder.reset()
    if not zs:
        raise RuntimeError("cannot fit PCA role decoder: no reference latent samples")
    z = np.concatenate(zs, axis=0).astype(np.float32)
    y = np.asarray(ys, dtype=np.int64).reshape(-1)
    if z.ndim != 2 or z.shape[0] != y.shape[0] or z.shape[1] <= 0:
        raise RuntimeError(f"bad reference latent shape for PCA decoder: z={z.shape}, y={y.shape}")
    if np.sum(y == 0) <= 0 or np.sum(y == 1) <= 0:
        raise RuntimeError("cannot fit PCA role decoder: missing drive or collect reference samples")
    mean = z.mean(axis=0).astype(np.float32)
    centered = (z - mean.reshape(1, -1)).astype(np.float32)
    _, _, vh = np.linalg.svd(centered.astype(np.float64), full_matrices=False)
    dim = int(min(2, vh.shape[0]))
    basis = vh[:dim].T.astype(np.float32)
    if dim < 2:
        basis = np.pad(basis, ((0, 0), (0, 2 - dim)), constant_values=0.0).astype(np.float32)
    coords = centered @ basis
    drive_centroid = coords[y == 0].mean(axis=0).astype(np.float32)
    collect_centroid = coords[y == 1].mean(axis=0).astype(np.float32)
    sep = float(np.linalg.norm(collect_centroid - drive_centroid))
    return {
        "mean": mean,
        "basis": basis,
        "drive_centroid": drive_centroid,
        "collect_centroid": collect_centroid,
        "separation": np.asarray([sep], dtype=np.float32),
        "n_drive": np.asarray([int(np.sum(y == 0))], dtype=np.int64),
        "n_collect": np.asarray([int(np.sum(y == 1))], dtype=np.int64),
    }


class MinimalDriveActor:
    def __init__(self, ckpt_path: str, device: str):
        self.device = torch.device(device if (device.startswith("cpu") or torch.cuda.is_available()) else "cpu")
        self.actor = minimal.AttentionActor().to(self.device)
        ckpt = torch.load(ckpt_path, map_location=self.device)
        state = ckpt["actor"] if isinstance(ckpt, dict) and "actor" in ckpt else ckpt
        load_compat(self.actor, state)
        self.actor.eval()

    @torch.no_grad()
    def act(self, obs_list: List[Dict[str, np.ndarray]]) -> np.ndarray:
        obs_self = torch.tensor(np.array([o["self"] for o in obs_list]), dtype=torch.float32, device=self.device)
        obs_sheep = torch.tensor(np.array([o["sheep"] for o in obs_list]), dtype=torch.float32, device=self.device)
        obs_cage = torch.tensor(np.array([o["cage"] for o in obs_list]), dtype=torch.float32, device=self.device)

        max_mates = max(o["teammates"].shape[0] for o in obs_list) if len(obs_list) > 0 else 0
        mates_batch = []
        mask_batch = []
        for o in obs_list:
            mates = o["teammates"]
            mask = o["mask"]
            pad = max_mates - mates.shape[0]
            if pad > 0:
                mates = np.concatenate([mates, np.zeros((pad, 4), dtype=np.float32)], axis=0)
                mask = np.concatenate([mask, np.zeros((pad,), dtype=np.float32)], axis=0)
            mates_batch.append(mates)
            mask_batch.append(mask)

        obs_mates = torch.tensor(np.array(mates_batch), dtype=torch.float32, device=self.device)
        obs_mask = torch.tensor(np.array(mask_batch), dtype=torch.float32, device=self.device)
        mu, _ = self.actor(obs_self, obs_sheep, obs_cage, obs_mates, obs_mask)
        return mu.detach().cpu().numpy().astype(np.float32)


class SkillCollectActor:
    def __init__(self, ckpt_path: str, device: str):
        self.device = torch.device(device if (device.startswith("cpu") or torch.cuda.is_available()) else "cpu")
        self.actor = skill.SimpleActor().to(self.device)
        ckpt = torch.load(ckpt_path, map_location=self.device)
        state = ckpt["actor"] if isinstance(ckpt, dict) and "actor" in ckpt else ckpt
        if hasattr(skill, "load_state"):
            skill.load_state(self.actor, state)
        else:
            load_compat(self.actor, state)
        self.actor.eval()

    @torch.no_grad()
    def act(self, obs_list: List[Dict[str, np.ndarray]]) -> np.ndarray:
        flat = np.stack([skill.flatten_local_obs(o) for o in obs_list], axis=0).astype(np.float32)
        t_obs = torch.tensor(flat, dtype=torch.float32, device=self.device)
        mu, _ = self.actor(t_obs)
        return mu.detach().cpu().numpy().astype(np.float32)



class AlignedCollectActor:
    """Collect actor for models trained by herding_marl_sb3_aligned.py, e.g. models/4.23-2-collect/checkpoint_306047.pt."""

    def __init__(self, ckpt_path: str, device: str):
        self.device = torch.device(device if (device.startswith("cpu") or torch.cuda.is_available()) else "cpu")
        self.actor = aligned.BranchedActor().to(self.device)
        ckpt = torch.load(ckpt_path, map_location=self.device)
        state = ckpt["actor"] if isinstance(ckpt, dict) and "actor" in ckpt else ckpt
        load_compat(self.actor, state)
        self.actor.eval()

    @torch.no_grad()
    def act(self, obs_list: List[Dict[str, np.ndarray]]) -> np.ndarray:
        if len(obs_list) == 0:
            return np.zeros((0, 2), dtype=np.float32)
        obs_self, obs_sheep, obs_out, obs_cage, obs_mates, obs_mask = aligned.collate_local_actor_inputs(obs_list, self.device)
        mu, _ = self.actor(obs_self, obs_sheep, obs_out, obs_cage, obs_mates, obs_mask)
        return mu.detach().cpu().numpy().astype(np.float32)


class UnifiedSkillActor:
    """Actor trained by herding_marl_sb3_skill.py."""

    def __init__(self, ckpt_path: str, device: str):
        self.device = torch.device(device if (device.startswith("cpu") or torch.cuda.is_available()) else "cpu")
        self.actor = skill.BranchedActor().to(self.device)
        ckpt = torch.load(ckpt_path, map_location=self.device)
        state = ckpt["actor"] if isinstance(ckpt, dict) and "actor" in ckpt else ckpt
        load_compat(self.actor, state)
        self.actor.eval()
        if hasattr(self.actor, "log_std"):
            self.actor.log_std.data.fill_(0.0)

    @torch.no_grad()
    def act(self, obs_list: List[Dict[str, np.ndarray]]) -> np.ndarray:
        if len(obs_list) == 0:
            return np.zeros((0, 2), dtype=np.float32)
        obs_self, obs_sheep, obs_out, obs_cage, obs_mates, obs_mask = skill.collate_local_actor_inputs(obs_list, self.device)
        mu, _ = self.actor(obs_self, obs_sheep, obs_out, obs_cage, obs_mates, obs_mask)
        return mu.detach().cpu().numpy().astype(np.float32)


class ReferenceResidualSkillActor:
    """Real-imitation residual skill deployed with a task reference point.

    The checkpoint output is not a direct simulator action.  It is a residual
    around a geometric reference point:

        action = reference_action + residual_gain * actor(obs_with_ref_cage)

    Deployment constants are from the collective project's
    reference_frame_real_v1/FINAL_MODEL.json.
    """

    def __init__(self, ckpt_path: str, device: str):
        self.device = torch.device(device if (device.startswith("cpu") or torch.cuda.is_available()) else "cpu")
        self.actor = skill.BranchedActor().to(self.device)
        ckpt = safe_torch_load(ckpt_path, map_location=self.device)
        self.behavior = str(ckpt.get("behavior", "drive") if isinstance(ckpt, dict) else "drive")
        state = ckpt["actor"] if isinstance(ckpt, dict) and "actor" in ckpt else ckpt
        load_compat(self.actor, state)
        self.actor.eval()
        if hasattr(self.actor, "log_std"):
            self.actor.log_std.data.fill_(0.0)
        self.residual_gain = float(ckpt.get("residual_gain", 0.10)) if isinstance(ckpt, dict) else 0.10
        self.drive_radius_gain = 0.60
        self.drive_margin = 0.20
        self.near_goal_band = 1.0
        self.lateral_spacing_gain = 0.35
        self._context_env: Optional[skill.HerdingSkillEnv] = None
        self._context_indices: Optional[List[int]] = None
        self._drive_slot_prev: Dict[int, int] = {}

    def set_context(
        self,
        env: skill.HerdingSkillEnv,
        herder_indices: Optional[Sequence[int]] = None,
    ) -> None:
        self._context_env = env
        self._context_indices = None if herder_indices is None else [int(i) for i in herder_indices]

    @staticmethod
    def _unit(vec: np.ndarray) -> np.ndarray:
        arr = np.asarray(vec, dtype=np.float32).reshape(2)
        norm = float(np.linalg.norm(arr))
        if norm <= 1e-6:
            return np.zeros((2,), dtype=np.float32)
        return (arr / norm).astype(np.float32)

    def _drive_reference_slots(self, env: skill.HerdingSkillEnv, num_slots: int) -> np.ndarray:
        """Reference-frame drive deployment for one or more active Drive herders.

        The cooperative Drive checkpoint in the real-imitation project was
        trained with distinct lateral pressure slots around the rear drive
        reference.  Recreate that reference layer here; the learned model still
        supplies only the residual around each assigned slot.
        """
        n = int(max(1, num_slots))
        summary = get_summary(env)
        part = summary["partition"]
        metrics = summary["metrics"]
        goal = np.asarray(summary.get("goal", np.zeros(2)), dtype=np.float32).reshape(2)
        sheep = np.asarray(part.get("sheep_positions", np.zeros((0, 2))), dtype=np.float32).reshape((-1, 2))
        core = np.asarray(part.get("core_centroid", metrics.get("core_centroid", np.zeros(2))), dtype=np.float32).reshape(2)
        radius = max(float(metrics.get("max_radius", 0.0)), 0.25)
        tol = float(getattr(env.env, "goal_tolreance", 3.0))
        if sheep.shape[0] > 0:
            distances = np.linalg.norm(sheep - goal.reshape(1, 2), axis=1)
            max_dist = float(distances.max())
            anchor = sheep[int(np.argmax(distances))].astype(np.float32) if max_dist > tol else core
        else:
            max_dist = 0.0
            anchor = core
        drive_axis = self._unit(goal - anchor)
        if float(np.linalg.norm(drive_axis)) <= 1e-6:
            drive_axis = np.array([1.0, 0.0], dtype=np.float32)
        if max_dist > tol and max_dist <= tol + float(self.near_goal_band):
            pressure_dist = max(0.45, 0.45 * radius + 0.10)
        else:
            pressure_dist = float(self.drive_radius_gain) * radius + float(self.drive_margin)
        centre = anchor - drive_axis * pressure_dist
        lateral_axis = np.array([-drive_axis[1], drive_axis[0]], dtype=np.float32)
        offsets = np.arange(n, dtype=np.float32) - (n - 1) / 2.0
        slots = centre.reshape(1, 2) + offsets.reshape(-1, 1) * float(self.lateral_spacing_gain) * radius * lateral_axis.reshape(1, 2)
        arena_len = float(getattr(env.env, "arena_length", getattr(env, "arena_size", 15.0)))
        return np.clip(slots, 0.25, arena_len - 0.25).astype(np.float32)

    def _assign_drive_slots(
        self,
        dogs: np.ndarray,
        herder_indices: Sequence[int],
        slots: np.ndarray,
    ) -> np.ndarray:
        n = int(min(len(herder_indices), dogs.shape[0], slots.shape[0]))
        if n <= 0:
            return np.zeros((0,), dtype=np.int64)
        best_cost = float("inf")
        best_perm: Optional[Tuple[int, ...]] = None
        for perm in itertools.permutations(range(n)):
            cost = 0.0
            for local_i, slot_i in enumerate(perm):
                cost += float(np.linalg.norm(dogs[local_i] - slots[int(slot_i)]))
                prev = self._drive_slot_prev.get(int(herder_indices[local_i]), -1)
                if prev >= 0 and prev != int(slot_i):
                    cost += 0.35
            if cost < best_cost:
                best_cost = cost
                best_perm = tuple(int(x) for x in perm)
        if best_perm is None:
            best_perm = tuple(range(n))
        for local_i, slot_i in enumerate(best_perm):
            self._drive_slot_prev[int(herder_indices[local_i])] = int(slot_i)
        active = {int(x) for x in herder_indices[:n]}
        for key in list(self._drive_slot_prev.keys()):
            if key not in active:
                self._drive_slot_prev.pop(key, None)
        return np.asarray(best_perm, dtype=np.int64)

    def _drive_refs_for_context(
        self,
        env: skill.HerdingSkillEnv,
        herder_indices: Sequence[int],
    ) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        summary = get_summary(env)
        dogs_all = np.asarray(summary["dog_positions"], dtype=np.float32).reshape((-1, 2))
        idxs = [int(i) for i in herder_indices]
        dogs = []
        for idx in idxs:
            if dogs_all.shape[0] > 0:
                dogs.append(dogs_all[int(np.clip(idx, 0, dogs_all.shape[0] - 1))].astype(np.float32))
            else:
                dogs.append(np.zeros((2,), dtype=np.float32))
        dogs_arr = np.stack(dogs, axis=0).astype(np.float32) if dogs else np.zeros((0, 2), dtype=np.float32)
        slots = self._drive_reference_slots(env, len(idxs))
        assigned = self._assign_drive_slots(dogs_arr, idxs, slots)
        refs = [slots[int(assigned[i])].astype(np.float32) for i in range(len(idxs))]
        return refs, dogs

    def _visible_outlier_world_positions(
        self,
        env: skill.HerdingSkillEnv,
        obs: Optional[Dict[str, np.ndarray]],
    ) -> np.ndarray:
        if obs is None:
            return np.zeros((0, 2), dtype=np.float32)
        mask = np.asarray(obs.get("outlier_mask", np.zeros((0,), dtype=np.float32)), dtype=np.float32).reshape(-1)
        glob = np.asarray(obs.get("outliers_global", np.zeros((0, 4), dtype=np.float32)), dtype=np.float32).reshape((-1, 4))
        if glob.shape[0] <= 0 or mask.shape[0] <= 0:
            return np.zeros((0, 2), dtype=np.float32)
        keep = mask[: glob.shape[0]] > 0.5
        if not bool(np.any(keep)):
            return np.zeros((0, 2), dtype=np.float32)
        summary = get_summary(env)
        core = np.asarray(
            summary["partition"].get("core_centroid", summary["metrics"].get("core_centroid", np.zeros(2))),
            dtype=np.float32,
        ).reshape(2)
        arena_len = float(getattr(env.env, "arena_length", getattr(env, "arena_size", 15.0)))
        arena_wid = float(getattr(env.env, "arena_width", arena_len))
        xy = glob[keep, :2].astype(np.float32)
        # Skill outliers_global stores outlier position relative to the current
        # core centroid, normalized by arena dimensions.  Convert it back to
        # world coordinates for the collect reference.  This matches
        # HerdingSkillEnv._outlier_slots and collect_reference_residual_context.
        world = np.empty_like(xy, dtype=np.float32)
        world[:, 0] = xy[:, 0] * arena_len + core[0]
        world[:, 1] = xy[:, 1] * arena_wid + core[1]
        return world.astype(np.float32)

    def _reference_point(self, env: skill.HerdingSkillEnv, herder_idx: int) -> Tuple[np.ndarray, np.ndarray]:
        summary = get_summary(env)
        part = summary["partition"]
        metrics = summary["metrics"]
        dogs = np.asarray(summary["dog_positions"], dtype=np.float32).reshape((-1, 2))
        dog_i = int(np.clip(int(herder_idx), 0, max(0, dogs.shape[0] - 1)))
        dog = dogs[dog_i].astype(np.float32) if dogs.shape[0] > 0 else np.zeros((2,), dtype=np.float32)
        core = np.asarray(part.get("core_centroid", metrics.get("core_centroid", np.zeros(2))), dtype=np.float32).reshape(2)
        goal = np.asarray(summary.get("goal", np.zeros(2)), dtype=np.float32).reshape(2)

        if self.behavior == "drive":
            target = self._drive_reference_slots(env, 1)[0]
        else:
            groups = np.asarray(part.get("outlier_group_centroids", np.zeros((0, 2))), dtype=np.float32).reshape((-1, 2))
            if groups.shape[0] <= 0:
                groups = np.asarray(part.get("outlier_positions", np.zeros((0, 2))), dtype=np.float32).reshape((-1, 2))
            if groups.shape[0] > 0:
                d = np.linalg.norm(groups - core.reshape(1, 2), axis=1)
                out = groups[int(np.argmax(d))].astype(np.float32)
                target = out + self._unit(out - core) * 1.35
            else:
                target = core + self._unit(core - dog) * 1.20
        arena_len = float(getattr(env.env, "arena_length", getattr(env, "arena_size", 15.0)))
        target = np.clip(target, 0.25, arena_len - 0.25).astype(np.float32)
        return target, dog

    @torch.no_grad()
    def act(self, obs_list: List[Dict[str, np.ndarray]]) -> np.ndarray:
        if len(obs_list) == 0:
            return np.zeros((0, 2), dtype=np.float32)
        if self._context_env is None:
            raise RuntimeError("ReferenceResidualSkillActor requires set_context(env, herder_indices) before act().")
        env = self._context_env
        arena_len = float(getattr(env.env, "arena_length", getattr(env, "arena_size", 15.0)))
        if self._context_indices is not None and len(self._context_indices) >= len(obs_list):
            context_indices = [int(self._context_indices[i]) for i in range(len(obs_list))]
        else:
            context_indices = [int(i) for i in range(len(obs_list))]
        if self.behavior == "drive":
            refs, dogs = self._drive_refs_for_context(env, context_indices)
        else:
            refs, dogs = [], []
        conditioned: List[Dict[str, np.ndarray]] = []
        for local_idx, obs in enumerate(obs_list):
            herder_idx = context_indices[local_idx]
            if self.behavior == "drive":
                ref = refs[local_idx]
                dog = dogs[local_idx]
            else:
                ref, dog = self._reference_point(env, herder_idx)
                visible = self._visible_outlier_world_positions(env, obs)
                if visible.shape[0] > 0:
                    summary = get_summary(env)
                    core = np.asarray(summary["partition"].get("core_centroid", summary["metrics"].get("core_centroid", np.zeros(2))), dtype=np.float32).reshape(2)
                    d = np.linalg.norm(visible - core.reshape(1, 2), axis=1)
                    out = visible[int(np.argmax(d))].astype(np.float32)
                    ref = out + self._unit(out - core) * 1.35
                    ref = np.clip(ref, 0.25, arena_len - 0.25).astype(np.float32)
            item = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in obs.items()}
            item["cage"] = np.clip((ref - dog) / max(arena_len, 1e-6), -1.0, 1.0).astype(np.float32)
            conditioned.append(item)
            if self.behavior != "drive":
                refs.append(ref.astype(np.float32))
        obs_self, obs_sheep, obs_out, obs_cage, obs_mates, obs_mask = skill.collate_local_actor_inputs(conditioned, self.device)
        residual, _ = self.actor(obs_self, obs_sheep, obs_out, obs_cage, obs_mates, obs_mask)
        residual_np = residual.detach().cpu().numpy().astype(np.float32)
        ref_arr = np.stack(refs, axis=0).astype(np.float32)
        reference_action = np.clip(2.0 * ref_arr / max(arena_len, 1e-6) - 1.0, -1.0, 1.0)
        return np.clip(reference_action + float(self.residual_gain) * residual_np, -1.0, 1.0).astype(np.float32)


def make_skill_actor(ckpt_path: str, device: str):
    try:
        ckpt = torch.load(ckpt_path, map_location="cpu")
        is_reference_residual = False
        if isinstance(ckpt, dict) and "actor" in ckpt:
            meta_text = " ".join(
                str(ckpt.get(k, ""))
                for k in ("output", "training", "initialization", "behavior")
            ).lower()
            is_reference_residual = (
                "residual" in meta_text
                or "residual_gain" in ckpt
            )
        if (
            isinstance(ckpt, dict)
            and "actor" in ckpt
            and is_reference_residual
        ):
            return ReferenceResidualSkillActor(ckpt_path, device)
        state = ckpt["actor"] if isinstance(ckpt, dict) and "actor" in ckpt else ckpt
        if isinstance(state, dict) and any(str(k).startswith("outlier_enc.") for k in state.keys()):
            return UnifiedSkillActor(ckpt_path, device)
        if isinstance(state, dict) and any(str(k).startswith("self_enc.") for k in state.keys()):
            return AlignedCollectActor(ckpt_path, device)
    except Exception:
        pass
    return MinimalDriveActor(ckpt_path, device)


DRIVE_OUTLIER_OBS_KEYS = ("outliers", "outliers_global", "outlier_mask", "event_ctx")


def mask_drive_outlier_obs_list(
    obs_list: List[Dict[str, np.ndarray]],
    enabled: bool = True,
) -> List[Dict[str, np.ndarray]]:
    """Zero outlier slots before calling learned Drive, without changing shape."""
    if not enabled:
        return obs_list
    masked: List[Dict[str, np.ndarray]] = []
    for obs in obs_list:
        item = dict(obs)
        for key in DRIVE_OUTLIER_OBS_KEYS:
            value = item.get(key)
            if isinstance(value, np.ndarray):
                item[key] = np.zeros_like(value)
        masked.append(item)
    return masked


class ClassifierDirectRouterPolicy:
    """Direct skill router: choose collect/drive from frozen classifier p_collect, without training a router network."""

    def __init__(
        self,
        classifier_script: str,
        classifier_run_dir: str,
        drive_ckpt: str,
        collect_ckpt: str,
        device: str,
        collect_device: Optional[str] = None,
        p_collect_threshold: float = 0.5,
        max_collect_per_step: int = 0,
        force_no_outlier_drive: bool = False,
    ):
        self.drive = make_skill_actor(drive_ckpt, device)
        self.collect = make_skill_actor(collect_ckpt, collect_device or device)
        self.role_encoder = DirectFrozenRoleEncoder(classifier_script, classifier_run_dir, device=device)
        self.p_collect_threshold = float(p_collect_threshold)
        self.max_collect_per_step = int(max_collect_per_step)
        self.force_no_outlier_drive = bool(force_no_outlier_drive)
        self.last_p_collect: np.ndarray = np.zeros((0,), dtype=np.float32)
        self.last_skill_ids: np.ndarray = np.zeros((0,), dtype=np.int64)

    def reset(self, env: skill.HerdingSkillEnv) -> None:
        self.last_p_collect = np.zeros((0,), dtype=np.float32)
        self.last_skill_ids = np.zeros((0,), dtype=np.int64)

    def _select_collect_indices(self, env: skill.HerdingSkillEnv, obs_list: List[Dict[str, np.ndarray]]) -> np.ndarray:
        p_collect = self.role_encoder.p_collect(obs_list)
        self.last_p_collect = p_collect.copy()
        summary = get_summary(env)
        if self.force_no_outlier_drive and int(summary["metrics"]["outlier_count"]) <= 0:
            return np.zeros((len(obs_list),), dtype=bool)
        collect_mask = p_collect >= self.p_collect_threshold
        if self.max_collect_per_step > 0 and int(collect_mask.sum()) > self.max_collect_per_step:
            keep = np.argsort(-p_collect)[: self.max_collect_per_step]
            new_mask = np.zeros_like(collect_mask, dtype=bool)
            new_mask[keep] = True
            collect_mask = new_mask
        return collect_mask.astype(bool)

    def act(self, env: skill.HerdingSkillEnv, obs_list: List[Dict[str, np.ndarray]]) -> Tuple[np.ndarray, str]:
        drive_actions = self.drive.act(obs_list)
        actions = drive_actions.copy()
        collect_mask = self._select_collect_indices(env, obs_list)
        self.last_skill_ids = collect_mask.astype(np.int64)
        collect_indices = np.where(collect_mask)[0].astype(np.int64).tolist()
        if collect_indices:
            collect_obs = [obs_list[i] for i in collect_indices]
            collect_actions = self.collect.act(collect_obs)
            for local_idx, herder_idx in enumerate(collect_indices):
                actions[herder_idx] = collect_actions[local_idx]

        n_collect = int(collect_mask.sum())
        n_herders = len(obs_list)
        if n_collect == 0:
            mode = "drive"
        elif n_collect == n_herders:
            mode = "collect"
        else:
            mode = "hybrid"
        return actions.astype(np.float32), mode


def _target_conditioned_collect_obs(
    env: skill.HerdingSkillEnv,
    obs: Dict[str, np.ndarray],
    summary: Dict[str, Any],
    herder_idx: int,
    target_pos: np.ndarray,
    group_size: float,
) -> Dict[str, np.ndarray]:
    conditioned = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in obs.items()}
    kmax = int(getattr(skill, "OUTLIER_KMAX", 2))
    slot_dim = int(getattr(skill, "OUTLIER_SLOT_DIM", 4))
    outliers_local = np.zeros((kmax, slot_dim), dtype=np.float32)
    outliers_global = np.zeros((kmax, slot_dim), dtype=np.float32)
    outlier_mask = np.zeros((kmax,), dtype=np.float32)

    part = summary["partition"]
    core_centroid = np.asarray(part.get("core_centroid", summary["metrics"]["core_centroid"]), dtype=np.float32)
    dog_positions = np.asarray(summary["dog_positions"], dtype=np.float32)
    dog_pos = dog_positions[int(herder_idx)].astype(np.float32)
    target_pos = np.asarray(target_pos, dtype=np.float32)
    arena_length = float(env.env.arena_length)
    arena_width = float(env.env.arena_width)
    diag = float(np.sqrt(arena_length ** 2 + arena_width ** 2))
    dist_to_core = float(np.linalg.norm(target_pos - core_centroid))
    size_feat = np.clip(float(group_size) / 5.0, 0.0, 1.0) * 2.0 - 1.0

    outliers_global[0] = np.array([
        np.clip((target_pos[0] - core_centroid[0]) / arena_length, -1.0, 1.0),
        np.clip((target_pos[1] - core_centroid[1]) / arena_width, -1.0, 1.0),
        np.clip(dist_to_core / max(diag, 1e-6), 0.0, 1.0) * 2.0 - 1.0,
        size_feat,
    ], dtype=np.float32)
    outliers_local[0, 0] = np.clip((target_pos[0] - dog_pos[0]) / arena_length, -1.0, 1.0)
    outliers_local[0, 1] = np.clip((target_pos[1] - dog_pos[1]) / arena_width, -1.0, 1.0)
    outliers_local[0, 2:] = outliers_global[0, 2:]
    outlier_mask[0] = 1.0

    conditioned["outliers"] = outliers_local
    conditioned["outliers_global"] = outliers_global
    conditioned["outlier_mask"] = outlier_mask
    conditioned["event_ctx"] = np.array([1.0], dtype=np.float32)
    return conditioned


def _groups_conditioned_collect_obs(
    env: skill.HerdingSkillEnv,
    obs: Dict[str, np.ndarray],
    summary: Dict[str, Any],
    herder_idx: int,
    target_positions: np.ndarray,
    group_sizes: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Expose only the groups assigned to one Herder to the Collect skill."""
    conditioned = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in obs.items()}
    kmax = int(getattr(skill, "OUTLIER_KMAX", 2))
    slot_dim = int(getattr(skill, "OUTLIER_SLOT_DIM", 4))
    outliers_local = np.zeros((kmax, slot_dim), dtype=np.float32)
    outliers_global = np.zeros((kmax, slot_dim), dtype=np.float32)
    outlier_mask = np.zeros((kmax,), dtype=np.float32)

    positions = np.asarray(target_positions, dtype=np.float32).reshape((-1, 2))
    sizes = np.asarray(group_sizes, dtype=np.float32).reshape(-1)
    if positions.shape[0] <= 0:
        return conditioned
    part = summary["partition"]
    core = np.asarray(part.get("core_centroid", summary["metrics"]["core_centroid"]), dtype=np.float32).reshape(2)
    dogs = np.asarray(summary["dog_positions"], dtype=np.float32).reshape((-1, 2))
    dog = dogs[int(herder_idx)].astype(np.float32)
    arena_length = float(env.env.arena_length)
    arena_width = float(env.env.arena_width)
    diag = float(np.sqrt(arena_length ** 2 + arena_width ** 2))

    order = np.argsort(np.linalg.norm(positions - dog.reshape(1, 2), axis=1)).astype(np.int64)
    for slot, idx in enumerate(order[:kmax].tolist()):
        pos = positions[int(idx)]
        size = float(sizes[int(idx)]) if int(idx) < sizes.shape[0] else 1.0
        dist_to_core = float(np.linalg.norm(pos - core))
        size_feat = np.clip(size / 5.0, 0.0, 1.0) * 2.0 - 1.0
        outliers_global[slot] = np.array(
            [
                np.clip((pos[0] - core[0]) / arena_length, -1.0, 1.0),
                np.clip((pos[1] - core[1]) / arena_width, -1.0, 1.0),
                np.clip(dist_to_core / max(diag, 1e-6), 0.0, 1.0) * 2.0 - 1.0,
                size_feat,
            ],
            dtype=np.float32,
        )
        outliers_local[slot, 0] = np.clip((pos[0] - dog[0]) / arena_length, -1.0, 1.0)
        outliers_local[slot, 1] = np.clip((pos[1] - dog[1]) / arena_width, -1.0, 1.0)
        outliers_local[slot, 2:] = outliers_global[slot, 2:]
        outlier_mask[slot] = 1.0

    conditioned["outliers"] = outliers_local
    conditioned["outliers_global"] = outliers_global
    conditioned["outlier_mask"] = outlier_mask
    conditioned["event_ctx"] = np.array([1.0], dtype=np.float32)
    return conditioned


class CurrentPriorRouterPolicy:
    """Current router baseline: classifier-prior skill choice with hold/sticky and target-conditioned collect."""

    def __init__(
        self,
        classifier_script: str,
        classifier_run_dir: str,
        drive_ckpt: str,
        collect_ckpt: str,
        device: str,
        collect_bias: float = -3.0,
        logit_scale: float = 1.0,
        sticky_coef: float = 0.08,
        option_hold_steps: int = 30,
        target_conditioned_collect: bool = True,
        force_no_outlier_drive: bool = False,
    ):
        self.drive = make_skill_actor(drive_ckpt, device)
        self.collect = make_skill_actor(collect_ckpt, device)
        self.role_encoder = DirectFrozenRoleEncoder(classifier_script, classifier_run_dir, device=device)
        self.collect_bias = float(collect_bias)
        self.logit_scale = float(logit_scale)
        self.sticky_coef = float(sticky_coef)
        self.option_hold_steps = max(1, int(option_hold_steps))
        self.target_conditioned_collect = bool(target_conditioned_collect)
        self.force_no_outlier_drive = bool(force_no_outlier_drive)
        self.prev_skills: Optional[np.ndarray] = None
        self.held_skills: Optional[np.ndarray] = None
        self.held_group_targets: Optional[np.ndarray] = None
        self.held_option_age = 0
        self.hold_remaining = 0
        self.last_p_collect: np.ndarray = np.zeros((0,), dtype=np.float32)
        self.last_skill_ids: np.ndarray = np.zeros((0,), dtype=np.int64)

    def reset(self, env: skill.HerdingSkillEnv) -> None:
        self.prev_skills = None
        self.held_skills = None
        self.hold_remaining = 0
        self.last_p_collect = np.zeros((0,), dtype=np.float32)
        self.last_skill_ids = np.zeros((0,), dtype=np.int64)

    def _decide_skills(self, env: skill.HerdingSkillEnv, obs_list: List[Dict[str, np.ndarray]]) -> np.ndarray:
        p_collect = self.role_encoder.p_collect(obs_list)
        self.last_p_collect = p_collect.copy()
        if self.held_skills is not None and self.hold_remaining > 0 and len(self.held_skills) == len(obs_list):
            self.hold_remaining -= 1
            return self.held_skills.copy()

        eps = 1e-4
        p = np.clip(p_collect.astype(np.float32), eps, 1.0 - eps)
        prior_logit = self.logit_scale * (np.log(p) - np.log1p(-p)) + self.collect_bias
        diff = prior_logit.copy()
        if self.prev_skills is not None and len(self.prev_skills) == len(obs_list):
            prev = self.prev_skills.astype(np.int64)
            diff = diff + self.sticky_coef * (prev == 1).astype(np.float32) - self.sticky_coef * (prev == 0).astype(np.float32)
        skills = (diff > 0.0).astype(np.int64)
        if self.force_no_outlier_drive:
            summary = get_summary(env)
            if int(summary["metrics"].get("outlier_count", 0)) <= 0:
                skills[:] = 0
        self.held_skills = skills.copy()
        self.hold_remaining = self.option_hold_steps - 1
        return skills

    def _condition_collect_obs(
        self,
        env: skill.HerdingSkillEnv,
        obs_list: List[Dict[str, np.ndarray]],
        skills: np.ndarray,
    ) -> List[Dict[str, np.ndarray]]:
        if not self.target_conditioned_collect or int(skills.sum()) <= 0:
            return obs_list
        summary = get_summary(env)
        part = summary["partition"]
        group_centroids = np.asarray(part.get("outlier_group_centroids", np.zeros((0, 2), dtype=np.float32)), dtype=np.float32)
        if group_centroids.shape[0] <= 0:
            return obs_list
        group_sizes = np.asarray(part.get("outlier_group_sizes", np.ones((group_centroids.shape[0],), dtype=np.float32)), dtype=np.float32)
        dog_positions = np.asarray(summary["dog_positions"], dtype=np.float32)
        collect_indices = [int(i) for i, s in enumerate(skills.tolist()) if int(s) == 1]
        free_groups = list(range(group_centroids.shape[0]))
        conditioned = [{k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in obs.items()} for obs in obs_list]
        for herder_idx in sorted(collect_indices):
            if not free_groups:
                free_groups = list(range(group_centroids.shape[0]))
            dists = [float(np.linalg.norm(dog_positions[herder_idx] - group_centroids[g])) for g in free_groups]
            group_idx = int(free_groups.pop(int(np.argmin(dists))))
            group_size = float(group_sizes[group_idx]) if group_idx < group_sizes.shape[0] else 1.0
            conditioned[herder_idx] = _target_conditioned_collect_obs(
                env,
                obs_list[herder_idx],
                summary,
                herder_idx,
                group_centroids[group_idx],
                group_size,
            )
        return conditioned

    def act(self, env: skill.HerdingSkillEnv, obs_list: List[Dict[str, np.ndarray]]) -> Tuple[np.ndarray, str]:
        skills = self._decide_skills(env, obs_list)
        drive_actions = self.drive.act(obs_list)
        actions = drive_actions.copy()
        collect_indices = np.where(skills == 1)[0].astype(np.int64).tolist()
        if collect_indices:
            collect_obs_all = self._condition_collect_obs(env, obs_list, skills)
            collect_obs = [collect_obs_all[i] for i in collect_indices]
            collect_actions = self.collect.act(collect_obs)
            for local_idx, herder_idx in enumerate(collect_indices):
                actions[herder_idx] = collect_actions[local_idx]
        self.last_skill_ids = skills.copy()
        self.prev_skills = skills.copy()
        n_collect = int(skills.sum())
        if n_collect == 0:
            mode = "drive"
        elif n_collect == len(obs_list):
            mode = "collect"
        else:
            mode = "hybrid"
        return actions.astype(np.float32), mode


class ClassifierTopKTargetRouterPolicy:
    """No learned Router: classifier chooses collectors; geometry only assigns target groups."""

    def __init__(
        self,
        classifier_script: str,
        classifier_run_dir: str,
        drive_ckpt: str,
        collect_ckpt: str,
        device: str,
        role_encoder_kind: str = "real_entity",
        real_classifier_ckpt: str = DEFAULT_REAL_CLASSIFIER_CKPT,
        real_classifier_compat_mode: str = "real_full",
        real_classifier_latent_dim: int = 192,
        real_classifier_outlier_visibility_radius: float = 0.0,
        real_classifier_outlier_visibility_mode: str = "radius",
        real_classifier_learned_visibility_ckpt: str = "",
        real_classifier_visibility_owner_ablation: str = "none",
        real_classifier_sort_visible_outliers_by_distance: bool = True,
        budget_mode: str = "groups",
        p_collect_threshold: float = 0.5,
        p_collect_logit_scale: float = 1.0,
        p_collect_bias: float = 0.0,
        no_classifier_p_collect: float = 0.0,
        p_collect_margin_threshold: float = 0.0,
        classifier_update_period: int = 1,
        role_decode: str = "p_collect",
        pca_decoder_ref_steps: int = 180,
        pca_decoder_stride: int = 2,
        gate_mode: str = "none",
        gate_threshold: float = 0.5,
        gate_collect_if: str = "below",
        gate_collect_p: float = 0.5,
        gate_lock_initial: bool = False,
        max_collect: int = 0,
        min_drive_herders: int = 0,
        classifier_shuffle: str = "none",
        classifier_shuffle_start_step: int = 0,
        score_mode: str = "p_collect",
        scorer_ckpt: str = "",
        gate_scorer_ckpt: str = "",
        gate_feature_profile: str = "full",
        dedup_keep: str = "nearest",
        option_hold_steps: int = 1,
        hold_until_complete: bool = False,
        collect_once_after_complete: bool = False,
        collect_once_min_confidence: float = 0.0,
        collect_complete_dist: float = 1.35,
        max_lock_steps: int = 0,
        target_conditioned_collect: bool = True,
        mask_drive_outlier_inputs: bool = True,
        noinfo_sample_ablation: bool = False,
    ):
        self.drive = make_skill_actor(drive_ckpt, device)
        self.collect = make_skill_actor(collect_ckpt, device)
        self.device = torch.device(device if (str(device).startswith("cpu") or torch.cuda.is_available()) else "cpu")
        self.role_encoder_kind = str(role_encoder_kind or "real_entity")
        if self.role_encoder_kind == "real_entity":
            self.role_encoder = RealEntityRoleEncoder(
                classifier_ckpt=real_classifier_ckpt,
                device=str(self.device),
                compat_latent_dim=int(real_classifier_latent_dim),
                compat_mode=str(real_classifier_compat_mode or "real_full"),
                outlier_visibility_radius=float(real_classifier_outlier_visibility_radius),
                outlier_visibility_mode=str(real_classifier_outlier_visibility_mode or "radius"),
                learned_visibility_ckpt=str(real_classifier_learned_visibility_ckpt or ""),
                visibility_owner_ablation=str(real_classifier_visibility_owner_ablation or "none"),
                sort_visible_outliers_by_distance=bool(real_classifier_sort_visible_outliers_by_distance),
            )
        elif self.role_encoder_kind == "legacy":
            self.role_encoder = DirectFrozenRoleEncoder(classifier_script, classifier_run_dir, device=str(self.device))
        elif self.role_encoder_kind == "none":
            self.role_encoder = None
        else:
            raise ValueError(f"unknown classifier_topk_role_encoder_kind={role_encoder_kind!r}")
        self.budget_mode = str(budget_mode or "groups")
        self.p_collect_threshold = float(p_collect_threshold)
        self.p_collect_logit_scale = float(p_collect_logit_scale)
        self.p_collect_bias = float(p_collect_bias)
        self.no_classifier_p_collect = float(no_classifier_p_collect)
        self.p_collect_margin_threshold = float(max(0.0, p_collect_margin_threshold))
        self.classifier_update_period = int(max(1, classifier_update_period))
        self.role_decode = str(role_decode or "p_collect")
        self.pca_role_decoder: Optional[Dict[str, np.ndarray]] = None
        if self.role_decode not in {"p_collect", "latent_pca_centroid", "latent_centroid"}:
            raise ValueError(f"unknown classifier_topk_role_decode={self.role_decode!r}")
        if self.role_decode in {"latent_pca_centroid", "latent_centroid"}:
            if not isinstance(self.role_encoder, RealEntityRoleEncoder):
                raise ValueError("--classifier_topk_role_decode latent_pca_centroid requires --classifier_topk_role_encoder_kind real_entity")
            self.pca_role_decoder = fit_real_classifier_pca_role_decoder(
                role_encoder=self.role_encoder,
                drive_actor=self.drive,
                collect_actor=self.collect,
                device=self.device,
                ref_steps=int(pca_decoder_ref_steps),
                stride=int(pca_decoder_stride),
            )
            sep = float(np.asarray(self.pca_role_decoder.get("separation", [0.0])).reshape(-1)[0])
            n_drive = int(np.asarray(self.pca_role_decoder.get("n_drive", [0])).reshape(-1)[0])
            n_collect = int(np.asarray(self.pca_role_decoder.get("n_collect", [0])).reshape(-1)[0])
            print(
                f"[PcaRoleDecoder] fitted n_drive={n_drive} n_collect={n_collect} centroid_sep={sep:.3f}",
                flush=True,
            )
        self.gate_mode = str(gate_mode or "none")
        self.gate_threshold = float(gate_threshold)
        self.gate_collect_if = str(gate_collect_if or "below")
        self.gate_collect_p = float(np.clip(gate_collect_p, 0.0, 1.0))
        self.gate_lock_initial = bool(gate_lock_initial)
        self.gate_feature_profile = str(gate_feature_profile or "full")
        self.max_collect = int(max(0, max_collect))
        self.min_drive_herders = int(max(0, min_drive_herders))
        self.classifier_shuffle = str(classifier_shuffle or "none")
        self.classifier_shuffle_start_step = int(max(0, classifier_shuffle_start_step))
        self.score_mode = str(score_mode or "p_collect")
        self.dedup_keep = str(dedup_keep or "nearest")
        self.scorer_ckpt = str(scorer_ckpt or "")
        self.scorer = None
        self.scorer_mean: Optional[np.ndarray] = None
        self.scorer_std: Optional[np.ndarray] = None
        self.scorer_in_dim = 0
        if self.score_mode == "latent_probe":
            if not self.scorer_ckpt:
                raise ValueError("--classifier_topk_scorer_ckpt is required when score_mode=latent_probe")
            pack = safe_torch_load(resolve_file_path(self.scorer_ckpt, "classifier top-k scorer checkpoint"), map_location=self.device)
            self.scorer_in_dim = int(pack.get("in_dim", 0) or 0)
            hidden_dim = int(pack.get("hidden_dim", 64) or 64)
            if self.scorer_in_dim <= 0:
                raise ValueError(f"bad scorer checkpoint without positive in_dim: {self.scorer_ckpt}")
            self.scorer = torch.nn.Sequential(
                torch.nn.Linear(self.scorer_in_dim, hidden_dim),
                torch.nn.LayerNorm(hidden_dim),
                torch.nn.GELU(),
                torch.nn.Linear(hidden_dim, 1),
            ).to(self.device)
            scorer_state = pack["model"]
            if isinstance(scorer_state, dict) and any(str(k).startswith("net.") for k in scorer_state.keys()):
                scorer_state = {str(k)[4:] if str(k).startswith("net.") else str(k): v for k, v in scorer_state.items()}
            self.scorer.load_state_dict(scorer_state, strict=True)
            self.scorer.eval()
            self.scorer_mean = np.asarray(pack.get("mean", np.zeros((self.scorer_in_dim,), dtype=np.float32)), dtype=np.float32).reshape(-1)
            self.scorer_std = np.asarray(pack.get("std", np.ones((self.scorer_in_dim,), dtype=np.float32)), dtype=np.float32).reshape(-1)
            if self.scorer_mean.shape[0] != self.scorer_in_dim:
                self.scorer_mean = np.zeros((self.scorer_in_dim,), dtype=np.float32)
            if self.scorer_std.shape[0] != self.scorer_in_dim:
                self.scorer_std = np.ones((self.scorer_in_dim,), dtype=np.float32)
            self.scorer_std = np.maximum(self.scorer_std.astype(np.float32), 1e-6)
        elif self.score_mode not in {"p_collect", "latent_norm"}:
            raise ValueError(f"unknown classifier_topk_score_mode={self.score_mode!r}")
        self.gate_scorer_ckpt = str(gate_scorer_ckpt or "")
        self.gate_scorer = None
        self.gate_scorer_mean: Optional[np.ndarray] = None
        self.gate_scorer_std: Optional[np.ndarray] = None
        self.gate_scorer_in_dim = 0
        self.gate_scorer_latent_take = 32
        self.gate_scorer_max_herders = 3
        if self.gate_scorer_ckpt:
            pack = safe_torch_load(resolve_file_path(self.gate_scorer_ckpt, "classifier top-k gate checkpoint"), map_location=self.device)
            self.gate_scorer_in_dim = int(pack.get("in_dim", 0) or 0)
            hidden_dim = int(pack.get("hidden_dim", 64) or 64)
            self.gate_scorer_latent_take = int(pack.get("latent_take", 32) or 32)
            self.gate_scorer_max_herders = int(pack.get("max_herders", 3) or 3)
            if self.gate_scorer_in_dim <= 0:
                raise ValueError(f"bad gate checkpoint without positive in_dim: {self.gate_scorer_ckpt}")
            gate_state = pack["model"]
            if isinstance(gate_state, dict) and any(str(k).startswith("shared.") for k in gate_state.keys()):
                self.gate_scorer = BinaryGateActorCriticEvalAdapter(self.gate_scorer_in_dim, hidden_dim).to(self.device)
                self.gate_scorer.load_state_dict(gate_state, strict=False)
            else:
                self.gate_scorer = torch.nn.Sequential(
                    torch.nn.Linear(self.gate_scorer_in_dim, hidden_dim),
                    torch.nn.LayerNorm(hidden_dim),
                    torch.nn.GELU(),
                    torch.nn.Linear(hidden_dim, hidden_dim),
                    torch.nn.GELU(),
                    torch.nn.Linear(hidden_dim, 1),
                ).to(self.device)
                if isinstance(gate_state, dict) and any(str(k).startswith("net.") for k in gate_state.keys()):
                    gate_state = {str(k)[4:] if str(k).startswith("net.") else str(k): v for k, v in gate_state.items()}
                self.gate_scorer.load_state_dict(gate_state, strict=True)
            self.gate_scorer.eval()
            self.gate_scorer_mean = np.asarray(pack.get("mean", np.zeros((self.gate_scorer_in_dim,), dtype=np.float32)), dtype=np.float32).reshape(-1)
            self.gate_scorer_std = np.asarray(pack.get("std", np.ones((self.gate_scorer_in_dim,), dtype=np.float32)), dtype=np.float32).reshape(-1)
            if self.gate_scorer_mean.shape[0] != self.gate_scorer_in_dim:
                self.gate_scorer_mean = np.zeros((self.gate_scorer_in_dim,), dtype=np.float32)
            if self.gate_scorer_std.shape[0] != self.gate_scorer_in_dim:
                self.gate_scorer_std = np.ones((self.gate_scorer_in_dim,), dtype=np.float32)
            self.gate_scorer_std = np.maximum(self.gate_scorer_std.astype(np.float32), 1e-6)
        self.option_hold_steps = max(1, int(option_hold_steps))
        self.hold_until_complete = bool(hold_until_complete)
        self.collect_once_after_complete = bool(collect_once_after_complete)
        self.collect_once_min_confidence = float(max(0.0, collect_once_min_confidence))
        self.collect_complete_dist = float(max(0.0, collect_complete_dist))
        self.max_lock_steps = int(max(0, max_lock_steps))
        self.target_conditioned_collect = bool(target_conditioned_collect)
        self.mask_drive_outlier_inputs = bool(mask_drive_outlier_inputs)
        self.noinfo_sample_ablation = bool(noinfo_sample_ablation)
        self.held_skills: Optional[np.ndarray] = None
        self.hold_remaining = 0
        self.lock_age = 0
        self.collect_phase_spent = False
        self.last_p_collect_step = -10**9
        self.locked_gate_enabled: Optional[bool] = None
        self.last_role_feat: np.ndarray = np.zeros((0, 0), dtype=np.float32)
        self.last_p_collect: np.ndarray = np.zeros((0,), dtype=np.float32)
        self.last_rank_scores: np.ndarray = np.zeros((0,), dtype=np.float32)
        self.last_skill_ids: np.ndarray = np.zeros((0,), dtype=np.int64)
        self.held_group_assignment: Dict[int, int] = {}
        self.held_owner_groups: Dict[int, List[int]] = {}
        self.last_owner_groups: Dict[int, List[int]] = {}
        self.shuffle_feature_pool: Dict[Tuple[int, int], List[Tuple[np.ndarray, np.ndarray]]] = {}

    def reset(self, env: skill.HerdingSkillEnv) -> None:
        self.held_skills = None
        self.hold_remaining = 0
        self.lock_age = 0
        self.collect_phase_spent = False
        self.last_p_collect_step = -10**9
        self.locked_gate_enabled = None
        self.last_role_feat = np.zeros((0, 0), dtype=np.float32)
        self.last_p_collect = np.zeros((0,), dtype=np.float32)
        self.last_rank_scores = np.zeros((0,), dtype=np.float32)
        self.last_skill_ids = np.zeros((0,), dtype=np.int64)
        self.held_group_assignment = {}
        self.held_owner_groups = {}
        self.last_owner_groups = {}
        if hasattr(self.role_encoder, "reset"):
            self.role_encoder.reset(env)

    def _apply_classifier_shuffle(
        self,
        p_collect: np.ndarray,
        role_feat: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        shuffle = str(getattr(self, "classifier_shuffle", "none") or "none")
        p = np.asarray(p_collect, dtype=np.float32).reshape(-1).copy()
        feat = np.asarray(role_feat, dtype=np.float32).copy()
        if shuffle in {"", "none"}:
            return p, feat
        if feat.ndim != 2 or feat.shape[0] != p.size:
            feat = p[:, None].astype(np.float32)
        if shuffle == "state_pool":
            key = (int(p.size), int(feat.shape[1]) if feat.ndim == 2 else 1)
            pool = self.shuffle_feature_pool.setdefault(key, [])
            if pool:
                src_p, src_feat = pool[int(np.random.randint(0, len(pool)))]
                out_p = np.asarray(src_p, dtype=np.float32).reshape(-1).copy()
                out_feat = np.asarray(src_feat, dtype=np.float32).copy()
            else:
                # First state has no previous pool item.  For H>1, row roll
                # still breaks the Herder-state association; for H=1 it is a
                # no-op, which is unavoidable for identity shuffling.
                out_feat = np.roll(feat, 1, axis=0).astype(np.float32)
                out_p = out_feat[:, -1].astype(np.float32) if out_feat.shape[1] > 0 else np.roll(p, 1).astype(np.float32)
            pool.append((p.copy(), feat.copy()))
            if len(pool) > 4096:
                del pool[: len(pool) - 4096]
            return out_p.astype(np.float32), out_feat.astype(np.float32)
        if shuffle == "zero_all":
            feat = np.zeros_like(feat, dtype=np.float32)
            if feat.shape[1] > 0:
                feat[:, -1] = 0.5
            p = np.full_like(p, 0.5, dtype=np.float32)
        elif shuffle in {"zero_p0", "zero_drive"}:
            feat = np.zeros_like(feat, dtype=np.float32)
            p = np.zeros_like(p, dtype=np.float32)
        if shuffle == "p_collect":
            p = np.roll(p, 1).astype(np.float32)
            if feat.shape[1] > 0:
                feat[:, -1] = p
        elif shuffle == "latent":
            if feat.shape[1] > 1:
                feat[:, :-1] = np.roll(feat[:, :-1], 1, axis=0)
        elif shuffle == "all":
            feat = np.roll(feat, 1, axis=0).astype(np.float32)
            if feat.shape[1] > 0:
                p = feat[:, -1].astype(np.float32)
            else:
                p = np.roll(p, 1).astype(np.float32)
        elif shuffle in {"zero_all", "zero_p0", "zero_drive"}:
            pass
        else:
            raise ValueError(f"unknown classifier_topk_classifier_shuffle={shuffle!r}")
        return p.astype(np.float32), feat.astype(np.float32)

    def _apply_pair_score_ablation(self, p_matrix: np.ndarray) -> np.ndarray:
        scores = np.asarray(p_matrix, dtype=np.float32).copy()
        shuffle = str(getattr(self, "classifier_shuffle", "none") or "none")
        if shuffle in {"", "none"}:
            return scores
        if shuffle == "zero_all":
            return np.full_like(scores, 0.5, dtype=np.float32)
        if shuffle in {"zero_p0", "zero_drive"}:
            return np.zeros_like(scores, dtype=np.float32)
        if shuffle in {"p_collect", "all"}:
            if scores.shape[0] > 1:
                return np.roll(scores, 1, axis=0).astype(np.float32)
            return scores.astype(np.float32)
        if shuffle == "latent":
            # Pairwise assignment uses classifier p_collect as the decision
            # signal; latent-only shuffling is intentionally a no-op here.
            return scores.astype(np.float32)
        raise ValueError(f"unknown classifier_topk_classifier_shuffle={shuffle!r}")

    @torch.no_grad()
    def _pair_p_collect_matrix(
        self,
        env: skill.HerdingSkillEnv,
        obs_list: List[Dict[str, np.ndarray]],
        group_count: int,
    ) -> np.ndarray:
        n = int(len(obs_list))
        g_count = int(max(0, group_count))
        if n <= 0 or g_count <= 0:
            return np.zeros((max(n, 0), max(g_count, 0)), dtype=np.float32)
        if self.role_encoder is None:
            p_matrix = np.full((n, g_count), self.no_classifier_p_collect, dtype=np.float32)
        elif hasattr(self.role_encoder, "score_outlier_group_pairs_from_env"):
            p_matrix = self.role_encoder.score_outlier_group_pairs_from_env(env, obs_list)
            p_matrix = np.asarray(p_matrix, dtype=np.float32).reshape((n, g_count))
        else:
            # Legacy fallback: only per-Herder p is available, so repeat it
            # across groups.  The new outlier-centric experiment uses
            # RealEntityRoleEncoder and will take the branch above.
            p = np.asarray(self._p_collect(env, obs_list), dtype=np.float32).reshape(n)
            p_matrix = np.repeat(p[:, None], g_count, axis=1).astype(np.float32)

        if int(getattr(env, "step_count", -1)) >= self.classifier_shuffle_start_step:
            p_matrix = self._apply_pair_score_ablation(p_matrix)
        p_arr = np.clip(np.asarray(p_matrix, dtype=np.float32), 1e-5, 1.0 - 1e-5)
        if abs(self.p_collect_logit_scale - 1.0) > 1e-8 or abs(self.p_collect_bias) > 1e-8:
            logits = np.log(p_arr) - np.log1p(-p_arr)
            p_arr = 1.0 / (1.0 + np.exp(-(self.p_collect_logit_scale * logits + self.p_collect_bias)))
        return np.clip(p_arr, 0.0, 1.0).astype(np.float32)

    def _decide_outlier_argmax_skills(
        self,
        env: skill.HerdingSkillEnv,
        obs_list: List[Dict[str, np.ndarray]],
        group_centroids: np.ndarray,
    ) -> Tuple[np.ndarray, Dict[int, int]]:
        n = int(len(obs_list))
        g_count = int(group_centroids.shape[0])
        skills = np.zeros((n,), dtype=np.int64)
        if n <= 0 or g_count <= 0:
            self.last_p_collect = np.zeros((n,), dtype=np.float32)
            self.last_role_feat = self.last_p_collect[:, None].astype(np.float32)
            self.last_rank_scores = self.last_p_collect.copy()
            return skills, {}

        p_matrix = self._pair_p_collect_matrix(env, obs_list, g_count)
        score_matrix = np.asarray(p_matrix, dtype=np.float32).copy()
        if (
            bool(getattr(self, "noinfo_sample_ablation", False))
            and score_matrix.size > 0
            and float(np.max(np.abs(score_matrix - 0.5))) <= 1e-6
        ):
            score_matrix = np.random.random(size=score_matrix.shape).astype(np.float32)

        # One-to-one greedy matching over classifier pair scores.  This is the
        # smallest cooperation correction needed because one Herder can execute
        # only one target-conditioned Collect option at a time.
        threshold_pairs = self.budget_mode in {"outlier_argmax_threshold", "outlier_argmax_thresh"}
        min_pair_score = float(self.p_collect_threshold) if threshold_pairs else -float("inf")
        ranked_pairs: List[Tuple[float, int, int]] = []
        for herder_idx in range(n):
            for group_idx in range(g_count):
                ranked_pairs.append((float(score_matrix[herder_idx, group_idx]), int(herder_idx), int(group_idx)))
        ranked_pairs.sort(key=lambda x: x[0], reverse=True)
        used_herders = set()
        used_groups = set()
        group_assignment: Dict[int, int] = {}
        for score, herder_idx, group_idx in ranked_pairs:
            if float(score) < min_pair_score:
                continue
            if herder_idx in used_herders or group_idx in used_groups:
                continue
            used_herders.add(herder_idx)
            used_groups.add(group_idx)
            group_assignment[int(herder_idx)] = int(group_idx)
            if len(used_herders) >= min(n, g_count):
                break

        for herder_idx, group_idx in group_assignment.items():
            skills[int(herder_idx)] = int(group_idx) + 1
        per_herder = np.max(p_matrix, axis=1).astype(np.float32) if p_matrix.size else np.zeros((n,), dtype=np.float32)
        self.last_p_collect = per_herder.copy()
        self.last_role_feat = per_herder[:, None].astype(np.float32)
        self.last_rank_scores = per_herder.copy()
        self.last_p_collect_step = int(getattr(env, "step_count", -1))
        return skills, group_assignment

    def _observe_classifier_only(self, env: skill.HerdingSkillEnv, obs_list: List[Dict[str, np.ndarray]]) -> None:
        if self.role_encoder is not None and hasattr(self.role_encoder, "observe_env"):
            self.role_encoder.observe_env(env, obs_list)

    @torch.no_grad()
    def _p_collect(self, env: skill.HerdingSkillEnv, obs_list: List[Dict[str, np.ndarray]]) -> np.ndarray:
        step = int(getattr(env, "step_count", -1))
        if (
            self.role_encoder is not None
            and self.classifier_update_period > 1
            and self.last_p_collect.shape[0] == len(obs_list)
            and step > self.last_p_collect_step
            and (step - self.last_p_collect_step) < self.classifier_update_period
        ):
            self._observe_classifier_only(env, obs_list)
            return self.last_p_collect.copy()
        if self.role_encoder is None:
            p_collect = np.full((len(obs_list),), self.no_classifier_p_collect, dtype=np.float32)
            self.last_role_feat = p_collect[:, None].astype(np.float32)
        elif hasattr(self.role_encoder, "encode_from_env"):
            feat = self.role_encoder.encode_from_env(env, obs_list)
            if feat.numel() == 0 or feat.ndim != 2 or feat.size(1) <= 0:
                p_collect = np.full((len(obs_list),), 0.5, dtype=np.float32)
                self.last_role_feat = p_collect[:, None].astype(np.float32)
            else:
                feat_np = feat.detach().cpu().numpy().astype(np.float32)
                self.last_role_feat = feat_np
                p_collect = feat_np[:, -1].astype(np.float32)
        else:
            p_collect = self.role_encoder.p_collect(obs_list)
            self.last_role_feat = np.asarray(p_collect, dtype=np.float32).reshape(-1, 1)
        if step >= self.classifier_shuffle_start_step:
            p_collect, self.last_role_feat = self._apply_classifier_shuffle(p_collect, self.last_role_feat)
        p_arr = np.clip(np.asarray(p_collect, dtype=np.float32).reshape(-1), 1e-5, 1.0 - 1e-5)
        if abs(self.p_collect_logit_scale - 1.0) > 1e-8 or abs(self.p_collect_bias) > 1e-8:
            logits = np.log(p_arr) - np.log1p(-p_arr)
            p_arr = 1.0 / (1.0 + np.exp(-(self.p_collect_logit_scale * logits + self.p_collect_bias)))
        self.last_p_collect = np.clip(p_arr, 0.0, 1.0).astype(np.float32)
        self.last_p_collect_step = step
        return self.last_p_collect

    def _gate_feature(self, env: skill.HerdingSkillEnv, p_collect: np.ndarray) -> np.ndarray:
        return build_classifier_gate_feature(
            env=env,
            role_feat=self.last_role_feat,
            p_collect=p_collect,
            max_herders=int(self.gate_scorer_max_herders),
            latent_take=int(self.gate_scorer_latent_take),
            profile=self.gate_feature_profile,
        )

    @torch.no_grad()
    def _learned_gate_collect_enabled(self, env: skill.HerdingSkillEnv, p_collect: np.ndarray) -> bool:
        if self.gate_scorer is None:
            raise ValueError("--classifier_topk_gate_scorer_ckpt is required when gate_mode=learned")
        x = self._gate_feature(env, p_collect).astype(np.float32).reshape(-1)
        if x.shape[0] != self.gate_scorer_in_dim:
            raise ValueError(
                f"gate feature dim mismatch: got {x.shape[0]}, expected {self.gate_scorer_in_dim}"
            )
        mean = self.gate_scorer_mean if self.gate_scorer_mean is not None else np.zeros((x.shape[0],), dtype=np.float32)
        std = self.gate_scorer_std if self.gate_scorer_std is not None else np.ones((x.shape[0],), dtype=np.float32)
        xt = torch.as_tensor((x - mean) / std, dtype=torch.float32, device=self.device).reshape(1, -1)
        logit = float(self.gate_scorer(xt).reshape(-1)[0].detach().cpu().item())
        return bool(logit >= float(self.gate_threshold))

    def _gate_collect_enabled(self, env: skill.HerdingSkillEnv, p_collect: np.ndarray) -> bool:
        mode = self.gate_mode
        if mode in {"", "none"}:
            return True
        if mode in {"learned", "learned_gate", "mlp"}:
            return self._learned_gate_collect_enabled(env, p_collect)
        p = np.asarray(p_collect, dtype=np.float32).reshape(-1)
        if p.size <= 0:
            stat = 0.0
        elif mode in {"p_min", "pmin", "p_min_neutral", "pmin_neutral"}:
            stat = float(np.min(p))
        elif mode in {"p_mean", "pmean", "p_mean_neutral", "pmean_neutral"}:
            stat = float(np.mean(p))
        elif mode in {"p_max", "pmax", "p_max_neutral", "pmax_neutral"}:
            stat = float(np.max(p))
        elif mode in {"p_std", "pstd", "p_std_neutral", "pstd_neutral"}:
            stat = float(np.std(p))
        elif mode.startswith("zstd_") or mode.startswith("zstd"):
            raw = mode
            if raw.endswith("_neutral"):
                raw = raw[: -len("_neutral")]
            idx_text = raw.split("_", 1)[1] if "_" in raw else raw[len("zstd") :]
            idx = int(idx_text)
            feat = np.asarray(self.last_role_feat, dtype=np.float32)
            z = feat[:, :-1] if feat.ndim == 2 and feat.shape[1] > 1 else np.zeros((p.size, 0), dtype=np.float32)
            stat = float(np.std(z[:, idx])) if 0 <= idx < z.shape[1] else 0.0
        elif mode.startswith("zmean_") or mode.startswith("zmean"):
            raw = mode
            if raw.endswith("_neutral"):
                raw = raw[: -len("_neutral")]
            idx_text = raw.split("_", 1)[1] if "_" in raw else raw[len("zmean") :]
            idx = int(idx_text)
            feat = np.asarray(self.last_role_feat, dtype=np.float32)
            z = feat[:, :-1] if feat.ndim == 2 and feat.shape[1] > 1 else np.zeros((p.size, 0), dtype=np.float32)
            stat = float(np.mean(z[:, idx])) if 0 <= idx < z.shape[1] else 0.0
        elif mode in {"z_norm_mean", "z_norm_mean_neutral", "znorm_mean", "znorm_mean_neutral"}:
            feat = np.asarray(self.last_role_feat, dtype=np.float32)
            z = feat[:, :-1] if feat.ndim == 2 and feat.shape[1] > 1 else np.zeros((p.size, 0), dtype=np.float32)
            stat = float(np.linalg.norm(z, axis=1).mean()) if z.shape[1] > 0 else 0.0
        elif mode in {"z_norm_std", "z_norm_std_neutral", "znorm_std", "znorm_std_neutral"}:
            feat = np.asarray(self.last_role_feat, dtype=np.float32)
            z = feat[:, :-1] if feat.ndim == 2 and feat.shape[1] > 1 else np.zeros((p.size, 0), dtype=np.float32)
            stat = float(np.linalg.norm(z, axis=1).std()) if z.shape[1] > 0 else 0.0
        else:
            raise ValueError(f"unknown classifier_topk_gate_mode={self.gate_mode!r}")
        if self.gate_collect_if == "above":
            return bool(stat >= self.gate_threshold)
        if self.gate_collect_if == "below":
            return bool(stat < self.gate_threshold)
        raise ValueError(f"unknown classifier_topk_gate_collect_if={self.gate_collect_if!r}")

    def _group_info(self, env: skill.HerdingSkillEnv) -> Tuple[np.ndarray, np.ndarray]:
        summary = get_summary(env)
        part = summary["partition"]
        group_centroids = np.asarray(
            part.get("outlier_group_centroids", np.zeros((0, 2), dtype=np.float32)),
            dtype=np.float32,
        ).reshape((-1, 2))
        if group_centroids.shape[0] <= 0:
            group_centroids = np.asarray(part.get("outlier_positions", np.zeros((0, 2), dtype=np.float32)), dtype=np.float32).reshape((-1, 2))
        group_sizes = np.asarray(
            part.get("outlier_group_sizes", np.ones((group_centroids.shape[0],), dtype=np.float32)),
            dtype=np.float32,
        ).reshape(-1)
        if group_sizes.shape[0] < group_centroids.shape[0]:
            group_sizes = np.pad(group_sizes, (0, group_centroids.shape[0] - group_sizes.shape[0]), constant_values=1.0)
        return group_centroids, group_sizes

    def _collect_budget(self, p_collect: np.ndarray, num_groups: int, num_herders: int) -> int:
        max_collect = max(0, min(int(num_groups), int(num_herders)))
        if max_collect <= 0:
            return 0
        if self.budget_mode == "groups":
            k = max_collect
        elif self.budget_mode == "threshold":
            k = int(np.clip(np.sum(p_collect >= self.p_collect_threshold), 0, max_collect))
        elif self.budget_mode == "sum_round":
            k = int(np.clip(np.rint(float(np.sum(p_collect))), 0, max_collect))
        elif self.budget_mode in {
            "independent_raw",
            "independent_sample",
            "independent_sample_target",
            "independent_sample_dedup",
        }:
            k = 0
        else:
            raise ValueError(f"unknown classifier_topk_budget_mode={self.budget_mode!r}")
        if self.max_collect > 0:
            k = min(k, self.max_collect)
        if self.min_drive_herders > 0 and int(num_herders) > 1:
            k = min(k, max(0, int(num_herders) - self.min_drive_herders))
        if self.p_collect_margin_threshold > 0.0 and k > 0 and int(num_herders) > 1:
            p_sorted = np.sort(np.asarray(p_collect, dtype=np.float32).reshape(-1))[::-1]
            if k < p_sorted.shape[0]:
                margin = float(p_sorted[k - 1] - p_sorted[k])
            else:
                margin = float(p_sorted[k - 1])
            if margin < self.p_collect_margin_threshold:
                k = 0
        return int(np.clip(k, 0, max_collect))

    def _assign_groups_independent_dedup(
        self,
        env: skill.HerdingSkillEnv,
        candidate_mask: np.ndarray,
        group_centroids: np.ndarray,
    ) -> Dict[int, int]:
        """RuleRouter assignment: classifier chooses candidate collectors; geometry only removes duplicates.

        Each candidate Herder is first assigned to its nearest outlier group.
        If several Herder candidates choose the same group, keep one candidate
        and turn duplicates back to Drive.  ``dedup_keep=classifier_score`` is
        the classifier-first setting: p/latent score decides the keeper, while
        geometry only proposes the target group.
        """
        cand = np.asarray(candidate_mask, dtype=bool).reshape(-1)
        if cand.size <= 0 or not bool(cand.any()) or group_centroids.shape[0] <= 0:
            return {}
        summary = get_summary(env)
        dog_positions = np.asarray(summary["dog_positions"], dtype=np.float32)
        scores = np.asarray(getattr(self, "last_rank_scores", np.zeros((cand.size,), dtype=np.float32)), dtype=np.float32).reshape(-1)
        if scores.shape[0] < cand.size:
            p = np.asarray(getattr(self, "last_p_collect", np.zeros((cand.size,), dtype=np.float32)), dtype=np.float32).reshape(-1)
            if p.shape[0] >= cand.size:
                scores = p
            else:
                scores = np.pad(scores, (0, cand.size - scores.shape[0]), constant_values=0.0)
        keep_mode = str(getattr(self, "dedup_keep", "nearest") or "nearest")
        best_by_group: Dict[int, Tuple[int, float, float]] = {}
        for herder_idx in np.where(cand)[0].astype(np.int64).tolist():
            if herder_idx >= dog_positions.shape[0]:
                continue
            dists = np.linalg.norm(group_centroids - dog_positions[int(herder_idx)], axis=1)
            group_idx = int(np.argmin(dists))
            dist = float(dists[group_idx])
            score = float(scores[int(herder_idx)]) if int(herder_idx) < scores.shape[0] else 0.0
            prev = best_by_group.get(group_idx)
            if keep_mode in {"classifier_score_strict", "score_strict", "classifier_strict"}:
                # Strict classifier-causality ablation: duplicate collectors
                # are resolved only by classifier-derived score.  If the
                # classifier signal is absent/neutral/tied, the deterministic
                # lower index wins; geometry is not allowed to become the
                # no-classifier tie-breaker.
                better = prev is None or score > prev[2] + 1e-8
            elif keep_mode in {"classifier_score", "score", "classifier"}:
                better = prev is None or score > prev[2] + 1e-8 or (abs(score - prev[2]) <= 1e-8 and dist < prev[1])
            elif keep_mode in {"nearest", "distance"}:
                better = prev is None or dist < prev[1]
            else:
                raise ValueError(f"unknown classifier_topk_dedup_keep={keep_mode!r}")
            if better:
                best_by_group[group_idx] = (int(herder_idx), dist, score)
        assignment = {int(herder_idx): int(group_idx) for group_idx, (herder_idx, _, _) in best_by_group.items()}
        if self.max_collect > 0 and len(assignment) > self.max_collect:
            # Optional cap, unused by the default RuleRouter setting.
            ranked = sorted(
                assignment.items(),
                key=lambda kv: float(np.linalg.norm(group_centroids[int(kv[1])] - dog_positions[int(kv[0])])),
            )[: self.max_collect]
            assignment = {int(h): int(g) for h, g in ranked}
        if self.min_drive_herders > 0 and cand.size > 1:
            max_allowed = max(0, int(cand.size) - int(self.min_drive_herders))
            if len(assignment) > max_allowed:
                ranked = sorted(
                    assignment.items(),
                    key=lambda kv: float(np.linalg.norm(group_centroids[int(kv[1])] - dog_positions[int(kv[0])])),
                )[:max_allowed]
                assignment = {int(h): int(g) for h, g in ranked}
        return assignment

    def _assign_groups_independent_raw_target(
        self,
        env: skill.HerdingSkillEnv,
        candidate_mask: np.ndarray,
        group_centroids: np.ndarray,
    ) -> Dict[int, int]:
        """Classifier-first assignment without top-k or duplicate correction.

        Every Herder whose own classifier score crosses the collect threshold
        is allowed to collect.  If outlier groups exist, geometry only gives
        that collector its nearest group target; duplicate collectors are not
        removed.  If no group exists, the collector still executes the generic
        Collect skill.  This avoids an all-drive no-outlier shortcut in
        classifier ablations.
        """
        cand = np.asarray(candidate_mask, dtype=bool).reshape(-1)
        if cand.size <= 0 or not bool(cand.any()):
            return {}
        if group_centroids.shape[0] <= 0:
            return {}
        summary = get_summary(env)
        dog_positions = np.asarray(summary["dog_positions"], dtype=np.float32)
        assignment: Dict[int, int] = {}
        for herder_idx in np.where(cand)[0].astype(np.int64).tolist():
            if int(herder_idx) >= dog_positions.shape[0]:
                continue
            dists = np.linalg.norm(group_centroids - dog_positions[int(herder_idx)], axis=1)
            assignment[int(herder_idx)] = int(np.argmin(dists))
        return assignment

    def _assign_groups_from_learned_owners(
        self,
        env: skill.HerdingSkillEnv,
        candidate_mask: np.ndarray,
        group_count: int,
    ) -> Dict[int, int]:
        """Use the pre-classifier head assignment as the Collect target assignment."""
        self.last_owner_groups = {}
        if not isinstance(self.role_encoder, RealEntityRoleEncoder):
            return {}
        owners = self.role_encoder.latest_visibility_owners(env)
        if owners is None:
            return {}
        cand = np.asarray(candidate_mask, dtype=bool).reshape(-1)
        limit = min(int(group_count), int(owners.shape[0]))
        for group_idx in range(limit):
            herder_idx = int(owners[group_idx])
            if 0 <= herder_idx < cand.shape[0] and bool(cand[herder_idx]):
                self.last_owner_groups.setdefault(herder_idx, []).append(int(group_idx))
        return {int(h): int(groups[0]) for h, groups in self.last_owner_groups.items() if groups}

    @torch.no_grad()
    def _rank_scores(self, p_collect: np.ndarray) -> np.ndarray:
        p = np.asarray(p_collect, dtype=np.float32).reshape(-1)
        if self.score_mode == "p_collect":
            scores = p.copy()
        elif self.score_mode == "latent_norm":
            feat = np.asarray(self.last_role_feat, dtype=np.float32)
            if feat.ndim == 2 and feat.shape[0] == p.shape[0] and feat.shape[1] > 1:
                scores = np.linalg.norm(feat[:, :-1], axis=1).astype(np.float32)
            else:
                scores = p.copy()
        elif self.score_mode == "latent_probe":
            feat = np.asarray(self.last_role_feat, dtype=np.float32)
            if feat.ndim != 2 or feat.shape[0] != p.shape[0]:
                feat = p[:, None].astype(np.float32)
            x = np.zeros((p.shape[0], int(self.scorer_in_dim)), dtype=np.float32)
            if feat.shape[1] == 1 and x.shape[1] > 1:
                # Neutral/no-classifier features only carry p_collect; keep it
                # aligned with the classifier feature convention where
                # p_collect is the final channel.
                x[:, -1] = feat[:, 0]
            else:
                take = min(x.shape[1], feat.shape[1])
                if take > 0:
                    x[:, :take] = feat[:, :take]
            assert self.scorer is not None
            mean = self.scorer_mean if self.scorer_mean is not None else np.zeros((x.shape[1],), dtype=np.float32)
            std = self.scorer_std if self.scorer_std is not None else np.ones((x.shape[1],), dtype=np.float32)
            xt = torch.as_tensor((x - mean.reshape(1, -1)) / std.reshape(1, -1), dtype=torch.float32, device=self.device)
            scores = self.scorer(xt).reshape(-1).detach().cpu().numpy().astype(np.float32)
        else:
            scores = p.copy()
        self.last_rank_scores = np.asarray(scores, dtype=np.float32).reshape(-1)
        return self.last_rank_scores.copy()

    def _candidate_mask_from_classifier(
        self,
        budget_p: np.ndarray,
        n: int,
        sample_when_noinfo: bool = False,
    ) -> np.ndarray:
        p_for_noinfo = np.asarray(budget_p, dtype=np.float32).reshape(-1)
        if (
            sample_when_noinfo
            and p_for_noinfo.shape[0] == int(n)
            and float(np.max(np.abs(p_for_noinfo - 0.5))) <= 1e-6
        ):
            return (np.random.random(size=int(n)) < np.clip(p_for_noinfo, 0.0, 1.0)).astype(bool)
        if self.role_decode == "p_collect":
            return np.asarray(p_for_noinfo >= self.p_collect_threshold, dtype=bool).reshape(-1)
        if self.role_decode in {"latent_pca_centroid", "latent_centroid"}:
            decoder = self.pca_role_decoder
            feat = np.asarray(self.last_role_feat, dtype=np.float32)
            if decoder is None or feat.ndim != 2 or feat.shape[0] != int(n) or feat.shape[1] <= 1:
                return np.zeros((int(n),), dtype=bool)
            z = feat[:, :-1].astype(np.float32)
            mean = np.asarray(decoder["mean"], dtype=np.float32).reshape(1, -1)
            basis = np.asarray(decoder["basis"], dtype=np.float32)
            if z.shape[1] != mean.shape[1] or basis.ndim != 2 or basis.shape[0] != z.shape[1]:
                return np.zeros((int(n),), dtype=bool)
            coords = (z - mean) @ basis
            drive_c = np.asarray(decoder["drive_centroid"], dtype=np.float32).reshape(1, -1)
            collect_c = np.asarray(decoder["collect_centroid"], dtype=np.float32).reshape(1, -1)
            d_drive = np.linalg.norm(coords - drive_c, axis=1)
            d_collect = np.linalg.norm(coords - collect_c, axis=1)
            return np.asarray(d_collect < d_drive, dtype=bool).reshape(-1)
        raise ValueError(f"unknown classifier_topk_role_decode={self.role_decode!r}")

    def _held_collect_complete(
        self,
        env: skill.HerdingSkillEnv,
        group_assignment: Dict[int, int],
        group_centroids: np.ndarray,
    ) -> bool:
        summary = get_summary(env)
        if (
            self.budget_mode in {"independent_owner_target", "independent_sample_owner_target"}
            and getattr(self, "held_owner_groups", None)
        ):
            # Learned-owner mode may assign several outlier groups to the same
            # collector, while ``group_assignment`` stores only the first group
            # for the skill id.  During option locking, do not release Collect
            # just because that first group is close; release when the current
            # scene no longer has an active outlier phase.
            return bool(int(summary["metrics"].get("outlier_count", 0)) <= 0)
        if not group_assignment:
            return bool(int(summary["metrics"].get("outlier_count", 0)) <= 0)
        if group_centroids.shape[0] <= 0:
            return True
        if self.collect_complete_dist <= 0.0:
            return False
        part = summary["partition"]
        core_centroid = np.asarray(part.get("core_centroid", np.zeros(2, dtype=np.float32)), dtype=np.float32).reshape(2)
        for group_idx in group_assignment.values():
            gi = int(group_idx)
            if 0 <= gi < group_centroids.shape[0]:
                dist = float(np.linalg.norm(group_centroids[gi] - core_centroid))
                if dist > self.collect_complete_dist:
                    return False
        return True

    def _assign_groups(
        self,
        env: skill.HerdingSkillEnv,
        collect_indices: Sequence[int],
        group_centroids: np.ndarray,
    ) -> Dict[int, int]:
        if not collect_indices or group_centroids.shape[0] <= 0:
            return {}
        summary = get_summary(env)
        dog_positions = np.asarray(summary["dog_positions"], dtype=np.float32)
        collectors = [int(i) for i in collect_indices]
        groups = list(range(int(group_centroids.shape[0])))
        k = min(len(collectors), len(groups))
        collectors = collectors[:k]
        best_cost = float("inf")
        best_perm: Optional[Tuple[int, ...]] = None
        import itertools
        for perm in itertools.permutations(groups, k):
            cost = 0.0
            for herder_idx, group_idx in zip(collectors, perm):
                cost += float(np.linalg.norm(dog_positions[herder_idx] - group_centroids[group_idx]))
            if cost < best_cost:
                best_cost = cost
                best_perm = tuple(int(x) for x in perm)
        if best_perm is None:
            return {}
        return {int(h): int(g) for h, g in zip(collectors, best_perm)}

    def _decide_skills(self, env: skill.HerdingSkillEnv, obs_list: List[Dict[str, np.ndarray]]) -> Tuple[np.ndarray, Dict[int, int]]:
        group_centroids, _ = self._group_info(env)
        if self.held_skills is not None and self.hold_remaining > 0 and len(self.held_skills) == len(obs_list):
            self._observe_classifier_only(env, obs_list)
            self.hold_remaining -= 1
            held_collect = [int(i) for i, s in enumerate(self.held_skills.tolist()) if int(s) > 0]
            stored_assignment = {
                int(h): int(g)
                for h, g in getattr(self, "held_group_assignment", {}).items()
                if int(h) in held_collect and 0 <= int(g) < int(group_centroids.shape[0])
            }
            return self.held_skills.copy(), stored_assignment if stored_assignment else self._assign_groups(env, held_collect, group_centroids)
        if self.hold_until_complete and self.held_skills is not None and len(self.held_skills) == len(obs_list):
            held_collect = [int(i) for i, s in enumerate(self.held_skills.tolist()) if int(s) > 0]
            if held_collect:
                group_assignment = self._assign_groups(env, held_collect, group_centroids)
                complete = self._held_collect_complete(env, group_assignment, group_centroids)
                timed_out = bool(self.max_lock_steps > 0 and self.lock_age >= self.max_lock_steps)
                if not complete and not timed_out:
                    self._observe_classifier_only(env, obs_list)
                    self.lock_age += 1
                    return self.held_skills.copy(), group_assignment
                self.held_skills = None
                self.lock_age = 0
                self.held_owner_groups = {}
                if self.collect_once_after_complete:
                    min_conf = float(getattr(self, "collect_once_min_confidence", 0.0) or 0.0)
                    p_last = np.asarray(getattr(self, "last_p_collect", np.zeros((0,), dtype=np.float32)), dtype=np.float32).reshape(-1)
                    conf = float(np.max(2.0 * np.abs(p_last - 0.5))) if p_last.size else 0.0
                    if min_conf <= 0.0 or conf >= min_conf:
                        self.collect_phase_spent = True

        if self.budget_mode in {"outlier_argmax", "outlier_argmax_threshold", "outlier_argmax_thresh"}:
            skills, group_assignment = self._decide_outlier_argmax_skills(env, obs_list, group_centroids)
            self.held_skills = skills.copy()
            self.held_group_assignment = dict(group_assignment)
            self.held_owner_groups = {}
            self.hold_remaining = self.option_hold_steps - 1
            self.lock_age = 0
            return skills, group_assignment

        p_collect = self._p_collect(env, obs_list)
        n = len(obs_list)
        if self.gate_lock_initial and self.locked_gate_enabled is not None:
            gate_enabled = bool(self.locked_gate_enabled)
        else:
            gate_enabled = self._gate_collect_enabled(env, p_collect)
            if self.gate_lock_initial:
                self.locked_gate_enabled = bool(gate_enabled)
        if self.collect_once_after_complete and self.collect_phase_spent:
            gate_enabled = False
        budget_p = p_collect
        if not gate_enabled:
            k = 0
        else:
            if self.gate_mode.endswith("_neutral") or self.gate_mode in {"pmin_neutral", "pmean_neutral", "pmax_neutral", "pstd_neutral"}:
                budget_p = np.full_like(p_collect, self.gate_collect_p, dtype=np.float32)
            if self.budget_mode in {
                "independent_dedup",
                "independent_raw",
                "independent_raw_target",
                "independent_sample",
                "independent_sample_target",
                "independent_sample_dedup",
                "independent_owner_target",
                "independent_sample_owner_target",
            }:
                k = 0
            else:
                k = self._collect_budget(budget_p, group_centroids.shape[0], n)
        rank_scores = self._rank_scores(p_collect)
        skills = np.zeros((n,), dtype=np.int64)
        if gate_enabled and self.budget_mode == "independent_raw":
            candidate_mask = self._candidate_mask_from_classifier(
                budget_p,
                n,
                sample_when_noinfo=bool(getattr(self, "noinfo_sample_ablation", False)),
            )
            for herder_idx in np.where(candidate_mask)[0].astype(np.int64).tolist():
                # Pure classifier-role setting: the Router only chooses
                # Collect/Drive from each Herder's classifier output.  Target
                # conditioning can be disabled so Collect uses its own
                # observation instead of a Router-assigned outlier group.
                skills[int(herder_idx)] = 1
            group_assignment = {}
        elif gate_enabled and self.budget_mode == "independent_sample":
            probs = np.clip(np.asarray(budget_p, dtype=np.float32).reshape(-1), 0.0, 1.0)
            candidate_mask = np.random.random(size=n) < probs
            for herder_idx in np.where(candidate_mask)[0].astype(np.int64).tolist():
                # Classifier-causal stochastic role setting.  With the real
                # classifier, near-binary p_collect gives stable roles; with
                # no classifier, p=0.5 becomes a true no-information baseline
                # instead of an all-drive handcrafted fallback.
                skills[int(herder_idx)] = 1
            group_assignment = {}
        elif gate_enabled and self.budget_mode == "independent_raw_target":
            candidate_mask = self._candidate_mask_from_classifier(
                budget_p,
                n,
                sample_when_noinfo=bool(getattr(self, "noinfo_sample_ablation", False)),
            )
            group_assignment = self._assign_groups_independent_raw_target(env, candidate_mask, group_centroids)
            for herder_idx in np.where(candidate_mask)[0].astype(np.int64).tolist():
                if int(herder_idx) in group_assignment:
                    skills[int(herder_idx)] = int(group_assignment[int(herder_idx)]) + 1
                else:
                    skills[int(herder_idx)] = 1
        elif gate_enabled and self.budget_mode == "independent_sample_target":
            probs = np.clip(np.asarray(budget_p, dtype=np.float32).reshape(-1), 0.0, 1.0)
            candidate_mask = np.random.random(size=n) < probs
            group_assignment = self._assign_groups_independent_raw_target(env, candidate_mask, group_centroids)
            for herder_idx in np.where(candidate_mask)[0].astype(np.int64).tolist():
                if int(herder_idx) in group_assignment:
                    skills[int(herder_idx)] = int(group_assignment[int(herder_idx)]) + 1
                else:
                    skills[int(herder_idx)] = 1
        elif gate_enabled and self.budget_mode in {"independent_owner_target", "independent_sample_owner_target"}:
            if self.budget_mode == "independent_sample_owner_target":
                probs = np.clip(np.asarray(budget_p, dtype=np.float32).reshape(-1), 0.0, 1.0)
                candidate_mask = np.random.random(size=n) < probs
            else:
                candidate_mask = self._candidate_mask_from_classifier(
                    budget_p,
                    n,
                    sample_when_noinfo=bool(getattr(self, "noinfo_sample_ablation", False)),
                )
            group_assignment = self._assign_groups_from_learned_owners(env, candidate_mask, group_centroids.shape[0])
            learned_owner_active = bool(
                isinstance(self.role_encoder, RealEntityRoleEncoder)
                and self.role_encoder.outlier_visibility_mode == "learned_owner"
            )
            for herder_idx in np.where(candidate_mask)[0].astype(np.int64).tolist():
                if int(herder_idx) in group_assignment:
                    skills[int(herder_idx)] = int(group_assignment[int(herder_idx)]) + 1
                elif not learned_owner_active:
                    # Fair no-head ablation: keep the Classifier-selected generic
                    # Collect action while removing only learned group allocation.
                    skills[int(herder_idx)] = 1
        elif gate_enabled and self.budget_mode == "independent_sample_dedup":
            probs = np.clip(np.asarray(budget_p, dtype=np.float32).reshape(-1), 0.0, 1.0)
            candidate_mask = np.random.random(size=n) < probs
            group_assignment = self._assign_groups_independent_dedup(env, candidate_mask, group_centroids)
            for herder_idx, group_idx in group_assignment.items():
                skills[int(herder_idx)] = int(group_idx) + 1
        elif gate_enabled and self.budget_mode == "independent_dedup":
            candidate_mask = self._candidate_mask_from_classifier(
                budget_p,
                n,
                sample_when_noinfo=bool(getattr(self, "noinfo_sample_ablation", False)),
            )
            group_assignment = self._assign_groups_independent_dedup(env, candidate_mask, group_centroids)
            for herder_idx, group_idx in group_assignment.items():
                skills[int(herder_idx)] = int(group_idx) + 1
        elif k > 0:
            collect_indices = np.argsort(-rank_scores)[:k].astype(np.int64).tolist()
            group_assignment = self._assign_groups(env, collect_indices, group_centroids)
            for herder_idx, group_idx in group_assignment.items():
                skills[int(herder_idx)] = int(group_idx) + 1
        else:
            group_assignment = {}
        self.held_skills = skills.copy()
        self.held_group_assignment = dict(group_assignment)
        if self.budget_mode in {"independent_owner_target", "independent_sample_owner_target"} and self.last_owner_groups:
            self.held_owner_groups = {int(h): [int(g) for g in groups] for h, groups in self.last_owner_groups.items()}
        else:
            self.held_owner_groups = {}
        self.hold_remaining = self.option_hold_steps - 1
        self.lock_age = 0
        return skills, group_assignment

    def _condition_collect_obs(
        self,
        env: skill.HerdingSkillEnv,
        obs_list: List[Dict[str, np.ndarray]],
        group_assignment: Dict[int, int],
    ) -> List[Dict[str, np.ndarray]]:
        if not self.target_conditioned_collect or not group_assignment:
            return obs_list
        summary = get_summary(env)
        group_centroids, group_sizes = self._group_info(env)
        conditioned = [{k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in obs.items()} for obs in obs_list]
        if self.budget_mode in {"independent_owner_target", "independent_sample_owner_target"} and self.last_owner_groups:
            for herder_idx, group_indices in self.last_owner_groups.items():
                valid = [int(g) for g in group_indices if 0 <= int(g) < group_centroids.shape[0]]
                if 0 <= int(herder_idx) < len(conditioned) and valid:
                    conditioned[int(herder_idx)] = _groups_conditioned_collect_obs(
                        env,
                        obs_list[int(herder_idx)],
                        summary,
                        int(herder_idx),
                        group_centroids[valid],
                        group_sizes[valid],
                    )
            return conditioned
        for herder_idx, group_idx in group_assignment.items():
            if 0 <= herder_idx < len(conditioned) and 0 <= group_idx < group_centroids.shape[0]:
                group_size = float(group_sizes[group_idx]) if group_idx < group_sizes.shape[0] else 1.0
                conditioned[herder_idx] = _target_conditioned_collect_obs(
                    env,
                    obs_list[herder_idx],
                    summary,
                    herder_idx,
                    group_centroids[group_idx],
                    group_size,
                )
        return conditioned

    def act(self, env: skill.HerdingSkillEnv, obs_list: List[Dict[str, np.ndarray]]) -> Tuple[np.ndarray, str]:
        skills, group_assignment = self._decide_skills(env, obs_list)
        collect_indices = [int(i) for i, s in enumerate(skills.tolist()) if int(s) > 0]
        drive_indices = [int(i) for i, s in enumerate(skills.tolist()) if int(s) <= 0]
        actions = np.zeros((len(obs_list), 2), dtype=np.float32)
        if drive_indices:
            drive_obs_all = mask_drive_outlier_obs_list(obs_list, enabled=self.mask_drive_outlier_inputs)
            drive_obs = [drive_obs_all[i] for i in drive_indices]
            if hasattr(self.drive, "set_context"):
                self.drive.set_context(env, drive_indices)
            drive_actions = self.drive.act(drive_obs)
            for local_idx, herder_idx in enumerate(drive_indices):
                actions[herder_idx] = drive_actions[local_idx]
        if collect_indices:
            collect_obs_all = self._condition_collect_obs(env, obs_list, group_assignment)
            collect_obs = [collect_obs_all[i] for i in collect_indices]
            if hasattr(self.collect, "set_context"):
                self.collect.set_context(env, collect_indices)
            collect_actions = self.collect.act(collect_obs)
            for local_idx, herder_idx in enumerate(collect_indices):
                actions[herder_idx] = collect_actions[local_idx]
        self.last_skill_ids = skills.copy()
        n_collect = len(collect_indices)
        if n_collect == 0:
            mode = "drive"
        elif n_collect == len(obs_list):
            mode = "collect"
        else:
            mode = "hybrid"
        return actions.astype(np.float32), mode


class JointLearnedRouterPolicy:
    """Joint assignment router trained in herding_joint_router_train.py."""

    def __init__(
        self,
        joint_router_script: str,
        joint_router_ckpt: str,
        classifier_script: str,
        classifier_run_dir: str,
        drive_ckpt: str,
        collect_ckpt: str,
        device: str,
        role_encoder_kind: str = "legacy",
        real_classifier_ckpt: str = DEFAULT_REAL_CLASSIFIER_CKPT,
        real_classifier_compat_mode: str = "auto",
    ):
        self.device = torch.device(device if (device.startswith("cpu") or torch.cuda.is_available()) else "cpu")
        joint_router_script = resolve_file_path(joint_router_script, "joint router script")
        joint_router_ckpt = resolve_file_path(joint_router_ckpt, "joint router checkpoint")
        drive_ckpt = resolve_file_path(drive_ckpt, "joint router drive checkpoint")
        collect_ckpt = resolve_file_path(collect_ckpt, "joint router collect checkpoint")
        role_encoder_kind = str(role_encoder_kind or "legacy")

        self.joint_mod = load_module_from_file("joint_router_eval_module", joint_router_script)
        ckpt = safe_torch_load(joint_router_ckpt, map_location=self.device)
        saved_args = ckpt.get("args", {}) if isinstance(ckpt, dict) else {}
        meta = ckpt.get("meta", {}) if isinstance(ckpt, dict) else {}
        self.args = SimpleNamespace(**saved_args)
        if not hasattr(self.args, "_current_router_energy_scale") and hasattr(self.joint_mod, "router_energy_scale_at_step"):
            global_step = int(meta.get("global_step", 0) or 0) if isinstance(meta, dict) else 0
            self.args._current_router_energy_scale = self.joint_mod.router_energy_scale_at_step(self.args, global_step)
        hidden_dim = int(saved_args.get("hidden_dim", 192))
        attn_layers = int(saved_args.get("attn_layers", 2))
        attn_heads = int(saved_args.get("attn_heads", 4))
        max_herders = int(saved_args.get("max_herders", 3))
        use_geometry_features = bool(saved_args.get("use_geometry_features", False))
        num_options = int(saved_args.get("num_router_options", 2))
        self.group_target_options = bool(saved_args.get("use_group_target_options", False))
        max_group_target_options = int(saved_args.get("max_group_target_options", 0) or 0)
        group_target_duplicate_penalty = float(saved_args.get("group_target_duplicate_penalty", 0.0) or 0.0)
        group_target_complete_mask_norm = float(saved_args.get("group_target_complete_mask_norm", 0.0) or 0.0)
        use_target_option_head = bool(saved_args.get("use_target_option_head", False))
        target_option_head_scale = float(saved_args.get("target_option_head_scale", 1.0) or 1.0)
        target_option_geometry_prior_coef = float(saved_args.get("target_option_geometry_prior_coef", 0.0) or 0.0)
        target_option_geometry_prior_herder_dist = float(saved_args.get("target_option_geometry_prior_herder_dist", 1.0) or 1.0)
        target_option_geometry_prior_core_dist = float(saved_args.get("target_option_geometry_prior_core_dist", 0.6) or 0.6)
        target_option_geometry_prior_size = float(saved_args.get("target_option_geometry_prior_size", 0.25) or 0.25)
        target_option_geometry_prior_rank = float(saved_args.get("target_option_geometry_prior_rank", 0.15) or 0.15)
        target_option_geometry_prior_center = bool(saved_args.get("target_option_geometry_prior_center", True))
        use_classifier_target_pair_head = bool(saved_args.get("use_classifier_target_pair_head", False))
        joint_assignment_no_duplicate_targets = bool(saved_args.get("joint_assignment_no_duplicate_targets", False))
        context_group_norm = float(saved_args.get("router_context_group_norm", 0.0) or 0.0)
        if context_group_norm <= 0.0 and hasattr(self.joint_mod, "router_context_group_norm"):
            context_group_norm = float(self.joint_mod.router_context_group_norm(self.args))
        router_context_dim = 0
        if hasattr(self.joint_mod, "router_context_dim"):
            router_context_dim = int(self.joint_mod.router_context_dim(self.args))
        state = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
        saved_role_dim = None
        if isinstance(state, dict) and "role_enc.weight" in state:
            saved_role_dim = int(state["role_enc.weight"].shape[1])

        if role_encoder_kind == "real_entity":
            compat_latent_dim = max(0, int(saved_role_dim or 17) - 1)
            if str(real_classifier_compat_mode) == "auto":
                real_classifier_compat_mode = "real_full" if compat_latent_dim >= 64 else "zeros"
            self.role_encoder = RealEntityRoleEncoder(
                classifier_ckpt=real_classifier_ckpt,
                device=str(self.device),
                compat_latent_dim=compat_latent_dim,
                compat_mode=real_classifier_compat_mode,
            )
        elif role_encoder_kind == "legacy":
            classifier_script = resolve_file_path(classifier_script, "classifier script")
            classifier_run_dir = resolve_file_path(classifier_run_dir, "classifier run dir")
            self.role_encoder = self.joint_mod.base.FrozenRoleEncoder(
                classifier_script=classifier_script,
                classifier_run_dir=classifier_run_dir,
                device=self.device,
                use_probe=True,
            )
        elif role_encoder_kind == "none":
            self.role_encoder = self.joint_mod.NeutralRoleEncoder(
                int(saved_role_dim or 17),
                self.device,
            )
        else:
            raise ValueError(f"unknown joint role encoder kind: {role_encoder_kind}")
        self.role_encoder_kind = role_encoder_kind
        self.model = self.joint_mod.JointEnergyRouter(
            role_dim=self.role_encoder.out_dim,
            max_herders=max_herders,
            hidden_dim=hidden_dim,
            attn_layers=attn_layers,
            attn_heads=attn_heads,
            use_geometry_features=use_geometry_features,
            router_context_dim=router_context_dim,
            num_options=num_options,
            group_target_options=self.group_target_options,
            max_group_target_options=max_group_target_options,
            context_group_norm=context_group_norm,
            group_target_duplicate_penalty=group_target_duplicate_penalty,
            group_target_complete_mask_norm=group_target_complete_mask_norm,
            use_target_option_head=use_target_option_head,
            target_option_head_scale=target_option_head_scale,
            target_option_geometry_prior_coef=target_option_geometry_prior_coef,
            target_option_geometry_prior_herder_dist=target_option_geometry_prior_herder_dist,
            target_option_geometry_prior_core_dist=target_option_geometry_prior_core_dist,
            target_option_geometry_prior_size=target_option_geometry_prior_size,
            target_option_geometry_prior_rank=target_option_geometry_prior_rank,
            target_option_geometry_prior_center=target_option_geometry_prior_center,
            use_classifier_target_pair_head=use_classifier_target_pair_head,
            joint_assignment_no_duplicate_targets=joint_assignment_no_duplicate_targets,
            router_input_mode=str(saved_args.get("router_input_mode", "full") or "full"),
            use_prev_skill_input=not bool(saved_args.get("disable_prev_skill_input", False)),
            router_context_group_pos_only=bool(saved_args.get("router_context_group_pos_only", False)),
            role_decision_classifier_only=bool(saved_args.get("role_decision_classifier_only", False)),
            role_decision_neutral_center=bool(saved_args.get("role_decision_neutral_center", False)),
        ).to(self.device)
        self.model.load_state_dict(state, strict=True)
        self.model.eval()
        for prm in self.model.parameters():
            prm.requires_grad_(False)

        self.drive = make_skill_actor(drive_ckpt, str(self.device))
        self.collect = make_skill_actor(collect_ckpt, str(self.device))
        self.outmost_policy: Optional[RulePolicies] = None
        self.sticky_coef = float(self.joint_mod.eval_sticky_coef(self.args))
        self.classifier_prior_coef = float(self.joint_mod.eval_classifier_prior_coef(self.args))
        self.classifier_prior_eps = float(getattr(self.args, "classifier_prior_eps", 1e-4))
        self.router_energy_scale = float(self.joint_mod.eval_router_energy_scale(self.args))
        self.router_score_kwargs = self.joint_mod.router_score_kwargs(self.args, eval_mode=True)
        self.option_hold_steps = max(1, int(self.joint_mod.option_hold_steps(self.args)))
        self._fixed_option_hold_override: Optional[int] = None
        self.target_conditioned_collect = bool(getattr(self.args, "target_conditioned_collect", False))
        self.mask_drive_outlier_inputs = bool(getattr(self.args, "mask_drive_outlier_inputs", True))
        self.last_skill_ids: np.ndarray = np.zeros((0,), dtype=np.int64)
        self.last_p_collect: np.ndarray = np.zeros((0,), dtype=np.float32)
        self.classifier_shuffle: str = "none"
        self.prev_skills: Optional[np.ndarray] = None
        self.held_skills: Optional[np.ndarray] = None
        self.hold_remaining = 0
        print(
            f"[JointLearnedRouterPolicy] loaded {joint_router_ckpt} on {self.device} | "
            f"prior={self.classifier_prior_coef:.3g} sticky={self.sticky_coef:.3g} "
            f"energy={self.router_energy_scale:.3g} hold={self.option_hold_steps} "
            f"geometry={use_geometry_features} context_dim={router_context_dim} target_collect={self.target_conditioned_collect} "
            f"group_target={self.group_target_options} options={num_options} "
            f"router_input_mode={str(saved_args.get('router_input_mode', 'full') or 'full')} "
            f"role_encoder={self.role_encoder_kind} mask_drive_outliers={self.mask_drive_outlier_inputs}",
            flush=True,
        )

    def apply_overrides(self, args: SimpleNamespace) -> None:
        overrides = {
            "eval_sticky_coef": getattr(args, "joint_eval_sticky_coef", None),
            "eval_classifier_prior_coef": getattr(args, "joint_eval_classifier_prior_coef", None),
            "eval_classifier_confidence_prior_coef": getattr(args, "joint_eval_classifier_confidence_prior_coef", None),
            "eval_classifier_confidence_floor": getattr(args, "joint_eval_classifier_confidence_floor", None),
            "eval_classifier_collect_budget_coef": getattr(args, "joint_eval_classifier_collect_budget_coef", None),
            "eval_router_energy_scale": getattr(args, "joint_eval_router_energy_scale", None),
            "eval_multi_collect_penalty": getattr(args, "joint_eval_multi_collect_penalty", None),
            "eval_all_collect_penalty": getattr(args, "joint_eval_all_collect_penalty", None),
            "eval_mixed_collect_bonus": getattr(args, "joint_eval_mixed_collect_bonus", None),
            "eval_mixed_collect_min_p_collect": getattr(args, "joint_eval_mixed_collect_min_p_collect", None),
            "eval_classifier_prior_logit_scale": getattr(args, "joint_eval_classifier_prior_logit_scale", None),
            "eval_classifier_prior_collect_bias": getattr(args, "joint_eval_classifier_prior_collect_bias", None),
            "eval_group_target_branching_prior_coef": getattr(args, "joint_eval_group_target_branching_prior_coef", None),
            "eval_group_target_coverage_bonus": getattr(args, "joint_eval_group_target_coverage_bonus", None),
            "eval_group_target_no_collect_penalty": getattr(args, "joint_eval_group_target_no_collect_penalty", None),
            "eval_group_target_collect_budget_penalty": getattr(args, "joint_eval_group_target_collect_budget_penalty", None),
            "eval_target_commitment_switch_coef": getattr(args, "joint_eval_target_commitment_switch_coef", None),
            "eval_target_commitment_drop_coef": getattr(args, "joint_eval_target_commitment_drop_coef", None),
            "eval_target_commitment_same_bonus": getattr(args, "joint_eval_target_commitment_same_bonus", None),
        }
        numeric_overrides = {
            "collect_target_complete_dist": getattr(args, "joint_eval_collect_target_complete_dist", None),
            "collect_option_extend_steps": getattr(args, "joint_eval_collect_option_extend_steps", None),
            "collect_option_extend_h1_steps": getattr(args, "joint_eval_collect_option_extend_h1_steps", None),
            "collect_option_extend_h2_steps": getattr(args, "joint_eval_collect_option_extend_h2_steps", None),
            "collect_option_extend_h3_steps": getattr(args, "joint_eval_collect_option_extend_h3_steps", None),
            "collect_option_max_lock_steps": getattr(args, "joint_eval_collect_option_max_lock_steps", None),
            "collect_option_max_lock_h1_steps": getattr(args, "joint_eval_collect_option_max_lock_h1_steps", None),
            "collect_option_max_lock_h2_steps": getattr(args, "joint_eval_collect_option_max_lock_h2_steps", None),
            "collect_option_max_lock_h3_steps": getattr(args, "joint_eval_collect_option_max_lock_h3_steps", None),
            "eval_mpc_horizon": getattr(args, "joint_eval_mpc_horizon", None),
            "eval_mpc_h1_horizon": getattr(args, "joint_eval_mpc_h1_horizon", None),
            "eval_mpc_w_goal": getattr(args, "joint_eval_mpc_w_goal", None),
            "eval_mpc_w_outlier": getattr(args, "joint_eval_mpc_w_outlier", None),
            "eval_mpc_w_spread": getattr(args, "joint_eval_mpc_w_spread", None),
            "eval_mpc_w_in_goal": getattr(args, "joint_eval_mpc_w_in_goal", None),
            "eval_mpc_terminal_bonus": getattr(args, "joint_eval_mpc_terminal_bonus", None),
            "eval_mpc_switch_cost": getattr(args, "joint_eval_mpc_switch_cost", None),
            "eval_mpc_collect_cost": getattr(args, "joint_eval_mpc_collect_cost", None),
            "eval_mpc_late_collect_cost": getattr(args, "joint_eval_mpc_late_collect_cost", None),
            "eval_mpc_late_goal_bonus": getattr(args, "joint_eval_mpc_late_goal_bonus", None),
            "eval_mpc_outmost_cost": getattr(args, "joint_eval_mpc_outmost_cost", None),
            "eval_mpc_outmost_large_bonus": getattr(args, "joint_eval_mpc_outmost_large_bonus", None),
            "eval_mpc_outmost_h1_bonus": getattr(args, "joint_eval_mpc_outmost_h1_bonus", None),
            "eval_mpc_outmost_h2_bonus": getattr(args, "joint_eval_mpc_outmost_h2_bonus", None),
            "eval_mpc_outmost_h1_large_bonus": getattr(args, "joint_eval_mpc_outmost_h1_large_bonus", None),
            "eval_mpc_outmost_h2_large_bonus": getattr(args, "joint_eval_mpc_outmost_h2_large_bonus", None),
            "eval_mpc_outmost_h3_large_bonus": getattr(args, "joint_eval_mpc_outmost_h3_large_bonus", None),
            "eval_mpc_outmost_outlier_bonus": getattr(args, "joint_eval_mpc_outmost_outlier_bonus", None),
            "eval_mpc_outmost_large_outlier_bonus": getattr(args, "joint_eval_mpc_outmost_large_outlier_bonus", None),
            "eval_mpc_outmost_large_start": getattr(args, "joint_eval_mpc_outmost_large_start", None),
            "eval_mpc_outmost_large_span": getattr(args, "joint_eval_mpc_outmost_large_span", None),
            "eval_mpc_prior_bonus": getattr(args, "joint_eval_mpc_prior_bonus", None),
            "eval_mpc_router_bonus": getattr(args, "joint_eval_mpc_router_bonus", None),
            "eval_mpc_no_outlier_collect_cost": getattr(args, "joint_eval_mpc_no_outlier_collect_cost", None),
            "eval_mpc_no_outlier_outmost_cost": getattr(args, "joint_eval_mpc_no_outlier_outmost_cost", None),
            "eval_mpc_no_collect_outlier_cost": getattr(args, "joint_eval_mpc_no_collect_outlier_cost", None),
            "eval_mpc_multioutlier_under_collect_cost": getattr(args, "joint_eval_mpc_multioutlier_under_collect_cost", None),
            "eval_mpc_all_collect_cost": getattr(args, "joint_eval_mpc_all_collect_cost", None),
            "eval_mpc_multiherder_collect_cost": getattr(args, "joint_eval_mpc_multiherder_collect_cost", None),
        }
        changed = []
        for name, value in overrides.items():
            if value is not None:
                setattr(self.args, name, float(value))
                changed.append(f"{name}={float(value):.4g}")
        duplicate_override = getattr(args, "joint_eval_group_target_duplicate_penalty", None)
        if duplicate_override is not None:
            self.model.group_target_duplicate_penalty = float(max(0.0, duplicate_override))
            changed.append(f"group_target_duplicate_penalty={self.model.group_target_duplicate_penalty:.4g}")
        for name, value in numeric_overrides.items():
            if value is not None:
                if name == "eval_mpc_horizon":
                    setattr(self.args, name, int(value))
                    changed.append(f"{name}={int(value)}")
                else:
                    setattr(self.args, name, float(value))
                    changed.append(f"{name}={float(value):.4g}")
        complete_dist_overrides = getattr(args, "joint_eval_collect_target_complete_dist_overrides", None)
        if complete_dist_overrides is not None:
            setattr(self.args, "collect_target_complete_dist_overrides", str(complete_dist_overrides))
            if hasattr(self.args, "_collect_target_complete_dist_overrides"):
                delattr(self.args, "_collect_target_complete_dist_overrides")
            changed.append("collect_target_complete_dist_overrides=custom")
        for name in [
            "outmost_push_distance",
            "outmost_distance_weight",
            "outmost_switching_penalty",
            "outmost_quantile",
            "outmost_hull_bonus",
            "outmost_sensing_radius",
            "outmost_overlap_radius",
            "outmost_overlap_weight",
            "outmost_steering_weight",
        ]:
            if hasattr(args, name):
                setattr(self.args, name, float(getattr(args, name)))
        if hasattr(args, "outmost_mode"):
            setattr(self.args, "outmost_mode", str(getattr(args, "outmost_mode")))
        role_signal_override = str(getattr(args, "joint_eval_router_role_signal", "") or "")
        if role_signal_override:
            setattr(self.args, "router_role_signal", role_signal_override)
            changed.append(f"router_role_signal={role_signal_override}")
        shuffle_override = str(getattr(args, "joint_eval_classifier_shuffle", "") or "")
        if shuffle_override:
            self.classifier_shuffle = shuffle_override
            changed.append(f"classifier_shuffle={shuffle_override}")
        hold_override = getattr(args, "joint_eval_option_hold_steps", None)
        if hold_override is not None:
            self.option_hold_steps = max(1, int(hold_override))
            self._fixed_option_hold_override = self.option_hold_steps
            changed.append(f"option_hold_steps={self.option_hold_steps}")
        target_override = getattr(args, "joint_eval_target_conditioned_collect", None)
        if target_override is not None:
            self.target_conditioned_collect = bool(target_override)
            changed.append(f"target_conditioned_collect={self.target_conditioned_collect}")
        mask_drive_override = getattr(args, "mask_drive_outlier_inputs", None)
        if mask_drive_override is not None:
            self.mask_drive_outlier_inputs = bool(mask_drive_override)
            changed.append(f"mask_drive_outlier_inputs={self.mask_drive_outlier_inputs}")
        mpc_override = getattr(args, "joint_eval_mpc_router", None)
        if mpc_override is not None:
            setattr(self.args, "eval_mpc_router", bool(mpc_override))
            changed.append(f"eval_mpc_router={bool(mpc_override)}")
        mpc_filters_override = getattr(args, "joint_eval_mpc_hard_filters", None)
        if mpc_filters_override is not None:
            setattr(self.args, "eval_mpc_hard_filters", bool(mpc_filters_override))
            changed.append(f"eval_mpc_hard_filters={bool(mpc_filters_override)}")
        include_outmost_override = getattr(args, "joint_eval_mpc_include_outmost_candidate", None)
        if include_outmost_override is not None:
            setattr(self.args, "eval_mpc_include_outmost_candidate", bool(include_outmost_override))
            changed.append(f"eval_mpc_include_outmost_candidate={bool(include_outmost_override)}")
        candidate_only_override = getattr(args, "joint_eval_mpc_outmost_candidate_only", None)
        if candidate_only_override is not None:
            setattr(self.args, "eval_mpc_outmost_candidate_only", bool(candidate_only_override))
            changed.append(f"eval_mpc_outmost_candidate_only={bool(candidate_only_override)}")
        mpc_target_mask_override = getattr(args, "joint_eval_mpc_target_commitment_mask", None)
        if mpc_target_mask_override is not None:
            setattr(self.args, "eval_mpc_target_commitment_mask", bool(mpc_target_mask_override))
            changed.append(f"eval_mpc_target_commitment_mask={bool(mpc_target_mask_override)}")
        mpc_target_drive_drop_override = getattr(args, "joint_eval_mpc_target_commitment_allow_drive_drop", None)
        if mpc_target_drive_drop_override is not None:
            setattr(self.args, "eval_mpc_target_commitment_allow_drive_drop", bool(mpc_target_drive_drop_override))
            changed.append(
                f"eval_mpc_target_commitment_allow_drive_drop={bool(mpc_target_drive_drop_override)}"
            )
        rule_profile = str(getattr(args, "joint_eval_rule_profile", "") or "")
        if rule_profile:
            setattr(self.args, "rule_profile", rule_profile)
            if hasattr(self.joint_mod, "apply_rule_profile_defaults"):
                self.joint_mod.apply_rule_profile_defaults(self.args)
                self.model.group_target_duplicate_penalty = float(
                    max(0.0, getattr(self.args, "group_target_duplicate_penalty", 0.0) or 0.0)
                )
                self.model.target_option_geometry_prior_coef = float(
                    max(0.0, getattr(self.args, "target_option_geometry_prior_coef", 0.0) or 0.0)
                )
                changed.append(f"rule_profile={rule_profile}")
        self.sticky_coef = float(self.joint_mod.eval_sticky_coef(self.args))
        self.classifier_prior_coef = float(self.joint_mod.eval_classifier_prior_coef(self.args))
        self.router_energy_scale = float(self.joint_mod.eval_router_energy_scale(self.args))
        self.router_score_kwargs = self.joint_mod.router_score_kwargs(self.args, eval_mode=True)
        if changed:
            print(
                "[JointLearnedRouterPolicy] overrides | "
                + " ".join(changed)
                + f" => prior={self.classifier_prior_coef:.3g} sticky={self.sticky_coef:.3g} "
                + f"energy={self.router_energy_scale:.3g} hold={self.option_hold_steps} "
                + f"score_kwargs={self.router_score_kwargs}",
                flush=True,
            )

    def _adaptive_prior_settings(self, env: skill.HerdingSkillEnv) -> tuple[float, Dict[str, float]]:
        prior_coef = float(self.classifier_prior_coef)
        score_kwargs = dict(self.router_score_kwargs)
        adaptive_coef = getattr(self.args, "joint_eval_adaptive_prior_coef", None)
        if adaptive_coef is None:
            return prior_coef, score_kwargs
        try:
            summary = env._get_state_summary()
            sheep_count = int(np.asarray(summary["partition"].get("sheep_positions", np.zeros((0, 2)))).shape[0])
            metrics = summary.get("metrics", {})
            group_count = int(metrics.get("outlier_group_count", 0) or 0)
        except Exception:
            return prior_coef, score_kwargs
        sheep_threshold = int(getattr(self.args, "joint_eval_adaptive_prior_sheep_threshold", 50) or 50)
        group_threshold = int(getattr(self.args, "joint_eval_adaptive_prior_group_threshold", 3) or 3)
        if sheep_count >= sheep_threshold and group_count >= group_threshold:
            prior_coef = float(adaptive_coef)
            bias = getattr(self.args, "joint_eval_adaptive_prior_collect_bias", None)
            if bias is not None:
                score_kwargs["classifier_prior_collect_bias"] = float(bias)
        return prior_coef, score_kwargs

    def reset(self, env: skill.HerdingSkillEnv) -> None:
        self.last_skill_ids = np.zeros((0,), dtype=np.int64)
        self.last_p_collect = np.zeros((0,), dtype=np.float32)
        self.prev_skills = None
        self.held_skills = None
        self.held_group_targets = None
        self.held_option_age = 0
        self.hold_remaining = 0
        self.outmost_policy = self._make_outmost_policy()
        if hasattr(self.role_encoder, "reset"):
            self.role_encoder.reset(env)

    def _make_outmost_policy(self) -> RulePolicies:
        return RulePolicies(
            outmost_push_distance=float(getattr(self.args, "outmost_push_distance", 0.4)),
            outmost_distance_weight=float(getattr(self.args, "outmost_distance_weight", 0.36)),
            outmost_switching_penalty=float(getattr(self.args, "outmost_switching_penalty", 0.10)),
            outmost_quantile=float(getattr(self.args, "outmost_quantile", 0.45)),
            outmost_hull_bonus=float(getattr(self.args, "outmost_hull_bonus", 0.0)),
            outmost_mode=str(getattr(self.args, "outmost_mode", "distributed_local")),
            outmost_sensing_radius=float(getattr(self.args, "outmost_sensing_radius", 3.0)),
            outmost_overlap_radius=float(getattr(self.args, "outmost_overlap_radius", 3.0)),
            outmost_overlap_weight=float(getattr(self.args, "outmost_overlap_weight", 1.0)),
            outmost_steering_weight=float(getattr(self.args, "outmost_steering_weight", 3.0)),
        )

    @torch.no_grad()
    def _role_features(self, env: skill.HerdingSkillEnv, obs_list: List[Dict[str, np.ndarray]]) -> torch.Tensor:
        if hasattr(self.role_encoder, "encode_from_env"):
            role_feat = self.role_encoder.encode_from_env(env, obs_list)
        else:
            role_feat = self.role_encoder.encode(obs_list)
        signal = str(getattr(self.args, "router_role_signal", "full") or "full")
        if role_feat.numel() == 0:
            return role_feat
        out = role_feat.clone()
        if signal == "full":
            pass
        elif signal == "latent":
            out[:, -1] = 0.5
        elif signal == "p_collect":
            if out.size(1) > 1:
                out[:, :-1] = 0.0
        else:
            raise ValueError(f"unknown router_role_signal={signal!r}")
        shuffle = str(getattr(self, "classifier_shuffle", "none") or "none")
        if shuffle != "none" and out.ndim == 2:
            # Deterministic matched-seed corruption: rotate classifier channels
            # across herders while preserving the rest of the state, so the
            # ablation tests whether the Router uses the classifier-herder
            # association rather than merely its marginal distribution.
            if shuffle == "zero_all":
                out.zero_()
                out[:, -1] = 0.5
            elif shuffle in {"zero_p0", "zero_drive"}:
                out.zero_()
            elif out.size(0) <= 1:
                pass
            elif shuffle == "p_collect":
                out[:, -1] = torch.roll(out[:, -1], shifts=1, dims=0)
            elif shuffle == "latent":
                if out.size(1) > 1:
                    out[:, :-1] = torch.roll(out[:, :-1], shifts=1, dims=0)
            elif shuffle == "all":
                out = torch.roll(out, shifts=1, dims=0)
            else:
                raise ValueError(f"unknown classifier_shuffle={shuffle!r}")
        return out

    @torch.no_grad()
    def _select_skills(self, env: skill.HerdingSkillEnv, obs_list: List[Dict[str, np.ndarray]]) -> np.ndarray:
        role_feat = self._role_features(env, obs_list)
        role_np = role_feat.detach().cpu().numpy().astype(np.float32)
        latent_dim = int(getattr(self.role_encoder, "latent_dim", max(0, int(role_np.shape[1]) - 1)))
        if role_np.ndim == 2 and role_np.shape[1] > latent_dim:
            self.last_p_collect = role_np[:, latent_dim].astype(np.float32)
        else:
            self.last_p_collect = np.full((len(obs_list),), 0.5, dtype=np.float32)
        if (
            hasattr(self.joint_mod, "track_collect_target_centroids")
            and self.joint_mod.track_collect_target_centroids(self.args)
            and self.held_skills is not None
            and self.hold_remaining > 0
            and hasattr(self.joint_mod, "held_group_target_still_valid")
            and not self.joint_mod.held_group_target_still_valid(
                env,
                self.held_skills,
                self.held_group_targets,
                self.args,
            )
        ):
            self.held_skills = None
            self.held_group_targets = None
            self.held_option_age = 0
            self.hold_remaining = 0
        if self.held_skills is not None and self.hold_remaining <= 0 and hasattr(self.joint_mod, "held_collect_option_extension"):
            extend_steps = int(
                self.joint_mod.held_collect_option_extension(
                    env,
                    self.held_skills,
                    self.held_group_targets,
                    self.held_option_age,
                    self.args,
                )
                or 0
            )
            if extend_steps > 0:
                self.hold_remaining = extend_steps
        if self.held_skills is not None and self.hold_remaining > 0 and len(self.held_skills) == len(obs_list):
            self.hold_remaining -= 1
            self.held_option_age += 1
            return self.held_skills.copy()
        classifier_prior_coef, router_score_kwargs = self._adaptive_prior_settings(env)
        dist, _, assignments = self.model.distribution(
            obs_list,
            role_feat,
            self.prev_skills,
            self.sticky_coef,
            classifier_prior_coef,
            self.classifier_prior_eps,
            self.router_energy_scale,
            router_context=(
                self.joint_mod.router_context_from_env(env, self.args)
                if hasattr(self.joint_mod, "router_context_from_env")
                else None
            ),
            **router_score_kwargs,
        )
        action_idx = torch.argmax(dist.logits)
        skills = assignments[action_idx].detach().cpu().numpy().astype(np.int64)
        if bool(getattr(self.args, "eval_mpc_router", False)):
            skills = self._rank_skills_with_short_rollout(env, obs_list, skills, role_np)
        self.held_skills = skills.copy()
        if (
            hasattr(self.joint_mod, "track_collect_target_centroids")
            and self.joint_mod.track_collect_target_centroids(self.args)
            and hasattr(self.joint_mod, "resolve_group_target_centroids")
        ):
            self.held_group_targets = self.joint_mod.resolve_group_target_centroids(
                env,
                skills,
                self.held_group_targets,
                self.args,
            )
        else:
            self.held_group_targets = None
        self.held_option_age = 0
        hold_steps = self.option_hold_steps
        if self._fixed_option_hold_override is None and bool(getattr(self.args, "adaptive_option_hold", False)):
            hold_steps = max(1, int(self.joint_mod.option_hold_steps(self.args, num_herders=len(skills))))
        self.hold_remaining = int(hold_steps) - 1
        return skills

    def _rank_skills_with_short_rollout(
        self,
        env: skill.HerdingSkillEnv,
        obs_list: List[Dict[str, np.ndarray]],
        router_skills: np.ndarray,
        role_np: np.ndarray,
    ) -> np.ndarray:
        n = len(router_skills)
        if n <= 0:
            return router_skills
        base_horizon = max(1, int(getattr(self.args, "eval_mpc_horizon", 8)))
        h1_horizon = int(getattr(self.args, "eval_mpc_h1_horizon", 0) or 0)
        horizon = max(1, h1_horizon) if n == 1 and h1_horizon > 0 else base_horizon
        switch_cost = float(getattr(self.args, "eval_mpc_switch_cost", 0.03))
        collect_cost = float(getattr(self.args, "eval_mpc_collect_cost", 0.01))
        late_collect_cost = float(getattr(self.args, "eval_mpc_late_collect_cost", 0.0))
        late_goal_bonus = float(getattr(self.args, "eval_mpc_late_goal_bonus", 0.0))
        outmost_cost = float(getattr(self.args, "eval_mpc_outmost_cost", 0.0))
        outmost_large_bonus = float(getattr(self.args, "eval_mpc_outmost_large_bonus", 0.0))
        outmost_h1_bonus = float(getattr(self.args, "eval_mpc_outmost_h1_bonus", 0.0))
        outmost_h2_bonus = float(getattr(self.args, "eval_mpc_outmost_h2_bonus", 0.0))
        outmost_h1_large_bonus = float(getattr(self.args, "eval_mpc_outmost_h1_large_bonus", 0.0))
        outmost_h2_large_bonus = float(getattr(self.args, "eval_mpc_outmost_h2_large_bonus", 0.0))
        outmost_h3_large_bonus = float(getattr(self.args, "eval_mpc_outmost_h3_large_bonus", 0.0))
        outmost_outlier_bonus = float(getattr(self.args, "eval_mpc_outmost_outlier_bonus", 0.0))
        outmost_large_outlier_bonus = float(getattr(self.args, "eval_mpc_outmost_large_outlier_bonus", 0.0))
        outmost_large_start = float(getattr(self.args, "eval_mpc_outmost_large_start", 30.0))
        outmost_large_span = max(1.0, float(getattr(self.args, "eval_mpc_outmost_large_span", 20.0)))
        prior_bonus = float(getattr(self.args, "eval_mpc_prior_bonus", 0.03))
        no_outlier_collect_cost = float(getattr(self.args, "eval_mpc_no_outlier_collect_cost", 0.0))
        no_outlier_outmost_cost = float(getattr(self.args, "eval_mpc_no_outlier_outmost_cost", 0.0))
        no_collect_outlier_cost = float(getattr(self.args, "eval_mpc_no_collect_outlier_cost", 0.0))
        multioutlier_under_collect_cost = float(getattr(self.args, "eval_mpc_multioutlier_under_collect_cost", 0.0))
        all_collect_cost = float(getattr(self.args, "eval_mpc_all_collect_cost", 0.0))
        multiherder_collect_cost = float(getattr(self.args, "eval_mpc_multiherder_collect_cost", 0.0))
        hard_filters = bool(getattr(self.args, "eval_mpc_hard_filters", True))
        include_outmost = bool(getattr(self.args, "eval_mpc_include_outmost_candidate", False))
        outmost_candidate_only = bool(getattr(self.args, "eval_mpc_outmost_candidate_only", False))
        p_collect = (
            np.asarray(role_np[:, -1], dtype=np.float32)
            if role_np.ndim == 2 and role_np.shape[0] == n and role_np.shape[1] > 0
            else np.full((n,), 0.5, dtype=np.float32)
        )
        try:
            base_summary = env._get_state_summary()
            base_score = float(self.joint_mod.summary_score(base_summary, self.args, env=env))
            base_in_goal = (
                float(self.joint_mod.in_goal_fraction_from_summary(base_summary, env))
                if hasattr(self.joint_mod, "in_goal_fraction_from_summary")
                else 0.0
            )
            if hasattr(self.joint_mod, "outlier_group_count_from_summary"):
                outlier_count = int(self.joint_mod.outlier_group_count_from_summary(base_summary))
            else:
                outlier_count = int(base_summary["metrics"].get("outlier_group_count", base_summary["metrics"].get("outlier_count", 0)))
            sheep_count = int(np.asarray(base_summary["partition"].get("sheep_positions", []), dtype=np.float32).shape[0])
        except Exception as exc:
            print(f"[JointLearnedRouterPolicy] mpc summary fallback: {exc}", flush=True)
            return router_skills
        inner = getattr(env, "env", env)
        time_frac = float(getattr(inner, "step_count", 0) or 0) / float(
            max(1, int(getattr(self.args, "max_episode_steps", 1000) or 1000))
        )
        time_frac = float(np.clip(time_frac, 0.0, 1.0))
        effective_collect_cost = collect_cost + late_collect_cost * time_frac

        if self.group_target_options:
            num_options = max(2, int(getattr(self.args, "num_router_options", 2) or 2))
            values = np.arange(num_options ** n, dtype=np.int64)
            powers = (num_options ** np.arange(n, dtype=np.int64)).astype(np.int64)
            assignments = ((values[:, None] // powers[None, :]) % num_options).astype(np.int64)
            assignments = assignments[~(assignments > int(outlier_count)).any(axis=1)]
            if assignments.size == 0:
                assignments = np.zeros((1, n), dtype=np.int64)
        else:
            values = np.arange(2 ** n, dtype=np.int64)
            shifts = np.arange(n, dtype=np.int64)
            assignments = ((values[:, None] >> shifts[None, :]) & 1).astype(np.int64)
        if include_outmost and not self.group_target_options:
            outmost_assignment = np.full((1, n), 2, dtype=np.int64)
            if outmost_candidate_only:
                assignments = np.unique(np.concatenate([assignments, outmost_assignment], axis=0), axis=0)
            else:
                values3 = np.arange(3 ** n, dtype=np.int64)
                powers3 = (3 ** np.arange(n, dtype=np.int64)).astype(np.int64)
                assignments = ((values3[:, None] // powers3[None, :]) % 3).astype(np.int64)
        best_skills = np.asarray(router_skills, dtype=np.int64).copy()
        best_score = -1.0e18
        for skills in assignments:
            collect_count = int(np.sum(skills > 0)) if self.group_target_options else int(np.sum(skills == 1))
            outmost_count = 0 if self.group_target_options else int(np.sum(skills == 2))
            if hard_filters:
                if outlier_count <= 0 and collect_count > 0:
                    continue
                if outlier_count == 1 and n > 1 and collect_count > 1:
                    continue
                if outlier_count > 0 and n > 1 and collect_count >= n:
                    continue
            if (
                self.group_target_options
                and bool(getattr(self.args, "eval_mpc_target_commitment_mask", False))
                and hasattr(self.joint_mod, "target_commitment_candidate_allowed_np")
                and not self.joint_mod.target_commitment_candidate_allowed_np(
                    skills,
                    self.prev_skills,
                    outlier_count,
                    self.args,
                    allow_drive_drop=bool(getattr(self.args, "eval_mpc_target_commitment_allow_drive_drop", False)),
                    num_options=int(getattr(self.args, "num_router_options", 2) or 2),
                )
            ):
                continue
            sim_env = copy.deepcopy(env)
            sim_obs = copy.deepcopy(obs_list)
            sim_outmost = self._make_outmost_policy() if outmost_count > 0 else None
            done = False
            info: Dict[str, Any] = {"success": False}
            for _ in range(horizon):
                drive_actions = self.drive.act(
                    mask_drive_outlier_obs_list(sim_obs, self.mask_drive_outlier_inputs)
                )
                collect_obs = sim_obs
                if self.target_conditioned_collect and collect_count > 0:
                    try:
                        conditioned = self.joint_mod.target_conditioned_collect_obs_lists(
                            [sim_env],
                            [sim_obs],
                            [skills],
                            enabled=True,
                            group_target_options=self.group_target_options,
                        )
                        if conditioned:
                            collect_obs = conditioned[0]
                    except Exception:
                        collect_obs = sim_obs
                collect_actions = self.collect.act(collect_obs)
                outmost_actions = None
                if sim_outmost is not None:
                    outmost_actions, _ = sim_outmost.outmost_push(sim_env)
                actions = drive_actions.copy()
                for i, sid in enumerate(skills.tolist()):
                    if (int(sid) > 0 if self.group_target_options else int(sid) == 1):
                        actions[i] = collect_actions[i]
                    elif (not self.group_target_options) and int(sid) == 2 and outmost_actions is not None:
                        actions[i] = outmost_actions[i]
                sim_obs, _, done, info = sim_env.step(np.clip(actions, -1.0, 1.0).astype(np.float32))
                if done:
                    break
            try:
                end_summary = sim_env._get_state_summary()
                score = float(self.joint_mod.summary_score(end_summary, self.args, env=sim_env)) - base_score
                if late_goal_bonus != 0.0 and hasattr(self.joint_mod, "in_goal_fraction_from_summary"):
                    score += late_goal_bonus * time_frac * (
                        float(self.joint_mod.in_goal_fraction_from_summary(end_summary, sim_env)) - base_in_goal
                    )
            except Exception:
                continue
            if done and bool(info.get("success", False)):
                score += float(getattr(self.args, "eval_mpc_terminal_bonus", 10.0))
            score -= effective_collect_cost * float(collect_count) / float(max(1, n))
            if outmost_count > 0:
                score -= outmost_cost * float(outmost_count) / float(max(1, n))
                large_frac = float(np.clip((float(sheep_count) - outmost_large_start) / outmost_large_span, 0.0, 1.0))
                outlier_frac = float(np.clip(float(outlier_count) / 3.0, 0.0, 1.0))
                outmost_bonus = outmost_large_bonus * large_frac + outmost_outlier_bonus * outlier_frac
                outmost_bonus += outmost_large_outlier_bonus * large_frac * outlier_frac
                if n == 1:
                    outmost_bonus += outmost_h1_bonus
                    outmost_bonus += outmost_h1_large_bonus * large_frac
                elif n == 2:
                    outmost_bonus += outmost_h2_bonus
                    outmost_bonus += outmost_h2_large_bonus * large_frac
                elif n >= 3:
                    outmost_bonus += outmost_h3_large_bonus * large_frac
                if outmost_bonus:
                    score += outmost_bonus * float(outmost_count) / float(max(1, n))
            if n > 1 and collect_count > 0:
                score -= multiherder_collect_cost * float(collect_count) / float(max(1, n))
            if outlier_count <= 0 and collect_count > 0:
                score -= no_outlier_collect_cost * float(collect_count) / float(max(1, n))
            if outlier_count <= 0 and outmost_count > 0:
                score -= no_outlier_outmost_cost * float(outmost_count) / float(max(1, n))
            if outlier_count > 0 and collect_count <= 0:
                score -= no_collect_outlier_cost
            if outlier_count >= 2 and n >= 3:
                target_collect = min(outlier_count, n - 1)
                if collect_count < target_collect:
                    score -= multioutlier_under_collect_cost * float(target_collect - collect_count) / float(max(1, target_collect))
            if outlier_count > 0 and n > 1 and collect_count >= n:
                score -= all_collect_cost
            if self.prev_skills is not None:
                keep = min(len(self.prev_skills), n)
                if keep:
                    score -= switch_cost * float(np.mean(skills[:keep] != self.prev_skills[:keep]))
            collect_mask = (skills > 0).astype(np.float32) if self.group_target_options else (skills == 1).astype(np.float32)
            drive_like = 1.0 - collect_mask
            score += prior_bonus * float(np.mean(collect_mask * p_collect + drive_like * (1.0 - p_collect)))
            if score > best_score:
                best_score = float(score)
                best_skills = skills.copy()
        return best_skills.astype(np.int64)

    def _condition_collect_obs(
        self,
        env: skill.HerdingSkillEnv,
        obs_list: List[Dict[str, np.ndarray]],
        skills: np.ndarray,
    ) -> List[Dict[str, np.ndarray]]:
        collect_mask = np.asarray(skills, dtype=np.int64).reshape(-1) > 0 if self.group_target_options else np.asarray(skills, dtype=np.int64).reshape(-1) == 1
        if not self.target_conditioned_collect or int(np.sum(collect_mask)) <= 0:
            return obs_list
        try:
            conditioned = self.joint_mod.target_conditioned_collect_obs_lists(
                [env],
                [obs_list],
                [skills],
                enabled=True,
                group_target_options=self.group_target_options,
            )
            if conditioned:
                return conditioned[0]
        except Exception as exc:
            print(f"[JointLearnedRouterPolicy] target-conditioned collect fallback: {exc}", flush=True)
        return obs_list

    def act(self, env: skill.HerdingSkillEnv, obs_list: List[Dict[str, np.ndarray]]) -> Tuple[np.ndarray, str]:
        skills = self._select_skills(env, obs_list)
        drive_actions = self.drive.act(
            mask_drive_outlier_obs_list(obs_list, self.mask_drive_outlier_inputs)
        )
        collect_obs = self._condition_collect_obs(env, obs_list, skills)
        collect_actions = self.collect.act(collect_obs)
        outmost_actions = None
        if (not self.group_target_options) and int(np.sum(skills == 2)) > 0:
            if self.outmost_policy is None:
                self.outmost_policy = self._make_outmost_policy()
            outmost_actions, _ = self.outmost_policy.outmost_push(env)
        actions = drive_actions.copy()
        for i, sid in enumerate(skills.tolist()):
            if (int(sid) > 0 if self.group_target_options else int(sid) == 1):
                actions[i] = collect_actions[i]
            elif (not self.group_target_options) and int(sid) == 2 and outmost_actions is not None:
                actions[i] = outmost_actions[i]
        self.last_skill_ids = skills.copy()
        self.prev_skills = skills.copy()

        n_collect = int((skills > 0).sum()) if self.group_target_options else int((skills == 1).sum())
        n_outmost = 0 if self.group_target_options else int((skills == 2).sum())
        if n_collect == 0 and n_outmost == 0:
            mode = "drive"
        elif n_outmost == len(skills):
            mode = "outmost"
        elif n_collect == len(skills):
            mode = "collect"
        else:
            mode = "hybrid"
        return np.clip(actions, -1.0, 1.0).astype(np.float32), mode


class ManualHybridPolicy:
    def __init__(
        self,
        drive_ckpt: str,
        collect_ckpt: str,
        drive_device: str,
        collect_device: Optional[str] = None,
        no_outlier_mode: str = "drive",
        release_hold_steps: int = 1,
    ):
        self.drive = make_skill_actor(drive_ckpt, drive_device)
        self.collect = make_skill_actor(collect_ckpt, collect_device or drive_device)
        if no_outlier_mode not in {"drive", "collect"}:
            raise ValueError("no_outlier_mode must be 'drive' or 'collect'")
        self.no_outlier_mode = no_outlier_mode
        self.release_hold_steps = max(1, int(release_hold_steps))
        # locked_assignments: herder_idx -> locked outlier sheep id
        self.assignments: Dict[int, int] = {}
        # release counters avoid rapid switching caused by transient outlier partition jitter
        self._missing_steps: Dict[int, int] = {}
        self._assignment_kind = "sheep"
        self.last_skill_ids: np.ndarray = np.zeros((0,), dtype=np.int64)

    def reset(self, env: skill.HerdingSkillEnv) -> None:
        self.assignments = {}
        self._missing_steps = {}
        self._assignment_kind = "sheep"
        self.last_skill_ids = np.zeros((0,), dtype=np.int64)

    def _refresh_assignments(self, env: skill.HerdingSkillEnv) -> Dict[str, Any]:
        summary = get_summary(env)
        part = summary["partition"]
        dog_positions = summary["dog_positions"]

        group_centroids = np.asarray(part.get("outlier_group_centroids", np.zeros((0, 2), dtype=np.float32)), dtype=np.float32)
        if group_centroids.shape[0] > 0:
            self._assignment_kind = "group"
            self.assignments = {}
            self._missing_steps = {}
            free_herders = list(range(dog_positions.shape[0]))
            free_groups = list(range(group_centroids.shape[0]))
            while free_herders and free_groups:
                best_pair = None
                best_dist = float("inf")
                for hi in free_herders:
                    for gi in free_groups:
                        dist = float(np.linalg.norm(dog_positions[hi] - group_centroids[gi]))
                        if dist < best_dist:
                            best_dist = dist
                            best_pair = (hi, gi)
                assert best_pair is not None
                hi, gi = best_pair
                self.assignments[int(hi)] = int(gi)
                free_herders.remove(hi)
                free_groups.remove(gi)
            return summary

        self._assignment_kind = "sheep"
        current_outlier_ids = [int(x) for x in part["outlier_ids"].tolist()]
        current_outlier_pos = {int(oid): part["outlier_positions"][idx] for idx, oid in enumerate(part["outlier_ids"].tolist())}

        locked_assignments: Dict[int, int] = {}
        new_missing_steps: Dict[int, int] = {}
        for herder_idx, sheep_id in self.assignments.items():
            herder_idx = int(herder_idx)
            sheep_id = int(sheep_id)
            if sheep_id in current_outlier_ids:
                locked_assignments[herder_idx] = sheep_id
                new_missing_steps[herder_idx] = 0
            else:
                miss = int(self._missing_steps.get(herder_idx, 0)) + 1
                if miss < self.release_hold_steps:
                    locked_assignments[herder_idx] = sheep_id
                    new_missing_steps[herder_idx] = miss

        self.assignments = locked_assignments
        self._missing_steps = new_missing_steps

        used_herders = set(self.assignments.keys())
        used_outliers = {int(oid) for oid in self.assignments.values() if int(oid) in current_outlier_ids}
        free_herders = [i for i in range(dog_positions.shape[0]) if i not in used_herders]
        free_outliers = [oid for oid in current_outlier_ids if oid not in used_outliers]

        while free_herders and free_outliers:
            best_pair = None
            best_dist = float("inf")
            for hi in free_herders:
                for oid in free_outliers:
                    dist = float(np.linalg.norm(dog_positions[hi] - current_outlier_pos[oid]))
                    if dist < best_dist:
                        best_dist = dist
                        best_pair = (hi, oid)
            assert best_pair is not None
            hi, oid = best_pair
            hi = int(hi)
            oid = int(oid)
            self.assignments[hi] = oid
            self._missing_steps[hi] = 0
            free_herders.remove(hi)
            free_outliers.remove(oid)

        return summary

    def _build_target_conditioned_obs(
        self,
        env: skill.HerdingSkillEnv,
        obs: Dict[str, np.ndarray],
        summary: Dict[str, Any],
        herder_idx: int,
        target_sheep_id: int,
        force_event_ctx: bool = True,
    ) -> Dict[str, np.ndarray]:
        conditioned = {
            k: (v.copy() if isinstance(v, np.ndarray) else v)
            for k, v in obs.items()
        }

        kmax = int(getattr(skill, "OUTLIER_KMAX", 2))
        slot_dim = int(getattr(skill, "OUTLIER_SLOT_DIM", 4))
        outliers_local = np.zeros((kmax, slot_dim), dtype=np.float32)
        outliers_global = np.zeros((kmax, slot_dim), dtype=np.float32)
        outlier_mask = np.zeros((kmax,), dtype=np.float32)
        event_ctx = np.array([1.0 if force_event_ctx else 0.0], dtype=np.float32)

        part = summary["partition"]
        sheep_ids = np.asarray(part.get("sheep_ids", np.zeros((0,), dtype=np.int64)), dtype=np.int64)
        sheep_positions = np.asarray(part.get("sheep_positions", np.zeros((0, 2), dtype=np.float32)), dtype=np.float32)
        nn_dists = np.asarray(part.get("nn_dists", np.zeros((0,), dtype=np.float32)), dtype=np.float32)
        core_centroid = np.asarray(part.get("core_centroid", summary["metrics"]["core_centroid"]), dtype=np.float32)
        dog_positions = np.asarray(summary["dog_positions"], dtype=np.float32)
        arena_length = float(env.env.arena_length)
        arena_width = float(env.env.arena_width)
        diag = float(np.sqrt(arena_length ** 2 + arena_width ** 2))

        match = np.where(sheep_ids == int(target_sheep_id))[0]
        if match.size > 0 and 0 <= herder_idx < dog_positions.shape[0]:
            idx = int(match[0])
            target_pos = sheep_positions[idx].astype(np.float32)
            dog_pos = dog_positions[herder_idx].astype(np.float32)
            dist_to_core = float(np.linalg.norm(target_pos - core_centroid))
            sev = float(nn_dists[idx]) if idx < len(nn_dists) else dist_to_core

            outliers_global[0] = np.array([
                np.clip((target_pos[0] - core_centroid[0]) / arena_length, -1.0, 1.0),
                np.clip((target_pos[1] - core_centroid[1]) / arena_width, -1.0, 1.0),
                np.clip(dist_to_core / diag, 0.0, 1.0) * 2.0 - 1.0,
                np.clip(sev / diag, 0.0, 1.0) * 2.0 - 1.0,
            ], dtype=np.float32)
            outliers_local[0, 0] = np.clip((target_pos[0] - dog_pos[0]) / arena_length, -1.0, 1.0)
            outliers_local[0, 1] = np.clip((target_pos[1] - dog_pos[1]) / arena_width, -1.0, 1.0)
            outliers_local[0, 2:] = outliers_global[0, 2:]
            outlier_mask[0] = 1.0
            event_ctx[0] = 1.0

        conditioned["outliers"] = outliers_local
        conditioned["outliers_global"] = outliers_global
        conditioned["outlier_mask"] = outlier_mask
        conditioned["event_ctx"] = event_ctx
        return conditioned

    def act(self, env: skill.HerdingSkillEnv, obs_list: List[Dict[str, np.ndarray]]) -> Tuple[np.ndarray, str]:
        summary = self._refresh_assignments(env)
        drive_actions = self.drive.act(obs_list)
        actions = drive_actions.copy()

        num_herders = len(obs_list)
        current_outlier_count = int(summary["metrics"]["outlier_count"])
        mode_list = ["drive"] * num_herders

        collect_indices: List[int] = []
        collect_obs_list: List[Dict[str, np.ndarray]] = []
        part = summary["partition"]
        group_centroids = np.asarray(part.get("outlier_group_centroids", np.zeros((0, 2), dtype=np.float32)), dtype=np.float32)
        group_sizes = np.asarray(part.get("outlier_group_sizes", np.ones((group_centroids.shape[0],), dtype=np.float32)), dtype=np.float32)

        for herder_idx, target_id in sorted(self.assignments.items()):
            if 0 <= herder_idx < num_herders:
                collect_indices.append(int(herder_idx))
                if self._assignment_kind == "group" and 0 <= int(target_id) < group_centroids.shape[0]:
                    group_size = float(group_sizes[int(target_id)]) if int(target_id) < group_sizes.shape[0] else 1.0
                    collect_obs_list.append(
                        _target_conditioned_collect_obs(
                            env,
                            obs_list[herder_idx],
                            summary,
                            int(herder_idx),
                            group_centroids[int(target_id)],
                            group_size,
                        )
                    )
                else:
                    collect_obs_list.append(
                        self._build_target_conditioned_obs(
                        env,
                        obs_list[herder_idx],
                        summary,
                        herder_idx=int(herder_idx),
                        target_sheep_id=int(target_id),
                        force_event_ctx=True,
                    )
                    )

        if current_outlier_count <= 0 and len(collect_indices) == 0 and self.no_outlier_mode == "collect":
            collect_indices = list(range(num_herders))
            collect_obs_list = [o for o in obs_list]

        if collect_indices:
            collect_actions = self.collect.act(collect_obs_list)
            for local_idx, herder_idx in enumerate(collect_indices):
                actions[herder_idx] = collect_actions[local_idx]
                mode_list[herder_idx] = "collect"

        n_collect = sum(m == "collect" for m in mode_list)
        self.last_skill_ids = np.asarray([1 if m == "collect" else 0 for m in mode_list], dtype=np.int64)
        if n_collect == 0:
            mode = "drive"
        elif n_collect == num_herders:
            mode = "collect"
        else:
            mode = "hybrid"
        return actions.astype(np.float32), mode

# =========================================================
# Cases / videos
# =========================================================
def parse_int_list(text: str) -> List[int]:
    vals = []
    for token in str(text).split(","):
        token = token.strip()
        if token:
            vals.append(int(token))
    if not vals:
        raise ValueError("empty int list")
    return vals


def parse_str_list(text: str) -> List[str]:
    vals = []
    for token in str(text).split(","):
        token = token.strip()
        if token:
            vals.append(token)
    return vals


def build_range_values(vmin: int, vmax: int, step: int) -> List[int]:
    vals = list(range(int(vmin), int(vmax) + 1, int(step)))
    if vals[-1] != int(vmax):
        vals.append(int(vmax))
    return vals


def build_eval_cases(
    sheep_values: Sequence[int],
    herder_values: Sequence[int],
    outlier_values: Sequence[int],
    repeats_per_setting: int,
    base_seed: int,
    outlier_group_size_min: int = 1,
    outlier_group_size_max: int = 8,
    values_are_groups: bool = False,
) -> List[Dict[str, int]]:
    cases: List[Dict[str, int]] = []
    case_id = 0
    for n_herders in herder_values:
        for n_sheep in sheep_values:
            for n_outliers in outlier_values:
                if n_outliers >= n_sheep:
                    continue
                for rep in range(int(repeats_per_setting)):
                    episode_seed = int(base_seed + 10007 * case_id + 97 * rep + 17 * n_sheep + 31 * n_herders + 131 * n_outliers)
                    group_sizes: List[int] = []
                    num_outlier_sheep = int(n_outliers)
                    if values_are_groups:
                        group_sizes = sample_outlier_group_sizes(
                            int(n_outliers),
                            int(n_sheep),
                            episode_seed,
                            int(outlier_group_size_min),
                            int(outlier_group_size_max),
                        )
                        num_outlier_sheep = int(sum(group_sizes))
                    cases.append(
                        {
                            "case_id": int(case_id),
                            "repeat_idx": int(rep),
                            "episode_seed": int(episode_seed),
                            "num_herders": int(n_herders),
                            "num_sheep": int(n_sheep),
                            "num_outliers": int(n_outliers),
                            "num_outlier_sheep": int(num_outlier_sheep),
                            "num_outlier_groups": int(n_outliers) if values_are_groups else int(n_outliers),
                            "outlier_group_sizes": ",".join(str(int(x)) for x in group_sizes),
                        }
                    )
                    case_id += 1
    return cases


def sample_outlier_group_sizes(
    num_groups: int,
    num_sheep: int,
    seed: int,
    size_min: int = 1,
    size_max: int = 8,
) -> List[int]:
    num_groups = int(num_groups)
    if num_groups <= 0:
        return []
    size_min = int(max(1, size_min))
    size_max = int(max(size_min, size_max))
    min_total = num_groups * size_min
    main_floor = 5 if int(num_sheep) >= 10 else 1
    max_total = min(int(num_sheep) - main_floor, num_groups * size_max)
    if max_total < min_total:
        max_total = min(int(num_sheep) - 1, num_groups * size_max)
    max_total = max(min_total, max_total)
    rng = np.random.default_rng(int(seed) + 7919)
    sizes = [size_min for _ in range(num_groups)]
    remaining = int(max_total - min_total)
    order = list(range(num_groups))
    rng.shuffle(order)
    for idx in order:
        if remaining <= 0:
            break
        add = int(rng.integers(0, min(size_max - sizes[idx], remaining) + 1))
        sizes[idx] += add
        remaining -= add
    return [int(max(size_min, min(size_max, x))) for x in sizes]


def build_case_specs(
    case_specs: str,
    base_seed: int,
    outlier_group_size_min: int = 1,
    outlier_group_size_max: int = 8,
    values_are_groups: bool = False,
) -> List[Dict[str, int]]:
    cases: List[Dict[str, int]] = []
    for case_id, token in enumerate(parse_str_list(case_specs)):
        parts = token.replace(":", "-").split("-")
        if len(parts) not in {3, 4, 5}:
            raise ValueError(f"case spec must be H-S-O, H-S-O-rep, or H-S-O-rep-seed, got: {token}")
        n_herders, n_sheep, n_outliers = [int(x) for x in parts[:3]]
        rep = int(parts[3]) if len(parts) == 4 else 0
        if len(parts) == 5:
            rep = int(parts[3])
        if n_outliers >= n_sheep:
            raise ValueError(f"num_outliers must be < num_sheep, got: {token}")
        episode_seed = int(parts[4]) if len(parts) == 5 else int(base_seed + 10007 * case_id + 97 * rep + 17 * n_sheep + 31 * n_herders + 131 * n_outliers)
        group_sizes: List[int] = []
        num_outlier_sheep = int(n_outliers)
        if values_are_groups:
            group_sizes = sample_outlier_group_sizes(
                int(n_outliers),
                int(n_sheep),
                episode_seed,
                int(outlier_group_size_min),
                int(outlier_group_size_max),
            )
            num_outlier_sheep = int(sum(group_sizes))
        cases.append(
            {
                "case_id": int(case_id),
                "repeat_idx": int(rep),
                "episode_seed": int(episode_seed),
                "num_herders": int(n_herders),
                "num_sheep": int(n_sheep),
                "num_outliers": int(n_outliers),
                "num_outlier_sheep": int(num_outlier_sheep),
                "num_outlier_groups": int(n_outliers),
                "outlier_group_sizes": ",".join(str(int(x)) for x in group_sizes),
            }
        )
    return cases


def select_eval_cases(cases: List[Dict[str, int]], max_cases: int) -> List[Dict[str, int]]:
    max_cases = int(max_cases)
    if max_cases <= 0 or max_cases >= len(cases):
        return cases

    groups: Dict[Tuple[int, int, int], List[Dict[str, int]]] = {}
    group_order: List[Tuple[int, int, int]] = []
    for case in cases:
        key = (case["num_herders"], case["num_sheep"], case["num_outliers"])
        if key not in groups:
            groups[key] = []
            group_order.append(key)
        groups[key].append(case)

    selected: List[Dict[str, int]] = []
    group_positions = {key: 0 for key in group_order}
    while len(selected) < max_cases:
        added_any = False
        for key in group_order:
            pos = group_positions[key]
            if pos < len(groups[key]):
                selected.append(groups[key][pos])
                group_positions[key] = pos + 1
                added_any = True
                if len(selected) >= max_cases:
                    break
        if not added_any:
            break
    return selected


def should_save_video(
    args: SimpleNamespace,
    method: str,
    case: Dict[str, int],
    saved_video_keys: set,
) -> bool:
    if not args.save_videos:
        return False
    if getattr(args, "save_all_videos", False):
        return True
    video_case_specs = parse_str_list(getattr(args, "video_case_specs", ""))
    explicit_repeat_video = False
    if video_case_specs:
        allowed = set()
        allowed_with_rep = set()
        for token in video_case_specs:
            parts = token.replace(":", "-").split("-")
            if len(parts) not in {3, 4}:
                raise ValueError(f"video case spec must be H-S-O or H-S-O-rep, got: {token}")
            key3 = (int(parts[0]), int(parts[1]), int(parts[2]))
            if len(parts) == 4:
                allowed_with_rep.add((*key3, int(parts[3])))
            else:
                allowed.add(key3)
        key3 = (case["num_herders"], case["num_sheep"], case["num_outliers"])
        key4 = (*key3, case["repeat_idx"])
        if key3 not in allowed and key4 not in allowed_with_rep:
            return False
        explicit_repeat_video = key4 in allowed_with_rep
        if key3 in allowed and case["repeat_idx"] != 0:
            return False
    elif case["repeat_idx"] != 0:
        return False
    if args.video_every_sheep > 0 and case["num_sheep"] % args.video_every_sheep != 0:
        return False
    keep_herders = set(parse_int_list(args.video_herders))
    keep_outliers = set(parse_int_list(args.video_outliers))
    if case["num_herders"] not in keep_herders or case["num_outliers"] not in keep_outliers:
        return False
    key = (method, case["num_herders"], case["num_sheep"], case["num_outliers"])
    if explicit_repeat_video:
        key = (*key, case["repeat_idx"])
    if args.max_videos_per_method > 0:
        method_count = len([k for k in saved_video_keys if k[0] == method])
        if method_count >= args.max_videos_per_method:
            return False
    return key not in saved_video_keys


def maybe_make_video_path(out_dir: str, method: str, case: Dict[str, int], success: bool) -> str:
    video_name = (
        f"{method}_H{case['num_herders']}_S{case['num_sheep']}_O{case['num_outliers']}"
        f"_case{case['case_id']:04d}_rep{case['repeat_idx']:02d}_{'succ' if success else 'fail'}.mp4"
    )
    return os.path.join(out_dir, "videos", method, video_name)


def should_capture_video_frame(args: SimpleNamespace, steps: int, done: bool) -> bool:
    stride = max(1, int(getattr(args, "video_frame_stride", 1)))
    return bool(done) or steps % stride == 0


def get_policy_skill_overlay(policy_obj: Any) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    skill_ids = getattr(policy_obj, "last_skill_ids", None)
    p_collect = getattr(policy_obj, "last_p_collect", None)
    if skill_ids is None:
        return None, None
    skill_arr = np.asarray(skill_ids, dtype=np.int64).reshape(-1)
    p_arr = None if p_collect is None else np.asarray(p_collect, dtype=np.float32).reshape(-1)
    return skill_arr, p_arr


# =========================================================
# Episode runners
# =========================================================
def finalize_episode_result(
    method_name: str,
    case: Dict[str, int],
    scale: float,
    arena_size: float,
    goal_radius: float,
    steps: int,
    drive_steps: int,
    collect_steps: int,
    switches: int,
    first_mode: str,
    success: bool,
    env: skill.HerdingSkillEnv,
    video_path: str,
) -> EpisodeResult:
    summary = get_summary(env)
    metrics = summary["metrics"]
    final_goal_dist = float(metrics["goal_dist"])
    final_max_radius = float(metrics["max_radius"])
    final_outlier_count = int(metrics["outlier_count"])
    collect_ratio = float(collect_steps) / max(int(steps), 1)
    return EpisodeResult(
        method=method_name,
        case_id=int(case["case_id"]),
        repeat_idx=int(case["repeat_idx"]),
        episode_seed=int(case["episode_seed"]),
        num_herders=int(case["num_herders"]),
        num_sheep=int(case["num_sheep"]),
        num_outliers=int(case["num_outliers"]),
        num_outlier_sheep=int(case.get("num_outlier_sheep", case["num_outliers"])),
        outlier_group_sizes=str(case.get("outlier_group_sizes", "")),
        scale=float(scale),
        arena_size=float(arena_size),
        goal_radius=float(goal_radius),
        success=bool(success),
        steps=int(steps),
        drive_steps=int(drive_steps),
        collect_steps=int(collect_steps),
        switches=int(switches),
        first_mode=str(first_mode),
        final_goal_dist=final_goal_dist,
        final_max_radius=final_max_radius,
        final_outlier_count=final_outlier_count,
        collect_ratio=collect_ratio,
        video_path=video_path,
    )


def reset_env_for_case(env: skill.HerdingSkillEnv, case: Dict[str, int]) -> List[Dict[str, np.ndarray]]:
    group_sizes_text = str(case.get("outlier_group_sizes", ""))
    group_sizes = [int(x) for x in group_sizes_text.split(",") if x.strip()]
    kwargs: Dict[str, Any] = {
        "num_herders": int(case["num_herders"]),
        "num_sheep": int(case["num_sheep"]),
        "num_outliers": int(case.get("num_outlier_sheep", case["num_outliers"])),
    }
    if int(case.get("num_outlier_groups", case["num_outliers"])) > 0:
        kwargs["num_outlier_groups"] = int(case.get("num_outlier_groups", case["num_outliers"]))
        if group_sizes:
            kwargs["outlier_group_sizes"] = group_sizes
    return env.reset(**kwargs)


def inject_dynamic_split_event(
    env: skill.HerdingSkillEnv,
    case: Dict[str, int],
    args: SimpleNamespace,
) -> int:
    """Create deterministic mid-episode groups without resetting policy history."""
    group_count = max(0, int(getattr(args, "dynamic_split_groups", 0)))
    group_size = max(1, int(getattr(args, "dynamic_split_group_size", 2)))
    if group_count <= 0 or getattr(env, "env", None) is None:
        return 0

    summary = get_summary(env)
    part = summary["partition"]
    core_ids = np.asarray(part.get("core_ids", np.zeros((0,), dtype=np.int64)), dtype=np.int64).reshape(-1)
    if core_ids.size < group_count * group_size + 3:
        return 0

    rng = np.random.default_rng(int(case["episode_seed"]) + 170003)
    selected = rng.choice(core_ids, size=group_count * group_size, replace=False).astype(np.int64)
    core = np.asarray(part.get("core_centroid", np.zeros(2)), dtype=np.float32).reshape(2)
    goal = np.asarray(summary["goal"], dtype=np.float32).reshape(2)
    distance = float(max(2.5, getattr(args, "dynamic_split_distance", 4.5)))
    margin = float(max(0.3, getattr(env.env, "arena_threshold", 0.3)))
    x_max = float(env.env.arena_length) - margin
    y_max = float(env.env.arena_width) - margin

    candidate_angles = np.linspace(-np.pi, np.pi, 32, endpoint=False)
    candidate_centers: List[np.ndarray] = []
    for angle in candidate_angles:
        direction = np.array([np.cos(angle), np.sin(angle)], dtype=np.float32)
        point = core + distance * direction
        point[0] = np.clip(point[0], margin, x_max)
        point[1] = np.clip(point[1], margin, y_max)
        if np.linalg.norm(point - core) < 0.75 * distance:
            continue
        candidate_centers.append(point.astype(np.float32))
    if not candidate_centers:
        return 0

    centers: List[np.ndarray] = []
    for group_idx in range(group_count):
        def center_score(point: np.ndarray) -> float:
            separation = min((float(np.linalg.norm(point - other)) for other in centers), default=distance)
            return 1.5 * separation + 0.25 * float(np.linalg.norm(point - goal))

        center = max(candidate_centers, key=center_score).copy()
        centers.append(center)
        candidate_centers = [
            point for point in candidate_centers if float(np.linalg.norm(point - center)) >= 0.9 * distance
        ] or candidate_centers

        ids = selected[group_idx * group_size : (group_idx + 1) * group_size]
        for local_idx, sheep_id in enumerate(ids.tolist()):
            theta = 2.0 * np.pi * local_idx / max(group_size, 1) + float(rng.normal(0.0, 0.08))
            radius = 0.22 + 0.05 * local_idx
            point = center + radius * np.array([np.cos(theta), np.sin(theta)], dtype=np.float32)
            point[0] = np.clip(point[0], margin, x_max)
            point[1] = np.clip(point[1], margin, y_max)
            robot = env.env.robots[int(sheep_id)]
            robot.x = float(point[0])
            robot.y = float(point[1])
            robot.theta = float(theta)
            slot = int(sheep_id) - int(env.num_herders)
            if 0 <= slot < env.env.sheep_velocities.shape[0]:
                env.env.sheep_velocities[slot] = 0.0

    env.env.gcm = env.env._get_center_of_mass()
    return int(get_summary(env)["metrics"]["outlier_count"])


def run_rule_episode(
    method_name: str,
    rule_fn_name: str,
    policy: Any,
    case: Dict[str, int],
    args: SimpleNamespace,
    save_video_flag: bool,
) -> EpisodeResult:
    set_seed(case["episode_seed"])
    scale, arena_size, goal_radius = compute_scaled_params_from_args(case["num_sheep"], args)
    env = create_skill_env(case["num_herders"], arena_size=arena_size, max_steps=args.max_steps)
    _ = reset_env_for_case(env, case)
    apply_scaled_env_post_reset(env, arena_size=arena_size, goal_radius=goal_radius)
    apply_sheep_dynamics_overrides(env, args)

    if hasattr(policy, "reset"):
        policy.reset(env)
    if rule_fn_name and hasattr(policy, rule_fn_name):
        fn = getattr(policy, rule_fn_name)
    elif hasattr(policy, "act"):
        fn = lambda e: policy.act(e, [])
    else:
        raise AttributeError(f"policy {type(policy).__name__} has neither rule function '{rule_fn_name}' nor act().")
    steps = 0
    drive_steps = 0
    collect_steps = 0
    switches = 0
    done = False
    info: Dict[str, Any] = {"success": False}
    _, first_mode = fn(env)
    prev_mode = first_mode
    frames: List[np.ndarray] = []
    if save_video_flag:
        frames.append(render_frame(
            env,
            steps,
            method_name,
            first_mode,
            info,
            clean=bool(getattr(args, "clean_video", False)),
            no_covariance_ellipse=bool(getattr(args, "no_covariance_ellipse", False)),
        ))

    while not done and steps < env.max_steps:
        actions, mode = fn(env)
        if mode != prev_mode:
            switches += 1
        prev_mode = mode
        if mode.startswith("drive"):
            drive_steps += 1
        else:
            collect_steps += 1
        _, _, done, info = env.step(actions)
        steps += 1
        if save_video_flag and should_capture_video_frame(args, steps, done):
            frames.append(render_frame(
                env,
                steps,
                method_name,
                mode,
                info,
                clean=bool(getattr(args, "clean_video", False)),
                no_covariance_ellipse=bool(getattr(args, "no_covariance_ellipse", False)),
            ))

    video_path = ""
    if save_video_flag:
        video_path = maybe_make_video_path(args.out_dir, method_name, case, bool(info.get("success", False)))
        save_video(frames, video_path, args.fps)

    return finalize_episode_result(
        method_name=method_name,
        case=case,
        scale=scale,
        arena_size=arena_size,
        goal_radius=goal_radius,
        steps=steps,
        drive_steps=drive_steps,
        collect_steps=collect_steps,
        switches=switches,
        first_mode=first_mode,
        success=bool(info.get("success", False)),
        env=env,
        video_path=video_path,
    )


def run_checkpoint_episode(
    method_name: str,
    policy_obj: Any,
    case: Dict[str, int],
    args: SimpleNamespace,
    save_video_flag: bool,
) -> EpisodeResult:
    set_seed(case["episode_seed"])
    scale, arena_size, goal_radius = compute_scaled_params_from_args(case["num_sheep"], args)
    eval_task = str(getattr(policy_obj, "eval_task", "drive"))
    env = create_skill_env(case["num_herders"], arena_size=arena_size, max_steps=args.max_steps, task=eval_task)
    obs_list = reset_env_for_case(env, case)
    apply_scaled_env_post_reset(env, arena_size=arena_size, goal_radius=goal_radius)
    apply_sheep_dynamics_overrides(env, args)
    policy_obj.reset(env)

    steps = 0
    drive_steps = 0
    collect_steps = 0
    switches = 0
    done = False
    info: Dict[str, Any] = {"success": False}
    dynamic_event_step = -1
    dynamic_injected_outliers = 0
    dynamic_first_collect_latency = -1
    dynamic_recovery_latency = -1
    _, first_mode = policy_obj.act(env, obs_list)
    prev_mode = first_mode
    frames: List[np.ndarray] = []
    if save_video_flag:
        skill_ids, p_collect = get_policy_skill_overlay(policy_obj)
        frames.append(render_frame(
            env,
            steps,
            method_name,
            first_mode,
            info,
            skill_ids=skill_ids,
            p_collect=p_collect,
            clean=bool(getattr(args, "clean_video", False)),
            no_covariance_ellipse=bool(getattr(args, "no_covariance_ellipse", False)),
        ))

    while not done and steps < env.max_steps:
        if dynamic_event_step < 0 and int(getattr(args, "dynamic_split_step", -1)) >= 0 and steps >= int(args.dynamic_split_step):
            dynamic_injected_outliers = inject_dynamic_split_event(env, case, args)
            if dynamic_injected_outliers > 0:
                dynamic_event_step = int(steps)
                obs_list = env._get_observations()
        actions, mode = policy_obj.act(env, obs_list)
        if dynamic_event_step >= 0 and dynamic_first_collect_latency < 0:
            skill_ids, _ = get_policy_skill_overlay(policy_obj)
            any_collect = bool(skill_ids is not None and np.any(skill_ids > 0)) or mode in {"collect", "mixed", "hybrid"}
            if any_collect:
                dynamic_first_collect_latency = int(steps - dynamic_event_step)
        if mode != prev_mode:
            switches += 1
        prev_mode = mode
        if mode == "drive":
            drive_steps += 1
        elif mode == "collect":
            collect_steps += 1
        elif mode == "mixed":
            summary = get_summary(env)
            if int(summary["metrics"]["outlier_count"]) > 0:
                collect_steps += 1
            else:
                drive_steps += 1
        else:
            summary = get_summary(env)
            if int(summary["metrics"]["outlier_count"]) > 0:
                collect_steps += 1
            else:
                drive_steps += 1
        obs_list, _, done, info = env.step(actions)
        steps += 1
        if dynamic_event_step >= 0 and dynamic_recovery_latency < 0:
            if int(get_summary(env)["metrics"]["outlier_count"]) <= 0:
                dynamic_recovery_latency = int(steps - dynamic_event_step)
        if save_video_flag and should_capture_video_frame(args, steps, done):
            skill_ids, p_collect = get_policy_skill_overlay(policy_obj)
            frames.append(render_frame(
                env,
                steps,
                method_name,
                mode,
                info,
                skill_ids=skill_ids,
                p_collect=p_collect,
                clean=bool(getattr(args, "clean_video", False)),
                no_covariance_ellipse=bool(getattr(args, "no_covariance_ellipse", False)),
            ))

    video_path = ""
    if save_video_flag:
        video_path = maybe_make_video_path(args.out_dir, method_name, case, bool(info.get("success", False)))
        save_video(frames, video_path, args.fps)

    result = finalize_episode_result(
        method_name=method_name,
        case=case,
        scale=scale,
        arena_size=arena_size,
        goal_radius=goal_radius,
        steps=steps,
        drive_steps=drive_steps,
        collect_steps=collect_steps,
        switches=switches,
        first_mode=first_mode,
        success=bool(info.get("success", False)),
        env=env,
        video_path=video_path,
    )
    result.dynamic_event_step = dynamic_event_step
    result.dynamic_injected_outliers = dynamic_injected_outliers
    result.dynamic_first_collect_latency = dynamic_first_collect_latency
    result.dynamic_recovery_latency = dynamic_recovery_latency
    return result


def run_hybrid_episode(
    method_name: str,
    policy_obj: ManualHybridPolicy,
    case: Dict[str, int],
    args: SimpleNamespace,
    save_video_flag: bool,
) -> EpisodeResult:
    set_seed(case["episode_seed"])
    scale, arena_size, goal_radius = compute_scaled_params_from_args(case["num_sheep"], args)
    env = create_skill_env(case["num_herders"], arena_size=arena_size, max_steps=args.max_steps)
    obs_list = reset_env_for_case(env, case)
    apply_scaled_env_post_reset(env, arena_size=arena_size, goal_radius=goal_radius)
    apply_sheep_dynamics_overrides(env, args)
    policy_obj.reset(env)

    steps = 0
    drive_steps = 0
    collect_steps = 0
    switches = 0
    done = False
    info: Dict[str, Any] = {"success": False}
    dynamic_event_step = -1
    dynamic_injected_outliers = 0
    dynamic_first_collect_latency = -1
    dynamic_recovery_latency = -1
    _, first_mode = policy_obj.act(env, obs_list)
    prev_mode = first_mode

    frames: List[np.ndarray] = []
    if save_video_flag:
        skill_ids, p_collect = get_policy_skill_overlay(policy_obj)
        frames.append(render_frame(
            env,
            steps,
            method_name,
            first_mode,
            info,
            skill_ids=skill_ids,
            p_collect=p_collect,
            clean=bool(getattr(args, "clean_video", False)),
            no_covariance_ellipse=bool(getattr(args, "no_covariance_ellipse", False)),
        ))

    while not done and steps < env.max_steps:
        if dynamic_event_step < 0 and int(getattr(args, "dynamic_split_step", -1)) >= 0 and steps >= int(args.dynamic_split_step):
            dynamic_injected_outliers = inject_dynamic_split_event(env, case, args)
            if dynamic_injected_outliers > 0:
                dynamic_event_step = int(steps)
                obs_list = env._get_observations()
        actions, mode = policy_obj.act(env, obs_list)
        if dynamic_event_step >= 0 and dynamic_first_collect_latency < 0:
            skill_ids, _ = get_policy_skill_overlay(policy_obj)
            any_collect = bool(skill_ids is not None and np.any(skill_ids > 0)) or mode in {"collect", "mixed", "hybrid"}
            if any_collect:
                dynamic_first_collect_latency = int(steps - dynamic_event_step)
        if mode != prev_mode:
            switches += 1
        prev_mode = mode

        if mode == "drive":
            drive_steps += 1
        else:
            collect_steps += 1

        obs_list, _, done, info = env.step(actions)
        steps += 1
        if dynamic_event_step >= 0 and dynamic_recovery_latency < 0:
            if int(get_summary(env)["metrics"]["outlier_count"]) <= 0:
                dynamic_recovery_latency = int(steps - dynamic_event_step)
        if save_video_flag and should_capture_video_frame(args, steps, done):
            skill_ids, p_collect = get_policy_skill_overlay(policy_obj)
            frames.append(render_frame(
                env,
                steps,
                method_name,
                mode,
                info,
                skill_ids=skill_ids,
                p_collect=p_collect,
                clean=bool(getattr(args, "clean_video", False)),
                no_covariance_ellipse=bool(getattr(args, "no_covariance_ellipse", False)),
            ))

    video_path = ""
    if save_video_flag:
        video_path = maybe_make_video_path(args.out_dir, method_name, case, bool(info.get("success", False)))
        save_video(frames, video_path, args.fps)

    result = finalize_episode_result(
        method_name=method_name,
        case=case,
        scale=scale,
        arena_size=arena_size,
        goal_radius=goal_radius,
        steps=steps,
        drive_steps=drive_steps,
        collect_steps=collect_steps,
        switches=switches,
        first_mode=first_mode,
        success=bool(info.get("success", False)),
        env=env,
        video_path=video_path,
    )
    result.dynamic_event_step = dynamic_event_step
    result.dynamic_injected_outliers = dynamic_injected_outliers
    result.dynamic_first_collect_latency = dynamic_first_collect_latency
    result.dynamic_recovery_latency = dynamic_recovery_latency
    return result

# =========================================================
# Result saving / summaries
# =========================================================
def save_raw_results(df: pd.DataFrame, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(os.path.join(out_dir, "episode_results.csv"), index=False)


def group_summary(df: pd.DataFrame, group_cols: List[str]) -> pd.DataFrame:
    rows = []
    for keys, sub in df.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = {k: v for k, v in zip(group_cols, keys)}
        succ = sub["success"].astype(bool)
        if "success_within_500" in sub.columns:
            success_within_500 = sub["success_within_500"].astype(bool)
        else:
            success_within_500 = succ & (pd.to_numeric(sub["steps"], errors="coerce") <= 500)
        row.update(
            episodes=int(len(sub)),
            success_rate=float(sub["success"].mean()),
            success_within_500_rate=float(success_within_500.mean()),
            avg_steps=float(sub["steps"].mean()),
            avg_steps_success_only=float(sub.loc[succ, "steps"].mean()) if succ.any() else np.nan,
            avg_steps_success_within_500_only=(
                float(sub.loc[success_within_500, "steps"].mean()) if success_within_500.any() else np.nan
            ),
            avg_switches=float(sub["switches"].mean()),
            avg_collect_ratio=float(sub["collect_ratio"].mean()),
            avg_drive_steps=float(sub["drive_steps"].mean()),
            avg_collect_steps=float(sub["collect_steps"].mean()),
            avg_final_goal_dist=float(sub["final_goal_dist"].mean()),
            avg_final_max_radius=float(sub["final_max_radius"].mean()),
            avg_final_outlier_count=float(sub["final_outlier_count"].mean()),
        )
        rows.append(row)
    return pd.DataFrame(rows)


def add_diagnostic_episode_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    success = out["success"].astype(bool)
    steps = pd.to_numeric(out["steps"], errors="coerce")
    out["success_within_500"] = success & (steps <= 500)
    return out


def save_router_vs_outmost_gap(df: pd.DataFrame, out_dir: str) -> None:
    required = {"joint_learned_router_policy", "outmost_push_rule"}
    methods = set(str(x) for x in df["method"].unique().tolist())
    if not required.issubset(methods):
        return
    keys = ["num_herders", "num_sheep", "num_outliers"]
    summary = group_summary(df, ["method"] + keys)
    router = summary[summary["method"] == "joint_learned_router_policy"].copy()
    outmost = summary[summary["method"] == "outmost_push_rule"].copy()
    merged = router.merge(
        outmost[
            keys
            + [
                "episodes",
                "success_rate",
                "success_within_500_rate",
                "avg_steps",
                "avg_steps_success_only",
                "avg_final_outlier_count",
            ]
        ],
        on=keys,
        how="inner",
        suffixes=("_router", "_outmost"),
    )
    if merged.empty:
        return
    merged["success_gap_router_minus_outmost"] = (
        merged["success_rate_router"] - merged["success_rate_outmost"]
    )
    merged["success_within_500_gap_router_minus_outmost"] = (
        merged["success_within_500_rate_router"] - merged["success_within_500_rate_outmost"]
    )
    merged["avg_steps_gap_router_minus_outmost"] = (
        merged["avg_steps_router"] - merged["avg_steps_outmost"]
    )
    merged["avg_steps_success_only_gap_router_minus_outmost"] = (
        merged["avg_steps_success_only_router"] - merged["avg_steps_success_only_outmost"]
    )
    merged["router_loses_success"] = merged["success_gap_router_minus_outmost"] < 0.0
    merged["router_loses_success_within_500"] = (
        merged["success_within_500_gap_router_minus_outmost"] < 0.0
    )
    merged.sort_values(
        ["success_gap_router_minus_outmost", "success_within_500_gap_router_minus_outmost"],
        inplace=True,
    )
    merged.to_csv(os.path.join(out_dir, "router_vs_outmost_gap.csv"), index=False)


def save_classifier_causality_tables(df: pd.DataFrame, out_dir: str) -> None:
    aliases = {
        "joint_learned_router_policy": "full",
        "joint_router_full": "full",
        "joint_router_no_classifier": "no_classifier",
        "joint_router_shuffled_p_collect": "shuffled_p_collect",
        "joint_router_shuffled_latent": "shuffled_latent",
        "joint_router_shuffled_all": "shuffled_all",
        "joint_router_p_collect_only": "p_collect_only",
        "joint_router_latent_only": "latent_only",
        "joint_router_no_classifier_prior": "no_classifier_prior",
    }
    method_names = {str(x) for x in df["method"].unique().tolist()}
    if "joint_learned_router_policy" not in method_names and "joint_router_full" not in method_names:
        return
    recognized = [m for m in method_names if m in aliases]
    if len(recognized) < 2:
        return
    keys = ["num_herders", "num_sheep", "num_outliers"]
    summary = group_summary(df[df["method"].isin(recognized)], ["method"] + keys)
    summary["classifier_profile"] = summary["method"].map(aliases)
    full_name = "joint_learned_router_policy" if "joint_learned_router_policy" in recognized else "joint_router_full"
    full = summary[summary["method"] == full_name].copy()
    rows = []
    for method in recognized:
        if method == full_name:
            continue
        other = summary[summary["method"] == method].copy()
        merged = full.merge(
            other[
                keys
                + [
                    "success_rate",
                    "success_within_500_rate",
                    "avg_steps",
                    "avg_final_outlier_count",
                ]
            ],
            on=keys,
            how="inner",
            suffixes=("_full", "_ablation"),
        )
        if merged.empty:
            continue
        merged.insert(0, "ablation_method", method)
        merged.insert(1, "ablation_profile", aliases[method])
        merged["success_gap_full_minus_ablation"] = (
            merged["success_rate_full"] - merged["success_rate_ablation"]
        )
        merged["success_within_500_gap_full_minus_ablation"] = (
            merged["success_within_500_rate_full"] - merged["success_within_500_rate_ablation"]
        )
        merged["avg_steps_gap_full_minus_ablation"] = (
            merged["avg_steps_full"] - merged["avg_steps_ablation"]
        )
        rows.append(merged)
    if not rows:
        return
    out = pd.concat(rows, ignore_index=True)
    out.sort_values(["ablation_profile", "success_gap_full_minus_ablation"], inplace=True)
    out.to_csv(os.path.join(out_dir, "classifier_causality.csv"), index=False)


def save_aggregate_tables(df: pd.DataFrame, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    group_summary(df, ["method"]).to_csv(os.path.join(out_dir, "overall_summary.csv"), index=False)
    group_summary(df, ["method", "num_sheep"]).to_csv(os.path.join(out_dir, "summary_by_sheep.csv"), index=False)
    group_summary(df, ["method", "num_herders"]).to_csv(os.path.join(out_dir, "summary_by_herders.csv"), index=False)
    group_summary(df, ["method", "num_outliers"]).to_csv(os.path.join(out_dir, "summary_by_outliers.csv"), index=False)
    group_summary(df, ["method", "num_herders", "num_sheep"]).to_csv(os.path.join(out_dir, "summary_by_herders_sheep.csv"), index=False)
    group_summary(df, ["method", "num_herders", "num_sheep", "num_outliers"]).to_csv(os.path.join(out_dir, "summary_by_all_factors.csv"), index=False)

    payload = {
        "methods": sorted(df["method"].unique().tolist()),
        "num_rows": int(len(df)),
        "overall_success_rate_by_method": {
            m: float(df.loc[df["method"] == m, "success"].mean()) for m in sorted(df["method"].unique())
        },
        "overall_success_within_500_rate_by_method": {
            m: float(df.loc[df["method"] == m, "success_within_500"].mean())
            for m in sorted(df["method"].unique())
        } if "success_within_500" in df.columns else {},
    }
    with open(os.path.join(out_dir, "overall_summary.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def save_pairwise_comparison(df: pd.DataFrame, out_dir: str) -> None:
    methods = sorted(df["method"].unique())
    index_cols = ["case_id", "repeat_idx", "episode_seed", "num_herders", "num_sheep", "num_outliers"]
    pivot = df[index_cols + ["method", "success", "steps", "final_goal_dist", "final_outlier_count"]].copy()
    case_groups = {m: pivot[pivot["method"] == m].set_index(index_cols) for m in methods}

    matrix = np.zeros((len(methods), len(methods)), dtype=np.float32)
    for i, mi in enumerate(methods):
        for j, mj in enumerate(methods):
            if i == j:
                matrix[i, j] = 0.5
                continue
            common = case_groups[mi].join(case_groups[mj], how="inner", lsuffix="_i", rsuffix="_j")
            if len(common) == 0:
                matrix[i, j] = np.nan
                continue
            wins = 0.0
            for _, row in common.iterrows():
                si = (float(row["success_i"]), -float(row["final_outlier_count_i"]), -float(row["final_goal_dist_i"]), -float(row["steps_i"]))
                sj = (float(row["success_j"]), -float(row["final_outlier_count_j"]), -float(row["final_goal_dist_j"]), -float(row["steps_j"]))
                if si > sj:
                    wins += 1.0
                elif si == sj:
                    wins += 0.5
            matrix[i, j] = wins / max(len(common), 1)

    pairwise_df = pd.DataFrame(matrix, index=methods, columns=methods)
    pairwise_df.to_csv(os.path.join(out_dir, "pairwise_win_rate.csv"))

    fig, ax = plt.subplots(figsize=(1.5 * len(methods) + 2, 1.2 * len(methods) + 2))
    im = ax.imshow(matrix, vmin=0.0, vmax=1.0)
    ax.set_xticks(np.arange(len(methods)))
    ax.set_yticks(np.arange(len(methods)))
    ax.set_xticklabels(methods, rotation=45, ha="right")
    ax.set_yticklabels(methods)
    ax.set_title("Pairwise Win Rate\n(success > residual outlier > goal dist > fewer steps)")
    for i in range(len(methods)):
        for j in range(len(methods)):
            text = "nan" if np.isnan(matrix[i, j]) else f"{matrix[i, j]:.2f}"
            ax.text(j, i, text, ha="center", va="center", fontsize=9)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "pairwise_win_rate.png"), dpi=300)
    plt.close(fig)


# =========================================================
# Plotting
# =========================================================
def _plot_line(ax: plt.Axes, stats: pd.DataFrame, x_col: str, y_col: str, title: str, xlabel: str, ylabel: str, ylim=None) -> None:
    for method in sorted(stats["method"].unique()):
        sub = stats[stats["method"] == method].sort_values(x_col)
        ax.plot(sub[x_col], sub[y_col], marker="o", linewidth=2.0, markersize=4, label=method)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.grid(True, linestyle="--", alpha=0.25)
    ax.legend(fontsize=8)


def _save_heatmap(data: pd.DataFrame, value_col: str, out_path: str, title: str) -> None:
    if data.empty:
        return
    pivot = data.pivot(index="num_herders", columns="num_sheep", values=value_col).sort_index().sort_index(axis=1)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    im = ax.imshow(pivot.to_numpy(), aspect="auto")
    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_xticklabels(list(pivot.columns))
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_yticklabels(list(pivot.index))
    ax.set_xlabel("Number of Sheep")
    ax.set_ylabel("Number of Herders")
    ax.set_title(title)
    for r in range(pivot.shape[0]):
        for c in range(pivot.shape[1]):
            val = pivot.iat[r, c]
            if np.isfinite(val):
                ax.text(c, r, f"{val:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def save_plots(df: pd.DataFrame, out_dir: str) -> None:
    plot_dir = os.path.join(out_dir, "plots")
    heatmap_dir = os.path.join(plot_dir, "heatmaps")
    os.makedirs(plot_dir, exist_ok=True)
    os.makedirs(heatmap_dir, exist_ok=True)

    stats_sheep = group_summary(df, ["method", "num_sheep"])
    stats_herders = group_summary(df, ["method", "num_herders"])
    stats_outlier = group_summary(df, ["method", "num_sheep", "num_outliers"])

    fig, ax = plt.subplots(figsize=(9, 5))
    _plot_line(ax, stats_sheep, "num_sheep", "success_rate", "Success Rate vs Number of Sheep", "Number of Sheep", "Success Rate", ylim=(-0.05, 1.05))
    fig.tight_layout(); fig.savefig(os.path.join(plot_dir, "success_vs_sheep.png"), dpi=300); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    _plot_line(ax, stats_herders, "num_herders", "success_rate", "Success Rate vs Number of Herders", "Number of Herders", "Success Rate", ylim=(-0.05, 1.05))
    fig.tight_layout(); fig.savefig(os.path.join(plot_dir, "success_vs_herders.png"), dpi=300); plt.close(fig)

    outlier_values = sorted(df["num_outliers"].unique().tolist())
    fig, axes = plt.subplots(1, len(outlier_values), figsize=(8 * len(outlier_values), 5), squeeze=False)
    for idx, n_outliers in enumerate(outlier_values):
        sub = stats_outlier[stats_outlier["num_outliers"] == n_outliers]
        _plot_line(axes[0, idx], sub, "num_sheep", "success_rate", f"Success vs Sheep | outliers={n_outliers}", "Number of Sheep", "Success Rate", ylim=(-0.05, 1.05))
    fig.tight_layout(); fig.savefig(os.path.join(plot_dir, "success_vs_sheep_by_outlier.png"), dpi=300); plt.close(fig)

    fig, axes = plt.subplots(1, len(outlier_values), figsize=(8 * len(outlier_values), 5), squeeze=False)
    for idx, n_outliers in enumerate(outlier_values):
        sub = df[df["num_outliers"] == n_outliers]
        sub_stats = group_summary(sub, ["method", "num_herders"])
        _plot_line(axes[0, idx], sub_stats, "num_herders", "success_rate", f"Success vs Herders | outliers={n_outliers}", "Number of Herders", "Success Rate", ylim=(-0.05, 1.05))
    fig.tight_layout(); fig.savefig(os.path.join(plot_dir, "success_vs_herders_by_outlier.png"), dpi=300); plt.close(fig)

    for metric, fname, ylabel, ylim in [
        ("avg_steps", "steps_vs_sheep.png", "Average Steps", None),
        ("avg_collect_ratio", "collect_ratio_vs_sheep.png", "Collect Ratio", (-0.05, 1.05)),
        ("avg_switches", "switches_vs_sheep.png", "Average Switches", None),
        ("avg_final_goal_dist", "final_goal_dist_vs_sheep.png", "Final Goal Distance", None),
        ("avg_final_max_radius", "final_max_radius_vs_sheep.png", "Final Max Radius", None),
        ("avg_final_outlier_count", "final_outlier_count_vs_sheep.png", "Final Outlier Count", None),
    ]:
        fig, ax = plt.subplots(figsize=(9, 5))
        _plot_line(ax, stats_sheep, "num_sheep", metric, fname.replace("_", " ").replace(".png", "").title(), "Number of Sheep", ylabel, ylim=ylim)
        fig.tight_layout(); fig.savefig(os.path.join(plot_dir, fname), dpi=300); plt.close(fig)

    for method in sorted(df["method"].unique()):
        for outlier in outlier_values:
            sub = group_summary(df[(df["method"] == method) & (df["num_outliers"] == outlier)], ["num_herders", "num_sheep"])
            _save_heatmap(sub, "success_rate", os.path.join(heatmap_dir, f"success_{method}_O{outlier}.png"), f"{method} | success | outliers={outlier}")
            _save_heatmap(sub, "avg_steps", os.path.join(heatmap_dir, f"steps_{method}_O{outlier}.png"), f"{method} | avg steps | outliers={outlier}")


# =========================================================
# Methods / parallel workers
# =========================================================
def build_method_specs(args: argparse.Namespace) -> List[Dict[str, Any]]:
    devices = parse_str_list(args.devices)
    gpu_devices = [d for d in devices if d != "cpu"]
    learned_devices: List[str] = []
    if gpu_devices:
        learned_devices = gpu_devices
    else:
        learned_devices = ["cpu"]

    specs = [
        {
            "name": "strombom_rule",
            "kind": "rule",
            "rule_fn": "strombom",
            "device": "cpu",
        },
        {
            "name": "outmost_push_rule",
            "kind": "rule",
            "rule_fn": "outmost_push",
            "device": "cpu",
        },
        {
            "name": "auletta_local_dynamic_target",
            "kind": "auletta",
            "device": "cpu",
        },
        {
            "name": "pierson_schwager_geometric",
            "kind": "pierson",
            "device": "cpu",
        },
        {
            "name": "adaptive_implicit_control",
            "kind": "adaptive_implicit",
            "device": "cpu",
        },
        {
            "name": "assigned_collect_drive_rule",
            "kind": "rule",
            "rule_fn": "assigned_collect_drive_rule",
            "device": "cpu",
        },
        {
            "name": "two_phase_learned",
            "kind": "two_phase",
            "device": learned_devices[0],
        },
        {
            "name": "drive_only_learned",
            "kind": "drive_only",
            "device": learned_devices[0],
        },
        {
            "name": "collect_only_learned",
            "kind": "collect_only",
            "device": learned_devices[0],
        },
        {
            "name": "single_mixed_policy",
            "kind": "mixed",
            "device": learned_devices[1 % len(learned_devices)],
        },
        {
            "name": "hpg_shepherding_policy",
            "kind": "hpg",
            "device": learned_devices[2 % len(learned_devices)],
        },
        {
            "name": "manual_hybrid_policy",
            "kind": "hybrid",
            "device": learned_devices[3 % len(learned_devices)],
        },
        {
            "name": "classifier_direct_router_policy",
            "kind": "classifier_router",
            "device": learned_devices[4 % len(learned_devices)],
        },
        {
            "name": "classifier_topk_target_policy",
            "kind": "classifier_topk_target",
            "device": learned_devices[5 % len(learned_devices)],
        },
        {
            "name": "router_current_policy",
            "kind": "current_router",
            "device": learned_devices[6 % len(learned_devices)],
        },
        {
            "name": "joint_learned_router_policy",
            "kind": "joint_router",
            "device": learned_devices[7 % len(learned_devices)],
        },
    ]
    method_filter = parse_str_list(getattr(args, "methods", ""))
    if not method_filter:
        return specs

    aliases = {
        "strombom": "strombom_rule",
        "strombom_rule": "strombom_rule",
        "outmost": "outmost_push_rule",
        "outmost_push": "outmost_push_rule",
        "outmost_push_rule": "outmost_push_rule",
        "auletta": "auletta_local_dynamic_target",
        "auletta_p2p": "auletta_local_dynamic_target",
        "auletta_local": "auletta_local_dynamic_target",
        "auletta_local_dynamic_target": "auletta_local_dynamic_target",
        "pierson": "pierson_schwager_geometric",
        "pierson_schwager": "pierson_schwager_geometric",
        "pierson_schwager_geometric": "pierson_schwager_geometric",
        "adaptive": "adaptive_implicit_control",
        "adaptive_implicit": "adaptive_implicit_control",
        "adaptive_implicit_control": "adaptive_implicit_control",
        "assigned": "assigned_collect_drive_rule",
        "assigned_collect_drive_rule": "assigned_collect_drive_rule",
        "two_phase": "two_phase_learned",
        "two_phase_learned": "two_phase_learned",
        "drive_only": "drive_only_learned",
        "drive_only_learned": "drive_only_learned",
        "collect_only": "collect_only_learned",
        "collect_only_learned": "collect_only_learned",
        "mixed": "single_mixed_policy",
        "single_mixed_policy": "single_mixed_policy",
        "hpg": "hpg_shepherding_policy",
        "hpg_shepherding": "hpg_shepherding_policy",
        "hpg_shepherding_policy": "hpg_shepherding_policy",
        "manual": "manual_hybrid_policy",
        "manual_hybrid": "manual_hybrid_policy",
        "manual_hybrid_policy": "manual_hybrid_policy",
        "p_direct": "classifier_direct_router_policy",
        "classifier_direct": "classifier_direct_router_policy",
        "classifier_router": "classifier_direct_router_policy",
        "classifier_direct_router_policy": "classifier_direct_router_policy",
        "classifier_topk": "classifier_topk_target_policy",
        "classifier_target": "classifier_topk_target_policy",
        "classifier_topk_target": "classifier_topk_target_policy",
        "classifier_topk_target_policy": "classifier_topk_target_policy",
        "router": "router_current_policy",
        "current_router": "router_current_policy",
        "router_current": "router_current_policy",
        "router_current_policy": "router_current_policy",
        "joint": "joint_learned_router_policy",
        "joint_router": "joint_learned_router_policy",
        "joint_learned_router": "joint_learned_router_policy",
        "joint_learned_router_policy": "joint_learned_router_policy",
    }
    requested = [aliases.get(name, name) for name in method_filter]
    available = {spec["name"]: spec for spec in specs}
    unknown = [name for name in requested if name not in available]
    if unknown:
        raise ValueError(f"unknown methods: {unknown}. Available: {sorted(available)}")
    return [available[name] for name in requested]


def worker_run_method(method_spec: Dict[str, Any], args_dict: Dict[str, Any], cases: List[Dict[str, int]], queue: mp.Queue) -> None:
    try:
        args = SimpleNamespace(**args_dict)
        method_name = method_spec["name"]
        saved_video_keys: set = set()
        results: List[Dict[str, Any]] = []

        torch.set_num_threads(max(1, int(args.torch_threads)))
        if method_spec["kind"] == "rule":
            policy = RulePolicies(
                collect_threshold=args.collect_threshold,
                behind_distance=args.behind_distance,
                outmost_push_distance=args.outmost_push_distance,
                outmost_distance_weight=args.outmost_distance_weight,
                outmost_switching_penalty=args.outmost_switching_penalty,
                outmost_quantile=args.outmost_quantile,
                outmost_hull_bonus=args.outmost_hull_bonus,
                outmost_mode=args.outmost_mode,
                outmost_sensing_radius=args.outmost_sensing_radius,
                outmost_overlap_radius=args.outmost_overlap_radius,
                outmost_overlap_weight=args.outmost_overlap_weight,
                outmost_steering_weight=args.outmost_steering_weight,
            )
        elif method_spec["kind"] == "auletta":
            policy = AulettaLocalDynamicTargetPolicy(
                target_offset=args.auletta_target_offset,
                target_kp=args.auletta_target_kp,
                tangential_gain=args.auletta_tangential_gain,
                goal_margin=args.auletta_goal_margin,
            )
        elif method_spec["kind"] == "pierson":
            policy = PiersonSchwagerGeometricPolicy(
                kp=args.pierson_kp,
                centroid_gain=args.pierson_centroid_gain,
                base_radius=args.pierson_base_radius,
                radius_gain=args.pierson_radius_gain,
                max_arc=args.pierson_max_arc,
                min_arc=args.pierson_min_arc,
            )
        elif method_spec["kind"] == "adaptive_implicit":
            policy = AdaptiveImplicitControlPolicy(
                theta=args.adaptive_theta,
                k_f=args.adaptive_k_f,
                k_h=args.adaptive_k_h,
                cage_kp=args.adaptive_cage_kp,
                track_kp=args.adaptive_track_kp,
                min_dist=args.adaptive_min_dist,
                cage_margin=args.adaptive_cage_margin,
                cage_release_error=args.adaptive_cage_release_error,
                max_u_dot=args.adaptive_max_u_dot,
                damping=args.adaptive_damping,
                f_tanh_gain=args.adaptive_f_tanh_gain,
                jac_eps=args.adaptive_jac_eps,
            )
        elif method_spec["kind"] == "two_phase":
            policy = TwoPhasePolicy(args.drive_ckpt, args.collect_ckpt, method_spec["device"], args.clear_hold_steps)
        elif method_spec["kind"] == "drive_only":
            policy = DriveOnlyPolicy(
                args.drive_ckpt,
                method_spec["device"],
                mask_outlier_inputs=bool(getattr(args, "mask_drive_outlier_inputs", True)),
            )
        elif method_spec["kind"] == "collect_only":
            policy = CollectOnlyPolicy(
                args.collect_ckpt,
                method_spec["device"],
                target_cage_obs=bool(getattr(args, "collect_only_target_cage_obs", False)),
                target_mode=str(getattr(args, "collect_only_target_mode", "shared_farthest")),
            )
        elif method_spec["kind"] == "mixed":
            policy = SingleMixedPolicy(args.mixed_ckpt, method_spec["device"])
        elif method_spec["kind"] == "hpg":
            policy = HPGShepherdingPolicy(
                hpg_script=args.hpg_script,
                driver_ckpt=args.hpg_driver_ckpt,
                selector_ckpt=args.hpg_selector_ckpt,
                device=method_spec["device"],
                target_hold_steps=args.hpg_target_hold_steps,
                lr=args.hpg_lr,
                driver_entropy_coef=args.hpg_driver_entropy_coef,
                driver_init_log_std=args.hpg_driver_init_log_std,
                selector_entropy_coef=args.hpg_selector_entropy_coef,
                action_mode=args.hpg_action_mode,
            )
        elif method_spec["kind"] == "hybrid":
            policy = ManualHybridPolicy(
                drive_ckpt=args.hybrid_drive_ckpt,
                collect_ckpt=args.hybrid_collect_ckpt,
                drive_device=method_spec["device"],
                collect_device=method_spec["device"],
                no_outlier_mode=args.hybrid_no_outlier_mode,
                release_hold_steps=args.hybrid_release_hold_steps,
            )
        elif method_spec["kind"] == "classifier_router":
            policy = ClassifierDirectRouterPolicy(
                classifier_script=args.router_classifier_script,
                classifier_run_dir=args.router_classifier_run_dir,
                drive_ckpt=args.router_drive_ckpt,
                collect_ckpt=args.router_collect_ckpt,
                device=method_spec["device"],
                collect_device=method_spec["device"],
                p_collect_threshold=args.router_p_collect_threshold,
                max_collect_per_step=args.router_max_collect_per_step,
                force_no_outlier_drive=args.router_force_no_outlier_drive,
            )
        elif method_spec["kind"] == "classifier_topk_target":
            policy = ClassifierTopKTargetRouterPolicy(
                classifier_script=args.router_classifier_script,
                classifier_run_dir=args.router_classifier_run_dir,
                drive_ckpt=args.router_drive_ckpt,
                collect_ckpt=args.router_collect_ckpt,
                device=method_spec["device"],
                role_encoder_kind=args.classifier_topk_role_encoder_kind,
                real_classifier_ckpt=args.real_classifier_ckpt,
                real_classifier_compat_mode=args.classifier_topk_real_classifier_compat_mode,
                real_classifier_latent_dim=args.classifier_topk_real_classifier_latent_dim,
                real_classifier_outlier_visibility_radius=args.classifier_topk_real_classifier_outlier_visibility_radius,
                real_classifier_outlier_visibility_mode=args.classifier_topk_real_classifier_outlier_visibility_mode,
                real_classifier_learned_visibility_ckpt=args.classifier_topk_real_classifier_learned_visibility_ckpt,
                real_classifier_visibility_owner_ablation=args.classifier_topk_real_classifier_visibility_owner_ablation,
                real_classifier_sort_visible_outliers_by_distance=args.classifier_topk_real_classifier_sort_visible_outliers_by_distance,
                budget_mode=args.classifier_topk_budget_mode,
                p_collect_threshold=args.classifier_topk_p_collect_threshold,
                p_collect_logit_scale=args.classifier_topk_p_collect_logit_scale,
                p_collect_bias=args.classifier_topk_p_collect_bias,
                no_classifier_p_collect=args.classifier_topk_no_classifier_p_collect,
                p_collect_margin_threshold=args.classifier_topk_p_collect_margin_threshold,
                classifier_update_period=args.classifier_topk_classifier_update_period,
                role_decode=args.classifier_topk_role_decode,
                pca_decoder_ref_steps=args.classifier_topk_pca_decoder_ref_steps,
                pca_decoder_stride=args.classifier_topk_pca_decoder_stride,
                gate_mode=args.classifier_topk_gate_mode,
                gate_threshold=args.classifier_topk_gate_threshold,
                gate_collect_if=args.classifier_topk_gate_collect_if,
                gate_collect_p=args.classifier_topk_gate_collect_p,
                gate_lock_initial=args.classifier_topk_gate_lock_initial,
                max_collect=args.classifier_topk_max_collect,
                min_drive_herders=args.classifier_topk_min_drive_herders,
                classifier_shuffle=args.classifier_topk_classifier_shuffle,
                classifier_shuffle_start_step=args.classifier_topk_classifier_shuffle_start_step,
                score_mode=args.classifier_topk_score_mode,
                scorer_ckpt=args.classifier_topk_scorer_ckpt,
                gate_scorer_ckpt=args.classifier_topk_gate_scorer_ckpt,
                gate_feature_profile=args.classifier_topk_gate_feature_profile,
                dedup_keep=args.classifier_topk_dedup_keep,
                option_hold_steps=args.classifier_topk_option_hold_steps,
                hold_until_complete=args.classifier_topk_hold_until_complete,
                collect_once_after_complete=args.classifier_topk_collect_once_after_complete,
                collect_once_min_confidence=args.classifier_topk_collect_once_min_confidence,
                collect_complete_dist=args.classifier_topk_collect_complete_dist,
                max_lock_steps=args.classifier_topk_max_lock_steps,
                target_conditioned_collect=args.classifier_topk_target_conditioned_collect,
                mask_drive_outlier_inputs=args.mask_drive_outlier_inputs,
                noinfo_sample_ablation=args.classifier_topk_noinfo_sample_ablation,
            )
        elif method_spec["kind"] == "current_router":
            policy = CurrentPriorRouterPolicy(
                classifier_script=args.router_classifier_script,
                classifier_run_dir=args.router_classifier_run_dir,
                drive_ckpt=args.router_drive_ckpt,
                collect_ckpt=args.router_collect_ckpt,
                device=method_spec["device"],
                collect_bias=args.current_router_collect_bias,
                logit_scale=args.current_router_logit_scale,
                sticky_coef=args.current_router_sticky_coef,
                option_hold_steps=args.current_router_option_hold_steps,
                target_conditioned_collect=args.current_router_target_conditioned_collect,
                force_no_outlier_drive=args.current_router_force_no_outlier_drive,
            )
        elif method_spec["kind"] == "joint_router":
            policy = JointLearnedRouterPolicy(
                joint_router_script=args.joint_router_script,
                joint_router_ckpt=args.joint_router_ckpt,
                classifier_script=args.router_classifier_script,
                classifier_run_dir=args.router_classifier_run_dir,
                drive_ckpt=args.router_drive_ckpt,
                collect_ckpt=args.router_collect_ckpt,
                device=method_spec["device"],
                role_encoder_kind=args.joint_role_encoder_kind,
                real_classifier_ckpt=args.real_classifier_ckpt,
                real_classifier_compat_mode=args.real_classifier_compat_mode,
            )
            policy.apply_overrides(args)
        else:
            raise ValueError(f"unknown method kind: {method_spec['kind']}")

        total = len(cases)
        for idx, case in enumerate(cases, start=1):
            save_video_flag = should_save_video(args, method_name, case, saved_video_keys)
            if method_spec["kind"] in {"rule", "auletta", "pierson", "adaptive_implicit"}:
                result = run_rule_episode(method_name, method_spec.get("rule_fn", ""), policy, case, args, save_video_flag)
            elif method_spec["kind"] in {"hybrid", "two_phase", "classifier_router", "classifier_topk_target", "joint_router", "hpg"}:
                result = run_hybrid_episode(method_name, policy, case, args, save_video_flag)
            else:
                result = run_checkpoint_episode(method_name, policy, case, args, save_video_flag)
            if save_video_flag and result.video_path:
                saved_video_keys.add((method_name, case["num_herders"], case["num_sheep"], case["num_outliers"]))
            results.append(asdict(result))
            if idx % max(1, args.log_every) == 0 or idx == total:
                print(
                    f"[{method_name}] {idx:05d}/{total:05d} | H={result.num_herders} S={result.num_sheep} O={result.num_outliers} "
                    f"success={int(result.success)} steps={result.steps} goal={result.final_goal_dist:.2f} out_res={result.final_outlier_count}",
                    flush=True,
                )
        queue.put({"method": method_name, "rows": results})
    except Exception:
        queue.put({"method": method_spec.get("name", "unknown"), "error": traceback.format_exc()})


def run_all_methods_parallel(method_specs: List[Dict[str, Any]], args: argparse.Namespace, cases: List[Dict[str, int]]) -> pd.DataFrame:
    ctx = mp.get_context("spawn")
    queue: mp.Queue = ctx.Queue()
    procs: List[mp.Process] = []
    args_dict = vars(args).copy()

    for method_spec in method_specs:
        p = ctx.Process(target=worker_run_method, args=(method_spec, args_dict, cases, queue), daemon=False)
        p.start()
        procs.append(p)

    rows: List[Dict[str, Any]] = []
    for _ in range(len(method_specs)):
        msg = queue.get()
        if "error" in msg:
            for p in procs:
                if p.is_alive():
                    p.terminate()
            raise RuntimeError(f"Worker failed for {msg['method']}:\n{msg['error']}")
        rows.extend(msg["rows"])

    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"Worker exitcode != 0: pid={p.pid}, exitcode={p.exitcode}")

    return pd.DataFrame(rows)


def run_all_methods_serial(method_specs: List[Dict[str, Any]], args: argparse.Namespace, cases: List[Dict[str, int]]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for method_spec in method_specs:
        q: Any = mp.get_context("spawn").Queue()
        worker_run_method(method_spec, vars(args).copy(), cases, q)
        msg = q.get()
        if "error" in msg:
            raise RuntimeError(f"Worker failed for {msg['method']}:\n{msg['error']}")
        rows.extend(msg["rows"])
    return pd.DataFrame(rows)


# =========================================================
# Main evaluation
# =========================================================
def evaluate(args: argparse.Namespace) -> pd.DataFrame:
    os.makedirs(args.out_dir, exist_ok=True)
    if str(getattr(args, "case_specs_file", "") or "").strip() and not parse_str_list(args.case_specs):
        with open(args.case_specs_file, "r", encoding="utf-8") as f:
            args.case_specs = f.read().strip()
    if parse_str_list(args.case_specs):
        cases = build_case_specs(
            args.case_specs,
            args.seed,
            outlier_group_size_min=args.outlier_group_size_min,
            outlier_group_size_max=args.outlier_group_size_max,
            values_are_groups=args.outlier_values_are_groups,
        )
        outlier_values = sorted({int(c["num_outliers"]) for c in cases})
    else:
        sheep_values = build_range_values(args.min_sheep, args.max_sheep, args.sheep_step)
        herder_values = build_range_values(args.min_herders, args.max_herders, args.herder_step)
        outlier_values = parse_int_list(args.outlier_values)
        cases = build_eval_cases(
            sheep_values,
            herder_values,
            outlier_values,
            args.repeats_per_setting,
            args.seed,
            outlier_group_size_min=args.outlier_group_size_min,
            outlier_group_size_max=args.outlier_group_size_max,
            values_are_groups=args.outlier_values_are_groups,
        )
        cases = select_eval_cases(cases, args.max_eval_cases)
    method_specs = build_method_specs(args)

    kinds = {m["kind"] for m in method_specs}
    if "two_phase" in kinds:
        args.drive_ckpt = resolve_file_path(args.drive_ckpt, "drive checkpoint")
        args.collect_ckpt = resolve_file_path(args.collect_ckpt, "collect checkpoint")
    if "mixed" in kinds:
        args.mixed_ckpt = resolve_file_path(args.mixed_ckpt, "mixed checkpoint")
    if "hpg" in kinds:
        args.hpg_script = resolve_file_path(args.hpg_script, "HPG script")
        args.hpg_driver_ckpt = resolve_file_path(args.hpg_driver_ckpt, "HPG driver checkpoint")
        args.hpg_selector_ckpt = resolve_file_path(args.hpg_selector_ckpt, "HPG selector checkpoint")
    if "hybrid" in kinds:
        args.hybrid_drive_ckpt = resolve_file_path(args.hybrid_drive_ckpt, "hybrid drive checkpoint")
        args.hybrid_collect_ckpt = resolve_file_path(args.hybrid_collect_ckpt, "hybrid collect checkpoint")
    if kinds.intersection({"classifier_router", "classifier_topk_target", "current_router"}):
        args.router_classifier_script = resolve_file_path(args.router_classifier_script, "router classifier script")
        args.router_classifier_run_dir = resolve_file_path(args.router_classifier_run_dir, "router classifier run dir")
    if kinds.intersection({"classifier_router", "classifier_topk_target", "current_router", "joint_router"}):
        args.router_drive_ckpt = resolve_file_path(args.router_drive_ckpt, "router drive checkpoint")
        args.router_collect_ckpt = resolve_file_path(args.router_collect_ckpt, "router collect checkpoint")
    if any(m["kind"] in {"classifier_topk_target", "joint_router"} for m in method_specs):
        args.real_classifier_ckpt = resolve_file_path(args.real_classifier_ckpt, "real classifier checkpoint")
    if any(m["kind"] == "joint_router" for m in method_specs):
        args.joint_router_script = resolve_file_path(args.joint_router_script, "joint router script")
        args.joint_router_ckpt = resolve_file_path(args.joint_router_ckpt, "joint router checkpoint")

    if args.parallel_methods:
        df = run_all_methods_parallel(method_specs, args, cases)
    else:
        df = run_all_methods_serial(method_specs, args, cases)
    df = add_diagnostic_episode_columns(df)

    save_raw_results(df, args.out_dir)
    save_aggregate_tables(df, args.out_dir)
    save_router_vs_outmost_gap(df, args.out_dir)
    save_classifier_causality_tables(df, args.out_dir)
    save_pairwise_comparison(df, args.out_dir)
    save_plots(df, args.out_dir)

    note_path = os.path.join(args.out_dir, "notes.txt")
    with open(note_path, "w", encoding="utf-8") as f:
        f.write("Methods evaluated:\n")
        for m in method_specs:
            f.write(f"- {m['name']} | kind={m['kind']} | device={m['device']}\n")
        f.write("\nEvaluation cases:\n")
        f.write(f"- methods_filter={args.methods}\n")
        f.write(f"- case_specs={args.case_specs}\n")
        f.write(f"- max_eval_cases={args.max_eval_cases}\n")
        f.write(f"- num_cases={len(cases)}\n")
        f.write("\nScaling:\n")
        f.write(f"- base_sheep={args.base_sheep}\n")
        f.write(f"- base_arena_size={args.base_arena_size}\n")
        f.write(f"- base_goal_radius={args.base_goal_radius}\n")
        f.write(f"- arena_scale_power={args.arena_scale_power}\n")
        f.write(f"- goal_scale_power={args.goal_scale_power}\n")
        f.write(f"- collect_only_target_cage_obs={args.collect_only_target_cage_obs}\n")
        f.write(f"- collect_only_target_mode={args.collect_only_target_mode}\n")
        f.write(f"- goal_radius_extra_per_sheep={args.goal_radius_extra_per_sheep}\n")
        f.write("\nSheep dynamics:\n")
        f.write(f"- sheep_dynamics_profile={args.sheep_dynamics_profile}\n")
        f.write(f"- sheep_dynamics_overrides={args.sheep_dynamics_overrides}\n")
        f.write(f"- resolved_overrides={get_sheep_dynamics_overrides(args)}\n")
        f.write("\nRule policies:\n")
        f.write(f"- collect_threshold={args.collect_threshold}\n")
        f.write(f"- behind_distance={args.behind_distance}\n")
        f.write(f"- outmost_push_distance={args.outmost_push_distance}\n")
        f.write(f"- outmost_distance_weight={args.outmost_distance_weight}\n")
        f.write(f"- outmost_switching_penalty={args.outmost_switching_penalty}\n")
        f.write(f"- outmost_quantile={args.outmost_quantile}\n")
        f.write(f"- outmost_hull_bonus={args.outmost_hull_bonus}\n")
        f.write(f"- outmost_mode={args.outmost_mode}\n")
        f.write(f"- outmost_sensing_radius={args.outmost_sensing_radius}\n")
        f.write(f"- outmost_overlap_radius={args.outmost_overlap_radius}\n")
        f.write(f"- outmost_overlap_weight={args.outmost_overlap_weight}\n")
        f.write(f"- outmost_steering_weight={args.outmost_steering_weight}\n")
        f.write("\nPaper rule baselines:\n")
        f.write(f"- auletta_target_offset={args.auletta_target_offset}\n")
        f.write(f"- auletta_target_kp={args.auletta_target_kp}\n")
        f.write(f"- auletta_tangential_gain={args.auletta_tangential_gain}\n")
        f.write(f"- auletta_goal_margin={args.auletta_goal_margin}\n")
        f.write(f"- pierson_kp={args.pierson_kp}\n")
        f.write(f"- pierson_centroid_gain={args.pierson_centroid_gain}\n")
        f.write(f"- pierson_base_radius={args.pierson_base_radius}\n")
        f.write(f"- pierson_radius_gain={args.pierson_radius_gain}\n")
        f.write(f"- pierson_max_arc={args.pierson_max_arc}\n")
        f.write(f"- pierson_min_arc={args.pierson_min_arc}\n")
        f.write(f"- adaptive_theta={args.adaptive_theta}\n")
        f.write(f"- adaptive_k_f={args.adaptive_k_f}\n")
        f.write(f"- adaptive_k_h={args.adaptive_k_h}\n")
        f.write(f"- adaptive_cage_kp={args.adaptive_cage_kp}\n")
        f.write(f"- adaptive_track_kp={args.adaptive_track_kp}\n")
        f.write(f"- adaptive_min_dist={args.adaptive_min_dist}\n")
        f.write(f"- adaptive_cage_margin={args.adaptive_cage_margin}\n")
        f.write(f"- adaptive_cage_release_error={args.adaptive_cage_release_error}\n")
        f.write(f"- adaptive_max_u_dot={args.adaptive_max_u_dot}\n")
        f.write(f"- adaptive_damping={args.adaptive_damping}\n")
        f.write(f"- adaptive_f_tanh_gain={args.adaptive_f_tanh_gain}\n")
        f.write(f"- adaptive_jac_eps={args.adaptive_jac_eps}\n")
        f.write("\nHybrid policy:\n")
        f.write(f"- hybrid_drive_ckpt={args.hybrid_drive_ckpt}\n")
        f.write(f"- hybrid_collect_ckpt={args.hybrid_collect_ckpt}\n")
        f.write(f"- hybrid_no_outlier_mode={args.hybrid_no_outlier_mode}\n")
        f.write(f"- hybrid_release_hold_steps={args.hybrid_release_hold_steps}\n")
        f.write("\nHPG shepherding policy:\n")
        f.write(f"- hpg_script={args.hpg_script}\n")
        f.write(f"- hpg_driver_ckpt={args.hpg_driver_ckpt}\n")
        f.write(f"- hpg_selector_ckpt={args.hpg_selector_ckpt}\n")
        f.write(f"- hpg_target_hold_steps={args.hpg_target_hold_steps}\n")
        f.write(f"- hpg_action_mode={args.hpg_action_mode}\n")
        f.write(f"- hpg_lr={args.hpg_lr}\n")
        f.write(f"- hpg_driver_entropy_coef={args.hpg_driver_entropy_coef}\n")
        f.write(f"- hpg_driver_init_log_std={args.hpg_driver_init_log_std}\n")
        f.write(f"- hpg_selector_entropy_coef={args.hpg_selector_entropy_coef}\n")
        f.write("\nClassifier direct router policy:\n")
        f.write(f"- router_classifier_script={args.router_classifier_script}\n")
        f.write(f"- router_classifier_run_dir={args.router_classifier_run_dir}\n")
        f.write(f"- router_drive_ckpt={args.router_drive_ckpt}\n")
        f.write(f"- router_collect_ckpt={args.router_collect_ckpt}\n")
        f.write(f"- router_p_collect_threshold={args.router_p_collect_threshold}\n")
        f.write(f"- router_max_collect_per_step={args.router_max_collect_per_step}\n")
        f.write(f"- router_force_no_outlier_drive={args.router_force_no_outlier_drive}\n")
        f.write(f"- mask_drive_outlier_inputs={args.mask_drive_outlier_inputs}\n")
        f.write("\nClassifier top-k target policy:\n")
        f.write(f"- classifier_topk_role_encoder_kind={args.classifier_topk_role_encoder_kind}\n")
        f.write(f"- classifier_topk_real_classifier_compat_mode={args.classifier_topk_real_classifier_compat_mode}\n")
        f.write(f"- classifier_topk_real_classifier_latent_dim={args.classifier_topk_real_classifier_latent_dim}\n")
        f.write(f"- classifier_topk_real_classifier_outlier_visibility_mode={args.classifier_topk_real_classifier_outlier_visibility_mode}\n")
        f.write(f"- classifier_topk_real_classifier_outlier_visibility_radius={args.classifier_topk_real_classifier_outlier_visibility_radius}\n")
        f.write(f"- classifier_topk_real_classifier_learned_visibility_ckpt={args.classifier_topk_real_classifier_learned_visibility_ckpt}\n")
        f.write(f"- classifier_topk_real_classifier_visibility_owner_ablation={args.classifier_topk_real_classifier_visibility_owner_ablation}\n")
        f.write(f"- classifier_topk_real_classifier_sort_visible_outliers_by_distance={args.classifier_topk_real_classifier_sort_visible_outliers_by_distance}\n")
        f.write(f"- classifier_topk_budget_mode={args.classifier_topk_budget_mode}\n")
        f.write(f"- classifier_topk_p_collect_threshold={args.classifier_topk_p_collect_threshold}\n")
        f.write(f"- classifier_topk_p_collect_margin_threshold={args.classifier_topk_p_collect_margin_threshold}\n")
        f.write(f"- classifier_topk_classifier_update_period={args.classifier_topk_classifier_update_period}\n")
        f.write(f"- classifier_topk_role_decode={args.classifier_topk_role_decode}\n")
        f.write(f"- classifier_topk_pca_decoder_ref_steps={args.classifier_topk_pca_decoder_ref_steps}\n")
        f.write(f"- classifier_topk_pca_decoder_stride={args.classifier_topk_pca_decoder_stride}\n")
        f.write(f"- classifier_topk_gate_mode={args.classifier_topk_gate_mode}\n")
        f.write(f"- classifier_topk_gate_threshold={args.classifier_topk_gate_threshold}\n")
        f.write(f"- classifier_topk_gate_collect_if={args.classifier_topk_gate_collect_if}\n")
        f.write(f"- classifier_topk_gate_collect_p={args.classifier_topk_gate_collect_p}\n")
        f.write(f"- classifier_topk_gate_lock_initial={args.classifier_topk_gate_lock_initial}\n")
        f.write(f"- classifier_topk_option_hold_steps={args.classifier_topk_option_hold_steps}\n")
        f.write(f"- classifier_topk_classifier_shuffle={args.classifier_topk_classifier_shuffle}\n")
        f.write(f"- classifier_topk_dedup_keep={args.classifier_topk_dedup_keep}\n")
        f.write(f"- classifier_topk_hold_until_complete={args.classifier_topk_hold_until_complete}\n")
        f.write(f"- classifier_topk_collect_once_after_complete={args.classifier_topk_collect_once_after_complete}\n")
        f.write(f"- classifier_topk_collect_once_min_confidence={args.classifier_topk_collect_once_min_confidence}\n")
        f.write(f"- classifier_topk_collect_complete_dist={args.classifier_topk_collect_complete_dist}\n")
        f.write(f"- classifier_topk_max_lock_steps={args.classifier_topk_max_lock_steps}\n")
        f.write(f"- classifier_topk_target_conditioned_collect={args.classifier_topk_target_conditioned_collect}\n")
        f.write(f"- classifier_topk_noinfo_sample_ablation={args.classifier_topk_noinfo_sample_ablation}\n")
        f.write(f"- classifier_topk_gate_scorer_ckpt={args.classifier_topk_gate_scorer_ckpt}\n")
        f.write(f"- classifier_topk_gate_feature_profile={args.classifier_topk_gate_feature_profile}\n")
        f.write("\nJoint learned router policy:\n")
        f.write(f"- joint_router_script={args.joint_router_script}\n")
        f.write(f"- joint_router_ckpt={args.joint_router_ckpt}\n")
        f.write(f"- joint_role_encoder_kind={args.joint_role_encoder_kind}\n")
        f.write(f"- real_classifier_ckpt={args.real_classifier_ckpt}\n")
        f.write(f"- real_classifier_compat_mode={args.real_classifier_compat_mode}\n")
        f.write(f"- joint_eval_classifier_prior_coef={args.joint_eval_classifier_prior_coef}\n")
        f.write(f"- joint_eval_classifier_confidence_prior_coef={args.joint_eval_classifier_confidence_prior_coef}\n")
        f.write(f"- joint_eval_classifier_confidence_floor={args.joint_eval_classifier_confidence_floor}\n")
        f.write(f"- joint_eval_rule_profile={args.joint_eval_rule_profile}\n")
        f.write(f"- joint_eval_sticky_coef={args.joint_eval_sticky_coef}\n")
        f.write(f"- joint_eval_router_energy_scale={args.joint_eval_router_energy_scale}\n")
        f.write(f"- joint_eval_option_hold_steps={args.joint_eval_option_hold_steps}\n")
        f.write(f"- joint_eval_multi_collect_penalty={args.joint_eval_multi_collect_penalty}\n")
        f.write(f"- joint_eval_all_collect_penalty={args.joint_eval_all_collect_penalty}\n")
        f.write(f"- joint_eval_mixed_collect_bonus={args.joint_eval_mixed_collect_bonus}\n")
        f.write(f"- joint_eval_mixed_collect_min_p_collect={args.joint_eval_mixed_collect_min_p_collect}\n")
        f.write(f"- joint_eval_classifier_prior_logit_scale={args.joint_eval_classifier_prior_logit_scale}\n")
        f.write(f"- joint_eval_classifier_prior_collect_bias={args.joint_eval_classifier_prior_collect_bias}\n")
        f.write(f"- joint_eval_target_conditioned_collect={args.joint_eval_target_conditioned_collect}\n")
        f.write(f"- joint_eval_mpc_router={args.joint_eval_mpc_router}\n")
        f.write(f"- joint_eval_mpc_horizon={args.joint_eval_mpc_horizon}\n")
        f.write(f"- joint_eval_mpc_h1_horizon={args.joint_eval_mpc_h1_horizon}\n")
        f.write(f"- joint_eval_mpc_w_goal={args.joint_eval_mpc_w_goal}\n")
        f.write(f"- joint_eval_mpc_w_outlier={args.joint_eval_mpc_w_outlier}\n")
        f.write(f"- joint_eval_mpc_w_spread={args.joint_eval_mpc_w_spread}\n")
        f.write(f"- joint_eval_mpc_w_in_goal={args.joint_eval_mpc_w_in_goal}\n")
        f.write(f"- joint_eval_mpc_terminal_bonus={args.joint_eval_mpc_terminal_bonus}\n")
        f.write(f"- joint_eval_mpc_switch_cost={args.joint_eval_mpc_switch_cost}\n")
        f.write(f"- joint_eval_mpc_collect_cost={args.joint_eval_mpc_collect_cost}\n")
        f.write(f"- joint_eval_mpc_late_collect_cost={args.joint_eval_mpc_late_collect_cost}\n")
        f.write(f"- joint_eval_mpc_late_goal_bonus={args.joint_eval_mpc_late_goal_bonus}\n")
        f.write(f"- joint_eval_mpc_prior_bonus={args.joint_eval_mpc_prior_bonus}\n")
        f.write(f"- joint_eval_mpc_hard_filters={args.joint_eval_mpc_hard_filters}\n")
        f.write(f"- diagnostic_success_within_500=enabled\n")
        f.write(f"- router_vs_outmost_gap_csv=router_vs_outmost_gap.csv when both methods are present\n")
        f.write(f"- classifier_causality_csv=classifier_causality.csv when matched ablations are present\n")
        f.write("\nVideo policy:\n")
        f.write(f"- save_videos={args.save_videos}\n")
        f.write(f"- save_all_videos={args.save_all_videos}\n")
        f.write(f"- every_sheep={args.video_every_sheep}\n")
        f.write(f"- herders={args.video_herders}\n")
        f.write(f"- outliers={args.video_outliers}\n")
        f.write(f"- video_case_specs={args.video_case_specs}\n")
        f.write(f"- frame_stride={args.video_frame_stride}\n")
    return df


# =========================================================
# CLI
# =========================================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=str, default="evaluation/direct_run")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--devices", type=str, default="cpu")
    parser.add_argument("--parallel_methods", action="store_true")
    parser.add_argument("--torch_threads", type=int, default=4)
    parser.add_argument("--log_every", type=int, default=25)
    parser.add_argument(
        "--methods",
        type=str,
        default="classifier_topk,hpg,outmost,mixed,strombom",
        help="Comma-separated method names or aliases; empty means all methods.",
    )
    parser.add_argument("--case_specs", type=str, default="", help="Comma-separated H-S-O or H-S-O-rep cases; overrides the generated grid.")
    parser.add_argument("--case_specs_file", type=str, default="", help="File containing comma-separated case specs; used when --case_specs is empty.")

    parser.add_argument("--drive_ckpt", type=str, default=DEFAULT_DRIVE_CKPT)
    parser.add_argument("--collect_ckpt", type=str, default=DEFAULT_COLLECT_CKPT)
    parser.add_argument("--collect_only_target_cage_obs", action="store_true", help="For collect_only, feed the collect target in the cage observation before direct actor inference.")
    parser.add_argument("--collect_only_target_mode", type=str, default="shared_farthest", choices=["shared_farthest", "ranked_farthest", "nearest", "nearest_unique"], help="Target-cage assignment mode for collect_only evaluation.")
    parser.add_argument("--mixed_ckpt", type=str, default=DEFAULT_MIXED_CKPT)
    parser.add_argument("--hpg_script", type=str, default=DEFAULT_HPG_SCRIPT)
    parser.add_argument("--hpg_driver_ckpt", type=str, default=DEFAULT_HPG_DRIVER_CKPT)
    parser.add_argument("--hpg_selector_ckpt", type=str, default=DEFAULT_HPG_SELECTOR_CKPT)
    parser.add_argument("--hpg_target_hold_steps", type=int, default=20)
    parser.add_argument("--hpg_action_mode", type=str, default="vector", choices=["vector", "point", "raw"])
    parser.add_argument("--hpg_lr", type=float, default=5e-4)
    parser.add_argument("--hpg_driver_entropy_coef", type=float, default=0.0)
    parser.add_argument("--hpg_driver_init_log_std", type=float, default=-1.0)
    parser.add_argument("--hpg_selector_entropy_coef", type=float, default=0.0)
    parser.add_argument("--hybrid_drive_ckpt", type=str, default=DEFAULT_HYBRID_DRIVE_CKPT)
    parser.add_argument("--hybrid_collect_ckpt", type=str, default=DEFAULT_HYBRID_COLLECT_CKPT)
    parser.add_argument("--hybrid_no_outlier_mode", type=str, default="drive", choices=["drive", "collect"])
    parser.add_argument("--hybrid_release_hold_steps", type=int, default=1)

    # Classifier-direct router baseline. Legacy --router_* names are accepted
    # so learned-router commands can be reused with minimal edits.
    parser.add_argument("--router_classifier_script", type=str, default="herding_role_classifier.py")
    parser.add_argument("--router_classifier_run_dir", type=str, default=".")
    parser.add_argument("--router_drive_ckpt", type=str, default=DEFAULT_HYBRID_DRIVE_CKPT)
    parser.add_argument("--router_collect_ckpt", type=str, default=DEFAULT_HYBRID_COLLECT_CKPT)
    parser.add_argument("--router_p_collect_threshold", type=float, default=0.5)
    parser.add_argument("--router_max_collect_per_step", type=int, default=0, help="0 means no cap; otherwise keep only top-p_collect herders.")
    parser.add_argument("--router_force_no_outlier_drive", action="store_true")
    parser.add_argument(
        "--mask_drive_outlier_inputs",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Zero outlier slots before calling the learned Drive skill in joint Router evaluation.",
    )
    parser.add_argument("--classifier_topk_role_encoder_kind", type=str, default="real_entity", choices=["legacy", "real_entity", "none"])
    parser.add_argument("--classifier_topk_real_classifier_compat_mode", type=str, default="real_full", choices=["zeros", "zero_all", "real_first16", "real_full", "p_repeat"])
    parser.add_argument("--classifier_topk_real_classifier_latent_dim", type=int, default=192)
    parser.add_argument(
        "--classifier_topk_real_classifier_outlier_visibility_radius",
        type=float,
        default=0.0,
        help="If >0, each Herder's real-classifier input only includes outlier groups within this distance of that Herder.",
    )
    parser.add_argument(
        "--classifier_topk_real_classifier_outlier_visibility_mode",
        type=str,
        default="learned_owner",
        choices=["all", "radius", "nearest_owner", "nearest_owner_radius", "learned_owner"],
        help="Outlier visibility for each Herder's classifier input. nearest_owner gives each outlier group only to the nearest Herder.",
    )
    parser.add_argument(
        "--classifier_topk_real_classifier_learned_visibility_ckpt",
        type=str,
        default="models/ours/assignment_head_v2.pt",
    )
    parser.add_argument(
        "--classifier_topk_real_classifier_visibility_owner_ablation",
        type=str,
        default="none",
        choices=["none", "roll", "random"],
    )
    parser.add_argument(
        "--classifier_topk_real_classifier_sort_visible_outliers_by_distance",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Sort visible outlier tokens by distance to this Herder before feeding the real classifier.",
    )
    parser.add_argument(
        "--classifier_topk_budget_mode",
        type=str,
        default="independent_owner_target",
        choices=[
            "groups",
            "threshold",
            "sum_round",
            "independent_dedup",
            "independent_raw",
            "independent_raw_target",
            "independent_sample",
            "independent_sample_target",
            "independent_sample_dedup",
            "independent_owner_target",
            "independent_sample_owner_target",
            "outlier_argmax",
            "outlier_argmax_threshold",
            "outlier_argmax_thresh",
        ],
    )
    parser.add_argument("--classifier_topk_p_collect_threshold", type=float, default=0.5)
    parser.add_argument("--classifier_topk_p_collect_logit_scale", type=float, default=1.0)
    parser.add_argument("--classifier_topk_p_collect_bias", type=float, default=0.0)
    parser.add_argument("--classifier_topk_no_classifier_p_collect", type=float, default=0.0)
    parser.add_argument("--classifier_topk_p_collect_margin_threshold", type=float, default=0.0)
    parser.add_argument("--classifier_topk_classifier_update_period", type=int, default=1)
    parser.add_argument(
        "--classifier_topk_role_decode",
        type=str,
        default="p_collect",
        choices=["p_collect", "latent_pca_centroid", "latent_centroid"],
        help="How direct classifier policies decode Collect/Drive: classifier head argmax or nearest Drive/Collect prototype in classifier latent PCA space.",
    )
    parser.add_argument("--classifier_topk_pca_decoder_ref_steps", type=int, default=180)
    parser.add_argument("--classifier_topk_pca_decoder_stride", type=int, default=2)
    parser.add_argument(
        "--classifier_topk_gate_mode",
        type=str,
        default="none",
        help=(
            "Classifier gate statistic. Built-ins: none, p_min_neutral/p_mean_neutral/p_max_neutral/p_std_neutral, "
            "zstd_<i>_neutral, zmean_<i>_neutral, z_norm_mean_neutral, z_norm_std_neutral."
        ),
    )
    parser.add_argument("--classifier_topk_gate_threshold", type=float, default=0.5)
    parser.add_argument("--classifier_topk_gate_collect_if", type=str, default="below", choices=["below", "above"])
    parser.add_argument("--classifier_topk_gate_collect_p", type=float, default=0.5)
    parser.add_argument("--classifier_topk_gate_lock_initial", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--classifier_topk_max_collect", type=int, default=0, help="0 means no additional cap.")
    parser.add_argument("--classifier_topk_min_drive_herders", type=int, default=0)
    parser.add_argument(
        "--classifier_topk_classifier_shuffle",
        type=str,
        default="none",
        choices=["none", "p_collect", "latent", "all", "state_pool", "zero_all", "zero_p0", "zero_drive"],
    )
    parser.add_argument(
        "--classifier_topk_classifier_shuffle_start_step",
        type=int,
        default=0,
        help="Apply the Classifier-output ablation only from this environment step onward.",
    )
    parser.add_argument("--classifier_topk_score_mode", type=str, default="p_collect", choices=["p_collect", "latent_norm", "latent_probe"])
    parser.add_argument("--classifier_topk_scorer_ckpt", type=str, default="")
    parser.add_argument("--classifier_topk_gate_scorer_ckpt", type=str, default="")
    parser.add_argument("--classifier_topk_gate_feature_profile", type=str, default="full", choices=["full", "classifier_only"])
    parser.add_argument("--classifier_topk_dedup_keep", type=str, default="nearest", choices=["nearest", "classifier_score", "classifier_score_strict"])
    parser.add_argument("--classifier_topk_option_hold_steps", type=int, default=1)
    parser.add_argument("--classifier_topk_hold_until_complete", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--classifier_topk_collect_once_after_complete", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--classifier_topk_collect_once_min_confidence", type=float, default=0.0)
    parser.add_argument("--classifier_topk_collect_complete_dist", type=float, default=1.35)
    parser.add_argument("--classifier_topk_max_lock_steps", type=int, default=200)
    parser.add_argument("--classifier_topk_target_conditioned_collect", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--classifier_topk_noinfo_sample_ablation",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Ablation-only: when classifier p_collect is exactly neutral 0.5 for all herders, sample roles from p=0.5 instead of turning it into a deterministic hand-coded fallback.",
    )
    parser.add_argument("--current_router_collect_bias", type=float, default=-3.0)
    parser.add_argument("--current_router_logit_scale", type=float, default=1.0)
    parser.add_argument("--current_router_sticky_coef", type=float, default=0.08)
    parser.add_argument("--current_router_option_hold_steps", type=int, default=30)
    parser.add_argument("--current_router_target_conditioned_collect", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--current_router_force_no_outlier_drive", action="store_true")
    parser.add_argument("--router_script", type=str, default="", help="Accepted for compatibility; unused by classifier-direct router.")
    parser.add_argument("--router_ckpt", type=str, default="", help="Accepted for compatibility; unused by classifier-direct router.")
    parser.add_argument("--router_drive_script", type=str, default="", help="Accepted for compatibility; unused by classifier-direct router.")
    parser.add_argument("--joint_router_script", type=str, default=DEFAULT_JOINT_ROUTER_SCRIPT)
    parser.add_argument("--joint_router_ckpt", type=str, default=DEFAULT_JOINT_ROUTER_CKPT)
    parser.add_argument("--joint_role_encoder_kind", type=str, default="legacy", choices=["legacy", "real_entity", "none"])
    parser.add_argument("--real_classifier_ckpt", type=str, default=DEFAULT_REAL_CLASSIFIER_CKPT)
    parser.add_argument("--real_classifier_compat_mode", type=str, default="auto", choices=["auto", "zeros", "zero_all", "real_first16", "real_full", "p_repeat"])
    parser.add_argument("--joint_eval_classifier_prior_coef", type=float, default=None)
    parser.add_argument("--joint_eval_classifier_confidence_prior_coef", type=float, default=None)
    parser.add_argument("--joint_eval_classifier_confidence_floor", type=float, default=None)
    parser.add_argument("--joint_eval_classifier_collect_budget_coef", type=float, default=None)
    parser.add_argument("--joint_eval_sticky_coef", type=float, default=None)
    parser.add_argument("--joint_eval_router_energy_scale", type=float, default=None)
    parser.add_argument("--joint_eval_rule_profile", type=str, choices=["", "legacy", "minimal", "pure_attention", "classifier_joint", "diagnostic"], default="")
    parser.add_argument("--joint_eval_router_role_signal", type=str, choices=["", "full", "latent", "p_collect"], default="")
    parser.add_argument(
        "--joint_eval_classifier_shuffle",
        type=str,
        choices=["", "none", "p_collect", "latent", "all", "zero_all", "zero_p0", "zero_drive"],
        default="",
    )
    parser.add_argument("--joint_eval_option_hold_steps", type=int, default=None)
    parser.add_argument("--joint_eval_multi_collect_penalty", type=float, default=None)
    parser.add_argument("--joint_eval_all_collect_penalty", type=float, default=None)
    parser.add_argument("--joint_eval_mixed_collect_bonus", type=float, default=None)
    parser.add_argument("--joint_eval_mixed_collect_min_p_collect", type=float, default=None)
    parser.add_argument("--joint_eval_classifier_prior_logit_scale", type=float, default=None)
    parser.add_argument("--joint_eval_classifier_prior_collect_bias", type=float, default=None)
    parser.add_argument("--joint_eval_adaptive_prior_coef", type=float, default=None)
    parser.add_argument("--joint_eval_adaptive_prior_collect_bias", type=float, default=None)
    parser.add_argument("--joint_eval_adaptive_prior_sheep_threshold", type=int, default=50)
    parser.add_argument("--joint_eval_adaptive_prior_group_threshold", type=int, default=3)
    parser.add_argument("--joint_eval_group_target_branching_prior_coef", type=float, default=None)
    parser.add_argument("--joint_eval_group_target_coverage_bonus", type=float, default=None)
    parser.add_argument("--joint_eval_group_target_no_collect_penalty", type=float, default=None)
    parser.add_argument("--joint_eval_group_target_duplicate_penalty", type=float, default=None)
    parser.add_argument("--joint_eval_group_target_collect_budget_penalty", type=float, default=None)
    parser.add_argument("--joint_eval_target_commitment_switch_coef", type=float, default=None)
    parser.add_argument("--joint_eval_target_commitment_drop_coef", type=float, default=None)
    parser.add_argument("--joint_eval_target_commitment_same_bonus", type=float, default=None)
    parser.add_argument("--joint_eval_collect_target_complete_dist", type=float, default=None)
    parser.add_argument("--joint_eval_collect_target_complete_dist_overrides", type=str, default=None)
    parser.add_argument("--joint_eval_collect_option_extend_steps", type=int, default=None)
    parser.add_argument("--joint_eval_collect_option_extend_h1_steps", type=int, default=None)
    parser.add_argument("--joint_eval_collect_option_extend_h2_steps", type=int, default=None)
    parser.add_argument("--joint_eval_collect_option_extend_h3_steps", type=int, default=None)
    parser.add_argument("--joint_eval_collect_option_max_lock_steps", type=int, default=None)
    parser.add_argument("--joint_eval_collect_option_max_lock_h1_steps", type=int, default=None)
    parser.add_argument("--joint_eval_collect_option_max_lock_h2_steps", type=int, default=None)
    parser.add_argument("--joint_eval_collect_option_max_lock_h3_steps", type=int, default=None)
    parser.add_argument("--joint_eval_target_conditioned_collect", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--joint_eval_mpc_router", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--joint_eval_mpc_horizon", type=int, default=None)
    parser.add_argument("--joint_eval_mpc_h1_horizon", type=int, default=None)
    parser.add_argument("--joint_eval_mpc_w_goal", type=float, default=None)
    parser.add_argument("--joint_eval_mpc_w_outlier", type=float, default=None)
    parser.add_argument("--joint_eval_mpc_w_spread", type=float, default=None)
    parser.add_argument("--joint_eval_mpc_w_in_goal", type=float, default=None)
    parser.add_argument("--joint_eval_mpc_terminal_bonus", type=float, default=None)
    parser.add_argument("--joint_eval_mpc_switch_cost", type=float, default=None)
    parser.add_argument("--joint_eval_mpc_collect_cost", type=float, default=None)
    parser.add_argument("--joint_eval_mpc_late_collect_cost", type=float, default=None)
    parser.add_argument("--joint_eval_mpc_late_goal_bonus", type=float, default=None)
    parser.add_argument("--joint_eval_mpc_outmost_cost", type=float, default=None)
    parser.add_argument("--joint_eval_mpc_outmost_large_bonus", type=float, default=None)
    parser.add_argument("--joint_eval_mpc_outmost_h1_bonus", type=float, default=None)
    parser.add_argument("--joint_eval_mpc_outmost_h2_bonus", type=float, default=None)
    parser.add_argument("--joint_eval_mpc_outmost_h1_large_bonus", type=float, default=None)
    parser.add_argument("--joint_eval_mpc_outmost_h2_large_bonus", type=float, default=None)
    parser.add_argument("--joint_eval_mpc_outmost_h3_large_bonus", type=float, default=None)
    parser.add_argument("--joint_eval_mpc_outmost_outlier_bonus", type=float, default=None)
    parser.add_argument("--joint_eval_mpc_outmost_large_outlier_bonus", type=float, default=None)
    parser.add_argument("--joint_eval_mpc_outmost_large_start", type=float, default=None)
    parser.add_argument("--joint_eval_mpc_outmost_large_span", type=float, default=None)
    parser.add_argument("--joint_eval_mpc_prior_bonus", type=float, default=None)
    parser.add_argument("--joint_eval_mpc_router_bonus", type=float, default=None)
    parser.add_argument("--joint_eval_mpc_no_outlier_collect_cost", type=float, default=None)
    parser.add_argument("--joint_eval_mpc_no_outlier_outmost_cost", type=float, default=None)
    parser.add_argument("--joint_eval_mpc_no_collect_outlier_cost", type=float, default=None)
    parser.add_argument("--joint_eval_mpc_multioutlier_under_collect_cost", type=float, default=None)
    parser.add_argument("--joint_eval_mpc_all_collect_cost", type=float, default=None)
    parser.add_argument("--joint_eval_mpc_multiherder_collect_cost", type=float, default=None)
    parser.add_argument("--joint_eval_mpc_hard_filters", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--joint_eval_mpc_include_outmost_candidate", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--joint_eval_mpc_outmost_candidate_only", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--joint_eval_mpc_target_commitment_mask", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--joint_eval_mpc_target_commitment_allow_drive_drop", action=argparse.BooleanOptionalAction, default=None)

    parser.add_argument("--min_herders", type=int, default=1)
    parser.add_argument("--max_herders", type=int, default=3)
    parser.add_argument("--herder_step", type=int, default=1)
    parser.add_argument("--min_sheep", type=int, default=10)
    parser.add_argument("--max_sheep", type=int, default=50)
    parser.add_argument("--sheep_step", type=int, default=5)
    parser.add_argument("--outlier_values", type=str, default="0,1")
    parser.add_argument("--outlier_values_are_groups", action="store_true")
    parser.add_argument("--outlier_group_size_min", type=int, default=1)
    parser.add_argument("--outlier_group_size_max", type=int, default=5)
    parser.add_argument("--repeats_per_setting", type=int, default=20)
    parser.add_argument("--max_eval_cases", type=int, default=0, help="0 means use every generated case; otherwise use a balanced prefix.")

    parser.add_argument("--max_steps", type=int, default=1000)
    parser.add_argument("--dynamic_split_step", type=int, default=-1, help="Mid-episode split event; negative disables it.")
    parser.add_argument("--dynamic_split_groups", type=int, default=0)
    parser.add_argument("--dynamic_split_group_size", type=int, default=2)
    parser.add_argument("--dynamic_split_distance", type=float, default=4.5)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--clear_hold_steps", type=int, default=1)

    parser.add_argument("--base_sheep", type=int, default=20)
    parser.add_argument("--base_arena_size", type=float, default=15.0)
    parser.add_argument("--base_goal_radius", type=float, default=3.0)
    parser.add_argument("--arena_scale_power", type=float, default=0.5)
    parser.add_argument("--goal_scale_power", type=float, default=0.6)
    parser.add_argument("--goal_radius_extra_per_sheep", type=float, default=0.0)
    parser.add_argument("--sheep_dynamics_profile", type=str, default="current", choices=sorted(SHEEP_DYNAMICS_PROFILES.keys()))
    parser.add_argument("--sheep_dynamics_overrides", type=str, default="", help="Comma-separated HerdingEnv float overrides, e.g. flock_noise_strength_threat=0.04,flock_alert_dist=4.8")

    parser.add_argument("--collect_threshold", type=float, default=1.25)
    parser.add_argument("--behind_distance", type=float, default=1.2)
    parser.add_argument("--outmost_push_distance", type=float, default=0.4)
    parser.add_argument("--outmost_distance_weight", type=float, default=0.36)
    parser.add_argument("--outmost_switching_penalty", type=float, default=0.10)
    parser.add_argument("--outmost_quantile", type=float, default=0.45)
    parser.add_argument("--outmost_hull_bonus", type=float, default=0.0)
    parser.add_argument("--outmost_mode", type=str, default="distributed_local", choices=["centralized_auction", "distributed_local"])
    parser.add_argument("--outmost_sensing_radius", type=float, default=3.0)
    parser.add_argument("--outmost_overlap_radius", type=float, default=3.0)
    parser.add_argument("--outmost_overlap_weight", type=float, default=1.0)
    parser.add_argument("--outmost_steering_weight", type=float, default=3.0)
    parser.add_argument("--auletta_target_offset", type=float, default=0.0)
    parser.add_argument("--auletta_target_kp", type=float, default=1.15)
    parser.add_argument("--auletta_tangential_gain", type=float, default=0.0)
    parser.add_argument("--auletta_goal_margin", type=float, default=0.15)
    parser.add_argument("--pierson_kp", type=float, default=1.15)
    parser.add_argument("--pierson_centroid_gain", type=float, default=0.35)
    parser.add_argument("--pierson_base_radius", type=float, default=1.25)
    parser.add_argument("--pierson_radius_gain", type=float, default=1.15)
    parser.add_argument("--pierson_max_arc", type=float, default=1.35)
    parser.add_argument("--pierson_min_arc", type=float, default=0.25)
    parser.add_argument("--adaptive_theta", type=float, default=1.0)
    parser.add_argument("--adaptive_k_f", type=float, default=0.25)
    parser.add_argument("--adaptive_k_h", type=float, default=50.0)
    parser.add_argument("--adaptive_cage_kp", type=float, default=1.10)
    parser.add_argument("--adaptive_track_kp", type=float, default=1.0)
    parser.add_argument("--adaptive_min_dist", type=float, default=0.45)
    parser.add_argument("--adaptive_cage_margin", type=float, default=1.1)
    parser.add_argument("--adaptive_cage_release_error", type=float, default=0.60)
    parser.add_argument("--adaptive_max_u_dot", type=float, default=0.4)
    parser.add_argument("--adaptive_damping", type=float, default=0.001)
    parser.add_argument("--adaptive_f_tanh_gain", type=float, default=5.0)
    parser.add_argument("--adaptive_jac_eps", type=float, default=1e-4)

    parser.add_argument("--save_videos", action="store_true")
    parser.add_argument("--save_all_videos", action="store_true")
    parser.add_argument("--clean_video", action="store_true")
    parser.add_argument("--no_covariance_ellipse", action="store_true")
    parser.add_argument("--max_videos_per_method", type=int, default=0)
    parser.add_argument("--video_case_specs", type=str, default="", help="Comma-separated H-S-O video cases; numeric eval still uses the full grid.")
    parser.add_argument("--video_every_sheep", type=int, default=10)
    parser.add_argument("--video_herders", type=str, default="1,2,3")
    parser.add_argument("--video_outliers", type=str, default="0,1")
    parser.add_argument("--video_frame_stride", type=int, default=1)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    df = evaluate(args)
    overall = group_summary(df, ["method"]).sort_values("success_rate", ascending=False)
    print("\nOverall summary:")
    for _, row in overall.iterrows():
        print(
            f"  {row['method']}: success={row['success_rate']:.3f}, "
            f"steps={row['avg_steps']:.1f}, goal={row['avg_final_goal_dist']:.2f}, out_res={row['avg_final_outlier_count']:.2f}"
        )
    print(f"\nSaved to: {args.out_dir}")
