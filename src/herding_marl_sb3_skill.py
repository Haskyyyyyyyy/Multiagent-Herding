import argparse
import itertools
import os
import random
import sys
import time
from collections import deque
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cloudpickle
import imageio.v2 as imageio
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse
import numpy as np
import torch
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Normal

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(_THIS_DIR)
sys.path.append(os.path.dirname(_THIS_DIR))
sys.path.append(os.path.dirname(os.path.dirname(_THIS_DIR)))
from herdingenv import HerdingSimEnv

try:
    import wandb
    _HAS_WANDB = hasattr(wandb, "init") and hasattr(wandb, "log")
except Exception:
    _HAS_WANDB = False

MAX_HERDERS_LIMIT = 5
OUTLIER_KMAX = 2
OUTLIER_SLOT_DIM = 4
SCALE_FACTOR = 0.1

DRIVE_LEVELS = [
    {"level": 0, "num_herders": 1, "min_sheep": 1, "max_sheep": 20, "num_outliers": 0},
    {"level": 1, "num_herders": 2, "min_sheep": 10, "max_sheep": 30, "num_outliers": 0},
    {"level": 2, "num_herders": 3, "min_sheep": 20, "max_sheep": 40, "num_outliers": 0},
    {"level": 3, "num_herders": 1, "min_sheep": 30, "max_sheep": 50, "num_outliers": 0},
    {"level": 4, "num_herders": 2, "min_sheep": 30, "max_sheep": 50, "num_outliers": 0},
    {"level": 5, "num_herders": 3, "min_sheep": 30, "max_sheep": 50, "num_outliers": 0},
]


class HerdingSkillEnv:
    OUTLIER_KMAX = OUTLIER_KMAX
    OUTLIER_SLOT_DIM = OUTLIER_SLOT_DIM

    def __init__(
        self,
        task: str = "drive",
        num_herders: int = 1,
        arena_size: float = 15.0,
        max_steps: int = 1000,
        drive_elongation_penalty: float = 0.0,
        drive_spread_reward: Optional[float] = None,
        drive_mean_goal_progress_reward: float = 0.0,
        drive_tail_goal_progress_reward: float = 0.0,
        drive_outside_goal_progress_reward: float = 0.0,
        collect_outlier_approach_weight: Optional[float] = None,
        collect_outlier_recovery_weight: Optional[float] = None,
        collect_intrusion_outer_weight: Optional[float] = None,
        collect_intrusion_inner_weight: Optional[float] = None,
        collect_positioning_reward: float = 0.0,
        collect_positioning_behind_dist: float = 1.4,
        collect_positioning_lateral_weight: float = 0.7,
        reward_profile: str = "counterfactual",
    ):
        self.task = task
        self.arena_size = arena_size
        self.num_herders = num_herders
        self.max_steps = max_steps
        self.env = None

        self.env_config = {
            "arena_length": self.arena_size,
            "arena_width": self.arena_size,
            "num_sheep": 20,
            "robot_distance_between_wheels": 0.2,
            "robot_wheel_radius": 0.1,
            "max_wheel_velocity": 8.0,
            "action_mode": "point",
            "cluster_std": 0.6,
            "min_sheep_count": 20,
            "use_center_of_mass_obs": True,
            "flock_attraction_strength": 0.1,
            "flock_repulsion_strength": 0.06,
        }

        self.w_terminal = 80.0
        self.w_step = -0.1
        self.w_collision = -2.0
        self.w_sheep_in_goal = 5.0
        self.alpha_sheep_push = 80.0
        self.beta_dog_approach = 10.0
        self.w_flock_shape = 0.0
        self.base_w_flock_spread = 80.0
        self.w_flock_spread = 80.0
        self.w_intrusion = -0.1
        self.reference_drive_radius_gain = 0.60
        self.reference_drive_margin = 0.20
        self.reference_near_goal_band = 1.0
        self.reference_lateral_spacing_gain = 0.35
        self.reference_collect_behind_dist = 1.35
        self.reference_collect_fallback_dist = 1.20
        self._reference_drive_slot_prev: Dict[int, int] = {}
        self.drive_mean_goal_progress_reward = float(drive_mean_goal_progress_reward)
        self.drive_tail_goal_progress_reward = float(drive_tail_goal_progress_reward)
        self.drive_outside_goal_progress_reward = float(drive_outside_goal_progress_reward)
        if self.task == "drive":
            self.w_flock_shape = -abs(float(drive_elongation_penalty))
            if drive_spread_reward is not None:
                self.base_w_flock_spread = float(drive_spread_reward)
                self.w_flock_spread = float(drive_spread_reward)

        if self.task == "drive":
            self.beta_approach_core = 10.0
            self.alpha_core_progress = 80.0
            self.alpha_core_compact = 8.0
            self.alpha_outlier_recovery = 120.0
            self.beta_outlier_approach = 4.0
            self.w_intrusion_outer = 0.05
            self.w_intrusion_inner = 0.5
        else:
            self.beta_approach_core = 10.0
            self.alpha_core_progress = 80.0
            self.alpha_core_compact = 25.0
            self.alpha_outlier_recovery = 120.0
            if collect_outlier_recovery_weight is not None:
                self.alpha_outlier_recovery = float(collect_outlier_recovery_weight)
            self.beta_outlier_approach = 10.0
            if collect_outlier_approach_weight is not None:
                self.beta_outlier_approach = float(collect_outlier_approach_weight)
            self.w_intrusion_outer = 0.1
            self.w_intrusion_inner = 1.0
            if collect_intrusion_outer_weight is not None:
                self.w_intrusion_outer = float(collect_intrusion_outer_weight)
            if collect_intrusion_inner_weight is not None:
                self.w_intrusion_inner = float(collect_intrusion_inner_weight)

        self.intrusion_margin = 0.15
        self.collect_positioning_reward = float(collect_positioning_reward)
        self.collect_positioning_behind_dist = float(collect_positioning_behind_dist)
        self.collect_positioning_lateral_weight = float(collect_positioning_lateral_weight)
        self.reward_profile = str(reward_profile or "counterfactual").strip().lower()
        if self.reward_profile not in {"counterfactual", "delta"}:
            raise ValueError(f"Unsupported reward_profile: {reward_profile}")

        self.outlier_nn_threshold = 1.25
        self.outlier_core_absorb_threshold = 1.70
        self.outlier_core_absorb_max_frac = 0.08
        self.outlier_return_threshold = 0.90

        self.success = False
        self.step_count = 0
        self.curriculum_level = 0
        self.prev_in_goal_count = 0
        self.prev_dist_sheep_to_goal = 0.0
        self.prev_mean_sheep_goal_dist = 0.0
        self.prev_tail_sheep_goal_dist = 0.0
        self.prev_outside_goal_excess = 0.0
        self.prev_dist_herders_to_sheep = 0.0
        self.prev_core_centroid = np.zeros(2, dtype=np.float32)
        self.prev_dog_to_core_dists = np.zeros((self.num_herders,), dtype=np.float32)

    def _snapshot_env_state(self) -> Dict[str, Any]:
        robot_state = []
        for r in self.env.robots:
            robot_state.append((r.x, r.y, r.theta, r.prev_velocity.copy()))
        return {
            "robots": robot_state,
            "active_sheep_count": self.env.active_sheep_count,
            "gcm": None if getattr(self.env, "gcm", None) is None else np.copy(self.env.gcm),
            "np_state": np.random.get_state(),
            "py_state": random.getstate(),
        }

    def _restore_env_state(self, state: Dict[str, Any]) -> None:
        for r, snap in zip(self.env.robots, state["robots"]):
            r.x, r.y, r.theta = snap[0], snap[1], snap[2]
            r.prev_velocity = snap[3].copy()
        self.env.active_sheep_count = state["active_sheep_count"]
        self.env.gcm = None if state["gcm"] is None else np.copy(state["gcm"])
        np.random.set_state(state["np_state"])
        random.setstate(state["py_state"])

    def _get_active_sheep_positions(self) -> Tuple[np.ndarray, np.ndarray]:
        active_indices = self.env._get_active_sheep_indices()
        if not active_indices:
            return np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=np.int64)
        sheep_positions = np.array([self.env.robots[idx].get_state()[:2] for idx in active_indices], dtype=np.float32)
        sheep_ids = np.array(active_indices, dtype=np.int64)
        return sheep_positions, sheep_ids

    def _nearest_neighbor_distances(self, positions: np.ndarray) -> np.ndarray:
        n = positions.shape[0]
        if n <= 1:
            return np.zeros(n, dtype=np.float32)
        diff = positions[:, None, :] - positions[None, :, :]
        dist = np.linalg.norm(diff, axis=-1)
        np.fill_diagonal(dist, np.inf)
        return dist.min(axis=1).astype(np.float32)

    def _connected_components(self, positions: np.ndarray, link_threshold: float) -> List[List[int]]:
        n = positions.shape[0]
        if n == 0:
            return []
        diff = positions[:, None, :] - positions[None, :, :]
        dist = np.linalg.norm(diff, axis=-1)
        adj = dist <= float(link_threshold)
        np.fill_diagonal(adj, True)
        visited = np.zeros(n, dtype=bool)
        components: List[List[int]] = []
        for i in range(n):
            if visited[i]:
                continue
            stack = [i]
            visited[i] = True
            comp = []
            while stack:
                u = stack.pop()
                comp.append(u)
                nbrs = np.where(adj[u])[0]
                for v in nbrs:
                    if not visited[v]:
                        visited[v] = True
                        stack.append(int(v))
            components.append(sorted(comp))
        return components

    def _partition_flock(self, sheep_positions: np.ndarray, sheep_ids: np.ndarray) -> Dict[str, Any]:
        n = sheep_positions.shape[0]
        if n == 0:
            return {
                "sheep_positions": sheep_positions,
                "sheep_ids": sheep_ids,
                "core_positions": np.zeros((0, 2), dtype=np.float32),
                "core_ids": np.zeros((0,), dtype=np.int64),
                "outlier_positions": np.zeros((0, 2), dtype=np.float32),
                "outlier_ids": np.zeros((0,), dtype=np.int64),
                "outlier_group_positions": [],
                "outlier_group_ids": [],
                "outlier_group_centroids": np.zeros((0, 2), dtype=np.float32),
                "outlier_group_sizes": np.zeros((0,), dtype=np.float32),
                "core_centroid": np.zeros(2, dtype=np.float32),
                "core_rel": np.zeros((0, 2), dtype=np.float32),
                "core_radii": np.zeros((0,), dtype=np.float32),
                "nn_dists": np.zeros((0,), dtype=np.float32),
            }

        nn_dists = self._nearest_neighbor_distances(sheep_positions)
        components = self._connected_components(sheep_positions, self.outlier_nn_threshold)
        if n <= 2 or len(components) <= 1:
            core_idx = np.arange(n, dtype=np.int64)
            outlier_idx = np.zeros((0,), dtype=np.int64)
            outlier_components = []
        else:
            comp_sizes = np.array([len(c) for c in components], dtype=np.int64)
            largest = int(np.argmax(comp_sizes))
            core_idx = np.array(components[largest], dtype=np.int64)
            outlier_components = [np.array(comp, dtype=np.int64) for k, comp in enumerate(components) if k != largest]
            outlier_idx = np.concatenate(outlier_components, axis=0).astype(np.int64) if outlier_components else np.zeros((0,), dtype=np.int64)
            absorb_threshold = float(getattr(self, "outlier_core_absorb_threshold", self.outlier_nn_threshold))
            absorb_max_size = max(1, int(round(float(getattr(self, "outlier_core_absorb_max_frac", 0.08)) * float(n))))
            if outlier_components and absorb_threshold > float(self.outlier_nn_threshold):
                core_list = sorted(int(i) for i in core_idx.tolist())
                changed = True
                while changed:
                    changed = False
                    core_pos_now = sheep_positions[np.asarray(core_list, dtype=np.int64)]
                    kept_components = []
                    for comp in outlier_components:
                        if comp.size <= absorb_max_size:
                            comp_pos = sheep_positions[comp]
                            min_dist = float(np.min(np.linalg.norm(comp_pos[:, None, :] - core_pos_now[None, :, :], axis=-1)))
                            if min_dist <= absorb_threshold:
                                core_list.extend(int(i) for i in comp.tolist())
                                core_list = sorted(set(core_list))
                                changed = True
                                continue
                        kept_components.append(comp)
                    outlier_components = kept_components
                core_idx = np.asarray(core_list, dtype=np.int64)
                outlier_idx = np.concatenate(outlier_components, axis=0).astype(np.int64) if outlier_components else np.zeros((0,), dtype=np.int64)

        core_positions = sheep_positions[core_idx]
        core_ids = sheep_ids[core_idx]
        outlier_positions = sheep_positions[outlier_idx] if outlier_idx.size > 0 else np.zeros((0, 2), dtype=np.float32)
        outlier_ids = sheep_ids[outlier_idx] if outlier_idx.size > 0 else np.zeros((0,), dtype=np.int64)

        if core_positions.shape[0] > 0:
            core_centroid = core_positions.mean(axis=0).astype(np.float32)
            core_rel = (core_positions - core_centroid[None, :]).astype(np.float32)
            core_radii = np.linalg.norm(core_rel, axis=1).astype(np.float32)
        else:
            core_centroid = np.zeros(2, dtype=np.float32)
            core_rel = np.zeros((0, 2), dtype=np.float32)
            core_radii = np.zeros((0,), dtype=np.float32)

        if outlier_positions.shape[0] > 0:
            outlier_core_dists = np.linalg.norm(outlier_positions - core_centroid[None, :], axis=1)
            order = np.argsort(-outlier_core_dists)
            outlier_positions = outlier_positions[order]
            outlier_ids = outlier_ids[order]

        outlier_group_centroids = []
        outlier_group_sizes = []
        outlier_group_positions = []
        outlier_group_ids = []
        for comp in outlier_components:
            if comp.size == 0:
                continue
            comp_pos = sheep_positions[comp]
            comp_ids = sheep_ids[comp]
            outlier_group_positions.append(comp_pos.astype(np.float32))
            outlier_group_ids.append(comp_ids.astype(np.int64))
            outlier_group_centroids.append(comp_pos.mean(axis=0).astype(np.float32))
            outlier_group_sizes.append(float(comp_pos.shape[0]))

        if outlier_group_centroids:
            outlier_group_centroids = np.stack(outlier_group_centroids, axis=0).astype(np.float32)
            outlier_group_sizes = np.asarray(outlier_group_sizes, dtype=np.float32)
            group_dists = np.linalg.norm(outlier_group_centroids - core_centroid[None, :], axis=1)
            order = np.argsort(-group_dists)
            outlier_group_centroids = outlier_group_centroids[order]
            outlier_group_sizes = outlier_group_sizes[order]
            outlier_group_positions = [outlier_group_positions[int(i)] for i in order.tolist()]
            outlier_group_ids = [outlier_group_ids[int(i)] for i in order.tolist()]
        else:
            outlier_group_centroids = np.zeros((0, 2), dtype=np.float32)
            outlier_group_sizes = np.zeros((0,), dtype=np.float32)
            outlier_group_positions = []
            outlier_group_ids = []

        return {
            "sheep_positions": sheep_positions.astype(np.float32),
            "sheep_ids": sheep_ids.astype(np.int64),
            "core_positions": core_positions.astype(np.float32),
            "core_ids": core_ids.astype(np.int64),
            "outlier_positions": outlier_positions.astype(np.float32),
            "outlier_ids": outlier_ids.astype(np.int64),
            "outlier_group_positions": outlier_group_positions,
            "outlier_group_ids": outlier_group_ids,
            "outlier_group_centroids": outlier_group_centroids.astype(np.float32),
            "outlier_group_sizes": outlier_group_sizes.astype(np.float32),
            "core_centroid": core_centroid.astype(np.float32),
            "core_rel": core_rel.astype(np.float32),
            "core_radii": core_radii.astype(np.float32),
            "nn_dists": nn_dists.astype(np.float32),
        }

    def _outlier_slots(self, part: Dict[str, Any], arena_length: float, arena_width: float, diag: float) -> Tuple[np.ndarray, np.ndarray]:
        slots = np.zeros((self.OUTLIER_KMAX, self.OUTLIER_SLOT_DIM), dtype=np.float32)
        mask = np.zeros((self.OUTLIER_KMAX,), dtype=np.float32)
        core_centroid = part["core_centroid"]
        group_centroids = part.get("outlier_group_centroids", np.zeros((0, 2), dtype=np.float32))
        group_sizes = part.get("outlier_group_sizes", np.zeros((0,), dtype=np.float32))
        if group_centroids.shape[0] > 0:
            for i in range(min(self.OUTLIER_KMAX, group_centroids.shape[0])):
                p = group_centroids[i]
                group_size = float(group_sizes[i]) if i < group_sizes.shape[0] else 1.0
                dist_to_core = float(np.linalg.norm(p - core_centroid))
                slots[i] = np.array([
                    np.clip((p[0] - core_centroid[0]) / arena_length, -1.0, 1.0),
                    np.clip((p[1] - core_centroid[1]) / arena_width, -1.0, 1.0),
                    np.clip(dist_to_core / diag, 0.0, 1.0) * 2.0 - 1.0,
                    np.clip(group_size / 5.0, 0.0, 1.0) * 2.0 - 1.0,
                ], dtype=np.float32)
                mask[i] = 1.0
            return slots, mask

        out_pos = part["outlier_positions"]
        out_ids = part["outlier_ids"]
        sheep_ids = part["sheep_ids"]
        nn_dists = part["nn_dists"]
        for i in range(min(self.OUTLIER_KMAX, out_pos.shape[0])):
            p = out_pos[i]
            oid = out_ids[i]
            idx = int(np.where(sheep_ids == oid)[0][0]) if sheep_ids.size > 0 else 0
            dist_to_core = float(np.linalg.norm(p - core_centroid))
            sev = float(nn_dists[idx]) if idx < len(nn_dists) else dist_to_core
            slots[i] = np.array([
                np.clip((p[0] - core_centroid[0]) / arena_length, -1.0, 1.0),
                np.clip((p[1] - core_centroid[1]) / arena_width, -1.0, 1.0),
                np.clip(dist_to_core / diag, 0.0, 1.0) * 2.0 - 1.0,
                np.clip(sev / diag, 0.0, 1.0) * 2.0 - 1.0,
            ], dtype=np.float32)
            mask[i] = 1.0
        return slots, mask

    def _core_metrics(self, part: Dict[str, Any], goal: np.ndarray) -> Dict[str, Any]:
        core_positions = part["core_positions"]
        core_centroid = part["core_centroid"]
        core_radii = part["core_radii"]

        if core_positions.shape[0] >= 2:
            cov = np.cov((core_positions - core_centroid[None, :]).T, bias=True)
            cov_xx = float(cov[0, 0])
            cov_xy = float(cov[0, 1])
            cov_yy = float(cov[1, 1])
        else:
            cov_xx = cov_xy = cov_yy = 0.0

        mean_radius = float(core_radii.mean()) if core_radii.size > 0 else 0.0
        std_radius = float(core_radii.std()) if core_radii.size > 0 else 0.0
        max_radius = float(core_radii.max()) if core_radii.size > 0 else 0.0
        goal_dist = float(np.linalg.norm(core_centroid - goal))

        outlier_positions = part["outlier_positions"]
        if outlier_positions.shape[0] > 0:
            outlier_core_dists = np.linalg.norm(outlier_positions - core_centroid[None, :], axis=1)
            outlier_metric = float(outlier_core_dists.mean())
            outlier_count = int(outlier_positions.shape[0])
        else:
            outlier_metric = 0.0
            outlier_count = 0
        outlier_group_count = int(np.asarray(part.get("outlier_group_sizes", np.zeros((0,), dtype=np.float32))).shape[0])

        return {
            "core_centroid": core_centroid.astype(np.float32),
            "cov_xx": cov_xx,
            "cov_xy": cov_xy,
            "cov_yy": cov_yy,
            "mean_radius": mean_radius,
            "std_radius": std_radius,
            "max_radius": max_radius,
            "goal_dist": goal_dist,
            "outlier_metric": outlier_metric,
            "outlier_count": outlier_count,
            "outlier_group_count": outlier_group_count,
        }

    def _core_intrusion_penalty(self, dog_pos: np.ndarray, core_centroid: np.ndarray, core_max_radius: float) -> float:
        if core_max_radius <= 1e-6:
            return 0.0
        intrusion_radius = core_max_radius + self.intrusion_margin
        dist = float(np.linalg.norm(dog_pos - core_centroid))
        if dist >= intrusion_radius:
            return 0.0
        depth = intrusion_radius - dist
        if depth <= self.intrusion_margin:
            return -self.w_intrusion_outer * depth
        outer = -self.w_intrusion_outer * self.intrusion_margin
        inner = -self.w_intrusion_inner * ((depth - self.intrusion_margin) ** 2)
        return outer + inner


    def _remove_herder_for_counterfactual(self, herder_idx: int) -> None:
        r = self.env.robots[herder_idx]
        r.x = 1e6
        r.y = 1e6
        r.theta = 0.0
        r.prev_velocity[:] = 0.0

    def _tracked_outlier_metric(self, summary: Dict[str, Any], tracked_ids: np.ndarray) -> float:
        tracked_ids = np.asarray(tracked_ids, dtype=np.int64)
        if tracked_ids.size == 0:
            return 0.0
        part = summary["partition"]
        core_centroid = summary["metrics"]["core_centroid"]
        sheep_ids = part["sheep_ids"]
        sheep_positions = part["sheep_positions"]
        id_to_pos = {int(i): sheep_positions[idx] for idx, i in enumerate(sheep_ids.tolist())}
        dists = []
        for oid in tracked_ids.tolist():
            if int(oid) in id_to_pos:
                dists.append(float(np.linalg.norm(id_to_pos[int(oid)] - core_centroid)))
        return float(np.mean(dists)) if dists else 0.0

    def _tracked_outlier_recovered_count(self, summary: Dict[str, Any], tracked_ids: np.ndarray) -> int:
        tracked_ids = np.asarray(tracked_ids, dtype=np.int64)
        if tracked_ids.size == 0:
            return 0
        part = summary["partition"]
        core_centroid = summary["metrics"]["core_centroid"]
        sheep_ids = part["sheep_ids"]
        sheep_positions = part["sheep_positions"]
        id_to_pos = {int(i): sheep_positions[idx] for idx, i in enumerate(sheep_ids.tolist())}
        recovered = 0
        for oid in tracked_ids.tolist():
            if int(oid) in id_to_pos:
                d = float(np.linalg.norm(id_to_pos[int(oid)] - core_centroid))
                if d <= self.outlier_return_threshold:
                    recovered += 1
        return recovered

    def _tracked_dog_to_outlier_metric(self, summary: Dict[str, Any], tracked_ids: np.ndarray, dog_pos: np.ndarray) -> float:
        tracked_ids = np.asarray(tracked_ids, dtype=np.int64)
        if tracked_ids.size == 0:
            return 0.0
        part = summary["partition"]
        sheep_ids = part["sheep_ids"]
        sheep_positions = part["sheep_positions"]
        id_to_pos = {int(i): sheep_positions[idx] for idx, i in enumerate(sheep_ids.tolist())}
        dists = []
        for oid in tracked_ids.tolist():
            if int(oid) in id_to_pos:
                dists.append(float(np.linalg.norm(id_to_pos[int(oid)] - dog_pos)))
        return float(np.mean(dists)) if dists else 0.0

    def _collect_position_score(self, summary: Dict[str, Any], tracked_ids: np.ndarray, dog_pos: np.ndarray) -> float:
        tracked_ids = np.asarray(tracked_ids, dtype=np.int64)
        if tracked_ids.size == 0:
            return 0.0
        part = summary["partition"]
        sheep_ids = part["sheep_ids"]
        sheep_positions = part["sheep_positions"]
        id_to_pos = {int(i): sheep_positions[idx] for idx, i in enumerate(sheep_ids.tolist())}
        pts = [id_to_pos[int(oid)] for oid in tracked_ids.tolist() if int(oid) in id_to_pos]
        if not pts:
            return 0.0
        outlier_centroid = np.mean(np.asarray(pts, dtype=np.float32), axis=0)
        core_centroid = summary["metrics"]["core_centroid"]
        radial = outlier_centroid - core_centroid
        radial_norm = float(np.linalg.norm(radial))
        if radial_norm <= 1e-6:
            return 0.0
        radial_dir = radial / radial_norm
        rel = dog_pos - outlier_centroid
        along = float(np.dot(rel, radial_dir))
        lateral = float(np.linalg.norm(rel - along * radial_dir))
        behind_error = abs(along - self.collect_positioning_behind_dist)
        lateral_error = self.collect_positioning_lateral_weight * lateral
        return -(behind_error + lateral_error)

    def _get_state_summary(self) -> Dict[str, Any]:
        goal = np.array(self.env.goal_point, dtype=np.float32)
        sheep_positions, sheep_ids = self._get_active_sheep_positions()
        part = self._partition_flock(sheep_positions, sheep_ids)
        metrics = self._core_metrics(part, goal)
        dog_positions = np.array([self.env.robots[i].get_state()[:2] for i in range(self.num_herders)], dtype=np.float32)
        return {
            "goal": goal,
            "partition": part,
            "metrics": metrics,
            "dog_positions": dog_positions,
        }

    def reset(
        self,
        num_herders: int = None,
        num_sheep: int = None,
        arena_size: float = None,
        goal_radius: float = None,
        cluster_std: float = None,
        curriculum_level: int = None,
        num_outliers: int = None,
        num_outlier_groups: Optional[int] = None,
        outlier_group_sizes: Optional[Sequence[int]] = None,
        outlier_group_size_min: int = 1,
        outlier_group_size_max: int = 8,
    ):
        self.step_count = 0
        self.success = False
        self.prev_in_goal_count = 0
        if curriculum_level is not None:
            self.curriculum_level = int(curriculum_level)
        self.w_flock_spread = self.base_w_flock_spread
        if cluster_std is not None:
            desired_cluster_std = float(cluster_std)
        else:
            desired_cluster_std = 0.4 if self.task == "drive" and self.curriculum_level == 0 else 0.6

        recreate = False
        if self.env is None:
            recreate = True
        elif num_herders is not None and num_herders != self.num_herders:
            recreate = True
        elif num_sheep is not None and num_sheep != self.env_config["num_sheep"]:
            recreate = True
        elif arena_size is not None and abs(float(arena_size) - float(self.env_config["arena_length"])) > 1e-6:
            recreate = True
        elif abs(float(desired_cluster_std) - float(self.env_config["cluster_std"])) > 1e-6:
            recreate = True

        self.env_config["cluster_std"] = float(desired_cluster_std)

        if recreate:
            if num_herders is not None:
                self.num_herders = num_herders
            if num_sheep is not None:
                self.env_config["num_sheep"] = num_sheep
                self.env_config["min_sheep_count"] = num_sheep
            if arena_size is not None:
                self.arena_size = float(arena_size)
                self.env_config["arena_length"] = float(arena_size)
                self.env_config["arena_width"] = float(arena_size)
            self.env = HerdingSimEnv(
                arena_length=self.env_config["arena_length"],
                arena_width=self.env_config["arena_width"],
                num_sheep=self.env_config["num_sheep"],
                num_sheepdogs=self.num_herders,
                robot_distance_between_wheels=self.env_config["robot_distance_between_wheels"],
                robot_wheel_radius=self.env_config["robot_wheel_radius"],
                max_wheel_velocity=self.env_config["max_wheel_velocity"],
                action_mode=self.env_config["action_mode"],
                cluster_std=self.env_config["cluster_std"],
                min_sheep_count=self.env_config["min_sheep_count"],
                use_center_of_mass_obs=self.env_config["use_center_of_mass_obs"],
                flock_attraction_strength=self.env_config["flock_attraction_strength"],
                flock_repulsion_strength=self.env_config["flock_repulsion_strength"],
            )
        if goal_radius is not None and self.env is not None:
            self.env.goal_tolreance = float(goal_radius)

        options = {"num_outliers": int(num_outliers or 0)}
        if num_outlier_groups is not None:
            options["num_outlier_groups"] = int(num_outlier_groups or 0)
            options["outlier_group_size_min"] = int(outlier_group_size_min)
            options["outlier_group_size_max"] = int(outlier_group_size_max)
        if outlier_group_sizes is not None:
            options["outlier_group_sizes"] = [int(x) for x in outlier_group_sizes]
        max_retry = 8 if self.task == "collect" else 1
        summary = None
        for _ in range(max_retry):
            try:
                _ = self.env.reset(options=options)
            except TypeError:
                _ = self.env.reset()
            summary = self._get_state_summary()
            has_outlier = summary["metrics"]["outlier_count"] > 0
            if self.task == "drive" or has_outlier:
                break

        if summary is None:
            summary = self._get_state_summary()

        self.prev_core_centroid = summary["metrics"]["core_centroid"].copy()
        dog_positions = summary["dog_positions"]
        self.prev_dog_to_core_dists = np.linalg.norm(dog_positions - self.prev_core_centroid[None, :], axis=1).astype(np.float32)
        gcm = self.env.gcm if self.env.gcm is not None else np.zeros(2, dtype=np.float32)
        goal = np.array(self.env.goal_point, dtype=np.float32)
        self.prev_dist_sheep_to_goal = float(np.linalg.norm(gcm - goal))
        sheep_positions = np.asarray(summary["partition"].get("sheep_positions", np.zeros((0, 2), dtype=np.float32)), dtype=np.float32)
        if sheep_positions.shape[0] > 0:
            sheep_goal_dists = np.linalg.norm(sheep_positions - goal[None, :], axis=1)
            self.prev_mean_sheep_goal_dist = float(np.mean(sheep_goal_dists))
            self.prev_tail_sheep_goal_dist = float(np.max(sheep_goal_dists))
            tolerance = float(self.env.goal_tolreance)
            self.prev_outside_goal_excess = float(np.mean(np.maximum(sheep_goal_dists - tolerance, 0.0)))
        else:
            self.prev_mean_sheep_goal_dist = self.prev_dist_sheep_to_goal
            self.prev_tail_sheep_goal_dist = self.prev_dist_sheep_to_goal
            self.prev_outside_goal_excess = max(self.prev_dist_sheep_to_goal - float(self.env.goal_tolreance), 0.0)
        self.prev_dist_herders_to_sheep = float(np.sum(np.linalg.norm(dog_positions - gcm[None, :], axis=1)))
        return self._get_observations()

    def _step_drive(self, actions: np.ndarray):
        flat_actions = actions.flatten().astype(np.float32)
        base_state = self._snapshot_env_state()
        goal = np.array(self.env.goal_point, dtype=np.float32)
        pre_summary = self._get_state_summary()
        pre_metrics = pre_summary["metrics"]
        pre_dist_sheep_to_goal = float(pre_metrics["goal_dist"])
        pre_feats = self.env._collect_flock_features()
        if len(pre_feats) >= 9:
            pre_spread_max = float(np.sqrt(pre_feats[7] ** 2 + pre_feats[8] ** 2))
        else:
            pre_spread_max = float(pre_feats[3] * 2.0)

        cf_dist = pre_dist_sheep_to_goal
        cf_spread_max = pre_spread_max
        if self.reward_profile == "counterfactual":
            self._restore_env_state(base_state)
            for i in range(self.num_herders):
                self._remove_herder_for_counterfactual(i)
            cf_actions = np.zeros_like(flat_actions)
            self.env.step(cf_actions)
            cf_gcm = self.env.gcm if self.env.gcm is not None else np.zeros(2, dtype=np.float32)
            cf_dist = float(np.linalg.norm(cf_gcm - goal))
            cf_feats = self.env._collect_flock_features()
            if len(cf_feats) >= 9:
                cf_spread_max = float(np.sqrt(cf_feats[7] ** 2 + cf_feats[8] ** 2))
            else:
                cf_spread_max = float(cf_feats[3] * 2.0)

        self._restore_env_state(base_state)
        self.env.step(flat_actions)
        self.step_count += 1

        gcm = self.env.gcm if self.env.gcm is not None else np.zeros(2, dtype=np.float32)
        dog_positions = np.array([self.env.robots[i].get_state()[:2] for i in range(self.num_herders)], dtype=np.float32)
        tolerance = self.env.goal_tolreance

        in_goal_count = 0
        active_sheep_indices = self.env._get_active_sheep_indices()
        for idx in active_sheep_indices:
            pos = self.env.robots[idx].get_state()[:2]
            if np.linalg.norm(pos - goal) <= tolerance:
                in_goal_count += 1
        total_sheep = len(active_sheep_indices)
        flock_in_goal = (in_goal_count == total_sheep) and (total_sheep > 0)

        dist_sheep_to_goal = float(np.linalg.norm(gcm - goal))
        if total_sheep > 0:
            active_sheep_positions = np.asarray(
                [self.env.robots[idx].get_state()[:2] for idx in active_sheep_indices],
                dtype=np.float32,
            )
            sheep_goal_dists = np.linalg.norm(active_sheep_positions - goal[None, :], axis=1)
            mean_sheep_goal_dist = float(np.mean(sheep_goal_dists))
            tail_sheep_goal_dist = float(np.max(sheep_goal_dists))
            outside_goal_excess = float(np.mean(np.maximum(sheep_goal_dists - float(tolerance), 0.0)))
        else:
            mean_sheep_goal_dist = dist_sheep_to_goal
            tail_sheep_goal_dist = dist_sheep_to_goal
            outside_goal_excess = max(dist_sheep_to_goal - float(tolerance), 0.0)
        dist_herders_to_sheep = float(np.sum(np.linalg.norm(dog_positions - gcm[None, :], axis=1)))

        done = False
        terminal_reward = 0.0
        coll_reward = 0.0
        step_reward = self.w_step
        push_reward = 0.0
        approach_reward = 0.0
        sheep_in_goal_reward = 0.0
        mean_goal_progress_reward = 0.0
        tail_goal_progress_reward = 0.0
        outside_goal_progress_reward = 0.0
        intrusion_penalty = 0.0
        shape_penalty = 0.0
        spread_penalty = 0.0

        if flock_in_goal:
            if not self.success:
                terminal_reward = self.w_terminal
                self.success = True
            done = True
        elif self.step_count >= self.max_steps:
            done = True

        coll_count = 0
        for i in range(self.num_herders):
            for j in range(i + 1, self.num_herders):
                if np.linalg.norm(dog_positions[i] - dog_positions[j]) < 0.5:
                    coll_count += 1
        coll_reward = coll_count * self.w_collision

        if not done:
            flock_features = self.env._collect_flock_features()
            if len(flock_features) >= 9:
                fx, fy = flock_features[7], flock_features[8]
                max_radius = float(np.sqrt(fx * fx + fy * fy))
            else:
                max_radius = float(flock_features[3] * 2.0)

            if self.reward_profile == "counterfactual":
                push_delta = cf_dist - dist_sheep_to_goal
                spread_delta = cf_spread_max - max_radius
            else:
                push_delta = pre_dist_sheep_to_goal - dist_sheep_to_goal
                spread_delta = pre_spread_max - max_radius
            push_reward = self.alpha_sheep_push * push_delta

            approach_delta = self.prev_dist_herders_to_sheep - dist_herders_to_sheep
            approach_reward = self.beta_dog_approach * approach_delta

            delta_in_goal = in_goal_count - self.prev_in_goal_count
            sheep_in_goal_reward = delta_in_goal * self.w_sheep_in_goal
            mean_goal_progress_reward = self.drive_mean_goal_progress_reward * (
                self.prev_mean_sheep_goal_dist - mean_sheep_goal_dist
            )
            tail_goal_progress_reward = self.drive_tail_goal_progress_reward * (
                self.prev_tail_sheep_goal_dist - tail_sheep_goal_dist
            )
            outside_goal_progress_reward = self.drive_outside_goal_progress_reward * (
                self.prev_outside_goal_excess - outside_goal_excess
            )

            spread_penalty = self.w_flock_spread * spread_delta

            intrusion_radius = max_radius + 0.2
            if intrusion_radius > 0.0:
                for dp in dog_positions:
                    dist = float(np.linalg.norm(dp - gcm))
                    if dist < intrusion_radius:
                        intrusion_penalty += (intrusion_radius - dist) * self.w_intrusion

            cov_xx, cov_xy, cov_yy = flock_features[4], flock_features[5], flock_features[6]
            trace = cov_xx + cov_yy
            gap = np.sqrt(max(0, (cov_xx - cov_yy) ** 2 + 4 * cov_xy ** 2))
            lambda1 = (trace + gap) / 2
            lambda2 = (trace - gap) / 2
            if lambda2 > 1e-6:
                ratio = float(np.sqrt(lambda1 / lambda2))
                if ratio > 3.0:
                    shape_penalty = (ratio - 3.0) * self.w_flock_shape

        reward = terminal_reward + step_reward + coll_reward + push_reward + approach_reward + sheep_in_goal_reward + mean_goal_progress_reward + tail_goal_progress_reward + outside_goal_progress_reward + shape_penalty + spread_penalty + intrusion_penalty
        self.prev_dist_sheep_to_goal = dist_sheep_to_goal
        self.prev_mean_sheep_goal_dist = mean_sheep_goal_dist
        self.prev_tail_sheep_goal_dist = tail_sheep_goal_dist
        self.prev_outside_goal_excess = outside_goal_excess
        self.prev_dist_herders_to_sheep = dist_herders_to_sheep
        self.prev_in_goal_count = in_goal_count

        reward_scaled = float(np.clip(reward * SCALE_FACTOR, -10.0, 10.0))
        raw_components = {
            "total": reward,
            "terminal": terminal_reward,
            "step": step_reward,
            "collision": coll_reward,
            "push_shaping": push_reward,
            "approach_shaping": approach_reward,
            "sheep_in_goal": sheep_in_goal_reward,
            "mean_goal_progress": mean_goal_progress_reward,
            "tail_goal_progress": tail_goal_progress_reward,
            "outside_goal_progress": outside_goal_progress_reward,
            "shape_penalty": shape_penalty,
            "spread_penalty": spread_penalty,
            "intrusion_penalty": intrusion_penalty,
            "cf_dist": cf_dist,
            "cf_spread": cf_spread_max,
            "pre_dist": pre_dist_sheep_to_goal,
            "pre_spread": pre_spread_max,
        }
        info = {
            "success": self.success,
            "task": "drive",
            "goal_event": bool(flock_in_goal),
            "in_cage_ratio": in_goal_count / total_sheep if total_sheep > 0 else 0.0,
            "num_herders": self.num_herders,
            "reward_profile": self.reward_profile,
            "curriculum_level": self.curriculum_level,
            "reward_components": {
                "total_clipped": reward_scaled,
                "terminal": terminal_reward * SCALE_FACTOR,
                "step": step_reward * SCALE_FACTOR,
                "collision": coll_reward * SCALE_FACTOR,
                "push_shaping": push_reward * SCALE_FACTOR,
                "approach_shaping": approach_reward * SCALE_FACTOR,
                "sheep_in_goal": sheep_in_goal_reward * SCALE_FACTOR,
                "mean_goal_progress": mean_goal_progress_reward * SCALE_FACTOR,
                "tail_goal_progress": tail_goal_progress_reward * SCALE_FACTOR,
                "outside_goal_progress": outside_goal_progress_reward * SCALE_FACTOR,
                "shape_penalty": shape_penalty * SCALE_FACTOR,
                "spread_penalty": spread_penalty * SCALE_FACTOR,
                "intrusion_penalty": intrusion_penalty * SCALE_FACTOR,
            },
            "reward_components_raw": raw_components,
        }
        return self._get_observations(), reward_scaled, bool(done), info

    def step(self, actions: np.ndarray):
        if self.task == "drive":
            return self._step_drive(actions)

        flat_actions = actions.flatten().astype(np.float32)
        base_state = self._snapshot_env_state()
        pre_summary = self._get_state_summary()
        pre_metrics = pre_summary["metrics"]
        pre_outlier_ids = pre_summary["partition"]["outlier_ids"].copy()
        pre_dog_positions = pre_summary["dog_positions"]

        self._restore_env_state(base_state)
        _ = self.env.step(flat_actions)
        self.step_count += 1
        real_state = self._snapshot_env_state()
        real_summary = self._get_state_summary()

        goal = real_summary["goal"]
        real_metrics = real_summary["metrics"]
        dog_positions = real_summary["dog_positions"]

        tolerance = self.env.goal_tolreance
        in_goal_count = 0
        active_sheep_indices = self.env._get_active_sheep_indices()
        for idx in active_sheep_indices:
            pos = self.env.robots[idx].get_state()[:2]
            if np.linalg.norm(pos - goal) <= tolerance:
                in_goal_count += 1
        total_sheep = len(active_sheep_indices)
        flock_in_goal = (in_goal_count == total_sheep) and (total_sheep > 0)

        post_outlier_ids = real_summary["partition"]["outlier_ids"]
        recovered_event = bool(len(pre_outlier_ids) > 0 and len(post_outlier_ids) == 0)

        done = False
        terminal_reward = 0.0
        step_reward = self.w_step
        collision_reward = 0.0
        sheep_in_goal_reward = 0.0

        if self.task == "drive":
            if flock_in_goal:
                if not self.success:
                    terminal_reward = self.w_terminal
                    self.success = True
                done = True
            elif self.step_count >= self.max_steps:
                done = True
        else:
            if recovered_event:
                if not self.success:
                    terminal_reward = self.w_terminal
                    self.success = True
                done = True
            elif self.step_count >= self.max_steps:
                done = True

        coll_count = 0
        for i in range(self.num_herders):
            for j in range(i + 1, self.num_herders):
                if np.linalg.norm(dog_positions[i] - dog_positions[j]) < 0.5:
                    coll_count += 1
        collision_reward = coll_count * self.w_collision

        if self.task == "drive":
            delta_in_goal = in_goal_count - self.prev_in_goal_count
            sheep_in_goal_reward = delta_in_goal * self.w_sheep_in_goal

        shared_sparse_reward = terminal_reward + step_reward + collision_reward + sheep_in_goal_reward

        per_agent_approach = np.zeros((self.num_herders,), dtype=np.float32)
        per_agent_intrusion = np.zeros((self.num_herders,), dtype=np.float32)
        per_agent_core_progress = np.zeros((self.num_herders,), dtype=np.float32)
        per_agent_compact = np.zeros((self.num_herders,), dtype=np.float32)
        per_agent_collect_dense = np.zeros((self.num_herders,), dtype=np.float32)
        per_agent_recovery_progress = np.zeros((self.num_herders,), dtype=np.float32)
        per_agent_outlier_approach = np.zeros((self.num_herders,), dtype=np.float32)
        per_agent_collect_positioning = np.zeros((self.num_herders,), dtype=np.float32)
        per_agent_dense = np.zeros((self.num_herders,), dtype=np.float32)

        pre_dog_to_core_dists = np.linalg.norm(pre_dog_positions - pre_metrics["core_centroid"][None, :], axis=1).astype(np.float32)
        curr_dog_to_core_dists = np.linalg.norm(dog_positions - real_metrics["core_centroid"][None, :], axis=1).astype(np.float32)
        pre_recovery_metric = self._tracked_outlier_metric(pre_summary, pre_outlier_ids)
        real_recovery_metric = self._tracked_outlier_metric(real_summary, pre_outlier_ids)
        actual_core_progress = float(pre_metrics["goal_dist"]) - float(real_metrics["goal_dist"])
        actual_compact_progress = float(pre_metrics["max_radius"]) - float(real_metrics["max_radius"])
        actual_recovery_progress = float(pre_recovery_metric) - float(real_recovery_metric)

        if not done:
            for i in range(self.num_herders):
                approach_i = self.beta_approach_core * (float(pre_dog_to_core_dists[i]) - float(curr_dog_to_core_dists[i]))

                if self.reward_profile == "counterfactual":
                    self._restore_env_state(base_state)
                    cf_actions = flat_actions.copy()
                    cf_actions[2 * i:2 * i + 2] = 0.0
                    self._remove_herder_for_counterfactual(i)
                    _ = self.env.step(cf_actions)
                    cf_summary = self._get_state_summary()
                    cf_metrics = cf_summary["metrics"]

                    cf_core_progress = float(pre_metrics["goal_dist"]) - float(cf_metrics["goal_dist"])
                    core_progress_i = self.alpha_core_progress * (actual_core_progress - cf_core_progress)
                    compact_i = self.alpha_core_compact * (float(cf_metrics["max_radius"]) - float(real_metrics["max_radius"]))

                    recovery_cf = self._tracked_outlier_metric(cf_summary, pre_outlier_ids)
                    recovery_progress_i = self.alpha_outlier_recovery * (recovery_cf - real_recovery_metric)
                else:
                    core_progress_i = self.alpha_core_progress * actual_core_progress
                    compact_i = self.alpha_core_compact * actual_compact_progress
                    recovery_progress_i = self.alpha_outlier_recovery * actual_recovery_progress

                outlier_approach_i = 0.0
                if self.task == "collect" and len(pre_outlier_ids) > 0:
                    pre_outlier_dist = self._tracked_dog_to_outlier_metric(pre_summary, pre_outlier_ids, pre_dog_positions[i])
                    real_outlier_dist = self._tracked_dog_to_outlier_metric(real_summary, pre_outlier_ids, dog_positions[i])
                    outlier_approach_i = self.beta_outlier_approach * (pre_outlier_dist - real_outlier_dist)
                    if self.collect_positioning_reward != 0.0:
                        pre_pos_score = self._collect_position_score(pre_summary, pre_outlier_ids, pre_dog_positions[i])
                        real_pos_score = self._collect_position_score(real_summary, pre_outlier_ids, dog_positions[i])
                        per_agent_collect_positioning[i] = self.collect_positioning_reward * (real_pos_score - pre_pos_score)

                intrusion_i = self._core_intrusion_penalty(dog_positions[i], real_metrics["core_centroid"], real_metrics["max_radius"])

                per_agent_approach[i] = approach_i
                per_agent_core_progress[i] = core_progress_i
                per_agent_compact[i] = compact_i
                per_agent_recovery_progress[i] = recovery_progress_i
                per_agent_outlier_approach[i] = outlier_approach_i
                per_agent_collect_dense[i] = recovery_progress_i + outlier_approach_i + per_agent_collect_positioning[i]
                per_agent_intrusion[i] = intrusion_i

                if self.task == "collect":
                    per_agent_dense[i] = (
                        outlier_approach_i
                        + recovery_progress_i
                        + per_agent_collect_positioning[i]
                        + intrusion_i
                    )
                else:
                    per_agent_dense[i] = approach_i + core_progress_i + compact_i + intrusion_i

            self._restore_env_state(real_state)

        self.prev_in_goal_count = in_goal_count
        self.prev_core_centroid = real_metrics["core_centroid"].copy()
        self.prev_dog_to_core_dists = curr_dog_to_core_dists.astype(np.float32)

        shared_total_raw = shared_sparse_reward + float(per_agent_dense.mean())
        shared_total_scaled = float(np.clip(shared_total_raw * SCALE_FACTOR, -10.0, 10.0))
        per_agent_total_raw = shared_sparse_reward + per_agent_dense.astype(np.float32)
        per_agent_total_scaled = np.clip(per_agent_total_raw * SCALE_FACTOR, -10.0, 10.0).astype(np.float32)

        info = {
            "success": self.success,
            "task": self.task,
            "recovered_event": recovered_event,
            "goal_event": bool(flock_in_goal),
            "in_cage_ratio": in_goal_count / total_sheep if total_sheep > 0 else 0.0,
            "num_herders": self.num_herders,
            "reward_profile": self.reward_profile,
            "reward_components": {
                "total_clipped": shared_total_scaled,
                "shared_sparse": shared_sparse_reward * SCALE_FACTOR,
                "terminal": terminal_reward * SCALE_FACTOR,
                "step": step_reward * SCALE_FACTOR,
                "collision": collision_reward * SCALE_FACTOR,
                "sheep_in_goal": sheep_in_goal_reward * SCALE_FACTOR,
                "mean_approach_core": float(per_agent_approach.mean()) * SCALE_FACTOR,
                "mean_core_progress_cf": float(per_agent_core_progress.mean()) * SCALE_FACTOR,
                "mean_compact_cf": float(per_agent_compact.mean()) * SCALE_FACTOR,
                "mean_recovery_progress_cf": float(per_agent_recovery_progress.mean()) * SCALE_FACTOR,
                "mean_outlier_approach": float(per_agent_outlier_approach.mean()) * SCALE_FACTOR,
                "mean_collect_positioning": float(per_agent_collect_positioning.mean()) * SCALE_FACTOR,
                "mean_collect_dense": float(per_agent_collect_dense.mean()) * SCALE_FACTOR,
                "mean_intrusion": float(per_agent_intrusion.mean()) * SCALE_FACTOR,
            },
            "reward_components_raw": {
                "total": shared_total_raw,
                "shared_sparse": shared_sparse_reward,
                "terminal": terminal_reward,
                "step": step_reward,
                "collision": collision_reward,
                "sheep_in_goal": sheep_in_goal_reward,
                "mean_approach_core": float(per_agent_approach.mean()),
                "mean_core_progress_cf": float(per_agent_core_progress.mean()),
                "mean_compact_cf": float(per_agent_compact.mean()),
                "mean_recovery_progress_cf": float(per_agent_recovery_progress.mean()),
                "mean_outlier_approach": float(per_agent_outlier_approach.mean()),
                "mean_collect_positioning": float(per_agent_collect_positioning.mean()),
                "mean_collect_dense": float(per_agent_collect_dense.mean()),
                "mean_intrusion": float(per_agent_intrusion.mean()),
                "core_goal_dist": real_metrics["goal_dist"],
                "core_max_radius": real_metrics["max_radius"],
                "outlier_metric": real_metrics["outlier_metric"],
                "outlier_count": real_metrics["outlier_count"],
            },
            "per_agent_total_clipped": per_agent_total_scaled.copy(),
            "per_agent_total_raw": per_agent_total_raw.copy(),
        }
        return self._get_observations(), shared_total_scaled, bool(done), info

    def _compute_flock_global_features(self) -> Dict[str, Any]:
        env = self.env
        arena_length = float(env.arena_length)
        arena_width = float(env.arena_width)
        diag = np.sqrt(arena_length ** 2 + arena_width ** 2)
        goal = np.array(env.goal_point, dtype=np.float32)

        sheep_positions, sheep_ids = self._get_active_sheep_positions()
        part = self._partition_flock(sheep_positions, sheep_ids)
        metrics = self._core_metrics(part, goal)

        core_positions = part["core_positions"]
        core_rel = part["core_rel"]
        core_radii = part["core_radii"]
        core_centroid = metrics["core_centroid"]

        if core_radii.size > 0:
            order_core = np.argsort(core_radii)
            furthest_rel = core_rel[order_core[-1]]
        else:
            order_core = np.zeros((0,), dtype=np.int64)
            furthest_rel = np.zeros(2, dtype=np.float32)

        flock_vec_base = np.array([
            2.0 * (core_centroid[0] / arena_length) - 1.0,
            2.0 * (core_centroid[1] / arena_width) - 1.0,
            np.clip(metrics["mean_radius"] / diag, 0.0, 1.0) * 2.0 - 1.0,
            np.clip(metrics["std_radius"] / diag, 0.0, 1.0) * 2.0 - 1.0,
            np.clip(metrics["cov_xx"] / (diag ** 2), -1.0, 1.0),
            np.clip(metrics["cov_xy"] / (diag ** 2), -1.0, 1.0),
            np.clip(metrics["cov_yy"] / (diag ** 2), -1.0, 1.0),
            np.clip(furthest_rel[0] / arena_length, -1.0, 1.0),
            np.clip(furthest_rel[1] / arena_width, -1.0, 1.0),
        ], dtype=np.float32)

        global_rel_feats = []
        if core_positions.shape[0] > 0:
            nearest_ids = list(order_core[:2])
            farthest_ids = list(order_core[::-1][:2])
            for idx in nearest_ids:
                rel = core_rel[idx]
                global_rel_feats.extend([
                    np.clip(rel[0] / arena_length, -1.0, 1.0),
                    np.clip(rel[1] / arena_width, -1.0, 1.0),
                ])
            while len(global_rel_feats) < 4:
                global_rel_feats.extend([0.0, 0.0])
            for idx in farthest_ids:
                rel = core_rel[idx]
                global_rel_feats.extend([
                    np.clip(rel[0] / arena_length, -1.0, 1.0),
                    np.clip(rel[1] / arena_width, -1.0, 1.0),
                ])
            while len(global_rel_feats) < 8:
                global_rel_feats.extend([0.0, 0.0])
        else:
            global_rel_feats = [0.0] * 8

        sheep_global = np.concatenate([flock_vec_base, np.array(global_rel_feats, dtype=np.float32)], dtype=np.float32)
        cage_global = np.clip(np.array([
            (goal[0] - core_centroid[0]) / arena_length,
            (goal[1] - core_centroid[1]) / arena_width,
        ], dtype=np.float32), -1.0, 1.0)
        outlier_slots_global, outlier_mask = self._outlier_slots(part, arena_length, arena_width, diag)
        event_ctx = np.array([1.0 if metrics["outlier_count"] > 0 else 0.0], dtype=np.float32)
        return {
            "goal": goal,
            "arena_length": arena_length,
            "arena_width": arena_width,
            "diag": diag,
            "core_positions": core_positions,
            "core_centroid": core_centroid,
            "core_order": order_core,
            "flock_vec_base": flock_vec_base,
            "sheep_global": sheep_global,
            "cage_global": cage_global,
            "outlier_slots_global": outlier_slots_global,
            "outlier_mask": outlier_mask,
            "event_ctx": event_ctx,
        }

    def _get_observations(self) -> List[Dict[str, np.ndarray]]:
        env = self.env
        dog_states = [env.robots[i].get_state() for i in range(env.num_sheepdogs)]
        shared = self._compute_flock_global_features()
        goal = shared["goal"]
        arena_length = shared["arena_length"]
        arena_width = shared["arena_width"]
        core_positions = shared["core_positions"]
        core_centroid = shared["core_centroid"]
        order_core = shared["core_order"]
        flock_vec_base = shared["flock_vec_base"]
        sheep_global = shared["sheep_global"]
        cage_global = shared["cage_global"]
        outlier_slots_global = shared["outlier_slots_global"]
        outlier_mask = shared["outlier_mask"]
        event_ctx = shared["event_ctx"]

        observations = []
        for i in range(self.num_herders):
            x, y, theta = dog_states[i]
            self_vec = np.array([
                2.0 * (x / arena_length) - 1.0,
                2.0 * (y / arena_width) - 1.0,
                np.cos(theta),
                np.sin(theta),
            ], dtype=np.float32)

            goal_rel = np.array([(goal[0] - x) / arena_length, (goal[1] - y) / arena_width], dtype=np.float32)
            cage_vec = np.clip(goal_rel, -1.0, 1.0)

            rel_feats = []
            if core_positions.shape[0] > 0:
                rel_vecs = core_positions - np.array([x, y], dtype=np.float32)
                dists_to_herder = np.linalg.norm(rel_vecs, axis=1)
                order_herder = np.argsort(dists_to_herder)
                for idx in order_herder[:2]:
                    rel = rel_vecs[idx]
                    rel_feats.extend([
                        np.clip(rel[0] / arena_length, -1.0, 1.0),
                        np.clip(rel[1] / arena_width, -1.0, 1.0),
                    ])
                while len(rel_feats) < 4:
                    rel_feats.extend([0.0, 0.0])

                farthest_ids = list(order_core[::-1][:2])
                for idx in farthest_ids:
                    rel = rel_vecs[idx]
                    rel_feats.extend([
                        np.clip(rel[0] / arena_length, -1.0, 1.0),
                        np.clip(rel[1] / arena_width, -1.0, 1.0),
                    ])
                while len(rel_feats) < 8:
                    rel_feats.extend([0.0, 0.0])
            else:
                rel_feats = [0.0] * 8
            flock_vec = np.concatenate([flock_vec_base, np.array(rel_feats, dtype=np.float32)], dtype=np.float32)

            outlier_slots_local = np.zeros_like(outlier_slots_global)
            for s in range(self.OUTLIER_KMAX):
                if outlier_mask[s] > 0:
                    relx = outlier_slots_global[s, 0] * arena_length + core_centroid[0] - x
                    rely = outlier_slots_global[s, 1] * arena_width + core_centroid[1] - y
                    outlier_slots_local[s, 0] = np.clip(relx / arena_length, -1.0, 1.0)
                    outlier_slots_local[s, 1] = np.clip(rely / arena_width, -1.0, 1.0)
                    outlier_slots_local[s, 2:] = outlier_slots_global[s, 2:]

            teammates_list = []
            for j in range(self.num_herders):
                if i == j:
                    continue
                tx, ty, ttheta = dog_states[j]
                dx = (tx - x) / arena_length
                dy = (ty - y) / arena_width
                teammates_list.append(np.array([
                    np.clip(dx, -1.0, 1.0),
                    np.clip(dy, -1.0, 1.0),
                    np.cos(ttheta),
                    np.sin(ttheta),
                ], dtype=np.float32))

            if len(teammates_list) == 0:
                teammates_arr = np.zeros((1, 4), dtype=np.float32)
                mask = np.array([0], dtype=np.float32)
            else:
                teammates_arr = np.stack(teammates_list)
                mask = np.ones(len(teammates_list), dtype=np.float32)

            observations.append({
                "self": self_vec,
                "sheep": flock_vec,
                "sheep_global": sheep_global.copy(),
                "outliers": outlier_slots_local.copy(),
                "outliers_global": outlier_slots_global.copy(),
                "outlier_mask": outlier_mask.copy(),
                "cage": cage_vec,
                "cage_global": cage_global.copy(),
                "teammates": teammates_arr,
                "mask": mask,
                "event_ctx": event_ctx.copy(),
            })
        return observations

    @staticmethod
    def _unit(vec: np.ndarray) -> np.ndarray:
        arr = np.asarray(vec, dtype=np.float32).reshape(2)
        norm = float(np.linalg.norm(arr))
        if norm <= 1e-6:
            return np.zeros((2,), dtype=np.float32)
        return (arr / norm).astype(np.float32)

    def _reference_drive_slots(self, num_slots: int) -> np.ndarray:
        n = int(max(1, num_slots))
        summary = self._get_state_summary()
        part = summary["partition"]
        metrics = summary["metrics"]
        goal = np.asarray(summary["goal"], dtype=np.float32).reshape(2)
        sheep = np.asarray(part.get("sheep_positions", np.zeros((0, 2), dtype=np.float32)), dtype=np.float32).reshape((-1, 2))
        core = np.asarray(part.get("core_centroid", metrics.get("core_centroid", np.zeros(2))), dtype=np.float32).reshape(2)
        radius = max(float(metrics.get("max_radius", 0.0)), 0.25)
        tol = float(getattr(self.env, "goal_tolreance", 3.0))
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
        if max_dist > tol and max_dist <= tol + float(self.reference_near_goal_band):
            pressure_dist = max(0.45, 0.45 * radius + 0.10)
        else:
            pressure_dist = float(self.reference_drive_radius_gain) * radius + float(self.reference_drive_margin)
        centre = anchor - drive_axis * pressure_dist
        lateral_axis = np.array([-drive_axis[1], drive_axis[0]], dtype=np.float32)
        offsets = np.arange(n, dtype=np.float32) - (n - 1) / 2.0
        slots = centre.reshape(1, 2) + offsets.reshape(-1, 1) * float(self.reference_lateral_spacing_gain) * radius * lateral_axis.reshape(1, 2)
        arena_len = float(getattr(self.env, "arena_length", self.arena_size))
        arena_wid = float(getattr(self.env, "arena_width", arena_len))
        lo = np.array([0.25, 0.25], dtype=np.float32)
        hi = np.array([arena_len - 0.25, arena_wid - 0.25], dtype=np.float32)
        return np.minimum(np.maximum(slots, lo.reshape(1, 2)), hi.reshape(1, 2)).astype(np.float32)

    def _assign_reference_drive_slots(self, dogs: np.ndarray, slots: np.ndarray) -> np.ndarray:
        n = int(min(dogs.shape[0], slots.shape[0]))
        if n <= 0:
            return np.zeros((0,), dtype=np.int64)
        best_cost = float("inf")
        best_perm: Optional[Tuple[int, ...]] = None
        for perm in itertools.permutations(range(n)):
            cost = 0.0
            for local_i, slot_i in enumerate(perm):
                cost += float(np.linalg.norm(dogs[local_i] - slots[int(slot_i)]))
                prev = self._reference_drive_slot_prev.get(int(local_i), -1)
                if prev >= 0 and prev != int(slot_i):
                    cost += 0.35
            if cost < best_cost:
                best_cost = cost
                best_perm = tuple(int(x) for x in perm)
        if best_perm is None:
            best_perm = tuple(range(n))
        for local_i, slot_i in enumerate(best_perm):
            self._reference_drive_slot_prev[int(local_i)] = int(slot_i)
        return np.asarray(best_perm, dtype=np.int64)

    def drive_reference_residual_context(self) -> Tuple[List[Dict[str, np.ndarray]], np.ndarray]:
        """Return ref-conditioned observations and normalized reference point actions.

        This matches the deployment convention used by ReferenceResidualSkillActor:
        actor(obs_with_ref_cage) predicts a residual, while the simulator action is
        normalized_ref_point + residual_gain * residual.
        """
        obs_list = self._get_observations()
        summary = self._get_state_summary()
        dogs = np.asarray(summary["dog_positions"], dtype=np.float32).reshape((-1, 2))
        slots = self._reference_drive_slots(len(obs_list))
        assigned = self._assign_reference_drive_slots(dogs, slots)
        arena_len = float(getattr(self.env, "arena_length", self.arena_size))
        arena_wid = float(getattr(self.env, "arena_width", arena_len))
        conditioned: List[Dict[str, np.ndarray]] = []
        refs: List[np.ndarray] = []
        for i, obs in enumerate(obs_list):
            dog = dogs[i].astype(np.float32) if i < dogs.shape[0] else np.zeros((2,), dtype=np.float32)
            ref = slots[int(assigned[i])].astype(np.float32) if i < assigned.shape[0] else slots[0].astype(np.float32)
            item = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in obs.items()}
            item["cage"] = np.clip(np.array([
                (ref[0] - dog[0]) / max(arena_len, 1e-6),
                (ref[1] - dog[1]) / max(arena_wid, 1e-6),
            ], dtype=np.float32), -1.0, 1.0)
            conditioned.append(item)
            refs.append(ref)
        ref_arr = np.stack(refs, axis=0).astype(np.float32) if refs else np.zeros((0, 2), dtype=np.float32)
        ref_actions = np.empty_like(ref_arr, dtype=np.float32)
        if ref_arr.shape[0] > 0:
            ref_actions[:, 0] = np.clip(2.0 * ref_arr[:, 0] / max(arena_len, 1e-6) - 1.0, -1.0, 1.0)
            ref_actions[:, 1] = np.clip(2.0 * ref_arr[:, 1] / max(arena_wid, 1e-6) - 1.0, -1.0, 1.0)
        return conditioned, ref_actions.astype(np.float32)

    def _visible_outlier_world_positions_from_obs(self, obs: Dict[str, np.ndarray]) -> np.ndarray:
        mask = np.asarray(obs.get("outlier_mask", np.zeros((0,), dtype=np.float32)), dtype=np.float32).reshape(-1)
        glob = np.asarray(obs.get("outliers_global", np.zeros((0, self.OUTLIER_SLOT_DIM), dtype=np.float32)), dtype=np.float32)
        glob = glob.reshape((-1, self.OUTLIER_SLOT_DIM))
        if glob.shape[0] <= 0 or mask.shape[0] <= 0:
            return np.zeros((0, 2), dtype=np.float32)
        keep = mask[: glob.shape[0]] > 0.5
        if not bool(np.any(keep)):
            return np.zeros((0, 2), dtype=np.float32)
        summary = self._get_state_summary()
        core = np.asarray(summary["partition"].get("core_centroid", summary["metrics"].get("core_centroid", np.zeros(2))), dtype=np.float32).reshape(2)
        arena_len = float(getattr(self.env, "arena_length", self.arena_size))
        arena_wid = float(getattr(self.env, "arena_width", arena_len))
        xy = glob[keep, :2].astype(np.float32)
        world = np.empty_like(xy, dtype=np.float32)
        # In this training env outliers_global is normalized relative to the
        # current core centroid.  Convert back to world coordinates.
        world[:, 0] = xy[:, 0] * arena_len + core[0]
        world[:, 1] = xy[:, 1] * arena_wid + core[1]
        return world.astype(np.float32)

    def _reference_collect_point(self, obs: Dict[str, np.ndarray], dog: np.ndarray) -> np.ndarray:
        summary = self._get_state_summary()
        part = summary["partition"]
        metrics = summary["metrics"]
        core = np.asarray(part.get("core_centroid", metrics.get("core_centroid", np.zeros(2))), dtype=np.float32).reshape(2)
        groups = self._visible_outlier_world_positions_from_obs(obs)
        if groups.shape[0] <= 0:
            groups = np.asarray(part.get("outlier_group_centroids", np.zeros((0, 2))), dtype=np.float32).reshape((-1, 2))
        if groups.shape[0] <= 0:
            groups = np.asarray(part.get("outlier_positions", np.zeros((0, 2))), dtype=np.float32).reshape((-1, 2))
        if groups.shape[0] > 0:
            d = np.linalg.norm(groups - core.reshape(1, 2), axis=1)
            out = groups[int(np.argmax(d))].astype(np.float32)
            ref = out + self._unit(out - core) * float(self.reference_collect_behind_dist)
        else:
            ref = core + self._unit(core - np.asarray(dog, dtype=np.float32).reshape(2)) * float(self.reference_collect_fallback_dist)
        arena_len = float(getattr(self.env, "arena_length", self.arena_size))
        arena_wid = float(getattr(self.env, "arena_width", arena_len))
        lo = np.array([0.25, 0.25], dtype=np.float32)
        hi = np.array([arena_len - 0.25, arena_wid - 0.25], dtype=np.float32)
        return np.minimum(np.maximum(ref.astype(np.float32), lo), hi).astype(np.float32)

    def _collect_target_points(self, target_mode: str = "shared_farthest") -> np.ndarray:
        summary = self._get_state_summary()
        part = summary["partition"]
        metrics = summary["metrics"]
        core = np.asarray(part.get("core_centroid", metrics.get("core_centroid", np.zeros(2))), dtype=np.float32).reshape(2)
        dogs = np.asarray(summary["dog_positions"], dtype=np.float32).reshape((-1, 2))
        groups = np.asarray(part.get("outlier_group_centroids", np.zeros((0, 2))), dtype=np.float32).reshape((-1, 2))
        if groups.shape[0] <= 0:
            groups = np.asarray(part.get("outlier_positions", np.zeros((0, 2))), dtype=np.float32).reshape((-1, 2))

        arena_len = float(getattr(self.env, "arena_length", self.arena_size))
        arena_wid = float(getattr(self.env, "arena_width", arena_len))
        lo = np.array([0.25, 0.25], dtype=np.float32)
        hi = np.array([arena_len - 0.25, arena_wid - 0.25], dtype=np.float32)

        refs: List[np.ndarray] = []
        if groups.shape[0] <= 0:
            for dog in dogs:
                ref = core + self._unit(core - dog.astype(np.float32)) * float(self.reference_collect_fallback_dist)
                refs.append(np.minimum(np.maximum(ref.astype(np.float32), lo), hi).astype(np.float32))
            return np.stack(refs, axis=0).astype(np.float32) if refs else np.zeros((0, 2), dtype=np.float32)

        mode = str(target_mode or "shared_farthest").strip().lower()
        group_core_d = np.linalg.norm(groups - core.reshape(1, 2), axis=1)
        far_order = np.argsort(-group_core_d)

        if mode in {"ranked_farthest", "ranked", "round_robin"}:
            assigned = [int(far_order[i % len(far_order)]) for i in range(dogs.shape[0])]
        elif mode in {"nearest", "dog_nearest"}:
            dog_group_d = np.linalg.norm(dogs[:, None, :] - groups[None, :, :], axis=2)
            assigned = [int(np.argmin(dog_group_d[i])) for i in range(dogs.shape[0])]
        elif mode in {"nearest_unique", "dog_nearest_unique", "unique_nearest"}:
            dog_group_d = np.linalg.norm(dogs[:, None, :] - groups[None, :, :], axis=2)
            assigned = [-1 for _ in range(dogs.shape[0])]
            used_dogs = set()
            used_groups = set()
            pairs = [
                (float(dog_group_d[i, j]), int(i), int(j))
                for i in range(dogs.shape[0])
                for j in range(groups.shape[0])
            ]
            for _, i, j in sorted(pairs, key=lambda x: x[0]):
                if i in used_dogs or j in used_groups:
                    continue
                assigned[i] = j
                used_dogs.add(i)
                used_groups.add(j)
                if len(used_dogs) >= min(dogs.shape[0], groups.shape[0]):
                    break
            for i in range(dogs.shape[0]):
                if assigned[i] < 0:
                    assigned[i] = int(np.argmin(dog_group_d[i]))
        else:
            assigned = [int(far_order[0]) for _ in range(dogs.shape[0])]

        for j in assigned:
            out = groups[int(j)].astype(np.float32)
            ref = out + self._unit(out - core) * float(self.reference_collect_behind_dist)
            refs.append(np.minimum(np.maximum(ref.astype(np.float32), lo), hi).astype(np.float32))
        return np.stack(refs, axis=0).astype(np.float32) if refs else np.zeros((0, 2), dtype=np.float32)

    def collect_reference_residual_context(self, target_mode: str = "shared_farthest") -> Tuple[List[Dict[str, np.ndarray]], np.ndarray]:
        """Collect analogue of drive_reference_residual_context.

        The reference point is placed behind the farthest visible outlier group
        relative to the main core; the actor learns only the residual around
        that real-data-style reference.
        """
        obs_list = self._get_observations()
        summary = self._get_state_summary()
        dogs = np.asarray(summary["dog_positions"], dtype=np.float32).reshape((-1, 2))
        arena_len = float(getattr(self.env, "arena_length", self.arena_size))
        arena_wid = float(getattr(self.env, "arena_width", arena_len))
        conditioned: List[Dict[str, np.ndarray]] = []
        ref_arr = self._collect_target_points(target_mode=target_mode)
        for i, obs in enumerate(obs_list):
            dog = dogs[i].astype(np.float32) if i < dogs.shape[0] else np.zeros((2,), dtype=np.float32)
            ref = ref_arr[i] if i < ref_arr.shape[0] else self._reference_collect_point(obs, dog)
            item = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in obs.items()}
            item["cage"] = np.clip(np.array([
                (ref[0] - dog[0]) / max(arena_len, 1e-6),
                (ref[1] - dog[1]) / max(arena_wid, 1e-6),
            ], dtype=np.float32), -1.0, 1.0)
            conditioned.append(item)
        ref_actions = np.empty_like(ref_arr, dtype=np.float32)
        if ref_arr.shape[0] > 0:
            ref_actions[:, 0] = np.clip(2.0 * ref_arr[:, 0] / max(arena_len, 1e-6) - 1.0, -1.0, 1.0)
            ref_actions[:, 1] = np.clip(2.0 * ref_arr[:, 1] / max(arena_wid, 1e-6) - 1.0, -1.0, 1.0)
        return conditioned, ref_actions.astype(np.float32)


class CloudpickleWrapper:
    def __init__(self, x):
        self.x = x

    def __getstate__(self):
        return cloudpickle.dumps(self.x)

    def __setstate__(self, ob):
        self.x = cloudpickle.loads(ob)


def worker(remote, parent_remote, env_fn_wrapper):
    parent_remote.close()
    env = env_fn_wrapper.x()
    try:
        while True:
            cmd, data = remote.recv()
            if cmd == "step":
                ob, reward, done, info = env.step(data)
                remote.send((ob, reward, done, info))
            elif cmd == "reset":
                remote.send(env.reset(**data))
            elif cmd == "drive_reference_residual_context":
                remote.send(env.drive_reference_residual_context())
            elif cmd == "collect_reference_residual_context":
                target_mode = data if isinstance(data, str) else "shared_farthest"
                remote.send(env.collect_reference_residual_context(target_mode=target_mode))
            elif cmd == "close":
                remote.close()
                break
    except KeyboardInterrupt:
        print("Worker interrupt")


class ParallelEnv:
    def __init__(self, env_fns):
        self.num_envs = len(env_fns)
        self.remotes, self.work_remotes = zip(*[mp.Pipe() for _ in range(self.num_envs)])
        self.ps = [
            mp.Process(target=worker, args=(work_remote, remote, CloudpickleWrapper(env_fn)))
            for work_remote, remote, env_fn in zip(self.work_remotes, self.remotes, env_fns)
        ]
        for p in self.ps:
            p.daemon = True
            p.start()
        for remote in self.work_remotes:
            remote.close()

    def step_async(self, indices, actions):
        for idx, action in zip(indices, actions):
            self.remotes[idx].send(("step", action))

    def step_wait(self, indices):
        return [self.remotes[idx].recv() for idx in indices]

    def reset(self, reset_args_list):
        for remote, args in zip(self.remotes, reset_args_list):
            remote.send(("reset", args))
        return [remote.recv() for remote in self.remotes]

    def reset_one(self, index, args):
        self.remotes[index].send(("reset", args))
        return self.remotes[index].recv()

    def drive_reference_residual_context(self, indices):
        for idx in indices:
            self.remotes[idx].send(("drive_reference_residual_context", None))
        return [self.remotes[idx].recv() for idx in indices]

    def collect_reference_residual_context(self, indices, target_mode: str = "shared_farthest"):
        for idx in indices:
            self.remotes[idx].send(("collect_reference_residual_context", target_mode))
        return [self.remotes[idx].recv() for idx in indices]

    def close(self):
        for remote in self.remotes:
            remote.send(("close", None))
        for p in self.ps:
            p.join()


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


def collate_local_actor_inputs(obs_list: List[Dict[str, np.ndarray]], device: torch.device):
    max_mates = max(o["teammates"].shape[0] for o in obs_list)
    batch_self, batch_sheep, batch_out, batch_cage, batch_mates, batch_mask = [], [], [], [], [], []
    for obs in obs_list:
        batch_self.append(obs["self"])
        batch_sheep.append(obs["sheep"])
        batch_out.append(obs["outliers"].reshape(-1))
        batch_cage.append(obs["cage"])
        mates = obs["teammates"]
        mask = obs["mask"]
        padded_mates = np.zeros((max_mates, 4), dtype=np.float32)
        padded_mask = np.zeros((max_mates,), dtype=np.float32)
        n = min(mates.shape[0], max_mates)
        padded_mates[:n] = mates[:n]
        padded_mask[:n] = mask[:n]
        batch_mates.append(padded_mates)
        batch_mask.append(padded_mask)

    return (
        torch.tensor(np.array(batch_self), dtype=torch.float32, device=device),
        torch.tensor(np.array(batch_sheep), dtype=torch.float32, device=device),
        torch.tensor(np.array(batch_out), dtype=torch.float32, device=device),
        torch.tensor(np.array(batch_cage), dtype=torch.float32, device=device),
        torch.tensor(np.array(batch_mates), dtype=torch.float32, device=device),
        torch.tensor(np.array(batch_mask), dtype=torch.float32, device=device),
    )


class BranchedActor(nn.Module):
    def __init__(self, hidden_dim: int = 64, action_dim: int = 2):
        super().__init__()
        self.self_enc = nn.Sequential(layer_init(nn.Linear(4, hidden_dim)), nn.LayerNorm(hidden_dim), nn.ReLU())
        self.sheep_enc = nn.Sequential(layer_init(nn.Linear(17, hidden_dim)), nn.LayerNorm(hidden_dim), nn.ReLU())
        self.outlier_enc = nn.Sequential(layer_init(nn.Linear(OUTLIER_KMAX * OUTLIER_SLOT_DIM, hidden_dim)), nn.LayerNorm(hidden_dim), nn.ReLU())
        self.cage_enc = nn.Sequential(layer_init(nn.Linear(2, hidden_dim)), nn.LayerNorm(hidden_dim), nn.ReLU())
        self.mate_enc = nn.Sequential(layer_init(nn.Linear(4, hidden_dim)), nn.LayerNorm(hidden_dim), nn.ReLU())
        self.fusion = nn.Sequential(
            layer_init(nn.Linear(hidden_dim * 5, hidden_dim)),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            layer_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.ReLU(),
        )
        self.mu = layer_init(nn.Linear(hidden_dim, action_dim), std=0.01)
        self.log_std = nn.Parameter(torch.zeros(action_dim))

    def forward(self, obs_self, obs_sheep, obs_outliers, obs_cage, obs_mates, mask):
        h_self = self.self_enc(obs_self)
        h_sheep = self.sheep_enc(obs_sheep)
        h_out = self.outlier_enc(obs_outliers)
        h_cage = self.cage_enc(obs_cage)
        h_mates = self.mate_enc(obs_mates)

        mate_mask = mask.unsqueeze(-1)
        sum_mates = (h_mates * mate_mask).sum(dim=1)
        count_mates = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        context = sum_mates / count_mates
        has_mates = (mask.sum(dim=1, keepdim=True) > 0).float()
        context = context * has_mates

        combined = torch.cat([h_self, h_sheep, h_out, h_cage, context], dim=1)
        features = self.fusion(combined)
        mu = torch.tanh(self.mu(features))
        log_std = torch.clamp(self.log_std, -2.0, 1.0)
        std = torch.exp(log_std).expand_as(mu)
        return mu, std


class BranchedCritic(nn.Module):
    def __init__(self, hidden_dim=64):
        super().__init__()
        self.herder_enc = nn.Sequential(layer_init(nn.Linear(4, hidden_dim)), nn.LayerNorm(hidden_dim), nn.ReLU())
        self.sheep_enc = nn.Sequential(layer_init(nn.Linear(17, hidden_dim)), nn.LayerNorm(hidden_dim), nn.ReLU())
        self.outlier_enc = nn.Sequential(layer_init(nn.Linear(OUTLIER_SLOT_DIM, hidden_dim)), nn.LayerNorm(hidden_dim), nn.ReLU())
        self.cage_enc = nn.Sequential(layer_init(nn.Linear(2, hidden_dim)), nn.LayerNorm(hidden_dim), nn.ReLU())
        self.value_head = nn.Sequential(
            layer_init(nn.Linear(hidden_dim * 4, hidden_dim)),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            layer_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.ReLU(),
            layer_init(nn.Linear(hidden_dim, 1), std=1.0),
        )

    def forward(self, herders, herd_mask, sheep_global, outliers_global, outlier_mask, cage_global):
        h_herders = self.herder_enc(herders)
        pooled_herders = (h_herders * herd_mask.unsqueeze(-1)).sum(dim=1) / herd_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        h_sheep = self.sheep_enc(sheep_global)
        h_out = self.outlier_enc(outliers_global.view(-1, OUTLIER_SLOT_DIM)).view(outliers_global.size(0), outliers_global.size(1), -1)
        pooled_out = (h_out * outlier_mask.unsqueeze(-1)).sum(dim=1) / outlier_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        h_cage = self.cage_enc(cage_global)
        return self.value_head(torch.cat([pooled_herders, h_sheep, pooled_out, h_cage], dim=1))


class PPOAgent:
    def __init__(self, task: str = "drive", actor_lr=3e-4, critic_lr=3e-4):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.actor = BranchedActor().to(self.device)
        self.critic = BranchedCritic().to(self.device)
        self.optimizer_actor = optim.Adam(self.actor.parameters(), lr=actor_lr, eps=1e-5)
        self.optimizer_critic = optim.Adam(self.critic.parameters(), lr=critic_lr, eps=1e-5)

        self.gamma = 0.99
        self.gae_lambda = 0.95
        self.clip_param = 0.2
        self.max_grad_norm = 0.5

        self.task = task
        self.entropy_coef_start = 0.05
        self.entropy_coef_min = 0.005
        self.entropy_decay_steps = 2_000_000
        self.update_epochs = 10
        self.minibatch_size = 4096
        init_log_std = 0.0
        self.entropy_coef = self.entropy_coef_start
        with torch.no_grad():
            self.actor.log_std.fill_(init_log_std)

    def zero_init_actor_mu(self) -> None:
        """Start residual policies from a near-reference behavior.

        For drive_reference_residual training the actor output is interpreted as
        a residual around the real-data reference action.  Zeroing the final
        mean head makes the initial deterministic policy exactly the reference
        policy, while the rest of the network/critic still trains from scratch.
        """
        with torch.no_grad():
            self.actor.mu.weight.zero_()
            self.actor.mu.bias.zero_()

    def reinit_actor_mu(self, std: float = 0.01) -> None:
        """Reinitialize only the final action-mean head.

        This keeps any pretrained encoders/fusion layers while letting PPO learn
        a simulator-appropriate action mapping when the imitation action head is
        a poor direct transfer target.
        """
        with torch.no_grad():
            nn.init.orthogonal_(self.actor.mu.weight, gain=float(std))
            self.actor.mu.bias.zero_()

    def select_action_batch(self, list_of_obs_lists, deterministic=False):
        batch_size = len(list_of_obs_lists)
        max_herders = max(len(obs_list) for obs_list in list_of_obs_lists)

        flat_obs = []
        agent_counts = []
        batch_h_g = np.zeros((batch_size, max_herders, 4), dtype=np.float32)
        batch_m_g = np.zeros((batch_size, max_herders), dtype=np.float32)
        batch_s_g = np.zeros((batch_size, 17), dtype=np.float32)
        batch_out_g = np.zeros((batch_size, OUTLIER_KMAX, OUTLIER_SLOT_DIM), dtype=np.float32)
        batch_out_m = np.zeros((batch_size, OUTLIER_KMAX), dtype=np.float32)
        batch_c_g = np.zeros((batch_size, 2), dtype=np.float32)

        for i, obs_list in enumerate(list_of_obs_lists):
            n = len(obs_list)
            agent_counts.append(n)
            batch_h_g[i, :n] = np.array([o["self"] for o in obs_list], dtype=np.float32)
            batch_m_g[i, :n] = 1.0
            batch_s_g[i] = obs_list[0]["sheep_global"]
            batch_out_g[i] = obs_list[0]["outliers_global"]
            batch_out_m[i] = obs_list[0]["outlier_mask"]
            batch_c_g[i] = obs_list[0]["cage_global"]
            for o in obs_list:
                flat_obs.append(o)

        obs_self, obs_sheep, obs_out, obs_cage, obs_mates, obs_mask = collate_local_actor_inputs(flat_obs, self.device)
        t_h_g = torch.tensor(batch_h_g, dtype=torch.float32, device=self.device)
        t_m_g = torch.tensor(batch_m_g, dtype=torch.float32, device=self.device)
        t_s_g = torch.tensor(batch_s_g, dtype=torch.float32, device=self.device)
        t_out_g = torch.tensor(batch_out_g, dtype=torch.float32, device=self.device)
        t_out_m = torch.tensor(batch_out_m, dtype=torch.float32, device=self.device)
        t_c_g = torch.tensor(batch_c_g, dtype=torch.float32, device=self.device)

        with torch.no_grad():
            mu, std = self.actor(obs_self, obs_sheep, obs_out, obs_cage, obs_mates, obs_mask)
            if deterministic:
                action = mu
                log_prob = torch.zeros(mu.shape[0], device=self.device)
            else:
                dist = Normal(mu, std)
                action = dist.sample()
                log_prob = dist.log_prob(action).sum(dim=-1)
            values = self.critic(t_h_g, t_m_g, t_s_g, t_out_g, t_out_m, t_c_g).flatten()

        actions_np = action.cpu().numpy()
        log_probs_np = log_prob.cpu().numpy()
        values_np = values.cpu().numpy()

        res_actions, res_log_probs, res_values, res_global_info = [], [], [], []
        cursor = 0
        for i, count in enumerate(agent_counts):
            res_actions.append(actions_np[cursor:cursor + count])
            res_log_probs.append(log_probs_np[cursor:cursor + count])
            res_values.append(values_np[i])
            res_global_info.append((
                batch_h_g[i, :count],
                batch_m_g[i, :count],
                batch_s_g[i],
                batch_out_g[i],
                batch_out_m[i],
                batch_c_g[i],
            ))
            cursor += count
        return res_actions, res_log_probs, res_values, res_global_info

    def update(self, buffer: List[Tuple], total_steps_so_far: int, target_batch_size: int = 32768):
        if len(buffer) == 0:
            return None

        samples = random.sample(buffer, min(target_batch_size, len(buffer)))
        (
            obs_self, obs_sheep, obs_out, obs_cage, obs_mates, obs_mask,
            act, ret, adv, old_logp, old_val,
            h_g_batch, m_g_batch, s_g_batch, out_g_batch, out_m_g_batch, c_g_batch,
        ) = collate_batch(samples)

        ret = ret.view(-1, 1)
        adv = adv.view(-1, 1)
        old_logp = old_logp.view(-1, 1)
        old_val = old_val.view(-1, 1)

        mean_adv = adv.mean().item()
        std_adv = adv.std().item()
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        frac = min(1.0, total_steps_so_far / self.entropy_decay_steps)
        self.entropy_coef = self.entropy_coef_start * (1.0 - frac) + self.entropy_coef_min * frac

        dataset_size = obs_self.size(0)
        batch_size = min(self.minibatch_size, dataset_size)
        last_actor_loss = 0.0
        last_critic_loss = 0.0
        last_entropy = 0.0

        for _ in range(self.update_epochs):
            perm = torch.randperm(dataset_size)
            for start in range(0, dataset_size, batch_size):
                idx = perm[start:start + batch_size]
                mb_self = obs_self[idx].to(self.device, non_blocking=True)
                mb_sheep = obs_sheep[idx].to(self.device, non_blocking=True)
                mb_out = obs_out[idx].to(self.device, non_blocking=True)
                mb_cage = obs_cage[idx].to(self.device, non_blocking=True)
                mb_mates = obs_mates[idx].to(self.device, non_blocking=True)
                mb_mask = obs_mask[idx].to(self.device, non_blocking=True)
                mb_act = act[idx].to(self.device, non_blocking=True)
                mb_ret = ret[idx].to(self.device, non_blocking=True)
                mb_adv = adv[idx].to(self.device, non_blocking=True)
                mb_old_logp = old_logp[idx].to(self.device, non_blocking=True)
                mb_old_val = old_val[idx].to(self.device, non_blocking=True)
                mb_h_g = h_g_batch[idx].to(self.device, non_blocking=True)
                mb_m_g = m_g_batch[idx].to(self.device, non_blocking=True)
                mb_s_g = s_g_batch[idx].to(self.device, non_blocking=True)
                mb_out_g = out_g_batch[idx].to(self.device, non_blocking=True)
                mb_out_m_g = out_m_g_batch[idx].to(self.device, non_blocking=True)
                mb_c_g = c_g_batch[idx].to(self.device, non_blocking=True)

                mu, std = self.actor(mb_self, mb_sheep, mb_out, mb_cage, mb_mates, mb_mask)
                dist = Normal(mu, std)
                log_prob = dist.log_prob(mb_act).sum(dim=-1, keepdim=True)
                entropy = dist.entropy().sum(dim=-1).mean()

                ratio = torch.exp(log_prob - mb_old_logp)
                surr1 = ratio * mb_adv
                surr2 = torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param) * mb_adv
                actor_loss = -torch.min(surr1, surr2).mean() - self.entropy_coef * entropy

                self.optimizer_actor.zero_grad(set_to_none=True)
                actor_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
                self.optimizer_actor.step()

                values = self.critic(mb_h_g, mb_m_g, mb_s_g, mb_out_g, mb_out_m_g, mb_c_g)
                value_pred_clipped = mb_old_val + (values - mb_old_val).clamp(-self.clip_param, self.clip_param)
                value_loss_unclipped = F.mse_loss(values, mb_ret, reduction="none")
                value_loss_clipped = F.mse_loss(value_pred_clipped, mb_ret, reduction="none")
                critic_loss = 0.5 * torch.max(value_loss_unclipped, value_loss_clipped).mean()

                self.optimizer_critic.zero_grad(set_to_none=True)
                critic_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                self.optimizer_critic.step()

                last_actor_loss = actor_loss.item()
                last_critic_loss = critic_loss.item()
                last_entropy = entropy.item()

        return {
            "a_loss": last_actor_loss,
            "c_loss": last_critic_loss,
            "entropy": last_entropy,
            "mean_advantage": mean_adv,
            "std_advantage": std_adv,
        }


def collate_batch(samples: List[Tuple]):
    batch_self, batch_sheep, batch_out, batch_cage, batch_mates, batch_mask = [], [], [], [], [], []
    batch_act, batch_ret, batch_adv, batch_logp, batch_val = [], [], [], [], []
    batch_h_g, batch_m_g, batch_s_g, batch_out_g, batch_out_m_g, batch_c_g = [], [], [], [], [], []
    max_mates = 1
    for sample in samples:
        obs = sample[0]
        max_mates = max(max_mates, int(obs["teammates"].shape[0]))

    for sample in samples:
        obs, act, ret, adv, logp, val, h_g, m_g, s_g, out_g, out_m_g, c_g = sample
        batch_self.append(obs["self"])
        batch_sheep.append(obs["sheep"])
        batch_out.append(obs["outliers"].reshape(-1))
        batch_cage.append(obs["cage"])

        mates = obs["teammates"]
        mask = obs["mask"]
        padded_mates = np.zeros((max_mates, 4), dtype=np.float32)
        padded_mask = np.zeros((max_mates,), dtype=np.float32)
        mate_n = min(mates.shape[0], max_mates)
        padded_mates[:mate_n] = mates[:mate_n]
        padded_mask[:mate_n] = mask[:mate_n]
        batch_mates.append(padded_mates)
        batch_mask.append(padded_mask)

        batch_act.append(act)
        batch_ret.append(ret)
        batch_adv.append(adv)
        batch_logp.append(logp)
        batch_val.append(val)

        h_pad = np.zeros((MAX_HERDERS_LIMIT, 4), dtype=np.float32)
        m_pad = np.zeros((MAX_HERDERS_LIMIT,), dtype=np.float32)
        n = min(h_g.shape[0], MAX_HERDERS_LIMIT)
        h_pad[:n] = h_g[:n]
        m_pad[:n] = m_g[:n]
        batch_h_g.append(h_pad)
        batch_m_g.append(m_pad)
        batch_s_g.append(s_g)
        batch_out_g.append(out_g)
        batch_out_m_g.append(out_m_g)
        batch_c_g.append(c_g)

    return (
        torch.tensor(np.array(batch_self), dtype=torch.float32),
        torch.tensor(np.array(batch_sheep), dtype=torch.float32),
        torch.tensor(np.array(batch_out), dtype=torch.float32),
        torch.tensor(np.array(batch_cage), dtype=torch.float32),
        torch.tensor(np.array(batch_mates), dtype=torch.float32),
        torch.tensor(np.array(batch_mask), dtype=torch.float32),
        torch.tensor(np.array(batch_act), dtype=torch.float32),
        torch.tensor(np.array(batch_ret), dtype=torch.float32),
        torch.tensor(np.array(batch_adv), dtype=torch.float32),
        torch.tensor(np.array(batch_logp), dtype=torch.float32),
        torch.tensor(np.array(batch_val), dtype=torch.float32),
        torch.tensor(np.array(batch_h_g), dtype=torch.float32),
        torch.tensor(np.array(batch_m_g), dtype=torch.float32),
        torch.tensor(np.array(batch_s_g), dtype=torch.float32),
        torch.tensor(np.array(batch_out_g), dtype=torch.float32),
        torch.tensor(np.array(batch_out_m_g), dtype=torch.float32),
        torch.tensor(np.array(batch_c_g), dtype=torch.float32),
    )


def compute_returns_and_store(traj: List[Dict[str, Any]], agent: PPOAgent, buffer: List[Tuple]) -> None:
    if not traj:
        return
    rewards = [item["rew"] for item in traj]
    values = [item["val"] for item in traj]
    gae = 0.0
    returns = [0.0] * len(traj)
    advantages = [0.0] * len(traj)

    for t in reversed(range(len(traj))):
        next_value = 0.0 if t == len(traj) - 1 else values[t + 1]
        delta = rewards[t] + agent.gamma * next_value - values[t]
        gae = delta + agent.gamma * agent.gae_lambda * gae
        advantages[t] = gae
        returns[t] = gae + values[t]

    for t, item in enumerate(traj):
        buffer.append((
            item["obs"], item["act"], returns[t], advantages[t], item["logp"], item["val"],
            item["h_g"], item["m_g"], item["s_g"], item["out_g"], item["out_m_g"], item["c_g"],
        ))


def covariance_ellipse_from_core(core_positions: np.ndarray, n_std: float = 2.0):
    if core_positions.shape[0] < 2:
        return None
    centroid = core_positions.mean(axis=0)
    centered = core_positions - centroid[None, :]
    cov = np.cov(centered.T, bias=True)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]
    eigvals = np.maximum(eigvals, 1e-8)
    width = 2.0 * n_std * np.sqrt(eigvals[0])
    height = 2.0 * n_std * np.sqrt(eigvals[1])
    angle = np.degrees(np.arctan2(eigvecs[1, 0], eigvecs[0, 0]))
    return centroid, width, height, angle


def render_frame(env: HerdingSkillEnv, episode_idx: int, step_idx: int, info: Dict[str, Any]) -> np.ndarray:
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
    ax.grid(True, linestyle="--", alpha=0.25)

    goal_tol = float(env.env.goal_tolreance)
    ax.add_patch(Circle((goal[0], goal[1]), goal_tol, fill=False, linestyle="--", linewidth=2.0, edgecolor="green"))

    core_positions = part["core_positions"]
    outlier_positions = part["outlier_positions"]
    if core_positions.shape[0] > 0:
        ax.scatter(core_positions[:, 0], core_positions[:, 1], s=24, marker="o", label="core", alpha=0.9)
    if outlier_positions.shape[0] > 0:
        ax.scatter(outlier_positions[:, 0], outlier_positions[:, 1], s=42, marker="x", linewidths=2.0, label="outlier", alpha=0.95)

    if dog_positions.shape[0] > 0:
        ax.scatter(dog_positions[:, 0], dog_positions[:, 1], s=80, marker="^", label="herder", alpha=0.95)

    core_centroid = metrics["core_centroid"]
    ax.scatter([core_centroid[0]], [core_centroid[1]], s=70, marker="*", label="core_centroid", alpha=0.95)

    ellipse = covariance_ellipse_from_core(core_positions, n_std=2.0)
    if ellipse is not None:
        centroid, width, height, angle = ellipse
        ax.add_patch(Ellipse(xy=centroid, width=width, height=height, angle=angle, fill=False, linewidth=2.0, linestyle="-"))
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
            ax.add_patch(Circle(
                (float(group_pos[0, 0]), float(group_pos[0, 1])),
                0.35,
                fill=False,
                linestyle="--",
                linewidth=1.5,
                edgecolor="tab:orange",
            ))

    if metrics["max_radius"] > 1e-6:
        intrusion_radius = metrics["max_radius"] + env.intrusion_margin
        ax.add_patch(Circle((core_centroid[0], core_centroid[1]), intrusion_radius, fill=False, linestyle=":", linewidth=1.5))

    title = f"{env.task.upper()} | ep {episode_idx} | step {step_idx}"
    if info.get("success", False):
        title += " | success"
    ax.set_title(title)

    text_lines = [
        f"core_count: {core_positions.shape[0]}",
        f"outlier_count: {outlier_positions.shape[0]}",
        f"outlier_groups: {int(metrics.get('outlier_group_count', len(part.get('outlier_group_positions', []))))}",
        f"core_goal_dist: {metrics['goal_dist']:.2f}",
        f"core_max_radius: {metrics['max_radius']:.2f}",
    ]
    if "reward_components_raw" in info:
        rc = info["reward_components_raw"]
        text_lines.extend([
            f"reward_total: {rc.get('total', 0.0):.2f}",
            f"intrusion: {rc.get('mean_intrusion', 0.0):.2f}",
        ])
    ax.text(1.02, 0.98, "\n".join(text_lines), transform=ax.transAxes, va="top", fontsize=9)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()

    fig.canvas.draw()
    frame = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
    frame = frame.reshape(fig.canvas.get_width_height()[::-1] + (4,))[:, :, :3].copy()
    plt.close(fig)
    return frame


def save_video_from_frames(frames: List[np.ndarray], filename: str, fps: int = 24):
    if not frames:
        return
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    try:
        import cv2
        h, w = frames[0].shape[:2]
        writer = cv2.VideoWriter(filename, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        if not writer.isOpened():
            raise RuntimeError("cv2.VideoWriter failed to open")
        for frame in frames:
            if frame.shape[0] != h or frame.shape[1] != w:
                frame = cv2.resize(frame, (w, h))
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        writer.release()
    except Exception:
        with imageio.get_writer(filename, format="FFMPEG", fps=fps, codec="libx264", quality=8) as writer:
            for frame in frames:
                writer.append_data(frame)


def plot_rewards(reward_data: Dict[str, Any], episode_idx: int, video_dir: str, num_herders: int):
    if "total" not in reward_data or len(reward_data["total"]) == 0:
        return
    steps = np.arange(len(reward_data["total"]))
    fig, ax = plt.subplots(figsize=(10, 6))
    cumulative_total = np.cumsum(reward_data["total"])
    ax.plot(steps, cumulative_total, label="Cumulative Total", color="purple", linewidth=2)
    colors = ["green", "red", "darkred", "blue", "orange", "cyan", "magenta", "brown", "gray"]
    idx = 0
    for key, val in reward_data.items():
        if key in {"total", "total_clipped"}:
            continue
        if len(val) == len(steps):
            cumulative_val = np.cumsum(val)
            ax.plot(steps, cumulative_val, label=key, linestyle="--", color=colors[idx % len(colors)], alpha=0.7)
            idx += 1
    ax.set_title(f"Episode {episode_idx} Cumulative Rewards (N={num_herders})")
    ax.set_xlabel("Step in Episode")
    ax.set_ylabel("Cumulative Reward (Scaled)")
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend(loc="best", fontsize="small")
    plot_filename = os.path.join(video_dir, f"reward_plot_ep_{episode_idx}_N{num_herders}.png")
    plt.savefig(plot_filename)
    plt.close(fig)


def _parse_int_csv(text: str) -> List[int]:
    vals: List[int] = []
    for part in str(text or "").split(","):
        part = part.strip()
        if not part:
            continue
        vals.append(int(part))
    return vals


def _parse_float_csv(text: str) -> List[float]:
    vals: List[float] = []
    for part in str(text or "").split(","):
        part = part.strip()
        if not part:
            continue
        vals.append(float(part))
    return vals


def _parse_collect_case_specs(text: str) -> List[Tuple[int, int, int]]:
    specs: List[Tuple[int, int, int]] = []
    for part in str(text or "").split(","):
        item = part.strip()
        if not item:
            continue
        toks = item.replace(":", "-").split("-")
        if len(toks) < 3:
            raise ValueError(f"Invalid collect case spec '{item}', expected H-S-O.")
        h, s, o = int(toks[0]), int(toks[1]), int(toks[2])
        specs.append((max(1, h), max(1, s), max(1, o)))
    return specs


def build_train_cfg(args) -> Dict[str, int]:
    if args.task == "drive":
        if bool(args.drive_random_cases):
            min_herders = int(args.drive_min_herders)
            max_herders = int(args.drive_max_herders)
            min_sheep = int(args.drive_min_sheep)
            max_sheep = int(args.drive_max_sheep)
            if min_herders > max_herders:
                min_herders, max_herders = max_herders, min_herders
            if min_sheep > max_sheep:
                min_sheep, max_sheep = max_sheep, min_sheep
            cfg = {
                "task": "drive",
                "drive_random_cases": True,
                "min_herders": max(1, min_herders),
                "max_herders": max(1, max_herders),
                "min_sheep": max(1, min_sheep),
                "max_sheep": max(1, max_sheep),
                "num_outliers": 0,
                "curriculum_success_threshold": float(args.curriculum_success_threshold),
                "curriculum_window": int(args.curriculum_window),
                "drive_h1_prob": float(args.drive_h1_prob),
                "drive_large_sheep_prob": float(args.drive_large_sheep_prob),
                "drive_large_sheep_min": int(args.drive_large_sheep_min),
            }
            if str(args.drive_herder_values).strip():
                herder_values = [
                    h for h in _parse_int_csv(args.drive_herder_values)
                    if cfg["min_herders"] <= h <= cfg["max_herders"]
                ]
                if herder_values:
                    cfg["drive_herder_values"] = herder_values
                    weights = _parse_float_csv(args.drive_herder_weights)
                    if len(weights) == len(herder_values) and sum(max(0.0, w) for w in weights) > 0:
                        cfg["drive_herder_weights"] = [max(0.0, w) for w in weights]
            if str(args.drive_sheep_values).strip():
                sheep_values = [
                    s for s in _parse_int_csv(args.drive_sheep_values)
                    if cfg["min_sheep"] <= s <= cfg["max_sheep"]
                ]
                if sheep_values:
                    cfg["drive_sheep_values"] = sheep_values
                    weights = _parse_float_csv(args.drive_sheep_weights)
                    if len(weights) == len(sheep_values) and sum(max(0.0, w) for w in weights) > 0:
                        cfg["drive_sheep_weights"] = [max(0.0, w) for w in weights]
            if str(args.drive_outlier_values).strip():
                outlier_values = [max(0, int(o)) for o in _parse_int_csv(args.drive_outlier_values)]
                if outlier_values:
                    cfg["drive_outlier_values"] = outlier_values
                    weights = _parse_float_csv(args.drive_outlier_weights)
                    if len(weights) == len(outlier_values) and sum(max(0.0, w) for w in weights) > 0:
                        cfg["drive_outlier_weights"] = [max(0.0, w) for w in weights]
            return cfg
        level = int(args.drive_level)
        level = max(0, min(level, len(DRIVE_LEVELS) - 1))
        return {
            "task": "drive",
            "drive_level": level,
            "curriculum_success_threshold": float(args.curriculum_success_threshold),
            "curriculum_window": int(args.curriculum_window),
        }

    if args.min_sheep is None:
        args.min_sheep = 5
    if args.max_sheep is None:
        args.max_sheep = 20
    if args.num_outliers_min is None:
        args.num_outliers_min = 1
    if args.num_outliers_max is None:
        args.num_outliers_max = 5
    if bool(args.collect_random_cases):
        min_herders = int(args.collect_min_herders)
        max_herders = int(args.collect_max_herders)
        min_sheep = int(args.min_sheep)
        max_sheep = int(args.max_sheep)
        if min_herders > max_herders:
            min_herders, max_herders = max_herders, min_herders
        if min_sheep > max_sheep:
            min_sheep, max_sheep = max_sheep, min_sheep
        cfg = {
            "task": "collect",
            "collect_random_cases": True,
            "min_herders": max(1, min_herders),
            "max_herders": max(1, max_herders),
            "min_sheep": max(1, min_sheep),
            "max_sheep": max(1, max_sheep),
            "num_outliers_min": int(args.num_outliers_min),
            "num_outliers_max": int(args.num_outliers_max),
        }
        if str(args.collect_herder_values).strip():
            herder_values = [
                h for h in _parse_int_csv(args.collect_herder_values)
                if cfg["min_herders"] <= h <= cfg["max_herders"]
            ]
            if herder_values:
                cfg["collect_herder_values"] = herder_values
                weights = _parse_float_csv(args.collect_herder_weights)
                if len(weights) == len(herder_values) and sum(max(0.0, w) for w in weights) > 0:
                    cfg["collect_herder_weights"] = [max(0.0, w) for w in weights]
        if str(args.collect_sheep_values).strip():
            sheep_values = [
                s for s in _parse_int_csv(args.collect_sheep_values)
                if cfg["min_sheep"] <= s <= cfg["max_sheep"]
            ]
            if sheep_values:
                cfg["collect_sheep_values"] = sheep_values
                weights = _parse_float_csv(args.collect_sheep_weights)
                if len(weights) == len(sheep_values) and sum(max(0.0, w) for w in weights) > 0:
                    cfg["collect_sheep_weights"] = [max(0.0, w) for w in weights]
        if str(args.collect_outlier_group_values).strip():
            group_values = [max(1, int(o)) for o in _parse_int_csv(args.collect_outlier_group_values)]
            if group_values:
                cfg["collect_outlier_group_values"] = group_values
                weights = _parse_float_csv(args.collect_outlier_group_weights)
                if len(weights) == len(group_values) and sum(max(0.0, w) for w in weights) > 0:
                    cfg["collect_outlier_group_weights"] = [max(0.0, w) for w in weights]
        if str(getattr(args, "collect_case_specs", "")).strip():
            cases = [
                (h, s, o)
                for h, s, o in _parse_collect_case_specs(args.collect_case_specs)
                if cfg["min_herders"] <= h <= cfg["max_herders"] and cfg["min_sheep"] <= s <= cfg["max_sheep"]
            ]
            if cases:
                cfg["collect_case_specs"] = cases
    else:
        cfg = {
            "task": "collect",
            "num_herders": int(args.num_herders),
            "min_sheep": int(args.min_sheep),
            "max_sheep": int(args.max_sheep),
            "num_outliers_min": int(args.num_outliers_min),
            "num_outliers_max": int(args.num_outliers_max),
        }
    if bool(args.use_outlier_groups):
        cfg.update(
            use_outlier_groups=True,
            num_outlier_groups_min=int(args.num_outlier_groups_min),
            num_outlier_groups_max=int(args.num_outlier_groups_max),
            outlier_group_size_min=int(args.outlier_group_size_min),
            outlier_group_size_max=int(args.outlier_group_size_max),
        )
    return cfg


def add_scaling_cfg(train_cfg: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    train_cfg["reward_profile"] = str(getattr(args, "reward_profile", "counterfactual") or "counterfactual").strip().lower()
    if bool(args.scale_env_by_sheep):
        train_cfg.update(
            scale_env_by_sheep=True,
            base_sheep=int(args.base_sheep),
            base_arena_size=float(args.base_arena_size),
            base_goal_radius=float(args.base_goal_radius),
            arena_scale_power=float(args.arena_scale_power),
            goal_scale_power=float(args.goal_scale_power),
            goal_radius_extra_per_sheep=float(args.goal_radius_extra_per_sheep),
        )
    if bool(args.random_cluster_std):
        lo = float(args.cluster_std_min)
        hi = float(args.cluster_std_max)
        if lo > hi:
            lo, hi = hi, lo
        train_cfg.update(
            random_cluster_std=True,
            cluster_std_min=max(0.05, lo),
            cluster_std_max=max(0.05, hi),
        )
    if args.task == "drive":
        train_cfg.update(
            drive_elongation_penalty=float(args.drive_elongation_penalty),
            drive_spread_reward=float(args.drive_spread_reward),
            drive_mean_goal_progress_reward=float(args.drive_mean_goal_progress_reward),
            drive_tail_goal_progress_reward=float(args.drive_tail_goal_progress_reward),
            drive_outside_goal_progress_reward=float(args.drive_outside_goal_progress_reward),
            drive_reference_residual=bool(getattr(args, "drive_reference_residual", False)),
            reference_residual_gain=float(getattr(args, "reference_residual_gain", 0.10)),
        )
    else:
        train_cfg.update(
            collect_outlier_approach_weight=(
                None if args.collect_outlier_approach_weight is None else float(args.collect_outlier_approach_weight)
            ),
            collect_outlier_recovery_weight=(
                None if args.collect_outlier_recovery_weight is None else float(args.collect_outlier_recovery_weight)
            ),
            collect_intrusion_outer_weight=(
                None if args.collect_intrusion_outer_weight is None else float(args.collect_intrusion_outer_weight)
            ),
            collect_intrusion_inner_weight=(
                None if args.collect_intrusion_inner_weight is None else float(args.collect_intrusion_inner_weight)
            ),
            collect_positioning_reward=float(args.collect_positioning_reward),
            collect_positioning_behind_dist=float(args.collect_positioning_behind_dist),
            collect_positioning_lateral_weight=float(args.collect_positioning_lateral_weight),
            collect_reference_residual=bool(getattr(args, "collect_reference_residual", False)),
            collect_target_cage_obs=bool(getattr(args, "collect_target_cage_obs", False)),
            collect_target_mode=str(getattr(args, "collect_target_mode", "shared_farthest")),
            per_agent_credit_rewards=bool(getattr(args, "per_agent_credit_rewards", False)),
            reference_residual_gain=float(getattr(args, "reference_residual_gain", 0.10)),
        )
    return train_cfg


def scaled_reset_fields(train_cfg: Dict[str, Any], num_sheep: int) -> Dict[str, float]:
    if not bool(train_cfg.get("scale_env_by_sheep", False)):
        return {}
    ratio = max(float(num_sheep) / float(train_cfg.get("base_sheep", 20)), 1e-6)
    arena_scale = max(1.0, ratio ** float(train_cfg.get("arena_scale_power", 0.55)))
    goal_scale = max(1.0, ratio ** float(train_cfg.get("goal_scale_power", 0.45)))
    goal_extra = max(0.0, float(num_sheep) - float(train_cfg.get("base_sheep", 20))) * max(
        0.0, float(train_cfg.get("goal_radius_extra_per_sheep", 0.0))
    )
    return {
        "arena_size": float(train_cfg.get("base_arena_size", 15.0)) * arena_scale,
        "goal_radius": float(train_cfg.get("base_goal_radius", 3.0)) * goal_scale + goal_extra,
    }


def with_scaled_reset_fields(reset_args: Dict[str, Any], train_cfg: Dict[str, Any]) -> Dict[str, Any]:
    reset_args.update(scaled_reset_fields(train_cfg, int(reset_args["num_sheep"])))
    if bool(train_cfg.get("random_cluster_std", False)):
        reset_args["cluster_std"] = random.uniform(float(train_cfg["cluster_std_min"]), float(train_cfg["cluster_std_max"]))
    return reset_args


def sample_reset_args(train_cfg: Dict[str, int]) -> Dict[str, int]:
    if train_cfg["task"] == "drive":
        if bool(train_cfg.get("drive_random_cases", False)):
            min_herders = int(train_cfg["min_herders"])
            max_herders = int(train_cfg["max_herders"])
            herder_values = train_cfg.get("drive_herder_values")
            if herder_values:
                herder_weights = train_cfg.get("drive_herder_weights")
                if herder_weights:
                    num_herders = int(random.choices(herder_values, weights=herder_weights, k=1)[0])
                else:
                    num_herders = int(random.choice(herder_values))
            elif min_herders <= 1 <= max_herders and random.random() < float(train_cfg.get("drive_h1_prob", 0.0)):
                num_herders = 1
            else:
                num_herders = random.randint(min_herders, max_herders)

            min_sheep = int(train_cfg["min_sheep"])
            max_sheep = int(train_cfg["max_sheep"])
            sheep_values = train_cfg.get("drive_sheep_values")
            if sheep_values:
                sheep_weights = train_cfg.get("drive_sheep_weights")
                if sheep_weights:
                    num_sheep = int(random.choices(sheep_values, weights=sheep_weights, k=1)[0])
                else:
                    num_sheep = int(random.choice(sheep_values))
            else:
                large_min = max(min_sheep, min(max_sheep, int(train_cfg.get("drive_large_sheep_min", max_sheep))))
                if random.random() < float(train_cfg.get("drive_large_sheep_prob", 0.0)):
                    num_sheep = random.randint(large_min, max_sheep)
                else:
                    num_sheep = random.randint(min_sheep, max_sheep)
            outlier_values = train_cfg.get("drive_outlier_values")
            if outlier_values:
                outlier_weights = train_cfg.get("drive_outlier_weights")
                if outlier_weights:
                    num_outliers = int(random.choices(outlier_values, weights=outlier_weights, k=1)[0])
                else:
                    num_outliers = int(random.choice(outlier_values))
                num_outliers = max(0, min(int(num_outliers), max(0, int(num_sheep) - 1)))
            else:
                num_outliers = int(train_cfg.get("num_outliers", 0))
            return with_scaled_reset_fields({
                "num_herders": num_herders,
                "num_sheep": num_sheep,
                "num_outliers": num_outliers,
                "curriculum_level": int(DRIVE_LEVELS[-1]["level"]),
            }, train_cfg)
        level_cfg = DRIVE_LEVELS[int(train_cfg["drive_level"])]
        return with_scaled_reset_fields({
            "num_herders": int(level_cfg["num_herders"]),
            "num_sheep": random.randint(int(level_cfg["min_sheep"]), int(level_cfg["max_sheep"])),
            "num_outliers": int(level_cfg["num_outliers"]),
            "curriculum_level": int(level_cfg["level"]),
        }, train_cfg)
    collect_case_specs = train_cfg.get("collect_case_specs")
    fixed_num_groups = None
    if collect_case_specs:
        num_herders, num_sheep, fixed_num_groups = random.choice(collect_case_specs)
        num_herders = int(num_herders)
        num_sheep = int(num_sheep)
    elif bool(train_cfg.get("collect_random_cases", False)):
        herder_values = train_cfg.get("collect_herder_values")
        if herder_values:
            herder_weights = train_cfg.get("collect_herder_weights")
            if herder_weights:
                num_herders = int(random.choices(herder_values, weights=herder_weights, k=1)[0])
            else:
                num_herders = int(random.choice(herder_values))
        else:
            num_herders = random.randint(int(train_cfg["min_herders"]), int(train_cfg["max_herders"]))
        sheep_values = train_cfg.get("collect_sheep_values")
        if sheep_values:
            sheep_weights = train_cfg.get("collect_sheep_weights")
            if sheep_weights:
                num_sheep = int(random.choices(sheep_values, weights=sheep_weights, k=1)[0])
            else:
                num_sheep = int(random.choice(sheep_values))
        else:
            num_sheep = random.randint(train_cfg["min_sheep"], train_cfg["max_sheep"])
    else:
        num_herders = train_cfg["num_herders"]
        num_sheep = random.randint(train_cfg["min_sheep"], train_cfg["max_sheep"])

    if fixed_num_groups is not None:
        num_groups = int(fixed_num_groups)
    elif bool(train_cfg.get("use_outlier_groups", False)) and bool(train_cfg.get("collect_random_cases", False)) and train_cfg.get("collect_outlier_group_values"):
        group_values = [int(x) for x in train_cfg["collect_outlier_group_values"]]
        group_weights = train_cfg.get("collect_outlier_group_weights")
        if group_weights:
            num_groups = int(random.choices(group_values, weights=group_weights, k=1)[0])
        else:
            num_groups = int(random.choice(group_values))
    else:
        num_groups = random.randint(
            int(train_cfg["num_outlier_groups_min"]),
            int(train_cfg["num_outlier_groups_max"]),
        ) if bool(train_cfg.get("use_outlier_groups", False)) else 0

    return with_scaled_reset_fields({
        "num_herders": num_herders,
        "num_sheep": num_sheep,
        **(
            {
                "num_outlier_groups": int(num_groups),
                "outlier_group_size_min": int(train_cfg["outlier_group_size_min"]),
                "outlier_group_size_max": int(train_cfg["outlier_group_size_max"]),
                "num_outliers": int(train_cfg["num_outlier_groups_max"]),
            }
            if bool(train_cfg.get("use_outlier_groups", False))
            else {
                "num_outliers": random.randint(train_cfg["num_outliers_min"], train_cfg["num_outliers_max"]),
            }
        ),
    }, train_cfg)


def current_num_herders(train_cfg: Dict[str, int]) -> int:
    if train_cfg["task"] == "drive":
        if bool(train_cfg.get("drive_random_cases", False)):
            return int(train_cfg["min_herders"])
        return int(DRIVE_LEVELS[int(train_cfg["drive_level"])]["num_herders"])
    if bool(train_cfg.get("collect_random_cases", False)):
        return int(train_cfg["min_herders"])
    return int(train_cfg["num_herders"])


def maybe_advance_drive_curriculum(train_cfg: Dict[str, int], success_queue: deque) -> bool:
    if train_cfg.get("task") != "drive":
        return False
    if bool(train_cfg.get("drive_random_cases", False)):
        return False
    if int(train_cfg["drive_level"]) >= len(DRIVE_LEVELS) - 1:
        return False
    min_window = min(int(train_cfg.get("curriculum_window", 200)), success_queue.maxlen or 200)
    if len(success_queue) < min_window:
        return False
    success_rate = float(np.mean(success_queue))
    if success_rate < float(train_cfg.get("curriculum_success_threshold", 0.95)):
        return False
    train_cfg["drive_level"] = int(train_cfg["drive_level"]) + 1
    success_queue.clear()
    level_cfg = DRIVE_LEVELS[int(train_cfg["drive_level"])]
    print(
        "*** DRIVE CURRICULUM ADVANCED *** "
        f"level={level_cfg['level']} | H={level_cfg['num_herders']} | "
        f"S={level_cfg['min_sheep']}-{level_cfg['max_sheep']}"
    )
    return True


def evaluate_and_save_video(
    agent,
    episode_idx: int,
    video_dir: str,
    task: str,
    train_cfg: Dict[str, int],
    arena_size: float,
    max_episode_steps: int,
    video_max_steps: int,
    video_stride: int,
    is_initial: bool = False,
    drive_reference_residual: bool = False,
    collect_reference_residual: bool = False,
    reference_residual_gain: float = 0.10,
) -> bool:
    reset_args = sample_reset_args(train_cfg)
    level_msg = f", L={reset_args.get('curriculum_level')}" if task == "drive" else ""
    print(
        f"Eval episode {episode_idx} | "
        f"N={reset_args['num_herders']}, S={reset_args['num_sheep']}, O={reset_args['num_outliers']}{level_msg}"
    )

    env = HerdingSkillEnv(
        task=task,
        num_herders=reset_args["num_herders"],
        arena_size=arena_size,
        max_steps=max_episode_steps,
        drive_elongation_penalty=float(train_cfg.get("drive_elongation_penalty", 0.0)),
        drive_spread_reward=float(train_cfg.get("drive_spread_reward", 80.0)),
        drive_mean_goal_progress_reward=float(train_cfg.get("drive_mean_goal_progress_reward", 0.0)),
            drive_tail_goal_progress_reward=float(train_cfg.get("drive_tail_goal_progress_reward", 0.0)),
            drive_outside_goal_progress_reward=float(train_cfg.get("drive_outside_goal_progress_reward", 0.0)),
            collect_outlier_approach_weight=train_cfg.get("collect_outlier_approach_weight", None),
            collect_outlier_recovery_weight=train_cfg.get("collect_outlier_recovery_weight", None),
            collect_intrusion_outer_weight=train_cfg.get("collect_intrusion_outer_weight", None),
            collect_intrusion_inner_weight=train_cfg.get("collect_intrusion_inner_weight", None),
            collect_positioning_reward=float(train_cfg.get("collect_positioning_reward", 0.0)),
            collect_positioning_behind_dist=float(train_cfg.get("collect_positioning_behind_dist", 1.4)),
            collect_positioning_lateral_weight=float(train_cfg.get("collect_positioning_lateral_weight", 0.7)),
            reward_profile=str(train_cfg.get("reward_profile", "counterfactual")),
        )
    obs_list = env.reset(**reset_args)

    reward_data: Dict[str, List[float]] = {}
    frames: List[np.ndarray] = []
    success = False
    info: Dict[str, Any] = {"success": False, "reward_components": {}, "reward_components_raw": {}}
    done = False
    steps = 0

    video_limit = min(env.max_steps, int(video_max_steps))
    render_stride = max(1, int(video_stride))
    frames.append(render_frame(env, episode_idx, steps, info))
    while not done and steps < video_limit:
        policy_obs_list = obs_list
        ref_actions = None
        if bool(drive_reference_residual) and task == "drive":
            policy_obs_list, ref_actions = env.drive_reference_residual_context()
        elif bool(collect_reference_residual) and task == "collect":
            policy_obs_list, ref_actions = env.collect_reference_residual_context(
                target_mode=str(train_cfg.get("collect_target_mode", "shared_farthest"))
            )
        elif bool(train_cfg.get("collect_target_cage_obs", False)) and task == "collect":
            policy_obs_list, _ = env.collect_reference_residual_context(
                target_mode=str(train_cfg.get("collect_target_mode", "shared_farthest"))
            )
        actions_list, _, _, _ = agent.select_action_batch([policy_obs_list], deterministic=True)
        env_actions = actions_list[0]
        if ref_actions is not None:
            env_actions = np.clip(ref_actions + float(reference_residual_gain) * env_actions, -1.0, 1.0).astype(np.float32)
        obs_list, _, done, info = env.step(env_actions)
        steps += 1
        if steps % render_stride == 0 or done or steps == video_limit:
            frames.append(render_frame(env, episode_idx, steps, info))

        if "reward_components" in info:
            if not reward_data:
                for k in info["reward_components"].keys():
                    reward_data[k] = []
                reward_data["total"] = []
            reward_data["total"].append(info["reward_components"]["total_clipped"])
            for key, val in info["reward_components"].items():
                if key in reward_data:
                    reward_data[key].append(val)

        if info.get("success", False):
            success = True

    level_part = f"_L{reset_args.get('curriculum_level')}" if task == "drive" else ""
    filename = os.path.join(video_dir, f"ep_{episode_idx}{level_part}_N{reset_args['num_herders']}_S{reset_args['num_sheep']}_O{reset_args['num_outliers']}.mp4")
    try:
        save_video_from_frames(frames, filename, fps=24)
        print(f"Saved video: {filename}")
    except Exception as e:
        print(f"Failed to save video {filename}: {e}")

    if not is_initial:
        plot_rewards(reward_data, episode_idx, video_dir, reset_args["num_herders"])
    return success


def save_checkpoint(agent: PPOAgent, path: str, ep: int, step: int, task: str, train_cfg: Dict[str, int]):
    ckpt = {
        "actor": agent.actor.state_dict(),
        "critic": agent.critic.state_dict(),
        "optimizer_actor": agent.optimizer_actor.state_dict(),
        "optimizer_critic": agent.optimizer_critic.state_dict(),
        "ep": ep,
        "step": step,
        "task": task,
        "train_cfg": train_cfg,
    }
    if bool(train_cfg.get("drive_reference_residual", False)) or bool(train_cfg.get("collect_reference_residual", False)):
        ckpt["behavior"] = "collect" if bool(train_cfg.get("collect_reference_residual", False)) else "drive"
        ckpt["residual_gain"] = float(train_cfg.get("reference_residual_gain", 0.10))
        ckpt["output"] = "reference_residual"
    torch.save(ckpt, path)


def load_state(module: nn.Module, state_dict: Dict[str, torch.Tensor]):
    own = module.state_dict()
    compatible = {}
    for k, v in state_dict.items():
        k2 = k[len("module."):] if k.startswith("module.") else k
        if k2 in own and own[k2].shape == v.shape:
            compatible[k2] = v
    own.update(compatible)
    module.load_state_dict(own)


def run_training():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, choices=["drive", "collect"], required=True)
    parser.add_argument("--load_model", type=str, default="")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--num_envs", type=int, default=128)
    parser.add_argument("--buffer_size", type=int, default=32768)
    parser.add_argument("--eval_every", type=int, default=1000)
    parser.add_argument("--log_every", type=int, default=500)
    parser.add_argument("--max_steps", type=float, default=2e12)
    parser.add_argument("--num_herders", type=int, default=1)
    parser.add_argument("--min_sheep", type=int, default=None)
    parser.add_argument("--max_sheep", type=int, default=None)
    parser.add_argument("--num_outliers_min", type=int, default=None)
    parser.add_argument("--num_outliers_max", type=int, default=None)
    parser.add_argument("--use_outlier_groups", action="store_true")
    parser.add_argument("--num_outlier_groups_min", type=int, default=1)
    parser.add_argument("--num_outlier_groups_max", type=int, default=3)
    parser.add_argument("--outlier_group_size_min", type=int, default=1)
    parser.add_argument("--outlier_group_size_max", type=int, default=5)
    parser.add_argument("--drive_random_cases", action="store_true")
    parser.add_argument("--drive_min_herders", type=int, default=1)
    parser.add_argument("--drive_max_herders", type=int, default=3)
    parser.add_argument("--drive_min_sheep", type=int, default=10)
    parser.add_argument("--drive_max_sheep", type=int, default=50)
    parser.add_argument("--drive_h1_prob", type=float, default=0.0, help="Optional oversampling probability for H=1 in drive_random_cases.")
    parser.add_argument("--drive_large_sheep_prob", type=float, default=0.0, help="Optional oversampling probability for large-sheep drive cases.")
    parser.add_argument("--drive_large_sheep_min", type=int, default=40, help="Lower sheep count used by drive_large_sheep_prob.")
    parser.add_argument("--drive_herder_values", type=str, default="", help="Optional comma-separated herder counts sampled for drive_random_cases.")
    parser.add_argument("--drive_herder_weights", type=str, default="", help="Optional comma-separated sampling weights matching drive_herder_values.")
    parser.add_argument("--drive_sheep_values", type=str, default="", help="Optional comma-separated sheep counts sampled for drive_random_cases.")
    parser.add_argument("--drive_sheep_weights", type=str, default="", help="Optional comma-separated sampling weights matching drive_sheep_values.")
    parser.add_argument("--drive_outlier_values", type=str, default="", help="Optional comma-separated outlier counts sampled for drive_random_cases.")
    parser.add_argument("--drive_outlier_weights", type=str, default="", help="Optional comma-separated sampling weights matching drive_outlier_values.")
    parser.add_argument("--collect_random_cases", action="store_true")
    parser.add_argument("--collect_min_herders", type=int, default=1)
    parser.add_argument("--collect_max_herders", type=int, default=3)
    parser.add_argument("--collect_herder_values", type=str, default="", help="Optional comma-separated herder counts sampled for collect_random_cases.")
    parser.add_argument("--collect_herder_weights", type=str, default="", help="Optional comma-separated sampling weights matching collect_herder_values.")
    parser.add_argument("--collect_sheep_values", type=str, default="", help="Optional comma-separated sheep counts sampled for collect_random_cases.")
    parser.add_argument("--collect_sheep_weights", type=str, default="", help="Optional comma-separated sampling weights matching collect_sheep_values.")
    parser.add_argument("--collect_outlier_group_values", type=str, default="", help="Optional comma-separated outlier group counts sampled for collect_random_cases.")
    parser.add_argument("--collect_outlier_group_weights", type=str, default="", help="Optional comma-separated sampling weights matching collect_outlier_group_values.")
    parser.add_argument("--collect_case_specs", type=str, default="", help="Optional comma-separated H-S-O group cases sampled directly for collect_random_cases.")
    parser.add_argument("--arena_size", type=float, default=15.0)
    parser.add_argument("--scale_env_by_sheep", action="store_true")
    parser.add_argument("--base_sheep", type=int, default=20)
    parser.add_argument("--base_arena_size", type=float, default=15.0)
    parser.add_argument("--base_goal_radius", type=float, default=3.0)
    parser.add_argument("--arena_scale_power", type=float, default=0.55)
    parser.add_argument("--goal_scale_power", type=float, default=0.45)
    parser.add_argument("--goal_radius_extra_per_sheep", type=float, default=0.0)
    parser.add_argument("--random_cluster_std", action="store_true")
    parser.add_argument("--cluster_std_min", type=float, default=0.6)
    parser.add_argument("--cluster_std_max", type=float, default=0.6)
    parser.add_argument("--drive_elongation_penalty", type=float, default=0.0)
    parser.add_argument("--drive_spread_reward", type=float, default=80.0)
    parser.add_argument("--drive_mean_goal_progress_reward", type=float, default=0.0)
    parser.add_argument("--drive_tail_goal_progress_reward", type=float, default=0.0)
    parser.add_argument("--drive_outside_goal_progress_reward", type=float, default=0.0)
    parser.add_argument("--drive_reference_residual", action="store_true", help="Train Drive as residual around the real-data reference-frame target.")
    parser.add_argument("--collect_reference_residual", action="store_true", help="Train Collect as residual around the real-data reference-frame target.")
    parser.add_argument("--collect_target_cage_obs", action="store_true", help="For Collect, feed the collect target in the cage observation but keep direct policy actions (no residual reference action).")
    parser.add_argument("--collect_target_mode", type=str, default="shared_farthest", choices=["shared_farthest", "ranked_farthest", "nearest", "nearest_unique"], help="Target-cage assignment mode for Collect observation conditioning.")
    parser.add_argument("--per_agent_credit_rewards", action="store_true", help="Use each Herder's counterfactual environment reward for PPO samples instead of the team-mean reward.")
    parser.add_argument("--reward_profile", type=str, default="counterfactual", choices=["counterfactual", "delta"], help="Dense reward profile: counterfactual removes Herder(s); delta uses before/after metric changes only.")
    parser.add_argument("--reference_residual_gain", type=float, default=0.10, help="Gain for residual action added to the normalized reference point.")
    parser.add_argument("--collect_outlier_approach_weight", type=float, default=None)
    parser.add_argument("--collect_outlier_recovery_weight", type=float, default=None)
    parser.add_argument("--collect_intrusion_outer_weight", type=float, default=None)
    parser.add_argument("--collect_intrusion_inner_weight", type=float, default=None)
    parser.add_argument("--collect_positioning_reward", type=float, default=0.0)
    parser.add_argument("--collect_positioning_behind_dist", type=float, default=1.4)
    parser.add_argument("--collect_positioning_lateral_weight", type=float, default=0.7)
    parser.add_argument("--max_episode_steps", type=int, default=1000)
    parser.add_argument("--drive_level", type=int, default=0, help="Drive curriculum start level: 0 or 1.")
    parser.add_argument("--curriculum_success_threshold", type=float, default=0.90)
    parser.add_argument("--curriculum_window", type=int, default=200)
    parser.add_argument("--run_name", type=str, default="")
    parser.add_argument("--use_wandb", action="store_true")
    parser.add_argument("--video_max_steps", type=int, default=360)
    parser.add_argument("--video_stride", type=int, default=3)
    parser.add_argument("--disable_train_videos", action="store_true", help="Skip video rendering during PPO training/eval checkpoints.")
    parser.add_argument("--preserve_loaded_log_std", action="store_true", help="Keep checkpoint actor.log_std when resuming training.")
    parser.add_argument("--skip_optimizer_load", action="store_true", help="Do not restore Adam state when fine-tuning from a checkpoint.")
    parser.add_argument("--zero_init_actor_mu", action="store_true", help="Zero the actor mean head before training; useful for residual policies around a reference controller.")
    parser.add_argument("--reinit_loaded_actor_mu_std", type=float, default=None, help="After loading a checkpoint, reinitialize only the actor mean head with this orthogonal gain.")
    parser.add_argument("--init_log_std", type=float, default=None, help="Initial actor log_std for fresh training or when not preserving loaded log_std.")
    parser.add_argument("--entropy_coef_start", type=float, default=None)
    parser.add_argument("--entropy_coef_min", type=float, default=None)
    parser.add_argument("--entropy_decay_steps", type=float, default=None)
    args = parser.parse_args()

    train_cfg = add_scaling_cfg(build_train_cfg(args), args)
    print(f"*** TASK: {args.task} ***")
    print(f"Train setting: {train_cfg}")

    agent = PPOAgent(task=args.task, actor_lr=args.lr, critic_lr=args.lr)
    if args.zero_init_actor_mu:
        agent.zero_init_actor_mu()
    if args.init_log_std is not None:
        with torch.no_grad():
            agent.actor.log_std.fill_(float(args.init_log_std))
    if args.entropy_coef_start is not None:
        agent.entropy_coef_start = float(args.entropy_coef_start)
        agent.entropy_coef = float(args.entropy_coef_start)
    if args.entropy_coef_min is not None:
        agent.entropy_coef_min = float(args.entropy_coef_min)
    if args.entropy_decay_steps is not None:
        agent.entropy_decay_steps = int(args.entropy_decay_steps)
    for param_group in agent.optimizer_actor.param_groups:
        param_group["lr"] = args.lr
    for param_group in agent.optimizer_critic.param_groups:
        param_group["lr"] = args.lr

    print(f"Optimization config | entropy_start={agent.entropy_coef_start:.4f} | entropy_min={agent.entropy_coef_min:.4f} | entropy_decay_steps={agent.entropy_decay_steps} | update_epochs={agent.update_epochs} | minibatch={agent.minibatch_size}")

    global_step = 0
    if args.load_model:
        print(f"Loading model from {args.load_model}...")
        ckpt = torch.load(args.load_model, map_location=agent.device)
        if "actor" in ckpt:
            load_state(agent.actor, ckpt["actor"])
        if "critic" in ckpt:
            load_state(agent.critic, ckpt["critic"])
        if (not args.skip_optimizer_load) and "optimizer_actor" in ckpt:
            try:
                agent.optimizer_actor.load_state_dict(ckpt["optimizer_actor"])
            except Exception as e:
                print(f"Skip loading actor optimizer: {e}")
        if (not args.skip_optimizer_load) and "optimizer_critic" in ckpt:
            try:
                agent.optimizer_critic.load_state_dict(ckpt["optimizer_critic"])
            except Exception as e:
                print(f"Skip loading critic optimizer: {e}")
        if args.skip_optimizer_load:
            print("Skipping optimizer state load for fine-tuning.")
        if "step" in ckpt:
            global_step = ckpt["step"]
            print(f"Restored global_step: {global_step}")
        print("Model loaded successfully.")
        for param_group in agent.optimizer_actor.param_groups:
            param_group["lr"] = args.lr
        for param_group in agent.optimizer_critic.param_groups:
            param_group["lr"] = args.lr
        if args.preserve_loaded_log_std:
            print("Preserving loaded actor.log_std.")
        else:
            with torch.no_grad():
                agent.actor.log_std.fill_(float(args.init_log_std) if args.init_log_std is not None else 0.0)
        if args.reinit_loaded_actor_mu_std is not None:
            agent.reinit_actor_mu(float(args.reinit_loaded_actor_mu_std))
            print(f"Reinitialized loaded actor mean head with std={float(args.reinit_loaded_actor_mu_std):.4g}.")

    run_id = args.run_name.strip() if args.run_name.strip() else f"{args.task}_{int(time.time())}"
    video_dir = os.path.join("videos", run_id)
    model_dir = os.path.join("models", run_id)
    os.makedirs(video_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    use_wandb = bool(args.use_wandb and _HAS_WANDB)
    if args.use_wandb and not _HAS_WANDB:
        print("W&B requested but unavailable; continuing without W&B.")
    if use_wandb:
        wandb.init(project="herding_skill_train", name=f"run_{run_id}", config=vars(args))

    if bool(args.disable_train_videos):
        print("\n*** Skipping Initial Video Evaluation (--disable_train_videos) ***")
    else:
        print("\n*** Running Initial Evaluation ***")
        evaluate_and_save_video(
            agent,
            0,
            video_dir,
            args.task,
            train_cfg,
            args.arena_size,
            args.max_episode_steps,
            args.video_max_steps,
            args.video_stride,
            is_initial=True,
            drive_reference_residual=bool(args.drive_reference_residual),
            collect_reference_residual=bool(args.collect_reference_residual),
            reference_residual_gain=float(args.reference_residual_gain),
        )

    ep = 0
    last_eval_ep = 0
    success_queue = deque(maxlen=int(args.curriculum_window))
    buffer: List[Tuple] = []
    initial_num_herders = current_num_herders(train_cfg)

    envs = ParallelEnv([
        lambda task=args.task, num_herders=initial_num_herders, arena_size=args.arena_size, max_steps=args.max_episode_steps,
        drive_elongation_penalty=float(train_cfg.get("drive_elongation_penalty", 0.0)),
        drive_spread_reward=float(train_cfg.get("drive_spread_reward", 80.0)),
        drive_mean_goal_progress_reward=float(train_cfg.get("drive_mean_goal_progress_reward", 0.0)),
        drive_tail_goal_progress_reward=float(train_cfg.get("drive_tail_goal_progress_reward", 0.0)),
        drive_outside_goal_progress_reward=float(train_cfg.get("drive_outside_goal_progress_reward", 0.0)),
        collect_outlier_approach_weight=train_cfg.get("collect_outlier_approach_weight", None),
        collect_outlier_recovery_weight=train_cfg.get("collect_outlier_recovery_weight", None),
        collect_intrusion_outer_weight=train_cfg.get("collect_intrusion_outer_weight", None),
        collect_intrusion_inner_weight=train_cfg.get("collect_intrusion_inner_weight", None),
        collect_positioning_reward=float(train_cfg.get("collect_positioning_reward", 0.0)),
        collect_positioning_behind_dist=float(train_cfg.get("collect_positioning_behind_dist", 1.4)),
        collect_positioning_lateral_weight=float(train_cfg.get("collect_positioning_lateral_weight", 0.7)):
        HerdingSkillEnv(
            task=task,
            num_herders=num_herders,
            arena_size=arena_size,
            max_steps=max_steps,
            drive_elongation_penalty=drive_elongation_penalty,
            drive_spread_reward=drive_spread_reward,
            drive_mean_goal_progress_reward=drive_mean_goal_progress_reward,
            drive_tail_goal_progress_reward=drive_tail_goal_progress_reward,
            drive_outside_goal_progress_reward=drive_outside_goal_progress_reward,
            collect_outlier_approach_weight=collect_outlier_approach_weight,
            collect_outlier_recovery_weight=collect_outlier_recovery_weight,
            collect_intrusion_outer_weight=collect_intrusion_outer_weight,
            collect_intrusion_inner_weight=collect_intrusion_inner_weight,
            collect_positioning_reward=collect_positioning_reward,
            collect_positioning_behind_dist=collect_positioning_behind_dist,
            collect_positioning_lateral_weight=collect_positioning_lateral_weight,
            reward_profile=str(train_cfg.get("reward_profile", "counterfactual")),
        )
        for _ in range(args.num_envs)
    ])
    reset_args_list = [sample_reset_args(train_cfg) for _ in range(args.num_envs)]
    obs_lists = envs.reset(reset_args_list)
    use_per_agent_credit = bool(getattr(args, "per_agent_credit_rewards", False)) and args.task == "collect"
    env_trajectories = (
        [[[] for _ in obs_list] for obs_list in obs_lists]
        if use_per_agent_credit
        else [[] for _ in range(args.num_envs)]
    )
    ep_rewards = np.zeros(args.num_envs, dtype=np.float32)
    ep_lens = np.zeros(args.num_envs, dtype=np.int32)

    while global_step < args.max_steps:
        policy_obs_lists = obs_lists
        ref_actions_list = None
        if bool(args.drive_reference_residual) and args.task == "drive":
            ref_context = envs.drive_reference_residual_context(range(args.num_envs))
            policy_obs_lists = [item[0] for item in ref_context]
            ref_actions_list = [item[1] for item in ref_context]
        elif bool(args.collect_reference_residual) and args.task == "collect":
            ref_context = envs.collect_reference_residual_context(
                range(args.num_envs),
                target_mode=str(train_cfg.get("collect_target_mode", "shared_farthest")),
            )
            policy_obs_lists = [item[0] for item in ref_context]
            ref_actions_list = [item[1] for item in ref_context]
        elif bool(getattr(args, "collect_target_cage_obs", False)) and args.task == "collect":
            ref_context = envs.collect_reference_residual_context(
                range(args.num_envs),
                target_mode=str(train_cfg.get("collect_target_mode", "shared_farthest")),
            )
            policy_obs_lists = [item[0] for item in ref_context]
        actions_list, log_probs_list, values_list, global_infos = agent.select_action_batch(policy_obs_lists)
        env_actions_list = actions_list
        if ref_actions_list is not None:
            env_actions_list = [
                np.clip(ref + float(args.reference_residual_gain) * act, -1.0, 1.0).astype(np.float32)
                for ref, act in zip(ref_actions_list, actions_list)
            ]
        envs.step_async(range(args.num_envs), env_actions_list)
        results = envs.step_wait(range(args.num_envs))

        for i, (res, actions, log_probs, value, g_info) in enumerate(zip(results, actions_list, log_probs_list, values_list, global_infos)):
            next_obs, reward, done, info = res
            h_g, m_g, s_g, out_g, out_m_g, c_g = g_info
            current_obs_list = policy_obs_lists[i]

            per_agent_rewards = None
            if use_per_agent_credit:
                per_agent_rewards = np.asarray(
                    info.get("per_agent_total_clipped", np.full((len(current_obs_list),), reward, dtype=np.float32)),
                    dtype=np.float32,
                )

            for k in range(len(current_obs_list)):
                sample_item = {
                    "obs": current_obs_list[k],
                    "act": actions[k],
                    "logp": log_probs[k],
                    "val": value,
                    "rew": float(per_agent_rewards[k]) if per_agent_rewards is not None and k < len(per_agent_rewards) else reward,
                    "h_g": h_g,
                    "m_g": m_g,
                    "s_g": s_g,
                    "out_g": out_g,
                    "out_m_g": out_m_g,
                    "c_g": c_g,
                }
                if use_per_agent_credit:
                    env_trajectories[i][k].append(sample_item)
                else:
                    env_trajectories[i].append(sample_item)

            obs_lists[i] = next_obs
            ep_rewards[i] += reward
            ep_lens[i] += 1
            global_step += 1

            if done:
                ep += 1
                if use_per_agent_credit:
                    for agent_traj in env_trajectories[i]:
                        compute_returns_and_store(agent_traj, agent, buffer)
                    env_trajectories[i] = []
                else:
                    compute_returns_and_store(env_trajectories[i], agent, buffer)
                    env_trajectories[i] = []
                success_queue.append(1 if info.get("success", False) else 0)
                advanced = maybe_advance_drive_curriculum(train_cfg, success_queue)

                if ep % args.log_every == 0:
                    success_rate = np.mean(success_queue) if len(success_queue) > 0 else 0.0
                    num_h = len(current_obs_list)
                    level_info = f" | L={train_cfg.get('drive_level')}" if args.task == "drive" else ""
                    print(f"Ep {ep} | Step {global_step}{level_info} | N={num_h} | Rew: {ep_rewards[i]:.2f} | SuccRate: {success_rate:.2f}")
                    if use_wandb:
                        log_dict = {
                            "reward": float(ep_rewards[i]),
                            "ep_len": int(ep_lens[i]),
                            "global_step": int(global_step),
                            "success_rate": float(success_rate),
                            "num_herders_ep": int(num_h),
                            "actor_lr": agent.optimizer_actor.param_groups[0]["lr"],
                            "critic_lr": agent.optimizer_critic.param_groups[0]["lr"],
                            "entropy_coef": agent.entropy_coef,
                        }
                        if args.task == "drive":
                            log_dict["drive_level"] = int(train_cfg["drive_level"])
                            log_dict["drive_curriculum_advanced"] = 1 if advanced else 0
                        if "reward_components_raw" in info:
                            for k, v in info["reward_components_raw"].items():
                                log_dict[f"episode_end/{k}"] = float(v)
                        wandb.log(log_dict)

                ep_rewards[i] = 0.0
                ep_lens[i] = 0
                new_obs = envs.reset_one(i, sample_reset_args(train_cfg))
                obs_lists[i] = new_obs
                if use_per_agent_credit:
                    env_trajectories[i] = [[] for _ in new_obs]

        if len(buffer) >= args.buffer_size:
            update_metrics = agent.update(buffer, global_step, target_batch_size=args.buffer_size)
            if update_metrics is not None and use_wandb:
                wandb.log(update_metrics)
            buffer.clear()

        if ep - last_eval_ep >= args.eval_every:
            last_eval_ep = ep
            eval_success = False
            if bool(args.disable_train_videos):
                print(f"--- Skipping video eval at Ep {ep} (--disable_train_videos) ---")
            else:
                print(f"--- Running Eval at Ep {ep} ---")
                eval_success = evaluate_and_save_video(
                    agent,
                    ep,
                    video_dir,
                    args.task,
                    train_cfg,
                    args.arena_size,
                    args.max_episode_steps,
                    args.video_max_steps,
                    args.video_stride,
                    drive_reference_residual=bool(args.drive_reference_residual),
                    collect_reference_residual=bool(args.collect_reference_residual),
                    reference_residual_gain=float(args.reference_residual_gain),
                )
            if use_wandb and not bool(args.disable_train_videos):
                wandb.log({"eval_success": 1 if eval_success else 0})
            ckpt_path = os.path.join(model_dir, f"checkpoint_{ep}.pt")
            save_checkpoint(agent, ckpt_path, ep, global_step, args.task, train_cfg)
            print(f"Saved model to {ckpt_path}")

    envs.close()


if __name__ == "__main__":
    try:
        mp.set_start_method("spawn", force=True)
        mp.set_sharing_strategy("file_system")
    except RuntimeError as e:
        print(f"Warning: {e}")
    run_training()
