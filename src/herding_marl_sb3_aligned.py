import argparse
import os
import random
import sys
import time
from collections import deque
from typing import Any, Dict, List, Tuple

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
    _HAS_WANDB = True
except Exception:
    _HAS_WANDB = False

MAX_HERDERS_LIMIT = 5
OUTLIER_KMAX = 2
OUTLIER_SLOT_DIM = 4
SCALE_FACTOR = 0.1

MIN_SHEEP_COUNT = 20
MAX_SHEEP_COUNT = 30

CURRICULUM_LEVELS = [
    {"min_h": 1, "max_h": 1, "min_s": 1, "max_s": 20, "outliers": 0, "thresh": 0.85, "desc": "Phase 0: 1 Herder vs 1-20 Sheep (No Outliers)"},
    {"min_h": 2, "max_h": 2, "min_s": 10, "max_s": 30, "outliers": 0, "thresh": 0.90, "desc": "Phase 1: 2 Herders Coordination (No Outliers)"},
    {"min_h": 2, "max_h": 3, "min_s": 20, "max_s": 40, "outliers": 0, "thresh": 0.92, "desc": "Phase 2: 2-3 Herders, Larger Flocks (No Outliers)"},
    {"min_h": 2, "max_h": 3, "min_s": 20, "max_s": 40, "outliers": 5, "thresh": 0.95, "desc": "Phase 3: Collecting Outliers (Delayed)"},
]


class CurriculumManager:
    def __init__(self):
        self.levels = CURRICULUM_LEVELS
        self.current_level_idx = 0

    def get_current_range_h(self):
        lvl = self.levels[self.current_level_idx]
        return lvl["min_h"], lvl["max_h"]

    def get_current_range_s(self):
        lvl = self.levels[self.current_level_idx]
        return lvl["min_s"], lvl["max_s"]

    def get_current_outliers(self):
        return self.levels[self.current_level_idx].get("outliers", 0)

    def get_current_desc(self):
        return self.levels[self.current_level_idx]["desc"]


class DriveEnvAligned:
    """Baseline drive environment and reward, but observation keys are aligned with collect env.
    Outlier-related tensors are zero-padded so drive/collect share exactly the same network interface.
    """

    def __init__(self, num_herders: int = 2, arena_size: float = 15.0):
        self.arena_size = arena_size
        self.num_herders = num_herders
        self.max_steps = 1000
        self.env = None
        self.curriculum_level = 0

        self.env_config = {
            "arena_length": self.arena_size,
            "arena_width": self.arena_size,
            "num_sheep": 30,
            "robot_distance_between_wheels": 0.2,
            "robot_wheel_radius": 0.1,
            "max_wheel_velocity": 8.0,
            "action_mode": "point",
            "cluster_std": 0.6,
            "min_sheep_count": 30,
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

        self.success = False
        self.step_count = 0
        self.prev_in_goal_count = 0
        self.prev_dist_sheep_to_goal = 0.0
        self.prev_dist_herders_to_sheep = 0.0

    def _snapshot_env_state(self):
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

    def _restore_env_state(self, state):
        for r, snap in zip(self.env.robots, state["robots"]):
            r.x, r.y, r.theta = snap[0], snap[1], snap[2]
            r.prev_velocity = snap[3].copy()
        self.env.active_sheep_count = state["active_sheep_count"]
        self.env.gcm = None if state["gcm"] is None else np.copy(state["gcm"])
        np.random.set_state(state["np_state"])
        random.setstate(state["py_state"])

    def reset(self, num_herders=None, num_sheep=None, curriculum_level=None, num_outliers=None):
        self.step_count = 0
        self.success = False
        self.prev_in_goal_count = 0

        if curriculum_level is not None:
            self.curriculum_level = curriculum_level

        self.w_flock_spread = self.base_w_flock_spread
        self.env_config["cluster_std"] = 0.4 if self.curriculum_level == 0 else 0.6

        recreate = False
        if self.env is None:
            recreate = True
        elif num_herders is not None and num_herders != self.num_herders:
            recreate = True
        elif num_sheep is not None and num_sheep != self.env_config["num_sheep"]:
            recreate = True

        if recreate:
            if num_herders is not None:
                self.num_herders = num_herders
            if num_sheep is not None:
                self.env_config["num_sheep"] = num_sheep
                self.env_config["min_sheep_count"] = num_sheep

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

        reset_options = {}
        if num_outliers is not None:
            reset_options["num_outliers"] = num_outliers
        elif 0 <= self.curriculum_level < len(CURRICULUM_LEVELS):
            reset_options["num_outliers"] = CURRICULUM_LEVELS[self.curriculum_level].get("outliers", 0)

        self.env.reset(options=reset_options)

        gcm = self.env.gcm
        if gcm is None:
            gcm = np.zeros(2)
        goal = np.array(self.env.goal_point)
        dog_positions = np.array([self.env.robots[i].get_state()[:2] for i in range(self.num_herders)])
        self.prev_dist_sheep_to_goal = float(np.linalg.norm(gcm - goal))
        self.prev_dist_herders_to_sheep = float(np.sum(np.linalg.norm(dog_positions - gcm, axis=1)))
        return self._get_observations()

    def step(self, actions):
        flat_actions = actions.flatten().astype(np.float32)
        base_state = self._snapshot_env_state()
        goal = np.array(self.env.goal_point)

        self._restore_env_state(base_state)
        for i in range(self.num_herders):
            r = self.env.robots[i]
            r.x = 1e6
            r.y = 1e6
            r.theta = 0.0
            r.prev_velocity[:] = 0.0
        cf_actions = np.zeros_like(flat_actions)
        self.env.step(cf_actions)
        cf_gcm = self.env.gcm if self.env.gcm is not None else np.zeros(2)
        cf_dist = float(np.linalg.norm(cf_gcm - goal))
        cf_feats = self.env._collect_flock_features()
        if len(cf_feats) >= 9:
            cf_spread_max = float(np.sqrt(cf_feats[7] ** 2 + cf_feats[8] ** 2))
        else:
            cf_spread_max = float(cf_feats[3] * 2.0)

        self._restore_env_state(base_state)
        self.env.step(flat_actions)
        self.step_count += 1

        gcm = self.env.gcm if self.env.gcm is not None else np.zeros(2)
        dog_positions = np.array([self.env.robots[i].get_state()[:2] for i in range(self.num_herders)])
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
        dist_herders_to_sheep = float(np.sum(np.linalg.norm(dog_positions - gcm, axis=1)))

        done = False
        terminal_reward = 0.0
        coll_reward = 0.0
        step_reward = self.w_step
        push_reward = 0.0
        approach_reward = 0.0
        sheep_in_goal_reward = 0.0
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
            cf_push_delta = cf_dist - dist_sheep_to_goal
            push_reward = self.alpha_sheep_push * cf_push_delta

            approach_delta = self.prev_dist_herders_to_sheep - dist_herders_to_sheep
            approach_reward = self.beta_dog_approach * approach_delta

            delta_in_goal = in_goal_count - self.prev_in_goal_count
            sheep_in_goal_reward = delta_in_goal * self.w_sheep_in_goal

            flock_features = self.env._collect_flock_features()
            if len(flock_features) >= 9:
                fx, fy = flock_features[7], flock_features[8]
                max_radius = float(np.sqrt(fx * fx + fy * fy))
            else:
                max_radius = float(flock_features[3] * 2.0)

            spread_delta = cf_spread_max - max_radius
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

        reward = terminal_reward + step_reward + coll_reward + push_reward + approach_reward + sheep_in_goal_reward + shape_penalty + spread_penalty + intrusion_penalty
        self.prev_dist_sheep_to_goal = dist_sheep_to_goal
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
            "shape_penalty": shape_penalty,
            "spread_penalty": spread_penalty,
            "intrusion_penalty": intrusion_penalty,
            "cf_dist": cf_dist,
            "cf_spread": cf_spread_max,
        }
        info = {
            "success": self.success,
            "task": "drive",
            "in_cage_ratio": in_goal_count / total_sheep if total_sheep > 0 else 0.0,
            "num_herders": self.num_herders,
            "reward_components": {
                "total_clipped": reward_scaled,
                "terminal": terminal_reward * SCALE_FACTOR,
                "step": step_reward * SCALE_FACTOR,
                "collision": coll_reward * SCALE_FACTOR,
                "push_shaping": push_reward * SCALE_FACTOR,
                "approach_shaping": approach_reward * SCALE_FACTOR,
                "sheep_in_goal": sheep_in_goal_reward * SCALE_FACTOR,
                "shape_penalty": shape_penalty * SCALE_FACTOR,
                "spread_penalty": spread_penalty * SCALE_FACTOR,
                "intrusion_penalty": intrusion_penalty * SCALE_FACTOR,
            },
            "reward_components_raw": raw_components,
        }
        return self._get_observations(), reward_scaled, bool(done), info

    def _compute_flock_global_features(self):
        env = self.env
        arena_length = float(env.arena_length)
        arena_width = float(env.arena_width)
        diag = float(np.sqrt(arena_length ** 2 + arena_width ** 2))
        goal = np.array(env.goal_point, dtype=np.float32)

        active_indices = env._get_active_sheep_indices()
        if active_indices:
            sheep_positions = np.array([env.robots[idx].get_state()[:2] for idx in active_indices], dtype=np.float32)
            gcm = sheep_positions.mean(axis=0)
            rel_to_gcm = sheep_positions - gcm[None, :]
            radii = np.linalg.norm(rel_to_gcm, axis=1)
            mean_radius = float(radii.mean())
            std_radius = float(radii.std())
            if sheep_positions.shape[0] >= 2:
                cov = np.cov(rel_to_gcm.T, bias=True)
                cov_xx = float(cov[0, 0])
                cov_xy = float(cov[0, 1])
                cov_yy = float(cov[1, 1])
            else:
                cov_xx = cov_xy = cov_yy = 0.0
            order_gcm = np.argsort(radii)
            furthest_rel = rel_to_gcm[order_gcm[-1]] if len(order_gcm) > 0 else np.zeros(2, dtype=np.float32)
        else:
            sheep_positions = np.zeros((0, 2), dtype=np.float32)
            gcm = np.zeros(2, dtype=np.float32)
            rel_to_gcm = np.zeros((0, 2), dtype=np.float32)
            mean_radius = std_radius = 0.0
            cov_xx = cov_xy = cov_yy = 0.0
            order_gcm = np.zeros(0, dtype=np.int64)
            furthest_rel = np.zeros(2, dtype=np.float32)

        flock_vec_base = np.array([
            2.0 * (gcm[0] / arena_length) - 1.0,
            2.0 * (gcm[1] / arena_width) - 1.0,
            np.clip(mean_radius / diag, 0.0, 1.0) * 2.0 - 1.0,
            np.clip(std_radius / diag, 0.0, 1.0) * 2.0 - 1.0,
            np.clip(cov_xx / (diag ** 2), -1.0, 1.0),
            np.clip(cov_xy / (diag ** 2), -1.0, 1.0),
            np.clip(cov_yy / (diag ** 2), -1.0, 1.0),
            np.clip(furthest_rel[0] / arena_length, -1.0, 1.0),
            np.clip(furthest_rel[1] / arena_width, -1.0, 1.0),
        ], dtype=np.float32)

        global_rel_feats = []
        if len(order_gcm) > 0:
            nearest_ids = list(order_gcm[:2])
            farthest_ids = list(order_gcm[::-1][:2])
            for idx in nearest_ids:
                rel = rel_to_gcm[idx]
                global_rel_feats.extend([
                    np.clip(rel[0] / arena_length, -1.0, 1.0),
                    np.clip(rel[1] / arena_width, -1.0, 1.0),
                ])
            while len(global_rel_feats) < 4:
                global_rel_feats.extend([0.0, 0.0])
            for idx in farthest_ids:
                rel = rel_to_gcm[idx]
                global_rel_feats.extend([
                    np.clip(rel[0] / arena_length, -1.0, 1.0),
                    np.clip(rel[1] / arena_width, -1.0, 1.0),
                ])
            while len(global_rel_feats) < 8:
                global_rel_feats.extend([0.0, 0.0])
        else:
            global_rel_feats = [0.0] * 8

        sheep_global = np.concatenate([flock_vec_base, np.array(global_rel_feats, dtype=np.float32)], axis=0)
        cage_global = np.clip(np.array([(goal[0] - gcm[0]) / arena_length, (goal[1] - gcm[1]) / arena_width], dtype=np.float32), -1.0, 1.0)
        zeros_out = np.zeros((OUTLIER_KMAX, OUTLIER_SLOT_DIM), dtype=np.float32)
        zeros_mask = np.zeros((OUTLIER_KMAX,), dtype=np.float32)
        return {
            "goal": goal,
            "arena_length": arena_length,
            "arena_width": arena_width,
            "gcm": gcm.astype(np.float32),
            "sheep_positions": sheep_positions,
            "order_gcm": order_gcm,
            "flock_vec_base": flock_vec_base,
            "sheep_global": sheep_global.astype(np.float32),
            "cage_global": cage_global.astype(np.float32),
            "outliers_global": zeros_out,
            "outlier_mask": zeros_mask,
        }

    def _get_observations(self):
        env = self.env
        dog_states = [env.robots[i].get_state() for i in range(env.num_sheepdogs)]
        shared = self._compute_flock_global_features()
        goal = shared["goal"]
        arena_length = shared["arena_length"]
        arena_width = shared["arena_width"]
        sheep_positions = shared["sheep_positions"]
        order_gcm = shared["order_gcm"]
        flock_vec_base = shared["flock_vec_base"]
        sheep_global = shared["sheep_global"]
        cage_global = shared["cage_global"]
        outliers_global = shared["outliers_global"]
        outlier_mask = shared["outlier_mask"]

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
            if sheep_positions.shape[0] > 0:
                rel_vecs = sheep_positions - np.array([x, y], dtype=np.float32)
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
                farthest_ids = list(order_gcm[::-1][:2])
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
            flock_vec = np.concatenate([flock_vec_base, np.array(rel_feats, dtype=np.float32)], axis=0)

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
                "sheep": flock_vec.astype(np.float32),
                "sheep_global": sheep_global.copy(),
                "outliers": np.zeros((OUTLIER_KMAX, OUTLIER_SLOT_DIM), dtype=np.float32),
                "outliers_global": outliers_global.copy(),
                "outlier_mask": outlier_mask.copy(),
                "cage": cage_vec.astype(np.float32),
                "cage_global": cage_global.copy(),
                "teammates": teammates_arr,
                "mask": mask,
            })
        return observations


class CollectEnvAligned:
    """Skill collect environment and reward, with event_ctx removed.
    Outlier handling stays exactly explicit and separate from main flock.
    """

    OUTLIER_KMAX = OUTLIER_KMAX
    OUTLIER_SLOT_DIM = OUTLIER_SLOT_DIM

    def __init__(self, task: str = "collect", num_herders: int = 1, arena_size: float = 15.0, max_steps: int = 1000):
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

        self.beta_approach_core = 10.0
        self.alpha_core_progress = 80.0
        self.alpha_core_compact = 25.0
        self.alpha_outlier_recovery = 120.0
        self.beta_outlier_approach = 10.0

        self.w_intrusion_outer = 0.1
        self.w_intrusion_inner = 1.0
        self.intrusion_margin = 0.15

        self.outlier_nn_threshold = 1.25
        self.outlier_core_absorb_threshold = 1.70
        self.outlier_core_absorb_max_frac = 0.08
        self.outlier_return_threshold = 0.90

        self.success = False
        self.step_count = 0
        self.prev_in_goal_count = 0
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
        comp_sizes = np.array([len(c) for c in components], dtype=np.int64) if components else np.zeros((0,), dtype=np.int64)

        if n <= 2 or len(components) <= 1:
            core_idx = np.arange(n, dtype=np.int64)
            outlier_idx = np.zeros((0,), dtype=np.int64)
            outlier_components = []
        else:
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

        if len(outlier_group_centroids) > 0:
            outlier_group_centroids = np.stack(outlier_group_centroids, axis=0).astype(np.float32)
            outlier_group_sizes = np.array(outlier_group_sizes, dtype=np.float32)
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

    def _get_state_summary(self) -> Dict[str, Any]:
        goal = np.array(self.env.goal_point, dtype=np.float32)
        sheep_positions, sheep_ids = self._get_active_sheep_positions()
        part = self._partition_flock(sheep_positions, sheep_ids)
        metrics = self._core_metrics(part, goal)
        dog_positions = np.array([self.env.robots[i].get_state()[:2] for i in range(self.num_herders)], dtype=np.float32)
        return {"goal": goal, "partition": part, "metrics": metrics, "dog_positions": dog_positions}

    def _clip_point_to_arena(self, point: np.ndarray, margin: float = 0.8) -> np.ndarray:
        return np.array([
            np.clip(point[0], margin, self.env.arena_length - margin),
            np.clip(point[1], margin, self.env.arena_width - margin),
        ], dtype=np.float32)

    def _set_robot_xy(self, robot_idx: int, pos: np.ndarray) -> None:
        r = self.env.robots[robot_idx]
        r.x = float(pos[0])
        r.y = float(pos[1])
        if hasattr(r, "prev_velocity"):
            r.prev_velocity[:] = 0.0

    def _enforce_single_outlier_group(self, group_size: int) -> Dict[str, Any]:
        active_indices = self.env._get_active_sheep_indices()
        if len(active_indices) <= 1:
            self.env.gcm = None if len(active_indices) == 0 else np.array(self.env.robots[active_indices[0]].get_state()[:2], dtype=np.float32)
            return self._get_state_summary()

        total = len(active_indices)
        group_size = int(np.clip(group_size, 1, min(5, total - 1)))
        positions = np.array([self.env.robots[idx].get_state()[:2] for idx in active_indices], dtype=np.float32)
        all_centroid = positions.mean(axis=0).astype(np.float32)
        dists = np.linalg.norm(positions - all_centroid[None, :], axis=1)
        out_local = np.argsort(-dists)[:group_size]
        out_set = set(int(i) for i in out_local.tolist())
        outlier_indices = [active_indices[i] for i in range(total) if i in out_set]
        main_indices = [idx for j, idx in enumerate(active_indices) if j not in out_set]

        if len(main_indices) == 0:
            main_indices = active_indices[group_size:]
            outlier_indices = active_indices[:group_size]

        arena_min = float(min(self.env.arena_length, self.env.arena_width))
        margin = 1.25
        min_sep_base = max(4.8, 0.34 * arena_min)
        max_sep_base = max(min_sep_base + 0.9, 0.43 * arena_min)

        main_positions = np.array([self.env.robots[idx].get_state()[:2] for idx in main_indices], dtype=np.float32)
        main_center = main_positions.mean(axis=0).astype(np.float32) if len(main_positions) > 0 else all_centroid.copy()
        main_center = self._clip_point_to_arena(main_center, margin=margin + 0.2)

        def _sample_out_center(center: np.ndarray, min_sep: float, max_sep: float) -> np.ndarray:
            best = None
            best_d = -1.0
            for _ in range(240):
                ang = random.uniform(0.0, 2.0 * np.pi)
                rad = random.uniform(min_sep, max_sep)
                cand = center + np.array([np.cos(ang), np.sin(ang)], dtype=np.float32) * rad
                x_ok = (margin <= cand[0] <= self.env.arena_length - margin)
                y_ok = (margin <= cand[1] <= self.env.arena_width - margin)
                d = float(np.linalg.norm(cand - center))
                if x_ok and y_ok and d >= min_sep:
                    return cand.astype(np.float32)
                cand_clip = self._clip_point_to_arena(cand, margin=margin)
                d_clip = float(np.linalg.norm(cand_clip - center))
                if d_clip > best_d:
                    best_d = d_clip
                    best = cand_clip.astype(np.float32)
            if best is None:
                best = self._clip_point_to_arena(center + np.array([min_sep, 0.0], dtype=np.float32), margin=margin)
            return best.astype(np.float32)

        for attempt in range(28):
            main_std = max(0.16, self.env_config["cluster_std"] * (0.42 - 0.01 * min(attempt, 10)))
            out_std = 0.0 if group_size == 1 else max(0.035, 0.10 - 0.003 * min(attempt, 10))
            min_sep = min_sep_base + 0.12 * min(attempt, 8)
            max_sep = max_sep_base + 0.18 * min(attempt, 8)

            for idx in main_indices:
                pos = main_center + np.random.normal(0.0, main_std, size=2).astype(np.float32)
                self._set_robot_xy(idx, self._clip_point_to_arena(pos, margin=margin))

            out_center = _sample_out_center(main_center, min_sep=min_sep, max_sep=max_sep)

            for idx in outlier_indices:
                if group_size == 1:
                    pos = out_center.copy()
                else:
                    pos = out_center + np.random.normal(0.0, out_std, size=2).astype(np.float32)
                self._set_robot_xy(idx, self._clip_point_to_arena(pos, margin=margin))

            active_positions = np.array([self.env.robots[idx].get_state()[:2] for idx in active_indices], dtype=np.float32)
            self.env.gcm = active_positions.mean(axis=0).astype(np.float32)
            summary = self._get_state_summary()
            group_centroids = summary["partition"].get("outlier_group_centroids", np.zeros((0, 2), dtype=np.float32))
            group_count = int(group_centroids.shape[0])
            sheep_count = int(summary["partition"]["outlier_ids"].shape[0])
            sep_ok = False
            if group_count == 1 and sheep_count == group_size:
                sep_real = float(np.linalg.norm(group_centroids[0] - summary["metrics"]["core_centroid"]))
                sep_ok = sep_real >= (min_sep - 0.15)
            if group_count == 1 and sheep_count == group_size and sep_ok:
                return summary

        active_positions = np.array([self.env.robots[idx].get_state()[:2] for idx in active_indices], dtype=np.float32)
        self.env.gcm = active_positions.mean(axis=0).astype(np.float32)
        return self._get_state_summary()

    def reset(self, num_herders: int = None, num_sheep: int = None, num_outliers: int = None):
        self.step_count = 0
        self.success = False
        self.prev_in_goal_count = 0

        recreate = False
        if self.env is None:
            recreate = True
        elif num_herders is not None and num_herders != self.num_herders:
            recreate = True
        elif num_sheep is not None and num_sheep != self.env_config["num_sheep"]:
            recreate = True

        if recreate:
            if num_herders is not None:
                self.num_herders = num_herders
            if num_sheep is not None:
                self.env_config["num_sheep"] = num_sheep
                self.env_config["min_sheep_count"] = num_sheep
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

        group_size = int(np.clip(1 if num_outliers is None else num_outliers, 1, 5))
        options = {"num_outliers": group_size}
        try:
            self.env.reset(options=options)
        except TypeError:
            self.env.reset()

        summary = self._enforce_single_outlier_group(group_size)
        self.prev_core_centroid = summary["metrics"]["core_centroid"].copy()
        dog_positions = summary["dog_positions"]
        self.prev_dog_to_core_dists = np.linalg.norm(dog_positions - self.prev_core_centroid[None, :], axis=1).astype(np.float32)
        return self._get_observations()

    def step(self, actions: np.ndarray):
        flat_actions = actions.flatten().astype(np.float32)
        base_state = self._snapshot_env_state()
        pre_summary = self._get_state_summary()
        pre_metrics = pre_summary["metrics"]
        pre_outlier_ids = pre_summary["partition"]["outlier_ids"].copy()
        pre_dog_positions = pre_summary["dog_positions"]

        self._restore_env_state(base_state)
        self.env.step(flat_actions)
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
        per_agent_dense = np.zeros((self.num_herders,), dtype=np.float32)

        pre_dog_to_core_dists = np.linalg.norm(pre_dog_positions - pre_metrics["core_centroid"][None, :], axis=1).astype(np.float32)
        curr_dog_to_core_dists = np.linalg.norm(dog_positions - real_metrics["core_centroid"][None, :], axis=1).astype(np.float32)

        if not done:
            for i in range(self.num_herders):
                approach_i = self.beta_approach_core * (float(pre_dog_to_core_dists[i]) - float(curr_dog_to_core_dists[i]))

                self._restore_env_state(base_state)
                cf_actions = flat_actions.copy()
                cf_actions[2 * i:2 * i + 2] = 0.0
                self._remove_herder_for_counterfactual(i)
                self.env.step(cf_actions)
                cf_summary = self._get_state_summary()
                cf_metrics = cf_summary["metrics"]

                actual_core_progress = float(pre_metrics["goal_dist"]) - float(real_metrics["goal_dist"])
                cf_core_progress = float(pre_metrics["goal_dist"]) - float(cf_metrics["goal_dist"])
                core_progress_i = self.alpha_core_progress * (actual_core_progress - cf_core_progress)
                compact_i = self.alpha_core_compact * (float(cf_metrics["max_radius"]) - float(real_metrics["max_radius"]))

                recovery_real = self._tracked_outlier_metric(real_summary, pre_outlier_ids)
                recovery_cf = self._tracked_outlier_metric(cf_summary, pre_outlier_ids)
                recovery_progress_i = self.alpha_outlier_recovery * (recovery_cf - recovery_real)

                outlier_approach_i = 0.0
                if self.task == "collect" and len(pre_outlier_ids) > 0:
                    pre_outlier_dist = self._tracked_dog_to_outlier_metric(pre_summary, pre_outlier_ids, pre_dog_positions[i])
                    real_outlier_dist = self._tracked_dog_to_outlier_metric(real_summary, pre_outlier_ids, dog_positions[i])
                    outlier_approach_i = self.beta_outlier_approach * (pre_outlier_dist - real_outlier_dist)

                intrusion_i = self._core_intrusion_penalty(dog_positions[i], real_metrics["core_centroid"], real_metrics["max_radius"])

                per_agent_approach[i] = approach_i
                per_agent_core_progress[i] = core_progress_i
                per_agent_compact[i] = compact_i
                per_agent_recovery_progress[i] = recovery_progress_i
                per_agent_outlier_approach[i] = outlier_approach_i
                per_agent_collect_dense[i] = recovery_progress_i + outlier_approach_i
                per_agent_intrusion[i] = intrusion_i

                if self.task == "collect":
                    per_agent_dense[i] = outlier_approach_i + recovery_progress_i + intrusion_i
                else:
                    per_agent_dense[i] = approach_i + core_progress_i + compact_i + intrusion_i

            self._restore_env_state(real_state)

        self.prev_in_goal_count = in_goal_count
        self.prev_core_centroid = real_metrics["core_centroid"].copy()
        self.prev_dog_to_core_dists = curr_dog_to_core_dists.astype(np.float32)

        shared_total_raw = shared_sparse_reward + float(per_agent_dense.mean())
        shared_total_scaled = float(np.clip(shared_total_raw * SCALE_FACTOR, -10.0, 10.0))

        info = {
            "success": self.success,
            "task": self.task,
            "recovered_event": recovered_event,
            "goal_event": bool(flock_in_goal),
            "in_cage_ratio": in_goal_count / total_sheep if total_sheep > 0 else 0.0,
            "num_herders": self.num_herders,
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
                "mean_collect_dense": float(per_agent_collect_dense.mean()),
                "mean_intrusion": float(per_agent_intrusion.mean()),
                "core_goal_dist": real_metrics["goal_dist"],
                "core_max_radius": real_metrics["max_radius"],
                "outlier_metric": real_metrics["outlier_metric"],
                "outlier_count": real_metrics["outlier_count"],
            },
        }
        return self._get_observations(), shared_total_scaled, bool(done), info

    def _compute_flock_global_features(self) -> Dict[str, Any]:
        env = self.env
        arena_length = float(env.arena_length)
        arena_width = float(env.arena_width)
        diag = float(np.sqrt(arena_length ** 2 + arena_width ** 2))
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

        sheep_global = np.concatenate([flock_vec_base, np.array(global_rel_feats, dtype=np.float32)], axis=0)
        cage_global = np.clip(np.array([
            (goal[0] - core_centroid[0]) / arena_length,
            (goal[1] - core_centroid[1]) / arena_width,
        ], dtype=np.float32), -1.0, 1.0)
        outlier_slots_global, outlier_mask = self._outlier_slots(part, arena_length, arena_width, diag)
        return {
            "goal": goal,
            "arena_length": arena_length,
            "arena_width": arena_width,
            "diag": diag,
            "core_positions": core_positions,
            "core_centroid": core_centroid,
            "core_order": order_core,
            "flock_vec_base": flock_vec_base,
            "sheep_global": sheep_global.astype(np.float32),
            "cage_global": cage_global.astype(np.float32),
            "outlier_slots_global": outlier_slots_global.astype(np.float32),
            "outlier_mask": outlier_mask.astype(np.float32),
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
            flock_vec = np.concatenate([flock_vec_base, np.array(rel_feats, dtype=np.float32)], axis=0)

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
                "sheep": flock_vec.astype(np.float32),
                "sheep_global": sheep_global.copy(),
                "outliers": outlier_slots_local.copy(),
                "outliers_global": outlier_slots_global.copy(),
                "outlier_mask": outlier_mask.copy(),
                "cage": cage_vec.astype(np.float32),
                "cage_global": cage_global.copy(),
                "teammates": teammates_arr,
                "mask": mask,
            })
        return observations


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

    def close(self):
        for remote in self.remotes:
            remote.send(("close", None))
        for p in self.ps:
            p.join()


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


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
    def __init__(self, hidden_dim: int = 64):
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
        combined = torch.cat([pooled_herders, h_sheep, pooled_out, h_cage], dim=1)
        return self.value_head(combined)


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
        pad_len = max_mates - mates.shape[0]
        if pad_len > 0:
            mates_padded = np.concatenate([mates, np.zeros((pad_len, mates.shape[1]), dtype=np.float32)], axis=0)
            mask_padded = np.concatenate([mask, np.zeros(pad_len, dtype=np.float32)], axis=0)
        else:
            mates_padded = mates
            mask_padded = mask
        batch_mates.append(mates_padded)
        batch_mask.append(mask_padded)

    return (
        torch.tensor(np.array(batch_self), dtype=torch.float32, device=device),
        torch.tensor(np.array(batch_sheep), dtype=torch.float32, device=device),
        torch.tensor(np.array(batch_out), dtype=torch.float32, device=device),
        torch.tensor(np.array(batch_cage), dtype=torch.float32, device=device),
        torch.tensor(np.array(batch_mates), dtype=torch.float32, device=device),
        torch.tensor(np.array(batch_mask), dtype=torch.float32, device=device),
    )


class PPOAgent:
    def __init__(self, actor_lr: float = 3e-4, critic_lr: float = 3e-4):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._actor = BranchedActor().to(self.device)
        self._critic = BranchedCritic().to(self.device)

        if torch.cuda.device_count() > 1:
            print(f"[PPOAgent] Detected {torch.cuda.device_count()} GPUs, using nn.DataParallel.")
            self.actor = nn.DataParallel(self._actor)
            self.critic = nn.DataParallel(self._critic)
        else:
            self.actor = self._actor
            self.critic = self._critic

        self.optimizer_actor = optim.Adam(self.actor.parameters(), lr=actor_lr, eps=1e-5)
        self.optimizer_critic = optim.Adam(self.critic.parameters(), lr=critic_lr, eps=1e-5)

        self.gamma = 0.99
        self.gae_lambda = 0.95
        self.clip_param = 0.2
        self.max_grad_norm = 0.5
        self.entropy_coef = 0.05
        self.entropy_coef_min = 0.005
        self.entropy_decay_steps = 2_000_000

    def select_action_batch(self, list_of_obs_lists, deterministic: bool = False):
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
        self.entropy_coef = 0.05 * (1.0 - frac) + self.entropy_coef_min * frac

        dataset_size = obs_self.size(0)
        batch_size = min(4096, dataset_size)
        last_actor_loss = 0.0
        last_critic_loss = 0.0
        last_entropy = 0.0

        for _ in range(10):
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
    max_mates = max(sample[0]["teammates"].shape[0] for sample in samples)
    batch_self, batch_sheep, batch_out, batch_cage, batch_mates, batch_mask = [], [], [], [], [], []
    batch_act, batch_ret, batch_adv, batch_logp, batch_val = [], [], [], [], []
    batch_h_g, batch_m_g, batch_s_g, batch_out_g, batch_out_m_g, batch_c_g = [], [], [], [], [], []

    for sample in samples:
        obs, act, ret, adv, logp, val, h_g, m_g, s_g, out_g, out_m_g, c_g = sample
        batch_self.append(obs["self"])
        batch_sheep.append(obs["sheep"])
        batch_out.append(obs["outliers"].reshape(-1))
        batch_cage.append(obs["cage"])

        mates = obs["teammates"]
        mask = obs["mask"]
        pad_len = max_mates - mates.shape[0]
        if pad_len > 0:
            mates_padded = np.concatenate([mates, np.zeros((pad_len, mates.shape[1]), dtype=np.float32)], axis=0)
            mask_padded = np.concatenate([mask, np.zeros(pad_len, dtype=np.float32)], axis=0)
        else:
            mates_padded = mates
            mask_padded = mask
        batch_mates.append(mates_padded)
        batch_mask.append(mask_padded)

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


def render_collect_frame(env: CollectEnvAligned, episode_idx: int, step_idx: int, info: Dict[str, Any]) -> np.ndarray:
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




def render_drive_frame(env: DriveEnvAligned, episode_idx: int, step_idx: int, info: Dict[str, Any]) -> np.ndarray:
    shared = env._compute_flock_global_features()
    sheep_positions = shared["sheep_positions"]
    gcm = shared["gcm"]
    goal = shared["goal"]
    arena_length = float(env.env.arena_length)
    arena_width = float(env.env.arena_width)
    dog_positions = np.array([env.env.robots[i].get_state()[:2] for i in range(env.num_herders)], dtype=np.float32)

    fig, ax = plt.subplots(figsize=(7, 7), dpi=120)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_xlim(0, arena_length)
    ax.set_ylim(0, arena_width)
    ax.set_aspect("equal")
    ax.grid(True, linestyle="--", alpha=0.25)

    goal_tol = float(env.env.goal_tolreance)
    ax.add_patch(Circle((goal[0], goal[1]), goal_tol, fill=False, linestyle="--", linewidth=2.0, edgecolor="green"))

    if sheep_positions.shape[0] > 0:
        ax.scatter(sheep_positions[:, 0], sheep_positions[:, 1], s=24, marker="o", label="sheep", alpha=0.9)
    if dog_positions.shape[0] > 0:
        ax.scatter(dog_positions[:, 0], dog_positions[:, 1], s=80, marker="^", label="herder", alpha=0.95)
    ax.scatter([gcm[0]], [gcm[1]], s=70, marker="*", label="gcm", alpha=0.95)

    ellipse = covariance_ellipse_from_core(sheep_positions, n_std=2.0)
    max_radius = 0.0
    if sheep_positions.shape[0] > 0:
        rel = sheep_positions - gcm[None, :]
        max_radius = float(np.linalg.norm(rel, axis=1).max())
    if ellipse is not None:
        centroid, width, height, angle = ellipse
        ax.add_patch(Ellipse(xy=centroid, width=width, height=height, angle=angle, fill=False, linewidth=2.0, linestyle="-"))
    if max_radius > 1e-6:
        intrusion_radius = max_radius + 0.2
        ax.add_patch(Circle((gcm[0], gcm[1]), intrusion_radius, fill=False, linestyle=":", linewidth=1.5))

    title = f"DRIVE | ep {episode_idx} | step {step_idx}"
    if info.get("success", False):
        title += " | success"
    ax.set_title(title)

    goal_dist = float(np.linalg.norm(gcm - goal))
    text_lines = [
        f"sheep_count: {sheep_positions.shape[0]}",
        f"goal_dist: {goal_dist:.2f}",
        f"max_radius: {max_radius:.2f}",
    ]
    if "reward_components_raw" in info:
        rc = info["reward_components_raw"]
        text_lines.extend([
            f"reward_total: {rc.get('total', 0.0):.2f}",
            f"spread_penalty: {rc.get('spread_penalty', 0.0):.2f}",
            f"intrusion_penalty: {rc.get('intrusion_penalty', 0.0):.2f}",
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
    with imageio.get_writer(filename, fps=fps, codec="libx264", quality=8) as writer:
        for frame in frames:
            writer.append_data(frame)


def plot_rewards(reward_data: Dict[str, Any], episode_idx: int, video_dir: str, num_herders: int, title_prefix: str):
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
    ax.set_title(f"{title_prefix} Episode {episode_idx} Cumulative Rewards (N={num_herders})")
    ax.set_xlabel("Step in Episode")
    ax.set_ylabel("Cumulative Reward (Scaled)")
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend(loc="best", fontsize="small")
    plot_filename = os.path.join(video_dir, f"reward_plot_ep_{episode_idx}_N{num_herders}.png")
    plt.savefig(plot_filename)
    plt.close(fig)


def build_train_cfg(args) -> Dict[str, Any]:
    if args.task == "drive":
        curr_manager = CurriculumManager()
        curr_manager.current_level_idx = args.level
        return {
            "task": "drive",
            "level": int(args.level),
            "curr_manager": curr_manager,
        }

    min_sheep = 5 if args.min_sheep is None else int(args.min_sheep)
    max_sheep = 20 if args.max_sheep is None else int(args.max_sheep)
    out_min = 1 if args.num_outliers_min is None else int(args.num_outliers_min)
    out_max = 5 if args.num_outliers_max is None else int(args.num_outliers_max)
    out_min = max(1, min(5, out_min))
    out_max = max(1, min(5, out_max))
    if out_min > out_max:
        out_min, out_max = out_max, out_min
    return {
        "task": "collect",
        "num_herders": int(args.num_herders),
        "min_sheep": min_sheep,
        "max_sheep": max_sheep,
        "num_outliers_min": out_min,
        "num_outliers_max": out_max,
    }


def sample_reset_args(train_cfg: Dict[str, Any]) -> Dict[str, int]:
    if train_cfg["task"] == "drive":
        curr_manager = train_cfg["curr_manager"]
        min_h, max_h = curr_manager.get_current_range_h()
        min_s, max_s = curr_manager.get_current_range_s()
        return {
            "num_herders": random.randint(min_h, max_h),
            "num_sheep": random.randint(min_s, max_s),
            "curriculum_level": curr_manager.current_level_idx,
            "num_outliers": curr_manager.get_current_outliers(),
        }
    return {
        "num_herders": train_cfg["num_herders"],
        "num_sheep": random.randint(train_cfg["min_sheep"], train_cfg["max_sheep"]),
        "num_outliers": random.randint(train_cfg["num_outliers_min"], train_cfg["num_outliers_max"]),
    }


def make_env_factory(args, train_cfg):
    if args.task == "drive":
        return lambda: DriveEnvAligned(arena_size=args.arena_size)
    return lambda: CollectEnvAligned(task="collect", num_herders=train_cfg["num_herders"], arena_size=args.arena_size, max_steps=args.max_episode_steps)


def evaluate(agent: PPOAgent, episode_idx: int, video_dir: str, args, train_cfg: Dict[str, Any], is_initial: bool = False) -> bool:
    reset_args = sample_reset_args(train_cfg)
    print(f"Eval episode {episode_idx} | {reset_args}")

    if args.task == "drive":
        env = DriveEnvAligned(arena_size=args.arena_size)
    else:
        env = CollectEnvAligned(task="collect", num_herders=reset_args["num_herders"], arena_size=args.arena_size, max_steps=args.max_episode_steps)

    obs_list = env.reset(**reset_args)
    reward_data: Dict[str, List[float]] = {}
    success = False
    info: Dict[str, Any] = {"success": False, "reward_components": {}, "reward_components_raw": {}}
    done = False
    steps = 0

    frames: List[np.ndarray] = []
    if args.save_video:
        if args.task == "drive":
            frames.append(render_drive_frame(env, episode_idx, steps, info))
        else:
            frames.append(render_collect_frame(env, episode_idx, steps, info))

    while not done and steps < env.max_steps:
        actions_list, _, _, _ = agent.select_action_batch([obs_list], deterministic=True)
        obs_list, reward_scaled, done, info = env.step(actions_list[0])
        steps += 1

        if args.save_video:
            if args.task == "drive":
                frames.append(render_drive_frame(env, episode_idx, steps, info))
            else:
                frames.append(render_collect_frame(env, episode_idx, steps, info))

        if "reward_components" in info:
            if not reward_data:
                for k in info["reward_components"].keys():
                    reward_data[k] = []
                reward_data["total"] = []
            reward_data["total"].append(reward_scaled)
            for key, val in info["reward_components"].items():
                if key in reward_data:
                    reward_data[key].append(val)

        if info.get("success", False):
            success = True

    if args.save_video:
        if args.task == "drive":
            filename = os.path.join(video_dir, f"drive_ep_{episode_idx}_N{reset_args['num_herders']}.mp4")
            try:
                save_video_from_frames(frames, filename, fps=24)
                print(f"Saved video: {filename}")
            except Exception as e:
                print(f"Failed to save drive video: {e}")
        else:
            filename = os.path.join(video_dir, f"collect_ep_{episode_idx}_N{reset_args['num_herders']}_S{reset_args['num_sheep']}_O{reset_args['num_outliers']}.mp4")
            try:
                save_video_from_frames(frames, filename, fps=24)
                print(f"Saved video: {filename}")
            except Exception as e:
                print(f"Failed to save collect video: {e}")

    if not is_initial:
        plot_rewards(reward_data, episode_idx, video_dir, reset_args["num_herders"], args.task.upper())
    return success


def save_checkpoint(agent: PPOAgent, path: str, ep: int, step: int, task: str, train_cfg: Dict[str, Any]):
    ckpt = {
        "actor": (agent.actor.module if isinstance(agent.actor, nn.DataParallel) else agent.actor).state_dict(),
        "critic": (agent.critic.module if isinstance(agent.critic, nn.DataParallel) else agent.critic).state_dict(),
        "optimizer_actor": agent.optimizer_actor.state_dict(),
        "optimizer_critic": agent.optimizer_critic.state_dict(),
        "ep": ep,
        "step": step,
        "task": task,
        "train_cfg": {k: v for k, v in train_cfg.items() if k != "curr_manager"},
    }
    torch.save(ckpt, path)


def load_state(module: nn.Module, state_dict: Dict[str, torch.Tensor]):
    target = module.module if isinstance(module, nn.DataParallel) else module
    own = target.state_dict()
    compatible = {}
    for k, v in state_dict.items():
        k2 = k[len("module."):] if k.startswith("module.") else k
        if k2 in own and own[k2].shape == v.shape:
            compatible[k2] = v
    own.update(compatible)
    target.load_state_dict(own)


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
    parser.add_argument("--arena_size", type=float, default=15.0)
    parser.add_argument("--max_episode_steps", type=int, default=1000)
    parser.add_argument("--save_video", action="store_true")
    parser.add_argument("--level", type=int, default=0, help="Drive only: baseline curriculum level.")
    parser.add_argument("--num_herders", type=int, default=1, help="Collect only.")
    parser.add_argument("--min_sheep", type=int, default=None, help="Collect only.")
    parser.add_argument("--max_sheep", type=int, default=None, help="Collect only.")
    parser.add_argument("--num_outliers_min", type=int, default=None, help="Collect only: min size of the single outlier group (1-5).")
    parser.add_argument("--num_outliers_max", type=int, default=None, help="Collect only: max size of the single outlier group (1-5).")
    args = parser.parse_args()

    train_cfg = build_train_cfg(args)
    print(f"*** TASK: {args.task} ***")
    if args.task == "drive":
        print(f"Drive curriculum: level={args.level}, desc={train_cfg['curr_manager'].get_current_desc()}")
    else:
        print(f"Collect config: {train_cfg}")

    agent = PPOAgent(actor_lr=args.lr, critic_lr=args.lr)
    global_step = 0

    if args.load_model:
        print(f"Loading model from {args.load_model}...")
        ckpt = torch.load(args.load_model, map_location=agent.device)
        if "actor" in ckpt:
            load_state(agent.actor, ckpt["actor"])
        if "critic" in ckpt:
            load_state(agent.critic, ckpt["critic"])
        if "optimizer_actor" in ckpt:
            try:
                agent.optimizer_actor.load_state_dict(ckpt["optimizer_actor"])
            except Exception as e:
                print(f"Skip loading actor optimizer: {e}")
        if "optimizer_critic" in ckpt:
            try:
                agent.optimizer_critic.load_state_dict(ckpt["optimizer_critic"])
            except Exception as e:
                print(f"Skip loading critic optimizer: {e}")
        if "step" in ckpt:
            global_step = ckpt["step"]
        if args.task == "drive" and args.level > 0:
            actor_ref = agent.actor.module if hasattr(agent.actor, "module") else agent.actor
            with torch.no_grad():
                actor_ref.log_std.zero_()
            print("Reset actor.log_std to 0.0 for drive curriculum continuation.")

        print("Model loaded successfully.")

    run_id = f"aligned_{args.task}_{int(time.time())}"
    video_dir = os.path.join("videos", run_id)
    model_dir = os.path.join("models", run_id)
    os.makedirs(video_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    if _HAS_WANDB:
        wandb.init(project="herding_marl_v3", name=f"run_{run_id}", config=vars(args))

    print("\n*** Running Initial Evaluation ***")
    evaluate(agent, 0, video_dir, args, train_cfg, is_initial=True)

    env_factory = make_env_factory(args, train_cfg)
    envs = ParallelEnv([env_factory for _ in range(args.num_envs)])
    reset_args_list = [sample_reset_args(train_cfg) for _ in range(args.num_envs)]
    obs_lists = envs.reset(reset_args_list)

    ep = 0
    last_eval_ep = 0
    success_queue = deque(maxlen=200)
    buffer: List[Tuple] = []
    env_trajectories = [[] for _ in range(args.num_envs)]
    ep_rewards = np.zeros(args.num_envs, dtype=np.float32)
    ep_lens = np.zeros(args.num_envs, dtype=np.int32)

    while global_step < args.max_steps:
        actions_list, log_probs_list, values_list, global_infos = agent.select_action_batch(obs_lists)
        envs.step_async(range(args.num_envs), actions_list)
        results = envs.step_wait(range(args.num_envs))

        for i, (res, actions, log_probs, value, g_info) in enumerate(zip(results, actions_list, log_probs_list, values_list, global_infos)):
            next_obs, reward, done, info = res
            h_g, m_g, s_g, out_g, out_m_g, c_g = g_info
            current_obs_list = obs_lists[i]

            for k in range(len(current_obs_list)):
                env_trajectories[i].append({
                    "obs": current_obs_list[k],
                    "act": actions[k],
                    "logp": log_probs[k],
                    "val": value,
                    "rew": reward,
                    "h_g": h_g,
                    "m_g": m_g,
                    "s_g": s_g,
                    "out_g": out_g,
                    "out_m_g": out_m_g,
                    "c_g": c_g,
                })

            obs_lists[i] = next_obs
            ep_rewards[i] += reward
            ep_lens[i] += 1
            global_step += 1

            if done:
                ep += 1
                compute_returns_and_store(env_trajectories[i], agent, buffer)
                env_trajectories[i] = []
                success_queue.append(1 if info.get("success", False) else 0)

                if ep % args.log_every == 0:
                    success_rate = np.mean(success_queue) if len(success_queue) > 0 else 0.0
                    num_h = len(current_obs_list)
                    print(f"Ep {ep} | Step {global_step} | Task={args.task} | N={num_h} | Rew={ep_rewards[i]:.2f} | SuccRate={success_rate:.2f}")
                    if _HAS_WANDB:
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
                        if "reward_components_raw" in info:
                            for k, v in info["reward_components_raw"].items():
                                log_dict[f"episode_end/{k}"] = float(v)
                        wandb.log(log_dict)

                ep_rewards[i] = 0.0
                ep_lens[i] = 0
                new_obs = envs.reset_one(i, sample_reset_args(train_cfg))
                obs_lists[i] = new_obs

        if len(buffer) >= args.buffer_size:
            update_metrics = agent.update(buffer, global_step, target_batch_size=args.buffer_size)
            if update_metrics is not None and _HAS_WANDB:
                wandb.log(update_metrics)
            buffer.clear()

        if ep - last_eval_ep >= args.eval_every:
            last_eval_ep = ep
            print(f"--- Running Eval at Ep {ep} ---")
            eval_success = evaluate(agent, ep, video_dir, args, train_cfg)
            if _HAS_WANDB:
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
