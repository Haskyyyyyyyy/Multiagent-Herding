      
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Normal
import numpy as np
import random
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.animation as animation
import io
import os
import time
import argparse
from collections import deque
from typing import Dict, Any, Tuple
import sys
import torch.multiprocessing as mp
import pickle
import cloudpickle

# Add parent directory to path to import herdingenv
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from herdingenv import HerdingSimEnv

# --- 鏍稿績閰嶇疆 ---
MAX_HERDERS_LIMIT = 5  
MIN_SHEEP_COUNT = 20
MAX_SHEEP_COUNT = 30

# Optional W&B
try:
    import wandb
    _HAS_WANDB = True
except Exception:
    _HAS_WANDB = False

# ==========================================
# Part 0: Curriculum Manager
# ==========================================

CURRICULUM_LEVELS = [
    # Phase 0: 单狗驱散基础（无离群）
    {"min_h": 1, "max_h": 1, "min_s": 1, "max_s": 20, "outliers": 0, "thresh": 0.85, "desc": "Phase 0: 1 Herder vs 1-20 Sheep (No Outliers)"},
    # Phase 1: 双狗协同（无离群）
    {"min_h": 2, "max_h": 2, "min_s": 1, "max_s": 30, "outliers": 0, "thresh": 0.90, "desc": "Phase 1: 2 Herders Coordination (No Outliers)"},
    # Phase 2: 多狗扩展（无离群）
    {"min_h": 2, "max_h": 3, "min_s": 20, "max_s": 40, "outliers": 0, "thresh": 0.92, "desc": "Phase 2: 2-3 Herders, Larger Flocks (No Outliers)"},
    # Phase 3: 收集/离群处理放到最后
    {"min_h": 2, "max_h": 3, "min_s": 20, "max_s": 40, "outliers": 5, "thresh": 0.95, "desc": "Phase 3: Collecting Outliers (Delayed)"}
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

    # New
    def get_current_outliers(self):
        return self.levels[self.current_level_idx].get("outliers", 0)
    
    def check_and_advance(self, current_success_rate):
        if self.current_level_idx >= len(self.levels) - 1:
            return False, self.levels[self.current_level_idx]["desc"]
        
        current_cfg = self.levels[self.current_level_idx]
        if current_success_rate >= current_cfg["thresh"]:
            self.current_level_idx += 1
            new_desc = self.levels[self.current_level_idx]["desc"]
            print(f"\n*** CURRICULUM ADVANCED! ***")
            print(f"Old Level: {current_cfg['desc']}")
            print(f"New Level: {new_desc}")
            print(f"Trigger Success Rate: {current_success_rate:.2f}\n")
            return True, new_desc
            
        return False, current_cfg["desc"]

    def get_current_desc(self):
        return self.levels[self.current_level_idx]["desc"]

    # New
    def get_current_outliers(self):
        return self.levels[self.current_level_idx].get("outliers", 0)
# Part 1: Improved Environment (Wrapper around HerdingSimEnv)
# ==========================================

class HerdingEnv:
    def __init__(self, num_herders=2, arena_size=15.0):
        self.arena_size = arena_size
        self.num_herders = num_herders
        self.max_steps = 1000 # Reduced from 2500 to speed up training
        self.env = None
        
        # Config for HerdingSimEnv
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
            "flock_attraction_strength": 0.1, # Boost cohesion
            "flock_repulsion_strength": 0.06   # Slightly softer repulsion
        }

        # --- 鎭㈠鍘熻剼鏈殑 Reward 鏉冮噸鍙傛暟 ---
        self.w_terminal = 80.0  # Strong terminal but not overwhelming (scaled +8)
        self.w_step = -0.1      # [Modified] Reduced step penalty (was -0.1)
        self.w_collision = -2.0 
        self.w_sheep_in_goal = 5.0 
        # Counterfactual/approach weights tuned from test script validation
        self.alpha_sheep_push = 80.0  # Emphasize drive (within 40-80 band)
        self.beta_dog_approach = 10.0 
        
        # New penalties
        self.w_flock_shape = 0.0  # Keep off unless we need aspect control
        # Spread penalty baseline (counterfactual)
        self.base_w_flock_spread = 80.0  # Stronger compactness pressure
        self.w_flock_spread = 80.0      # Same across all levels
        self.w_intrusion = -0.1    # Intrusion penalty (dogs inside flock body)
        
        self.success = False
        self.step_count = 0
        self.prev_in_goal_count = 0
        self.curriculum_level = 0

    def _snapshot_env_state(self):
        # Capture robot poses/velocities plus RNG to allow deterministic counterfactual rollouts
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

        # Restore RNG for deterministic comparisons
        np.random.set_state(state["np_state"])
        random.setstate(state["py_state"])

    def reset(self, num_herders=None, num_sheep=None, curriculum_level=None, num_outliers=None):
        self.step_count = 0
        self.success = False
        self.prev_in_goal_count = 0
        
        # Update Curriculum Level
        if curriculum_level is not None:
            self.curriculum_level = curriculum_level
            
        # --- Dynamic Reward/Curriculum Scheduling ---
        # Spread penalty: unified weight for all levels
        self.w_flock_spread = self.base_w_flock_spread

        # Curriculum-based flock initialization tightness
        if self.curriculum_level == 0:
            self.env_config["cluster_std"] = 0.4
        else:
            self.env_config["cluster_std"] = 0.6

        # Only recreate env if num_herders changes or env is None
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
                flock_repulsion_strength=self.env_config["flock_repulsion_strength"]
            )
        
        # Prepare reset options
        reset_options = {}
        if num_outliers is not None:
             reset_options["num_outliers"] = num_outliers
        elif self.curriculum_level is not None and 0 <= self.curriculum_level < len(CURRICULUM_LEVELS):
            reset_options["num_outliers"] = CURRICULUM_LEVELS[self.curriculum_level].get("outliers", 0)

        # Just reset the existing env
        _, _ = self.env.reset(options=reset_options)
        
        # --- 鍒濆鍖  Reward 璁＄畻鎵€闇€鐨勭姸鎬  ---
        # 鑾峰彇缇婄兢璐ㄥ績 (GCM) 鍜  鐙楃殑浣嶇疆
        gcm = self.env.gcm # HerdingSimEnv 缁存姢浜  gcm
        if gcm is None: gcm = np.zeros(2)
        
        goal = np.array(self.env.goal_point)
        dog_positions = np.array([self.env.robots[i].get_state()[:2] for i in range(self.num_herders)])
        
        self.prev_dist_sheep_to_goal = np.linalg.norm(gcm - goal)
        self.prev_dist_herders_to_sheep = np.sum(np.linalg.norm(dog_positions - gcm, axis=1))
        
        return self._get_observations()

    def step(self, actions):
        # actions is (N, 2) in range [-1, 1] (from tanh)
        # HerdingSimEnv point mode expects flattened array
        flat_actions = actions.flatten()
        # --- Counterfactual rollout for push & spread (match viz_counterfactual.py) ---
        # 基线：将所有狗瞬移到极远处并用零动作推进一步，模拟“无狗”场景
        base_state = self._snapshot_env_state()
        goal = np.array(self.env.goal_point)

        # Baseline: remove herder influence by moving dogs far away (approx no-herder)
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
        cf_dist = np.linalg.norm(cf_gcm - goal)

        cf_feats = self.env._collect_flock_features()
        if len(cf_feats) >= 9:
            cf_spread_max = np.sqrt(cf_feats[7] ** 2 + cf_feats[8] ** 2)
        else:
            cf_spread_max = cf_feats[3] * 2.0

        # Restore and take real step
        self._restore_env_state(base_state)
        _, _, terminated, truncated, _ = self.env.step(flat_actions)
        
        self.step_count += 1
        
        # --- 获取当前状态 ---
        gcm = self.env.gcm
        if gcm is None: gcm = np.zeros(2)
        dog_positions = np.array([self.env.robots[i].get_state()[:2] for i in range(self.num_herders)])
        
        # --- 判定羊是否在目标区域 (替代 is_in_cage) ---
        tolerance = self.env.goal_tolreance
        
        in_goal_count = 0
        active_sheep_indices = self.env._get_active_sheep_indices()
        for idx in active_sheep_indices:
            pos = self.env.robots[idx].get_state()[:2]
            if np.linalg.norm(pos - goal) <= tolerance:
                in_goal_count += 1
        
        total_sheep = len(active_sheep_indices)
        flock_in_goal = (in_goal_count == total_sheep) and (total_sheep > 0)
        
        # --- 计算 Reward (原始逻辑) ---
        dist_sheep_to_goal = np.linalg.norm(gcm - goal)
        dist_herders_to_sheep = np.sum(np.linalg.norm(dog_positions - gcm, axis=1))
        
        done = False
        terminal_reward = 0.0
        coll_reward = 0.0
        step_reward = self.w_step
        push_reward = 0.0
        approach_reward = 0.0
        sheep_in_goal_reward = 0.0
        intrusion_penalty = 0.0
        
        # 1. Terminal & Done
        if flock_in_goal:
            if not self.success:
                terminal_reward = self.w_terminal
                self.success = True
            done = True
        elif self.step_count >= self.max_steps:
            done = True
            
        # 2. Collision (狗之间距离 < 0.5)
        coll_count = 0
        for i in range(self.num_herders):
            for j in range(i + 1, self.num_herders):
                if np.linalg.norm(dog_positions[i] - dog_positions[j]) < 0.5:
                    coll_count += 1
        coll_reward = coll_count * self.w_collision

        # 3. Shaping
        shape_penalty = 0.0
        spread_penalty = 0.0
        
        if not done:
            # Counterfactual push: 与“无狗”基线对比（狗被移到远处后零动作推进）
            # 真实更近为正，更远为负，幅度按距离差
            cf_push_delta = cf_dist - dist_sheep_to_goal
            push_reward = self.alpha_sheep_push * cf_push_delta
            
            # Approach Reward: 狗靠近质心
            approach_delta = self.prev_dist_herders_to_sheep - dist_herders_to_sheep
            approach_reward = self.beta_dog_approach * approach_delta
            
            # 4. Incremental Sheep in Goal Reward
            delta_in_goal = in_goal_count - self.prev_in_goal_count
            sheep_in_goal_reward = delta_in_goal * self.w_sheep_in_goal
            
            # --- 5. Flock Spread Counterfactual (紧凑性对比“无狗”基线) ---
            flock_features = self.env._collect_flock_features()
            if len(flock_features) >= 9:
                fx, fy = flock_features[7], flock_features[8]
                max_radius = np.sqrt(fx * fx + fy * fy)
            else:
                max_radius = flock_features[3] * 2.0 

            # 基于“所有狗原地不动”基线：真实更紧凑为正，更分散为负
            spread_delta = cf_spread_max - max_radius
            spread_penalty = (self.w_flock_spread) * spread_delta

            # Intrusion penalty: dogs entering flock envelope
            intrusion_radius = max_radius + 0.2
            if intrusion_radius > 0.0:
                for dp in dog_positions:
                    dist = np.linalg.norm(dp - gcm)
                    if dist < intrusion_radius:
                        intrusion_penalty += (intrusion_radius - dist) * self.w_intrusion

            # Shape Penalty
            cov_xx, cov_xy, cov_yy = flock_features[4], flock_features[5], flock_features[6]
            trace = cov_xx + cov_yy
            gap = np.sqrt(max(0, (cov_xx - cov_yy)**2 + 4 * cov_xy**2))
            lambda1 = (trace + gap) / 2
            lambda2 = (trace - gap) / 2
            if lambda2 > 1e-6:
                ratio = np.sqrt(lambda1 / lambda2)
                if ratio > 3.0: 
                    shape_penalty = (ratio - 3.0) * self.w_flock_shape

        # 总原始奖励
        reward = terminal_reward + step_reward + coll_reward + push_reward + approach_reward + sheep_in_goal_reward + shape_penalty + spread_penalty + intrusion_penalty

        # 更新状态
        self.prev_dist_sheep_to_goal = dist_sheep_to_goal
        self.prev_dist_herders_to_sheep = dist_herders_to_sheep
        self.prev_in_goal_count = in_goal_count

        # Scaling & Clipping
        scale_factor = 0.1
        reward_scaled = np.clip(reward * scale_factor, -10.0, 10.0)

        # [关键修改] 构建 Raw Components 字典，供测试脚本读取
        raw_components = {
            "total": reward,  # 原始总分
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
            "in_cage_ratio": in_goal_count / total_sheep if total_sheep > 0 else 0,
            "reward_components": {
                "total_clipped": float(reward_scaled),
                "terminal": terminal_reward * scale_factor,
                "step": step_reward * scale_factor,
                "collision": coll_reward * scale_factor,
                "push_shaping": push_reward * scale_factor,
                "approach_shaping": approach_reward * scale_factor,
                "sheep_in_goal": sheep_in_goal_reward * scale_factor,
                "shape_penalty": shape_penalty * scale_factor,
                "spread_penalty": spread_penalty * scale_factor,
                "intrusion_penalty": intrusion_penalty * scale_factor,
            },
            "reward_components_raw": raw_components, # <--- 必须包含这个
            "num_herders": self.num_herders,
        }
            
        return self._get_observations(), float(reward_scaled), bool(done), info

    def _compute_flock_global_features(self):
        env = self.env
        arena_length = float(env.arena_length)
        arena_width = float(env.arena_width)
        diag = np.sqrt(arena_length ** 2 + arena_width ** 2)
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
            radii = np.zeros(0, dtype=np.float32)
            mean_radius = std_radius = 0.0
            cov_xx = cov_xy = cov_yy = 0.0
            order_gcm = np.zeros(0, dtype=np.int64)
            furthest_rel = np.zeros(2, dtype=np.float32)

        flock_vec_base = np.array(
            [
                2.0 * (gcm[0] / arena_length) - 1.0,
                2.0 * (gcm[1] / arena_width) - 1.0,
                np.clip(mean_radius / diag, 0.0, 1.0) * 2.0 - 1.0,
                np.clip(std_radius / diag, 0.0, 1.0) * 2.0 - 1.0,
                np.clip(cov_xx / (diag ** 2), -1.0, 1.0),
                np.clip(cov_xy / (diag ** 2), -1.0, 1.0),
                np.clip(cov_yy / (diag ** 2), -1.0, 1.0),
                np.clip(furthest_rel[0] / arena_length, -1.0, 1.0),
                np.clip(furthest_rel[1] / arena_width, -1.0, 1.0),
            ],
            dtype=np.float32,
        )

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

        sheep_global = np.concatenate([flock_vec_base, np.array(global_rel_feats, dtype=np.float32)], dtype=np.float32)
        cage_global = np.clip(
            np.array([
                (goal[0] - gcm[0]) / arena_length,
                (goal[1] - gcm[1]) / arena_width,
            ], dtype=np.float32),
            -1.0, 1.0
        )

        return {
            "goal": goal,
            "arena_length": arena_length,
            "arena_width": arena_width,
            "gcm": gcm.astype(np.float32),
            "sheep_positions": sheep_positions,
            "order_gcm": order_gcm,
            "flock_vec_base": flock_vec_base,
            "sheep_global": sheep_global,
            "cage_global": cage_global,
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

        observations = []
        for i in range(self.num_herders):
            x, y, theta = dog_states[i]

            self_vec = np.array(
                [
                    2.0 * (x / arena_length) - 1.0,
                    2.0 * (y / arena_width) - 1.0,
                    np.cos(theta),
                    np.sin(theta),
                ],
                dtype=np.float32,
            )

            goal_rel = np.array(
                [
                    (goal[0] - x) / arena_length,
                    (goal[1] - y) / arena_width,
                ],
                dtype=np.float32,
            )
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

            flock_vec = np.concatenate([flock_vec_base, np.array(rel_feats, dtype=np.float32)], dtype=np.float32)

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
                    np.sin(ttheta)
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
                "cage": cage_vec,
                "cage_global": cage_global.copy(),
                "teammates": teammates_arr,
                "mask": mask
            })

        return observations


# ==========================================
# Part 1.5: Parallel Environment Wrapper
# ==========================================

def worker(remote, parent_remote, env_fn_wrapper):
    parent_remote.close()
    env = env_fn_wrapper.x()
    try:
        while True:
            cmd, data = remote.recv()
            if cmd == 'step':
                ob, reward, done, info = env.step(data)
                remote.send((ob, reward, done, info))
            elif cmd == 'reset':
                if isinstance(data, dict):
                    ob = env.reset(**data)
                else:
                    ob = env.reset(num_herders=data)
                remote.send(ob)
            elif cmd == 'close':
                remote.close()
                break
    except KeyboardInterrupt:
        print('Worker interrupt')
    finally:
        # env.close() 
        pass

class CloudpickleWrapper:
    def __init__(self, x):
        self.x = x
    def __getstate__(self):
        import cloudpickle
        return cloudpickle.dumps(self.x)
    def __setstate__(self, ob):
        import pickle
        self.x = pickle.loads(ob)

class ParallelEnv:
    def __init__(self, env_fns):
        self.num_envs = len(env_fns)
        self.remotes, self.work_remotes = zip(*[mp.Pipe() for _ in range(self.num_envs)])
        self.ps = [mp.Process(target=worker, args=(work_remote, remote, CloudpickleWrapper(env_fn)))
                   for work_remote, remote, env_fn in zip(self.work_remotes, self.remotes, env_fns)]
        for p in self.ps:
            p.daemon = True
            p.start()
        for remote in self.work_remotes:
            remote.close()

    def step_async(self, indices, actions):
        for idx, action in zip(indices, actions):
            self.remotes[idx].send(('step', action))

    def step_wait(self, indices):
        results = [self.remotes[idx].recv() for idx in indices]
        return results

    def reset(self, reset_args_list):
        for remote, args in zip(self.remotes, reset_args_list):
            remote.send(('reset', args))
        return [remote.recv() for remote in self.remotes]

    def reset_one(self, index, args):
        self.remotes[index].send(('reset', args))
        return self.remotes[index].recv()

    def close(self):
        for remote in self.remotes:
            remote.send(('close', None))
        for p in self.ps:
            p.join()

# ==========================================
# Part 2: Networks
# ==========================================

def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer

class AttentionActor(nn.Module):
    def __init__(self, input_dim_self=4, input_dim_sheep=17, input_dim_cage=2, input_dim_mate=4, hidden_dim=64, action_dim=2):
        super(AttentionActor, self).__init__()
        self.self_enc = nn.Sequential(layer_init(nn.Linear(input_dim_self, hidden_dim)), nn.LayerNorm(hidden_dim), nn.ReLU())
        self.sheep_enc = nn.Sequential(layer_init(nn.Linear(input_dim_sheep, hidden_dim)), nn.LayerNorm(hidden_dim), nn.ReLU())
        self.cage_enc = nn.Sequential(layer_init(nn.Linear(input_dim_cage, hidden_dim)), nn.LayerNorm(hidden_dim), nn.ReLU())
        self.mate_enc = nn.Sequential(layer_init(nn.Linear(input_dim_mate, hidden_dim)), nn.LayerNorm(hidden_dim), nn.ReLU())

        self.fusion = nn.Sequential(
            layer_init(nn.Linear(hidden_dim * 4, hidden_dim)),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            layer_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.ReLU()
        )

        self.mu = layer_init(nn.Linear(hidden_dim, action_dim), std=0.01)
        self.log_std = nn.Parameter(torch.zeros(action_dim))

    def forward(self, obs_self, obs_sheep, obs_cage, obs_mates, mask):
        h_self = self.self_enc(obs_self)
        h_sheep = self.sheep_enc(obs_sheep)
        h_cage = self.cage_enc(obs_cage)
        h_mates = self.mate_enc(obs_mates)

        mate_mask = mask.unsqueeze(-1)
        sum_mates = (h_mates * mate_mask).sum(dim=1)
        count_mates = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        context = sum_mates / count_mates
        has_mates = (mask.sum(dim=1, keepdim=True) > 0).float()
        context = context * has_mates

        combined = torch.cat([h_self, h_sheep, h_cage, context], dim=1)
        features = self.fusion(combined)

        mu = torch.tanh(self.mu(features))
        log_std = torch.clamp(self.log_std, -2.0, 1.0)
        std = torch.exp(log_std).expand_as(mu)

        return mu, std

class AttentionCritic(nn.Module):
    def __init__(self, input_dim_self=4, input_dim_sheep=17, input_dim_cage=2, hidden_dim=64):
        super(AttentionCritic, self).__init__()
        self.herder_enc = nn.Sequential(layer_init(nn.Linear(input_dim_self, hidden_dim)), nn.LayerNorm(hidden_dim), nn.ReLU())
        self.sheep_enc = nn.Sequential(layer_init(nn.Linear(input_dim_sheep, hidden_dim)), nn.LayerNorm(hidden_dim), nn.ReLU())
        self.cage_enc = nn.Sequential(layer_init(nn.Linear(input_dim_cage, hidden_dim)), nn.LayerNorm(hidden_dim), nn.ReLU())

        self.value_head = nn.Sequential(
            layer_init(nn.Linear(hidden_dim * 3, hidden_dim)),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            layer_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.ReLU(),
            layer_init(nn.Linear(hidden_dim, 1), std=1.0)
        )

    def forward(self, all_herders, obs_sheep, obs_cage, mask):
        h_herders = self.herder_enc(all_herders)
        h_sheep = self.sheep_enc(obs_sheep)
        h_cage = self.cage_enc(obs_cage)

        sum_herders = (h_herders * mask.unsqueeze(-1)).sum(dim=1)
        count_herders = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        pooled_herders = sum_herders / count_herders

        combined = torch.cat([pooled_herders, h_sheep, h_cage], dim=1)
        value = self.value_head(combined)
        return value

# ==========================================
# Part 3: Agent & Training 
# ==========================================

def collate_trajectories(trajectories, max_herders=MAX_HERDERS_LIMIT):
    max_mates = 0
    for t in trajectories:
        if t[0]['teammates'].shape[0] > max_mates:
            max_mates = t[0]['teammates'].shape[0]
            
    batch_self = []
    batch_sheep = []
    batch_cage = []
    batch_mates = []
    batch_mask = []
    batch_act = []
    batch_ret = []
    batch_adv = []
    batch_logp = []
    batch_val = []
    
    batch_h_g = []
    batch_m_g = []
    s_g_batch = [] 
    c_g_batch = [] 
    
    for t in trajectories:
        obs, act, ret, adv, logp, val, h_g, s_g, c_g, m_g = t 
        
        batch_self.append(obs['self'])
        batch_sheep.append(obs['sheep'])
        batch_cage.append(obs['cage'])
        batch_act.append(act)
        batch_ret.append(ret)
        batch_adv.append(adv)
        batch_logp.append(logp)
        batch_val.append(val)
        
        mates = obs['teammates']
        mask = obs['mask']
        pad_len = max_mates - mates.shape[0]
        if pad_len > 0:
            mates_padded = np.concatenate([mates, np.zeros((pad_len, mates.shape[1]))], axis=0)
            mask_padded = np.concatenate([mask, np.zeros(pad_len)], axis=0)
        else:
            mates_padded = mates
            mask_padded = mask
        batch_mates.append(mates_padded)
        batch_mask.append(mask_padded)
        
        N = h_g.shape[0] 
        pad_len_g = max_herders - N
        
        h_g_padded = np.concatenate([h_g, np.zeros((pad_len_g, h_g.shape[1]), dtype=np.float32)], axis=0)
        m_g_padded = np.concatenate([m_g, np.zeros(pad_len_g, dtype=np.float32)], axis=0)
        
        batch_h_g.append(h_g_padded)
        batch_m_g.append(m_g_padded)
        s_g_batch.append(s_g)
        c_g_batch.append(c_g)
        
    return (
        torch.tensor(np.array(batch_self), dtype=torch.float32),
        torch.tensor(np.array(batch_sheep), dtype=torch.float32),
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
        torch.tensor(np.array(s_g_batch), dtype=torch.float32),
        torch.tensor(np.array(c_g_batch), dtype=torch.float32),
    )

class MAPPOAgent:
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Base models
        self._actor = AttentionActor().to(self.device)
        self._critic = AttentionCritic().to(self.device)
        
        # Wrap with DataParallel if multiple GPUs are available
        if torch.cuda.device_count() > 1:
            print(f"[MAPPOAgent] Detected {torch.cuda.device_count()} GPUs! Using nn.DataParallel for acceleration.")
            self.actor = nn.DataParallel(self._actor)
            self.critic = nn.DataParallel(self._critic)
        else:
            self.actor = self._actor
            self.critic = self._critic

        # Optimizers point to the base model parameters (self._actor / self._critic) 
        # because DataParallel wrapper doesn't have 'parameters()' directly in the same way, 
        # actually it does, but best practice is to optimize the module inside.
        # Wait, optimizers should optimize the parameters. DataParallel.parameters() returns the same.
        # But let's be safe and access the module directly if needed for saving.
        
        self.optimizer_actor = optim.Adam(self.actor.parameters(), lr=3e-4, eps=1e-5)
        self.optimizer_critic = optim.Adam(self.critic.parameters(), lr=3e-4, eps=1e-5)
        
        self.gamma = 0.99
        self.gae_lambda = 0.95
        self.clip_param = 0.2
        self.value_loss_coef = 0.5
        self.max_grad_norm = 0.5
        
        self.entropy_coef = 0.05 
        self.entropy_coef_min = 0.005
        self.entropy_decay_steps = 2000000 

    def select_action(self, obs_list, deterministic=False):
        N = len(obs_list)
        obs_self = torch.tensor(np.array([o['self'] for o in obs_list]), dtype=torch.float32, device=self.device)
        obs_sheep = torch.tensor(np.array([o['sheep'] for o in obs_list]), dtype=torch.float32, device=self.device)
        obs_cage = torch.tensor(np.array([o['cage'] for o in obs_list]), dtype=torch.float32, device=self.device)
        
        max_mates = max([o['teammates'].shape[0] for o in obs_list]) if len(obs_list) > 0 else 0
        mates_batch = []
        mask_batch = []
        for o in obs_list:
            m = o['teammates']
            msk = o['mask']
            pad = max_mates - m.shape[0]
            if pad > 0:
                m = np.concatenate([m, np.zeros((pad, 4))], axis=0)
                msk = np.concatenate([msk, np.zeros(pad)], axis=0)
            mates_batch.append(m)
            mask_batch.append(msk)
        
        obs_mates = torch.tensor(np.array(mates_batch), dtype=torch.float32, device=self.device)
        mask = torch.tensor(np.array(mask_batch), dtype=torch.float32, device=self.device)

        with torch.no_grad():
            mu, std = self.actor(obs_self, obs_sheep, obs_cage, obs_mates, mask)
            if deterministic:
                action = mu
                log_prob = torch.zeros(N, device=self.device) 
            else:
                dist = Normal(mu, std)
                action = dist.sample()
                log_prob = dist.log_prob(action).sum(dim=-1)

            global_herders = obs_self.unsqueeze(0) 
            global_mask = torch.ones((1, N), device=self.device) 
            g_sheep = torch.tensor(np.array([obs_list[0]['sheep_global']]), dtype=torch.float32, device=self.device)
            g_cage = torch.tensor(np.array([obs_list[0]['cage_global']]), dtype=torch.float32, device=self.device)
            
            pad_len_g = MAX_HERDERS_LIMIT - N
            if pad_len_g > 0:
                h_g_padded = F.pad(global_herders, (0, 0, 0, pad_len_g))
                m_g_padded = F.pad(global_mask, (0, pad_len_g))
            else:
                h_g_padded = global_herders
                m_g_padded = global_mask
            
            value = self.critic(h_g_padded, g_sheep, g_cage, m_g_padded)

        return (action.cpu().numpy(), log_prob.cpu().numpy(), value.item(),
                global_herders.squeeze(0).cpu().numpy(), 
                g_sheep.squeeze(0).cpu().numpy(),       
                g_cage.squeeze(0).cpu().numpy(),        
                global_mask.squeeze(0).cpu().numpy()    
        ) 

    def select_action_batch(self, list_of_obs_lists, deterministic=False):
        # list_of_obs_lists: [ [agent1_obs, agent2_obs], [agent1_obs, ...], ... ]
        batch_size = len(list_of_obs_lists)
        
        # 1. Prepare Actor Inputs (Flattened)
        all_obs_self = []
        all_obs_sheep = []
        all_obs_cage = []
        all_obs_mates = []
        all_masks = []
        
        # Track which agent belongs to which env for reconstruction
        agent_counts = []
        
        # 2. Prepare Critic Inputs (Batched)
        # We need to pad to max_herders in this batch
        max_herders = max(len(obs_list) for obs_list in list_of_obs_lists)
        
        batch_h_g = np.zeros((batch_size, max_herders, 4), dtype=np.float32)
        batch_m_g = np.zeros((batch_size, max_herders), dtype=np.float32)
        batch_s_g = np.zeros((batch_size, 17), dtype=np.float32)
        batch_c_g = np.zeros((batch_size, 2), dtype=np.float32)
        
        for i, obs_list in enumerate(list_of_obs_lists):
            n = len(obs_list)
            agent_counts.append(n)
            
            # Critic Global State
            herders_self = np.array([o['self'] for o in obs_list]) # (n, 4)
            batch_h_g[i, :n, :] = herders_self
            batch_m_g[i, :n] = 1.0
            
            batch_s_g[i] = obs_list[0]['sheep_global']
            batch_c_g[i] = obs_list[0]['cage_global']
            
            # Actor Inputs
            for o in obs_list:
                all_obs_self.append(o['self'])
                all_obs_sheep.append(o['sheep'])
                all_obs_cage.append(o['cage'])
                
                # Pad teammates
                mates = o['teammates']
                mask = o['mask']
                all_obs_mates.append(mates) 
                all_masks.append(mask)
                
        # Find global max mates
        global_max_mates = 0
        for m in all_obs_mates:
            if m.shape[0] > global_max_mates:
                global_max_mates = m.shape[0]
                
        # Pad Actor inputs
        final_mates = []
        final_masks = []
        for m, msk in zip(all_obs_mates, all_masks):
            pad = global_max_mates - m.shape[0]
            if pad > 0:
                m = np.concatenate([m, np.zeros((pad, 4))], axis=0)
                msk = np.concatenate([msk, np.zeros(pad)], axis=0)
            final_mates.append(m)
            final_masks.append(msk)
            
        # Convert to tensors
        t_obs_self = torch.tensor(np.array(all_obs_self), dtype=torch.float32, device=self.device)
        t_obs_sheep = torch.tensor(np.array(all_obs_sheep), dtype=torch.float32, device=self.device)
        t_obs_cage = torch.tensor(np.array(all_obs_cage), dtype=torch.float32, device=self.device)
        t_obs_mates = torch.tensor(np.array(final_mates), dtype=torch.float32, device=self.device)
        t_mask = torch.tensor(np.array(final_masks), dtype=torch.float32, device=self.device)
        
        # Actor Forward
        with torch.no_grad():
            mu, std = self.actor(t_obs_self, t_obs_sheep, t_obs_cage, t_obs_mates, t_mask)
            if deterministic:
                action = mu
                log_prob = torch.zeros(mu.shape[0], device=self.device)
            else:
                dist = Normal(mu, std)
                action = dist.sample()
                log_prob = dist.log_prob(action).sum(dim=-1)
                
        # Critic Forward
        t_h_g = torch.tensor(batch_h_g, dtype=torch.float32, device=self.device)
        t_m_g = torch.tensor(batch_m_g, dtype=torch.float32, device=self.device)
        t_s_g = torch.tensor(batch_s_g, dtype=torch.float32, device=self.device)
        t_c_g = torch.tensor(batch_c_g, dtype=torch.float32, device=self.device)
        
        with torch.no_grad():
            values = self.critic(t_h_g, t_s_g, t_c_g, t_m_g) # (Batch, 1)
            
        # Return results
        actions_np = action.cpu().numpy()
        log_probs_np = log_prob.cpu().numpy()
        values_np = values.cpu().numpy().flatten()
        
        res_actions = []
        res_log_probs = []
        res_values = []
        res_global_info = [] # (h_g, s_g, c_g, m_g)
        
        cursor = 0
        for i, count in enumerate(agent_counts):
            res_actions.append(actions_np[cursor:cursor+count])
            res_log_probs.append(log_probs_np[cursor:cursor+count])
            res_values.append(values_np[i]) # Scalar value for this env
            
            # Global info for buffer
            res_global_info.append((
                batch_h_g[i],
                batch_s_g[i],
                batch_c_g[i],
                batch_m_g[i]
            ))
            
            cursor += count
            
        return res_actions, res_log_probs, res_values, res_global_info

    def update(self, buffer, total_steps_so_far):
        (obs_self, obs_sheep, obs_cage, obs_mates, mask, act, ret, adv, old_logp, old_val, 
         h_g_batch, m_g_batch, s_g_batch, c_g_batch) = collate_trajectories(buffer)
        
        obs_self, obs_sheep, obs_cage = obs_self.to(self.device), obs_sheep.to(self.device), obs_cage.to(self.device)
        obs_mates, mask = obs_mates.to(self.device), mask.to(self.device) 
        act, ret, adv = act.to(self.device), ret.to(self.device), adv.to(self.device)
        old_logp, old_val = old_logp.to(self.device), old_val.to(self.device)

        h_g_batch = h_g_batch.to(self.device) 
        m_g_batch = m_g_batch.to(self.device) 
        s_g_batch = s_g_batch.to(self.device) 
        c_g_batch = c_g_batch.to(self.device) 
        
        ret = ret.view(-1, 1)
        adv = adv.view(-1, 1)
        old_val = old_val.view(-1, 1)
        
        # Calculate advantage stats before normalization
        mean_adv = adv.mean().item()
        std_adv = adv.std().item()
        
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        
        frac = min(1.0, total_steps_so_far / self.entropy_decay_steps)
        self.entropy_coef = 0.05 * (1.0 - frac) + self.entropy_coef_min * frac

        batch_size = 16384 # [Modified] Use moderate batch size for more updates
        dataset_size = obs_self.size(0)
        
        # [Modified] Increase training epochs to keep GPU busy (Frequent Update philosophy)
        for _ in range(20): 
            perm = torch.randperm(dataset_size, device=self.device)
            for start in range(0, dataset_size, batch_size):
                idx = perm[start:start+batch_size]
                
                # --- Actor Update ---
                mu, std = self.actor(obs_self[idx], obs_sheep[idx], obs_cage[idx], obs_mates[idx], mask[idx])
                dist = Normal(mu, std)
                log_prob = dist.log_prob(act[idx]).sum(dim=-1, keepdim=True)
                entropy = dist.entropy().sum(dim=-1).mean()
                
                ratio = torch.exp(log_prob - old_logp[idx].view(-1,1))
                surr1 = ratio * adv[idx]
                surr2 = torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param) * adv[idx]
                actor_loss = -torch.min(surr1, surr2).mean() - self.entropy_coef * entropy
                
                self.optimizer_actor.zero_grad()
                actor_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
                self.optimizer_actor.step()
                
                # --- Critic Update ---
                values = self.critic(
                    h_g_batch[idx],  
                    s_g_batch[idx],  
                    c_g_batch[idx],  
                    m_g_batch[idx]   
                )
                
                value_pred_clipped = old_val[idx] + (values - old_val[idx]).clamp(-self.clip_param, self.clip_param)
                value_loss_unclipped = F.mse_loss(values, ret[idx], reduction='none')
                value_loss_clipped = F.mse_loss(value_pred_clipped, ret[idx], reduction='none')
                value_loss = torch.max(value_loss_unclipped, value_loss_clipped).mean()
                
                self.optimizer_critic.zero_grad()
                value_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                self.optimizer_critic.step()

        return actor_loss.item(), value_loss.item(), entropy.item(), mean_adv, std_adv

# ==========================================
# Part 4: Plotting & Video Export
# ==========================================

def plot_rewards(reward_data: Dict[str, Any], episode_idx: int, video_dir: str, num_herders: int):
    if 'total' not in reward_data or len(reward_data['total']) == 0:
        return

    steps = np.arange(len(reward_data['total']))
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Plot Cumulative Total
    cumulative_total = np.cumsum(reward_data['total'])
    ax.plot(steps, cumulative_total, label='Cumulative Total', color='purple', linewidth=2)
    
    # Plot Cumulative Components
    colors = ['green', 'red', 'darkred', 'blue', 'orange', 'cyan', 'magenta', 'brown', 'gray']
    idx = 0
    for key, val in reward_data.items():
        if key == 'total': continue
        if key == 'total_clipped': continue # Skip redundant key
        
        if len(val) == len(steps):
            cumulative_val = np.cumsum(val)
            color = colors[idx % len(colors)]
            ax.plot(steps, cumulative_val, label=key, linestyle='--', color=color, alpha=0.7)
            idx += 1
            
    ax.set_title(f'Episode {episode_idx} Cumulative Rewards (N={num_herders})')
    ax.set_xlabel('Step in Episode')
    ax.set_ylabel('Cumulative Reward (Scaled)')
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.legend(loc='best', fontsize='small')
    plot_filename = os.path.join(video_dir, f"reward_plot_ep_{episode_idx}_N{num_herders}.png")
    plt.savefig(plot_filename)
    plt.close(fig)

def evaluate_and_save_video(agent, episode_idx: int, video_dir: str, curr_manager: CurriculumManager, is_initial: bool = False) -> bool:
    min_h, max_h = curr_manager.get_current_range_h()
    min_s, max_s = curr_manager.get_current_range_s()
    
    if is_initial:
        num_herders_eval = min_h 
        num_sheep_eval = min_s
        print(f"Eval episode {episode_idx} (Initial Check) with N={num_herders_eval} herders, M={num_sheep_eval} sheep.")
    else:
        num_herders_eval = random.randint(min_h, max_h)
        num_sheep_eval = random.randint(min_s, max_s)
        print(f"Eval episode {episode_idx} with N={num_herders_eval} herders, M={num_sheep_eval} sheep (Curriculum: H:{min_h}-{max_h}, S:{min_s}-{max_s}).")

    env = HerdingEnv(num_herders=num_herders_eval)
    obs_list = env.reset(num_herders=num_herders_eval, num_sheep=num_sheep_eval, curriculum_level=curr_manager.current_level_idx) 
    
    # Initialize reward data dict
    reward_data = {}
    
    # Reset frames in inner env
    env.env.reset_frames()
    
    success = False
    info: Dict[str, Any] = {'success': False, 'reward_components': {}} 
    reward_scaled: float = 0.0
    
    done = False
    steps = 0
    
    # Render initial frame
    env.env.render()
    
    while not done and steps < env.max_steps:
        if not is_initial or steps > 0:
            actions, _, _, _, _, _, _ = agent.select_action(obs_list, deterministic=True) 
            obs_list, reward_scaled, done, info = env.step(actions)
        
        # Render frame
        env.env.render()
        
        if not is_initial and steps > 0: 
            if 'reward_components' in info: 
                # Initialize keys if first step
                if not reward_data:
                    for k in info['reward_components'].keys():
                        reward_data[k] = []
                    reward_data['total'] = []
                
                reward_data['total'].append(reward_scaled)
                for key, val in info['reward_components'].items():
                    if key in reward_data:
                        reward_data[key].append(val)
        
        steps += 1
        if info.get('success', False): 
            success = True
            
    filename = os.path.join(video_dir, f"ep_{episode_idx}_N{num_herders_eval}.mp4") 
    env.env.save_video(filename, fps=24)
    print(f"Saved video: {filename}")
    
    if not is_initial:
        plot_rewards(reward_data, episode_idx, video_dir, num_herders_eval)
    
    return success

# ==========================================
# Part 5: Main Loop
# ==========================================

def run_training():
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", type=int, default=0, help="Curriculum level index to train on")
    parser.add_argument("--load_model", type=str, default="", help="Path to model checkpoint to load")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate for actor and critic")
    args = parser.parse_args()

    curr_manager = CurriculumManager()
    curr_manager.current_level_idx = args.level
    print(f"*** FORCE SETTING CURRICULUM LEVEL TO {args.level} ***")
    print(f"Description: {curr_manager.get_current_desc()}")
    
    agent = MAPPOAgent()
    
    # Update LR if specified
    for param_group in agent.optimizer_actor.param_groups:
        param_group['lr'] = args.lr
    for param_group in agent.optimizer_critic.param_groups:
        param_group['lr'] = args.lr
    print(f"Set Learning Rate to: {args.lr}")
    
    global_step = 0
    
    if args.load_model:
        print(f"Loading model from {args.load_model}...")
        checkpoint = torch.load(args.load_model, map_location=agent.device)

        def load_compat(module, state):
            target = module.module if isinstance(module, nn.DataParallel) else module
            stripped = {k[len('module.'):] if k.startswith('module.') else k: v for k, v in state.items()}
            target.load_state_dict(stripped, strict=False)

        load_compat(agent.actor, checkpoint['actor'])
        load_compat(agent.critic, checkpoint['critic'])
        agent.optimizer_actor.load_state_dict(checkpoint['optimizer_actor'])
        agent.optimizer_critic.load_state_dict(checkpoint['optimizer_critic'])
        
        # Restore global_step to maintain entropy decay schedule
        # [Modified] Do NOT restore global_step for new curriculum levels!
        # We want entropy_coef to reset to high value (0.05) to encourage exploration in the new level.
        if 'step' in checkpoint:
            global_step = checkpoint['step'] # <--- 鎭㈠姝ユ暟
            print(f"Restored global_step: {global_step}")
            # 杩欐牱 frac 浼氭帴杩  1.0锛宔ntropy_coef 浼氫繚鎸佸湪鏈€灏忓€  (0.005)

            
        # If user manually set LR, we need to apply it AGAIN because loading optimizer state might have overwritten it
        if args.lr != 3e-4:
            for param_group in agent.optimizer_actor.param_groups:
                param_group['lr'] = args.lr
            for param_group in agent.optimizer_critic.param_groups:
                param_group['lr'] = args.lr
            print(f"Re-applied Learning Rate override: {args.lr}")
            
        print("Model loaded successfully.")

        # [Important Fix] Reset log_std to encourage exploration in the new level
        # Even if we load a converged model (low entropy), we want to boost exploration
        # to adapt to the new constraints (e.g., intrusion penalty).
        print("Resetting actor log_std to 0.0 (std=1.0) to revive exploration...")
        with torch.no_grad():
            actor_target = agent.actor.module if isinstance(agent.actor, nn.DataParallel) else agent.actor
            actor_target.log_std.fill_(0.0)
    
    run_id = str(int(time.time()))
    video_dir = os.path.join("videos", run_id)
    model_dir = os.path.join("models", run_id)
    os.makedirs(video_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)
    
    if _HAS_WANDB:
        wandb.init(project="herding_marl_v3", name=f"run_{run_id}_Level{args.level}") 
    
    MAX_STEPS = 2e12
    # [Modified] Optimized for 256 Envs + Frequent Updates
    # Reduce buffer to trigger updates more often (every ~200 steps per env)
    # 256 * 256 = 65536
    NUM_ENVS = 256 
    BUFFER_SIZE = 65536 
    
    # global_step is already initialized above
    buffer = []
    
    # Increased window size for more robust curriculum progression
    success_queue = deque(maxlen=200)
    
    print("\n*** Running Initial Evaluation (Episode 0) to verify modeling. ***")
    evaluate_and_save_video(agent, 0, video_dir, curr_manager, is_initial=True) 
    
    ep = 0 
    last_eval_ep = 0
    
    print(f"\nStarting Training with Curriculum Phase 1: {curr_manager.get_current_desc()}")
    
    # Initialize Parallel Envs
    envs = ParallelEnv([lambda: HerdingEnv() for _ in range(NUM_ENVS)])
    
    # Initial Reset
    min_h, max_h = curr_manager.get_current_range_h()
    min_s, max_s = curr_manager.get_current_range_s()
    
    reset_args_list = []
    for _ in range(NUM_ENVS):
        h = random.randint(min_h, max_h)
        s = random.randint(min_s, max_s)
        reset_args_list.append({"num_herders": h, "num_sheep": s, "curriculum_level": curr_manager.current_level_idx})
        
    obs_lists = envs.reset(reset_args_list)
    
    # Track trajectories for each env
    # Each element is a list of transitions for that env's current episode
    env_trajectories = [[] for _ in range(NUM_ENVS)]
    
    # Track episode stats
    ep_rewards = np.zeros(NUM_ENVS)
    ep_lens = np.zeros(NUM_ENVS)

    while global_step < MAX_STEPS:
        # Collect all obs from all envs
        # obs_lists is [env1_obs_list, env2_obs_list, ...]
        
        # Agent act (Batched)
        (actions_list, log_probs_list, values_list, global_infos) = agent.select_action_batch(obs_lists)
        
        # Step async
        # We step all envs. ParallelEnv handles it.
        envs.step_async(range(NUM_ENVS), actions_list)
        results = envs.step_wait(range(NUM_ENVS))
        
        # Process results
        for i, (res, actions, log_probs, value, g_info) in enumerate(zip(results, actions_list, log_probs_list, values_list, global_infos)):
            next_obs, reward, done, info = res
            
            # Store transition
            # We need to store: (obs, act, logp, val, rew, h_g, s_g, c_g, m_g)
            # obs_lists[i] is the current obs
            h_g, s_g, c_g, m_g = g_info
            
            # We need to store per-agent data.
            # actions is (N, 2), log_probs is (N,), value is scalar
            # But collate_trajectories expects a list of transitions where each transition contains data for ALL agents in that step?
            # Let's check collate_trajectories.
            # It iterates over trajectories.
            # `traj_data = ep_transitions[t*num_h + i]` -> It seems it expects flattened transitions per agent?
            # No, `ep_transitions` in original code was:
            # `ep_transitions.append((obs_list[i], actions[i], log_probs[i], value, reward, h_g, s_g, c_g, m_g))`
            # So it stored ONE transition PER AGENT.
            
            # So here we need to append N transitions to env_trajectories[i].
            current_obs_list = obs_lists[i]
            N = len(current_obs_list)
            
            for k in range(N):
                env_trajectories[i].append({
                    'obs': current_obs_list[k],
                    'act': actions[k],
                    'logp': log_probs[k],
                    'val': value, # Shared value for all agents in this step
                    'rew': reward, # Shared reward
                    'h_g': h_g,
                    's_g': s_g,
                    'c_g': c_g,
                    'm_g': m_g
                })
            
            ep_rewards[i] += reward
            ep_lens[i] += 1
            global_step += 1 # Count total agent steps? Or env steps? Usually env steps.
            # But original code: `global_step += 1` inside the loop, so it counted env steps.
            
            if done:
                ep += 1
                
                # Calculate GAE for this episode
                # We have N agents. The trajectory is interleaved?
                # No, `env_trajectories[i]` contains:
                # Step 0: Agent 0, Agent 1, ...
                # Step 1: Agent 0, Agent 1, ...
                
                # We need to separate by agent to calculate GAE correctly?
                # Value function is for the TEAM (global state).
                # So V(s_t) is same for all agents.
                # Reward r_t is same for all agents.
                # So GAE is same for all agents.
                
                # We can calculate GAE once per step.
                # But `buffer` stores per-agent transitions.
                
                # Let's extract unique steps to calc GAE
                # Steps = len(env_trajectories[i]) // N
                steps = len(env_trajectories[i]) // N
                
                # Extract values and rewards per step
                # They are repeated N times.
                vals = [env_trajectories[i][t*N]['val'] for t in range(steps)]
                rews = [env_trajectories[i][t*N]['rew'] for t in range(steps)]
                
                last_val = 0 # Terminal value is 0 for done
                gae = 0
                
                # Calculate returns
                returns = []
                for t in reversed(range(steps)):
                    delta = rews[t] + agent.gamma * last_val - vals[t]
                    gae = delta + agent.gamma * agent.gae_lambda * gae
                    ret = gae + vals[t]
                    returns.insert(0, ret)
                    last_val = vals[t]
                
                # Add to main buffer
                # We need to add (obs, act, ret, gae, logp, val, ...)
                # We need to distribute `ret` and `gae` back to all agents in that step
                
                for t in range(steps):
                    ret_t = returns[t]
                    gae_t = ret_t - vals[t] # Re-derive GAE or just use the one computed?
                    # Wait, `gae` variable above changes.
                    # Let's store GAEs too.
                    pass
                
                # Re-loop to add to buffer
                # Efficient way:
                curr_gae = 0
                curr_val = 0
                
                # We need to iterate backwards again or store them.
                # Let's just store them in a list.
                batch_ret = [0] * steps
                batch_gae = [0] * steps
                
                last_val = 0
                gae = 0
                for t in reversed(range(steps)):
                    delta = rews[t] + agent.gamma * last_val - vals[t]
                    gae = delta + agent.gamma * agent.gae_lambda * gae
                    batch_ret[t] = gae + vals[t]
                    batch_gae[t] = gae
                    last_val = vals[t]
                    
                # Now add to buffer
                for t in range(steps):
                    for k in range(N):
                        idx_in_traj = t*N + k
                        item = env_trajectories[i][idx_in_traj]
                        buffer.append((
                            item['obs'], item['act'], batch_ret[t], batch_gae[t], 
                            item['logp'], item['val'],
                            item['h_g'], item['s_g'], item['c_g'], item['m_g']
                        ))
                
                # Reset trajectory
                env_trajectories[i] = []
                
                # Log
                success_queue.append(1 if info['success'] else 0)
                
                if ep % 500 == 0: # Log less frequently due to 512 parallel envs
                    success_rate = np.mean(success_queue) if len(success_queue) > 0 else 0.0
                    print(f"Ep {ep} | Step {global_step} | N={N} | Rew: {ep_rewards[i]:.2f} | SuccRate: {success_rate:.2f} | Level: {curr_manager.current_level_idx}") 
                    
                    if _HAS_WANDB:
                        metrics = {
                            "reward": ep_rewards[i],
                            "ep_len": ep_lens[i],
                            "global_step": global_step,
                            "success_rate": success_rate,
                            "num_herders_ep": N,
                            "curriculum_level": curr_manager.current_level_idx,
                            "actor_lr": agent.optimizer_actor.param_groups[0]['lr'],
                            "critic_lr": agent.optimizer_critic.param_groups[0]['lr'],
                            "entropy_coef": agent.entropy_coef
                        }
                        wandb.log(metrics)
                
                # Curriculum (DISABLED for manual control)
                # if len(success_queue) == success_queue.maxlen:
                #     current_sr = np.mean(success_queue)
                #     advanced, msg = curr_manager.check_and_advance(current_sr)
                #     if advanced:
                #         # Clear queue to ensure next level is evaluated on fresh data
                #         success_queue.clear()
                
                # Reset Env Stats
                ep_rewards[i] = 0
                ep_lens[i] = 0
                
                # Reset Env (Curriculum)
                min_h, max_h = curr_manager.get_current_range_h()
                min_s, max_s = curr_manager.get_current_range_s()
                
                new_h = random.randint(min_h, max_h)
                new_s = random.randint(min_s, max_s)
                new_outliers = curr_manager.get_current_outliers()

                # Reset this specific env
                new_obs = envs.reset_one(i, {"num_herders": new_h, "num_sheep": new_s, "curriculum_level": curr_manager.current_level_idx, "num_outliers": new_outliers})
                obs_lists[i] = new_obs

                
            else:
                obs_lists[i] = next_obs
                
        # Check buffer size
        if len(buffer) >= BUFFER_SIZE:
            a_loss, c_loss, ent, mean_adv, std_adv = agent.update(buffer, global_step)
            buffer = []
            if _HAS_WANDB:
                wandb.log({
                    "a_loss": a_loss, 
                    "c_loss": c_loss, 
                    "entropy": ent,
                    "mean_advantage": mean_adv,
                    "std_advantage": std_adv
                })
                
            # Save Checkpoint & Eval
            # Do this inside update loop to avoid blocking too often?
            # Or just every X updates.
            # Let's keep it simple.
            
            if ep % 1000 < 50: # Approximate check
                 # We don't want to eval every update if updates are frequent.
                 pass

        if ep - last_eval_ep >= 1000:
            last_eval_ep = ep
            print(f"--- Running Eval at Ep {ep} ---")
            # Run evaluation
            eval_success = evaluate_and_save_video(agent, ep, video_dir, curr_manager)
            
            if _HAS_WANDB:
                wandb.log({"eval_success": 1 if eval_success else 0})
            
            # Save Checkpoint
            # Handle DataParallel wrapping if present
            actor_state = agent.actor.module.state_dict() if isinstance(agent.actor, nn.DataParallel) else agent.actor.state_dict()
            critic_state = agent.critic.module.state_dict() if isinstance(agent.critic, nn.DataParallel) else agent.critic.state_dict()
            
            ckpt_path = os.path.join(model_dir, f"checkpoint_{ep}.pt")
            torch.save({
                'actor': actor_state,
                'critic': critic_state,
                'optimizer_actor': agent.optimizer_actor.state_dict(),
                'optimizer_critic': agent.optimizer_critic.state_dict(),
                'ep': ep,
                'step': global_step,
                'curr_level': curr_manager.current_level_idx
            }, ckpt_path)
            print(f"Saved model to {ckpt_path}")
             
    # Cleanup
    envs.close()

if __name__ == "__main__":
    # Set start method to spawn for compatibility
    try:
        mp.set_start_method('spawn', force=True)
        # Fix for "Too many open files" with large num_envs
        mp.set_sharing_strategy('file_system')
    except RuntimeError as e:
        print(f"Warning: {e}")
    
    run_training()

    

    