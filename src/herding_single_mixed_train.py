import argparse
import json
import os
import random
import sys
import time
from collections import deque
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.multiprocessing as mp

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(_THIS_DIR)
sys.path.append(os.path.dirname(_THIS_DIR))
sys.path.append(os.path.dirname(os.path.dirname(_THIS_DIR)))

import herding_marl_sb3_skill as skill

try:
    import wandb
    _HAS_WANDB = True
except Exception:
    _HAS_WANDB = False

try:
    from torch.utils.tensorboard import SummaryWriter
    _HAS_TENSORBOARD = True
except Exception:
    SummaryWriter = None
    _HAS_TENSORBOARD = False


def append_jsonl(path: str, row: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    clean = {}
    for key, value in row.items():
        if isinstance(value, (np.floating, np.integer)):
            clean[key] = value.item()
        elif isinstance(value, np.ndarray):
            clean[key] = value.tolist()
        else:
            clean[key] = value
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(clean, ensure_ascii=False, sort_keys=True) + "\n")


# =========================================================
# Scaling rule: keep 20 sheep -> 15x15 arena, goal radius 2.5
# sheep <= 20 : no shrinking
# sheep > 20  : scale by sqrt(n / 20)
# =========================================================
def compute_scaled_params(
    n_sheep: int,
    base_sheep: int = 20,
    base_arena_size: float = 15.0,
    base_goal_radius: float = 3.0,
    arena_scale_power: float = 0.55,
    goal_scale_power: float = 0.45,
    goal_radius_extra_per_sheep: float = 0.0,
) -> Tuple[float, float, float]:
    raw_scale = (float(n_sheep) / float(base_sheep)) ** float(arena_scale_power)
    scale = max(1.0, float(raw_scale))
    arena_size = float(base_arena_size) * scale
    goal_scale = max(1.0, (float(n_sheep) / float(base_sheep)) ** float(goal_scale_power))
    extra_radius = max(0.0, float(n_sheep) - float(base_sheep)) * max(0.0, float(goal_radius_extra_per_sheep))
    goal_radius = float(base_goal_radius) * goal_scale + extra_radius
    return scale, arena_size, goal_radius


class MixedHerdingEnv(skill.HerdingSkillEnv):
    def __init__(
        self,
        num_herders: int = 1,
        arena_size: float = 15.0,
        max_steps: int = 1000,
        scale_env_with_sheep: bool = True,
        base_sheep: int = 20,
        base_arena_size: float = 15.0,
        base_goal_radius: float = 3.0,
        arena_scale_power: float = 0.55,
        goal_scale_power: float = 0.45,
        goal_radius_extra_per_sheep: float = 0.0,
        recovered_event_bonus: float = 40.0,
    ):
        super().__init__(task="mixed", num_herders=num_herders, arena_size=arena_size, max_steps=max_steps)
        self.scale_env_with_sheep = bool(scale_env_with_sheep)
        self.base_sheep = int(base_sheep)
        self.base_arena_size = float(base_arena_size)
        self.base_goal_radius = float(base_goal_radius)
        self.arena_scale_power = float(arena_scale_power)
        self.goal_scale_power = float(goal_scale_power)
        self.goal_radius_extra_per_sheep = float(goal_radius_extra_per_sheep)
        self.current_goal_radius = float(base_goal_radius)
        self.w_recovered_event = float(recovered_event_bonus)

    def _apply_scaled_env(self, num_sheep: int) -> None:
        _, arena_size, goal_radius = compute_scaled_params(
            n_sheep=int(num_sheep),
            base_sheep=self.base_sheep,
            base_arena_size=self.base_arena_size,
            base_goal_radius=self.base_goal_radius,
            arena_scale_power=self.arena_scale_power,
            goal_scale_power=self.goal_scale_power,
            goal_radius_extra_per_sheep=self.goal_radius_extra_per_sheep,
        )
        self.arena_size = float(arena_size)
        self.current_goal_radius = float(goal_radius)
        self.env_config["arena_length"] = float(arena_size)
        self.env_config["arena_width"] = float(arena_size)
        self.env_config["num_sheep"] = int(num_sheep)
        self.env_config["min_sheep_count"] = int(num_sheep)

        if self.env is not None:
            self.env.arena_length = float(arena_size)
            self.env.arena_width = float(arena_size)
            self.env.goal_tolreance = float(goal_radius)

    def reset(
        self,
        num_herders: int = None,
        num_sheep: int = None,
        num_outliers: int = None,
        num_outlier_groups: Optional[int] = None,
        outlier_group_sizes: Optional[Sequence[int]] = None,
        outlier_group_size_min: int = 1,
        outlier_group_size_max: int = 8,
    ):
        if num_sheep is None:
            num_sheep = int(self.env_config["num_sheep"])
        if self.scale_env_with_sheep:
            self._apply_scaled_env(int(num_sheep))
        obs_list = super().reset(
            num_herders=num_herders,
            num_sheep=num_sheep,
            num_outliers=num_outliers,
            num_outlier_groups=num_outlier_groups,
            outlier_group_sizes=outlier_group_sizes,
            outlier_group_size_min=outlier_group_size_min,
            outlier_group_size_max=outlier_group_size_max,
        )
        if self.env is not None:
            self.env.goal_tolreance = float(self.current_goal_radius)
        return obs_list

    def step(self, actions: np.ndarray):
        flat_actions = actions.flatten().astype(np.float32)
        base_state = self._snapshot_env_state()
        pre_summary = self._get_state_summary()
        pre_metrics = pre_summary["metrics"]
        pre_outlier_ids = pre_summary["partition"]["outlier_ids"].copy()
        pre_dog_positions = pre_summary["dog_positions"]
        has_outlier_scene = len(pre_outlier_ids) > 0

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
        recovered_bonus = 0.0
        step_reward = self.w_step
        collision_reward = 0.0
        sheep_in_goal_reward = 0.0

        if flock_in_goal:
            if not self.success:
                terminal_reward = self.w_terminal
                self.success = True
            done = True
        elif self.step_count >= self.max_steps:
            done = True

        if recovered_event:
            recovered_bonus = self.w_recovered_event

        coll_count = 0
        for i in range(self.num_herders):
            for j in range(i + 1, self.num_herders):
                if np.linalg.norm(dog_positions[i] - dog_positions[j]) < 0.5:
                    coll_count += 1
        collision_reward = coll_count * self.w_collision

        delta_in_goal = in_goal_count - self.prev_in_goal_count
        sheep_in_goal_reward = delta_in_goal * self.w_sheep_in_goal
        shared_sparse_reward = terminal_reward + recovered_bonus + step_reward + collision_reward + sheep_in_goal_reward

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
                _ = self.env.step(cf_actions)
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
                if len(pre_outlier_ids) > 0:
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

                if has_outlier_scene:
                    per_agent_dense[i] = outlier_approach_i + recovery_progress_i + intrusion_i
                else:
                    per_agent_dense[i] = approach_i + core_progress_i + compact_i + intrusion_i

            self._restore_env_state(real_state)

        self.prev_in_goal_count = in_goal_count
        self.prev_core_centroid = real_metrics["core_centroid"].copy()
        self.prev_dog_to_core_dists = curr_dog_to_core_dists.astype(np.float32)

        shared_total_raw = shared_sparse_reward + float(per_agent_dense.mean())
        shared_total_scaled = float(np.clip(shared_total_raw * skill.SCALE_FACTOR, -10.0, 10.0))

        info = {
            "success": self.success,
            "task": self.task,
            "mixed_has_outlier_scene": bool(has_outlier_scene),
            "recovered_event": recovered_event,
            "goal_event": bool(flock_in_goal),
            "in_cage_ratio": in_goal_count / total_sheep if total_sheep > 0 else 0.0,
            "num_herders": self.num_herders,
            "reward_components": {
                "total_clipped": shared_total_scaled,
                "shared_sparse": shared_sparse_reward * skill.SCALE_FACTOR,
                "terminal": terminal_reward * skill.SCALE_FACTOR,
                "recovered_bonus": recovered_bonus * skill.SCALE_FACTOR,
                "step": step_reward * skill.SCALE_FACTOR,
                "collision": collision_reward * skill.SCALE_FACTOR,
                "sheep_in_goal": sheep_in_goal_reward * skill.SCALE_FACTOR,
                "mean_approach_core": float(per_agent_approach.mean()) * skill.SCALE_FACTOR,
                "mean_core_progress_cf": float(per_agent_core_progress.mean()) * skill.SCALE_FACTOR,
                "mean_compact_cf": float(per_agent_compact.mean()) * skill.SCALE_FACTOR,
                "mean_recovery_progress_cf": float(per_agent_recovery_progress.mean()) * skill.SCALE_FACTOR,
                "mean_outlier_approach": float(per_agent_outlier_approach.mean()) * skill.SCALE_FACTOR,
                "mean_collect_dense": float(per_agent_collect_dense.mean()) * skill.SCALE_FACTOR,
                "mean_intrusion": float(per_agent_intrusion.mean()) * skill.SCALE_FACTOR,
            },
            "reward_components_raw": {
                "total": shared_total_raw,
                "shared_sparse": shared_sparse_reward,
                "terminal": terminal_reward,
                "recovered_bonus": recovered_bonus,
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
                "mixed_has_outlier_scene": 1.0 if has_outlier_scene else 0.0,
            },
        }
        return self._get_observations(), shared_total_scaled, bool(done), info


class ParallelMixedEnv(skill.ParallelEnv):
    pass


def build_train_cfg(args) -> Dict[str, int]:
    return {
        "min_herders": int(args.min_herders),
        "max_herders": int(args.max_herders),
        "min_sheep": int(args.min_sheep),
        "max_sheep": int(args.max_sheep),
        "num_outliers_min": int(args.num_outliers_min),
        "num_outliers_max": int(args.num_outliers_max),
        "outlier_values_are_groups": bool(args.outlier_values_are_groups),
        "outlier_group_size_min": int(args.outlier_group_size_min),
        "outlier_group_size_max": int(args.outlier_group_size_max),
    }


def sample_outlier_group_sizes(
    num_groups: int,
    num_sheep: int,
    size_min: int,
    size_max: int,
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
    sizes = [size_min for _ in range(num_groups)]
    remaining = int(max_total - min_total)
    order = list(range(num_groups))
    random.shuffle(order)
    for idx in order:
        if remaining <= 0:
            break
        add = random.randint(0, min(size_max - sizes[idx], remaining))
        sizes[idx] += add
        remaining -= add
    return [int(max(size_min, min(size_max, x))) for x in sizes]


def sample_reset_args(train_cfg: Dict[str, int]) -> Dict[str, Any]:
    num_sheep = random.randint(train_cfg["min_sheep"], train_cfg["max_sheep"])
    num_outliers = random.randint(train_cfg["num_outliers_min"], train_cfg["num_outliers_max"])
    out = {
        "num_herders": random.randint(train_cfg["min_herders"], train_cfg["max_herders"]),
        "num_sheep": num_sheep,
        "num_outliers": num_outliers,
    }
    if train_cfg.get("outlier_values_are_groups", False):
        group_sizes = sample_outlier_group_sizes(
            num_outliers,
            num_sheep,
            train_cfg["outlier_group_size_min"],
            train_cfg["outlier_group_size_max"],
        )
        out["num_outlier_groups"] = int(num_outliers)
        out["num_outliers"] = int(sum(group_sizes))
        out["outlier_group_sizes"] = group_sizes
    return out


def evaluate_and_save_video(
    agent: skill.PPOAgent,
    episode_idx: int,
    video_dir: str,
    train_cfg: Dict[str, int],
    args: argparse.Namespace,
    is_initial: bool = False,
) -> bool:
    reset_args = sample_reset_args(train_cfg)
    print(
        f"Eval episode {episode_idx} | "
        f"N={reset_args['num_herders']}, S={reset_args['num_sheep']}, O={reset_args['num_outliers']}"
    )

    env = MixedHerdingEnv(
        num_herders=reset_args["num_herders"],
        arena_size=args.base_arena_size,
        max_steps=args.max_episode_steps,
        scale_env_with_sheep=not args.disable_scale_env,
        base_sheep=args.base_sheep,
        base_arena_size=args.base_arena_size,
        base_goal_radius=args.base_goal_radius,
        arena_scale_power=args.arena_scale_power,
        goal_scale_power=args.goal_scale_power,
        goal_radius_extra_per_sheep=args.goal_radius_extra_per_sheep,
        recovered_event_bonus=args.recovered_event_bonus,
    )
    obs_list = env.reset(**reset_args)

    reward_data: Dict[str, List[float]] = {}
    frames: List[np.ndarray] = []
    success = False
    info: Dict[str, Any] = {"success": False, "reward_components": {}, "reward_components_raw": {}}
    done = False
    steps = 0

    frames.append(skill.render_frame(env, episode_idx, steps, info))
    while not done and steps < env.max_steps:
        actions_list, _, _, _ = agent.select_action_batch([obs_list], deterministic=True)
        obs_list, _, done, info = env.step(actions_list[0])
        steps += 1
        frames.append(skill.render_frame(env, episode_idx, steps, info))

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

    filename = os.path.join(
        video_dir,
        f"ep_{episode_idx}_N{reset_args['num_herders']}_S{reset_args['num_sheep']}_O{reset_args['num_outliers']}.mp4",
    )
    try:
        skill.save_video_from_frames(frames, filename, fps=24)
        print(f"Saved video: {filename}")
    except Exception as e:
        print(f"Failed to save video {filename}: {e}")

    if not is_initial:
        skill.plot_rewards(reward_data, episode_idx, video_dir, reset_args["num_herders"])
    return success


def evaluate_fixed_cases(
    agent: skill.PPOAgent,
    args: argparse.Namespace,
    n_eval_per_case: int = 8,
) -> Dict[str, float]:
    metrics: Dict[str, List[float]] = {
        "eval/no_outlier_success": [],
        "eval/with_outlier_success": [],
        "eval/all_success": [],
        "eval/no_outlier_steps": [],
        "eval/with_outlier_steps": [],
    }

    outlier_values = list(range(int(args.num_outliers_min), int(args.num_outliers_max) + 1))
    for num_outliers in outlier_values:
        metrics.setdefault(f"eval/O{num_outliers}_success", [])
        metrics.setdefault(f"eval/O{num_outliers}_steps", [])
        for _ in range(n_eval_per_case):
            num_sheep = random.randint(args.min_sheep, args.max_sheep)
            reset_kwargs: Dict[str, Any] = {
                "num_herders": random.randint(args.min_herders, args.max_herders),
                "num_sheep": num_sheep,
            }
            if bool(args.outlier_values_are_groups):
                group_sizes = sample_outlier_group_sizes(
                    num_outliers,
                    num_sheep,
                    args.outlier_group_size_min,
                    args.outlier_group_size_max,
                )
                reset_kwargs["num_outlier_groups"] = int(num_outliers)
                reset_kwargs["num_outliers"] = int(sum(group_sizes))
                reset_kwargs["outlier_group_sizes"] = group_sizes
            else:
                reset_kwargs["num_outliers"] = int(num_outliers)
            env = MixedHerdingEnv(
                num_herders=reset_kwargs["num_herders"],
                arena_size=args.base_arena_size,
                max_steps=args.max_episode_steps,
                scale_env_with_sheep=not args.disable_scale_env,
                base_sheep=args.base_sheep,
                base_arena_size=args.base_arena_size,
                base_goal_radius=args.base_goal_radius,
                arena_scale_power=args.arena_scale_power,
                goal_scale_power=args.goal_scale_power,
                goal_radius_extra_per_sheep=args.goal_radius_extra_per_sheep,
                recovered_event_bonus=args.recovered_event_bonus,
            )
            obs_list = env.reset(**reset_kwargs)
            done = False
            steps = 0
            info: Dict[str, Any] = {"success": False}
            while not done and steps < env.max_steps:
                actions_list, _, _, _ = agent.select_action_batch([obs_list], deterministic=True)
                obs_list, _, done, info = env.step(actions_list[0])
                steps += 1
            succ = 1.0 if info.get("success", False) else 0.0
            metrics["eval/all_success"].append(succ)
            metrics[f"eval/O{num_outliers}_success"].append(succ)
            metrics[f"eval/O{num_outliers}_steps"].append(float(steps))
            if num_outliers == 0:
                metrics["eval/no_outlier_success"].append(succ)
                metrics["eval/no_outlier_steps"].append(float(steps))
            else:
                metrics["eval/with_outlier_success"].append(succ)
                metrics["eval/with_outlier_steps"].append(float(steps))

    out: Dict[str, float] = {}
    for k, v in metrics.items():
        if len(v) > 0:
            out[k] = float(np.mean(v))
    return out


def run_training() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--load_model", type=str, default="")
    parser.add_argument("--ignore_optimizer_on_load", action="store_true")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--num_envs", type=int, default=128)
    parser.add_argument("--buffer_size", type=int, default=32768)
    parser.add_argument("--eval_every", type=int, default=1000)
    parser.add_argument("--log_every", type=int, default=500)
    parser.add_argument("--max_steps", type=float, default=2e12)
    parser.add_argument("--min_herders", type=int, default=1)
    parser.add_argument("--max_herders", type=int, default=3)
    parser.add_argument("--min_sheep", type=int, default=10)
    parser.add_argument("--max_sheep", type=int, default=50)
    parser.add_argument("--num_outliers_min", type=int, default=0)
    parser.add_argument("--num_outliers_max", type=int, default=3)
    parser.add_argument("--outlier_values_are_groups", action="store_true")
    parser.add_argument("--outlier_group_size_min", type=int, default=1)
    parser.add_argument("--outlier_group_size_max", type=int, default=8)
    parser.add_argument("--base_sheep", type=int, default=20)
    parser.add_argument("--base_arena_size", type=float, default=15.0)
    parser.add_argument("--base_goal_radius", type=float, default=3.0)
    parser.add_argument("--arena_scale_power", type=float, default=0.55)
    parser.add_argument("--goal_scale_power", type=float, default=0.45)
    parser.add_argument("--goal_radius_extra_per_sheep", type=float, default=0.0)
    parser.add_argument("--disable_scale_env", action="store_true")
    parser.add_argument("--max_episode_steps", type=int, default=1000)
    parser.add_argument("--recovered_event_bonus", type=float, default=40.0)
    parser.add_argument("--run_id", type=str, default="")
    parser.add_argument("--wandb_project", type=str, default="herding_marl_v3")
    parser.add_argument("--wandb_name", type=str, default="")
    parser.add_argument("--wandb_mode", type=str, default="online", choices=["online", "offline", "disabled"])
    parser.add_argument("--log_dir", type=str, default="logs")
    parser.add_argument("--tensorboard_log_dir", type=str, default="tensorboard/herding-design-lab")
    args = parser.parse_args()

    train_cfg = build_train_cfg(args)
    print("*** TASK: mixed ***")
    print(f"Train setting: {train_cfg}")

    agent = skill.PPOAgent(actor_lr=args.lr, critic_lr=args.lr)
    for param_group in agent.optimizer_actor.param_groups:
        param_group["lr"] = args.lr
    for param_group in agent.optimizer_critic.param_groups:
        param_group["lr"] = args.lr

    global_step = 0
    if args.load_model:
        print(f"Loading model from {args.load_model}...")
        ckpt = torch.load(args.load_model, map_location=agent.device)
        if "actor" in ckpt:
            skill.load_state(agent.actor, ckpt["actor"])
        if "critic" in ckpt:
            skill.load_state(agent.critic, ckpt["critic"])
        if not args.ignore_optimizer_on_load and "optimizer_actor" in ckpt:
            try:
                agent.optimizer_actor.load_state_dict(ckpt["optimizer_actor"])
            except Exception as e:
                print(f"Skip loading actor optimizer: {e}")
        if not args.ignore_optimizer_on_load and "optimizer_critic" in ckpt:
            try:
                agent.optimizer_critic.load_state_dict(ckpt["optimizer_critic"])
            except Exception as e:
                print(f"Skip loading critic optimizer: {e}")
        for param_group in agent.optimizer_actor.param_groups:
            param_group["lr"] = args.lr
        for param_group in agent.optimizer_critic.param_groups:
            param_group["lr"] = args.lr
        global_step = int(ckpt.get("step", 0))
        print(f"Resume global_step: {global_step}")
        print("Model loaded successfully.")
        with torch.no_grad():
            agent.actor.log_std.fill_(0.0)

    run_id = args.run_id.strip() if args.run_id.strip() else f"mixed_{int(time.time())}"
    video_dir = os.path.join("videos", run_id)
    model_dir = os.path.join("models", run_id)
    log_dir = os.path.join(args.log_dir, run_id)
    tensorboard_dir = os.path.join(args.tensorboard_log_dir, run_id)
    os.makedirs(video_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    train_events_path = os.path.join(log_dir, "train_events.jsonl")
    append_jsonl(train_events_path, {"event": "start", "time": time.time(), "run_id": run_id, "args": vars(args), "train_cfg": train_cfg})

    tb_writer = SummaryWriter(tensorboard_dir) if _HAS_TENSORBOARD else None

    if _HAS_WANDB and args.wandb_mode != "disabled":
        wandb.init(
            project=args.wandb_project,
            name=args.wandb_name if args.wandb_name else f"run_{run_id}",
            config=vars(args),
            mode=args.wandb_mode,
        )

    print("\n*** Running Initial Evaluation ***")
    evaluate_and_save_video(agent, 0, video_dir, train_cfg, args, is_initial=True)
    if tb_writer is not None:
        tb_writer.add_text("run/train_cfg", json.dumps(train_cfg, sort_keys=True), 0)
    if _HAS_WANDB and args.wandb_mode != "disabled":
        init_eval = evaluate_fixed_cases(agent, args, n_eval_per_case=4)
        wandb.log(init_eval)
    else:
        init_eval = evaluate_fixed_cases(agent, args, n_eval_per_case=4)
    append_jsonl(train_events_path, {"event": "eval", "time": time.time(), "episode": 0, "global_step": int(global_step), **init_eval})
    if tb_writer is not None:
        for k, v in init_eval.items():
            tb_writer.add_scalar(k, float(v), global_step)
        tb_writer.flush()

    ep = 0
    last_eval_ep = 0
    success_queue = deque(maxlen=200)
    buffer: List[Tuple] = []

    envs = ParallelMixedEnv([
        lambda arena_size=args.base_arena_size, max_steps=args.max_episode_steps,
               scale_env_with_sheep=not args.disable_scale_env,
               base_sheep=args.base_sheep,
               base_arena_size=args.base_arena_size,
               base_goal_radius=args.base_goal_radius,
               arena_scale_power=args.arena_scale_power,
               goal_scale_power=args.goal_scale_power,
               goal_radius_extra_per_sheep=args.goal_radius_extra_per_sheep,
               recovered_event_bonus=args.recovered_event_bonus:
        MixedHerdingEnv(
            num_herders=args.min_herders,
            arena_size=arena_size,
            max_steps=max_steps,
            scale_env_with_sheep=scale_env_with_sheep,
            base_sheep=base_sheep,
            base_arena_size=base_arena_size,
            base_goal_radius=base_goal_radius,
            arena_scale_power=arena_scale_power,
            goal_scale_power=goal_scale_power,
            goal_radius_extra_per_sheep=goal_radius_extra_per_sheep,
            recovered_event_bonus=recovered_event_bonus,
        )
        for _ in range(args.num_envs)
    ])
    reset_args_list = [sample_reset_args(train_cfg) for _ in range(args.num_envs)]
    obs_lists = envs.reset(reset_args_list)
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
                skill.compute_returns_and_store(env_trajectories[i], agent, buffer)
                env_trajectories[i] = []
                success_queue.append(1 if info.get("success", False) else 0)

                if ep % args.log_every == 0:
                    success_rate = np.mean(success_queue) if len(success_queue) > 0 else 0.0
                    num_h = len(current_obs_list)
                    print(f"Ep {ep} | Step {global_step} | N={num_h} | Rew: {ep_rewards[i]:.2f} | SuccRate: {success_rate:.2f}")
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
                    append_jsonl(train_events_path, {"event": "train", "time": time.time(), "episode": int(ep), **log_dict})
                    if tb_writer is not None:
                        for k, v in log_dict.items():
                            if isinstance(v, (int, float)):
                                tb_writer.add_scalar(k, float(v), global_step)
                        tb_writer.flush()
                    if _HAS_WANDB and args.wandb_mode != "disabled":
                        wandb.log(log_dict)

                ep_rewards[i] = 0.0
                ep_lens[i] = 0
                new_obs = envs.reset_one(i, sample_reset_args(train_cfg))
                obs_lists[i] = new_obs

        if len(buffer) >= args.buffer_size:
            update_metrics = agent.update(buffer, global_step, target_batch_size=args.buffer_size)
            if update_metrics is not None:
                append_jsonl(
                    train_events_path,
                    {"event": "update", "time": time.time(), "episode": int(ep), "global_step": int(global_step), **update_metrics},
                )
                if tb_writer is not None:
                    for k, v in update_metrics.items():
                        if isinstance(v, (int, float)):
                            tb_writer.add_scalar(k, float(v), global_step)
                    tb_writer.flush()
            if update_metrics is not None and _HAS_WANDB and args.wandb_mode != "disabled":
                wandb.log(update_metrics)
            buffer.clear()

        if ep - last_eval_ep >= args.eval_every:
            last_eval_ep = ep
            print(f"--- Running Eval at Ep {ep} ---")
            eval_success = evaluate_and_save_video(agent, ep, video_dir, train_cfg, args)
            eval_log = {"eval_success_video_case": 1 if eval_success else 0}
            eval_log.update(evaluate_fixed_cases(agent, args, n_eval_per_case=4))
            append_jsonl(train_events_path, {"event": "eval", "time": time.time(), "episode": int(ep), "global_step": int(global_step), **eval_log})
            if tb_writer is not None:
                for k, v in eval_log.items():
                    tb_writer.add_scalar(k, float(v), global_step)
                tb_writer.flush()
            if _HAS_WANDB and args.wandb_mode != "disabled":
                wandb.log(eval_log)
            ckpt_path = os.path.join(model_dir, f"checkpoint_{ep}.pt")
            skill.save_checkpoint(agent, ckpt_path, ep, global_step, "mixed", train_cfg)
            print(f"Saved model to {ckpt_path}")

    final_ckpt_path = os.path.join(model_dir, f"checkpoint_final_ep{ep}_step{global_step}.pt")
    skill.save_checkpoint(agent, final_ckpt_path, ep, global_step, "mixed", train_cfg)
    print(f"Saved final model to {final_ckpt_path}")
    append_jsonl(
        train_events_path,
        {"event": "finish", "time": time.time(), "episode": int(ep), "global_step": int(global_step), "checkpoint": final_ckpt_path},
    )
    envs.close()
    if tb_writer is not None:
        tb_writer.close()
    if _HAS_WANDB and args.wandb_mode != "disabled":
        wandb.finish()


if __name__ == "__main__":
    try:
        mp.set_start_method("spawn", force=True)
        mp.set_sharing_strategy("file_system")
    except RuntimeError as e:
        print(f"Warning: {e}")
    run_training()
