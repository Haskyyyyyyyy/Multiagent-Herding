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
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical, Normal

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(_THIS_DIR)

import herding_marl_sb3_skill as skill
from herding_single_mixed_train import (
    MixedHerdingEnv,
    build_train_cfg,
    compute_scaled_params,
    sample_outlier_group_sizes,
    sample_reset_args,
)

try:
    from torch.utils.tensorboard import SummaryWriter
    _HAS_TENSORBOARD = True
except Exception:
    SummaryWriter = None
    _HAS_TENSORBOARD = False


def append_jsonl(path: str, row: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    clean: Dict[str, Any] = {}
    for k, v in row.items():
        if isinstance(v, (np.floating, np.integer)):
            clean[k] = v.item()
        elif isinstance(v, np.ndarray):
            clean[k] = v.tolist()
        else:
            clean[k] = v
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(clean, ensure_ascii=False, sort_keys=True) + "\n")


def layer_init(layer: nn.Linear, std: float = np.sqrt(2), bias_const: float = 0.0) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


def active_sheep_positions(env: MixedHerdingEnv) -> Tuple[np.ndarray, np.ndarray]:
    sheep_ids = env.env._get_active_sheep_indices()
    if not sheep_ids:
        return np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    pos = np.array([env.env.robots[i].get_state()[:2] for i in sheep_ids], dtype=np.float32)
    return pos, np.asarray(sheep_ids, dtype=np.int64)


def herder_positions(env: MixedHerdingEnv) -> np.ndarray:
    return np.array([env.env.robots[i].get_state()[:2] for i in range(env.num_herders)], dtype=np.float32)


def goal_info(env: MixedHerdingEnv) -> Tuple[np.ndarray, float, float]:
    goal = np.asarray(env.env.goal_point[:2], dtype=np.float32)
    radius = float(env.env.goal_tolreance)
    scale = float(max(env.env.arena_length, env.env.arena_width, 1e-6))
    return goal, radius, scale


def point_to_action(point: np.ndarray, env: MixedHerdingEnv) -> np.ndarray:
    x = np.clip(2.0 * float(point[0]) / float(env.env.arena_length) - 1.0, -1.0, 1.0)
    y = np.clip(2.0 * float(point[1]) / float(env.env.arena_width) - 1.0, -1.0, 1.0)
    return np.asarray([x, y], dtype=np.float32)


def paper_velocity_to_env_actions(env: MixedHerdingEnv, actions: np.ndarray) -> np.ndarray:
    actions = np.asarray(actions, dtype=np.float32).reshape(env.num_herders, 2)
    mode = getattr(env.env, "action_mode", "point")
    if mode == "vector":
        converted = np.zeros_like(actions, dtype=np.float32)
        for i, u in enumerate(actions):
            speed = float(np.clip(np.linalg.norm(u), 0.0, 1.0))
            angle = float(np.arctan2(float(u[1]), float(u[0]))) if speed > 1e-6 else 0.0
            converted[i, 0] = np.clip(2.0 * speed - 1.0, -1.0, 1.0)
            converted[i, 1] = np.clip(angle / np.pi, -1.0, 1.0)
        return converted
    if mode == "point":
        dogs = herder_positions(env)
        lookahead = 2.0
        return np.asarray([point_to_action(dogs[i] + lookahead * actions[i], env) for i in range(env.num_herders)], dtype=np.float32)
    return np.clip(actions, -1.0, 1.0)


def driver_obs_from_state(herder: np.ndarray, target: np.ndarray, env: MixedHerdingEnv) -> np.ndarray:
    goal, _, scale = goal_info(env)
    return np.concatenate([(target - goal) / scale, (herder - target) / scale]).astype(np.float32)


def driver_reward(env: MixedHerdingEnv, action: np.ndarray, success: bool, reward_scale: float = 1.0, terminal_bonus: float = 0.0) -> float:
    sheep, _ = active_sheep_positions(env)
    dogs = herder_positions(env)
    goal, radius, _ = goal_info(env)
    if sheep.shape[0] == 0:
        return 0.0
    target = sheep[0]
    dist_ht = float(np.linalg.norm(dogs[0] - target))
    outside = max(0.0, float(np.linalg.norm(target - goal)) - radius)
    reward = -0.05 * dist_ht - 0.10 * outside - 0.015 * float(np.linalg.norm(action))
    if success:
        reward += float(terminal_bonus)
    return float(np.clip(reward * float(reward_scale), -10.0, 10.0))


class DriverActor(nn.Module):
    def __init__(self, obs_dim: int = 4, hidden: int = 64):
        super().__init__()
        layers: List[nn.Module] = []
        dim = obs_dim
        for _ in range(5):
            layers += [layer_init(nn.Linear(dim, hidden)), nn.ReLU()]
            dim = hidden
        self.net = nn.Sequential(*layers)
        self.mu = layer_init(nn.Linear(hidden, 2), std=0.01)
        self.log_std = nn.Parameter(torch.zeros(2))

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.net(obs)
        mu = torch.tanh(self.mu(h))
        std = torch.exp(torch.clamp(self.log_std, -3.0, 1.0)).expand_as(mu)
        return mu, std


class DriverCritic(nn.Module):
    def __init__(self, obs_dim: int = 4, hidden: int = 64):
        super().__init__()
        layers: List[nn.Module] = []
        dim = obs_dim
        for _ in range(5):
            layers += [layer_init(nn.Linear(dim, hidden)), nn.ReLU()]
            dim = hidden
        layers.append(layer_init(nn.Linear(hidden, 1), std=1.0))
        self.net = nn.Sequential(*layers)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


class DriverPPO:
    def __init__(self, lr: float = 5e-4, entropy_coef: float = 0.1, init_log_std: float = 0.0):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.actor = DriverActor().to(self.device)
        with torch.no_grad():
            self.actor.log_std.fill_(float(init_log_std))
        self.critic = DriverCritic().to(self.device)
        self.opt_actor = optim.Adam(self.actor.parameters(), lr=lr, eps=1e-5)
        self.opt_critic = optim.Adam(self.critic.parameters(), lr=lr, eps=1e-5)
        self.gamma = 0.98
        self.gae_lambda = 0.95
        self.clip = 0.2
        self.entropy_coef = float(entropy_coef)
        self.vf_coef = 0.5
        self.epochs = 10
        self.minibatch = 512
        self.max_grad_norm = 0.5

    def act(self, obs: np.ndarray, deterministic: bool = False) -> Tuple[np.ndarray, float, float]:
        t = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            mu, std = self.actor(t)
            value = self.critic(t).flatten()
            if deterministic:
                action = mu
                logp = torch.zeros(1, device=self.device)
            else:
                dist = Normal(mu, std)
                action = torch.clamp(dist.sample(), -1.0, 1.0)
                logp = dist.log_prob(action).sum(-1)
        return action.squeeze(0).cpu().numpy().astype(np.float32), float(logp.item()), float(value.item())

    def update(self, samples: List[Dict[str, Any]]) -> Dict[str, float]:
        if not samples:
            return {}
        obs = torch.tensor(np.asarray([s["obs"] for s in samples], dtype=np.float32), device=self.device)
        act = torch.tensor(np.asarray([s["act"] for s in samples], dtype=np.float32), device=self.device)
        old_logp = torch.tensor(np.asarray([s["logp"] for s in samples], dtype=np.float32), device=self.device).view(-1, 1)
        old_val = torch.tensor(np.asarray([s["val"] for s in samples], dtype=np.float32), device=self.device).view(-1, 1)
        ret = torch.tensor(np.asarray([s["ret"] for s in samples], dtype=np.float32), device=self.device).view(-1, 1)
        adv = torch.tensor(np.asarray([s["adv"] for s in samples], dtype=np.float32), device=self.device).view(-1, 1)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        n = obs.shape[0]
        batch = min(self.minibatch, n)
        last: Dict[str, float] = {}
        for _ in range(self.epochs):
            perm = torch.randperm(n, device=self.device)
            for start in range(0, n, batch):
                idx = perm[start:start + batch]
                mu, std = self.actor(obs[idx])
                dist = Normal(mu, std)
                logp = dist.log_prob(act[idx]).sum(-1, keepdim=True)
                entropy = dist.entropy().sum(-1).mean()
                ratio = torch.exp(logp - old_logp[idx])
                actor_loss = -torch.min(ratio * adv[idx], torch.clamp(ratio, 1.0 - self.clip, 1.0 + self.clip) * adv[idx]).mean()
                actor_loss = actor_loss - self.entropy_coef * entropy
                value = self.critic(obs[idx])
                value_clip = old_val[idx] + (value - old_val[idx]).clamp(-self.clip, self.clip)
                v_loss = 0.5 * torch.max(F.mse_loss(value, ret[idx], reduction="none"), F.mse_loss(value_clip, ret[idx], reduction="none")).mean()
                self.opt_actor.zero_grad(set_to_none=True)
                actor_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
                self.opt_actor.step()
                self.opt_critic.zero_grad(set_to_none=True)
                v_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                self.opt_critic.step()
                last = {"actor_loss": float(actor_loss.item()), "critic_loss": float(v_loss.item()), "entropy": float(entropy.item())}
        return last

    def save(self, path: str, step: int, episode: int) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "opt_actor": self.opt_actor.state_dict(),
            "opt_critic": self.opt_critic.state_dict(),
            "step": int(step),
            "episode": int(episode),
        }, path)

    def load(self, path: str, load_optim: bool = True) -> Tuple[int, int]:
        ckpt = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        if load_optim:
            if "opt_actor" in ckpt:
                self.opt_actor.load_state_dict(ckpt["opt_actor"])
            if "opt_critic" in ckpt:
                self.opt_critic.load_state_dict(ckpt["opt_critic"])
        return int(ckpt.get("step", 0)), int(ckpt.get("episode", 0))


def finish_driver_traj(traj: List[Dict[str, Any]], agent: DriverPPO, out: List[Dict[str, Any]]) -> None:
    values = [float(x["val"]) for x in traj]
    rewards = [float(x["rew"]) for x in traj]
    gae = 0.0
    for t in reversed(range(len(traj))):
        next_value = 0.0 if t == len(traj) - 1 else values[t + 1]
        delta = rewards[t] + agent.gamma * next_value - values[t]
        gae = delta + agent.gamma * agent.gae_lambda * gae
        item = dict(traj[t])
        item["adv"] = gae
        item["ret"] = gae + values[t]
        out.append(item)


def make_env(args: argparse.Namespace, num_herders: int, num_sheep: int, num_outlier_groups: int = 0, outlier_group_sizes: Optional[Sequence[int]] = None) -> MixedHerdingEnv:
    env = MixedHerdingEnv(
        num_herders=num_herders,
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
    env.env_config["action_mode"] = str(args.hpg_env_action_mode)
    if outlier_group_sizes is not None:
        env.reset(num_herders=num_herders, num_sheep=num_sheep, num_outlier_groups=num_outlier_groups, outlier_group_sizes=outlier_group_sizes)
    else:
        env.reset(num_herders=num_herders, num_sheep=num_sheep, num_outliers=0)
    return env


def evaluate_driver(agent: DriverPPO, args: argparse.Namespace, episodes: int = 16, save_video_path: str = "") -> Dict[str, float]:
    succ = []
    steps = []
    for ep in range(episodes):
        env = make_env(args, num_herders=1, num_sheep=1)
        frames: List[np.ndarray] = []
        done = False
        info: Dict[str, Any] = {"success": False}
        step = 0
        if save_video_path and ep == 0:
            frames.append(skill.render_frame(env, ep, step, info))
        while not done and step < args.max_episode_steps:
            sheep, _ = active_sheep_positions(env)
            dogs = herder_positions(env)
            obs = driver_obs_from_state(dogs[0], sheep[0], env)
            action, _, _ = agent.act(obs, deterministic=True)
            env_action = paper_velocity_to_env_actions(env, action.reshape(1, 2))
            _, _, done, info = env.step(env_action)
            step += 1
            if save_video_path and ep == 0 and (step % args.video_stride == 0 or done):
                frames.append(skill.render_frame(env, ep, step, info))
        succ.append(1.0 if info.get("success", False) else 0.0)
        steps.append(float(step))
        if save_video_path and ep == 0:
            skill.save_video_from_frames(frames, save_video_path, fps=24)
    return {"eval/success": float(np.mean(succ)), "eval/steps": float(np.mean(steps))}


def train_driver(args: argparse.Namespace) -> None:
    run_id = args.run_id or f"hpg_driver_{int(time.time())}"
    model_dir = os.path.join(args.model_dir, run_id)
    log_dir = os.path.join(args.log_dir, run_id)
    video_dir = os.path.join(args.video_dir, run_id)
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(video_dir, exist_ok=True)
    events = os.path.join(log_dir, "train_events.jsonl")
    writer = SummaryWriter(os.path.join(args.tensorboard_log_dir, run_id)) if _HAS_TENSORBOARD else None

    agent = DriverPPO(lr=args.lr, entropy_coef=args.driver_entropy_coef, init_log_std=args.driver_init_log_std)
    global_step = 0
    episode = 0
    if args.load_model:
        global_step, episode = agent.load(args.load_model, load_optim=not args.ignore_optimizer_on_load)
    append_jsonl(events, {"event": "start", "mode": "driver", "time": time.time(), "args": vars(args), "global_step": global_step, "episode": episode})

    buffer: List[Dict[str, Any]] = []
    recent = deque(maxlen=200)
    last_eval_step = -1
    while global_step < args.max_steps:
        env = make_env(args, num_herders=1, num_sheep=1)
        traj: List[Dict[str, Any]] = []
        done = False
        step = 0
        info: Dict[str, Any] = {"success": False}
        while not done and step < args.max_episode_steps:
            sheep, _ = active_sheep_positions(env)
            dogs = herder_positions(env)
            obs = driver_obs_from_state(dogs[0], sheep[0], env)
            action, logp, value = agent.act(obs, deterministic=False)
            env_action = paper_velocity_to_env_actions(env, action.reshape(1, 2))
            _, env_reward, done, info = env.step(env_action)
            if args.driver_reward_source == "env":
                rew = float(env_reward)
            else:
                rew = driver_reward(
                    env,
                    action,
                    bool(info.get("success", False)),
                    reward_scale=args.driver_reward_scale,
                    terminal_bonus=args.driver_terminal_bonus,
                )
            traj.append({"obs": obs, "act": action, "logp": logp, "val": value, "rew": rew})
            step += 1
            global_step += 1
            if global_step >= args.max_steps:
                break
        finish_driver_traj(traj, agent, buffer)
        recent.append(1.0 if info.get("success", False) else 0.0)
        episode += 1
        if len(buffer) >= args.buffer_size:
            metrics = agent.update(buffer)
            append_jsonl(events, {"event": "update", "time": time.time(), "global_step": global_step, "episode": episode, **metrics})
            if writer:
                for k, v in metrics.items():
                    writer.add_scalar(k, v, global_step)
            buffer.clear()
        if episode % args.log_every == 0:
            row = {"event": "train", "time": time.time(), "global_step": global_step, "episode": episode, "success_rate": float(np.mean(recent)), "last_steps": step}
            append_jsonl(events, row)
            print(f"driver ep {episode} step {global_step} succ {row['success_rate']:.3f} last_steps {step}", flush=True)
            if writer:
                writer.add_scalar("train/success_rate", row["success_rate"], global_step)
                writer.add_scalar("train/last_steps", step, global_step)
                writer.flush()
        if global_step - last_eval_step >= args.eval_every:
            last_eval_step = global_step
            video_path = os.path.join(video_dir, f"driver_step{global_step}.mp4")
            metrics = evaluate_driver(agent, args, episodes=args.eval_episodes, save_video_path=video_path)
            append_jsonl(events, {"event": "eval", "time": time.time(), "global_step": global_step, "episode": episode, **metrics, "video": video_path})
            print(f"driver eval step {global_step} success {metrics['eval/success']:.3f} steps {metrics['eval/steps']:.1f}", flush=True)
            if writer:
                for k, v in metrics.items():
                    writer.add_scalar(k, v, global_step)
                writer.flush()
            agent.save(os.path.join(model_dir, f"checkpoint_step{global_step}.pt"), global_step, episode)
    final_path = os.path.join(model_dir, f"checkpoint_final_step{global_step}.pt")
    agent.save(final_path, global_step, episode)
    append_jsonl(events, {"event": "finish", "time": time.time(), "global_step": global_step, "episode": episode, "checkpoint": final_path})
    if writer:
        writer.close()


M_CANDIDATES = 5
MAX_HERDERS = 3
ACTOR_OBS_DIM = 2 + 2 * (MAX_HERDERS - 1) + 2 * M_CANDIDATES + M_CANDIDATES
CRITIC_OBS_DIM = MAX_HERDERS * ACTOR_OBS_DIM


class SelectorActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            layer_init(nn.Linear(ACTOR_OBS_DIM, 256)), nn.ReLU(),
            layer_init(nn.Linear(256, 128)), nn.ReLU(),
            layer_init(nn.Linear(128, M_CANDIDATES), std=0.01),
        )

    def forward(self, obs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        logits = self.net(obs)
        return logits.masked_fill(mask <= 0.0, -1e9)


class SelectorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            layer_init(nn.Linear(CRITIC_OBS_DIM, 256)), nn.ReLU(),
            layer_init(nn.Linear(256, 128)), nn.ReLU(),
            layer_init(nn.Linear(128, 1), std=1.0),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state)


class SelectorMAPPO:
    def __init__(self, lr: float = 5e-4, entropy_coef: float = 0.0):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.actor = SelectorActor().to(self.device)
        self.critic = SelectorCritic().to(self.device)
        self.opt_actor = optim.Adam(self.actor.parameters(), lr=lr, eps=1e-5)
        self.opt_critic = optim.Adam(self.critic.parameters(), lr=lr, eps=1e-5)
        self.gamma = 0.98
        self.gae_lambda = 0.95
        self.clip = 0.2
        self.entropy_coef = float(entropy_coef)
        self.epochs = 10
        self.minibatch = 1024
        self.max_grad_norm = 0.5

    def act(self, obs: np.ndarray, mask: np.ndarray, deterministic: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        obs_t = torch.tensor(obs, dtype=torch.float32, device=self.device)
        mask_t = torch.tensor(mask, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            logits = self.actor(obs_t, mask_t)
            dist = Categorical(logits=logits)
            if deterministic:
                action = torch.argmax(logits, dim=-1)
            else:
                action = dist.sample()
            logp = dist.log_prob(action)
        return action.cpu().numpy().astype(np.int64), logp.cpu().numpy().astype(np.float32), logits.cpu().numpy().astype(np.float32)

    def value(self, state: np.ndarray) -> float:
        with torch.no_grad():
            st = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
            return float(self.critic(st).item())

    def update(self, samples: List[Dict[str, Any]]) -> Dict[str, float]:
        if not samples:
            return {}
        obs = torch.tensor(np.asarray([s["obs"] for s in samples], dtype=np.float32), device=self.device)
        mask = torch.tensor(np.asarray([s["mask"] for s in samples], dtype=np.float32), device=self.device)
        actions = torch.tensor(np.asarray([s["act"] for s in samples], dtype=np.int64), device=self.device)
        old_logp = torch.tensor(np.asarray([s["logp"] for s in samples], dtype=np.float32), device=self.device).view(-1, 1)
        state = torch.tensor(np.asarray([s["state"] for s in samples], dtype=np.float32), device=self.device)
        old_val = torch.tensor(np.asarray([s["val"] for s in samples], dtype=np.float32), device=self.device).view(-1, 1)
        ret = torch.tensor(np.asarray([s["ret"] for s in samples], dtype=np.float32), device=self.device).view(-1, 1)
        adv = torch.tensor(np.asarray([s["adv"] for s in samples], dtype=np.float32), device=self.device).view(-1, 1)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        n = obs.shape[0]
        batch = min(self.minibatch, n)
        last: Dict[str, float] = {}
        for _ in range(self.epochs):
            perm = torch.randperm(n, device=self.device)
            for start in range(0, n, batch):
                idx = perm[start:start + batch]
                logits = self.actor(obs[idx], mask[idx])
                dist = Categorical(logits=logits)
                logp = dist.log_prob(actions[idx]).view(-1, 1)
                entropy = dist.entropy().mean()
                ratio = torch.exp(logp - old_logp[idx])
                actor_loss = -torch.min(ratio * adv[idx], torch.clamp(ratio, 1.0 - self.clip, 1.0 + self.clip) * adv[idx]).mean()
                actor_loss = actor_loss - self.entropy_coef * entropy
                val = self.critic(state[idx])
                val_clip = old_val[idx] + (val - old_val[idx]).clamp(-self.clip, self.clip)
                critic_loss = 0.5 * torch.max(F.mse_loss(val, ret[idx], reduction="none"), F.mse_loss(val_clip, ret[idx], reduction="none")).mean()
                self.opt_actor.zero_grad(set_to_none=True)
                actor_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
                self.opt_actor.step()
                self.opt_critic.zero_grad(set_to_none=True)
                critic_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                self.opt_critic.step()
                last = {"actor_loss": float(actor_loss.item()), "critic_loss": float(critic_loss.item()), "entropy": float(entropy.item())}
        return last

    def save(self, path: str, step: int, episode: int, driver_path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "opt_actor": self.opt_actor.state_dict(),
            "opt_critic": self.opt_critic.state_dict(),
            "step": int(step),
            "episode": int(episode),
            "driver_path": driver_path,
            "m_candidates": M_CANDIDATES,
            "max_herders": MAX_HERDERS,
        }, path)

    def load(self, path: str, load_optim: bool = True) -> Tuple[int, int, str]:
        ckpt = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        if load_optim:
            if "opt_actor" in ckpt:
                self.opt_actor.load_state_dict(ckpt["opt_actor"])
            if "opt_critic" in ckpt:
                self.opt_critic.load_state_dict(ckpt["opt_critic"])
        return int(ckpt.get("step", 0)), int(ckpt.get("episode", 0)), str(ckpt.get("driver_path", ""))


def selector_inputs(env: MixedHerdingEnv) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[np.ndarray]]:
    sheep_pos, sheep_ids = active_sheep_positions(env)
    dogs = herder_positions(env)
    goal, _, scale = goal_info(env)
    n = dogs.shape[0]
    obs_all = np.zeros((n, ACTOR_OBS_DIM), dtype=np.float32)
    mask_all = np.zeros((n, M_CANDIDATES), dtype=np.float32)
    target_id_slots: List[np.ndarray] = []
    for i in range(n):
        parts: List[np.ndarray] = [(dogs[i] - goal) / scale]
        if n > 1:
            others = [j for j in range(n) if j != i]
            others.sort(key=lambda j: float(np.linalg.norm(dogs[j] - dogs[i])))
            for j in others[:MAX_HERDERS - 1]:
                parts.append((dogs[j] - goal) / scale)
        while len(parts) < MAX_HERDERS:
            parts.append(np.zeros(2, dtype=np.float32))
        if sheep_pos.shape[0] > 0:
            order = np.argsort(np.linalg.norm(sheep_pos - dogs[i][None, :], axis=1))[:M_CANDIDATES]
            cand_pos = sheep_pos[order]
            cand_ids = sheep_ids[order]
        else:
            cand_pos = np.zeros((0, 2), dtype=np.float32)
            cand_ids = np.zeros((0,), dtype=np.int64)
        cand_feats = np.zeros((M_CANDIDATES, 2), dtype=np.float32)
        cand_mask = np.zeros((M_CANDIDATES,), dtype=np.float32)
        ids = np.full((M_CANDIDATES,), -1, dtype=np.int64)
        m = min(M_CANDIDATES, cand_pos.shape[0])
        if m > 0:
            cand_feats[:m] = (cand_pos[:m] - goal[None, :]) / scale
            cand_mask[:m] = 1.0
            ids[:m] = cand_ids[:m]
        obs = np.concatenate(parts + [cand_feats.reshape(-1), cand_mask]).astype(np.float32)
        obs_all[i] = obs
        mask_all[i] = cand_mask
        target_id_slots.append(ids)
    state = np.zeros((MAX_HERDERS, ACTOR_OBS_DIM), dtype=np.float32)
    state[:n] = obs_all[:n]
    return obs_all, mask_all, state.reshape(-1), target_id_slots


def target_by_id(env: MixedHerdingEnv, target_id: int) -> Optional[np.ndarray]:
    if target_id < 0:
        return None
    try:
        return np.asarray(env.env.robots[int(target_id)].get_state()[:2], dtype=np.float32)
    except Exception:
        return None


def selector_reward(env: MixedHerdingEnv, success: bool, reward_scale: float = 1.0, terminal_bonus: float = 0.0) -> float:
    sheep, _ = active_sheep_positions(env)
    goal, radius, _ = goal_info(env)
    if sheep.shape[0] == 0:
        return 0.0
    outside = np.maximum(np.linalg.norm(sheep - goal[None, :], axis=1) - radius, 0.0)
    reward = -0.01 * float(outside.sum())
    if success:
        reward += float(terminal_bonus)
    return float(np.clip(reward * float(reward_scale), -10.0, 10.0))


def low_level_actions(env: MixedHerdingEnv, driver: DriverPPO, target_ids: Sequence[int]) -> np.ndarray:
    dogs = herder_positions(env)
    paper_actions = np.zeros((env.num_herders, 2), dtype=np.float32)
    for i in range(env.num_herders):
        target = target_by_id(env, int(target_ids[i])) if i < len(target_ids) else None
        if target is None:
            sheep, _ = active_sheep_positions(env)
            if sheep.shape[0] == 0:
                paper_actions[i] = np.zeros(2, dtype=np.float32)
                continue
            target = sheep[np.argmin(np.linalg.norm(sheep - dogs[i][None, :], axis=1))]
        obs = driver_obs_from_state(dogs[i], target, env)
        action, _, _ = driver.act(obs, deterministic=True)
        paper_actions[i] = action
    return paper_velocity_to_env_actions(env, paper_actions)


def finish_selector_traj(traj: List[Dict[str, Any]], agent: SelectorMAPPO, out: List[Dict[str, Any]]) -> None:
    if not traj:
        return
    values = [float(x["val"]) for x in traj]
    rewards = [float(x["rew"]) for x in traj]
    advs = [0.0] * len(traj)
    rets = [0.0] * len(traj)
    gae = 0.0
    for t in reversed(range(len(traj))):
        next_value = 0.0 if t == len(traj) - 1 else values[t + 1]
        delta = rewards[t] + agent.gamma * next_value - values[t]
        gae = delta + agent.gamma * agent.gae_lambda * gae
        advs[t] = gae
        rets[t] = gae + values[t]
    for t, item in enumerate(traj):
        n = item["obs"].shape[0]
        for i in range(n):
            out.append({
                "obs": item["obs"][i],
                "mask": item["mask"][i],
                "act": item["act"][i],
                "logp": item["logp"][i],
                "state": item["state"],
                "val": item["val"],
                "adv": advs[t],
                "ret": rets[t],
            })


def evaluate_selector(agent: SelectorMAPPO, driver: DriverPPO, args: argparse.Namespace, episodes: int = 16, save_video_path: str = "") -> Dict[str, float]:
    train_cfg = build_train_cfg(args)
    succ: List[float] = []
    steps_list: List[float] = []
    for ep in range(episodes):
        reset_args = sample_reset_args(train_cfg)
        env = make_env(
            args,
            num_herders=reset_args["num_herders"],
            num_sheep=reset_args["num_sheep"],
            num_outlier_groups=int(reset_args.get("num_outlier_groups", 0)),
            outlier_group_sizes=reset_args.get("outlier_group_sizes"),
        )
        frames: List[np.ndarray] = []
        info: Dict[str, Any] = {"success": False}
        done = False
        steps = 0
        if save_video_path and ep == 0:
            frames.append(skill.render_frame(env, ep, steps, info))
        while not done and steps < args.max_episode_steps:
            obs, mask, _, slots = selector_inputs(env)
            chosen_slots, _, _ = agent.act(obs, mask, deterministic=True)
            target_ids = [int(slots[i][chosen_slots[i]]) for i in range(env.num_herders)]
            hold = min(args.target_hold_eval, args.max_episode_steps - steps)
            for _ in range(hold):
                actions = low_level_actions(env, driver, target_ids)
                _, _, done, info = env.step(actions)
                steps += 1
                if save_video_path and ep == 0 and (steps % args.video_stride == 0 or done):
                    frames.append(skill.render_frame(env, ep, steps, info))
                if done or steps >= args.max_episode_steps:
                    break
        succ.append(1.0 if info.get("success", False) else 0.0)
        steps_list.append(float(steps))
        if save_video_path and ep == 0:
            skill.save_video_from_frames(frames, save_video_path, fps=24)
    return {"eval/all_success": float(np.mean(succ)), "eval/steps": float(np.mean(steps_list))}


def train_selector(args: argparse.Namespace) -> None:
    if not args.driver_model:
        raise ValueError("--driver_model is required for selector training")
    run_id = args.run_id or f"hpg_selector_{int(time.time())}"
    model_dir = os.path.join(args.model_dir, run_id)
    log_dir = os.path.join(args.log_dir, run_id)
    video_dir = os.path.join(args.video_dir, run_id)
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(video_dir, exist_ok=True)
    events = os.path.join(log_dir, "train_events.jsonl")
    writer = SummaryWriter(os.path.join(args.tensorboard_log_dir, run_id)) if _HAS_TENSORBOARD else None

    driver = DriverPPO(lr=args.lr, entropy_coef=args.driver_entropy_coef, init_log_std=args.driver_init_log_std)
    driver.load(args.driver_model, load_optim=False)
    selector = SelectorMAPPO(lr=args.lr, entropy_coef=args.selector_entropy_coef)
    global_step = 0
    episode = 0
    if args.load_model:
        global_step, episode, _ = selector.load(args.load_model, load_optim=not args.ignore_optimizer_on_load)
    train_cfg = build_train_cfg(args)
    append_jsonl(events, {"event": "start", "mode": "selector", "time": time.time(), "args": vars(args), "train_cfg": train_cfg})

    buffer: List[Dict[str, Any]] = []
    recent = deque(maxlen=200)
    last_eval_step = -1
    while global_step < args.max_steps:
        reset_args = sample_reset_args(train_cfg)
        env = make_env(
            args,
            num_herders=reset_args["num_herders"],
            num_sheep=reset_args["num_sheep"],
            num_outlier_groups=int(reset_args.get("num_outlier_groups", 0)),
            outlier_group_sizes=reset_args.get("outlier_group_sizes"),
        )
        traj: List[Dict[str, Any]] = []
        done = False
        info: Dict[str, Any] = {"success": False}
        steps = 0
        while not done and steps < args.max_episode_steps and global_step < args.max_steps:
            obs, mask, state, slots = selector_inputs(env)
            actions_slots, logp, _ = selector.act(obs, mask, deterministic=False)
            value = selector.value(state)
            target_ids = [int(slots[i][actions_slots[i]]) for i in range(env.num_herders)]
            total_reward = 0.0
            for _ in range(args.target_hold_train):
                low_actions = low_level_actions(env, driver, target_ids)
                _, env_reward, done, info = env.step(low_actions)
                if args.selector_reward_source == "env":
                    total_reward += float(env_reward)
                else:
                    total_reward += selector_reward(
                        env,
                        bool(info.get("success", False)),
                        reward_scale=args.selector_reward_scale,
                        terminal_bonus=args.selector_terminal_bonus,
                    )
                steps += 1
                global_step += 1
                if done or steps >= args.max_episode_steps or global_step >= args.max_steps:
                    break
            traj.append({"obs": obs, "mask": mask, "act": actions_slots, "logp": logp, "state": state, "val": value, "rew": total_reward})
        finish_selector_traj(traj, selector, buffer)
        recent.append(1.0 if info.get("success", False) else 0.0)
        episode += 1
        if len(buffer) >= args.buffer_size:
            metrics = selector.update(buffer)
            append_jsonl(events, {"event": "update", "time": time.time(), "global_step": global_step, "episode": episode, **metrics})
            if writer:
                for k, v in metrics.items():
                    writer.add_scalar(k, v, global_step)
            buffer.clear()
        if episode % args.log_every == 0:
            row = {"event": "train", "time": time.time(), "global_step": global_step, "episode": episode, "success_rate": float(np.mean(recent)), "last_steps": steps}
            append_jsonl(events, row)
            print(f"selector ep {episode} step {global_step} succ {row['success_rate']:.3f} last_steps {steps}", flush=True)
            if writer:
                writer.add_scalar("train/success_rate", row["success_rate"], global_step)
                writer.add_scalar("train/last_steps", steps, global_step)
                writer.flush()
        if global_step - last_eval_step >= args.eval_every:
            last_eval_step = global_step
            video_path = os.path.join(video_dir, f"selector_step{global_step}.mp4")
            metrics = evaluate_selector(selector, driver, args, episodes=args.eval_episodes, save_video_path=video_path)
            append_jsonl(events, {"event": "eval", "time": time.time(), "global_step": global_step, "episode": episode, **metrics, "video": video_path})
            print(f"selector eval step {global_step} success {metrics['eval/all_success']:.3f} steps {metrics['eval/steps']:.1f}", flush=True)
            if writer:
                for k, v in metrics.items():
                    writer.add_scalar(k, v, global_step)
                writer.flush()
            selector.save(os.path.join(model_dir, f"checkpoint_step{global_step}.pt"), global_step, episode, args.driver_model)
    final_path = os.path.join(model_dir, f"checkpoint_final_step{global_step}.pt")
    selector.save(final_path, global_step, episode, args.driver_model)
    append_jsonl(events, {"event": "finish", "time": time.time(), "global_step": global_step, "episode": episode, "checkpoint": final_path})
    if writer:
        writer.close()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["driver", "selector"], required=True)
    p.add_argument("--run_id", type=str, default="")
    p.add_argument("--load_model", type=str, default="")
    p.add_argument("--driver_model", type=str, default="")
    p.add_argument("--ignore_optimizer_on_load", action="store_true")
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--buffer_size", type=int, default=4096)
    p.add_argument("--driver_entropy_coef", type=float, default=0.1)
    p.add_argument("--driver_init_log_std", type=float, default=0.0)
    p.add_argument("--selector_entropy_coef", type=float, default=0.0)
    p.add_argument("--driver_reward_scale", type=float, default=1.0)
    p.add_argument("--driver_reward_source", choices=["paper", "env"], default="paper")
    p.add_argument("--selector_reward_scale", type=float, default=1.0)
    p.add_argument("--selector_reward_source", choices=["paper", "env"], default="paper")
    p.add_argument("--driver_terminal_bonus", type=float, default=0.0)
    p.add_argument("--selector_terminal_bonus", type=float, default=0.0)
    p.add_argument("--hpg_env_action_mode", choices=["vector", "point"], default="vector")
    p.add_argument("--eval_every", type=int, default=50000)
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--max_steps", type=float, default=2e7)
    p.add_argument("--eval_episodes", type=int, default=16)
    p.add_argument("--target_hold_train", type=int, default=100)
    p.add_argument("--target_hold_eval", type=int, default=1)
    p.add_argument("--video_stride", type=int, default=5)
    p.add_argument("--min_herders", type=int, default=1)
    p.add_argument("--max_herders", type=int, default=3)
    p.add_argument("--min_sheep", type=int, default=10)
    p.add_argument("--max_sheep", type=int, default=50)
    p.add_argument("--num_outliers_min", type=int, default=0)
    p.add_argument("--num_outliers_max", type=int, default=3)
    p.add_argument("--outlier_values_are_groups", action="store_true")
    p.add_argument("--outlier_group_size_min", type=int, default=1)
    p.add_argument("--outlier_group_size_max", type=int, default=5)
    p.add_argument("--base_sheep", type=int, default=20)
    p.add_argument("--base_arena_size", type=float, default=15.0)
    p.add_argument("--base_goal_radius", type=float, default=3.0)
    p.add_argument("--arena_scale_power", type=float, default=0.55)
    p.add_argument("--goal_scale_power", type=float, default=0.45)
    p.add_argument("--goal_radius_extra_per_sheep", type=float, default=0.0)
    p.add_argument("--disable_scale_env", action="store_true")
    p.add_argument("--max_episode_steps", type=int, default=1000)
    p.add_argument("--recovered_event_bonus", type=float, default=40.0)
    p.add_argument("--model_dir", type=str, default="models")
    p.add_argument("--log_dir", type=str, default="logs")
    p.add_argument("--video_dir", type=str, default="videos")
    p.add_argument("--tensorboard_log_dir", type=str, default="tensorboard/herding-design-lab")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "driver":
        train_driver(args)
    else:
        train_selector(args)


if __name__ == "__main__":
    main()
