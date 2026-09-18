# Limit BLAS/OpenMP threads before importing NumPy / sklearn / PyTorch.
# This avoids OpenBLAS "NUM_THREADS exceeded" crashes during GMM fitting.
import os
for _k in [
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
]:
    os.environ[_k] = "1"

import argparse
import hashlib
import importlib.util
import json
import os
from contextlib import nullcontext
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

try:
    from sklearn.mixture import GaussianMixture
    _HAS_SKLEARN = True
except Exception:
    _HAS_SKLEARN = False

try:
    from threadpoolctl import threadpool_limits
    _HAS_THREADPOOLCTL = True
except Exception:
    threadpool_limits = None
    _HAS_THREADPOOLCTL = False

try:
    import matplotlib.pyplot as plt
    _HAS_MPL = True
except Exception:
    _HAS_MPL = False

try:
    import wandb
    _HAS_WANDB = True
except Exception:
    _HAS_WANDB = False


SEMANTIC_TARGET_NAMES = [
    "d_dist_core",
    "d_dist_outlier",
    "d_core_to_goal",
    "disp_align_core",
    "disp_align_outlier",
    "mean_act_align_core",
    "mean_act_align_outlier",
    "mean_action_mag",
    "disp_mag",
]


# -----------------------------
# Utils
# -----------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _first_existing_path(candidates: Sequence[Optional[str]], error_msg: str) -> str:
    for c in candidates:
        if c and os.path.exists(c):
            return c
    raise FileNotFoundError(error_msg)


def resolve_drive_script(user_path: Optional[str], legacy_skill_path: Optional[str] = None) -> str:
    candidates = []
    if user_path:
        candidates.append(user_path)
    if legacy_skill_path:
        candidates.append(legacy_skill_path)
    candidates.extend([
        "herding_marl_sb3_minimal_baseline.py",
        "herding_marl_sb3_minimal_baseline(14).py",
        str(Path(__file__).with_name("herding_marl_sb3_minimal_baseline.py")),
        str(Path(__file__).with_name("herding_marl_sb3_minimal_baseline(14).py")),
        "/mnt/data/herding_marl_sb3_minimal_baseline.py",
        "/mnt/data/herding_marl_sb3_minimal_baseline(14).py",
    ])
    return _first_existing_path(candidates, "Cannot find baseline drive script. Please pass --drive_script explicitly.")


def resolve_collect_script(user_path: Optional[str], legacy_skill_path: Optional[str] = None) -> str:
    candidates = []
    if user_path:
        candidates.append(user_path)
    if legacy_skill_path:
        candidates.append(legacy_skill_path)
    candidates.extend([
        "herding_marl_sb3_aligned.py",
        "herding_marl_sb3_aligned(2).py",
        str(Path(__file__).with_name("herding_marl_sb3_aligned.py")),
        str(Path(__file__).with_name("herding_marl_sb3_aligned(2).py")),
        "/mnt/data/herding_marl_sb3_aligned.py",
        "/mnt/data/herding_marl_sb3_aligned(2).py",
    ])
    return _first_existing_path(candidates, "Cannot find aligned collect script. Please pass --collect_script explicitly.")


def load_module_from_script(script_path: str, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to load script: {script_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def get_agent_class(module):
    if hasattr(module, "PPOAgent"):
        return module.PPOAgent
    if hasattr(module, "MAPPOAgent"):
        return module.MAPPOAgent
    raise AttributeError("Teacher script must define PPOAgent or MAPPOAgent.")


def build_agent(module):
    agent_cls = get_agent_class(module)
    try:
        return agent_cls(actor_lr=3e-4, critic_lr=3e-4)
    except TypeError:
        return agent_cls()


def load_compatible_state(module, net: nn.Module, state_dict: Dict[str, torch.Tensor]) -> None:
    if hasattr(module, "load_state"):
        module.load_state(net, state_dict)
        return
    target = net.module if isinstance(net, nn.DataParallel) else net
    own = target.state_dict()
    compatible = {}
    for k, v in state_dict.items():
        k2 = k[len("module."):] if k.startswith("module.") else k
        if k2 in own and own[k2].shape == v.shape:
            compatible[k2] = v
    own.update(compatible)
    target.load_state_dict(own)


def infer_outlier_layout(*modules) -> Tuple[int, int]:
    for module in modules:
        kmax = getattr(module, "OUTLIER_KMAX", None)
        slot_dim = getattr(module, "OUTLIER_SLOT_DIM", None)
        if kmax is not None and slot_dim is not None:
            return int(kmax), int(slot_dim)
    return 2, 4


def ensure_outlier_fields(
    obs_list: List[Dict[str, np.ndarray]],
    outlier_kmax: int,
    outlier_slot_dim: int,
) -> List[Dict[str, np.ndarray]]:
    aligned = []
    for obs in obs_list:
        item = dict(obs)
        if "outliers" not in item:
            item["outliers"] = np.zeros((outlier_kmax, outlier_slot_dim), dtype=np.float32)
        if "outliers_global" not in item:
            item["outliers_global"] = np.zeros((outlier_kmax, outlier_slot_dim), dtype=np.float32)
        if "outlier_mask" not in item:
            item["outlier_mask"] = np.zeros((outlier_kmax,), dtype=np.float32)
        aligned.append(item)
    return aligned


def make_teacher_env(module, task: str, num_herders: int, arena_size: float, max_episode_steps: int):
    if hasattr(module, "HerdingSkillEnv"):
        return module.HerdingSkillEnv(
            task=task,
            num_herders=num_herders,
            arena_size=arena_size,
            max_steps=max_episode_steps,
        )
    if task == "drive" and hasattr(module, "DriveEnvAligned"):
        env = module.DriveEnvAligned(num_herders=num_herders, arena_size=arena_size)
        env.max_steps = max_episode_steps
        return env
    if task == "collect" and hasattr(module, "CollectEnvAligned"):
        return module.CollectEnvAligned(
            task="collect",
            num_herders=num_herders,
            arena_size=arena_size,
            max_steps=max_episode_steps,
        )
    if hasattr(module, "HerdingEnv"):
        env = module.HerdingEnv(num_herders=num_herders, arena_size=arena_size)
        env.max_steps = max_episode_steps
        return env
    raise AttributeError(
        f"Cannot build {task} env from teacher script; expected "
        "HerdingSkillEnv, DriveEnvAligned/CollectEnvAligned, or HerdingEnv."
    )


def safe_torch_load(path: str, map_location):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def mean_or_zero(xs: Sequence[float]) -> float:
    return float(sum(xs) / len(xs)) if xs else 0.0


def cosine_np(a: np.ndarray, b: np.ndarray, eps: float = 1e-8) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < eps or nb < eps:
        return 0.0
    return float(np.dot(a, b) / (na * nb + eps))


def pca_coords(z: np.ndarray) -> np.ndarray:
    if z.shape[0] < 2:
        return np.zeros((z.shape[0], 2), dtype=np.float32)
    zc = z - z.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(zc, full_matrices=False)
    comps = vt[:2]
    return (zc @ comps.T).astype(np.float32)


def pooled_teammate_feature(obs: Dict[str, np.ndarray]) -> np.ndarray:
    mates = obs["teammates"]
    mask = obs["mask"]
    if mates.shape[0] == 0 or float(mask.sum()) <= 0.0:
        return np.zeros(4, dtype=np.float32)
    weights = mask[:, None].astype(np.float32)
    pooled = (mates * weights).sum(axis=0) / max(float(mask.sum()), 1.0)
    return pooled.astype(np.float32)


def flatten_policy_obs_wo_event(obs: Dict[str, np.ndarray]) -> np.ndarray:
    return np.concatenate([
        obs["self"].astype(np.float32),
        obs["sheep"].astype(np.float32),
        obs["outliers"].reshape(-1).astype(np.float32),
        obs["cage"].astype(np.float32),
        pooled_teammate_feature(obs),
    ], axis=0)


def build_feature_group_slices(obs: Dict[str, np.ndarray]) -> List[Tuple[str, int, int]]:
    dims = [
        ("self", int(obs["self"].size)),
        ("sheep", int(obs["sheep"].size)),
        ("outliers", int(obs["outliers"].size)),
        ("cage", int(obs["cage"].size)),
        ("teammates", int(pooled_teammate_feature(obs).size)),
    ]
    out = []
    start = 0
    for name, dim in dims:
        out.append((name, start, start + dim))
        start += dim
    return out


# -----------------------------
# Teacher collection
# -----------------------------

class TeacherPolicy:
    def __init__(self, policy_module, checkpoint_path: str):
        self.policy_module = policy_module
        self.agent = build_agent(policy_module)
        ckpt = safe_torch_load(checkpoint_path, map_location=self.agent.device)
        if "actor" not in ckpt:
            raise KeyError(f"Checkpoint {checkpoint_path} does not contain an 'actor' state dict.")
        load_compatible_state(policy_module, self.agent.actor, ckpt["actor"])
        if "critic" in ckpt:
            load_compatible_state(policy_module, self.agent.critic, ckpt["critic"])
        self.agent.actor.eval()
        self.agent.critic.eval()
        with torch.no_grad():
            actor_target = self.agent.actor.module if isinstance(self.agent.actor, nn.DataParallel) else self.agent.actor
            if hasattr(actor_target, "log_std"):
                actor_target.log_std.fill_(0.0)

    def act(self, obs_list: List[Dict[str, np.ndarray]], deterministic: bool = True) -> np.ndarray:
        actions_list, _, _, _ = self.agent.select_action_batch([obs_list], deterministic=deterministic)
        return np.asarray(actions_list[0], dtype=np.float32)


def build_step_record(obs: Dict[str, np.ndarray], action: np.ndarray) -> Dict[str, np.ndarray]:
    flat_obs = flatten_policy_obs_wo_event(obs)

    self_abs = obs["self"][:2].astype(np.float32)
    core_abs = obs["sheep_global"][:2].astype(np.float32)
    vec_core = (core_abs - self_abs).astype(np.float32)
    dist_core = np.array([np.linalg.norm(vec_core)], dtype=np.float32)

    outlier_visible = bool(float(obs["outlier_mask"].sum()) > 0.0 and np.linalg.norm(obs["outliers"][0, :2]) > 1e-6)
    if outlier_visible:
        vec_out = obs["outliers"][0, :2].astype(np.float32)
        dist_out = np.array([np.linalg.norm(vec_out)], dtype=np.float32)
    else:
        vec_out = np.zeros(2, dtype=np.float32)
        dist_out = np.zeros(1, dtype=np.float32)

    dist_goal_from_core = np.array([np.linalg.norm(obs["cage_global"].astype(np.float32))], dtype=np.float32)
    return {
        "obs": flat_obs.astype(np.float32),
        "action": action.astype(np.float32),
        "self_abs": self_abs,
        "vec_core": vec_core,
        "dist_core": dist_core,
        "vec_out": vec_out,
        "dist_out": dist_out,
        "dist_goal_core": dist_goal_from_core,
        "outlier_visible": np.array([1.0 if outlier_visible else 0.0], dtype=np.float32),
    }


class SequenceCollector:
    def __init__(
        self,
        env_module,
        teacher: TeacherPolicy,
        task: str,
        arena_size: float,
        max_episode_steps: int,
        num_herders: int,
        sheep_min: int,
        sheep_max: int,
        outliers_min: int,
        outliers_max: int,
        min_episode_len: int,
        deterministic: bool = True,
        outlier_kmax: int = 2,
        outlier_slot_dim: int = 4,
    ):
        self.env_module = env_module
        self.teacher = teacher
        self.task = task
        self.arena_size = arena_size
        self.max_episode_steps = max_episode_steps
        self.num_herders = num_herders
        self.sheep_min = sheep_min
        self.sheep_max = sheep_max
        self.outliers_min = outliers_min
        self.outliers_max = outliers_max
        self.min_episode_len = min_episode_len
        self.deterministic = deterministic
        self.outlier_kmax = outlier_kmax
        self.outlier_slot_dim = outlier_slot_dim
        self.feature_slices: Optional[List[Tuple[str, int, int]]] = None

        self.env = make_teacher_env(
            env_module,
            task=task,
            num_herders=num_herders,
            arena_size=arena_size,
            max_episode_steps=max_episode_steps,
        )

    def sample_reset_args(self) -> Dict[str, int]:
        return {
            "num_herders": self.num_herders,
            "num_sheep": random.randint(self.sheep_min, self.sheep_max),
            "num_outliers": random.randint(self.outliers_min, self.outliers_max),
        }

    def rollout_success_episode(self, episode_id: int) -> Optional[List[Dict]]:
        reset_args = self.sample_reset_args()
        obs_list = ensure_outlier_fields(
            self.env.reset(**reset_args),
            self.outlier_kmax,
            self.outlier_slot_dim,
        )
        if self.feature_slices is None and len(obs_list) > 0:
            self.feature_slices = build_feature_group_slices(obs_list[0])

        num_agents = len(obs_list)
        agent_steps: List[List[Dict[str, np.ndarray]]] = [[] for _ in range(num_agents)]
        done = False
        step_idx = 0
        info: Dict = {"success": False}

        while not done and step_idx < self.max_episode_steps:
            actions = self.teacher.act(obs_list, deterministic=self.deterministic)
            next_obs_list, _, done, info = self.env.step(actions)
            next_obs_list = ensure_outlier_fields(
                next_obs_list,
                self.outlier_kmax,
                self.outlier_slot_dim,
            )
            for aid in range(num_agents):
                agent_steps[aid].append(build_step_record(obs_list[aid], actions[aid]))
            obs_list = next_obs_list
            step_idx += 1

        if not info.get("success", False):
            return None

        kept = []
        for aid, steps in enumerate(agent_steps):
            if len(steps) >= self.min_episode_len:
                kept.append({
                    "source": self.task,
                    "source_label": 0 if self.task == "drive" else 1,
                    "episode_id": episode_id,
                    "agent_id": aid,
                    "reset_args": reset_args,
                    "steps": steps,
                })
        return kept if kept else None

    def collect(self, target_agent_sequences: int, log_prefix: str = "") -> List[Dict]:
        results: List[Dict] = []
        episode_id = 0
        start = time.time()
        while len(results) < target_agent_sequences:
            seqs = self.rollout_success_episode(episode_id)
            episode_id += 1
            if seqs is None:
                continue
            for seq in seqs:
                if len(results) >= target_agent_sequences:
                    break
                results.append(seq)
            if len(results) % 20 == 0 or len(results) == target_agent_sequences:
                elapsed = time.time() - start
                print(
                    f"[{log_prefix}{self.task}] success sequences {len(results)}/{target_agent_sequences} | "
                    f"episodes {episode_id} | elapsed {elapsed:.1f}s"
                )
        return results


# -----------------------------
# Behavior descriptor / dataset
# -----------------------------

def compute_behavior_descriptor(step_seq: List[Dict[str, np.ndarray]], t: int, future_t: int) -> np.ndarray:
    cur = step_seq[t]
    fut = step_seq[future_t]

    cur_vec_core = cur["vec_core"]
    cur_vec_out = cur["vec_out"]
    cur_dist_core = float(cur["dist_core"][0])
    cur_dist_out = float(cur["dist_out"][0])
    cur_goal_core = float(cur["dist_goal_core"][0])
    cur_out_vis = float(cur["outlier_visible"][0])

    fut_dist_core = float(fut["dist_core"][0])
    fut_goal_core = float(fut["dist_goal_core"][0])
    fut_out_vis = float(fut["outlier_visible"][0])
    fut_dist_out = float(fut["dist_out"][0]) if fut_out_vis > 0.5 else 0.0

    disp = fut["self_abs"] - cur["self_abs"]
    disp_align_core = cosine_np(disp, cur_vec_core)
    disp_align_out = cosine_np(disp, cur_vec_out) if cur_out_vis > 0.5 else 0.0

    act_align_core_vals = []
    act_align_out_vals = []
    action_mags = []
    for k in range(t, future_t + 1):
        a = step_seq[k]["action"]
        action_mags.append(float(np.linalg.norm(a)))
        act_align_core_vals.append(cosine_np(a, step_seq[k]["vec_core"]))
        if float(step_seq[k]["outlier_visible"][0]) > 0.5:
            act_align_out_vals.append(cosine_np(a, step_seq[k]["vec_out"]))

    if cur_out_vis > 0.5:
        if fut_out_vis > 0.5:
            d_dist_out = fut_dist_out - cur_dist_out
        else:
            d_dist_out = -cur_dist_out
    else:
        d_dist_out = 0.0

    target = np.array([
        fut_dist_core - cur_dist_core,
        d_dist_out,
        fut_goal_core - cur_goal_core,
        disp_align_core,
        disp_align_out,
        mean_or_zero(act_align_core_vals),
        mean_or_zero(act_align_out_vals),
        mean_or_zero(action_mags),
        float(np.linalg.norm(disp)),
    ], dtype=np.float32)
    return target


def split_trajectories(
    trajectories: List[Dict],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    by_source: Dict[str, List[Dict]] = {}
    for tr in trajectories:
        by_source.setdefault(tr["source"], []).append(tr)

    train, val, test = [], [], []
    for _, items in by_source.items():
        random.shuffle(items)
        n = len(items)
        n_train = int(round(n * train_ratio))
        n_val = int(round(n * val_ratio))
        n_train = min(n_train, n)
        n_val = min(n_val, n - n_train)
        train.extend(items[:n_train])
        val.extend(items[n_train:n_train + n_val])
        test.extend(items[n_train + n_val:])
    random.shuffle(train)
    random.shuffle(val)
    random.shuffle(test)
    return train, val, test


def build_frames(
    trajectories: List[Dict],
    future_horizon: int,
    frame_stride: int,
) -> List[Dict[str, np.ndarray]]:
    frames: List[Dict[str, np.ndarray]] = []
    for traj in trajectories:
        steps = traj["steps"]
        t_max = len(steps)
        if t_max < future_horizon + 1:
            continue
        last_t = t_max - future_horizon
        for t in range(0, last_t, frame_stride):
            future_t = min(t + future_horizon, t_max - 1)
            frames.append({
                "obs_cur": steps[t]["obs"].astype(np.float32),
                "sem_target": compute_behavior_descriptor(steps, t, future_t).astype(np.float32),
                "source_label": int(traj["source_label"]),
            })
    return frames


class FrameDataset(Dataset):
    def __init__(self, frames: List[Dict[str, np.ndarray]], train_only_confident: bool = False, conf_threshold: float = 0.0):
        if train_only_confident:
            self.frames = [f for f in frames if float(f["cluster_conf"]) >= conf_threshold]
        else:
            self.frames = frames

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, idx: int):
        item = self.frames[idx]
        return {
            "obs_cur": torch.from_numpy(item["obs_cur"]),
            "sem_target": torch.from_numpy(item["sem_target"]),
            "cluster_probs": torch.from_numpy(item["cluster_probs"]),
            "cluster_label": torch.tensor(item["cluster_label"], dtype=torch.long),
            "cluster_conf": torch.tensor(float(item["cluster_conf"]), dtype=torch.float32),
            "source_label": torch.tensor(int(item["source_label"]), dtype=torch.long),
        }


# -----------------------------
# Normalization / clustering
# -----------------------------

class RunningNormalizer:
    def __init__(self, dim: int):
        self.count = 0
        self.mean = np.zeros(dim, dtype=np.float64)
        self.m2 = np.zeros(dim, dtype=np.float64)

    def update(self, x: np.ndarray) -> None:
        if x.size == 0:
            return
        x = np.asarray(x, dtype=np.float64)
        for row in x:
            self.count += 1
            delta = row - self.mean
            self.mean += delta / self.count
            delta2 = row - self.mean
            self.m2 += delta * delta2

    @property
    def std(self) -> np.ndarray:
        if self.count < 2:
            return np.ones_like(self.mean, dtype=np.float64)
        var = self.m2 / max(self.count - 1, 1)
        return np.sqrt(np.maximum(var, 1e-6))


def normalize_semantics_inplace(frames: List[Dict[str, np.ndarray]], mean: np.ndarray, std: np.ndarray) -> None:
    for item in frames:
        item["sem_target_raw"] = item["sem_target"].copy()
        item["sem_target"] = ((item["sem_target"] - mean) / std).astype(np.float32)


def fit_behavior_clusters(
    train_sem: np.ndarray,
    min_clusters: int,
    max_clusters: int,
    seed: int,
):
    if not _HAS_SKLEARN:
        raise ImportError("scikit-learn is required for GaussianMixture clustering.")
    best_bic = None
    best_model = None
    best_k = None
    for k in range(min_clusters, max_clusters + 1):
        gmm = GaussianMixture(
            n_components=k,
            covariance_type="full",
            reg_covar=1e-5,
            random_state=seed,
            n_init=4,
            max_iter=300,
        )
        gmm.fit(train_sem)
        bic = gmm.bic(train_sem)
        if best_bic is None or bic < best_bic:
            best_bic = bic
            best_model = gmm
            best_k = k
    return best_model, best_k, best_bic


def assign_clusters_inplace(frames: List[Dict[str, np.ndarray]], gmm) -> None:
    if len(frames) == 0:
        return
    X = np.stack([f["sem_target"] for f in frames], axis=0)
    probs = gmm.predict_proba(X).astype(np.float32)
    labels = probs.argmax(axis=1).astype(np.int64)
    conf = probs.max(axis=1).astype(np.float32)
    for item, p, y, c in zip(frames, probs, labels, conf):
        item["cluster_probs"] = p
        item["cluster_label"] = int(y)
        item["cluster_conf"] = float(c)


# -----------------------------
# Model
# -----------------------------

class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, out_dim),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class GroupedObsEncoder(nn.Module):
    def __init__(self, feature_slices: List[Tuple[str, int, int]], token_dim: int = 64, num_heads: int = 4):
        super().__init__()
        self.feature_slices = feature_slices
        self.group_names = [n for n, _, _ in feature_slices]
        self.group_mlps = nn.ModuleDict()
        for name, s, e in feature_slices:
            dim = e - s
            hid = max(32, token_dim)
            if name == "outliers":
                hid = max(48, token_dim)  # give sparse outlier branch slightly more capacity
            self.group_mlps[name] = MLP(dim, hid, token_dim)
        self.group_embed = nn.Parameter(torch.randn(len(feature_slices), token_dim) * 0.02)
        self.attn = nn.MultiheadAttention(embed_dim=token_dim, num_heads=num_heads, batch_first=True)
        self.fuse = nn.Sequential(
            nn.Linear(token_dim, token_dim),
            nn.LayerNorm(token_dim),
            nn.SiLU(),
        )

    def forward(self, obs_cur: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        tokens = []
        per_group = {}
        for idx, (name, s, e) in enumerate(self.feature_slices):
            g = self.group_mlps[name](obs_cur[:, s:e])
            g = g + self.group_embed[idx][None, :]
            tokens.append(g)
            per_group[name] = g
        x = torch.stack(tokens, dim=1)   # [B, G, D]
        x_attn, _ = self.attn(x, x, x, need_weights=False)
        pooled = x_attn.mean(dim=1)
        fused = self.fuse(pooled)
        return fused, per_group


class RoleLatentModel(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        feature_slices: List[Tuple[str, int, int]],
        semantic_dim: int,
        num_clusters: int,
        hidden_dim: int = 128,
        latent_dim: int = 16,
        proj_dim: int = 64,
        token_dim: int = 64,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.semantic_dim = semantic_dim
        self.num_clusters = num_clusters
        self.latent_dim = latent_dim
        self.feature_slices = feature_slices

        self.obs_encoder = GroupedObsEncoder(feature_slices=feature_slices, token_dim=token_dim, num_heads=4)
        self.z_head = nn.Sequential(
            nn.Linear(token_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.projector = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, proj_dim),
        )
        self.semantic_head = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, semantic_dim),
        )
        self.cluster_head = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, num_clusters),
        )

    def encode(self, obs_cur: torch.Tensor) -> torch.Tensor:
        fused, _ = self.obs_encoder(obs_cur)
        z = self.z_head(fused)
        return z

    def predict_semantics(self, z: torch.Tensor) -> torch.Tensor:
        return self.semantic_head(z)

    def classify_cluster(self, z: torch.Tensor) -> torch.Tensor:
        return self.cluster_head(z)

    def project(self, z: torch.Tensor) -> torch.Tensor:
        return self.projector(z)


# -----------------------------
# Losses / augmentation
# -----------------------------

def model_normalize(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return (x - x.mean(dim=0, keepdim=True)) / (x.std(dim=0, keepdim=True, unbiased=False) + eps)


def vicreg_losses(z1: torch.Tensor, z2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    p1 = model_normalize(z1)
    p2 = model_normalize(z2)
    inv_loss = F.mse_loss(p1, p2)

    def variance_loss_fn(x: torch.Tensor) -> torch.Tensor:
        if x.size(0) <= 1:
            return x.new_tensor(0.0)
        std = torch.sqrt(x.var(dim=0, unbiased=False) + 1e-4)
        return torch.mean(F.relu(1.0 - std))

    def covariance_loss_fn(x: torch.Tensor) -> torch.Tensor:
        if x.size(0) <= 1:
            return x.new_tensor(0.0)
        x = x - x.mean(dim=0, keepdim=True)
        cov = (x.T @ x) / max(x.size(0) - 1, 1)
        off_diag = cov - torch.diag(torch.diag(cov))
        return off_diag.pow(2).sum() / x.size(1)

    var_loss = variance_loss_fn(p1) + variance_loss_fn(p2)
    cov_loss = covariance_loss_fn(p1) + covariance_loss_fn(p2)
    return inv_loss, var_loss, cov_loss


def augment_obs_current(
    obs_cur: torch.Tensor,
    feature_slices: List[Tuple[str, int, int]],
    obs_noise_std: float,
    feature_mask_prob: float,
) -> torch.Tensor:
    out = obs_cur.clone()
    if obs_noise_std <= 0.0 and feature_mask_prob <= 0.0:
        return out

    for name, s, e in feature_slices:
        # Keep outlier positions clean; they are sparse but crucial.
        if name == "outliers":
            continue
        if obs_noise_std > 0.0:
            out[:, s:e] = out[:, s:e] + torch.randn_like(out[:, s:e]) * obs_noise_std
        if feature_mask_prob > 0.0:
            mask = (torch.rand_like(out[:, s:e]) > feature_mask_prob).float()
            out[:, s:e] = out[:, s:e] * mask

    return out.clamp(-1.5, 1.5)


def move_batch_to_device(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {k: v.to(device) for k, v in batch.items()}


# -----------------------------
# Evaluation / probing
# -----------------------------

@torch.no_grad()
def evaluate_model(model: RoleLatentModel, loader: DataLoader, device: torch.device, args) -> Dict[str, float]:
    model.eval()
    total_sem = total_cluster_ce = total_cluster_kl = total_inv = total_var = total_cov = total_acc = total_n = 0.0
    total_n = 0
    for batch in loader:
        batch = move_batch_to_device(batch, device)
        obs_cur = batch["obs_cur"]
        sem_target = batch["sem_target"]
        cluster_probs = batch["cluster_probs"]
        cluster_label = batch["cluster_label"]
        cluster_conf = batch["cluster_conf"]

        obs_aug1 = augment_obs_current(obs_cur, model.feature_slices, args.obs_noise_std, args.feature_mask_prob)
        obs_aug2 = augment_obs_current(obs_cur, model.feature_slices, args.obs_noise_std, args.feature_mask_prob)

        z = model.encode(obs_cur)
        z1 = model.project(model.encode(obs_aug1))
        z2 = model.project(model.encode(obs_aug2))
        pred_sem = model.predict_semantics(z)
        cluster_logits = model.classify_cluster(z)

        sem_loss = F.smooth_l1_loss(pred_sem, sem_target)
        logp = F.log_softmax(cluster_logits, dim=-1)
        cluster_kl = torch.sum(cluster_probs * (torch.log(cluster_probs.clamp_min(1e-8)) - logp), dim=-1)
        cluster_kl = (cluster_kl * cluster_conf).mean()
        cluster_ce = (F.cross_entropy(cluster_logits, cluster_label, reduction="none") * cluster_conf).mean()
        inv_loss, var_loss, cov_loss = vicreg_losses(z1, z2)

        acc = (cluster_logits.argmax(dim=-1) == cluster_label).float().mean()

        bs = obs_cur.size(0)
        total_sem += float(sem_loss.item()) * bs
        total_cluster_ce += float(cluster_ce.item()) * bs
        total_cluster_kl += float(cluster_kl.item()) * bs
        total_inv += float(inv_loss.item()) * bs
        total_var += float(var_loss.item()) * bs
        total_cov += float(cov_loss.item()) * bs
        total_acc += float(acc.item()) * bs
        total_n += bs

    if total_n == 0:
        return {
            "sem_loss": 0.0,
            "cluster_ce": 0.0,
            "cluster_kl": 0.0,
            "inv_loss": 0.0,
            "var_loss": 0.0,
            "cov_loss": 0.0,
            "cluster_acc": 0.0,
            "total_loss": 0.0,
        }

    total_loss = (
        args.sem_weight * total_sem
        + args.cluster_ce_weight * total_cluster_ce
        + args.cluster_kl_weight * total_cluster_kl
        + args.inv_weight * total_inv
        + args.var_weight * total_var
        + args.cov_weight * total_cov
    ) / total_n

    return {
        "sem_loss": total_sem / total_n,
        "cluster_ce": total_cluster_ce / total_n,
        "cluster_kl": total_cluster_kl / total_n,
        "inv_loss": total_inv / total_n,
        "var_loss": total_var / total_n,
        "cov_loss": total_cov / total_n,
        "cluster_acc": total_acc / total_n,
        "total_loss": total_loss,
    }


@torch.no_grad()
def encode_dataset(model: RoleLatentModel, loader: DataLoader, device: torch.device) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    zs, srcs, sems, clus = [], [], [], []
    for batch in loader:
        batch = move_batch_to_device(batch, device)
        z = model.encode(batch["obs_cur"])
        zs.append(z.cpu().numpy())
        srcs.append(batch["source_label"].cpu().numpy())
        sems.append(batch["sem_target"].cpu().numpy())
        clus.append(batch["cluster_label"].cpu().numpy())
    if not zs:
        return (
            np.zeros((0, model.latent_dim), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
            np.zeros((0, model.semantic_dim), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
        )
    return np.concatenate(zs, axis=0), np.concatenate(srcs, axis=0), np.concatenate(sems, axis=0), np.concatenate(clus, axis=0)


class LinearProbe(nn.Module):
    def __init__(self, in_dim: int, num_classes: int = 2):
        super().__init__()
        self.fc = nn.Linear(in_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


@torch.no_grad()
def eval_probe(probe: nn.Module, x: torch.Tensor, y: torch.Tensor, batch_size: int = 1024) -> Tuple[float, float]:
    probe.eval()
    total_loss, total_acc, total_n = 0.0, 0.0, 0
    for i in range(0, x.size(0), batch_size):
        xb = x[i:i + batch_size]
        yb = y[i:i + batch_size]
        logits = probe(xb)
        loss = F.cross_entropy(logits, yb)
        acc = (logits.argmax(dim=-1) == yb).float().mean()
        bs = xb.size(0)
        total_loss += float(loss.item()) * bs
        total_acc += float(acc.item()) * bs
        total_n += bs
    if total_n == 0:
        return 0.0, 0.0
    return total_loss / total_n, total_acc / total_n


def train_linear_probe(
    x_train_np: np.ndarray,
    y_train_np: np.ndarray,
    x_val_np: np.ndarray,
    y_val_np: np.ndarray,
    x_test_np: np.ndarray,
    y_test_np: np.ndarray,
    device: torch.device,
    epochs: int = 100,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
) -> Tuple[Optional[nn.Module], Dict[str, float]]:
    if len(x_train_np) == 0:
        return None, {
            "probe_train_acc": 0.0,
            "probe_val_acc": 0.0,
            "probe_test_acc": 0.0,
        }

    x_train = torch.tensor(x_train_np, dtype=torch.float32, device=device)
    y_train = torch.tensor(y_train_np, dtype=torch.long, device=device)
    x_val = torch.tensor(x_val_np, dtype=torch.float32, device=device)
    y_val = torch.tensor(y_val_np, dtype=torch.long, device=device)
    x_test = torch.tensor(x_test_np, dtype=torch.float32, device=device)
    y_test = torch.tensor(y_test_np, dtype=torch.long, device=device)

    probe = LinearProbe(in_dim=x_train.size(1)).to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=weight_decay)

    best_state = None
    best_val_acc = -1.0
    patience, bad = 15, 0

    for _ in range(epochs):
        probe.train()
        order = torch.randperm(x_train.size(0), device=device)
        for idx in order.split(1024):
            xb = x_train[idx]
            yb = y_train[idx]
            logits = probe(xb)
            loss = F.cross_entropy(logits, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

        _, val_acc = eval_probe(probe, x_val, y_val)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in probe.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    if best_state is not None:
        probe.load_state_dict(best_state)
    train_loss, train_acc = eval_probe(probe, x_train, y_train)
    val_loss, val_acc = eval_probe(probe, x_val, y_val)
    test_loss, test_acc = eval_probe(probe, x_test, y_test)
    return probe, {
        "probe_train_loss": train_loss,
        "probe_train_acc": train_acc,
        "probe_val_loss": val_loss,
        "probe_val_acc": val_acc,
        "probe_test_loss": test_loss,
        "probe_test_acc": test_acc,
    }


# -----------------------------
# Visualizations / diagnostics
# -----------------------------

def save_latent_pca_discrete(z: np.ndarray, y: np.ndarray, out_path: str, title: str, names: Optional[List[str]] = None) -> None:
    if not _HAS_MPL or z.shape[0] < 2:
        return
    xy = pca_coords(z)
    plt.figure(figsize=(6, 5))
    default_colors = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple", "tab:brown"]
    unique = sorted(np.unique(y).tolist())
    for i, cls in enumerate(unique):
        mask = y == cls
        if mask.sum() == 0:
            continue
        label = names[cls] if names is not None and cls < len(names) else f"class_{cls}"
        plt.scatter(xy[mask, 0], xy[mask, 1], s=10, alpha=0.6, label=label, c=default_colors[i % len(default_colors)])
    plt.legend()
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def save_teacher_semantic_overview(sem: np.ndarray, y: np.ndarray, out_path: str) -> None:
    if not _HAS_MPL or sem.shape[0] == 0:
        return
    fig, axes = plt.subplots(3, 3, figsize=(13, 10))
    axes = axes.reshape(-1)
    for i, name in enumerate(SEMANTIC_TARGET_NAMES):
        ax = axes[i]
        for cls, color, label in [(0, "tab:blue", "drive"), (1, "tab:orange", "collect")]:
            vals = sem[y == cls, i]
            if vals.size == 0:
                continue
            ax.hist(vals, bins=50, alpha=0.5, density=True, color=color, label=label)
        ax.set_title(name)
        if i == 0:
            ax.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def save_teacher_relation_scatter(sem: np.ndarray, y: np.ndarray, out_path: str) -> None:
    if not _HAS_MPL or sem.shape[0] == 0:
        return
    plt.figure(figsize=(6, 5))
    for cls, color, label in [(0, "tab:blue", "drive"), (1, "tab:orange", "collect")]:
        mask = y == cls
        if mask.sum() == 0:
            continue
        plt.scatter(sem[mask, 5], sem[mask, 6], s=10, alpha=0.5, c=color, label=label)
    plt.xlabel("mean_act_align_core")
    plt.ylabel("mean_act_align_outlier")
    plt.legend()
    plt.title("Teacher semantic relation scatter")
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def compute_corr_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if a.shape[0] == 0 or b.shape[0] == 0:
        return np.zeros((a.shape[1], b.shape[1]), dtype=np.float32)
    a0 = a - a.mean(axis=0, keepdims=True)
    b0 = b - b.mean(axis=0, keepdims=True)
    a_std = np.sqrt(np.maximum((a0 ** 2).mean(axis=0, keepdims=True), 1e-8))
    b_std = np.sqrt(np.maximum((b0 ** 2).mean(axis=0, keepdims=True), 1e-8))
    a0 = a0 / a_std
    b0 = b0 / b_std
    return ((a0.T @ b0) / max(a.shape[0], 1)).astype(np.float32)


def save_latent_semantic_corr_heatmap(z: np.ndarray, sem: np.ndarray, out_path: str) -> None:
    if not _HAS_MPL or z.shape[0] == 0:
        return
    corr = compute_corr_matrix(sem, z)
    plt.figure(figsize=(10, 4.5))
    plt.imshow(corr, aspect="auto")
    plt.yticks(range(len(SEMANTIC_TARGET_NAMES)), SEMANTIC_TARGET_NAMES)
    plt.xlabel("latent dimension")
    plt.colorbar()
    plt.title("Correlation: semantic targets vs latent dimensions")
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


@torch.no_grad()
def eval_encoder_probe_on_loader(
    model: RoleLatentModel,
    probe: nn.Module,
    loader: DataLoader,
    device: torch.device,
    feature_slices: List[Tuple[str, int, int]],
    ablate_group: Optional[str] = None,
) -> float:
    model.eval()
    probe.eval()
    total_acc, total_n = 0.0, 0
    group_slice = None
    if ablate_group is not None:
        for name, s, e in feature_slices:
            if name == ablate_group:
                group_slice = (s, e)
                break
    for batch in loader:
        batch = move_batch_to_device(batch, device)
        obs_cur = batch["obs_cur"].clone()
        labels = batch["source_label"]
        if group_slice is not None:
            s, e = group_slice
            obs_cur[:, s:e] = 0.0
        z = model.encode(obs_cur)
        logits = probe(z)
        acc = (logits.argmax(dim=-1) == labels).float().mean()
        bs = labels.size(0)
        total_acc += float(acc.item()) * bs
        total_n += bs
    return total_acc / max(total_n, 1)


def save_group_importance_plot(importances: Dict[str, float], out_path: str) -> None:
    if not _HAS_MPL or not importances:
        return
    names = list(importances.keys())
    vals = [importances[k] for k in names]
    plt.figure(figsize=(8, 4.5))
    plt.bar(names, vals)
    plt.ylabel("probe acc drop")
    plt.title("Group importance by test-time ablation")
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


# -----------------------------
# Cache / thread helpers
# -----------------------------

_BLAS_ENV_KEYS = [
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
]


def set_blas_thread_env(num_threads: int) -> None:
    n = str(max(1, int(num_threads)))
    for key in _BLAS_ENV_KEYS:
        os.environ[key] = n


def blas_thread_context(num_threads: int):
    set_blas_thread_env(num_threads)
    if _HAS_THREADPOOLCTL and threadpool_limits is not None:
        return threadpool_limits(limits=max(1, int(num_threads)), user_api="blas")
    return nullcontext()


def _file_meta(path: str) -> Dict[str, object]:
    if not path:
        return {"path": ""}
    try:
        st = os.stat(path)
        return {
            "path": os.path.abspath(path),
            "size": int(st.st_size),
            "mtime": int(st.st_mtime),
        }
    except OSError:
        return {"path": os.path.abspath(path), "missing": True}


def build_cache_paths(args, drive_script: str, collect_script: str, outlier_kmax: int, outlier_slot_dim: int) -> Dict[str, str]:
    if args.cache_path:
        prefix = args.cache_path[:-3] if args.cache_path.endswith(".pt") else args.cache_path
    else:
        cache_cfg = {
            "drive_script": _file_meta(drive_script),
            "collect_script": _file_meta(collect_script),
            "drive_ckpt": _file_meta(args.drive_ckpt),
            "collect_ckpt": _file_meta(args.collect_ckpt),
            "num_sequences_per_skill": args.num_sequences_per_skill,
            "num_herders": args.num_herders,
            "arena_size": args.arena_size,
            "max_episode_steps": args.max_episode_steps,
            "drive_sheep_min": args.drive_sheep_min,
            "drive_sheep_max": args.drive_sheep_max,
            "collect_sheep_min": args.collect_sheep_min,
            "collect_sheep_max": args.collect_sheep_max,
            "drive_outliers_min": args.drive_outliers_min,
            "drive_outliers_max": args.drive_outliers_max,
            "collect_outliers_min": args.collect_outliers_min,
            "collect_outliers_max": args.collect_outliers_max,
            "future_horizon": args.future_horizon,
            "frame_stride": args.frame_stride,
            "min_episode_len": args.min_episode_len,
            "train_ratio": args.train_ratio,
            "val_ratio": args.val_ratio,
            "seed": args.seed,
            "outlier_kmax": outlier_kmax,
            "outlier_slot_dim": outlier_slot_dim,
        }
        key = hashlib.sha1(json.dumps(cache_cfg, sort_keys=True).encode("utf-8")).hexdigest()[:16]
        tag = args.cache_tag.strip() or key
        ensure_dir(args.cache_dir)
        prefix = os.path.join(args.cache_dir, tag)
        with open(prefix + ".meta.json", "w", encoding="utf-8") as f:
            json.dump(cache_cfg, f, ensure_ascii=False, indent=2)
    parent = os.path.dirname(prefix)
    if parent:
        ensure_dir(parent)
    return {
        "prefix": prefix,
        "drive": prefix + ".drive_sequences.pt",
        "collect": prefix + ".collect_sequences.pt",
        "frames": prefix + ".frames_raw.pt",
        "meta": prefix + ".meta.json",
    }


def infer_feature_slices_from_sequences(
    sequences: Sequence[Dict],
    outlier_kmax: int,
    outlier_slot_dim: int,
) -> List[Tuple[str, int, int]]:
    for seq in sequences:
        steps = seq.get("steps", [])
        if steps:
            obs_dim = int(np.asarray(steps[0]["obs"]).shape[-1])
            self_dim = 4
            outlier_dim = int(outlier_kmax * outlier_slot_dim)
            cage_dim = 2
            teammate_dim = 4
            sheep_dim = obs_dim - self_dim - outlier_dim - cage_dim - teammate_dim
            if sheep_dim <= 0:
                raise RuntimeError(f"Cannot infer feature slices from cached obs_dim={obs_dim}.")
            return [
                ("self", 0, self_dim),
                ("sheep", self_dim, self_dim + sheep_dim),
                ("outliers", self_dim + sheep_dim, self_dim + sheep_dim + outlier_dim),
                ("cage", self_dim + sheep_dim + outlier_dim, self_dim + sheep_dim + outlier_dim + cage_dim),
                ("teammates", self_dim + sheep_dim + outlier_dim + cage_dim, obs_dim),
            ]
    raise RuntimeError("Cannot infer feature slices from empty cached sequences.")


def load_pt_if_exists(path: str):
    if path and os.path.exists(path):
        return safe_torch_load(path, map_location="cpu")
    return None


# -----------------------------
# Main
# -----------------------------

def parse_args():
    parser = argparse.ArgumentParser()
    # Backward compatibility: if --skill_script is provided, it is used as fallback for both teachers.
    parser.add_argument("--skill_script", type=str, default="")
    parser.add_argument("--drive_script", type=str, default="")
    parser.add_argument("--collect_script", type=str, default="")
    parser.add_argument("--drive_ckpt", type=str, default="models/3.26-1-level1/checkpoint_412108.pt")
    parser.add_argument("--collect_ckpt", type=str, default="models/4.23-2-collect/checkpoint_306047.pt")
    parser.add_argument("--run_name", type=str, default="")
    parser.add_argument("--output_dir", type=str, default="role_classifier_runs/4.30-1")
    parser.add_argument("--seed", type=int, default=42)

    # collection
    parser.add_argument("--num_sequences_per_skill", type=int, default=400)
    parser.add_argument("--num_herders", type=int, default=1)
    parser.add_argument("--arena_size", type=float, default=15.0)
    parser.add_argument("--max_episode_steps", type=int, default=1000)
    parser.add_argument("--drive_sheep_min", type=int, default=5)
    parser.add_argument("--drive_sheep_max", type=int, default=20)
    parser.add_argument("--collect_sheep_min", type=int, default=5)
    parser.add_argument("--collect_sheep_max", type=int, default=20)
    parser.add_argument("--drive_outliers_min", type=int, default=0)
    parser.add_argument("--drive_outliers_max", type=int, default=0)
    parser.add_argument("--collect_outliers_min", type=int, default=1)
    parser.add_argument("--collect_outliers_max", type=int, default=1)
    parser.add_argument("--save_raw_sequences", action="store_true")

    # collection cache: enabled by default, so a crash after collection will not waste collected data.
    parser.add_argument("--cache_dir", type=str, default="role_classifier_cache")
    parser.add_argument("--cache_tag", type=str, default="")
    parser.add_argument("--cache_path", type=str, default="")
    parser.add_argument("--recollect", action="store_true", help="Ignore existing cache and collect data again.")
    parser.add_argument("--no_cache", action="store_true", help="Disable reading/writing trajectory/frame cache.")

    # frames / future description
    parser.add_argument("--future_horizon", type=int, default=8)
    parser.add_argument("--frame_stride", type=int, default=2)
    parser.add_argument("--min_episode_len", type=int, default=24)
    parser.add_argument("--train_ratio", type=float, default=0.8)
    parser.add_argument("--val_ratio", type=float, default=0.1)

    # clustering
    parser.add_argument("--min_clusters", type=int, default=2)
    parser.add_argument("--max_clusters", type=int, default=4)
    parser.add_argument("--cluster_conf_train", type=float, default=0.65)

    # model
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--latent_dim", type=int, default=16)
    parser.add_argument("--proj_dim", type=int, default=64)
    parser.add_argument("--token_dim", type=int, default=64)

    # optimization
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--sem_weight", type=float, default=0.5)
    parser.add_argument("--cluster_ce_weight", type=float, default=1.0)
    parser.add_argument("--cluster_kl_weight", type=float, default=1.0)
    parser.add_argument("--inv_weight", type=float, default=0.2)
    parser.add_argument("--var_weight", type=float, default=0.05)
    parser.add_argument("--cov_weight", type=float, default=0.05)
    parser.add_argument("--grad_clip", type=float, default=1.0)

    # augmentation
    parser.add_argument("--obs_noise_std", type=float, default=0.01)
    parser.add_argument("--feature_mask_prob", type=float, default=0.03)

    # misc
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--blas_threads", type=int, default=1, help="BLAS/OpenBLAS threads used by sklearn/GMM; keep 1 for stability.")
    parser.add_argument("--torch_threads", type=int, default=1)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--use_wandb", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    set_blas_thread_env(args.blas_threads)
    try:
        torch.set_num_threads(max(1, int(args.torch_threads)))
        torch.set_num_interop_threads(max(1, int(args.torch_threads)))
    except Exception:
        pass
    set_seed(args.seed)

    if not _HAS_SKLEARN:
        raise ImportError("This script requires scikit-learn (GaussianMixture). Please install scikit-learn.")

    drive_script = resolve_drive_script(args.drive_script, args.skill_script)
    collect_script = resolve_collect_script(args.collect_script, args.skill_script)
    drive_module = load_module_from_script(drive_script, "herding_drive_teacher_module")
    collect_module = load_module_from_script(collect_script, "herding_collect_teacher_module")
    outlier_kmax, outlier_slot_dim = infer_outlier_layout(collect_module, drive_module)

    run_name = args.run_name or time.strftime("%m.%d-role-%H%M%S")
    run_dir = os.path.join(args.output_dir, run_name)
    ensure_dir(run_dir)

    device = torch.device(args.device)
    print(f"Using drive script: {drive_script}")
    print(f"Using collect script: {collect_script}")
    print(f"Using drive checkpoint: {args.drive_ckpt}")
    print(f"Using collect checkpoint: {args.collect_ckpt}")
    print(f"Saving outputs to: {run_dir}")
    print(f"BLAS threads: {max(1, int(args.blas_threads))} | torch threads: {max(1, int(args.torch_threads))}")

    cache_paths: Dict[str, str] = {}
    if not args.no_cache:
        cache_paths = build_cache_paths(args, drive_script, collect_script, outlier_kmax, outlier_slot_dim)
        print(f"Cache prefix: {cache_paths['prefix']}")

    if args.use_wandb and _HAS_WANDB:
        wandb.init(project="herding_role_classifier", name=run_name, config=vars(args))

    train_frames = val_frames = test_frames = None
    feature_slices = None

    # Fast path: if raw frames were already built, skip teacher loading and rollout collection.
    if (not args.no_cache) and (not args.recollect) and os.path.exists(cache_paths["frames"]):
        payload = load_pt_if_exists(cache_paths["frames"])
        train_frames = payload["train_frames"]
        val_frames = payload["val_frames"]
        test_frames = payload["test_frames"]
        feature_slices = payload["feature_slices"]
        counts = payload.get("counts", {})
        print(
            f"Loaded cached raw frames from {cache_paths['frames']} | "
            f"train={len(train_frames)} val={len(val_frames)} test={len(test_frames)} | "
            f"drive={counts.get('drive', '?')} collect={counts.get('collect', '?')}"
        )
    else:
        print("Loading teacher checkpoints...")
        drive_teacher = TeacherPolicy(drive_module, args.drive_ckpt)
        collect_teacher = TeacherPolicy(collect_module, args.collect_ckpt)

        drive_sequences = None
        collect_sequences = None

        if (not args.no_cache) and (not args.recollect):
            drive_sequences = load_pt_if_exists(cache_paths["drive"])
            if drive_sequences is not None:
                print(f"Loaded cached drive sequences: {len(drive_sequences)} from {cache_paths['drive']}")
            collect_sequences = load_pt_if_exists(cache_paths["collect"])
            if collect_sequences is not None:
                print(f"Loaded cached collect sequences: {len(collect_sequences)} from {cache_paths['collect']}")

        drive_collector = None
        collect_collector = None

        if drive_sequences is None:
            print("Collecting drive sequences...")
            drive_collector = SequenceCollector(
                env_module=drive_module,
                teacher=drive_teacher,
                task="drive",
                arena_size=args.arena_size,
                max_episode_steps=args.max_episode_steps,
                num_herders=args.num_herders,
                sheep_min=args.drive_sheep_min,
                sheep_max=args.drive_sheep_max,
                outliers_min=args.drive_outliers_min,
                outliers_max=args.drive_outliers_max,
                min_episode_len=args.min_episode_len,
                outlier_kmax=outlier_kmax,
                outlier_slot_dim=outlier_slot_dim,
            )
            drive_sequences = drive_collector.collect(args.num_sequences_per_skill)
            if not args.no_cache:
                torch.save(drive_sequences, cache_paths["drive"])
                print(f"Saved drive sequences cache: {cache_paths['drive']}")

        if collect_sequences is None:
            print("Collecting collect sequences...")
            collect_collector = SequenceCollector(
                env_module=collect_module,
                teacher=collect_teacher,
                task="collect",
                arena_size=args.arena_size,
                max_episode_steps=args.max_episode_steps,
                num_herders=args.num_herders,
                sheep_min=args.collect_sheep_min,
                sheep_max=args.collect_sheep_max,
                outliers_min=args.collect_outliers_min,
                outliers_max=args.collect_outliers_max,
                min_episode_len=args.min_episode_len,
                outlier_kmax=outlier_kmax,
                outlier_slot_dim=outlier_slot_dim,
            )
            collect_sequences = collect_collector.collect(args.num_sequences_per_skill)
            if not args.no_cache:
                torch.save(collect_sequences, cache_paths["collect"])
                print(f"Saved collect sequences cache: {cache_paths['collect']}")

        feature_slices = None
        if drive_collector is not None:
            feature_slices = drive_collector.feature_slices
        if feature_slices is None and collect_collector is not None:
            feature_slices = collect_collector.feature_slices
        if feature_slices is None:
            feature_slices = infer_feature_slices_from_sequences(
                list(drive_sequences) + list(collect_sequences),
                outlier_kmax=outlier_kmax,
                outlier_slot_dim=outlier_slot_dim,
            )

        if args.save_raw_sequences:
            torch.save(drive_sequences, os.path.join(run_dir, "drive_sequences.pt"))
            torch.save(collect_sequences, os.path.join(run_dir, "collect_sequences.pt"))

        all_sequences = list(drive_sequences) + list(collect_sequences)
        print(f"Collected trajectories | drive={len(drive_sequences)} collect={len(collect_sequences)} total={len(all_sequences)}")

        train_traj, val_traj, test_traj = split_trajectories(all_sequences, train_ratio=args.train_ratio, val_ratio=args.val_ratio)
        train_frames = build_frames(train_traj, args.future_horizon, args.frame_stride)
        val_frames = build_frames(val_traj, args.future_horizon, args.frame_stride)
        test_frames = build_frames(test_traj, args.future_horizon, args.frame_stride)

        if not args.no_cache:
            torch.save(
                {
                    "train_frames": train_frames,
                    "val_frames": val_frames,
                    "test_frames": test_frames,
                    "feature_slices": feature_slices,
                    "counts": {"drive": len(drive_sequences), "collect": len(collect_sequences)},
                    "future_horizon": args.future_horizon,
                    "frame_stride": args.frame_stride,
                    "seed": args.seed,
                },
                cache_paths["frames"],
            )
            print(f"Saved raw frames cache: {cache_paths['frames']}")

    if feature_slices is None:
        raise RuntimeError("Failed to infer observation feature layout.")

    print(f"frames | train={len(train_frames)} val={len(val_frames)} test={len(test_frames)}")
    if len(train_frames) == 0:
        raise RuntimeError("No training frames were generated. Adjust future_horizon / stride / collection settings.")

    # normalize future behavior descriptors using train only
    sem_norm = RunningNormalizer(dim=len(SEMANTIC_TARGET_NAMES))
    sem_norm.update(np.stack([f["sem_target"] for f in train_frames], axis=0))
    sem_mean = sem_norm.mean.astype(np.float32)
    sem_std = sem_norm.std.astype(np.float32)
    normalize_semantics_inplace(train_frames, sem_mean, sem_std)
    normalize_semantics_inplace(val_frames, sem_mean, sem_std)
    normalize_semantics_inplace(test_frames, sem_mean, sem_std)
    torch.save({"mean": sem_mean, "std": sem_std, "names": SEMANTIC_TARGET_NAMES}, os.path.join(run_dir, "semantic_normalizer.pt"))

    train_sem = np.stack([f["sem_target"] for f in train_frames], axis=0)
    print(f"Fitting GMM with BLAS threads={max(1, int(args.blas_threads))} ...")
    with blas_thread_context(args.blas_threads):
        gmm, chosen_k, best_bic = fit_behavior_clusters(train_sem, args.min_clusters, args.max_clusters, args.seed)
    print(f"Chosen clusters: K={chosen_k} | BIC={best_bic:.2f}")
    assign_clusters_inplace(train_frames, gmm)
    assign_clusters_inplace(val_frames, gmm)
    assign_clusters_inplace(test_frames, gmm)

    num_conf_train = sum(float(f["cluster_conf"]) >= args.cluster_conf_train for f in train_frames)
    print(f"High-confidence train frames: {num_conf_train}/{len(train_frames)} with conf >= {args.cluster_conf_train:.2f}")

    obs_dim = int(train_frames[0]["obs_cur"].shape[-1])
    semantic_dim = int(train_frames[0]["sem_target"].shape[-1])
    print(f"obs_dim_policy_wo_event = {obs_dim} | semantic_dim = {semantic_dim} | num_clusters = {chosen_k}")

    train_loader = DataLoader(
        FrameDataset(train_frames, train_only_confident=True, conf_threshold=args.cluster_conf_train),
        batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=(device.type == "cuda")
    )
    val_loader = DataLoader(
        FrameDataset(val_frames, train_only_confident=False),
        batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=(device.type == "cuda")
    )
    test_loader = DataLoader(
        FrameDataset(test_frames, train_only_confident=False),
        batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=(device.type == "cuda")
    )

    # Teacher/source-label diagnostics only
    sem_train_raw = np.stack([f["sem_target_raw"] for f in train_frames], axis=0)
    y_train_raw = np.array([f["source_label"] for f in train_frames], dtype=np.int64)
    sem_val_raw = np.stack([f["sem_target_raw"] for f in val_frames], axis=0) if len(val_frames) > 0 else np.zeros((0, semantic_dim), dtype=np.float32)
    y_val_raw = np.array([f["source_label"] for f in val_frames], dtype=np.int64)
    sem_test_raw = np.stack([f["sem_target_raw"] for f in test_frames], axis=0) if len(test_frames) > 0 else np.zeros((0, semantic_dim), dtype=np.float32)
    y_test_raw = np.array([f["source_label"] for f in test_frames], dtype=np.int64)

    _, semantic_probe_stats = train_linear_probe(sem_train_raw, y_train_raw, sem_val_raw, y_val_raw, sem_test_raw, y_test_raw, device=device)
    torch.save(semantic_probe_stats, os.path.join(run_dir, "semantic_probe_stats.pt"))
    print(f"Teacher future-descriptor linear-probe test acc (source labels only, diagnostic): {semantic_probe_stats.get('probe_test_acc', 0.0):.4f}")

    if _HAS_MPL:
        all_sem_raw = np.concatenate([sem_train_raw, sem_val_raw, sem_test_raw], axis=0)
        all_y = np.concatenate([y_train_raw, y_val_raw, y_test_raw], axis=0)
        save_teacher_semantic_overview(all_sem_raw, all_y, os.path.join(run_dir, "teacher_semantic_overview.png"))
        save_teacher_relation_scatter(all_sem_raw, all_y, os.path.join(run_dir, "teacher_relation_scatter.png"))

    model = RoleLatentModel(
        obs_dim=obs_dim,
        feature_slices=feature_slices,
        semantic_dim=semantic_dim,
        num_clusters=chosen_k,
        hidden_dim=args.hidden_dim,
        latent_dim=args.latent_dim,
        proj_dim=args.proj_dim,
        token_dim=args.token_dim,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_state = None
    best_val = float("inf")
    best_epoch = -1

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_total = running_sem = running_ce = running_kl = running_inv = running_var = running_cov = running_acc = seen = 0.0
        seen = 0

        for batch in train_loader:
            batch = move_batch_to_device(batch, device)
            obs_cur = batch["obs_cur"]
            sem_target = batch["sem_target"]
            cluster_probs = batch["cluster_probs"]
            cluster_label = batch["cluster_label"]
            cluster_conf = batch["cluster_conf"]

            obs_aug1 = augment_obs_current(obs_cur, model.feature_slices, args.obs_noise_std, args.feature_mask_prob)
            obs_aug2 = augment_obs_current(obs_cur, model.feature_slices, args.obs_noise_std, args.feature_mask_prob)

            z = model.encode(obs_cur)
            z1 = model.project(model.encode(obs_aug1))
            z2 = model.project(model.encode(obs_aug2))
            pred_sem = model.predict_semantics(z)
            cluster_logits = model.classify_cluster(z)

            sem_loss = F.smooth_l1_loss(pred_sem, sem_target)
            logp = F.log_softmax(cluster_logits, dim=-1)
            cluster_kl = torch.sum(cluster_probs * (torch.log(cluster_probs.clamp_min(1e-8)) - logp), dim=-1)
            cluster_kl = (cluster_kl * cluster_conf).mean()
            cluster_ce = (F.cross_entropy(cluster_logits, cluster_label, reduction="none") * cluster_conf).mean()
            inv_loss, var_loss, cov_loss = vicreg_losses(z1, z2)

            loss = (
                args.sem_weight * sem_loss
                + args.cluster_ce_weight * cluster_ce
                + args.cluster_kl_weight * cluster_kl
                + args.inv_weight * inv_loss
                + args.var_weight * var_loss
                + args.cov_weight * cov_loss
            )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

            bs = obs_cur.size(0)
            acc = (cluster_logits.argmax(dim=-1) == cluster_label).float().mean()
            running_total += float(loss.item()) * bs
            running_sem += float(sem_loss.item()) * bs
            running_ce += float(cluster_ce.item()) * bs
            running_kl += float(cluster_kl.item()) * bs
            running_inv += float(inv_loss.item()) * bs
            running_var += float(var_loss.item()) * bs
            running_cov += float(cov_loss.item()) * bs
            running_acc += float(acc.item()) * bs
            seen += bs

        train_metrics = {
            "train_total_loss": running_total / max(seen, 1),
            "train_sem_loss": running_sem / max(seen, 1),
            "train_cluster_ce": running_ce / max(seen, 1),
            "train_cluster_kl": running_kl / max(seen, 1),
            "train_inv_loss": running_inv / max(seen, 1),
            "train_var_loss": running_var / max(seen, 1),
            "train_cov_loss": running_cov / max(seen, 1),
            "train_cluster_acc": running_acc / max(seen, 1),
        }
        val_metrics = evaluate_model(model, val_loader, device, args)

        summary = {
            **train_metrics,
            "val_total_loss": val_metrics["total_loss"],
            "val_sem_loss": val_metrics["sem_loss"],
            "val_cluster_ce": val_metrics["cluster_ce"],
            "val_cluster_kl": val_metrics["cluster_kl"],
            "val_inv_loss": val_metrics["inv_loss"],
            "val_var_loss": val_metrics["var_loss"],
            "val_cov_loss": val_metrics["cov_loss"],
            "val_cluster_acc": val_metrics["cluster_acc"],
            "epoch": epoch,
        }
        print(
            f"epoch {epoch:03d} | train_total {summary['train_total_loss']:.4f} | "
            f"val_total {summary['val_total_loss']:.4f} | val_cluster_acc {summary['val_cluster_acc']:.4f} | "
            f"val_sem {summary['val_sem_loss']:.4f}"
        )

        if args.use_wandb and _HAS_WANDB:
            wandb.log(summary)

        if summary["val_total_loss"] < best_val:
            best_val = summary["val_total_loss"]
            best_epoch = epoch
            best_state = {
                "model": model.state_dict(),
                "epoch": epoch,
                "args": vars(args),
                "obs_dim": obs_dim,
                "semantic_dim": semantic_dim,
                "num_clusters": chosen_k,
                "semantic_names": SEMANTIC_TARGET_NAMES,
                "feature_slices": feature_slices,
                "cluster_bic": best_bic,
            }
            torch.save(best_state, os.path.join(run_dir, "best_role_encoder.pt"))

    if best_state is None:
        raise RuntimeError("Training finished without a valid checkpoint.")

    print(f"Best epoch: {best_epoch} | best val total loss: {best_val:.4f}")
    model.load_state_dict(best_state["model"])

    z_train, y_train_src, sem_train, cluster_train = encode_dataset(model, train_loader, device)
    z_val, y_val_src, sem_val, cluster_val = encode_dataset(model, val_loader, device)
    z_test, y_test_src, sem_test, cluster_test = encode_dataset(model, test_loader, device)

    final_probe, probe_stats = train_linear_probe(z_train, y_train_src, z_val, y_val_src, z_test, y_test_src, device=device)
    test_metrics = evaluate_model(model, test_loader, device, args)

    save_latent_pca_discrete(z_train, y_train_src, os.path.join(run_dir, "latent_train_pca.png"), "Train latent PCA", names=["drive", "collect"])
    save_latent_pca_discrete(z_test, y_test_src, os.path.join(run_dir, "latent_test_pca.png"), "Test latent PCA", names=["drive", "collect"])
    save_latent_pca_discrete(z_train, cluster_train, os.path.join(run_dir, "latent_train_clusters_pca.png"), "Train latent PCA by discovered clusters")
    save_latent_pca_discrete(z_test, cluster_test, os.path.join(run_dir, "latent_test_clusters_pca.png"), "Test latent PCA by discovered clusters")
    save_latent_semantic_corr_heatmap(z_test, sem_test, os.path.join(run_dir, "latent_semantic_corr_heatmap.png"))

    torch.save({"z": z_train, "y": y_train_src, "sem": sem_train, "cluster": cluster_train}, os.path.join(run_dir, "train_embeddings.pt"))
    torch.save({"z": z_val, "y": y_val_src, "sem": sem_val, "cluster": cluster_val}, os.path.join(run_dir, "val_embeddings.pt"))
    torch.save({"z": z_test, "y": y_test_src, "sem": sem_test, "cluster": cluster_test}, os.path.join(run_dir, "test_embeddings.pt"))

    group_importance = {}
    if final_probe is not None and len(test_frames) > 0:
        baseline_acc = eval_encoder_probe_on_loader(model, final_probe, test_loader, device, feature_slices)
        for name, _, _ in feature_slices:
            acc = eval_encoder_probe_on_loader(model, final_probe, test_loader, device, feature_slices, ablate_group=name)
            group_importance[name] = baseline_acc - acc
        save_group_importance_plot(group_importance, os.path.join(run_dir, "group_importance_test.png"))
        torch.save({"baseline_acc": baseline_acc, "drops": group_importance}, os.path.join(run_dir, "group_importance.pt"))

    final_stats = {
        "best_epoch": best_epoch,
        "best_val_total_loss": best_val,
        "chosen_num_clusters": chosen_k,
        "cluster_bic": float(best_bic),
        "train_high_conf_fraction": float(num_conf_train / max(len(train_frames), 1)),
        "test_total_loss": test_metrics["total_loss"],
        "test_sem_loss": test_metrics["sem_loss"],
        "test_cluster_ce": test_metrics["cluster_ce"],
        "test_cluster_kl": test_metrics["cluster_kl"],
        "test_cluster_acc": test_metrics["cluster_acc"],
        "teacher_semantic_probe_test_acc": semantic_probe_stats.get("probe_test_acc", 0.0),
        **probe_stats,
        **{f"group_drop_{k}": v for k, v in group_importance.items()},
    }
    torch.save(final_stats, os.path.join(run_dir, "final_stats.pt"))
    print("Final stats:")
    for k, v in final_stats.items():
        print(f"  {k}: {v}")

    if args.use_wandb and _HAS_WANDB:
        wandb.log(final_stats)
        wandb.finish()


if __name__ == "__main__":
    main()
