#!/usr/bin/env python3
"""Train visibility assignment head from short frozen-skill rollout oracle.

This keeps the successful design's interface:

    assignment head -> per-Herder classifier visibility -> classifier role

but changes the teacher from nearest-owner to the assignment that produces the
best short-horizon task progress under frozen Drive/Collect skills.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch

RELEASE = Path(__file__).resolve().parents[2]
LAB = RELEASE
import importlib.util

spec = importlib.util.spec_from_file_location(
    "lab_herding_classifier_router_eval",
    RELEASE / "src" / "herding_classifier_router_eval.py",
)
if spec is None or spec.loader is None:
    raise RuntimeError("cannot load herding_classifier_router_eval.py from lab")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

DEFAULT_DRIVE = RELEASE / "models" / "ours" / "drive_skill_reference_residual_ppo.pt"
DEFAULT_COLLECT = RELEASE / "models" / "ours" / "collect_skill_reference_residual_ppo.pt"
DEFAULT_CLS = RELEASE / "models" / "ours" / "real_behavior_classifier.pt"


def make_case(h: int, s: int, o: int, seed: int, args: argparse.Namespace, case_id: int = 0) -> Dict[str, Any]:
    group_sizes = ev.sample_outlier_group_sizes(
        int(o),
        int(s),
        int(seed),
        int(args.outlier_group_size_min),
        int(args.outlier_group_size_max),
    )
    return {
        "case_id": int(case_id),
        "repeat_idx": 0,
        "episode_seed": int(seed),
        "num_herders": int(h),
        "num_sheep": int(s),
        "num_outliers": int(o),
        "num_outlier_groups": int(o),
        "num_outlier_sheep": int(sum(group_sizes)),
        "outlier_group_sizes": ",".join(str(int(x)) for x in group_sizes),
    }


def reset_case(case: Dict[str, Any], args: argparse.Namespace, max_steps: int) -> Tuple[Any, List[Dict[str, np.ndarray]], float, float, float]:
    ev.set_seed(int(case["episode_seed"]))
    scale, arena_size, goal_radius = ev.compute_scaled_params(
        int(case["num_sheep"]),
        arena_scale_power=float(args.arena_scale_power),
        goal_scale_power=float(args.goal_scale_power),
    )
    env = ev.create_skill_env(int(case["num_herders"]), arena_size=arena_size, max_steps=int(max_steps))
    obs = ev.reset_env_for_case(env, case)
    ev.apply_scaled_env_post_reset(env, arena_size=arena_size, goal_radius=goal_radius)
    dyn_args = SimpleNamespace(
        sheep_speed_scale=1.0,
        sheep_repulsion_scale=1.0,
        sheep_attraction_scale=1.0,
        sheep_noise_scale=1.0,
        sheep_boundary_scale=1.0,
        dog_force_scale=1.0,
        dog_speed_scale=1.0,
    )
    ev.apply_sheep_dynamics_overrides(env, dyn_args)
    return env, obs, float(scale), float(arena_size), float(goal_radius)


@torch.no_grad()
def rollout_assignment(
    case: Dict[str, Any],
    owners: Sequence[int],
    args: argparse.Namespace,
    drive: Any,
    collect: Any,
    role_encoder: Any,
) -> Dict[str, float]:
    env, obs, _, _, _ = reset_case(case, args, max_steps=int(args.oracle_horizon))
    role_encoder.reset(env)
    init = ev.get_summary(env)
    init_goal = float(init["metrics"]["goal_dist"])
    init_out = float(init["metrics"]["outlier_count"])
    init_rad = float(init["metrics"]["max_radius"])
    done = False
    info: Dict[str, Any] = {"success": False}
    collect_steps = 0
    collector_steps = 0
    steps = 0
    locked_collect_mask: Optional[np.ndarray] = None
    owners_tuple = tuple(int(x) for x in owners)
    while not done and steps < int(args.oracle_horizon):
        feat = role_encoder.encode_from_env_with_visibility_owners(env, obs, owners_tuple)
        p = feat.detach().cpu().numpy()[:, -1].astype(np.float32)
        current_collect_mask = p >= float(args.p_collect_threshold)
        if bool(getattr(args, "lock_roles", False)):
            if locked_collect_mask is None:
                locked_collect_mask = current_collect_mask.copy()
            collect_mask = locked_collect_mask
        else:
            collect_mask = current_collect_mask
        summary = ev.get_summary(env)
        part = summary["partition"]
        groups = np.asarray(
            part.get("outlier_group_centroids", np.zeros((0, 2), dtype=np.float32)),
            dtype=np.float32,
        ).reshape((-1, 2))
        if groups.shape[0] <= 0:
            groups = np.asarray(part.get("outlier_positions", np.zeros((0, 2), dtype=np.float32)), dtype=np.float32).reshape((-1, 2))
        group_sizes = np.asarray(
            part.get("outlier_group_sizes", np.ones((groups.shape[0],), dtype=np.float32)),
            dtype=np.float32,
        ).reshape(-1)
        owner_groups: Dict[int, List[int]] = {}
        for group_idx in range(min(groups.shape[0], len(owners_tuple))):
            owner_groups.setdefault(int(owners_tuple[group_idx]), []).append(int(group_idx))
        # The assignment head is part of the action path: a Herder can execute
        # Collect only for groups assigned to it, and the Collect observation is
        # filtered to those groups.  This is the same contract used at evaluation.
        collect_mask = np.asarray(
            [bool(collect_mask[i]) and bool(owner_groups.get(int(i))) for i in range(len(obs))],
            dtype=bool,
        )
        actions = np.zeros((len(obs), 2), dtype=np.float32)
        drive_indices = np.where(~collect_mask)[0].astype(np.int64).tolist()
        if drive_indices:
            drive_obs_all = ev.mask_drive_outlier_obs_list(obs, enabled=True)
            if hasattr(drive, "set_context"):
                drive.set_context(env, drive_indices)
            d_actions = drive.act([drive_obs_all[int(i)] for i in drive_indices])
            for local_i, herder_i in enumerate(drive_indices):
                actions[int(herder_i)] = d_actions[local_i]
        if bool(np.any(collect_mask)):
            idxs = np.where(collect_mask)[0].astype(np.int64).tolist()
            collect_obs_all = list(obs)
            for herder_i in idxs:
                owned = [g for g in owner_groups.get(int(herder_i), []) if 0 <= int(g) < groups.shape[0]]
                if owned:
                    collect_obs_all[int(herder_i)] = ev._groups_conditioned_collect_obs(
                        env,
                        obs[int(herder_i)],
                        summary,
                        int(herder_i),
                        groups[owned],
                        group_sizes[owned],
                    )
            if hasattr(collect, "set_context"):
                collect.set_context(env, idxs)
            c_actions = collect.act([collect_obs_all[int(i)] for i in idxs])
            for local_i, herder_i in enumerate(idxs):
                actions[int(herder_i)] = c_actions[local_i]
            collect_steps += 1
            collector_steps += int(np.sum(collect_mask))
        obs, _, done, info = env.step(actions)
        steps += 1
    final = ev.get_summary(env)
    final_goal = float(final["metrics"]["goal_dist"])
    final_out = float(final["metrics"]["outlier_count"])
    final_rad = float(final["metrics"]["max_radius"])
    out_reduction = init_out - final_out
    goal_progress = init_goal - final_goal
    compact_progress = init_rad - final_rad
    # Short-horizon objective: collect recovery first, then avoid hurting goal
    # progress/compactness.  Success bonus lets already-good assignments win.
    score = (
        float(getattr(args, "score_outlier_weight", 8.0)) * out_reduction
        + float(getattr(args, "score_goal_weight", 1.0)) * goal_progress
        + float(getattr(args, "score_compact_weight", 0.5)) * compact_progress
        + (float(getattr(args, "score_success_bonus", 25.0)) if bool(info.get("success", False)) else 0.0)
        - float(getattr(args, "score_collector_step_cost", 0.02)) * float(collector_steps)
    )
    return {
        "score": float(score),
        "out_reduction": float(out_reduction),
        "goal_progress": float(goal_progress),
        "compact_progress": float(compact_progress),
        "success": float(bool(info.get("success", False))),
        "steps": float(steps),
        "collect_steps": float(collect_steps),
        "collector_steps": float(collector_steps),
        "initial_collect_count": float(np.sum(locked_collect_mask)) if locked_collect_mask is not None else -1.0,
    }


def enumerate_assignments(num_herders: int, num_groups: int, max_candidates: int) -> List[Tuple[int, ...]]:
    all_assign = [tuple(int(x) for x in owners) for owners in itertools.product(range(int(num_herders)), repeat=int(num_groups))]
    if int(max_candidates) <= 0 or len(all_assign) <= int(max_candidates):
        return all_assign
    # Deterministic downsample: include nearest-like diverse candidates through
    # evenly spaced subset; this path is unused for H<=3,O<=3 default.
    idx = np.linspace(0, len(all_assign) - 1, int(max_candidates)).round().astype(np.int64)
    return [all_assign[int(i)] for i in idx]


def _save_partial_dataset(out_dir: Path, feats: List[np.ndarray], labels: List[float], records: List[Dict[str, Any]]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    if feats:
        np.savez_compressed(
            out_dir / "oracle_dataset.partial.npz",
            x=np.stack(feats, axis=0).astype(np.float32),
            y=np.asarray(labels, dtype=np.float32),
        )
    (out_dir / "oracle_records.partial.json").write_text(
        json.dumps(records, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def _load_partial_dataset(out_dir: Path) -> Tuple[List[np.ndarray], List[float], List[Dict[str, Any]], int]:
    dataset_path = out_dir / "oracle_dataset.partial.npz"
    records_path = out_dir / "oracle_records.partial.json"
    feats: List[np.ndarray] = []
    labels: List[float] = []
    records: List[Dict[str, Any]] = []
    if dataset_path.exists():
        pack = np.load(dataset_path)
        feats = [np.asarray(row, dtype=np.float32) for row in np.asarray(pack["x"], dtype=np.float32)]
        labels = [float(v) for v in np.asarray(pack["y"], dtype=np.float32).reshape(-1).tolist()]
    if records_path.exists():
        records = json.loads(records_path.read_text(encoding="utf-8"))
    start_case = 0
    if records:
        start_case = max(int(r.get("case_id", -1)) for r in records) + 1
    return feats, labels, records, int(start_case)


def collect_oracle_dataset(args: argparse.Namespace, partial_dir: Optional[Path] = None) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, Any]]]:
    device = str(args.device)
    drive = ev.make_skill_actor(str(args.drive_ckpt), device)
    collect = ev.make_skill_actor(str(args.collect_ckpt), device)
    role_encoder = ev.RealEntityRoleEncoder(
        classifier_ckpt=str(args.real_classifier_ckpt),
        device=device,
        compat_latent_dim=192,
        compat_mode="real_full",
        outlier_visibility_mode="radius",
    )
    if partial_dir is not None and bool(getattr(args, "resume_partial", False)):
        feats, labels, records, start_case = _load_partial_dataset(Path(partial_dir))
        if start_case > 0:
            print(
                json.dumps(
                    {"resume_partial": True, "start_case": int(start_case), "samples": len(feats), "records": len(records)},
                    ensure_ascii=False,
                ),
                flush=True,
            )
    else:
        feats = []
        labels = []
        records = []
        start_case = 0
    rng = np.random.default_rng(int(args.seed))
    herder_values = [int(v) for v in str(getattr(args, "herder_values", "1,2,3")).split(",") if str(v).strip()]
    sheep_values = [int(v) for v in str(getattr(args, "sheep_values", "10,20,30,40,50")).split(",") if str(v).strip()]
    outlier_values = [int(v) for v in str(getattr(args, "outlier_values", "1,2,3")).split(",") if str(v).strip()]
    if not herder_values or not sheep_values or not outlier_values:
        raise ValueError("herder_values, sheep_values, and outlier_values must be non-empty")
    for skipped in range(int(start_case)):
        # Keep RNG state identical when resuming from a partial shard.
        _ = int(rng.choice(herder_values))
        _ = int(rng.choice(sheep_values))
        _ = int(rng.choice(outlier_values))
    for case_id in range(int(start_case), int(args.num_states)):
        h = int(rng.choice(herder_values))
        s = int(rng.choice(sheep_values))
        o = int(rng.choice(outlier_values))
        seed = int(args.seed + 10007 * case_id + 17 * s + 31 * h + 131 * o)
        case = make_case(h, s, o, seed, args, case_id=case_id)
        env, _, _, _, _ = reset_case(case, args, max_steps=1)
        summary = ev.get_summary(env)
        groups = np.asarray(summary["partition"].get("outlier_group_centroids", np.zeros((0, 2))), dtype=np.float32).reshape((-1, 2))
        if groups.shape[0] <= 0:
            continue
        candidates = enumerate_assignments(h, groups.shape[0], int(args.max_assignment_candidates))
        scored = []
        for owners in candidates:
            stat = rollout_assignment(case, owners, args, drive, collect, role_encoder)
            scored.append((float(stat["score"]), owners, stat))
        scored.sort(key=lambda x: x[0], reverse=True)
        best_score, best_owners, best_stat = scored[0]
        second_score = float(scored[1][0]) if len(scored) > 1 else float(best_score)
        margin = float(best_score - second_score)
        if margin < float(getattr(args, "min_oracle_margin", 0.0)):
            continue
        for gi in range(groups.shape[0]):
            for hi in range(h):
                feats.append(ev.build_visibility_pair_features_from_summary(summary, hi, gi))
                labels.append(1.0 if int(best_owners[int(gi)]) == int(hi) else 0.0)
        nearest = np.argmin(
            np.linalg.norm(groups[:, None, :] - np.asarray(summary["dog_positions"], dtype=np.float32)[None, :, :], axis=2),
            axis=1,
        ).astype(np.int64)
        rec = {
            "case_id": int(case_id),
            "H": int(h),
            "S": int(s),
            "O": int(o),
            "seed": int(seed),
            "best_owners": list(map(int, best_owners)),
            "nearest_owners": nearest.astype(int).tolist(),
            "best_score": float(best_score),
            "second_score": float(second_score),
            "best_second_margin": float(margin),
            "best_stat": best_stat,
            "num_candidates": int(len(candidates)),
            "differs_from_nearest": bool(tuple(nearest.tolist()) != tuple(best_owners)),
            "candidate_assignments": [
                {
                    "owners": list(map(int, owners)),
                    "score": float(score),
                    "stat": stat,
                }
                for score, owners, stat in scored
            ],
        }
        records.append(rec)
        if partial_dir is not None and int(args.partial_save_every) > 0 and (
            (case_id + 1) % int(args.partial_save_every) == 0 or case_id + 1 >= int(args.num_states)
        ):
            _save_partial_dataset(Path(partial_dir), feats, labels, records)
        if (case_id + 1) % max(1, int(args.log_every)) == 0:
            diff = np.mean([float(r["differs_from_nearest"]) for r in records]) if records else 0.0
            print(json.dumps({"case": case_id + 1, "samples": len(feats), "differs_from_nearest_rate": diff}, ensure_ascii=False), flush=True)
    if not feats:
        raise RuntimeError("no oracle samples collected")
    return np.stack(feats, axis=0).astype(np.float32), np.asarray(labels, dtype=np.float32), records


def train_head(args: argparse.Namespace, x: np.ndarray, y: np.ndarray, out_dir: Path) -> Dict[str, Any]:
    rng = np.random.default_rng(int(args.seed) + 5)
    order = rng.permutation(x.shape[0])
    split = max(1, int(0.9 * x.shape[0]))
    train_idx, val_idx = order[:split], order[split:]
    if val_idx.shape[0] <= 0:
        val_idx = train_idx
    mean = x[train_idx].mean(axis=0).astype(np.float32)
    std = np.maximum(x[train_idx].std(axis=0).astype(np.float32), 1e-6)
    x_norm = ((x - mean.reshape(1, -1)) / std.reshape(1, -1)).astype(np.float32)
    device = torch.device(str(args.device) if str(args.device).startswith("cpu") or torch.cuda.is_available() else "cpu")
    model = ev.VisibilityAssignmentNet(in_dim=x.shape[1], hidden_dim=int(args.hidden_dim)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))
    pos = float(y[train_idx].sum())
    neg = float(train_idx.shape[0] - pos)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([neg / max(pos, 1.0)], dtype=torch.float32, device=device))
    best_acc = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    epochs_since_improve = 0
    history = []
    best_path = out_dir / "best_visibility_assignment_net.pt"
    for epoch in range(1, int(args.epochs) + 1):
        model.train()
        perm = rng.permutation(train_idx)
        losses = []
        for start in range(0, perm.shape[0], int(args.batch_size)):
            idx = perm[start : start + int(args.batch_size)]
            xb = torch.as_tensor(x_norm[idx], dtype=torch.float32, device=device)
            yb = torch.as_tensor(y[idx], dtype=torch.float32, device=device)
            loss = loss_fn(model(xb), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach().cpu().item()))
        model.eval()
        with torch.no_grad():
            xb_val = torch.as_tensor(x_norm[val_idx], dtype=torch.float32, device=device)
            yb_val = torch.as_tensor(y[val_idx], dtype=torch.float32, device=device)
            logits_t = model(xb_val)
            val_loss = float(loss_fn(logits_t, yb_val).detach().cpu().item())
            logits = logits_t.detach().cpu().numpy()
        pred = (logits >= 0.0).astype(np.float32)
        val_acc = float((pred == y[val_idx]).mean())
        row = {
            "epoch": int(epoch),
            "loss": float(np.mean(losses)),
            "val_loss": float(val_loss),
            "val_binary_acc": val_acc,
        }
        history.append(row)
        print(json.dumps(row), flush=True)
        improved = bool(val_loss < best_val_loss - float(args.early_stop_min_delta))
        if improved:
            best_val_loss = float(val_loss)
            best_epoch = int(epoch)
            epochs_since_improve = 0
        else:
            epochs_since_improve += 1
        acc_improved = bool(val_acc > best_acc)
        if acc_improved:
            best_acc = float(val_acc)
        if improved or acc_improved:
            torch.save(
                {
                    "model": model.state_dict(),
                    "in_dim": int(x.shape[1]),
                    "hidden_dim": int(args.hidden_dim),
                    "mean": mean,
                    "std": std,
                    "seed": int(args.seed),
                    "val_binary_acc": float(val_acc),
                    "val_loss": float(val_loss),
                    "best_epoch": int(epoch),
                    "teacher": "short_rollout_oracle",
                    "oracle_horizon": int(args.oracle_horizon),
                },
                best_path,
            )
        if (
            int(args.early_stop_patience) > 0
            and epoch >= int(args.min_epochs)
            and epochs_since_improve >= int(args.early_stop_patience)
        ):
            print(
                json.dumps(
                    {
                        "early_stop": True,
                        "epoch": int(epoch),
                        "best_epoch": int(best_epoch),
                        "best_val_loss": float(best_val_loss),
                        "patience": int(args.early_stop_patience),
                    }
                ),
                flush=True,
            )
            break
    (out_dir / "train_log.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    return {
        "best_val_binary_acc": float(best_acc),
        "best_val_loss": float(best_val_loss),
        "best_epoch": int(best_epoch),
        "stop_epoch": int(history[-1]["epoch"]) if history else 0,
        "converged_by_early_stop": bool(
            int(args.early_stop_patience) > 0
            and len(history) > 0
            and int(history[-1]["epoch"]) < int(args.epochs)
        ),
        "best_path": str(best_path),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=Path, default=LAB / "models" / "visibility_assignment_net_8.14_rollout_oracle_smoke")
    ap.add_argument("--num_states", type=int, default=60)
    ap.add_argument("--oracle_horizon", type=int, default=50)
    ap.add_argument("--max_assignment_candidates", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--min_epochs", type=int, default=50)
    ap.add_argument("--early_stop_patience", type=int, default=30)
    ap.add_argument("--early_stop_min_delta", type=float, default=1e-4)
    ap.add_argument("--batch_size", type=int, default=2048)
    ap.add_argument("--hidden_dim", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--p_collect_threshold", type=float, default=0.5)
    ap.add_argument("--herder_values", default="1,2,3")
    ap.add_argument("--sheep_values", default="10,20,30,40,50")
    ap.add_argument("--outlier_values", default="1,2,3")
    ap.add_argument("--lock_roles", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--min_oracle_margin", type=float, default=0.0)
    ap.add_argument("--score_outlier_weight", type=float, default=8.0)
    ap.add_argument("--score_goal_weight", type=float, default=1.0)
    ap.add_argument("--score_compact_weight", type=float, default=0.5)
    ap.add_argument("--score_success_bonus", type=float, default=25.0)
    ap.add_argument("--score_collector_step_cost", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=81451)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--drive_ckpt", default=str(DEFAULT_DRIVE))
    ap.add_argument("--collect_ckpt", default=str(DEFAULT_COLLECT))
    ap.add_argument("--real_classifier_ckpt", default=str(DEFAULT_CLS))
    ap.add_argument("--dataset_npz", type=Path, default=None, help="Train from a pre-collected oracle_dataset.npz instead of collecting.")
    ap.add_argument("--records_json", type=Path, default=None, help="Optional oracle_records.json to copy into metadata when --dataset_npz is used.")
    ap.add_argument("--collect_only", action="store_true", help="Only collect and save oracle dataset/records; skip head training.")
    ap.add_argument("--resume_partial", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--partial_save_every", type=int, default=1)
    ap.add_argument("--outlier_group_size_min", type=int, default=1)
    ap.add_argument("--outlier_group_size_max", type=int, default=5)
    ap.add_argument("--arena_scale_power", type=float, default=0.5)
    ap.add_argument("--goal_scale_power", type=float, default=0.6)
    ap.add_argument("--log_every", type=int, default=10)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ev.set_seed(int(args.seed))
    if args.dataset_npz is not None:
        pack = np.load(Path(args.dataset_npz))
        x = np.asarray(pack["x"], dtype=np.float32)
        y = np.asarray(pack["y"], dtype=np.float32)
        records = []
        if args.records_json is not None and Path(args.records_json).exists():
            records = json.loads(Path(args.records_json).read_text(encoding="utf-8"))
        np.savez_compressed(out_dir / "oracle_dataset.npz", x=x, y=y)
        if records:
            (out_dir / "oracle_records.json").write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    else:
        x, y, records = collect_oracle_dataset(args, partial_dir=out_dir)
        np.savez_compressed(out_dir / "oracle_dataset.npz", x=x, y=y)
        (out_dir / "oracle_records.json").write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    if bool(args.collect_only):
        meta = {
            "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "num_samples": int(x.shape[0]),
            "positive_rate": float(y.mean()),
            "differs_from_nearest_rate": float(np.mean([float(r["differs_from_nearest"]) for r in records])) if records else 0.0,
            "collect_only": True,
        }
        (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(meta, indent=2, ensure_ascii=False), flush=True)
        return
    train_info = train_head(args, x, y, out_dir)
    meta = {
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "num_samples": int(x.shape[0]),
        "positive_rate": float(y.mean()),
        "differs_from_nearest_rate": float(np.mean([float(r["differs_from_nearest"]) for r in records])) if records else 0.0,
        **train_info,
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(meta, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
