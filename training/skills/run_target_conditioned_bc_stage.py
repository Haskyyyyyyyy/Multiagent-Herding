#!/usr/bin/env python3
"""Retrain target-conditioned real-trajectory BC skill actors into this release.

This keeps the imitation stage aligned with the earlier real-data approach, but
uses hindsight task conditioning for Drive:

- Drive target in real trajectories = future main-flock displacement direction,
  short-horizon endpoint, or behavior-window endpoint.
- Collect target in real trajectories = recovery toward the main-flock core or
  a simulator-matched point behind the outlier relative to the core.

The output checkpoints are only PPO initializers.  The subsequent PPO stage is
expected to run without reference-residual / geometric-reference flags.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import types
from pathlib import Path
from typing import Any


RELEASE = Path(__file__).resolve().parents[2]
DEFAULT_TARGET_BC = (
    Path("/home/im3group/yuhuan/Farming/collective-responses-of-flocking-sheep-to-herding-dog-main")
    / "real_imitation_skills"
    / "target_conditioned_imitation.py"
)
DEFAULT_OUT = RELEASE / "training" / "skills" / "output" / "no_ref_bc_ppo_20260826" / "target_bc"


def load_release_actor():
    release_src = RELEASE / "src" / "herding_marl_sb3_skill.py"
    spec = importlib.util.spec_from_file_location("release_herding_marl_sb3_skill_for_bc", release_src)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import release skill module: {release_src}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.BranchedActor


def patch_window_endpoint_source(source: str) -> str:
    old_sample = """@dataclass(frozen=True)
class Sample:
    dataset: str
    trial_id: str
    behavior: str
    t: int
    split: str
"""
    new_sample = """@dataclass(frozen=True)
class Sample:
    dataset: str
    trial_id: str
    behavior: str
    t: int
    split: str
    target_t: int = -1
"""
    if old_sample not in source:
        raise RuntimeError("Cannot patch Sample dataclass for window_endpoint; source snippet not found.")
    source = source.replace(old_sample, new_sample)

    old_candidate = """            candidates.append({"dataset": w.dataset, "trial_id": w.trial_id, "behavior": w.behavior, "t": int(t)})
"""
    new_candidate = """            target_t = min(max(int(w.end_idx) - 1, int(t) + future_lag), len(trial.time_s) - 1)
            candidates.append({"dataset": w.dataset, "trial_id": w.trial_id, "behavior": w.behavior, "t": int(t), "target_t": int(target_t)})
"""
    if old_candidate not in source:
        raise RuntimeError("Cannot patch prepare() target_t for window_endpoint; source snippet not found.")
    source = source.replace(old_candidate, new_candidate)
    return source


def patch_drive_target_source(source: str, drive_condition: str) -> str:
    if drive_condition == "direction":
        return source
    old = """        if item.behavior == "drive":
            future_core = np.asarray(self.summaries[key][item.t + future_lag]["core"]["center"], dtype=np.float32)
            task_dir = unit(mat @ unit(future_core - core_c))
            distance = float(rng.uniform(4.0, 7.0)) if augment else 5.5
            desired = core_mean + task_dir * distance
        else:
"""
    if drive_condition == "endpoint":
        new = """        if item.behavior == "drive":
            future_core = np.asarray(self.summaries[key][item.t + future_lag]["core"]["center"], dtype=np.float32)
            desired = tx(future_core[None, :])[0]
        else:
"""
    elif drive_condition == "window_endpoint":
        source = patch_window_endpoint_source(source)
        new = """        if item.behavior == "drive":
            target_t = int(getattr(item, "target_t", -1))
            if target_t < 0:
                target_t = item.t + future_lag
            target_t = max(0, min(target_t, len(self.summaries[key]) - 1))
            future_core = np.asarray(self.summaries[key][target_t]["core"]["center"], dtype=np.float32)
            if not np.all(np.isfinite(future_core)):
                future_core = np.asarray(self.summaries[key][item.t + future_lag]["core"]["center"], dtype=np.float32)
            desired = tx(future_core[None, :])[0]
        else:
"""
    else:
        raise ValueError(f"Unsupported drive_condition: {drive_condition}")
    if old not in source:
        raise RuntimeError(f"Cannot patch {drive_condition} Drive condition; source snippet not found.")
    return source.replace(old, new)


def patch_action_horizon_source(source: str) -> str:
    source = source.replace(
        "action_lag = max(1, int(round(0.35 / trial.dt)))",
        "action_lag = max(1, int(round(float(ACTION_HORIZON_S) / trial.dt)))",
    )
    if "ACTION_HORIZON_S" not in source:
        anchor = "SEED = 20260814\n"
        if anchor not in source:
            raise RuntimeError("Cannot inject ACTION_HORIZON_S; source anchor not found.")
        source = source.replace(anchor, anchor + "ACTION_HORIZON_S = 0.35\n")
    return source


def patch_drive_action_label_source(source: str, drive_action_label: str) -> str:
    if drive_action_label == "real":
        return source
    anchor = "ACTION_HORIZON_S = 0.35\n"
    if anchor not in source:
        source = patch_action_horizon_source(source)
    if "DRIVE_ACTION_LABEL_MODE" not in source:
        source = source.replace(
            anchor,
            anchor + "DRIVE_ACTION_LABEL_MODE = 'real'\nDRIVE_REFERENCE_BLEND = 0.5\n",
        )
    old = """        target_point = np.clip(dog_t + unit(mat @ action_dir) * 4.5, 0.25, ARENA - 0.25)
        action = (2 * target_point / ARENA - 1).astype(np.float32)
        return obs, action, dog_t
"""
    new = """        target_point = np.clip(dog_t + unit(mat @ action_dir) * 4.5, 0.25, ARENA - 0.25)
        action = (2 * target_point / ARENA - 1).astype(np.float32)
        if item.behavior == "drive" and str(DRIVE_ACTION_LABEL_MODE) != "real":
            # Simulator action is a desired point.  This target-side setpoint is
            # computed from the same hindsight target supplied in obs['cage'];
            # it is used only as an initialization label, not as a deployment rule.
            task_vec = np.asarray(obs["cage"], dtype=np.float32)
            task_dir = unit(task_vec)
            if float(np.linalg.norm(task_dir)) <= EPS:
                task_dir = unit(mat @ unit(future_core - core_c))
            pressure = 1.35 * max(float(radii.max()) if radii.size else 0.25, 0.25) + 1.25
            ref_point = np.clip(core_mean - task_dir * pressure, 0.25, ARENA - 0.25)
            ref_action = (2 * ref_point / ARENA - 1).astype(np.float32)
            if str(DRIVE_ACTION_LABEL_MODE) == "task_reference":
                action = ref_action
            elif str(DRIVE_ACTION_LABEL_MODE) == "blend_reference":
                blend = float(np.clip(DRIVE_REFERENCE_BLEND, 0.0, 1.0))
                action = np.clip((1.0 - blend) * action + blend * ref_action, -1.0, 1.0).astype(np.float32)
        return obs, action, dog_t
"""
    if old not in source:
        raise RuntimeError("Cannot patch Drive action label; source snippet not found.")
    return source.replace(old, new)


def patch_collect_target_source(source: str, collect_condition: str) -> str:
    if collect_condition == "core":
        return source
    old = """        else:
            # The recovery task target is the main flock, independent of its eventual destination.
            desired = core_mean
"""
    if collect_condition == "outlier_behind":
        new = """        else:
            # Match simulator collect_target_cage_obs: target a point behind the
            # visible outlier group, measured away from the main-flock core.
            group_points = []
            for comp in summary["outliers"][:2]:
                pos = tx(np.asarray(comp["center"], dtype=np.float32)[None, :])[0]
                if np.all(np.isfinite(pos)):
                    group_points.append(pos)
            if group_points:
                groups_arr = np.stack(group_points, axis=0).astype(np.float32)
                out = groups_arr[int(np.argmax(np.linalg.norm(groups_arr - core_mean[None, :], axis=1)))]
                desired = out + unit(out - core_mean) * 1.35
                desired = np.clip(desired, 0.25, ARENA - 0.25)
            else:
                desired = core_mean
"""
    else:
        raise ValueError(f"Unsupported collect_condition: {collect_condition}")
    if old not in source:
        raise RuntimeError(f"Cannot patch {collect_condition} Collect condition; source snippet not found.")
    return source.replace(old, new)


def load_target_bc_module(
    path: Path,
    drive_condition: str,
    collect_condition: str,
    action_s: float,
    drive_action_label: str,
    drive_reference_blend: float,
):
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-codex-herding")
    needs_source_patch = (
        drive_condition in {"endpoint", "window_endpoint"}
        or collect_condition != "core"
        or abs(float(action_s) - 0.35) > 1e-9
        or drive_action_label != "real"
    )
    if needs_source_patch:
        source = path.read_text(encoding="utf-8")
        source = patch_action_horizon_source(source)
        source = patch_drive_target_source(source, drive_condition)
        source = patch_collect_target_source(source, collect_condition)
        source = patch_drive_action_label_source(source, drive_action_label)
        module = types.ModuleType(f"target_conditioned_imitation_external_{drive_condition}_{collect_condition}_{drive_action_label}")
        module.__file__ = str(path)
        sys.modules[module.__name__] = module
        exec(compile(source, str(path), "exec"), module.__dict__)
        module.ACTION_HORIZON_S = float(action_s)
        module.DRIVE_ACTION_LABEL_MODE = str(drive_action_label)
        module.DRIVE_REFERENCE_BLEND = float(drive_reference_blend)
        return module

    spec = importlib.util.spec_from_file_location("target_conditioned_imitation_external", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import target-conditioned BC module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def patch_output_paths(module: Any, out_dir: Path) -> None:
    module.OUT = out_dir
    module.DATA = out_dir / "data"
    module.MODELS = out_dir / "models"
    module.EVAL = out_dir / "evaluation"


def patch_release_model_class(module: Any) -> None:
    module.BranchedActor = load_release_actor()


def maybe_plot(module: Any, behaviors: tuple[str, ...]) -> None:
    if not hasattr(module, "plot"):
        if hasattr(module, "plot_training"):
            module.plot_training()
        return
    if tuple(behaviors) == ("drive", "collect"):
        module.plot()
        return
    # External plot() expects both behavior CSVs.  For one-skill BC runs, skip it
    # and keep the per-epoch CSV as the authoritative training curve.
    return


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target_bc_script", type=Path, default=DEFAULT_TARGET_BC)
    parser.add_argument("--out_dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--samples_per_window", type=int, default=12)
    parser.add_argument("--future_s", type=float, default=2.0)
    parser.add_argument("--action_s", type=float, default=0.35)
    parser.add_argument("--drive_condition", choices=("direction", "endpoint", "window_endpoint"), default="direction")
    parser.add_argument("--drive_action_label", choices=("real", "task_reference", "blend_reference"), default="real")
    parser.add_argument("--drive_reference_blend", type=float, default=0.5)
    parser.add_argument("--collect_condition", choices=("core", "outlier_behind"), default="core")
    parser.add_argument("--external_actor", action="store_true", help="Keep the external BC script's actor class instead of the release skill actor.")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch", type=int, default=384)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--behavior", choices=("drive", "collect", "both"), default="both")
    args = parser.parse_args()

    module = load_target_bc_module(
        args.target_bc_script,
        args.drive_condition,
        args.collect_condition,
        args.action_s,
        args.drive_action_label,
        args.drive_reference_blend,
    )
    patch_output_paths(module, args.out_dir)
    if not bool(args.external_actor):
        patch_release_model_class(module)
    module.set_seed(module.SEED)
    module.mkdirs()

    records = module.prepare(samples_per_window=args.samples_per_window, future_s=args.future_s)
    behaviors = ("drive", "collect") if args.behavior == "both" else (args.behavior,)
    summary: list[dict[str, Any]] = []
    for behavior in behaviors:
        summary.append(module.train_skill(behavior, epochs=args.epochs, batch_size=args.batch, lr=args.lr))
    maybe_plot(module, behaviors)

    drive_condition_desc = {
        "direction": "hindsight future main-flock displacement direction",
        "endpoint": "hindsight short-horizon main-flock endpoint",
        "window_endpoint": "hindsight behavior-window main-flock endpoint",
    }[args.drive_condition]

    manifest = {
        "stage": "target_conditioned_real_behavior_cloning_initialization",
        "source_script": str(args.target_bc_script),
        "output_dir": str(args.out_dir),
        "samples_per_window": int(args.samples_per_window),
        "future_s": float(args.future_s),
        "action_s": float(args.action_s),
        "drive_condition_mode": args.drive_condition,
        "drive_action_label": args.drive_action_label,
        "drive_reference_blend": float(args.drive_reference_blend),
        "collect_condition_mode": args.collect_condition,
        "epochs": int(args.epochs),
        "batch": int(args.batch),
        "lr": float(args.lr),
        "actor_class": "external_bc_script" if args.external_actor else "release.herding_marl_sb3_skill.BranchedActor",
        "records": int(len(records)),
        "summary": summary,
        "drive_condition": drive_condition_desc,
        "collect_condition": (
            "simulator-matched outlier-behind recovery target"
            if args.collect_condition == "outlier_behind"
            else "main-flock core recovery target"
        ),
        "next_stage": "PPO in the release simulator with no reference-residual flags and pure task environment reward.",
    }
    (args.out_dir / "target_bc_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
