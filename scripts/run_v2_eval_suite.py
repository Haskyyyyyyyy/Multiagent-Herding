#!/usr/bin/env python3
"""Run the locked 2.0 evaluation suite with the old-paper outlier-group protocol."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


PKG = Path(__file__).resolve().parents[1]
RELEASE = PKG
MAPP0 = PKG
EVAL = PKG / "src" / "herding_classifier_router_eval.py"
RESULTS = PKG / "evaluation" / "results"
LOGS = PKG / "evaluation" / "logs"
MODELS = PKG / "models" / "ours"


def common(out_dir: Path, methods: str, repeats: int, seed: int) -> list[str]:
    return [
        sys.executable,
        "-u",
        str(EVAL),
        "--out_dir",
        str(out_dir),
        "--methods",
        methods,
        "--router_drive_ckpt",
        str(MODELS / "drive_skill_v2.pt"),
        "--router_collect_ckpt",
        str(MODELS / "collect_skill_v2.pt"),
        "--real_classifier_ckpt",
        str(MODELS / "real_behavior_classifier_v2.pt"),
        "--classifier_topk_role_encoder_kind",
        "real_entity",
        "--classifier_topk_real_classifier_compat_mode",
        "real_full",
        "--classifier_topk_real_classifier_latent_dim",
        "192",
        "--classifier_topk_real_classifier_outlier_visibility_mode",
        "learned_owner",
        "--classifier_topk_real_classifier_learned_visibility_ckpt",
        str(MODELS / "assignment_head_v2.pt"),
        "--classifier_topk_real_classifier_sort_visible_outliers_by_distance",
        "--classifier_topk_budget_mode",
        "independent_owner_target",
        "--classifier_topk_p_collect_threshold",
        "0.5",
        "--classifier_topk_dedup_keep",
        "nearest",
        "--classifier_topk_option_hold_steps",
        "1",
        "--classifier_topk_hold_until_complete",
        "--classifier_topk_collect_once_after_complete",
        "--classifier_topk_collect_once_min_confidence",
        "0.05",
        "--classifier_topk_collect_complete_dist",
        "1.35",
        "--classifier_topk_max_lock_steps",
        "90",
        "--classifier_topk_target_conditioned_collect",
        "--mask_drive_outlier_inputs",
        "--min_herders",
        "1",
        "--max_herders",
        "3",
        "--herder_step",
        "1",
        "--min_sheep",
        "10",
        "--max_sheep",
        "50",
        "--sheep_step",
        "10",
        "--outlier_values",
        "0,1,2,3",
        "--outlier_values_are_groups",
        "--outlier_group_size_min",
        "1",
        "--outlier_group_size_max",
        "5",
        "--repeats_per_setting",
        str(int(repeats)),
        "--max_steps",
        "1000",
        "--seed",
        str(int(seed)),
        "--arena_scale_power",
        "0.5",
        "--goal_scale_power",
        "0.6",
        "--sheep_dynamics_profile",
        "current",
        "--devices",
        "cpu",
        "--torch_threads",
        "1",
        "--parallel_methods",
        "--log_every",
        "100",
    ]


def variant_args(name: str) -> list[str]:
    if name == "full":
        return []
    if name == "classifier_random_p05_committed":
        return [
            "--classifier_topk_classifier_shuffle",
            "zero_all",
            "--classifier_topk_budget_mode",
            "independent_sample_owner_target",
        ]
    if name == "assignment_head_removed_all_visible":
        return [
            "--classifier_topk_real_classifier_outlier_visibility_mode",
            "all",
            "--classifier_topk_budget_mode",
            "independent_raw_target",
        ]
    if name == "classifier_only_no_target_head":
        return [
            "--classifier_topk_real_classifier_outlier_visibility_mode",
            "all",
            "--classifier_topk_budget_mode",
            "independent_raw",
            "--no-classifier_topk_target_conditioned_collect",
        ]
    raise ValueError(name)


def run_command(name: str, command: list[str], *, force: bool) -> None:
    out_dir = Path(command[command.index("--out_dir") + 1])
    result = out_dir / "episode_results.csv"
    log = LOGS / f"{name}.log"
    out_dir.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    if result.exists() and not force:
        print(f"[reuse] {name}: {result}", flush=True)
        return
    env = os.environ.copy()
    env.update(
        {
            "MPLCONFIGDIR": "/tmp/mplconfig_herding_v2",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
        }
    )
    print(f"[start] {name}", flush=True)
    print(" ".join(command), flush=True)
    with log.open("w", encoding="utf-8") as stream:
        status = subprocess.call(command, cwd=MAPP0, env=env, stdout=stream, stderr=subprocess.STDOUT)
    if status != 0:
        raise RuntimeError(f"{name} failed with status {status}; see {log}")
    print(f"[done] {name}: {result}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=["main", "ablations", "all"], default="all")
    parser.add_argument(
        "--ablation_variants",
        type=str,
        default="full,classifier_random_p05_committed,assignment_head_removed_all_visible,classifier_only_no_target_head",
        help="Comma-separated ablation variant names used when --suite includes ablations.",
    )
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument("--seed", type=int, default=99150)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)

    manifest: list[dict[str, object]] = []
    if args.suite in {"main", "all"}:
        out_dir = RESULTS / "main_ours_outmost_r50_groups_seed99150"
        command = common(out_dir, "classifier_topk,outmost", args.repeats, args.seed)
        run_command("main_ours_outmost_r50_groups_seed99150", command, force=args.force)
        manifest.append({"name": "main", "out_dir": str(out_dir), "command": command})

    if args.suite in {"ablations", "all"}:
        for variant in [x.strip() for x in str(args.ablation_variants).split(",") if x.strip()]:
            out_dir = RESULTS / f"ablation_{variant}_r50_groups_seed99150"
            command = common(out_dir, "classifier_topk", args.repeats, args.seed) + variant_args(variant)
            run_command(f"ablation_{variant}_r50_groups_seed99150", command, force=args.force)
            manifest.append({"name": variant, "out_dir": str(out_dir), "command": command})

    (PKG / "evaluation" / "v2_eval_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
