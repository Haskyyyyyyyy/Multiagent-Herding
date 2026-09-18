#!/usr/bin/env python3
"""Run additional v2 paper experiments on the legacy matched case files."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd


PKG = Path(__file__).resolve().parents[1]
RELEASE = PKG
LAB = PKG
MAPP0 = PKG
EVAL = PKG / "src" / "herding_classifier_router_eval.py"
LEGACY_META = PKG / "evaluation" / "case_specs"
RESULTS = PKG / "evaluation" / "results"
LOGS = PKG / "evaluation" / "logs"
MODELS = PKG / "models" / "ours"

PROFILE_NAMES = ["current", "mild_jitter", "pressure_sensitive", "jitter_pressure"]
PERTURBATIONS = {
    "alert_minus20": "flock_alert_dist=3.28",
    "alert_plus20": "flock_alert_dist=4.92",
    "cohesion_minus20": "flock_cohesion_strength=0.40",
    "cohesion_plus20": "flock_cohesion_strength=0.60",
    "noise_minus20": "flock_noise_strength_threat=0.0192",
    "noise_plus20": "flock_noise_strength_threat=0.0288",
    "speed_minus20": "flock_flee_max_speed=0.104",
    "speed_plus20": "flock_flee_max_speed=0.156",
}
ROBUSTNESS_EXTRA = {
    "current": "",
    "mild_jitter": "",
    "pressure_sensitive": "",
    "jitter_pressure": "",
    **PERTURBATIONS,
}


def common(out_dir: Path, case_file: Path, *, seed: int = 99150) -> list[str]:
    return [
        sys.executable,
        "-u",
        str(EVAL),
        "--out_dir",
        str(out_dir),
        "--methods",
        "classifier_topk",
        "--case_specs_file",
        str(case_file),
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
        "--outlier_values_are_groups",
        "--outlier_group_size_min",
        "1",
        "--outlier_group_size_max",
        "5",
        "--max_steps",
        "1000",
        "--seed",
        str(seed),
        "--arena_scale_power",
        "0.5",
        "--goal_scale_power",
        "0.6",
        "--devices",
        "cpu",
        "--torch_threads",
        "1",
        "--log_every",
        "100",
    ]


def build_jobs(suite: str) -> list[tuple[str, list[str], Path]]:
    jobs: list[tuple[str, list[str], Path]] = []
    rep = LEGACY_META / "cases_representative_r20.txt"
    robust = LEGACY_META / "cases_robustness_representative_r50.txt"
    if suite in {"dynamics", "all"}:
        for profile in PROFILE_NAMES:
            out_dir = RESULTS / "dynamics_profiles" / profile
            jobs.append((f"dynamics_{profile}", common(out_dir, rep) + ["--sheep_dynamics_profile", profile], out_dir))
    if suite in {"parameter", "all"}:
        for name, overrides in PERTURBATIONS.items():
            out_dir = RESULTS / "parameter_perturbations" / name
            jobs.append(
                (
                    f"parameter_{name}",
                    common(out_dir, rep) + ["--sheep_dynamics_profile", "current", "--sheep_dynamics_overrides", overrides],
                    out_dir,
                )
            )
    if suite in {"seed", "all"}:
        for offset in [0, 1_000_000, 2_000_000]:
            case_file = LEGACY_META / f"cases_seed_offset_{offset}.txt"
            out_dir = RESULTS / "seed_stability" / f"seed_offset_{offset}"
            jobs.append((f"seed_offset_{offset}", common(out_dir, case_file, seed=99150 + offset), out_dir))
    if suite in {"scale", "all"}:
        for herders in [1, 2, 3]:
            case_file = LEGACY_META / f"cases_scale_H{herders}_r20.txt"
            out_dir = RESULTS / "scale_extrapolation" / f"scale_H{herders}"
            jobs.append((f"scale_H{herders}", common(out_dir, case_file), out_dir))
    if suite in {"robustness", "all"}:
        for name, overrides in ROBUSTNESS_EXTRA.items():
            out_dir = RESULTS / "robustness_r50" / name
            cmd = common(out_dir, robust)
            if name in PROFILE_NAMES:
                cmd += ["--sheep_dynamics_profile", name]
            else:
                cmd += ["--sheep_dynamics_profile", "current", "--sheep_dynamics_overrides", overrides]
            jobs.append((f"robustness_{name}", cmd, out_dir))
    return jobs


def run_job(job: tuple[str, list[str], Path], *, force: bool) -> dict[str, object]:
    name, command, out_dir = job
    out_dir.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    result = out_dir / "episode_results.csv"
    log = LOGS / f"{name}.log"
    if result.exists() and not force:
        return {"name": name, "status": "reused", "returncode": 0, "result": str(result), "log": str(log)}
    env = os.environ.copy()
    env.update(
        {
            "MPLCONFIGDIR": "/tmp/mplconfig_herding_v2_extra",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
        }
    )
    with log.open("w", encoding="utf-8") as stream:
        status = subprocess.call(command, cwd=MAPP0, env=env, stdout=stream, stderr=subprocess.STDOUT)
    return {"name": name, "status": "done" if status == 0 else "failed", "returncode": int(status), "result": str(result), "log": str(log)}


def merge_scale() -> None:
    files = [RESULTS / "scale_extrapolation" / f"scale_H{h}" / "episode_results.csv" for h in [1, 2, 3]]
    if all(p.exists() for p in files):
        merged = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
        (RESULTS / "scale_extrapolation").mkdir(parents=True, exist_ok=True)
        merged.to_csv(RESULTS / "scale_extrapolation" / "episode_results.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=["dynamics", "parameter", "seed", "scale", "robustness", "all"], default="all")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    jobs = build_jobs(args.suite)
    if not jobs:
        raise SystemExit("no jobs")
    LOGS.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as pool:
        results = list(pool.map(lambda j: run_job(j, force=args.force), jobs))
    if args.suite in {"scale", "all"}:
        merge_scale()
    out = PKG / "evaluation" / f"v2_additional_{args.suite}_manifest.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    failed = [r for r in results if int(r["returncode"]) != 0]
    if failed:
        print(json.dumps(failed, indent=2), flush=True)
        raise SystemExit(1)
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
