#!/usr/bin/env python3
"""Run closed-loop paper experiments for the accepted 8.21 assignment head."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd


LAB = Path(__file__).resolve().parents[3]
ROOT = LAB.parent
OUT = LAB / "experiments" / "paper_final_new_head_8.22"
EVAL = LAB / "herding_classifier_router_eval.py"
MODEL = LAB / "successful design" / "dynamic_role_owner_target_accept_8.21" / "models"
OLD_PERTURB = LAB / "experiments" / "paper_todo_8.05" / "results"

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


def case_token(row: pd.Series) -> str:
    return "-".join(
        str(int(row[name]))
        for name in ["num_herders", "num_sheep", "num_outliers", "repeat_idx", "episode_seed"]
    )


def write_case_file(path: Path, frame: pd.DataFrame) -> Path:
    keys = ["num_herders", "num_sheep", "num_outliers", "repeat_idx", "episode_seed"]
    cases = frame[keys].drop_duplicates().sort_values(keys).reset_index(drop=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(",".join(case_token(row) for _, row in cases.iterrows()), encoding="utf-8")
    return path


def prepare_cases() -> dict[str, Path]:
    source = pd.read_csv(OLD_PERTURB / "dynamics_profiles" / "current" / "episode_results.csv")
    representative = source.loc[
        source["method"].eq("outmost_push_rule")
        & source["num_sheep"].isin([20, 50])
        & source["num_outliers"].isin([0, 1])
    ].copy()
    if len(representative) != 240:
        raise RuntimeError(f"Expected 240 representative cases, found {len(representative)}")
    result = {
        "representative": write_case_file(OUT / "metadata" / "cases_representative_r20.txt", representative)
    }

    for offset in [0, 1_000_000, 2_000_000]:
        seeded = representative.copy()
        seeded["episode_seed"] = seeded["episode_seed"].astype(int) + offset
        result[f"seed_{offset}"] = write_case_file(
            OUT / "metadata" / f"cases_seed_offset_{offset}.txt", seeded
        )

    scale_source = pd.read_csv(OLD_PERTURB / "scale_extrapolation_s60_80_100" / "episode_results.csv")
    scale_source = scale_source.loc[scale_source["method"].eq("outmost_push_rule")].copy()
    for herders in [1, 2, 3]:
        part = scale_source.loc[scale_source["num_herders"].eq(herders)]
        if len(part) != 240:
            raise RuntimeError(f"Expected 240 scale cases for H={herders}, found {len(part)}")
        result[f"scale_H{herders}"] = write_case_file(
            OUT / "metadata" / f"cases_scale_H{herders}_r20.txt", part
        )
    return result


def common_command(out_dir: Path, case_file: Path, *, seed: int = 99150) -> list[str]:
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
        str(MODEL / "drive_ck11370.pt"),
        "--router_collect_ckpt",
        str(MODEL / "checkpoint_960.pt"),
        "--real_classifier_ckpt",
        str(MODEL / "real_classifier.pt"),
        "--classifier_topk_role_encoder_kind",
        "real_entity",
        "--classifier_topk_real_classifier_compat_mode",
        "real_full",
        "--classifier_topk_real_classifier_latent_dim",
        "192",
        "--classifier_topk_real_classifier_outlier_visibility_mode",
        "learned_owner",
        "--classifier_topk_real_classifier_learned_visibility_ckpt",
        str(MODEL / "best_visibility_assignment_net.pt"),
        "--classifier_topk_budget_mode",
        "independent_owner_target",
        "--classifier_topk_p_collect_threshold",
        "0.5",
        "--classifier_topk_dedup_keep",
        "nearest",
        "--classifier_topk_option_hold_steps",
        "1",
        "--classifier_topk_hold_until_complete",
        "--no-classifier_topk_collect_once_after_complete",
        "--classifier_topk_collect_complete_dist",
        "1.35",
        "--classifier_topk_max_lock_steps",
        "200",
        "--classifier_topk_target_conditioned_collect",
        "--devices",
        "cpu",
        "--torch_threads",
        "1",
        "--seed",
        str(seed),
        "--outlier_values_are_groups",
        "--outlier_group_size_min",
        "1",
        "--outlier_group_size_max",
        "5",
        "--arena_scale_power",
        "0.5",
        "--goal_scale_power",
        "0.6",
        "--max_steps",
        "1000",
        "--log_every",
        "100",
    ]


def build_jobs(cases: dict[str, Path]) -> list[tuple[str, list[str], Path]]:
    jobs: list[tuple[str, list[str], Path]] = []
    for profile in PROFILE_NAMES:
        name = f"profile_{profile}"
        out_dir = OUT / "results" / "dynamics_profiles" / profile
        command = common_command(out_dir, cases["representative"]) + ["--sheep_dynamics_profile", profile]
        jobs.append((name, command, out_dir))
    for name, override in PERTURBATIONS.items():
        out_dir = OUT / "results" / "parameter_perturbations" / name
        command = common_command(out_dir, cases["representative"]) + [
            "--sheep_dynamics_profile",
            "current",
            "--sheep_dynamics_overrides",
            override,
        ]
        jobs.append((f"perturb_{name}", command, out_dir))
    for offset in [0, 1_000_000, 2_000_000]:
        name = f"seed_offset_{offset}"
        out_dir = OUT / "results" / "seed_stability" / name
        jobs.append((name, common_command(out_dir, cases[f"seed_{offset}"], seed=99150 + offset), out_dir))
    for herders in [1, 2, 3]:
        name = f"scale_H{herders}"
        out_dir = OUT / "results" / "scale_extrapolation" / name
        jobs.append((name, common_command(out_dir, cases[name]), out_dir))
    return jobs


def run_job(job: tuple[str, list[str], Path], *, force: bool) -> dict[str, object]:
    name, command, out_dir = job
    result = out_dir / "episode_results.csv"
    log = OUT / "logs" / f"{name}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    if result.exists() and not force:
        return {"name": name, "status": "reused", "returncode": 0, "result": str(result), "log": str(log)}
    env = os.environ.copy()
    env.update(
        {
            "MPLCONFIGDIR": "/tmp/mplconfig_herding_822",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
        }
    )
    with log.open("w", encoding="utf-8") as stream:
        completed = subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
    return {
        "name": name,
        "status": "completed" if completed.returncode == 0 else "failed",
        "returncode": int(completed.returncode),
        "result": str(result),
        "log": str(log),
        "command": command,
    }


def merge_scale() -> None:
    parts = [
        pd.read_csv(OUT / "results" / "scale_extrapolation" / f"scale_H{h}" / "episode_results.csv")
        for h in [1, 2, 3]
    ]
    merged = pd.concat(parts, ignore_index=True)
    if len(merged) != 720:
        raise RuntimeError(f"Expected 720 merged scale episodes, found {len(merged)}")
    merged.to_csv(OUT / "results" / "scale_extrapolation" / "episode_results.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=18)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    for folder in ["data", "figures", "logs", "metadata", "results", "scripts"]:
        (OUT / folder).mkdir(parents=True, exist_ok=True)
    cases = prepare_cases()
    jobs = build_jobs(cases)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as pool:
        results = list(pool.map(lambda job: run_job(job, force=args.force), jobs))
    (OUT / "metadata" / "closed_loop_run_manifest.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    failed = [result for result in results if int(result["returncode"]) != 0]
    if failed:
        print(json.dumps(failed, indent=2))
        raise SystemExit(1)
    merge_scale()
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
