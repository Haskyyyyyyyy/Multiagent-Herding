#!/usr/bin/env python3
"""Run matched r50 robustness experiments for all five paper methods."""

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
RESULTS = OUT / "results" / "robustness_r50"
EVAL = LAB / "herding_classifier_router_eval.py"
MODEL = LAB / "successful design" / "dynamic_role_owner_target_accept_8.21" / "models"
STATIC = (
    LAB
    / "experiments"
    / "paper_final_8.21"
    / "probes"
    / "owner_target_static_full_r50"
    / "results"
    / "all_roah_refskills_episode_results.csv"
)
HPG_SELECTOR = (
    LAB
    / "models"
    / "hpg_selector_covone_8.04-2-envreward-hold20-evalscale"
    / "checkpoint_step1603379.pt"
)

PROFILES = ["current", "mild_jitter", "pressure_sensitive", "jitter_pressure"]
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


def prepare_cases() -> Path:
    source = pd.read_csv(STATIC)
    if "variant" in source.columns:
        source = source.loc[source["variant"].eq("full")].copy()
    cases = source.loc[
        source["num_sheep"].isin([20, 50]) & source["num_outliers"].isin([0, 1])
    ].copy()
    keys = ["num_herders", "num_sheep", "num_outliers", "repeat_idx", "episode_seed"]
    cases = cases[keys].drop_duplicates().sort_values(keys).reset_index(drop=True)
    counts = cases.groupby(["num_herders", "num_sheep", "num_outliers"]).size()
    if len(cases) != 600 or len(counts) != 12 or counts.min() != 50 or counts.max() != 50:
        raise RuntimeError(
            f"Expected 12 representative conditions x 50 episodes; got {len(cases)} rows "
            f"with counts {counts.min()}--{counts.max()}"
        )
    path = OUT / "metadata" / "cases_robustness_representative_r50.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(",".join(case_token(row) for _, row in cases.iterrows()), encoding="utf-8")
    return path


def common_command(out_dir: Path, cases: Path) -> list[str]:
    return [
        sys.executable,
        "-u",
        str(EVAL),
        "--out_dir",
        str(out_dir),
        "--methods",
        "classifier_topk,hpg,outmost,mixed,strombom",
        "--parallel_methods",
        "--case_specs_file",
        str(cases),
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
        "--hpg_selector_ckpt",
        str(HPG_SELECTOR),
        "--hpg_target_hold_steps",
        "20",
        "--devices",
        "cpu,cpu,cpu,cpu,cpu",
        "--torch_threads",
        "1",
        "--seed",
        "99150",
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


def jobs(cases: Path) -> list[tuple[str, list[str], Path]]:
    result: list[tuple[str, list[str], Path]] = []
    for profile in PROFILES:
        out_dir = RESULTS / "dynamics_profiles" / profile
        command = common_command(out_dir, cases) + ["--sheep_dynamics_profile", profile]
        result.append((f"profile_{profile}", command, out_dir))
    for name, override in PERTURBATIONS.items():
        out_dir = RESULTS / "parameter_perturbations" / name
        command = common_command(out_dir, cases) + [
            "--sheep_dynamics_profile",
            "current",
            "--sheep_dynamics_overrides",
            override,
        ]
        result.append((f"perturb_{name}", command, out_dir))
    return result


def run_job(job: tuple[str, list[str], Path], force: bool) -> dict[str, object]:
    name, command, out_dir = job
    result = out_dir / "episode_results.csv"
    log = OUT / "logs" / "robustness_r50" / f"{name}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    if result.exists() and not force:
        return {"name": name, "status": "reused", "returncode": 0, "result": str(result)}
    env = os.environ.copy()
    env.update(
        {
            "MPLCONFIGDIR": "/tmp/mplconfig_herding_822_r50",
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    cases = prepare_cases()
    task_list = jobs(cases)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        records = list(pool.map(lambda item: run_job(item, args.force), task_list))
    manifest = OUT / "metadata" / "robustness_r50_run_manifest.json"
    manifest.write_text(json.dumps(records, indent=2), encoding="utf-8")
    failed = [record for record in records if int(record["returncode"]) != 0]
    if failed:
        print(json.dumps(failed, indent=2))
        raise SystemExit(1)
    print(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
