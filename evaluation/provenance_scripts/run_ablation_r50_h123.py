#!/usr/bin/env python3
"""Matched r50 Classifier and assignment-head ablations for H=1,2,3."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd


LAB = Path(__file__).resolve().parents[3]
ROOT = LAB.parent
OUT = LAB / "experiments" / "paper_final_new_head_8.22"
EVAL = LAB / "herding_classifier_router_eval.py"
MODEL = LAB / "successful design" / "dynamic_role_owner_target_accept_8.21" / "models"
SOURCE_CASES = LAB / "successful design" / "case_specs" / "fullgrid_r50_seed99150"
HERDERS = (1, 2, 3)
VARIANTS = ("full", "classifier_random", "classifier_roleonly", "head_all_visible", "head_removed")


def make_cases(out_root: Path, repeats: int) -> dict[int, Path]:
    case_root = out_root / "case_specs"
    case_root.mkdir(parents=True, exist_ok=True)
    result: dict[int, Path] = {}
    for herders in HERDERS:
        source = SOURCE_CASES / f"fullgrid_r50_seed99150_H{herders}_comma.txt"
        selected: list[str] = []
        for token in source.read_text(encoding="utf-8").split(","):
            fields = token.strip().split("-")
            if len(fields) >= 4 and int(fields[2]) == 0 and int(fields[3]) < repeats:
                selected.append(token.strip())
        expected = 5 * repeats
        if len(selected) != expected:
            raise RuntimeError(f"H{herders}: expected {expected} O=0 cases, found {len(selected)}")
        target = case_root / f"dynamic_H{herders}.txt"
        target.write_text(",".join(selected), encoding="utf-8")
        result[herders] = target
    return result


def base_command(args: argparse.Namespace, case_file: Path, out_dir: Path) -> list[str]:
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
        "--classifier_topk_budget_mode",
        "independent_owner_target",
        "--classifier_topk_p_collect_threshold",
        "0.5",
        "--classifier_topk_option_hold_steps",
        "1",
        "--classifier_topk_hold_until_complete",
        "--no-classifier_topk_collect_once_after_complete",
        "--classifier_topk_collect_complete_dist",
        "1.35",
        "--classifier_topk_max_lock_steps",
        "200",
        "--classifier_topk_target_conditioned_collect",
        "--classifier_topk_real_classifier_outlier_visibility_mode",
        "learned_owner",
        "--classifier_topk_real_classifier_learned_visibility_ckpt",
        str(MODEL / "best_visibility_assignment_net.pt"),
        "--devices",
        "cpu",
        "--torch_threads",
        "1",
        "--seed",
        "99150",
        "--outlier_values_are_groups",
        "--arena_scale_power",
        "0.5",
        "--goal_scale_power",
        "0.6",
        "--max_steps",
        str(args.max_steps),
        "--dynamic_split_step",
        str(args.event_step),
        "--dynamic_split_groups",
        str(args.groups),
        "--dynamic_split_group_size",
        str(args.group_size),
        "--dynamic_split_distance",
        str(args.distance),
        "--log_every",
        "50",
    ]


def variant_args(name: str, probability: float, event_step: int) -> list[str]:
    if name == "full":
        return []
    if name == "head_all_visible":
        return ["--classifier_topk_real_classifier_outlier_visibility_mode", "all"]
    if name == "head_removed":
        return [
            "--classifier_topk_real_classifier_outlier_visibility_mode",
            "all",
            "--classifier_topk_budget_mode",
            "independent_raw",
        ]
    if name == "classifier_random":
        probability = min(max(float(probability), 1e-5), 1.0 - 1e-5)
        return [
            "--classifier_topk_classifier_shuffle",
            "zero_all",
            "--classifier_topk_classifier_shuffle_start_step",
            str(event_step),
            "--classifier_topk_p_collect_bias",
            f"{math.log(probability / (1.0 - probability)):.8f}",
            "--classifier_topk_budget_mode",
            "independent_sample_owner_target",
        ]
    if name == "classifier_roleonly":
        return [
            "--classifier_topk_role_encoder_kind",
            "none",
            "--classifier_topk_no_classifier_p_collect",
            "0.5",
            "--classifier_topk_budget_mode",
            "independent_sample",
        ]
    raise ValueError(name)


def run_variant(
    args: argparse.Namespace,
    cases: dict[int, Path],
    name: str,
    probability_by_h: dict[int, float],
) -> pd.DataFrame:
    processes: dict[int, tuple[subprocess.Popen, object, Path]] = {}
    for herders in HERDERS:
        out_dir = args.out_root / name / f"H{herders}"
        out_dir.mkdir(parents=True, exist_ok=True)
        result = out_dir / "episode_results.csv"
        if result.exists() and not args.force:
            continue
        log = args.out_root / name / f"H{herders}.log"
        command = base_command(args, cases[herders], out_dir) + variant_args(
            name, probability_by_h.get(herders, 0.5), args.event_step
        )
        env = os.environ.copy()
        env.update(
            {
                "MPLCONFIGDIR": "/tmp/mplconfig_herding_822_ablation",
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
            }
        )
        handle = log.open("w", encoding="utf-8")
        process = subprocess.Popen(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT, env=env)
        processes[herders] = (process, handle, log)
        print(f"started {name} H{herders}: pid={process.pid}", flush=True)
    while processes:
        time.sleep(10)
        for herders, (process, handle, log) in list(processes.items()):
            status = process.poll()
            if status is None:
                continue
            handle.close()
            if status != 0:
                raise RuntimeError(f"{name} H{herders} failed; see {log}")
            del processes[herders]
        print(f"[{name}] remaining={sorted(processes)}", flush=True)

    pieces = []
    for herders in HERDERS:
        frame = pd.read_csv(args.out_root / name / f"H{herders}" / "episode_results.csv")
        frame["variant"] = name
        pieces.append(frame)
    merged = pd.concat(pieces, ignore_index=True)
    merged_dir = args.out_root / name / "merged"
    merged_dir.mkdir(parents=True, exist_ok=True)
    merged.to_csv(merged_dir / "episode_results.csv", index=False)
    return merged


def summarize(name: str, frame: pd.DataFrame) -> list[dict[str, object]]:
    rows = []
    for herders, group in frame.groupby("num_herders"):
        response = pd.to_numeric(group["dynamic_first_collect_latency"], errors="coerce") >= 0
        rows.append(
            {
                "variant": name,
                "num_herders": int(herders),
                "episodes": int(len(group)),
                "success_rate": float(group["success"].astype(bool).mean()),
                "success_within_500_rate": float(
                    (group["success"].astype(bool) & (group["steps"] <= 500)).mean()
                ),
                "mean_steps": float(group["steps"].mean()),
                "response_rate": float(response.mean()),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out_root",
        type=Path,
        default=OUT / "results" / "ablations_r50_h123",
    )
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument("--event_step", type=int, default=80)
    parser.add_argument("--groups", type=int, default=2)
    parser.add_argument("--group_size", type=int, default=2)
    parser.add_argument("--distance", type=float, default=4.5)
    parser.add_argument("--max_steps", type=int, default=800)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    args.out_root.mkdir(parents=True, exist_ok=True)
    cases = make_cases(args.out_root, args.repeats)

    frames: dict[str, pd.DataFrame] = {}
    full = run_variant(args, cases, "full", {})
    frames["full"] = full
    probability_by_h = {}
    for herders, group in full.groupby("num_herders"):
        collect_ratio = float(group["collect_ratio"].mean())
        probability_by_h[int(herders)] = min(
            max(1.0 - (1.0 - min(max(collect_ratio, 0.0), 0.999)) ** (1.0 / int(herders)), 0.02),
            0.98,
        )
    (args.out_root / "calibrated_probability_by_h.json").write_text(
        json.dumps(probability_by_h, indent=2), encoding="utf-8"
    )
    for name in ("classifier_random", "classifier_roleonly", "head_all_visible", "head_removed"):
        frames[name] = run_variant(args, cases, name, probability_by_h)

    combined = pd.concat(frames.values(), ignore_index=True)
    combined.to_csv(args.out_root / "episode_results.csv", index=False)
    summary_rows = []
    for name, frame in frames.items():
        summary_rows.extend(summarize(name, frame))
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(args.out_root / "summary_by_herders.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
