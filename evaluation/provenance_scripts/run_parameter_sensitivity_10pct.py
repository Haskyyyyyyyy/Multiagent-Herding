#!/usr/bin/env python3
"""Run matched +/-10% parameter sensitivity for the accepted full model."""

from __future__ import annotations

import argparse
import concurrent.futures
import importlib.util
import json
import os
import subprocess
from pathlib import Path


HERE = Path(__file__).resolve().parent
OUT = HERE.parent
BASE_SCRIPT = HERE / "run_robustness_r50.py"
RESULTS = OUT / "results" / "robustness_r50" / "parameter_perturbations_10pct"
LOGS = OUT / "logs" / "robustness_r50" / "parameter_perturbations_10pct"

PERTURBATIONS = {
    "alert_minus10": "flock_alert_dist=3.69",
    "alert_plus10": "flock_alert_dist=4.51",
    "cohesion_minus10": "flock_cohesion_strength=0.45",
    "cohesion_plus10": "flock_cohesion_strength=0.55",
    "noise_minus10": "flock_noise_strength_threat=0.0216",
    "noise_plus10": "flock_noise_strength_threat=0.0264",
    "speed_minus10": "flock_flee_max_speed=0.117",
    "speed_plus10": "flock_flee_max_speed=0.143",
}


def load_base_module():
    spec = importlib.util.spec_from_file_location("paper_robustness_r50", BASE_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {BASE_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def full_model_command(base, out_dir: Path, cases: Path, override: str) -> list[str]:
    command = base.common_command(out_dir, cases)
    method_index = command.index("--methods") + 1
    command[method_index] = "classifier_topk"
    command.remove("--parallel_methods")
    device_index = command.index("--devices") + 1
    command[device_index] = "cpu"
    return command + [
        "--sheep_dynamics_profile",
        "current",
        "--sheep_dynamics_overrides",
        override,
    ]


def run_one(name: str, command: list[str], out_dir: Path, force: bool) -> dict[str, object]:
    result = out_dir / "episode_results.csv"
    log = LOGS / f"{name}.log"
    out_dir.mkdir(parents=True, exist_ok=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    if result.exists() and not force:
        return {"name": name, "status": "reused", "returncode": 0, "result": str(result)}
    env = os.environ.copy()
    env.update(
        {
            "MPLCONFIGDIR": "/tmp/mplconfig_herding_822_sensitivity10",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
        }
    )
    with log.open("w", encoding="utf-8") as stream:
        completed = subprocess.run(command, cwd=base.ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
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
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    global base
    base = load_base_module()
    cases = base.prepare_cases()
    jobs = []
    for name, override in PERTURBATIONS.items():
        out_dir = RESULTS / name
        jobs.append((name, full_model_command(base, out_dir, cases, override), out_dir))
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as pool:
        records = list(pool.map(lambda job: run_one(*job, force=bool(args.force)), jobs))

    manifest = OUT / "metadata" / "parameter_sensitivity_10pct_run_manifest.json"
    manifest.write_text(json.dumps(records, indent=2), encoding="utf-8")
    failed = [record for record in records if int(record["returncode"]) != 0]
    print(json.dumps(records, indent=2))
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
