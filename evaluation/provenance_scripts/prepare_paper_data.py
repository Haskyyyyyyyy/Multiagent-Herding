#!/usr/bin/env python3
"""Assemble audited paper data for the accepted owner-target model."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


LAB = Path(__file__).resolve().parents[3]
OUT = LAB / "experiments" / "paper_final_new_head_8.22"
DATA = OUT / "data"
NEW_STATIC = (
    LAB
    / "experiments"
    / "paper_final_8.21"
    / "probes"
    / "owner_target_static_full_r50"
    / "results"
    / "all_roah_refskills_episode_results.csv"
)
OLD_FINAL = LAB / "experiments" / "paper_final_8.21"
OLD_COMBINED = OLD_FINAL / "data" / "all_baseline_episode_results_r50.csv"
NEW_DYNAMIC = LAB / "experiments" / "paper_final_8.21" / "probes" / "dynamic_split_causal_r50"

METHOD_LABELS = {
    "ours": "Ours",
    "hpg": "HPG",
    "outmost": "Outmost Push",
    "single_mixed": "Single Mixed PPO",
    "strombom": "Strombom Rule",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_grid(frame: pd.DataFrame, name: str, expected_cells: int = 60, repeats: int = 50) -> None:
    counts = frame.groupby(["num_herders", "num_sheep", "num_outliers"]).size()
    if len(counts) != expected_cells or int(counts.min()) != repeats or int(counts.max()) != repeats:
        raise RuntimeError(
            f"{name}: expected {expected_cells} cells x {repeats}, "
            f"found {len(counts)} cells and {counts.min()}--{counts.max()} repeats"
        )


def main_statistics(episodes: pd.DataFrame) -> pd.DataFrame:
    keys = ["num_herders", "num_sheep", "num_outliers", "repeat_idx", "episode_seed"]
    cell_keys = ["num_herders", "num_sheep", "num_outliers"]
    ours = episodes.loc[episodes["method_key"].eq("ours")].copy()
    rows: list[dict[str, object]] = []
    for method in ["hpg", "outmost", "single_mixed", "strombom"]:
        baseline = episodes.loc[episodes["method_key"].eq(method)].copy()
        paired = ours[keys + ["success", "steps"]].merge(
            baseline[keys + ["success", "steps"]], on=keys, suffixes=("_ours", "_baseline"), validate="one_to_one"
        )
        if len(paired) == 3000:
            full_only = int((paired["success_ours"].astype(bool) & ~paired["success_baseline"].astype(bool)).sum())
            baseline_only = int((~paired["success_ours"].astype(bool) & paired["success_baseline"].astype(bool)).sum())
            discordant = full_only + baseline_only
            mcnemar_p = float(
                stats.binomtest(full_only, n=discordant, p=0.5, alternative="two-sided").pvalue
            ) if discordant else 1.0
        elif len(paired) == 0:
            full_only = baseline_only = 0
            mcnemar_p = float("nan")
        else:
            raise RuntimeError(f"{method}: partial episode pairing is not permitted ({len(paired)} rows)")

        ours_cells = ours.groupby(cell_keys, as_index=False).agg(success=("success", "mean"), steps=("steps", "mean"))
        base_cells = baseline.groupby(cell_keys, as_index=False).agg(success=("success", "mean"), steps=("steps", "mean"))
        cells = ours_cells.merge(base_cells, on=cell_keys, suffixes=("_ours", "_baseline"), validate="one_to_one")
        success_delta = 100.0 * (cells["success_ours"] - cells["success_baseline"]).to_numpy(float)
        step_advantage = (cells["steps_baseline"] - cells["steps_ours"]).to_numpy(float)
        success_wilcoxon = float(stats.wilcoxon(success_delta, alternative="greater", zero_method="wilcox").pvalue)
        step_wilcoxon = float(stats.wilcoxon(step_advantage, alternative="greater", zero_method="wilcox").pvalue)
        success_ci = 1.96 * float(np.std(success_delta, ddof=1)) / np.sqrt(len(success_delta))
        step_ci = 1.96 * float(np.std(step_advantage, ddof=1)) / np.sqrt(len(step_advantage))
        rows.append(
            {
                "baseline": METHOD_LABELS[method],
                "paired_episodes": len(paired),
                "ours_success": float(ours["success"].mean()),
                "baseline_success": float(baseline["success"].mean()),
                "success_margin_pp": float(np.mean(success_delta)),
                "success_margin_ci95": success_ci,
                "full_only_successes": full_only,
                "baseline_only_successes": baseline_only,
                "mcnemar_two_sided_p": mcnemar_p,
                "condition_wilcoxon_success_p": success_wilcoxon,
                "step_advantage": float(np.mean(step_advantage)),
                "step_advantage_ci95": step_ci,
                "condition_wilcoxon_steps_p": step_wilcoxon,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    (OUT / "metadata").mkdir(parents=True, exist_ok=True)

    static = pd.read_csv(NEW_STATIC)
    ours = static.loc[static["variant"].eq("full")].copy()
    outmost = static.loc[static["variant"].eq("outmost")].copy()
    retained = pd.read_csv(OLD_COMBINED)
    blocks = {
        "ours": ours,
        "hpg": retained.loc[retained["method_key"].eq("hpg")].copy(),
        "outmost": outmost,
        "single_mixed": retained.loc[retained["method_key"].eq("single_mixed")].copy(),
        "strombom": retained.loc[retained["method_key"].eq("strombom")].copy(),
    }
    grids: list[set[tuple[int, int, int]]] = []
    for key, frame in blocks.items():
        check_grid(frame, key)
        frame["method_key"] = key
        frame["method_label"] = METHOD_LABELS[key]
        grids.append(set(map(tuple, frame[["num_herders", "num_sheep", "num_outliers"]].drop_duplicates().to_numpy())))
    if any(grid != grids[0] for grid in grids[1:]):
        raise RuntimeError("The five methods do not share the same H-S-O grid")

    episodes = pd.concat(blocks.values(), ignore_index=True, sort=False)
    episodes.to_csv(DATA / "all_baseline_episode_results_r50.csv", index=False)
    metric_map = {
        "episodes": ("success", "size"),
        "success_rate": ("success", "mean"),
        "success_within_500_rate": ("success_within_500", "mean"),
        "mean_steps": ("steps", "mean"),
        "mean_final_outliers": ("final_outlier_count", "mean"),
        "mean_final_radius": ("final_max_radius", "mean"),
        "mean_final_goal_dist": ("final_goal_dist", "mean"),
    }
    overall = episodes.groupby(["method_key", "method_label"], as_index=False).agg(**metric_map)
    cells = episodes.groupby(
        ["method_key", "method_label", "num_herders", "num_sheep", "num_outliers"], as_index=False
    ).agg(**metric_map)
    overall.to_csv(DATA / "all_baseline_overall_summary_r50.csv", index=False)
    cells.to_csv(DATA / "all_baseline_condition_summary_r50.csv", index=False)
    main_statistics(episodes).to_csv(DATA / "main_baseline_paired_statistics.csv", index=False)

    reusable = [
        "current_independent_skill_latent_features.csv",
        "current_independent_skill_phase_curves.csv",
        "current_behavior_phase_shape_correlations.csv",
    ]
    for name in reusable:
        shutil.copy2(OLD_FINAL / "data" / name, DATA / name)
    shutil.copytree(
        OLD_FINAL / "data" / "independent_skill_trajectories",
        DATA / "independent_skill_trajectories",
        dirs_exist_ok=True,
    )

    dynamic_files = {
        "all_dynamic_split_results.csv": "dynamic_split_episode_results.csv",
        "summary.csv": "dynamic_split_summary.csv",
        "paired_dynamic_statistics.csv": "dynamic_split_paired_statistics.csv",
        "head_paired_statistics.csv": "dynamic_split_head_statistics.csv",
    }
    for source_name, target_name in dynamic_files.items():
        source = NEW_DYNAMIC / source_name
        if source.exists():
            shutil.copy2(source, DATA / target_name)

    manifest = {
        "accepted_model": str(LAB / "successful design" / "dynamic_role_owner_target_accept_8.21"),
        "closed_loop_protocol": {
            "visibility": "learned_owner",
            "budget_mode": "independent_owner_target",
            "p_collect_threshold": 0.5,
        },
        "rerun_sources": {
            "static_full_and_outmost": str(NEW_STATIC),
            "dynamic_ablations": str(NEW_DYNAMIC),
        },
        "retained_sources": {
            "unchanged_baselines": str(OLD_COMBINED),
            "classifier_and_independent_skill_data": str(OLD_FINAL / "data"),
        },
        "sha256": {
            "new_static": sha256(NEW_STATIC),
            "old_combined": sha256(OLD_COMBINED),
        },
        "reuse_reason": (
            "The HPG, Outmost Push, Single Mixed PPO, and Strombom implementations, "
            "the real-data classifier, the Drive/Collect skills, and the flock dynamics "
            "are unchanged. Only closed-loop Ours results that depend on the assignment "
            "head are regenerated."
        ),
    }
    (OUT / "metadata" / "data_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(overall.to_string(index=False))


if __name__ == "__main__":
    main()
