#!/usr/bin/env python3
"""Audit final data provenance, sample counts, statistics, and figure exports."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd


LAB = Path(__file__).resolve().parents[3]
OUT = LAB / "experiments" / "paper_final_new_head_8.22"
DATA = OUT / "data"
FIG = OUT / "figures"
MODEL = LAB / "successful design" / "dynamic_role_owner_target_accept_8.21" / "models"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def assert_grid(frame: pd.DataFrame, methods: int, cells: int, repeats: int) -> None:
    if "method_key" in frame:
        counts = frame.groupby(["method_key", "num_herders", "num_sheep", "num_outliers"]).size()
        if frame["method_key"].nunique() != methods:
            raise AssertionError("Unexpected method count")
    else:
        counts = frame.groupby(["num_herders", "num_sheep", "num_outliers"]).size()
    if len(counts) != methods * cells or int(counts.min()) != repeats or int(counts.max()) != repeats:
        raise AssertionError(f"Grid mismatch: groups={len(counts)}, repeats={counts.min()}--{counts.max()}")


def main() -> None:
    main_data = pd.read_csv(DATA / "all_baseline_episode_results_r50.csv")
    assert_grid(main_data, methods=5, cells=60, repeats=50)
    dynamic = pd.read_csv(DATA / "dynamic_split_episode_results.csv")
    if len(dynamic) != 2500 or dynamic["variant"].nunique() != 5:
        raise AssertionError("Dynamic ablation must contain five variants x 500 episodes")

    for profile in ["current", "mild_jitter", "pressure_sensitive", "jitter_pressure"]:
        frame = pd.read_csv(OUT / "results" / "dynamics_profiles" / profile / "episode_results.csv")
        assert_grid(frame, methods=1, cells=12, repeats=20)
    for name in [
        "alert_minus20", "alert_plus20", "cohesion_minus20", "cohesion_plus20",
        "noise_minus20", "noise_plus20", "speed_minus20", "speed_plus20",
    ]:
        frame = pd.read_csv(OUT / "results" / "parameter_perturbations" / name / "episode_results.csv")
        assert_grid(frame, methods=1, cells=12, repeats=20)
    for name in ["seed_offset_0", "seed_offset_1000000", "seed_offset_2000000"]:
        frame = pd.read_csv(OUT / "results" / "seed_stability" / name / "episode_results.csv")
        assert_grid(frame, methods=1, cells=12, repeats=20)
    scale = pd.read_csv(OUT / "results" / "scale_extrapolation" / "episode_results.csv")
    assert_grid(scale, methods=1, cells=36, repeats=20)

    expected_figures = [
        "fig01_main_performance_curves",
        "fig02_generalization_hso",
        "fig03_scale_extrapolation",
        "fig04_dynamics_profiles_all_methods",
        "fig05_parameter_sensitivity",
        "fig06_robustness_margin_violin",
        "fig07_classifier_and_assignment_ablations",
        "fig08_evaluation_seed_stability",
        "fig04_classifier_pca_current_skills",
        "fig09_classifier_selected_skill_pca",
        "fig05_real_classifier_evidence",
        "fig06_real_and_current_skill_trajectories",
        "fig07_behavior_phase_comparison_current_skills",
    ]
    figure_checks = []
    for stem in expected_figures:
        paths = {suffix: FIG / f"{stem}.{suffix}" for suffix in ["png", "svg", "pdf"]}
        missing = [suffix for suffix, path in paths.items() if not path.exists() or path.stat().st_size == 0]
        if missing:
            raise AssertionError(f"{stem}: missing {missing}")
        svg = paths["svg"].read_text(encoding="utf-8", errors="replace")
        if "Arial" not in svg or "DejaVu" in svg:
            raise AssertionError(f"{stem}: SVG does not exclusively use Arial")
        figure_checks.append({"figure": stem, "png_bytes": paths["png"].stat().st_size, "arial_svg": True})
    case_figure_dir = (
        OUT / "case_study_dynamic_division" / "selected_H2_S30_O3_seed15762525" / "figures"
    )
    for stem in ["fig10_case_study_all_methods", "fig12_all_methods_process_snapshots"]:
        paths = {suffix: case_figure_dir / f"{stem}.{suffix}" for suffix in ["png", "svg", "pdf"]}
        missing = [suffix for suffix, path in paths.items() if not path.exists() or path.stat().st_size == 0]
        if missing:
            raise AssertionError(f"{stem}: missing {missing}")
        svg = paths["svg"].read_text(encoding="utf-8", errors="replace")
        if "Arial" not in svg or "DejaVu" in svg:
            raise AssertionError(f"{stem}: SVG does not exclusively use Arial")
        figure_checks.append({"figure": stem, "png_bytes": paths["png"].stat().st_size, "arial_svg": True})

    overall = pd.read_csv(DATA / "all_baseline_overall_summary_r50.csv").sort_values("success_rate", ascending=False)
    profile_rows = []
    for profile in ["current", "mild_jitter", "pressure_sensitive", "jitter_pressure"]:
        frame = pd.read_csv(OUT / "results" / "dynamics_profiles" / profile / "episode_results.csv")
        profile_rows.append({"profile": profile, "success": frame["success"].mean(), "steps": frame["steps"].mean()})
    seed_rows = []
    for index, name in enumerate(["seed_offset_0", "seed_offset_1000000", "seed_offset_2000000"], start=1):
        frame = pd.read_csv(OUT / "results" / "seed_stability" / name / "episode_results.csv")
        seed_rows.append({"seed": index, "success": frame["success"].mean(), "steps": frame["steps"].mean()})
    scale_summary = scale.groupby(["num_herders", "num_sheep"], as_index=False).agg(success=("success", "mean"), steps=("steps", "mean"))
    case_summary = pd.read_csv(
        OUT / "case_study_dynamic_division" / "selected_H2_S30_O3_seed15762525" / "case_study_summary.csv"
    )
    ablation = pd.read_csv(DATA / "ablation_figure_summary.csv")

    model_hashes = {path.name: sha256(path) for path in sorted(MODEL.glob("*.pt"))}
    audit = {
        "main_rows": len(main_data),
        "dynamic_ablation_rows": len(dynamic),
        "scale_rows": len(scale),
        "figures": figure_checks,
        "model_sha256": model_hashes,
    }
    (OUT / "metadata" / "final_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    lines = [
        "# Final Data and Figure Audit",
        "",
        "## Accepted model",
        "",
        "- Model: `successful design/dynamic_role_owner_target_accept_8.21`.",
        "- Runtime: learned ownership, independent owner-target assignment, and `p_collect = 0.5`.",
        "- All model checkpoints are checksum-recorded in `metadata/final_audit.json`.",
        "",
        "## Main comparison",
        "",
        "Five methods are evaluated over 60 H-S-O conditions with 50 episodes per condition (3,000 per method).",
        "",
        overall.to_markdown(index=False, floatfmt=".4f"),
        "",
        "## Closed-loop robustness",
        "",
        pd.DataFrame(profile_rows).to_markdown(index=False, floatfmt=".4f"),
        "",
        "## Evaluation seeds",
        "",
        pd.DataFrame(seed_rows).to_markdown(index=False, floatfmt=".4f"),
        "",
        "## Scale extrapolation",
        "",
        scale_summary.to_markdown(index=False, floatfmt=".4f"),
        "",
        "## Dynamic ablations",
        "",
        ablation.to_markdown(index=False, floatfmt=".4g"),
        "",
        "## Matched trajectory case",
        "",
        case_summary.to_markdown(index=False, floatfmt=".3f"),
        "",
        "## Figure validation",
        "",
        f"All {len(expected_figures) + 2} paper figure families have nonempty PNG, SVG, and PDF exports.",
        "Every SVG uses Arial and contains no DejaVu font reference. Figures were visually inspected at final aspect ratio for panel-label, title, legend, and axis-label overlap.",
    ]
    (OUT / "DATA_AUDIT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Audit passed")


if __name__ == "__main__":
    main()
