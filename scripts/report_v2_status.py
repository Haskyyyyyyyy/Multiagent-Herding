#!/usr/bin/env python3
"""Summarize current v2 package/evaluation status."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


PKG = Path(__file__).resolve().parents[1]
RESULTS = PKG / "evaluation" / "results"
LOGS = PKG / "evaluation" / "logs"


def summarize_episode_file(path: Path) -> str:
    if not path.exists():
        return "missing"
    df = pd.read_csv(path)
    parts = []
    for method, g in df.groupby("method"):
        sw500 = (g["success"].astype(bool) & g["steps"].le(500)).mean()
        parts.append(
            f"{method}: n={len(g)} succ={g['success'].mean():.3f} succ<=500={sw500:.3f} steps={g['steps'].mean():.1f}"
        )
    return "; ".join(parts)


def main() -> None:
    targets = [
        ("sanity", RESULTS / "sanity_r1_groups_seed99150" / "episode_results.csv"),
        ("main", RESULTS / "main_ours_outmost_r50_groups_seed99150" / "episode_results.csv"),
        ("abl_classifier_random", RESULTS / "ablation_classifier_random_p05_committed_r50_groups_seed99150" / "episode_results.csv"),
        ("abl_no_head", RESULTS / "ablation_assignment_head_removed_all_visible_r50_groups_seed99150" / "episode_results.csv"),
        ("abl_classifier_only", RESULTS / "ablation_classifier_only_no_target_head_r50_groups_seed99150" / "episode_results.csv"),
        ("scale", RESULTS / "scale_extrapolation" / "episode_results.csv"),
    ]
    lines = ["# v2 status", ""]
    for name, path in targets:
        lines.append(f"- {name}: {summarize_episode_file(path)}")
    main = RESULTS / "main_ours_outmost_r50_groups_seed99150" / "router_vs_outmost_gap.csv"
    if main.exists():
        gap = pd.read_csv(main)
        bad = gap.loc[gap["success_gap"] < 0].sort_values("success_gap")
        lines.append("")
        lines.append(f"Main below-outmost cells: {len(bad)}/{len(gap)}")
        for _, row in bad.head(20).iterrows():
            lines.append(
                f"- H{int(row['num_herders'])}-S{int(row['num_sheep'])}-O{int(row['num_outliers'])}: "
                f"ours={row['router_success_rate']:.2f}, outmost={row['outmost_success_rate']:.2f}, gap={row['success_gap']:.2f}"
            )
    lines.append("")
    lines.append("Recent logs:")
    for log in sorted(LOGS.glob("*.log")):
        if "tmux_stdout" in log.name:
            continue
        tail = log.read_text(encoding="utf-8", errors="ignore").splitlines()[-2:]
        if tail:
            lines.append(f"- {log.name}: " + " | ".join(tail))
    text = "\n".join(lines) + "\n"
    (PKG / "STATUS.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
