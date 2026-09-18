from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-codex")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
ROOT = THIS_DIR.parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from collect_drive_analysis import (
    EPS,
    RNG_SEED,
    FEATURE_NAMES,
    Trial,
    adjusted_rand_index,
    calinski_harabasz,
    davies_bouldin,
    extract_windows,
    kmeans,
    load_ovis_trials,
    load_shoal_trials,
    make_balanced_labeled,
    norm,
    path_length,
    pca2,
    robust_matrix,
    silhouette_score,
)


OUT_DIR = THIS_DIR / "highlevel_relabel_outputs"
LABEL_FEATURES = [
    "dog_path_over_fn",
    "core_disp_over_fn",
    "core_path_over_fn",
    "dog_approach_core_over_fn",
    "dog_approach_outlier_over_fn",
    "min_dog_to_core_over_fn",
    "min_dog_to_outlier_over_fn",
    "initial_outlier_max_over_fn",
    "final_outlier_max_over_fn",
    "outlier_drop_over_fn",
    "outlier_return_after_approach_over_fn",
    "outlier_peak_drop_over_fn",
    "outlier_count_drop_frac",
    "behind_ratio",
    "dog_outlier_alignment",
    "speed_corr",
    "core_radius_mean_over_fn",
    "anisotropy_mean",
    "highlevel_collect_overlap",
    "highlevel_collect_score",
    "highlevel_drive_score",
]


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def moving_mean(x: np.ndarray, radius: int) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if radius <= 0 or len(x) == 0:
        return x.copy()
    out = np.zeros_like(x, dtype=float)
    for i in range(len(x)):
        lo = max(0, i - radius)
        hi = min(len(x), i + radius + 1)
        vals = x[lo:hi]
        vals = vals[np.isfinite(vals)]
        out[i] = float(np.mean(vals)) if vals.size else 0.0
    return out


def merge_segments(mask: np.ndarray, min_len: int, gap: int) -> List[Tuple[int, int]]:
    mask = np.asarray(mask, dtype=bool)
    raw: List[Tuple[int, int]] = []
    i = 0
    while i < len(mask):
        if not mask[i]:
            i += 1
            continue
        j = i + 1
        while j < len(mask) and mask[j]:
            j += 1
        raw.append((i, j))
        i = j
    if not raw:
        return []
    merged = [raw[0]]
    for s, e in raw[1:]:
        ps, pe = merged[-1]
        if s - pe <= gap:
            merged[-1] = (ps, e)
        else:
            merged.append((s, e))
    return [(s, e) for s, e in merged if e - s >= min_len]


def trial_frame_arrays(trial: Trial, summaries: Sequence[Dict[str, object]]) -> Dict[str, np.ndarray]:
    n = len(summaries)
    n_sheep = trial.sheep.shape[1]
    fn = float(n_sheep ** (2.0 / 3.0))
    core = np.vstack([np.asarray(s["core"]["center"], dtype=float) for s in summaries])
    top = np.vstack([np.asarray(s["top_outlier_center"], dtype=float) for s in summaries])
    outdist = np.asarray([float(s["outlier_max_dist"]) / fn for s in summaries], dtype=float)
    outcount = np.asarray([float(s["outlier_sheep_count"]) / max(n_sheep, 1) for s in summaries], dtype=float)
    dog = np.asarray(trial.dog, dtype=float)
    dog_to_out = norm(dog - top, axis=1) / fn
    dog_to_out[~np.all(np.isfinite(top), axis=1)] = np.nan
    dog_to_core = norm(dog - core, axis=1) / fn
    dog_step = np.zeros(n, dtype=float)
    core_step = np.zeros(n, dtype=float)
    out_step = np.zeros(n, dtype=float)
    if n > 1:
        dog_step[1:] = norm(np.diff(dog, axis=0), axis=1) / fn
        core_step[1:] = norm(np.diff(core, axis=0), axis=1) / fn
        valid = np.all(np.isfinite(top[1:]), axis=1) & np.all(np.isfinite(top[:-1]), axis=1)
        tmp = np.zeros(n - 1, dtype=float)
        tmp[valid] = norm(np.diff(top, axis=0)[valid], axis=1) / fn
        out_step[1:] = tmp
    return {
        "fn": np.full(n, fn, dtype=float),
        "core": core,
        "top": top,
        "dog": dog,
        "outdist": outdist,
        "outcount": outcount,
        "dog_to_out": dog_to_out,
        "dog_to_core": dog_to_core,
        "dog_step": dog_step,
        "core_step": core_step,
        "out_step": out_step,
    }


def collect_events_for_trial(trial: Trial, summaries: Sequence[Dict[str, object]]) -> Tuple[List[Dict[str, object]], np.ndarray]:
    arr = trial_frame_arrays(trial, summaries)
    n = len(summaries)
    dt = max(float(trial.dt), EPS)
    if n == 0:
        return [], np.zeros(0, dtype=bool)
    smooth_out = moving_mean(arr["outdist"], max(1, int(round(2.0 / dt))))
    dog_to_out = arr["dog_to_out"].copy()
    present_thr = 0.50 if trial.dataset == "SHOAL" else 0.58
    weak_thr = 0.36 if trial.dataset == "SHOAL" else 0.42
    close_thr = 2.85
    min_len = max(4, int(round((18.0 if trial.dataset == "SHOAL" else 3.0) / dt)))
    gap = max(1, int(round((10.0 if trial.dataset == "SHOAL" else 1.5) / dt)))
    pre = max(1, int(round((10.0 if trial.dataset == "SHOAL" else 1.2) / dt)))
    post = max(1, int(round((12.0 if trial.dataset == "SHOAL" else 1.5) / dt)))
    max_event_len = max(8, int(round((240.0 if trial.dataset == "SHOAL" else 38.0) / dt)))
    events: List[Dict[str, object]] = []
    event_mask = np.zeros(n, dtype=bool)
    candidate_segments = merge_segments(smooth_out >= weak_thr, min_len=min_len, gap=gap)
    for raw_s, raw_e in candidate_segments:
        seg = slice(raw_s, raw_e)
        seg_out = smooth_out[seg]
        seg_dog_out = dog_to_out[seg]
        if not np.any(np.isfinite(seg_dog_out)):
            continue
        dog_path = path_length(arr["dog"][raw_s:raw_e]) / float(arr["fn"][0])
        core_path = path_length(arr["core"][raw_s:raw_e]) / float(arr["fn"][0])
        min_dog_out = float(np.nanmin(seg_dog_out))
        peak_idx_local = int(np.nanargmax(seg_out))
        peak_idx = raw_s + peak_idx_local
        tail_start = raw_s + max(0, int(round(0.65 * (raw_e - raw_s))))
        tail = smooth_out[tail_start:raw_e]
        final_out = float(np.nanmedian(tail)) if tail.size else float(seg_out[-1])
        peak_out = float(np.nanmax(seg_out))
        start_out = float(np.nanmedian(seg_out[: max(2, len(seg_out) // 4)]))
        recovery_from_peak = peak_out - final_out
        recovery_from_start = start_out - final_out
        pre_close = float(np.nanmedian(seg_dog_out[: max(2, len(seg_dog_out) // 3)]))
        approach = pre_close - min_dog_out
        dog_near_or_approach = (min_dog_out <= close_thr) and (approach >= 0.25 or np.nanmean(seg_dog_out <= close_thr) >= 0.18)
        recovery = max(recovery_from_peak, recovery_from_start)
        active = dog_path >= 0.80 and peak_out >= present_thr
        response = recovery >= 0.24 or (recovery >= 0.16 and core_path <= dog_path * 1.15)
        if not (active and dog_near_or_approach and response):
            continue
        # Start near the approach/peak and end after the main recovery. This keeps
        # the push-back phase but avoids swallowing a whole long outlier-present trial.
        close_idx = raw_s + int(np.nanargmin(seg_dog_out))
        s = max(raw_s, min(peak_idx, close_idx) - pre)
        recovery_target = peak_out - max(0.22, 0.55 * max(recovery, 0.0))
        after = smooth_out[close_idx:raw_e]
        recovered_after = np.where(after <= recovery_target)[0]
        weak_after = np.where(after <= weak_thr)[0]
        if recovered_after.size:
            e = close_idx + int(recovered_after[0]) + post
        elif weak_after.size:
            e = close_idx + int(weak_after[0]) + post
        else:
            e = close_idx + max_event_len // 2
        e = min(n, raw_e + post, s + max_event_len, max(e, s + min_len))
        event_mask[s:e] = True
        events.append(
            {
                "dataset": trial.dataset,
                "trial_id": trial.trial_id,
                "start_idx": int(s),
                "end_idx": int(e),
                "start_s": float(trial.time_s[s]),
                "end_s": float(trial.time_s[e - 1]),
                "raw_start_idx": int(raw_s),
                "raw_end_idx": int(raw_e),
                "peak_idx": int(peak_idx),
                "closest_dog_idx": int(close_idx),
                "dog_path_over_fn": float(dog_path),
                "core_path_over_fn": float(core_path),
                "peak_outlier_over_fn": float(peak_out),
                "final_outlier_over_fn": float(final_out),
                "recovery_over_fn": float(recovery),
                "dog_approach_outlier_over_fn": float(approach),
                "min_dog_to_outlier_over_fn": float(min_dog_out),
            }
        )
    return events, event_mask


def interval_overlap(a0: int, a1: int, b0: int, b1: int) -> int:
    return max(0, min(a1, b1) - max(a0, b0))


def add_highlevel_labels(windows: pd.DataFrame, events_by_key: Dict[str, List[Dict[str, object]]]) -> pd.DataFrame:
    out = windows.copy()
    overlaps = []
    collect_scores = []
    drive_scores = []
    labels = []
    for row in out.itertuples(index=False):
        key = f"{row.dataset}:{row.trial_id}"
        w0 = int(row.start_idx)
        w1 = int(row.end_idx)
        width = max(1, w1 - w0)
        ov = 0
        for ev in events_by_key.get(key, []):
            ov += interval_overlap(w0, w1, int(ev["start_idx"]), int(ev["end_idx"]))
        overlap = min(1.0, ov / width)
        recovery = max(
            0.0,
            float(row.outlier_return_after_approach_over_fn),
            float(row.outlier_drop_over_fn),
            float(row.outlier_peak_drop_over_fn),
        )
        collect_score = (
            2.2 * overlap
            + 0.75 * max(0.0, float(row.dog_approach_outlier_over_fn))
            + 0.55 * recovery
            + 0.35 * max(0.0, float(row.initial_outlier_max_over_fn))
            - 0.30 * max(0.0, float(row.core_disp_over_fn))
        )
        drive_score = (
            1.30 * max(0.0, float(row.core_disp_over_fn))
            + 0.95 * max(0.0, float(row.behind_ratio))
            + 0.35 * max(0.0, float(row.dog_approach_core_over_fn))
            - 0.80 * overlap
            - 0.35 * recovery
        )
        is_collect = (
            overlap >= 0.50
            and float(row.dog_path_over_fn) >= 0.75
            and max(float(row.initial_outlier_max_over_fn), float(row.outlier_at_approach_over_fn)) >= 0.38
            and collect_score >= 1.15
        )
        is_drive = (
            not is_collect
            and float(row.dog_path_over_fn) >= 1.0
            and float(row.core_disp_over_fn) >= 0.45
            and float(row.behind_ratio) >= 0.62
            and overlap <= 0.18
            and recovery <= 0.45
        )
        if is_collect:
            label = "collect"
        elif is_drive:
            label = "drive"
        else:
            label = "ambiguous"
        overlaps.append(overlap)
        collect_scores.append(collect_score)
        drive_scores.append(drive_score)
        labels.append(label)
    out["highlevel_collect_overlap"] = overlaps
    out["highlevel_collect_score"] = collect_scores
    out["highlevel_drive_score"] = drive_scores
    out["behavior"] = labels
    return out


def label_cluster_report(labeled: pd.DataFrame) -> Tuple[Dict[str, object], np.ndarray]:
    z, _, _ = robust_matrix(labeled, LABEL_FEATURES, group_col="dataset")
    y = (labeled["behavior"].to_numpy() == "collect").astype(int)
    labels, centers, inertia = kmeans(z, k=2, seed=RNG_SEED + 810, n_init=60)
    cross = pd.crosstab(pd.Series(labels, name="cluster_id"), labeled["behavior"]).reset_index()
    purity = 0.0
    for c in np.unique(labels):
        counts = labeled.loc[labels == c, "behavior"].value_counts()
        purity += float(counts.max()) if len(counts) else 0.0
    purity /= max(len(labels), 1)
    # Map clusters to collect/drive by majority, then compute ARI and balanced agreement.
    mapped = np.zeros_like(labels)
    for c in np.unique(labels):
        sub = labeled.loc[labels == c, "behavior"]
        mapped[labels == c] = 1 if (sub == "collect").mean() >= 0.5 else 0
    drive_rec = float(np.mean(mapped[y == 0] == 0)) if np.any(y == 0) else 0.0
    collect_rec = float(np.mean(mapped[y == 1] == 1)) if np.any(y == 1) else 0.0
    report = {
        "n": int(len(labeled)),
        "behavior_counts": labeled["behavior"].value_counts().to_dict(),
        "k2_inertia": float(inertia),
        "k2_silhouette": silhouette_score(z, labels),
        "k2_davies_bouldin": davies_bouldin(z, labels, centers),
        "k2_calinski_harabasz": calinski_harabasz(z, labels, centers),
        "k2_purity_vs_highlevel_labels": float(purity),
        "k2_ari_vs_highlevel_labels": adjusted_rand_index(labels, y),
        "k2_balanced_agreement_vs_highlevel_labels": float(0.5 * (drive_rec + collect_rec)),
        "k2_cross": cross.to_dict(orient="records"),
    }
    return report, z


def plot_highlevel_pca(labeled: pd.DataFrame, z: np.ndarray, out: Path) -> None:
    xy, ratio = pca2(z)
    fig, ax = plt.subplots(figsize=(7.6, 5.8), constrained_layout=True)
    for behavior, color in [("drive", "#2f6f9f"), ("collect", "#d95f02")]:
        mask = labeled["behavior"].to_numpy() == behavior
        ax.scatter(xy[mask, 0], xy[mask, 1], s=20, alpha=0.70, color=color, label=f"{behavior} n={int(mask.sum())}")
    ax.set_xlabel(f"PCA 1 ({ratio[0] * 100:.1f}%)")
    ax.set_ylabel(f"PCA 2 ({ratio[1] * 100:.1f}%)")
    ax.set_title("High-level real-data labels in relation-feature space")
    ax.grid(alpha=0.20)
    ax.legend()
    fig.savefig(out, dpi=220)
    plt.close(fig)


def main() -> None:
    ensure_dir(OUT_DIR)
    trials = load_shoal_trials(ROOT) + load_ovis_trials(ROOT)
    windows, summaries_by_key = extract_windows(trials)
    event_rows: List[Dict[str, object]] = []
    events_by_key: Dict[str, List[Dict[str, object]]] = {}
    for trial in trials:
        key = f"{trial.dataset}:{trial.trial_id}"
        summaries = summaries_by_key[key]
        events, _mask = collect_events_for_trial(trial, summaries)
        events_by_key[key] = events
        event_rows.extend(events)
    labeled_all = add_highlevel_labels(windows, events_by_key)
    active = labeled_all[labeled_all["active"]].copy().reset_index(drop=True)
    high_conf = active[active["behavior"].isin(["drive", "collect"])].copy().reset_index(drop=True)
    balanced = make_balanced_labeled(high_conf)

    pd.DataFrame(event_rows).to_csv(OUT_DIR / "highlevel_collect_events.csv", index=False)
    labeled_all.to_csv(OUT_DIR / "all_windows_highlevel.csv", index=False)
    active.to_csv(OUT_DIR / "active_windows_highlevel.csv", index=False)
    high_conf.to_csv(OUT_DIR / "highlevel_labeled_windows.csv", index=False)
    balanced.to_csv(OUT_DIR / "balanced_highlevel_labeled_windows.csv", index=False)
    report, z = label_cluster_report(high_conf)
    report["n_trials"] = len(trials)
    report["n_collect_events"] = len(event_rows)
    report["active_state_counts"] = active["behavior"].value_counts().to_dict()
    report["balanced_counts"] = balanced["behavior"].value_counts().to_dict()
    (OUT_DIR / "highlevel_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    pd.DataFrame(report["k2_cross"]).to_csv(OUT_DIR / "k2_cross_highlevel.csv", index=False)
    plot_highlevel_pca(high_conf, z, OUT_DIR / "highlevel_pca_labels.png")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
