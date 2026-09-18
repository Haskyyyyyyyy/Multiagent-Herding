from __future__ import annotations

import csv
import json
import math
import os
import re
import shutil
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-codex")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Ellipse
import numpy as np
import pandas as pd
import scipy.io as sio


EPS = 1e-9
OUTLIER_KMAX = 3
RNG_SEED = 20260709


@dataclass
class Trial:
    dataset: str
    trial_id: str
    time_s: np.ndarray
    sheep: np.ndarray
    dog: np.ndarray
    dt: float
    link_threshold: float
    source: str


def norm(x: np.ndarray, axis: int = -1, keepdims: bool = False) -> np.ndarray:
    return np.linalg.norm(x, axis=axis, keepdims=keepdims)


def unit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    n = float(np.linalg.norm(x))
    if n <= EPS:
        return np.array([1.0, 0.0], dtype=float)
    return x / n


def unit_rows(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return x / np.maximum(norm(x, axis=1, keepdims=True), EPS)


def safe_mean(x: np.ndarray, default: float = 0.0) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return float(np.mean(x)) if x.size else default


def safe_median(x: Iterable[float], default: float = 0.0) -> float:
    arr = np.asarray([v for v in x if math.isfinite(float(v))], dtype=float)
    return float(np.median(arr)) if arr.size else default


def path_length(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    good = np.all(np.isfinite(x), axis=1)
    x = x[good]
    if len(x) < 2:
        return 0.0
    return float(np.sum(norm(np.diff(x, axis=0), axis=1)))


def pearson(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    good = np.isfinite(x) & np.isfinite(y)
    x = x[good]
    y = y[good]
    if len(x) < 4:
        return 0.0
    x = x - np.mean(x)
    y = y - np.mean(y)
    den = float(np.sqrt(np.sum(x * x) * np.sum(y * y)))
    return float(np.sum(x * y) / den) if den > EPS else 0.0


def canonical_xy(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    frame = np.rint(arr[:, 0]).astype(int)
    a = arr[:, 1].astype(float)
    b = arr[:, 2].astype(float)
    # SHOAL dog files have northing/easting swapped relative to sheep files.
    if np.nanmedian(a) > np.nanmedian(b):
        x, y = b, a
    else:
        x, y = a, b
    return frame, x, y


def nearest_neighbor_distances(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=float)
    n = len(points)
    if n <= 1:
        return np.zeros(n, dtype=float)
    d = norm(points[:, None, :] - points[None, :, :], axis=2)
    np.fill_diagonal(d, np.inf)
    out = np.min(d, axis=1)
    out[~np.isfinite(out)] = 0.0
    return out


def connected_components(points: np.ndarray, link_threshold: float) -> list[np.ndarray]:
    n = len(points)
    if n == 0:
        return []
    d = norm(points[:, None, :] - points[None, :, :], axis=2)
    adj = d <= float(link_threshold)
    visited = np.zeros(n, dtype=bool)
    comps: list[np.ndarray] = []
    for start in range(n):
        if visited[start]:
            continue
        stack = [start]
        visited[start] = True
        comp: list[int] = []
        while stack:
            i = stack.pop()
            comp.append(i)
            for j in np.where(adj[i] & ~visited)[0]:
                visited[j] = True
                stack.append(int(j))
        comps.append(np.asarray(sorted(comp), dtype=int))
    comps.sort(key=len, reverse=True)
    return comps


def ellipse_metrics(points: np.ndarray) -> dict[str, object]:
    points = np.asarray(points, dtype=float)
    if len(points) == 0:
        return {
            "center": np.full(2, np.nan),
            "cov": np.full((2, 2), np.nan),
            "width": 0.0,
            "height": 0.0,
            "angle": 0.0,
            "area": 0.0,
            "anisotropy": 0.0,
            "mean_radius": 0.0,
            "max_radius": 0.0,
        }
    center = np.mean(points, axis=0)
    rel = points - center
    radii = norm(rel, axis=1)
    if len(points) >= 2:
        cov = np.cov(rel.T, bias=True)
        eigvals, eigvecs = np.linalg.eigh(cov)
        order = np.argsort(eigvals)[::-1]
        eigvals = np.maximum(eigvals[order], 0.0)
        eigvecs = eigvecs[:, order]
        width = 4.0 * math.sqrt(float(eigvals[0]))
        height = 4.0 * math.sqrt(float(eigvals[1])) if len(eigvals) > 1 else 0.0
        angle = math.degrees(math.atan2(float(eigvecs[1, 0]), float(eigvecs[0, 0])))
        area = math.pi * (width * 0.5) * (height * 0.5)
        anisotropy = float((eigvals[0] - eigvals[-1]) / max(eigvals[0] + eigvals[-1], EPS))
    else:
        cov = np.zeros((2, 2), dtype=float)
        width = height = angle = area = anisotropy = 0.0
    return {
        "center": center,
        "cov": cov,
        "width": float(width),
        "height": float(height),
        "angle": float(angle),
        "area": float(area),
        "anisotropy": float(anisotropy),
        "mean_radius": float(np.mean(radii)) if len(radii) else 0.0,
        "max_radius": float(np.max(radii)) if len(radii) else 0.0,
    }


def frame_summary(sheep_pos: np.ndarray, link_threshold: float) -> dict[str, object]:
    valid = np.all(np.isfinite(sheep_pos), axis=1)
    points = np.asarray(sheep_pos[valid], dtype=float)
    ids = np.where(valid)[0]
    n = len(points)
    if n == 0:
        return {
            "valid_n": 0,
            "core_ids": np.zeros(0, dtype=int),
            "outlier_ids": np.zeros(0, dtype=int),
            "core": ellipse_metrics(np.zeros((0, 2))),
            "outliers": [],
            "outlier_sheep_count": 0,
            "outlier_group_count": 0,
            "outlier_max_dist": 0.0,
            "outlier_mean_dist": 0.0,
            "top_outlier_center": np.full(2, np.nan),
        }
    threshold = float(link_threshold)
    comps = connected_components(points, threshold)
    min_core = max(2, int(math.ceil(0.45 * n)))
    while comps and len(comps[0]) < min_core and threshold < 4.0 * link_threshold:
        threshold *= 1.25
        comps = connected_components(points, threshold)
    core_local = comps[0] if comps else np.arange(n)
    core_points = points[core_local]
    core_ids = ids[core_local]
    core_ell = ellipse_metrics(core_points)
    core_center = np.asarray(core_ell["center"], dtype=float)
    outlier_comps: list[dict[str, object]] = []
    for comp in comps[1:]:
        comp_points = points[comp]
        ell = ellipse_metrics(comp_points)
        center = np.asarray(ell["center"], dtype=float)
        ell["ids"] = ids[comp].tolist()
        ell["n"] = int(len(comp))
        ell["dist_to_core"] = float(np.linalg.norm(center - core_center))
        outlier_comps.append(ell)
    outlier_comps.sort(key=lambda e: float(e["dist_to_core"]), reverse=True)
    outlier_ids = np.asarray([idx for comp in outlier_comps for idx in comp["ids"]], dtype=int)
    outlier_dists = np.asarray([float(comp["dist_to_core"]) for comp in outlier_comps], dtype=float)
    top_center = np.asarray(outlier_comps[0]["center"], dtype=float) if outlier_comps else np.full(2, np.nan)
    return {
        "valid_n": int(n),
        "core_ids": core_ids.astype(int),
        "outlier_ids": outlier_ids,
        "core": core_ell,
        "outliers": outlier_comps,
        "outlier_sheep_count": int(len(outlier_ids)),
        "outlier_group_count": int(len(outlier_comps)),
        "outlier_max_dist": float(np.max(outlier_dists)) if outlier_dists.size else 0.0,
        "outlier_mean_dist": float(np.mean(outlier_dists)) if outlier_dists.size else 0.0,
        "top_outlier_center": top_center,
    }


def estimate_link_threshold(sheep: np.ndarray, dt: float) -> float:
    stride = max(1, int(round(5.0 / max(dt, EPS))))
    nn_values: list[float] = []
    for t in range(0, len(sheep), stride):
        pts = sheep[t]
        valid = np.all(np.isfinite(pts), axis=1)
        pts = pts[valid]
        if len(pts) < 3:
            continue
        nn = nearest_neighbor_distances(pts)
        nn_values.extend(nn[nn > EPS].tolist())
    median_nn = safe_median(nn_values, default=1.0)
    return float(np.clip(2.2 * median_nn, 1.25, 25.0))


def load_shoal_trials(root: Path) -> list[Trial]:
    zip_path = root / "external_data" / "Sheep dog data.zip"
    trials: list[Trial] = []
    with zipfile.ZipFile(zip_path) as z:
        names = [n for n in z.namelist() if n.endswith(".dat")]
        trial_ids = sorted({n.split("/", 1)[0] for n in names if "_dogtime/" in n})
        for trial_id in trial_ids:
            gps_names = [n for n in names if n.startswith(f"{trial_id}/gps/")]
            dog_names = sorted([n for n in gps_names if re.search(r"/G[^/]+\.dat$", n)])
            sheep_names = sorted([n for n in gps_names if re.search(r"/SH\d+_", n)])
            if not dog_names or not sheep_names:
                continue
            raw_tracks: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
            all_frames: list[np.ndarray] = []
            for name in sheep_names + dog_names[:1]:
                arr = np.loadtxt(z.open(name))
                frame, x, y = canonical_xy(arr)
                raw_tracks.append((frame, x, y))
                all_frames.append(frame)
            start = max(int(np.min(f)) for f in all_frames)
            end = min(int(np.max(f)) for f in all_frames)
            frames = np.arange(start, end + 1, dtype=int)
            pos = np.full((len(frames), len(raw_tracks), 2), np.nan, dtype=float)
            frame_to_idx = {int(f): i for i, f in enumerate(frames)}
            for j, (frame, x, y) in enumerate(raw_tracks):
                for f, xx, yy in zip(frame, x, y, strict=False):
                    idx = frame_to_idx.get(int(f))
                    if idx is not None:
                        pos[idx, j, 0] = xx
                        pos[idx, j, 1] = yy
            origin = np.nanmedian(pos[:, :, :], axis=(0, 1))
            pos = pos - origin[None, None, :]
            sheep = pos[:, : len(sheep_names), :]
            dog = pos[:, len(sheep_names), :]
            time_s = (frames - frames[0]).astype(float)
            dt = 1.0
            link = estimate_link_threshold(sheep, dt)
            trials.append(
                Trial(
                    dataset="SHOAL",
                    trial_id=trial_id,
                    time_s=time_s,
                    sheep=sheep,
                    dog=dog,
                    dt=dt,
                    link_threshold=link,
                    source=str(zip_path),
                )
            )
    return trials


def load_ovis_trials(root: Path) -> list[Trial]:
    mat = sio.loadmat(root / "main_text" / "sheep_all_dat.mat")
    dt = float(np.asarray(mat["dt"]).ravel()[0])
    no_evnts = int(np.asarray(mat["no_evnts"]).ravel()[0])
    trials: list[Trial] = []
    for ev in range(1, no_evnts + 1):
        key = f"pos_ev_{ev}"
        if key not in mat:
            continue
        pos = np.asarray(mat[key], dtype=float)
        sheep = np.moveaxis(pos[:14, :, :], 2, 0)
        dog = pos[14, :, :].T
        time_s = np.arange(sheep.shape[0], dtype=float) * dt
        link = estimate_link_threshold(sheep, dt)
        trials.append(
            Trial(
                dataset="Ovis",
                trial_id=f"event_{ev:02d}",
                time_s=time_s,
                sheep=sheep,
                dog=dog,
                dt=dt,
                link_threshold=link,
                source=str(root / "main_text" / "sheep_all_dat.mat"),
            )
        )
    return trials


def summarize_trial(trial: Trial) -> list[dict[str, object]]:
    return [frame_summary(trial.sheep[t], trial.link_threshold) for t in range(len(trial.time_s))]


def window_features(trial: Trial, summaries: list[dict[str, object]], start: int, end: int, duration_s: float) -> dict[str, object] | None:
    n_sheep = trial.sheep.shape[1]
    f_n = float(n_sheep ** (2.0 / 3.0))
    dog = trial.dog[start:end]
    sheep = trial.sheep[start:end]
    valid_dog = np.all(np.isfinite(dog), axis=1)
    valid_sheep_counts = np.sum(np.all(np.isfinite(sheep), axis=2), axis=1)
    coverage = float(np.mean(valid_dog & (valid_sheep_counts >= 0.85 * n_sheep)))
    if coverage < 0.80:
        return None

    local_summaries = summaries[start:end]
    core_centers = np.vstack([s["core"]["center"] for s in local_summaries]).astype(float)
    top_outlier_centers = np.vstack([s["top_outlier_center"] for s in local_summaries]).astype(float)
    core_radii = np.asarray([float(s["core"]["mean_radius"]) for s in local_summaries], dtype=float)
    core_max_radii = np.asarray([float(s["core"]["max_radius"]) for s in local_summaries], dtype=float)
    core_area = np.asarray([float(s["core"]["area"]) for s in local_summaries], dtype=float)
    anisotropy = np.asarray([float(s["core"]["anisotropy"]) for s in local_summaries], dtype=float)
    outlier_count = np.asarray([float(s["outlier_sheep_count"]) for s in local_summaries], dtype=float)
    outlier_group_count = np.asarray([float(s["outlier_group_count"]) for s in local_summaries], dtype=float)
    outlier_max_dist = np.asarray([float(s["outlier_max_dist"]) for s in local_summaries], dtype=float)

    core_good = np.all(np.isfinite(core_centers), axis=1)
    dog_good = np.all(np.isfinite(dog), axis=1)
    if np.mean(core_good & dog_good) < 0.80:
        return None

    edge = max(3, min(int(round(0.2 * (end - start))), (end - start) // 3))
    first = slice(0, edge)
    last = slice(end - start - edge, end - start)

    core_start = np.nanmean(core_centers[first], axis=0)
    core_end = np.nanmean(core_centers[last], axis=0)
    dog_to_core = norm(dog - core_centers, axis=1)
    dog_to_outlier = norm(dog - top_outlier_centers, axis=1)
    dog_to_outlier[~np.isfinite(dog_to_outlier)] = np.nan
    core_disp = float(np.linalg.norm(core_end - core_start))
    core_path = path_length(core_centers)
    dog_path = path_length(dog)
    sheep_paths = [path_length(sheep[:, i, :]) for i in range(n_sheep)]
    mean_sheep_path = float(np.nanmean(sheep_paths))
    initial_outlier = safe_mean(outlier_max_dist[first])
    final_outlier = safe_mean(outlier_max_dist[last])
    outlier_drop = initial_outlier - final_outlier
    initial_outlier_count = safe_mean(outlier_count[first])
    final_outlier_count = safe_mean(outlier_count[last])
    outlier_count_drop = initial_outlier_count - final_outlier_count
    dog_approach_core = safe_mean(dog_to_core[first]) - float(np.nanmin(dog_to_core))
    if np.any(np.isfinite(dog_to_outlier)):
        dog_approach_outlier = safe_mean(dog_to_outlier[first]) - float(np.nanmin(dog_to_outlier))
        min_dog_to_outlier = float(np.nanmin(dog_to_outlier))
        approach_idx = int(np.nanargmin(dog_to_outlier))
    else:
        dog_approach_outlier = 0.0
        min_dog_to_outlier = float("nan")
        approach_idx = edge
    approach_idx = int(np.clip(approach_idx, edge // 2, max(edge // 2, (end - start) - edge // 2 - 1)))
    approach_slice = slice(max(0, approach_idx - edge // 2), min(end - start, approach_idx + edge // 2 + 1))
    outlier_at_approach = safe_mean(outlier_max_dist[approach_slice])
    outlier_return_after_approach = outlier_at_approach - final_outlier
    outlier_peak_drop = float(np.nanmax(outlier_max_dist) - final_outlier) if np.any(np.isfinite(outlier_max_dist)) else 0.0
    outlier_count_at_approach = safe_mean(outlier_count[approach_slice])
    outlier_count_return_after_approach = outlier_count_at_approach - final_outlier_count

    direction = unit(core_end - core_start)
    rel_dog = dog - core_centers
    rel_dist = norm(rel_dog, axis=1)
    proj = np.sum(rel_dog * direction[None, :], axis=1)
    behind = proj < -0.25 * np.maximum(rel_dist, EPS)
    front = proj > 0.25 * np.maximum(rel_dist, EPS)
    side = ~(behind | front)
    valid_rel = np.isfinite(proj) & np.isfinite(rel_dist)
    if np.sum(valid_rel) == 0:
        behind_ratio = side_ratio = front_ratio = 0.0
    else:
        behind_ratio = float(np.mean(behind[valid_rel]))
        side_ratio = float(np.mean(side[valid_rel]))
        front_ratio = float(np.mean(front[valid_rel]))

    out_vec = top_outlier_centers - core_centers
    valid_out = np.all(np.isfinite(out_vec), axis=1) & np.all(np.isfinite(rel_dog), axis=1)
    if np.any(valid_out):
        dog_outlier_alignment = float(np.mean(np.sum(unit_rows(rel_dog[valid_out]) * unit_rows(out_vec[valid_out]), axis=1)))
    else:
        dog_outlier_alignment = 0.0

    core_step = norm(np.diff(core_centers, axis=0), axis=1) / max(trial.dt, EPS)
    dog_step = norm(np.diff(dog, axis=0), axis=1) / max(trial.dt, EPS)
    speed_corr = pearson(core_step, dog_step)

    recovery_signal = max(outlier_drop, outlier_return_after_approach, outlier_peak_drop, 0.0)
    flock_motion_over_fn = max(core_disp / f_n, recovery_signal / f_n, mean_sheep_path / f_n)
    influence_score = max(
        dog_approach_core / f_n,
        max(0.0, dog_approach_outlier) / f_n,
        abs(speed_corr),
        recovery_signal / f_n,
        core_disp / f_n,
    )
    dog_active = dog_path / f_n >= 0.45
    sheep_affected = flock_motion_over_fn >= 0.26
    dog_related = influence_score >= 0.22
    active = bool(dog_active and sheep_affected and dog_related)

    collect_recovery = max(outlier_return_after_approach, outlier_drop, outlier_peak_drop, 0.0)
    collect_evidence = (
        1.65 * max(0.0, outlier_return_after_approach / f_n)
        + 0.75 * max(0.0, outlier_peak_drop / f_n)
        + 0.95 * max(0.0, dog_approach_outlier / f_n)
        + 0.55 * (initial_outlier / f_n)
        + 0.35 * max(0.0, outlier_count_return_after_approach / n_sheep)
        + 0.35 * max(0.0, dog_outlier_alignment)
        - 0.42 * (core_disp / f_n)
    )
    drive_evidence = (
        1.25 * (core_disp / f_n)
        + 0.85 * behind_ratio
        + 0.45 * max(0.0, dog_approach_core / f_n)
        - 0.70 * max(0.0, collect_recovery / f_n)
        - 0.20 * (initial_outlier / f_n)
    )

    return {
        "dataset": trial.dataset,
        "trial_id": trial.trial_id,
        "source": trial.source,
        "start_idx": start,
        "end_idx": end,
        "start_s": float(trial.time_s[start]),
        "end_s": float(trial.time_s[end - 1]),
        "duration_s": float(duration_s),
        "dt": float(trial.dt),
        "n_sheep": int(n_sheep),
        "f_n": f_n,
        "link_threshold_m": float(trial.link_threshold),
        "coverage": coverage,
        "dog_path_over_fn": dog_path / f_n,
        "mean_sheep_path_over_fn": mean_sheep_path / f_n,
        "core_path_over_fn": core_path / f_n,
        "core_disp_over_fn": core_disp / f_n,
        "initial_outlier_count_frac": initial_outlier_count / n_sheep,
        "final_outlier_count_frac": final_outlier_count / n_sheep,
        "outlier_count_drop_frac": outlier_count_drop / n_sheep,
        "initial_outlier_max_over_fn": initial_outlier / f_n,
        "final_outlier_max_over_fn": final_outlier / f_n,
        "outlier_drop_over_fn": outlier_drop / f_n,
        "outlier_at_approach_over_fn": outlier_at_approach / f_n,
        "outlier_return_after_approach_over_fn": outlier_return_after_approach / f_n,
        "outlier_peak_drop_over_fn": outlier_peak_drop / f_n,
        "outlier_group_count_mean": safe_mean(outlier_group_count),
        "outlier_count_return_after_approach_frac": outlier_count_return_after_approach / n_sheep,
        "dog_approach_core_over_fn": dog_approach_core / f_n,
        "dog_approach_outlier_over_fn": dog_approach_outlier / f_n,
        "min_dog_to_core_over_fn": float(np.nanmin(dog_to_core)) / f_n,
        "min_dog_to_outlier_over_fn": min_dog_to_outlier / f_n if math.isfinite(min_dog_to_outlier) else 0.0,
        "behind_ratio": behind_ratio,
        "side_ratio": side_ratio,
        "front_ratio": front_ratio,
        "dog_outlier_alignment": dog_outlier_alignment,
        "core_radius_mean_over_fn": safe_mean(core_radii) / f_n,
        "core_max_radius_mean_over_fn": safe_mean(core_max_radii) / f_n,
        "core_area_mean_over_fn2": safe_mean(core_area) / (f_n * f_n),
        "core_area_change_over_fn2": (safe_mean(core_area[last]) - safe_mean(core_area[first])) / (f_n * f_n),
        "anisotropy_mean": safe_mean(anisotropy),
        "speed_corr": speed_corr,
        "flock_motion_over_fn": flock_motion_over_fn,
        "influence_score": influence_score,
        "dog_active": dog_active,
        "sheep_affected": sheep_affected,
        "dog_related": dog_related,
        "active": active,
        "collect_evidence": float(collect_evidence),
        "drive_evidence": float(drive_evidence),
    }


FEATURE_NAMES = [
    "dog_path_over_fn",
    "mean_sheep_path_over_fn",
    "core_path_over_fn",
    "core_disp_over_fn",
    "initial_outlier_count_frac",
    "outlier_count_drop_frac",
    "initial_outlier_max_over_fn",
    "outlier_drop_over_fn",
    "outlier_return_after_approach_over_fn",
    "outlier_peak_drop_over_fn",
    "outlier_count_return_after_approach_frac",
    "dog_approach_core_over_fn",
    "dog_approach_outlier_over_fn",
    "min_dog_to_core_over_fn",
    "min_dog_to_outlier_over_fn",
    "behind_ratio",
    "side_ratio",
    "front_ratio",
    "dog_outlier_alignment",
    "core_radius_mean_over_fn",
    "core_area_change_over_fn2",
    "anisotropy_mean",
    "speed_corr",
]

DOG_DRIVEN_THRESHOLDS = {
    "collect_min_dog_path_over_fn": 2.5,
    "collect_min_dog_approach_outlier_over_fn": 1.0,
    "collect_max_min_dog_to_outlier_over_fn": 2.5,
    "collect_min_initial_outlier_max_over_fn": 0.6,
    "collect_min_recovery_over_fn": 0.4,
    "drive_min_dog_path_over_fn": 1.0,
    "drive_min_core_disp_over_fn": 0.5,
    "drive_min_behind_ratio": 0.70,
}


def assign_dog_driven_behavior(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    positive_recovery = np.maximum(
        out["outlier_drop_over_fn"].clip(lower=0).to_numpy(dtype=float),
        out["outlier_return_after_approach_over_fn"].clip(lower=0).to_numpy(dtype=float),
    )
    out["dog_driven_outlier_recovery_over_fn"] = positive_recovery
    collect = (
        (out["dog_path_over_fn"] >= DOG_DRIVEN_THRESHOLDS["collect_min_dog_path_over_fn"])
        & (out["dog_approach_outlier_over_fn"] >= DOG_DRIVEN_THRESHOLDS["collect_min_dog_approach_outlier_over_fn"])
        & (out["min_dog_to_outlier_over_fn"] <= DOG_DRIVEN_THRESHOLDS["collect_max_min_dog_to_outlier_over_fn"])
        & (out["initial_outlier_max_over_fn"] >= DOG_DRIVEN_THRESHOLDS["collect_min_initial_outlier_max_over_fn"])
        & (out["dog_driven_outlier_recovery_over_fn"] >= DOG_DRIVEN_THRESHOLDS["collect_min_recovery_over_fn"])
    )
    drive = (
        (out["dog_path_over_fn"] >= DOG_DRIVEN_THRESHOLDS["drive_min_dog_path_over_fn"])
        & (out["core_disp_over_fn"] >= DOG_DRIVEN_THRESHOLDS["drive_min_core_disp_over_fn"])
        & (out["behind_ratio"] >= DOG_DRIVEN_THRESHOLDS["drive_min_behind_ratio"])
        & (~collect)
    )
    out["dog_driven_behavior"] = "ambiguous"
    out.loc[drive, "dog_driven_behavior"] = "drive"
    out.loc[collect, "dog_driven_behavior"] = "collect"
    return out


def extract_windows(trials: list[Trial]) -> tuple[pd.DataFrame, dict[str, list[dict[str, object]]]]:
    rows: list[dict[str, object]] = []
    summaries_by_key: dict[str, list[dict[str, object]]] = {}
    for trial in trials:
        key = f"{trial.dataset}:{trial.trial_id}"
        summaries = summarize_trial(trial)
        summaries_by_key[key] = summaries
        if trial.dt <= 0.2:
            durations = [8.0, 12.0, 16.0]
            stride_s = 2.0
        else:
            durations = [45.0, 60.0, 90.0]
            stride_s = 5.0
        stride = max(1, int(round(stride_s / trial.dt)))
        for duration_s in durations:
            width = max(8, int(round(duration_s / trial.dt)))
            if width >= len(trial.time_s):
                continue
            for start in range(0, len(trial.time_s) - width + 1, stride):
                row = window_features(trial, summaries, start, start + width, duration_s)
                if row is not None:
                    rows.append(row)
    return pd.DataFrame(rows), summaries_by_key


def robust_matrix(df: pd.DataFrame, features: list[str], group_col: str | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = df[features].to_numpy(dtype=float)
    if group_col is None or group_col not in df.columns:
        low = np.nanquantile(x, 0.01, axis=0)
        high = np.nanquantile(x, 0.99, axis=0)
        x_clip = np.clip(x, low, high)
        med = np.nanmedian(x_clip, axis=0)
        iqr = np.nanquantile(x_clip, 0.75, axis=0) - np.nanquantile(x_clip, 0.25, axis=0)
        iqr = np.maximum(iqr, 0.05)
        z = (x_clip - med) / iqr
    else:
        z = np.zeros_like(x, dtype=float)
        centers = []
        scales = []
        for group in sorted(df[group_col].astype(str).unique()):
            mask = df[group_col].astype(str).to_numpy() == group
            xg = x[mask]
            low = np.nanquantile(xg, 0.01, axis=0)
            high = np.nanquantile(xg, 0.99, axis=0)
            xg = np.clip(xg, low, high)
            med_g = np.nanmedian(xg, axis=0)
            iqr_g = np.nanquantile(xg, 0.75, axis=0) - np.nanquantile(xg, 0.25, axis=0)
            iqr_g = np.maximum(iqr_g, 0.05)
            z[mask] = (xg - med_g) / iqr_g
            centers.append(med_g)
            scales.append(iqr_g)
        med = np.mean(np.vstack(centers), axis=0)
        iqr = np.mean(np.vstack(scales), axis=0)
    z[~np.isfinite(z)] = 0.0
    return z, med, iqr


def kmeans(x: np.ndarray, k: int, seed: int, n_init: int = 40, max_iter: int = 150) -> tuple[np.ndarray, np.ndarray, float]:
    rng = np.random.default_rng(seed)
    best_labels = None
    best_centers = None
    best_inertia = float("inf")
    n = len(x)
    for _ in range(n_init):
        centers = x[rng.choice(n, size=k, replace=False)].copy()
        labels = np.zeros(n, dtype=int)
        for _it in range(max_iter):
            d = np.sum((x[:, None, :] - centers[None, :, :]) ** 2, axis=2)
            new_labels = np.argmin(d, axis=1)
            if np.array_equal(new_labels, labels) and _it > 0:
                break
            labels = new_labels
            for c in range(k):
                mask = labels == c
                if np.any(mask):
                    centers[c] = np.mean(x[mask], axis=0)
                else:
                    centers[c] = x[rng.integers(0, n)]
        inertia = float(np.sum(np.min(np.sum((x[:, None, :] - centers[None, :, :]) ** 2, axis=2), axis=1)))
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels.copy()
            best_centers = centers.copy()
    return best_labels, best_centers, best_inertia


def silhouette_score(x: np.ndarray, labels: np.ndarray) -> float:
    labels = np.asarray(labels)
    uniq = np.unique(labels)
    if len(uniq) < 2 or len(x) < 3:
        return 0.0
    rng = np.random.default_rng(RNG_SEED)
    idx = np.arange(len(x))
    if len(idx) > 2500:
        idx = np.sort(rng.choice(idx, size=2500, replace=False))
    xs = x[idx]
    labs = labels[idx]
    d = norm(xs[:, None, :] - xs[None, :, :], axis=2)
    scores = []
    for i in range(len(xs)):
        same = labs == labs[i]
        if np.sum(same) <= 1:
            continue
        a = float(np.mean(d[i, same & (np.arange(len(xs)) != i)]))
        b = min(float(np.mean(d[i, labs == c])) for c in uniq if c != labs[i] and np.any(labs == c))
        scores.append((b - a) / max(a, b, EPS))
    return float(np.mean(scores)) if scores else 0.0


def davies_bouldin(x: np.ndarray, labels: np.ndarray, centers: np.ndarray) -> float:
    uniq = np.unique(labels)
    if len(uniq) < 2:
        return 0.0
    scat = []
    for c in uniq:
        pts = x[labels == c]
        scat.append(float(np.mean(norm(pts - centers[c], axis=1))) if len(pts) else 0.0)
    scat = np.asarray(scat)
    db_vals = []
    for i, ci in enumerate(uniq):
        ratios = []
        for j, cj in enumerate(uniq):
            if i == j:
                continue
            dist = float(np.linalg.norm(centers[ci] - centers[cj]))
            ratios.append((scat[i] + scat[j]) / max(dist, EPS))
        db_vals.append(max(ratios))
    return float(np.mean(db_vals))


def calinski_harabasz(x: np.ndarray, labels: np.ndarray, centers: np.ndarray) -> float:
    n = len(x)
    uniq = np.unique(labels)
    k = len(uniq)
    if k < 2 or n <= k:
        return 0.0
    overall = np.mean(x, axis=0)
    between = 0.0
    within = 0.0
    for c in uniq:
        pts = x[labels == c]
        between += len(pts) * float(np.sum((centers[c] - overall) ** 2))
        within += float(np.sum((pts - centers[c]) ** 2))
    return float((between / (k - 1)) / max(within / (n - k), EPS))


def adjusted_rand_index(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a)
    b = np.asarray(b)
    if len(a) != len(b) or len(a) == 0:
        return 0.0
    _, ai = np.unique(a, return_inverse=True)
    _, bi = np.unique(b, return_inverse=True)
    tab = np.zeros((ai.max() + 1, bi.max() + 1), dtype=np.int64)
    for x_idx, y_idx in zip(ai, bi, strict=False):
        tab[x_idx, y_idx] += 1

    def comb2(v: np.ndarray) -> float:
        v = np.asarray(v, dtype=float)
        return float(np.sum(v * (v - 1.0) / 2.0))

    nij = comb2(tab)
    ai_sum = comb2(tab.sum(axis=1))
    bj_sum = comb2(tab.sum(axis=0))
    total = len(a) * (len(a) - 1.0) / 2.0
    if total <= EPS:
        return 0.0
    expected = ai_sum * bj_sum / total
    max_index = 0.5 * (ai_sum + bj_sum)
    return float((nij - expected) / max(max_index - expected, EPS))


def bootstrap_k_stability(x: np.ndarray, k_values: Iterable[int], reps: int = 24, sample_frac: float = 0.72) -> list[dict[str, object]]:
    rng = np.random.default_rng(RNG_SEED + 991)
    rows: list[dict[str, object]] = []
    n = len(x)
    sample_n = max(12, int(round(sample_frac * n)))
    full_labels: dict[int, np.ndarray] = {}
    for k in k_values:
        labels, _centers, _inertia = kmeans(x, k=k, seed=RNG_SEED + 300 + k, n_init=30)
        full_labels[k] = labels
    for k in k_values:
        scores: list[float] = []
        for rep in range(reps):
            idx = np.sort(rng.choice(n, size=sample_n, replace=False))
            labs, _centers, _inertia = kmeans(x[idx], k=k, seed=RNG_SEED + 5000 + 37 * rep + k, n_init=18)
            scores.append(adjusted_rand_index(full_labels[k][idx], labs))
        rows.append(
            {
                "k": int(k),
                "mean_bootstrap_ari": float(np.mean(scores)),
                "sd_bootstrap_ari": float(np.std(scores)),
                "min_bootstrap_ari": float(np.min(scores)),
                "max_bootstrap_ari": float(np.max(scores)),
            }
        )
    return rows


def pca2(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    xc = x - np.mean(x, axis=0)
    _, s, vt = np.linalg.svd(xc, full_matrices=False)
    scores = xc @ vt[:2].T
    ratio = (s[:2] ** 2) / max(float(np.sum(s**2)), EPS)
    return scores, ratio


def fit_clusters(active_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, object], np.ndarray, np.ndarray]:
    x, center, scale = robust_matrix(active_df, FEATURE_NAMES, group_col="dataset")
    quality_rows = []
    fits: dict[int, tuple[np.ndarray, np.ndarray, float]] = {}
    for k in range(2, 7):
        labels, centers, inertia = kmeans(x, k=k, seed=RNG_SEED + k)
        fits[k] = (labels, centers, inertia)
        counts = np.asarray([np.sum(labels == c) for c in range(k)], dtype=float)
        quality_rows.append(
            {
                "k": k,
                "inertia": inertia,
                "silhouette": silhouette_score(x, labels),
                "davies_bouldin": davies_bouldin(x, labels, centers),
                "calinski_harabasz": calinski_harabasz(x, labels, centers),
                "min_cluster_ratio": float(np.min(counts) / len(labels)),
            }
        )
    labels2, centers2, _ = fits[2]
    df = active_df.copy()
    df["cluster_id"] = labels2
    semantic = df.groupby("cluster_id")[["collect_evidence", "drive_evidence"] + FEATURE_NAMES].mean()
    collect_cluster = int((semantic["collect_evidence"] - semantic["drive_evidence"]).idxmax())
    df["behavior"] = np.where(df["cluster_id"] == collect_cluster, "collect", "drive")
    scores, ratio = pca2(x)
    df["pca1"] = scores[:, 0]
    df["pca2"] = scores[:, 1]
    labels3, _centers3, _ = fits[3]
    k3 = active_df.copy()
    k3["cluster_id"] = labels3
    k3_semantic = k3.groupby("cluster_id").agg(
        windows=("cluster_id", "count"),
        mean_collect_evidence=("collect_evidence", "mean"),
        mean_drive_evidence=("drive_evidence", "mean"),
        mean_outlier_return_after_approach=("outlier_return_after_approach_over_fn", "mean"),
        mean_outlier_peak_drop=("outlier_peak_drop_over_fn", "mean"),
        mean_dog_approach_outlier=("dog_approach_outlier_over_fn", "mean"),
        mean_core_disp=("core_disp_over_fn", "mean"),
        mean_behind=("behind_ratio", "mean"),
    )
    k3_vs_behavior = pd.crosstab(pd.Series(labels3, name="k3_cluster"), df["behavior"]).reset_index()
    stability = bootstrap_k_stability(x, range(2, 7))
    meta = {
        "feature_names": FEATURE_NAMES,
        "robust_center": center.tolist(),
        "robust_scale": scale.tolist(),
        "collect_cluster": collect_cluster,
        "pca_explained_ratio": ratio.tolist(),
        "quality": quality_rows,
        "bootstrap_stability": stability,
        "cluster_semantic_means": semantic.reset_index().to_dict(orient="records"),
        "k3_semantic_means": k3_semantic.reset_index().to_dict(orient="records"),
        "k3_vs_k2_behavior": k3_vs_behavior.to_dict(orient="records"),
    }
    return df, meta, x, centers2


def evaluate_behavior_partition(df: pd.DataFrame, feature_names: list[str]) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    x, _, _ = robust_matrix(df, feature_names, group_col="dataset")
    quality_rows: list[dict[str, object]] = []
    cross_rows: list[dict[str, object]] = []
    for k in range(2, 7):
        labels, centers, inertia = kmeans(x, k=k, seed=RNG_SEED + 700 + k)
        counts = np.asarray([np.sum(labels == c) for c in range(k)], dtype=float)
        quality_rows.append(
            {
                "k": k,
                "inertia": inertia,
                "silhouette": silhouette_score(x, labels),
                "davies_bouldin": davies_bouldin(x, labels, centers),
                "calinski_harabasz": calinski_harabasz(x, labels, centers),
                "min_cluster_ratio": float(np.min(counts) / len(labels)),
            }
        )
        if k == 2:
            cross = pd.crosstab(pd.Series(labels, name="cluster_id"), df["behavior"]).reset_index()
            cross_rows = cross.to_dict(orient="records")
    return quality_rows, cross_rows


def make_balanced_labeled(labeled: pd.DataFrame) -> pd.DataFrame:
    collect = labeled[labeled["behavior"] == "collect"]
    drive = labeled[labeled["behavior"] == "drive"]
    if len(collect) == 0 or len(drive) == 0:
        return labeled.copy()
    n = min(len(collect), len(drive))
    drive_sample = drive.sample(n=n, random_state=RNG_SEED)
    collect_sample = collect.sample(n=n, random_state=RNG_SEED)
    return pd.concat([collect_sample, drive_sample], axis=0).sample(frac=1.0, random_state=RNG_SEED).reset_index(drop=True)


def add_ellipse(ax, ell: dict[str, object], color: str, lw: float = 2.0, alpha: float = 0.18, label: str | None = None) -> None:
    center = np.asarray(ell["center"], dtype=float)
    if not np.all(np.isfinite(center)):
        return
    width = max(float(ell["width"]), 0.15)
    height = max(float(ell["height"]), 0.15)
    patch = Ellipse(
        xy=center,
        width=width,
        height=height,
        angle=float(ell["angle"]),
        facecolor=color,
        edgecolor=color,
        lw=lw,
        alpha=alpha,
        label=label,
    )
    ax.add_patch(patch)


def plot_quality(quality: list[dict[str, object]], out: Path) -> None:
    ks = [int(r["k"]) for r in quality]
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 7.0), constrained_layout=True)
    plots = [
        ("silhouette", "Silhouette (higher better)"),
        ("davies_bouldin", "Davies-Bouldin (lower better)"),
        ("calinski_harabasz", "Calinski-Harabasz (higher better)"),
        ("min_cluster_ratio", "Min cluster ratio"),
    ]
    for ax, (key, title) in zip(axes.ravel(), plots, strict=False):
        ax.plot(ks, [float(r[key]) for r in quality], marker="o", color="#2f6f9f")
        ax.set_xlabel("K")
        ax.set_title(title)
        ax.grid(alpha=0.25)
    fig.savefig(out, dpi=220)
    plt.close(fig)


def plot_stability(stability: list[dict[str, object]], out: Path) -> None:
    df = pd.DataFrame(stability)
    fig, ax = plt.subplots(figsize=(7.2, 4.4), constrained_layout=True)
    ax.errorbar(df["k"], df["mean_bootstrap_ari"], yerr=df["sd_bootstrap_ari"], marker="o", color="#2f6f9f", capsize=4)
    ax.set_xlabel("K")
    ax.set_ylabel("Bootstrap ARI vs full-data clustering")
    ax.set_title("Cluster stability under subsampling")
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.22)
    fig.savefig(out, dpi=220)
    plt.close(fig)


def plot_k3_diagnostic(k3_rows: list[dict[str, object]], out: Path) -> None:
    df = pd.DataFrame(k3_rows).sort_values("cluster_id")
    cols = [
        "mean_collect_evidence",
        "mean_drive_evidence",
        "mean_outlier_return_after_approach",
        "mean_outlier_peak_drop",
        "mean_dog_approach_outlier",
        "mean_core_disp",
        "mean_behind",
    ]
    mat = df[cols].to_numpy(dtype=float)
    med = np.median(mat, axis=0)
    iqr = np.quantile(mat, 0.75, axis=0) - np.quantile(mat, 0.25, axis=0)
    z = (mat - med) / np.maximum(iqr, 0.05)
    fig, ax = plt.subplots(figsize=(10.0, 3.6), constrained_layout=True)
    im = ax.imshow(z, aspect="auto", cmap="coolwarm", vmin=-1.6, vmax=1.6)
    fig.colorbar(im, ax=ax, label="robust-scaled K=3 mean")
    ylabels = [f"k3={int(r.cluster_id)} n={int(r.windows)}" for r in df.itertuples(index=False)]
    ax.set_yticks(range(len(df)), ylabels)
    ax.set_xticks(range(len(cols)), cols, rotation=45, ha="right")
    ax.set_title("K=3 diagnostic: third cluster as subtype check")
    fig.savefig(out, dpi=220)
    plt.close(fig)


def plot_pca(df: pd.DataFrame, meta: dict[str, object], out: Path) -> None:
    color = df["behavior"].map({"drive": "#2f6f9f", "collect": "#d95f02"}).to_numpy()
    markers = {"SHOAL": "o", "Ovis": "s"}
    fig, ax = plt.subplots(figsize=(8.2, 6.2), constrained_layout=True)
    for dataset, marker in markers.items():
        mask = df["dataset"] == dataset
        ax.scatter(df.loc[mask, "pca1"], df.loc[mask, "pca2"], c=color[mask.to_numpy()], s=16, alpha=0.60, marker=marker, label=dataset)
    ratio = meta["pca_explained_ratio"]
    ax.set_xlabel(f"PCA 1 ({ratio[0] * 100:.1f}%)")
    ax.set_ylabel(f"PCA 2 ({ratio[1] * 100:.1f}%)")
    ax.set_title("K=2 clustering on low-dimensional trajectory windows")
    ax.grid(alpha=0.18)
    ax.legend()
    fig.savefig(out, dpi=220)
    plt.close(fig)


def plot_heatmap(df: pd.DataFrame, out: Path) -> None:
    z, _, _ = robust_matrix(df, FEATURE_NAMES, group_col="dataset")
    tmp = pd.DataFrame(z, columns=FEATURE_NAMES)
    tmp["behavior"] = df["behavior"].to_numpy()
    means = tmp.groupby("behavior")[FEATURE_NAMES].mean().reindex(["drive", "collect"])
    fig, ax = plt.subplots(figsize=(13.5, 4.2), constrained_layout=True)
    im = ax.imshow(means.to_numpy(), aspect="auto", cmap="coolwarm", vmin=-1.5, vmax=1.5)
    fig.colorbar(im, ax=ax, label="robust-scaled mean")
    ax.set_yticks(range(len(means.index)), means.index)
    ax.set_xticks(range(len(FEATURE_NAMES)), FEATURE_NAMES, rotation=60, ha="right")
    ax.set_title("Cluster feature signatures")
    fig.savefig(out, dpi=220)
    plt.close(fig)


def plot_distributions(df: pd.DataFrame, out: Path) -> None:
    keys = [
        "outlier_return_after_approach_over_fn",
        "outlier_peak_drop_over_fn",
        "dog_approach_outlier_over_fn",
        "core_disp_over_fn",
        "behind_ratio",
        "initial_outlier_max_over_fn",
    ]
    fig, axes = plt.subplots(2, 3, figsize=(12.0, 6.2), constrained_layout=True)
    for ax, key in zip(axes.ravel(), keys, strict=False):
        for behavior, color in [("drive", "#2f6f9f"), ("collect", "#d95f02")]:
            vals = df.loc[df["behavior"] == behavior, key].to_numpy(dtype=float)
            ax.hist(vals[np.isfinite(vals)], bins=28, alpha=0.50, color=color, label=behavior, density=True)
        ax.set_title(key)
        ax.grid(alpha=0.20)
    axes[0, 0].legend()
    fig.savefig(out, dpi=220)
    plt.close(fig)


def make_trial_index(trials: list[Trial]) -> dict[tuple[str, str], Trial]:
    return {(t.dataset, t.trial_id): t for t in trials}


def snapshot_indices(start: int, end: int) -> list[int]:
    return [start, (start + end) // 2, end - 1]


def plot_example(row: pd.Series, trial: Trial, summaries: list[dict[str, object]], out: Path) -> None:
    start = int(row["start_idx"])
    end = int(row["end_idx"])
    fig = plt.figure(figsize=(12, 4.8), constrained_layout=True)
    gs = fig.add_gridspec(1, 4, width_ratios=[1.25, 1.0, 1.0, 1.0])
    ax0 = fig.add_subplot(gs[0, 0])
    sheep = trial.sheep[start:end]
    dog = trial.dog[start:end]
    core_centers = np.vstack([s["core"]["center"] for s in summaries[start:end]])
    top_out = np.vstack([s["top_outlier_center"] for s in summaries[start:end]])
    ax0.plot(core_centers[:, 0], core_centers[:, 1], color="#2f6f9f", lw=2.0, label="core")
    if np.any(np.isfinite(top_out)):
        ax0.plot(top_out[:, 0], top_out[:, 1], color="#d95f02", lw=1.5, label="top outlier")
    ax0.plot(dog[:, 0], dog[:, 1], color="#c51b29", lw=2.0, label="dog")
    ax0.scatter(sheep[0, :, 0], sheep[0, :, 1], s=10, color="#9e9e9e", alpha=0.6)
    ax0.set_title(f"{row['behavior']} trajectory\n{row['dataset']} {row['trial_id']}")
    ax0.axis("equal")
    ax0.grid(alpha=0.15)
    ax0.legend(fontsize=7)
    for pane, t_abs in enumerate(snapshot_indices(start, end), start=1):
        ax = fig.add_subplot(gs[0, pane])
        pts = trial.sheep[t_abs]
        dog_pos = trial.dog[t_abs]
        summary = summaries[t_abs]
        ax.scatter(pts[:, 0], pts[:, 1], s=16, color="#9e9e9e", alpha=0.72)
        ax.scatter([dog_pos[0]], [dog_pos[1]], s=42, color="#c51b29", marker="*", label="dog")
        add_ellipse(ax, summary["core"], "#2f6f9f", alpha=0.20, label="core")
        for outlier in summary["outliers"][:OUTLIER_KMAX]:
            add_ellipse(ax, outlier, "#d95f02", alpha=0.22)
        ax.set_title(f"t={trial.time_s[t_abs]:.1f}s")
        ax.axis("equal")
        ax.grid(alpha=0.15)
    fig.savefig(out, dpi=220)
    plt.close(fig)


def animate_lowdim(row: pd.Series, trial: Trial, summaries: list[dict[str, object]], out: Path) -> str:
    start = int(row["start_idx"])
    end = int(row["end_idx"])
    stride = max(1, int(round(1.0 / trial.dt)))
    frames = list(range(start, end, stride))
    if len(frames) > 120:
        step = math.ceil(len(frames) / 120)
        frames = frames[::step]
    all_pts = trial.sheep[start:end].reshape(-1, 2)
    dog = trial.dog[start:end]
    finite = np.all(np.isfinite(all_pts), axis=1)
    finite_dog = np.all(np.isfinite(dog), axis=1)
    pts = np.vstack([all_pts[finite], dog[finite_dog]])
    lo = np.nanmin(pts, axis=0) - 4.0
    hi = np.nanmax(pts, axis=0) + 4.0
    fig, ax = plt.subplots(figsize=(6.5, 5.5), constrained_layout=True)

    def draw(t_abs: int) -> None:
        ax.clear()
        summary = summaries[t_abs]
        sheep_pts = trial.sheep[t_abs]
        dog_pos = trial.dog[t_abs]
        ax.scatter(sheep_pts[:, 0], sheep_pts[:, 1], s=13, color="#bdbdbd", alpha=0.65)
        add_ellipse(ax, summary["core"], "#2f6f9f", alpha=0.18, label="core")
        for outlier in summary["outliers"][:OUTLIER_KMAX]:
            add_ellipse(ax, outlier, "#d95f02", alpha=0.22)
        ax.scatter([dog_pos[0]], [dog_pos[1]], s=55, color="#c51b29", marker="*", label="dog")
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=0.15)
        ax.set_title(f"{row['behavior']} low-dimensional flock: {row['dataset']} {row['trial_id']} t={trial.time_s[t_abs]:.1f}s")
        ax.legend(loc="upper right", fontsize=8)

    anim = FuncAnimation(fig, draw, frames=frames, interval=120)
    try:
        anim.save(out, fps=8, dpi=160)
        plt.close(fig)
        return str(out)
    except Exception:
        fallback = out.with_suffix(".png")
        draw(frames[0])
        fig.savefig(fallback, dpi=220)
        plt.close(fig)
        return str(fallback)


def select_examples(df: pd.DataFrame, behavior: str, n: int = 5) -> pd.DataFrame:
    sub = df[df["behavior"] == behavior].copy()
    if behavior == "collect":
        sub["rank_score"] = (
            1.8 * sub["outlier_return_after_approach_over_fn"]
            + 1.2 * sub["outlier_drop_over_fn"]
            + 0.9 * sub["outlier_peak_drop_over_fn"]
            + sub["dog_approach_outlier_over_fn"]
            + 0.7 * sub["initial_outlier_max_over_fn"]
            - 0.3 * sub["min_dog_to_outlier_over_fn"]
        )
    else:
        sub["rank_score"] = (
            1.2 * sub["core_disp_over_fn"]
            + sub["behind_ratio"]
            + 0.3 * sub["dog_approach_core_over_fn"]
            - 0.3 * sub["outlier_drop_over_fn"].clip(lower=0)
        )
    sub = sub.sort_values("rank_score", ascending=False)
    selected = []
    used_intervals: dict[tuple[str, str], list[tuple[float, float]]] = {}
    for _, row in sub.iterrows():
        key = (str(row["dataset"]), str(row["trial_id"]))
        start_s = float(row["start_s"])
        end_s = float(row["end_s"])
        overlaps = False
        for prev_start, prev_end in used_intervals.get(key, []):
            inter = max(0.0, min(end_s, prev_end) - max(start_s, prev_start))
            shorter = max(EPS, min(end_s - start_s, prev_end - prev_start))
            if inter / shorter > 0.20:
                overlaps = True
                break
        if overlaps:
            continue
        used_intervals.setdefault(key, []).append((start_s, end_s))
        selected.append(row)
        if len(selected) >= n:
            break
    return pd.DataFrame(selected)


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def behavior_effect_sizes(labeled: pd.DataFrame) -> pd.DataFrame:
    keys = [
        "outlier_return_after_approach_over_fn",
        "outlier_peak_drop_over_fn",
        "dog_approach_outlier_over_fn",
        "min_dog_to_outlier_over_fn",
        "initial_outlier_max_over_fn",
        "core_disp_over_fn",
        "behind_ratio",
        "drive_evidence",
        "collect_evidence",
    ]
    rows = []
    collect = labeled[labeled["behavior"] == "collect"]
    drive = labeled[labeled["behavior"] == "drive"]
    for key in keys:
        a = collect[key].to_numpy(dtype=float)
        b = drive[key].to_numpy(dtype=float)
        a = a[np.isfinite(a)]
        b = b[np.isfinite(b)]
        pooled = math.sqrt(((len(a) - 1) * float(np.var(a, ddof=1)) + (len(b) - 1) * float(np.var(b, ddof=1))) / max(len(a) + len(b) - 2, 1))
        rows.append(
            {
                "feature": key,
                "collect_mean": float(np.mean(a)) if len(a) else 0.0,
                "drive_mean": float(np.mean(b)) if len(b) else 0.0,
                "collect_minus_drive": float(np.mean(a) - np.mean(b)) if len(a) and len(b) else 0.0,
                "cohens_d_collect_minus_drive": float((np.mean(a) - np.mean(b)) / max(pooled, EPS)) if len(a) and len(b) else 0.0,
            }
        )
    return pd.DataFrame(rows)


def write_report(out_dir: Path, all_df: pd.DataFrame, active_df: pd.DataFrame, labeled: pd.DataFrame, meta: dict[str, object], examples: pd.DataFrame) -> None:
    quality = pd.DataFrame(meta["quality"])
    stability = pd.DataFrame(meta["bootstrap_stability"])
    k3_diag = pd.DataFrame(meta["k3_semantic_means"])
    k3_cross = pd.DataFrame(meta["k3_vs_k2_behavior"])
    strict_quality = pd.DataFrame(meta["dog_driven_quality"])
    strict_cross = pd.DataFrame(meta["dog_driven_k2_cross"])
    effects = behavior_effect_sizes(labeled)
    dataset_counts = labeled.groupby(["dataset", "behavior"]).size().unstack(fill_value=0)
    active_counts = active_df["dog_driven_behavior"].value_counts().rename_axis("label").reset_index(name="windows")
    balanced_counts = pd.read_csv(out_dir / "balanced_labeled_windows.csv")["behavior"].value_counts().rename_axis("behavior").reset_index(name="windows")
    summary = labeled.groupby("behavior").agg(
        windows=("behavior", "count"),
        mean_collect_evidence=("collect_evidence", "mean"),
        mean_drive_evidence=("drive_evidence", "mean"),
        mean_outlier_drop=("outlier_drop_over_fn", "mean"),
        mean_outlier_return_after_approach=("outlier_return_after_approach_over_fn", "mean"),
        mean_outlier_peak_drop=("outlier_peak_drop_over_fn", "mean"),
        mean_core_disp=("core_disp_over_fn", "mean"),
        mean_behind=("behind_ratio", "mean"),
    )
    lines = [
        "# Collect/Drive Trajectory Behavior Analysis",
        "",
        "## Data Used",
        "",
        "- SHOAL GPS trajectories: 3 trials, 46 sheep + dog.",
        "- Ovis/UWB trajectories: 9 events, 14 sheep + dog. Human/shepherd track is ignored.",
        "- DORIS and augmented herding data are retained as raw visual datasets but excluded from trajectory behavior clustering because they do not provide comparable sheep-dog trajectory strategy data.",
        "",
        "## Filtering",
        "",
        f"- scanned windows: `{len(all_df)}`",
        f"- active dog-influenced windows retained before strict labeling: `{len(active_df)}`",
        f"- high-confidence dog-driven collect/drive windows retained for classifier training: `{len(labeled)}`",
        f"- balanced classifier table size: `{int(balanced_counts['windows'].sum())}`",
        "- active windows require dog movement, sheep/core or outlier response, and a dog-related approach/correlation signal.",
        "- strict collect additionally requires dog movement, dog approach to an outlier, small dog-outlier closest distance, an initial outlier, and outlier recovery after/during dog approach.",
        "- ambiguous windows are kept in `active_windows_with_ambiguous.csv` but excluded from `labeled_windows.csv`.",
        "",
        active_counts.to_markdown(index=False),
        "",
        "Balanced table counts:",
        "",
        balanced_counts.to_markdown(index=False),
        "",
        "Strict thresholds:",
        "",
        pd.DataFrame([DOG_DRIVEN_THRESHOLDS]).to_markdown(index=False),
        "",
        "## K Selection",
        "",
        "Unsupervised K on all active windows, before removing ambiguous windows:",
        "",
        quality.to_markdown(index=False),
        "",
        "Bootstrap stability under 72% subsampling:",
        "",
        stability.to_markdown(index=False),
        "",
        "Important interpretation: all-active unsupervised clustering alone is not sufficient to prove collect/drive, because some outlier-recovery windows are sheep-driven rather than dog-driven.",
        "",
        "K=3 semantic diagnostic:",
        "",
        k3_diag.to_markdown(index=False),
        "",
        "K=3 versus K=2 behavior labels:",
        "",
        k3_cross.to_markdown(index=False),
        "",
        "K selection after strict dog-driven labeling and ambiguous removal:",
        "",
        strict_quality.to_markdown(index=False),
        "",
        "K=2 clusters versus strict dog-driven labels:",
        "",
        strict_cross.to_markdown(index=False),
        "",
        "Conclusion: after removing ambiguous/self-recovery windows, the retained data form a useful high-confidence collect/drive training set by interpretable dog-action criteria. However, KMeans on the imbalanced retained windows does not by itself recover the collect/drive labels; its K=2 split mainly isolates a small drive subtype. Therefore the strongest defensible claim is not pure unsupervised proof of collect/drive, but a dog-driven geometric labeling rule supported by clear feature contrasts. The ambiguous class is intentionally excluded.",
        "",
        "## K=2 Behavior Summary",
        "",
        summary.to_markdown(),
        "",
        "Key effect sizes (positive means collect > drive):",
        "",
        effects.to_markdown(index=False),
        "",
        "Counts by dataset:",
        "",
        dataset_counts.to_markdown(),
        "",
        "Collect windows are characterized by stronger dog approach to outliers and positive outlier return/reduction after the dog's closest approach. Drive windows are characterized by the dog staying behind the main flock and larger coherent main-flock displacement.",
        "",
        "## Main Outputs",
        "",
        "- `labeled_windows.csv`: high-confidence collect/drive labels, still imbalanced.",
        "- `balanced_labeled_windows.csv`: drive down-sampled to match collect for classifier training.",
        "- `all_window_features.csv`: all scanned usable windows, including inactive/noisy windows.",
        "- `cluster_quality.png`: K=2..6 quality metrics.",
        "- `cluster_stability.png`: bootstrap stability of K=2..6.",
        "- `k3_semantic_diagnostic.png`: visual check that K=3 mainly splits a subtype.",
        "- `pca_k2_clusters.png`: K=2 cluster scatter.",
        "- `cluster_feature_heatmap.png`: feature signatures.",
        "- `behavior_feature_distributions.png`: key feature distributions.",
        "- `examples/*.png`: five collect and five drive instances.",
        "- `lowdim_animations/*.mp4`: low-dimensional ellipse animations for five collect and five drive windows.",
        "",
        "## Caveat",
        "",
        "The labels are unsupervised cluster labels interpreted after clustering. They are suitable as data-driven weak labels for classifier training, but they are not hand-annotated ground truth.",
        "",
    ]
    (out_dir / "ANALYSIS_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    examples.to_csv(out_dir / "selected_examples.csv", index=False)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out_dir = root / "trajectory_behavior_analysis" / "outputs"
    examples_dir = out_dir / "examples"
    anim_dir = out_dir / "lowdim_animations"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    examples_dir.mkdir(parents=True, exist_ok=True)
    anim_dir.mkdir(parents=True, exist_ok=True)

    trials = load_shoal_trials(root) + load_ovis_trials(root)
    windows, summaries_by_key = extract_windows(trials)
    windows.to_csv(out_dir / "all_window_features.csv", index=False)
    active = windows[windows["active"]].reset_index(drop=True)
    if len(active) < 20:
        raise RuntimeError(f"Too few active windows retained: {len(active)}")
    clustered, meta, x_scaled, _centers = fit_clusters(active)
    active_labeled = assign_dog_driven_behavior(clustered)
    labeled = active_labeled[active_labeled["dog_driven_behavior"].isin(["collect", "drive"])].copy().reset_index(drop=True)
    labeled["behavior"] = labeled["dog_driven_behavior"]
    if len(labeled) < 20:
        raise RuntimeError(f"Too few high-confidence dog-driven windows retained: {len(labeled)}")
    dog_feature_names = [
        "dog_approach_outlier_over_fn",
        "min_dog_to_outlier_over_fn",
        "initial_outlier_max_over_fn",
        "outlier_drop_over_fn",
        "outlier_return_after_approach_over_fn",
        "core_disp_over_fn",
        "behind_ratio",
        "dog_path_over_fn",
    ]
    dog_quality, dog_cross = evaluate_behavior_partition(labeled, dog_feature_names)
    meta["dog_driven_thresholds"] = DOG_DRIVEN_THRESHOLDS
    meta["dog_driven_feature_names"] = dog_feature_names
    meta["dog_driven_quality"] = dog_quality
    meta["dog_driven_k2_cross"] = dog_cross
    active_labeled.to_csv(out_dir / "active_windows_with_ambiguous.csv", index=False)
    balanced_labeled = make_balanced_labeled(labeled)
    labeled.to_csv(out_dir / "labeled_windows.csv", index=False)
    balanced_labeled.to_csv(out_dir / "balanced_labeled_windows.csv", index=False)
    write_csv(out_dir / "cluster_quality.csv", meta["quality"])
    write_csv(out_dir / "cluster_stability.csv", meta["bootstrap_stability"])
    write_csv(out_dir / "k3_semantic_diagnostic.csv", meta["k3_semantic_means"])
    write_csv(out_dir / "k3_vs_k2_behavior.csv", meta["k3_vs_k2_behavior"])
    write_csv(out_dir / "dog_driven_cluster_quality.csv", meta["dog_driven_quality"])
    write_csv(out_dir / "dog_driven_k2_cross.csv", meta["dog_driven_k2_cross"])
    behavior_effect_sizes(labeled).to_csv(out_dir / "behavior_effect_sizes.csv", index=False)
    (out_dir / "analysis_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    plot_quality(meta["quality"], out_dir / "cluster_quality.png")
    plot_quality(meta["dog_driven_quality"], out_dir / "dog_driven_cluster_quality.png")
    plot_stability(meta["bootstrap_stability"], out_dir / "cluster_stability.png")
    plot_k3_diagnostic(meta["k3_semantic_means"], out_dir / "k3_semantic_diagnostic.png")
    plot_pca(labeled, meta, out_dir / "pca_k2_clusters.png")
    plot_heatmap(labeled, out_dir / "cluster_feature_heatmap.png")
    plot_distributions(labeled, out_dir / "behavior_feature_distributions.png")

    trial_index = make_trial_index(trials)
    selected_rows = []
    for behavior in ["collect", "drive"]:
        selected = select_examples(labeled, behavior, n=5)
        for i, row in enumerate(selected.itertuples(index=False), start=1):
            series = pd.Series(row._asdict())
            trial = trial_index[(str(series["dataset"]), str(series["trial_id"]))]
            summaries = summaries_by_key[f"{trial.dataset}:{trial.trial_id}"]
            png = examples_dir / f"{behavior}_{i}_{trial.dataset}_{trial.trial_id}_{int(series['start_s'])}_{int(series['end_s'])}.png"
            plot_example(series, trial, summaries, png)
            series["example_png"] = str(png)
            mp4 = anim_dir / f"{behavior}_{i}_{trial.dataset}_{trial.trial_id}_{int(series['start_s'])}_{int(series['end_s'])}.mp4"
            series["lowdim_animation"] = animate_lowdim(series, trial, summaries, mp4)
            selected_rows.append(series.to_dict())
    examples = pd.DataFrame(selected_rows)
    write_report(out_dir, windows, active_labeled, labeled, meta, examples)

    counts = labeled["behavior"].value_counts().to_dict()
    print(f"Wrote trajectory behavior analysis to {out_dir}")
    print(f"trials: {len(trials)}")
    print(f"scanned windows: {len(windows)}")
    print(f"active windows: {len(active)}")
    print(f"high-confidence labeled windows: {len(labeled)}")
    print(f"balanced labeled windows: {len(balanced_labeled)}")
    print(f"active label states: {active_labeled['dog_driven_behavior'].value_counts().to_dict()}")
    print(f"behavior counts: {counts}")
    print(f"all-active k quality: {meta['quality']}")
    print(f"dog-driven k quality: {meta['dog_driven_quality']}")


if __name__ == "__main__":
    main()
