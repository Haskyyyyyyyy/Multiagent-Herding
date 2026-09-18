from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
import copy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

for _k in [
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
]:
    os.environ.setdefault(_k, "1")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-codex")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

THIS_DIR = Path(__file__).resolve().parent
ROOT = THIS_DIR.parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from collect_drive_analysis import OUTLIER_KMAX, Trial, load_ovis_trials, load_shoal_trials, pca2, summarize_trial

LABEL_NAMES = ["drive", "collect"]
TOKEN_NAMES = ["dog", "core", "outlier_0", "outlier_1", "outlier_2", "goal"]
TOKEN_DIM = 8
EPS = 1e-8


@dataclass
class SplitCounts:
    train_windows: int
    val_windows: int
    test_windows: int
    train_sequences: int
    val_sequences: int
    test_sequences: int


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def finite2(x: np.ndarray) -> bool:
    return bool(np.all(np.isfinite(x)))


def velocity(points: np.ndarray, t: int, dt: float) -> np.ndarray:
    lo = max(0, int(t) - 1)
    hi = min(len(points) - 1, int(t) + 1)
    if hi <= lo:
        return np.zeros(2, dtype=np.float32)
    a = np.asarray(points[lo], dtype=np.float32)
    b = np.asarray(points[hi], dtype=np.float32)
    if not finite2(a) or not finite2(b):
        return np.zeros(2, dtype=np.float32)
    return ((b - a) / max((hi - lo) * float(dt), EPS)).astype(np.float32)


class RunningNormalizer:
    def __init__(self, dim: int):
        self.count = 0
        self.mean = np.zeros(dim, dtype=np.float64)
        self.m2 = np.zeros(dim, dtype=np.float64)

    def update(self, x: np.ndarray) -> None:
        x = np.asarray(x, dtype=np.float64).reshape(-1, x.shape[-1])
        for row in x:
            self.count += 1
            delta = row - self.mean
            self.mean += delta / self.count
            delta2 = row - self.mean
            self.m2 += delta * delta2

    @property
    def std(self) -> np.ndarray:
        if self.count < 2:
            return np.ones_like(self.mean)
        var = self.m2 / max(self.count - 1, 1)
        return np.sqrt(np.maximum(var, 1e-6))

    def state(self) -> Dict[str, object]:
        return {
            "count": int(self.count),
            "mean": self.mean.astype(np.float32).tolist(),
            "std": self.std.astype(np.float32).tolist(),
        }


def load_trials(root: Path) -> Tuple[Dict[Tuple[str, str], Trial], Dict[str, List[Dict[str, object]]]]:
    trials = load_shoal_trials(root) + load_ovis_trials(root)
    trial_index = {(t.dataset, t.trial_id): t for t in trials}
    summaries = {f"{t.dataset}:{t.trial_id}": summarize_trial(t) for t in trials}
    return trial_index, summaries


def split_windows(df: pd.DataFrame, train_ratio: float, val_ratio: float, seed: int):
    rng = np.random.default_rng(seed)
    parts = {"train": [], "val": [], "test": []}
    for behavior in LABEL_NAMES:
        sub = df[df["behavior"] == behavior].copy()
        order = np.arange(len(sub))
        rng.shuffle(order)
        sub = sub.iloc[order].reset_index(drop=True)
        n = len(sub)
        n_train = min(n, int(round(n * train_ratio)))
        n_val = min(n - n_train, int(round(n * val_ratio)))
        parts["train"].append(sub.iloc[:n_train])
        parts["val"].append(sub.iloc[n_train:n_train + n_val])
        parts["test"].append(sub.iloc[n_train + n_val:])
    return (
        pd.concat(parts["train"]).sample(frac=1.0, random_state=seed).reset_index(drop=True),
        pd.concat(parts["val"]).sample(frac=1.0, random_state=seed + 1).reset_index(drop=True),
        pd.concat(parts["test"]).sample(frac=1.0, random_state=seed + 2).reset_index(drop=True),
    )


def core_center_array(summaries: Sequence[Dict[str, object]]) -> np.ndarray:
    return np.vstack([np.asarray(s["core"]["center"], dtype=np.float32) for s in summaries]).astype(np.float32)


def outlier_center_array(summaries: Sequence[Dict[str, object]], slot: int) -> np.ndarray:
    centers = np.full((len(summaries), 2), np.nan, dtype=np.float32)
    for i, s in enumerate(summaries):
        outs = s.get("outliers", [])
        if slot < len(outs):
            centers[i] = np.asarray(outs[slot]["center"], dtype=np.float32)
    return centers


def infer_window_goal_proxy(summaries: Sequence[Dict[str, object]], start: int, end: int) -> np.ndarray:
    centers = core_center_array(summaries)
    edge = max(2, min(int(round(0.2 * (end - start))), max(2, (end - start) // 3)))
    first = centers[start:start + edge]
    last = centers[max(start, end - edge):end]
    c0 = np.nanmean(first, axis=0).astype(np.float32)
    c1 = np.nanmean(last, axis=0).astype(np.float32)
    if not finite2(c0) or not finite2(c1):
        return c1 if finite2(c1) else np.zeros(2, dtype=np.float32)
    disp = c1 - c0
    d = float(np.linalg.norm(disp))
    if d < EPS:
        return c1.astype(np.float32)
    return (c1 + disp / d * max(d, 1.0)).astype(np.float32)


def infer_trial_goal_proxy(summaries: Sequence[Dict[str, object]], tail_frac: float = 0.12) -> np.ndarray:
    centers = core_center_array(summaries)
    n = len(centers)
    tail = centers[max(0, int(round((1.0 - tail_frac) * n))):]
    goal = np.nanmean(tail, axis=0).astype(np.float32)
    if finite2(goal):
        return goal
    good = np.all(np.isfinite(centers), axis=1)
    return centers[good][-1].astype(np.float32) if np.any(good) else np.zeros(2, dtype=np.float32)


def build_tokens_at(
    trial: Trial,
    summaries: Sequence[Dict[str, object]],
    core_centers: np.ndarray,
    outlier_centers: Sequence[np.ndarray],
    t: int,
    goal_xy: np.ndarray,
) -> np.ndarray:
    n_sheep = int(trial.sheep.shape[1])
    fn = float(max(n_sheep, 1) ** (2.0 / 3.0))
    dog = np.asarray(trial.dog[t], dtype=np.float32)
    if not finite2(dog):
        dog = np.zeros(2, dtype=np.float32)
    dog_vel = velocity(trial.dog, t, trial.dt) / fn

    summary = summaries[t]
    core = summary["core"]
    core_center = np.asarray(core["center"], dtype=np.float32)
    if not finite2(core_center):
        core_center = dog.copy()
    core_vel = velocity(core_centers, t, trial.dt) / fn

    tokens = np.zeros((len(TOKEN_NAMES), TOKEN_DIM), dtype=np.float32)
    tokens[0] = np.array([0.0, 0.0, dog_vel[0], dog_vel[1], 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    tokens[1] = np.array(
        [
            (core_center[0] - dog[0]) / fn,
            (core_center[1] - dog[1]) / fn,
            core_vel[0],
            core_vel[1],
            float(core.get("mean_radius", 0.0)) / fn,
            float(core.get("max_radius", 0.0)) / fn,
            float(len(summary.get("core_ids", []))) / max(float(n_sheep), 1.0),
            1.0,
        ],
        dtype=np.float32,
    )

    for slot in range(OUTLIER_KMAX):
        tok_i = 2 + slot
        outs = summary.get("outliers", [])
        if slot >= len(outs):
            continue
        out = outs[slot]
        center = np.asarray(out["center"], dtype=np.float32)
        if not finite2(center):
            continue
        out_vel = velocity(outlier_centers[slot], t, trial.dt) / fn
        tokens[tok_i] = np.array(
            [
                (center[0] - dog[0]) / fn,
                (center[1] - dog[1]) / fn,
                out_vel[0],
                out_vel[1],
                float(out.get("mean_radius", 0.0)) / fn,
                float(out.get("max_radius", 0.0)) / fn,
                float(out.get("n", 0)) / max(float(n_sheep), 1.0),
                1.0,
            ],
            dtype=np.float32,
        )

    goal = np.asarray(goal_xy, dtype=np.float32)
    if not finite2(goal):
        goal = core_center.copy()
    tokens[-1] = np.array(
        [
            (goal[0] - dog[0]) / fn,
            (goal[1] - dog[1]) / fn,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
        ],
        dtype=np.float32,
    )
    return np.clip(tokens, -50.0, 50.0)


def build_sequences(
    windows: pd.DataFrame,
    trial_index: Dict[Tuple[str, str], Trial],
    summaries_by_key: Dict[str, List[Dict[str, object]]],
    seq_len: int,
    goal_mode: str = "window",
) -> List[Dict[str, object]]:
    samples: List[Dict[str, object]] = []
    for window_id, row in windows.reset_index(drop=True).iterrows():
        dataset = str(row["dataset"])
        trial_id = str(row["trial_id"])
        trial = trial_index[(dataset, trial_id)]
        summaries = summaries_by_key[f"{dataset}:{trial_id}"]
        start = int(row["start_idx"])
        end = int(row["end_idx"])
        if end <= start + 1:
            continue
        core_centers = core_center_array(summaries)
        outlier_centers = [outlier_center_array(summaries, k) for k in range(OUTLIER_KMAX)]
        if goal_mode == "window":
            goal_proxy = infer_window_goal_proxy(summaries, start, end)
        elif goal_mode == "trial_final":
            goal_proxy = infer_trial_goal_proxy(summaries)
        else:
            raise ValueError(f"unknown goal_mode: {goal_mode}")
        times = np.linspace(start, end - 1, int(seq_len)).round().astype(int)
        tokens = np.stack(
            [build_tokens_at(trial, summaries, core_centers, outlier_centers, int(t), goal_proxy) for t in times],
            axis=0,
        ).astype(np.float32)
        label = 1 if str(row["behavior"]) == "collect" else 0
        samples.append(
            {
                "tokens": tokens,
                "label": int(label),
                "behavior": str(row["behavior"]),
                "dataset": dataset,
                "trial_id": trial_id,
                "window_id": int(window_id),
                "start_s": float(row["start_s"]),
                "end_s": float(row["end_s"]),
            }
        )
    return samples


def normalize_samples(samples: Sequence[Dict[str, object]], mean: np.ndarray, std: np.ndarray) -> None:
    for s in samples:
        x = np.asarray(s["tokens"], dtype=np.float32)
        s["tokens_raw"] = x.copy()
        s["tokens"] = ((x - mean) / np.maximum(std, 1e-6)).astype(np.float32)


class SequenceDataset(Dataset):
    def __init__(self, samples: Sequence[Dict[str, object]]):
        self.samples = list(samples)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        item = self.samples[idx]
        return {
            "tokens": torch.from_numpy(np.asarray(item["tokens"], dtype=np.float32)),
            "label": torch.tensor(int(item["label"]), dtype=torch.long),
        }


class EntityRelationClassifier(nn.Module):
    def __init__(
        self,
        seq_len: int,
        num_tokens: int,
        token_dim: int,
        model_dim: int = 96,
        num_heads: int = 4,
        num_layers: int = 2,
        temporal_dim: int = 96,
        dropout: float = 0.10,
    ):
        super().__init__()
        self.seq_len = int(seq_len)
        self.num_tokens = int(num_tokens)
        self.token_dim = int(token_dim)
        self.model_dim = int(model_dim)
        self.token_proj = nn.Sequential(
            nn.Linear(token_dim, model_dim),
            nn.LayerNorm(model_dim),
            nn.SiLU(),
        )
        self.type_embed = nn.Embedding(num_tokens, model_dim)
        self.time_embed = nn.Parameter(torch.randn(seq_len, model_dim) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=num_heads,
            dim_feedforward=model_dim * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.entity_encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.temporal = nn.GRU(model_dim, temporal_dim, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(
            nn.LayerNorm(temporal_dim * 2),
            nn.Linear(temporal_dim * 2, temporal_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(temporal_dim, 2),
        )

    def encode(self, tokens: torch.Tensor) -> torch.Tensor:
        b, t, k, _ = tokens.shape
        type_ids = torch.arange(k, device=tokens.device)
        x = self.token_proj(tokens) + self.type_embed(type_ids)[None, None, :, :] + self.time_embed[:t][None, :, None, :]
        valid = tokens[..., -1] > -0.5
        x2 = x.reshape(b * t, k, self.model_dim)
        mask = ~valid.reshape(b * t, k)
        x2 = self.entity_encoder(x2, src_key_padding_mask=mask)
        weights = valid.float().reshape(b * t, k, 1)
        frame = (x2 * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        frame = frame.reshape(b, t, self.model_dim)
        h, _ = self.temporal(frame)
        return h.mean(dim=1)

    def forward(self, tokens: torch.Tensor) -> Dict[str, torch.Tensor]:
        z = self.encode(tokens)
        return {"z": z, "logits": self.head(z)}


def move_batch(batch: Dict[str, torch.Tensor], device: torch.device):
    return {k: v.to(device) for k, v in batch.items()}


def augment_tokens(tokens: torch.Tensor, noise_std: float, drop_outlier_prob: float) -> torch.Tensor:
    out = tokens.clone()
    if noise_std > 0:
        noise = torch.randn_like(out) * noise_std
        noise[..., -1] = 0.0
        out = out + noise
    if drop_outlier_prob > 0:
        # Drop only outlier entity tokens; dog/core/goal are always retained.
        mask = torch.rand(out.shape[0], out.shape[1], OUTLIER_KMAX, device=out.device) < drop_outlier_prob
        out[:, :, 2:2 + OUTLIER_KMAX, :] = out[:, :, 2:2 + OUTLIER_KMAX, :].masked_fill(mask[..., None], 0.0)
    return out.clamp(-8.0, 8.0)


def confusion_stats(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    cm = np.zeros((2, 2), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    recalls, precisions, f1s = [], [], []
    for c in range(2):
        tp = float(cm[c, c])
        fn = float(cm[c, :].sum() - cm[c, c])
        fp = float(cm[:, c].sum() - cm[c, c])
        rec = tp / max(tp + fn, 1.0)
        prec = tp / max(tp + fp, 1.0)
        f1 = 2 * prec * rec / max(prec + rec, EPS)
        recalls.append(rec)
        precisions.append(prec)
        f1s.append(f1)
    return {
        "acc": float(np.trace(cm) / max(cm.sum(), 1)),
        "balanced_acc": float(np.mean(recalls)),
        "drive_recall": recalls[0],
        "collect_recall": recalls[1],
        "drive_precision": precisions[0],
        "collect_precision": precisions[1],
        "drive_f1": f1s[0],
        "collect_f1": f1s[1],
        "macro_f1": float(np.mean(f1s)),
        "cm_00_drive_as_drive": int(cm[0, 0]),
        "cm_01_drive_as_collect": int(cm[0, 1]),
        "cm_10_collect_as_drive": int(cm[1, 0]),
        "cm_11_collect_as_collect": int(cm[1, 1]),
    }


@torch.no_grad()
def evaluate(model: EntityRelationClassifier, loader: DataLoader, device: torch.device) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    seen = 0
    ys, ps = [], []
    for batch in loader:
        batch = move_batch(batch, device)
        out = model(batch["tokens"])
        loss = F.cross_entropy(out["logits"], batch["label"])
        bs = int(batch["label"].shape[0])
        total_loss += float(loss.item()) * bs
        seen += bs
        ys.append(batch["label"].cpu().numpy())
        ps.append(out["logits"].argmax(dim=-1).cpu().numpy())
    stats = {"loss": total_loss / max(seen, 1)}
    if ys:
        stats.update(confusion_stats(np.concatenate(ys), np.concatenate(ps)))
    return stats


@torch.no_grad()
def encode_all(model: EntityRelationClassifier, loader: DataLoader, device: torch.device):
    model.eval()
    zs, ys, preds = [], [], []
    for batch in loader:
        batch = move_batch(batch, device)
        out = model(batch["tokens"])
        zs.append(out["z"].cpu().numpy())
        ys.append(batch["label"].cpu().numpy())
        preds.append(out["logits"].argmax(dim=-1).cpu().numpy())
    if not zs:
        return np.zeros((0, 1), dtype=np.float32), np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    return np.concatenate(zs), np.concatenate(ys), np.concatenate(preds)


def plot_latent(z: np.ndarray, y: np.ndarray, out: Path, title: str) -> None:
    if len(z) < 3:
        return
    xy, ratio = pca2(z)
    fig, ax = plt.subplots(figsize=(6.2, 5.2), constrained_layout=True)
    for cls, color in [(0, "#2f6f9f"), (1, "#d95f02")]:
        mask = y == cls
        ax.scatter(xy[mask, 0], xy[mask, 1], s=22, alpha=0.72, color=color, label=LABEL_NAMES[cls])
    ax.set_title(title)
    ax.set_xlabel(f"PCA 1 ({ratio[0] * 100:.1f}%)")
    ax.set_ylabel(f"PCA 2 ({ratio[1] * 100:.1f}%)")
    ax.grid(alpha=0.2)
    ax.legend()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def write_predictions(samples: Sequence[Dict[str, object]], preds: np.ndarray, out: Path) -> None:
    fields = ["dataset", "trial_id", "window_id", "start_s", "end_s", "behavior", "pred_label"]
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for sample, pred in zip(samples, preds):
            writer.writerow(
                {
                    "dataset": sample["dataset"],
                    "trial_id": sample["trial_id"],
                    "window_id": sample["window_id"],
                    "start_s": f"{float(sample['start_s']):.3f}",
                    "end_s": f"{float(sample['end_s']):.3f}",
                    "behavior": sample["behavior"],
                    "pred_label": LABEL_NAMES[int(pred)],
                }
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels_csv", type=str, default=str(THIS_DIR / "outputs" / "balanced_labeled_windows.csv"))
    parser.add_argument("--output_dir", type=str, default=str(THIS_DIR / "entity_classifier_runs"))
    parser.add_argument("--run_name", type=str, default="entity_relation_v1")
    parser.add_argument("--seq_len", type=int, default=16)
    parser.add_argument("--goal_mode", choices=["window", "trial_final"], default="window")
    parser.add_argument("--seed", type=int, default=20260710)
    parser.add_argument("--train_ratio", type=float, default=0.70)
    parser.add_argument("--val_ratio", type=float, default=0.15)
    parser.add_argument("--model_dim", type=int, default=96)
    parser.add_argument("--num_heads", type=int, default=4)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--temporal_dim", type=int, default=96)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--epochs", type=int, default=90)
    parser.add_argument("--batch_size", type=int, default=96)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--noise_std", type=float, default=0.015)
    parser.add_argument("--drop_outlier_prob", type=float, default=0.02)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--torch_threads", type=int, default=1)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    torch.set_num_threads(max(1, int(args.torch_threads)))
    try:
        torch.set_num_interop_threads(max(1, int(args.torch_threads)))
    except Exception:
        pass
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    run_dir = Path(args.output_dir) / args.run_name
    ensure_dir(run_dir)

    labels = pd.read_csv(args.labels_csv)
    labels = labels[labels["behavior"].isin(LABEL_NAMES)].reset_index(drop=True)
    train_w, val_w, test_w = split_windows(labels, args.train_ratio, args.val_ratio, args.seed)
    trial_index, summaries = load_trials(ROOT)
    train_samples = build_sequences(train_w, trial_index, summaries, args.seq_len, goal_mode=args.goal_mode)
    val_samples = build_sequences(val_w, trial_index, summaries, args.seq_len, goal_mode=args.goal_mode)
    test_samples = build_sequences(test_w, trial_index, summaries, args.seq_len, goal_mode=args.goal_mode)
    if not train_samples or not val_samples or not test_samples:
        raise RuntimeError("empty split after sequence construction")

    norm = RunningNormalizer(TOKEN_DIM)
    norm.update(np.stack([s["tokens"] for s in train_samples], axis=0))
    feat_mean = norm.mean.astype(np.float32)
    feat_std = norm.std.astype(np.float32)
    for samples in [train_samples, val_samples, test_samples]:
        normalize_samples(samples, feat_mean, feat_std)

    metadata = {
        "args": vars(args),
        "label_names": LABEL_NAMES,
        "token_names": TOKEN_NAMES,
        "token_dim": TOKEN_DIM,
        "feature_normalizer": norm.state(),
        "labels_csv": str(args.labels_csv),
        "split_counts": asdict(
            SplitCounts(
                train_windows=len(train_w),
                val_windows=len(val_w),
                test_windows=len(test_w),
                train_sequences=len(train_samples),
                val_sequences=len(val_samples),
                test_sequences=len(test_samples),
            )
        ),
        "window_counts": labels["behavior"].value_counts().to_dict(),
        "goal_proxy": "real-data local proxy: extrapolated final core-centroid direction inside each labeled window",
    }
    (run_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    torch.save({"train": train_samples, "val": val_samples, "test": test_samples, "metadata": metadata}, run_dir / "sequences.pt")

    train_loader = DataLoader(SequenceDataset(train_samples), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(SequenceDataset(val_samples), batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(SequenceDataset(test_samples), batch_size=args.batch_size, shuffle=False)

    model = EntityRelationClassifier(
        seq_len=args.seq_len,
        num_tokens=len(TOKEN_NAMES),
        token_dim=TOKEN_DIM,
        model_dim=args.model_dim,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        temporal_dim=args.temporal_dim,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    train_labels = np.asarray([int(s["label"]) for s in train_samples], dtype=np.int64)
    counts = np.bincount(train_labels, minlength=2).astype(np.float32)
    weights = counts.sum() / np.maximum(counts, 1.0)
    weights = weights / weights.mean()
    class_weights = torch.tensor(weights, dtype=torch.float32, device=device)

    best_state = None
    best_key = -1e9
    rows: List[Dict[str, float]] = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        seen = 0
        for batch in train_loader:
            batch = move_batch(batch, device)
            tokens = augment_tokens(batch["tokens"], args.noise_std, args.drop_outlier_prob)
            out = model(tokens)
            loss = F.cross_entropy(out["logits"], batch["label"], weight=class_weights)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            bs = int(batch["label"].shape[0])
            total += float(loss.item()) * bs
            seen += bs
        val = evaluate(model, val_loader, device)
        row = {"epoch": epoch, "train_loss": total / max(seen, 1), **{f"val_{k}": v for k, v in val.items()}}
        rows.append(row)
        print(
            f"epoch {epoch:03d} train_loss={row['train_loss']:.4f} "
            f"val_loss={row['val_loss']:.4f} val_bal_acc={row['val_balanced_acc']:.4f} "
            f"val_collect_recall={row['val_collect_recall']:.4f}",
            flush=True,
        )
        key = float(row["val_balanced_acc"]) - 0.015 * float(row["val_loss"])
        if key > best_key:
            best_key = key
            best_state = {
                "model": copy.deepcopy(model.state_dict()),
                "epoch": epoch,
                "metadata": metadata,
                "class_weights": weights.tolist(),
                "model_class": "EntityRelationClassifier",
            }
            torch.save(best_state, run_dir / "best_entity_relation_classifier.pt")

    if best_state is None:
        raise RuntimeError("no best state saved")
    best_state = torch.load(run_dir / "best_entity_relation_classifier.pt", map_location=device, weights_only=False)
    model.load_state_dict(best_state["model"])
    train_metrics = {f"train_{k}": v for k, v in evaluate(model, train_loader, device).items()}
    val_metrics = {f"val_{k}": v for k, v in evaluate(model, val_loader, device).items()}
    test_metrics = {f"test_{k}": v for k, v in evaluate(model, test_loader, device).items()}
    final_stats = {
        "best_epoch": int(best_state["epoch"]),
        **train_metrics,
        **val_metrics,
        **test_metrics,
    }
    (run_dir / "final_stats.json").write_text(json.dumps(final_stats, indent=2), encoding="utf-8")

    with (run_dir / "train_log.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    z_train, y_train, pred_train = encode_all(model, train_loader, device)
    z_test, y_test, pred_test = encode_all(model, test_loader, device)
    torch.save({"z": z_train, "y": y_train, "pred": pred_train}, run_dir / "train_embeddings.pt")
    torch.save({"z": z_test, "y": y_test, "pred": pred_test}, run_dir / "test_embeddings.pt")
    plot_latent(z_train, y_train, run_dir / "latent_train_pca.png", "Entity Relation Classifier - Train")
    plot_latent(z_test, y_test, run_dir / "latent_test_pca.png", "Entity Relation Classifier - Test")
    write_predictions(test_samples, pred_test, run_dir / "test_predictions.csv")
    print(json.dumps(final_stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
