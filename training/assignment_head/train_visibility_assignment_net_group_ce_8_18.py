#!/usr/bin/env python3
"""Train ROAH visibility assignment head with group-wise CE loss.

The original ROAH trainer stores one binary sample for every
(outlier_group, herder) pair, but inference chooses the argmax herder per
outlier group.  This script keeps the same checkpoint interface while training
directly on that per-group argmax objective.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch

RELEASE = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "lab_herding_classifier_router_eval",
    RELEASE / "src" / "herding_classifier_router_eval.py",
)
if spec is None or spec.loader is None:
    raise RuntimeError("cannot load herding_classifier_router_eval.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)


def build_groups(records: Sequence[Dict[str, Any]], n_rows: int) -> List[Tuple[np.ndarray, int, int, str]]:
    """Return candidate rows and targets while preserving the source scene."""
    groups: List[Tuple[np.ndarray, int, int, str]] = []
    idx = 0
    for rec_idx, rec in enumerate(records):
        h = int(rec["H"])
        case_key = f"{rec.get('source_shard', 'single')}:{rec.get('case_id', rec_idx)}"
        owners = [int(x) for x in rec.get("best_owners", [])]
        for owner in owners:
            rows = np.arange(idx, idx + h, dtype=np.int64)
            idx += h
            if h > 0 and 0 <= int(owner) < h:
                groups.append((rows, int(owner), h, case_key))
    if idx != int(n_rows):
        raise RuntimeError(f"record/sample mismatch: consumed {idx} rows, dataset has {n_rows}")
    if not groups:
        raise RuntimeError("no grouped ROAH samples found")
    return groups


def owner_accuracy(model: torch.nn.Module, x_norm: np.ndarray, groups: Sequence[Tuple[np.ndarray, int, int, str]], device: torch.device) -> Tuple[float, Dict[int, float]]:
    model.eval()
    correct = 0
    total = 0
    by_h: Dict[int, List[int]] = {}
    with torch.no_grad():
        for rows, owner, h, _case_key in groups:
            logits = model(torch.as_tensor(x_norm[rows], dtype=torch.float32, device=device)).reshape(-1)
            pred = int(torch.argmax(logits).detach().cpu().item())
            ok = int(pred == int(owner))
            correct += ok
            total += 1
            by_h.setdefault(int(h), [0, 0])
            by_h[int(h)][0] += ok
            by_h[int(h)][1] += 1
    return float(correct / max(total, 1)), {h: float(v[0] / max(v[1], 1)) for h, v in sorted(by_h.items())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_npz", type=Path, required=True)
    ap.add_argument("--records_json", type=Path, required=True)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--min_epochs", type=int, default=80)
    ap.add_argument("--early_stop_patience", type=int, default=60)
    ap.add_argument("--early_stop_min_delta", type=float, default=1e-4)
    ap.add_argument("--hidden_dim", type=int, default=128)
    ap.add_argument("--batch_groups", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=918359)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pack = np.load(args.dataset_npz)
    x = np.asarray(pack["x"], dtype=np.float32)
    records = json.loads(args.records_json.read_text(encoding="utf-8"))
    groups = build_groups(records, x.shape[0])

    rng = np.random.default_rng(int(args.seed))
    case_keys = np.asarray(sorted({group[3] for group in groups}), dtype=object)
    case_order = rng.permutation(case_keys.shape[0])
    split = max(1, int(0.9 * case_order.shape[0]))
    train_cases = {str(case_keys[int(i)]) for i in case_order[:split]}
    val_cases = {str(case_keys[int(i)]) for i in case_order[split:]}
    train_g = [group for group in groups if group[3] in train_cases]
    val_g = [group for group in groups if group[3] in val_cases] or train_g

    train_rows = np.concatenate([g[0] for g in train_g], axis=0)
    mean = x[train_rows].mean(axis=0).astype(np.float32)
    std = np.maximum(x[train_rows].std(axis=0).astype(np.float32), 1e-6)
    x_norm = ((x - mean.reshape(1, -1)) / std.reshape(1, -1)).astype(np.float32)

    device = torch.device(str(args.device) if str(args.device).startswith("cpu") or torch.cuda.is_available() else "cpu")
    model = ev.VisibilityAssignmentNet(in_dim=x.shape[1], hidden_dim=int(args.hidden_dim)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))

    best_val_loss = float("inf")
    best_val_acc = -1.0
    best_epoch = 0
    stale = 0
    best_path = args.out_dir / "best_visibility_assignment_net.pt"
    history: List[Dict[str, Any]] = []

    for epoch in range(1, int(args.epochs) + 1):
        model.train()
        perm = rng.permutation(len(train_g))
        losses: List[float] = []
        for start in range(0, len(perm), int(args.batch_groups)):
            batch_ids = perm[start : start + int(args.batch_groups)]
            loss_terms = []
            for bi in batch_ids:
                rows, owner, _h, _case_key = train_g[int(bi)]
                logits = model(torch.as_tensor(x_norm[rows], dtype=torch.float32, device=device)).reshape(1, -1)
                target = torch.tensor([int(owner)], dtype=torch.long, device=device)
                loss_terms.append(torch.nn.functional.cross_entropy(logits, target))
            if not loss_terms:
                continue
            loss = torch.stack(loss_terms).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach().cpu().item()))

        model.eval()
        val_terms = []
        with torch.no_grad():
            for rows, owner, _h, _case_key in val_g:
                logits = model(torch.as_tensor(x_norm[rows], dtype=torch.float32, device=device)).reshape(1, -1)
                target = torch.tensor([int(owner)], dtype=torch.long, device=device)
                val_terms.append(float(torch.nn.functional.cross_entropy(logits, target).detach().cpu().item()))
        val_loss = float(np.mean(val_terms)) if val_terms else 0.0
        val_acc, val_by_h = owner_accuracy(model, x_norm, val_g, device)
        train_acc, train_by_h = owner_accuracy(model, x_norm, train_g, device)
        row = {
            "epoch": int(epoch),
            "loss": float(np.mean(losses)) if losses else 0.0,
            "val_loss": val_loss,
            "val_owner_acc": val_acc,
            "train_owner_acc": train_acc,
            "val_owner_acc_by_h": val_by_h,
            "train_owner_acc_by_h": train_by_h,
        }
        history.append(row)
        print(json.dumps(row), flush=True)

        improved = bool(val_loss < best_val_loss - float(args.early_stop_min_delta))
        acc_improved = bool(val_acc > best_val_acc)
        if improved:
            best_val_loss = val_loss
            best_epoch = int(epoch)
            stale = 0
        else:
            stale += 1
        if acc_improved:
            best_val_acc = val_acc
        if improved or acc_improved:
            torch.save(
                {
                    "model": model.state_dict(),
                    "in_dim": int(x.shape[1]),
                    "hidden_dim": int(args.hidden_dim),
                    "mean": mean,
                    "std": std,
                    "seed": int(args.seed),
                    "val_binary_acc": float(val_acc),
                    "val_owner_acc": float(val_acc),
                    "val_loss": float(val_loss),
                    "best_epoch": int(epoch),
                    "teacher": "short_rollout_oracle_group_ce",
                },
                best_path,
            )
        if int(args.early_stop_patience) > 0 and epoch >= int(args.min_epochs) and stale >= int(args.early_stop_patience):
            print(json.dumps({"early_stop": True, "epoch": int(epoch), "best_epoch": int(best_epoch)}), flush=True)
            break

    (args.out_dir / "train_log.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    meta = {
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "num_rows": int(x.shape[0]),
        "num_groups": int(len(groups)),
        "num_train_cases": int(len(train_cases)),
        "num_val_cases": int(len(val_cases)),
        "best_val_owner_acc": float(best_val_acc),
        "best_val_loss": float(best_val_loss),
        "best_epoch": int(best_epoch),
        "stop_epoch": int(history[-1]["epoch"]) if history else 0,
        "best_path": str(best_path),
    }
    (args.out_dir / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(meta, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
