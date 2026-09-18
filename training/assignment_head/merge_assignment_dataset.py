#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_root", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    args = parser.parse_args()

    xs = []
    ys = []
    records = []
    for shard_dir in sorted((args.run_root / "shards").glob("shard_*")):
        pack_path = shard_dir / "oracle_dataset.partial.npz"
        rec_path = shard_dir / "oracle_records.partial.json"
        if not pack_path.exists():
            pack_path = shard_dir / "oracle_dataset.npz"
        if not rec_path.exists():
            rec_path = shard_dir / "oracle_records.json"
        if not pack_path.exists():
            continue
        pack = np.load(pack_path)
        x = np.asarray(pack["x"], dtype=np.float32)
        y = np.asarray(pack["y"], dtype=np.float32)
        if x.size <= 0:
            continue
        xs.append(x)
        ys.append(y)
        if rec_path.exists():
            shard_records = json.loads(rec_path.read_text(encoding="utf-8"))
            for rec in shard_records:
                rec = dict(rec)
                rec["source_shard"] = shard_dir.name
                records.append(rec)

    if not xs:
        raise SystemExit("no partial datasets found")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    x = np.concatenate(xs, axis=0).astype(np.float32)
    y = np.concatenate(ys, axis=0).astype(np.float32)
    np.savez_compressed(args.out_dir / "merged_partial_dataset.npz", x=x, y=y)
    (args.out_dir / "merged_partial_records.json").write_text(
        json.dumps(records, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    meta = {
        "num_samples": int(x.shape[0]),
        "positive_rate": float(y.mean()),
        "num_records": int(len(records)),
        "differs_from_nearest_rate": float(
            np.mean([float(r.get("differs_from_nearest", False)) for r in records])
        )
        if records
        else 0.0,
    }
    (args.out_dir / "merged_partial_metadata.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(meta, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
