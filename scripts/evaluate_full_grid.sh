#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

args=(
  --suite main
  --repeats "${REPEATS:-50}"
  --seed "${SEED:-99150}"
)
if [[ -n "${FORCE:-}" ]]; then
  args+=(--force)
fi
python scripts/run_v2_eval_suite.py "${args[@]}"
