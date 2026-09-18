#!/usr/bin/env bash
set -euo pipefail

RELEASE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TRAIN="$RELEASE/training/assignment_head/train_visibility_assignment_net_oracle_8_14.py"
MERGE="$RELEASE/training/assignment_head/merge_assignment_dataset.py"
GROUP_TRAIN="$RELEASE/training/assignment_head/train_visibility_assignment_net_group_ce_8_18.py"
MODELS="$RELEASE/models/ours"
OUT="${OUT:-$RELEASE/training/assignment_head/output}"
SHARDS="${SHARDS:-48}"
STATES_PER_SHARD="${STATES_PER_SHARD:-10}"
HORIZON="${HORIZON:-120}"

mkdir -p "$OUT/logs" "$OUT/shards"
cd "$RELEASE"

for shard in $(seq 0 $((SHARDS - 1))); do
  shard_dir="$OUT/shards/shard_${shard}"
  mkdir -p "$shard_dir"
  seed=$((821170 + shard * 100003))
  (
    MPLCONFIGDIR=/tmp/mplconfig_herding OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    python -u "$TRAIN" \
      --out_dir "$shard_dir" \
      --num_states "$STATES_PER_SHARD" \
      --oracle_horizon "$HORIZON" \
      --max_assignment_candidates 48 \
      --p_collect_threshold 0.5 \
      --herder_values 2,3 \
      --sheep_values 10,20,30,40,50 \
      --outlier_values 1,2,3 \
      --lock_roles \
      --min_oracle_margin 0.02 \
      --score_outlier_weight 12.0 \
      --score_goal_weight 1.5 \
      --score_compact_weight 0.5 \
      --score_success_bonus 50.0 \
      --score_collector_step_cost 0.01 \
      --epochs 1 \
      --collect_only \
      --device cpu \
      --seed "$seed" \
      --drive_ckpt "$MODELS/drive_skill_reference_residual_ppo.pt" \
      --collect_ckpt "$MODELS/collect_skill_reference_residual_ppo.pt" \
      --real_classifier_ckpt "$MODELS/real_behavior_classifier.pt" \
      --outlier_group_size_min 1 \
      --outlier_group_size_max 5 \
      --arena_scale_power 0.5 \
      --goal_scale_power 0.6 \
      --log_every 2
  ) > "$OUT/logs/shard_${shard}.log" 2>&1 &
done
wait

python "$MERGE" --run_root "$OUT" --out_dir "$OUT/merged"

MPLCONFIGDIR=/tmp/mplconfig_herding OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
python -u "$GROUP_TRAIN" \
  --dataset_npz "$OUT/merged/merged_partial_dataset.npz" \
  --records_json "$OUT/merged/merged_partial_records.json" \
  --out_dir "$OUT/final_group_ce" \
  --epochs 600 \
  --min_epochs 120 \
  --early_stop_patience 80 \
  --hidden_dim 96 \
  --batch_groups 512 \
  --lr 0.0003 \
  --weight_decay 0.0001 \
  --seed 921170 \
  --device cpu | tee "$OUT/logs/final_group_ce.log"

echo "done: $OUT/final_group_ce/best_visibility_assignment_net.pt"
