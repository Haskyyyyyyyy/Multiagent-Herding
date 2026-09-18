#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${OUT:-$ROOT/evaluation/smoke_test}"

cd "$ROOT"
MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mplconfig_herding_archive}" \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python -u src/herding_classifier_router_eval.py \
  --out_dir "$OUT" \
  --methods classifier_topk,hpg,outmost,mixed,strombom \
  --case_specs 2-20-1-0-99150 \
  --router_drive_ckpt models/ours/drive_skill_v2.pt \
  --router_collect_ckpt models/ours/collect_skill_v2.pt \
  --real_classifier_ckpt models/ours/real_behavior_classifier_v2.pt \
  --classifier_topk_role_encoder_kind real_entity \
  --classifier_topk_real_classifier_compat_mode real_full \
  --classifier_topk_real_classifier_latent_dim 192 \
  --classifier_topk_real_classifier_outlier_visibility_mode learned_owner \
  --classifier_topk_real_classifier_learned_visibility_ckpt models/ours/assignment_head_v2.pt \
  --classifier_topk_real_classifier_sort_visible_outliers_by_distance \
  --classifier_topk_budget_mode independent_owner_target \
  --classifier_topk_p_collect_threshold 0.5 \
  --classifier_topk_dedup_keep nearest \
  --classifier_topk_option_hold_steps 1 \
  --classifier_topk_hold_until_complete \
  --classifier_topk_collect_once_after_complete \
  --classifier_topk_collect_once_min_confidence 0.05 \
  --classifier_topk_collect_complete_dist 1.35 \
  --classifier_topk_max_lock_steps 90 \
  --classifier_topk_target_conditioned_collect \
  --mask_drive_outlier_inputs \
  --mixed_ckpt models/baselines/single_mixed_ppo.pt \
  --hpg_script src/herding_hpg_shepherding_train.py \
  --hpg_driver_ckpt models/baselines/hpg_driver.pt \
  --hpg_selector_ckpt models/baselines/hpg_selector_main.pt \
  --devices cpu \
  --torch_threads 1 \
  --outlier_values_are_groups \
  --outlier_group_size_min 1 \
  --outlier_group_size_max 5 \
  --arena_scale_power 0.5 \
  --goal_scale_power 0.6 \
  --max_steps 1000 \
  --log_every 1
