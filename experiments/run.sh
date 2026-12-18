#!/usr/bin/env bash
# Run from any directory. Preserve the archived records in this checkout.
set -euo pipefail
base="$(cd "$(dirname "$0")" && pwd)"
export V="$(cd "$base/.." && pwd)"
export W="$base/supplementary"
dynamic="$base/repeated_separations"
export PYTHONPATH="$V/src:$V/scripts:$V/training/classifier${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' MPLBACKEND=Agg
export WORKERS="${WORKERS:-4}" TRAIN_JOBS="${TRAIN_JOBS:-1}"
mode="${1:-verify}"
py="${PYTHON:-python}"
py126="${PYTHON_126:-$py}"

case "$mode" in
  verify)
    "$py" "$base/verify_archive.py"
    (cd "$dynamic" && "$py" check.py)
    exit 0 ;;
  smoke|dynamic|paired|additional) ;;
  *) echo "Usage: bash experiments/run.sh {verify|smoke|dynamic|paired|additional}" >&2; exit 2 ;;
esac
[[ "$WORKERS" =~ ^[1-9][0-9]*$ && "$TRAIN_JOBS" =~ ^[1-9][0-9]*$ ]] || exit 2
"$py126" -c 'import numpy as np; assert __debug__ and np.__version__=="1.26.2", "Use NumPy 1.26.2 for frozen replay"'
if [[ "$mode" == additional ]]; then
  : "${TRAJECTORY_ROOT:?Set the absolute path to the external animal trajectory project}"
  : "${DRIVE_SAMPLES:?Set the absolute path to real_target_conditioned_samples.csv}"
  [[ "$TRAJECTORY_ROOT" == /* && "$DRIVE_SAMPLES" == /* && -f "$DRIVE_SAMPLES" &&
     -f "$TRAJECTORY_ROOT/real_imitation_skills/target_conditioned_imitation.py" &&
     -f "$TRAJECTORY_ROOT/trajectory_behavior_analysis/highlevel_real_only_bundle/clustering/balanced_highlevel_labeled_windows.csv" ]] ||
     { echo 'Check TRAJECTORY_ROOT and DRIVE_SAMPLES' >&2; exit 2; }
  CUDA_VISIBLE_DEVICES="${GPU:-0}" "$py" -c 'import torch,numpy as np; assert __debug__ and torch.cuda.is_available() and np.__version__=="2.5.4", "Use the CUDA training environment with NumPy 2.5.4"'
fi
mkdir -p "$V/runs"
work=$(mktemp -d "$V/runs/$mode.XXXXXXXX")
echo "Output directory: $work"
cd "$work"

if [[ "$mode" == smoke || "$mode" == dynamic ]]; then
  (cd "$dynamic" && sha256sum -c sources.sha256 supplement.sha256 initial.sha256 confirmation.sha256)
  cp "$dynamic"/*.py .
  "$py126" audit.py
  if [[ "$mode" == smoke ]]; then
    "$py126" run.py pilot
    "$py126" "$W/scripts/compatible.py" test
    exit 0
  fi
  "$py126" run.py "$WORKERS"
  "$py126" controls.py "$WORKERS"
  for script in analyze check plot utilization tables; do "$py126" "$script.py"; done
  for folder in confirm initial; do
    (cd "$dynamic/$folder" && sha256sum -c config.sha256)
    mkdir "$folder"
    cp "$dynamic/$folder/"*.py "$folder/"
    (cd "$folder" && "$py126" run.py "$WORKERS")
  done
  "$py126" follow.py
  exit 0
fi

cp "$W/scripts/"*.py .
if [[ "$mode" == paired ]]; then
  "$py126" compatible.py "$WORKERS" 0123456789
  "$py126" summarize.py compatible
  "$py126" -c 'import pandas as pd; t=pd.read_csv("results/compatible_reproduction.csv"); assert len(t)==2 and t.filter(regex="_same$").eq(3000).all().all()'
  exit 0
fi

# Complete supplementary study. The two environments reproduce distinct protocols.
mkdir early
cp "$W/scripts/early/ppo.py" early/
"$py" prep.py
"$py" backward.py
"$py" -c "import numpy as np; x=np.load('tokens.npy'); x[:,:,-1,:]=0; np.save('nogoal.npy',x)"
"$py" audit_classifier.py
for task in tokens backward; do CUDA_VISIBLE_DEVICES="${GPU:-0}" "$py" cv.py "$task"; done
for task in subset nogoal; do CUDA_VISIBLE_DEVICES="${GPU:-0}" "$py" morecv.py "$task"; done
for task in paired both fresh; do "$py" "$task.py" "$WORKERS"; done
"$py" data_bc.py real
"$py" data_bc.py sim
"$py" bc.py
"$py" ppo.py
"$py" bc_eval.py "$WORKERS" 0 65536 262144
"$py126" compatible.py "$WORKERS" 0123456789
(
  cd early
  ln -s ../bc bc
  "$py126" ppo.py
  "$py126" ../bc_eval.py "$WORKERS" 0 65536 262144
)
"$py" summarize.py cv current fresh compatible mixed early
"$py" geometry.py
"$py" cv_uncertainty.py
"$py" verify.py full
