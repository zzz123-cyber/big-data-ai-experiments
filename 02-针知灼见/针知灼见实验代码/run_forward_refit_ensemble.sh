#!/usr/bin/env bash
# Forward-CV model selection followed by full-data refitting for the later test video segment.
# Run from the project directory: bash run_forward_refit_ensemble.sh

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
DEVICE="${DEVICE:-cuda}"
CV_EPOCHS="${CV_EPOCHS:-80}"
PATIENCE="${PATIENCE:-18}"
BATCH_SIZE="${BATCH_SIZE:-8}"
NUM_WORKERS="${NUM_WORKERS:-2}"
FORWARD_MIN_TRAIN="${FORWARD_MIN_TRAIN:-24}"
REFIT_EPOCHS="${REFIT_EPOCHS:-0}"

if [[ ! -f "${PROJECT_DIR}/train_depth_regressor.py" || ! -f "${PROJECT_DIR}/optimize_multi_ensemble.py" ]]; then
  echo "Missing train_depth_regressor.py or optimize_multi_ensemble.py in ${PROJECT_DIR}" >&2
  exit 1
fi
if [[ ! -f "${PROJECT_DIR}/train/train.txt" || ! -d "${PROJECT_DIR}/train/images" || ! -d "${PROJECT_DIR}/test/images" ]]; then
  echo "Expected train/train.txt, train/images and test/images in ${PROJECT_DIR}" >&2
  exit 1
fi

cd "${PROJECT_DIR}"

CV_COMMON=(
  --train_dir train
  --test_dir test
  --mode cv
  --folds 3
  --split_strategy temporal_forward
  --temporal_gap 1
  --forward_min_train "${FORWARD_MIN_TRAIN}"
  --epochs "${CV_EPOCHS}"
  --patience "${PATIENCE}"
  --batch_size "${BATCH_SIZE}"
  --num_workers "${NUM_WORKERS}"
  --device "${DEVICE}"
  --geometry_mode legacy
)

echo "[1/7] Forward-CV: default ROI, seed 2026"
"${PYTHON_BIN}" train_depth_regressor.py "${CV_COMMON[@]}" \
  --seed 2026 --output_dir runs/forward_cv_default_seed2026

echo "[2/7] Forward-CV: default ROI, seed 2027"
"${PYTHON_BIN}" train_depth_regressor.py "${CV_COMMON[@]}" \
  --seed 2027 --output_dir runs/forward_cv_default_seed2027

echo "[3/7] Forward-CV: wide ROI, seed 2027"
"${PYTHON_BIN}" train_depth_regressor.py "${CV_COMMON[@]}" \
  --seed 2027 --crop 920 320 1300 720 --output_dir runs/forward_cv_wide_seed2027

refit_epochs() {
  local cv_dir="$1"
  if [[ "${REFIT_EPOCHS}" -gt 0 ]]; then
    echo "${REFIT_EPOCHS}"
    return
  fi
  "${PYTHON_BIN}" -c 'import json,pathlib,statistics,sys; p=pathlib.Path(sys.argv[1]); e=[json.loads(x.read_text(encoding="utf-8"))["best_epoch"] for x in sorted(p.glob("fold_*/summary.json"))]; print(max(10, round(statistics.median(e))))' "${cv_dir}"
}

FULL_COMMON=(
  --train_dir train
  --test_dir test
  --mode full
  --batch_size "${BATCH_SIZE}"
  --num_workers "${NUM_WORKERS}"
  --device "${DEVICE}"
  --geometry_mode legacy
)

EPOCHS_DEFAULT_2026="$(refit_epochs runs/forward_cv_default_seed2026)"
EPOCHS_DEFAULT_2027="$(refit_epochs runs/forward_cv_default_seed2027)"
EPOCHS_WIDE_2027="$(refit_epochs runs/forward_cv_wide_seed2027)"
echo "Refit epochs: default-2026=${EPOCHS_DEFAULT_2026}, default-2027=${EPOCHS_DEFAULT_2027}, wide-2027=${EPOCHS_WIDE_2027}"

echo "[4/7] Full refit: default ROI, seed 2026"
"${PYTHON_BIN}" train_depth_regressor.py "${FULL_COMMON[@]}" \
  --epochs "${EPOCHS_DEFAULT_2026}" --seed 2026 --output_dir runs/forward_full_default_seed2026

echo "[5/7] Full refit: default ROI, seed 2027"
"${PYTHON_BIN}" train_depth_regressor.py "${FULL_COMMON[@]}" \
  --epochs "${EPOCHS_DEFAULT_2027}" --seed 2027 --output_dir runs/forward_full_default_seed2027

echo "[6/7] Full refit: wide ROI, seed 2027"
"${PYTHON_BIN}" train_depth_regressor.py "${FULL_COMMON[@]}" \
  --epochs "${EPOCHS_WIDE_2027}" --seed 2027 --crop 920 320 1300 720 \
  --output_dir runs/forward_full_wide_seed2027

echo "[7/7] Select OOF weights and apply them to full-refit test predictions"
"${PYTHON_BIN}" optimize_multi_ensemble.py \
  --run_dirs \
    runs/forward_cv_default_seed2026 \
    runs/forward_cv_default_seed2027 \
    runs/forward_cv_wide_seed2027 \
  --test_run_dirs \
    runs/forward_full_default_seed2026 \
    runs/forward_full_default_seed2027 \
    runs/forward_full_wide_seed2027 \
  --output_dir runs/forward_refit_ensemble \
  --weight_step 0.10

echo "Finished. Final submission: ${PROJECT_DIR}/runs/forward_refit_ensemble/submission.txt"
