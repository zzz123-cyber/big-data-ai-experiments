#!/usr/bin/env bash
# Reproduce the best-performing pipeline on the current server project.
# Run from the project directory:
#   bash run_best_multi_ensemble.sh

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
DEVICE="${DEVICE:-cuda}"
EPOCHS="${EPOCHS:-80}"
PATIENCE="${PATIENCE:-18}"
BATCH_SIZE="${BATCH_SIZE:-8}"
NUM_WORKERS="${NUM_WORKERS:-2}"

if [[ ! -f "${PROJECT_DIR}/train_depth_regressor.py" || ! -f "${PROJECT_DIR}/optimize_multi_ensemble.py" ]]; then
  echo "Missing train_depth_regressor.py or optimize_multi_ensemble.py in ${PROJECT_DIR}" >&2
  exit 1
fi
if [[ ! -f "${PROJECT_DIR}/train/train.txt" || ! -d "${PROJECT_DIR}/train/images" || ! -d "${PROJECT_DIR}/test/images" ]]; then
  echo "Expected train/train.txt, train/images and test/images in ${PROJECT_DIR}" >&2
  exit 1
fi

cd "${PROJECT_DIR}"

COMMON_ARGS=(
  --train_dir train
  --test_dir test
  --mode cv
  --folds 5
  --split_strategy temporal_purged
  --temporal_gap 1
  --epochs "${EPOCHS}"
  --patience "${PATIENCE}"
  --batch_size "${BATCH_SIZE}"
  --num_workers "${NUM_WORKERS}"
  --device "${DEVICE}"
)

echo "[1/6] CNN-only comparison model"
"${PYTHON_BIN}" train_depth_regressor.py \
  "${COMMON_ARGS[@]}" \
  --seed 2026 --cnn_only \
  --output_dir runs/temporal_baseline

echo "[2/6] Legacy geometry, default ROI, seed 2026"
"${PYTHON_BIN}" train_depth_regressor.py \
  "${COMMON_ARGS[@]}" \
  --seed 2026 --geometry_mode legacy \
  --output_dir runs/temporal_fusion

echo "[3/6] Legacy geometry, default ROI, seed 2027"
"${PYTHON_BIN}" train_depth_regressor.py \
  "${COMMON_ARGS[@]}" \
  --seed 2027 --geometry_mode legacy \
  --output_dir runs/temporal_legacy_seed2027

echo "[4/6] Legacy geometry, wide ROI, seed 2026"
"${PYTHON_BIN}" train_depth_regressor.py \
  "${COMMON_ARGS[@]}" \
  --seed 2026 --geometry_mode legacy \
  --crop 920 320 1300 720 \
  --output_dir runs/temporal_legacy_wide_seed2026

echo "[5/6] Legacy geometry, wide ROI, seed 2027"
"${PYTHON_BIN}" train_depth_regressor.py \
  "${COMMON_ARGS[@]}" \
  --seed 2027 --geometry_mode legacy \
  --crop 920 320 1300 720 \
  --output_dir runs/temporal_legacy_wide_seed2027

echo "[6/6] OOF-selected multi-model ensemble"
"${PYTHON_BIN}" optimize_multi_ensemble.py \
  --run_dirs \
    runs/temporal_baseline \
    runs/temporal_fusion \
    runs/temporal_legacy_seed2027 \
    runs/temporal_legacy_wide_seed2026 \
    runs/temporal_legacy_wide_seed2027 \
  --output_dir runs/temporal_multi_variant_ensemble \
  --weight_step 0.10

echo "Finished. Inspect runs/temporal_multi_variant_ensemble/multi_ensemble_metrics.json"
echo "Final submission: ${PROJECT_DIR}/runs/temporal_multi_variant_ensemble/submission.txt"
