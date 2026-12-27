#!/usr/bin/env bash
# Train the ResNet baseline and CNN+geometry model, then select an OOF-tuned ensemble.
# Usage: bash run_depth_pipeline.sh /home/ubuntu/jrz5.6/student_package1

set -euo pipefail

PROJECT_DIR="${1:-/home/ubuntu/jrz5.6/student_package1}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
DEVICE="${DEVICE:-cuda}"
EPOCHS="${EPOCHS:-80}"
PATIENCE="${PATIENCE:-18}"
BATCH_SIZE="${BATCH_SIZE:-8}"
NUM_WORKERS="${NUM_WORKERS:-2}"
SEED="${SEED:-2026}"
TEMPORAL_GAP="${TEMPORAL_GAP:-1}"
GEOMETRY_MODE="${GEOMETRY_MODE:-physical_lite}"

if [[ ! -d "${PROJECT_DIR}/train/images" || ! -d "${PROJECT_DIR}/test/images" ]]; then
  echo "Expected train/images and test/images under ${PROJECT_DIR}" >&2
  exit 1
fi

cd "${PROJECT_DIR}"
for script in train_depth_regressor.py optimize_ensemble.py; do
  if [[ ! -f "${script}" ]]; then
    echo "Missing ${PROJECT_DIR}/${script}" >&2
    exit 1
  fi
done

PRETRAINED_ARGS=()
if [[ "${NO_PRETRAINED:-0}" == "1" ]]; then
  PRETRAINED_ARGS+=(--no_pretrained)
fi

COMMON_ARGS=(
  --train_dir "${PROJECT_DIR}/train"
  --test_dir "${PROJECT_DIR}/test"
  --mode cv
  --folds 5
  --split_strategy temporal_purged
  --temporal_gap "${TEMPORAL_GAP}"
  --epochs "${EPOCHS}"
  --patience "${PATIENCE}"
  --batch_size "${BATCH_SIZE}"
  --num_workers "${NUM_WORKERS}"
  --device "${DEVICE}"
  --seed "${SEED}"
)

echo "[1/3] Training CNN-only baseline"
"${PYTHON_BIN}" train_depth_regressor.py \
  "${COMMON_ARGS[@]}" \
  "${PRETRAINED_ARGS[@]}" \
  --cnn_only \
  --output_dir "${PROJECT_DIR}/runs/baseline_seed${SEED}"

echo "[2/3] Training CNN + geometric-feature fusion model"
"${PYTHON_BIN}" train_depth_regressor.py \
  "${COMMON_ARGS[@]}" \
  "${PRETRAINED_ARGS[@]}" \
  --geometry_mode "${GEOMETRY_MODE}" \
  --output_dir "${PROJECT_DIR}/runs/fusion_seed${SEED}"

echo "[3/3] Selecting OOF-tuned ensemble and writing final submission"
"${PYTHON_BIN}" optimize_ensemble.py \
  --baseline_dir "${PROJECT_DIR}/runs/baseline_seed${SEED}" \
  --fusion_dir "${PROJECT_DIR}/runs/fusion_seed${SEED}" \
  --output_dir "${PROJECT_DIR}/runs/ensemble_seed${SEED}"

echo "Finished. Final submission: ${PROJECT_DIR}/runs/ensemble_seed${SEED}/submission.txt"
