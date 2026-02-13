#!/usr/bin/env bash
# 07_train_xgb.sh — Phase 5: Train XGBoost binary classifier.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
CONFIG="${CONFIG:-${REPO_ROOT}/configs/v1.yaml}"

cd "${REPO_ROOT}"

export HF_HOME="${HF_HOME:-/scratch/users/arunps/.cache/huggingface}"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export TRANSFORMERS_CACHE="${HF_HOME}/transformers"

echo "=== Phase 5: Train XGBoost ==="
echo "Config: ${CONFIG}"
echo ""
echo "Objective: binary:logistic  |  Model → scratch/models/"
echo ""

uv run wnw train-xgb --config "${CONFIG}"

echo ""
echo "=== Training complete ==="
