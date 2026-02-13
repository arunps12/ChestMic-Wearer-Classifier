#!/usr/bin/env bash
# 06_extract_features.sh — Phase 4: Extract log-mel + CMVN + pooling features.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
CONFIG="${CONFIG:-${REPO_ROOT}/configs/v1.yaml}"

cd "${REPO_ROOT}"

export HF_HOME="${HF_HOME:-/scratch/users/arunps/.cache/huggingface}"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export TRANSFORMERS_CACHE="${HF_HOME}/transformers"

echo "=== Phase 4: Extract Features ==="
echo "Config: ${CONFIG}"
echo ""
echo "log-mel 80 bins + per-utterance CMVN + mean/std pooling → 160D"
echo ""

uv run wnw extract-features --config "${CONFIG}"

echo ""
echo "=== Feature extraction complete ==="
