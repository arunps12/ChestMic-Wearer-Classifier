#!/usr/bin/env bash
# 08_eval.sh — Phase 5 (cont.): Evaluate trained model on test set.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
CONFIG="${CONFIG:-${REPO_ROOT}/configs/v1.yaml}"
SPLIT="${1:-test}"   # default to test; pass "val" as $1 to evaluate val set

cd "${REPO_ROOT}"

export HF_HOME="${HF_HOME:-/scratch/users/arunps/.cache/huggingface}"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export TRANSFORMERS_CACHE="${HF_HOME}/transformers"

echo "=== Phase 5: Evaluate ==="
echo "Config: ${CONFIG}"
echo "Split:  ${SPLIT}"
echo ""

uv run wnw eval --config "${CONFIG}" --split "${SPLIT}"

echo ""
echo "=== Evaluation complete ==="
