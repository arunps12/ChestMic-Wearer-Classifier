#!/usr/bin/env bash
# 10_eda.sh — Phase 7: EDA & sanity checks.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
CONFIG="${CONFIG:-${REPO_ROOT}/configs/v1.yaml}"

cd "${REPO_ROOT}"

export HF_HOME="${HF_HOME:-/scratch/users/arunps/.cache/huggingface}"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export TRANSFORMERS_CACHE="${HF_HOME}/transformers"

echo "=== Phase 7: EDA & Sanity Checks ==="
echo "Config: ${CONFIG}"
echo ""
echo "- Manifest stats (label counts, durations)"
echo "- Sample rate spot-check"
echo "- Paired wearer / non_wearer listening samples"
echo ""

uv run python -m wearer_nonwearer.eda --config "${CONFIG}"

echo ""
echo "=== EDA complete ==="
