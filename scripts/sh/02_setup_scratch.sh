#!/usr/bin/env bash
# 02_setup_scratch.sh — Phase 0: Create scratch directory structure.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
CONFIG="${CONFIG:-${REPO_ROOT}/configs/v1.yaml}"

cd "${REPO_ROOT}"

export HF_HOME="${HF_HOME:-/scratch/users/arunps/.cache/huggingface}"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export TRANSFORMERS_CACHE="${HF_HOME}/transformers"

echo "=== Phase 0: Setup Scratch ==="
echo "Config: ${CONFIG}"
echo ""

uv run wnw setup-scratch --config "${CONFIG}"

echo ""
echo "=== Scratch setup complete ==="
