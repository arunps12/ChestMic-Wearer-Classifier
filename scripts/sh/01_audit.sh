#!/usr/bin/env bash
# 01_audit.sh — Phase 0: Audit repo structure and scratch layout.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
CONFIG="${CONFIG:-${REPO_ROOT}/configs/v1.yaml}"

cd "${REPO_ROOT}"

export HF_HOME="${HF_HOME:-/scratch/users/arunps/.cache/huggingface}"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export TRANSFORMERS_CACHE="${HF_HOME}/transformers"

echo "=== Phase 0: Audit ==="
echo "Config: ${CONFIG}"
echo "HF_HOME: ${HF_HOME}"
echo ""

uv run wnw audit --config "${CONFIG}"

echo ""
echo "=== Audit complete ==="
