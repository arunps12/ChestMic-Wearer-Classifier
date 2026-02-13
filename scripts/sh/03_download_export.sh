#!/usr/bin/env bash
# 03_download_export.sh — Phase 1: Download / export datasets to scratch.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
CONFIG="${CONFIG:-${REPO_ROOT}/configs/v1.yaml}"

cd "${REPO_ROOT}"

export HF_HOME="${HF_HOME:-/scratch/users/arunps/.cache/huggingface}"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export TRANSFORMERS_CACHE="${HF_HOME}/transformers"

echo "=== Phase 1: Download & Export ==="
echo "Config:  ${CONFIG}"
echo "HF_HOME: ${HF_HOME}"
echo ""
echo "All audio will be written to scratch only — never inside the repo."
echo ""

uv run wnw download-export --config "${CONFIG}"

echo ""
echo "=== Download & export complete ==="
