#!/usr/bin/env bash
# 04_build_master_manifest.sh — Phase 2: Build master manifest from exports.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
CONFIG="${CONFIG:-${REPO_ROOT}/configs/v1.yaml}"

cd "${REPO_ROOT}"

export HF_HOME="${HF_HOME:-/scratch/users/arunps/.cache/huggingface}"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export TRANSFORMERS_CACHE="${HF_HOME}/transformers"

echo "=== Phase 2: Build Master Manifest ==="
echo "Config: ${CONFIG}"
echo ""

uv run wnw build-master-manifest --config "${CONFIG}"

echo ""
echo "=== Master manifest complete ==="
