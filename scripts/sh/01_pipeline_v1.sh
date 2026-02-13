#!/usr/bin/env bash
# 01_pipeline_v1.sh — Run the full wearer/non-wearer pipeline (v1).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
CONFIG="${REPO_ROOT}/configs/v1.yaml"

echo "=== wnw: Full pipeline v1 ==="
echo "Repo:   ${REPO_ROOT}"
echo "Config: ${CONFIG}"

cd "${REPO_ROOT}"

# Redirect HF cache to scratch
export HF_HOME="${HF_HOME:-/scratch/users/arunps/.cache/huggingface}"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export TRANSFORMERS_CACHE="${HF_HOME}/transformers"

echo ""
echo "--- Phase 0: Audit ---"
uv run wnw audit --config "${CONFIG}"

echo ""
echo "--- Phase 0: Setup scratch ---"
uv run wnw setup-scratch --config "${CONFIG}"

echo ""
echo "--- Phase 1: Download & export ---"
uv run wnw download-export --config "${CONFIG}"

echo ""
echo "--- Phase 2: Build master manifest ---"
uv run wnw build-master-manifest --config "${CONFIG}"

echo ""
echo "--- Phase 3: Simulate wearer / non_wearer ---"
uv run wnw simulate --config "${CONFIG}"

echo ""
echo "--- Phase 4: Extract features ---"
uv run wnw extract-features --config "${CONFIG}"

echo ""
echo "--- Phase 5: Train XGBoost ---"
uv run wnw train-xgb --config "${CONFIG}"

echo ""
echo "--- Phase 5: Evaluate ---"
uv run wnw eval --config "${CONFIG}"

echo ""
echo "=== Pipeline complete ==="
