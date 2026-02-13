#!/usr/bin/env bash
# pipeline_v1.sh — Run the full wearer/non-wearer pipeline (v1).
# Calls each stage script in order.
# Override config: CONFIG=/path/to/config.yaml ./pipeline_v1.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
export CONFIG="${CONFIG:-${REPO_ROOT}/configs/v1.yaml}"

echo "============================================================"
echo " wnw: Full pipeline v1"
echo "============================================================"
echo "Repo:   ${REPO_ROOT}"
echo "Config: ${CONFIG}"
echo "Time:   $(date -Iseconds)"
echo "============================================================"
echo ""

cd "${REPO_ROOT}"

# Redirect HF cache (override via env if needed)
export HF_HOME="${HF_HOME:-/scratch/users/arunps/.cache/huggingface}"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export TRANSFORMERS_CACHE="${HF_HOME}/transformers"

echo ">>> Stage 1/6: Download & export"
bash "${SCRIPT_DIR}/01_download_export.sh"
echo ""

echo ">>> Stage 2/6: Build master manifest"
bash "${SCRIPT_DIR}/02_build_master_manifest.sh"
echo ""

echo ">>> Stage 3/6: Simulate wearer / non_wearer"
bash "${SCRIPT_DIR}/03_simulate.sh"
echo ""

echo ">>> Stage 4/6: Extract features"
bash "${SCRIPT_DIR}/04_extract_features.sh"
echo ""

echo ">>> Stage 5/6: Train XGBoost"
bash "${SCRIPT_DIR}/05_train_xgb.sh"
echo ""

echo ">>> Stage 6/6: Evaluate"
bash "${SCRIPT_DIR}/06_eval.sh"
echo ""

echo "============================================================"
echo " Pipeline complete — $(date -Iseconds)"
echo "============================================================""
echo "============================================================"
