#!/usr/bin/env bash
# 05_simulate.sh — Phase 3: Simulate wearer vs non_wearer (speaker-invariant).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
CONFIG="${CONFIG:-${REPO_ROOT}/configs/v1.yaml}"

cd "${REPO_ROOT}"

export HF_HOME="${HF_HOME:-/scratch/users/arunps/.cache/huggingface}"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export TRANSFORMERS_CACHE="${HF_HOME}/transformers"

echo "=== Phase 3: Simulate wearer / non_wearer ==="
echo "Config: ${CONFIG}"
echo ""
echo "Same speech pool used for BOTH classes (speaker-invariant)."
echo "Synthetic audio → scratch only."
echo ""

uv run wnw simulate --config "${CONFIG}"

echo ""
echo "=== Simulation complete (wearer manifest + train/val/test splits written) ==="
