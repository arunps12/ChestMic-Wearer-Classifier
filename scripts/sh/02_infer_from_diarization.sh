#!/usr/bin/env bash
# 02_infer_from_diarization.sh — Run wearer inference on diarization output.
# Usage: ./02_infer_from_diarization.sh <path_to_diarization.jsonl>
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
CONFIG="${REPO_ROOT}/configs/v1.yaml"

if [[ $# -lt 1 ]]; then
    echo "Usage: $0 <diarization_file.jsonl|csv>"
    exit 1
fi

DIARIZATION="$1"

echo "=== wnw: Inference from diarization ==="
echo "Config:       ${CONFIG}"
echo "Diarization:  ${DIARIZATION}"

cd "${REPO_ROOT}"

# Redirect HF cache to scratch
export HF_HOME="${HF_HOME:-/scratch/users/arunps/.cache/huggingface}"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export TRANSFORMERS_CACHE="${HF_HOME}/transformers"

uv run wnw infer --config "${CONFIG}" --diarization "${DIARIZATION}"

echo "=== Inference complete ==="
