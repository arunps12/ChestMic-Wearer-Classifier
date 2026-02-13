#!/usr/bin/env bash
# 09_infer.sh — Phase 6: Identify wearer speaker from diarization output.
# Usage: ./09_infer.sh <diarization_file.jsonl|csv>
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
CONFIG="${CONFIG:-${REPO_ROOT}/configs/v1.yaml}"

if [[ $# -lt 1 ]]; then
    echo "Usage: $0 <diarization_file.jsonl|csv>"
    echo ""
    echo "Expected fields per row: audio_path, speaker, start, end"
    exit 1
fi

DIARIZATION="$1"

cd "${REPO_ROOT}"

export HF_HOME="${HF_HOME:-/scratch/users/arunps/.cache/huggingface}"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export TRANSFORMERS_CACHE="${HF_HOME}/transformers"

echo "=== Phase 6: Inference ==="
echo "Config:       ${CONFIG}"
echo "Diarization:  ${DIARIZATION}"
echo ""

uv run wnw infer --config "${CONFIG}" --diarization "${DIARIZATION}"

echo ""
echo "=== Inference complete ==="
