#!/usr/bin/env bash
# 00_env_uv.sh — Create / update uv environment and install dependencies.
# Does NOT download datasets.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

echo "=== wnw: Environment setup ==="
echo "Repo root: ${REPO_ROOT}"
cd "${REPO_ROOT}"

# Redirect HF cache to scratch (never $HOME)
export HF_HOME="${HF_HOME:-/scratch/users/arunps/.cache/huggingface}"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export TRANSFORMERS_CACHE="${HF_HOME}/transformers"
echo "HF_HOME=${HF_HOME}"

# Sync uv environment
echo "--- uv sync ---"
uv sync

echo "=== Environment ready ==="
echo "Run:  uv run wnw --help"
