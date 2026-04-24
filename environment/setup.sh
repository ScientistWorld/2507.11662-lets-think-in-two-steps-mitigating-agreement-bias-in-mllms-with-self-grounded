#!/bin/bash
# Split-evaluation jobs only need the Python standard library.
set -euo pipefail

WORKSPACE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_FILE="${WORKSPACE_ROOT}/logs/setup_probe.log"
mkdir -p "$(dirname "${LOG_FILE}")"

echo "Python version: $(python3 --version)"

export UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/uv-cache}"
mkdir -p "${UV_CACHE_DIR}"
echo "Using UV cache dir: ${UV_CACHE_DIR}"

{
    echo "[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] setup_start pwd=$(pwd)"
    echo "[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] workspace_root=${WORKSPACE_ROOT}"
    echo "[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] python_bin=$(command -v python3)"
    echo "[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] uv_cache_dir=${UV_CACHE_DIR}"
} >> "${LOG_FILE}"

echo "Validating stdlib-only evaluation entrypoints..."
python3 -m py_compile \
    "${WORKSPACE_ROOT}/eval/train/evaluate.py" \
    "${WORKSPACE_ROOT}/eval/test/evaluate.py" \
    "${WORKSPACE_ROOT}/validate.py"

echo "No additional Python packages are required for split evaluation."
echo "[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] setup_complete" >> "${LOG_FILE}"
