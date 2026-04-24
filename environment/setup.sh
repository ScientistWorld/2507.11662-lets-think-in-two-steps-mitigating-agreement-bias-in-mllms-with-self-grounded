#!/bin/bash
# Install Python packages into the container overlay.
set -euo pipefail

WORKSPACE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_FILE="${WORKSPACE_ROOT}/logs/setup_probe.log"
mkdir -p "$(dirname "${LOG_FILE}")"
{
    echo "[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] setup_start pwd=$(pwd)"
    echo "[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] setup_python=$(command -v python3)"
    echo "[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] setup_workspace_root=${WORKSPACE_ROOT}"
} >> "${LOG_FILE}"

echo "Python version: $(python3 --version)"
# Python 3.10 compatibility for StrEnum is handled in the checked-in source tree.

export UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/uv-cache}"
mkdir -p "${UV_CACHE_DIR}"
echo "Using UV cache dir: ${UV_CACHE_DIR}"
echo "[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] setup_uv_cache=${UV_CACHE_DIR}" >> "${LOG_FILE}"

echo "Installing PyTorch (CUDA 12.1 wheels)..."
uv pip install --system torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
echo "[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] setup_after_torch" >> "${LOG_FILE}"

echo "Installing HuggingFace runtime..."
uv pip install --system transformers qwen_vl_utils accelerate bitsandbytes safetensors
echo "[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] setup_after_hf" >> "${LOG_FILE}"

echo "Installing SGV runtime dependencies..."
uv pip install --system \
    numpy pandas scipy scikit-learn \
    pyyaml pillow pathvalidate pydantic requests filelock \
    beautifulsoup4 openai aiolimiter tiktoken

echo "Package installation complete."
echo "[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] setup_complete" >> "${LOG_FILE}"
