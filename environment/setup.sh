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

UV_BIN="$(type -P uv || true)"
if [ -z "${UV_BIN}" ] && [ -x /opt/uv/bin/uv ]; then
    UV_BIN=/opt/uv/bin/uv
fi

{
    echo "[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] setup_uv_bin=${UV_BIN:-MISSING}"
    echo "[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] setup_timeout_bin=$(type -P timeout || echo MISSING)"
} >> "${LOG_FILE}"

if [ -z "${UV_BIN}" ]; then
    echo "uv executable not found" >&2
    exit 1
fi

run_uv_pip_install() {
    local label="$1"
    shift
    echo "[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] setup_install_start=${label}" >> "${LOG_FILE}"
    if ! "${UV_BIN}" pip install --system "$@" >> "${LOG_FILE}" 2>&1; then
        echo "[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] setup_install_failed=${label}" >> "${LOG_FILE}"
        return 1
    fi
    echo "[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] setup_install_done=${label}" >> "${LOG_FILE}"
}

TORCH_WHEEL_DIR="${WORKSPACE_ROOT}/data/downloads/wheels"
TORCH_WHEEL="${TORCH_WHEEL_DIR}/torch-2.5.1+cu121-cp310-cp310-linux_x86_64.whl"
TORCHVISION_WHEEL="${TORCH_WHEEL_DIR}/torchvision-0.20.1+cu121-cp310-cp310-linux_x86_64.whl"

echo "Installing PyTorch prerequisites..."
run_uv_pip_install torch_prereqs filelock typing_extensions sympy networkx jinja2 fsspec numpy pillow
echo "[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] setup_after_torch_prereqs" >> "${LOG_FILE}"

if [ -f "${TORCH_WHEEL}" ] && [ -f "${TORCHVISION_WHEEL}" ]; then
    echo "Installing PyTorch from local wheelhouse..."
    echo "[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] setup_torch_source=local_wheels dir=${TORCH_WHEEL_DIR}" >> "${LOG_FILE}"
    run_uv_pip_install torch_local_wheels "${TORCH_WHEEL}" "${TORCHVISION_WHEEL}"
else
    echo "Installing PyTorch (CUDA 12.1 wheels) from PyTorch index..."
    echo "[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] setup_torch_source=remote_index" >> "${LOG_FILE}"
    run_uv_pip_install torch_remote_index \
        torch==2.5.1+cu121 \
        torchvision==0.20.1+cu121 \
        --index-url https://download.pytorch.org/whl/cu121
fi
echo "[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] setup_after_torch" >> "${LOG_FILE}"

echo "Installing HuggingFace runtime..."
run_uv_pip_install hf_runtime transformers qwen_vl_utils accelerate bitsandbytes safetensors
echo "[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] setup_after_hf" >> "${LOG_FILE}"

echo "Installing SGV runtime dependencies..."
run_uv_pip_install sgv_runtime \
    numpy pandas scipy scikit-learn \
    pyyaml pillow pathvalidate pydantic requests filelock \
    beautifulsoup4 openai aiolimiter tiktoken

echo "Package installation complete."
echo "[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] setup_complete" >> "${LOG_FILE}"
