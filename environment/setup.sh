#!/bin/bash
# Install the Python runtime required for the packaged local-Qwen SGV run.
set -euo pipefail

WORKSPACE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_FILE="${WORKSPACE_ROOT}/logs/setup_probe.log"
WHEEL_DIR="${WORKSPACE_ROOT}/data/downloads/wheels"
UV_BIN="$(type -P uv || true)"

mkdir -p "$(dirname "${LOG_FILE}")"

if [ -z "${UV_BIN}" ]; then
    echo "uv is required but was not found on PATH" >&2
    exit 1
fi

export UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/uv-cache}"
mkdir -p "${UV_CACHE_DIR}"

{
    echo "[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] setup_start"
    echo "workspace_root=${WORKSPACE_ROOT}"
    echo "python_bin=$(command -v python3)"
    echo "python_version=$(python3 --version)"
    echo "uv_bin=${UV_BIN}"
    echo "uv_cache_dir=${UV_CACHE_DIR}"
} | tee -a "${LOG_FILE}"

run_uv() {
    echo "[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] uv $*" | tee -a "${LOG_FILE}"
    "${UV_BIN}" pip install --system "$@" 2>&1 | tee -a "${LOG_FILE}"
}

if [ -f "${WHEEL_DIR}/torch-2.5.1+cu121-cp310-cp310-linux_x86_64.whl" ] && \
   [ -f "${WHEEL_DIR}/torchvision-0.20.1+cu121-cp310-cp310-linux_x86_64.whl" ]; then
    run_uv "${WHEEL_DIR}/torch-2.5.1+cu121-cp310-cp310-linux_x86_64.whl" \
        "${WHEEL_DIR}/torchvision-0.20.1+cu121-cp310-cp310-linux_x86_64.whl"
else
    run_uv \
        --index-url https://download.pytorch.org/whl/cu121 \
        torch==2.5.1+cu121 \
        torchvision==0.20.1+cu121
fi

run_uv \
    accelerate \
    aiolimiter \
    anthropic \
    beautifulsoup4 \
    filelock \
    ftfy \
    google-genai \
    langdetect \
    matplotlib \
    numpy \
    openai \
    pandas \
    pathvalidate \
    pillow \
    pydantic \
    pyyaml \
    qwen-vl-utils \
    requests \
    safetensors \
    scikit-learn \
    scipy \
    sentencepiece \
    tiktoken \
    transformers

python3 -m py_compile \
    "${WORKSPACE_ROOT}/method/official/offline_experiments/config_run.py" \
    "${WORKSPACE_ROOT}/eval/evaluate.py" \
    "${WORKSPACE_ROOT}/validate.py"

echo "[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] setup_complete" | tee -a "${LOG_FILE}"
