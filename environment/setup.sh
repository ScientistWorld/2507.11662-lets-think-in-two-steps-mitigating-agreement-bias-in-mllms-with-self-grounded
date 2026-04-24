#!/bin/bash
# Install Python packages into the container overlay.
set -euo pipefail

echo "Python version: $(python3 --version)"
# Python 3.10 compatibility for StrEnum is handled in the checked-in source tree.

export UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/uv-cache}"
mkdir -p "${UV_CACHE_DIR}"
echo "Using UV cache dir: ${UV_CACHE_DIR}"

echo "Installing PyTorch (CUDA 12.1 wheels)..."
uv pip install --system torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

echo "Installing HuggingFace runtime..."
uv pip install --system transformers qwen_vl_utils accelerate bitsandbytes safetensors

echo "Installing SGV runtime dependencies..."
uv pip install --system \
    numpy pandas scipy scikit-learn \
    pyyaml pillow pathvalidate pydantic requests filelock \
    beautifulsoup4 openai aiolimiter tiktoken

echo "Package installation complete."
