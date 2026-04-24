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

echo "Installing API clients..."
uv pip install --system anthropic google-genai openai

echo "Installing HuggingFace ecosystem..."
uv pip install --system transformers qwen_vl_utils accelerate

echo "Installing official SGV dependencies..."
uv pip install --system \
    numpy pandas pyyaml pillow pathvalidate pydantic requests filelock \
    aiolimiter tiktoken \
    scikit-learn scipy \
    gymnasium playwright matplotlib evaluate beartype nltk scikit-image \
    python-multipart uvicorn docker flask bs4 \
    ftfy langdetect

echo "Installing additional inference helpers..."
uv pip install --system bitsandbytes safetensors

echo "Package installation complete."
