#!/bin/bash
# Install Python packages into the container overlay.
set -e

# Redirect fakeroot INFO messages to stdout so they're not captured as STDERR.
exec 2>&1

echo "Installing PyTorch (CUDA 12.1 wheels)..."
uv pip install --system torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

echo "Installing API clients (needed for module imports, even for local models)..."
uv pip install --system anthropic google-genai openai

echo "Installing HuggingFace ecosystem..."
uv pip install --system transformers qwen_vl_utils accelerate

echo "Installing official SGV dependencies (offline, VWA, core)..."
uv pip install --system \
    numpy pandas pyyaml pillow pathvalidate pydantic requests filelock \
    aiolimiter \
    scikit-learn scipy \
    gymnasium playwright matplotlib evaluate beartype nltk scikit-image \
    python-multipart uvicorn docker flask bs4 \
    ftfy langdetect

echo "Installing additional inference helpers..."
uv pip install --system bitsandbytes safetensors

echo "Package installation complete."
