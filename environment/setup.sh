#!/bin/bash
# Install Python packages into the container overlay.
# SGV verification with Qwen/LLaVA models.
set -e

# Redirect fakeroot INFO messages to stdout so they're not captured as STDERR
exec 2>&1

echo "Installing Python packages..."

# PyTorch with CUDA 12.1 — essential for GPU model inference
# Using cu121 index (smallest CUDA-enabled build)
uv pip install --system torch --index-url https://download.pytorch.org/whl/cu121

# Core packages for model loading, quantization, and inference
uv pip install --system transformers accelerate bitsandbytes safetensors pillow

echo "Package installation complete."
