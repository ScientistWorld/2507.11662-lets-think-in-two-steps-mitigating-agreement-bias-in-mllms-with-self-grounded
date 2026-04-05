#!/bin/bash
# Install Python packages into the container overlay.
# These packages are needed for SGV verification with LLaVA/Qwen models.
set -e

echo "Installing Python packages..."

# PyTorch with CUDA 12.1 support
uv pip install --system torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Core ML libraries
uv pip install --system transformers accelerate sentencepiece tiktoken pillow scipy numpy pandas

# Model quantization (for running 7B models on single GPU)
uv pip install --system bitsandbytes safetensors

# Additional utilities
uv pip install --system einops

echo "Package installation complete."
