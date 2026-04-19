#!/bin/bash
# Install Python packages into the container overlay.
set -e

# Redirect fakeroot INFO messages to stdout so they're not captured as STDERR.
exec 2>&1

echo "Installing PyTorch (CUDA 12.1 wheels)..."
uv pip install --system torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

echo "Installing the official SGV codebase and offline/VWA extras..."
uv pip install --system -e "/home/user/method/official[offline,vwa]"

echo "Installing optional inference helpers used by the local Qwen2.5-VL setup..."
uv pip install --system bitsandbytes safetensors

echo "Package installation complete."
