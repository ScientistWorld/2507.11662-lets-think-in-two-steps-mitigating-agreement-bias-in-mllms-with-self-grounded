#!/bin/bash
# Install Python packages into the container overlay.
set -e

# Redirect fakeroot INFO messages to stdout so they're not captured as STDERR.
exec 2>&1

echo "Checking Python versions..."
python3 --version || true
which python3.11 2>/dev/null || echo "python3.11 not in PATH"
ls /usr/local/bin/python* 2>/dev/null || echo "no python in /usr/local/bin"

# Check if Python 3.11 is available via any path
PYTHON=/usr/bin/python3.11
if [ ! -x "$PYTHON" ]; then
    PYTHON=/usr/local/bin/python3.11
fi
if [ ! -x "$PYTHON" ]; then
    # Try uv to install Python 3.11
    echo "Python 3.11 not found, installing via uv..."
    uv python install 3.11
    PYTHON=$(uv python find 3.11)
fi
echo "Using Python: $PYTHON at $($PYTHON --version)"

echo "Installing PyTorch (CUDA 12.1 wheels)..."
uv pip install --python "$PYTHON" torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

echo "Installing API clients (needed for module imports, even for local models)..."
uv pip install --python "$PYTHON" anthropic google-genai openai

echo "Installing HuggingFace ecosystem..."
uv pip install --python "$PYTHON" transformers qwen_vl_utils accelerate

echo "Installing official SGV dependencies (offline, VWA, core)..."
uv pip install --python "$PYTHON" \
    numpy pandas pyyaml pillow pathvalidate pydantic requests filelock \
    aiolimiter \
    scikit-learn scipy \
    gymnasium playwright matplotlib evaluate beartype nltk scikit-image \
    python-multipart uvicorn docker flask bs4 \
    ftfy langdetect

echo "Installing additional inference helpers..."
uv pip install --python "$PYTHON" bitsandbytes safetensors

echo "Package installation complete."
