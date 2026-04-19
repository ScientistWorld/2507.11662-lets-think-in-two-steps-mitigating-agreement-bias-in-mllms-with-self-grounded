#!/bin/bash
# Install Python packages into the container overlay.
set -e

# Redirect fakeroot INFO messages to stdout so they're not captured as STDERR.
exec 2>&1

echo "Python version: $(python3 --version)"

# Create a sitecustomize.py that injects StrEnum into sys.modules before any imports.
# This fixes the StrEnum ImportError on Python < 3.11 without patching source files.
SITECUSTOMIZE=$(python3 -c "import site; print(site.getsitepackages()[0])")
cat > "$SITECUSTOMIZE/sitecustomize.py" << 'PYEOF'
"""
sitecustomize.py - Injects StrEnum into sys.modules for Python < 3.11 compatibility.
This runs automatically on Python startup.
"""
import sys
from enum import Enum

# Only inject if StrEnum is not available (Python < 3.11)
if not hasattr(__builtins__, 'StrEnum') and 'StrEnum' not in dir(__builtins__):
    class StrEnum(str, Enum):
        """
        Backport of PEP 672 / Python 3.11's StrEnum for older Python versions.
        StrEnum is a string that is also an Enum.
        """
        pass
    # Inject into sys.modules so 'from enum import StrEnum' works
    sys.modules['enum'].StrEnum = StrEnum
PYEOF
echo "Created sitecustomize.py at $SITECUSTOMIZE"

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
