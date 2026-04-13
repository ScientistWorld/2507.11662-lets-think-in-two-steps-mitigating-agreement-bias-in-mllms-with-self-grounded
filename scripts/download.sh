#!/bin/bash
# Download all data and models needed for SGV reproduction.
#
# Estimated total download size: ~7 GB (Qwen-2.5-1.5B-Instruct)
# Note: LLaVA-1.5-7b (~7B params) may already be in shared cache.
#
# This script checks for pre-existing models and only downloads if needed.
# Models should be accessible from: /home/user/shared/models/

set -e

echo "=== SGV Reproduction - Download Script ==="

# Check for Qwen model (needed for text-only verification)
if [ -d "/home/user/shared/models/Qwen2.5-1.5B-Instruct" ]; then
    echo "Qwen2.5-1.5B-Instruct: FOUND at /home/user/shared/models/Qwen2.5-1.5B-Instruct"
else
    echo "Qwen2.5-1.5B-Instruct: NOT FOUND - downloading..."
    huggingface-cli download Qwen/Qwen2.5-1.5B-Instruct \
        --local-dir /home/user/shared/models/Qwen2.5-1.5B-Instruct
fi

# Check for LLaVA model (for multimodal verification)
if [ -d "/home/user/shared/models/llava-v1.5-7b" ]; then
    echo "LLaVA-1.5-7b: FOUND at /home/user/shared/models/llava-v1.5-7b"
else
    echo "LLaVA-1.5-7b: NOT FOUND - downloading..."
    huggingface-cli download liuhaotian/llava-v1.5-7b \
        --local-dir /home/user/shared/models/llava-v1.5-7b
fi

# Generate the repaired web-only substitute benchmark used for minimum validation.
echo "Generating repaired synthetic trajectory dataset..."
python3 /home/user/data/generate_trajectories.py \
    --n_samples 30 \
    --task_family web \
    --output /home/user/data/synthetic_trajectories.json \
    --seed 42

echo "=== Download complete ==="
echo ""
echo "Models available:"
ls -la /home/user/shared/models/Qwen2.5-1.5B-Instruct/ 2>/dev/null || echo "  Qwen: not found"
ls -la /home/user/shared/models/llava-v1.5-7b/ 2>/dev/null || echo "  LLaVA: not found"
echo ""
echo "Dataset generated:"
ls -la /home/user/data/synthetic_trajectories.json 2>/dev/null || echo "  Synthetic data: not found"
