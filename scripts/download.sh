#!/bin/bash
# Download everything the gym needs (run on a node with internet; compute nodes are offline).
#
#   - Qwen/Qwen2.5-VL-3B-Instruct (pinned revision): ~7.5 GB in data/downloads/models/
#   - AgentRewardBench / VisualWebArena trajectory pool (161 agent-terminated trajectories,
#     pinned dataset revision), sanitized to the gym's label-free format:
#     ~0.4 GB in data/downloads/agrb_vwa_pool/ (see data/prepare_agrb_vwa.py)
#   - PyTorch CUDA 12.1 wheels: ~0.75 GB in data/downloads/wheels/

set -euo pipefail

WORKSPACE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DOWNLOADS_DIR="${WORKSPACE_ROOT}/data/downloads"

MODEL_DIR="${DOWNLOADS_DIR}/models/Qwen2.5-VL-3B-Instruct"
MODEL_ID="Qwen/Qwen2.5-VL-3B-Instruct"
MODEL_REVISION="66285546d2b821cf421d4f5eb2576359d3770cd3"
MODEL_BASE_URL="https://huggingface.co/${MODEL_ID}/resolve/${MODEL_REVISION}"
WHEEL_DIR="${DOWNLOADS_DIR}/wheels"
TORCH_WHEEL_URL="https://download.pytorch.org/whl/cu121/torch-2.5.1%2Bcu121-cp310-cp310-linux_x86_64.whl"
TORCH_WHEEL_PATH="${WHEEL_DIR}/torch-2.5.1+cu121-cp310-cp310-linux_x86_64.whl"
TORCHVISION_WHEEL_URL="https://download.pytorch.org/whl/cu121/torchvision-0.20.1%2Bcu121-cp310-cp310-linux_x86_64.whl"
TORCHVISION_WHEEL_PATH="${WHEEL_DIR}/torchvision-0.20.1+cu121-cp310-cp310-linux_x86_64.whl"

mkdir -p "${DOWNLOADS_DIR}/models" "$WHEEL_DIR"

echo "=== SGV gym download ==="

echo "Ensuring $MODEL_ID is present at $MODEL_DIR"
mkdir -p "$MODEL_DIR"
while IFS= read -r filename; do
    if [ -f "$MODEL_DIR/$filename" ]; then
        echo "  present: $filename"
        continue
    fi
    echo "  fetching: $filename"
    curl -L --fail --retry 5 --retry-delay 5 -C - \
        "$MODEL_BASE_URL/$filename" \
        -o "$MODEL_DIR/$filename"
done <<'EOF'
chat_template.json
config.json
generation_config.json
merges.txt
model-00001-of-00002.safetensors
model-00002-of-00002.safetensors
model.safetensors.index.json
preprocessor_config.json
tokenizer.json
tokenizer_config.json
vocab.json
EOF

echo "Downloading and sanitizing the AgentRewardBench/VisualWebArena trajectory pool..."
python3 "${WORKSPACE_ROOT}/data/prepare_agrb_vwa.py"

echo "Ensuring local PyTorch CUDA 12.1 wheels are present in $WHEEL_DIR"
if [ -f "${TORCH_WHEEL_PATH}" ]; then
    echo "  present: $(basename "${TORCH_WHEEL_PATH}")"
else
    echo "  fetching: $(basename "${TORCH_WHEEL_PATH}")"
    curl -L --fail --retry 5 --retry-delay 5 -C - \
        "${TORCH_WHEEL_URL}" \
        -o "${TORCH_WHEEL_PATH}"
fi

if [ -f "${TORCHVISION_WHEEL_PATH}" ]; then
    echo "  present: $(basename "${TORCHVISION_WHEEL_PATH}")"
else
    echo "  fetching: $(basename "${TORCHVISION_WHEEL_PATH}")"
    curl -L --fail --retry 5 --retry-delay 5 -C - \
        "${TORCHVISION_WHEEL_URL}" \
        -o "${TORCHVISION_WHEEL_PATH}"
fi

python3 "${WORKSPACE_ROOT}/data/prepare_agrb_vwa.py" --check

echo "Download complete."
ls -la "$MODEL_DIR" | sed -n '1,10p'
