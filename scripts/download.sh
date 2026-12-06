#!/bin/bash
# Download everything the gym needs (run on a node with internet; compute nodes are offline).
#
#   - Qwen/Qwen2.5-VL-{3B,7B,32B}-Instruct (pinned revisions), the verifier backbones the gym
#     allows (the reference uses 32B): ~7.5 + 16 + 67 GB in data/downloads/models/
#   - The paper's own VisualWebArena trajectories (Gemini-2.5-Flash agent, public Google
#     Drive folder linked from the official SGV repository), 168 trajectories, sanitized to
#     a label-free copy: ~0.56 GB in data/downloads/vwa_gemini_pool/
#     (see data/prepare_vwa_gemini.py and data/vwa_gemini/pool.json)
#   - PyTorch CUDA 12.1 wheels: ~0.75 GB in data/downloads/wheels/

set -euo pipefail

WORKSPACE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DOWNLOADS_DIR="${WORKSPACE_ROOT}/data/downloads"
WHEEL_DIR="${DOWNLOADS_DIR}/wheels"
mkdir -p "${DOWNLOADS_DIR}/models" "$WHEEL_DIR"

echo "=== SGV gym download ==="

# fetch_model <name> <revision> <file>...
fetch_model() {
    local name="$1" rev="$2"; shift 2
    local dir="${DOWNLOADS_DIR}/models/${name}"
    mkdir -p "${dir}"
    echo "Ensuring Qwen/${name}@${rev} is present at ${dir}"
    for f in "$@"; do
        if [ -f "${dir}/${f}" ]; then echo "  present: ${f}"; continue; fi
        echo "  fetching: ${f}"
        curl -L --fail --retry 8 --retry-delay 10 -C - \
            "https://huggingface.co/Qwen/${name}/resolve/${rev}/${f}" -o "${dir}/${f}.part"
        mv "${dir}/${f}.part" "${dir}/${f}"
    done
}

COMMON_FILES="chat_template.json config.json generation_config.json merges.txt model.safetensors.index.json preprocessor_config.json tokenizer.json tokenizer_config.json vocab.json"
fetch_model Qwen2.5-VL-32B-Instruct 7cfb30d71a1f4f49a57592323337a4a4727301da \
    ${COMMON_FILES} added_tokens.json special_tokens_map.json \
    $(for i in $(seq -w 1 18); do echo "model-000${i}-of-00018.safetensors"; done)
fetch_model Qwen2.5-VL-7B-Instruct cc594898137f460bfe9f0759e9844b3ce807cfb5 \
    ${COMMON_FILES} $(for i in 1 2 3 4 5; do echo "model-0000${i}-of-00005.safetensors"; done)
fetch_model Qwen2.5-VL-3B-Instruct 66285546d2b821cf421d4f5eb2576359d3770cd3 \
    ${COMMON_FILES} model-00001-of-00002.safetensors model-00002-of-00002.safetensors

echo "Downloading and sanitizing the paper's VisualWebArena trajectories..."
python3 "${WORKSPACE_ROOT}/data/prepare_vwa_gemini.py"

echo "Ensuring local PyTorch CUDA 12.1 wheels are present in $WHEEL_DIR"
for spec in "torch-2.5.1%2Bcu121-cp310-cp310-linux_x86_64.whl torch-2.5.1+cu121-cp310-cp310-linux_x86_64.whl" \
            "torchvision-0.20.1%2Bcu121-cp310-cp310-linux_x86_64.whl torchvision-0.20.1+cu121-cp310-cp310-linux_x86_64.whl"; do
    set -- ${spec}
    if [ -f "${WHEEL_DIR}/$2" ]; then echo "  present: $2"; continue; fi
    echo "  fetching: $2"
    curl -L --fail --retry 5 --retry-delay 5 -C - "https://download.pytorch.org/whl/cu121/$1" -o "${WHEEL_DIR}/$2"
done

python3 "${WORKSPACE_ROOT}/data/prepare_vwa_gemini.py" --check
echo "Download complete."
