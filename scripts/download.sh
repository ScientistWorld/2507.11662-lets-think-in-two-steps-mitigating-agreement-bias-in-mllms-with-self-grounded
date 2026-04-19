#!/bin/bash
# Download all data and models needed for the official SGV offline subset run.
#
# Estimated total download size: ~9-10 GB.
# Estimated disk usage after download: ~10-11 GB.
#   - Qwen/Qwen2.5-VL-3B-Instruct: ~8-9 GB in /home/user/data/downloads/models/
#   - AGRB/VWA 46-task subset JSONs + screenshots: ~1 GB in /home/user/data/downloads/agrb/

set -euo pipefail

MODEL_DIR="/home/user/data/downloads/models/Qwen2.5-VL-3B-Instruct"
MODEL_ID="Qwen/Qwen2.5-VL-3B-Instruct"
MODEL_BASE_URL="https://huggingface.co/${MODEL_ID}/resolve/main"
AGRB_DIR="/home/user/data/downloads/agrb"
MANIFEST_PATH="/home/user/data/agrb_vwa_subset/manifest.json"

mkdir -p /home/user/data/downloads/models "$AGRB_DIR"

echo "=== SGV official-subset download ==="

if [ -d "$MODEL_DIR" ] && [ -f "$MODEL_DIR/config.json" ]; then
    echo "Model already cached at $MODEL_DIR"
else
    echo "Downloading $MODEL_ID to $MODEL_DIR"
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
fi

echo "Preparing AGRB/VWA subset manifests and downloading trajectory assets..."
python3 /home/user/data/prepare_agrb_subset.py --download

if [ ! -d "$AGRB_DIR/trajectories" ]; then
    echo "Expected AGRB trajectory assets under $AGRB_DIR/trajectories, but none were found."
    exit 1
fi

if [ ! -f "$MANIFEST_PATH" ]; then
    echo "Expected subset manifest at $MANIFEST_PATH, but it was not created."
    exit 1
fi

echo "Download complete."
echo "Model cache:"
ls -la "$MODEL_DIR" | sed -n '1,10p'
echo
echo "Subset manifest:"
cat "$MANIFEST_PATH"
