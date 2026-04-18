#!/bin/bash
# Download all data and models needed for the official SGV offline subset run.
#
# Estimated total download size: ~9 GB.
# Estimated disk usage after download: ~10 GB.
#   - Qwen/Qwen2.5-VL-3B-Instruct: ~8-9 GB in /home/user/data/downloads/models/
#   - AGRB/VWA 12-task subset JSONs + screenshots: << 1 GB in /home/user/data/downloads/agrb/

set -euo pipefail

MODEL_DIR="/home/user/data/downloads/models/Qwen2.5-VL-3B-Instruct"
MODEL_ID="Qwen/Qwen2.5-VL-3B-Instruct"

mkdir -p /home/user/data/downloads/models

echo "=== SGV official-subset download ==="

if [ -d "$MODEL_DIR" ] && [ -f "$MODEL_DIR/config.json" ]; then
    echo "Model already cached at $MODEL_DIR"
else
    echo "Downloading $MODEL_ID to $MODEL_DIR"
    python3 - "$MODEL_ID" "$MODEL_DIR" <<'PY'
import sys
from huggingface_hub import snapshot_download

model_id, model_dir = sys.argv[1], sys.argv[2]
snapshot_download(
    repo_id=model_id,
    local_dir=model_dir,
    local_dir_use_symlinks=False,
)
PY
fi

echo "Preparing AGRB/VWA subset manifests and downloading trajectory assets..."
python3 /home/user/data/prepare_agrb_subset.py --download

echo "Download complete."
echo "Model cache:"
ls -la "$MODEL_DIR" | sed -n '1,10p'
echo
echo "Subset manifest:"
cat /home/user/data/agrb_vwa_subset/manifest.json
