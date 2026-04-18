#!/bin/bash
# GPU job entrypoint for the official AGRB/VWA subset smoke test.
#
# This job validates that the official offline pipeline can run locally with an
# open-weight substitute model and produce `scoring/scores.json`.

set -euo pipefail

cd /home/user

echo "=== SGV official-subset smoke test ==="
date -u

if [ ! -d /home/user/data/downloads/models/Qwen2.5-VL-3B-Instruct ]; then
    echo "Missing model cache: /home/user/data/downloads/models/Qwen2.5-VL-3B-Instruct"
    exit 1
fi

python3 /home/user/data/prepare_agrb_subset.py

if [ ! -d /home/user/data/downloads/agrb/trajectories ]; then
    echo "Missing AGRB trajectory assets under /home/user/data/downloads/agrb/trajectories"
    exit 1
fi

echo "[1/2] Running official SGV offline config on the AGRB/VWA subset..."
bash /home/user/scripts/method.sh

echo "[2/2] Aggregating stats into scoring/scores.json..."
bash /home/user/scripts/evaluate.sh

echo "Smoke test completed."
