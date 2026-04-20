#!/bin/bash
# GPU job entrypoint for the official AGRB/VWA subset reproduction run.
#
# This job runs the official offline pipeline on the scored 46-task AGRB/VWA
# subset with an open-weight substitute model and produces `scoring/scores.json`.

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

echo "[1/2] Checking/Generating evaluation results..."
RESULT_DIR="/home/user/method/official/offline_experiments/results/agrb_vwa/agrb_qwen2.5-vl-subset/qwen2.5-vl-3b-local-zero-random"
if [ "${CLEAN_RUN:-0}" = "1" ] && [ -d "$RESULT_DIR" ]; then
    echo "CLEAN_RUN=1, removing existing subset results from $RESULT_DIR"
    rm -rf "$RESULT_DIR"
elif [ -d "$RESULT_DIR" ]; then
    echo "Resuming from any existing partial subset results in $RESULT_DIR"
else
    echo "No prior subset results found. Starting from an empty result directory."
fi

echo "Running official SGV offline config..."
bash /home/user/scripts/method.sh

echo "[2/2] Aggregating stats into scoring/scores.json..."
bash /home/user/scripts/evaluate.sh

echo "Smoke test completed."
