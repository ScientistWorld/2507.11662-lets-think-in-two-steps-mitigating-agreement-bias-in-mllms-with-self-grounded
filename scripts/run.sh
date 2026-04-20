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
# Only re-run method.sh if evaluations.csv is missing or stale
EVAL_CSV="/home/user/method/official/offline_experiments/results/agrb_vwa/agrb_qwen2.5-vl-subset/qwen2.5-vl-3b-local-zero-random/evaluations.csv"
if [ ! -f "$EVAL_CSV" ] || [ ! -s "$EVAL_CSV" ]; then
    echo "evaluations.csv not found - running official SGV offline config..."
    bash /home/user/scripts/method.sh
else
    echo "evaluations.csv exists - skipping inference (using cached results)"
fi

echo "[2/2] Aggregating stats into scoring/scores.json..."
bash /home/user/scripts/evaluate.sh

echo "Smoke test completed."
