#!/bin/bash
# Evaluation script for the official SGV offline pipeline.
#
# Reads the official `consolidated_stats.csv` output and writes
# `/home/user/scoring/scores.json` in the gym contract format.

set -euo pipefail

STATS_CSV="${STATS_CSV:-/home/user/method/official/offline_experiments/results/agrb_vwa/consolidated_stats.csv}"
OUTPUT_PATH="${OUTPUT_PATH:-/home/user/scoring/scores.json}"

cd /home/user/method/official
export PYTHONPATH="/home/user/method/official${PYTHONPATH:+:$PYTHONPATH}"

OFFLINE_STATS_ENVS=agrb_vwa python3 -m offline_experiments.analysis.compute_stats

python3 /home/user/eval/evaluate.py \
    --stats-csv "$STATS_CSV" \
    --output "$OUTPUT_PATH"

echo "Evaluation complete. Results written to $OUTPUT_PATH"
