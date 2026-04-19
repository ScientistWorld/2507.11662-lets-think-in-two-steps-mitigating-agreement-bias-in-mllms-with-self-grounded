#!/bin/bash
# Evaluation script for the official SGV offline pipeline.
#
# Reads the official `consolidated_stats.csv` output and writes
# `/home/user/scoring/scores.json` in the gym contract format.

set -euo pipefail

# Ensure Python 3.11 is used (required by the official code)
if [ -x /usr/local/bin/python3.11 ]; then
    PYTHON=/usr/local/bin/python3.11
elif [ -x /usr/bin/python3.11 ]; then
    PYTHON=/usr/bin/python3.11
else
    echo "ERROR: Python 3.11 not found"
    exit 1
fi

STATS_CSV="${STATS_CSV:-/home/user/method/official/offline_experiments/results/agrb_vwa/consolidated_stats.csv}"
OUTPUT_PATH="${OUTPUT_PATH:-/home/user/scoring/scores.json}"

cd /home/user/method/official
export PYTHONPATH="/home/user/method/official${PYTHONPATH:+:$PYTHONPATH}"

OFFLINE_STATS_ENVS=agrb_vwa $PYTHON -m offline_experiments.analysis.compute_stats

$PYTHON /home/user/eval/evaluate.py \
    --stats-csv "$STATS_CSV" \
    --output "$OUTPUT_PATH"

echo "Evaluation complete. Results written to $OUTPUT_PATH"
