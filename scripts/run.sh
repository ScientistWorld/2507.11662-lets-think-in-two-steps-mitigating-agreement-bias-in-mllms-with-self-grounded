#!/bin/bash
# GPU job entrypoint for the official AGRB/VWA subset reproduction run.
#
# This job runs the official offline pipeline on the scored 46-task AGRB/VWA
# subset with an open-weight substitute model and produces `scoring/scores.json`.

set -euo pipefail

cd /home/user

echo "=== SGV official-subset smoke test ==="
date -u

# Ensure Python 3.11 is used (required by the official code)
if [ -x /usr/local/bin/python3.11 ]; then
    PYTHON=/usr/local/bin/python3.11
elif [ -x /usr/bin/python3.11 ]; then
    PYTHON=/usr/bin/python3.11
else
    echo "ERROR: Python 3.11 not found"
    exit 1
fi
$PYTHON --version

if [ ! -d /home/user/data/downloads/models/Qwen2.5-VL-3B-Instruct ]; then
    echo "Missing model cache: /home/user/data/downloads/models/Qwen2.5-VL-3B-Instruct"
    exit 1
fi

$PYTHON /home/user/data/prepare_agrb_subset.py

if [ ! -d /home/user/data/downloads/agrb/trajectories ]; then
    echo "Missing AGRB trajectory assets under /home/user/data/downloads/agrb/trajectories"
    exit 1
fi

echo "[1/2] Running official SGV offline config on the AGRB/VWA subset..."
bash /home/user/scripts/method.sh

echo "[2/2] Aggregating stats into scoring/scores.json..."
bash /home/user/scripts/evaluate.sh

echo "Smoke test completed."
