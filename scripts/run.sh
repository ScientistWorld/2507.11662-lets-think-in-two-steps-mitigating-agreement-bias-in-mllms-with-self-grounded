#!/bin/bash
set -euo pipefail

cd /home/user

RESULTS_ROOT="${1:-/home/user/method/official/offline_experiments/results/agrb_vwa/agrb_qwen2.5-vl-subset/qwen2.5-vl-3b-local-zero-random}"

echo "=== SGV split evaluation job ==="
date -u
echo "host=$(hostname)"
echo "pwd=$(pwd)"
python3 --version
echo "results_root=${RESULTS_ROOT}"

rm -f \
    /home/user/scoring/scores_train.json \
    /home/user/scoring/scores_test.json \
    /home/user/scoring/domain_scores_train.json \
    /home/user/scoring/domain_scores_test.json

echo "[1/3] Scoring visible train split..."
bash /home/user/scripts/evaluate_train.sh "${RESULTS_ROOT}"

echo "[2/3] Scoring held-out test split..."
bash /home/user/scripts/evaluate_test.sh "${RESULTS_ROOT}"

echo "[3/3] Validating split artifacts..."
python3 /home/user/validate.py
