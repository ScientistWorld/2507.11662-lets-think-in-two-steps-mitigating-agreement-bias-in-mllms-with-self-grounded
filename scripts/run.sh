#!/bin/bash
set -euo pipefail

cd /home/user

RESULT_BASE="/home/user/method/official/offline_experiments/results/agrb_vwa/agrb_qwen2.5-vl-subset"

export RUN_MULTIPRIOR="${RUN_MULTIPRIOR:-1}"
export CLEAN_RUN="${CLEAN_RUN:-0}"

echo "=== SGV official-subset reproduction job ==="
date -u
echo "RUN_MULTIPRIOR=${RUN_MULTIPRIOR}"
echo "CLEAN_RUN=${CLEAN_RUN}"

if [ "${CLEAN_RUN}" = "1" ]; then
    echo "[clean] Removing cached subset outputs for a fresh rerun..."
    rm -rf \
        "${RESULT_BASE}/qwen2.5-vl-3b-local-zero-random" \
        "${RESULT_BASE}/qwen2.5-vl-3b-local-sgv-prior-a" \
        "${RESULT_BASE}/qwen2.5-vl-3b-local-sgv-prior-b" \
        "${RESULT_BASE}/qwen2.5-vl-3b-local-sgv-prior-c"
    rm -f \
        /home/user/scoring/scores.json \
        /home/user/scoring/scores_train.json \
        /home/user/scoring/scores_test.json \
        /home/user/scoring/domain_scores.json \
        /home/user/scoring/domain_scores_train.json \
        /home/user/scoring/domain_scores_test.json
fi

echo "[1/4] Running official subset reproduction..."
bash /home/user/scripts/reproduce.sh

echo "[2/4] Scoring visible train split..."
bash /home/user/scripts/evaluate_train.sh

echo "[3/4] Scoring held-out test split..."
bash /home/user/scripts/evaluate_test.sh

echo "[4/4] Validating packaged scores..."
python3 /home/user/validate.py --compare
