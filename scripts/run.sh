#!/bin/bash
set -euo pipefail

WORKSPACE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${WORKSPACE_ROOT}"

RESULTS_ROOT="${1:-${WORKSPACE_ROOT}/method/official/offline_experiments/results/agrb_vwa/agrb_qwen2.5-vl-subset/qwen2.5-vl-3b-local-zero-random}"

echo "=== SGV split evaluation job ==="
date -u
echo "host=$(hostname)"
echo "pwd=$(pwd)"
python3 --version
echo "results_root=${RESULTS_ROOT}"

rm -f \
    "${WORKSPACE_ROOT}/scoring/scores_train.json" \
    "${WORKSPACE_ROOT}/scoring/scores_test.json" \
    "${WORKSPACE_ROOT}/scoring/domain_scores_train.json" \
    "${WORKSPACE_ROOT}/scoring/domain_scores_test.json"

echo "[1/3] Scoring visible train split..."
bash "${WORKSPACE_ROOT}/scripts/evaluate_train.sh" "${RESULTS_ROOT}"

echo "[2/3] Scoring held-out test split..."
bash "${WORKSPACE_ROOT}/scripts/evaluate_test.sh" "${RESULTS_ROOT}"

echo "[3/3] Validating split artifacts..."
python3 "${WORKSPACE_ROOT}/validate.py"
