#!/bin/bash
# End-to-end reproduction for the official offline SGV subset environment.
#
# Assumes data/models have already been downloaded on a node with internet via
# `scripts/download.sh`.

set -euo pipefail

WORKSPACE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${WORKSPACE_ROOT}"

if [ ! -x "${WORKSPACE_ROOT}/scripts/method.sh" ]; then
    echo "Missing executable method entrypoint at scripts/method.sh" >&2
    exit 1
fi

if [ ! -x "${WORKSPACE_ROOT}/scripts/evaluate.sh" ]; then
    echo "Missing executable evaluation entrypoint at scripts/evaluate.sh" >&2
    exit 1
fi

echo "=========================================="
echo "SGV Reproduction - Official Offline Subset"
echo "=========================================="

echo
echo "Step 1: Running the official no-SGV and SGV configs..."
bash "${WORKSPACE_ROOT}/scripts/method.sh"

if [ "${RUN_MULTIPRIOR:-0}" = "1" ]; then
    echo "Optional prior-diversity ablation enabled via RUN_MULTIPRIOR=1."
fi

echo
echo "Step 2: Aggregating packaged offline metrics and writing scores.json..."
bash "${WORKSPACE_ROOT}/scripts/evaluate.sh"

echo
echo "=========================================="
echo "Reproduction complete."
echo "Results: ${WORKSPACE_ROOT}/scoring/scores.json"
echo "=========================================="
