#!/bin/bash
# End-to-end reproduction for the official offline SGV subset environment.
#
# Assumes data/models have already been downloaded on a node with internet via
# `scripts/download.sh`.

set -euo pipefail

cd /home/user

echo "=========================================="
echo "SGV Reproduction - Official Offline Subset"
echo "=========================================="

echo
echo "Step 1: Running the official no-SGV and SGV configs..."
bash /home/user/scripts/method.sh

echo
echo "Step 2: Aggregating packaged offline metrics and writing scores.json..."
bash /home/user/scripts/evaluate.sh

echo
echo "=========================================="
echo "Reproduction complete."
echo "Results: /home/user/scoring/scores.json"
echo "=========================================="
