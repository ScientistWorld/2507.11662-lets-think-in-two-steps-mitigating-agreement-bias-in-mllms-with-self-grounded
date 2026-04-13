#!/bin/bash
# End-to-end reproduction script.
#
# Runs:
# 1. Generate synthetic dataset
# 2. Run baseline verifier (No SGV)
# 3. Run SGV verifier
# 4. Compare and score
#
# Usage:
#   bash scripts/reproduce.sh [--backend qwen|llava]

set -e

cd /home/user

BACKEND="${BACKEND:-qwen}"

echo "=========================================="
echo "SGV Reproduction - Full Pipeline"
echo "=========================================="

# Step 1: Generate dataset
echo ""
echo "Step 1: Generating synthetic dataset..."
python3 data/generate_trajectories.py \
    --n_samples 30 \
    --task_family web \
    --output data/synthetic_trajectories.json \
    --seed 42

# Step 2: Run baseline
echo ""
echo "Step 2: Running baseline verifier (No SGV)..."
bash scripts/baseline.sh --backend "$BACKEND"

# Step 3: Run SGV
echo ""
echo "Step 3: Running SGV verifier..."
bash scripts/method.sh --backend "$BACKEND"

# Step 4: Evaluate and compare
echo ""
echo "Step 4: Evaluating and comparing results..."
python3 - << 'PYTHON_SCRIPT'
import sys
sys.path.insert(0, '/home/user/eval')
from evaluate import evaluate_comparison

evaluate_comparison(
    '/home/user/checkpoints/results_baseline_no_sgv.json',
    '/home/user/checkpoints/results_sgv.json',
    '/home/user/data/synthetic_trajectories.json',
    '/home/user/scoring/scores.json'
)
PYTHON_SCRIPT

echo ""
echo "=========================================="
echo "Reproduction complete!"
echo "Results: scoring/scores.json"
echo "=========================================="
