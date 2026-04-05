#!/bin/bash
# Job script submitted via action.yaml.
# Runs inside the compute container with GPU access.
#
# This script:
# 1. Generates the synthetic evaluation dataset
# 2. Runs both baseline (No SGV) and SGV verifiers
# 3. Evaluates and compares results
#
# Expected outputs:
#   checkpoints/results_baseline_no_sgv.json
#   checkpoints/results_sgv.json
#   scoring/scores.json

set -e

cd /home/user

echo "=== SGV Reproduction Job ==="
echo "GPU: $CUDA_VISIBLE_DEVICES"

# Generate synthetic data
echo "Generating synthetic trajectories..."
python3 data/generate_trajectories.py \
    --n_samples 60 \
    --output data/synthetic_trajectories.json \
    --seed 42

# Run baseline (No SGV)
echo "Running baseline verifier..."
bash scripts/baseline.sh --backend qwen

# Run SGV
echo "Running SGV verifier..."
bash scripts/method.sh --backend qwen

# Evaluate
echo "Evaluating results..."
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

echo "=== Job complete ==="
echo ""
echo "=== Final Results ==="
cat scoring/scores.json
