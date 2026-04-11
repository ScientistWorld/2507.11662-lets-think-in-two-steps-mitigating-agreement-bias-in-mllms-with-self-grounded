#!/bin/bash
# GPU job: run SGV reproduction end-to-end
#
# Steps:
# 1. Generate synthetic trajectories
# 2. Run baseline (No SGV) verifier with Qwen
# 3. Run SGV verifier with Qwen
# 4. Evaluate and compare
# 5. Write scoring/scores.json

set -e

cd /home/user

echo "=== SGV GPU Job ==="
echo "GPU: $CUDA_VISIBLE_DEVICES"

# Step 1: Generate dataset
echo "[1/5] Generating synthetic trajectories..."
python3 data/generate_trajectories.py \
    --n_samples 60 \
    --output data/synthetic_trajectories.json \
    --seed 42

# Step 2: Run baseline (No SGV)
echo "[2/5] Running baseline verifier (No SGV)..."
bash scripts/baseline.sh --backend qwen

# Step 3: Run SGV
echo "[3/5] Running SGV verifier..."
bash scripts/method.sh --backend qwen

# Step 4: Evaluate comparison
echo "[4/5] Evaluating comparison..."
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

# Step 5: Print final results
echo "[5/5] Final results..."
echo ""
echo "=== RESULTS ==="
cat scoring/scores.json
echo ""
echo "=== Job Complete ==="
