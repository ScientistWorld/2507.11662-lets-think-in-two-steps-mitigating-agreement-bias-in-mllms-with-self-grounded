#!/bin/bash
# GPU job: SGV reproduction with consolidated single-script execution.
#
# Runs baseline (No SGV) and SGV verification in one pass with the same model load.
# Checkpoints after each method so partial results are preserved.
#
# Estimated time: ~10-15 min for model load, ~15-20 min for all inference.
# Total: ~25-35 min (well under 24h limit).

set -e

cd /home/user

echo "=== SGV GPU Job ==="
echo "GPU: $CUDA_VISIBLE_DEVICES"
date

# Generate dataset (fast)
echo "[1/5] Generating synthetic trajectories..."
python3 data/generate_trajectories.py \
    --n_samples 60 \
    --output data/synthetic_trajectories.json \
    --seed 42

# Consolidated run: baseline + SGV in one script
echo "[2/5] Running baseline and SGV verification..."
python3 - << 'PYTHON_SCRIPT'
import sys
import os
import json
import time

sys.path.insert(0, '/home/user')
sys.path.insert(0, '/home/user/method')
sys.path.insert(0, '/home/user/eval')

from method.verifier import create_verifier, BaselineNoSGVVerifier, SGVVerifier

# Load data
DATA_PATH = "data/synthetic_trajectories.json"
OUTPUT_DIR = "checkpoints"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print(f"Loading data from {DATA_PATH}...")
with open(DATA_PATH) as f:
    data = json.load(f)
trajectories = data["trajectories"]
print(f"Loaded {len(trajectories)} trajectories")

# Load model ONCE
print("Loading Qwen-2.5-1.5B-Instruct...")
t0 = time.time()
backend, model_name = create_verifier("qwen", device="cuda", load_4bit=True)
print(f"Model loaded in {time.time()-t0:.1f}s: {model_name}")

# Run baseline (No SGV)
print("\n=== Running Baseline Verifier (No SGV) ===")
baseline_verifier = BaselineNoSGVVerifier(backend, name="baseline_no_sgv")
baseline_results = []
for i, traj in enumerate(trajectories):
    result = baseline_verifier.verify(traj["task"], traj["trajectory"])
    result.trajectory_id = traj["id"]
    baseline_results.append({
        "trajectory_id": result.trajectory_id,
        "prediction": result.prediction,
        "prediction_label": result.prediction_label,
        "response": result.response[:500],
        "ground_truth": traj["ground_truth"],
        "ground_truth_label": traj["ground_truth_label"],
        "metadata": result.metadata,
    })
    status = "OK" if result.prediction == traj["ground_truth"] else "X"
    print(f"  [{i+1}/{len(trajectories)}] GT={traj['ground_truth_label']}, Pred={result.prediction_label} [{status}]")

    # Checkpoint
    if (i + 1) % 10 == 0:
        with open(f"{OUTPUT_DIR}/results_baseline_no_sgv.json", "w") as f:
            json.dump({"results": baseline_results, "model": model_name, "method": "baseline_no_sgv", "status": "partial"}, f, indent=2)
        print(f"  Checkpoint saved at {i+1}/{len(trajectories)}")

print(f"Baseline complete: {len(baseline_results)} results")

# Run SGV
print("\n=== Running SGV Verifier ===")
sgv_verifier = SGVVerifier(backend, name="sgv")
sgv_results = []
for i, traj in enumerate(trajectories):
    result = sgv_verifier.verify(traj["task"], traj["trajectory"])
    result.trajectory_id = traj["id"]
    sgv_results.append({
        "trajectory_id": result.trajectory_id,
        "prediction": result.prediction,
        "prediction_label": result.prediction_label,
        "response": result.response[:500],
        "prior": (result.prior or "N/A")[:200] if result.prior else "N/A",
        "ground_truth": traj["ground_truth"],
        "ground_truth_label": traj["ground_truth_label"],
        "metadata": result.metadata,
    })
    status = "OK" if result.prediction == traj["ground_truth"] else "X"
    prior_short = (result.prior or "N/A")[:60]
    print(f"  [{i+1}/{len(trajectories)}] GT={traj['ground_truth_label']}, Pred={result.prediction_label} [{status}]")
    print(f"     Prior: {prior_short}...")

    # Checkpoint
    if (i + 1) % 10 == 0:
        with open(f"{OUTPUT_DIR}/results_sgv.json", "w") as f:
            json.dump({"results": sgv_results, "model": model_name, "method": "sgv", "status": "partial"}, f, indent=2)
        print(f"  Checkpoint saved at {i+1}/{len(trajectories)}")

print(f"SGV complete: {len(sgv_results)} results")

# Save final results
with open(f"{OUTPUT_DIR}/results_baseline_no_sgv.json", "w") as f:
    json.dump({"results": baseline_results, "model": model_name, "method": "baseline_no_sgv", "status": "complete"}, f, indent=2)

with open(f"{OUTPUT_DIR}/results_sgv.json", "w") as f:
    json.dump({"results": sgv_results, "model": model_name, "method": "sgv", "status": "complete"}, f, indent=2)

print(f"\nAll inference complete. Total time: {time.time()-t0:.1f}s")

# Evaluate comparison
print("\n=== Evaluating ===")
from eval.evaluate import evaluate_comparison
evaluate_comparison(
    f"{OUTPUT_DIR}/results_baseline_no_sgv.json",
    f"{OUTPUT_DIR}/results_sgv.json",
    DATA_PATH,
    "scoring/scores.json"
)
print("\n=== DONE ===")
PYTHON_SCRIPT

echo ""
echo "=== Final scores ==="
cat scoring/scores.json
echo ""
date
echo "=== Job complete ==="