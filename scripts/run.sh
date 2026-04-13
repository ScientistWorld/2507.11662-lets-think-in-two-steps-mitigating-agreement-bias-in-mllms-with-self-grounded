#!/bin/bash
# GPU job: faithful SGV core-claim validation after prompt/data hardening.
#
# Runs baseline (No SGV) and SGV verification on a smaller balanced VWA-style
# substitute set so the corrected two-step SGV implementation can finish within
# test-node limits and produce a clean core-claim validation result.
# This version regenerates the benchmark with neutral stop messages and uses the
# task-anchored SGV prompts from `method/verifier.py`.
#
# Dataset target: 30 trajectories, yielding the 15 web templates with matched
# success/failure variants and excluding robot-only tasks.
# Estimated time after prompt-budget reduction: ~25-40 min total.

set -e

cd /home/user

echo "=== SGV GPU Job (Core-Claim Validation) ==="
echo "GPU: $CUDA_VISIBLE_DEVICES"
date

# Generate a smaller balanced dataset for faithful validation
echo "[1/5] Generating synthetic trajectories (30 VWA-style web trajectories)..."
python3 data/generate_trajectories.py \
    --n_samples 30 \
    --task_family web \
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

# Compute per-category stats
categories = {}
for t in trajectories:
    cat = t.get("task_type", t.get("category", "unknown"))
    categories[cat] = categories.get(cat, 0) + 1
print(f"Categories: {categories}")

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
        "response": result.response,
        "ground_truth": traj["ground_truth"],
        "ground_truth_label": traj["ground_truth_label"],
        "task_type": traj.get("task_type", "unknown"),
        "metadata": result.metadata,
    })
    status = "OK" if result.prediction == traj["ground_truth"] else "X"
    print(f"  [{i+1}/{len(trajectories)}] {traj.get('task_type','?')} GT={traj['ground_truth_label']}, Pred={result.prediction_label} [{status}]")

    # Checkpoint every 20
    if (i + 1) % 20 == 0:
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
        "response": result.response,
        "prior": result.prior if result.prior is not None else "N/A",
        "ground_truth": traj["ground_truth"],
        "ground_truth_label": traj["ground_truth_label"],
        "task_type": traj.get("task_type", "unknown"),
        "metadata": result.metadata,
    })
    status = "OK" if result.prediction == traj["ground_truth"] else "X"
    prior_short = (result.prior or "N/A")[:60]
    print(f"  [{i+1}/{len(trajectories)}] {traj.get('task_type','?')} GT={traj['ground_truth_label']}, Pred={result.prediction_label} [{status}]")

    # Checkpoint every 20
    if (i + 1) % 20 == 0:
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
