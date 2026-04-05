#!/bin/bash
# Run SGV verification on the evaluation dataset.
#
# This runs the Self-Grounded Verification method:
# Step 1: Generate priors about correct behavior (conditioned on task only)
# Step 2: Evaluate trajectory conditioned on self-generated priors
#
# Usage:
#   bash scripts/method.sh [--backend qwen|llava]

set -e

cd /home/user

# Parse arguments
BACKEND="qwen"
while [[ $# -gt 0 ]]; do
    case $1 in
        --backend)
            BACKEND="$2"
            shift 2
            ;;
        *)
            shift
            ;;
    esac
done

DATA_PATH="data/synthetic_trajectories.json"
OUTPUT_DIR="checkpoints"
DEVICE="cuda"

mkdir -p "$OUTPUT_DIR"

echo "=== Running SGV Verifier ==="
echo "Backend: $BACKEND"
echo "Data: $DATA_PATH"
echo "Output: $OUTPUT_DIR/results_sgv.json"

python3 - << PYTHON_SCRIPT
import sys
import os
import json

sys.path.insert(0, '/home/user')
sys.path.insert(0, '/home/user/method')

from method.verifier import create_verifier, SGVVerifier

BACKEND = "$BACKEND"
DATA_PATH = "$DATA_PATH"
OUTPUT_DIR = "$OUTPUT_DIR"

print(f"Loading data from {DATA_PATH}...")
with open(DATA_PATH) as f:
    data = json.load(f)
trajectories = data["trajectories"]
print(f"Loaded {len(trajectories)} trajectories")

print(f"Loading model ({BACKEND})...")
backend, model_name = create_verifier(BACKEND, device="cuda", load_4bit=True)
print(f"Model: {model_name}")

# Run SGV
print("\n=== Running SGV Verifier ===")
verifier = SGVVerifier(backend, name="sgv")

results = []
for i, traj in enumerate(trajectories):
    result = verifier.verify(traj["task"], traj["trajectory"])
    result.trajectory_id = traj["id"]
    results.append({
        "trajectory_id": result.trajectory_id,
        "prediction": result.prediction,
        "prediction_label": result.prediction_label,
        "response": result.response[:500],
        "prior": (result.prior or "N/A")[:200] if result.prior else "N/A",
        "ground_truth": traj["ground_truth"],
        "ground_truth_label": traj["ground_truth_label"],
        "metadata": result.metadata,
    })

    prior_short = (result.prior or "N/A")[:60]
    status = "✓" if result.prediction == traj["ground_truth"] else "✗"
    print(f"[{i+1}/{len(trajectories)}] {traj['id']}: GT={traj['ground_truth_label']}, Pred={result.prediction_label} {status}")
    print(f"    Prior: {prior_short}...")

    # Save checkpoint
    if (i + 1) % 10 == 0:
        with open(f"{OUTPUT_DIR}/results_sgv.json", "w") as f:
            json.dump({"results": results, "model": model_name, "method": "sgv"}, f, indent=2)

# Compute metrics
sys.path.insert(0, '/home/user/eval')
from evaluate import compute_metrics

predictions = [r["prediction"] for r in results]
ground_truth = [r["ground_truth"] for r in results]
metrics = compute_metrics(predictions, ground_truth)

print(f"\nSGV Results ({model_name}):")
print(f"  Accuracy: {metrics['accuracy']:.1f}%")
print(f"  TPR:       {metrics['tpr']:.1f}%")
print(f"  TNR:       {metrics['tnr']:.1f}%")
print(f"  Bias:      {metrics['bias']:.1f}%")
print(f"  dSkew:     {metrics['dskew']:.1f}%")

output = {
    "model": model_name,
    "method": "sgv",
    "backend": BACKEND,
    "metrics": metrics,
    "results": results,
}
with open(f"{OUTPUT_DIR}/results_sgv.json", "w") as f:
    json.dump(output, f, indent=2)

print(f"\nResults saved to {OUTPUT_DIR}/results_sgv.json")
PYTHON_SCRIPT

echo "SGV evaluation complete."
