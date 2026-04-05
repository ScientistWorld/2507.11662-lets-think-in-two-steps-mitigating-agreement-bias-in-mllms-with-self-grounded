#!/bin/bash
# Run baseline verification (No SGV) on the evaluation dataset.
#
# This runs the standard MLLM verifier WITHOUT the SGV prior-generation step.
# This is the baseline that exhibits agreement bias.
#
# Usage:
#   bash scripts/baseline.sh [--backend qwen|llava]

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

echo "=== Running Baseline Verifier (No SGV) ==="
echo "Backend: $BACKEND"
echo "Data: $DATA_PATH"
echo "Output: $OUTPUT_DIR/results_baseline_no_sgv.json"

python3 - << PYTHON_SCRIPT
import sys
import os
import json

sys.path.insert(0, '/home/user')
sys.path.insert(0, '/home/user/method')

from method.verifier import create_verifier, BaselineNoSGVVerifier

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

# Run baseline (No SGV)
print("\n=== Running Baseline Verifier (No SGV) ===")
verifier = BaselineNoSGVVerifier(backend, name="baseline_no_sgv")

results = []
for i, traj in enumerate(trajectories):
    result = verifier.verify(traj["task"], traj["trajectory"])
    result.trajectory_id = traj["id"]
    results.append({
        "trajectory_id": result.trajectory_id,
        "prediction": result.prediction,
        "prediction_label": result.prediction_label,
        "response": result.response[:500],
        "ground_truth": traj["ground_truth"],
        "ground_truth_label": traj["ground_truth_label"],
        "metadata": result.metadata,
    })
    status = "✓" if result.prediction == traj["ground_truth"] else "✗"
    print(f"[{i+1}/{len(trajectories)}] {traj['id']}: GT={traj['ground_truth_label']}, Pred={result.prediction_label} {status}")

    # Save checkpoint
    if (i + 1) % 10 == 0:
        with open(f"{OUTPUT_DIR}/results_baseline_no_sgv.json", "w") as f:
            json.dump({"results": results, "model": model_name, "method": "baseline_no_sgv"}, f, indent=2)

# Compute metrics
sys.path.insert(0, '/home/user/eval')
from evaluate import compute_metrics

predictions = [r["prediction"] for r in results]
ground_truth = [r["ground_truth"] for r in results]
metrics = compute_metrics(predictions, ground_truth)

print(f"\nBaseline Results ({model_name}):")
print(f"  Accuracy: {metrics['accuracy']:.1f}%")
print(f"  TPR:       {metrics['tpr']:.1f}%")
print(f"  TNR:       {metrics['tnr']:.1f}%")
print(f"  Bias:      {metrics['bias']:.1f}%")
print(f"  dSkew:     {metrics['dskew']:.1f}%")

# Save results
output = {
    "model": model_name,
    "method": "baseline_no_sgv",
    "backend": BACKEND,
    "metrics": metrics,
    "results": results,
}
with open(f"{OUTPUT_DIR}/results_baseline_no_sgv.json", "w") as f:
    json.dump(output, f, indent=2)

print(f"\nResults saved to {OUTPUT_DIR}/results_baseline_no_sgv.json")
PYTHON_SCRIPT

echo "Baseline evaluation complete."
