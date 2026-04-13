#!/bin/bash
# GPU job: faithful SGV core-claim validation after prompt/data hardening.
#
# Runs baseline (No SGV) and SGV verification on a smaller balanced VWA-style
# substitute set so the corrected two-step SGV implementation can finish within
# test-node limits and produce a clean core-claim validation result.
# This version regenerates the benchmark with neutral stop messages, uses the
# task-anchored SGV prompts from `method/verifier.py`, and resumes from partial
# checkpoints if a prior attempt was interrupted by cluster instability.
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
import hashlib
from pathlib import Path

sys.path.insert(0, '/home/user')
sys.path.insert(0, '/home/user/method')
sys.path.insert(0, '/home/user/eval')

from method.verifier import create_verifier, BaselineNoSGVVerifier, SGVVerifier

# Load data
DATA_PATH = "data/synthetic_trajectories.json"
OUTPUT_DIR = "checkpoints"
os.makedirs(OUTPUT_DIR, exist_ok=True)
BASELINE_PATH = f"{OUTPUT_DIR}/results_baseline_no_sgv.json"
SGV_PATH = f"{OUTPUT_DIR}/results_sgv.json"

print(f"Loading data from {DATA_PATH}...")
with open(DATA_PATH) as f:
    data = json.load(f)
trajectories = data["trajectories"]
print(f"Loaded {len(trajectories)} trajectories")

dataset_signature = hashlib.sha256(
    json.dumps(trajectories, sort_keys=True).encode("utf-8")
).hexdigest()
verifier_signature = hashlib.sha256(
    Path("/home/user/method/verifier.py").read_bytes()
).hexdigest()
print(f"Dataset signature: {dataset_signature[:12]}")
print(f"Verifier signature: {verifier_signature[:12]}")

# Compute per-category stats
categories = {}
for t in trajectories:
    cat = t.get("task_type", t.get("category", "unknown"))
    categories[cat] = categories.get(cat, 0) + 1
print(f"Categories: {categories}")

def ordered_results(results_by_id):
    return [results_by_id[traj["id"]] for traj in trajectories if traj["id"] in results_by_id]


def load_existing_results(path, expected_dataset_signature, expected_verifier_signature):
    if not os.path.exists(path):
        return {}, None, None
    with open(path) as f:
        payload = json.load(f)
    dataset_sig = payload.get("dataset_signature")
    verifier_sig = payload.get("verifier_signature")
    if dataset_sig != expected_dataset_signature or verifier_sig != expected_verifier_signature:
        print(
            f"Ignoring stale checkpoint at {path}: "
            f"dataset {dataset_sig[:12] if dataset_sig else 'missing'} / "
            f"verifier {verifier_sig[:12] if verifier_sig else 'missing'} "
            f"!= current {expected_dataset_signature[:12]} / {expected_verifier_signature[:12]}"
        )
        return {}, None, None
    results = payload.get("results", [])
    return {item["trajectory_id"]: item for item in results}, payload.get("model"), payload.get("status")


def save_results(path, method_name, model_name, results_by_id, status, expected_dataset_signature, expected_verifier_signature):
    with open(path, "w") as f:
        json.dump(
            {
                "results": ordered_results(results_by_id),
                "model": model_name,
                "method": method_name,
                "status": status,
                "dataset_signature": expected_dataset_signature,
                "verifier_signature": expected_verifier_signature,
            },
            f,
            indent=2,
        )


baseline_existing, baseline_model, baseline_status = load_existing_results(
    BASELINE_PATH,
    dataset_signature,
    verifier_signature,
)
sgv_existing, sgv_model, sgv_status = load_existing_results(
    SGV_PATH,
    dataset_signature,
    verifier_signature,
)

needs_baseline = len(baseline_existing) < len(trajectories)
needs_sgv = len(sgv_existing) < len(trajectories)

if not needs_baseline:
    print(f"Found resumable baseline checkpoint with {len(baseline_existing)}/{len(trajectories)} results; skipping baseline generation.")
if not needs_sgv:
    print(f"Found resumable SGV checkpoint with {len(sgv_existing)}/{len(trajectories)} results; skipping SGV generation.")

# Load model only if at least one verifier still has pending work.
print("Loading Qwen-2.5-1.5B-Instruct...")
t0 = time.time()
backend, model_name = create_verifier("qwen", device="cuda", load_4bit=True)
print(f"Model loaded in {time.time()-t0:.1f}s: {model_name}")

# Run baseline (No SGV)
print("\n=== Running Baseline Verifier (No SGV) ===")
baseline_results = dict(baseline_existing)
if needs_baseline:
    baseline_verifier = BaselineNoSGVVerifier(backend, name="baseline_no_sgv")
    newly_completed = 0
    for i, traj in enumerate(trajectories):
        if traj["id"] in baseline_results:
            print(f"  [{i+1}/{len(trajectories)}] {traj.get('task_type','?')} {traj['id']} already cached")
            continue
        result = baseline_verifier.verify(traj["task"], traj["trajectory"])
        result.trajectory_id = traj["id"]
        baseline_results[result.trajectory_id] = {
            "trajectory_id": result.trajectory_id,
            "prediction": result.prediction,
            "prediction_label": result.prediction_label,
            "response": result.response,
            "ground_truth": traj["ground_truth"],
            "ground_truth_label": traj["ground_truth_label"],
            "task_type": traj.get("task_type", "unknown"),
            "metadata": result.metadata,
        }
        status = "OK" if result.prediction == traj["ground_truth"] else "X"
        print(f"  [{i+1}/{len(trajectories)}] {traj.get('task_type','?')} GT={traj['ground_truth_label']}, Pred={result.prediction_label} [{status}]")
        newly_completed += 1
        if newly_completed % 5 == 0:
            save_results(
                BASELINE_PATH,
                "baseline_no_sgv",
                model_name,
                baseline_results,
                "partial",
                dataset_signature,
                verifier_signature,
            )
            print(f"  Baseline checkpoint saved at {len(baseline_results)}/{len(trajectories)}")
else:
    print("  Reusing existing baseline results.")

save_results(
    BASELINE_PATH,
    "baseline_no_sgv",
    model_name,
    baseline_results,
    "complete",
    dataset_signature,
    verifier_signature,
)
print(f"Baseline complete: {len(baseline_results)} results")

# Run SGV
print("\n=== Running SGV Verifier ===")
sgv_results = dict(sgv_existing)
if needs_sgv:
    sgv_verifier = SGVVerifier(backend, name="sgv")
    newly_completed = 0
    for i, traj in enumerate(trajectories):
        if traj["id"] in sgv_results:
            print(f"  [{i+1}/{len(trajectories)}] {traj.get('task_type','?')} {traj['id']} already cached")
            continue
        result = sgv_verifier.verify(traj["task"], traj["trajectory"])
        result.trajectory_id = traj["id"]
        sgv_results[result.trajectory_id] = {
            "trajectory_id": result.trajectory_id,
            "prediction": result.prediction,
            "prediction_label": result.prediction_label,
            "response": result.response,
            "prior": result.prior if result.prior is not None else "N/A",
            "ground_truth": traj["ground_truth"],
            "ground_truth_label": traj["ground_truth_label"],
            "task_type": traj.get("task_type", "unknown"),
            "metadata": result.metadata,
        }
        status = "OK" if result.prediction == traj["ground_truth"] else "X"
        print(f"  [{i+1}/{len(trajectories)}] {traj.get('task_type','?')} GT={traj['ground_truth_label']}, Pred={result.prediction_label} [{status}]")
        newly_completed += 1
        if newly_completed % 5 == 0:
            save_results(
                SGV_PATH,
                "sgv",
                model_name,
                sgv_results,
                "partial",
                dataset_signature,
                verifier_signature,
            )
            print(f"  SGV checkpoint saved at {len(sgv_results)}/{len(trajectories)}")
else:
    print("  Reusing existing SGV results.")

save_results(
    SGV_PATH,
    "sgv",
    model_name,
    sgv_results,
    "complete",
    dataset_signature,
    verifier_signature,
)
print(f"SGV complete: {len(sgv_results)} results")

print(f"\nAll inference complete. Total time: {time.time()-t0:.1f}s")

# Evaluate comparison
print("\n=== Evaluating ===")
from eval.evaluate import evaluate_comparison
evaluate_comparison(
    BASELINE_PATH,
    SGV_PATH,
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
