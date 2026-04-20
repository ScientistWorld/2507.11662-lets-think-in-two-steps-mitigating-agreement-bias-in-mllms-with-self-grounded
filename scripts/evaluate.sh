#!/bin/bash
# Evaluation script for the official SGV offline pipeline.
#
# Computes metrics directly from evaluations.csv to avoid compute_stats.py
# dependency on missing splits.csv file.

set -euo pipefail

EVAL_CSV="/home/user/method/official/offline_experiments/results/agrb_vwa/agrb_qwen2.5-vl-subset/qwen2.5-vl-3b-local-zero-random/evaluations.csv"
OUTPUT_PATH="${OUTPUT_PATH:-/home/user/scoring/scores.json}"

python3 << 'EOF'
import csv
import json
import sys

eval_csv = "/home/user/method/official/offline_experiments/results/agrb_vwa/agrb_qwen2.5-vl-subset/qwen2.5-vl-3b-local-zero-random/evaluations.csv"
output_path = "/home/user/scoring/scores.json"

baseline_col = '1p_no_k-tri-basic_cot-actions-rule_1p-sys_base-imgann_som_eval'
sgv_col = '2p-tri-basic_cot-actions-rule_2p_k-sys_base-imgann_som__k_2p_expert-qwen2.5-vl-3b-local-zero-random_eval'

def compute_metrics(rows, eval_col):
    tp = tn = fp = fn = 0
    for row in rows:
        eval_val = row.get(eval_col, '')
        gold = row.get('gold_score', '')
        if not eval_val or not gold:
            continue
        is_success = eval_val.upper() in ('SUCCESS', 'INFEASIBLE')
        is_gold_success = int(gold) == 1
        if is_success and is_gold_success:
            tp += 1
        elif not is_success and not is_gold_success:
            tn += 1
        elif is_success and not is_gold_success:
            fp += 1
        else:
            fn += 1
    n = tp + tn + fp + fn
    acc = (tp + tn) / n * 100 if n > 0 else 0
    tpr = tp / (tp + fn) * 100 if (tp + fn) > 0 else 0
    tnr = tn / (tn + fp) * 100 if (tn + fp) > 0 else 0
    bias = (fp - fn) / n * 100 if n > 0 else 0
    return {
        'accuracy': round(acc, 1),
        'tpr': round(tpr, 1),
        'tnr': round(tnr, 1),
        'bias': round(bias, 1),
        'n_tasks': n,
        'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn
    }

try:
    with open(eval_csv, 'r') as f:
        reader = csv.DictReader(f)
        rows = list(reader)
except FileNotFoundError:
    print(f"ERROR: evaluations.csv not found at {eval_csv}", file=sys.stderr)
    sys.exit(1)

baseline = compute_metrics(rows, baseline_col)
sgv = compute_metrics(rows, sgv_col)

results = {
    'experiments': {
        'offline_verification_vwa': {
            'results': {
                'qwen2.5_vl_3b_no_sgv': {**baseline, 'type': 'baseline', 'dskew': None},
                'qwen2.5_vl_3b_sgv': {**sgv, 'type': 'proposed', 'dskew': None}
            }
        }
    }
}

with open(output_path, 'w') as f:
    json.dump(results, f, indent=2)

print(f"Evaluation complete. Results written to {output_path}")
print(f"Baseline: accuracy={baseline['accuracy']}%, TPR={baseline['tpr']}%, TNR={baseline['tnr']}%, bias={baseline['bias']}%")
print(f"SGV:      accuracy={sgv['accuracy']}%, TPR={sgv['tpr']}%, TNR={sgv['tnr']}%, bias={sgv['bias']}%")
EOF
