#!/bin/bash
# Evaluation script — the standard way to evaluate work in this environment.
#
# Evaluates verification results against ground-truth labels and computes metrics:
# accuracy, TPR, TNR, bias, dSkew.
#
# OUTPUT: scoring/scores.json with reproduced metrics per experiment.
#
# Usage:
#   ./evaluate.sh                               # evaluate default runs
#   ./evaluate.sh --compare                     # compare baseline vs SGV
#   ./evaluate.sh --results results.json         # evaluate specific results

set -e

cd /home/user

mkdir -p scoring

# Default paths
DATA_PATH="${DATA_PATH:-data/synthetic_trajectories.json}"
BASELINE_RESULTS="${BASELINE_RESULTS:-checkpoints/results_baseline_no_sgv.json}"
SGV_RESULTS="${SGV_RESULTS:-checkpoints/results_sgv.json}"
OUTPUT_PATH="${OUTPUT_PATH:-scoring/scores.json}"

# Parse arguments
COMPARE_MODE=false
SPECIFIC_RESULTS=""
SPECIFIC_METHOD="unknown"

while [[ $# -gt 0 ]]; do
    case $1 in
        --compare)
            COMPARE_MODE=true
            shift
            ;;
        --results)
            SPECIFIC_RESULTS="$2"
            SPECIFIC_METHOD="$3"
            shift 3 || shift 2
            ;;
        --baseline)
            BASELINE_RESULTS="$2"
            shift 2
            ;;
        --sgv)
            SGV_RESULTS="$2"
            shift 2
            ;;
        --output)
            OUTPUT_PATH="$2"
            shift 2
            ;;
        --data)
            DATA_PATH="$2"
            shift 2
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

if [ "$COMPARE_MODE" = true ]; then
    echo "=== Running comparison: Baseline vs SGV ==="
    python3 -c "
import sys
sys.path.insert(0, 'eval')
from evaluate import evaluate_comparison
evaluate_comparison(
    '$BASELINE_RESULTS',
    '$SGV_RESULTS',
    '$DATA_PATH',
    '$OUTPUT_PATH'
)
"
else
    echo "=== Running evaluation ==="
    if [ -n "$SPECIFIC_RESULTS" ]; then
        python3 -c "
import sys
sys.path.insert(0, 'eval')
from evaluate import evaluate
evaluate(
    '$SPECIFIC_RESULTS',
    '$DATA_PATH',
    '$SPECIFIC_METHOD',
    '$OUTPUT_PATH'
)
"
    else
        echo "Error: specify --results or --compare"
        exit 1
    fi
fi

echo "Evaluation complete. Results written to $OUTPUT_PATH"
