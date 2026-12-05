#!/bin/bash
# Train split: runs every verifier in method/verifiers/*/run.sh on the visible train
# trajectories and writes scoring/scores_train.json (same interface and scoring as the
# hidden test). Extra flags are passed through to eval/train/evaluate.py.
set -euo pipefail
WORKSPACE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python3 "${WORKSPACE_ROOT}/eval/train/evaluate.py" "$@"
