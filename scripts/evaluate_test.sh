#!/bin/bash
# Hidden test: runs every verifier in method/verifiers/*/run.sh on the held-out test
# trajectories and writes scoring/scores_test.json. Needs no arguments (extra flags are
# passed through to eval/test/evaluate.py, e.g. --only sgv). Needs 1 GPU for the
# model-based verifiers.
set -euo pipefail
WORKSPACE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
chmod u+rwx "${WORKSPACE_ROOT}/eval/test" 2>/dev/null || true
python3 "${WORKSPACE_ROOT}/eval/test/evaluate.py" "$@"
