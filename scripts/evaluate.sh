#!/bin/bash
# Evaluation script for the packaged SGV offline subset environment.
#
# Parses the raw verifier traces under `method/official/.../results/` and writes
# `scoring/scores.json` without importing from `method/`.

set -euo pipefail

WORKSPACE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

python3 "${WORKSPACE_ROOT}/eval/evaluate.py" "$@"
