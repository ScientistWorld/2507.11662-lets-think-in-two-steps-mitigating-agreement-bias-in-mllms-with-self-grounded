#!/bin/bash
# Evaluation script for the packaged SGV offline subset environment.
#
# Parses the raw verifier traces under `method/official/.../results/` and writes
# `scoring/scores.json` without importing from `method/`.

set -euo pipefail

python3 /home/user/eval/evaluate.py "$@"
