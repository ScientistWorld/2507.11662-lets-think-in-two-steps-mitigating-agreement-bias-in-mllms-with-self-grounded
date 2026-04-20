#!/bin/bash
# Evaluation script for the official SGV offline pipeline.
#
# Uses the paper's own metric implementation from `compute_stats.py` and fails if
# the cached result table is incomplete.

set -euo pipefail

python3 /home/user/eval/evaluate.py "$@"
