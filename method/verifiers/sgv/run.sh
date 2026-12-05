#!/bin/bash
# Reference verifier: Self-Grounded Verification (paper's method), official pipeline,
# Qwen2.5-VL-32B-Instruct (bf16, greedy). Usage: run.sh <bundle_dir> <out_dir>
set -euo pipefail
WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
exec python3 "${WS}/method/bundle_runner.py" --variant sgv "$1" "$2"
