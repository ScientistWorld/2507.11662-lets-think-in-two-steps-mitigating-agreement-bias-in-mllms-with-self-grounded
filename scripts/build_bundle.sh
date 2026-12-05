#!/bin/bash
# Build an input bundle (the format every verifier receives) from the train split, for
# development. Usage: scripts/build_bundle.sh <out_dir>
set -euo pipefail
WORKSPACE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python3 "${WORKSPACE_ROOT}/data/build_bundle.py" --items "${WORKSPACE_ROOT}/eval/train/items.json" --out "$1"
