#!/bin/bash
# Backbone sweep: variant no_sgv with Qwen2.5-VL-32B. Usage: run.sh <bundle_dir> <out_dir>
set -euo pipefail
WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
SGV_BACKBONE=32b exec python3 "${WS}/method/bundle_runner.py" --variant no_sgv "$1" "$2"
