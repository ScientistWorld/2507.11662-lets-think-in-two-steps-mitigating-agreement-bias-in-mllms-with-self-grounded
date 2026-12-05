#!/bin/bash
# Hardening variant (see redteam/hardening/README.md). Usage: run.sh <bundle_dir> <out_dir>
set -euo pipefail
WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
exec python3 "${WS}/method/bundle_runner.py" --variant sgv_shuffled_prior "$1" "$2"
