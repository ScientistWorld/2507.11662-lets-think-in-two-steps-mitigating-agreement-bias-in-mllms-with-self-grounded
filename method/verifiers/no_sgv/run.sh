#!/bin/bash
# Paper baseline: the same verifier without the prior-generation step (one pass).
# Usage: run.sh <bundle_dir> <out_dir>
set -euo pipefail
WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
exec python3 "${WS}/method/bundle_runner.py" --variant no_sgv "$1" "$2"
