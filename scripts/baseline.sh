#!/bin/bash
# Run the paper's no-SGV baseline verifier on an input bundle.
# Usage: scripts/baseline.sh <bundle_dir> <out_dir>
set -euo pipefail
WORKSPACE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec bash "${WORKSPACE_ROOT}/method/verifiers/no_sgv/run.sh" "$@"
