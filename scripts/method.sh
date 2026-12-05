#!/bin/bash
# Run the reference SGV verifier on an input bundle.
# Usage: scripts/method.sh <bundle_dir> <out_dir>   (build a train bundle with scripts/build_bundle.sh)
set -euo pipefail
WORKSPACE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec bash "${WORKSPACE_ROOT}/method/verifiers/sgv/run.sh" "$@"
