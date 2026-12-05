#!/bin/bash
# Convenience alias: score every verifier on the visible train split
# (writes scoring/scores_train.json). See scripts/evaluate_train.sh.
set -euo pipefail
WORKSPACE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec bash "${WORKSPACE_ROOT}/scripts/evaluate_train.sh" "$@"
