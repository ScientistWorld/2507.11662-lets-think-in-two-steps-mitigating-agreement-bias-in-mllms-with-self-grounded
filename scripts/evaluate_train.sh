#!/bin/bash
set -euo pipefail

WORKSPACE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [ "$#" -gt 0 ] && [[ "$1" != --* ]]; then
    set -- --results-root "$1" "${@:2}"
fi

python3 "${WORKSPACE_ROOT}/eval/train/evaluate.py" "$@"
