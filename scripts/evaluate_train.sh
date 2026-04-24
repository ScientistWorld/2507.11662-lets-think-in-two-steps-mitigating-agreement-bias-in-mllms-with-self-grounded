#!/bin/bash
set -euo pipefail

if [ "$#" -gt 0 ] && [[ "$1" != --* ]]; then
    set -- --results-root "$1" "${@:2}"
fi

python3 /home/user/eval/train/evaluate.py "$@"
