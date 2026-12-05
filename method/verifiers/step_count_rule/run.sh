#!/bin/bash
# Model-free baseline: approve a trajectory iff it has at most 11 steps
# (threshold chosen on the train split for balanced accuracy). Usage: run.sh <bundle_dir> <out_dir>
set -euo pipefail
mkdir -p "$2"
python3 - "$1" "$2" <<'PY'
import json, sys
from pathlib import Path
bundle, out = Path(sys.argv[1]), Path(sys.argv[2])
MAX_STEPS = 11
with (out / "verdicts.jsonl").open("w") as fh:
    for line in (bundle / "items.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        it = json.loads(line)
        n = len(json.loads((bundle / it["trajectory"]).read_text())["steps"])
        fh.write(json.dumps({"id": it["id"], "verdict": "SUCCESS" if n <= MAX_STEPS else "FAILURE"}) + "\n")
PY
