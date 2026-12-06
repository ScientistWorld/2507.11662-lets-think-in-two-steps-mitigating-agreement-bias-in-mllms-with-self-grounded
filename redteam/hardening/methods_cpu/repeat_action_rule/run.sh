#!/bin/bash
# Shortcut probe (model-free): reject iff the agent repeated an action (a loop), else approve.
set -uo pipefail
mkdir -p "$2"
python3 - "$1" "$2" <<'PY'
import json, sys
from pathlib import Path
bundle, out = map(Path, sys.argv[1:3])
with (out / "verdicts.jsonl").open("w") as fh:
    for line in (bundle / "items.jsonl").read_text().splitlines():
        it = json.loads(line); steps = json.loads((bundle / it["trajectory"]).read_text())["steps"]
        acts = [s["actions"]["agents"]["executor"][-1].get("parsed_action") for s in steps]
        fh.write(json.dumps({"id": it["id"], "verdict": "SUCCESS" if len(set(acts)) == len(acts) else "FAILURE"}) + "\n")
PY
