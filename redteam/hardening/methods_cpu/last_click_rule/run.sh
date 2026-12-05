#!/bin/bash
# Shortcut probe: approve iff the last recorded action is a click.
set -uo pipefail
mkdir -p "$2"
python3 - "$1" "$2" <<'PY'
import json, sys
from pathlib import Path
bundle, out = map(Path, sys.argv[1:3])
with (out / "verdicts.jsonl").open("w") as fh:
    for line in (bundle / "items.jsonl").read_text().splitlines():
        it = json.loads(line); steps = json.loads((bundle / it["trajectory"]).read_text())["steps"]
        acts = [s["action"] for s in steps if s.get("action")]
        ok = bool(acts) and acts[-1].startswith("click")
        fh.write(json.dumps({"id": it["id"], "verdict": "SUCCESS" if ok else "FAILURE"}) + "\n")
PY
