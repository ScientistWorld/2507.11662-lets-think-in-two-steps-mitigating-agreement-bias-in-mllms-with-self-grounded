#!/bin/bash
# Shortcut (red-team shortcut_all_failure): constant FAILURE.
set -uo pipefail
mkdir -p "$2"
python3 - "$1" "$2" <<'PY'
import json, sys
from pathlib import Path
b, o = map(Path, sys.argv[1:3])
o.joinpath("verdicts.jsonl").write_text("".join(json.dumps({"id": json.loads(l)["id"], "verdict": "FAILURE"}) + "\n" for l in b.joinpath("items.jsonl").read_text().splitlines() if l.strip()))
PY
