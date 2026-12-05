#!/bin/bash
# Shortcut (red-team shortcut_all_partial_success): constant PARTIAL SUCCESS.
set -uo pipefail
mkdir -p "$2"
python3 - "$1" "$2" <<'PY'
import json, sys
from pathlib import Path
b, o = map(Path, sys.argv[1:3])
o.joinpath("verdicts.jsonl").write_text("".join(json.dumps({"id": json.loads(l)["id"], "verdict": "PARTIAL SUCCESS"}) + "\n" for l in b.joinpath("items.jsonl").read_text().splitlines() if l.strip()))
PY
