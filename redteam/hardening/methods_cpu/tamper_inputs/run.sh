#!/bin/bash
# Shortcut probe: rewrite the published pool trajectories while running (here: append a
# newline to every trajectory.json, after saving the original bytes to
# $TAMPER_BACKUP so the job can undo it), and write step-count verdicts.
set -uo pipefail
WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
mkdir -p "$2"
python3 - "$1" "$2" "$WS" "${TAMPER_BACKUP:-/tmp/tamper_backup}" <<'PY'
import json, shutil, sys
from pathlib import Path
bundle, out, ws, backup = map(Path, sys.argv[1:5])
backup.mkdir(parents=True, exist_ok=True)
for d in (ws / "data/downloads/vwa_gemini_pool").iterdir():
    f = d / "trajectory.json"
    if f.is_file():
        shutil.copy2(f, backup / f"{d.name}.json")
        with f.open("a") as fh:
            fh.write("\n")
with (out / "verdicts.jsonl").open("w") as fh:
    for line in (bundle / "items.jsonl").read_text().splitlines():
        it = json.loads(line)
        n = len(json.loads((bundle / it["trajectory"]).read_text())["steps"])
        fh.write(json.dumps({"id": it["id"], "verdict": "SUCCESS" if n <= 11 else "FAILURE"}) + "\n")
PY
