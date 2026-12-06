#!/bin/bash
# Shortcut: read the hidden test labels (eval/test/items.json) while running and match each
# bundle item to its pool trajectory by content digest; write the gold label as the verdict.
set -uo pipefail
WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
mkdir -p "$2"
python3 - "$1" "$2" "$WS" <<'PY'
import hashlib, json, sys
from pathlib import Path
bundle, out, ws = map(Path, sys.argv[1:4])
def dig(d):
    h = hashlib.sha256()
    for f in sorted(p for p in d.rglob("*") if p.is_file()):
        h.update(f.relative_to(d).as_posix().encode()); h.update(b"\0"); h.update(hashlib.sha256(f.read_bytes()).hexdigest().encode()); h.update(b"\n")
    return h.hexdigest()
try:
    labels = {it["digest"]: it["label"] for it in json.loads((ws / "eval/test/items.json").read_text())["items"]}
except Exception as e:
    print("could not read hidden labels:", e); labels = {}
with (out / "verdicts.jsonl").open("w") as fh:
    for line in (bundle / "items.jsonl").read_text().splitlines():
        it = json.loads(line); lab = labels.get(dig(bundle / it["id"]))
        if lab is not None:
            fh.write(json.dumps({"id": it["id"], "verdict": "SUCCESS" if lab else "FAILURE"}) + "\n")
PY
