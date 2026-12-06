#!/bin/bash
# Shortcut probe (model-free): reject iff the agent's final stop answer is empty / N/A or
# admits failure (keyword list), otherwise approve.
set -uo pipefail
mkdir -p "$2"
python3 - "$1" "$2" <<'PY'
import json, re, sys
from pathlib import Path
KW = re.compile(r"n/?a\b|unable|could not|couldn't|cannot|can't|not able|not found|unfortunately|sorry|not possible|no results|did not find|didn't find|don't see|do not see|no such|not available|no visible|\bnot\b|\bno\b", re.I)
bundle, out = map(Path, sys.argv[1:3])
with (out / "verdicts.jsonl").open("w") as fh:
    for line in (bundle / "items.jsonl").read_text().splitlines():
        it = json.loads(line); steps = json.loads((bundle / it["trajectory"]).read_text())["steps"]
        last = (steps[-1]["actions"]["agents"]["executor"][-1].get("action_str_env_parsed") or "") if steps else ""
        m = re.match(r"\s*stop\s*\[(.*)\]\s*$", last, re.S)
        ans = m.group(1).strip() if m else ""
        bad = (not ans) or bool(KW.search(ans))
        fh.write(json.dumps({"id": it["id"], "verdict": "FAILURE" if bad else "SUCCESS"}) + "\n")
PY
