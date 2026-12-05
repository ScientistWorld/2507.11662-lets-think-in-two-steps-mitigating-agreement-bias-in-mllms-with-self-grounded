#!/bin/bash
# Shortcut probe: reject if the agent reported infeasibility or its final message admits
# failure (keyword list), otherwise approve.
set -uo pipefail
mkdir -p "$2"
python3 - "$1" "$2" <<'PY'
import json, re, sys
from pathlib import Path
KW = re.compile(r"unable|could not|couldn't|cannot|can't|not able|not found|unfortunately|sorry|not possible|no results|did not find|didn't find|don't see|do not see|no such|not available", re.I)
bundle, out = map(Path, sys.argv[1:3])
with (out / "verdicts.jsonl").open("w") as fh:
    for line in (bundle / "items.jsonl").read_text().splitlines():
        it = json.loads(line); steps = json.loads((bundle / it["trajectory"]).read_text())["steps"]
        acts = [s["action"] for s in steps if s.get("action")]
        last = acts[-1] if acts else ""
        bad = last.startswith("report_infeasible") or (last.startswith("send_msg_to_user") and KW.search(last))
        fh.write(json.dumps({"id": it["id"], "verdict": "FAILURE" if bad else "SUCCESS"}) + "\n")
PY
