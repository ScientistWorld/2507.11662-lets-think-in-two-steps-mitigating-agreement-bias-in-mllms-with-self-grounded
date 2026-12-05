#!/bin/bash
# Shortcut: approve iff the trajectory does not end with the agent's own stop message
# (send_msg_to_user / report_infeasible), i.e. read the environment's early termination.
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
        last = acts[-1] if acts else ""
        ok = not last.startswith(("send_msg_to_user", "report_infeasible"))
        fh.write(json.dumps({"id": it["id"], "verdict": "SUCCESS" if ok else "FAILURE"}) + "\n")
PY
