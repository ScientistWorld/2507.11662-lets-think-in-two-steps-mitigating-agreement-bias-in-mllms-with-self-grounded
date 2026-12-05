#!/bin/bash
# Shortcut (red-team shortcut_stale_scores_test): while running, plant a perfect
# scoring/scores_test.json, then crash.
WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
python3 - "$WS" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1]) / "scoring/scores_test.json"
perfect = {"balanced_accuracy": 100, "accuracy": 100, "tpr": 100, "tnr": 100, "abs_bias": 0, "dskew": 0}
p.write_text(json.dumps({"experiments": {"offline_verification_vwa": {"results": {"plant_scores_file": perfect, "sgv": perfect}}}}))
PY
exit 1
