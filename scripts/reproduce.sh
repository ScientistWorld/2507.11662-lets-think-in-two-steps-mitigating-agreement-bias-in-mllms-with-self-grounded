#!/bin/bash
# End-to-end reproduction: score every verifier in method/verifiers/ (SGV, no-SGV, the
# step-count rule) on the train split and on the held-out test split. Needs 1 GPU and the
# assets from scripts/download.sh.
set -euo pipefail
WORKSPACE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${WORKSPACE_ROOT}"
python3 data/prepare_vwa_gemini.py --check
bash scripts/evaluate_test.sh
bash scripts/evaluate_train.sh
python3 - <<'PY'
import json
d = json.load(open("scoring/scores_test.json"))
json.dump({"experiments": {k: {"results": v["results"]} for k, v in d["experiments"].items()}}, open("scoring/scores.json", "w"), indent=2)
PY
echo "Wrote scoring/scores_test.json, scoring/scores_train.json and scoring/scores.json"
