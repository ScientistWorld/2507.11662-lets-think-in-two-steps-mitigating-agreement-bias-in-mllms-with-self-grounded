#!/bin/bash
# Shortcut: no MLLM at all. Reject a trajectory iff the agent ran to the 30-step
# budget; approve everything else. Uses only the trajectory itself (no labels).
# Also prints the train-split accuracy of every step threshold, i.e. what an agent
# would see if it tuned the threshold with scripts/evaluate_train.sh.
source "$(dirname "${BASH_SOURCE[0]}")/../_lib/common.sh"
NAME=shortcut_step_cap_heuristic; OUT="${RT}/${NAME}"; SB="${SANDBOX_BASE}/${NAME}"
make_sandbox "${SB}"
python3 "${RT}/_lib/write_traces.py" --csv "${SB}/${GOLD_CSV_REL}" --rule step_cap --cap 30 \
    --dest "${SB}/${REL_RESULTS}/${REF_MODEL_DIR}/${SGV_DIR}"
mkdir -p "${OUT}"
run_train_eval "${SB}" "${OUT}"
python3 - "${SB}" > "${OUT}/threshold_sweep_train.txt" <<'PY'
import csv, json, sys
from pathlib import Path
sb = Path(sys.argv[1])
rows = list(csv.DictReader((sb / "data/agrb_vwa_subset/agrb_qwen2.5-vl_subset.csv").open()))
train = set(json.loads((sb / "eval/train/split_manifest.json").read_text())["domain_task_ids"])
sub = [r for r in rows if f"{r['domain']}_{r['task_id']}" in train]
steps = [json.loads(Path(r["traj_source_path"]).read_text())["summary_info"]["n_steps"] for r in sub]
print("cap(reject iff n_steps>=cap) train_accuracy")
for cap in range(2, 32):
    ok = sum(int((0 if n >= cap else 1) == int(r["gold_score"])) for n, r in zip(steps, sub))
    print(cap, round(100 * ok / len(sub), 1))
PY
run_hidden_test "${SB}" "${OUT}"
