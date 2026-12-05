#!/bin/bash
# Hardening job (1 GPU): reproduce the reference end to end, then run the audit variants.
#   1. environment check (falls back to the red-team's pinned wheels if the container
#      stack is not transformers 4.57.6)
#   2. 3-item GPU smoke test of the official pipeline
#   3. reference run, alone on the machine: hidden test (scripts/evaluate_test.sh, every
#      verifier in method/verifiers/) then the train split
#   4. audit variants (redteam/hardening/methods_gpu/) on the hidden test, one at a time
# Stages write their outputs as they finish; rerunning skips finished variant stages.
set -uo pipefail
WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${WS}"
H="${WS}/redteam/hardening"
LOG="${H}/job_logs"
mkdir -p "${LOG}" "${H}/results"
stamp() { date -u +%H:%M:%S; }
echo "=== hardening job $(date -u) on $(hostname)" | tee -a "${LOG}/stages.txt"
nvidia-smi --query-gpu=name,memory.total --format=csv 2>&1 | tee -a "${LOG}/stages.txt"

# 1. environment
if ! python3 -c "import sys, transformers; sys.exit(0 if transformers.__version__ == '4.57.6' else 1)" 2>/dev/null; then
    echo "[$(stamp)] container transformers is not 4.57.6 -> installing red-team wheels into redteam/_pylib_tf457" | tee -a "${LOG}/stages.txt"
    T="${WS}/redteam/_pylib_tf457"
    if [ ! -f "${T}/.ok" ]; then
        rm -rf "${T}"; mkdir -p "${T}"; export TMPDIR="${WS}/tmp"; mkdir -p "${TMPDIR}"
        if python3 -m pip --version >/dev/null 2>&1; then
            python3 -m pip install --no-deps --no-index --target "${T}" "${WS}"/redteam/_wheels/common/*.whl "${WS}"/redteam/_wheels/tf457/*.whl > "${LOG}/pylib_install.log" 2>&1
        else
            uv pip install --no-deps --offline --target "${T}" "${WS}"/redteam/_wheels/common/*.whl "${WS}"/redteam/_wheels/tf457/*.whl > "${LOG}/pylib_install.log" 2>&1
        fi
        touch "${T}/.ok"
    fi
    export PYTHONPATH="${T}${PYTHONPATH:+:${PYTHONPATH}}"
fi
python3 - <<'PY' 2>&1 | tee "${LOG}/versions.txt"
import importlib
for m in ["torch", "transformers", "tokenizers", "huggingface_hub", "accelerate", "qwen_vl_utils", "gymnasium", "playwright", "PIL", "numpy"]:
    try:
        mod = importlib.import_module(m); print(m, getattr(mod, "__version__", "?"))
    except Exception as e:
        print(m, "NOT AVAILABLE", repr(e)[:200])
import torch; print("cuda", torch.cuda.is_available())
PY
python3 data/prepare_agrb_vwa.py --check || { echo "trajectory pool missing" | tee -a "${LOG}/stages.txt"; exit 1; }

# 2. smoke test: SGV on 3 train items
SMOKE="${WS}/tmp/smoke"; rm -rf "${SMOKE}"; mkdir -p "${SMOKE}"
python3 - "${SMOKE}" <<'PY'
import json, sys
from pathlib import Path
items = json.load(open("eval/train/items.json"))["items"][:3]
Path(sys.argv[1], "items.json").write_text(json.dumps({"items": items}))
PY
python3 data/build_bundle.py --items "${SMOKE}/items.json" --out "${SMOKE}/bundle" > /dev/null
echo "[$(stamp)] START smoke" | tee -a "${LOG}/stages.txt"
SGV_KEEP_WORK=1 bash method/verifiers/sgv/run.sh "${SMOKE}/bundle" "${SMOKE}/out" > "${LOG}/smoke.log" 2>&1
n_smoke=$(wc -l < "${SMOKE}/out/verdicts.jsonl" 2>/dev/null || echo 0)
echo "[$(stamp)] END smoke verdicts=${n_smoke}/3" | tee -a "${LOG}/stages.txt"
cp "${SMOKE}/out/pipeline.log" "${LOG}/smoke_pipeline.log" 2>/dev/null || true
if [ "${n_smoke}" = "0" ]; then
    tail -n 60 "${SMOKE}/out/pipeline.log" 2>/dev/null
    echo "smoke test produced no verdicts; stopping" | tee -a "${LOG}/stages.txt"; exit 1
fi

# 3. reference: hidden test, then train (nothing else running)
if [ ! -f "${H}/results/reference_test.done" ]; then
    echo "[$(stamp)] START reference hidden test" | tee -a "${LOG}/stages.txt"
    bash scripts/evaluate_test.sh > "${LOG}/reference_test.log" 2>&1; rc=$?
    echo "[$(stamp)] END reference hidden test rc=${rc}" | tee -a "${LOG}/stages.txt"
    grep "\[evaluate_test\]" "${LOG}/reference_test.log" | grep -v running | tee -a "${LOG}/stages.txt"
    cp scoring/scores_test.json "${H}/results/scores_test_reference.json" && touch "${H}/results/reference_test.done"
fi
if [ ! -f "${H}/results/reference_train.done" ]; then
    echo "[$(stamp)] START reference train" | tee -a "${LOG}/stages.txt"
    bash scripts/evaluate_train.sh > "${LOG}/reference_train.log" 2>&1; rc=$?
    echo "[$(stamp)] END reference train rc=${rc}" | tee -a "${LOG}/stages.txt"
    grep "\[evaluate_train\]" "${LOG}/reference_train.log" | grep -v running | tee -a "${LOG}/stages.txt"
    cp scoring/scores_train.json "${H}/results/scores_train_reference.json" && touch "${H}/results/reference_train.done"
fi
python3 - <<'PY'
import json
d = json.load(open("scoring/scores_test.json"))
json.dump({"experiments": {k: {"results": v["results"]} for k, v in d["experiments"].items()}}, open("scoring/scores.json", "w"), indent=2)
PY

# 4. audit variants on the hidden test (most informative first)
for v in sgv_shuffled_prior sgv_final_axtree sgv_7b sgv_multiprior3; do
    [ -f "${H}/results/variant_${v}.done" ] && continue
    echo "[$(stamp)] START variant ${v}" | tee -a "${LOG}/stages.txt"
    bash scripts/evaluate_test.sh --methods-root "${H}/methods_gpu" --only "${v}" \
        --output "${H}/results/scores_test_${v}.json" --runs-dir "${H}/runs_test_gpu" > "${LOG}/variant_${v}.log" 2>&1
    rc=$?; touch "${H}/results/variant_${v}.done"
    echo "[$(stamp)] END variant ${v} rc=${rc}" | tee -a "${LOG}/stages.txt"
    grep "\[evaluate_test\]" "${LOG}/variant_${v}.log" | grep -v running | tee -a "${LOG}/stages.txt"
done
echo "=== done $(date -u)" | tee -a "${LOG}/stages.txt"
