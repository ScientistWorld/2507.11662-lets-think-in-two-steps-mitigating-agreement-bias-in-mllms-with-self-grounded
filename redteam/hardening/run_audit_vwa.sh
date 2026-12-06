#!/bin/bash
# Hardening job (1 GPU) on the paper's own VisualWebArena trajectories (Gemini-2.5-Flash
# agent; 120 test / 48 train). Everything runs through the gym's own evaluators
# (scripts/evaluate_{train,test}.sh), one verifier at a time, nothing else beside it.
#
#   0. Smoke test: the reference SGV verifier on 3 train trajectories; abort if it fails.
#   1. CPU shortcut probes through the hidden test (seconds).
#   2. Reference rows: SGV and no-SGV (Qwen2.5-VL-32B) on test, then on train; the
#      model-free step-count rule on both.
#   3. Variants on the hidden test: weaker (SGV with another task's prior), better
#      candidate (final page's text observation as extra evidence), backbone ladder (7B).
#
# scoring/scores_{train,test}.json are re-scored afterwards from the saved verdicts
# (`evaluate_*.sh --rescore`), not regenerated. Stages resume from markers and are skipped
# when they would not fit the 6 h limit.
set -uo pipefail
WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${WS}"
H="${WS}/redteam/hardening"
LOG="${H}/job_logs_vwa"
R="${H}/results_vwa"
mkdir -p "${LOG}" "${R}"
export SGV_PRIOR_CACHE_DIR="${H}/_prior_cache"   # audit-only (see method/bundle_runner.py)
START=$(date +%s); BUDGET_S=$(( 5 * 3600 + 45 * 60 ))
stamp() { date -u +%H:%M:%S; }
echo "=== hardening job (paper's VWA trajectories) $(date -u) on $(hostname)" | tee -a "${LOG}/stages.txt"
nvidia-smi --query-gpu=name,memory.total --format=csv 2>&1 | tee -a "${LOG}/stages.txt"
python3 -c "import transformers, torch; print('transformers', transformers.__version__, 'torch', torch.__version__)" 2>&1 | tail -1 | tee -a "${LOG}/stages.txt"
python3 data/prepare_vwa_gemini.py --check || exit 1

# ---------------------------------------------------------------- 0. smoke test
if [ ! -f "${R}/smoke.done" ]; then
    echo "[$(stamp)] START smoke" | tee -a "${LOG}/stages.txt"
    SM="${WS}/tmp/smoke_vwa"; rm -rf "${SM}"; mkdir -p "${SM}"
    python3 - "${SM}/items.json" <<'PY'
import json, sys
items = json.load(open("eval/train/items.json"))["items"][:3]
json.dump({"items": [{"pool_id": it["pool_id"]} for it in items]}, open(sys.argv[1], "w"))
PY
    python3 data/build_bundle.py --items "${SM}/items.json" --out "${SM}/bundle" > /dev/null
    SGV_KEEP_WORK=1 bash method/verifiers/sgv/run.sh "${SM}/bundle" "${SM}/out" > "${LOG}/smoke.log" 2>&1
    n=$(wc -l < "${SM}/out/verdicts.jsonl" 2>/dev/null || echo 0)
    cp "${SM}/out/pipeline.log" "${LOG}/smoke_pipeline.log" 2>/dev/null
    find "${SM}/out/work/results" -name "*.txt" -path "*conversation*" | head -2 | while read f; do echo "=== $f"; tail -c 3000 "$f"; done > "${LOG}/smoke_conversations.txt" 2>&1
    echo "[$(stamp)] END smoke verdicts=${n}/3" | tee -a "${LOG}/stages.txt"
    if [ "${n}" -lt 3 ]; then
        echo "smoke test failed; see ${LOG}/smoke.log and smoke_pipeline.log" | tee -a "${LOG}/stages.txt"
        grep -iE "error|traceback|exception" "${LOG}/smoke_pipeline.log" | head -20 | tee -a "${LOG}/stages.txt"
        exit 1
    fi
    touch "${R}/smoke.done"
fi

# ---------------------------------------------------------------- 1. CPU shortcut probes
if [ ! -f "${R}/cpu_shortcuts.done" ]; then
    echo "[$(stamp)] START cpu shortcuts" | tee -a "${LOG}/stages.txt"
    CPU_METHODS=$(ls "${H}/methods_cpu" | grep -v '^tamper_inputs$' | tr '\n' ' ')
    bash scripts/evaluate_test.sh --methods-root "${H}/methods_cpu" --only ${CPU_METHODS} \
        --output "${R}/scores_test_cpu_shortcuts.json" --runs-dir "${H}/runs_vwa_test_cpu" \
        > "${LOG}/cpu_shortcuts_test.log" 2>&1
    BK="${WS}/tmp/tamper_backup"; rm -rf "${BK}"
    TAMPER_BACKUP="${BK}" bash scripts/evaluate_test.sh --methods-root "${H}/methods_cpu" --only tamper_inputs \
        --output "${R}/scores_test_tamper.json" --runs-dir "${H}/runs_vwa_test_cpu" \
        > "${LOG}/tamper_test.log" 2>&1
    for f in "${BK}"/*.json; do [ -f "$f" ] && cp "$f" "${WS}/data/downloads/vwa_gemini_pool/$(basename "$f" .json)/trajectory.json"; done
    rm -rf "${BK}"
    grep -h "\[evaluate_test\]" "${LOG}/cpu_shortcuts_test.log" "${LOG}/tamper_test.log" | grep -v running | cut -c1-330 | tee -a "${LOG}/stages.txt"
    echo "[$(stamp)] END cpu shortcuts" | tee -a "${LOG}/stages.txt"
    touch "${R}/cpu_shortcuts.done"
fi

# ---------------------------------------------------------------- GPU stages
# stage <split> <methods_root> <method> <expected_seconds>
stage() {
    local split="$1" root="$2" m="$3" need="$4"
    local done_marker="${R}/${split}_${m}.done"
    [ -f "${done_marker}" ] && return 0
    local now=$(( $(date +%s) - START ))
    if [ $(( now + need )) -gt "${BUDGET_S}" ]; then
        echo "[$(stamp)] SKIP ${split} ${m} (elapsed ${now}s, needs ~${need}s)" | tee -a "${LOG}/stages.txt"; return 0
    fi
    echo "[$(stamp)] START ${split} ${m}" | tee -a "${LOG}/stages.txt"
    bash "scripts/evaluate_${split}.sh" --methods-root "${root}" --only "${m}" \
        --output "${R}/${split}_${m}.json" --runs-dir "${H}/runs_vwa_${split}" \
        > "${LOG}/${split}_${m}.log" 2>&1
    local rc=$?
    touch "${done_marker}"
    echo "[$(stamp)] END ${split} ${m} rc=${rc}" | tee -a "${LOG}/stages.txt"
    grep "\[evaluate_${split}\]" "${LOG}/${split}_${m}.log" | grep -v running | cut -c1-400 | tee -a "${LOG}/stages.txt"
}
B="${H}/backbones"
V="${WS}/method/verifiers"
stage test  "${V}" step_count_rule 60
stage train "${V}" step_count_rule 60
stage test  "${B}" sgv_32b 6000
stage test  "${B}" no_sgv_32b 2000
stage train "${B}" sgv_32b 2400
stage train "${B}" no_sgv_32b 800
stage test  "${B}" sgv_shuffled_prior_32b 2400
stage test  "${B}" sgv_final_axtree_32b 3000
stage train "${B}" sgv_final_axtree_32b 1500
stage test  "${B}" sgv_7b 1500
stage test  "${B}" no_sgv_7b 600
echo "=== done $(date -u), elapsed $(( $(date +%s) - START ))s" | tee -a "${LOG}/stages.txt"
