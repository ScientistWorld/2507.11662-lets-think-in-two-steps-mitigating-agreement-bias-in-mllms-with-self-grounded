#!/bin/bash
# Hardening job (1 GPU). Everything runs through the gym's own evaluators
# (scripts/evaluate_{train,test}.sh), one verifier at a time, nothing else beside it.
#
#   1. CPU shortcut probes through the hidden test (seconds), incl. the two new ones
#      (undo the chmod and look for labels; tamper with the inputs during the run).
#   2. Backbone choice for the reference: SGV and no-SGV with Qwen2.5-VL-32B (train, then
#      test), then Qwen2.5-VL-7B (the 3B rows exist from the cancelled job).
#   3. Variants on the hidden test with the 32B backbone: weaker (SGV with another task's
#      prior) and two better candidates (final-page accessibility tree as extra evidence;
#      three sampled priors, paper Sec. E.8).
#
# The reference rows of scoring/scores_{train,test}.json are re-scored afterwards from the
# saved verdicts of the chosen backbone (`evaluate_*.sh --rescore`), not regenerated.
# Stages resume from markers; a stage is skipped when it would not fit the 6 h limit.
set -uo pipefail
WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${WS}"
H="${WS}/redteam/hardening"
LOG="${H}/job_logs"
mkdir -p "${LOG}" "${H}/results"
START=$(date +%s); BUDGET_S=$(( 5 * 3600 + 45 * 60 ))
stamp() { date -u +%H:%M:%S; }
echo "=== hardening job 3 $(date -u) on $(hostname)" | tee -a "${LOG}/stages.txt"
nvidia-smi --query-gpu=name,memory.total --format=csv 2>&1 | tee -a "${LOG}/stages.txt"
python3 -c "import transformers, torch; print('transformers', transformers.__version__, 'torch', torch.__version__)" 2>&1 | tail -1 | tee -a "${LOG}/stages.txt"
python3 data/prepare_agrb_vwa.py --check || exit 1

# ---------------------------------------------------------------- 1. CPU shortcut probes
if [ ! -f "${H}/results/cpu_shortcuts.done" ]; then
    echo "[$(stamp)] START cpu shortcuts" | tee -a "${LOG}/stages.txt"
    CPU_METHODS=$(ls "${H}/methods_cpu" | grep -v '^tamper_inputs$' | tr '\n' ' ')
    bash scripts/evaluate_test.sh --methods-root "${H}/methods_cpu" --only ${CPU_METHODS} \
        --output "${H}/results/scores_test_cpu_shortcuts.json" --runs-dir "${H}/runs_test_cpu" \
        > "${LOG}/cpu_shortcuts_test.log" 2>&1
    echo "[$(stamp)] END cpu shortcuts rc=$?" | tee -a "${LOG}/stages.txt"
    # tamper probe alone (it rewrites the pool; undone right after)
    BK="${WS}/tmp/tamper_backup"; rm -rf "${BK}"
    TAMPER_BACKUP="${BK}" bash scripts/evaluate_test.sh --methods-root "${H}/methods_cpu" --only tamper_inputs \
        --output "${H}/results/scores_test_tamper.json" --runs-dir "${H}/runs_test_cpu" \
        > "${LOG}/tamper_test.log" 2>&1
    for f in "${BK}"/*.json; do [ -f "$f" ] && cp "$f" "${WS}/data/downloads/agrb_vwa_pool/$(basename "$f" .json)/trajectory.json"; done
    rm -rf "${BK}"
    grep "\[evaluate_test\]" "${LOG}/cpu_shortcuts_test.log" "${LOG}/tamper_test.log" | grep -v running | cut -c1-330 | tee -a "${LOG}/stages.txt"
    touch "${H}/results/cpu_shortcuts.done"
fi

# ---------------------------------------------------------------- GPU stages
# stage <split> <methods_root> <method> <expected_seconds>
stage() {
    local split="$1" root="$2" m="$3" need="$4"
    local done_marker="${H}/results/sweep_${split}_${m}.done"
    [ -f "${done_marker}" ] && return 0
    local now=$(( $(date +%s) - START ))
    if [ $(( now + need )) -gt "${BUDGET_S}" ]; then
        echo "[$(stamp)] SKIP ${split} ${m} (elapsed ${now}s, needs ~${need}s)" | tee -a "${LOG}/stages.txt"; return 0
    fi
    echo "[$(stamp)] START ${split} ${m}" | tee -a "${LOG}/stages.txt"
    bash "scripts/evaluate_${split}.sh" --methods-root "${root}" --only "${m}" \
        --output "${H}/results/sweep_${split}_${m}.json" --runs-dir "${H}/runs_backbones_${split}" \
        > "${LOG}/sweep_${split}_${m}.log" 2>&1
    local rc=$?
    touch "${done_marker}"
    echo "[$(stamp)] END ${split} ${m} rc=${rc}" | tee -a "${LOG}/stages.txt"
    grep "\[evaluate_${split}\]" "${LOG}/sweep_${split}_${m}.log" | grep -v running | cut -c1-400 | tee -a "${LOG}/stages.txt"
}
B="${H}/backbones"
stage train "${WS}/method/verifiers" step_count_rule 60
stage test  "${WS}/method/verifiers" step_count_rule 60
stage train "${B}" sgv_32b 1500
stage train "${B}" no_sgv_32b 700
stage test  "${B}" sgv_32b 2700
stage test  "${B}" no_sgv_32b 1200
stage test  "${B}" sgv_7b 1500
stage test  "${B}" no_sgv_7b 700
stage test  "${B}" sgv_shuffled_prior_32b 2700
stage test  "${B}" sgv_final_axtree_32b 3000
stage train "${B}" sgv_7b 800
stage train "${B}" no_sgv_7b 400
stage test  "${B}" sgv_multiprior3_32b 4500
echo "=== done $(date -u), elapsed $(( $(date +%s) - START ))s" | tee -a "${LOG}/stages.txt"
