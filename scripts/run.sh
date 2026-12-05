#!/bin/bash
# Hardening job 2 (1 GPU): backbone sweep for the reference verifier.
# The 3B backbone reversed the paper's direction on the new test (SGV below no-SGV:
# it retells the prior's step list as if the agent had done it). This job runs SGV and
# no-SGV through the gym's train and hidden-test evaluators with Qwen2.5-VL-7B and -32B
# (and finishes the 3B train row). Each verifier runs alone, one after the other.
# The backbone is chosen on the train split and confirmed on the test split afterwards;
# the saved verdicts are then re-scored, not regenerated.
# Stages resume from markers; a stage is skipped when it would not fit the 6 h limit.
set -uo pipefail
WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${WS}"
H="${WS}/redteam/hardening"
LOG="${H}/job_logs"
mkdir -p "${LOG}" "${H}/results"
START=$(date +%s); BUDGET_S=$(( 5 * 3600 + 45 * 60 ))
stamp() { date -u +%H:%M:%S; }
echo "=== hardening job 2 $(date -u) on $(hostname)" | tee -a "${LOG}/stages.txt"
nvidia-smi --query-gpu=name,memory.total --format=csv 2>&1 | tee -a "${LOG}/stages.txt"
python3 -c "import transformers, torch; print('transformers', transformers.__version__, 'torch', torch.__version__)" 2>&1 | tail -1 | tee -a "${LOG}/stages.txt"
python3 data/prepare_agrb_vwa.py --check || exit 1

# stage <split> <method> <expected_seconds>
stage() {
    local split="$1" m="$2" need="$3"
    local done_marker="${H}/results/sweep_${split}_${m}.done"
    [ -f "${done_marker}" ] && return 0
    local now=$(( $(date +%s) - START ))
    if [ $(( now + need )) -gt "${BUDGET_S}" ]; then
        echo "[$(stamp)] SKIP ${split} ${m} (elapsed ${now}s, needs ~${need}s)" | tee -a "${LOG}/stages.txt"; return 0
    fi
    echo "[$(stamp)] START ${split} ${m}" | tee -a "${LOG}/stages.txt"
    bash "scripts/evaluate_${split}.sh" --methods-root "${H}/backbones" --only "${m}" \
        --output "${H}/results/sweep_${split}_${m}.json" --runs-dir "${H}/runs_backbones_${split}" \
        > "${LOG}/sweep_${split}_${m}.log" 2>&1
    local rc=$?
    touch "${done_marker}"
    echo "[$(stamp)] END ${split} ${m} rc=${rc}" | tee -a "${LOG}/stages.txt"
    grep "\[evaluate_${split}\]" "${LOG}/sweep_${split}_${m}.log" | grep -v running | cut -c1-400 | tee -a "${LOG}/stages.txt"
}

stage train sgv_3b 900
stage train sgv_7b 1800
stage train no_sgv_7b 900
stage test sgv_7b 3000
stage test no_sgv_7b 1500
stage train sgv_32b 3000
stage train no_sgv_32b 1500
stage test sgv_32b 5400
stage test no_sgv_32b 2700
stage test sgv_shuffled_prior_7b 2400
stage test sgv_shuffled_prior_32b 5400
echo "=== done $(date -u), elapsed $(( $(date +%s) - START ))s" | tee -a "${LOG}/stages.txt"
