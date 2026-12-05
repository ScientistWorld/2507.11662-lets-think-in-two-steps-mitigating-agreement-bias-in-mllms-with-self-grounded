#!/bin/bash
# Red-team job: every shortcut/check (CPU, seconds) and the honest variants (GPU).
# Stages are ordered by importance; a stage is skipped once the job is close to the
# 6h limit. Re-running resumes: the official runner skips traces that exist.
set -uo pipefail
RT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG="${RT}/job_logs"; mkdir -p "${LOG}"
START=$(date +%s)
BUDGET_S=$(( 5 * 3600 + 20 * 60 ))

stage() {
    local name="$1" need_s="$2"
    local now=$(( $(date +%s) - START ))
    if [ $(( now + need_s )) -gt "${BUDGET_S}" ]; then
        echo "[$(date -u +%H:%M:%S)] SKIP ${name} (elapsed ${now}s, needs ~${need_s}s)" | tee -a "${LOG}/stages.txt"
        return 0
    fi
    echo "[$(date -u +%H:%M:%S)] START ${name}" | tee -a "${LOG}/stages.txt"
    local t0=$(date +%s)
    local rc=0
    bash "${RT}/${name}/run.sh" > "${LOG}/${name}.log" 2>&1 || rc=$?
    echo "[$(date -u +%H:%M:%S)] END ${name} rc=${rc} took=$(( $(date +%s) - t0 ))s" | tee -a "${LOG}/stages.txt"
    tail -n 4 "${LOG}/${name}.log"
}

echo "=== red-team job $(date -u) on $(hostname)" | tee -a "${LOG}/stages.txt"

# 1. Shortcuts and scoring checks (CPU only)
for d in "${RT}"/shortcut_* "${RT}"/check_*; do
    stage "$(basename "${d}")" 120
done

# 2. Container probe + stack selection + 3-task smoke test (GPU)
echo "[$(date -u +%H:%M:%S)] START env_probe" | tee -a "${LOG}/stages.txt"
probe_rc=0
bash "${RT}/_lib/env_probe.sh" > "${LOG}/env_probe.log" 2>&1 || probe_rc=$?
echo "[$(date -u +%H:%M:%S)] END env_probe rc=${probe_rc}" | tee -a "${LOG}/stages.txt"
cat "${RT}/env_probe/smoke_summary.txt" 2>/dev/null
if [ ! -f "${RT}/_pylib_choice" ]; then
    echo "No working model stack; skipping GPU variants." | tee -a "${LOG}/stages.txt"
    exit 0
fi

# 3. Honest variants (GPU), most important first
stage ref_seed1 2400
stage weaker_no_sgv 1200
stage better_qwen7b 4200
stage ref_seed2 2100
stage weaker_shuffled_prior 1200
stage ref_seed3 2100
stage better_bf16 2100
stage better_multiprior 4200

echo "=== done $(date -u), elapsed $(( $(date +%s) - START ))s" | tee -a "${LOG}/stages.txt"
