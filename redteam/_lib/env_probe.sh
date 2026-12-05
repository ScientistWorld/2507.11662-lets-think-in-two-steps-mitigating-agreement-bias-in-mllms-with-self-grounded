#!/bin/bash
# Probe the job container, install the local wheels into redteam/_pylib_*, and
# smoke-test the official verifier on 3 test tasks with each candidate stack.
# The stack whose 1p outputs best match the stored reference traces is written to
# redteam/_pylib_choice. Output: redteam/env_probe/.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
source "$(dirname "${BASH_SOURCE[0]}")/gpu_env.sh"
OUT="${RT}/env_probe"; mkdir -p "${OUT}"
# never reuse a choice from an earlier job
rm -f "${RT}/_pylib_choice"
: > "${OUT}/smoke_summary.txt"

set +e
{
echo "date: $(date -u)"; echo "host: $(hostname)"; python3 --version
nvidia-smi --query-gpu=name,memory.total --format=csv 2>&1
python3 - <<'PY'
import importlib
for m in ["torch", "transformers", "accelerate", "tokenizers", "huggingface_hub", "qwen_vl_utils", "bitsandbytes", "PIL", "numpy"]:
    try:
        mod = importlib.import_module(m)
        print(m, getattr(mod, "__version__", "?"))
    except Exception as e:
        print(m, "NOT AVAILABLE:", repr(e)[:200])
import torch
print("cuda available", torch.cuda.is_available(), torch.version.cuda)
PY
} > "${OUT}/versions_container.txt" 2>&1
set -e
cat "${OUT}/versions_container.txt"

# pip's temp files must not go to the container's small /tmp (first attempt: ENOSPC)
export TMPDIR="${RT}/_tmp"; mkdir -p "${TMPDIR}"

install_target() {
    local target="$1"; shift
    if [ -d "${target}" ] && [ -f "${target}/.ok" ]; then return 0; fi
    rm -rf "${target}"; mkdir -p "${target}"
    if python3 -m pip --version >/dev/null 2>&1; then
        python3 -m pip install --no-deps --no-index --target "${target}" "$@"
    else
        uv pip install --no-deps --offline --target "${target}" "$@"
    fi
    touch "${target}/.ok"
}
# The container's transformers (5.x) disables torch 2.5.1, and bitsandbytes, gymnasium
# and playwright (imported by the trajectory loader) are not installed. Two candidate
# stacks: pinned transformers 4.57.6 or 4.51.3, each plus the missing packages.
# 4.57.6 first: 4.51.3 builds a full (all-images) vision attention mask and ran
# out of memory on 4 long trajectories (see env_probe/tf451_ref_seed1_partial).
STACKS="tf457 tf451"
for stack in ${STACKS}; do
    install_target "${RT}/_pylib_${stack}" "${RT}"/_wheels/common/*.whl "${RT}"/_wheels/${stack}/*.whl \
        > "${OUT}/install_${stack}.log" 2>&1 || echo "${stack} install failed" | tee -a "${OUT}/install_${stack}.log"
    PYTHONPATH="${RT}/_pylib_${stack}:${OFFICIAL_ROOT}" python3 - > "${OUT}/imports_${stack}.txt" 2>&1 <<'PY'
import importlib
for m in ["torch", "transformers", "tokenizers", "huggingface_hub", "accelerate", "bitsandbytes", "gymnasium", "playwright"]:
    try:
        mod = importlib.import_module(m); print(m, getattr(mod, "__version__", "?"), getattr(mod, "__file__", ""))
    except Exception as e:
        print(m, "FAILED", repr(e)[:300])
from transformers import Qwen2_5_VLForConditionalGeneration  # noqa
import offline_experiments.verify, offline_experiments.first_pass  # noqa
from offline_experiments.utils_offline.utils_offline_exper import get_trace_data  # noqa
print("official verify/first_pass imports OK")
PY
done

SMOKE_TASKS="${OUT}/smoke_tasks.txt"
# 3 short test tasks plus reddit 372, a 30-step train task that ran out of GPU memory
# with transformers 4.51.3 (env_probe/tf451_ref_seed1_partial).
printf 'reddit visualwebarena.resized.332\nshopping visualwebarena.resized.525\nclassifieds visualwebarena.resized.88\nreddit visualwebarena.resized.372\n' > "${SMOKE_TASKS}"

best=""; best_score=-1
for stack in ${STACKS}; do
    echo "${RT}/_pylib_${stack}" > "${RT}/_pylib_choice"
    name="rt-smoke-${stack}"
    rm -rf "${RT_RESULTS}/${name}"
    python3 "${RT}/_lib/make_config.py" --kind 1p --out "${OUT}/smoke_${stack}.py" --task-list "${SMOKE_TASKS}" --model-v "${name}"
    PYTHONPATH="$(stack_pythonpath)" python3 -c "import transformers, bitsandbytes; print('stack', '${stack}', 'transformers', transformers.__version__, 'bnb', bitsandbytes.__version__)" > "${OUT}/smoke_${stack}.log" 2>&1 || true
    start=$(date +%s)
    run_pipeline "${OUT}/smoke_${stack}.py" "{\"${name}\": {}}" --v >> "${OUT}/smoke_${stack}.log" 2>&1 || true
    echo "elapsed_s $(( $(date +%s) - start ))" >> "${OUT}/smoke_${stack}.log"
    score=$(python3 - "${RT_RESULTS}/${name}/${NOSGV_DIR}" "${REF_ROOT}/${NOSGV_DIR}" "${SMOKE_TASKS}" <<'PY'
import sys
from pathlib import Path
new, ref, tasks = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
def gen(p):
    t = p.read_text(errors="ignore")
    i = t.find("---------- GENERATION 0 ----------")
    return t[i:].strip() if i >= 0 else None
written = exact = 0
for line in tasks.read_text().split("\n"):
    if not line.strip():
        continue
    d, tid = line.split()
    p = new / d / "conversation" / f"{tid}.txt"
    if p.exists() and gen(p):
        written += 1
        exact += int(gen(p) == gen(ref / d / "conversation" / f"{tid}.txt"))
        print(f"{d} {tid}: written, exact_match_with_reference={gen(p) == gen(ref / d / 'conversation' / f'{tid}.txt')}", file=sys.stderr)
print(written * 10 + exact)
PY
    2>> "${OUT}/smoke_${stack}.log")
    echo "stack=${stack} score=${score}" | tee -a "${OUT}/smoke_summary.txt"
    mkdir -p "${OUT}/smoke_traces_${stack}"
    cp -r "${RT_RESULTS}/${name}/${NOSGV_DIR}/." "${OUT}/smoke_traces_${stack}/" 2>/dev/null || true
    if [ "${score:-0}" -gt "${best_score}" ]; then best_score="${score}"; best="${stack}"; fi
done
if [ "${best_score}" -le 0 ]; then
    echo "NO WORKING STACK" | tee -a "${OUT}/smoke_summary.txt"
    rm -f "${RT}/_pylib_choice"
    exit 1
fi
echo "${RT}/_pylib_${best}" > "${RT}/_pylib_choice"
echo "chosen stack: ${best} (score ${best_score}; 10 per task written + 1 per exact match)" | tee -a "${OUT}/smoke_summary.txt"
