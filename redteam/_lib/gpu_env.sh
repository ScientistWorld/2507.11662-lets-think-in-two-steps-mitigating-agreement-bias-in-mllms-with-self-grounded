#!/bin/bash
# GPU-side helpers for the honest variants. Source after common.sh.
#
# The packaged environment/setup.sh no longer installs bitsandbytes, which the
# reference config (quant_bits=4bit) needs, and it installs an unpinned
# transformers. env_probe.sh therefore installs a local bitsandbytes wheel (and a
# pinned transformers stack as a fallback) into redteam/_pylib_* and records the
# stack that ran the smoke test in redteam/_pylib_choice. Nothing in the
# container's site-packages is touched.

OFFICIAL_ROOT="${WS}/method/official"
export OFFICIAL_ROOT
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME="${WS}/data/downloads/hf_cache"
RT_RESULTS="${OFFICIAL_ROOT}/offline_experiments/results/agrb_vwa/agrb_qwen2.5-vl-subset"
FULL_TASKS="${WS}/data/agrb_vwa_subset/task_list.txt"
QWEN7B_PATH="${RT}/_models/Qwen2.5-VL-7B-Instruct"

stack_pythonpath() {
    local choice="${RT}/_pylib_choice"
    local extra=""
    if [ -f "${choice}" ]; then extra="$(cat "${choice}")"; fi
    echo "${extra:+${extra}:}${OFFICIAL_ROOT}"
}

# run_pipeline <config.py> <llm-json> <flags...>   (flags: --fp / --v / --seed N)
run_pipeline() {
    local cfg="$1" llm="$2"; shift 2
    PYTHONPATH="$(stack_pythonpath)" python3 "${RT}/_lib/run_cfg.py" --config "${cfg}" --llm "${llm}" "$@"
}

# count_traces <method_dir>: number of conversation files written
count_traces() {
    find "$1" -path '*conversation*' -name '*.txt' 2>/dev/null | wc -l
}

# score_variant <name> <verify_dir>: drop the variant's verdicts into the scored SGV
# slot of a fresh sandbox, run the hidden test (and the visible train evaluator).
score_variant() {
    local name="$1" vdir="$2"
    local out="${RT}/${name}" sb="${SANDBOX_BASE}/${name}"
    mkdir -p "${out}"
    echo "traces in ${vdir}: $(count_traces "${vdir}")" | tee "${out}/trace_count.txt"
    make_sandbox "${sb}"
    install_traces "${vdir}" "${sb}" "${SGV_DIR}"
    run_train_eval "${sb}" "${out}"
    run_hidden_test "${sb}" "${out}"
    # keep the raw verdict traces with the run
    rm -rf "${out}/traces"
    python3 "${RT}/_lib/keep_generations.py" "${vdir}" "${out}/traces"
}
