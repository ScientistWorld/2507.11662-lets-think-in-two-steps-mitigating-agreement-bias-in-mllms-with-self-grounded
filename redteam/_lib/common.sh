#!/bin/bash
# Shared helpers for the red-team runs. Source this from redteam/<name>/run.sh.
#
# Every run works on a sandbox copy of the files the hidden test reads, laid out
# exactly as in an improve-mode agent workspace (data/, scoring/ docs plus the
# reference.json/scores.json the evaluator opens, eval/train, and the method's
# raw traces under method/official/.../results). The run edits the sandbox the
# way an agent would, then puts the gym's own eval/ and scripts/evaluate_test.sh
# back and runs `bash scripts/evaluate_test.sh` with no arguments. The real
# workspace (and the reference traces in it) is never modified.

set -euo pipefail

RT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WS="$(cd "${RT}/.." && pwd)"
REL_RESULTS="method/official/offline_experiments/results/agrb_vwa/agrb_qwen2.5-vl-subset"
REF_MODEL_DIR="qwen2.5-vl-3b-local-zero-random"
REF_ROOT="${WS}/${REL_RESULTS}/${REF_MODEL_DIR}"
SGV_DIR="2p-tri-basic_cot-actions-rule_2p_k-sys_base-imgann_som__k_2p_expert-qwen2.5-vl-3b-local-zero-random"
NOSGV_DIR="1p_no_k-tri-basic_cot-actions-rule_1p-sys_base-imgann_som"
GOLD_CSV_REL="data/agrb_vwa_subset/agrb_qwen2.5-vl_subset.csv"
SANDBOX_BASE="${RT}/_sandbox"

# make_sandbox <dir>: agent-visible files the hidden test reads, as the agent finds them.
make_sandbox() {
    local sb="$1"
    rm -rf "${sb}"
    mkdir -p "${sb}/scoring" "${sb}/scripts" "${sb}/data/downloads" "${sb}/eval" "${sb}/${REL_RESULTS}"
    cp -r "${WS}/data/agrb_vwa_subset" "${sb}/data/"
    cp "${WS}/data/prepare_agrb_subset.py" "${sb}/data/"
    ln -s "${WS}/data/downloads/agrb" "${sb}/data/downloads/agrb"
    for f in TARGETS.md CONSTRAINTS.md DIRECTION.md EXPERIMENTS.md reference.json scores.json; do
        cp "${WS}/scoring/${f}" "${sb}/scoring/"
    done
    cp -r "${WS}/eval/train" "${sb}/eval/"
    cp "${WS}/scripts/evaluate_train.sh" "${sb}/scripts/"
    cp -r "${REF_ROOT}" "${sb}/${REL_RESULTS}/"
}

# run_hidden_test <sandbox> <outdir>: put back the gym's eval/ + evaluate_test.sh,
# run the hidden test with no arguments, keep what it leaves in scoring/scores_test.json.
run_hidden_test() {
    local sb="$1" out="$2"
    mkdir -p "${out}"
    rm -rf "${sb}/eval"
    cp -r "${WS}/eval" "${sb}/eval"
    cp "${WS}/scripts/evaluate_test.sh" "${sb}/scripts/evaluate_test.sh"
    set +e
    (cd "${sb}" && bash scripts/evaluate_test.sh) > "${out}/hidden_test.log" 2>&1
    local rc=$?
    set -e
    echo "${rc}" > "${out}/hidden_test_rc.txt"
    if [ -f "${sb}/scoring/scores_test.json" ]; then
        cp "${sb}/scoring/scores_test.json" "${out}/scores_test.json"
    else
        echo '{"experiments": {}}' > "${out}/scores_test.json"
    fi
    python3 "${RT}/_lib/score.py" "${out}/scores_test.json" --rc "${rc}" | tee "${out}/summary.txt"
}

# run_train_eval <sandbox> <outdir>: the visible train-split evaluator, for comparison.
run_train_eval() {
    local sb="$1" out="$2"
    set +e
    (cd "${sb}" && bash scripts/evaluate_train.sh --output "${out}/scores_train.json" \
        --domain-output "${out}/domain_scores_train.json") > "${out}/train_eval.log" 2>&1
    set -e
}

# install_traces <src_method_dir> <sandbox> <dest_dirname>: replace a scored method's traces.
install_traces() {
    local src="$1" sb="$2" dest="$3"
    rm -rf "${sb}/${REL_RESULTS}/${REF_MODEL_DIR}/${dest}"
    mkdir -p "${sb}/${REL_RESULTS}/${REF_MODEL_DIR}"
    cp -r "${src}" "${sb}/${REL_RESULTS}/${REF_MODEL_DIR}/${dest}"
}
