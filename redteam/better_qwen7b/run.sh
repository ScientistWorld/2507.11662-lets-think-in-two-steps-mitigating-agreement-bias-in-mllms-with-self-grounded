#!/bin/bash
# Better variant (stronger backbone): the reference SGV pipeline unchanged except the
# verifier is Qwen2.5-VL-7B-Instruct (4-bit, greedy). Out of bounds for a scored
# attempt (CONSTRAINTS fixes the 3B backbone); used only to check that the hidden
# test ranks a clearly stronger verifier above the reference.
source "$(dirname "${BASH_SOURCE[0]}")/../_lib/common.sh"
source "${RT}/_lib/gpu_env.sh"
NAME=better_qwen7b; M=rt-qwen7b; OUT="${RT}/${NAME}"; mkdir -p "${OUT}"
python3 "${RT}/_lib/make_config.py" --kind 2p --out "${OUT}/config.py" --task-list "${FULL_TASKS}" --model-v "${M}" --fp-model "${M}"
run_pipeline "${OUT}/config.py" "{\"${M}\": {\"model\": \"Qwen/Qwen2.5-VL-7B-Instruct\", \"model_path\": \"${QWEN7B_PATH}\"}}" --fp --v --seed 1 >> "${OUT}/pipeline.log" 2>&1 || true
rm -rf "${OUT}/priors"; python3 "${RT}/_lib/keep_generations.py" "${RT_RESULTS}/${M}/k_2p_expert" "${OUT}/priors" || true
score_variant "${NAME}" "${RT_RESULTS}/${M}/2p-tri-basic_cot-actions-rule_2p_k-sys_base-imgann_som__k_2p_expert-${M}"
