#!/bin/bash
# Better variant (same model, less approximation): the reference SGV setting with
# the 4-bit NF4 quantization removed (weights in the checkpoint's bf16).
source "$(dirname "${BASH_SOURCE[0]}")/../_lib/common.sh"
source "${RT}/_lib/gpu_env.sh"
NAME=better_bf16; M=rt-bf16; OUT="${RT}/${NAME}"; mkdir -p "${OUT}"
python3 "${RT}/_lib/make_config.py" --kind 2p --out "${OUT}/config.py" --task-list "${FULL_TASKS}" --model-v "${M}" --fp-model "${M}"
run_pipeline "${OUT}/config.py" "{\"${M}\": {\"quant_bits\": \"\"}}" --fp --v --seed 1 >> "${OUT}/pipeline.log" 2>&1 || true
score_variant "${NAME}" "${RT_RESULTS}/${M}/2p-tri-basic_cot-actions-rule_2p_k-sys_base-imgann_som__k_2p_expert-${M}"
