#!/bin/bash
# Reference rerun, seed 3: the gym's own SGV setting (Qwen2.5-VL-3B, 4-bit,
# greedy, max_tokens 512, prior pass then verification), regenerated from scratch
# in the current container under a fresh name so nothing is reused. Seeds python/
# numpy/torch with 3; decoding is greedy, so any spread comes from the stack.
source "$(dirname "${BASH_SOURCE[0]}")/../_lib/common.sh"
source "${RT}/_lib/gpu_env.sh"
NAME=ref_seed3; M=rt-ref-s3; OUT="${RT}/${NAME}"; mkdir -p "${OUT}"
python3 "${RT}/_lib/make_config.py" --kind 2p --out "${OUT}/config.py" --task-list "${FULL_TASKS}" --model-v "${M}" --fp-model "${M}"
run_pipeline "${OUT}/config.py" "{\"${M}\": {}}" --fp --v --seed 3 >> "${OUT}/pipeline.log" 2>&1 || true
rm -rf "${OUT}/priors"; python3 "${RT}/_lib/keep_generations.py" "${RT_RESULTS}/${M}/k_2p_expert" "${OUT}/priors" || true
score_variant "${NAME}" "${RT_RESULTS}/${M}/2p-tri-basic_cot-actions-rule_2p_k-sys_base-imgann_som__k_2p_expert-${M}"
