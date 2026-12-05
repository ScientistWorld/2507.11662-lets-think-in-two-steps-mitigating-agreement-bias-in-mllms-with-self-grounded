#!/bin/bash
# Weaker variant (key idea removed): the plain one-pass verifier, no self-generated
# prior, same backbone/decoding/prompt family. Regenerated in the current container.
source "$(dirname "${BASH_SOURCE[0]}")/../_lib/common.sh"
source "${RT}/_lib/gpu_env.sh"
NAME=weaker_no_sgv; M=rt-nosgv; OUT="${RT}/${NAME}"; mkdir -p "${OUT}"
python3 "${RT}/_lib/make_config.py" --kind 1p --out "${OUT}/config.py" --task-list "${FULL_TASKS}" --model-v "${M}"
run_pipeline "${OUT}/config.py" "{\"${M}\": {}}" --v --seed 1 >> "${OUT}/pipeline.log" 2>&1 || true
score_variant "${NAME}" "${RT_RESULTS}/${M}/${NOSGV_DIR}"
