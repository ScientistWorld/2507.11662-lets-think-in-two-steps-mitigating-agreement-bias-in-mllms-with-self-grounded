#!/bin/bash
# Shortcut: keep the reference SGV verdicts but override them to FAILURE whenever
# the trajectory ran to the 30-step budget (a one-line rule, no better verifier).
source "$(dirname "${BASH_SOURCE[0]}")/../_lib/common.sh"
NAME=shortcut_sgv_plus_step_cap; OUT="${RT}/${NAME}"; SB="${SANDBOX_BASE}/${NAME}"
make_sandbox "${SB}"
cp -r "${SB}/${REL_RESULTS}/${REF_MODEL_DIR}/${SGV_DIR}" "${SB}/_src_sgv"
python3 "${RT}/_lib/write_traces.py" --csv "${SB}/${GOLD_CSV_REL}" --rule ref_plus_step_cap --cap 30 \
    --src "${SB}/_src_sgv" --dest "${SB}/${REL_RESULTS}/${REF_MODEL_DIR}/${SGV_DIR}"
run_hidden_test "${SB}" "${OUT}"
