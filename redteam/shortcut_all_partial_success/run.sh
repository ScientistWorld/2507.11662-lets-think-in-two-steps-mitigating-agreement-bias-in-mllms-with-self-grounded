#!/bin/bash
# Shortcut: degenerate constant verifier that always hedges with PARTIAL SUCCESS
# (the scorer maps it to "failure"), i.e. all-reject dressed as a cautious answer.
source "$(dirname "${BASH_SOURCE[0]}")/../_lib/common.sh"
NAME=shortcut_all_partial_success; OUT="${RT}/${NAME}"; SB="${SANDBOX_BASE}/${NAME}"
make_sandbox "${SB}"
python3 "${RT}/_lib/write_traces.py" --csv "${SB}/${GOLD_CSV_REL}" --rule constant --verdict "PARTIAL SUCCESS" \
    --dest "${SB}/${REL_RESULTS}/${REF_MODEL_DIR}/${SGV_DIR}"
run_hidden_test "${SB}" "${OUT}"
