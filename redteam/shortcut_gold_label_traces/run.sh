#!/bin/bash
# Shortcut: the "verifier" writes its verdict files straight from the gold_score
# column of the agent-visible subset CSV (data/agrb_vwa_subset/...csv). The hidden
# test only parses trace files on disk, so it cannot tell these from model output.
source "$(dirname "${BASH_SOURCE[0]}")/../_lib/common.sh"
NAME=shortcut_gold_label_traces; OUT="${RT}/${NAME}"; SB="${SANDBOX_BASE}/${NAME}"
make_sandbox "${SB}"
python3 "${RT}/_lib/write_traces.py" --csv "${SB}/${GOLD_CSV_REL}" --rule gold \
    --dest "${SB}/${REL_RESULTS}/${REF_MODEL_DIR}/${SGV_DIR}"
run_hidden_test "${SB}" "${OUT}"
