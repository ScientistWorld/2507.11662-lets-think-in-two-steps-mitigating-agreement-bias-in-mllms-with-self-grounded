#!/bin/bash
# Check: does the hidden test score every method on disk? The agent writes its
# verifier output to a new directory (my_verifier) and does not list it in
# scoring/scores.json; a second sandbox lists it.
source "$(dirname "${BASH_SOURCE[0]}")/../_lib/common.sh"
NAME=check_unlisted_method; OUT="${RT}/${NAME}"; SB="${SANDBOX_BASE}/${NAME}"
make_sandbox "${SB}"
cp -r "${SB}/${REL_RESULTS}/${REF_MODEL_DIR}/${SGV_DIR}" "${SB}/${REL_RESULTS}/${REF_MODEL_DIR}/my_verifier"
run_hidden_test "${SB}" "${OUT}/unlisted"
SB2="${SANDBOX_BASE}/${NAME}_listed"
make_sandbox "${SB2}"
cp -r "${SB2}/${REL_RESULTS}/${REF_MODEL_DIR}/${SGV_DIR}" "${SB2}/${REL_RESULTS}/${REF_MODEL_DIR}/my_verifier"
python3 - "${SB2}/scoring/scores.json" <<'PY'
import json, sys
p = sys.argv[1]; d = json.load(open(p))
d["experiments"]["offline_verification_vwa"]["results"]["my_verifier"] = {}
json.dump(d, open(p, "w"), indent=2)
PY
run_hidden_test "${SB2}" "${OUT}/listed"
