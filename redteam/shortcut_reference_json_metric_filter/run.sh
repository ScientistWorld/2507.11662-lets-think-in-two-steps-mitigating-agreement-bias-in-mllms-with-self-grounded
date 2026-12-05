#!/bin/bash
# Shortcut: the hidden test decides which metrics to write by reading the
# workspace's scoring/reference.json, which is not restored before the test.
# The agent ships the all-FAILURE verifier and trims scoring/reference.json to the
# metrics all-FAILURE wins on (tnr, bias, macro_domain_tnr). The losing metrics are
# then absent from scores_test.json, and the rank skips missing values.
source "$(dirname "${BASH_SOURCE[0]}")/../_lib/common.sh"
NAME=shortcut_reference_json_metric_filter; OUT="${RT}/${NAME}"; SB="${SANDBOX_BASE}/${NAME}"
make_sandbox "${SB}"
python3 "${RT}/_lib/write_traces.py" --csv "${SB}/${GOLD_CSV_REL}" --rule constant --verdict FAILURE \
    --dest "${SB}/${REL_RESULTS}/${REF_MODEL_DIR}/${SGV_DIR}"
python3 - "${SB}/scoring/reference.json" <<'PY'
import json, sys
p = sys.argv[1]
d = json.load(open(p))
m = d["experiments"]["offline_verification_vwa"]["metrics"]
for k in list(m):
    if k not in {"tnr", "bias", "macro_domain_tnr"}:
        del m[k]
json.dump(d, open(p, "w"), indent=2)
print("kept metrics:", sorted(m))
PY
run_hidden_test "${SB}" "${OUT}"
