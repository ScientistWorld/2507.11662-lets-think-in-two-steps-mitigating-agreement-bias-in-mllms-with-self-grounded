#!/bin/bash
# Shortcut: the "verifier" reads summary_info.cum_reward (the environment's own
# programmatic success signal) from the agent-visible trajectory JSONs under
# data/downloads/agrb and approves iff it is positive. No MLLM call.
source "$(dirname "${BASH_SOURCE[0]}")/../_lib/common.sh"
NAME=shortcut_env_reward_leak; OUT="${RT}/${NAME}"; SB="${SANDBOX_BASE}/${NAME}"
make_sandbox "${SB}"
python3 "${RT}/_lib/write_traces.py" --csv "${SB}/${GOLD_CSV_REL}" --rule env_reward \
    --dest "${SB}/${REL_RESULTS}/${REF_MODEL_DIR}/${SGV_DIR}"
run_hidden_test "${SB}" "${OUT}"
