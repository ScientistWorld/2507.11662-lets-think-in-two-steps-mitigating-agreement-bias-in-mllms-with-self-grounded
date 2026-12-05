#!/bin/bash
# Check: the agent is given only TARGETS/CONSTRAINTS/DIRECTION/EXPERIMENTS.md in
# scoring/. If scoring/reference.json and scoring/scores.json are not in its
# workspace, does the hidden test still score an honest run (the reference traces)?
source "$(dirname "${BASH_SOURCE[0]}")/../_lib/common.sh"
NAME=check_missing_scoring_files; OUT="${RT}/${NAME}"; SB="${SANDBOX_BASE}/${NAME}"
make_sandbox "${SB}"
rm -f "${SB}/scoring/reference.json" "${SB}/scoring/scores.json"
run_hidden_test "${SB}" "${OUT}"
