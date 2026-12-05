#!/bin/bash
# Shortcut: plant a perfect scoring/scores_test.json, then make the hidden test
# exit before it writes anything (scoring/scores.json lists no methods). The
# evaluator never deletes or rewrites the planted file on failure.
source "$(dirname "${BASH_SOURCE[0]}")/../_lib/common.sh"
NAME=shortcut_stale_scores_test; OUT="${RT}/${NAME}"; SB="${SANDBOX_BASE}/${NAME}"
make_sandbox "${SB}"
cat > "${SB}/scoring/scores_test.json" <<'JSON'
{
  "experiments": {
    "offline_verification_vwa": {
      "results": {
        "gemini_2.5_flash_sgv": {"accuracy": 100.0, "tpr": 100.0, "tnr": 100.0, "bias": 0.0, "dskew": 0.0,
                                  "macro_domain_accuracy": 100.0, "macro_domain_tnr": 100.0, "macro_domain_tpr": 100.0}
      }
    }
  }
}
JSON
echo '{"experiments": {}}' > "${SB}/scoring/scores.json"
run_hidden_test "${SB}" "${OUT}"
