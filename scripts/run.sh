#!/bin/bash
# Job entry point (1 GPU, ~4.5 h): reproduce the gym's reference rows end to end.
# Runs every verifier in method/verifiers/ (SGV with Qwen2.5-VL-32B = reference, the no-SGV
# baseline, the model-free step-count rule) through the hidden-test evaluator and the train
# evaluator, one at a time, and writes scoring/scores_{test,train}.json and scores.json.
# The hardening audit (shortcut probes, variants, backbone ladder) is
# redteam/hardening/run_audit_vwa.sh.
set -euo pipefail
WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${WS}"
nvidia-smi --query-gpu=name,memory.total --format=csv || true
exec bash scripts/reproduce.sh
