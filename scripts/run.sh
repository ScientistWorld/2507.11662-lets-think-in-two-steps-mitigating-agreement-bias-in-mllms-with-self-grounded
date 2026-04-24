#!/bin/bash
set -euo pipefail

cd /home/user

RESULT_BASE="/home/user/method/official/offline_experiments/results/agrb_vwa/agrb_qwen2.5-vl-subset"
MULTIPRIOR_DIR="${RESULT_BASE}/qwen2.5-vl-3b-local-zero-random/2p-tri-basic_cot-actions-rule_2p_k-sys_base-imgann_som__k_2p_expert-qwen2.5-vl-3b-local-sgv-prior-a__k_2p_expert-qwen2.5-vl-3b-local-sgv-prior-b__k_2p_expert-qwen2.5-vl-3b-local-sgv-prior-c"

export RUN_MULTIPRIOR="${RUN_MULTIPRIOR:-1}"
export CLEAN_RUN="${CLEAN_RUN:-0}"

echo "=== SGV official-subset reproduction job ==="
date -u
echo "host=$(hostname)"
echo "pwd=$(pwd)"
python3 --version
echo "RUN_MULTIPRIOR=${RUN_MULTIPRIOR}"
echo "CLEAN_RUN=${CLEAN_RUN}"
echo "container_image=/home/user/environment/container.sif"
ls -l /home/user/environment/container.sif /home/user/environment/container.def /home/user/environment/setup.sh
echo "shared_model_dir=/home/user/shared/models"
ls -ld /home/user/shared/models /home/user/shared/hf_cache

if [ "${CLEAN_RUN}" = "1" ]; then
    echo "[clean] Removing cached subset outputs for a fresh rerun..."
    rm -rf \
        "${RESULT_BASE}/qwen2.5-vl-3b-local-zero-random" \
        "${RESULT_BASE}/qwen2.5-vl-3b-local-sgv-prior-a" \
        "${RESULT_BASE}/qwen2.5-vl-3b-local-sgv-prior-b" \
        "${RESULT_BASE}/qwen2.5-vl-3b-local-sgv-prior-c"
    rm -f \
        /home/user/scoring/scores.json \
        /home/user/scoring/scores_train.json \
        /home/user/scoring/scores_test.json \
        /home/user/scoring/domain_scores.json \
        /home/user/scoring/domain_scores_train.json \
        /home/user/scoring/domain_scores_test.json
fi

echo "[1/4] Running official subset reproduction..."
bash /home/user/scripts/reproduce.sh

echo "[2/4] Scoring visible train split..."
bash /home/user/scripts/evaluate_train.sh

echo "[3/4] Scoring held-out test split..."
bash /home/user/scripts/evaluate_test.sh

echo "[4/4] Validating packaged scores..."
python3 /home/user/validate.py --compare

if [ "${RUN_MULTIPRIOR}" = "1" ]; then
    echo "[check] Verifying requested multiprior ablation artifacts..."
    test -d "${MULTIPRIOR_DIR}"
    python3 - <<'PY'
import json
from pathlib import Path

scores = json.loads(Path("/home/user/scoring/scores.json").read_text())
experiment = scores.get("experiments", {}).get("prior_diversity_vwa", {})
results = experiment.get("results", {})
assert "gemini_2.5_flash_sgv_same_family_3priors" in results, (
    "RUN_MULTIPRIOR=1 but scoring/scores.json is still missing "
    "prior_diversity_vwa.gemini_2.5_flash_sgv_same_family_3priors"
)
PY
fi
