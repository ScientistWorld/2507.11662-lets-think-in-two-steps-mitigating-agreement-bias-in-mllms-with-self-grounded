#!/bin/bash
# Run the official no-SGV baseline (`1p_no_k`) on the AGRB/VWA subset.

set -euo pipefail

WORKSPACE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OFFICIAL_ROOT="${WORKSPACE_ROOT}/method/official"
HF_CACHE_DIR="${WORKSPACE_ROOT}/data/downloads/hf_cache"

cd "${OFFICIAL_ROOT}"

export PYTHONPATH="${OFFICIAL_ROOT}${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="${HF_CACHE_DIR}"
export HUGGINGFACE_HUB_CACHE="${HF_CACHE_DIR}"
export TRANSFORMERS_CACHE="${HF_CACHE_DIR}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export TOKENIZERS_PARALLELISM=false

python3 "${WORKSPACE_ROOT}/data/prepare_agrb_subset.py"

python3 -m offline_experiments.config_run \
    --c "${OFFICIAL_ROOT}/offline_experiments/config/experiment_config/baseline_qwen_vl_subset.py" \
    --v
