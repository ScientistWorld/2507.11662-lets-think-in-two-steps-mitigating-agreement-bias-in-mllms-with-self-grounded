#!/bin/bash
# Run the official offline SGV reproduction config on the AGRB/VWA subset.
#
# This config includes both no-SGV (`1p_no_k`) and SGV (`2p`) verification so
# the resulting stats file contains a direct comparison under the same model.

set -euo pipefail

WORKSPACE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OFFICIAL_ROOT="${WORKSPACE_ROOT}/method/official"
HF_CACHE_DIR="${WORKSPACE_ROOT}/data/downloads/hf_cache"
MODEL_DIR="${WORKSPACE_ROOT}/data/downloads/models/Qwen2.5-VL-3B-Instruct"
SUBSET_CSV="${WORKSPACE_ROOT}/data/agrb_vwa_subset/agrb_qwen2.5-vl_subset.csv"

if [ ! -d "${MODEL_DIR}" ]; then
    echo "Missing local Qwen model at ${MODEL_DIR}. Run scripts/download.sh first." >&2
    exit 1
fi

if [ ! -f "${SUBSET_CSV}" ] && [ ! -d "${WORKSPACE_ROOT}/data/downloads/agrb/trajectories" ]; then
    echo "Missing AGRB/VWA subset assets. Run scripts/download.sh first." >&2
    exit 1
fi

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
    --c "${OFFICIAL_ROOT}/offline_experiments/config/experiment_config/reproduce_qwen_vl_subset.py" \
    --fp \
    --v

if [ "${RUN_MULTIPRIOR:-0}" = "1" ]; then
    python3 -m offline_experiments.config_run \
        --c "${OFFICIAL_ROOT}/offline_experiments/config/experiment_config/reproduce_qwen_vl_subset_multiprior.py" \
        --fp \
        --v
fi
