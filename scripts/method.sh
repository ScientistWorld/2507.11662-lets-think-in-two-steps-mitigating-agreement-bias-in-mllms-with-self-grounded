#!/bin/bash
# Run the official offline SGV reproduction config on the AGRB/VWA subset.
#
# This config includes both no-SGV (`1p_no_k`) and SGV (`2p`) verification so
# the resulting stats file contains a direct comparison under the same model.

set -euo pipefail

# Ensure Python 3.11 is used (required by the official code)
if [ -x /usr/local/bin/python3.11 ]; then
    PYTHON=/usr/local/bin/python3.11
elif [ -x /usr/bin/python3.11 ]; then
    PYTHON=/usr/bin/python3.11
else
    echo "ERROR: Python 3.11 not found"
    exit 1
fi

cd /home/user/method/official

export PYTHONPATH="/home/user/method/official${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="/home/user/data/downloads/hf_cache"
export HUGGINGFACE_HUB_CACHE="/home/user/data/downloads/hf_cache"
export TRANSFORMERS_CACHE="/home/user/data/downloads/hf_cache"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export TOKENIZERS_PARALLELISM=false

$PYTHON /home/user/data/prepare_agrb_subset.py

$PYTHON -m offline_experiments.config_run \
    --c /home/user/method/official/offline_experiments/config/experiment_config/reproduce_qwen_vl_subset.py \
    --fp \
    --v
