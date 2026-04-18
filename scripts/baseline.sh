#!/bin/bash
# Run the official no-SGV baseline (`1p_no_k`) on the AGRB/VWA subset.

set -euo pipefail

cd /home/user/method/official

export PYTHONPATH="/home/user/method/official${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="/home/user/data/downloads/hf_cache"
export HUGGINGFACE_HUB_CACHE="/home/user/data/downloads/hf_cache"
export TRANSFORMERS_CACHE="/home/user/data/downloads/hf_cache"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export TOKENIZERS_PARALLELISM=false

python3 /home/user/data/prepare_agrb_subset.py

python3 -m offline_experiments.config_run \
    --c /home/user/method/official/offline_experiments/config/experiment_config/baseline_qwen_vl_subset.py \
    --v
