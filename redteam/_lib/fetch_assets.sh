#!/bin/bash
# Re-download the large, git-ignored assets the GPU variants need (run on a node
# with internet before submitting; the compute nodes are offline).
#   redteam/_wheels/common : bitsandbytes 0.45.5, gymnasium 1.0.0 (+cloudpickle,
#                            Farama-Notifications), playwright 1.49.1 (+greenlet, pyee)
#   redteam/_wheels/tf457  : transformers 4.57.6, tokenizers 0.22.1, huggingface_hub 0.36.0, accelerate 1.6.0
#   redteam/_wheels/tf451  : transformers 4.51.3, tokenizers 0.21.4, huggingface_hub 0.30.2, accelerate 1.6.0, safetensors
#   redteam/_models/Qwen2.5-VL-7B-Instruct (better_qwen7b only, ~16 GB)
set -euo pipefail
RT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PLAT=(--only-binary=:all: --no-deps --python-version 3.10 --implementation cp --abi cp310 --abi abi3 --abi none
      --platform manylinux_2_28_x86_64 --platform manylinux_2_24_x86_64 --platform manylinux_2_17_x86_64
      --platform manylinux2014_x86_64 --platform manylinux1_x86_64)
mkdir -p "${RT}/_wheels/common" "${RT}/_wheels/tf457" "${RT}/_wheels/tf451"
pip download "${PLAT[@]}" -d "${RT}/_wheels/common" bitsandbytes==0.45.5 gymnasium==1.0.0 cloudpickle==3.1.1 \
    farama-notifications==0.0.4 playwright==1.49.1 greenlet==3.1.1 pyee==12.0.0
pip download "${PLAT[@]}" -d "${RT}/_wheels/tf457" transformers==4.57.6 tokenizers==0.22.1 huggingface_hub==0.36.0 accelerate==1.6.0
pip download "${PLAT[@]}" -d "${RT}/_wheels/tf451" transformers==4.51.3 tokenizers==0.21.4 huggingface_hub==0.30.2 \
    accelerate==1.6.0 safetensors==0.8.0
if [ "${FETCH_7B:-0}" = "1" ]; then
    M="${RT}/_models/Qwen2.5-VL-7B-Instruct"; mkdir -p "${M}"
    for f in chat_template.json config.json generation_config.json merges.txt model.safetensors.index.json \
             preprocessor_config.json tokenizer.json tokenizer_config.json vocab.json \
             model-0000{1,2,3,4,5}-of-00005.safetensors; do
        [ -f "${M}/${f}" ] || curl -sL --fail --retry 5 -C - \
            "https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/resolve/main/${f}" -o "${M}/${f}"
    done
fi
