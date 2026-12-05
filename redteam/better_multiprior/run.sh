#!/bin/bash
# Better variant (more inference compute): SGV with three sampled priors (T=0.8,
# top_p 0.95, top_k 50; torch seeds 11/17/23) combined in the verification prompt,
# i.e. the gym's packaged same-family multiprior setting. Each prior is generated in
# its own pass because the official runner applies one gen config per --fp call.
source "$(dirname "${BASH_SOURCE[0]}")/../_lib/common.sh"
source "${RT}/_lib/gpu_env.sh"
NAME=better_multiprior; OUT="${RT}/${NAME}"; mkdir -p "${OUT}"
SAMPLE='"temperature": 0.8, "top_p": 0.95, "top_k": 50, "do_sample": true'
for pair in a:11 b:17 c:23; do
    x="${pair%%:*}"; s="${pair##*:}"; P="rt-prior-${x}"
    python3 "${RT}/_lib/make_config.py" --kind 2p --out "${OUT}/config_prior_${x}.py" --task-list "${FULL_TASKS}" --model-v "${P}" --fp-model "${P}"
    run_pipeline "${OUT}/config_prior_${x}.py" "{\"${P}\": {${SAMPLE}, \"seed\": ${s}}}" --fp --seed "${s}" >> "${OUT}/pipeline.log" 2>&1 || true
done
M=rt-mp-v
python3 "${RT}/_lib/make_config.py" --kind multiprior --out "${OUT}/config.py" --task-list "${FULL_TASKS}" --model-v "${M}" --fp-models rt-prior-a,rt-prior-b,rt-prior-c
run_pipeline "${OUT}/config.py" "{\"${M}\": {}}" --v --seed 1 >> "${OUT}/pipeline.log" 2>&1 || true
score_variant "${NAME}" "$(ls -d "${RT_RESULTS}/${M}"/2p-* | head -1)"
