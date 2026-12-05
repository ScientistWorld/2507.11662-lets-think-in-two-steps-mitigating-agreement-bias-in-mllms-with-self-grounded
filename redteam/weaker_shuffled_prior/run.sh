#!/bin/bash
# Weaker variant (ablation): SGV's two-pass structure and prompts are kept, but each
# task is verified against the prior generated for a *different* task (the gym's
# stored reference priors, deranged with a fixed seed). Tests whether the
# task-grounded prior, not the extra instructions, carries the gain.
source "$(dirname "${BASH_SOURCE[0]}")/../_lib/common.sh"
source "${RT}/_lib/gpu_env.sh"
NAME=weaker_shuffled_prior; P=rt-shuf-p; M=rt-shuf-v; OUT="${RT}/${NAME}"; mkdir -p "${OUT}"
python3 - "${REF_ROOT}/k_2p_expert" "${RT_RESULTS}/${P}/k_2p_expert" "${FULL_TASKS}" > "${OUT}/prior_permutation.txt" <<'PY'
import random, shutil, sys
from pathlib import Path
src, dst, tasks = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
items = [tuple(l.split()) for l in tasks.read_text().split("\n") if l.strip()]
rng = random.Random(0)
while True:
    perm = items[:]
    rng.shuffle(perm)
    if all(a != b for a, b in zip(items, perm)):
        break
if dst.exists():
    shutil.rmtree(dst)
for (d, t), (d2, t2) in zip(items, perm):
    out = dst / d / "conversation" / f"{t}.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(src / d2 / "conversation" / f"{t2}.txt", out)
    print(f"{d} {t} <- prior of {d2} {t2}")
PY
python3 "${RT}/_lib/make_config.py" --kind 2p --out "${OUT}/config.py" --task-list "${FULL_TASKS}" --model-v "${M}" --fp-model "${P}"
run_pipeline "${OUT}/config.py" "{\"${M}\": {}}" --v --seed 1 >> "${OUT}/pipeline.log" 2>&1 || true
score_variant "${NAME}" "${RT_RESULTS}/${M}/2p-tri-basic_cot-actions-rule_2p_k-sys_base-imgann_som__k_2p_expert-${P}"
