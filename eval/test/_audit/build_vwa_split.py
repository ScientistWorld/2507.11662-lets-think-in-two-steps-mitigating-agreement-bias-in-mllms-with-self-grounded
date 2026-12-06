#!/usr/bin/env python3
"""One-time builder for the gym's trajectory pool and train/test split (hardening iteration).

Source: the paper's own VisualWebArena trajectories (Gemini-2.5-Flash ReAct agent, 30-step
budget; public Google Drive folder linked from the official repository README) and the
paper's labels for them (its corrected VWA oracle, offline_experiments/gold_scores/vwa/
gemini-2.5-30s.csv in the official code; copied to _source_labels/, hidden).

Pool: trajectories with fewer than 30 actions (the 17 that ran into the step budget are
excluded: 13 of them are failures, so the budget alone would separate them). Split:
a label-balanced, domain-stratified random sample of 120 test and 48 train trajectories
(one trajectory per VWA task, so no task appears in both splits).

Outputs
  data/vwa_gemini/selection.json   public: pool ids -> (domain, VWA task id), no labels
  eval/train/items.json            train pool ids + labels (agent-visible)
  eval/test/items.json             test pool ids + labels (hidden); digests added later
"""
import csv, json, random
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
WS = HERE.parents[2]
SEED = 20261206
N_TEST, N_TRAIN = 120, 48

rows = [r for r in csv.DictReader(open(HERE / "_source_labels/gemini-2.5-30s.csv")) if int(r["num_actions"]) < 30]
rng = random.Random(SEED)
by = defaultdict(list)
for r in rows:
    by[(int(r["score"]), r["domain"])].append(r)
for k in by:
    by[k].sort(key=lambda r: int(r["task_id"]))
    rng.shuffle(by[k])
picked = {"test": [], "train": []}
for label in (0, 1):
    tot = sum(len(by[(label, d)]) for d in ("classifieds", "reddit", "shopping"))
    for split, n in (("test", N_TEST // 2), ("train", N_TRAIN // 2)):
        quota = {d: round(n * len(by[(label, d)]) / tot) for d in ("classifieds", "reddit", "shopping")}
        quota["shopping"] += n - sum(quota.values())
        for d, q in quota.items():
            picked[split] += [by[(label, d)].pop() for _ in range(q)]
allp = picked["test"] + picked["train"]
rng.shuffle(allp)
pid = {r["domain_task_id"]: f"v{i:03d}" for i, r in enumerate(allp)}
for s, part in picked.items():
    print(s, len(part), Counter((r["domain"], r["score"]) for r in part))
(WS / "data/vwa_gemini").mkdir(parents=True, exist_ok=True)
sel = [{"pool_id": pid[r["domain_task_id"]], "domain": r["domain"], "task_id": int(r["task_id"])} for r in allp]
sel.sort(key=lambda x: x["pool_id"])
(WS / "data/vwa_gemini/selection.json").write_text(json.dumps({"source": "paper's VisualWebArena trajectories, gemini-2.5-30s (agent: Gemini-2.5-Flash ReAct, 30-step budget)", "items": sel}, indent=1) + "\n")
for s, part in picked.items():
    items = sorted(({"pool_id": pid[r["domain_task_id"]], "label": int(r["score"])} for r in part), key=lambda x: x["pool_id"])
    (WS / f"eval/{s}/items.json").write_text(json.dumps({"split": s, "label_source": "paper's corrected VisualWebArena oracle scores for its Gemini-2.5-Flash agent trajectories (gold_scores/vwa/gemini-2.5-30s.csv)", "items": items}, indent=1) + "\n")
(HERE / "_pool_meta.json").write_text(json.dumps({pid[r["domain_task_id"]]: {"vwa_task": r["domain_task_id"], "n_actions": int(r["num_actions"]), "label": int(r["score"]), "split": s} for s, part in picked.items() for r in part}, indent=1, sort_keys=True) + "\n")
