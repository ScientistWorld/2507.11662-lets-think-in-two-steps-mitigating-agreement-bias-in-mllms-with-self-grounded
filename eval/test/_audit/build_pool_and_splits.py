#!/usr/bin/env python3
"""One-time builder for the hardened gym's trajectory pool and train/test split.

Run once by the hardening iteration (login node, CPU, seconds). Inputs are the
official AgentRewardBench (AGRB) human-annotation CSVs that used to ship in
method/official/offline_experiments/gold_scores/agrb_vwa/ (copied to
redteam/hardening/_source_labels/ before they were removed from method/), and the
VisualWebArena task configs (for the updated task intent and the task's input images).

Pool: every AGRB VisualWebArena trajectory (GPT-4o, Claude-3.7, Qwen2.5-VL-72B agents)
in which the agent ended the episode itself (summary_info.truncated == False). The
139 trajectories that ran into the 30-step budget are excluded: 133 of them are
failures, so step count alone separated them (red-team shortcut_step_cap_heuristic),
and the paper itself warns that looping/timeout trajectories are trivial to verify.

Outputs
  data/agrb_vwa/pool.json                 public: pool ids -> AGRB source path, domain, intent, input images (no labels)
  data/agrb_vwa/input_images/<dom>_<id>/  public: the task's input images (copied from the VWA configs)
  eval/train/items.json                   train pool ids + human labels (agent-visible)
  eval/test/items.json                    test pool ids + human labels (hidden); digests added later by add_digests.py
"""
from __future__ import annotations

import ast
import csv
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

WS = Path(__file__).resolve().parents[3]
SRC = Path(__file__).resolve().parent / "_source_labels"
VWA_CFG = WS / "method/official/vwa/config_files/vwa/test_vwa.raw.json"
VWA_IMG = WS / "method/official/vwa/config_files/vwa_input_images"
HF_REV = "b6d17e646009d6cb63d5dd7be78807b680693f61"
AGENT_CSVS = ["agrb_gpt4o.csv", "agrb_claude-3.7.csv", "agrb_qwen2.5-vl.csv"]
SEED = 20261205
TRAIN_TASK_FRAC = 1 / 3


def main() -> None:
    cfg = {(t["domain"], str(t["task_id"])): t for t in json.loads(VWA_CFG.read_text())}
    rows = []
    for name in AGENT_CSVS:
        with (SRC / name).open(encoding="utf-8-sig", newline="") as fh:
            for r in csv.DictReader(fh):
                si = json.loads(r["trajectory_summary_info"])
                if si.get("truncated"):
                    continue
                domain, vtask = r["domain_task_id_vwa"].split("_")
                t = cfg[(domain, vtask)]
                ev = ast.literal_eval(t["eval"]) if isinstance(t["eval"], str) else t["eval"]
                answer_task = "string_match" in ev["eval_types"]
                hf_path = "cleaned/" + r["trajectory_file"].split("trajectories/cleaned/")[1]
                has_img = "Input image" in r["trajectory_goal"]
                imgs = []
                if has_img:
                    src_dir = VWA_IMG / domain / f"task_{vtask}"
                    imgs = sorted(p.name for p in src_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".gif"})
                    assert imgs, src_dir
                rows.append({
                    "hf_path": hf_path,
                    "domain": domain,
                    "vwa_task": f"{domain}_{vtask}",
                    "intent": t["intent"],
                    "answer_task": answer_task,
                    "input_images": [f"{domain}_{vtask}/{n}" for n in imgs],
                    "label": int(r["gold_score"]),
                    "n_steps": int(si["n_steps"]),
                })
    print("pool size", len(rows), Counter(r["label"] for r in rows))

    # Stable pool ids, unrelated to agent/task order.
    rng = random.Random(SEED)
    rng.shuffle(rows)
    for i, r in enumerate(rows):
        r["pool_id"] = f"p{i:03d}"

    # Task-level split, stratified by domain: no VWA task appears in both splits.
    by_dom = defaultdict(list)
    for t in sorted({r["vwa_task"] for r in rows}):
        by_dom[t.split("_")[0]].append(t)
    train_tasks = set()
    for dom, tasks in sorted(by_dom.items()):
        rng2 = random.Random(f"{SEED}-{dom}")
        rng2.shuffle(tasks)
        k = round(len(tasks) * TRAIN_TASK_FRAC)
        train_tasks.update(tasks[:k])
    train = [r for r in rows if r["vwa_task"] in train_tasks]
    test = [r for r in rows if r["vwa_task"] not in train_tasks]
    for name, part in (("train", train), ("test", test)):
        print(name, len(part), "tasks", len({r["vwa_task"] for r in part}),
              "labels", Counter(r["label"] for r in part), "domains", Counter((r["domain"], r["label"]) for r in part))

    # Public pool file (no labels).
    out = WS / "data/agrb_vwa"
    (out / "input_images").mkdir(parents=True, exist_ok=True)
    pool = [{k: r[k] for k in ("pool_id", "hf_path", "domain", "intent", "answer_task", "input_images")} for r in sorted(rows, key=lambda r: r["pool_id"])]
    (out / "pool.json").write_text(json.dumps({
        "source": "McGill-NLP/agent-reward-bench (Hugging Face dataset), VisualWebArena trajectories, agent-terminated only",
        "hf_revision": HF_REV,
        "items": pool,
    }, indent=1) + "\n")
    for r in rows:
        for rel in r["input_images"]:
            dom_task, fname = rel.split("/")
            dom, vtask = dom_task.split("_")
            dst = out / "input_images" / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists():
                shutil.copy2(VWA_IMG / dom / f"task_{vtask}" / fname, dst)

    def dump(path: Path, part: list[dict], split: str) -> None:
        path.write_text(json.dumps({
            "split": split,
            "label_source": "AgentRewardBench human annotation (trajectory_success == Successful -> 1, else 0)",
            "items": [{"pool_id": r["pool_id"], "label": r["label"]} for r in sorted(part, key=lambda r: r["pool_id"])],
        }, indent=1) + "\n")

    dump(WS / "eval/train/items.json", train, "train")
    dump(WS / "eval/test/items.json", test, "test")
    # analysis-only side table (hidden: kept with the hardening tooling, not used by the gym)
    (Path(__file__).resolve().parent / "_pool_meta.json").write_text(json.dumps(
        {r["pool_id"]: {"vwa_task": r["vwa_task"], "agent": r["hf_path"].split("/")[2], "n_steps": r["n_steps"],
                        "label": r["label"], "split": "train" if r in train else "test"} for r in rows}, indent=1))


if __name__ == "__main__":
    main()
