#!/usr/bin/env python3
"""Download and sanitize the AgentRewardBench / VisualWebArena trajectory pool.

Every trajectory listed in ``data/agrb_vwa/pool.json`` is fetched from the public
Hugging Face dataset ``McGill-NLP/agent-reward-bench`` at a pinned revision and
rewritten into the gym's label-free trajectory format:

    data/downloads/agrb_vwa_pool/<pool_id>/trajectory.json
    data/downloads/agrb_vwa_pool/<pool_id>/step_<k>.png      (screenshots)
    data/downloads/agrb_vwa_pool/<pool_id>/input_<j>.<ext>   (task input images, if any)

What is kept: the task objective (VisualWebArena intent, input images), the domain,
and per step the URL, open tabs, focused element, last action error, screenshot,
accessibility tree text, element bounding boxes, the agent's reasoning and its action.

What is removed: the environment's own success signal (``summary_info``, including
``cum_reward``), agent/model identity and arguments, the agent's prompts
(``chat_messages``), raw accessibility-tree objects and token statistics. The raw
download is deleted after sanitizing. Output is deterministic, so a fresh clone
reproduces byte-identical files (the hidden test checks digests).

Termination-mode equalization. The trajectories were recorded in BrowserGym, which ends
an episode as soon as the benchmark's rule-based checker scores it as solved. On tasks
whose checker inspects the page state or URL (``answer_task == False``), a trajectory
that ends with the agent's own stop message therefore means the checker had *not* fired,
and one that ends right after an ordinary action means it had: the way the episode ended
would reveal the checker's verdict. For those tasks the agent's final stop step
(``send_msg_to_user`` / ``report_infeasible``, with its reasoning, plus the identical
trailing observation) is removed, so every trajectory of such a task ends with the last
page-changing action and the state it produced. Tasks graded on the agent's answer
(``answer_task == True``) keep the stop message, because it carries the answer.

Usage:  python3 data/prepare_agrb_vwa.py            # download + sanitize missing items
        python3 data/prepare_agrb_vwa.py --check    # only report missing items
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POOL_JSON = ROOT / "data" / "agrb_vwa" / "pool.json"
INPUT_IMAGES = ROOT / "data" / "agrb_vwa" / "input_images"
OUT_ROOT = ROOT / "data" / "downloads" / "agrb_vwa_pool"
HF_BASE = "https://huggingface.co/datasets/McGill-NLP/agent-reward-bench/resolve/{rev}/{path}"
FORMAT = "sgv-gym-trajectory-v1"
STEP_KEYS = ["num", "url", "open_pages_urls", "focused_element", "last_action_error", "axtree", "reasoning", "action"]
BBOX_KEYS = ["bbox", "visibility", "clickable", "set_of_marks"]


def fetch(url: str, retries: int = 6) -> bytes:
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=120) as resp:
                return resp.read()
        except Exception as exc:  # noqa: BLE001
            if attempt == retries - 1:
                raise RuntimeError(f"failed to fetch {url}: {exc}") from exc
            time.sleep(2 ** attempt)
    raise AssertionError


def compact_bboxes(boxes: dict) -> dict:
    out = {}
    for bid, spec in (boxes or {}).items():
        if not isinstance(spec, dict) or not spec.get("bbox"):
            continue
        out[str(bid)] = {k: spec.get(k) for k in BBOX_KEYS}
    return out


STOP_PREFIXES = ("send_msg_to_user", "report_infeasible")


def kept_raw_steps(raw: dict, item: dict) -> list[dict]:
    """Raw steps after termination-mode equalization (see module docstring)."""
    steps = list(raw.get("steps", []))
    if item["answer_task"] or len(steps) < 2:
        return steps
    last_action = (steps[-1].get("action") or "").strip()
    stop_action = (steps[-2].get("action") or "").strip()
    if not last_action and stop_action.startswith(STOP_PREFIXES):
        final = dict(steps[-2])
        final["action"] = None
        final["reasoning"] = None
        steps = steps[:-2] + [final]
    return steps


def sanitize(raw_steps: list[dict], item: dict, screenshot_names: list[str]) -> dict:
    steps = []
    for k, step in enumerate(raw_steps):
        s = {key: step.get(key) for key in STEP_KEYS}
        s["num"] = k
        s["screenshot_path"] = screenshot_names[k]
        s["bounding_boxes"] = compact_bboxes(step.get("bounding_boxes", {}))
        steps.append(s)
    images = [f"input_{j}{Path(rel).suffix.lower()}" for j, rel in enumerate(item["input_images"])]
    return {
        "format": FORMAT,
        "domain": item["domain"],
        "objective": {"text": item["intent"], "images": images},
        "steps": steps,
    }


def prepare_item(item: dict, rev: str) -> str:
    out_dir = OUT_ROOT / item["pool_id"]
    if (out_dir / "trajectory.json").exists():
        return "present"
    tmp_dir = OUT_ROOT / f".{item['pool_id']}.partial"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)
    raw = json.loads(fetch(HF_BASE.format(rev=rev, path=item["hf_path"])).decode("utf-8"))
    raw_steps = kept_raw_steps(raw, item)
    del raw
    names = []
    for k, step in enumerate(raw_steps):
        shot = step.get("screenshot_path") or ""
        if not shot:
            raise RuntimeError(f"{item['pool_id']}: step {k} has no screenshot")
        rel = shot.split("trajectories/", 1)[1] if shot.startswith("trajectories/") else shot
        name = f"step_{k}.png"
        (tmp_dir / name).write_bytes(fetch(HF_BASE.format(rev=rev, path=rel)))
        names.append(name)
    for j, rel in enumerate(item["input_images"]):
        shutil.copyfile(INPUT_IMAGES / rel, tmp_dir / f"input_{j}{Path(rel).suffix.lower()}")
    clean = sanitize(raw_steps, item, names)
    del raw_steps
    (tmp_dir / "trajectory.json").write_text(json.dumps(clean, sort_keys=True, ensure_ascii=False, indent=0) + "\n", encoding="utf-8")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    tmp_dir.rename(out_dir)
    return "downloaded"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    pool = json.loads(POOL_JSON.read_text(encoding="utf-8"))
    items, rev = pool["items"], pool["hf_revision"]
    missing = [it for it in items if not (OUT_ROOT / it["pool_id"] / "trajectory.json").exists()]
    print(f"pool: {len(items)} trajectories, {len(missing)} missing under {OUT_ROOT}")
    if args.check:
        return 1 if missing else 0
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    failures = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool_exec:
        futs = {pool_exec.submit(prepare_item, it, rev): it["pool_id"] for it in missing}
        for fut, pid in futs.items():
            try:
                print(pid, fut.result(), flush=True)
            except Exception as exc:  # noqa: BLE001
                failures += 1
                print(pid, "FAILED", exc, file=sys.stderr, flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
