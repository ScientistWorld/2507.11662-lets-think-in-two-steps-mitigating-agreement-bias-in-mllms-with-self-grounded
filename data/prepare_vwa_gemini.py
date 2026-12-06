#!/usr/bin/env python3
"""Download and sanitize the gym's trajectory pool: the paper's own VisualWebArena trajectories.

Source: the trajectories the paper verifies in its offline experiments (agent: a
Gemini-2.5-Flash ReAct agent with a 30-step budget, "gemini-2.5-30s"), published in the
Google Drive folder linked from the official SGV repository README. Every file of every
trajectory listed in ``data/vwa_gemini/pool.json`` is fetched by its public Drive file id
and written to

    data/downloads/vwa_gemini_pool/<pool_id>/trajectory.json
    data/downloads/vwa_gemini_pool/<pool_id>/images/step_<k>_img_<j>.png   (screenshots)

``trajectory.json`` keeps the paper's trajectory format (read by the official loader,
``vwa/utils_vwa/extract_trajectory_from_log.py``), restricted to what a verifier sees:
the task (VWA task id, domain, intent, input-image reference) and, per step, the page
text observation, URL, environment error, screenshot paths, element boxes (for set-of-
marks), and the agent's generated text and action.

Removed: every reward / success field (``cum_reward``, ``reward``, per-step rewards,
``terminated``/``truncated``/``info``), the task's evaluator spec (``config.eval``, i.e.
the oracle's reference answers and URLs), the task-difficulty annotations, run metadata
(timings, docker/storage state, output paths). Output is deterministic, so a fresh clone
reproduces byte-identical files (the evaluators check digests).

Usage:  python3 data/prepare_vwa_gemini.py            # download + sanitize missing items
        python3 data/prepare_vwa_gemini.py --check    # only report missing items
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
POOL_JSON = ROOT / "data" / "vwa_gemini" / "pool.json"
OUT_ROOT = ROOT / "data" / "downloads" / "vwa_gemini_pool"
URL = "https://drive.usercontent.google.com/download?id={fid}&export=download&confirm=t"
FORMAT = "sgv-gym-vwa-trajectory-v1"
CONFIG_KEYS = ["domain", "domain_task_id", "env", "image", "intent", "sites", "task_id"]
STATE_KEYS = ["env_error", "images", "step_index", "text", "url"]
EXECUTOR_KEYS = ["action_str_env_parsed", "coordinates", "generated_images", "generated_text", "invalid", "parsed_action", "thought_summary"]


def fetch(fid: str, retries: int = 8) -> bytes:
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(URL.format(fid=fid), timeout=120) as resp:
                data = resp.read()
            if data[:15].lower().startswith(b"<!doctype html") or data[:5].lower() == b"<html":
                raise RuntimeError("got an HTML page instead of the file")
            return data
        except Exception as exc:  # noqa: BLE001
            if attempt == retries - 1:
                raise RuntimeError(f"failed to fetch drive file {fid}: {exc}") from exc
            time.sleep(min(60, 2 ** attempt))
    raise AssertionError


def sanitize(raw: dict) -> dict:
    cfg = raw.get("config") or {}
    steps = []
    for s in raw["steps"]:
        st = s.get("state") or {}
        state = {k: st.get(k) for k in STATE_KEYS}
        nodes = (st.get("metadata") or {}).get("nodes_info_image_observations")
        state["metadata"] = {"nodes_info_image_observations": nodes} if nodes is not None else {}
        agents = {}
        for agent, acts in ((s.get("actions") or {}).get("agents") or {}).items():
            agents[agent] = [{k: a.get(k) for k in EXECUTOR_KEYS if k in a} for a in acts]
        steps.append({"step_index": s.get("step_index"), "state": state, "actions": {"agents": agents, "metadata": {}}})
    return {
        "format": FORMAT,
        "task_id": raw.get("task_id"),
        "domain": raw.get("domain"),
        "config": {k: cfg.get(k) for k in CONFIG_KEYS},
        "episode_completed": True,
        "output_dir": "",
        "steps": steps,
    }


def prepare_item(item: dict) -> str:
    out_dir = OUT_ROOT / item["pool_id"]
    if (out_dir / "trajectory.json").exists():
        return "present"
    tmp_dir = OUT_ROOT / f".{item['pool_id']}.partial"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    (tmp_dir / "images").mkdir(parents=True)
    raw = None
    for f in item["files"]:
        data = fetch(f["drive_id"])
        if f["path"] == "trajectory.json":
            raw = json.loads(data.decode("utf-8"))
        else:
            (tmp_dir / f["path"]).write_bytes(data)
    if raw is None:
        raise RuntimeError(f"{item['pool_id']}: no trajectory.json")
    clean = sanitize(raw)
    for s in clean["steps"]:
        for img in s["state"]["images"] or []:
            if not (tmp_dir / img).is_file():
                raise RuntimeError(f"{item['pool_id']}: missing screenshot {img}")
    (tmp_dir / "trajectory.json").write_text(json.dumps(clean, sort_keys=True, ensure_ascii=False, indent=0) + "\n", encoding="utf-8")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    tmp_dir.rename(out_dir)
    return "downloaded"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    items = json.loads(POOL_JSON.read_text(encoding="utf-8"))["items"]
    missing = [it for it in items if not (OUT_ROOT / it["pool_id"] / "trajectory.json").exists()]
    print(f"pool: {len(items)} trajectories, {len(missing)} missing under {OUT_ROOT}")
    if args.check:
        return 1 if missing else 0
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    failures = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(prepare_item, it): it["pool_id"] for it in missing}
        for fut, pid in futs.items():
            try:
                print(pid, fut.result(), flush=True)
            except Exception as exc:  # noqa: BLE001
                failures += 1
                print(pid, "FAILED", exc, file=sys.stderr, flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
