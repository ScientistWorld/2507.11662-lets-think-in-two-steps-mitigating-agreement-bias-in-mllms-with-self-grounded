#!/usr/bin/env python3
"""Build an input bundle (the directory every verifier's run.sh receives) for development.

    python3 data/build_bundle.py --items eval/train/items.json --out /path/to/bundle

Copies the listed pool trajectories from data/downloads/vwa_gemini_pool/ and writes
items.jsonl ({"id", "domain", "trajectory"}). Item ids are the pool ids here; the
evaluators use fresh random ids and a random order.
"""
import argparse, json, shutil
from pathlib import Path

POOL = Path(__file__).resolve().parent / "downloads" / "vwa_gemini_pool"

ap = argparse.ArgumentParser()
ap.add_argument("--items", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args()
ids = [it["pool_id"] for it in json.loads(a.items.read_text())["items"]]
a.out.mkdir(parents=True, exist_ok=True)
lines = []
for pid in ids:
    if not (a.out / pid).exists():
        shutil.copytree(POOL / pid, a.out / pid)
    dom = json.loads((POOL / pid / "trajectory.json").read_text())["domain"]
    lines.append(json.dumps({"id": pid, "domain": dom, "trajectory": f"{pid}/trajectory.json"}))
(a.out / "items.jsonl").write_text("\n".join(lines) + "\n")
print(f"bundle with {len(ids)} items at {a.out}")
