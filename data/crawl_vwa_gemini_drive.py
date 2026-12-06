#!/usr/bin/env python3
"""Maintenance tool (run once): list the public Google Drive folder that holds the paper's
VisualWebArena trajectories (gemini-2.5-30s) and record, for every trajectory selected in
data/vwa_gemini/selection.json, the Drive file id of its JSON and screenshots in
data/vwa_gemini/pool.json. data/prepare_vwa_gemini.py downloads by these ids."""
import html, json, re, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEL = ROOT / "data/vwa_gemini/selection.json"
OUT = ROOT / "data/vwa_gemini/pool.json"
TOP = "1GxWykdOAO04wYYRbcroe7Sq94qA3ObGW"  # trajectories_vwa/gemini-2.5-30s
ENTRY = re.compile(r'<a href="https://drive\.google\.com/(?:drive/folders/|file/d/)([\w-]+)[^"]*"[^>]*>.*?<div class="flip-entry-title">([^<]+)</div>', re.S)

def listing(fid):
    for a in range(6):
        try:
            with urllib.request.urlopen(f"https://drive.google.com/embeddedfolderview?id={fid}", timeout=60) as r:
                s = r.read().decode("utf-8", "ignore")
            return {html.unescape(name): i for i, name in ENTRY.findall(s)}
        except Exception as e:
            time.sleep(2 ** a)
    raise RuntimeError(f"listing failed: {fid}")

def main():
    sel = json.loads(SEL.read_text())["items"]
    top = listing(TOP)
    doms = {d: listing(top[d]) for d in ("classifieds", "reddit", "shopping")}
    def one(it):
        d, t = it["domain"], it["task_id"]
        folder = listing(doms[d][f"{d}_{t}"])
        files = [{"path": "trajectory.json", "drive_id": folder[f"trajectory-{d}-{t}.json"]}]
        imgs = listing(folder["images"]) if "images" in folder else {}
        files += [{"path": f"images/{n}", "drive_id": i} for n, i in sorted(imgs.items())]
        return {**it, "files": files}
    with ThreadPoolExecutor(8) as ex:
        items = list(ex.map(one, sel))
    OUT.write_text(json.dumps({"source": "Google Drive folder 'trajectories_vwa/gemini-2.5-30s' linked from the official SGV repository README (https://drive.google.com/drive/folders/1S8ic6JJ3h-iDucwsstgJJrDfelMILmBr)",
                               "drive_folder": TOP, "items": items}, indent=1) + "\n")
    print(len(items), "items,", sum(len(i["files"]) for i in items), "files")

if __name__ == "__main__":
    main()
