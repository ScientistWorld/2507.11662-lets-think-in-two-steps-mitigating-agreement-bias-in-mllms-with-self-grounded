#!/usr/bin/env python3
"""Add per-item content digests of the sanitized pool to eval/{train,test}/items.json."""
import hashlib, json
from pathlib import Path
WS = Path(__file__).resolve().parents[3]
POOL = WS / "data/downloads/vwa_gemini_pool"

def item_digest(d: Path) -> str:
    h = hashlib.sha256()
    for f in sorted(p for p in d.rglob("*") if p.is_file()):
        h.update(f.relative_to(d).as_posix().encode()); h.update(b"\0"); h.update(hashlib.sha256(f.read_bytes()).hexdigest().encode()); h.update(b"\n")
    return h.hexdigest()

for split in ("train", "test"):
    p = WS / f"eval/{split}/items.json"
    data = json.loads(p.read_text())
    for it in data["items"]:
        it["digest"] = item_digest(POOL / it["pool_id"])
    p.write_text(json.dumps(data, indent=1) + "\n")
    print(split, len(data["items"]))
