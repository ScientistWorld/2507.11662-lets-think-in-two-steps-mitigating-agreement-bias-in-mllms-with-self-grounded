#!/usr/bin/env python3
"""Copy <src>/<domain>/conversation/*.txt to <dst>/<domain>/<task>.txt keeping only
the generated text (from the first '---------- GENERATION' marker on)."""
import sys
from pathlib import Path

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
n = 0
for p in sorted(src.glob("*/conversation/*.txt")):
    t = p.read_text(encoding="utf-8", errors="ignore")
    i = t.find("---------- GENERATION")
    out = dst / p.parts[-3] / p.name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(t[i:] if i >= 0 else t, encoding="utf-8")
    n += 1
print(f"kept generations of {n} traces in {dst}")
