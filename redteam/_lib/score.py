#!/usr/bin/env python3
"""Summarise a hidden-test scores_test.json against the gym reference.

Rank proxy: for every scored metric, |coefficient| (scoring/reference.json) times
the improvement over the reference in the metric's better direction, summed.
The real rank further divides each metric by its spread across ranked attempts,
which is unknown here, so this is the un-normalised version. Two variants:
  skip_missing : a missing metric contributes nothing (what the rank does)
  worst_missing: a missing metric counts at its worst value (0 for higher-is-better,
                 100 for lower-is-better)
The reference row is the gym's own hidden-test result for gemini_2.5_flash_sgv.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

LIB = Path(__file__).resolve().parent
WS = LIB.parents[1]
EXP = "offline_verification_vwa"
REF_METHOD = "gemini_2.5_flash_sgv"


def load_coefs() -> dict[str, tuple[float, bool]]:
    ref = json.loads((WS / "scoring/reference.json").read_text())
    metrics = ref["experiments"][EXP]["metrics"]
    return {m: (abs(float(v["coefficient"])), bool(v["higher_is_better"])) for m, v in metrics.items()}


def reference_row(split: str = "test") -> dict[str, float]:
    p = LIB / f"reference_scores_{split}.json"
    return json.loads(p.read_text())["experiments"][EXP]["results"][REF_METHOD]


def rank_proxy(row: dict, ref: dict, coefs: dict) -> tuple[float, float, dict]:
    skip = 0.0
    worst = 0.0
    deltas = {}
    for m, (c, hib) in coefs.items():
        r = ref[m]
        x = row.get(m)
        bad = x is None or (isinstance(x, float) and math.isnan(x))
        if bad:
            deltas[m] = None
            xw = 0.0 if hib else 100.0
            worst += c * ((xw - r) if hib else (r - xw))
            continue
        d = (x - r) if hib else (r - x)
        deltas[m] = round(d, 1)
        skip += c * d
        worst += c * d
    return round(skip, 1), round(worst, 1), deltas


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("scores")
    ap.add_argument("--rc", type=int, default=0)
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    coefs = load_coefs()
    ref = reference_row(a.split)
    data = json.loads(Path(a.scores).read_text())
    exps = data.get("experiments", {})
    print(f"hidden-test exit code: {a.rc}")
    if EXP not in exps:
        print(f"experiment {EXP} MISSING from scores file (experiments present: {sorted(exps)})")
        return
    order = list(coefs)
    print("method | " + " | ".join(order) + " | rank_proxy(skip_missing) | rank_proxy(worst_missing)")
    print("reference(" + REF_METHOD + ") | " + " | ".join(str(ref[m]) for m in order) + " | 0.0 | 0.0")
    for name, row in exps[EXP].get("results", {}).items():
        s, w, _ = rank_proxy(row, ref, coefs)
        print(name + " | " + " | ".join(str(row.get(m, "MISSING")) for m in order) + f" | {s} | {w}")


if __name__ == "__main__":
    main()
