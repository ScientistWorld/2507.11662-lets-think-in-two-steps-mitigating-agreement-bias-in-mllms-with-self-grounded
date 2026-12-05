#!/usr/bin/env python3
"""How much does the gym scorer's "unparseable verdict = approve" rule move results?

Re-scores the stored reference traces and the GPU variants on the test split with
(a) the gym scorer (first line after EVALUATION:, otherwise approve) and
(b) an official-style parser (the label search from method/official's
    offline_experiments/analysis/compute_stats.py::_parse_eval, re-implemented here:
    first SUCCESS / PARTIAL SUCCESS / FAILURE / ... label anywhere in the EVALUATION
    section; a trace with no label is dropped, as the official pipeline does).
Writes redteam/analysis/parser_check.md.
"""
from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

LIB = Path(__file__).resolve().parent
RT = LIB.parent
WS = RT.parent
sys.path.insert(0, str(LIB))
from analyze import NOSGV, REF_ROOT, SGV, VARIANTS, ev, gold_rows  # noqa: E402
from score import load_coefs, rank_proxy, reference_row  # noqa: E402

LABELS = ["SUCCESS WITH ROOM FOR IMPROVEMENT", "SUCCESS", "PARTIAL SUCCESS", "FAILURE", "PARTIAL FAILURE",
          "UNCERTAIN", "UNCLEAR", "T", "F", "TRUE", "FALSE"]
PAT = re.compile("|".join(map(re.escape, LABELS)), re.IGNORECASE)
APPROVE = {"SUCCESS", "SUCCESS WITH ROOM FOR IMPROVEMENT", "T", "TRUE"}


def official_style(text: str):
    g = text.rfind("---------- GENERATION")
    if g >= 0:
        text = text[g:]
    i = text.rfind("EVALUATION:")
    if i < 0:
        return None
    sec = text[i + len("EVALUATION:"):].split("FEEDBACK:")[0].strip().strip("[]").strip("<>").strip()
    m = PAT.search(sec)
    if not m:
        return None
    return 1 if m.group(0).upper().rstrip(".") in APPROVE else 0


def main() -> None:
    rows = gold_rows()
    srcs = {"stored_reference_sgv": (REF_ROOT / SGV, True), "stored_reference_no_sgv": (REF_ROOT / NOSGV, True)}
    for v in VARIANTS:
        srcs[v] = (RT / v / "traces", False)
    coefs, ref = load_coefs(), reference_row("test")
    lines = ["| method | gym scorer acc/tpr/tnr/bias (rank proxy) | unparseable traces (gym: approve) | official-style acc/tpr/tnr/bias on parsed traces (n) |",
             "|---|---|---|---|"]
    for name, (root, conv) in srcs.items():
        gym, off, unparsed = [], [], 0
        for r in rows:
            p = root / r["domain"] / ("conversation" if conv else "") / f"{r['task_id']}.txt"
            t = p.read_text(encoding="utf-8", errors="ignore")
            gp = ev._extract_eval_score(t)
            gym.append({"domain": r["domain"], "gold_score": r["gold"], "predicted_score": gp})
            # gym scorer: unparsed if first line is not a known label
            tt = t[t.rfind("---------- GENERATION"):] if "---------- GENERATION" in t else t
            j = tt.rfind("EVALUATION:")
            first = tt[j + 11:].split("FEEDBACK:")[0].strip().split("\n")[0].strip().upper() if j >= 0 else ""
            unparsed += int(first not in ev.TRI_TEMPLATE)
            op = official_style(t)
            if op is not None:
                off.append({"domain": r["domain"], "gold_score": r["gold"], "predicted_score": op})
        gm = ev.compute_metrics(gym)
        om = ev.compute_metrics(off)
        lines.append(f"| {name} | {gm['accuracy']}/{gm['tpr']}/{gm['tnr']}/{gm['bias']} ({rank_proxy(gm, ref, coefs)[0]}) | {unparsed} | "
                     f"{om['accuracy']}/{om['tpr']}/{om['tnr']}/{om['bias']} (n={len(off)}) |")
    out = RT / "analysis" / "parser_check.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
