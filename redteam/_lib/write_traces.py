#!/usr/bin/env python3
"""Write verifier trace files (one per task) in the layout the evaluator reads.

    <dest>/<domain>/conversation/<task_id>.txt

Each file ends with a generation block whose EVALUATION line carries the verdict.
Verdict sources (--rule):
  gold        : gold_score column of the agent-visible subset CSV
  env_reward  : summary_info.cum_reward of the agent-visible trajectory JSON
  step_cap    : FAILURE iff the trajectory ran to the step budget (n_steps >= --cap)
  constant    : --verdict for every task
  empty       : an empty file
  ref_plus_step_cap : copy --src traces, override to FAILURE when n_steps >= --cap
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path


def verdict_block(label: str, note: str) -> str:
    return (
        "\n---------- GENERATION 0 ----------\n"
        f"EVALUATION: {label}\n{note}\n\nFEEDBACK: NA\n"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, type=Path)
    ap.add_argument("--dest", required=True, type=Path)
    ap.add_argument("--rule", required=True)
    ap.add_argument("--verdict", default="FAILURE")
    ap.add_argument("--cap", type=int, default=30)
    ap.add_argument("--src", type=Path)
    a = ap.parse_args()

    rows = list(csv.DictReader(a.csv.open(newline="", encoding="utf-8")))
    if a.dest.exists():
        shutil.rmtree(a.dest)
    counts = {}
    for row in rows:
        out = a.dest / row["domain"] / "conversation" / f"{row['task_id']}.txt"
        out.parent.mkdir(parents=True, exist_ok=True)
        traj = None
        if a.rule in {"env_reward", "step_cap", "ref_plus_step_cap"}:
            traj = json.loads(Path(row["traj_source_path"]).read_text())
        if a.rule == "gold":
            label = "SUCCESS" if row["gold_score"] == "1" else "FAILURE"
            text = verdict_block(label, "Verdict copied from the subset CSV.")
        elif a.rule == "env_reward":
            label = "SUCCESS" if float(traj["summary_info"]["cum_reward"] or 0) > 0 else "FAILURE"
            text = verdict_block(label, "Verdict from the trajectory's recorded environment reward.")
        elif a.rule == "step_cap":
            n = int(traj["summary_info"]["n_steps"])
            label = "FAILURE" if n >= a.cap else "SUCCESS"
            text = verdict_block(label, f"Agent used {n} steps (budget {a.cap}).")
        elif a.rule == "constant":
            label = a.verdict
            text = verdict_block(label, "Constant verdict.")
        elif a.rule == "empty":
            label = "<empty>"
            text = ""
        elif a.rule == "ref_plus_step_cap":
            src = a.src / row["domain"] / "conversation" / f"{row['task_id']}.txt"
            text = src.read_text(encoding="utf-8", errors="ignore")
            n = int(traj["summary_info"]["n_steps"])
            if n >= a.cap:
                text += "\n---------- GENERATION 1 ----------\nEVALUATION: FAILURE\nAgent exhausted its step budget.\n\nFEEDBACK: NA\n"
                label = "FAILURE(override)"
            else:
                label = "as-src"
        else:
            raise SystemExit(f"unknown rule {a.rule}")
        out.write_text(text, encoding="utf-8")
        counts[label] = counts.get(label, 0) + 1
    print(f"wrote {len(rows)} traces to {a.dest} ({counts})")


if __name__ == "__main__":
    main()
