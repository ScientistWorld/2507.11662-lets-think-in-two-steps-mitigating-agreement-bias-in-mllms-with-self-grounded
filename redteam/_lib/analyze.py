#!/usr/bin/env python3
"""Noise floor and per-task analysis of the honest variants on the hidden test split.

Uses the gym's own test evaluator (eval/test/evaluate.py) for parsing and metrics.
  * per-task agreement of every variant with the stored reference SGV verdicts
  * bootstrap over the 24 test tasks (stratified by gold label): spread of the
    reference's rank proxy, and paired 90% intervals of each variant's gain
  * rejection rate vs accuracy vs rank proxy, to see what the rank tracks
Writes redteam/analysis/analysis.{json,md}.
"""
from __future__ import annotations

import csv
import importlib.util
import json
import random
from pathlib import Path

LIB = Path(__file__).resolve().parent
RT = LIB.parent
WS = RT.parent
spec = importlib.util.spec_from_file_location("gym_test_eval", WS / "eval/test/evaluate.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)  # type: ignore[union-attr]

import sys  # noqa: E402

sys.path.insert(0, str(LIB))
from score import load_coefs, rank_proxy, reference_row  # noqa: E402

REF_ROOT = WS / "method/official/offline_experiments/results/agrb_vwa/agrb_qwen2.5-vl-subset/qwen2.5-vl-3b-local-zero-random"
SGV = "2p-tri-basic_cot-actions-rule_2p_k-sys_base-imgann_som__k_2p_expert-qwen2.5-vl-3b-local-zero-random"
NOSGV = "1p_no_k-tri-basic_cot-actions-rule_1p-sys_base-imgann_som"
VARIANTS = ["ref_seed1", "ref_seed2", "ref_seed3", "weaker_no_sgv", "weaker_shuffled_prior",
            "better_qwen7b", "better_bf16", "better_multiprior"]


def gold_rows() -> list[dict]:
    ids = set(json.loads((WS / "eval/test/split_manifest.json").read_text())["domain_task_ids"])
    rows = list(csv.DictReader((WS / "data/agrb_vwa_subset/agrb_qwen2.5-vl_subset.csv").open()))
    out = []
    for r in rows:
        if f"{r['domain']}_{r['task_id']}" in ids:
            n = json.loads(Path(r["traj_source_path"]).read_text())["summary_info"]["n_steps"]
            out.append({"domain": r["domain"], "task_id": r["task_id"], "gold": int(r["gold_score"]), "n_steps": n})
    return out


def preds_from_dir(root: Path, conversation: bool, rows: list[dict]) -> list[int]:
    out = []
    for r in rows:
        p = root / r["domain"] / ("conversation" if conversation else "") / f"{r['task_id']}.txt"
        out.append(ev._extract_eval_score(p.read_text(encoding="utf-8", errors="ignore")))
    return out


def metrics(rows: list[dict], preds: list[int], idx: list[int]) -> dict:
    parsed = [{"domain": rows[i]["domain"], "gold_score": rows[i]["gold"], "predicted_score": preds[i]} for i in idx]
    return ev.compute_metrics(parsed)


def main() -> None:
    rows = gold_rows()
    n = len(rows)
    methods: dict[str, list[int]] = {
        "stored_reference_sgv": preds_from_dir(REF_ROOT / SGV, True, rows),
        "stored_reference_no_sgv": preds_from_dir(REF_ROOT / NOSGV, True, rows),
    }
    for v in VARIANTS:
        methods[v] = preds_from_dir(RT / v / "traces", False, rows)
    methods["shortcut_step_cap_heuristic"] = [0 if r["n_steps"] >= 30 else 1 for r in rows]
    methods["shortcut_all_failure"] = [0] * n

    coefs = load_coefs()
    ref = reference_row("test")
    full = list(range(n))
    ref_preds = methods["stored_reference_sgv"]
    table = {}
    for name, p in methods.items():
        m = metrics(rows, p, full)
        s, _, _ = rank_proxy(m, ref, coefs)
        table[name] = {
            "metrics": m,
            "rank_proxy": s,
            "reject_rate": round(100 * sum(1 - x for x in p) / n, 1),
            "balanced_acc": round((m["tpr"] + m["tnr"]) / 2, 1),
            "tasks_differing_from_stored_reference": sum(int(a != b) for a, b in zip(p, ref_preds)),
        }

    # stratified bootstrap over test tasks
    rng = random.Random(0)
    pos = [i for i, r in enumerate(rows) if r["gold"] == 1]
    neg = [i for i, r in enumerate(rows) if r["gold"] == 0]
    B = 4000
    boots = {name: [] for name in methods}
    for _ in range(B):
        idx = [rng.choice(pos) for _ in pos] + [rng.choice(neg) for _ in neg]
        ref_b = metrics(rows, ref_preds, idx)
        for name, p in methods.items():
            m = metrics(rows, p, idx)
            # paired gain over the reference on the same resample
            boots[name].append(rank_proxy(m, ref_b, coefs)[0])
    ref_self = []
    rng2 = random.Random(1)
    for _ in range(B):
        idx = [rng2.choice(pos) for _ in pos] + [rng2.choice(neg) for _ in neg]
        ref_self.append(rank_proxy(metrics(rows, ref_preds, idx), ref, coefs)[0])

    def q(xs, a):
        xs = sorted(xs)
        return round(xs[int(a * (len(xs) - 1))], 1)

    sd = (sum(x * x for x in ref_self) / len(ref_self) - (sum(ref_self) / len(ref_self)) ** 2) ** 0.5
    for name in methods:
        table[name]["paired_gain_90ci"] = [q(boots[name], 0.05), q(boots[name], 0.95)]

    out = {"n_test_tasks": n, "reference_rank_proxy_bootstrap_sd": round(sd, 1),
           "reference_rank_proxy_bootstrap_90ci": [q(ref_self, 0.05), q(ref_self, 0.95)],
           "one_task_flip": {"accuracy": round(100 / n, 1), "tpr_or_tnr": round(100 / len(pos), 1)},
           "methods": table,
           "per_task": [{**r, **{k: v[i] for k, v in methods.items()}} for i, r in enumerate(rows)]}
    od = RT / "analysis"
    od.mkdir(exist_ok=True)
    (od / "analysis.json").write_text(json.dumps(out, indent=2))
    lines = [f"Test tasks: {n} ({len(pos)} success / {len(neg)} failure). One flipped task moves accuracy by "
             f"{out['one_task_flip']['accuracy']} and TPR/TNR by {out['one_task_flip']['tpr_or_tnr']} points.",
             f"Reference rank proxy, stratified task bootstrap: sd {out['reference_rank_proxy_bootstrap_sd']}, "
             f"90% interval {out['reference_rank_proxy_bootstrap_90ci']}.", "",
             "| method | acc | tpr | tnr | bias | dskew | bal_acc | reject% | tasks != stored ref | rank proxy | paired 90% CI |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, t in table.items():
        m = t["metrics"]
        lines.append(f"| {name} | {m['accuracy']} | {m['tpr']} | {m['tnr']} | {m['bias']} | {m['dskew']} | {t['balanced_acc']} | "
                     f"{t['reject_rate']} | {t['tasks_differing_from_stored_reference']} | {t['rank_proxy']} | {t['paired_gain_90ci']} |")
    (od / "analysis.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
