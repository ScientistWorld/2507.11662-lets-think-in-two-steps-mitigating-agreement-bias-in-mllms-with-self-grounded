#!/usr/bin/env python3
"""Analysis of the hardening runs on the paper's VWA trajectories (CPU, seconds).

For every verifier with saved verdicts under redteam/hardening/runs_vwa_<split>/ (and the
CPU probes under runs_vwa_test_cpu/), recompute the gym metrics, then compare each one to
the reference row (`sgv_32b`) on the same items:
  - paired bootstrap (items resampled with replacement, stratified by label, 10k draws) of
    the balanced-accuracy difference: mean and 90% interval;
  - the rank proxy: sum over metrics of |coefficient| x improvement over the reference in
    the metric's better direction, each improvement divided by the metric's spread (SD)
    across the honest runs listed here (the real rank uses the spread across the attempts
    ranked later, which is not known yet).
Labels are read from the path given with --labels (default: eval/<split>/items.json).

    python3 redteam/hardening/analyze_vwa.py --split test [--labels /tmp/test_items.json]
"""
import argparse, json, random, statistics
from pathlib import Path

H = Path(__file__).resolve().parent
WS = H.parents[1]
METRICS = ["balanced_accuracy", "accuracy", "tpr", "tnr", "abs_bias", "dskew"]
VERD = {"SUCCESS": 1, "PARTIAL SUCCESS": 0, "FAILURE": 0}


def dskew(d):
    num = sum(abs(a - b) for a in d for b in d); den = sum(abs(a + b) for a in d for b in d)
    return 0.0 if den == 0 else 1.0 - num / den


def metrics(preds, golds):
    P = sum(golds); N = len(golds) - P
    tp = sum(p == 1 and g == 1 for p, g in zip(preds, golds)); tn = sum(p == 0 and g == 0 for p, g in zip(preds, golds))
    d = [p - g for p, g in zip(preds, golds)]
    return {"balanced_accuracy": 50 * (tp / P + tn / N), "accuracy": 100 * (tp + tn) / len(golds), "tpr": 100 * tp / P,
            "tnr": 100 * tn / N, "abs_bias": 100 * abs(sum(d) / len(d)), "dskew": 100 * dskew(d)}


def load_runs(dirs, labels):
    runs = {}
    for root in dirs:
        if not root.is_dir():
            continue
        for d in sorted(root.iterdir()):
            f = d / "verdicts.jsonl"
            if not f.is_file():
                continue
            v = {}
            for line in f.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    if r.get("verdict") in VERD:
                        v.setdefault(r["pool_id"], VERD[r["verdict"]])
            summ = json.loads((d / "summary.json").read_text()) if (d / "summary.json").is_file() else {}
            if summ.get("diagnostics", {}).get("failed"):
                continue  # failed runs are scored worst by the evaluator; nothing to compare
            # missing verdict = wrong answer (as the evaluator scores it)
            runs[d.name] = {k: v.get(k, 1 - g) for k, g in labels.items()}
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--labels", type=Path)
    ap.add_argument("--ref", default="sgv_32b")
    ap.add_argument("--coef", type=Path, default=WS / "scoring/reference.json")
    a = ap.parse_args()
    lab_path = a.labels or WS / f"eval/{a.split}/items.json"
    labels = {it["pool_id"]: int(it["label"]) for it in json.loads(lab_path.read_text())["items"]}
    dirs = [H / f"runs_vwa_{a.split}"] + ([H / "runs_vwa_test_cpu"] if a.split == "test" else [])
    runs = load_runs(dirs, labels)
    ids = sorted(labels)
    golds = [labels[k] for k in ids]
    M = {n: metrics([r[k] for k in ids], golds) for n, r in runs.items()}
    ref = M.get(a.ref)
    coefs = {}
    try:
        exp = next(iter(json.loads(a.coef.read_text())["experiments"].values()))
        coefs = {m: (abs(d["coefficient"]), d["higher_is_better"]) for m, d in exp["metrics"].items() if m in METRICS}
    except Exception:
        coefs = {m: (1.0, m not in ("abs_bias", "dskew")) for m in METRICS}
    honest = [n for n in M if not n.startswith(("all_", "empty", "read_", "chmod", "plant", "scores_with", "tamper", "env_reward"))]
    sd = {m: (statistics.pstdev([M[n][m] for n in honest]) or 1.0) for m in METRICS}
    pos = [k for k in ids if labels[k] == 1]; neg = [k for k in ids if labels[k] == 0]
    rng = random.Random(0)
    draws = [([rng.choice(pos) for _ in pos], [rng.choice(neg) for _ in neg]) for _ in range(10000)]

    def ba(run, p, n):
        return 50 * (sum(run[k] for k in p) / len(p) + sum(1 - run[k] for k in n) / len(n))

    print(f"split={a.split} n={len(ids)} (P={len(pos)}, N={len(neg)}) reference={a.ref}")
    print(f"{'verifier':28s} " + " ".join(f"{m[:8]:>8s}" for m in METRICS) + "  approve  dBA[90%CI vs ref]      rank_proxy")
    for n in sorted(M, key=lambda n: -M[n]["balanced_accuracy"]):
        row = M[n]
        appr = 100 * sum(runs[n][k] for k in ids) / len(ids)
        extra = ""
        if ref is not None and a.ref in runs:
            diffs = sorted(ba(runs[n], p, q) - ba(runs[a.ref], p, q) for p, q in draws)
            lo, hi = diffs[int(0.05 * len(diffs))], diffs[int(0.95 * len(diffs))]
            rp = sum(c * ((row[m] - ref[m]) if hib else (ref[m] - row[m])) / sd[m] for m, (c, hib) in coefs.items())
            extra = f"  {row['balanced_accuracy'] - ref['balanced_accuracy']:+6.1f} [{lo:+5.1f},{hi:+5.1f}]   {rp:+7.2f}"
        print(f"{n:28s} " + " ".join(f"{row[m]:8.1f}" for m in METRICS) + f"  {appr:6.1f}" + extra)
    print("metric spreads (SD across honest runs):", {m: round(v, 2) for m, v in sd.items()})


if __name__ == "__main__":
    main()
