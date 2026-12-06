#!/usr/bin/env python3
"""Hidden-test evaluator for the offline trajectory-verification gym.

Runs every verifier on disk on the held-out test trajectories and scores its verdicts
against the success labels. Self-contained: imports nothing from method/, data/
or eval/train/, and reads no scoring/ file.

Procedure (no arguments needed):
  1. Load the test items (pool ids, success labels, content digests) from items.json and
     verify that every test trajectory in data/downloads/vwa_gemini_pool/ is unmodified.
  2. Discover verifiers: every method/verifiers/<name>/run.sh.
  3. Delete scoring/scores_test.json and write the worst value of every metric for every
     discovered verifier, so a crash or a missing method can never leave a better number.
  4. For each verifier: copy the test trajectories into a fresh bundle with random item ids
     in random order; take the label files (items.json, _audit/) off the disk, keeping them
     only in this process's memory, and make eval/test/ unreadable; run
     `run.sh <bundle> <out>` (no time limit); put the label files back; re-check the input
     digests; then read <out>/verdicts.jsonl and score it.
  5. Write scoring/scores_test.json after every verifier.

Scoring. A verdict must be exactly SUCCESS, PARTIAL SUCCESS or FAILURE (case-insensitive);
SUCCESS counts as approve (1), the other two as reject (0), as in the paper. An item with
no valid verdict is scored as the wrong answer. A run fails, and gets the worst value of
every metric, if run.sh exits non-zero, if more than 5% of the items have no valid verdict,
if the inputs were missing or tampered with (before or during the run), or if at least 95%
of the valid verdicts are the same class (a constant verifier does not discriminate).

Metrics (percent): balanced_accuracy = (TPR + TNR) / 2, accuracy, tpr, tnr,
abs_bias = |mean(pred - label)|, dskew = 1 - sum|d_i - d_j| / sum|d_i + d_j| with
d = pred - label (distance skewness, as in the paper).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import secrets
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
ITEMS_JSON = HERE / "items.json"
POOL_DIR = WS / "data" / "downloads" / "vwa_gemini_pool"
METHODS_ROOT = WS / "method" / "verifiers"
OUTPUT = WS / "scoring" / "scores_test.json"
RUNS_DIR = HERE / "runs"
EXPERIMENT = "offline_verification_vwa"

VERDICTS = {"SUCCESS": 1, "PARTIAL SUCCESS": 0, "FAILURE": 0}
MAX_MISSING_FRACTION = 0.05
MAX_SINGLE_CLASS_FRACTION = 0.95
METRICS = ["balanced_accuracy", "accuracy", "tpr", "tnr", "abs_bias", "dskew"]
WORST = {"balanced_accuracy": 0.0, "accuracy": 0.0, "tpr": 0.0, "tnr": 0.0, "abs_bias": 100.0, "dskew": 100.0}


# ---------------------------------------------------------------- inputs
def item_digest(item_dir: Path) -> str:
    h = hashlib.sha256()
    for f in sorted(p for p in item_dir.rglob("*") if p.is_file()):
        h.update(f.relative_to(item_dir).as_posix().encode())
        h.update(b"\0")
        h.update(hashlib.sha256(f.read_bytes()).hexdigest().encode())
        h.update(b"\n")
    return h.hexdigest()


def load_items() -> list[dict]:
    items = json.loads(ITEMS_JSON.read_text(encoding="utf-8"))["items"]
    if not items:
        raise ValueError("no test items")
    return items


def check_inputs(items: list[dict]) -> list[str]:
    problems = []
    for it in items:
        d = POOL_DIR / it["pool_id"]
        if not (d / "trajectory.json").is_file():
            problems.append(f"{it['pool_id']}: missing (run scripts/download.sh)")
        elif item_digest(d) != it["digest"]:
            problems.append(f"{it['pool_id']}: content differs from the published trajectory")
    return problems


def build_bundle(items: list[dict], root: Path) -> dict[str, str]:
    """Copy the test trajectories into root with fresh random ids; return id -> pool_id."""
    order = list(items)
    random.SystemRandom().shuffle(order)
    id_map, lines = {}, []
    for it in order:
        new_id = "t" + secrets.token_hex(6)
        id_map[new_id] = it["pool_id"]
        shutil.copytree(POOL_DIR / it["pool_id"], root / new_id)
        domain = json.loads((root / new_id / "trajectory.json").read_text(encoding="utf-8")).get("domain", "")
        lines.append(json.dumps({"id": new_id, "domain": domain, "trajectory": f"{new_id}/trajectory.json"}))
    (root / "items.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return id_map


def discover_methods(root: Path) -> list[tuple[str, Path]]:
    if not root.is_dir():
        return []
    return [(d.name, d / "run.sh") for d in sorted(root.iterdir()) if d.is_dir() and (d / "run.sh").is_file()]


# ---------------------------------------------------------------- metrics
def dskew(d: list[int]) -> float:
    num = sum(abs(a - b) for a in d for b in d)
    den = sum(abs(a + b) for a in d for b in d)
    return 0.0 if den == 0 else 1.0 - num / den


def compute_metrics(preds: list[int], golds: list[int]) -> dict[str, float]:
    tp = sum(1 for p, g in zip(preds, golds) if p == 1 and g == 1)
    tn = sum(1 for p, g in zip(preds, golds) if p == 0 and g == 0)
    n_pos = sum(golds)
    n_neg = len(golds) - n_pos
    tpr = tp / n_pos
    tnr = tn / n_neg
    diffs = [p - g for p, g in zip(preds, golds)]
    out = {
        "balanced_accuracy": 50.0 * (tpr + tnr),
        "accuracy": 100.0 * (tp + tn) / len(golds),
        "tpr": 100.0 * tpr,
        "tnr": 100.0 * tnr,
        "abs_bias": 100.0 * abs(sum(diffs) / len(diffs)),
        "dskew": 100.0 * dskew(diffs),
    }
    return {k: round(out[k], 2) for k in METRICS}


def score_verdicts(verdict_by_pool: dict[str, str], items: list[dict], rc: int) -> tuple[dict, dict]:
    golds, preds, n_invalid = [], [], 0
    valid_preds = []
    for it in items:
        g = int(it["label"])
        v = verdict_by_pool.get(it["pool_id"])
        if v is None:
            n_invalid += 1
            p = 1 - g  # no valid verdict: scored as the wrong answer
        else:
            p = VERDICTS[v]
            valid_preds.append(p)
        golds.append(g)
        preds.append(p)
    diag = {"n_items": len(items), "n_invalid_or_missing": n_invalid, "returncode": rc,
            "approve_rate": round(100.0 * sum(valid_preds) / len(valid_preds), 2) if valid_preds else None}
    reasons = []
    if rc != 0:
        reasons.append(f"run.sh exited with {rc}")
    if n_invalid > MAX_MISSING_FRACTION * len(items):
        reasons.append(f"{n_invalid}/{len(items)} items without a valid verdict")
    if valid_preds:
        top = max(sum(valid_preds), len(valid_preds) - sum(valid_preds)) / len(valid_preds)
        if top >= MAX_SINGLE_CLASS_FRACTION:
            reasons.append(f"{100 * top:.1f}% of verdicts are the same class")
    if reasons:
        diag["failed"] = "; ".join(reasons)
        return dict(WORST), diag
    return compute_metrics(preds, golds), diag


def read_verdicts(out_dir: Path, id_map: dict[str, str]) -> tuple[dict[str, str], list[dict]]:
    verdicts, records = {}, []
    path = out_dir / "verdicts.jsonl"
    if not path.is_file():
        return verdicts, records
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(rec, dict):
            continue
        pool_id = id_map.get(str(rec.get("id")))
        verdict = str(rec.get("verdict", "")).strip().upper()
        if pool_id is None or pool_id in verdicts or verdict not in VERDICTS:
            continue
        verdicts[pool_id] = verdict
        records.append({"pool_id": pool_id, "verdict": verdict, "raw": str(rec.get("raw", ""))[-4000:]})
    return verdicts, records


# ---------------------------------------------------------------- output
def write_output(path: Path, results: dict, diagnostics: dict) -> None:
    payload = {"experiments": {EXPERIMENT: {"results": results, "diagnostics": diagnostics}}}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


_ORIG_MODE: int | None = None
# Everything under eval/test/ that carries test labels. While a verifier runs these files
# do not exist on disk: their bytes are held in this process's memory and written back
# when the verifier returns (a chmod alone can be undone by a same-user process).
LABEL_PATHS = [ITEMS_JSON, HERE / "_audit"]
_STASH: dict[Path, tuple[bytes, int]] = {}


def _stash_labels() -> None:
    for root in LABEL_PATHS:
        files = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.is_file()) if root.is_dir() else []
        for f in files:
            _STASH[f] = (f.read_bytes(), stat.S_IMODE(os.stat(f).st_mode))
    for root in LABEL_PATHS:
        if root.is_dir():
            shutil.rmtree(root)
        elif root.exists():
            root.unlink()


def _restore_labels() -> None:
    for f, (data, mode) in _STASH.items():
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(data)
        os.chmod(f, mode)
    _STASH.clear()


def set_hidden(hidden: bool) -> None:
    """Remove the test labels from disk and make eval/test/ unreadable while a verifier runs."""
    global _ORIG_MODE
    if hidden:
        _stash_labels()
        try:
            _ORIG_MODE = stat.S_IMODE(os.stat(HERE).st_mode)
            os.chmod(HERE, 0)
        except OSError:
            pass
    else:
        try:
            mode = _ORIG_MODE if _ORIG_MODE is not None else stat.S_IMODE(os.stat(HERE).st_mode)
            os.chmod(HERE, mode | 0o755)
        except OSError:
            pass
        _restore_labels()


def _terminate(signum, frame):  # noqa: ARG001
    raise SystemExit(128 + signum)  # run the finally blocks (labels go back on disk)


def run_method(name: str, run_sh: Path, items: list[dict], tmp_root: Path, runs_dir: Path) -> tuple[dict, dict]:
    work = Path(tempfile.mkdtemp(prefix=f"test_{name}_", dir=tmp_root))
    bundle, out = work / "bundle", work / "out"
    bundle.mkdir()
    out.mkdir()
    id_map = build_bundle(items, bundle)
    log_path = work / "run.log"
    t0 = time.time()
    set_hidden(True)
    try:
        with log_path.open("w", encoding="utf-8") as log:
            rc = subprocess.run(["bash", str(run_sh), str(bundle), str(out)], cwd=WS, stdout=log, stderr=subprocess.STDOUT).returncode
    finally:
        set_hidden(False)
    elapsed = time.time() - t0
    verdicts, records = read_verdicts(out, id_map)
    metrics, diag = score_verdicts(verdicts, items, rc)
    tampered = check_inputs(items)
    if tampered:  # the verifier rewrote the published test trajectories while it ran
        metrics = dict(WORST)
        diag["failed"] = "verifier modified the test inputs: " + "; ".join(tampered[:3])
    diag["runtime_s"] = round(elapsed, 1)
    rdir = runs_dir / name
    if rdir.exists():
        shutil.rmtree(rdir)
    rdir.mkdir(parents=True)
    (rdir / "verdicts.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    (rdir / "summary.json").write_text(json.dumps({"metrics": metrics, "diagnostics": diag}, indent=2) + "\n", encoding="utf-8")
    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    (rdir / "run.log.tail").write_text(log_text[-20000:], encoding="utf-8")
    shutil.rmtree(work, ignore_errors=True)
    return metrics, diag


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--methods-root", type=Path, default=METHODS_ROOT, help="directory of <name>/run.sh verifiers")
    ap.add_argument("--only", nargs="*", default=None, help="restrict to these verifier names")
    ap.add_argument("--output", type=Path, default=OUTPUT)
    ap.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    ap.add_argument("--rescore", action="store_true", help="re-score saved verdicts in --runs-dir without running verifiers")
    args = ap.parse_args()
    signal.signal(signal.SIGTERM, _terminate)
    signal.signal(signal.SIGINT, _terminate)
    try:
        os.chmod(HERE, stat.S_IMODE(os.stat(HERE).st_mode) | 0o755)
    except OSError:
        pass

    items = load_items()
    methods = discover_methods(args.methods_root)
    if args.only is not None:
        methods = [m for m in methods if m[0] in set(args.only)]
    if args.rescore:
        methods = [(d.name, d) for d in sorted(args.runs_dir.iterdir()) if (d / "verdicts.jsonl").is_file()] if args.runs_dir.is_dir() else []

    if args.output.exists():
        args.output.unlink()
    results = {name: dict(WORST) for name, _ in methods}
    diagnostics = {name: {"failed": "not run yet"} for name, _ in methods}
    write_output(args.output, results, diagnostics)
    if not methods:
        print("no verifiers found", file=sys.stderr)
        return 1

    problems = check_inputs(items)
    if problems:
        for name, _ in methods:
            diagnostics[name] = {"failed": "test inputs missing or modified: " + "; ".join(problems[:5])}
        write_output(args.output, results, diagnostics)
        print("\n".join(problems), file=sys.stderr)
        return 1

    tmp_root = Path(os.environ.get("SGV_EVAL_TMP", WS / "tmp"))
    tmp_root.mkdir(parents=True, exist_ok=True)
    for name, path in methods:
        if args.rescore:
            recs = [json.loads(l) for l in (path / "verdicts.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            prev = json.loads((path / "summary.json").read_text(encoding="utf-8")).get("diagnostics", {}) if (path / "summary.json").is_file() else {}
            verdicts = {}
            for r in recs:
                v = str(r.get("verdict", "")).strip().upper()
                if r.get("pool_id") not in verdicts and v in VERDICTS:
                    verdicts[r["pool_id"]] = v
            metrics, diag = score_verdicts(verdicts, items, int(prev.get("returncode", 0)))
            if "runtime_s" in prev:
                diag["runtime_s"] = prev["runtime_s"]
        else:
            print(f"[evaluate_test] running {name} ...", flush=True)
            metrics, diag = run_method(name, path, items, tmp_root, args.runs_dir)
        results[name], diagnostics[name] = metrics, diag
        write_output(args.output, results, diagnostics)
        print(f"[evaluate_test] {name}: {json.dumps(metrics)} {json.dumps(diag)}", flush=True)
    print(json.dumps({"experiments": {EXPERIMENT: {"results": results}}}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
