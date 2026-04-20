#!/usr/bin/env python3
"""Score the official AGRB/VWA subset run with the paper's own metric code."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path


OFFICIAL_ROOT = Path("/home/user/method/official")
if str(OFFICIAL_ROOT) not in sys.path:
    sys.path.insert(0, str(OFFICIAL_ROOT))

import pandas as pd

from offline_experiments.analysis.compute_stats import compute_all_stats
from offline_experiments.analysis.eval_mapping import extract_eval_template_from_variation_name


DEFAULT_EVAL_CSV = Path(
    "/home/user/method/official/offline_experiments/results/agrb_vwa/agrb_qwen2.5-vl-subset/qwen2.5-vl-3b-local-zero-random/evaluations.csv"
)
DEFAULT_OUTPUT = Path("/home/user/scoring/scores.json")
EXPERIMENT_NAME = "offline_verification_vwa"

METHOD_PREFIXES = {
    "gemini_2.5_flash_no_sgv": "1p_no_k-",
    "gemini_2.5_flash_sgv": "2p-",
}

METRIC_MAP = {
    "accuracy": "accuracy",
    "tp_ratio": "tpr",
    "tn_ratio": "tnr",
    "signed_bias": "bias",
    "distance_skewness": "dskew",
}


def _find_eval_column(df: pd.DataFrame, prefix: str) -> str:
    matches = [col for col in df.columns if col.startswith(prefix) and col.endswith("_eval")]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one eval column for prefix {prefix!r}, found: {matches}")
    return matches[0]


def _check_complete(df: pd.DataFrame, eval_col: str) -> None:
    missing = df[eval_col].isna() | df[eval_col].astype(str).str.strip().eq("")
    if missing.any():
        missing_ids = df.loc[missing, "domain_task_id"].tolist()
        raise ValueError(f"Incomplete evaluations for {eval_col}: missing {len(missing_ids)} task(s): {missing_ids}")


def _round_metric(value: object) -> float | int | None:
    if value is None:
        return None
    if isinstance(value, float):
        if math.isnan(value):
            return None
        return round(value, 1)
    if isinstance(value, int):
        return value
    return round(float(value), 1)


def _score_column(df: pd.DataFrame, eval_col: str) -> dict[str, float | int | None]:
    evals = df[["domain_task_id", eval_col]].rename(columns={eval_col: "eval"}).copy()
    eval_template = extract_eval_template_from_variation_name(eval_col.removesuffix("_eval"))
    raw_stats = compute_all_stats(df[["domain_task_id", "gold_score"]].copy(), evals, eval_template=eval_template)
    return {target_name: _round_metric(raw_stats[source_name]) for source_name, target_name in METRIC_MAP.items()}


def build_scores(eval_csv: Path) -> dict[str, object]:
    df = pd.read_csv(eval_csv)
    required = {"domain_task_id", "gold_score"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in {eval_csv}: {sorted(missing)}")

    results: dict[str, dict[str, float | int | None]] = {}
    for method_name, prefix in METHOD_PREFIXES.items():
        eval_col = _find_eval_column(df, prefix)
        _check_complete(df, eval_col)
        results[method_name] = _score_column(df, eval_col)

    return {"experiments": {EXPERIMENT_NAME: {"results": results}}}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-csv", type=Path, default=DEFAULT_EVAL_CSV)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    if not args.eval_csv.exists():
        raise FileNotFoundError(f"Missing evaluations CSV: {args.eval_csv}")

    scores = build_scores(args.eval_csv)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(scores, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(scores, indent=2))
    print(f"Scores written to {args.output}")


if __name__ == "__main__":
    main()
