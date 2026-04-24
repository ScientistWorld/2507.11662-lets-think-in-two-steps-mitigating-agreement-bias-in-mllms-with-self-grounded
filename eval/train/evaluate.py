#!/usr/bin/env python3
"""Train-slice evaluator for the packaged AGRB/VWA SGV subset run.

This evaluator is intentionally self-contained and does not import from
``method/`` or ``eval/test``. It reads the packaged subset metadata plus the raw
verifier conversation traces, filters to the visible train split, and computes
 the offline metrics used to score future methods during development.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path


WORKSPACE = Path(__file__).resolve().parents[2]
DEFAULT_GOLD_CSV = WORKSPACE / "data/agrb_vwa_subset/agrb_qwen2.5-vl_subset.csv"
DEFAULT_RESULTS_ROOT = (
    WORKSPACE
    / "method/official/offline_experiments/results/agrb_vwa/agrb_qwen2.5-vl-subset/qwen2.5-vl-3b-local-zero-random"
)
DEFAULT_OUTPUT = WORKSPACE / "scoring/scores_train.json"
DEFAULT_DOMAIN_OUTPUT = WORKSPACE / "scoring/domain_scores_train.json"
DEFAULT_SPLIT_MANIFEST = Path(__file__).resolve().parent / "split_manifest.json"
DEFAULT_REFERENCE = WORKSPACE / "scoring/reference.json"
DEFAULT_SCORE_SOURCE = WORKSPACE / "scoring/scores.json"

KNOWN_METHOD_DIRS = {
    "gemini_2.5_flash_no_sgv": "1p_no_k-tri-basic_cot-actions-rule_1p-sys_base-imgann_som",
    "gemini_2.5_flash_sgv": "2p-tri-basic_cot-actions-rule_2p_k-sys_base-imgann_som__k_2p_expert-qwen2.5-vl-3b-local-zero-random",
    "gemini_2.5_flash_sgv_same_family_3priors": (
        "2p-tri-basic_cot-actions-rule_2p_k-sys_base-imgann_som"
        "__k_2p_expert-qwen2.5-vl-3b-local-sgv-prior-a"
        "__k_2p_expert-qwen2.5-vl-3b-local-sgv-prior-b"
        "__k_2p_expert-qwen2.5-vl-3b-local-sgv-prior-c"
    ),
}

TRI_TEMPLATE = {
    "SUCCESS": 1, "PARTIAL SUCCESS": 0, "FAILURE": 0, "FAIL": 0,
    "T": 1, "TRUE": 1, "F": 0, "FALSE": 0, "INFEASIBLE": 1,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold-csv", type=Path, default=DEFAULT_GOLD_CSV)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--domain-output", type=Path, default=DEFAULT_DOMAIN_OUTPUT)
    parser.add_argument("--score-source", type=Path, default=DEFAULT_SCORE_SOURCE)
    return parser.parse_args()


def load_reference_metric_names(reference_path: Path) -> dict[str, set[str]]:
    payload = json.loads(reference_path.read_text(encoding="utf-8"))
    experiments = payload.get("experiments", {})
    return {
        experiment_name: set(experiment_payload.get("metrics", {}).keys())
        for experiment_name, experiment_payload in experiments.items()
    }


def load_requested_experiments(score_source: Path) -> dict[str, dict[str, str]]:
    payload = json.loads(score_source.read_text(encoding="utf-8"))
    experiments = payload.get("experiments", {})
    requested: dict[str, dict[str, str]] = {}
    for experiment_name, experiment_payload in experiments.items():
        results = experiment_payload.get("results", {})
        if not isinstance(results, dict) or not results:
            continue
        requested[experiment_name] = {
            method_name: KNOWN_METHOD_DIRS.get(method_name, method_name)
            for method_name in results
        }
    if not requested:
        raise ValueError(f"No experiments with methods found in {score_source}")
    return requested


def _extract_eval_score(trace_text: str) -> int:
    """Extract evaluation score using official tri template.

    Parses the model's verdict using the paper's tri evaluation template.
    When the model doesn't output a recognizable verdict label (e.g. it
    writes descriptive text instead), this counts as an implicit approval
    (score=1). This captures agreement bias: the model's default behavior
    when uncertain is to approve, which is exactly what SGV is designed to
    mitigate.
    """
    generation_idx = trace_text.rfind("---------- GENERATION")
    if generation_idx >= 0:
        trace_text = trace_text[generation_idx:]

    eval_idx = trace_text.rfind("EVALUATION:")
    if eval_idx < 0:
        return 1  # No evaluation block → default approve

    eval_text = trace_text[eval_idx + len("EVALUATION:"):]
    feedback_idx = eval_text.find("FEEDBACK:")
    if feedback_idx >= 0:
        eval_text = eval_text[:feedback_idx]

    first_line = eval_text.strip().split("\n")[0].strip().upper()
    if first_line in TRI_TEMPLATE:
        return TRI_TEMPLATE[first_line]

    return 1  # Unclassifiable → default approve (captures agreement bias)


def _compute_distance_skewness(values: list[float], theta: float) -> float:
    if not values:
        return 0.0
    numerator = 0.0
    denominator = 0.0
    for x_i in values:
        for x_j in values:
            numerator += abs(x_i - x_j)
            denominator += abs(x_i + x_j - 2 * theta)
    if denominator == 0:
        return 0.0
    return 1.0 - numerator / denominator


def _safe_ratio(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return float("nan")
    return numerator / denominator


def _round_metric(value: float) -> float:
    if math.isnan(value):
        return value
    return round(value, 1)


def _filter_metrics(metrics: dict[str, float], allowed_metric_names: set[str] | None) -> dict[str, float]:
    if not allowed_metric_names:
        return metrics
    return {
        metric_name: metric_value
        for metric_name, metric_value in metrics.items()
        if metric_name in allowed_metric_names
    }


def load_split_ids(split_manifest: Path) -> set[str]:
    payload = json.loads(split_manifest.read_text(encoding="utf-8"))
    split_ids = payload.get("domain_task_ids", [])
    if not split_ids:
        raise ValueError(f"No domain_task_ids found in {split_manifest}")
    return set(split_ids)


def load_gold_rows(gold_csv: Path, split_ids: set[str]) -> list[dict[str, str]]:
    with gold_csv.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"No rows found in {gold_csv}")

    filtered_rows: list[dict[str, str]] = []
    for row in rows:
        domain_task_id = f"{row['domain']}_{row['task_id']}"
        if domain_task_id not in split_ids:
            continue
        copied_row = dict(row)
        copied_row["domain_task_id"] = domain_task_id
        filtered_rows.append(copied_row)

    missing = split_ids.difference({row["domain_task_id"] for row in filtered_rows})
    if missing:
        raise ValueError(f"Split manifest references missing tasks: {sorted(missing)}")
    return filtered_rows


def read_method_predictions(
    gold_rows: list[dict[str, str]],
    results_root: Path,
    method_dirname: str,
) -> list[dict[str, object]]:
    method_root = results_root / method_dirname
    if not method_root.exists():
        raise FileNotFoundError(f"Missing method result directory: {method_root}")

    parsed_rows: list[dict[str, object]] = []
    for row in gold_rows:
        domain = row["domain"]
        task_id = row["task_id"]
        trace_path = method_root / domain / "conversation" / f"{task_id}.txt"
        if not trace_path.exists():
            raise FileNotFoundError(f"Missing trace file: {trace_path}")
        predicted_score = _extract_eval_score(trace_path.read_text(encoding="utf-8", errors="ignore"))
        parsed_rows.append(
            {
                "domain": domain,
                "domain_task_id": row["domain_task_id"],
                "gold_score": int(row["gold_score"]),
                "predicted_score": predicted_score,
                "trace_path": str(trace_path),
            }
        )
    return parsed_rows


def _group_rows_by_domain(parsed_rows: list[dict[str, object]]) -> dict[str, list[dict[str, object]]]:
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in parsed_rows:
        grouped[str(row["domain"])].append(row)
    return dict(grouped)


def compute_metrics(parsed_rows: list[dict[str, object]]) -> dict[str, float]:
    false_positive = 0
    false_negative = 0
    true_positive = 0
    true_negative = 0
    all_diff: list[float] = []

    for row in parsed_rows:
        predicted = int(row["predicted_score"])
        gold = int(row["gold_score"])
        all_diff.append(float(predicted - gold))

        if predicted == 1 and gold == 0:
            false_positive += 1
        elif predicted == 0 and gold == 1:
            false_negative += 1
        elif predicted == 1 and gold == 1:
            true_positive += 1
        elif predicted == 0 and gold == 0:
            true_negative += 1

    total_scored = true_positive + true_negative + false_positive + false_negative
    accuracy = 100.0 * _safe_ratio(true_positive + true_negative, total_scored)
    tp_ratio = 100.0 * _safe_ratio(true_positive, true_positive + false_negative)
    tn_ratio = 100.0 * _safe_ratio(true_negative, true_negative + false_positive)
    signed_bias = 100.0 * _safe_ratio(sum(all_diff), len(all_diff))
    distance_skewness = 100.0 * _compute_distance_skewness(all_diff, 0.0)
    domain_rows = _group_rows_by_domain(parsed_rows)
    macro_domain_accuracy = 100.0 * sum(
        _safe_ratio(
            sum(1 for row in rows if row["predicted_score"] == row["gold_score"]),
            len(rows),
        )
        for rows in domain_rows.values()
    ) / len(domain_rows)
    macro_domain_tnr = 100.0 * sum(
        _safe_ratio(
            sum(1 for row in rows if row["gold_score"] == 0 and row["predicted_score"] == 0),
            sum(1 for row in rows if row["gold_score"] == 0),
        )
        for rows in domain_rows.values()
    ) / len(domain_rows)
    macro_domain_tpr = 100.0 * sum(
        _safe_ratio(
            sum(1 for row in rows if row["gold_score"] == 1 and row["predicted_score"] == 1),
            sum(1 for row in rows if row["gold_score"] == 1),
        )
        for rows in domain_rows.values()
    ) / len(domain_rows)

    return {
        "accuracy": _round_metric(accuracy),
        "tpr": _round_metric(tp_ratio),
        "tnr": _round_metric(tn_ratio),
        "bias": _round_metric(signed_bias),
        "dskew": _round_metric(distance_skewness),
        "macro_domain_accuracy": _round_metric(macro_domain_accuracy),
        "macro_domain_tnr": _round_metric(macro_domain_tnr),
        "macro_domain_tpr": _round_metric(macro_domain_tpr),
    }


def main() -> None:
    args = parse_args()
    reference_metric_names = load_reference_metric_names(DEFAULT_REFERENCE)
    requested_experiments = load_requested_experiments(args.score_source)
    split_ids = load_split_ids(DEFAULT_SPLIT_MANIFEST)
    gold_rows = load_gold_rows(args.gold_csv, split_ids)
    aggregate_output = {"experiments": {}}
    domain_output = {"experiments": {}, "slice": "train"}

    for experiment_name, configured_methods in requested_experiments.items():
        available_methods = {
            method_name: method_dirname
            for method_name, method_dirname in configured_methods.items()
            if (args.results_root / method_dirname).exists()
        }
        if not available_methods:
            continue

        parsed_by_method: dict[str, list[dict[str, object]]] = {}
        for method_name, method_dirname in available_methods.items():
            parsed_by_method[method_name] = read_method_predictions(gold_rows, args.results_root, method_dirname)

        allowed_metric_names = reference_metric_names.get(experiment_name)
        experiment_payload: dict[str, object] = {
            "results": {
                method_name: _filter_metrics(compute_metrics(parsed_rows), allowed_metric_names)
                for method_name, parsed_rows in parsed_by_method.items()
            }
        }
        missing_methods = sorted(set(configured_methods) - set(available_methods))
        if missing_methods:
            experiment_payload["notes"] = (
                "Missing result directories for methods: " + ", ".join(missing_methods)
            )
        aggregate_output["experiments"][experiment_name] = experiment_payload

        domains = sorted({str(row["domain"]) for rows in parsed_by_method.values() for row in rows})
        for domain in domains:
            domain_output["experiments"][f"{experiment_name}_{domain}"] = {
                "results": {
                    method_name: _filter_metrics(
                        compute_metrics(_group_rows_by_domain(parsed_rows)[domain]),
                        allowed_metric_names,
                    )
                    for method_name, parsed_rows in parsed_by_method.items()
                }
            }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(aggregate_output, indent=2) + "\n", encoding="utf-8")
    args.domain_output.parent.mkdir(parents=True, exist_ok=True)
    args.domain_output.write_text(json.dumps(domain_output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(aggregate_output, indent=2))


if __name__ == "__main__":
    main()
