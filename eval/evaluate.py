#!/usr/bin/env python3
"""Independent evaluator for the packaged AGRB/VWA SGV subset run.

This script intentionally does not import from ``method/``. It reads the
packaged subset metadata plus the raw verifier conversation traces, extracts the
final evaluation label for each task, and computes the paper's offline metrics.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path


WORKSPACE = Path(__file__).resolve().parents[1]
DEFAULT_GOLD_CSV = WORKSPACE / "data/agrb_vwa_subset/agrb_qwen2.5-vl_subset.csv"
DEFAULT_RESULTS_ROOT = (
    WORKSPACE
    / "method/official/offline_experiments/results/agrb_vwa/agrb_qwen2.5-vl-subset/qwen2.5-vl-3b-local-zero-random"
)
DEFAULT_OUTPUT = WORKSPACE / "scoring/scores.json"
DEFAULT_DOMAIN_OUTPUT = WORKSPACE / "scoring/domain_scores.json"

EXPERIMENT_METHOD_DIRS = {
    "offline_verification_vwa": {
        "gemini_2.5_flash_no_sgv": "1p_no_k-tri-basic_cot-actions-rule_1p-sys_base-imgann_som",
        "gemini_2.5_flash_sgv": "2p-tri-basic_cot-actions-rule_2p_k-sys_base-imgann_som__k_2p_expert-qwen2.5-vl-3b-local-zero-random",
    },
    "prior_diversity_vwa": {
        "gemini_2.5_flash_no_sgv": "1p_no_k-tri-basic_cot-actions-rule_1p-sys_base-imgann_som",
        "gemini_2.5_flash_sgv": "2p-tri-basic_cot-actions-rule_2p_k-sys_base-imgann_som__k_2p_expert-qwen2.5-vl-3b-local-zero-random",
        "gemini_2.5_flash_sgv_same_family_3priors": (
            "2p-tri-basic_cot-actions-rule_2p_k-sys_base-imgann_som"
            "__k_2p_expert-qwen2.5-vl-3b-local-sgv-prior-a"
            "__k_2p_expert-qwen2.5-vl-3b-local-sgv-prior-b"
            "__k_2p_expert-qwen2.5-vl-3b-local-sgv-prior-c"
        ),
    },
}

KNOWN_LABELS = (
    "PARTIAL SUCCESS",
    "PARTIAL FAILURE",
    "INFEASIBLE",
    "SUCCESS",
    "FAILURE",
    "FALSE",
    "TRUE",
    "FAIL",
    "T",
    "F",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold-csv", type=Path, default=DEFAULT_GOLD_CSV)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--domain-output", type=Path, default=DEFAULT_DOMAIN_OUTPUT)
    return parser.parse_args()


def _normalize_label(raw_eval: str) -> str:
    candidate = " ".join(raw_eval.strip().split())
    candidate_upper = candidate.upper()
    for label in KNOWN_LABELS:
        if candidate_upper.startswith(label):
            return label
    raise ValueError(f"Unrecognized evaluation label: {candidate!r}")


def _extract_eval_label(trace_text: str) -> str:
    generation_idx = trace_text.rfind("---------- GENERATION")
    if generation_idx >= 0:
        trace_text = trace_text[generation_idx:]

    eval_idx = trace_text.rfind("EVALUATION:")
    if eval_idx < 0:
        raise ValueError("No EVALUATION block found")

    eval_text = trace_text[eval_idx + len("EVALUATION:") :]
    feedback_idx = eval_text.find("FEEDBACK:")
    if feedback_idx >= 0:
        eval_text = eval_text[:feedback_idx]

    return _normalize_label(eval_text)


def _map_tri_eval_to_score(label: str) -> int | None:
    label = label.upper().strip()
    if label in {"SUCCESS", "INFEASIBLE", "TRUE", "T"}:
        return 1
    if label in {"PARTIAL SUCCESS", "FAILURE", "FAIL", "FALSE", "F"}:
        return 0
    return None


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


def _group_rows_by_domain(parsed_rows: list[dict[str, object]]) -> dict[str, list[dict[str, object]]]:
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in parsed_rows:
        grouped[str(row["domain"])].append(row)
    return dict(grouped)


def load_gold_rows(gold_csv: Path) -> list[dict[str, str]]:
    with gold_csv.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"No rows found in {gold_csv}")
    return rows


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
        label = _extract_eval_label(trace_path.read_text(encoding="utf-8", errors="ignore"))
        parsed_rows.append(
            {
                "domain": domain,
                "domain_task_id": f"{domain}_{task_id}",
                "gold_score": int(row["gold_score"]),
                "eval_label": label,
                "predicted_score": _map_tri_eval_to_score(label),
                "trace_path": str(trace_path),
            }
        )
    return parsed_rows


def compute_metrics(parsed_rows: list[dict[str, object]]) -> dict[str, float]:
    false_positive = 0
    false_negative = 0
    true_positive = 0
    true_negative = 0
    all_diff: list[float] = []

    for row in parsed_rows:
        predicted = row["predicted_score"]
        gold = row["gold_score"]
        if predicted is None:
            continue

        predicted_int = int(predicted)
        gold_int = int(gold)
        all_diff.append(float(predicted_int - gold_int))

        if predicted_int == 1 and gold_int == 0:
            false_positive += 1
        elif predicted_int == 0 and gold_int == 1:
            false_negative += 1
        elif predicted_int == 1 and gold_int == 1:
            true_positive += 1
        elif predicted_int == 0 and gold_int == 0:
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
            sum(1 for row in rows if row["predicted_score"] is not None and row["predicted_score"] == row["gold_score"]),
            sum(1 for row in rows if row["predicted_score"] is not None),
        )
        for rows in domain_rows.values()
    ) / len(domain_rows)
    macro_domain_tnr = 100.0 * sum(
        _safe_ratio(
            sum(1 for row in rows if row["gold_score"] == 0 and row["predicted_score"] == 0),
            sum(1 for row in rows if row["gold_score"] == 0 and row["predicted_score"] is not None),
        )
        for rows in domain_rows.values()
    ) / len(domain_rows)
    macro_domain_tpr = 100.0 * sum(
        _safe_ratio(
            sum(1 for row in rows if row["gold_score"] == 1 and row["predicted_score"] == 1),
            sum(1 for row in rows if row["gold_score"] == 1 and row["predicted_score"] is not None),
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
    gold_rows = load_gold_rows(args.gold_csv)

    domain_output = {"experiments": {}}
    aggregate_output = {"experiments": {}}
    for experiment_name, method_dirs in EXPERIMENT_METHOD_DIRS.items():
        if not all((args.results_root / dirname).exists() for dirname in method_dirs.values()):
            continue

        parsed_by_method: dict[str, list[dict[str, object]]] = {}
        for method_name, method_dirname in method_dirs.items():
            parsed_by_method[method_name] = read_method_predictions(gold_rows, args.results_root, method_dirname)

        aggregate_output["experiments"][experiment_name] = {
            "results": {
                method_name: compute_metrics(parsed_rows)
                for method_name, parsed_rows in parsed_by_method.items()
            }
        }

        domains = sorted({str(row["domain"]) for rows in parsed_by_method.values() for row in rows})
        for domain in domains:
            domain_output["experiments"][f"{experiment_name}_{domain}"] = {
                "results": {
                    method_name: compute_metrics(_group_rows_by_domain(parsed_rows)[domain])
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
