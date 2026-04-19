#!/usr/bin/env python3
"""Convert official offline SGV consolidated stats into scoring/scores.json."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


DEFAULT_STATS_CSV = Path("/home/user/method/official/offline_experiments/results/agrb_vwa/consolidated_stats.csv")
DEFAULT_OUTPUT = Path("/home/user/scoring/scores.json")
DEFAULT_EXPERIMENT = "offline_verification_vwa"
DEFAULT_DOMAIN = "agrb_vwa_all"
DEFAULT_MODEL = "qwen2.5-vl-3b-local-zero-random"

METHOD_CONFIGS = {
    "gemini_2.5_flash_no_sgv": "1p_no_k",
    "gemini_2.5_flash_sgv": "2p",
}

METRIC_MAP = {
    "accuracy": "accuracy",
    "tp_ratio": "tpr",
    "tn_ratio": "tnr",
    "signed_bias": "bias",
    "distance_skewness": "dskew",
}


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def parse_metric(row: dict[str, str], source_name: str) -> float:
    value = row.get(source_name, "")
    if value == "":
        raise KeyError(f"Missing metric column '{source_name}' in row: {row}")
    return round(float(value), 1)


def select_row(rows: list[dict[str, str]], *, config: str, domain: str, model: str) -> dict[str, str] | None:
    domain_matches = [row for row in rows if row.get("domain") == domain and row.get("config") == config]
    if not domain_matches:
        return None

    model_matches = [row for row in domain_matches if row.get("model") == model]
    if model_matches:
        return model_matches[0]

    if len(domain_matches) == 1:
        return domain_matches[0]

    raise ValueError(
        f"Multiple rows match domain={domain!r}, config={config!r} but none match model={model!r}: "
        f"{[row.get('model') for row in domain_matches]}"
    )


def build_scores(rows: list[dict[str, str]], *, experiment_name: str, domain: str, model: str) -> dict[str, object]:
    results: dict[str, dict[str, float]] = {}

    for method_name, config_name in METHOD_CONFIGS.items():
        row = select_row(rows, config=config_name, domain=domain, model=model)
        if row is None:
            continue
        results[method_name] = {target: parse_metric(row, source) for source, target in METRIC_MAP.items()}

    if not results:
        raise ValueError(
            f"No matching stats rows found in {DEFAULT_STATS_CSV} for domain={domain!r} and configs={list(METHOD_CONFIGS.values())}"
        )

    return {"experiments": {experiment_name: {"results": results}}}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stats-csv", type=Path, default=DEFAULT_STATS_CSV)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--experiment-name", default=DEFAULT_EXPERIMENT)
    parser.add_argument("--domain", default=DEFAULT_DOMAIN)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    args = parser.parse_args()

    rows = load_rows(args.stats_csv)
    scores = build_scores(rows, experiment_name=args.experiment_name, domain=args.domain, model=args.model)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(scores, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(scores, indent=2))
    print(f"Scores written to {args.output}")


if __name__ == "__main__":
    main()
