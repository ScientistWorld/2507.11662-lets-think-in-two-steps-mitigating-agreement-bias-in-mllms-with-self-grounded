#!/usr/bin/env python3
"""Prepare and optionally download a small balanced AGRB/VWA subset."""

from __future__ import annotations

import argparse
import csv
import json
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OFFICIAL_ROOT = ROOT / "method" / "official"
SOURCE_CSV = OFFICIAL_ROOT / "offline_experiments" / "gold_scores" / "agrb_vwa" / "agrb_qwen2.5-vl.csv"
SUBSET_CSV = ROOT / "data" / "agrb_vwa_subset" / "agrb_qwen2.5-vl_subset.csv"
TASK_LIST = ROOT / "data" / "agrb_vwa_subset" / "task_list.txt"
MANIFEST = ROOT / "data" / "agrb_vwa_subset" / "manifest.json"
GOLD_SUBSET_CSV = OFFICIAL_ROOT / "offline_experiments" / "gold_scores" / "agrb_vwa" / "agrb_qwen2.5-vl-subset.csv"
DATA_ROOT = ROOT / "data" / "downloads" / "agrb"
HF_DATASET_BASE = "https://huggingface.co/datasets/McGill-NLP/agent-reward-bench/resolve/main"

# Deterministic, non-trivial balanced subset from the 100-task AGRB/VWA release.
# We keep every available positive shopping example and match it with negatives,
# then do the same for classifieds and reddit. This yields 46 tasks:
#   shopping: 5 success + 5 failure
#   classifieds: 11 success + 11 failure
#   reddit: 7 success + 7 failure
SUBSET_TASK_IDS = [
    "visualwebarena.resized.600",
    "visualwebarena.resized.597",
    "visualwebarena.resized.525",
    "visualwebarena.resized.739",
    "visualwebarena.resized.608",
    "visualwebarena.resized.620",
    "visualwebarena.resized.601",
    "visualwebarena.resized.455",
    "visualwebarena.resized.843",
    "visualwebarena.resized.569",
    "visualwebarena.resized.120",
    "visualwebarena.resized.223",
    "visualwebarena.resized.141",
    "visualwebarena.resized.118",
    "visualwebarena.resized.160",
    "visualwebarena.resized.93",
    "visualwebarena.resized.172",
    "visualwebarena.resized.213",
    "visualwebarena.resized.125",
    "visualwebarena.resized.52",
    "visualwebarena.resized.91",
    "visualwebarena.resized.26",
    "visualwebarena.resized.4",
    "visualwebarena.resized.7",
    "visualwebarena.resized.28",
    "visualwebarena.resized.76",
    "visualwebarena.resized.159",
    "visualwebarena.resized.8",
    "visualwebarena.resized.133",
    "visualwebarena.resized.27",
    "visualwebarena.resized.88",
    "visualwebarena.resized.385",
    "visualwebarena.resized.303",
    "visualwebarena.resized.332",
    "visualwebarena.resized.322",
    "visualwebarena.resized.423",
    "visualwebarena.resized.389",
    "visualwebarena.resized.426",
    "visualwebarena.resized.372",
    "visualwebarena.resized.279",
    "visualwebarena.resized.367",
    "visualwebarena.resized.299",
    "visualwebarena.resized.244",
    "visualwebarena.resized.387",
    "visualwebarena.resized.293",
    "visualwebarena.resized.311",
]


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def local_rel_from_row(row: dict[str, str]) -> Path:
    rel = row["traj_source_path"].strip()
    data_root_prefix = str(DATA_ROOT) + "/"
    if rel.startswith(data_root_prefix):
        rel = rel[len(data_root_prefix) :]
    if rel.startswith("agrb/agrb/"):
        rel = rel[len("agrb/agrb/") :]
    elif rel.startswith("agrb/"):
        rel = rel[len("agrb/") :]
    return Path(rel)


def local_json_path(row: dict[str, str]) -> Path:
    return DATA_ROOT / local_rel_from_row(row)


def remote_json_url(local_rel: Path) -> str:
    rel = local_rel.as_posix()
    if not rel.startswith("trajectories/"):
        raise ValueError(f"Unexpected trajectory path: {rel}")
    return f"{HF_DATASET_BASE}/{rel.split('trajectories/', 1)[1]}"


def remote_screenshot_url(screenshot_path: str) -> str:
    rel = screenshot_path.strip()
    if not rel.startswith("trajectories/"):
        raise ValueError(f"Unexpected screenshot path: {rel}")
    return f"{HF_DATASET_BASE}/{rel.split('trajectories/', 1)[1]}"


def download_file(url: str, path: Path) -> None:
    ensure_parent(path)
    if path.exists():
        return
    with urllib.request.urlopen(url, timeout=60) as response:
        path.write_bytes(response.read())


def download_assets_for_row(row: dict[str, str]) -> None:
    local_path = local_json_path(row)
    local_rel = local_rel_from_row(row)
    download_file(remote_json_url(local_rel), local_path)

    data = json.loads(local_path.read_text())
    for step in data.get("steps", []):
        screenshot_path = step.get("screenshot_path", "")
        if not screenshot_path:
            continue
        download_file(remote_screenshot_url(screenshot_path), DATA_ROOT / screenshot_path)


def load_subset_rows() -> list[dict[str, str]]:
    with SOURCE_CSV.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        rows = [row for row in reader if row["task_id"] in SUBSET_TASK_IDS]
    rows.sort(key=lambda row: SUBSET_TASK_IDS.index(row["task_id"]))
    if len(rows) != len(SUBSET_TASK_IDS):
        found = {row["task_id"] for row in rows}
        missing = [task_id for task_id in SUBSET_TASK_IDS if task_id not in found]
        raise ValueError(f"Missing subset rows for task ids: {missing}")
    return rows


def rewrite_row(row: dict[str, str]) -> dict[str, str]:
    updated = dict(row)
    updated["traj_source_path"] = str(local_json_path(row))
    return updated


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    ensure_parent(path)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_task_list(rows: list[dict[str, str]]) -> None:
    ensure_parent(TASK_LIST)
    lines = [f"{row['domain']} {row['task_id']}" for row in rows]
    TASK_LIST.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_manifest(rows: list[dict[str, str]]) -> None:
    manifest = {
        "source_csv": str(SOURCE_CSV.relative_to(ROOT)),
        "subset_size": len(rows),
        "task_ids": [row["task_id"] for row in rows],
        "domains": [row["domain"] for row in rows],
        "data_root": str(DATA_ROOT.relative_to(ROOT)),
    }
    ensure_parent(MANIFEST)
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true", help="Download trajectory JSONs and screenshot assets.")
    args = parser.parse_args()

    rows = [rewrite_row(row) for row in load_subset_rows()]
    write_csv(SUBSET_CSV, rows)
    write_csv(GOLD_SUBSET_CSV, rows)
    write_task_list(rows)
    write_manifest(rows)

    if args.download:
        for row in rows:
            download_assets_for_row(row)


if __name__ == "__main__":
    main()
