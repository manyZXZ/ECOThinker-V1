#!/usr/bin/env python
"""Stream approved code datasets into a deterministic, licensed JSONL curriculum."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import yaml

from ecothinker.code_data import deterministic_rank, normalize_code_row
from ecothinker.data import DatasetValidationError


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/ecothinker_code_t4.yaml"))
    parser.add_argument("--output", type=Path, default=Path("data/code_train.jsonl"))
    parser.add_argument("--candidate-multiplier", type=int, default=3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    sources = config["data"]["sources"]
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit("Install the runtime dependency with: pip install datasets") from exc

    selected: list[dict] = []
    rejected: Counter[str] = Counter()
    admitted: Counter[str] = Counter()

    for source in sources:
        dataset_id = source["id"]
        quota = int(source["quota"])
        revision = source.get("revision", "main")
        candidates: list[dict] = []
        stream = load_dataset(dataset_id, split="train", streaming=True, revision=revision)
        for index, row in enumerate(stream):
            if index >= quota * args.candidate_multiplier:
                break
            try:
                record = normalize_code_row(dict(row), dataset_id, index)
            except DatasetValidationError as exc:
                rejected[str(exc)] += 1
                continue
            candidates.append(record)
        candidates.sort(key=deterministic_rank)
        chosen = candidates[:quota]
        selected.extend(chosen)
        admitted[dataset_id] += len(chosen)

    selected.sort(key=deterministic_rank)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for record in selected:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    dataset_sha256 = hashlib.sha256(args.output.read_bytes()).hexdigest()
    report = {
        "records": len(selected),
        "admitted_by_source": dict(admitted),
        "rejected_by_reason": dict(rejected.most_common()),
        "snapshot_date": config["project"]["data_cutoff_target"],
        "source_revisions": {item["id"]: item["revision"] for item in sources},
        "dataset_manifest_sha256": dataset_sha256,
        "output": str(args.output),
    }
    report_path = args.output.with_suffix(".report.json")
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
