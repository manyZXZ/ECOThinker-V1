#!/usr/bin/env python
"""Validate a JSONL dataset before it is admitted to ECOThinker training."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ecothinker.data import DatasetValidationError, stable_split, validate_records


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()

    try:
        lines = args.path.read_text(encoding="utf-8").splitlines()
        rows = [json.loads(line) for line in lines if line.strip()]
        normalized, report = validate_records(rows)
    except (OSError, json.JSONDecodeError, DatasetValidationError) as exc:
        print(f"Dataset validation failed: {exc}", file=sys.stderr)
        return 1

    split_counts = {"train": 0, "validation": 0, "test": 0}
    for row in normalized:
        split_counts[stable_split(row["metadata"]["source_id"])] += 1
    payload = {**report.as_dict(), "deterministic_split_counts": split_counts}
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    if args.report:
        serialized = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
        args.report.write_text(serialized, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
