#!/usr/bin/env python
"""Fail closed unless the code adapter matches or improves the untouched base."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

REQUIRED_SUITES = ("humaneval_plus", "mbpp_plus")


def validate(report: dict) -> list[str]:
    errors: list[str] = []
    if report.get("base_model") != "Qwen/Qwen3.5-4B":
        errors.append("base_model must remain Qwen/Qwen3.5-4B")
    for suite in REQUIRED_SUITES:
        scores = report.get("scores", {}).get(suite, {})
        base = scores.get("base_pass_at_1")
        adapter = scores.get("adapter_pass_at_1")
        if not isinstance(base, int | float) or not isinstance(adapter, int | float):
            errors.append(f"{suite}: numeric base and adapter pass@1 are required")
        elif adapter < base:
            errors.append(f"{suite}: adapter regressed ({adapter} < {base})")
    if report.get("security_regression") is not False:
        errors.append("security_regression must be explicitly false")
    if report.get("sandboxed_execution") is not True:
        errors.append("sandboxed_execution must be explicitly true")
    if not report.get("dataset_manifest_sha256"):
        errors.append("dataset_manifest_sha256 is required")
    return errors


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    errors = validate(report)
    if errors:
        raise SystemExit("Release blocked:\n- " + "\n- ".join(errors))
    print("Code release gate passed")


if __name__ == "__main__":
    main()
