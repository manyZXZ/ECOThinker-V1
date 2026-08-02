#!/usr/bin/env python
"""Fail closed unless the code adapter matches or improves the untouched base."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ecothinker.code_release import validate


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
