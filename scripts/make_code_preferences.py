#!/usr/bin/env python
"""Create deterministic chosen/rejected code pairs without executing untrusted code."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

MUTATIONS = (
    (re.compile(r"(?<![<>=!])<=(?!=)"), "<"),
    (re.compile(r"(?<![<>=!])>=(?!=)"), ">"),
    (re.compile(r"\bTrue\b"), "False"),
    (re.compile(r"\bFalse\b"), "True"),
    (
        re.compile(r"\breturn\s+([^\n]+)"),
        "return None  # intentionally incorrect preference negative",
    ),
)


def _text(message: dict) -> str:
    content = message["content"]
    if isinstance(content, str):
        return content
    return "\n".join(item["text"] for item in content if item.get("type") == "text")


def mutate(answer: str, record_id: str) -> str | None:
    start = int(hashlib.sha256(record_id.encode()).hexdigest()[:8], 16) % len(MUTATIONS)
    for offset in range(len(MUTATIONS)):
        pattern, replacement = MUTATIONS[(start + offset) % len(MUTATIONS)]
        mutated, count = pattern.subn(replacement, answer, count=1)
        if count and mutated != answer:
            return mutated
    return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--limit", type=int, default=1200)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    written = 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with (
        args.input.open(encoding="utf-8") as source,
        args.output.open("w", encoding="utf-8") as target,
    ):
        for line in source:
            record = json.loads(line)
            user = next(_text(item) for item in record["messages"] if item["role"] == "user")
            chosen = _text(record["messages"][-1])
            rejected = mutate(chosen, record["id"])
            if rejected is None:
                continue
            pair = {
                "id": f"pref-{record['id']}",
                "prompt": user,
                "chosen": chosen,
                "rejected": rejected,
                "metadata": {
                    **record["metadata"],
                    "data_kind": "synthetic_code_preference",
                    "negative_generation": "deterministic_single_bug_mutation",
                },
            }
            target.write(json.dumps(pair, ensure_ascii=False) + "\n")
            written += 1
            if written >= args.limit:
                break
    print(json.dumps({"records": written, "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
