"""Deterministic preference negatives for the optional code curriculum."""

from __future__ import annotations

import hashlib
import re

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


def mutate(answer: str, record_id: str) -> str | None:
    """Apply one reproducible bug mutation, or return None when none applies."""
    start = int(hashlib.sha256(record_id.encode()).hexdigest()[:8], 16) % len(MUTATIONS)
    for offset in range(len(MUTATIONS)):
        pattern, replacement = MUTATIONS[(start + offset) % len(MUTATIONS)]
        mutated, count = pattern.subn(replacement, answer, count=1)
        if count and mutated != answer:
            return mutated
    return None

