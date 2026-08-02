"""Validation and normalization for ECOThinker conversational datasets."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

ALLOWED_ROLES = {"system", "user", "assistant"}
SECRET_PATTERNS = (
    re.compile(r"hf_[A-Za-z0-9]{20,}"),
    re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}"),
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
)


class DatasetValidationError(ValueError):
    """Raised when a dataset record cannot safely be used for training."""


@dataclass(frozen=True)
class DatasetReport:
    records: int
    messages: int
    roles: dict[str, int]
    languages: dict[str, int]
    duplicate_records: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "records": self.records,
            "messages": self.messages,
            "roles": self.roles,
            "languages": self.languages,
            "duplicate_records": self.duplicate_records,
        }


def _text_from_content(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if not isinstance(part, dict):
                raise DatasetValidationError("Message content items must be objects")
            if part.get("type") == "text" and isinstance(part.get("text"), str):
                parts.append(part["text"].strip())
        return "\n".join(piece for piece in parts if piece)
    raise DatasetValidationError("Message content must be a string or a content-item list")


def _normalized_content(content: Any) -> list[dict[str, str]]:
    text = _text_from_content(content)
    if not text:
        raise DatasetValidationError("Messages cannot have empty text")
    return [{"type": "text", "text": text}]


def _contains_secret(text: str) -> bool:
    return any(pattern.search(text) for pattern in SECRET_PATTERNS)


def normalize_record(record: dict[str, Any], index: int = 0) -> dict[str, Any]:
    """Return a canonical Qwen3.5 text conversation or raise a precise error."""
    if not isinstance(record, dict):
        raise DatasetValidationError(f"Record {index}: expected an object")
    raw_messages = record.get("messages")
    if not isinstance(raw_messages, list) or len(raw_messages) < 2:
        raise DatasetValidationError(f"Record {index}: messages must contain at least 2 items")

    messages: list[dict[str, Any]] = []
    roles: list[str] = []
    for message_index, message in enumerate(raw_messages):
        if not isinstance(message, dict):
            raise DatasetValidationError(
                f"Record {index}, message {message_index}: expected an object"
            )
        role = message.get("role")
        if role not in ALLOWED_ROLES:
            raise DatasetValidationError(
                f"Record {index}, message {message_index}: unsupported role {role!r}"
            )
        content = _normalized_content(message.get("content"))
        text = _text_from_content(content)
        if _contains_secret(text):
            raise DatasetValidationError(
                f"Record {index}, message {message_index}: possible secret detected"
            )
        messages.append({"role": role, "content": content})
        roles.append(role)

    if "user" not in roles or "assistant" not in roles:
        raise DatasetValidationError(f"Record {index}: requires user and assistant messages")
    if roles[-1] != "assistant":
        raise DatasetValidationError(f"Record {index}: final message must be assistant")
    if roles.count("system") > 1 or ("system" in roles and roles[0] != "system"):
        raise DatasetValidationError(
            f"Record {index}: system message is optional but must occur once at the beginning"
        )

    metadata = record.get("metadata") or {}
    if not isinstance(metadata, dict):
        raise DatasetValidationError(f"Record {index}: metadata must be an object")
    language = metadata.get("language", "unknown")
    source_id = metadata.get("source_id", record.get("id", f"record-{index}"))
    license_name = metadata.get("license", "unknown")

    return {
        "id": str(record.get("id", f"record-{index}")),
        "messages": messages,
        "metadata": {
            **metadata,
            "language": str(language),
            "source_id": str(source_id),
            "license": str(license_name),
        },
    }


def canonical_hash(record: dict[str, Any]) -> str:
    payload = json.dumps(record["messages"], ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def validate_records(
    records: Iterable[dict[str, Any]],
) -> tuple[list[dict[str, Any]], DatasetReport]:
    normalized: list[dict[str, Any]] = []
    roles: Counter[str] = Counter()
    languages: Counter[str] = Counter()
    seen: set[str] = set()
    duplicates = 0

    for index, record in enumerate(records):
        item = normalize_record(record, index)
        digest = canonical_hash(item)
        if digest in seen:
            duplicates += 1
            continue
        seen.add(digest)
        normalized.append(item)
        roles.update(message["role"] for message in item["messages"])
        languages.update([item["metadata"]["language"]])

    if not normalized:
        raise DatasetValidationError("Dataset has no valid unique records")

    report = DatasetReport(
        records=len(normalized),
        messages=sum(len(item["messages"]) for item in normalized),
        roles=dict(sorted(roles.items())),
        languages=dict(sorted(languages.items())),
        duplicate_records=duplicates,
    )
    return normalized, report


def stable_split(source_id: str, train_pct: int = 90, validation_pct: int = 5) -> str:
    """Assign all records from one source to the same deterministic split."""
    if train_pct <= 0 or validation_pct < 0 or train_pct + validation_pct >= 100:
        raise ValueError("Split percentages must leave a non-empty test partition")
    bucket = int(hashlib.sha256(source_id.encode("utf-8")).hexdigest()[:8], 16) % 100
    if bucket < train_pct:
        return "train"
    if bucket < train_pct + validation_pct:
        return "validation"
    return "test"
