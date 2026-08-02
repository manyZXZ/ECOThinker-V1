"""Safe normalization and deterministic selection for code instruction data."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any

from ecothinker.data import DatasetValidationError, normalize_record

SYSTEM_PROMPT = (
    "You are ECOThinker V1 Code, an open coding assistant. Produce correct, testable, "
    "secure, maintainable code. State assumptions, preserve existing behavior, include tests "
    "when useful, and never fabricate execution results."
)

ALLOWED_LICENSES = {"Apache-2.0", "ODC-BY-1.0"}
BENCHMARK_MARKERS = (
    "humaneval/",
    "humaneval+",
    "mbpp/",
    "mbpp+",
    "swe-bench",
    "livecodebench",
)
LOW_QUALITY_MARKERS = (
    "as an ai language model",
    "i cannot assist",
    "your code here",
    "implementation goes here",
)
CODE_SIGNAL = re.compile(
    r"```|(?:^|\n)(?:diff --git|@@ -\d)|"
    r"\b(?:def|class|function|import|SELECT|CREATE TABLE|fn main)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class CodeSource:
    dataset_id: str
    license_name: str


SOURCE_REGISTRY = {
    "stindardlogic/code-generation-sft-100k": CodeSource(
        "stindardlogic/code-generation-sft-100k", "Apache-2.0"
    ),
    "ise-uiuc/Magicoder-Evol-Instruct-110K": CodeSource(
        "ise-uiuc/Magicoder-Evol-Instruct-110K", "Apache-2.0"
    ),
    "glaiveai/glaive-code-assistant-v3": CodeSource(
        "glaiveai/glaive-code-assistant-v3", "Apache-2.0"
    ),
    "bigcode/self-oss-instruct-sc2-exec-filter-50k": CodeSource(
        "bigcode/self-oss-instruct-sc2-exec-filter-50k", "ODC-BY-1.0"
    ),
}


def _conversation_pair(row: dict[str, Any]) -> tuple[str, str]:
    conversations = row.get("conversations")
    if isinstance(conversations, list):
        human = next(
            (
                item.get("value")
                for item in conversations
                if isinstance(item, dict) and item.get("from") in {"human", "user"}
            ),
            None,
        )
        assistant = next(
            (
                item.get("value")
                for item in reversed(conversations)
                if isinstance(item, dict) and item.get("from") in {"gpt", "assistant"}
            ),
            None,
        )
        if isinstance(human, str) and isinstance(assistant, str):
            return human, assistant

    candidates = (
        (row.get("question"), row.get("answer")),
        (row.get("instruction"), row.get("response")),
        (row.get("instruction"), row.get("output")),
        (row.get("prompt"), row.get("completion")),
    )
    for prompt, answer in candidates:
        if isinstance(prompt, str) and isinstance(answer, str):
            return prompt, answer
    raise DatasetValidationError("Code row has no supported instruction/answer fields")


def _reject_contamination(text: str) -> None:
    folded = text.casefold()
    marker = next((item for item in BENCHMARK_MARKERS if item in folded), None)
    if marker:
        raise DatasetValidationError(f"Benchmark contamination marker detected: {marker}")


def normalize_code_row(row: dict[str, Any], source_id: str, index: int = 0) -> dict[str, Any]:
    """Normalize one supported public code row into the project conversation schema."""
    if source_id not in SOURCE_REGISTRY:
        raise DatasetValidationError(f"Unapproved code dataset: {source_id}")
    source = SOURCE_REGISTRY[source_id]
    if source.license_name not in ALLOWED_LICENSES:
        raise DatasetValidationError(f"Disallowed dataset license: {source.license_name}")

    prompt, answer = (part.strip() for part in _conversation_pair(row))
    if not 20 <= len(prompt) <= 16_000:
        raise DatasetValidationError("Code prompt length is outside the admitted range")
    if not 30 <= len(answer) <= 30_000:
        raise DatasetValidationError("Code answer length is outside the admitted range")
    joined = f"{prompt}\n{answer}"
    _reject_contamination(joined)
    folded = answer.casefold()
    if any(marker in folded for marker in LOW_QUALITY_MARKERS):
        raise DatasetValidationError("Low-quality placeholder or refusal detected")
    if not CODE_SIGNAL.search(answer):
        raise DatasetValidationError("Answer has no code or patch signal")

    digest = hashlib.sha256(f"{source_id}\0{prompt}\0{answer}".encode()).hexdigest()
    metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    record = {
        "id": f"code-{digest[:20]}",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": answer},
        ],
        "metadata": {
            **metadata,
            "language": str(metadata.get("language", row.get("language", "code"))),
            "source_id": source_id,
            "source_row": index,
            "license": source.license_name,
            "data_kind": "code_instruction",
        },
    }
    return normalize_record(record, index)


def deterministic_rank(record: dict[str, Any], seed: int = 3407) -> int:
    """Return a stable pseudo-random rank without depending on input order."""
    payload = f"{seed}:{record['id']}".encode()
    return int(hashlib.sha256(payload).hexdigest()[:16], 16)
