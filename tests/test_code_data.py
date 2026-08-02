import pytest

from ecothinker.code_data import deterministic_rank, normalize_code_row
from ecothinker.data import DatasetValidationError


def test_normalizes_glaive_pair():
    row = {
        "question": "Write a Python function that adds two integers and include a test.",
        "answer": "```python\ndef add(a: int, b: int) -> int:\n    return a + b\n```",
    }
    item = normalize_code_row(row, "glaiveai/glaive-code-assistant-v3", 7)
    assert item["messages"][-1]["role"] == "assistant"
    assert item["metadata"]["license"] == "Apache-2.0"


def test_normalizes_sharegpt_pair():
    row = {
        "conversations": [
            {"from": "human", "value": "Create a typed function that reverses a string."},
            {
                "from": "gpt",
                "value": "```python\ndef reverse(value: str) -> str:\n    return value[::-1]\n```",
            },
        ]
    }
    item = normalize_code_row(row, "stindardlogic/code-generation-sft-100k")
    assert "reverse" in item["messages"][-1]["content"][0]["text"]


def test_rejects_benchmark_contamination():
    row = {
        "question": "Solve HumanEval/0 and return the implementation.",
        "answer": "```python\ndef has_close_elements(values, threshold):\n    return False\n```",
    }
    with pytest.raises(DatasetValidationError, match="contamination"):
        normalize_code_row(row, "glaiveai/glaive-code-assistant-v3")


def test_rejects_unapproved_source():
    row = {
        "question": "Write a complete Python sorting function.",
        "answer": "```python\npass\n```",
    }
    with pytest.raises(DatasetValidationError, match="Unapproved"):
        normalize_code_row(row, "unknown/dataset")


def test_rank_is_stable():
    record = {"id": "code-example"}
    assert deterministic_rank(record) == deterministic_rank(record)
