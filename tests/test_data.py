from ecothinker.data import DatasetValidationError, normalize_record, stable_split, validate_records


def test_normalizes_text_to_qwen_content_items():
    record = {
        "id": "one",
        "messages": [
            {"role": "user", "content": "Merhaba"},
            {"role": "assistant", "content": "Merhaba!"},
        ],
    }
    normalized = normalize_record(record)
    assert normalized["messages"][0]["content"] == [{"type": "text", "text": "Merhaba"}]


def test_rejects_possible_hugging_face_token():
    record = {
        "messages": [
            {"role": "user", "content": "hf_123456789012345678901234"},
            {"role": "assistant", "content": "secret"},
        ]
    }
    try:
        normalize_record(record)
    except DatasetValidationError as exc:
        assert "secret" in str(exc).lower()
    else:
        raise AssertionError("Secret-like data must be rejected")


def test_exact_duplicates_are_removed():
    row = {
        "messages": [
            {"role": "user", "content": "A"},
            {"role": "assistant", "content": "B"},
        ]
    }
    normalized, report = validate_records([row, row])
    assert len(normalized) == 1
    assert report.duplicate_records == 1


def test_source_split_is_stable():
    assert stable_split("source-42") == stable_split("source-42")

