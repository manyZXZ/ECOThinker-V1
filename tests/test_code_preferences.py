from scripts.make_code_preferences import mutate


def test_mutation_is_deterministic_and_changes_one_bug_signal():
    answer = "def clamp(x):\n    return x <= 10\n"
    first = mutate(answer, "record-1")
    second = mutate(answer, "record-1")
    assert first == second
    assert first != answer


def test_unmutable_answer_is_skipped():
    assert mutate("print('hello')", "record-2") is None

