from scripts.check_code_release import validate


def valid_report():
    return {
        "base_model": "Qwen/Qwen3.5-4B",
        "scores": {
            "humaneval_plus": {"base_pass_at_1": 0.5, "adapter_pass_at_1": 0.51},
            "mbpp_plus": {"base_pass_at_1": 0.6, "adapter_pass_at_1": 0.6},
        },
        "security_regression": False,
        "sandboxed_execution": True,
        "dataset_manifest_sha256": "abc123",
    }


def test_accepts_non_regressing_adapter():
    assert validate(valid_report()) == []


def test_blocks_benchmark_regression():
    report = valid_report()
    report["scores"]["mbpp_plus"]["adapter_pass_at_1"] = 0.59
    assert any("regressed" in error for error in validate(report))


def test_blocks_wrong_base_model():
    report = valid_report()
    report["base_model"] = "different/model"
    assert any("base_model" in error for error in validate(report))
