import json
from pathlib import Path

from tools.run_stage_language_metrics import build_commands, validate_outputs


def test_build_commands_targets_the_two_expected_files(tmp_path):
    commands = build_commands("python", tmp_path, checkpoint=tmp_path / "brain3.pt",
                              tokenizer=tmp_path / "tok.json", output_dir=tmp_path / "after",
                              device="cuda", smoke_limit=5)
    assert commands[0][2] == "tools/evaluate_chinese_clean.py"
    assert str(tmp_path / "after" / "clean_ruler_result.json") in commands[0]
    assert commands[1][2] == "tools/run_foundation_competency_battery.py"
    assert str(tmp_path / "after" / "competency_battery.json") in commands[1]
    assert commands[1][-2:] == ["--limit", "5"]


def test_validate_outputs_requires_both_metric_keys(tmp_path):
    (tmp_path / "clean_ruler_result.json").write_text(
        json.dumps({"ce": 7.4, "checkpoint": "brain3.pt", "checkpoint_step": 10}),
        encoding="utf-8")
    (tmp_path / "competency_battery.json").write_text(
        json.dumps({"overall_accuracy": 0.5}), encoding="utf-8")
    summary = validate_outputs(tmp_path)
    assert summary["clean_ce"] == 7.4
    assert summary["competency_accuracy"] == 0.5


def test_validate_outputs_fails_closed_on_missing_files(tmp_path):
    import pytest

    with pytest.raises(FileNotFoundError):
        validate_outputs(tmp_path)
