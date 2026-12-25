"""Minimal local teaching collector: one runtime and no trainer."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.test_runtime_loop import make_runtime
from tools.teach_dialogue import collect_experience


def test_dry_run_does_not_load_or_write_runtime(tmp_path: Path):
    output = tmp_path / "rows.jsonl"
    row = collect_experience(
        question="问题", attempt="暂时不知道", feedback="老师纠正", target="正确答案",
        output_path=output, dry_run=True)

    assert row["schema"] == "brain3-local-teaching/v1"
    assert row["teaching"]["dry_run"] is True
    assert row["teaching"]["parameter_update"] is False
    assert not output.exists()
    assert not (tmp_path / "memory.db").exists()
    assert [event["train_target"] for event in row["events"]] == [
        False, False, False, True]


def test_collects_same_runtime_events_without_parameter_or_store_mutation(tmp_path: Path):
    runtime, tokenizer, model, _unused = make_runtime(tmp_path)
    output = tmp_path / "rows.jsonl"
    before = {name: value.detach().clone() for name, value in model.named_parameters()}
    row = collect_experience(
        question="多少个", attempt="我不确定",
        feedback="老师说答案是2个", target="答案是2个",
        runtime=runtime, output_path=output, snapshot_path=tmp_path / "live.pt")

    assert row["teaching"]["parameter_update"] is False
    assert row["teaching"]["checkpoint_written"] is False
    assert row["teaching"]["runtime_event_count"] == 4
    assert row["teaching"]["memory_version"] is None
    assert row["teaching"]["memory_store_uuid"] is None
    assert row["teaching"]["recalled_evidence_ids"] == []
    assert (tmp_path / "live.pt").is_file()
    assert not (tmp_path / "memory.db").exists()
    assert all((model.state_dict()[name] == value).all()
               for name, value in before.items())
    saved = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert len(saved) == 1
    assert saved[0]["events"][-1]["train_target"] is True
    assert saved[0]["events"][1]["train_target"] is False
    from brain3.dialogue_training import IGNORE, stream_tokens_and_labels

    ids, labels = stream_tokens_and_labels(tokenizer, saved[0])
    supervised = [token for token, label in zip(ids, labels) if label != IGNORE]
    expected = list(tokenizer.encode("答案是2个").ids) + [4]
    assert supervised == expected
    assert runtime.event_tick == 4
    assert runtime.latest_observation.text == "答案是2个"
    manifest = json.loads(
        (tmp_path / "rows.jsonl.manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema"] == "brain3-local-teaching-manifest/v1"
    assert manifest["row_count"] == 1
    assert manifest["last_experience_id"] == row["sample_id"]
    assert len(manifest["last_row_sha256"]) == 64
    assert len(manifest["snapshot_sha256"]) == 64


def test_row_append_without_matching_snapshot_is_fail_closed(tmp_path: Path,
                                                              monkeypatch):
    runtime, _tokenizer, _model, _unused = make_runtime(tmp_path)
    output = tmp_path / "rows.jsonl"
    snapshot = tmp_path / "live.pt"
    collect_experience(
        question="第一课", attempt="不知道", feedback="改成二", target="二",
        runtime=runtime, output_path=output, snapshot_path=snapshot)

    def failed_save(_path):
        raise OSError("simulated snapshot failure")

    monkeypatch.setattr(runtime, "save", failed_save)
    with pytest.raises(OSError, match="simulated snapshot failure"):
        collect_experience(
            question="第二课", attempt="不知道", feedback="改成三", target="三",
            runtime=runtime, output_path=output, snapshot_path=snapshot)
    assert len(output.read_text(encoding="utf-8").splitlines()) == 2
    snapshot.unlink()

    runtime2, _tokenizer, _model, _unused = make_runtime(tmp_path)
    with pytest.raises(RuntimeError, match="teaching row exists but matching runtime snapshot"):
        collect_experience(
            question="恢复", attempt="", feedback="等待修复", target="等待修复",
            runtime=runtime2, output_path=output, snapshot_path=snapshot)


def test_fact_annotation_must_match_feedback_source_span(tmp_path: Path):
    with pytest.raises(ValueError, match="source span"):
        collect_experience(
            question="问题", attempt="", feedback="答案是2个", target="答案是2个",
            output_path=tmp_path / "rows.jsonl", dry_run=True,
            fact_annotations=[{
                "entity": "x", "attribute": "count", "value": "3个",
                "source_start": 3, "source_end": 5,
                "annotation_source": "teacher",
            }])
