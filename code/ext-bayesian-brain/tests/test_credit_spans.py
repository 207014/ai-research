import json
from copy import deepcopy

import pytest

from tools.build_credit_spans import convert, declare_credit_spans


def _event(event_id, role, content="x", train_target=False):
    return {"event_id": event_id, "role": role, "content": content,
            "session_id": "s1", "observed_time": "t0",
            "train_target": train_target}


def test_question_to_answer_spans_do_not_touch_event_content():
    row = {"sample_id": "a", "events": [
        _event("u1", "user", "记住三千。"),
        _event("a1", "assistant", "好。", True),
        _event("u2", "user", "预算多少？"),
        _event("a2", "assistant", "三千。", True),
    ]}
    out = declare_credit_spans(row, allow_question_fallback=True)
    assert out["credit_spans"] == [
        {"start_event_id": "u1", "target_event_id": "a1"},
        {"start_event_id": "u2", "target_event_id": "a2"},
    ]
    assert out["credit_span_source"] == "development_question_fallback"
    assert out["events"] == row["events"]


def test_adjacent_targets_merge_and_unpaired_target_is_reported():
    row = {"sample_id": "b", "events": [
        _event("a0", "assistant", "先说话。", True),
        _event("u1", "user", "问题？"),
        _event("a1", "assistant", "一。", True),
        _event("a2", "assistant", "二。", True),
        _event("t1", "tool", "查询结果。"),
        _event("a3", "assistant", "三。", True),
    ]}
    out = declare_credit_spans(row, allow_question_fallback=True)
    assert out["unpaired_targets"] == ["a0"]
    assert out["credit_spans"] == [
        {"start_event_id": "u1", "target_event_id": "a2"},
        {"start_event_id": "t1", "target_event_id": "a3"},
    ]


def test_every_declared_span_resolves_to_real_events():
    row = {"sample_id": "c", "events": [
        _event("u1", "user"), _event("a1", "assistant", train_target=True),
    ]}
    out = declare_credit_spans(row, allow_question_fallback=True)
    ids = {event["event_id"] for event in out["events"]}
    for span in out["credit_spans"]:
        assert span["start_event_id"] in ids
        assert span["target_event_id"] in ids


def test_duplicate_event_ids_are_rejected_without_rewriting_references():
    row = {"sample_id": "d", "events": [
        _event("u1", "user", "a"),
        _event("u1", "user", "b"),
        _event("a1", "assistant", "c", True),
    ]}
    original = deepcopy(row)
    with pytest.raises(ValueError, match="duplicate event id"):
        declare_credit_spans(row)
    assert row == original


def test_explicit_credit_start_overrides_the_nearest_question():
    row = {"sample_id": "explicit", "events": [
        _event("u1", "user", "项目最初的目标。"),
        _event("u2", "user", "后面补充一句。"),
        dict(_event("a1", "assistant", "回答。", True)),
    ]}
    row["events"][2]["credit_start_event_id"] = "u1"
    out = declare_credit_spans(row)
    assert out["credit_spans"] == [
        {"start_event_id": "u1", "target_event_id": "a1"}]
    assert out["credit_span_source"] == "explicit_dependency"


def test_unlabelled_row_keeps_full_history_without_claiming_verified_dependency():
    row = {"sample_id": "unlabeled", "events": [
        _event("u1", "user", "记住三千"),
        _event("u2", "user", "预算多少"),
        _event("a1", "assistant", "三千", True),
    ]}
    row["credit_spans"] = [{"start_event_id": "u2", "target_event_id": "a1"}]
    row["credit_span_source"] = "question_to_answer_declared"
    row["credit_dependency_verified"] = True
    original = deepcopy(row)
    result = declare_credit_spans(row)
    assert result["credit_spans"] == [
        {"start_event_id": "u1", "target_event_id": "a1"}]
    assert result["credit_span_source"] == "conservative_full_history"
    assert result["credit_dependency_verified"] is False
    assert result["events"] == original["events"]
    assert row == original


def test_mixed_explicit_and_unknown_credit_keeps_whole_row_and_annotations():
    row = {"sample_id": "mixed", "events": [
        _event("u1", "user"), _event("a1", "assistant", train_target=True),
        _event("u2", "user"), _event("a2", "assistant", train_target=True),
        _event("tail", "tool"),
    ]}
    row["events"][1]["credit_start_event_id"] = "u1"
    result = declare_credit_spans(row)
    assert result["credit_spans"] == [
        {"start_event_id": "u1", "target_event_id": "tail"}]
    assert result["credit_span_source"] == "conservative_full_history"
    assert result["events"][1]["credit_start_event_id"] == "u1"


@pytest.mark.parametrize("start", ["missing", "tail", "", 123])
def test_invalid_explicit_start_is_rejected_even_with_unlabelled_targets(start):
    row = {"events": [
        _event("u1", "user"), _event("a1", "assistant", train_target=True),
        _event("a2", "assistant", train_target=True), _event("tail", "user"),
    ]}
    row["events"][1]["credit_start_event_id"] = start
    with pytest.raises(ValueError, match="credit start"):
        declare_credit_spans(row)


def test_overlapping_explicit_spans_merge_without_losing_credit():
    row = {"events": [
        _event("u1", "user"), _event("u2", "user"),
        {**_event("a1", "assistant", train_target=True),
         "credit_start_event_id": "u1"},
        {**_event("a2", "assistant", train_target=True),
         "credit_start_event_id": "u2"},
    ]}
    result = declare_credit_spans(row)
    assert result["credit_spans"] == [
        {"start_event_id": "u1", "target_event_id": "a2"}]
    assert result["credit_span_source"] == "explicit_dependency"
    assert result["credit_dependency_verified"] is False


def test_failed_conversion_preserves_existing_output_and_input(tmp_path):
    source = tmp_path / "source.jsonl"
    target = tmp_path / "prepared.jsonl"
    bad = {"events": [_event("e1", "user"), _event("e1", "assistant", train_target=True)]}
    original = json.dumps(bad).encode()
    source.write_bytes(original)
    target.write_text("prior prepared data", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        convert(source, target)
    assert target.read_text(encoding="utf-8") == "prior prepared data"
    assert source.read_bytes() == original
    assert not list(tmp_path.glob("*.tmp"))
    with pytest.raises(ValueError, match="input and output must differ"):
        convert(source, source)
