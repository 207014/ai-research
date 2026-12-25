"""The frozen clean-Chinese ruler: its reading history and its course schedule.

The history is append-only and the schedule is enforced at the course boundary.
Both are contracts about evidence, so they are tested as contracts: an existing
line is never rewritten, a repeated step is a duplicate and not an error, one
broken line cannot hide the readings around it, and the ruler refuses to measure
when no handoff recorded a boundary.
"""
import json

import pytest

from brain3.clean_ruler import boundary_courses, record_course_boundary, ruler_command
from tools.clean_ruler_history import (
    HISTORY,
    READING_SCHEMA,
    append_reading,
    read_history,
    read_pending,
    reading_from_result,
)
from tools.run_clean_ruler import record, require_boundary, vocabulary_identity


def result(step=936089, ppl=1016.78):
    return {
        "schema": "brain3-chinese-clean-result",
        "checkpoint": "checkpoints/brain3.pt",
        "checkpoint_step": step,
        "eval_blocks_sha256": "32c73c46",
        "block_tokenizer_sha256": "22707eec",
        "model_tokenizer_sha256": "e2a9ac67",
        "model_vocabulary_superset_proof": {"block_vocab_size": 32000,
                                            "model_vocab_size": 128000,
                                            "pieces_with_changed_id": 0},
        "blocks_decoded_identically_under_model_vocabulary": True,
        "device": "cuda", "blocks": 32, "targets": 131040,
        "ce": 6.9244, "ppl": ppl, "no_digit_ce": 6.9200, "no_digit_ppl": 1012.28,
        "digit_target_fraction": 0.0031,
    }


def reading(step=936089, ppl=1016.78, course=25):
    return reading_from_result(result(step, ppl), course_number=course)


def test_appending_never_rewrites_the_lines_already_in_the_file(tmp_path):
    history = tmp_path / "history.jsonl"
    append_reading(reading(338254, 941.2, course=4), history)
    before = history.read_bytes()
    append_reading(reading(936089, 1016.78, course=25), history)
    after = history.read_bytes()
    assert after.startswith(before), "an earlier reading was rewritten"
    assert len(after.splitlines()) == 2
    readings, malformed = read_history(history)
    assert [row["checkpoint_step"] for row in readings] == [338254, 936089]
    assert malformed == 0


def test_a_rerun_at_the_same_step_is_appended_not_rejected(tmp_path):
    history = tmp_path / "history.jsonl"
    append_reading(reading(), history)
    append_reading(reading(), history)
    readings, malformed = read_history(history)
    assert len(readings) == 2 and malformed == 0
    assert all(row["checkpoint_step"] == 936089 for row in readings)


def test_a_malformed_line_never_stops_the_reader(tmp_path):
    history = tmp_path / "history.jsonl"
    good = json.dumps(reading(), ensure_ascii=False)
    history.write_text(
        good + "\n"
        + '{"schema": "brain3-clean-ruler-reading/v1", "ppl": \n'   # truncated append
        + "\n"
        + json.dumps({"schema": READING_SCHEMA, "ppl": 5.0}) + "\n"   # no step
        + json.dumps({"schema": "something-else", "ppl": 5.0}) + "\n",
        encoding="utf-8")
    readings, malformed = read_history(history)
    assert [row["checkpoint_step"] for row in readings] == [936089]
    assert malformed == 3


def test_a_reading_without_the_frozen_set_contract_is_refused():
    broken = result()
    del broken["model_vocabulary_superset_proof"]
    with pytest.raises(ValueError) as failure:
        reading_from_result(broken, course_number=25)
    assert "model_vocabulary_superset_proof" in str(failure.value)


def test_measuring_requires_a_recorded_course_boundary(tmp_path):
    with pytest.raises(SystemExit) as refusal:
        require_boundary({}, None, False)
    assert "course handoff" in str(refusal.value)
    assert require_boundary({}, "eval/chinese_clean/latest.json", False) == {}
    assert require_boundary({}, None, True) == {}
    assert require_boundary({"checkpoint_step": 1}, None, False)["checkpoint_step"] == 1


def test_a_handoff_records_the_boundary_and_the_command_that_measures_it(tmp_path):
    plan = {"course_number": 25, "identity": "a" * 64,
            "checkpoint": "checkpoints/brain3.pt"}
    pending = tmp_path / "pending_boundary.json"

    finished = record_course_boundary({"status": "course_complete", "global_step": 936089},
                                      plan=plan, path=pending)
    assert finished["course_number"] == 25
    assert finished["checkpoint_step"] == 936089
    assert finished["successor_course_number"] is None
    assert "run_clean_ruler.py" in finished["command"] and "--course 25" in finished["command"]

    handed_on = record_course_boundary(
        {"predecessor_course_number": 25, "course_number": 26, "global_step": 936089,
         "plan_identity": "b" * 64, "status": "course_retired"},
        plan=plan, path=pending)
    assert (handed_on["course_number"], handed_on["successor_course_number"]) == (25, 26)
    assert handed_on["successor_plan_identity"] == "b" * 64
    assert read_pending(pending)["successor_course_number"] == 26


def test_retirement_measures_the_course_it_retired(tmp_path):
    # Retire reports only the course it retired; its successor is authored
    # afterwards from the same checkpoint, so the reading belongs to that course.
    plan = {"course_number": 25, "identity": "a" * 64, "status": "course_retired"}
    output = {"status": "course_retired", "course_number": 25, "global_step": 936089}
    assert boundary_courses(output, plan) == (25, None)
    assert boundary_courses({"predecessor_course_number": 4, "course_number": 5}, plan) == (4, 5)


def test_recording_a_reading_closes_the_pending_boundary_out(tmp_path):
    history, pending = tmp_path / "history.jsonl", tmp_path / "pending_boundary.json"
    boundary = {"checkpoint_step": 936089, "course_number": 25, "command": "python x"}
    summary = record(result(), course=25, history_path=history, boundary=boundary,
                     boundary_path=pending)
    assert summary["status"] == "recorded" and summary["readings"] == 1
    closed = read_pending(pending)
    assert closed["measured_checkpoint_step"] == 936089
    assert closed["command"] == "python x", "closing a boundary must not lose the request"


def test_a_reading_at_the_wrong_step_is_kept_and_flagged(tmp_path):
    history, pending = tmp_path / "history.jsonl", tmp_path / "pending_boundary.json"
    summary = record(result(700000), course=25, history_path=history,
                     boundary={"checkpoint_step": 936089}, boundary_path=pending)
    assert "not the boundary reading" in summary["warning"]
    assert len(read_history(history)[0]) == 1, "a real measurement is never discarded"


def test_a_reading_from_before_the_vocabulary_repair_keeps_the_equality_proof():
    # The step 338,254 result predates the 128k repair and carries neither
    # tokenizer field; its own gate had proved the two vocabularies identical.
    old = {"checkpoint_step": 338254, "ppl": 941.2, "ce": 6.8472, "no_digit_ppl": 937.17,
           "eval_blocks_sha256": "32c73c46", "blocks": 32, "targets": 131040}
    model_tokenizer, proof = vocabulary_identity(old)
    assert model_tokenizer == "22707eecb39977d117452ab20710fe6d17cb4c2fdf13066d4b69f569ef25ee6c"
    assert proof["model_vocab_size"] == proof["block_vocab_size"] == 32000


def test_ruler_command_names_the_ruler_and_the_course():
    command = ruler_command(26, checkpoint="checkpoints/brain3.pt", device="cuda")
    assert "tools/run_clean_ruler.py" in command
    assert "--course 26" in command and "--device cuda" in command


def test_the_repository_history_carries_both_real_readings():
    readings, malformed = read_history(HISTORY)
    assert malformed == 0
    steps = [row["checkpoint_step"] for row in readings]
    assert 338254 in steps and 936089 in steps
    for row in readings:
        assert row["schema"] == READING_SCHEMA
        assert row["eval_blocks_sha256"].startswith("32c73c46"), "the frozen blocks moved"
        assert row["model_vocabulary_superset_proof"]
        assert row["course_number"] in (4, 25)
        assert row["migrated"] is True, "both shipped readings were back-filled"
