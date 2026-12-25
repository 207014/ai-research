import json

import pytest

from integrated_subject import IntegratedSubject
from subject_reading_runtime import CheckpointError, SubjectReadingRuntime


class Cortex:
    def __init__(self, calls, fail_at=None):
        self.calls = calls
        self.fail_at = fail_at

    def perceive(self, event, state):
        self.calls.append(event)
        if self.fail_at is not None and len(self.calls) == self.fail_at:
            raise RuntimeError("organ unavailable")
        return {"content": event.content}

    def snapshot(self):
        return {"fail_at": self.fail_at}

    def restore(self, state):
        self.fail_at = state["fail_at"]

    def express(self, intent, state):
        return {"source": "internal_expression", "content": "reply"}


def make_subject(calls, fail_at=None, subject_id="reader"):
    return IntegratedSubject(subject_id, {"language_cortex": Cortex(calls, fail_at)})


def test_short_book_preserves_character_events_and_commits_one_transaction_per_chunk(tmp_path):
    book = tmp_path / "book.txt"
    book.write_text("甲乙。\n丙", encoding="utf-8")
    calls = []
    subject = make_subject(calls)
    result = SubjectReadingRuntime(subject, chunk_size=2).read(book)
    assert result.status == "COMPLETED"
    assert [event.content for event in calls] == list(result.document.text)
    assert [event.source for event in result.events] == ["book"] * len(result.document.text)
    assert [event.role for event in result.events] == ["perception"] * len(result.document.text)
    assert [event.sequence for event in result.events] == list(range(1, len(result.document.text) + 1))
    assert result.cursor.next_sequence == len(result.document.text)
    # TextSense remains per-character, while the 6 events use 3 subject revisions.
    assert [event.revision for event in result.events] == [1, 1, 2, 2, 3, 3]
    assert len({event.transaction_id for event in result.events[:2]}) == 1
    assert len({event.transaction_id for event in result.events[2:4]}) == 1
    assert len({event.transaction_id for event in result.events[4:]}) == 1
    assert subject.revision == 3
    assert subject.cursors[result.document.stream_id] == result.cursor.next_sequence
    text_events = list(result.document.iter_events())
    assert result.events[0].metadata["text_event"]["event_type"] == "character"
    assert result.events[0].metadata["text_event"]["document_boundary"] == {"start": 0, "end": len(result.document.text)}
    assert [event.metadata["text_event"]["sequence"] for event in result.events] == [event.sequence for event in text_events]
    assert [event.metadata["text_event"]["content_sha256"] for event in result.events] == [result.content_sha256] * len(text_events)
    assert [event.metadata["text_event"]["paragraph_boundary"] for event in result.events] == [event.paragraph_boundary.to_dict() for event in text_events]
    assert [event.metadata["text_event"]["sentence_boundary"] for event in result.events] == [event.sentence_boundary.to_dict() for event in text_events]


def test_chunk_size_uses_one_subject_transaction_per_contiguous_chunk(tmp_path):
    book = tmp_path / "book.txt"
    book.write_text("abcd", encoding="utf-8")
    subject = make_subject([])
    original_tick = subject.tick
    calls = []

    def recording_tick(*args, **kwargs):
        calls.append((args, kwargs))
        return original_tick(*args, **kwargs)

    subject.tick = recording_tick
    result = SubjectReadingRuntime(subject, chunk_size=2).read(book)

    assert result.status == "COMPLETED"
    assert len(calls) == 2
    assert all(not args and set(kwargs) == {"events"} for args, kwargs in calls)
    assert [len(kwargs["events"]) for _, kwargs in calls] == [2, 2]
    assert [[event.sequence for event in kwargs["events"]] for _, kwargs in calls] == [[1, 2], [3, 4]]
    assert [event.content for event in result.events] == list("abcd")


def test_checkpoint_restore_continues_exact_cursor_and_revision(tmp_path):
    book = tmp_path / "book.txt"
    book.write_text("abcdef", encoding="utf-8")
    calls = []
    subject = make_subject(calls, fail_at=3)
    runtime = SubjectReadingRuntime(subject, chunk_size=2)
    failed = runtime.read(book)
    assert failed.status == "FAILED"
    # The second chunk fails on its first organ call, so the whole chunk rolls back.
    assert failed.cursor.next_sequence == 2
    assert subject.revision == 1
    assert subject.cursors[next(iter(subject.cursors))] == 2
    checkpoint = tmp_path / "checkpoint.json"
    runtime.save(checkpoint)

    # The organ can recover; restore requires the subject revision/cursor to
    # agree with the durable runtime checkpoint before any new tick happens.
    subject.organs["language_cortex"].fail_at = None
    restored = SubjectReadingRuntime.restore(checkpoint, subject, chunk_size=3)
    result = restored.read(book)
    assert result.status == "COMPLETED"
    assert [event.content for event in result.events] == list("cdef")
    assert [event.revision for event in result.events] == [2, 2, 2, 3]
    assert subject.revision == 3
    assert subject.cursors[next(iter(subject.cursors))] == 6
    assert restored.cursor.next_sequence == 6


def test_checkpoint_rejects_path_hash_and_subject_mismatch(tmp_path):
    book = tmp_path / "book.txt"
    other = tmp_path / "other.txt"
    book.write_text("abc", encoding="utf-8")
    other.write_text("abc", encoding="utf-8")
    subject = make_subject([])
    runtime = SubjectReadingRuntime(subject)
    runtime.read(book)
    checkpoint = tmp_path / "checkpoint.json"
    runtime.save(checkpoint)
    with pytest.raises(CheckpointError):
        SubjectReadingRuntime.restore(checkpoint, make_subject([], subject_id="other"))

    payload = json.loads(checkpoint.read_text(encoding="utf-8"))
    payload["checkpoint"]["path"] = str(other.resolve())
    checkpoint.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(CheckpointError):
        SubjectReadingRuntime.restore(checkpoint, subject)

    # Runtime itself also rejects a changed file when resuming.
    runtime.save(checkpoint)
    runtime2 = SubjectReadingRuntime.restore(checkpoint, subject)
    other.write_text("abd", encoding="utf-8")
    assert runtime2.read(other).status == "FAILED"


def test_inconclusive_stops_without_completion_and_without_later_ticks(tmp_path):
    book = tmp_path / "book.txt"
    book.write_text("abcd", encoding="utf-8")
    calls = []
    subject = make_subject(calls, fail_at=2)
    result = SubjectReadingRuntime(subject).read(book)
    assert result.status == "FAILED"
    assert not result.success and not result.completed
    assert len(calls) == 2
    assert subject.revision == 1
    assert subject.cursors[next(iter(subject.cursors))] == 1
    assert result.cursor.next_sequence == 1


def test_missing_language_cortex_fails_strictly(tmp_path):
    book = tmp_path / "book.txt"
    book.write_text("x", encoding="utf-8")
    subject = IntegratedSubject("no-organ", {})
    result = SubjectReadingRuntime(subject).read(book)
    assert result.status == "FAILED"
    assert subject.revision == 0
    assert dict(subject.cursors) == {}


def test_duplicate_event_replay_is_idempotent(tmp_path):
    book = tmp_path / "book.txt"
    book.write_text("xy", encoding="utf-8")
    calls = []
    subject = make_subject(calls)
    runtime = SubjectReadingRuntime(subject)
    result = runtime.read(book)
    revision = subject.revision
    duplicate = subject.tick(result.events[0])
    assert duplicate.status == "COMMITTED"
    assert subject.revision == revision
    assert subject.cursors[next(iter(subject.cursors))] == 2
    assert [event.content for event in calls] == ["x", "y"]


def test_user_correction_and_expression_are_thin_subject_calls():
    calls = []
    runtime = SubjectReadingRuntime(make_subject(calls))
    assert runtime.submit_user_text("u").status == "COMMITTED"
    assert runtime.submit_correction("c").status == "COMMITTED"
    assert runtime.express_and_readback("q").status == "COMMITTED"
    assert [event.source for event in runtime.subject.journal] == ["user", "user", "user", "self"]
    assert runtime.subject.journal[1].role == "correction"
    assert runtime.subject.journal[3].role == "expression_feedback"
