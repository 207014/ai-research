"""Tests for the dialogue memory writer/recall bridge and scale-aware budgets."""
from __future__ import annotations

import pytest

from brain3.dialogue_memory import extract_facts, recall_for_text, write_dialogue_facts
from brain3.learning_stages import LearningStage
from brain3.persistent_memory import (
    PersistentMemoryStore, scaled_retrieval_budgets, scaled_view,
)

TOKENIZER_SHA = "b" * 64


class CharTokenizer:
    class _Encoding:
        def __init__(self, ids):
            self.ids = ids

    def encode(self, text):
        return self._Encoding([(ord(char) % 200) + 10 for char in text])


def samples():
    return [
        {"sample_id": "d1", "events": [
            {"event_id": "e1", "role": "user",
             "content": "这次稿子字数要 1500 到 1800 字，周五下午三点前给我"},
            {"event_id": "e2", "role": "assistant", "content": "好。"}]},
        {"sample_id": "d2", "events": [
            {"event_id": "e1", "role": "user",
             "content": "预算三万五，地点在朝阳区，2027年3月5日见面"}]},
        {"sample_id": "d3", "events": [
            {"event_id": "e1", "role": "user", "content": "今天好累，不想说话"}]},
    ]


def test_scaled_budgets_reproduce_measured_configurations():
    small = scaled_retrieval_budgets(400)
    assert small == {"max_sqlite_vm_steps": 1_000_000,
                     "max_postings_per_token": 512,
                     "max_candidates": 64}
    million = scaled_retrieval_budgets(1_000_000)
    assert million == {"max_sqlite_vm_steps": 12_000_000,
                       "max_postings_per_token": 8192,
                       "max_candidates": 512}
    half = scaled_retrieval_budgets(500_000)
    assert half == {"max_sqlite_vm_steps": 6_000_000,
                    "max_postings_per_token": 4096,
                    "max_candidates": 256}
    assert scaled_retrieval_budgets(200_000)["max_sqlite_vm_steps"] >= 2_400_000


def test_extract_facts_is_conservative():
    facts = extract_facts("字数 1500 到 1800 字，周五下午三点开会，2027年3月5日交")
    values = {fact["value"] for fact in facts}
    assert any("1500" in value for value in values)
    assert any("周五" in value for value in values)
    assert any("2027年3月5日" in value for value in values)
    assert extract_facts("今天好累，不想说话") == []


def test_write_dialogue_facts_chunks_and_recalls(tmp_path):
    store = PersistentMemoryStore(tmp_path / "m.db", create=True)
    try:
        result = write_dialogue_facts(
            store, samples(), CharTokenizer(), tokenizer_sha256=TOKENIZER_SHA,
            partition="dialogue", batch=2)
        assert result["facts"] >= 3
        # One call publishes one version even when staging uses several chunks;
        # a late chunk failure must not expose half of the source event.
        assert result["transactions"] == 1
        assert store.latest_version == result["transactions"]
        assert store.visible_evidence_count(
            partitions=("dialogue",), observed_through=10 ** 9) == result["facts"]

        candidates = recall_for_text(
            store, CharTokenizer(), "字数要求是多少？周五几点？",
            partitions=("dialogue",), observed_through=10 ** 9)
        assert candidates, "recall must find at least one written fact"

        view = scaled_view(store, partitions=("dialogue",), observed_through=10 ** 9)
        assert view.max_candidates == 64  # 小库用默认预算
        texts = [row[0] for row in store.connection.execute(
            "SELECT text FROM evidence_objects").fetchall()]
        # Evidence keeps the source clause: a natural question shares words with
        # it (the old compact "kind=value" form made every recall miss).
        assert any("1500" in text for text in texts)
        assert all(text.strip() for text in texts)
    finally:
        store.close()


def test_writer_refuses_foundation_stage(tmp_path):
    store = PersistentMemoryStore(tmp_path / "m.db", create=True)
    try:
        with pytest.raises(Exception):
            write_dialogue_facts(
                store, samples(), CharTokenizer(), tokenizer_sha256=TOKENIZER_SHA,
                stage=LearningStage.FOUNDATION_PRETRAINING)
    finally:
        store.close()


def test_memory_block_is_the_same_serialisation_for_course_and_probe():
    """记忆证据块必须训练/评测同源：prompt = 训练 tokens + 助手前缀。"""
    from brain3.dialogue_training import (
        ASSISTANT_PREFIX, encode_dialogue_prompt, memory_evidence_texts,
        stream_tokens_and_labels,
    )

    tokenizer = CharTokenizer()
    row = {
        "user_id": "u1",
        "sessions": [{"session_id": "s1", "started_at": "2027-03-01T19:40:00+08:00"}],
        "recalled_memory": [
            "字数要求=1500 到 1800 字。这次稿子字数要 1500 到 1800 字",
            {"text": "周五下午三点前给我"},
        ],
        "events": [
            {"event_id": "e1", "session_id": "s1",
             "observed_time": "2027-03-01T19:40:00+08:00", "role": "user",
             "content": "上次说的字数要求是多少？", "train_target": False},
        ],
    }
    texts = memory_evidence_texts(row)
    assert texts == ["字数要求=1500 到 1800 字。这次稿子字数要 1500 到 1800 字",
                     "周五下午三点前给我"]

    ids, labels = stream_tokens_and_labels(tokenizer, row)
    prefix = encode_dialogue_prompt(tokenizer, row)
    assert prefix == ids + tokenizer.encode(ASSISTANT_PREFIX).ids
    memory_len = len(tokenizer.encode("记忆证据：\n- " + texts[0] + "\n- " + texts[1] + "\n").ids)
    assert len(ids) > memory_len
    assert all(label == -100 for label in labels[:memory_len]), \
        "memory evidence is context, never supervision"


def test_rows_without_memory_are_unchanged():
    from brain3.dialogue_training import encode_dialogue_prompt, stream_tokens_and_labels

    tokenizer = CharTokenizer()
    row = {
        "user_id": "u1",
        "sessions": [{"session_id": "s1", "started_at": "2027-03-01T19:40:00+08:00"}],
        "events": [{"event_id": "e1", "session_id": "s1",
                    "observed_time": "2027-03-01T19:40:00+08:00", "role": "user",
                    "content": "在吗", "train_target": False}],
    }
    ids, _labels = stream_tokens_and_labels(tokenizer, row)
    assert encode_dialogue_prompt(tokenizer, row) == ids + tokenizer.encode("小梦：").ids


def test_write_dialogue_facts_aborts_the_whole_publication(tmp_path, monkeypatch):
    store = PersistentMemoryStore(tmp_path / "abort.db", create=True)
    originals = store.stage_observed
    calls = {"n": 0}

    def failing_stage(transaction, rows, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("simulated late chunk failure")
        return originals(transaction, rows, **kwargs)

    monkeypatch.setattr(store, "stage_observed", failing_stage)
    try:
        with pytest.raises(RuntimeError, match="simulated late chunk failure"):
            write_dialogue_facts(
                store, samples(), CharTokenizer(), tokenizer_sha256=TOKENIZER_SHA,
                partition="dialogue", batch=1)
        assert store.latest_version == 0
        assert store.visible_evidence_count(
            partitions=("dialogue",), observed_through=10 ** 9) == 0
    finally:
        store.close()
