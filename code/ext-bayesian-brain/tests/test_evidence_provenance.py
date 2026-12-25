"""Source occurrence identity and declared revision reach the same-F bank."""
from dataclasses import replace
import hashlib
import json
import sqlite3

import pytest
import torch

from brain3.block_lm import BlockLMConfig, Brain3BlockLM
from brain3.dialogue_memory import write_dialogue_facts
from brain3.learning_stages import LearningStage
from brain3.memory_interface import contextual_candidate_bank, recall
from brain3.persistent_memory import EvidenceRecord, PersistentMemoryStore, scaled_view


STAGE = LearningStage.MEMORY_PRETRAINING
TOKENIZER_SHA = "a" * 64


class CharTokenizer:
    def encode(self, text):
        return type("Encoding", (), {"ids": [ord(char) % 40 + 3 for char in text]})()


def write(store, event_id, content, *, annotations=None, observed_start=100):
    event = {"event_id": event_id, "role": "user", "content": content}
    if annotations is not None:
        event["fact_annotations"] = annotations
    return write_dialogue_facts(
        store, [{"sample_id": "subject", "events": [event]}], CharTokenizer(),
        tokenizer_sha256=TOKENIZER_SHA, observed_start=observed_start)


def recent(store):
    view = scaled_view(store, partitions=("dialogue",), observed_through=10000)
    return store.recent_candidates(view, stage=STAGE, limit=64)


def annotation(text, value, supersedes=(), entity="trip"):
    start = text.index(value)
    return {"entity": entity, "attribute": "budget", "value": value,
            "source_start": start, "source_end": start + len(value),
            "annotation_source": "source-declaration", "supersedes": list(supersedes)}


def test_repeated_literal_occurrences_and_nonnumeric_clause_survive(tmp_path):
    content = "A 预算 3000 元；B 预算 3000 元；名字叫小王"
    with PersistentMemoryStore(tmp_path / "memory.db", create=True) as store:
        result = write(store, "e1", content)
        assert result["facts"] == 3
        rows = sorted(recent(store), key=lambda item: item.source_start)
        assert len({item.evidence_id for item in rows}) == 3
        for item in rows:
            assert content[item.source_start:item.source_end] == item.text
            assert item.source_text_sha256 == hashlib.sha256(content.encode()).hexdigest()
            assert item.source_event_id == "e1"
            assert item.entity is None and item.value is None and not item.supersedes
        assert rows[0].text[rows[0].focus_start:rows[0].focus_end] == "3000 元"
        assert rows[1].text[rows[1].focus_start:rows[1].focus_end] == "3000 元"
        assert "小王" in rows[2].text


def test_explicit_revision_roundtrip_keeps_old_evidence_and_copy_positions(tmp_path):
    first, second = "预算是3000元", "预算改成2800元"
    with PersistentMemoryStore(tmp_path / "memory.db", create=True) as store:
        old_id = write(store, "e1", first, annotations=[annotation(first, "3000元")])["evidence_ids"][0]
        new_id = write(store, "e2", second, annotations=[annotation(second, "2800元", [old_id])],
                       observed_start=200)["evidence_ids"][0]
        rows = recent(store)
        assert {row.evidence_id for row in rows} == {old_id, new_id}
        changed = next(row for row in rows if row.evidence_id == new_id)
        assert changed.entity == "trip" and changed.attribute == "budget"
        assert changed.value == "2800元" and changed.supersedes == (old_id,)
        core = Brain3BlockLM(BlockLMConfig(vocab_size=47, dim=8, conv_channels=12,
                                           dilations=(1, 2), ticks=2, n_anchors=4))
        seen = []
        original = core.encode_causal_sequence
        def encode(tokens):
            seen.append(tokens.detach().clone())
            return original(tokens)
        core.encode_causal_sequence = encode
        bank = contextual_candidate_bank(core, [changed], stage=STAGE)
        assert seen[0][0].tolist() == list(changed.annotation_token_ids + changed.token_ids)
        assert bank.transition_token_ids == changed.token_ids[1:]
        assert bank.transition_source_positions == tuple(range(1, len(changed.token_ids)))
        assert bank.transition_evidence_ids == (new_id,) * (len(changed.token_ids) - 1)
        assert bank.keys.shape[1] == len(changed.token_ids) - 1


def test_invalid_annotation_or_revision_is_rejected_without_inventing_labels(tmp_path):
    content = "预算是3000元"
    with PersistentMemoryStore(tmp_path / "memory.db", create=True) as store:
        with pytest.raises(ValueError, match="source span"):
            write(store, "e0", content, annotations=[{**annotation(content, "3000元"), "value": "2800元"}])
        with pytest.raises(ValueError, match="previously ingested"):
            write(store, "e1", content, annotations=[annotation(content, "3000元", ["missing"])])
        old_id = write(store, "e1", content, annotations=[annotation(content, "3000元")])["evidence_ids"][0]
        with pytest.raises(ValueError, match="entity/attribute"):
            write(store, "e2", content, annotations=[annotation(content, "3000元", [old_id], entity="other")])
        assert len(recent(store)) == 1


def test_source_metadata_is_immutable_and_old_schema_fails_closed(tmp_path):
    path = tmp_path / "memory.db"
    with PersistentMemoryStore(path, create=True) as store:
        write(store, "e1", "预算是3000元")
        row = store.connection.execute("SELECT * FROM evidence_objects").fetchone()
        metadata = json.loads(row["source_metadata_json"])
        metadata["supersedes"] = tuple(metadata["supersedes"])
        metadata["annotation_token_ids"] = tuple(metadata["annotation_token_ids"])
        record = EvidenceRecord(
            evidence_id=row["evidence_id"], source_type=row["source_type"], text=row["text"],
            token_ids=tuple(json.loads(row["token_ids_json"])), tokenizer_sha256=TOKENIZER_SHA,
            partition="dialogue", source_event_time=row["source_event_time"],
            valid_at=row["valid_at"], source_ref=row["source_ref"], **metadata)
        with pytest.raises(ValueError, match="immutable"):
            store.ingest_evidence([replace(record, source_event_id="other")], stage=STAGE)
    with sqlite3.connect(path) as connection:
        connection.execute("UPDATE meta SET value='brain3-persistent-memory/v4' WHERE key='schema'")
    with pytest.raises(ValueError, match="not auto-migrated"):
        PersistentMemoryStore(path)


def test_recent_merge_can_reach_previous_event_despite_current_self_match(tmp_path):
    with PersistentMemoryStore(tmp_path / "memory.db", create=True) as store:
        assert store.latest_observed_at == -1
        write(store, "old", "预算是3000元", observed_start=100)
        assert store.latest_observed_at == 100
        write(store, "current", "刚才说的是什么", observed_start=101)
        view = replace(scaled_view(store, partitions=("dialogue",), observed_through=10000),
                       max_candidates=2)
        core = Brain3BlockLM(BlockLMConfig(vocab_size=47, dim=8, conv_channels=12,
                                           dilations=(1, 2), ticks=2, n_anchors=4))
        tokens = CharTokenizer().encode("刚才说的是什么").ids
        thought = core.begin_thought(torch.tensor([tokens]))
        result = recall(core, thought, store, view, tokens, stage=STAGE,
                        recent_limit=1, recent_exclude_source_event_ids=("current",))
        assert {row.source_event_id for row in result.candidates} == {"old", "current"}
        assert len(result.candidates) <= view.max_candidates
        assert sum(len(row.token_ids) + len(row.annotation_token_ids)
                   for row in result.candidates) <= view.max_active_tokens


def test_declared_revision_cannot_become_visible_before_its_predecessor(tmp_path):
    text = "预算是3000元"
    with PersistentMemoryStore(tmp_path / "memory.db", create=True) as store:
        old_id = write(store, "old", text, annotations=[annotation(text, "3000元")],
                       observed_start=200)["evidence_ids"][0]
        with pytest.raises(ValueError, match="causally observed"):
            write(store, "new", "预算是2800元", annotations=[annotation("预算是2800元", "2800元", [old_id])],
                  observed_start=100)
        assert store.latest_observed_at == 200
        assert not store.connection.execute(
            "SELECT 1 FROM transactions WHERE status='open'").fetchall()


def test_unknown_wall_time_remains_null_while_observed_order_advances(tmp_path):
    from brain3.dialogue_memory import _event_time_int
    for placeholder in (None, "", "unknown", "时间未提供", "not-an-iso-time"):
        assert _event_time_int(placeholder) is None
    with PersistentMemoryStore(tmp_path / "memory.db", create=True) as store:
        write(store, "earlier", "预算3000元", observed_start=700)
        write(store, "later", "预算2800元", observed_start=701)
        candidates = recent(store)
        assert [item.observed_at for item in candidates] == [701, 700]
        assert all(item.source_event_time is None and item.valid_at is None
                   for item in candidates)


def test_naive_iso_is_utc_and_cannot_depend_on_host_local_timezone(monkeypatch):
    from datetime import datetime, timezone
    import brain3.dialogue_memory as module
    class GuardedDateTime(datetime):
        def timestamp(self):
            assert self.tzinfo is not None, "host timezone must never interpret a naive event"
            return super().timestamp()
    monkeypatch.setattr(module, "datetime", GuardedDateTime)
    expected = int(datetime(2026, 10, 26, 12, tzinfo=timezone.utc).timestamp())
    assert module._event_time_int("2026-10-26T12:00:00") == expected
    assert module._event_time_int("2026-10-26T20:00:00+08:00") == expected
