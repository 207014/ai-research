"""Focused contracts for the Foundation -> Memory handoff infrastructure."""
from __future__ import annotations

import hashlib
import json
import shutil

import torch
from tokenizers import Tokenizer, models, pre_tokenizers

from brain3.block_lm import BlockLMConfig, Brain3BlockLM
from brain3.learning_stages import LearningStage, stamp_stage, validate_checkpoint_contract
from brain3.memory_corpus import (
    SOURCE_SCHEMA,
    build_memory_corpus,
    ingest_training_evidence,
    iter_evidence,
    verify_memory_corpus,
)
from brain3.memory_evaluation import MemoryProbe, evaluate_memory_conditions
from brain3.persistent_memory import EvidenceRecord, ObservedEvidence, PersistentMemoryStore
from brain3.stage_promotion import (
    GRADUATION_SCHEMA,
    promote_foundation_checkpoint_to_memory,
)


def _tiny_tokenizer(path, words):
    vocab = {"[UNK]": 0}
    for word in words:
        if word not in vocab:
            vocab[word] = len(vocab)
    tokenizer = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.save(str(path))
    return path


def _bucket(text: str) -> int:
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16) % 100


def _documents_covering_all_splits():
    wanted = {"development": [], "confirmation": [], "train": []}
    index = 0
    while min(map(len, wanted.values())) < 3:
        text = f"doc{index} alpha beta gamma delta epsilon"
        bucket = _bucket(text)
        split = "development" if bucket < 30 else "confirmation" if bucket < 60 else "train"
        if len(wanted[split]) < 3:
            wanted[split].append(text)
        index += 1
    return [text for split in ("development", "confirmation", "train") for text in wanted[split]]


def test_memory_corpus_is_document_disjoint_portable_and_preingest_only(tmp_path):
    documents = _documents_covering_all_splits()
    source = tmp_path / "source.jsonl"
    source.write_text("".join(json.dumps({"text": text}) + "\n" for text in documents), encoding="utf-8")
    manifest = tmp_path / "sources.json"
    manifest.write_text(json.dumps({
        "schema": SOURCE_SCHEMA,
        "sources": [{"path": source.name, "text_field": "text", "source_type": "document"}],
    }), encoding="utf-8")

    words = [piece for text in documents for piece in text.split()]
    tokenizer = _tiny_tokenizer(tmp_path / "tokenizer.json", words)
    renamed = tmp_path / "same-tokenizer-different-name.json"
    shutil.copyfile(tokenizer, renamed)

    first = build_memory_corpus(
        manifest, tmp_path, tokenizer, tmp_path / "corpus-a",
        span_tokens=4, development_percent=30, confirmation_percent=30)
    second = build_memory_corpus(
        manifest, tmp_path, renamed, tmp_path / "corpus-b",
        span_tokens=4, development_percent=30, confirmation_percent=30)
    assert first["corpus_id"] == second["corpus_id"]

    verified = verify_memory_corpus(tmp_path / "corpus-a", tokenizer_path=tokenizer)
    assert all(verified["documents"][split] for split in ("train", "development", "confirmation"))
    document_sets = {
        split: {row.document_id for row in iter_evidence(tmp_path / "corpus-a", split)}
        for split in ("train", "development", "confirmation")
    }
    assert document_sets["train"].isdisjoint(document_sets["development"])
    assert document_sets["train"].isdisjoint(document_sets["confirmation"])
    assert document_sets["development"].isdisjoint(document_sets["confirmation"])

    store_path = tmp_path / "production-memory.db"
    ingested = ingest_training_evidence(
        tmp_path / "corpus-a", store_path, tokenizer_path=tokenizer, create_store=True)
    assert ingested["memory"]["latest_version"] == 0
    with PersistentMemoryStore(store_path) as store:
        assert store.latest_version == 0
        assert store.connection.execute("SELECT COUNT(*) FROM observed_evidence").fetchone()[0] == 0
        partitions = {row[0] for row in store.connection.execute(
            "SELECT DISTINCT partition_name FROM evidence_objects")}
        assert partitions == {"train"}


def test_explicit_receipt_promotes_the_same_checkpoint_and_binds_version_zero_store(tmp_path):
    checkpoint_path = tmp_path / "brain3.pt"
    extra = stamp_stage({"clean_pretraining": {"status": "course_complete"}},
                        LearningStage.FOUNDATION_PRETRAINING)
    original = {
        "model": {"sentinel": torch.tensor([1.25, -3.0])},
        "optimizer": {"sentinel": 7},
        "global_step": 123,
        "seen_tokens": 456,
        "epoch": 2,
        "shard": 3,
        "block_offset": 4,
        "tokenizer_hash": "a" * 64,
        "config": {"vocab_size": 8},
        "extra": extra,
    }
    torch.save(original, checkpoint_path)

    competency = tmp_path / "competency.json"
    language = tmp_path / "heldout.json"
    competency.write_text('{"controlled":true}', encoding="utf-8")
    language.write_text('{"heldout":true}', encoding="utf-8")
    sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    receipt = tmp_path / "graduation.json"
    receipt.write_text(json.dumps({
        "schema": GRADUATION_SCHEMA,
        "decision": "pass",
        "owner_approved": True,
        "checkpoint_step": 123,
        "seen_tokens": 456,
        "evaluations": [
            {"kind": "foundation_controlled_competency", "path": str(competency), "sha256": sha(competency)},
            {"kind": "heldout_language", "path": str(language), "sha256": sha(language)},
        ],
    }), encoding="utf-8")

    result = promote_foundation_checkpoint_to_memory(
        checkpoint_path, receipt, tmp_path / "memory.db", create_memory_store=True)
    assert result["memory"]["latest_version"] == 0
    promoted = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    assert validate_checkpoint_contract(promoted["extra"]) is LearningStage.MEMORY_PRETRAINING
    assert torch.equal(promoted["model"]["sentinel"], original["model"]["sentinel"])
    assert promoted["optimizer"] == original["optimizer"]
    for key in ("global_step", "seen_tokens", "epoch", "shard", "block_offset"):
        assert promoted[key] == original[key]


def test_memory_probe_uses_a_real_causal_boundary_and_same_f_conditions(tmp_path):
    torch.manual_seed(5)
    core = Brain3BlockLM(BlockLMConfig(
        vocab_size=47, dim=8, conv_channels=12, dilations=(1, 2), ticks=2, n_anchors=4))
    store = PersistentMemoryStore(tmp_path / "eval.db", create=True)
    try:
        records = (
            EvidenceRecord(
                evidence_id="past", source_type="note", text="past",
                token_ids=(5, 9, 11, 13), tokenizer_sha256="a" * 64,
                partition="development", document_id="d0",
                document_start=0, document_end=4),
            EvidenceRecord(
                evidence_id="future", source_type="note", text="future",
                token_ids=(5, 9, 22, 13), tokenizer_sha256="a" * 64,
                partition="development", document_id="d1",
                document_start=0, document_end=4),
        )
        store.ingest_evidence(records, stage=LearningStage.FOUNDATION_PRETRAINING)
        tx = store.begin_transaction(stage=LearningStage.MEMORY_PRETRAINING)
        store.stage_observed(
            tx, (ObservedEvidence("past", 1), ObservedEvidence("future", 2)),
            stage=LearningStage.MEMORY_PRETRAINING, teacher_forced=True)
        store.commit_transaction(tx)

        result = evaluate_memory_conditions(
            core, store, (MemoryProbe("past", (5, 9), 11),))
        assert result["future_leaks"] == 0
        assert result["per_probe"][0]["causal_boundary"] == 1
        # Both Evidence rows match the same probe tokens, but the later row is
        # causally unavailable at this prediction point.
        assert result["per_probe"][0]["retrieved_candidates"] == 1
        assert set(result["ce"]) == {"off", "normal", "shuffled"}
    finally:
        store.close()
