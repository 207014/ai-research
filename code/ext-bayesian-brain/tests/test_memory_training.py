import json
from pathlib import Path

import pytest
import torch

from brain3.checkpoint import build_ckpt, save_ckpt
from brain3.learning_stages import LearningStage, stamp_stage
from brain3.memory_training import (
    PROMPT_TOKENS,
    TARGET_TOKENS,
    TrainingStore,
    make_probe,
    train_memory_loop,
)


def evidence_row(number: int, document_id: str, *, start: int) -> dict:
    return {
        "document_end": start + 256,
        "document_id": document_id,
        "document_start": start,
        "evidence_id": f"ev{number}",
        "partition": "train",
        "source_event_time": None,
        "source_ref": f"test#line={number}",
        "source_type": "test",
        "text": "测试证据",
        "token_ids": [(number * 17 + step) % 60 + 5 for step in range(96)],
        "tokenizer_sha256": "0" * 64,
        "valid_at": None,
    }


def write_corpus(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    with (path / "train_evidence.jsonl").open("w", encoding="utf-8") as stream:
        for number in range(6):
            stream.write(json.dumps(evidence_row(number, f"doc{number // 2}",
                                                 start=0)) + "\n")
    with (path / "development_evidence.jsonl").open("w", encoding="utf-8") as stream:
        for number in range(4):
            stream.write(json.dumps(evidence_row(100 + number, f"dev{number}",
                                                 start=0)) + "\n")


def test_make_probe_shapes_and_anchors():
    record = type("R", (), {"token_ids": tuple(range(100))})()
    prompt, targets, forward_input, anchors = make_probe(record)
    assert len(prompt) == PROMPT_TOKENS
    assert len(targets) == TARGET_TOKENS
    assert forward_input == prompt + targets[:-1]
    assert anchors == list(range(PROMPT_TOKENS - 1,
                                 PROMPT_TOKENS - 1 + TARGET_TOKENS))


def test_training_store_is_causal_and_respects_cross_document(tmp_path):
    corpus = tmp_path / "corpus"
    write_corpus(corpus)
    store = TrainingStore(corpus, split="train", limit=6,
                          path=tmp_path / "train.db")
    assert len(store.records) == 6
    third = store.records[2]
    view = store.view(third, mode="self_recall")
    candidates = store.store.candidates(view, list(third.token_ids[:PROMPT_TOKENS]),
                                        stage=LearningStage.MEMORY_PRETRAINING)
    for candidate in candidates:
        assert store.observed_at[candidate.evidence_id] <= view.observed_through
    cross = store.view(third, mode="cross_document")
    cross_candidates = store.store.candidates(
        cross, list(third.token_ids[:PROMPT_TOKENS]),
        stage=LearningStage.MEMORY_PRETRAINING)
    # The store's own cross-document contract: the current document region is
    # excluded but same-document spans that already ended are allowed.
    assert all(candidate.document_id != third.document_id
               or int(candidate.document_end or 0) <= int(third.document_end)
               for candidate in cross_candidates)


def tiny_checkpoint(path: Path, stage: LearningStage, store_uuid: str | None) -> None:
    from brain3.block_lm import Brain3BlockLM, BlockLMConfig
    from brain3.optim import DMLFriendlyAdamW

    config = dict(vocab_size=32, dim=16, conv_channels=4, ticks=2, n_anchors=2,
                  context_residual_dilations=(), cognitive_expansion_blocks=1,
                  cognitive_expansion_hidden=8, plastic_newborn_max=8)
    model = Brain3BlockLM(BlockLMConfig(**config))
    optimizer = DMLFriendlyAdamW(model.parameters(), lr=2.8e-7)
    extra = stamp_stage({}, stage, persistent_memory=(
        {"schema": "brain3-persistent-memory/v4", "store_uuid": store_uuid,
         "latest_version": 0, "transaction_id": None} if store_uuid else None))
    state = build_ckpt(model, optimizer, config=config, global_step=5, seen_tokens=100,
                       epoch=0, shard=0, block_offset=0, extra=extra)
    save_ckpt(state, str(path))


def test_dry_run_requires_memory_stage_and_reports_candidates(tmp_path):
    corpus = tmp_path / "corpus"
    write_corpus(corpus)
    checkpoint = tmp_path / "memory.pt"
    tiny_checkpoint(checkpoint, LearningStage.MEMORY_PRETRAINING, "store-uuid")
    result = train_memory_loop(
        {}, checkpoint_path=checkpoint, corpus_dir=corpus, updates=1,
        mode="self_recall", save_every=0, log_path=None, dry_run=True,
        store_path=tmp_path / "train.db", store_limit=6, validate_every=0)
    assert result["stage"] == "memory_pretraining"
    assert result["records"] == 6
    assert result["recalled_candidates"] >= 0
    foundation = tmp_path / "foundation.pt"
    tiny_checkpoint(foundation, LearningStage.FOUNDATION_PRETRAINING, None)
    with pytest.raises(RuntimeError, match="memory_pretraining"):
        train_memory_loop(
            {}, checkpoint_path=foundation, corpus_dir=corpus, updates=1,
            mode="self_recall", save_every=0, log_path=None, dry_run=True,
            store_path=tmp_path / "train2.db", store_limit=6, validate_every=0)


def test_plateau_detector_requires_a_flat_window():
    from brain3.memory_training import should_stop_on_plateau

    assert not should_stop_on_plateau([0.01, 0.02])
    rising = [0.02, 0.022, 0.024, 0.026, 0.028, 0.030]
    assert not should_stop_on_plateau(rising, window=5, tolerance=0.001)
    flat = [0.030, 0.031, 0.0312, 0.0311, 0.0313, 0.0312]
    assert should_stop_on_plateau(flat, window=5, tolerance=0.001)


def test_training_store_can_reuse_a_committed_store(tmp_path):
    corpus = tmp_path / "corpus"
    write_corpus(corpus)
    path = tmp_path / "train.db"
    built = TrainingStore(corpus, split="train", limit=6, path=path)
    observed = dict(built.observed_at)
    probes = [record.evidence_id for record in built.probe_records]
    built.store.connection.close()
    reused = TrainingStore(corpus, split="train", limit=6, path=path, fresh=False)
    assert dict(reused.observed_at) == observed
    assert [record.evidence_id for record in reused.probe_records] == probes
    with pytest.raises(FileNotFoundError):
        TrainingStore(corpus, split="train", limit=6, path=tmp_path / "absent.db", fresh=False)
