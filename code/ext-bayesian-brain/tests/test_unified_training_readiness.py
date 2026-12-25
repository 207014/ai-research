import hashlib
import json

import pytest

from tools.unified_training_readiness import (
    FREEZE_SCHEMA, build_readiness, validate_holdout_freeze,
)


def test_frozen_holdout_rejects_changed_bytes_and_training_identity(tmp_path):
    path = tmp_path / "heldout.json"
    manifest = tmp_path / "heldout.manifest.json"
    path.write_text(json.dumps({"schema": "brain3/entity-holdout/v1",
                                "timeline": [{"text": "private fact"}],
                                "probes": [{"id": "p", "question": "q"}]}), encoding="utf-8")
    identities = {"tasks": "a" * 64, "memory_rows": "b" * 64, "replay_blocks": "c" * 64}
    frozen = {"schema": FREEZE_SCHEMA, "holdout_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
              "tokenizer_sha256": "d" * 64, "training_data_sha256": identities,
              "training_prohibited": True, "checkpoint_selection": False,
              "frozen_at": "2026-10-26T12:00:00+08:00"}
    manifest.write_text(json.dumps(frozen), encoding="utf-8")
    validate_holdout_freeze(path, manifest, tokenizer_sha256="d" * 64,
                            training_data_sha256=identities)
    with pytest.raises(ValueError, match="other training data"):
        validate_holdout_freeze(path, manifest, tokenizer_sha256="d" * 64,
                                training_data_sha256=dict(identities, tasks="e" * 64))
    path.write_text(path.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(ValueError, match="bytes differ"):
        validate_holdout_freeze(path, manifest, tokenizer_sha256="d" * 64,
                                training_data_sha256=identities)


def test_readiness_cannot_promote_missing_assets_or_unlabeled_copy(tmp_path):
    paths = {key: tmp_path / key for key in ("checkpoint", "tasks", "tokenizer",
             "memory_rows", "replay_blocks", "holdout", "holdout_manifest")}
    report = build_readiness(**paths)
    assert report["ready"] is False
    assert report["status"] == "BLOCKED"
    assert report["training_started"] is False
    assert "missing:checkpoint" in report["blockers"]
    assert "explicit_copy_source_labels_incomplete" in report["limitations"]
    assert report["all_objectives_ready"] is False


def test_formal_memory_cannot_start_without_language_replay(tmp_path):
    from brain3.reasoning_training import train_reasoning_loop

    with pytest.raises(ValueError, match="requires language replay"):
        train_reasoning_loop({}, checkpoint_path=tmp_path / "absent.pt",
                             tasks_path=tmp_path / "absent.jsonl",
                             tokenizer_path=tmp_path / "absent.json", updates=1,
                             formal=True, memory_every=2,
                             memory_rows_path=tmp_path / "memory.jsonl")


def test_skip_budget_is_finite_and_saves_the_consumed_boundary(tmp_path, monkeypatch):
    import torch
    from brain3 import reasoning_training as training
    from tests.test_reasoning_training import make_setup

    checkpoint, tokenizer, tasks = make_setup(tmp_path)
    monkeypatch.setattr(training, "_optimizer_step", lambda optimizer: False)
    with pytest.raises(RuntimeError, match="attempt budget exhausted"):
        training.train_reasoning_loop(
            {}, checkpoint_path=checkpoint, tasks_path=tasks, tokenizer_path=tokenizer,
            updates=2, max_attempts=3, max_ticks=2, validate_every=0,
            recovery_mode="fresh_optimizer")
    saved = torch.load(checkpoint, weights_only=False, map_location="cpu")
    assert saved["global_step"] == 5
    assert saved["training_state"]["data_cursor"] == 3
    assert saved["training_state"]["live_state"] is None
    assert saved["training_state"]["recovery_mode"] == "exact_resume"
