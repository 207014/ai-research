"""A15: a checkpoint carries the real training position, not only weights."""
from __future__ import annotations

import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from brain3.checkpoint import (
    RECOVERY_MODES, TRAINING_STATE_SCHEMA, build_ckpt, build_training_state,
    model_weights_digest, restore_training_state, save_ckpt,
    validate_training_state, verify_ckpt_file,
)


def _tiny_model(width: int = 4):
    model = torch.nn.Sequential(torch.nn.Linear(3, width), torch.nn.Linear(width, 2))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    return model, optimizer


def _build(model, optimizer, *, update=5, tokens=1234, **overrides):
    training = build_training_state(
        model=model, global_update=update, tokenizer_tokens=tokens,
        memory_cursor=overrides.pop("memory_cursor", 2),
        data_cursor=overrides.pop("data_cursor", 7),
        row_order=overrides.pop("row_order", {"seed": 11, "cursor": 7,
                                             "tasks_sha256": "a" * 64}),
        credit_spans=overrides.pop("credit_spans", {
            "sample_id": "row0", "source": "declared", "spans": [[0, 2]]}),
        live_state=overrides.pop("live_state", {
            "schema": "brain3-runtime", "thought": {
                "state": torch.zeros(1, 3), "history_mean": torch.zeros(1, 3)}}),
        memory_identity=overrides.pop("memory_identity", "store-uuid-0"),
        memory_version=overrides.pop("memory_version", 3),
        recovery_mode=overrides.pop("recovery_mode", "exact_resume"),
        optimizer_start_update=overrides.pop("optimizer_start_update", 0),
        **overrides)
    state = build_ckpt(model, optimizer, config={"dim": 3},
                       global_step=update, seen_tokens=tokens,
                       epoch=0, shard=0, block_offset=0,
                       training_state=training)
    return state, training


def _save(tmp_path, state, name="brain3.pt"):
    path = tmp_path / name
    save_ckpt(state, str(path), require_training_state=True)
    return path


def test_training_state_carries_update_tokens_cursors_and_identity(tmp_path):
    model, optimizer = _tiny_model()
    state, _training = _build(model, optimizer)
    path = _save(tmp_path, state)
    saved = torch.load(path, map_location="cpu", weights_only=False)
    training = saved["training_state"]
    assert training["schema"] == TRAINING_STATE_SCHEMA
    assert training["global_update"] == 5
    assert training["tokenizer_tokens"] == 1234
    assert training["memory_cursor"] == 2
    assert training["data_cursor"] == 7
    assert training["row_order"]["cursor"] == 7
    assert training["credit_spans"]["spans"] == [[0, 2]]
    assert training["memory"] == {"identity": "store-uuid-0", "version": 3}
    assert training["recovery_mode"] == "exact_resume"
    assert training["inherited_weight_digest"] == model_weights_digest(model)
    assert training["optimizer_start_update"] == 0
    live = training["live_state"]["thought"]
    assert torch.equal(live["state"], torch.zeros(1, 3))
    assert torch.equal(live["history_mean"], torch.zeros(1, 3))


def test_restore_recovers_every_rng_stream_and_the_same_next_batch(tmp_path):
    model, optimizer = _tiny_model()
    moving = torch.nn.Linear(3, 2)
    data_rng = np.random.default_rng(20261026)
    state, _training = _build(model, optimizer)
    state["training_state"] = build_training_state(
        model=model, global_update=5, tokenizer_tokens=1234, memory_cursor=2,
        data_cursor=7, data_rng=data_rng)
    path = _save(tmp_path, state)
    expected_python = random.random()
    expected_numpy = float(np.random.random())
    expected_torch = torch.rand(4)
    expected_data = data_rng.integers(0, 100000, size=8)
    # Disturb every stream, then prove restore reproduces the exact next draw.
    random.seed(999)
    np.random.seed(999)
    torch.manual_seed(999)
    other_rng = np.random.default_rng(999)
    saved = torch.load(path, map_location="cpu", weights_only=False)
    restored = restore_training_state(saved, model=moving, data_rng=other_rng)
    assert random.random() == expected_python
    assert float(np.random.random()) == expected_numpy
    assert torch.equal(torch.rand(4), expected_torch)
    assert np.array_equal(other_rng.integers(0, 100000, size=8), expected_data)
    assert restored["global_update"] == 5
    assert restored["tokenizer_tokens"] == 1234


def test_mismatched_counters_are_explicit_errors(tmp_path):
    model, optimizer = _tiny_model()
    state, _training = _build(model, optimizer)
    for field, value in (("seen_tokens", 99), ("global_step", 6)):
        tampered = dict(state)
        tampered[field] = value
        with pytest.raises(ValueError):
            restore_training_state(tampered, model=model)
    with pytest.raises(ValueError):
        build_ckpt(model, optimizer, config={"dim": 3}, global_step=5,
                   seen_tokens=99, epoch=0, shard=0, block_offset=0,
                   training_state=state["training_state"])


def test_recovery_mode_is_explicit_and_validated(tmp_path):
    model, optimizer = _tiny_model()
    state, training = _build(model, optimizer, recovery_mode="fresh_optimizer",
                             optimizer_start_update=3)
    assert training["recovery_mode"] == "fresh_optimizer"
    assert training["optimizer_start_update"] == 3
    state["optimizer"] = {"state": {}, "param_groups": []}
    restored = restore_training_state(state, model=model)
    assert restored["recovery_mode"] == "fresh_optimizer"
    # exact_resume cannot silently continue without momentum.
    broken = dict(state)
    broken["training_state"] = dict(training, recovery_mode="exact_resume")
    with pytest.raises(ValueError, match="exact_resume"):
        restore_training_state(broken, model=model)
    invalid = dict(training, recovery_mode="best_effort")
    with pytest.raises(ValueError):
        validate_training_state(invalid)
    assert RECOVERY_MODES == ("exact_resume", "fresh_optimizer")


def test_inherited_digest_must_match_the_lineage(tmp_path):
    model, optimizer = _tiny_model()
    state, _training = _build(model, optimizer)
    restore_training_state(state, model=model,
                           expected_inherited_digest=model_weights_digest(model))
    with pytest.raises(ValueError, match="lineage"):
        restore_training_state(state, model=model,
                               expected_inherited_digest="0" * 64)


def test_memory_identity_must_match_the_bound_store(tmp_path):
    model, optimizer = _tiny_model()
    state, _training = _build(model, optimizer)
    restore_training_state(state, model=model, memory_identity="store-uuid-0")
    with pytest.raises(ValueError, match="memory identity"):
        restore_training_state(state, model=model, memory_identity="other-uuid")


def test_live_state_outside_the_configured_radius_is_rejected():
    model = torch.nn.Linear(3, 4)
    model.config = SimpleNamespace(state_radius=1.0, content_radius=1.0)
    training = build_training_state(
        model=model, global_update=1, tokenizer_tokens=10, memory_cursor=0,
        live_state={"thought": {"state": torch.full((1, 3), 2.0),
                                "history_mean": torch.zeros(1, 3)}})
    state = build_ckpt(model, torch.optim.AdamW(model.parameters()), config={"dim": 3},
                       global_step=1, seen_tokens=10, epoch=0, shard=0,
                       block_offset=0, training_state=training)
    with pytest.raises(ValueError, match="radius"):
        restore_training_state(state, model=model)


def test_verify_rejects_a_truncated_file_and_save_keeps_the_previous_one(
        tmp_path, monkeypatch):
    model, optimizer = _tiny_model()
    state, _training = _build(model, optimizer, update=5, tokens=1234)
    path = _save(tmp_path, state)
    # A truncated temp file must never replace a valid checkpoint.
    junk = str(tmp_path / "junk.pt")
    (tmp_path / "junk.pt").write_bytes(b"not a checkpoint")
    with pytest.raises(Exception):
        verify_ckpt_file(junk)
    # A save that fails mid-write leaves the previous checkpoint untouched.
    import brain3.checkpoint as checkpoint

    def exploding_save(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(checkpoint.torch, "save", exploding_save)
    newer, _ = _build(model, optimizer, update=6, tokens=1234)
    with pytest.raises(OSError, match="disk full"):
        save_ckpt(newer, str(path), require_training_state=True)
    assert torch.load(path, map_location="cpu", weights_only=False)["global_step"] == 5
    assert not (tmp_path / "brain3.pt.tmp").exists()


def test_saving_requires_the_training_state_when_asked(tmp_path):
    model, optimizer = _tiny_model()
    state = build_ckpt(model, optimizer, config={"dim": 3}, global_step=1,
                       seen_tokens=10, epoch=0, shard=0, block_offset=0)
    with pytest.raises(RuntimeError, match="training state"):
        save_ckpt(state, str(tmp_path / "plain.pt"), require_training_state=True)
    assert not (tmp_path / "plain.pt").exists()
