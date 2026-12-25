"""The one checkpoint must migrate into the plastic structure exactly once."""
from __future__ import annotations

import json
from dataclasses import asdict

import pytest
import torch

from brain3.block_lm import BlockLMConfig, Brain3BlockLM
from brain3.optim import DMLFriendlyAdamW
from brain3.plastic_migration import migrate_pre_plastic_checkpoint

NEW_PREFIXES = ("cognitive_stop_head.", "plastic.")
TOKENS = torch.tensor([[3, 7, 9, 11, 4, 12]], dtype=torch.long)


def legacy_checkpoint(tmp_path):
    torch.manual_seed(7)
    config = BlockLMConfig(
        vocab_size=31, dim=8, conv_channels=12, dilations=(1, 2),
        ticks=2, n_anchors=2,
    )
    model = Brain3BlockLM(config)
    optimizer = DMLFriendlyAdamW(model.parameters(), lr=1e-4)
    loss = model.begin_thought(TOKENS).state.square().mean()
    loss.backward()
    optimizer.step()

    full = model.state_dict()
    parent_model = {name: value for name, value in full.items()
                    if not name.startswith(NEW_PREFIXES)}
    inherited = len([name for name, _ in model.named_parameters()
                     if not name.startswith(NEW_PREFIXES)])
    parent_optimizer = optimizer.state_dict()
    parent_optimizer["state"] = {
        index: value for index, value in parent_optimizer["state"].items()
        if index < inherited
    }
    config_dict = asdict(config)
    config_dict.pop("plastic_newborn_max")
    checkpoint = {
        "model": parent_model,
        "optimizer": parent_optimizer,
        "config": config_dict,
        "global_step": 7,
        "seen_tokens": 42,
        "epoch": 0,
        "shard": 0,
        "block_offset": 3,
        "tokenizer_hash": "a" * 64,
        "rng_python": None,
        "rng_numpy": None,
        "rng_torch_cpu": None,
        "rng_data": None,
    }
    path = tmp_path / "brain3.pt"
    torch.save(checkpoint, path)
    return path, parent_model, inherited, len(parent_optimizer["state"])


def test_migration_copies_inherited_tensors_and_births_silent_parameters(tmp_path):
    source, parent_model, inherited, optimizer_states = legacy_checkpoint(tmp_path)
    receipt = migrate_pre_plastic_checkpoint(source, backup=None, dry_run=False)
    assert receipt["inherited_parameters"] == inherited
    assert receipt["optimizer_states_copied"] == optimizer_states
    assert receipt["born_silent"]["plastic_active"] == 0

    migrated = torch.load(source, map_location="cpu", weights_only=False)
    config = BlockLMConfig(**migrated["config"])
    restored = Brain3BlockLM(config)
    restored.load_state_dict(migrated["model"], strict=True)
    for name, value in parent_model.items():
        assert torch.equal(restored.state_dict()[name], value), name
    assert torch.count_nonzero(restored.plastic.out).item() == 0
    assert torch.count_nonzero(restored.plastic.out_bias).item() == 0
    assert int(restored.plastic.active.item()) == 0
    assert torch.count_nonzero(restored.cognitive_stop_head.weight).item() == 0
    assert migrated["global_step"] == 7
    assert migrated["seen_tokens"] == 42
    assert migrated["tokenizer_hash"] == "a" * 64
    assert migrated["config"]["plastic_newborn_max"] >= 32

    reference = Brain3BlockLM(config)
    reference.load_state_dict(migrated["model"], strict=True)
    a = restored.begin_thought(TOKENS)
    b = reference.begin_thought(TOKENS)
    ra = restored.cognitive_step(a)
    rb = reference.cognitive_step(b)
    assert torch.equal(ra["thought"].state, rb["thought"].state)


def test_second_migration_is_refused(tmp_path):
    source, _, _, _ = legacy_checkpoint(tmp_path)
    migrate_pre_plastic_checkpoint(source, backup=None)
    with pytest.raises(RuntimeError, match="already contains plastic"):
        migrate_pre_plastic_checkpoint(source, backup=None)


def test_dry_run_writes_nothing(tmp_path):
    source, _, _, _ = legacy_checkpoint(tmp_path)
    before = source.read_bytes()
    receipt = migrate_pre_plastic_checkpoint(source, backup=None, dry_run=True)
    assert receipt["schema"] == "brain3-plastic-birth-migration/v1"
    assert source.read_bytes() == before
