"""Replay must be able to turn silent neurons into an abstraction."""
from __future__ import annotations

import pytest
import torch

from brain3.binding_train import BindingBlock, binding_loss
from brain3.block_lm import BlockLMConfig, Brain3BlockLM
from brain3.consolidation import (ReplayBlock, ReplayBuffer, abstraction_birth,
                                  replay_accuracy)
from brain3.pretraining import CONSOLIDATION


def tiny() -> Brain3BlockLM:
    torch.manual_seed(11)
    return Brain3BlockLM(BlockLMConfig(
        vocab_size=31, dim=8, conv_channels=12, dilations=(1, 2),
        ticks=2, n_anchors=2, plastic_newborn_max=32,
    ))


def block(rows: int = 4, length: int = 8) -> ReplayBlock:
    torch.manual_seed(5)
    tokens = torch.randint(3, 30, (rows, length))
    candidates = tuple((3, 7, 9) for _ in range(rows))
    gold = tuple((index * 2) % 3 for index in range(rows))
    return ReplayBlock(tokens=tokens, anchor=length - 1,
                       candidate_ids=candidates, gold_index=gold)


def test_replay_buffer_is_bounded_and_samples_deterministically():
    buffer = ReplayBuffer(capacity=3)
    for _ in range(5):
        buffer.add(block())
    assert len(buffer) == 3
    first = buffer.sample(7)
    second = buffer.sample(7)
    assert torch.equal(first.tokens, second.tokens)
    assert first.gold_index == second.gold_index


def test_consolidation_is_always_on_for_binding_courses():
    assert CONSOLIDATION["every_steps"] > 0
    assert CONSOLIDATION["birth_neurons"] > 0
    assert 0.0 <= CONSOLIDATION["withdrawal_fraction"] <= 1.0
    assert CONSOLIDATION["min_replay_blocks"] > 0


def test_binding_loss_can_train_with_external_retrieval_withdrawn():
    model = tiny()
    tokens = torch.randint(3, 30, (2, 8))
    block = BindingBlock(
        tokens=tokens, anchor=7,
        candidate_ids=((3, 7, 9), (3, 7, 9)),
        gold_index=(0, 1), item_ids=("a", "b"), families=("f", "f"),
        prefix_chars=0,
    )
    loss, stats = binding_loss(model, block, ticks=2, retrieval_mode="off")
    assert torch.isfinite(loss)
    assert 0.0 <= stats["binding_accuracy"] <= 1.0
    assert stats["ticks"] == 2


def test_birth_trains_only_the_plastic_population_and_withdraws_retrieval():
    model = tiny()
    buffer = ReplayBuffer(capacity=8)
    buffer.add(block())
    before = {name: value.detach().clone()
              for name, value in model.named_parameters()
              if not name.startswith("plastic.")}
    metrics = abstraction_birth(model, buffer, steps=300, lr=1e-2,
                                birth_neurons=8, ticks=2, seed=0)
    assert int(model.plastic.active.item()) == 8
    assert float(model.plastic.out.detach().norm()) > 0
    for name, value in model.named_parameters():
        if name.startswith("plastic."):
            continue
        assert torch.equal(value, before[name]), name
    # The verifier's mapping is memorised by the newborn neurons while the
    # external retrieval bank is switched off.
    assert metrics["replay_accuracy_off"] >= 0.75
    assert metrics["newborn_neurons"] == 8
    assert metrics["takeover_gate"] in (0.0, 1.0)
    second = abstraction_birth(model, buffer, steps=100, lr=1e-3,
                               birth_neurons=8, ticks=2, seed=1)
    assert second["newborn_neurons"] == 8
    assert second["plastic_active"] == 16
    full = replay_accuracy(model, buffer, ticks=2)
    assert 0.0 <= full["replay_accuracy_full"] <= 1.0
