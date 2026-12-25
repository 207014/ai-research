"""Homeostatic regulation of the continuously carried thought state.

A thought that keeps ticking must not accumulate without bound: the human brain
holds activity inside a working range through adaptation/homeostasis.  The model
gets one learned scalar that pulls the next state toward the running mean of the
same thought.  It is born at exactly zero, so every inherited checkpoint ticks
exactly as it did before; training on continuous streams can open it.
"""
from __future__ import annotations

import torch

from brain3.block_lm import Brain3BlockLM, BlockLMConfig


def tiny() -> Brain3BlockLM:
    return Brain3BlockLM(BlockLMConfig(
        vocab_size=47, dim=8, conv_channels=8, dilations=(1, 2), ticks=2,
        n_anchors=4, context_residual_dilations=(),
        cognitive_expansion_blocks=0, cognitive_expansion_hidden=0,
        plastic_newborn_max=8))


def test_homeostasis_is_born_neutral_and_loads_from_older_checkpoints():
    model = tiny()
    assert float(model.homeostasis_gain) == 0.0
    older = {key: value.clone() for key, value in model.state_dict().items()
             if key != "homeostasis_gain"}
    restored = tiny()
    restored.load_state_dict(older, strict=True)
    assert float(restored.homeostasis_gain) == 0.0


def test_zero_gain_keeps_the_inherited_tick_dynamics():
    torch.manual_seed(0)
    model = tiny().eval()
    tokens = torch.randint(1, 40, (1, 16))
    with torch.no_grad():
        thought = model.begin_thought(tokens)
        before = thought.state.clone()
        model.cognitive_step(thought)
        moved = float((thought.state - before).norm())
    assert moved > 0.0


def test_full_homeostasis_stops_runaway_state_growth():
    torch.manual_seed(0)
    model = tiny().eval()
    tokens = torch.randint(1, 40, (1, 16))
    with torch.no_grad():
        model.homeostasis_gain.fill_(1.0)
        thought = model.begin_thought(tokens)
        initial = float(thought.state.norm())
        norms = []
        for _ in range(8):
            model.cognitive_step(thought)
            norms.append(float(thought.state.norm()))
    # gain=1 sets the next state exactly to the running mean, so a carried
    # state cannot drift upward; the inherited (gain=0) path has no such bound.
    assert max(norms) <= initial * 1.05
    assert abs(norms[-1] - initial) <= initial * 0.05
