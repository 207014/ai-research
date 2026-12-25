"""Sensory observations share the runtime's token timeline and cognitive F."""
from __future__ import annotations

from dataclasses import replace

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers

from brain3.block_lm import BlockLMConfig, Brain3BlockLM
from brain3.continuous import Brain3Runtime, Observation
from brain3.learning_stages import LearningStage
from brain3.sensory import Brain3SensoryEncoder


def setup():
    torch.manual_seed(31)
    core = Brain3BlockLM(BlockLMConfig(
        vocab_size=47, dim=8, conv_channels=8, dilations=(1, 2), ticks=2,
        n_anchors=4, plastic_newborn_max=8)).eval()
    sensory = Brain3SensoryEncoder(8).eval()
    tokenizer = Tokenizer(models.WordLevel(
        {"[UNK]": 0, "hello": 1, "sensor": 2, "now": 3},
        unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    return core, sensory, tokenizer


def signal_for(modality):
    if modality == "image":
        return torch.linspace(0.0, 1.0, 3 * 16 * 16).reshape(1, 3, 16, 16)
    return torch.sin(torch.linspace(0.0, 8.0, 256)).reshape(1, 1, 256)


@pytest.mark.parametrize("modality", ["image", "audio"])
def test_injection_cannot_write_cognitive_state_before_f(modality):
    core, sensory, _ = setup()
    thought = core.begin_thought(torch.tensor([[1, 2, 3]]))
    core.cognitive_step(thought)
    previous = replace(thought)
    sensory.inject(core, thought, signal_for(modality), modality)
    for field in ("state", "history_mean", "query", "last_progress"):
        assert getattr(thought, field) is getattr(previous, field)
    assert thought.ticks_done == previous.ticks_done
    assert thought.progress_log == previous.progress_log
    assert not torch.equal(thought.content, previous.content)
    assert thought.keys.shape[1] == previous.keys.shape[1] + 1
    assert thought.values.shape[1] == previous.values.shape[1] + 1
    # The observation changes the existing F's next state.  The control has
    # the same parameters and initial state, with no sensory observation.
    control = replace(previous)
    core.cognitive_step(control)
    core.cognitive_step(thought)
    assert not torch.equal(thought.state, control.state)
    assert thought.ticks_done == previous.ticks_done + 1
    assert len(thought.progress_log) == len(previous.progress_log) + 1


@pytest.mark.parametrize("modality", ["image", "audio"])
def test_forward_logits_matches_live_observe_then_think(modality):
    core, sensory, tokenizer = setup()
    runtime = Brain3Runtime(
        core, tokenizer, sensory,
        learning_stage=LearningStage.DIALOGUE_POSTTRAINING,
        sensory_trained=True)
    signal = signal_for(modality)
    question = "hello sensor now"
    tokens = torch.tensor([tokenizer.encode(question).ids])
    with torch.no_grad():
        depths = sensory.forward_logits(
            core, signal, tokens, modality=modality, ticks=2,
            collect_depths=True, stage=runtime.learning_stage)
        runtime.observe_sensory(
            Observation(event_id="sensor_1", text=question, source="sensed"),
            signal, modality=modality)
        assert runtime.thought.ticks_done == tokens.shape[1] + 1
        for index, expected in enumerate(depths):
            if index:
                runtime.think_one()
            torch.testing.assert_close(runtime.logits(), expected)
        assert runtime.thought.ticks_done == tokens.shape[1] + 3


def test_sensory_credit_reaches_shared_f_and_frontend():
    core, sensory, _ = setup()
    logits = sensory.forward_logits(
        core, signal_for("image"), torch.tensor([[1, 2, 3]]), ticks=0)
    torch.nn.functional.cross_entropy(logits, torch.tensor([4])).backward()
    for parameters in (
        sensory.image_net.parameters(), core.liquid.parameters(),
        core.lm_head.parameters(),
    ):
        assert any(
            p.grad is not None and torch.isfinite(p.grad).all()
            and float(p.grad.abs().sum()) > 0.0 for p in parameters)
