"""Regression tests for the evidence copy channel and think-first memory wiring.

Reading the code found the copy channel silently dead: it aligned copy token ids
with the LOCAL causal bank length instead of the recalled evidence bank, so real
calls (E evidence transitions vs T-1 prompt tokens) never mixed copy
probabilities and the third self-model channel never trained.
"""
from __future__ import annotations

import torch

from brain3.block_lm import Brain3BlockLM, BlockLMConfig
from brain3.learning_stages import LearningStage


def tiny() -> Brain3BlockLM:
    return Brain3BlockLM(BlockLMConfig(
        vocab_size=64, dim=16, conv_channels=8, ticks=2, n_anchors=4,
        context_residual_dilations=(), cognitive_expansion_blocks=1,
        cognitive_expansion_hidden=8, plastic_newborn_max=8))


def recalled_bank(evidence: int = 3):
    return (torch.randn(1, evidence, 16), torch.randn(1, evidence, 16))


def test_copy_channel_activates_on_the_recalled_bank():
    model = tiny().eval()
    keys, values = recalled_bank(3)
    tokens = torch.randint(1, 60, (1, 20))
    output = model.reasoning_logits(
        tokens, anchors=[10], ticks=2, include_recalled_memory=True,
        learning_stage=LearningStage.DIALOGUE_POSTTRAINING,
        recalled_keys=keys, recalled_values=values,
        recalled_evidence_ids=("a", "b", "c"), copy_token_ids=[7, 8, 9])
    assert output.get("copy_gate") is not None
    assert 0.0 <= float(output["copy_gate"]) <= 1.0


def test_copy_channel_rejects_ids_that_do_not_match_evidence():
    model = tiny().eval()
    keys, values = recalled_bank(3)
    tokens = torch.randint(1, 60, (1, 20))
    try:
        model.reasoning_logits(
            tokens, anchors=[10], ticks=2, include_recalled_memory=True,
            learning_stage=LearningStage.DIALOGUE_POSTTRAINING,
            recalled_keys=keys, recalled_values=values,
            recalled_evidence_ids=("a", "b", "c"), copy_token_ids=[7])
    except ValueError as exc:
        assert "evidence" in str(exc)
    else:  # pragma: no cover - the silent skip is exactly the old bug
        raise AssertionError("misaligned copy ids must fail loudly")
