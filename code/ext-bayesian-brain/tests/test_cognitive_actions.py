"""Selective evidence actions belong to the one cognitive F, not a toggle."""
from __future__ import annotations

from dataclasses import asdict

import pytest
import torch

from brain3.block_lm import BlockLMConfig, Brain3BlockLM
from brain3.cognitive_actions import verifier_action_loss
from brain3.learning_stages import LearningStage


TOKENS = torch.tensor([
    [3, 7, 9, 11, 4, 12],
    [5, 8, 13, 2, 6, 10],
], dtype=torch.long)


def tiny() -> Brain3BlockLM:
    torch.manual_seed(1234)
    return Brain3BlockLM(BlockLMConfig(
        vocab_size=31,
        dim=8,
        conv_channels=12,
        dilations=(1, 2),
        ticks=2,
        n_anchors=2,
    ))


def test_stop_head_and_plastic_population_are_always_present():
    net = tiny()
    assert "cognitive_stop_head.weight" in net.state_dict()
    assert "plastic.in_syn" in net.state_dict()
    assert "plastic.out" in net.state_dict()
    assert int(net.plastic.active.item()) == 0
    assert torch.count_nonzero(net.plastic.out).item() == 0
    assert torch.count_nonzero(net.cognitive_stop_head.weight).item() == 0


def test_legacy_config_without_plastic_field_loads_with_born_silent_extensions():
    original = tiny()
    legacy = asdict(original.config)
    legacy.pop("plastic_newborn_max")
    restored = Brain3BlockLM(BlockLMConfig(**legacy))
    legacy_state = {key: value for key, value in original.state_dict().items()
                    if not key.startswith(("cognitive_stop_head.", "plastic."))}
    missing = set(restored.state_dict()) - set(legacy_state)
    restored.load_state_dict(legacy_state, strict=False)
    assert missing == set(restored.state_dict()) - set(legacy_state)
    assert any(key.startswith("cognitive_stop_head.") for key in missing)
    assert any(key.startswith("plastic.") for key in missing)
    assert int(restored.plastic.active.item()) == 0
    assert torch.count_nonzero(restored.plastic.out).item() == 0
    assert torch.count_nonzero(restored.cognitive_stop_head.weight).item() == 0
    a = original.begin_thought(TOKENS[:1])
    b = restored.begin_thought(TOKENS[:1])
    ra = original.cognitive_step(a)
    rb = restored.cognitive_step(b)
    assert torch.equal(ra["thought"].state, rb["thought"].state)
    assert torch.equal(ra["self_logit"], rb["self_logit"])


def test_new_parameters_append_after_every_inherited_parameter():
    net = tiny()
    names = [name for name, _ in net.named_parameters()]
    new_prefixes = ("cognitive_stop_head.", "self_correction.", "plastic.")
    inherited = [name for name in names if not name.startswith(new_prefixes)]
    appended = [name for name in names if name.startswith(new_prefixes)]
    assert names == inherited + appended
    assert appended[0] == "cognitive_stop_head.weight"
    assert appended[-1].startswith("plastic.")


def test_growing_plastic_neurons_never_changes_the_inherited_function():
    net = tiny()
    a = net.begin_thought(TOKENS[:1])
    ra = net.cognitive_step(a)
    born = net.grow_plastic(4)
    assert born == 4
    assert int(net.plastic.active.item()) == 4
    b = net.begin_thought(TOKENS[:1])
    rb = net.cognitive_step(b)
    assert torch.equal(ra["thought"].state, rb["thought"].state)
    assert torch.equal(ra["self_logit"], rb["self_logit"])



def test_teacher_action_reads_the_verifier_selected_item_and_exposes_live_logits():
    net = tiny()
    thought = net.begin_thought(TOKENS)
    teacher = torch.tensor([0, 3])
    result = net.cognitive_step(
        thought,
        retrieval_action="teacher",
        teacher_memory_index=teacher,
        return_action_logits=True,
        return_trace=True,
    )
    assert torch.equal(result["trace"]["retrieval_argmax"], teacher)
    assert result["trace"]["retrieval_action"] == "teacher"
    assert result["action_logits"].shape == (2, TOKENS.shape[1] - 1)
    assert result["action_logits"].requires_grad


def test_reasoning_path_supports_per_tick_teacher_actions_and_evidence_mask():
    net = tiny()
    # Anchor 4 predicts token 5; the ordinary causal bank would contain source
    # positions 0..3.  The verifier further declares only positions 0 and 2 to
    # be legitimate evidence, proving the generic reasoning path can carry the
    # same selective-action supervision used by production side objectives.
    allowed = torch.zeros((2, 1, TOKENS.shape[1] - 1), dtype=torch.bool)
    allowed[:, :, 0] = True
    allowed[:, :, 2] = True
    teacher = torch.tensor([
        [0, 2],
        [2, 0],
    ])
    result = net.reasoning_logits(
        TOKENS,
        ticks=2,
        anchors=[4],
        retrieval_action="teacher",
        allowed_memory=allowed,
        teacher_memory_indices=teacher,
        return_action_logits=True,
        return_trace=True,
    )
    assert result["action_logits"].shape == (2, 2, 1, TOKENS.shape[1] - 1)
    assert result["self_logits"].shape == (2, 2, 1, 4)
    assert torch.equal(result["trace"][0]["retrieval_argmax"], teacher[0].unsqueeze(1))
    assert torch.equal(result["trace"][1]["retrieval_argmax"], teacher[1].unsqueeze(1))


def test_teacher_action_cannot_read_causally_forbidden_evidence():
    net = tiny()
    thought = net.begin_thought(TOKENS[:1])
    allowed = torch.zeros((1, 1, TOKENS.shape[1] - 1), dtype=torch.bool)
    allowed[..., 0] = True
    with pytest.raises(ValueError, match="causally unavailable"):
        net.cognitive_step(
            thought,
            allowed_memory=allowed,
            retrieval_action="teacher",
            teacher_memory_index=torch.tensor([1]),
        )


def test_hard_action_uses_one_selected_item_but_keeps_policy_gradient():
    net = tiny()
    thought = net.begin_thought(TOKENS[:1])
    result = net.cognitive_step(
        thought,
        retrieval_action="hard",
        return_action_logits=True,
        return_trace=True,
    )
    logits = result["action_logits"]
    chosen = result["trace"]["retrieval_argmax"]
    assert torch.equal(chosen, logits.argmax(-1))
    loss = result["thought"].state.square().mean()
    loss.backward()
    # Straight-through hard attention must leave a gradient path into the
    # addressing machinery; this is still the same F, not a detached router.
    assert net.context_memory.key.weight.grad is not None
    assert torch.isfinite(net.context_memory.key.weight.grad).all()


@pytest.mark.parametrize("retrieval_action", ["soft", "hard", "teacher"])
def test_masked_local_and_recalled_attention_has_no_empty_row_nan(retrieval_action):
    """Every retrieval action shares one finite, strictly reachable policy."""
    net = tiny()
    tokens = torch.tensor([[3, 7, 9, 11]], dtype=torch.long)
    thought = net.begin_thought(tokens)
    recalled_keys = torch.randn(1, 2, net.config.dim)
    recalled_values = torch.randn(1, 2, net.config.dim)
    net.attach_recalled_memory(
        thought,
        recalled_keys,
        recalled_values,
        ("r0", "r1"),
        stage=LearningStage.MEMORY_PRETRAINING,
    )
    # Three local transitions are followed by two recalled transitions.  The
    # first mask leaves only recalled evidence; the second leaves only local
    # evidence; the last intentionally leaves no legal item at all.
    masks = (
        torch.tensor([[[False, False, False, True, True]]]),
        torch.tensor([[[True, False, False, False, False]]]),
        torch.zeros((1, 1, 5), dtype=torch.bool),
    )
    for allowed in masks:
        net.zero_grad(set_to_none=True)
        current = net.begin_thought(tokens)
        net.attach_recalled_memory(
            current,
            recalled_keys,
            recalled_values,
            ("r0", "r1"),
            stage=LearningStage.MEMORY_PRETRAINING,
        )
        kwargs = {
            "allowed_memory": allowed,
            "include_recalled_memory": True,
            "learning_stage": LearningStage.MEMORY_PRETRAINING,
            "retrieval_action": retrieval_action,
            "return_action_logits": True,
            "return_trace": True,
        }
        if retrieval_action == "teacher":
            # A teacher index is only meaningful for a row with a legal item.
            kwargs["teacher_memory_index"] = torch.tensor([3 if allowed[0, 0, 3] else 0])
            if not bool(allowed.any()):
                with pytest.raises(ValueError, match="causally unavailable"):
                    net.cognitive_step(current, **kwargs)
                continue
        result = net.cognitive_step(current, **kwargs)
        attention = result["attention"]
        assert attention is not None
        assert torch.isfinite(attention).all()
        assert torch.isfinite(result["confidence"]).all()
        assert torch.equal(attention[~allowed], torch.zeros_like(attention[~allowed]))
        if bool(allowed.any()):
            assert torch.allclose(attention.sum(-1), torch.ones((1, 1)))
        else:
            assert torch.equal(attention, torch.zeros_like(attention))
            assert result["trace"]["retrieval_argmax"].item() == -1
            assert result["trace"]["retrieval_policy_argmax"].item() == -1
        logits = result["action_logits"]
        assert torch.isfinite(logits[allowed.squeeze(0)]).all() if bool(allowed.any()) else True
        assert torch.isneginf(logits[~allowed.squeeze(0)]).all()
        result["thought"].state.square().mean().backward()
        for parameter in net.parameters():
            if parameter.grad is not None:
                assert torch.isfinite(parameter.grad).all()


@pytest.mark.parametrize("retrieval_action", ["soft", "hard", "teacher"])
@pytest.mark.parametrize(
    ("gate_logit", "allowed", "selected"),
    [
        (1000.0, [True, False, False, False, False], 0),
        (-1000.0, [False, False, False, True, False], 3),
    ],
)
def test_single_reachable_bank_keeps_full_attention_at_saturated_gate(
        retrieval_action, gate_logit, allowed, selected):
    net = tiny()
    tokens = torch.tensor([[3, 7, 9, 11]], dtype=torch.long)
    thought = net.begin_thought(tokens)
    net.attach_recalled_memory(
        thought,
        torch.randn(1, 2, net.config.dim),
        torch.randn(1, 2, net.config.dim),
        ("r0", "r1"),
        stage=LearningStage.MEMORY_PRETRAINING,
    )
    with torch.no_grad():
        net.recall_gate.fill_(gate_logit)

    kwargs = {
        "allowed_memory": torch.tensor([[allowed]], dtype=torch.bool),
        "include_recalled_memory": True,
        "learning_stage": LearningStage.MEMORY_PRETRAINING,
        "retrieval_action": retrieval_action,
        "return_action_logits": True,
        "return_trace": True,
    }
    if retrieval_action == "teacher":
        kwargs["teacher_memory_index"] = torch.tensor([selected])
    result = net.cognitive_step(thought, **kwargs)

    attention = result["attention"]
    expected = torch.zeros_like(attention)
    expected[..., selected] = 1.0
    assert torch.equal(attention, expected)
    assert result["confidence"].item() == 1.0
    assert result["trace"]["retrieval_policy_argmax"].item() == selected
    result["thought"].state.square().mean().backward()
    for parameter in net.parameters():
        if parameter.grad is not None:
            assert torch.isfinite(parameter.grad).all()


def test_recalled_only_bank_with_empty_local_axis_keeps_attention_at_gate_zero():
    net = tiny()
    thought = net.begin_thought(torch.tensor([[3]], dtype=torch.long))
    net.attach_recalled_memory(
        thought,
        torch.randn(1, 2, net.config.dim),
        torch.randn(1, 2, net.config.dim),
        ("r0", "r1"),
        stage=LearningStage.MEMORY_PRETRAINING,
    )
    with torch.no_grad():
        net.recall_gate.fill_(-1000.0)
    result = net.cognitive_step(
        thought,
        allowed_memory=torch.tensor([[[True, False]]]),
        include_recalled_memory=True,
        learning_stage=LearningStage.MEMORY_PRETRAINING,
        retrieval_action="soft",
        return_trace=True,
    )
    assert torch.equal(result["attention"], torch.tensor([[[1.0, 0.0]]]))
    assert result["confidence"].item() == 1.0
    assert result["trace"]["retrieval_policy_argmax"].item() == 0
    result["thought"].state.square().mean().backward()
    for parameter in net.parameters():
        if parameter.grad is not None:
            assert torch.isfinite(parameter.grad).all()


def test_empty_local_and_recalled_banks_are_a_finite_no_read_transition():
    net = tiny()
    thought = net.begin_thought(torch.tensor([[3]], dtype=torch.long))
    result = net.cognitive_step(thought, return_action_logits=True, return_trace=True)
    assert result["attention"] is None
    assert torch.isfinite(result["thought"].state).all()
    assert torch.equal(result["confidence"], torch.zeros_like(result["confidence"]))
    assert result["trace"]["retrieval_argmax"].item() == -1
    assert result["trace"]["retrieval_policy_argmax"].item() == -1


def test_stop_head_is_zero_born_and_does_not_change_state_transition():
    net = tiny()
    a = net.begin_thought(TOKENS[:1])
    ra = net.cognitive_step(a)
    assert torch.equal(ra["self_logit"], torch.zeros_like(ra["self_logit"]))
    # The head never feeds back into F: randomising it moves the decision but
    # not the state transition.
    with torch.no_grad():
        net.cognitive_stop_head.weight.normal_()
    b = net.begin_thought(TOKENS[:1])
    rb = net.cognitive_step(b)
    assert torch.equal(ra["thought"].state, rb["thought"].state)
    assert not torch.equal(ra["self_logit"], rb["self_logit"])


def test_verifier_action_loss_trains_retrieval_and_stop_on_the_same_valid_ticks():
    logits = torch.tensor([
        [4.0, 0.0, -2.0],
        [0.0, 1.0, 3.0],
        [2.0, 1.0, 0.0],
    ], requires_grad=True)
    stop_logit = torch.zeros(3, requires_grad=True)
    targets = torch.tensor([0, 2, 1])
    stop_target = torch.tensor([0.0, 1.0, 1.0])
    valid = torch.tensor([True, True, False])

    loss = verifier_action_loss(
        logits,
        targets,
        stop_logit=stop_logit,
        stop_target=stop_target,
        valid_mask=valid,
    )
    assert loss.supervised_retrievals == 2
    assert loss.supervised_stops == 2
    assert loss.total.requires_grad
    loss.total.backward()
    assert logits.grad is not None
    assert stop_logit.grad is not None
    assert torch.equal(logits.grad[2], torch.zeros_like(logits.grad[2]))
    assert stop_logit.grad[2].item() == 0.0
