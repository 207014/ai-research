"""The born-silent vector-state neuron bank inside the one F."""
from __future__ import annotations

import torch

from brain3.block_lm import Brain3BlockLM, BlockLMConfig
from brain3.neuron_computer import NeuronComputerBank


def _model() -> Brain3BlockLM:
    return Brain3BlockLM(BlockLMConfig(
        vocab_size=47, dim=16, conv_channels=4, dilations=(1, 2),
        ticks=2, n_anchors=2, plastic_newborn_max=8)).eval()


def test_bank_is_born_silent_and_parameter_count_is_unchanged():
    model = _model()
    assert float(model.neuron_computer.gate) == 0.0
    assert bool(model.neuron_computer.learning) is False
    # Buffers are not Parameters: the inherited optimizer identity is intact.
    assert not any("neuron_computer" in name
                   for name, _ in model.named_parameters())
    assert any(name.startswith("neuron_computer.")
               for name in model.state_dict())


def test_inherited_state_without_bank_loads_with_silent_bank():
    model = _model()
    state = {k: v for k, v in model.state_dict().items()
             if not k.startswith("neuron_computer.")}
    model2 = _model()
    model2.load_state_dict(state, strict=True)
    assert float(model2.neuron_computer.gate) == 0.0
    assert bool(model2.neuron_computer.learning) is False


def test_bank_local_prediction_error_decreases_without_backprop():
    bank = NeuronComputerBank(8, n_cells=16, state_dim=4)
    bank.set_learning(True)
    x = torch.randn(1, 32)
    target = torch.randn(1, 8)
    first = bank.observe(x, target)
    for _ in range(80):
        last = bank.observe(x, target)
    assert last < first
    assert torch.isfinite(bank.W).all()


def test_bank_state_roundtrips_in_the_model_state_dict():
    model = _model()
    model.neuron_computer.set_gate(0.25)
    model.neuron_computer.set_learning(True)
    state = model.state_dict()
    model2 = _model()
    model2.load_state_dict(state, strict=True)
    assert float(model2.neuron_computer.gate) == 0.25
    assert bool(model2.neuron_computer.learning) is True
    torch.testing.assert_close(model2.neuron_computer.W, model.neuron_computer.W)


def test_bank_stays_bounded_over_a_long_closed_loop():
    model = _model().train()
    model.neuron_computer.set_learning(True)
    model.neuron_computer.set_gate(1.0)
    tokens = torch.tensor([[1, 2, 3, 4]])
    thought = model.begin_thought(tokens)
    errors = []
    with torch.no_grad():
        for _ in range(300):
            model.cognitive_step(thought)
            errors.append(float(model.neuron_computer.last_error))
            assert torch.isfinite(thought.state).all()
    assert max(errors) < 1000.0
    assert float(thought.state.norm()) < 1024.0


def test_open_bank_rejects_batch_bigger_than_one():
    model = _model().eval()
    model.neuron_computer.set_gate(0.2)
    tokens = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
    thought = model.begin_thought(tokens)
    import pytest
    with pytest.raises(ValueError):
        model.cognitive_step(thought)


def test_widen_model_preserves_bank_four_way_mapping():
    from brain3.structural_growth import widen_model
    parent = _model()
    child = widen_model(parent, 32, seed=17)
    old_w = parent.neuron_computer.W
    new_w = child.neuron_computer.W
    old_dim = parent.config.dim
    new_dim = child.config.dim
    for part in range(4):
        old_lo = part * old_dim
        new_lo = part * new_dim
        torch.testing.assert_close(
            new_w[..., new_lo:new_lo + old_dim],
            old_w[..., old_lo:old_lo + old_dim], rtol=0.0, atol=0.0)
    old_q = parent.neuron_computer.Q
    new_q = child.neuron_computer.Q
    torch.testing.assert_close(new_q[..., :old_dim], old_q, rtol=0.0, atol=0.0)
    assert float(new_q[..., old_dim:].abs().sum()) == 0.0


def test_open_bank_rejects_parallel_anchor_slots():
    model = _model().eval()
    model.neuron_computer.set_gate(0.2)
    tokens = torch.tensor([[1, 2, 3, 4]])
    import pytest
    with pytest.raises(ValueError):
        model.reasoning_logits(tokens, anchors=[1, 3], ticks=2)


def test_bank_readout_rescales_with_target_scale():
    bank = NeuronComputerBank(8, n_cells=8, state_dim=4)
    x = torch.randn(1, 32)
    bank.target_scale.fill_(1.0)
    y1 = bank(x)
    bank.target_scale.fill_(10.0)
    y10 = bank(x)
    torch.testing.assert_close(y10, 10.0 * y1, rtol=1e-6, atol=1e-6)


def test_set_gate_rejects_out_of_range():
    bank = NeuronComputerBank(8, n_cells=4, state_dim=4)
    import pytest
    with pytest.raises(ValueError):
        bank.set_gate(1.1)


def test_bank_can_close_the_loop_when_the_gate_is_open():
    model = _model().train()
    model.set_neuron_learning(True)
    model.set_neuron_gate(0.2)
    tokens = torch.tensor([[1, 2, 3, 4]])
    thought = model.begin_thought(tokens)
    errors = []
    with torch.no_grad():
        for _ in range(20):
            step = model.cognitive_step(thought)
            errors.append(float(model.neuron_computer.last_error))
            assert torch.isfinite(thought.state).all()
    assert all(torch.isfinite(torch.tensor(errors)))
    assert abs(float(model.neuron_computer.gate) - 0.2) < 1e-6


def _trace_states(model: Brain3BlockLM, tokens: torch.Tensor, steps: int = 6) -> torch.Tensor:
    thought = model.begin_thought(tokens)
    states = []
    with torch.no_grad():
        for _ in range(steps):
            model.cognitive_step(thought)
            states.append(thought.state.detach().clone())
    return torch.stack(states)


def test_old_checkpoint_injection_overrides_stale_gate_and_learning():
    model = _model()
    state = {k: v for k, v in model.state_dict().items()
             if not k.startswith("neuron_computer.")}
    model.neuron_computer.set_gate(0.5)
    model.neuron_computer.set_learning(True)
    model.neuron_computer.H_prev.fill_(1.0)
    model.load_state_dict(state, strict=True)
    assert float(model.neuron_computer.gate) == 0.0
    assert bool(model.neuron_computer.learning) is False
    assert float(model.neuron_computer.H_prev.abs().sum()) == 0.0


def test_gate_zero_is_a_function_neutral_cognitive_step():
    model = _model()
    state = model.state_dict()
    other = _model()
    other.load_state_dict(state, strict=True)
    # Different local bank weights must not matter while the gate is zero.
    other.neuron_computer.W.add_(0.1)
    tokens = torch.tensor([[1, 2, 3, 4]])
    a = _trace_states(model, tokens)
    b = _trace_states(other, tokens)
    torch.testing.assert_close(a, b, rtol=0.0, atol=0.0)


def test_open_gate_changes_the_cognitive_step():
    model = _model()
    state = model.state_dict()
    other = _model()
    other.load_state_dict(state, strict=True)
    other.neuron_computer.set_gate(0.2)
    tokens = torch.tensor([[1, 2, 3, 4]])
    a = _trace_states(model, tokens)
    b = _trace_states(other, tokens)
    assert not torch.allclose(a, b, rtol=0.0, atol=0.0)
