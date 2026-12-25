"""Optimizer restore must match parameters, not silently skip them."""
from __future__ import annotations

import pytest
import torch

from brain3.block_lm import Brain3BlockLM, BlockLMConfig
from brain3.checkpoint import restore_optimizer_state


def tiny():
    return Brain3BlockLM(BlockLMConfig(
        vocab_size=47, dim=8, conv_channels=8, dilations=(1, 2), ticks=2,
        n_anchors=4, context_residual_dilations=(),
        cognitive_expansion_blocks=0, cognitive_expansion_hidden=0,
        plastic_newborn_max=8))


def populated_state(model):
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    for parameter in model.parameters():
        parameter.grad = torch.ones_like(parameter)
    optimizer.step()
    state = optimizer.state_dict()
    state["param_names"] = [name for name, _parameter in model.named_parameters()]
    return state


def test_same_parameter_set_restores_exactly():
    model = tiny()
    saved = populated_state(model)
    restored = torch.optim.Adam(model.parameters(), lr=1e-3)
    result = restore_optimizer_state(restored, model, saved)
    assert result == {"restored": True, "new_params": []}
    first_parameter = next(iter(model.parameters()))
    assert restored.state[first_parameter]["step"].item() == 1


def test_appended_function_neutral_parameter_starts_fresh_and_is_reported():
    model = tiny()
    saved = populated_state(model)
    appended = torch.nn.Parameter(torch.zeros(2))
    model.register_parameter("later_born_channel", appended)
    extended = torch.optim.Adam(model.parameters(), lr=1e-3)
    result = restore_optimizer_state(extended, model, saved)
    assert result["restored"] is True
    assert result["new_params"] == ["later_born_channel"]
    first_parameter = next(iter(model.parameters()))
    assert extended.state[first_parameter]["step"].item() == 1


def test_checkpoint_with_unknown_parameters_raises_instead_of_skipping():
    bigger = tiny()
    bigger.register_parameter("later_born_channel",
                              torch.nn.Parameter(torch.zeros(2)))
    saved = populated_state(bigger)
    current = tiny()
    with pytest.raises(ValueError, match="does not have"):
        restore_optimizer_state(
            torch.optim.Adam(current.parameters(), lr=1e-3), current, saved)


def test_legacy_state_without_names_restores_only_on_identical_count():
    model = tiny()
    saved = dict(populated_state(model))
    saved.pop("param_names")
    restored = torch.optim.Adam(model.parameters(), lr=1e-3)
    assert restore_optimizer_state(restored, model, saved)["restored"] is True
    bigger = tiny()
    bigger.register_parameter("later_born_channel",
                              torch.nn.Parameter(torch.zeros(2)))
    extended = torch.optim.Adam(bigger.parameters(), lr=1e-3)
    with pytest.raises(ValueError, match="refusing to guess"):
        restore_optimizer_state(extended, bigger, saved)

def test_full_checkpoint_root_is_restored_by_name():
    model = tiny()
    optimizer_state = populated_state(model)
    names = optimizer_state.pop("param_names")
    checkpoint = {"optimizer": optimizer_state, "param_names": names}
    restored = torch.optim.Adam(model.parameters(), lr=1e-3)
    result = restore_optimizer_state(restored, model, checkpoint)
    assert result == {"restored": True, "new_params": []}
