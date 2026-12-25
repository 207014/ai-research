"""Per-dimension geometry: persistence, action flip, observation isolation."""
from __future__ import annotations

import torch

from brain3.local_error_division import (
    DivisionLocalErrorConfig,
    DivisionLocalErrorField,
)


def _one_hot(i: int, n: int) -> torch.Tensor:
    x = torch.zeros(n)
    x[i] = 1.0
    return x


def _field(*, align: bool = False) -> DivisionLocalErrorField:
    field = DivisionLocalErrorField(DivisionLocalErrorConfig(
        input_dim=4, action_dim=1, action_readout=True,
        align_action_polarity=align,
        output_dim=4, context_dim=2,
        n_cells=8, n_cells_init=8, state_dim=8,
        continuous_time=True, continuous_dt=0.1,
        conductance_synapse=True, per_dim_conductance=True,
        conductance_tau=0.5, hetero_state=True,
        hetero_R_log_mean=0.6931471805599453,
        hetero_R_log_sigma=0.4,
        sparse_readout=False, fixed_readout=False,
        per_cell_gain=False, direct_sum_readout=True,
        ensemble_loss=False, context_readout=True,
        output_loss="ce", mass_lr=0.0, split_rate=0.0,
        lr_state=0.01, lr_pred=0.01, max_weight=200.0,
        seed=1))
    field.W_c *= 14.0 / 0.5
    return field


def _masked(field: DivisionLocalErrorField) -> torch.Tensor:
    diagonal = field.R.diagonal(dim1=1, dim2=2)
    slow = diagonal[0] > 2.0
    fast = field.tau_hidden_dims < 0.1
    assert slow.any() and fast.any()
    field.w_syn[:, slow, :field.cfg.input_dim] = 0.0
    field.w_syn[:, fast, field.cfg.input_dim] = 0.0
    return slow


def _run(field, steps: int, obs: torch.Tensor, action: float) -> torch.Tensor:
    field.reset_thought()
    slow = _masked(field)
    field.H_prev[:, slow] = 0.4293
    for _ in range(steps):
        field.advance_observation(obs, torch.tensor([action]))
    return field.H_prev[0, slow]


def test_slow_dims_persist_without_observation_drive():
    field = _field()
    slow = _masked(field)
    field.reset_thought()
    field.H_prev[:, slow] = 0.4293
    for _ in range(100):
        field.advance_observation(torch.zeros(4), torch.tensor([0.0]))
    assert bool((field.H_prev[0, slow] > 0).all())


def test_observation_alone_does_not_flip_slow_dims():
    field = _field()
    before = _run(field, 40, _one_hot(1, 4), 0.0)
    assert bool((before > 0).all())


def test_action_pulse_flips_at_least_one_slow_dim():
    field = _field()
    after = _run(field, 40, torch.zeros(4), 1.0)
    assert bool((after < 0).any())


def test_readout_action_is_required_when_enabled():
    field = _field()
    field.reset_thought()
    try:
        field.predict_observation()
    except ValueError as exc:
        assert "action" in str(exc)
    else:
        raise AssertionError("action_readout must require action at prediction")
    p = field.predict_observation(torch.tensor([1.0]))
    assert torch.isclose(p.sum(), torch.tensor(1.0), atol=1e-6)


def test_aligned_action_polarity_flips_all_slow_dims():
    field = _field(align=True)
    after = _run(field, 40, torch.zeros(4), -1.0)
    assert bool((after < 0).all())
