"""Latched parity toggle: one non-zero action flips slow state and releases."""
from __future__ import annotations

import torch

from brain3.local_error_division import (
    DivisionLocalErrorConfig,
    DivisionLocalErrorField,
)


def _field() -> DivisionLocalErrorField:
    return DivisionLocalErrorField(DivisionLocalErrorConfig(
        input_dim=4, action_dim=1, action_readout=True,
        latched_toggle=True, toggle_gain=1.0, toggle_ticks=40,
        output_dim=4, context_dim=2, n_cells=8, n_cells_init=8,
        state_dim=8, continuous_time=True, continuous_dt=0.1,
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


def _slow(field):
    return field.R.diagonal(dim1=1, dim2=2)[0] > 2.0


def _pulse(field, action: float) -> None:
    slow = _slow(field)
    field.reset_thought()
    field.H_prev[:, slow] = 0.4293
    field.begin_toggle(action)
    for _ in range(field.cfg.toggle_ticks):
        field.advance_observation(torch.zeros(4), torch.tensor([0.0]))
    # release
    for _ in range(5):
        field.advance_observation(torch.zeros(4), torch.tensor([0.0]))


def test_single_nonzero_action_flips_all_slow_dims():
    field = _field()
    _pulse(field, -1.0)
    slow = _slow(field)
    assert bool((field.H_prev[0, slow] < 0).all())


def test_two_nonzero_actions_return_to_original_sign():
    field = _field()
    slow = _slow(field)
    field.reset_thought()
    field.H_prev[:, slow] = 0.4293
    for _ in range(2):
        field.begin_toggle(-1.0)
        for _ in range(field.cfg.toggle_ticks):
            field.advance_observation(torch.zeros(4), torch.tensor([0.0]))
        for _ in range(5):
            field.advance_observation(torch.zeros(4), torch.tensor([0.0]))
    assert bool((field.H_prev[0, slow] > 0).all())


def test_zero_action_does_not_flip():
    field = _field()
    slow = _slow(field)
    field.reset_thought()
    field.H_prev[:, slow] = 0.4293
    field.begin_toggle(0.0)
    for _ in range(40):
        field.advance_observation(torch.zeros(4), torch.tensor([0.0]))
    assert bool((field.H_prev[0, slow] > 0).all())


def test_toggle_state_tracks_action_parity():
    field = _field()
    slow = _slow(field)
    field.reset_thought()
    field.H_prev[:, slow] = 0.4293
    for k in range(4):
        field.begin_toggle(-1.0)
        for _ in range(field.cfg.toggle_ticks):
            field.advance_observation(torch.zeros(4), torch.tensor([0.0]))
        for _ in range(5):
            field.advance_observation(torch.zeros(4), torch.tensor([0.0]))
        sign_negative = bool((field.H_prev[0, slow] < 0).all())
        assert sign_negative == (k % 2 == 0)


def test_readout_has_no_world_z_input():
    import inspect
    sig = inspect.signature(DivisionLocalErrorField.predict_observation)
    assert "z" not in sig.parameters
    assert "world_z" not in sig.parameters
    sig2 = inspect.signature(DivisionLocalErrorField.learn_observation)
    assert "z" not in sig2.parameters
    assert "world_z" not in sig2.parameters


def test_hand_written_world_basis_is_off_by_default():
    from tests.test_toggle_drive import _field
    field = _field()
    assert field.P_int.numel() == 0 or not field.cfg.world_specific_basis
