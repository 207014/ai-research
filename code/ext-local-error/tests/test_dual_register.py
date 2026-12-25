"""Dual-register design: action updates observation register by the exact shift."""
from __future__ import annotations

import torch

from brain3.local_error_division import (
    DivisionLocalErrorConfig,
    DivisionLocalErrorField,
)


def _field() -> DivisionLocalErrorField:
    return DivisionLocalErrorField(DivisionLocalErrorConfig(
        input_dim=4, action_dim=1, output_dim=4, context_dim=2,
        n_cells=8, n_cells_init=8, state_dim=8,
        continuous_time=True, continuous_dt=0.1,
        conductance_synapse=True, per_dim_conductance=True,
        conductance_tau=0.5, hetero_state=True,
        hetero_R_log_mean=0.6931471805599453,
        hetero_R_log_sigma=0.4,
        dual_register=True, latched_toggle=True,
        sparse_readout=False, fixed_readout=False,
        per_cell_gain=False, direct_sum_readout=True,
        ensemble_loss=False, context_readout=True,
        output_loss="ce", mass_lr=0.0, split_rate=0.0,
        lr_state=0.01, lr_pred=0.01, max_weight=200.0,
        seed=1))


def _oh(i: int) -> torch.Tensor:
    x = torch.zeros(4)
    x[i] = 1.0
    return x


def test_register_shift_matches_world_formula():
    field = _field()
    slow = field.R.diagonal(dim1=1, dim2=2)[0] > 2.0
    zsign = {0: 1.0, 1: -1.0}
    for b in range(4):
        for z in (0, 1):
            for a in (-1, 0, 1):
                field.reset_thought()
                field.H_prev[:, slow] = zsign[z] * 0.4293
                field.set_observation_register(_oh(b))
                field.begin_toggle(a)
                b2 = int(torch.argmax(field.predict_observation()))
                expected = (b + (2 * b + z + a) % 8 // 2 - b) % 4
                expected = (b + int((z + a) // 2)) % 4
                assert b2 == expected, (b, z, a, b2, expected)


def test_dual_register_roundtrip(tmp_path):
    field = _field()
    field.set_observation_register(_oh(2))
    path = tmp_path / "dual.pt"
    field.save(path)
    loaded = DivisionLocalErrorField.load(path)
    assert torch.equal(field.obs_register, loaded.obs_register)


def test_core_field_has_no_state_table_baseline():
    field = _field()
    assert not hasattr(field, "T_reg")
    assert not hasattr(field, "learned_register")
