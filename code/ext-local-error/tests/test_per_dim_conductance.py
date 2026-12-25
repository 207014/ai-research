"""Per-dimension conductance contract; default path remains cell-level."""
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


def _field(seed: int = 1) -> DivisionLocalErrorField:
    return DivisionLocalErrorField(DivisionLocalErrorConfig(
        input_dim=4, action_dim=1, output_dim=4, context_dim=2,
        n_cells=8, n_cells_init=8, state_dim=4,
        continuous_time=True, continuous_dt=0.1,
        conductance_synapse=True, per_dim_conductance=True,
        conductance_tau=0.5, hetero_state=True,
        sparse_readout=False, fixed_readout=False,
        per_cell_gain=False, direct_sum_readout=True,
        ensemble_loss=False, context_readout=True,
        output_loss="ce", mass_lr=0.0, split_rate=0.0,
        lr_state=0.01, lr_pred=0.01, max_weight=200.0,
        seed=seed))


def test_per_dim_shapes_and_update(tmp_path):
    field = _field()
    d = field.cfg.state_dim
    m_in = field.cfg.input_dim + field.cfg.action_dim
    assert field.w_syn.shape == (field.cfg.n_cells, d, m_in)
    assert field.E_syn.shape == (field.cfg.n_cells, d, m_in)
    assert field.g_syn.shape == (field.cfg.n_cells, d, m_in)
    assert field.V_cond.shape == (field.cfg.n_cells, d)
    assert field.W_c.shape == (field.cfg.n_cells, d)

    loss = field.observe_observation(
        _one_hot(1, 4), _one_hot(2, 4), torch.tensor([1.0]))
    assert torch.isfinite(torch.tensor(loss))
    assert field.V_cond.shape == (field.cfg.n_cells, d)
    p = field.predict_observation()
    assert torch.isclose(p.sum(), torch.tensor(1.0), atol=1e-6)

    path = tmp_path / "per_dim.pt"
    field.save(path)
    loaded = DivisionLocalErrorField.load(path)
    assert torch.equal(field.g_syn, loaded.g_syn)
    assert torch.equal(field.V_cond, loaded.V_cond)
    assert torch.equal(field.w_syn, loaded.w_syn)


def test_slow_mask_is_dimension_axis_not_cell_axis():
    # n_cells != state_dim on purpose: an n/d mix-up must fail here.
    field = DivisionLocalErrorField(DivisionLocalErrorConfig(
        input_dim=4, action_dim=1, output_dim=4, context_dim=2,
        n_cells=8, n_cells_init=8, state_dim=3,
        continuous_time=True, continuous_dt=0.1,
        conductance_synapse=True, per_dim_conductance=True,
        conductance_tau=0.5, hetero_state=True,
        hetero_R_log_mean=0.6931471805599453,
        hetero_R_log_sigma=0.4,
        hetero_tau_log_mean=-1.8971199848858813,
        hetero_tau_log_sigma=0.2,
        sparse_readout=False, fixed_readout=False,
        per_cell_gain=False, direct_sum_readout=True,
        ensemble_loss=False, context_readout=True,
        output_loss="ce", mass_lr=0.0, split_rate=0.0,
        lr_state=0.01, lr_pred=0.01, max_weight=200.0,
        seed=1))
    diagonal = field.R.diagonal(dim1=1, dim2=2)
    # Current hetero_state contract: R diagonal and tau are global per dimension.
    # Any future per-cell heterogeneity must fail here and update the mask to [n,d].
    assert torch.allclose(diagonal, diagonal[0].expand_as(diagonal))
    tau = field.tau_hidden_dims
    assert tau.shape == (field.cfg.state_dim,)
    slow = diagonal[0] > 2.0
    assert slow.shape == (field.cfg.state_dim,)
    assert slow.shape != (field.cfg.n_cells,)
    m = field.cfg.input_dim
    field.w_syn[:, slow, :m] = 0.0
    assert torch.count_nonzero(field.w_syn[:, slow, :m]) == 0
    assert torch.count_nonzero(field.w_syn[:, ~slow, :m]) > 0


def test_synapse_mask_survives_credit_update():
    field = _field()
    diagonal = field.R.diagonal(dim1=1, dim2=2)
    slow = diagonal[0] > 2.0
    m = field.cfg.input_dim
    mask = torch.ones_like(field.w_syn)
    mask[:, slow, :m] = 0.0
    field.set_synapse_mask(mask)
    assert torch.count_nonzero(field.w_syn[:, slow, :m]) == 0
    field.observe_observation(_one_hot(1, 4), _one_hot(2, 4),
                              torch.tensor([1.0]))
    assert torch.count_nonzero(field.w_syn[:, slow, :m]) == 0
    assert torch.count_nonzero(field.w_syn[:, ~slow, :m]) > 0
