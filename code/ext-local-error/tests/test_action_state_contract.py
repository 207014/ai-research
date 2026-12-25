"""Action/heterogeneous state contract for the single local-error field."""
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
        n_cells=8, n_cells_init=8, state_dim=8,
        continuous_time=True, continuous_dt=0.1,
        conductance_synapse=True, conductance_tau=0.5,
        hetero_state=True,
        sparse_readout=False, fixed_readout=False,
        per_cell_gain=False, direct_sum_readout=True,
        ensemble_loss=False, context_readout=True,
        output_loss="ce", mass_lr=0.0, split_rate=0.0,
        lr_state=0.01, lr_pred=0.01, max_weight=200.0,
        seed=seed))


def test_action_dim_enters_state_and_checkpoint(tmp_path):
    field = _field()
    assert field.W.shape[2] == field.cfg.input_dim + field.cfg.action_dim
    assert field.beta_hidden.shape == (field.cfg.state_dim,)
    assert field.A.numel() == 0  # action_readout defaults off
    obs = _one_hot(1, 4)
    nxt = _one_hot(2, 4)
    loss = field.observe_observation(obs, nxt, torch.tensor([1.0]))
    assert torch.isfinite(torch.tensor(loss))
    p = field.predict_observation()
    assert torch.isclose(p.sum(), torch.tensor(1.0), atol=1e-6)

    path = tmp_path / "action_state.pt"
    field.save(path)
    loaded = DivisionLocalErrorField.load(path)
    assert torch.equal(field.beta_hidden, loaded.beta_hidden)
    assert torch.equal(field.tau_hidden_dims, loaded.tau_hidden_dims)
    assert torch.equal(field.W, loaded.W)


def test_activity_contract_w_syn_is_live_and_W_is_not():
    def state_after(field, *, w_perturb=0.0, W_perturb=0.0):
        field.reset_thought()
        if w_perturb:
            field.w_syn[0, 1] += w_perturb
        if W_perturb:
            field.W[0, 0, 0] += W_perturb
        field.advance_observation(_one_hot(1, 4), torch.tensor([1.0]))
        return field.H_prev.clone()

    base = state_after(_field())
    w_state = state_after(_field(), w_perturb=0.5)
    W_state = state_after(_field(), W_perturb=1.0)
    assert not torch.equal(base, w_state)
    assert torch.equal(base, W_state)
