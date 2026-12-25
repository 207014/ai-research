"""Readout-side corollary discharge contract: A is a parameter, not state."""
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


def _field(*, action_readout: bool = True,
           n_cells: int = 8, n_cells_init: int | None = None
           ) -> DivisionLocalErrorField:
    return DivisionLocalErrorField(DivisionLocalErrorConfig(
        input_dim=4, action_dim=1, action_readout=action_readout,
        output_dim=4, context_dim=2,
        n_cells=n_cells,
        n_cells_init=n_cells if n_cells_init is None else n_cells_init,
        state_dim=8, continuous_time=True, continuous_dt=0.1,
        conductance_synapse=True, per_dim_conductance=True,
        conductance_tau=0.5, hetero_state=True,
        sparse_readout=False, fixed_readout=False,
        per_cell_gain=False, direct_sum_readout=True,
        ensemble_loss=False, context_readout=True,
        output_loss="ce", mass_lr=0.0, split_rate=0.0,
        lr_state=0.01, lr_pred=0.01, max_weight=200.0,
        seed=1))


def test_action_readout_default_off_is_noop():
    off = _field(action_readout=False)
    assert off.A.numel() == 0
    off.reset_thought()
    p = off.predict_observation()
    assert torch.isclose(p.sum(), torch.tensor(1.0), atol=1e-6)


def test_action_readout_perturbation_changes_logits():
    field = _field()
    field.reset_thought()
    before = field.predict_observation(torch.tensor([1.0]))
    field.A[0, 0] += 0.5
    after = field.predict_observation(torch.tensor([1.0]))
    assert not torch.allclose(before, after)


def test_action_readout_checkpoint_roundtrip_and_reset():
    field = _field()
    field.A[0, 0] = 0.3
    field.reset_thought()
    assert torch.isclose(field.A[0, 0], torch.tensor(0.3))
    path = None
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "readout.pt"
        field.save(path)
        loaded = DivisionLocalErrorField.load(path)
        assert torch.equal(field.A, loaded.A)


def test_action_readout_split_inherits_A():
    field = _field(n_cells=4, n_cells_init=2)
    field.A[0, 0] = 0.7
    assert field._divide_once()
    children = [i for i, p in enumerate(field.parent_of.tolist()) if p >= 0]
    assert children
    child = children[0]
    parent = int(field.parent_of[child])
    assert torch.equal(field.A[child], field.A[parent])


def test_old_checkpoint_without_A_is_rejected():
    field = _field()
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "old.pt"
        field.save(path)
        payload = torch.load(path, map_location="cpu", weights_only=False)
        del payload["tensors"]["A"]
        torch.save(payload, path)
        try:
            DivisionLocalErrorField.load(path)
        except RuntimeError as exc:
            assert "checkpoint" in str(exc)
        else:
            raise AssertionError("checkpoint without A must be rejected")


def test_online_gain_is_bounded_and_persisted(tmp_path):
    field = _field()
    field.cfg = field.cfg  # config is immutable snapshot; online flag below
    from brain3.local_error_division import DivisionLocalErrorConfig
    cfg = DivisionLocalErrorConfig(**{**field.cfg.__dict__, "online_adapt": True,
                                      "gain_eta": 0.5, "gain_min": 0.2,
                                      "gain_max": 2.0})
    field = DivisionLocalErrorField(cfg)
    field.adapt_state_gain(torch.zeros(field.cfg.state_dim))
    assert bool((field.state_gain >= 0.2).all())
    assert bool((field.state_gain <= 2.0).all())
    path = tmp_path / "gain.pt"
    field.save(path)
    loaded = DivisionLocalErrorField.load(path)
    assert torch.equal(field.state_gain, loaded.state_gain)
