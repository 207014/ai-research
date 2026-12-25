"""Continuous-time core tests: ZOH trace, exponential Euler, freeze/resume."""
from __future__ import annotations

import math
import tempfile
from pathlib import Path

import torch

from brain3.local_error_division import (
    DivisionLocalErrorConfig,
    DivisionLocalErrorField,
)


def _field(**kwargs) -> DivisionLocalErrorField:
    kwargs.setdefault("sparse_readout", True)
    kwargs.setdefault("sparse_history", 1)
    kwargs.setdefault("sparse_dim", 32)
    kwargs.setdefault("sparse_k", 8)
    kwargs.setdefault("activation_eta", 0.0)
    cfg = DivisionLocalErrorConfig(
        input_dim=8, output_dim=4, n_cells=16, n_cells_init=16,
        state_dim=2, context_dim=2,
        continuous_time=True, continuous_dt=0.1,
        continuous_tau_input=1.0, continuous_tau_hidden=1.0,
        **kwargs)
    return DivisionLocalErrorField(cfg)


def _x(field: DivisionLocalErrorField, index: int = 0) -> torch.Tensor:
    out = torch.zeros(field.cfg.input_dim); out[index] = 1.0
    return out


def test_zoh_input_trace_matches_exact_discretization():
    field = _field()
    alpha = math.exp(-field.cfg.continuous_dt / field.cfg.continuous_tau_input)
    field.reset_thought()
    field.advance(_x(field))
    expected = (1.0 - alpha) * _x(field)
    assert torch.allclose(field.input_trace, expected, atol=1e-7)
    field.advance(torch.zeros(field.cfg.input_dim))
    assert torch.allclose(field.input_trace, alpha * expected, atol=1e-7)


def test_exponential_euler_hidden_step():
    field = _field(init_scale=0.0)
    field.reset_thought()
    field.bias.fill_(0.5)
    beta = math.exp(-field.cfg.continuous_dt / field.cfg.continuous_tau_hidden)
    field.advance(torch.zeros(field.cfg.input_dim))
    gate = field._gate(None)
    equilibrium = torch.tanh(field.bias) * gate[:, None]
    expected = (1.0 - beta) * equilibrium
    assert torch.allclose(field.H_prev, expected, atol=1e-7)


def test_freeze_resume_preserves_state():
    field = _field()
    field.reset_thought()
    field.advance(_x(field))
    before = field.snapshot_thought()
    field.freeze_thought()
    field.resume_thought()
    after = field.snapshot_thought()
    for key in before:
        assert torch.equal(before[key], after[key])


def test_zoh_binding_trace_matches_exact_discretization():
    field = _field(binding_trace_drive=True)
    gamma = math.exp(-field.cfg.continuous_dt / field.cfg.continuous_tau_binding)
    cue = _x(field, 3)
    ctx = torch.tensor([1.0, 0.0])
    field.reset_thought()
    field.advance(cue, ctx)
    expected = (1.0 - gamma) * torch.outer(ctx, cue).reshape(-1)
    assert torch.allclose(field.binding_trace, expected, atol=1e-7)
    field.advance(torch.zeros(field.cfg.input_dim))
    assert torch.allclose(field.binding_trace, gamma * expected, atol=1e-7)


def test_division_conductance_split_copies_state():
    cfg = DivisionLocalErrorConfig(
        input_dim=8, output_dim=4, n_cells=4, n_cells_init=2,
        state_dim=2, context_dim=2,
        activation_eta=0.0,
        continuous_time=True, continuous_dt=0.1,
        continuous_tau_input=1.0, continuous_tau_hidden=1.0,
        conductance_synapse=True, conductance_tau=0.5,
        sparse_readout=True, sparse_history=1,
        sparse_dim=16, sparse_k=4)
    field = DivisionLocalErrorField(cfg)
    field.reset_thought()
    field.advance(_x(field))
    assert field.g_syn.shape == (4, 8)
    assert field.V_cond.shape == (4,)
    assert float(field.g_syn.abs().sum()) > 0.0
    before = (field.w_syn.clone(), field.E_syn.clone(),
              field.g_syn.clone(), field.V_cond.clone())
    assert field._divide_once()
    child = int(torch.nonzero(field.parent_of >= 0)[0])
    parent = int(field.parent_of[child])
    assert torch.equal(field.w_syn[child], before[0][parent])
    assert torch.equal(field.E_syn[child], before[1][parent])


def test_conductance_drives_independent_h_dimensions():
    cfg = DivisionLocalErrorConfig(
        input_dim=8, output_dim=4, n_cells=4, n_cells_init=2,
        state_dim=4, context_dim=2,
        activation_eta=0.0,
        continuous_time=True, continuous_dt=0.1,
        continuous_tau_input=1.0, continuous_tau_hidden=1.0,
        conductance_synapse=True, conductance_tau=0.5,
        sparse_readout=True, sparse_history=1,
        sparse_dim=16, sparse_k=4)
    field = DivisionLocalErrorField(cfg)
    field.reset_thought()
    field.advance(_x(field))
    # W_c is heterogeneous: H columns must not be copies of one scalar.
    first = field.H_prev[:, 0]
    second = field.H_prev[:, 1]
    assert not torch.allclose(first, second)


def test_continuous_checkpoint_roundtrip():
    field = _field()
    field.reset_thought()
    field.advance(_x(field))
    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as tmp:
        path = Path(tmp.name)
    field.save(path)
    loaded = DivisionLocalErrorField.load(path)
    path.unlink(missing_ok=True)
    assert torch.allclose(loaded.H_prev, field.H_prev, atol=1e-7)
    assert torch.allclose(loaded.input_trace, field.input_trace, atol=1e-7)
