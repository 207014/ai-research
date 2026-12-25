"""Local vector-state neuron computers inside the ONE Brain3 F.

This module is not a second model or runtime. It is a born-silent fast pathway
attached to the unique Brain3BlockLM. Every cell has its own D-dimensional
state, its own input predictor and its own outcome predictor, and learns only
from its own prediction errors (no global loss, no backprop through it).

At birth the output gate is exactly zero, so an inherited checkpoint behaves
exactly as before until the gate is explicitly opened. The pathway's state is
part of the model state dict (buffers), so it can be saved in the one
checkpoint without changing the parameter count or the optimizer.
"""
from __future__ import annotations

import torch
from torch import nn


class NeuronComputerBank(nn.Module):
    def __init__(self, dim: int, *, n_cells: int = 32, state_dim: int = 4,
                 input_multiplier: int = 4) -> None:
        super().__init__()
        if dim <= 0 or n_cells <= 0 or state_dim <= 0 or input_multiplier <= 0:
            raise ValueError("neuron bank dimensions must be positive")
        self.dim = int(dim)
        self.n_cells = int(n_cells)
        self.state_dim = int(state_dim)
        self.input_dim = int(dim) * int(input_multiplier)
        n, d, m = self.n_cells, self.state_dim, self.input_dim
        generator = torch.Generator().manual_seed(0x5EEDB4A3)

        # Small random but silent-at-birth local pathway. These are buffers,
        # not Parameters: the inherited optimizer/parameter count is unchanged.
        self.register_buffer("W", 0.02 * torch.randn(n, d, m, generator=generator))
        self.register_buffer("R", 0.005 * torch.randn(n, d, d, generator=generator))
        self.register_buffer("G", 0.02 * torch.randn(n, d, m, generator=generator))
        self.register_buffer("Q", 0.02 * torch.randn(n, d, self.dim, generator=generator))
        self.register_buffer("bias", torch.zeros(n, d))
        self.register_buffer("H_prev", torch.zeros(n, d))
        self.register_buffer("gate", torch.zeros(()))
        self.register_buffer("learning", torch.zeros((), dtype=torch.bool))
        self.register_buffer("last_error", torch.zeros(()))
        self.register_buffer("max_weight", torch.tensor(0.25))
        self.register_buffer("max_delta", torch.tensor(1.0))
        self.register_buffer("input_scale", torch.tensor(1.0))
        self.register_buffer("target_scale", torch.tensor(1.0))
        self.register_buffer("lr_state", torch.tensor(0.02))
        self.register_buffer("lr_pred", torch.tensor(0.02))
        self.register_buffer("weight_decay", torch.tensor(1e-4))
        # Python-side control mirrors are the single source read on every
        # cognitive tick. They are set by set_gate/set_learning/reset_birth and
        # refreshed after state-dict loads, so a direct bank setter cannot be
        # silently ignored by the model.
        self.gate_value = 0.0
        self.learning_enabled = False

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the bank's predicted D-vector for a flattened drive input."""
        if x.ndim == 1:
            x = x.unsqueeze(0)
        if x.shape[-1] != self.input_dim:
            raise ValueError(
                f"neuron bank input must have {self.input_dim} dims, got {x.shape[-1]}")
        x = x / self.input_scale
        drive = (torch.einsum("ndm,bm->bnd", self.W, x)
                 + torch.einsum("ndk,nk->nd", self.R, self.H_prev)[None]
                 + self.bias[None])
        h = torch.tanh(drive)
        y_hat = torch.einsum("ndv,nd->nv", self.Q, h[-1])
        return y_hat.mean(dim=0, keepdim=True) * self.target_scale

    @torch.no_grad()
    def observe(self, x: torch.Tensor, target: torch.Tensor) -> float:
        """Local predictive update; target is the next D-vector to predict."""
        if not self.learning_enabled:
            return 0.0
        if x.ndim == 1:
            x = x.unsqueeze(0)
        if target.ndim == 1:
            target = target.unsqueeze(0)
        if x.shape[-1] != self.input_dim:
            raise ValueError("neuron bank input dimension mismatch")
        if target.shape[-1] != self.dim:
            raise ValueError("neuron bank target dimension mismatch")
        # Keep batch=1 semantics: this is one continuous subject.
        xb, yb = x[-1], target[-1]
        # Learning is invariant to the absolute scale of the drive/state: the
        # local predictor sees normalized signals. This also keeps the local
        # rule stable when the inherited F state has a different absolute norm.
        x_scale = xb.square().mean().sqrt().clamp_min(1e-6)
        y_scale = yb.square().mean().sqrt().clamp_min(1e-6)
        xb = xb / self.input_scale
        yb = yb / self.target_scale
        # The same scales are used by forward(); this keeps training and
        # inference in the same normalized coordinates and rescales the
        # predicted outcome back to the raw target scale at readout.
        self.input_scale.mul_(0.99).add_(0.01 * x_scale)
        self.target_scale.mul_(0.99).add_(0.01 * y_scale)

        drive = (torch.einsum("ndm,m->nd", self.W, xb)
                 + torch.einsum("ndk,nk->nd", self.R, self.H_prev)
                 + self.bias)
        h = torch.tanh(drive)
        x_hat = torch.einsum("ndm,nd->nm", self.G, h)
        y_hat = torch.einsum("ndv,nd->nv", self.Q, h)
        ex = xb[None, :] - x_hat
        ey = yb[None, :] - y_hat
        delta = (torch.einsum("ndm,nm->nd", self.G, ex)
                 + torch.einsum("ndv,nv->nd", self.Q, ey))
        delta = delta * (1.0 - h * h)
        # Bound each local update; a single surprise cannot explode the bank.
        delta_rms = delta.square().mean().sqrt().clamp_min(1e-6)
        delta = delta / torch.clamp(delta_rms / self.max_delta, min=1.0)
        self.W += self.lr_state * torch.einsum("nd,m->ndm", delta, xb)
        self.R += self.lr_state * torch.einsum("nd,nk->ndk", delta, self.H_prev)
        self.G += self.lr_pred * torch.einsum("nm,nd->ndm", ex, h)
        self.Q += self.lr_pred * torch.einsum("nv,nd->ndv", ey, h)
        for name in ("W", "R", "G", "Q"):
            buf = getattr(self, name)
            buf -= self.weight_decay * buf
            buf.clamp_(-self.max_weight, self.max_weight)
        self.H_prev = h
        error = float((ey * ey).mean() + (ex * ex).mean())
        self.last_error.fill_(error)
        return error

    def set_gate(self, value: float) -> None:
        value = float(value)
        if not 0.0 <= value <= 1.0:
            raise ValueError("neuron bank gate must be in [0, 1]")
        self.gate.fill_(value)
        self.gate_value = value

    def set_learning(self, value: bool) -> None:
        self.learning.fill_(bool(value))
        self.learning_enabled = bool(value)

    def sync_control(self) -> None:
        # A model constructed on the meta device has meta control buffers.
        # Reading them would raise; keep the Python birth values until the
        # buffers are materialized.
        if self.gate.is_meta or self.learning.is_meta:
            return
        self.gate_value = float(self.gate)
        self.learning_enabled = bool(self.learning)

    def _load_from_state_dict(self, *args, **kwargs) -> None:
        super()._load_from_state_dict(*args, **kwargs)
        self.sync_control()

    def reset_birth(self) -> None:
        """Force the inherited-checkpoint birth contract: closed gate, no learning,
        zero local state, no stale error."""
        self.gate.zero_()
        self.learning.fill_(False)
        self.gate_value = 0.0
        self.learning_enabled = False
        self.H_prev.zero_()
        self.last_error.zero_()
        self.input_scale.fill_(1.0)
        self.target_scale.fill_(1.0)

    def reset_state(self) -> None:
        self.H_prev.zero_()
