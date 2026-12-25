from __future__ import annotations

import math

import torch
from torch import nn


class FastLiquidReasoningCell(nn.Module):
    """DirectML-friendly liquid reasoning step.

    Four separate d->d projections from the fusion prototype are algebraically
    fused into one 4d->d projection.  This keeps the same affine expressive form
    while reducing small GEMM launch overhead inside every internal thought tick.
    """

    def __init__(
        self,
        dim: int,
        *,
        tau_min: float = 0.02,
        tau_max: float = 1.0,
        mismatch_scale: float = 0.5,
        mismatch_observed_dim: int | None = None,
        mismatch_legacy_dim: int | None = None,
        mismatch_full_weight: float = 1.0,
    ) -> None:
        super().__init__()
        if dim <= 0:
            raise ValueError("dim must be positive")
        if not 0.0 < tau_min < tau_max:
            raise ValueError("require 0 < tau_min < tau_max")
        if mismatch_scale <= 0.0:
            raise ValueError("mismatch_scale must be positive")
        self.dim = int(dim)
        self.tau_min = float(tau_min)
        self.tau_max = float(tau_max)
        self.mismatch_scale = float(mismatch_scale)
        observed = dim if mismatch_observed_dim is None else int(mismatch_observed_dim)
        if observed <= 0 or observed > dim:
            raise ValueError("mismatch_observed_dim must be in [1, dim]")
        # Structural growth may widen the state while preserving the inherited
        # core exactly.  In that case adaptive-tau must initially observe only
        # the inherited coordinates; otherwise appending fresh dimensions would
        # change the RMS denominator and alter the old function at growth time.
        self.mismatch_observed_dim = observed
        self.mismatch_legacy_dim = mismatch_legacy_dim
        if mismatch_legacy_dim is not None and not 0 < mismatch_legacy_dim <= dim:
            raise ValueError("invalid legacy mismatch width")
        self.set_mismatch_full_weight(mismatch_full_weight)
        self.drive = nn.Linear(dim * 4, dim, bias=True)
        self.tau_logits = nn.Parameter(torch.zeros(dim))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.drive.weight)
        nn.init.zeros_(self.drive.bias)
        nn.init.zeros_(self.tau_logits)

    def base_tau(self) -> torch.Tensor:
        return self.tau_min + torch.sigmoid(self.tau_logits) * (self.tau_max - self.tau_min)

    def set_mismatch_full_weight(self, value: float) -> None:
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError("mismatch blend must be in [0, 1]")
        self.mismatch_full_weight = float(value)

    def begin_full_mismatch_migration(self) -> None:
        if self.mismatch_legacy_dim is not None:
            raise ValueError("mismatch migration already exists")
        self.mismatch_legacy_dim = self.mismatch_observed_dim
        self.mismatch_observed_dim = self.dim
        self.set_mismatch_full_weight(0.0)

    def forward(
        self,
        state: torch.Tensor,
        content: torch.Tensor,
        memory: torch.Tensor,
        sync: torch.Tensor,
        dt: float,
        *,
        adaptive_tau: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if state.ndim != 2 or state.shape[-1] != self.dim:
            raise ValueError("state must have shape [batch, dim]")
        if content.shape != state.shape or memory.shape != state.shape or sync.shape != state.shape:
            raise ValueError("content/memory/sync must match state")
        dt_value = float(dt)
        if dt_value <= 0.0:
            raise ValueError("dt must be positive")

        joined = torch.cat((state, content, memory, sync), dim=-1)
        drive = torch.tanh(self.drive(joined))
        # Avoid torch.linalg + host-side tensor truth checks in the hot DirectML path.
        delta = drive - state
        # Blend mean square, not state/tau coordinates. Endpoints execute the
        # exact original reductions, including epsilon, for exact birth parity.
        blend = self.mismatch_full_weight
        if self.mismatch_legacy_dim is not None and blend < 1.0:
            square = delta[:, :self.mismatch_legacy_dim].square().mean(-1, keepdim=True)
            if blend > 0.0:
                full = delta[:, :self.mismatch_observed_dim].square().mean(-1, keepdim=True)
                square = square + blend * (full - square)
        else:
            square = delta[:, :self.mismatch_observed_dim].square().mean(-1, keepdim=True)
        mismatch = torch.sqrt(square + 1e-8)
        base = self.base_tau().unsqueeze(0).expand_as(state)
        if adaptive_tau:
            term = mismatch / (mismatch + self.mismatch_scale)
            tau = base + term * (self.tau_max - base)
        else:
            tau = base
        alpha = torch.exp(-dt_value / tau)
        new_state = alpha * state + (1.0 - alpha) * drive
        return new_state, tau, mismatch
