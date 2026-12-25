"""Factorised output layer: 4096 -> rank -> 128k, initialised from the dense head.

The dense `lm_head` is the dominant FLOP cost of a language step (4096 x 128k per
token).  A low-rank factor keeps every token in the vocabulary and starts from a
truncated SVD of the existing matrix, so the change can be evaluated against the
same ruler instead of being a blind rewrite.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class FactorizedHead(nn.Module):
    """`logits = up(down(x))`, with shapes [vocab, rank] and [rank, dim]."""

    def __init__(self, dim: int, vocab: int, rank: int, bias: bool = True) -> None:
        super().__init__()
        if dim <= 0 or vocab <= 0 or rank <= 0:
            raise ValueError("factorised head dimensions must be positive")
        if rank > min(dim, vocab):
            raise ValueError("rank cannot exceed min(dim, vocab)")
        self.dim, self.vocab, self.rank = int(dim), int(vocab), int(rank)
        self.down = nn.Linear(self.dim, self.rank, bias=False)
        self.up = nn.Linear(self.rank, self.vocab, bias=bias)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(self.down(x))

    @classmethod
    @torch.no_grad()
    def from_dense(cls, linear: nn.Linear, rank: int) -> "FactorizedHead":
        """Start as the best rank-`rank` approximation of the dense matrix."""
        weight = linear.weight.detach().float()
        vocab, dim = weight.shape
        head = cls(dim, vocab, rank, bias=linear.bias is not None)
        u, s, vh = torch.linalg.svd(weight, full_matrices=False)
        head.down.weight.copy_((vh[:rank, :]))
        head.up.weight.copy_((u[:, :rank] * s[:rank].unsqueeze(0)))
        if linear.bias is not None:
            head.up.bias.copy_(linear.bias.detach().float())
        return head.to(weight.device, dtype=linear.weight.dtype)

    @torch.no_grad()
    def dense_weight(self) -> torch.Tensor:
        return self.up.weight @ self.down.weight


def spectrum(weight: torch.Tensor) -> dict:
    """Energy captured by rank r, without an SVD of the full matrix."""
    w = weight.detach().float()
    vocab, dim = w.shape
    gram = w.T @ w
    values = torch.linalg.eigvalsh(gram).clamp_min(0.0).flip(0)
    total = values.sum().clamp_min(1e-12)
    cumulative = (values.cumsum(0) / total).cpu()
    return {"singular_values_squared": values.cpu(), "cumulative_energy": cumulative}


def rank_for_energy(weight: torch.Tensor, targets=(0.99, 0.995, 0.999, 0.9999)) -> dict:
    data = spectrum(weight)
    cumulative = data["cumulative_energy"]
    out = {}
    for target in targets:
        reached = int(torch.searchsorted(cumulative, torch.tensor(float(target))).item()) + 1
        out[float(target)] = min(reached, weight.shape[1])
    return out


def relative_reconstruction_error(weight: torch.Tensor, rank: int) -> float:
    w = weight.detach().float()
    u, s, vh = torch.linalg.svd(w, full_matrices=False)
    approx = (u[:, :rank] * s[:rank]) @ vh[:rank, :]
    return float((w - approx).norm() / w.norm().clamp_min(1e-12))


__all__ = ["FactorizedHead", "spectrum", "rank_for_energy",
           "relative_reconstruction_error"]
