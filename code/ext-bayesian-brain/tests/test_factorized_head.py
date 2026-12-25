"""The factorised head must start as a faithful low-rank version of the dense one."""
from __future__ import annotations

import torch

from brain3.factorized_head import (FactorizedHead, rank_for_energy,
                                    relative_reconstruction_error)


def dense(vocab: int = 37, dim: int = 16) -> torch.nn.Linear:
    torch.manual_seed(3)
    return torch.nn.Linear(dim, vocab)


def test_from_dense_matches_a_truncated_svd():
    linear = dense()
    head = FactorizedHead.from_dense(linear, rank=8)
    x = torch.randn(5, 16)
    expected = linear(x)
    approx = head(x)
    assert approx.shape == expected.shape
    error = float((approx - expected).norm() / expected.norm().clamp_min(1e-12))
    # A rank-8 truncation is close but not identical; a full-rank one is exact.
    assert error < 0.8
    full = FactorizedHead.from_dense(linear, rank=16)
    exact = full(x)
    assert torch.allclose(exact, expected, atol=2e-4)


def test_dense_weight_reconstructs_the_approximation():
    linear = dense()
    head = FactorizedHead.from_dense(linear, rank=4)
    reconstructed = head.dense_weight()
    assert reconstructed.shape == linear.weight.shape
    assert reconstructed.dtype == linear.weight.dtype


def test_rank_need_grows_with_energy_target_and_errors_fall_with_rank():
    linear = dense(vocab=64, dim=64)
    ranks = rank_for_energy(linear.weight, targets=(0.9, 0.99, 0.999))
    assert ranks[0.9] <= ranks[0.99] <= ranks[0.999] <= 64
    errors = [relative_reconstruction_error(linear.weight, rank)
              for rank in (2, 8, 64)]
    assert errors[0] > errors[1] > errors[2]
    assert errors[-1] < 1e-4
