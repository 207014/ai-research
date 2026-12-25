"""Compute-depth curriculum for the single shared Brain3 cognitive step.

Reasoning quality should not depend on landing on one special recurrent depth.
During training we therefore sample a rollout length from a bounded interval.
Using one sampled depth per update is a stochastic estimator of the loss averaged
across that interval, without multiplying memory use by evaluating every depth.
"""
from __future__ import annotations

import numpy as np


def resolve_reasoning_max_ticks(base_ticks: int, requested: int | None) -> int:
    """Resolve the upper compute budget; default is a conservative 2x base."""
    base = int(base_ticks)
    if base <= 0:
        raise ValueError("base_ticks must be positive")
    maximum = base * 2 if requested is None else int(requested)
    if maximum < base:
        raise ValueError(
            f"reasoning max ticks ({maximum}) must be >= base ticks ({base})"
        )
    return maximum


def sample_reasoning_ticks(
    rng: np.random.Generator,
    base_ticks: int,
    max_ticks: int,
) -> int:
    """Uniformly sample an inclusive recurrent compute budget [base, max]."""
    base = int(base_ticks)
    maximum = int(max_ticks)
    if base <= 0 or maximum < base:
        raise ValueError("require 0 < base_ticks <= max_ticks")
    if maximum == base:
        return base
    return int(rng.integers(base, maximum + 1))


def reasoning_eval_ticks(base_ticks: int, max_ticks: int) -> tuple[int, ...]:
    """Small deterministic profile used for held-out overthinking checks."""
    base = int(base_ticks)
    maximum = int(max_ticks)
    if base <= 0 or maximum < base:
        raise ValueError("require 0 < base_ticks <= max_ticks")
    return (base,) if base == maximum else (base, maximum)
