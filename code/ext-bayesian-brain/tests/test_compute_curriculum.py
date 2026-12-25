from __future__ import annotations

import numpy as np

from brain3.compute import (
    reasoning_eval_ticks,
    resolve_reasoning_max_ticks,
    sample_reasoning_ticks,
)
from brain3.checkpoint import tokenizer_hash_matches


def test_compute_curriculum_defaults_to_conservative_double_depth():
    assert resolve_reasoning_max_ticks(4, None) == 8
    assert reasoning_eval_ticks(4, 8) == (4, 8)
    assert reasoning_eval_ticks(4, 4) == (4,)


def test_sampled_reasoning_depth_is_bounded_and_reproducible():
    a = np.random.default_rng(123)
    b = np.random.default_rng(123)
    seq_a = [sample_reasoning_ticks(a, 4, 8) for _ in range(64)]
    seq_b = [sample_reasoning_ticks(b, 4, 8) for _ in range(64)]
    assert seq_a == seq_b
    assert min(seq_a) >= 4 and max(seq_a) <= 8
    assert len(set(seq_a)) > 1


def test_invalid_compute_curriculum_is_rejected():
    try:
        resolve_reasoning_max_ticks(4, 3)
    except ValueError:
        pass
    else:
        raise AssertionError("max reasoning ticks below base was accepted")


def test_tokenizer_hash_legacy_prefix_migrates_to_full_sha256():
    full = "a" * 64
    assert tokenizer_hash_matches("a" * 16, full)
    assert tokenizer_hash_matches(full, full)
    assert not tokenizer_hash_matches("b" * 16, full)
    assert not tokenizer_hash_matches("a" * 15, full)
