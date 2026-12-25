"""Parity: seed.growth_policy (selection/retention law) == old mind_seed.growth_policy.

Pure-numeric law, so identical inputs must give identical outputs bit-for-bit.
Also asserts the seed module imports only stdlib (no scaffolding).
"""

import importlib
import math
from pathlib import Path

import pytest

from mind_seed import growth_policy as old
from seed import growth_policy as new


def test_softmax_mix_probabilities_parity():
    scores = [0.3, -1.2, 2.5, 0.0]
    assert new.softmax(scores) == old.softmax(scores)
    for eps in (0.0, 0.2, 1.0):
        assert new.mix(new.softmax(scores), eps) == old.mix(old.softmax(scores), eps)
    families = [0, 1, 0, 2]
    h = [0.1, -0.2, 0.3]
    w = [0.5, -0.7, 0.2]
    features = [[0.1, 0.2, 0.3], [-0.4, 0.5, 0.0], [0.6, 0.1, -0.2], [0.0, 0.0, 1.0]]
    qn, pn = new.probabilities(h, w, families, features, 0.3)
    qo, po = old.probabilities(h, w, families, features, 0.3)
    assert qn == qo and pn == po


def test_draw_and_gradient_parity():
    scores = [1.0, 0.5, -0.3]
    q = new.softmax(scores)
    p = new.mix(q, 0.25)
    assert p == old.mix(old.softmax(scores), 0.25)
    for unit in (0.0, 0.1, 0.5, 0.9, 0.999999):
        assert new.draw(p, unit) == old.draw(p, unit)
    families = [0, 1, 1]
    features = [[0.5, 0.1], [0.2, -0.4], [0.0, 0.9]]
    chosen = new.draw(p, 0.42)
    gn = new.draw_gradient(q, p, chosen, features, families, 2, 0.25)
    go = old.draw_gradient(q, p, chosen, features, families, 2, 0.25)
    assert gn == go


def test_cohort_update_parity_and_none():
    gradients = [([0.1, -0.2], [0.3, 0.4]), ([-0.1, 0.05], [0.0, -0.2])]
    for advantage in (None, 0.0, 1.5):
        kn = new.cohort_update(gradients, advantage, num_families=2, feature_dim=2,
                               step=0.1, cap=1.0)
        ko = old.cohort_update(gradients, advantage, num_families=2, feature_dim=2,
                               step=0.1, cap=1.0)
        assert kn == ko
    # A None (UNKNOWN) applies nothing.
    _, _, update, _ = new.cohort_update(gradients, None, num_families=2,
                                        feature_dim=2, step=0.1, cap=1.0)
    assert update is None


def test_growth_policy_imports_no_scaffold():
    source = Path(importlib.import_module("seed.growth_policy").__file__).read_text(encoding="utf-8")
    for forbidden in ("mind_seed", "gate", "checkpoint", "credit", "history",
                      "ledger", "future", "cow"):
        assert f"import {forbidden}" not in source
        assert f"from .{forbidden}" not in source
        assert f"from {forbidden}" not in source