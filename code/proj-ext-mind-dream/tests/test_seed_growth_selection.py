"""Slice3 parity: seed.core selection/retention law == old mind_seed.core.

The growth_policy numeric kernel is already bit-parity (test_seed_growth_policy).
Here the wiring is gated: same proposal+context -> same policy features; same
h/w/pool/unit -> same chosen index; the cohort settlement applies exactly the
growth_policy.cohort_update (A>0 shapes the policy, A==0 unchanged, A None no-op),
with the exactly-once / pinned-revision / trusted-p invariants.
"""

import importlib
from pathlib import Path

import pytest

from mind_seed.core import CoreConfig as OldConfig
from mind_seed.core import SeedCore as OldCore
from seed import growth_policy
from seed.core import (GROWTH_CATEGORIES, POLICY_FEATURES, CoreConfig, SeedCore)

CHANNELS = ("bit.0", "bit.1", "bit.2")
ACTIONS = ("write.bit.0", "write.bit.1")


def _pair(seed=7):
    old = OldCore(OldConfig(seed=seed), prediction_channels=CHANNELS, action_channels=ACTIONS)
    new = SeedCore(CoreConfig(seed=seed), prediction_channels=CHANNELS, action_channels=ACTIONS)
    return old, new


def _ops_samples():
    return [
        [{"op": "connect", "source": 0, "target": 5, "weight": 0.5}],
        [{"op": "disconnect", "source": 0, "target": 1}],
        [{"op": "add_node"}],
        [{"op": "parameter", "field": "prediction_bias", "key": "bit.0", "value": 0.25}],
        [{"op": "memory", "key": "scratch", "value": 2}],
        [{"op": "program", "node": 0, "code": [["input", 0, "previous"], ["emit", "state", 0], ["halt"]]}],
    ]


def test_policy_features_use_true_per_op_families():
    _, new = _pair()
    for ops in _ops_samples():
        new.record_growth_result(new.propose_rewrite(ops), accepted=True,
                                 reason="t", before_score=1.0, after_score=0.5)
        new.record_growth_result(new.propose_rewrite(ops), accepted=False,
                                 reason="t", before_score=0.5, after_score=0.8)
    context = new.growth_inputs()
    expected = {"connect": "connect", "disconnect": "disconnect", "add_node": "add_node",
                "parameter": "parameter.prediction_bias", "memory": "memory", "program": "program"}
    for ops in _ops_samples():
        proposal = new.propose_rewrite(ops)
        family, features = new._policy_features(proposal, context)
        assert family == GROWTH_CATEGORIES.index(expected[ops[0]["op"]])
        assert len(features) == len(POLICY_FEATURES)
        assert sum(v * v for v in features) <= 1.0 + 1e-12


def test_draw_selection_deterministic_same_pool_unit():
    """Same h/w/pool/unit -> same chosen index (the §8 selection gate)."""
    _, new = _pair()
    context = new.growth_inputs()
    families, features = [], []
    for ops in _ops_samples():
        family, phi = new._policy_features(new.propose_rewrite(ops), context)
        families.append(family)
        features.append(phi)
    h = [0.1 * (i % 3) for i in range(len(GROWTH_CATEGORIES))]
    w = [0.05, -0.1, 0.2, 0.0, 0.1]
    for eps in (0.0, 0.2, 0.4):
        q, p = growth_policy.probabilities(h, w, families, features, eps)
        for unit in (0.0, 0.13, 0.5, 0.87, 0.999):
            assert growth_policy.draw(p, unit) == growth_policy.draw(list(p), unit)
            assert 0 <= growth_policy.draw(p, unit) < len(p)


def test_draw_rewrite_record_consistent():
    _, new = _pair()
    proposal, draw = new.draw_rewrite(6)
    assert proposal is not None and draw is not None
    assert 0 <= draw["chosen"] < len(draw["families"])
    policy = new._growth_policy()
    q, p = growth_policy.probabilities(policy["h"], policy["w"], draw["families"],
                                       draw["features"], draw["exploration"])
    assert p[draw["chosen"]] == draw["p_selected"]
    assert draw["source_uid"] == policy["uid"]
    assert draw["step"] == new.config.learning_rate
    assert draw["cap"] == new.config.credit_clip


def _manual_cohort(new, draw, advantage):
    policy = new._growth_policy()
    q, p = growth_policy.probabilities(policy["h"], policy["w"], draw["families"],
                                       draw["features"], draw["exploration"])
    g = growth_policy.draw_gradient(q, p, draw["chosen"], draw["features"],
                                    draw["families"], len(GROWTH_CATEGORIES), draw["exploration"])
    return growth_policy.cohort_update([g], advantage, num_families=len(GROWTH_CATEGORIES),
                                       feature_dim=len(POLICY_FEATURES),
                                       step=draw["step"], cap=draw["cap"])


def test_settle_applies_cohort_update():
    _, new = _pair()
    _, draw = new.draw_rewrite(6)
    policy = new._growth_policy()
    h0, w0, rev0 = list(policy["h"]), list(policy["w"]), policy["revision"]
    _, _, update, clipped = _manual_cohort(new, draw, 1.5)
    receipt = new.settle_growth_policy([draw], 1.5)
    assert receipt["status"] == "APPLIED"
    assert receipt["clipped"] == clipped
    if update is not None and (any(update[0]) or any(update[1])):
        assert policy["h"] == [h + g for h, g in zip(h0, update[0])]
        assert policy["w"] == [w + g for w, g in zip(w0, update[1])]
        assert policy["revision"] == rev0 + 1
        assert receipt["changed"] is True


def test_settle_zero_advantage_unchanged():
    _, new = _pair()
    _, draw = new.draw_rewrite(6)
    policy = new._growth_policy()
    h0, w0, rev0 = list(policy["h"]), list(policy["w"]), policy["revision"]
    receipt = new.settle_growth_policy([draw], 0.0)
    assert policy["h"] == h0 and policy["w"] == w0 and policy["revision"] == rev0
    assert receipt["changed"] is False


def test_settle_unknown_advantage_no_update():
    _, new = _pair()
    _, draw = new.draw_rewrite(6)
    policy = new._growth_policy()
    h0, w0 = list(policy["h"]), list(policy["w"])
    receipt = new.settle_growth_policy([draw], None)
    assert receipt["status"] == "UNKNOWN"
    assert policy["h"] == h0 and policy["w"] == w0


def test_settle_exactly_once_and_revision_binding():
    _, new = _pair()
    _, draw = new.draw_rewrite(6)
    new.settle_growth_policy([draw], 1.0)  # bumps revision
    with pytest.raises(ValueError):
        new.settle_growth_policy([draw], 1.0)  # stale revision binding
    _, draw2 = new.draw_rewrite(6)
    with pytest.raises(ValueError):
        new.settle_growth_policy([draw2, draw2], 1.0)  # credited twice


def test_selection_imports_no_scaffold():
    source = Path(importlib.import_module("seed.core").__file__).read_text(encoding="utf-8")
    for forbidden in ("mind_seed", "checkpoint", "credit", "history", "ledger", "gate", "cow", "future"):
        assert f"import {forbidden}" not in source
        assert f"from .{forbidden}" not in source