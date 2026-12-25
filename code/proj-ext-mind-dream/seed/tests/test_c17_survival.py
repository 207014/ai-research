"""Finite production-path checks of neutral grace, not training."""

import json
from dataclasses import replace

import pytest

from seed.core import CoreConfig, GROWTH_GRACE_STEPS, GROWTH_INTERVAL, SeedCore


def _experience(target):
    return {"inputs": {"sense": 0.0}, "actions": {"act": 0.0},
            "targets": {"outcome": target}}


def _birth(kind="edge", *, self_loop=False, explore=0.0):
    core = SeedCore(CoreConfig(initial_nodes=3, initial_edges=0, state_decay=0.0,
                               proposal_pool=1, exploration=1., growth_reap_explore_floor=explore),
                    prediction_channels=("sense",), action_channels=("act",))
    core.add_result_channel("outcome")
    for node in core.nodes:
        node.bias = node.state = 0.0
    core.prediction_bias["outcome"] = 0.0
    core.prediction_weights["outcome"] = [0.0] * core.node_count
    core.action_effects["outcome"]["act"] = 0.0
    # The current local grammar belongs to the cell actually touching the port.
    actor, = core._contact_indices("outcome")
    src = actor if self_loop else actor - 1
    def wanted(n):
        proposal = core._structured_rewrite(n, actor)
        if proposal is None:
            return False
        op, = proposal.operations
        if kind == "node":
            return op["op"] == "add_node"
        return op["op"] == "connect" and (op["source"], op["target"], op["weight"]) == (src, actor, 0.)
    ordinal = next(n for n in range(5_000) if wanted(n))
    core.growth_state.setdefault("lifetime", {})[str(core.nodes[actor].uid)] = {"ordinal": ordinal, "credit": 0.}
    core.step_index = (actor + 1) * GROWTH_INTERVAL
    core.growth_state["exp_buffer"] = [_experience(0.0)]
    core.develop()
    trial, = core.growth_state["probation"]
    core.step_index = trial["until_step"]
    core._settle_probation()
    grace, = core.growth_state["neutral_grace"]
    assert grace["kind"] == kind
    assert grace["survival"]["status"] == "PENDING"
    return core, grace


def _effect(core, kind, weight=0.4):
    if kind == "edge":
        edge, = core.edges
        edge.weight = weight
        core.nodes[edge.source].state = 0.8
        core.prediction_weights["outcome"][edge.target] = 1.0
    else:
        core.nodes[-1].bias = 0.4
        core.prediction_weights["outcome"][-1] = 1.0


def _settle(core, target=None):
    ledger, = core.growth_state["delayed_credit"]
    if target is not None:
        core.growth_state["val_buffer"] = [_experience(target)]
    core.step_index = ledger["until_step"]
    core._settle_probation()
    assert not core.growth_state["delayed_credit"]
    return core.growth_state["recent"][-1]


@pytest.mark.parametrize("target", [1.0, -1.0, 0.0])
def test_real_signed_return_controls_survival(target):
    core, grace = _birth()
    core.step_index += GROWTH_GRACE_STEPS
    assert core._reap_neutral() is None and len(core.edges) == 1
    if target:
        _effect(core, "edge")
    receipt = _settle(core, target)
    assert receipt["status"] == "APPLIED"
    if target:
        assert receipt["after"] * target > 0
    else:
        assert receipt["after"] == 0
        core._reap_neutral()
    assert not core.growth_state["neutral_grace"]
    assert [edge.uid for edge in core.edges] == ([grace["uid"]] if target > 0 else [])
    if target < 0:
        forgotten = core.growth_state["forgotten"][-1]
        assert (forgotten["reason"], forgotten["uid"]) == ("neutral_reap", grace["uid"])


@pytest.mark.parametrize("edit", ["unrelated", "weight", "replacement"])
def test_negative_return_is_local_after_exploration_and_restart(edit):
    core, grace = _birth(explore=1.0)
    _effect(core, "edge")
    assert _settle(core, -1.0)["after"] < 0
    assert grace["step"] == core.step_index
    core = SeedCore.from_state_dict(json.loads(json.dumps(core.state_dict())))
    core.config = replace(core.config, growth_reap_explore_floor=0.0)
    edge, = core.edges
    if edit == "replacement":
        endpoints = {"source": edge.source, "target": edge.target}
        ops = [{"op": "disconnect", **endpoints}, {"op": "connect", "weight": 0.0, **endpoints}]
    elif edit == "weight":
        ops = [{"op": "parameter", "field": "edges", "key": grace["uid"], "value": 0.5}]
    else:
        spare = next(i for i in range(core.node_count) if i not in (edge.source, edge.target))
        ops = [{"op": "delete_node", "node": spare}]
    core.rewrite_candidate(core.propose_rewrite(ops), in_place=True)
    uid = core.edges[0].uid
    assert (uid != grace["uid"]) is (edit == "replacement")
    core.step_index += GROWTH_GRACE_STEPS
    assert (core._reap_neutral() is not None) is (edit == "unrelated")
    assert [edge.uid for edge in core.edges] == ([] if edit == "unrelated" else [uid])


@pytest.mark.parametrize("kind", ["edge", "node"])
def test_negative_return_cannot_remove_bistable_carrier(kind):
    core, grace = _birth(kind, self_loop=True)
    _effect(core, kind, weight=1.2)
    if kind == "node":
        index = core.node_count - 1
        core.gate_weights["sense"][index] = 1.2
        core.last_observations["sense"] = 1.0
    else:
        edge, = core.edges
        index = edge.source
        assert index == edge.target
    assert core._node_r_eff(index) > 1.0
    assert _settle(core, -1.0)["after"] < 0
    assert not core.growth_state["neutral_grace"]
    assert any(piece.uid == grace["uid"] for piece in (core.nodes if kind == "node" else core.edges))


@pytest.mark.parametrize("change, survives", [("none", False), ("wires", False),
                                              ("weight", True), ("piece", True)])
def test_unknown_defaults_to_historical_reaper_unless_identity_changed(change, survives):
    core, grace = _birth()
    if change == "wires":
        core.add_result_channel("new_outcome")
    elif change == "weight":
        _effect(core, "edge")
    elif change == "piece":
        # A local edit then restore invalidates the outstanding comparison.
        for weight in (0.4, 0.0):
            op = {"op": "parameter", "field": "edges", "key": grace["uid"], "value": weight}
            core.rewrite_candidate(core.propose_rewrite([op]), in_place=True)
    receipt = _settle(core, -1.0 if change in ("wires", "piece") else None)
    assert receipt["status"] == "UNKNOWN" and "after" not in receipt
    assert "causal_return" not in grace["survival"]
    assert (core._reap_neutral() is None) is survives
    assert not core.growth_state["neutral_grace"]
    assert bool(core.edges) is survives


def test_legacy_grace_holds_while_matching_ledger_is_pending():
    core, grace = _birth()
    del grace["survival"]
    ledger, = core.growth_state["delayed_credit"]
    core.step_index = ledger["until_step"]
    assert core._reap_neutral() is None and len(core.edges) == 1
    assert _settle(core)["status"] == "UNKNOWN"
    assert core._reap_neutral() is not None
    assert not core.edges
