"""Slice2 parity: seed.core growth grammar == old mind_seed.core (kept families).

The clean seed keeps only the fixed structural families (parameter / connect /
disconnect / nodes / memory / program); the byte/proposal/learned enumeration and
self-hyperparameter legs were scaffolding and are removed. Two gates:

  G1 generation: same ordinal -> identical operation for every kept family
     (except intentionally changed families such as C11 program and C16 connect,
     which are gated for valid, reachable proposals, not old ordinals); removed families
     yield None in the clean seed.
  G2 apply: same op-list -> identical graph/parameters (nodes, edges, weights,
     biases, readout/effects, identity UIDs). Traces are not compared: the clean
     seed zero-inits them per protocol instead of the old UID migration machine.
"""

import importlib
from pathlib import Path

import pytest

from mind_seed.core import CoreConfig as OldConfig
from mind_seed.core import SeedCore as OldCore
from seed.core import CoreConfig, SeedCore

CHANNELS = ("bit.0", "bit.1", "bit.2")
ACTIONS = ("write.bit.0", "write.bit.1")

FAMILY_NAMES = (
    "learning", "prediction_bias", "input_weights", "prediction_weights",
    "action_effects", "observation_effects", "conditional_effects",
    "disconnect", "connect", "add_node", "delete_node", "memory", "program",
    "learning_program", "prediction_rule", "selection_rule", "proposal_rule",
    "memory_rule", "experience_program", "experience_capacity", "experience_law",
    "predictor_and_learning", "world_models_memory",
    "gate_weights", "nodes", "edges",
)
KEPT_FAMILIES = {
    "prediction_bias", "input_weights", "gate_weights", "prediction_weights",
    "action_effects", "observation_effects", "conditional_effects",
    "disconnect", "connect", "add_node", "delete_node", "memory", "program",
    "nodes", "edges",
    # Complete-model restoration (blueprint C2): self-reprogramming legs are back
    # and must match the proven old-core grammar bit-for-bit.
    "learning_program", "prediction_rule", "selection_rule", "proposal_rule",
    "memory_rule", "predictor_and_learning", "world_models_memory",
}
# Restored in the clean complete model; the frozen old core predates these legs,
# so they are gated for valid generation rather than old-core byte parity.
RESTORED_FAMILIES = {"learning", "experience_program", "experience_capacity", "experience_law"}
CUT_FAMILIES = set()


def _pair(seed=7):
    old = OldCore(OldConfig(seed=seed), prediction_channels=CHANNELS, action_channels=ACTIONS)
    new = SeedCore(CoreConfig(seed=seed), prediction_channels=CHANNELS, action_channels=ACTIONS)
    return old, new


def test_generation_parity_kept_families():
    old, new = _pair()
    kept_seen = set()
    for ordinal in range(600):
        po = old._structured_rewrite(ordinal)
        pn = new._structured_rewrite(ordinal)
        name = FAMILY_NAMES[ordinal % len(FAMILY_NAMES)]
        if name in RESTORED_FAMILIES:
            assert pn is not None, (ordinal, name)
            assert pn.operations[0]["op"] in ("learning", "experience"), (ordinal, name)
            continue
        if name not in KEPT_FAMILIES:
            assert pn is None, (ordinal, name)
            continue
        if name == "connect":
            # C16 changes where edges are proposed, not the graph edit itself.
            if pn is not None:
                op, = pn.operations
                assert op['op'] == 'connect'
                assert 0 <= op['source'] < new.node_count and 0 <= op['target'] < new.node_count
                assert abs(op['weight']) <= new.config.weight_limit
                assert (op['source'], op['target']) not in {(e.source, e.target) for e in new.edges}
                kept_seen.add(name)
            continue
        if po is None:
            assert pn is None, (ordinal, name)
            continue
        kept_seen.add(name)
        assert pn is not None, (ordinal, name)
        if name == "add_node":
            op = pn.operations[0]
            assert op["op"] == "add_node" and 0 <= op["parent"] < new.node_count
            continue
        if name == "proposal_rule":
            op = pn.operations[0]
            assert op["op"] == "rule" and op["name"] == "proposal"
            if op["code"]:
                assert any(instr[0] == "emit" and instr[1] == "rewrite.ordinal" for instr in op["code"])
            continue
        if name == "program":
            # C11 intentionally expands the program grammar (reachability fix):
            # the clean seed generates diverse temporal programs over reachable VM
            # inputs/ops, so exact code parity with the impoverished old family
            # (default / emit-previous only) no longer holds. Gate validity instead.
            op = pn.operations[0]
            assert op["op"] == "program" and "code" in op and "node" in op
            continue
        assert list(po.operations) == list(pn.operations), (ordinal, name)
    # Every kept family must have produced at least one matching proposal.
    assert KEPT_FAMILIES <= kept_seen, KEPT_FAMILIES - kept_seen


def _assert_graph_equal(old, new):
    assert old.node_count == new.node_count
    assert old.edge_count == new.edge_count
    assert old.rewrite_count == new.rewrite_count
    for o, n in zip(old.nodes, new.nodes):
        assert (o.node_id, o.state, o.bias, o.uid) == (n.node_id, n.state, n.bias, n.uid)
        assert o.program == n.program
    for o, n in zip(old.edges, new.edges):
        assert (o.source, o.target, o.weight, o.uid) == (n.source, n.target, n.weight, n.uid)
    assert old.previous_state == new.previous_state
    assert old.contribution_ema == new.contribution_ema
    for name in ("input_weights", "gate_weights", "prediction_weights", "prediction_bias",
                 "action_effects", "observation_effects", "conditional_effects"):
        assert getattr(old, name) == getattr(new, name), name


def _apply_both(old, new, ops):
    po = old.propose_rewrite(ops, source="fixed_grammar")
    pn = new.propose_rewrite(ops, source="fixed_grammar")
    oc = old.rewrite_candidate(po)
    nc = new.rewrite_candidate(pn)
    _assert_graph_equal(oc, nc)
    return oc, nc


def test_apply_parity_structural_ops():
    old, new = _pair()
    cases = [
        [{"op": "add_node"}],
        [{"op": "add_node"}, {"op": "add_node"}],
        [{"op": "connect", "source": 0, "target": 5, "weight": 0.5}],
        [{"op": "disconnect", "source": 0, "target": 1}],
        [{"op": "delete_node", "node": 3}],
        [{"op": "program", "node": 0, "code": [["input", 0, "previous"], ["emit", "state", 0], ["halt"]]}],
        [{"op": "memory", "key": "scratch", "value": 3}],
        [{"op": "memory", "key": "scratch", "value": 3}, {"op": "memory", "key": "scratch", "delete": True}],
    ]
    for ops in cases:
        o, n = _pair()
        _apply_both(o, n, ops)


def test_apply_parity_parameter_ops():
    old, new = _pair()
    # node bias / edge weight by UID
    node_uid = old.nodes[2].uid
    edge_uid = old.edges[1].uid
    cases = [
        [{"op": "parameter", "field": "nodes", "key": node_uid, "value": 0.25}],
        [{"op": "parameter", "field": "edges", "key": edge_uid, "value": -0.5}],
        [{"op": "parameter", "field": "prediction_bias", "key": "bit.0", "value": 0.125}],
        [{"op": "parameter", "field": "input_weights", "key": "bit.1", "index": 4, "value": 0.375}],
        [{"op": "parameter", "field": "prediction_weights", "key": "bit.2", "index": 1, "value": -0.25}],
        [{"op": "parameter", "field": "gate_weights", "key": "bit.0", "index": 2, "value": 0.5}],
        [{"op": "parameter", "field": "action_effects", "key": "bit.0", "source": "write.bit.1", "value": 0.25}],
        [{"op": "parameter", "field": "observation_effects", "key": "bit.1", "source": "bit.2", "value": -0.125}],
        [{"op": "parameter", "field": "conditional_effects", "key": "bit.0",
          "source": "write.bit.0", "index": 3, "value": 0.5}],
    ]
    for ops in cases:
        o, n = _pair()
        _apply_both(o, n, ops)


def test_apply_parity_generated_proposals():
    """Apply the actual generated kept-family proposals end-to-end."""
    old, new = _pair()
    applied = 0
    for ordinal in range(400):
        name = FAMILY_NAMES[ordinal % len(FAMILY_NAMES)]
        if name not in KEPT_FAMILIES:
            continue
        po = old._structured_rewrite(ordinal)
        if po is None:
            continue
        ops = list(po.operations)
        o, n = _pair()
        _apply_both(o, n, ops)
        applied += 1
    assert applied > 50


def test_apply_isolated_from_live_self():
    _, new = _pair()
    before = new.state_dict()
    proposal = new.propose_rewrite([{"op": "add_node"}])
    candidate = new.rewrite_candidate(proposal)
    assert candidate.node_count == new.node_count + 1
    assert new.state_dict() == before  # living self untouched
    assert candidate is not new


def test_structural_edit_migrates_traces():
    """Measured fix (2026-11-17): structural edits migrate traces in place
    (preserve learned credit memory) instead of zero-initializing everything,
    which killed sequence learning in the growth A/B."""
    _, new = _pair()
    new.state_step({c: 1.0 for c in CHANNELS})
    assert new.edge_eligibility is not None
    before_bias = [row[:] for row in new.bias_eligibility]
    candidate = new.rewrite_candidate(new.propose_rewrite([{"op": "add_node"}]))
    assert candidate.bias_eligibility is not None
    n = candidate.node_count
    # Old rows preserved and extended with the new state dim (zero column).
    for j in range(n - 1):
        assert candidate.bias_eligibility[j] == before_bias[j] + [0.0]
    assert candidate.bias_eligibility[n - 1] == [0.0] * n
    # Migrated edge rows match the new edge count and state dimension.
    assert candidate.edge_eligibility is not None
    assert len(candidate.edge_eligibility) == candidate.edge_count
    assert all(len(row) == n for row in candidate.edge_eligibility)
    # The candidate still steps on the migrated layout.
    candidate.state_step({c: 1.0 for c in CHANNELS})
    assert len(candidate.edge_eligibility) == candidate.edge_count


def test_growth_imports_no_scaffold():
    source = Path(importlib.import_module("seed.core").__file__).read_text(encoding="utf-8")
    for forbidden in ("mind_seed", "checkpoint", "credit", "history", "ledger", "gate", "cow", "future"):
        assert f"import {forbidden}" not in source
        assert f"from .{forbidden}" not in source
        assert f"from {forbidden}" not in source
