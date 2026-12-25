"""Structural rewrites must MIGRATE eligibility traces, not wipe them.

Measured defect (2026-11-16): a blanket trace wipe on every structural edit
killed sequence learning (growth arm 0.000 vs no-growth 0.091). These tests pin
the migration semantics: old entries are preserved, new entries start at zero,
and the layout stays valid for the next RTRL step.
"""
import copy

from seed.core import CoreConfig, SeedCore

CH = ("in.0", "in.1")
INP = {"in.0": 1.0, "in.1": -1.0}


def _warm(nodes=4, edges=0, steps=2):
    core = SeedCore(CoreConfig(seed=0, initial_nodes=nodes, initial_edges=edges),
                    prediction_channels=CH, action_channels=("act",))
    for _ in range(steps):
        core.tick(INP, forced_actions={"act": 0.0})
        core.learn(INP, update=False)
    return core


def _apply(core, op):
    proposal = core.propose_rewrite([op], source="fixed_grammar")
    return core.rewrite_candidate(proposal)


def test_parameter_op_preserves_traces_exactly():
    core = _warm()
    before = copy.deepcopy(core.bias_eligibility)
    candidate = _apply(core, {"op": "parameter", "field": "input_weights",
                              "key": "in.0", "index": 0, "value": 0.05})
    assert candidate.bias_eligibility == before


def test_connect_appends_zero_row_and_preserves_old_rows():
    core = _warm()
    n = core.node_count
    before = copy.deepcopy(core.edge_eligibility)  # empty (no initial edges)
    assert before == []
    candidate = _apply(core, {"op": "connect", "source": 0, "target": 1, "weight": 0.0})
    assert len(candidate.edge_eligibility) == 1
    assert candidate.edge_eligibility[0] == [0.0] * n


def test_disconnect_drops_only_the_removed_row():
    core = _warm()
    seeded = core
    first = _apply(seeded, {"op": "connect", "source": 0, "target": 1, "weight": 0.1})
    second = _apply(first, {"op": "connect", "source": 2, "target": 3, "weight": -0.2})
    # advance traces on the two-edge graph
    second.tick(INP, forced_actions={"act": 0.0})
    second.learn(INP, update=False)
    kept_row = copy.deepcopy(second.edge_eligibility[1])
    candidate = _apply(second, {"op": "disconnect", "source": 0, "target": 1})
    assert len(candidate.edge_eligibility) == 1
    assert candidate.edge_eligibility[0] == kept_row


def test_add_node_extends_rows_and_zeroes_new_entries():
    core = _warm()
    n = core.node_count
    before_bias = copy.deepcopy(core.bias_eligibility)
    candidate = _apply(core, {"op": "add_node"})
    assert candidate.node_count == n + 1
    # every old row extended with one zero column
    assert len(candidate.bias_eligibility) == n + 1
    for j in range(n):
        assert candidate.bias_eligibility[j] == before_bias[j] + [0.0]
    assert candidate.bias_eligibility[n] == [0.0] * (n + 1)
    # new edge rows exist and are zero
    for row in candidate.edge_eligibility:
        assert len(row) == n + 1
        assert row == [0.0] * (n + 1)


def test_delete_node_drops_row_and_column():
    core = _warm()
    n = core.node_count
    index = 1
    before_bias = copy.deepcopy(core.bias_eligibility)
    candidate = _apply(core, {"op": "delete_node", "node": index})
    assert candidate.node_count == n - 1
    assert len(candidate.bias_eligibility) == n - 1
    for j, row in enumerate(candidate.bias_eligibility):
        source_j = j if j < index else j + 1
        expected = before_bias[source_j][:index] + before_bias[source_j][index + 1:]
        assert row == expected


def test_migrated_traces_stay_valid_for_next_step():
    core = _warm()
    candidate = _apply(core, {"op": "add_node"})
    candidate.tick(INP, forced_actions={"act": 0.0})
    candidate.learn(INP, update=False)
    # The layout check accepted the migrated shapes: traces advanced but are
    # not a fresh all-zero restart.
    flat = [v for row in candidate.bias_eligibility for v in row]
    assert any(abs(v) > 1e-12 for v in flat)
