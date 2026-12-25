"""Credit-epoch initial-trace rule and rewrite barrier (protocol §3).

A cross-epoch action whose old E cannot be transported uses the new epoch's
declared zero init, never the current advanced E. The barrier is a safe commit
boundary for epoch-changing rewrites; ordinary learning/perception/memory never
stop. These are the falsifiable cheap gates for the B2 §3 barrier increment.
"""

import pytest

from mind_seed import (BirthSpec, CoreConfig, GoalSpec, SeedCore, SeedRuntime,
                      ToySignalOrgan)
from mind_seed.gate import GateError


def born(feedback=True):
    core = SeedCore(CoreConfig(initial_nodes=2, initial_edges=1, exploration=0))
    organ = ToySignalOrgan(drift=0, action_gain=0)
    runtime = SeedRuntime(core, organ, budget=100,
                          birth=BirthSpec.local(organ.describe(), core.config, budget=100))
    if feedback:
        runtime.set_goal(GoalSpec.feedback(), authority="owner")
    return runtime


def single_node_core():
    core = SeedCore(CoreConfig(initial_nodes=1, initial_edges=0, exploration=0))
    core.add_result_channel("evaluation")
    return core


def test_mismatched_context_trace_is_declared_zero_not_current_E():
    core = single_node_core()
    # Advance the live eligibility epoch so the current E is non-zero.
    for _ in range(3):
        core.tick({"obs.signal": 1.0}, forced_actions={"act.motor": 1.0})
        core.learn({"obs.signal": 0.0})
    current = core._credit_families()
    assert any(value != 0.0 for row in current["bias"] for value in row)
    # A context captured on a different (2-node) graph: its E cannot transport.
    other = SeedCore(CoreConfig(initial_nodes=2, initial_edges=1, exploration=0))
    other.add_result_channel("evaluation")
    other.tick({"obs.signal": 1.0}, forced_actions={"act.motor": 1.0})
    context = other.capture_context()
    # x is migrated to the 1-node graph, but the captured E is still 2-node shaped.
    context["states"] = [0.25]
    context["previous"] = [0.5]
    context["default_nodes"] = [True]
    bias, input_rows, gate_rows, edge = core._traces_for_learning(context)
    # The declared zero init is used, NOT the current advanced E.
    assert all(value == 0.0 for row in bias for value in row)
    assert [list(row) for row in bias] == core._zero_families()["bias"]


def test_matching_context_trace_is_used_verbatim():
    core = single_node_core()
    core.tick({"obs.signal": 1.0}, forced_actions={"act.motor": 1.0})
    core.learn({"obs.signal": 0.0})
    context = core.capture_context()
    bias, _, _, _ = core._traces_for_learning(context)
    captured = core._context_credit_families(context)["bias"]
    assert [list(row) for row in bias] == [list(row) for row in captured]


def test_feedback_x_shape_mismatch_rejects():
    core = single_node_core()
    core.tick({"obs.signal": 1.0}, forced_actions={"act.motor": 1.0})
    context = core.capture_context()
    core.learn({"obs.signal": 0.0}, update=False)  # settle the pending sensory step
    context["states"] = [0.25, 0.5]  # 2-node x on a 1-node graph
    context["previous"] = [0.5, 0.5]
    with pytest.raises(ValueError, match="certified graph migration"):
        core.learn_result(context, {"evaluation": 1.0})


def test_barrier_blocks_unresolved_external_effect():
    runtime = born()
    runtime.pending_effect = {"id": "cmd", "base_digest": runtime.core.state_digest()}
    proposal = runtime.core.propose_rewrite([{"op": "add_node"}])
    with pytest.raises(GateError, match="unresolved external effect"):
        runtime._rewrite_barrier(proposal)


def test_barrier_blocks_delete_of_running_frame():
    runtime = born()
    runtime.core.nodes[0].machine_state = {"halted": False, "memory": {}}
    proposal = runtime.core.propose_rewrite([{"op": "delete_node", "node": 0}])
    with pytest.raises(GateError, match="unfinished computation"):
        runtime._rewrite_barrier(proposal)


def test_barrier_blocks_running_learning_frame_on_graph_edit():
    runtime = born()
    runtime.core.learning_state = {"halted": False, "memory": {}}
    proposal = runtime.core.propose_rewrite([{"op": "connect", "source": 0, "target": 1,
                                              "weight": 0.1}])
    with pytest.raises(GateError, match="running learning computation"):
        runtime._rewrite_barrier(proposal)


def test_ordinary_learning_perception_memory_not_stopped():
    runtime = born()
    # A memory write is not an epoch change: the barrier never stops it.
    memory_proposal = runtime.core.propose_rewrite([{"op": "memory", "key": "k", "value": 1}])
    runtime._rewrite_barrier(memory_proposal)  # returns None, no raise
    # Ordinary perception + numeric learning + feedback settlement continue.
    command = runtime.tick()["command_id"]
    runtime.feedback("e", command, 1.0, authority="owner", search=False)
    assert runtime.records[command]["obligation"] == "SETTLED"
    # A settled graph edit with no running frame passes the barrier.
    graph_proposal = runtime.core.propose_rewrite([{"op": "add_node"}])
    runtime._rewrite_barrier(graph_proposal)