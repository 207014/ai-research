"""Stable UID identity layer (protocol §3).

Dense array indices are execution coordinates only; node/edge/parameter-slot
identity is a persistent monotonic UID that never regresses or is reused on
reject. These are the falsifiable cheap gates for the B2 §3 UID increment.
"""

import pytest

from mind_seed import (BirthSpec, CoreConfig, GoalSpec, SeedCore, SeedRuntime,
                      ToySignalOrgan)
from mind_seed.schema import canonical_bytes


def make_core():
    return SeedCore(CoreConfig(initial_nodes=3, initial_edges=2, exploration=0),
                    prediction_channels=("obs.signal",), action_channels=("act.motor",))


def rewrite(core, operations):
    return core.rewrite_candidate(core.propose_rewrite(operations))


def test_birth_uid_is_separate_identity_from_dense_index():
    core = make_core()
    assert [n.node_id for n in core.nodes] == [0, 1, 2]
    assert [n.uid for n in core.nodes] == [0, 1, 2]
    # Edges draw from the same monotonic allocator after the nodes.
    assert [e.uid for e in core.edges] == [3, 4]
    assert core._next_uid == 5


def test_delete_shifts_dense_index_but_uid_identity_is_stable():
    core = make_core()
    core = rewrite(core, [{"op": "connect", "source": 0, "target": 2, "weight": 0.1}])
    survivor_uid = core.nodes[2].uid
    edge_uid = next(e.uid for e in core.edges if (e.source, e.target) == (0, 2))
    shrunk = rewrite(core, [{"op": "delete_node", "node": 1}])
    # Dense execution coordinate reindexes: the survivor moves to slot 1.
    assert shrunk.nodes[1].node_id == 1
    # Identity is stable: the survivor keeps its UID; the deleted UID is retired.
    assert shrunk.nodes[1].uid == survivor_uid
    assert 1 not in [n.uid for n in shrunk.nodes]
    # A surviving edge keeps its UID while its dense endpoints shift (0,2)->(0,1).
    surv = [e for e in shrunk.edges if e.uid == edge_uid]
    assert len(surv) == 1 and (surv[0].source, surv[0].target) == (0, 1)


def test_uid_cold_restore_is_consistent():
    core = make_core()
    grown = rewrite(core, [{"op": "add_node"}])
    restored = SeedCore.from_state_dict(grown.state_dict())
    assert [n.uid for n in restored.nodes] == [n.uid for n in grown.nodes]
    assert [e.uid for e in restored.edges] == [e.uid for e in grown.edges]
    assert restored._next_uid == grown._next_uid
    assert canonical_bytes(restored.state_dict()) == canonical_bytes(grown.state_dict())


def test_parameter_slot_identity_is_uid_not_dense_index():
    core = make_core()
    core._ensure_parameter_layout()
    slot = core.parameter_layout.index(["nodes", 2, "bias"])
    shrunk = rewrite(core, [{"op": "delete_node", "node": 1}])
    # The survivor slot keeps the stable UID 2; it does NOT shift to dense 1.
    assert shrunk.parameter_layout[slot] == ["nodes", 2, "bias"]
    container, key = shrunk._parameter_bindings()[slot]
    assert container is shrunk.nodes[1].__dict__ and key == "bias"
    # The deleted node's slot is retired, never rebound to the survivor.
    deleted = core.parameter_layout.index(["nodes", 1, "bias"])
    assert shrunk.parameter_layout[deleted] is None


def test_uncommitted_candidate_does_not_advance_live_allocator():
    core = make_core()
    before = core._next_uid
    candidate = rewrite(core, [{"op": "add_node"}])
    # add_node draws a node UID plus its Net2WiderNet split-edge UIDs.
    assert candidate._next_uid > before
    # Rejecting (discarding) the candidate leaves the live allocator untouched.
    assert core._next_uid == before


def test_growth_reject_does_not_regress_or_reuse_uid(monkeypatch):
    core = SeedCore(CoreConfig(initial_nodes=2, initial_edges=1, exploration=0))
    organ = ToySignalOrgan(drift=0, action_gain=0)
    runtime = SeedRuntime(core, organ, budget=100,
                          birth=BirthSpec.local(organ.describe(), core.config, budget=100))
    runtime.set_goal(GoalSpec.feedback(), authority="owner")

    def offer(c, contract):
        c.search_cursor += 1
        return c.propose_rewrite([{"op": "add_node"}], source="fixed_grammar")

    monkeypatch.setattr(SeedCore, "next_rewrite", offer)
    before = runtime.core._next_uid
    assert runtime.develop(trial_feedbacks=1)["status"] == "TRIAL_STARTED"
    advanced = runtime.core._next_uid
    installed_uid = runtime.core.nodes[-1].uid
    # The growth policy took the first identity at its first draw; the new node
    # drew the next one; the split edges advanced the mark further.
    assert runtime.core.growth_state["policy"]["uid"] == before
    assert installed_uid == before + 1 and advanced > installed_uid
    # The baseline snapshot carries the high-water mark, so restoring it on
    # reject cannot regress the allocator (protocol §6: reject does not refund UID).
    assert runtime.growth_trial["baseline"]["next_uid"] == advanced
    command = runtime.tick()["command_id"]
    result = runtime.feedback("score", command, -1, comparison_value=1,
                              authority="owner", search=False)["rewrite"]
    assert result["status"] == "TRIAL_REVERTED"
    assert runtime.core._next_uid == advanced
    assert installed_uid not in [n.uid for n in runtime.core.nodes]
    # A fresh proposal allocates a new UID, never the retired one.
    assert runtime.develop(trial_feedbacks=1)["status"] == "TRIAL_STARTED"
    assert runtime.core.nodes[-1].uid == advanced
    assert runtime.core._next_uid > advanced


def test_legacy_archive_without_uid_derives_stable_identity():
    core = make_core()
    state = core.state_dict()
    # Strip the UID layer to emulate a pre-UID (v12) archive.
    for node in state["nodes"]:
        node.pop("uid")
    for edge in state["edges"]:
        edge.pop("uid")
    state.pop("next_uid")
    restored = SeedCore.from_state_dict(state)
    assert [n.uid for n in restored.nodes] == [0, 1, 2]
    assert [e.uid for e in restored.edges] == [3, 4]
    assert restored._next_uid == 5