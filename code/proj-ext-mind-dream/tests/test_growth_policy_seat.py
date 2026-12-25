"""UID position codec contracts for the core's full rewrite grammar."""

import json

import pytest

from seed import growth_policy
from seed.core import CoreConfig, SeedCore
from seed.seat import SeatRegistry


@pytest.fixture
def core():
    return SeedCore(
        CoreConfig(seed=0, initial_nodes=4, initial_edges=2),
        prediction_channels=("obs.signal", "obs.other"),
        action_channels=("act.motor",),
    )


@pytest.mark.parametrize("field, extra, suffix", [
    ("prediction_bias", {}, ()),
    ("input_weights", {"index": 2}, ("node_uid",)),
    ("gate_weights", {"index": 2}, ("node_uid",)),
    ("prediction_weights", {"index": 2}, ("node_uid",)),
    ("observation_effects", {"source": "obs.other"}, ("obs.other",)),
    ("action_effects", {"source": "act.motor"}, ("act.motor",)),
    ("conditional_effects", {"source": "act.motor", "index": 2},
     ("act.motor", "node_uid")),
])
def test_all_channel_parameter_families_have_descriptor_seats(core, field, extra, suffix):
    # Covers the six formerly omitted fields as well as input_weights.
    operation = {"op": "parameter", "field": field, "key": "obs.signal",
                 "value": 0.125, **extra}
    suffix = tuple(core.nodes[2].uid if part == "node_uid" else part for part in suffix)
    expected = ("parameter", field, "obs.signal", *suffix)
    assert growth_policy.extract_position_from_proposal(operation, core) == expected
    assert list(expected[1:]) in core._parameter_descriptors()

    candidate = core.rewrite_candidate(core.propose_rewrite([operation]))
    target = getattr(candidate, field)["obs.signal"]
    if "source" in extra:
        target = target[extra["source"]]
    if "index" in extra:
        target = target[extra["index"]]
    assert target == 0.125


@pytest.mark.parametrize("field, attr", [("nodes", "bias"), ("edges", "weight")])
def test_uid_parameter_targets_are_not_dense_indices(core, field, attr):
    item = getattr(core, field)[-1]
    operation = {"op": "parameter", "field": field, "key": item.uid, "value": 0.125}
    assert growth_policy.extract_position_from_proposal(operation, core) == (
        "parameter", field, item.uid, attr)
    candidate = core.rewrite_candidate(core.propose_rewrite([operation]))
    assert getattr(next(x for x in getattr(candidate, field) if x.uid == item.uid), attr) == 0.125


def test_every_numeric_descriptor_is_addressable(core):
    expected = core._parameter_descriptors()
    assert {path[0] for path in expected} == {
        "prediction_bias", "input_weights", "gate_weights", "prediction_weights",
        "observation_effects", "action_effects", "conditional_effects", "nodes", "edges",
    }
    uid_to_index = {node.uid: index for index, node in enumerate(core.nodes)}
    operations = []
    for field, key, *parts in expected:
        operation = {"op": "parameter", "field": field, "key": key, "value": 0.125}
        if field in ("input_weights", "gate_weights", "prediction_weights"):
            operation["index"] = uid_to_index[parts[0]]
        elif field in ("observation_effects", "action_effects", "conditional_effects"):
            operation["source"] = parts[0]
            if field == "conditional_effects":
                operation["index"] = uid_to_index[parts[1]]
        operations.append(operation)
    positions = growth_policy.operation_positions(operations, core)
    assert positions == [("parameter", *path) for path in expected]
    assert len(set(positions)) == len(expected)


def test_every_nonparameter_operator_has_its_own_position(core):
    operations = [
        {"op": "connect", "source": 0, "target": 3, "weight": 0.1},
        {"op": "disconnect", "source": 0, "target": 3},
        {"op": "add_node", "parent": 3},
        {"op": "delete_node", "node": 3},
        {"op": "program", "node": 3, "code": []},
        {"op": "rule", "name": "prediction", "code": []},
        {"op": "learning_program", "code": []},
        {"op": "memory", "key": "scratch", "value": 1},
        {"op": "experience", "field": "program", "value": []},
    ]
    first, last = core.nodes[0].uid, core.nodes[3].uid
    expected = [
        ("connect", first, last), ("disconnect", first, last),
        ("add_node", last), ("delete_node", last), ("program", last),
        ("rule", "prediction"), ("learning_program",), ("memory", "scratch"),
        ("experience", "program"),
    ]
    assert growth_policy.operation_positions(operations, core) == expected
    assert len(set(expected)) == len(expected)


@pytest.mark.parametrize("name", ["prediction", "selection", "proposal", "memory"])
def test_rule_positions_preserve_rule_identity(core, name):
    assert growth_policy.extract_position_from_proposal(
        {"op": "rule", "name": name, "code": []}, core) == ("rule", name)


@pytest.mark.parametrize("field", ["learning_rate", "credit_clip", "growth_amplitude_ratio", "proposal_pool"])
def test_restored_learning_operator_has_a_field_seat(core, field):
    operation = {"op": "learning", "field": field, "value": 1}
    assert growth_policy.extract_position_from_proposal(operation, core) == ("learning", field)
    assert growth_policy.operation_positions([operation], core) == [("learning", field)]


def test_default_parent_matches_apply_after_node_churn(core):
    core = core.rewrite_candidate(core.propose_rewrite([{"op": "delete_node", "node": 1}]))
    # rewrite_count is now 1: the implicit parent is dense slot 1, stable UID 2.
    parent = core.nodes[core.rewrite_count % core.node_count]
    assert parent.uid != parent.node_id
    proposal = core.propose_rewrite([{"op": "add_node"}])
    assert growth_policy.extract_position_from_proposal(proposal, core) == ("add_node", parent.uid)
    implicit = core.rewrite_candidate(proposal)
    explicit = core.rewrite_candidate(core.propose_rewrite(
        [{"op": "add_node", "parent": parent.node_id}]))
    assert implicit.state_dict() == explicit.state_dict()


def test_surviving_uid_positions_do_not_shift_on_delete(core):
    core = core.rewrite_candidate(core.propose_rewrite(
        [{"op": "connect", "source": 0, "target": 3, "weight": 0.1}]))
    edge_uid = next(edge.uid for edge in core.edges if (edge.source, edge.target) == (0, 3))

    def positions_at(graph, index):
        operations = [
            {"op": kind, "source": 0, "target": index} for kind in ("connect", "disconnect")
        ] + [
            {"op": "add_node", "parent": index},
            {"op": "delete_node", "node": index},
            {"op": "program", "node": index},
            {"op": "parameter", "field": "nodes", "key": graph.nodes[index].uid},
            {"op": "parameter", "field": "edges", "key": edge_uid},
        ] + [
            {"op": "parameter", "field": field, "key": "obs.signal", "index": index}
            for field in ("input_weights", "gate_weights", "prediction_weights")
        ] + [{"op": "parameter", "field": "conditional_effects", "key": "obs.signal",
              "source": "act.motor", "index": index}]
        return growth_policy.operation_positions(operations, graph)

    before = positions_at(core, 3)
    shrunk = core.rewrite_candidate(core.propose_rewrite([{"op": "delete_node", "node": 1}]))
    assert shrunk.nodes[2].uid == core.nodes[3].uid
    assert positions_at(shrunk, 2) == before
    assert None not in before
    # Reusing dense slot 1 must not reuse the retired node's seat.
    op = {"op": "parameter", "field": "input_weights", "key": "obs.signal", "index": 1}
    assert growth_policy.extract_position_from_proposal(op, shrunk) != (
        growth_policy.extract_position_from_proposal(op, core))
    assert growth_policy.extract_position_from_proposal(
        {"op": "parameter", "field": "nodes", "key": core.nodes[1].uid}, shrunk) is None


def test_list_proposal_and_single_dict_are_equivalent(core):
    operation = {"op": "connect", "source": 0, "target": 3, "weight": 0.1}
    expected = ("connect", core.nodes[0].uid, core.nodes[3].uid)
    for proposal in (operation, [operation], (operation,), core.propose_rewrite([operation])):
        assert growth_policy.extract_position_from_proposal(proposal, core) == expected
        assert growth_policy.operation_positions(proposal, core) == [expected]


def test_joint_keeps_exact_local_positions_and_json_roundtrips(core):
    operations = [
        {"op": "parameter", "field": "prediction_weights", "key": "obs.signal", "index": 2},
        {"op": "rule", "name": "prediction", "code": []},
        {"op": "learning_program", "code": []},
    ]
    singles = [("parameter", "prediction_weights", "obs.signal", core.nodes[2].uid),
               ("rule", "prediction"), ("learning_program",)]
    position = ("joint", tuple(singles))
    for proposal in (operations, core.propose_rewrite(operations), json.loads(json.dumps(operations))):
        assert growth_policy.operation_positions(proposal, core) == singles
        assert growth_policy.extract_position_from_proposal(proposal, core) == position
    other = [dict(operations[0], index=3), *operations[1:]]
    assert growth_policy.extract_position_from_proposal(other, core) != position
    assert set(singles) & set(growth_policy.operation_positions(other, core)) == set(singles[1:])

    registry = SeatRegistry(seed=17)
    registry.get_or_create_seat(position, "joint")
    registry.update_seat_after_trial(position, True, 0.2, -10.0, 1.0, 0.1)
    saved = json.loads(json.dumps(registry.to_dict()))
    restored = SeatRegistry.from_dict(saved)
    assert position in restored.seats
    assert restored.seats[position].position == position
    assert restored.to_dict() == registry.to_dict()
    assert restored.sample_position_by_weight([position], unit=0.5) == position


@pytest.mark.parametrize("operation", [
    {"op": "unknown"}, {"op": "parameter", "field": "unknown", "key": "x"},
    {"op": "connect", "source": -1, "target": 0},
    {"op": "disconnect", "source": 0, "target": 999},
    {"op": "delete_node"}, {"op": "program", "node": True},
    {"op": "add_node", "parent": -1}, {"op": "memory"}, {"op": "rule"},
    {"op": "experience"},
    {"op": "parameter", "field": "nodes", "key": 999},
    {"op": "parameter", "field": "edges", "key": [0, 1]},
    {"op": "parameter", "field": "prediction_weights", "key": "obs.signal", "index": 999},
    {"op": "parameter", "field": "action_effects", "key": "obs.signal", "source": "absent"},
    {"op": "parameter", "field": "prediction_bias", "key": "absent"},
    None, "not an operation",
])
def test_unknown_addresses_are_explicit_none_without_hiding_joint_edits(core, operation):
    known = {"op": "learning_program", "code": []}
    assert growth_policy.extract_position_from_proposal(operation, core) is None
    assert growth_policy.operation_positions([known, operation], core) == [("learning_program",), None]
    assert growth_policy.extract_position_from_proposal([known, operation], core) is None


def test_empty_proposal_has_no_seat(core):
    assert growth_policy.operation_positions([], core) == []
    assert growth_policy.extract_position_from_proposal([], core) is None


def test_dense_coordinates_are_not_claimed_to_be_uids_without_core():
    assert growth_policy.extract_position_from_proposal(
        {"op": "connect", "source": 0, "target": 1}) is None
    assert growth_policy.extract_position_from_proposal({"op": "add_node"}) is None


def test_four_family_proposal_bypass_is_removed():
    for name in ("propose_rewrite_seat_level", "_enumerate_candidates", "_position_to_operation"):
        assert not hasattr(growth_policy, name)
