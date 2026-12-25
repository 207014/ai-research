"""Real codec/registry integration; no mock proposal bypass or skipped contracts.

These tests check accounting and identity, not trained capability. Synthetic trial
outcomes are explicit inputs to the selection law, never evidence of improvement.
"""

import json

import pytest

from seed.core import CoreConfig, SeedCore
from seed.growth_policy import extract_position_from_proposal, operation_positions
from seed.seat import SeatRegistry


def make_core():
    return SeedCore(CoreConfig(seed=0, initial_nodes=4, initial_edges=0))


def test_proposal_position_trial_return_selection_cycle():
    core = make_core()
    registry = SeatRegistry(seed=42)
    operations = [
        {"op": "parameter", "field": "nodes", "key": core.nodes[index].uid, "value": 0.1}
        for index in (0, 2)
    ]
    bad, good = operation_positions(operations, core)
    for _ in range(12):
        for position, delta, gradient in ((bad, -0.2, 10.0), (good, 0.2, -10.0)):
            assert registry.sample_position_by_weight([position], "nodes", unit=0.5) == position
            registry.update_seat_after_trial(position, delta > 0, delta, gradient, 1.0, 0.1)
    assert registry.seats[good].sampling_weight > registry.seats[bad].sampling_weight
    assert registry.seats[good].lifetime_credit < 0 < registry.seats[bad].lifetime_credit
    assert registry.sample_position_by_weight([bad, good], "nodes", unit=0.5) == good
    assert len(registry.seats) == 2
    assert registry._total_trials == 24
    for operation, position in zip(operations, (bad, good)):
        assert extract_position_from_proposal(core.propose_rewrite([operation]), core) == position
        assert registry.seats[position].return_samples == 12


def test_connect_disconnect_add_delete_have_isolated_credit_and_return():
    core = make_core()
    registry = SeatRegistry()
    operations = [
        {"op": "connect", "source": 0, "target": 2, "weight": 0.1},
        {"op": "disconnect", "source": 0, "target": 2},
        {"op": "add_node", "parent": 2},
        {"op": "delete_node", "node": 2},
    ]
    positions = operation_positions(operations, core)
    assert len(set(positions)) == 4
    for position, delta in zip(positions, (0.5, -0.5, 0.1, -0.1)):
        registry.sample_position_by_weight([position], position[0], unit=0.5)
        registry.update_seat_after_trial(position, delta > 0, delta, -10 * delta, 1.0, 0.1)
    for position, delta in zip(positions, (0.5, -0.5, 0.1, -0.1)):
        seat = registry.seats[position]
        assert seat.lifetime_trials == seat.return_samples == 1
        assert seat.lifetime_return == delta
        assert seat.lifetime_credit == -10 * delta
        assert seat.family == position[0]
    before = registry.to_dict()
    registry.add_lifetime_credit(positions[0], 100.0)
    after = registry.to_dict()
    for position in positions[1:]:
        assert after["seats"][str(position)] == before["seats"][str(position)]
    selected = registry.seats[positions[0]]
    assert selected.lifetime_credit == 95.0
    assert selected.lifetime_abs_credit == 105.0
    assert selected.lifetime_return == 0.5
    assert selected.sampling_weight == before["seats"][str(positions[0])]["sampling_weight"]


def test_dense_slot_reuse_after_deletion_cannot_inherit_another_nodes_seat():
    core = make_core()
    registry = SeatRegistry()
    operation = {"op": "parameter", "field": "prediction_weights", "key": "obs.signal",
                 "index": 1, "value": 0.1}
    retired_position = extract_position_from_proposal(operation, core)
    registry.sample_position_by_weight([retired_position], "prediction_weights", unit=0.5)
    registry.update_seat_after_trial(retired_position, True, 0.5, 7.0, 1.0, 0.1)
    before = registry.to_dict()["seats"][str(retired_position)]
    shrunk = core.rewrite_candidate(core.propose_rewrite([{"op": "delete_node", "node": 1}]))
    new_position = extract_position_from_proposal(operation, shrunk)
    assert new_position == ("parameter", "prediction_weights", "obs.signal", core.nodes[2].uid)
    assert new_position != retired_position
    assert new_position not in registry.seats
    registry.sample_position_by_weight([new_position], "prediction_weights", unit=0.5)
    assert registry.seats[new_position].sampling_weight == 1.0
    assert registry.seats[new_position].lifetime_credit == 0.0
    registry.update_seat_after_trial(new_position, False, -0.5, -3.0, 1.0, 0.1)
    assert registry.to_dict()["seats"][str(retired_position)] == before
    assert registry.seats[new_position].lifetime_return == -0.5


def test_joint_archive_and_local_overlap_survive_json_without_aliases():
    core = make_core()
    operations = [
        {"op": "program", "node": 2, "code": []},
        {"op": "rule", "name": "prediction", "code": []},
        {"op": "learning_program", "code": []},
    ]
    other = [dict(operations[0], node=3), *operations[1:]]
    first = extract_position_from_proposal(operations, core)
    second = extract_position_from_proposal(other, core)
    assert first != second  # Same operation names cannot merge distinct UID seats.
    local = operation_positions(operations, core)
    assert set(local) & set(operation_positions(other, core)) == {
        ("rule", "prediction"), ("learning_program",),
    }
    registry = SeatRegistry(seed=7)
    registry.sample_position_by_weight([first, second], "joint", unit=0.25)
    registry.update_seat_after_trial(first, True, 0.2, -4.0, 0.0, 0.0)
    assert second not in registry.seats
    # Crediting the bundle is not permission to invent per-op return measurements.
    assert all(position not in registry.seats for position in local)
    restored = SeatRegistry.from_dict(json.loads(json.dumps(registry.to_dict())))
    assert set(restored.seats) == {first}
    assert restored.seats[first].lifetime_return == pytest.approx(0.2)
    assert restored.sample_position_by_weight([first, second], "joint", unit=0.999) == second
    assert restored.seats[second].return_samples == 0
    assert restored.seats[second].sampling_weight == 1.0
