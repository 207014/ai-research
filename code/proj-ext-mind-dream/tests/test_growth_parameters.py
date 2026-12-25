"""Stable numeric addresses and retained input/output storage across growth."""

import copy

import pytest

from mind_seed.core import CoreConfig, SeedCore
from mind_seed.schema import canonical_bytes


def make_core():
    return SeedCore(
        CoreConfig(initial_nodes=3, initial_edges=2, exploration=0),
        prediction_channels=tuple(f"read.bit.{i}" for i in range(8)) + ("read.present",),
        action_channels=tuple(f"write.bit.{i}" for i in range(8)) + ("write.present",),
    )


def rewrite(core, operations):
    return core.rewrite_candidate(core.propose_rewrite(operations))


def settle(core):
    observations = {name: -1.0 for name in core.prediction_channels}
    actions = {name: -1.0 for name in core.action_channels}
    core.tick(observations, forced_actions=actions)
    context = core.capture_context()
    core.learn(observations)
    return context


def test_added_node_keeps_existing_numeric_parameter_address():
    core = make_core()
    assert core.parameter_layout is None
    core._ensure_parameter_layout()
    before = copy.deepcopy(core.parameter_layout)
    slot = before.index(["input_weights", "read.bit.1", 2])
    grown = rewrite(core, [{"op": "add_node"}])
    assert grown.parameter_layout[:len(before)] == before
    assert grown._write_parameter_slot(slot, .125)
    assert grown.input_weights["read.bit.1"][2] == .125
    assert SeedCore.from_state_dict(grown.state_dict()).parameter_layout == grown.parameter_layout
    assert core.node_count == 3


def test_deleted_node_retires_only_its_slots():
    core = make_core()
    core._ensure_parameter_layout()
    original = copy.deepcopy(core.parameter_layout)
    survivor = original.index(["input_weights", "read.bit.1", 2])
    value = core.input_weights["read.bit.1"][2]
    shrunk = rewrite(core, [{"op": "delete_node", "node": 1}])
    for slot, path in enumerate(original):
        positions = {"input_weights": (2,), "gate_weights": (2,), "prediction_weights": (2,),
                     "conditional_effects": (3,), "nodes": (1,), "edges": (1, 2)}.get(path[0], ())
        expected = None if any(path[index] == 1 for index in positions) else list(path)
        if expected is not None:
            for index in positions:
                expected[index] -= int(expected[index] > 1)
        assert shrunk.parameter_layout[slot] == expected
    assert shrunk.parameter_layout[survivor] == ["input_weights", "read.bit.1", 1]
    assert shrunk.input_weights["read.bit.1"][1] == value
    shrunk._write_parameter_slot(survivor, .125)
    assert shrunk.input_weights["read.bit.1"][1] == .125
    assert SeedCore.from_state_dict(shrunk.state_dict()).parameter_layout == shrunk.parameter_layout


def test_reconnected_edge_gets_new_slot():
    core = make_core()
    core._ensure_parameter_layout()
    path = ["edges", 0, 1, "weight"]
    slot = core.parameter_layout.index(path)
    count = len(core.parameter_layout)
    weight = core.edges[0].weight
    changed = rewrite(core, [{"op": "disconnect", "source": 0, "target": 1},
                             {"op": "connect", "source": 0, "target": 1, "weight": weight}])
    assert changed.parameter_layout[slot] is None
    assert changed.parameter_layout.index(path) == count
    assert changed._parameter_inputs()[f"parameter.present.{slot}"] == 0
    assert changed._parameter_inputs()[f"parameter.{slot}"] == 0
    assert changed._parameter_inputs()[f"parameter.present.{count}"] == 1


def test_retired_write_cannot_change_new_node():
    core = make_core()
    core._ensure_parameter_layout()
    slot = core.parameter_layout.index(["nodes", 1, "bias"])
    changed = rewrite(core, [{"op": "delete_node", "node": 1}, {"op": "add_node"}])
    before = [container[key] for container, key in changed._parameters()]
    assert changed._write_parameter_slot(slot, .75) is False
    assert [container[key] for container, key in changed._parameters()] == before
    assert changed.parameter_layout[-1] == ["nodes", 2, "bias"]


def test_parameter_aliases_agree_with_live_bindings_and_weight_limit():
    core = make_core()
    inputs = core._parameter_inputs()
    assert core.parameter_layout is None
    for slot, (container, key) in enumerate(core._parameters()):
        assert inputs[f"parameter.{slot}"] == container[key]
        assert inputs[f"parameter.present.{slot}"] == 1
    core._ensure_parameter_layout()
    assert core._write_parameter_slot(0, core.config.weight_limit + 1)
    assert core._parameter_inputs()["parameter.0"] == core.config.weight_limit
    for invalid in (-1, len(core.parameter_layout), True):
        with pytest.raises(ValueError):
            core._write_parameter_slot(invalid, 0)


def test_result_channel_does_not_create_fake_input():
    core = make_core()
    original = core._parameter_descriptors()
    core.add_result_channel("evaluation")
    assert "evaluation" not in core.input_weights
    assert core.parameter_layout[:len(original)] == original
    assert core.result_channels == ("evaluation",)
    assert set(core.prediction_weights) == set(core.output_channels)
    assert set(core.observation_effects["evaluation"]) == set(core.input_weights)
    assert set(core.action_effects["evaluation"]) == set(core.action_channels)
    state = core.state_dict()
    core.add_result_channel("evaluation")
    core.bind_channels(core.prediction_channels, core.action_channels)
    assert core.state_dict() == state
    with pytest.raises(ValueError, match="overlap"):
        core.bind_channels((*core.prediction_channels, "evaluation"), core.action_channels)


def test_result_channel_roundtrip_and_real_feedback():
    core = make_core()
    core.add_result_channel("evaluation")
    restored = SeedCore.from_state_dict(core.state_dict())
    context = settle(restored)
    before = restored.prediction_bias["evaluation"]
    restored.learn_result(context, {"evaluation": 1.0})
    assert restored.prediction_bias["evaluation"] > before
    assert canonical_bytes(SeedCore.from_state_dict(restored.state_dict()).state_dict()) == canonical_bytes(restored.state_dict())


def test_new_sensor_extends_existing_result_row():
    core = make_core()
    core.add_result_channel("evaluation")
    core.prediction_bias["evaluation"] = .25
    layout = copy.deepcopy(core.parameter_layout)
    weights = list(core.prediction_weights["evaluation"])
    core.bind_channels((*core.prediction_channels, "sensor2"), core.action_channels)
    assert core.parameter_layout[:len(layout)] == layout
    assert core.prediction_bias["evaluation"] == .25
    assert core.prediction_weights["evaluation"] == weights
    assert all(row["sensor2"] == 0 for row in core.observation_effects.values())
    restored = SeedCore.from_state_dict(core.state_dict())
    assert canonical_bytes(restored.state_dict()) == canonical_bytes(core.state_dict())
    context = settle(restored)
    before = restored.prediction_bias["evaluation"]
    restored.learn_result(context, {"evaluation": 1.0})
    assert restored.prediction_bias["evaluation"] > before


def test_new_result_retains_historical_action_storage():
    core = make_core()
    core.bind_channels(core.prediction_channels, ())
    core.add_result_channel("evaluation")
    assert set(core.action_effects["evaluation"]) == set(core.action_effects["read.present"])
    assert set(core.conditional_effects["evaluation"]) == set(core.action_effects["read.present"])
    assert SeedCore.from_state_dict(core.state_dict()).state_dict() == core.state_dict()


def test_legacy_equal_domains_still_load():
    # Recreate the historical registration encoding, where evaluation had an input row.
    core = make_core()
    core.bind_channels((*core.prediction_channels, "evaluation"), core.action_channels)
    state = core.state_dict()
    state["prediction_channels"].remove("evaluation")
    state["result_channels"] = ["evaluation"]
    state.pop("parameter_layout")
    encoded = canonical_bytes(state)
    restored = SeedCore.from_state_dict(state)
    assert "evaluation" in restored.input_weights
    assert restored.parameter_layout is None
    assert canonical_bytes(restored.state_dict()) == encoded


def test_legacy_parameter_load_preserves_encoding():
    core = make_core()
    state = core.state_dict()
    assert "parameter_layout" not in state
    restored = SeedCore.from_state_dict(state)
    assert canonical_bytes(restored.state_dict()) == canonical_bytes(state)
    restored.bind_channels(restored.prediction_channels, restored.action_channels)
    assert canonical_bytes(restored.state_dict()) == canonical_bytes(state)
    assert rewrite(restored, [{"op": "add_node"}]).parameter_layout is not None


@pytest.mark.parametrize("corruption", ["duplicate", "missing", "absent_edge", "bool", "negative", "not_list", "unknown"])
def test_layout_rejects_duplicate_or_missing_live_paths(corruption):
    core = make_core()
    core._ensure_parameter_layout()
    state = core.state_dict()
    layout = state["parameter_layout"]
    if corruption == "duplicate":
        layout.append(list(layout[0]))
    elif corruption == "missing":
        layout.pop()
    elif corruption == "absent_edge":
        layout.append(["edges", 2, 2, "weight"])
    elif corruption == "bool":
        layout[layout.index(["nodes", 1, "bias"])][1] = True
    elif corruption == "negative":
        layout.append(["nodes", -1, "bias"])
    elif corruption == "not_list":
        state["parameter_layout"] = None
    else:
        layout.append(["unknown", "value"])
    with pytest.raises(ValueError):
        SeedCore.from_state_dict(state)


def test_layout_accepts_retired_slots_only_with_all_live_coordinates():
    core = make_core()
    core._ensure_parameter_layout()
    state = core.state_dict()
    state["parameter_layout"].insert(1, None)
    restored = SeedCore.from_state_dict(state)
    assert restored._parameter_bindings()[1] is None
    assert restored.state_dict() == state


def test_learning_retired_slot_does_not_cancel_real_feedback_or_live_write():
    core = make_core()
    core.add_result_channel("evaluation")
    retired = core.parameter_layout.index(["nodes", 1, "bias"])
    live = core.parameter_layout.index(["input_weights", "read.bit.1", 2])
    program = [["const", 0, .75], ["emit", f"set.{retired}", 0],
               ["const", 0, .125], ["emit", f"set.{live}", 0], ["halt"]]
    changed = rewrite(core, [{"op": "delete_node", "node": 1},
                             {"op": "learning_program", "code": program}])
    context = settle(changed)
    before = changed.prediction_bias["evaluation"]
    changed.learn_result(context, {"evaluation": 1.0})
    assert changed.prediction_bias["evaluation"] > before
    assert changed.input_weights["read.bit.1"][1] == .125
    assert changed.parameter_layout[retired] is None


@pytest.mark.parametrize("bad_address", ["set.bad", "set.-1", "set.999999"])
def test_invalid_learning_set_group_is_atomic(bad_address):
    core = make_core()
    program = [["const", 0, .75], ["emit", "set.0", 0], ["emit", bad_address, 0],
               ["const", 0, 0], ["emit", "learn.default", 0], ["halt"]]
    core = rewrite(core, [{"op": "learning_program", "code": program}])
    before = [container[key] for container, key in core._parameters()]
    settle(core)
    assert [container[key] for container, key in core._parameters()] == before
