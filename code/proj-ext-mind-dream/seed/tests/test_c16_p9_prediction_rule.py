"""P9 through the real prediction VM, without running the saved life."""

import math

import pytest

from seed import core as core_module
from seed.core import CoreConfig, SeedCore


CHANNELS = tuple(f"read.bit.{i}" for i in range(8)) + (
    "read.clock", "read.present", "read.silence")
SIGNAL = CHANNELS[0]
ACTION = {"act.motor": 0.5}
BIAS = [["input", 0, "bias"], ["emit", "state", 0], ["halt"]]
LOCAL_GAIN = [["input", 0, "prediction.local"], ["emit", "prediction.gain", 0], ["halt"]]

# Exact code from work/world_v2/subject.json at step 130000, with neither
# subject state nor fitted parameters loaded into these tests.
RULE_130K = [["const", 0, 0], ["emit", "predict.default", 0]] + [
    ins for i, channel in enumerate(CHANNELS)
    for ins in (["ref_load", 0, "parameters", [i, 0]], ["tanh", 0, 0],
                ["emit", channel, 0])
] + [["halt"]]
NODE_PROGRAMS_130K = (
    [["input", 0, "read.bit.7"], ["input", 1, "read.present"], ["or", 0, 0, 1],
     ["tanh", 0, 0], ["input", 1, "read.bit.7"], ["and", 0, 0, 1],
     ["emit", "state", 0], ["halt"]],
    [["input", 0, "read.bit.1"], ["input", 1, "read.present"], ["load", 2, "hold"],
     ["and", 0, 0, 2], ["input", 1, "read.present"], ["mul", 0, 0, 1],
     ["tanh", 0, 0], ["input", 1, "read.bit.6"], ["and", 0, 0, 1],
     ["store", "hold", 0], ["emit", "state", 0], ["halt"]],
)


def _core(program=BIAS):
    core = SeedCore(CoreConfig(seed=7, initial_nodes=1, initial_edges=0),
                    prediction_channels=CHANNELS)
    core.nodes[0].program, core.nodes[0].bias = program, 0.0
    for ch in CHANNELS:
        core.prediction_weights[ch][0] = 0.0
        core.conditional_effects[ch]["act.motor"][0] = 0.0
        core.action_effects[ch]["act.motor"] = 0.0
        core.prediction_bias[ch] = 0.0
    return core


def _tick(core):
    core.tick(dict.fromkeys(CHANNELS, 0.0), forced_actions=ACTION)


def _feedback(core):
    core.learn(dict.fromkeys(CHANNELS, 0.0) | {SIGNAL: 1.0})


def test_legacy_offset_is_dormant_and_local_gain_is_recomputed_for_p9(monkeypatch):
    # A global parameter reference could inject a separate prediction. The
    # current rule is calibrated only by its own contact-local input.
    def with_rule(rule):
        core = _core()
        core.rules["prediction"] = rule
        core.nodes[0].bias = core.prediction_bias[SIGNAL] = 0.25
        core.prediction_weights[SIGNAL][0] = 1.0
        return core

    calls = []
    execute = core_module.execute_output

    def count(program, inputs, **kwargs):
        calls.append((program, dict(inputs)))
        return execute(program, inputs, **kwargs)

    monkeypatch.setattr(core_module, "execute_output", count)
    legacy = with_rule(RULE_130K)
    _tick(legacy)
    assert calls == []
    after = legacy._program_probe["after"]
    assert after > 0.25 and legacy.nodes[0].bias == 0.25
    assert legacy.last_logits[SIGNAL] == 0.25
    assert legacy.capture_context()["program_readout"]["logits"] == {SIGNAL: [0.25, after]}
    _feedback(legacy)
    assert legacy.nodes[0].bias == after and legacy._program_probe is None

    core = with_rule(LOCAL_GAIN)
    _tick(core)
    assert core._program_probe["after"] == after
    assert len(calls) == 2 * len(CHANNELS)
    assert all(program is LOCAL_GAIN and set(inputs) == {"prediction.local"}
               for program, inputs in calls)
    assert [inputs["prediction.local"] for _, inputs in calls if inputs["prediction.local"]] == [
        math.tanh(0.25), math.tanh(after)]
    expected = [x * (1.0 + 0.5 * math.tanh(x)) for x in (0.25, after)]
    assert core.last_logits[SIGNAL] == expected[0]
    assert core.capture_context()["program_readout"]["logits"] == {SIGNAL: expected}
    _feedback(core)
    assert core.nodes[0].bias == after and core._program_probe is None


@pytest.mark.parametrize("program", NODE_PROGRAMS_130K)
def test_saved_nondefault_programs_probe_emission_without_changing_membrane_bias(program):
    core = _core(program)
    node = core.nodes[0]
    core.rules["prediction"] = RULE_130K
    core.prediction_weights[SIGNAL][0] = 1.0
    u = core_module._u01(core.config.seed, "program.bias", core.neural_clock, node.uid)
    radius = min(1 / 16, core.config.learning_rate * core.config.credit_clip)
    offset = radius * (2 * u - 1)
    assert offset != 0.0
    _tick(core)
    assert core.default_nodes == [False]
    emitted = node.state
    readout = core.capture_context()["program_readout"]
    if abs(emitted) == 1.0 and emitted * offset > 0.0:
        assert core._program_probe is None and readout is None
        expected = 0.0
    else:
        shadow = max(-1.0, min(1.0, emitted + offset))
        assert core._program_probe["port"] == "emission_bias"
        assert core._program_probe["shadow"] == [shadow]
        assert readout["logits"] == {SIGNAL: [emitted, shadow]}
        expected = offset if shadow > emitted else 0.0
    _feedback(core)
    assert node.bias == 0.0
    assert node.emission_bias == expected


def test_a_changed_vm_emission_without_readout_path_does_not_get_credit():
    core = _core()
    core.rules["prediction"] = RULE_130K
    _tick(core)
    assert core._program_probe["shadow"][0] != core.nodes[0].state
    assert core.capture_context()["program_readout"] is None
    _feedback(core)
    assert core.nodes[0].bias == 0.0


@pytest.mark.parametrize("parameter_path", [[-1, 0], [[4], 0]])
def test_vm_reference_cannot_replace_local_same_action_p9_readout(parameter_path):
    legacy_rule = [
        ["const", 4, -1], ["ref_load", 0, "states", [0]],
        ["ref_load", 1, "parameters", parameter_path], ["input", 2, "action.act.motor"],
        ["add", 0, 0, 1], ["mul", 0, 0, 2], ["emit", SIGNAL, 0], ["halt"],
    ]
    legacy = _core()
    legacy.rules["prediction"] = legacy_rule
    _tick(legacy)
    assert legacy.last_actions == ACTION
    assert legacy.last_logits[SIGNAL] == 0.0
    assert legacy.capture_context()["program_readout"] is None
    _feedback(legacy)
    assert legacy.nodes[0].bias == 0.0

    # Use the actual action at the touched motor to turn the probe into a logit delta.
    core = _core()
    core.rules["prediction"] = LOCAL_GAIN
    core.conditional_effects[SIGNAL]["act.motor"][0] = 2.0
    core.action_offsets[SIGNAL]["act.motor"] = -2.0
    _tick(core)
    assert core.last_actions == ACTION
    assert core.last_logits[SIGNAL] == 0.0
    probe = core._program_probe
    after = probe["after"]
    assert after > 0.0 and probe["shadow"] == [after]
    context = core.capture_context()
    assert context["program_readout"]["logits"] == {SIGNAL: [0.0, pytest.approx(after)]}
    live_head = context["local_readout"]["heads"][SIGNAL]
    assert live_head[2] == {"act.motor": (0,)} and live_head[3] == ((0, 1.0),)
    for states in (context["states"], probe["shadow"]):
        _, logits = core._prediction_evaluator(context | {"states": states})({"act.motor": 0.0})
        assert logits[SIGNAL] == 0.0
    assert core._parameters_snapshot()[-1] == [0.0]
    _feedback(core)
    assert core.nodes[0].bias == after


def test_invalid_local_shadow_rule_keeps_live_prediction_and_discards_its_p9_sample():
    core = _core()
    core.prediction_weights[SIGNAL][0] = 1.0
    core.action_offsets[SIGNAL]["act.motor"] = 0.5
    core.rules["prediction"] = [
        ["input", 0, "prediction.local"], ["jz", 0, 4],
        ["const", 1, 0], ["div", 0, 0, 1],
        ["const", 1, 0], ["emit", "prediction.gain", 1], ["halt"],
    ]
    _tick(core)
    assert core.last_logits[SIGNAL] == 0.25 and core.last_actions == ACTION
    assert core._program_probe["shadow"][0] > 0.0  # the alternate takes the invalid branch
    assert core.capture_context()["program_readout"] is None
    _feedback(core)
    assert core.nodes[0].bias == 0.0
    assert core.last_parameter_credit["action_offsets", SIGNAL, "act.motor"] > 0.0
