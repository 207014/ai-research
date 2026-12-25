"""Controlled one-step credit checks; no life run, training, or saved subject."""

import json
import math

import pytest

from seed import contact
from seed.core import CoreConfig, Edge, SeedCore
from seed.persist import _json_default, _json_hook
from seed.program_credit import bind_readout, probe_bias, settle_bias, signed_credit


def _trial(program, *, bias=0.0, u=0.75, state=0.0, memory=None, **overrides):
    args = dict(inputs={"bias": bias, "activation": bias}, activation_terms=(),
                memory={} if memory is None else memory, refs=None, state=state, u=u,
                learning_rate=0.5, credit_clip=1.0, weight_limit=1.0,
                fuel=8, capacity=4)
    return probe_bias(program, **(args | overrides))


_BIAS = [["input", 0, "bias"], ["emit", "state", 0], ["halt"]]


@pytest.mark.parametrize("action,target,u,expected", [
    (0.5, 1.0, 0.75, 1 / 32),
    (-0.5, 1.0, 0.25, -1 / 32),
    (0.5, -1.0, 0.75, 0.0),
])
def test_actual_core_readout_and_target_select_only_better_bias(action, target, u, expected):
    core = SeedCore(CoreConfig(initial_nodes=2, initial_edges=0))
    channel, act = "obs.signal", "act.motor"
    assert core._contact_indices(channel) == (1,)
    assert core._contact_indices(act) == (0,)
    node = core.nodes[0]
    node.program, node.bias = _BIAS, 0.0
    core.prediction_weights[channel] = [0.0, 0.0]
    core.conditional_effects[channel][act] = [2.0, 0.0]
    # With the intercept, the local action logit is exactly 2 * state * action.
    core.action_offsets[channel][act] = -2.0

    core.tick({channel: 0.0}, forced_actions={act: action}, adapt=False)
    context = core.capture_context()
    assert context["default_nodes"][0] is False
    assert context["logits"][channel] == 0.0
    frame = node.machine_state
    probe = _trial(node.program, inputs=node.machine_inputs, state=node.state, u=u)
    states = list(context["states"])
    states[0] = probe["state"]
    _, alternate = core._prediction_evaluator(context | {"states": states})(context["actions"])
    assert alternate[channel] == 1 / 32
    probe = bind_readout(probe, context["logits"], alternate)
    probe = json.loads(json.dumps(probe))
    targets = {channel: target}

    credit = signed_credit(probe, targets)
    assert credit * (u - 0.5) * target > 0.0
    node.bias = settle_bias(probe, targets, bias=node.bias)
    assert node.bias == expected
    assert node.state == 0.0 and node.machine_state is frame
    assert settle_bias(probe, targets, bias=0.5) == 0.5  # newer bias is not overwritten


def test_no_credit_for_uncoupled_vm_or_readout_or_missing_target():
    constant = [["const", 0, 0], ["emit", "state", 0], ["halt"]]
    assert _trial(constant) is None
    probe = _trial(_BIAS)
    assert bind_readout(probe, {"y": 0.5}, {"y": 0.5}) is None
    probe = bind_readout(probe, {"y": 0.0}, {"y": 0.5})
    assert signed_credit(probe, {"other": 1.0}) is None
    assert settle_bias(probe, {"other": 1.0}, bias=0.0) == 0.0
    tied = bind_readout(probe, {"y": -0.5}, {"y": 0.5})
    assert signed_credit(tied, {"y": 0.0}) == 0.0
    assert settle_bias(tied, {"y": 0.0}, bias=0.0) == 0.0


def test_probe_respects_feasibility_and_does_not_use_seed_memory_as_scratch():
    program = [["load", 0, "cell"], ["input", 1, "activation"], ["add", 0, 0, 1],
               ["store", "cell", 0], ["emit", "state", 0], ["halt"]]
    memory = {"cell": "1/4"}
    probe = _trial(program, memory=memory, inputs={"bias": 0.0, "activation": 0.125},
                   activation_terms=(0.125,), state=0.375)
    assert probe["state"] == 0.375 + 1 / 32
    assert memory == {"cell": "1/4"}
    assert _trial(program, memory=memory, fuel=1) is None
    assert _trial(_BIAS, bias=1.0, state=1.0) is None
    assert _trial(_BIAS, learning_rate=0.0) is None
    assert _trial(_BIAS, refs={"parameters": []}) is None


def test_finite_signed_sample_and_safe_update_at_saturation():
    for u, sign in [(0.0, -1), (1.0, 1)]:
        probe = bind_readout(_trial(_BIAS, u=u), {"y": -1000.0}, {"y": 1000.0})
        z = signed_credit(probe, {"y": 1.0})
        assert 5.99 < sign * z < 6.0
        assert settle_bias(probe, {"y": 1.0}, bias=0.0) == sign / 16
        assert settle_bias(probe, {"y": -1.0}, bias=0.0) == 0.0


@pytest.mark.parametrize("raw,weight,target,changes_emission,adopts", [
    (0.25, 1.0, 1.0, True, True),
    (0.25, 1.0, -1.0, True, False),
    (0.25, 0.0, 1.0, True, False),
    (1.0, 1.0, 1.0, False, False),  # positive perturbation clips at the upper boundary
    (-1.0, 1.0, 1.0, True, True),
])
def test_live_emission_bias_requires_changed_readout_and_helpful_feedback(
        raw, weight, target, changes_emission, adopts):
    core = SeedCore(CoreConfig(seed=7, initial_nodes=1, initial_edges=0))
    node = core.nodes[0]
    node.bias = 0.0
    node.program = [["const", 0, raw], ["emit", "state", 0], ["halt"]]
    core.prediction_weights["obs.signal"] = [weight]
    core.add_result_channel("outcome")
    core.prediction_weights["outcome"] = [0.0]

    _tick(core, 0.0)
    assert node.state == raw and node.emission_bias == 0.0
    probe = core._program_probe
    readout = core.capture_context()["program_readout"]
    if changes_emission:
        assert probe["port"] == "emission_bias"
        after = probe["after"]
        assert after > 0.0  # seed 7's first probe points upward
        assert probe["shadow"] == [raw + after]
        if weight:
            assert readout["logits"] == {"obs.signal": [raw, raw + after]}
        else:
            assert readout is None
    else:
        assert probe is None and readout is None
        after = 0.0

    core.learn({"obs.signal": target})
    expected = after if adopts else 0.0
    assert node.bias == 0.0 and node.emission_bias == expected
    assert node.state == raw  # settling credit does not rewrite the lived emission
    _tick(core, 0.0, adapt=False)
    assert node.state == raw + expected


# A sensory pulse enters the program cell; the next observation is read
# at its neighbor. Keeping the ports distinct makes the wire necessary.
_PULSE = next(f"pulse.{i}" for i in range(32) if contact.touches("00", f"pulse.{i}"))
_NEXT = next(f"next.{i}" for i in range(32) if contact.touches("01", f"next.{i}"))
_RESULT = next(f"outcome.{i}" for i in range(32) if contact.touches("00", f"outcome.{i}"))


def _core(*, connected=True, learning_rate=0.04):
    core = SeedCore(CoreConfig(seed=7, initial_nodes=3, initial_edges=0,
                               state_decay=0.0, learning_rate=learning_rate),
                    prediction_channels=(_PULSE, _NEXT))
    for node in core.nodes:
        node.bias = 0.0
    core.nodes[0].program = [
        ["input", 0, "bias"], ["input", 1, _PULSE], ["mul", 0, 0, 1],
        ["emit", "state", 0], ["halt"],
    ]
    if connected:
        core.edges.append(Edge(0, 1, 1.0, uid=core._alloc_uid()))
    for channel in core.prediction_channels:
        core.input_weights[channel] = [0.0, 0.0, 0.0]
    core.prediction_weights[_PULSE] = [0.0, 0.0, 0.0]
    core.prediction_weights[_NEXT] = [0.0, 1.0, 0.0]
    return core


def _tick(core, x, **kwargs):
    return core.tick({"obs.signal": x}, forced_actions={"act.motor": 0.0}, **kwargs)


def _recurrent_tick(core, x, **kwargs):
    return core.tick({_PULSE: x, _NEXT: 0.0}, forced_actions={"act.motor": 0.0}, **kwargs)


def _following(target=0.0):
    return {_PULSE: 0.0, _NEXT: target}


def _restore(core):
    encoded = json.dumps(core.state_dict(), default=_json_default, allow_nan=False)
    return SeedCore.from_state_dict(json.loads(encoded, object_hook=_json_hook))


@pytest.mark.parametrize("connected,helps", [(True, True), (True, False), (False, True)])
def test_live_cross_step_credit_matches_known_recurrent_path_and_survives_reload(connected, helps):
    core = _core(connected=connected)
    assert core._contact_indices(_PULSE) == (0,)
    assert core._contact_indices(_NEXT) == (1,)
    _recurrent_tick(core, 1.0)
    assert core.capture_context()["program_readout"] is None  # no same-step path
    assert core.default_nodes == [False, True, True]
    core.learn(_following())
    after = core._program_probe["after"]
    assert after > 0.0 and core.nodes[0].bias == 0.0  # seed 7's first probe is positive
    restored = _restore(core)
    no_probe = _restore(core)
    no_probe._program_probe = None

    target = 1.0 if helps else -1.0
    for arm in (core, restored, no_probe):
        _recurrent_tick(arm, 0.0)
        readout = arm.capture_context()["program_readout"]
        if arm is not no_probe and connected:
            assert readout["logits"] == {_NEXT: [0.0, math.tanh(after)]}
        else:
            assert readout is None
        if arm is restored:  # also restore a tick pending its true feedback
            issued = json.loads(json.dumps(arm.capture_context()["local_readout"]))
            arm = _restore(arm)
            restored = arm
            assert arm.capture_context()["local_readout"] == issued
            assert arm.capture_context()["program_readout"] == readout
        arm.learn(_following(target))

    expected = after if connected and helps else 0.0
    assert core.nodes[0].bias == restored.nodes[0].bias == expected
    assert no_probe.nodes[0].bias == 0.0
    assert core.last_parameter_credit == restored.last_parameter_credit == no_probe.last_parameter_credit
    assert [n.bias for n in core.nodes[1:]] == [n.bias for n in no_probe.nodes[1:]]
    assert [e.weight for e in core.edges] == [e.weight for e in no_probe.edges]


def test_delayed_real_result_uses_captured_logits_once_and_freeze_cannot_settle():
    core = _core(connected=False)
    core.add_result_channel(_RESULT)
    assert core._contact_indices(_RESULT) == (0,)
    core.prediction_weights[_RESULT] = [1.0, 0.0, 0.0]
    _recurrent_tick(core, 1.0)
    context = json.loads(json.dumps(core.capture_context()))
    after = core._program_probe["after"]
    assert after > 0.0
    assert context["program_readout"]["logits"] == {_RESULT: [0.0, after]}
    target = {_RESULT: 1.0}
    core.learn(_following(), update=False)
    frozen = _restore(core)

    _recurrent_tick(core, 0.0)
    assert core.capture_context()["program_readout"] is None
    core.learn(_following())
    core.learn_result(context, target)
    assert core.nodes[0].bias == after and core._program_probe is None
    core.learn_result(context, target)
    assert core.nodes[0].bias == after

    _recurrent_tick(frozen, 0.0, adapt=False)
    frozen.learn(_following(), update=False)
    assert frozen._program_probe is None and frozen.nodes[0].bias == 0.0

    zero_rate = _core(learning_rate=0.0)
    _recurrent_tick(zero_rate, 1.0)
    zero_rate.learn(_following(1.0))
    assert zero_rate._program_probe is None and zero_rate.nodes[0].bias == 0.0
