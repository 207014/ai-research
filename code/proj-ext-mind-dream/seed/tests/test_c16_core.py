"""C16 seed-law checks on synthetic, isolated cores only."""

import json
import math

import pytest

from seed import contact, persist
from seed.core import CoreConfig, GROWTH_CATEGORIES, GROWTH_INTERVAL, SeedCore
from seed.seat import SeatRegistry


OBS = {"sense": 0.0}
ACT = {"act": 0.0}


def _core(*, exploration=0.0, nodes=3):
    core = SeedCore(CoreConfig(initial_nodes=nodes, initial_edges=0,
                               exploration=exploration, state_decay=0.0),
                    prediction_channels=("sense",), action_channels=("act",))
    core.add_result_channel("outcome")
    return core


def _roundtrip(core):
    blob = json.dumps(core.state_dict(), default=persist._json_default)
    return SeedCore.from_state_dict(json.loads(blob, object_hook=persist._json_hook))


def test_goal_channel_and_desired_value_both_reverse_action_choice():
    core = _core()
    core.add_result_channel("other")
    motor, = core._contact_indices("act")
    core.nodes[motor].bias = 0.0
    for ch, direction in (("outcome", 1.0), ("other", -1.0)):
        core.prediction_weights[ch] = [0.0] * core.node_count
        core.conditional_effects[ch]["act"][motor] = direction
    for channel, target, expected in (("outcome", 1.0, 1.0), ("outcome", -1.0, -1.0),
                                      ("other", 1.0, -1.0), ("outcome", 0.0, 0.0)):
        _, action = core.tick(OBS, result_channels=(channel,), targets={channel: target},
                              action_values={"act": (-1.0, 0.0, 1.0)})
        assert action == {"act": expected}
        core.learn(OBS, update=False)


@pytest.mark.parametrize("exploration,origin", [(0.0, "program"), (1.0, "birth_sample")])
def test_node_program_can_act_without_removing_goal_exploration(exploration, origin):
    core = _core(exploration=exploration, nodes=1)
    core.nodes[0].program = [["const", 0, 0], ["emit", "action.act", 0], ["halt"]]
    values = {"act": (-1.0, 0.0, 1.0)}
    seen = set()
    for _ in range(18):
        sampled = core._action_samples({"act": (-1.0, 1.0)}, values)["sample.act"]
        _, action = core.tick(OBS, result_channels=("outcome",), targets={"outcome": 1.0},
                              action_values=values)
        if core.nodes[0].last_wake != core.neural_clock - 1:
            assert core.last_selection["channel_origins"]["act"] == "birth_neutral" and action["act"] == 0.0
            core.learn(OBS, update=False)
            continue
        assert core.last_selection["channel_origins"]["act"] == origin
        if exploration:
            assert action["act"] == sampled
        seen.add(action["act"])
        core.learn(OBS, update=False)
    assert seen == (set(values["act"]) if exploration else {0.0})


def test_forced_and_no_goal_tick_remain_available():
    core = _core()
    _, action = core.tick(OBS, result_channels=("outcome",))
    assert action == ACT
    core.learn(OBS, update=False)
    _, action = core.tick(OBS, forced_actions={"act": -1.0},
                          result_channels=("outcome",), targets={"outcome": 1.0})
    assert action == {"act": -1.0}


@pytest.mark.parametrize("on_probation", [False, True])
def test_frozen_tick_falls_back_on_invalid_vm_without_apoptosis(on_probation):
    core = _core(nodes=1)
    node = core.nodes[0]
    node.bias = 0.4
    program = [["div", 0, 0, 0], ["halt"]]
    node.program = program
    trials = [{"positions": [["program", node.uid]], "until_step": 0}] if on_probation else []
    core.growth_state["probation"] = trials
    before = core.state_dict()["growth_state"]
    for _ in range(2):
        core.tick(OBS, forced_actions=ACT, traces=False, adapt=False)
        assert node.state == pytest.approx(math.tanh(0.4))
        assert node.program == program and node.machine_state is None
        core.learn(OBS, update=False)
    assert core.state_dict()["growth_state"] == before


def _neutral_connection():
    core = _core(exploration=0.7)
    for node in core.nodes:
        node.bias = 0.0
    core.nodes[1].bias = math.atanh(0.8)
    reader, = core._contact_indices("outcome")
    core.prediction_weights["outcome"][reader] = 1.0
    owner = core.nodes[reader].uid
    # At the reader's first opportunity, the seeded draw picks its neutral
    # incoming wire over a split. Both candidates come from its local ordinal.
    core.growth_state["lifetime"] = {str(owner): {"ordinal": 4, "credit": 0.0}}
    core.step_index = (reader + 1) * GROWTH_INTERVAL - 1
    core.tick(OBS, forced_actions=ACT)
    core.learn(OBS, update=False)
    core.growth_state["exp_buffer"] = [{"inputs": OBS, "actions": ACT, "targets": {"outcome": 0.0}}]
    core.develop()
    probation, = core.growth_state["probation"]
    assert probation["initiator_uid"] == owner
    assert probation["ops"] == ({"op": "connect", "source": 1, "target": reader, "weight": 0.0},)
    core.step_index = probation["until_step"]
    core._settle_probation()
    assert core.growth_state["probation"] == []
    trial, = core.growth_state["delayed_credit"]
    assert trial["undo"][0]["new_uid"] == core.edges[0].uid
    assert trial["trial_id"] and trial["identity"][1] == core.edges[0].uid
    return core, trial


@pytest.mark.parametrize("target,expected_sign", [(1.0, 1), (-1.0, -1), (0.0, 0)])
def test_delayed_prediction_return_is_signed_and_once_without_probation(target, expected_sign):
    core, trial = _neutral_connection()
    # Index drift does not disturb the UID-addressed edge. Seed the weight
    # that local learning would leave on that same edge.
    core.rewrite_candidate(core.propose_rewrite([{"op": "delete_node", "node": 0}]), in_place=True)
    core.edges[0].weight = 1.0 if expected_sign else 0.0
    core.growth_state["val_buffer"] = [{"inputs": OBS, "actions": ACT, "targets": {"outcome": target}}]
    core.step_index = trial["until_step"] - 1
    core = _roundtrip(core)
    idx = GROWTH_CATEGORIES.index("connect")
    policy = core._growth_policy(trial["policy_draw"]["owner_uid"])
    # Earlier gradient updates are individually clipped, not the total h.
    h_before = policy["h"][idx] = 2 * core.config.credit_clip
    core.tick(OBS, forced_actions=ACT)
    core.learn(OBS, update=False)
    assert len(core.growth_state["delayed_credit"]) == 1
    core.tick(OBS, forced_actions=ACT)
    core.learn(OBS, update=False)
    state = core.growth_state
    result = expected_sign * math.tanh(math.tanh(0.8))
    assert state["delayed_credit"] == []
    assert state["families"]["connect"]["delta"] == pytest.approx(result)
    # The birth draw had two equally likely families, mixed with exploration.
    gradient = (1.0 - core.config.exploration) / 2
    assert policy["h"][idx] == pytest.approx(h_before + core.config.learning_rate * result * gradient)
    assert policy["revision"] == (1 if expected_sign else 0)
    receipt = state["recent"][-1]
    assert receipt["prediction_advantage"] == pytest.approx(result)
    assert receipt["score_kind"] == "prediction_fixed_actions"
    assert receipt["status"] == "APPLIED"
    core = _roundtrip(core)
    core.tick(OBS, forced_actions=ACT)
    assert core.growth_state["families"]["connect"]["delta"] == state["families"]["connect"]["delta"]
    assert core.growth_state["recent"] == state["recent"]


@pytest.mark.parametrize("reason", ["piece_changed", "channels_changed", "no_comparable_experience"])
def test_delayed_return_is_unknown_when_not_comparable(reason):
    core, trial = _neutral_connection()
    if reason == "piece_changed":
        for op in ({"op": "disconnect", "source": 1, "target": 2},
                   {"op": "connect", "source": 1, "target": 2, "weight": 1.0}):
            core.rewrite_candidate(core.propose_rewrite([op]), in_place=True)
        assert core.edges[0].uid != trial["identity"][1]
    if reason == "channels_changed":
        core.add_result_channel("other")
    core.step_index = trial["until_step"]
    policy = core._growth_policy(trial["policy_draw"]["owner_uid"])
    h_before = list(policy["h"])
    core.tick(OBS, forced_actions=ACT)
    assert core.growth_state["delayed_credit"] == []
    receipt = core.growth_state["recent"][-1]
    assert receipt["status"] == "UNKNOWN"
    assert receipt["unknown_reason"] == reason
    assert receipt["prediction_advantage"] is None
    assert policy["h"] == h_before


def test_connect_proposes_effective_self_loop_local_and_nonlocal_in_finite_budget():
    core = SeedCore(CoreConfig(initial_nodes=32, initial_edges=0, state_decay=0.85))
    core.growth_state["seat_registry"] = SeatRegistry(seed=core.config.seed)
    ops = [proposal.operations[0] for proposal in (core.next_rewrite() for _ in range(300))
           if proposal is not None and proposal.operations[0]["op"] == "connect"]
    assert any(op["source"] == op["target"] and core.config.state_decay + op["weight"] > 1.0 for op in ops)
    distances = [(op["source"] - op["target"]) % core.node_count for op in ops if op["weight"] > 0]
    assert any(d in (1, 31) for d in distances)
    assert any(1 < d < 31 for d in distances)
    assert core.edges == []  # generation did not decide what structure to install


def test_context_steps_advance_without_diluting_scored_loss():
    core = _core()
    core.prediction_weights['outcome'] = [0.0] * core.node_count
    core.conditional_effects['outcome']['act'] = [0.0] * core.node_count
    core.prediction_bias['outcome'] = 0.0
    core.observation_effects['outcome']['sense'] = 0.0
    warm = {'inputs': OBS, 'actions': ACT, 'targets': {}}
    scored = dict(warm, targets={'outcome': 1.0})
    err, _, _ = core._exp_eval(core, {'sequence': [warm, warm, scored]})
    assert core.step_index == 3
    assert err == pytest.approx(1.0)


@pytest.mark.parametrize('source', ['action.act', 'observation.sense'])
def test_grid_uses_identical_goal_logits_even_with_dynamic_actions(source):
    core = _core()
    core.rules['prediction'] = [['input', 0, source], ['emit', 'outcome', 0], ['halt']]
    all_outputs = core._prediction_evaluator()
    goals_only = core._prediction_evaluator(goal_channels=('outcome',))
    for value in (1.0, -1.0, 0.0):
        full = all_outputs({'act': value})
        part = goals_only({'act': value})
        assert all(pr == {'outcome': row['outcome']} for pr, row in zip(part, full))


def test_delayed_eval_accepts_scored_suffix_but_not_an_empty_paper():
    core, trial = _neutral_connection()
    warm = {'inputs': OBS, 'actions': ACT, 'targets': {}}
    scored = dict(warm, targets={'outcome': 0.0})
    assert core._delayed_prediction_return(trial, [{'sequence': [warm, scored]}]) == (0.0, None)
    assert core._delayed_prediction_return(trial, [{'sequence': [warm]}]) == (None, 'no_comparable_experience')


def test_action_readout_can_learn_to_reverse_with_a_single_contact():
    core = _core(nodes=1)
    core.nodes[0].bias = 0.0
    core.input_weights["sense"][0] = math.atanh(0.75)
    core.prediction_weights["sense"][0] = 0.0
    limits, values = {"act": (-1.0, 1.0)}, {"act": (-1.0, 1.0)}
    # Learn an affine action response whose zero lies between two sensed states.
    for _ in range(75):
        for sense, action in ((-1, -1), (1, 1), (-1, 1), (1, -1)):
            core.tick({"sense": sense}, forced_actions={"act": action},
                      action_limits=limits, action_values=values)
            context = core.capture_context()
            core.learn({"sense": 0.0}, update=False)
            core.learn_result(context, {"outcome": sense * action})
    for sense in (-1, 1):
        prediction, action = core.tick({"sense": sense}, result_channels=("outcome",),
                                       targets={"outcome": 1.0}, action_limits=limits,
                                       action_values=values)
        assert action == {"act": sense}
        assert prediction["outcome"] > 0.2
        core.learn({"sense": 0.0}, update=False)


@pytest.mark.parametrize("target", [-1.0, 1.0])
def test_bipolar_goal_finds_exact_wide_optimum_without_choice_axis(target):
    actions = ("motor", "balance", "quiet", "program", *(f"extra.{i}" for i in range(4)))
    core = SeedCore(CoreConfig(initial_nodes=1, initial_edges=0, exploration=0.0),
                    prediction_channels=("payoff",), action_channels=actions)
    core.nodes[0].program = [["const", 0, -0.6], ["emit", "action.program", 0], ["halt"]]
    core.prediction_weights["payoff"][0] = 0.0
    core.conditional_effects["payoff"]["motor"][0] = 0.5
    core.conditional_effects["payoff"]["balance"][0] = -0.5
    core.conditional_effects["payoff"]["program"][0] = 0.5
    values = {"motor": (0.5, -0.75), "program": (-0.5, 0.5)}
    before = core._clone_for_eval()
    kwargs = dict(result_channels=("payoff",), targets={"payoff": target}, action_values=values)
    pred, action = core.tick({"payoff": 0.0}, **kwargs, choice_enabled=True, choice_axis="quiet")
    other_pred, other_action = before.tick({"payoff": 0.0}, **kwargs)
    assert (pred, action) == (other_pred, other_action)
    assert action == dict.fromkeys(actions, 0.0) | {
        "motor": 0.5 if target > 0 else -0.75, "balance": -target, "program": 0.5 * target}
    assert core.last_selection["channel_origins"] == dict.fromkeys(actions, "birth_goal") | {
        "program": "birth_goal" if target > 0 else "program"}
    core.learn({"payoff": target})
    before.learn({"payoff": target})
    assert core.last_parameter_credit == before.last_parameter_credit
    assert core.last_parameter_credit["action_offsets", "payoff", "balance"] != 0.0


@pytest.mark.parametrize("output, limits, expected", [
    (0.0, (-1.0, 1.0), 0.0), (0.125, (-1.0, 1.0), 1.0),
    (-0.125, (-1.0, 1.0), -1.0), (0.0, (0.25, 1.0), 0.25),
])
def test_program_zero_uses_in_range_neutral_without_changing_birth_support(output, limits, expected):
    core = _core(nodes=1)
    core.nodes[0].program = [["const", 0, output], ["emit", "action.act", 0], ["halt"]]
    values = {"act": limits}
    _, action = core.tick(OBS, action_limits={"act": limits}, action_values=values)
    assert action == {"act": expected}
    assert core.last_selection["channel_origins"]["act"] == "program"


def test_bipolar_goal_keeps_program_on_a_prediction_tie():
    core = _core(nodes=1)
    core.nodes[0].program = [["const", 0, -1], ["emit", "action.act", 0],
                             ["const", 0, 1], ["emit", "state", 0], ["halt"]]
    core.prediction_weights["sense"][0] = 0.25
    core.conditional_effects["sense"]["act"][0] = 0.0
    core.action_offsets["sense"]["act"] = 1e-20
    _, action = core.tick(OBS, targets={"sense": 1.0}, result_channels=("sense",))
    assert action == {"act": -1.0}
    assert core.last_selection["channel_origins"] == {"act": "program"}


@pytest.mark.parametrize("wide", [False, True])
def test_multi_goal_compares_joint_actions_and_keeps_irrelevant_emission(wide):
    channels = ("a", "b", "quiet", *(f"extra.{i}" for i in range(5 if wide else 0)))
    core = SeedCore(CoreConfig(initial_nodes=1, initial_edges=0, exploration=0.0),
                    prediction_channels=("x", "y"), action_channels=channels)
    core.program_actions = dict(a=-1.0, b=-1.0, quiet=0.3)
    core.prediction_weights = dict(x=[0.0], y=[0.0])
    core.conditional_effects = {out: {ch: [0.0] for ch in channels} for out in ("x", "y")}
    core.action_offsets["x"].update(a=1.0, b=-1.0)
    core.action_offsets["y"].update(a=1.0, b=1.0)
    limits = dict.fromkeys(channels, (-1.0, 1.0))
    values = dict.fromkeys(("a", "b"), (-1.0, 1.0))
    actions = core._choose_actions({"x": 0.0, "y": 1.0}, limits, values)
    assert (actions["a"], actions["b"], actions["quiet"]) == (1.0, 1.0, 0.3)
    origins = core.last_selection["channel_origins"]
    assert origins["a"] == origins["b"] == ("birth_wide_goal" if wide else "birth_goal")
    assert origins["quiet"] == "program"


def test_selection_rule_can_improve_a_program_axis_and_owns_only_its_change(monkeypatch):
    core = SeedCore(CoreConfig(initial_nodes=1, initial_edges=0, exploration=0.0),
                    prediction_channels=("payoff",), action_channels=("act", "quiet"))
    core.program_actions = {"act": -0.5, "quiet": 0.5}
    core.prediction_weights["payoff"][0] = 0.0
    for w in core.conditional_effects["payoff"].values():
        w[0] = 0.0
    core.action_offsets["payoff"]["act"] = 1.0
    monkeypatch.setattr(core, "_rule", lambda *args: {"explore.act": 0.3, "explore.quiet": -0.5})
    actions = core._choose_actions({"payoff": math.tanh(0.3)}, dict.fromkeys(core.action_channels, (-1.0, 1.0)))
    assert actions == {"act": 0.3, "quiet": 0.5}
    assert core.last_selection["channel_origins"] == {"act": "selection_rule", "quiet": "program"}


def test_p9_and_fixed_action_replay_share_the_live_affine_readout():
    core = SeedCore(CoreConfig(seed=7, initial_nodes=1, initial_edges=0, exploration=0.0),
                    prediction_channels=("payoff",), action_channels=("motor", "other"))
    core.nodes[0].program = [["const", 0, 0], ["emit", "state", 0],
                             ["const", 0, 1], ["emit", "action.other", 0], ["halt"]]
    core.prediction_weights["payoff"][0] = 0.0
    core.conditional_effects["payoff"] = {"motor": [0.5], "other": [0.8]}
    core.action_offsets["payoff"]["motor"] = -0.25
    before = core._clone_for_eval()
    pred, action = core.tick({"payoff": 0.0}, result_channels=("payoff",),
                             targets={"payoff": 1.0}, choice_enabled=True, choice_axis="motor")
    assert action == {"motor": 1.0, "other": 1.0}
    context = core.capture_context()
    assert context["local_readout"]["heads"]["payoff"][3] == ((0, 1.3),)
    shadow = core._program_probe["shadow"][0]
    assert context["program_readout"]["logits"]["payoff"] == pytest.approx([1.05, 1.05 + 1.3 * shadow])
    assert core._prediction_evaluator(context)(action)[0] == pred
    core.learn({"payoff": 1.0})
    exp = core.growth_state["exp_buffer"][-1]
    _, replay_prediction, _ = core._exp_eval(before, exp)
    assert replay_prediction == pred
    assert core.last_parameter_credit["action_offsets", "payoff", "motor"] > 0
    assert core.last_parameter_credit["action_offsets", "payoff", "other"] > 0
    assert _roundtrip(core).action_offsets == core.action_offsets


def test_action_error_carries_credit_to_the_upstream_sensory_weight():
    sense = next(f"sense.{i}" for i in range(32) if contact.touches("0", f"sense.{i}"))
    motor = next(f"motor.{i}" for i in range(32) if contact.touches("1", f"motor.{i}"))
    core = SeedCore(CoreConfig(initial_nodes=2, initial_edges=0, state_decay=0.0, exploration=0.0),
                    prediction_channels=(sense,), action_channels=(motor,))
    for node in core.nodes:
        node.bias = 0.0
    core.input_weights[sense] = [0.5, 0.0]
    core.prediction_weights[sense] = [0.0, 0.0]
    core.conditional_effects[sense][motor] = [0.0, 0.5]
    core.rewrite_candidate(core.propose_rewrite({"op": "connect", "source": 0, "target": 1,
                                                 "weight": 0.5}), in_place=True)
    pred, _ = core.tick({sense: 1.0}, forced_actions={motor: 0.0})
    core.learn(pred)
    pred, _ = core.tick({sense: 0.0}, forced_actions={motor: 1.0})
    sender, receiver = core.nodes
    activation = receiver.state
    delta = 1.0 - pred[sense]
    step = core.config.learning_rate * delta / (2.0 + (1.0 + activation) ** 2)
    core.learn({sense: 1.0})
    assert core.last_parameter_credit["action_offsets", sense, motor] == pytest.approx(step)
    assert core.last_parameter_credit["conditional_effects", sense, motor, receiver.uid] == pytest.approx(
        step * (1.0 + activation))
    assert core.last_parameter_credit["input_weights", sense, sender.uid] > 0.0
    assert core.last_parameter_credit["input_weights", sense, receiver.uid] == 0.0


def test_legacy_action_coefficients_keep_readout_and_old_scores_end_at_boundary():
    core = _core(nodes=1)
    core.nodes[0].state = -0.75
    core.prediction_weights["sense"][0] = 0.0
    core.conditional_effects["sense"]["act"][0] = 0.6
    core.action_effects["sense"]["act"] = 0.9  # dormant legacy coordinate
    core.growth_state["choice_log"] = [{"readout_law": "contact_local_v1"}]
    core.growth_state["exp_buffer"] = [{"step": 1}]
    state = core.state_dict()
    del state["action_offsets"]
    restored = SeedCore.from_state_dict(state)
    _, logits = restored._prediction_evaluator()({"act": 1.0})
    assert logits["sense"] == pytest.approx(0.15)
    assert restored.conditional_effects == core.conditional_effects
    assert restored.action_effects == core.action_effects
    assert restored._parameters_snapshot()[-1] == [restored.nodes[-1].bias]
    restored.tick(OBS, forced_actions=ACT)
    assert "choice_log" not in restored.growth_state
    assert "exp_buffer" not in restored.growth_state
    assert restored.growth_state["contact_evidence_after_step"] == state["step_index"]
