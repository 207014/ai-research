import copy
import math

import pytest

from seed import contact
from seed.core import CoreConfig, SeedCore


def _port(path, prefix):
    return next(key for i in range(256) if contact.touches(path, key := f"{prefix}.{i}"))


def _rewrite(core, **operation):
    undo = []
    core.rewrite_candidate(core.propose_rewrite([operation]), in_place=True, undo=undo)
    return undo[0]


def test_independent_actuator_receives_only_its_executed_joint_consequence(monkeypatch):
    axis, gate, result = _port("0", "push"), _port("0", "open"), _port("1", "level")
    marker = _port("1", "present")
    core = SeedCore(CoreConfig(initial_nodes=2, initial_edges=0),
                    prediction_channels=(result, marker), action_channels=(axis, gate))
    core.action_returns = {axis: {result: gate}, gate: {result: None}}
    core.bind_result_presence({result: marker})
    limits = {ch: (-1., 1.) for ch in (axis, gate)}
    cell = core.nodes[0]
    cell.program = [["const", 0, -1], ["emit", "action." + axis, 0], ["halt"]]

    def beat(value, opening, outcome, *, present=1., draw=0., adapt=True):
        for n in core.nodes:
            n.phase = .99
        monkeypatch.setattr(core, "_action_samples", lambda *a, **k: {
            "sample.unit": 1., f"draw.{axis}": draw, f"sample.{axis}": value,
            f"draw.{gate}": 0., f"sample.{gate}": opening})
        inputs = {marker: -1., result: 0.}
        _, actions = core.tick(inputs, result_channels=(result,), targets={result: 1.},
                               action_limits=limits, action_values=limits, adapt=adapt, traces=adapt)
        next_obs = {result: outcome, marker: present}
        core.observe_choice_feedback(actions, next_obs)
        core.observe_choice_feedback(actions, next_obs)  # settling twice cannot learn twice
        core.learn(next_obs, update=False)
        return actions[axis]

    beat(1., -1., 0.)
    beat(1., 1., 0., present=-1.)
    assert axis not in cell.return_models
    for code in (-1., 1.):
        beat(code, 1., -1.)
    # Both joint outcomes equal: the cell keeps its own program even after a miss.
    assert beat(1., 1., -1., draw=1.) == -1.
    beat(1., 1., 1.)
    assert len(core.last_selection["return_samples"]) == 2
    assert cell.return_models[axis][result]["1.0"][:2] != [-1., 0.]
    assert 0 < core._socket_rate(axis, limits) < core.config.exploration
    assert all(not k.startswith("port.") or contact.touches(cell.contact_path, k[5:])
               for k in cell.return_models[axis][result]["1.0"][3])
    assert not core.nodes[1].return_models
    assert beat(-1., 1., -1., draw=1., adapt=False) == 1.
    assert core.last_selection["return_changes"][axis] == [cell.uid, -1., 1., "program"]
    assert "return_samples" not in core.last_selection
    restored = SeedCore.from_state_dict(core.state_dict())
    shadow = restored._clone_for_eval()
    assert shadow.nodes[0].return_models == cell.return_models
    shadow.nodes[0].return_models.clear()
    assert restored.nodes[0].return_models == cell.return_models


def test_contact_error_is_the_receiving_cells_own_unexpected_input():
    port = _port("0", "obs")
    core = SeedCore(CoreConfig(initial_nodes=2, initial_edges=0), prediction_channels=(port,))
    prediction, _ = core.tick({port: 0.0}, forced_actions={"act.motor": 0.0})
    core.learn({port: -1.0})
    sites = core.growth_state["lifetime"]
    a, b = (sites[str(n.uid)] for n in core.nodes)
    assert a["contact_error"] == pytest.approx(.05 * abs(-1.0 - prediction[port]))
    assert b["contact_error"] == 0.0


def test_new_body_sense_preserves_the_eligibility_of_existing_senses():
    core = SeedCore(CoreConfig(initial_nodes=1, initial_edges=0), prediction_channels=("old",))
    core.nodes[0].phase = .99  # controlled arrival at the old sense
    core.state_step({"old": 1.0})
    core.bind_channels(("old", "new"), core.action_channels)
    core.state_step({"old": 0.0, "new": 0.0})
    assert core.input_eligibility["old"][0][0] != 0.0
    assert core.input_eligibility["new"][0][0] == 0.0


def test_nerve_prediction_is_issued_before_arrival_and_bound_to_the_line():
    port = _port("0", "obs")
    core = SeedCore(CoreConfig(initial_nodes=2, initial_edges=0), prediction_channels=(port,))
    _rewrite(core, op="connect", source=0, target=1, weight=1.0)
    sender, receiver = core.nodes
    sender.phase = receiver.phase = .99
    core.input_weights[port][0] = 1.0

    def beat():
        prediction, _ = core.tick({port: 1.0}, forced_actions={"act.motor": 0.0})
        core.learn({port: prediction[port]})
        return core.growth_state["lifetime"][str(receiver.uid)]

    site = beat()
    assert site["growth_contact"]["nerve_miss"] is None
    published = site["growth_contact"]["nerve_forecast"][-1]
    core = SeedCore.from_state_dict(core.state_dict())
    site = beat()
    assert site["growth_contact"]["nerve_miss"] == pytest.approx(math.tanh(sender.state) - published)
    assert site["contact_error"] > 0 and site["nerve_readout"] != [0.0, 0.0]
    assert site["credit"] == 0.0  # internal agreement alone earned no external consequence
    _rewrite(core, op="disconnect", source=0, target=1)
    _rewrite(core, op="connect", source=0, target=1, weight=1.0)
    assert beat()["growth_contact"]["nerve_miss"] is None


def test_local_program_search_can_read_nerve_prediction_at_a_receiver():
    core = SeedCore(CoreConfig(initial_nodes=2, initial_edges=0))
    _rewrite(core, op="connect", source=0, target=1, weight=1.0)

    def reads_prediction(n):
        return any(ins[0] == "input" and ins[2] == "neighbor.prediction"
                   for rank in range(64) for ins in core._grow_program(rank, n.uid))

    assert reads_prediction(core.nodes[1])
    assert not reads_prediction(core.nodes[0])


def test_receiver_program_uses_its_own_prior_nerve_prediction():
    port = _port("1", "obs")
    core = SeedCore(CoreConfig(initial_nodes=2, initial_edges=0, state_decay=0.0),
                    prediction_channels=(port,))
    _rewrite(core, op="connect", source=0, target=1, weight=1.0)
    for cell in core.nodes:
        cell.phase = .99
    core.nodes[0].bias = 1.0
    core.nodes[1].program = [["input", 0, "neighbor.prediction"],
                              ["emit", "state", 0], ["halt"]]
    core.state_step({port: 0.0}, traces=False)
    core.state_step({port: 0.0}, traces=False)
    core.state_step({port: 0.0}, traces=False)
    receiver = core.nodes[1]
    assert receiver.machine_inputs["neighbor.prediction"] != 0.0
    assert receiver.state == pytest.approx(receiver.machine_inputs["neighbor.prediction"])


def _nerve_reader():
    port = _port("1", "obs")
    core = SeedCore(CoreConfig(initial_nodes=2, initial_edges=0, state_decay=0.0),
                    prediction_channels=(port,))
    wire = _rewrite(core, op="connect", source=0, target=1, weight=1.0)
    for cell in core.nodes:
        cell.phase = .99
    core.nodes[0].bias = 1.0
    core.nodes[1].program = [["input", 0, "neighbor.prediction"],
                             ["emit", "state", 0], ["halt"]]
    core.prediction_weights[port][1] = 1.0
    for _ in range(3):
        core.state_step({port: 0.0}, traces=False)
    core._state_stepped = False
    return core, port, wire


def test_frozen_nerve_uses_copied_model_and_advances_with_shared_growth_ledger():
    core, port, _ = _nerve_reader()
    live = core.nodes[1]
    clone = core._clone_for_eval()
    fork = core._clone_for_eval()
    fork.growth_state = core.growth_state
    before = copy.deepcopy(core.growth_state)
    pending = copy.deepcopy(live.nerve_forecast)
    model = live.nerve_readout[:]
    for _ in range(2):
        for branch in (clone, fork):
            branch.state_step({port: 0.0}, traces=False, adapt=False)
            reader = branch.nodes[1]
            assert reader.state == pytest.approx(reader.machine_inputs["neighbor.prediction"])
            assert reader.state != 0.0
            assert reader.nerve_readout == model
            assert reader.nerve_forecast[0] == reader.last_wake + 1
        assert clone.nodes[1].nerve_forecast == fork.nodes[1].nerve_forecast
    assert core.growth_state == before
    assert live.nerve_forecast == pending


def test_historical_nerve_replay_reads_pre_step_model_and_undo_owns_its_wires():
    core, port, wire = _nerve_reader()
    obs, actions = {port: 0.0}, {"act.motor": 0.0}
    prior = copy.deepcopy(core.nodes[1].nerve_forecast)
    predicted, _ = core.tick(obs, forced_actions=actions)
    core.learn(obs)
    exp = core.growth_state["exp_buffer"][-1]
    for _ in range(3):
        core.tick(obs, forced_actions=actions)
        core.learn(obs)
    current, baseline = core._counterfactual_clones([wire])
    core._exp_eval(current, exp)
    # Re-evaluate with current weights, using the old pre-arrival nerve signal.
    assert current.nodes[1].machine_inputs.get("neighbor.prediction") == pytest.approx(prior[3])
    core._exp_eval(baseline, exp)
    assert "neighbor.prediction" not in baseline.nodes[1].machine_inputs
    assert baseline.nodes[1].nerve_forecast is None


def test_piece_with_missing_nerve_input_does_not_revert_or_keep_a_stale_frame():
    core, port, _ = _nerve_reader()
    reader = core.nodes[1]
    code = [["const", 0, 1], ["input", 1, "neighbor.prediction"],
            ["div", 0, 0, 1], ["emit", "state", 0], ["halt"]]
    reader.program, reader.machine_state = code, None
    _rewrite(core, op="disconnect", source=0, target=1)
    core.state_step({port: 0.0}, traces=False, fuel=2)
    core.state_step({port: 0.0}, traces=False)
    assert core.nodes[1].program == code
    assert not core.nodes[1].machine_state or core.nodes[1].machine_state["halted"]
    _rewrite(core, op="connect", source=0, target=1, weight=1.0)
    core.state_step({port: 0.0}, traces=False)
    core.state_step({port: 0.0}, traces=False)
    assert core.nodes[1].machine_inputs["neighbor.prediction"] != 0.0
    assert core.nodes[1].program == code


def test_split_inherits_local_nerve_model_not_pending_miss_or_shared_parameters():
    port = _port("0", "obs")
    core = SeedCore(CoreConfig(initial_nodes=2, initial_edges=0, state_decay=0.0),
                    prediction_channels=(port,))
    _rewrite(core, op="connect", source=0, target=1, weight=1.0)
    for cell in core.nodes:
        cell.phase = .99
    core.nodes[0].bias = 1.0
    for _ in range(2):
        core.state_step({port: 0.0}, traces=False)
    mother = core.nodes[1]
    site = core.growth_state["lifetime"][str(mother.uid)]
    inherited = site["nerve_readout"].copy()
    assert site["growth_contact"]["nerve_miss"] != 0.0
    birth = _rewrite(core, op="add_node", parent=1)
    assert mother.uid not in {n.uid for n in core.nodes}
    assert [n.uid for n in core.nodes[1:]] == birth["daughter_uids"]
    lifetime = core.growth_state["lifetime"]
    for n in core.nodes[1:]:
        child = lifetime[str(n.uid)]
        assert child["nerve_readout"] == inherited
        assert "growth_contact" not in child
    assert lifetime[str(core.nodes[1].uid)]["nerve_readout"] is not lifetime[str(core.nodes[2].uid)]["nerve_readout"]


def test_real_port_error_reaches_an_upstream_participant_without_a_port():
    port = _port("0", "obs")
    core = SeedCore(CoreConfig(initial_nodes=2, initial_edges=0), prediction_channels=(port,))
    _rewrite(core, op="connect", source=1, target=0, weight=.8)
    core.prediction_weights[port][0] = .9
    for _ in range(2):
        core.tick({port: 0.0}, forced_actions={"act.motor": 0.0})
        core.learn({port: 1.0})
    sender = core.growth_state["lifetime"][str(core.nodes[1].uid)]
    assert sender["contact_error"] == 0.0  # no sensory port or incoming wire
    assert sender["recent_credit"] > 0.0  # upstream influence, not a broadcast


def test_split_and_reclaim_move_only_the_effective_port_shares():
    output, action = _port("1", "obs"), _port("0", "act")
    core = SeedCore(CoreConfig(initial_nodes=1, initial_edges=0),
                    prediction_channels=(output,), action_channels=(action,))
    mother = core.nodes[0].uid
    core.prediction_weights[output][0] = 0.6
    core.conditional_effects[output][action][0] = -0.4

    birth = _rewrite(core, op="add_node", parent=0)
    left, right = core.nodes
    assert {left.uid, right.uid, mother} == {mother, *birth["daughter_uids"]}
    assert left.uid != right.uid and mother not in (left.uid, right.uid)
    assert [(n.parent_uid, n.contact_path) for n in core.nodes] == [(mother, "0"), (mother, "1")]
    assert core.prediction_weights[output][1] == 0.6
    assert core.conditional_effects[output][action][0] == -0.4
    core.prediction_weights[output][:] = [-0.7, 0.73]
    core.conditional_effects[output][action][:] = [-0.44, 0.8]

    assert core._apply_undo(birth) is True
    assert [n.uid for n in core.nodes] == [left.uid]
    assert core.nodes[0].contact_path == ""
    assert core.prediction_weights[output] == [0.73]
    assert core.conditional_effects[output][action] == [-0.44]
    assert core._apply_undo(birth) is False


def test_empty_sibling_and_probation_are_local():
    core = SeedCore(CoreConfig(initial_nodes=2, initial_edges=0))
    removed = _rewrite(core, op="delete_node", node=1)
    core.growth_state["probation"] = [{"position": ["delete_node", removed["uid"]], "undo": [removed]}]
    reserved = core.rewrite_candidate(core.propose_rewrite({"op": "add_node", "parent": 0}))
    assert [n.contact_path for n in reserved.nodes] == ["00", "01"]
    core.growth_state["probation"] = []
    birth = _rewrite(core, op="add_node", parent=0)
    assert birth["parent_contact_path"] == "0"
    assert birth["daughter_contact_paths"] == ["0", "1"]
    core.growth_state["probation"] = [{"position": ["add_node", birth["parent_uid"]], "undo": [birth]}]
    with pytest.raises(ValueError, match="overlapping_trial"):
        _rewrite(core, op="delete_node", node=0)
    assert core._apply_undo(birth) is True
    assert [n.contact_path for n in core.nodes] == ["0"]


def test_budding_fills_only_touching_empty_surface_and_identity_tracks_both_daughters():
    core = SeedCore(CoreConfig(initial_nodes=3, initial_edges=0))
    _rewrite(core, op="delete_node", node=1)  # 01 is empty, but 00 still occupies part of 0
    birth = _rewrite(core, op="add_node", parent=1)
    assert birth["parent_contact_path"] == "1"
    assert birth["daughter_contact_paths"] == ["1", "01"]
    assert [n.contact_path for n in core.nodes] == ["00", "1", "01"]
    identity = core._delayed_piece_identity([birth])
    synthetic = [{"kind": "add_node", "new_uid": birth["new_uid"]}]
    assert identity == core._delayed_piece_identity(synthetic)
    core.nodes[1].program = [["halt"]]
    assert identity != core._delayed_piece_identity(synthetic)


def test_legacy_b_migration_is_a_new_evidence_boundary_not_a_new_history():
    core = SeedCore(CoreConfig(initial_nodes=2, initial_edges=0))
    legacy = core.state_dict()
    parent, child = legacy["nodes"]
    for node in (parent, child):
        del node["contact_path"]
        del node["parent_uid"]
    legacy["step_index"] = 640
    output, = core.prediction_channels
    action, = core.action_channels
    birth = {"kind": "add_node", "parent_uid": parent["uid"], "new_uid": child["uid"],
             "prediction": {output: 0.8}, "conditional": {output: {action: 0.0}}, "outgoing": []}
    legacy["prediction_weights"][output] = [0.4, 0.4]
    legacy["bias_eligibility"] = [[1.0, 2.0], [3.0, 4.0]]
    legacy["growth_state"].update(choice_log=[{"step": 638}], exp_buffer=[{"step": 639}],
                                  val_buffer=[{}], probation=[{"undo": [birth], "birth_step": 632,
                                                               "until_step": 696, "credit": 1.0}])
    original = copy.deepcopy(legacy)
    loaded = SeedCore.from_state_dict(legacy)
    assert legacy == original
    assert [n.contact_path for n in loaded.nodes] == ["0", "1"]
    assert [n.contact_path for n in loaded._clone_for_eval().nodes] == ["0", "1"]
    assert loaded.step_index == 640 and loaded.prediction_weights == original["prediction_weights"]
    assert loaded._bias_elig is None and loaded.growth_state["contact_evidence_after_step"] == 640
    assert not {"choice_log", "exp_buffer", "val_buffer"} & loaded.growth_state.keys()
    (trial,) = loaded.growth_state["probation"]
    assert trial["undo"] == [birth] and trial["birth_step"] == 632 and trial["until_step"] == 696
    assert loaded._apply_undo(birth) is True
    assert [(n.uid, n.contact_path) for n in loaded.nodes] == [(parent["uid"], "")]
    assert loaded.prediction_weights[output] == [0.8]

    legacy["nodes"][0]["machine_state"] = {"halted": False}
    with pytest.raises(ValueError, match="unfinished cell VM frame"):
        SeedCore.from_state_dict(legacy)


def test_local_rewrite_covers_both_ends_and_every_strength_of_a_contact():
    core = SeedCore(CoreConfig(initial_nodes=4, initial_edges=0))
    actor = 1
    allowed = {(1, 1), (1, 0), (0, 1), (1, 2), (2, 1)}
    strengths = {pair: set() for pair in allowed}
    for rank in range(len(allowed) * 49):
        op, = core._structured_rewrite(11 * rank + 4, actor).operations
        strengths[op['source'], op['target']].add(op['weight'])
    assert all(values == {i / 8 for i in range(-24, 25)} for values in strengths.values())


def test_native_program_can_emit_only_at_a_contacted_motor_and_remain_sensory_only():
    motors = [_port(path, 'motor') for path in ('0', '1')]
    core = SeedCore(CoreConfig(initial_nodes=2, initial_edges=0), action_channels=motors)
    for cell, motor in zip(core.nodes, motors):
        emissions = {tuple(ins[1] for ins in core._grow_program(rank, cell.uid) if ins[0] == 'emit')
                     for rank in range(30)}
        assert emissions == {('state',), ('state', 'action.' + motor)}


def test_local_parameter_pool_visits_its_contacted_ports_before_repeating():
    ports = [f'obs.{i}' for i in range(24)]
    core = SeedCore(CoreConfig(initial_nodes=2, initial_edges=0), prediction_channels=ports)
    cell = core.nodes[0]
    reachable = {p for p in ports if contact.touches(cell.contact_path, p)}
    proposed = [core._structured_rewrite(rank * 11, 0).operations[0]['key'] for rank in range(len(reachable))]
    assert set(proposed) == reachable


def test_shared_endpoint_permits_independent_trials_but_reserves_the_same_wire():
    core = SeedCore(CoreConfig(initial_nodes=3, initial_edges=0))
    undo = _rewrite(core, op='connect', source=0, target=1, weight=.2)
    u, v, w = [n.uid for n in core.nodes]
    core.growth_state['probation'] = [{'position': ['connect', u, v], 'undo': [undo]}]
    assert core._trial_overlap([('disconnect', u, v)])
    assert core._trial_overlap([('parameter', 'edges', undo['new_uid'], 'weight')])
    assert core._trial_overlap([('delete_node', v)])
    assert not core._trial_overlap([('connect', v, w)])
    _rewrite(core, op='connect', source=1, target=2, weight=-.4)
    core._apply_undo(undo)
    assert [(e.source, e.target, e.weight) for e in core.edges] == [(1, 2, -.4)]


def test_a_cell_can_fill_a_non_sibling_surface_gap_without_crossing_live_or_reserved_tissue():
    assert contact.daughter_paths('01', ['00', '01']) == ['01', '10']
    assert contact.daughter_paths('01', ['00', '01', '101']) == ['01', '100']
    assert contact.daughter_paths('01', ['00', '01', '100']) == ['010', '011']


def test_sleep_preserves_state_and_eligibility_and_resume_repeats_the_local_schedule():
    core = SeedCore(CoreConfig(initial_nodes=2, initial_edges=0))
    a, b = core.nodes
    a.phase, b.phase = 0.0, .99
    a.state = .3
    core.bias_eligibility = [[.4, 0.0], [0.0, .5]]
    core.state_step({}, traces=True)
    assert (a.state, a.last_wake, b.last_wake) == (.3, -1, 0)
    assert core.bias_eligibility[0][0] == .4
    saved = SeedCore.from_state_dict(core.state_dict())
    for body in (core, saved):
        body.state_step({}, traces=True)
    assert saved.state_dict() == core.state_dict()
    assert a.last_wake == 1


@pytest.mark.parametrize("exploration", [0.0, 1.0])
def test_motor_program_and_local_exploration_each_ignore_remote_goals(exploration):
    port, motor = _port("0", "sense"), _port("1", "motor")
    core = SeedCore(CoreConfig(initial_nodes=2, initial_edges=0, exploration=exploration),
                    prediction_channels=(port,), action_channels=(motor,))
    node = core.nodes[1]
    node.phase = .99
    node.program = [["const", 0, -.5], ["emit", "action." + motor, 0], ["halt"]]
    sampled = core._action_samples({motor: (-1., 1.)})[f"sample.{motor}"]
    _, action = core.tick({port: 1.0}, result_channels=(port,), targets={port: 1.0})
    assert action[motor] == (sampled if exploration else -.5)
    assert core.last_selection["channel_origins"][motor] == ("birth_sample" if exploration else "program")


def test_real_readout_error_can_credit_the_last_active_state_during_sleep():
    core = SeedCore(CoreConfig(initial_nodes=1, initial_edges=0))
    cell = core.nodes[0]
    port, = core.prediction_channels
    core.prediction_weights[port][0] = .5
    cell.phase = .99
    core.tick({port: .25}, forced_actions={"act.motor": 0.0})
    core.learn({port: .25})
    cell.phase = 0.0
    previous_bias, previous_state = cell.bias, cell.state
    core.tick({port: .25}, forced_actions={"act.motor": 0.0})
    assert cell.last_wake == 0 and cell.state == previous_state
    core.learn({port: 1.0})
    assert cell.bias > previous_bias
