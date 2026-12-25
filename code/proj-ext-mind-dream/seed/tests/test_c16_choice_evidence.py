"""Isolated mechanism checks: no training, formal snapshots, or test-answer inputs."""

import pytest

from seed import core as core_module
from seed.choice_evidence import ChoiceProbe, compare, settled_row
from seed.core import CoreConfig, READOUT_LAW, SeedCore
from seed.shell import LiveShell
from seed.world import C16WorldOrgan, WorldTrial


def _row(step, executed, outcome, *, current=1.0, base=-1.0, desired=1.0):
    return {"step": step, "axis": "act", "support": [-1.0, 1.0],
            "goal": ["result", desired], "pairs": [[[1], current, base]],
            "source": "birth_sample", "action": executed, "outcome": outcome,
            "propensity": 0.5}


@pytest.mark.parametrize("desired, sign", [(1.0, 1), (-1.0, -1)])
def test_betting_crosses_at_six_and_preserves_goal_direction(desired, sign):
    rows = [_row(i, a, a, desired=desired) for i, a in enumerate([-1, 1] * 3)]
    small = compare(rows, [1], 0, 5)
    assert small["status"] == "UNKNOWN" and small["advantage"] is None
    result = compare(rows, [1], 0, 6)
    assert result["status"] == "APPLIED"
    assert result["advantage"] == 2 * sign
    assert result["e_positive" if sign > 0 else "e_negative"] == pytest.approx(1.9**6)


def test_no_overlap_invalid_source_no_evidence_and_no_effect_differ():
    assert compare([], [1], 0, 6)["reason"] == "no_comparable_randomized_opportunity"
    one_arm = [_row(i, 1, 1) for i in range(6)]
    assert compare(one_arm, [1], 0, 6)["reason"] == "no_realized_overlap"
    assert compare([{**one_arm[0], "propensity": 0.25}], [1], 0, 6)["reason"] == "invalid_randomized_log"
    assert settled_row(one_arm[0], {"channel_origins": {"act": "program"}},
                       {"act": 1}, {"result": 1}) is None
    assert settled_row(one_arm[0], {"channel_origins": {"act": "birth_sample"}},
                       {"act": 1}, {}) is None
    same = compare([_row(0, 1, 1, base=1.0)], [1], 0, 6)
    assert same["status"] == "UNCHANGED" and same["advantage"] == 0


def _code(action):
    return [["const", 0, action], ["emit", "action.world.act", 0], ["halt"]]


@pytest.mark.parametrize("action,until,status", [
    (1, 200, "APPLIED"), (-1, 200, "APPLIED"), (1, 10, "UNKNOWN"),
])
def test_shell_pure_policy_consequence_is_not_prediction_error(monkeypatch, action, until, status):
    # The world owns the payoff. The edit only emits a different action; it
    # changes neither activation nor fixed-action predictions. No learning runs.
    trials = [WorldTrial(str(i), 1, 1, (17, 9)) for i in range(until // 5 + 2)]
    organ = C16WorldOrgan(trials=trials)
    shell = LiveShell(organ, config=CoreConfig(initial_nodes=1, initial_edges=0, exploration=0.4))
    shell.load_or_birth()
    core = shell.core
    owner = core.nodes[0].uid
    core.nodes[0].program = _code(-action)
    undo = []
    proposal = core.propose_rewrite([{"op": "program", "node": 0, "code": _code(action)}])
    core.rewrite_candidate(proposal, in_place=True, undo=undo)
    core.growth_state["probation"] = [{
        "position": ["program", owner], "ops": proposal.operations,
        "birth_step": 0, "until_step": until, "undo": undo,
        "initiator_uid": owner, "draw": {"draw_id": [1], "owner_uid": owner},
    }]
    learned = []

    def settle_frozen(next_obs):
        result = SeedCore.learn(core, next_obs, update=False)
        core.growth_state["exp_buffer"] = [{"inputs": dict(core.last_observations),
                                           "actions": dict(core.last_actions),
                                           "targets": dict(next_obs)}]
        return result

    def capture_policy_return(draws, result, *, birth):
        learned.append(result)
        return {}

    monkeypatch.setattr(core, "learn", settle_frozen)
    monkeypatch.setattr(core, "develop", lambda: None)
    monkeypatch.setattr(core, "settle_growth_policy", capture_policy_return)
    executed = []
    execute = organ.execute

    def capture(actions):
        terminal = organ.choice_axis is not None
        outcome = execute(actions)
        if terminal:
            executed.append((shell.step, actions["world.act"], outcome["world.result"]))
        return outcome

    monkeypatch.setattr(organ, "execute", capture)
    shell.run(until + 1)
    receipt = core.growth_state["recent"][-1]
    assert receipt["prediction_advantage"] == 0.0
    assert receipt["choice"]["status"] == status
    if status == "APPLIED":
        # Each executed nonzero terminal draw contributes +/-3 to IPS in this world.
        steps = {r["step"] for r in core.growth_state["choice_log"] if r["step"] < until}
        moves = [a for step, a, _ in executed if step in steps]
        assert {-1, 1} <= set(moves)
        credit = action * 3 * sum(a != 0 for a in moves) / len(moves)
        assert learned == pytest.approx([credit])
        assert receipt["score_kind"] == "choice_ips"
        assert receipt["accepted"] == (credit > 0)
    else:
        assert learned == [None]
        assert receipt["reason"] == "choice_unknown_expired" and "after" not in receipt
    rows = core.growth_state.get("choice_log", ())
    assert [(row["step"], row["action"], row["outcome"]) for row in rows] == [
        (step, a, r) for step, a, r in executed if any(row["step"] == step for row in rows)]
    assert all(row["source"] == "birth_sample" and row["support"] == [-1.0, 0.0, 1.0]
               and row["propensity"] == 1 / 3 for row in rows)
    assert all(len(row["sequence"]) == 5 and len(row["sequence"][-1]) == 1
               and row["sequence"][-1][0]["world.result.present"] == -1 for row in rows)


@pytest.mark.parametrize("undo_result", [False, None])
def test_choice_comparison_requires_isolatable_baseline(monkeypatch, undo_result):
    core = SeedCore(CoreConfig(initial_nodes=1, initial_edges=0),
                    prediction_channels=("sense",), action_channels=("act",))
    core.growth_state["probation"] = [{"trial_id": [1], "undo": [{"kind": "program"}]}]
    probe = ChoiceProbe(4)
    probe._reset(True)
    replayed = []

    def replay(*args):
        replayed.append(True)
        return 1.0

    monkeypatch.setattr(SeedCore, "_apply_undo", lambda self, undo: undo_result)
    monkeypatch.setattr(probe, "_replay", replay)
    row = probe.before_tick(core, "act", {"sense": 0.0}, {"act": (-1.0, 1.0)},
                            {"act": (-1.0, 1.0)}, {"sense": 1.0}, True)
    if undo_result is False:
        assert row is None and len(replayed) == 1
    else:
        assert row["pairs"] == [[[1], 1.0, 1.0]] and len(replayed) == 2


def test_choice_feedback_binds_to_the_pending_issued_action():
    core = SeedCore(CoreConfig(initial_nodes=1, initial_edges=0, exploration=1.0),
                    prediction_channels=("result",), action_channels=("act",))
    cases = ((-1, True), (1, False), (0, False))
    for lag, wrong_action in cases:
        _, actions = core.tick({"result": 0.0}, action_values={"act": (-1.0, 1.0)})
        core._choice_pending = _row(core.step_index + lag, actions["act"], 1.0)
        reported = {"act": -actions["act"]} if wrong_action else actions
        core.observe_choice_feedback(reported, {"result": 1.0})
        assert "choice_log" not in core.growth_state
        core.learn({"result": 1.0}, update=False)
    _, actions = core.tick({"result": 0.0}, action_values={"act": (-1.0, 1.0)})
    core._choice_pending = _row(core.step_index - 1, actions["act"], 1.0)
    core.observe_choice_feedback(actions, {"result": -1.0})
    core.observe_choice_feedback(actions, {"result": 1.0})
    row, = core.growth_state["choice_log"]
    assert row["outcome"] == -1.0



def test_choice_settles_only_present_results_including_zero():
    core = SeedCore(CoreConfig(initial_nodes=1, initial_edges=0, exploration=1.0),
                    prediction_channels=("result", "arrival"), action_channels=("act",))
    core.bind_result_presence({"result": "arrival"})
    for arrival in (-1.0, 1.0):
        _, actions = core.tick({"result": 0.0, "arrival": -1.0}, action_values={"act": (-1.0, 1.0)})
        core._choice_pending = _row(core.step_index - 1, actions["act"], 0.0)
        following = {"result": 0.0, "arrival": arrival}
        core.observe_choice_feedback(actions, following)
        core.learn(following, update=False)
        if arrival < 0:
            assert "choice_log" not in core.growth_state
    row, = core.growth_state["choice_log"]
    assert row["outcome"] == 0.0 and row["step"] == core.step_index - 1


def test_current_choice_credit_ignores_old_binary_sampling_rows():
    core = SeedCore(CoreConfig(initial_nodes=1, initial_edges=0),
                    prediction_channels=("result",), action_channels=("act",))
    core._choice_enabled = True
    old = [{**_row(i, a, a), "readout_law": "contact_local_affine_v2"}
           for i, a in enumerate([-1, 1] * 3)]
    assert compare(old, [1], 0, 6)["status"] == "APPLIED"
    fresh = {**_row(6, 0, 0, base=0), "readout_law": READOUT_LAW,
             "support": [-1.0, 0.0, 1.0], "propensity": 1 / 3}
    assert compare([*old, fresh], [1], 0, 7)["reason"] == "incomparable_goal_or_axis"
    core.growth_state["choice_log"] = [*old, fresh]
    result = core._choice_return({"until_step": 7}, 0, [1])
    assert result["reason"] == "no_realized_overlap"
    assert result["opportunities"] == 1


def test_hard_override_choice_epoch_ends_without_reverting_live_program():
    core = SeedCore(CoreConfig(initial_nodes=1, initial_edges=0, exploration=0.0),
                    prediction_channels=("result",), action_channels=("act",))
    node = core.nodes[0]
    node.program = [["const", 0, -1], ["emit", "action.act", 0], ["halt"]]
    core.action_offsets["result"]["act"] = 0.25
    core.growth_state["choice_log"] = [{**_row(i, a, a), "readout_law": "contact_local_affine_choice_v3"}
                                      for i, a in enumerate([-1, 1] * 3)]
    core.growth_state["probation"] = [{"birth_step": 0, "until_step": 99, "credit": 0.2,
                                       "choice_grace": {"prediction_advantage": 0.0,
                                                        "mapping_diff": 0.0},
                                       "undo": [{"kind": "program"}], "draw": {"draw_id": [1]}}]
    state = core.state_dict()
    state.pop("choice_law", None)  # archived checkpoint format
    restored = SeedCore.from_state_dict(state)
    assert not restored.growth_state.get("choice_log")
    assert restored.nodes[0].uid == node.uid and restored.nodes[0].program == node.program
    assert restored.action_offsets == core.action_offsets
    restored.tick({"result": 0.0})
    assert restored.growth_state["probation"] == core.growth_state["probation"]
    restored.learn({"result": 0.0}, update=False)
    fresh = {**_row(6, 1, 1), "readout_law": READOUT_LAW}
    restored.growth_state["choice_log"] = [fresh]
    assert SeedCore.from_state_dict(restored.state_dict()).growth_state["choice_log"] == [fresh]


def test_birth_sampler_partitions_only_declared_codes(monkeypatch):
    core = SeedCore(CoreConfig(initial_nodes=1, initial_edges=0, exploration=0.4),
                    prediction_channels=("result",), action_channels=("motor", "bit"))
    limits = {ch: (-1.0, 1.0) for ch in core.action_channels}
    values = {"motor": (-1.0, 0.0, 1.0), "bit": (-1.0, 1.0)}
    width = (1 << 64) // 3

    def draw(seed, label, step, *parts):
        if label in ("explore.choice", "cell.explore"):
            return 0
        if parts == ("bit",):
            return 1 << 63
        if parts == ("motor", 1):
            assert step == 3
            return width
        assert parts == ("motor",)
        return (width - 1, width, 2 * width, 3 * width)[step]

    monkeypatch.setattr(core_module, "_u64", draw)
    for expected in (-1, 0, 1, 0):
        core.nodes[0].phase = .99  # isolate the four discrete draws on awake arrivals
        _, actions = core.tick({"result": 0.0}, action_limits=limits, action_values=values)
        assert actions == {"motor": expected, "bit": 1.0}
        assert core.last_selection["channel_origins"] == dict.fromkeys(limits, "birth_sample")
        core.learn({"result": 0.0}, update=False)
