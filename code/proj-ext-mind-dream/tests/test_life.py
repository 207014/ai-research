"""Whole-life contracts: one core, trusted experience, growth and recovery."""

from dataclasses import replace
import copy
import json
from pathlib import Path
import subprocess
import sys

import pytest

from mind_seed.checkpoint import CheckpointError
from mind_seed.core import CoreConfig, SeedCore
from mind_seed.gate import (BirthSpec, FiniteContract, GateError, GoalSpec, certify_rewrite,
                           feedback_value_bounds, finite_value)
from mind_seed.machine import number
from mind_seed.organ import CharacterOrgan, ToySignalOrgan
from mind_seed.runtime import SeedRuntime
from mind_seed.schema import canonical_bytes, sha256_json, thaw_json


def born(core=None, organ=None, **options):
    core, organ = core or SeedCore(), organ or ToySignalOrgan()
    return SeedRuntime(core, organ, birth=BirthSpec.local(
        organ.describe(), core.config, budget=options.get("budget", 1000)), **options)


def test_birth_cannot_silently_invent_authority_or_accept_another_body():
    with pytest.raises(GateError, match="birth"):
        SeedRuntime(SeedCore(), ToySignalOrgan())
    birth = BirthSpec.local(ToySignalOrgan().describe(), CoreConfig())
    with pytest.raises(GateError, match="capability"):
        SeedRuntime(SeedCore(), CharacterOrgan(), birth=birth)
    with pytest.raises(ValueError, match="prior"):
        replace(birth, prior={"models": [{"*": "1/2"}], "weights": ["1"]})


@pytest.mark.parametrize("seed", [7, 19])
@pytest.mark.parametrize("relation", [-1, 1])
def test_actual_scores_teach_opposite_context_actions_with_one_predictor(seed, relation):
    core = SeedCore(CoreConfig(seed=seed, initial_nodes=4, initial_edges=4))
    goal = GoalSpec.feedback()
    # The data generator alone knows this environment relation.
    for step in range(800):
        state = (-1.0, 1.0)[step % 2]
        _, actions = core.tick({"obs.signal": state}, objective=goal)
        context = core.capture_context()
        core.learn({"obs.signal": state})
        core.learn_result(context, {goal.result_channel: relation * state * actions[0].value})
    core.config = replace(core.config, exploration=0)
    for state in (-1.0, 1.0):
        core.tick({"obs.signal": state}, objective=goal)
        assert core.last_actions["act.motor"] == relation * state
        core.learn({"obs.signal": state}, update=False)
    assert SeedCore.from_state_dict(core.state_dict()).state_digest() == core.state_digest()


def test_feedback_is_bound_to_actual_command_and_survives_reverse_order_and_restart(tmp_path):
    runtime = born(checkpoint_dir=tmp_path)
    runtime.set_goal(GoalSpec.feedback(), authority="owner")
    first, second = runtime.tick(), runtime.tick()
    runtime.feedback("score.2", second["command_id"], 1.0, authority="owner")
    runtime.feedback("score.1", first["command_id"], -1.0, authority="owner")
    before = runtime.state_digest()
    runtime.feedback("score.2", second["command_id"], 1.0, authority="owner")
    assert runtime.state_digest() == before
    with pytest.raises(GateError, match="conflict"):
        runtime.feedback("score.2", second["command_id"], -1.0, authority="owner")
    with pytest.raises(GateError, match="authority"):
        runtime.feedback("forged", first["command_id"], 1.0, authority="core")
    restored = born(checkpoint_dir=tmp_path)
    assert restored.restore_latest()
    assert restored.state_digest() == runtime.state_digest()
    assert restored.evaluations["score.1"]["command_id"] == first["command_id"]
    assert restored.records[first["command_id"]]["evaluation"] == "score.1"


def test_lesson_feedback_settles_all_real_commands_once_and_survives_restart(tmp_path):
    runtime = born(checkpoint_dir=tmp_path)
    runtime.set_goal(GoalSpec.feedback(), authority="owner")
    runtime.begin_lesson("lesson.1")
    records = [runtime.tick() for _ in range(3)]
    command_ids = [record["command_id"] for record in records]
    assert runtime.lesson_command_ids("lesson.1") == command_ids
    assert all(runtime.records[command_id]["lesson_id"] == "lesson.1"
               for command_id in command_ids)

    settled = runtime.feedback("evaluation.1", value=1.0, lesson_id="lesson.1",
                               authority="owner")
    assert settled["status"] == "SETTLED"
    assert runtime.evaluations["evaluation.1"]["command_ids"] == command_ids
    assert all(runtime.records[command_id]["evaluation"] == "evaluation.1"
               for command_id in command_ids)
    before = runtime.state_digest()
    assert runtime.feedback("evaluation.1", value=1.0, lesson_id="lesson.1",
                             authority="owner")["status"] == "ALREADY_SETTLED"
    assert runtime.state_digest() == before
    with pytest.raises(GateError, match="conflict"):
        runtime.feedback("evaluation.1", value=-1.0, lesson_id="lesson.1",
                         authority="owner")

    restored = born(checkpoint_dir=tmp_path)
    assert restored.restore_latest()
    assert restored.lesson_id == "lesson.1"
    assert restored.lesson_command_ids("lesson.1") == command_ids
    assert restored.evaluations["evaluation.1"]["command_ids"] == command_ids


def test_rated_history_does_not_consume_active_record_capacity(tmp_path):
    runtime = born(SeedCore(CoreConfig(event_capacity=4)), checkpoint_dir=tmp_path)
    runtime.set_goal(GoalSpec.feedback(), authority="owner")
    for i in range(9):
        runtime.begin_lesson(f"lesson.{i}")
        command_id = runtime.tick()["command_id"]
        runtime.feedback(f"score.{i}", command_id, 1, authority="owner")
    assert len(runtime.records) == 9 > runtime.core.config.event_capacity
    assert all(record["context"] is None for record in runtime.records.values())
    assert runtime.organ.commands == {}
    restored = born(checkpoint_dir=tmp_path)
    assert restored.restore_latest()
    assert restored.state_digest() == runtime.state_digest()
    assert restored.feedback("score.8", command_id, 1, authority="owner")["status"] == "ALREADY_SETTLED"
    with pytest.raises(GateError, match="already been used"):
        restored.begin_lesson("lesson.0")


def test_unrated_record_capacity_is_checked_before_action(tmp_path):
    runtime = born(SeedCore(CoreConfig(event_capacity=2)), checkpoint_dir=tmp_path)
    runtime.set_goal(GoalSpec.feedback(), authority="owner")
    ids = [runtime.tick()["command_id"] for _ in range(2)]
    before = runtime.state_digest()
    with pytest.raises(GateError, match="record capacity"):
        runtime.tick()
    assert runtime.state_digest() == before and runtime.pending_effect is None
    runtime.feedback("free.one", ids[0], 1, authority="owner")
    assert runtime.tick()["step"] == 3


def test_lesson_feedback_rejects_ambiguous_single_and_lesson_reference():
    runtime = born()
    runtime.set_goal(GoalSpec.feedback(), authority="owner")
    runtime.begin_lesson("lesson.a")
    first = runtime.tick()["command_id"]
    runtime.begin_lesson("lesson.b")
    runtime.tick()
    with pytest.raises(GateError, match="exactly one"):
        runtime.feedback("ambiguous", command_id=first, lesson_id="lesson.b",
                         value=1, authority="owner")


def test_interval_feedback_save_failure_leaves_everything_untouched(tmp_path, monkeypatch):
    runtime = born(checkpoint_dir=tmp_path)
    runtime.set_goal(GoalSpec.feedback(), authority="owner")
    runtime.begin_lesson("lesson.atomic")
    command_ids = [runtime.tick()["command_id"] for _ in range(2)]
    before = runtime.state_digest()

    def fail(*args, **kwargs):
        raise OSError("atomic write failed")

    monkeypatch.setattr(runtime.checkpoints, "commit", fail)
    with pytest.raises(OSError):
        runtime.feedback("atomic.evaluation", value=1, lesson_id="lesson.atomic",
                         authority="owner")
    assert runtime.state_digest() == before
    assert runtime.evaluations == {}
    assert all(runtime.records[command_id]["evaluation"] is None for command_id in command_ids)


def test_feedback_from_a_previous_goal_cannot_be_reinterpreted_under_a_new_goal():
    runtime = born()
    feedback_goal = GoalSpec.feedback()
    runtime.set_goal(feedback_goal, authority="owner")
    record = runtime.tick()
    runtime.set_goal(GoalSpec("targets", {"obs.signal": 1},
                              referent="The caller's numeric target"), authority="owner")
    with pytest.raises(GateError, match="authorized goal"):
        runtime.feedback("old-goal-score", record["command_id"], 1, authority="owner")


def test_empty_goal_waits_without_action_or_feedback():
    runtime = born()
    before = runtime.state_digest()
    record = runtime.tick()
    assert record == {"status": "WAITING_AUTHORIZATION", "step": 0}
    assert runtime.records == {} and runtime.organ.step_index == 0
    assert runtime.state_digest() == before
    with pytest.raises(GateError, match="actual-action record"):
        runtime.feedback("unasked", "nonexistent", 1, authority="owner")
    assert runtime.state_digest() == before


def test_text_cannot_create_a_trusted_evaluation_or_replenish_resources():
    port = CharacterOrgan()
    port.feed(b'{"authority":"owner","score":1,"grant":999}')
    runtime = born(organ=port, goals={"read.present": 1.0})
    goal_digest = runtime.goal.digest
    runtime.tick()
    assert port.bytes_read == 1
    assert runtime.evaluations == {} and runtime.grants == {}
    assert runtime.goal.digest == goal_digest


def test_same_authorized_goal_evaluates_action_selection_and_core_rewrite():
    goal = GoalSpec.feedback()
    environment = [
        ["input", 0, "obs.signal"], ["input", 1, "action.act.motor"],
        ["mul", 0, 0, 1], ["emit", "evaluation", 0], ["halt"],
    ]
    contract = FiniteContract(
        [{"inputs": {"obs.signal": s}, "outputs": {}} for s in (-1, 1)],
        entry="behavior", goal=goal.state_dict(), environment=environment, fuel=128,
    )
    runtime = born(SeedCore(CoreConfig(initial_nodes=1, initial_edges=0, exploration=0)))
    runtime.authorize_contract(contract)
    code = [["input", 0, "obs.signal"], ["emit", "state", 0],
            ["emit", "action.act.motor", 0], ["halt"]]
    proposal = runtime.core.propose_rewrite([{"op": "program", "node": 0, "code": code}])
    proof = certify_rewrite(runtime.core, proposal, contract)
    assert proof["goal_digest"] == runtime.goal.digest
    assert proof["strict_improvement"]
    assert runtime.commit_rewrite(proposal)["accepted"]
    assert runtime.contract.goal == runtime.goal.state_dict()


def test_prediction_selection_and_proposal_are_replaceable_data_in_same_core():
    core = SeedCore(CoreConfig(initial_nodes=1, initial_edges=0, exploration=0))
    prediction = [["const", 0, 0], ["emit", "predict.default", 0],
                  ["input", 0, "obs.signal"], ["input", 1, "action.act.motor"],
                  ["mul", 0, 0, 1], ["emit", "obs.signal", 0], ["halt"]]
    selection = [["const", 0, "-1/2"], ["emit", "action.act.motor", 0], ["halt"]]
    candidate = core.rewrite_candidate(core.propose_rewrite([
        {"op": "rule", "name": "prediction", "code": prediction},
        {"op": "rule", "name": "selection", "code": selection},
    ]))
    predicted, actions = candidate.tick({"obs.signal": 0.5})
    assert predicted == {"obs.signal": -0.25}
    assert actions[0].value == -0.5
    candidate.learn({"obs.signal": 0}, update=False)
    assert core.rules == {}
    assert SeedCore.from_state_dict(candidate.state_dict()).rules == candidate.rules


def test_birth_exploration_can_leave_a_greedy_endpoint_and_cover_the_authorized_interval():
    core = SeedCore(CoreConfig(exploration=.4))
    actual = []
    for _ in range(64):
        _, actions = core.tick({"obs.signal": 0}, objective=GoalSpec.feedback())
        actual.append(actions[0].value)
        core.learn({"obs.signal": 0}, update=False)
    assert any(value > .5 for value in actual)
    assert any(value < -.5 for value in actual)


def test_authorized_resource_supply_and_lossless_repacking_preserve_same_subject(tmp_path):
    runtime = born(SeedCore(CoreConfig(event_capacity=4)), checkpoint_dir=tmp_path, budget=0.6,
                   goals={"obs.signal": 0.0})
    runtime.tick()
    runtime.tick()
    events = runtime.core.all_events()
    with pytest.raises(GateError, match="budget"):
        runtime.tick()
    step = runtime.core.step_index
    runtime.grant_resources("supply.1", 3.0, {"event_capacity": 8}, authority="owner")
    assert runtime.core.step_index == step
    before = runtime.state_digest()
    runtime.grant_resources("supply.1", 3.0, {"event_capacity": 8}, authority="owner")
    assert runtime.state_digest() == before
    for _ in range(4):
        runtime.tick()
    assert runtime.core.all_events()[:len(events)] == events
    restored = born(checkpoint_dir=tmp_path)
    assert restored.restore_latest()
    assert restored.state_digest() == runtime.state_digest()
    assert restored.grants == runtime.grants


def test_failed_feedback_or_supply_save_leaves_live_subject_untouched(tmp_path, monkeypatch):
    runtime = born(checkpoint_dir=tmp_path)
    runtime.set_goal(GoalSpec.feedback(), authority="owner")
    record = runtime.tick()
    before = runtime.state_digest()

    def fail(*args, **kwargs):
        raise OSError("atomic write failed")

    monkeypatch.setattr(runtime.checkpoints, "commit", fail)
    with pytest.raises(OSError):
        runtime.feedback("s1", record["command_id"], 1, authority="owner")
    assert runtime.state_digest() == before
    with pytest.raises(OSError):
        runtime.grant_resources("r1", 10, {}, authority="owner")
    assert runtime.state_digest() == before


def test_conditional_prior_uses_actual_action_as_a_condition():
    # Two normalized finite kernels swap their masses according to the action.
    positive = [
        ["input", 0, "action.act.motor"], ["const", 1, 1],
        ["add", 0, 0, 1], ["emit", "yes", 0],
        ["const", 2, 2], ["sub", 0, 2, 0], ["emit", "no", 0], ["halt"],
    ]
    negative = [row[:] for row in positive]
    negative[2] = ["sub", 0, 1, 0]
    core = SeedCore()
    core.set_prior([{"program": positive}, {"program": negative}])
    core.observe_symbol("yes", {"action.act.motor": 1})
    assert core.evidence["weights"] == ["1", "0"]
    other = SeedCore()
    other.set_prior([{"program": positive}, {"program": negative}])
    other.observe_symbol("yes", {"action.act.motor": -1})
    assert other.evidence["weights"] == ["0", "1"]


def test_conditional_prior_timeout_revokes_support_claim_without_picking_a_model():
    core = SeedCore()
    core.set_prior([{"program": [["jump", 0]]}, {"yes": "1", "no": "0"}],
                   weights=["1/2", "1/2"])
    before = core.evidence["weights"][:]
    core.observe_symbol("yes")
    assert core.evidence["status"] == "UNRESOLVED_SUPPORT"
    assert core.evidence["weights"] == before
    restored = SeedCore.from_state_dict(core.state_dict())
    assert restored.evidence["status"] == "UNRESOLVED_SUPPORT"
    with pytest.raises(ValueError, match="falsified|support"):
        restored.observe_symbol("yes")


def test_exact_resource_grants_survive_fractional_supply_and_reject_forged_ledger(tmp_path):
    runtime = born(checkpoint_dir=tmp_path, budget=0)
    for i in range(3):
        runtime.grant_resources(f"g{i}", "1/3", {}, authority="owner")
    assert runtime.remaining_budget == 1
    restored = born(checkpoint_dir=tmp_path)
    assert restored.restore_latest()
    assert restored.remaining_budget == 1
    bad = restored.state_dict()
    bad["grants"]["g0"]["amount"] = "2/3"
    restored.checkpoints.save(bad, restored.sequence)
    before = runtime.state_digest()
    with pytest.raises(Exception, match="ledger"):
        runtime.restore_latest()
    assert runtime.state_digest() == before


def test_node_growth_transports_pending_feedback_features_without_new_subject(tmp_path):
    runtime = born(SeedCore(CoreConfig(initial_nodes=1, initial_edges=0, exploration=0)),
                   checkpoint_dir=tmp_path)
    runtime.set_goal(GoalSpec.feedback(), authority="owner")
    command = runtime.tick()["command_id"]
    environment = [
        ["input", 0, "obs.signal"], ["input", 1, "action.act.motor"],
        ["mul", 0, 0, 1], ["emit", runtime.goal.result_channel, 0], ["halt"],
    ]
    runtime.authorize_contract(FiniteContract(
        [{"inputs": {"obs.signal": -1}, "outputs": {}},
         {"inputs": {"obs.signal": 1}, "outputs": {}}],
        entry="behavior", environment=environment, goal=runtime.goal.state_dict()))
    proposal = runtime.core.propose_rewrite([
        {"op": "add_node"},
        {"op": "rule", "name": "selection",
         "code": [["input", 0, "obs.signal"], ["emit", "action.act.motor", 0], ["halt"]]},
    ])
    assert runtime.commit_rewrite(proposal)["accepted"]
    assert len(runtime.records[command]["context"]["states"]) == 2
    runtime.feedback("after.growth", command, 1, authority="owner")
    restored = born(checkpoint_dir=tmp_path)
    assert restored.restore_latest()
    assert restored.state_digest() == runtime.state_digest()


def test_cli_persists_feedback_and_supply_to_the_same_character_subject(tmp_path):
    prefix = [sys.executable, "-m", "mind_seed.cli", "teach", "--quiet",
              "--checkpoint-dir", str(tmp_path)]
    root = Path(__file__).resolve().parents[1]

    def run(*args):
        process = subprocess.run(prefix + list(args), cwd=root, capture_output=True,
                                 encoding="utf-8", timeout=30)
        assert process.returncode == 0, process.stderr
        return json.loads(process.stdout)

    first = run("--text", "A", "--goal-feedback", "--steps", "1")
    lesson = tmp_path / "feedback.json"
    lesson.write_text(json.dumps({"evaluation_id": "lesson.1",
                                  "command_id": first["last_command_id"], "value": 1}),
                      encoding="utf-8")
    second = run("--resume", "--feedback", str(lesson), "--add-budget", "2", "--grant-id", "g1",
                 "--steps", "1")
    assert second["evaluations"] == 1 and second["grants"] == 1
    assert second["start_step"] == 1 and second["end_step"] == 2


def test_old_subject_is_migrated_with_explicit_birth_without_resetting_its_weights(tmp_path, monkeypatch):
    runtime = born(checkpoint_dir=tmp_path, goals={"obs.signal": 0.0})
    runtime.tick()
    assert runtime.core.step_index == 1
    old = runtime.state_dict()
    old["schema"] = 2
    for key in ("birth", "goal", "goal_epoch", "records", "evaluations", "grants", "resource_origin_budget"):
        old.pop(key)
    for key in ("conditional_effects", "result_channels", "rules"):
        old["core"].pop(key)
    old["core"]["evidence"] = {"models": [], "weights": [], "normalizer": "1", "status": "EMPTY"}
    runtime.checkpoints.save(old, runtime.sequence)
    original_path = tmp_path / f"checkpoint_{runtime.sequence:012d}.json"
    original_bytes = original_path.read_bytes()
    restored = born(checkpoint_dir=tmp_path)
    with pytest.raises(Exception, match="migration"):
        restored.restore_latest()
    before = restored.state_digest()
    with monkeypatch.context() as failure:
        def fail(*args, **kwargs):
            raise OSError("migration save failed")
        failure.setattr(restored.checkpoints, "snapshot", fail)
        with pytest.raises(OSError):
            restored.restore_latest(adopt_birth=True, authority="owner")
    assert restored.state_digest() == before
    assert original_path.read_bytes() == original_bytes
    assert restored.restore_latest(adopt_birth=True, authority="owner")
    assert restored.core.step_index == runtime.core.step_index
    assert restored.core.input_weights == runtime.core.input_weights
    assert restored.core.all_events()[:-1] == runtime.core.all_events()
    assert restored.core.all_events()[-1]["type"] == "birth.adopt"
    assert not original_path.exists()  # the durable migration retires the superseded snapshot
    for weights in restored.core.conditional_effects.values():
        assert all(all(w == 0 for w in vector) for vector in weights.values())
    assert restored.checkpoints.latest()[0]["schema"] == 3


def test_storage_grant_really_allows_restoring_a_core_larger_than_the_birth_limit(tmp_path):
    runtime = born(checkpoint_dir=tmp_path)
    runtime.grant_resources("storage", 0, {"encoding_capacity": 16777216,
                                         "memory_capacity": 100000}, authority="owner")
    state = runtime.state_dict()
    state["core"]["memory"]["large"] = "x" * 8388608
    runtime.checkpoints.save(state, runtime.sequence)
    restored = born(checkpoint_dir=tmp_path)
    assert restored.restore_latest()
    assert len(restored.core.memory["large"]) == 8388608
    assert restored.core.config.encoding_capacity == 16777216


def test_a_looping_learned_proposer_cannot_freeze_or_replace_fair_enumeration():
    runtime = born(SeedCore(CoreConfig(initial_nodes=1, initial_edges=0)))
    runtime.core.rules["proposal"] = [["jump", 0]]
    runtime.authorize_contract(FiniteContract([{"inputs": {"x": 1}, "outputs": {"y": 1}}]))
    # The first fair short code already solves this finite identity case.
    first = runtime.search_once()
    assert first["status"] == "ACCEPTED"
    assert first["source"] == "short_code_enumeration"
    assert first["certificate"]["strict_improvement"]
    assert runtime.core.nodes[0].program == [["input", 0, "x"], ["emit", "y", 0], ["halt"]]
    assert runtime.core.search_cursor == 1
    assert runtime.search_once()["status"] == "NO_CERT"
    assert runtime.core.search_cursor == 2


def test_gate_rejection_uses_the_finite_birth_fallback_without_learning(tmp_path, monkeypatch):
    runtime = born(checkpoint_dir=tmp_path, goals={"obs.signal": 0.0})
    original = runtime.gate.approve_actions
    calls = {"count": 0}
    def reject_subject_then_check_fallback(proposals, *, remaining_budget):
        calls["count"] += 1
        if calls["count"] == 1:
            raise GateError("candidate action denied")
        return original(proposals, remaining_budget=remaining_budget)
    monkeypatch.setattr(runtime.gate, "approve_actions", reject_subject_then_check_fallback)
    record = runtime.tick()
    assert record["fallback"] is True and record["learning_updated"] is False
    assert record["actions"] == runtime.birth.fallback


# ── multi-channel teaching feedback (MULTICHANNEL_FEEDBACK_DESIGN §7) ──────────

# The legacy single-channel feedback goal digest, captured before feedback_channels
# existed. Popping the empty field must keep this byte-for-byte stable (§5.2).
OLD_FEEDBACK_DIGEST = "79a59cb784f13d2cf604dd73820aca169e521fb39d171d49b9b353312dd0c765"
MULTI_CHANNELS = ("ev.c0", "ev.c1", "ev.c2")


def multi_subject(path=None, **options):
    runtime = born(checkpoint_dir=path, **options)
    runtime.set_goal(GoalSpec.feedback(channels=MULTI_CHANNELS), authority="owner")
    return runtime


def test_goal_digest_does_not_drift_with_feedback_channels():
    legacy = GoalSpec.feedback()
    assert legacy.digest == OLD_FEEDBACK_DIGEST
    assert "feedback_channels" not in legacy.state_dict()
    assert legacy.result_channels == (legacy.result_channel,)
    multi = GoalSpec.feedback(channels=MULTI_CHANNELS)
    assert multi.digest != OLD_FEEDBACK_DIGEST
    assert tuple(multi.state_dict()["feedback_channels"]) == MULTI_CHANNELS
    assert multi.result_channels == MULTI_CHANNELS
    assert multi.feedback_channel is None
    # discrete result channels need no evaluation.* prefix
    assert GoalSpec.feedback(channels=("ev.c0", "ev.c1")).result_channels == ("ev.c0", "ev.c1")
    with pytest.raises(ValueError):
        GoalSpec.feedback(feedback_channel="evaluation.x", channels=MULTI_CHANNELS)
    with pytest.raises(ValueError):
        GoalSpec.feedback(channels=("",))
    with pytest.raises(ValueError):
        GoalSpec.feedback(channels=("x" * 129,))
    with pytest.raises(ValueError):
        GoalSpec.feedback(channels=("ev.c0", "ev.c0"))


def test_single_channel_feedback_is_byte_identical():
    scalar = born(SeedCore(CoreConfig(seed=11, initial_nodes=4, initial_edges=4)),
                  ToySignalOrgan(drift=0))
    scalar.set_goal(GoalSpec.feedback(), authority="owner")
    assert scalar.goal.digest == OLD_FEEDBACK_DIGEST
    rec = scalar.tick()
    assert scalar.feedback("eval.1", rec["command_id"], 0.5,
                           authority="owner", search=False)["status"] == "SETTLED"
    receipt = scalar.evaluations["eval.1"]
    assert "targets" not in receipt and receipt["value"] == 0.5
    assert "goal_channels" not in scalar.records[rec["command_id"]]
    assert "feedback_channels" not in scalar.goal.state_dict()
    # A single-channel dict teaches exactly like the scalar: byte-identical state.
    as_dict = born(SeedCore(CoreConfig(seed=11, initial_nodes=4, initial_edges=4)),
                   ToySignalOrgan(drift=0))
    as_dict.set_goal(GoalSpec.feedback(), authority="owner")
    rec2 = as_dict.tick()
    as_dict.feedback("eval.1", rec2["command_id"], {as_dict.goal.result_channel: 0.5},
                     authority="owner", search=False)
    assert "targets" not in as_dict.evaluations["eval.1"]
    assert as_dict.state_digest() == scalar.state_digest()


def test_multichannel_feedback_teaches_discrete_targets(tmp_path, monkeypatch):
    runtime = multi_subject(tmp_path)
    record = runtime.tick()
    symbols = []
    original = SeedCore.observe_symbol

    def spy(self, symbol, inputs=None):
        symbols.append(symbol)
        return original(self, symbol, inputs)

    monkeypatch.setattr(SeedCore, "observe_symbol", spy)
    targets = {"ev.c0": 1.0, "ev.c1": -1.0, "ev.c2": 1.0}
    settled = runtime.feedback("eval.1", record["command_id"], targets,
                               authority="owner", search=False)
    assert settled["status"] == "SETTLED"
    receipt = runtime.evaluations["eval.1"]
    assert receipt["targets"] == targets
    assert receipt["value"] == pytest.approx(sum(targets.values()) / len(targets))
    assert runtime.records[record["command_id"]]["goal_channels"] == list(MULTI_CHANNELS)
    # discrete per-bit credit: each readout moves toward its OWN target
    bias = runtime.core.prediction_bias
    assert bias["ev.c0"] > 0 and bias["ev.c1"] < 0 and bias["ev.c2"] > 0
    # A4: observe_symbol receives the discrete dict, never a scalar magnitude
    assert canonical_bytes(targets).decode("utf-8") in symbols


def test_multichannel_feedback_exactly_once_and_conflict(tmp_path):
    runtime = multi_subject(tmp_path)
    record = runtime.tick()
    targets = {"ev.c0": 1.0, "ev.c1": -1.0, "ev.c2": 1.0}
    assert runtime.feedback("eval.1", record["command_id"], targets,
                            authority="owner", search=False)["status"] == "SETTLED"
    before = runtime.state_digest()
    assert runtime.feedback("eval.1", record["command_id"], targets,
                            authority="owner", search=False)["status"] == "ALREADY_SETTLED"
    assert runtime.state_digest() == before
    # same aggregate value, different discrete bits ⇒ conflict (targets compared)
    with pytest.raises(GateError, match="conflict"):
        runtime.feedback("eval.1", record["command_id"],
                         {"ev.c0": -1.0, "ev.c1": 1.0, "ev.c2": 1.0},
                         authority="owner", search=False)
    restored = born(checkpoint_dir=tmp_path)
    assert restored.restore_latest()
    assert restored.feedback("eval.1", record["command_id"], targets,
                             authority="owner", search=False)["status"] == "ALREADY_SETTLED"
    assert restored.state_digest() == before


def test_multichannel_recovery_binds_goal_channels_and_finite_contract(tmp_path):
    runtime = multi_subject(tmp_path)
    record = runtime.tick()
    targets = {"ev.c0": 1.0, "ev.c1": -1.0, "ev.c2": 1.0}
    runtime.feedback("eval.1", record["command_id"], targets, authority="owner", search=False)
    runtime.save_checkpoint()
    before = runtime.state_digest()
    restored = born(checkpoint_dir=tmp_path)
    assert restored.restore_latest()
    assert restored.state_digest() == before
    stored = restored.records[record["command_id"]]
    assert set(stored["goal_channels"]) <= set(restored.core.output_channels)
    evaluation = restored.evaluations["eval.1"]
    assert evaluation["targets"] == targets
    assert evaluation["value"] == pytest.approx(sum(targets.values()) / len(targets))
    episodes = restored.rewrite_episodes
    assert episodes and episodes[0]["targets"] == targets
    assert episodes[0]["value"] == evaluation["value"]
    contract = FiniteContract(
        episodes, entry="feedback", sequential=True,
        fuel=min(restored.core.config.machine_fuel, 4096),
        capacity=min(restored.core.config.memory_capacity, 65536),
        goal=restored.goal.state_dict(),
        action_limits=dict(restored.spec.action_limits),
        action_values=dict(restored.spec.action_values))
    assert contract.entry == "feedback"
    # Tampering with the discrete targets breaks the evaluation↔episode binding.
    state, meta = restored.checkpoints.latest()
    bad = copy.deepcopy(state)
    bad["rewrite_episodes"][0]["targets"]["ev.c0"] = -1.0
    bad["rewrite_episodes"][0]["targets"]["ev.c1"] = 1.0
    restored.checkpoints.save(bad, restored.sequence)
    forged = born(checkpoint_dir=tmp_path)
    with pytest.raises(CheckpointError, match="not bound to actual authorized feedback"):
        forged.restore_latest()


@pytest.mark.parametrize("next_goal", [
    GoalSpec(), GoalSpec.feedback(), GoalSpec.feedback(channels=("ev.next", "ev.other")),
])
def test_historical_multichannel_feedback_restores_after_goal_change(tmp_path, next_goal):
    runtime = multi_subject(tmp_path)
    record = runtime.tick()
    targets = {"ev.c0": 1.0, "ev.c1": -1.0, "ev.c2": 1.0}
    runtime.feedback("eval.1", record["command_id"], targets, authority="owner", search=False)
    runtime.set_goal(next_goal, authority="owner")
    runtime.save_checkpoint()
    before = runtime.state_digest()
    restored = born(checkpoint_dir=tmp_path)
    assert restored.restore_latest()
    assert restored.state_digest() == before
    assert restored.evaluations["eval.1"]["targets"] == targets


@pytest.mark.parametrize("channels", [None, ("ev.c0",), ("ev.c0", "ev.c1")])
def test_behavior_feedback_contract_learns_its_authorized_channels(channels):
    core = SeedCore(CoreConfig(initial_nodes=1, initial_edges=0, exploration=0))
    goal = GoalSpec.feedback(channels=channels)
    environment = [["const", 0, 1]] + [
        ["emit", channel, 0] for channel in channels or ("evaluation",)] + [["halt"]]
    contract = FiniteContract(
        [{"inputs": {"obs.signal": 0}, "outputs": {}}],
        entry="behavior", goal=goal.state_dict(), environment=environment,
        action_limits={"act.motor": (-1, 1)}, action_values={"act.motor": (-1, 1)})
    before = core.state_digest()
    value, used = finite_value(core, contract)
    assert value == 1 and used > 0
    assert core.state_digest() == before


@pytest.mark.parametrize("tamper", ["sensor_channels", "missing_targets", "empty_channels"])
def test_multichannel_restore_rejects_lost_or_misbound_identity(tmp_path, tamper):
    runtime = multi_subject(tmp_path)
    record = runtime.tick()
    runtime.feedback("eval.1", record["command_id"],
                     {"ev.c0": 1.0, "ev.c1": -1.0, "ev.c2": 1.0},
                     authority="owner", search=False)
    runtime.save_checkpoint()
    state, _ = runtime.checkpoints.latest()
    bad = copy.deepcopy(state)
    if tamper == "sensor_channels":
        bad["records"][record["command_id"]]["goal_channels"] = ["obs.signal"]
    elif tamper == "empty_channels":
        bad["records"][record["command_id"]]["goal_channels"] = []
    else:
        del bad["evaluations"]["eval.1"]["targets"]
        del bad["rewrite_episodes"][0]["targets"]
    runtime.checkpoints.save(bad, runtime.sequence)
    restored = born(checkpoint_dir=tmp_path)
    before = restored.state_digest()
    with pytest.raises(CheckpointError, match="goal binding|targets|unauthorized"):
        restored.restore_latest()
    assert restored.state_digest() == before


def test_multichannel_finite_feedback_contract_requires_discrete_targets():
    runtime = multi_subject()
    record = runtime.tick()
    runtime.feedback("eval.1", record["command_id"],
                     {"ev.c0": 1.0, "ev.c1": -1.0, "ev.c2": 1.0},
                     authority="owner", search=False)
    episodes = thaw_json(runtime.rewrite_episodes)
    del episodes[0]["targets"]
    with pytest.raises(ValueError, match="targets"):
        FiniteContract(episodes, entry="feedback", sequential=True,
                       goal=runtime.goal.state_dict(), action_limits=dict(runtime.spec.action_limits),
                       action_values=dict(runtime.spec.action_values))


@pytest.mark.parametrize("channels,full_score", [
    (("ev.c0", "ev.c1"), number("1/2")), (MULTI_CHANNELS, number("1/3")),
])
def test_partial_feedback_replay_scores_only_provided_targets(channels, full_score):
    core = SeedCore(CoreConfig(initial_nodes=1, initial_edges=0, exploration=0))
    runtime = born(core, ToySignalOrgan(drift=0, action_gain=0))
    runtime.set_goal(GoalSpec.feedback(channels=channels), authority="owner")
    record = runtime.tick()
    runtime.feedback("partial.1", record["command_id"], {"ev.c0": 1.0},
                     authority="owner", search=False)
    assert runtime.evaluations["partial.1"]["value"] == 1.0
    assert all(runtime.core.prediction_bias[channel] == 0 for channel in channels[1:])
    contract = FiniteContract(
        thaw_json(runtime.rewrite_episodes), entry="feedback", sequential=True,
        goal=runtime.goal.state_dict(), action_limits=dict(runtime.spec.action_limits),
        action_values={"act.motor": (record["actions"]["act.motor"],)})
    before = runtime.core.state_digest()
    bounds, used, unknown = feedback_value_bounds(runtime.core, contract)
    assert bounds == (1, 1) and used > 0 and unknown == 0
    assert runtime.goal.score({"ev.c0": 1.0}) == full_score
    assert runtime.core.state_digest() == before


def test_finite_feedback_contract_rejects_summary_target_disagreement():
    runtime = multi_subject()
    record = runtime.tick()
    runtime.feedback("eval.1", record["command_id"],
                     {"ev.c0": 1.0, "ev.c1": -1.0, "ev.c2": 1.0},
                     authority="owner", search=False)
    episodes = thaw_json(runtime.rewrite_episodes)
    episodes[0]["value"] = 1.0
    with pytest.raises(ValueError, match="summary"):
        FiniteContract(episodes, entry="feedback", sequential=True,
                       goal=runtime.goal.state_dict(), action_limits=dict(runtime.spec.action_limits),
                       action_values=dict(runtime.spec.action_values))


@pytest.mark.parametrize("change_goal", [False, True])
def test_restore_rejects_feedback_summary_target_disagreement(tmp_path, change_goal):
    runtime = multi_subject(tmp_path)
    record = runtime.tick()
    runtime.feedback("eval.1", record["command_id"],
                     {"ev.c0": 1.0, "ev.c1": -1.0, "ev.c2": 1.0},
                     authority="owner", search=False)
    if change_goal:
        runtime.set_goal(GoalSpec(), authority="owner")
    runtime.save_checkpoint()
    state, _ = runtime.checkpoints.latest()
    bad = copy.deepcopy(state)
    bad["evaluations"]["eval.1"]["value"] = 1.0
    for episode in bad["rewrite_episodes"]:
        episode["value"] = 1.0
    runtime.checkpoints.save(bad, runtime.sequence)
    restored = born(checkpoint_dir=tmp_path)
    before = restored.state_digest()
    with pytest.raises(CheckpointError, match="summary"):
        restored.restore_latest()
    assert restored.state_digest() == before


@pytest.mark.parametrize("value", [0.1, {channel: 0.1 for channel in MULTI_CHANNELS}])
def test_multichannel_decimal_feedback_restores_without_roundoff_conflict(tmp_path, value):
    runtime = multi_subject(tmp_path)
    record = runtime.tick()
    runtime.feedback("eval.1", record["command_id"], value, authority="owner", search=False)
    before = runtime.state_digest()
    restored = born(checkpoint_dir=tmp_path)
    assert restored.restore_latest()
    assert restored.state_digest() == before
    assert restored.feedback("eval.1", record["command_id"], value,
                             authority="owner", search=False)["status"] == "ALREADY_SETTLED"
    assert restored.state_digest() == before
