"""Bounded live trials, same-experience withdrawal and likelihood prefix reuse."""

import copy
from fractions import Fraction

import pytest

from mind_seed import (BirthSpec, CoreConfig, FutureQuantum, GoalSpec, PriorSpec,
                      SeedCore, SeedRuntime, ToySignalOrgan)
from mind_seed.organ import CharacterOrgan, ChoiceOrgan
from mind_seed.gate import FiniteContract, GateError
from mind_seed.schema import Event, canonical_bytes, sha256_json, thaw_json
import mind_seed.future as future


def born(path=None, organ=None, *, authorize_goal=True):
    core = SeedCore(CoreConfig(initial_nodes=2, initial_edges=1, exploration=0))
    organ = organ or ToySignalOrgan(drift=0, action_gain=0)
    runtime = SeedRuntime(core, organ, budget=100, checkpoint_dir=path,
                          birth=BirthSpec.local(organ.describe(), core.config, budget=100))
    if authorize_goal:
        runtime.set_goal(GoalSpec.feedback(), authority="owner")
    return runtime


def constant_prediction(monkeypatch, value):
    def offer(core, contract):
        core.search_cursor += 1
        code = [["const", 0, 0], ["emit", "predict.default", 0], ["const", 0, value]]
        code += [["emit", channel, 0] for channel in core.output_channels]
        code += [["halt"]]
        return core.propose_rewrite([{"op": "rule", "name": "prediction", "code": code}],
                                    source="fixed_grammar")
    monkeypatch.setattr(SeedCore, "next_rewrite", offer)


def test_feedback_enters_real_trial_without_proof_tree(monkeypatch):
    runtime = born()
    constant_prediction(monkeypatch, 1)
    def no_proof(*args, **kwargs):
        raise AssertionError("ordinary feedback must not launch proof search")
    monkeypatch.setattr("mind_seed.runtime.certify_future", no_proof)
    monkeypatch.setattr("mind_seed.runtime.certify_rewrite", no_proof)
    command = runtime.tick()["command_id"]
    receipt = runtime.feedback("first", command, -1, authority="owner")
    assert receipt["rewrite"]["status"] == "TRIAL_STARTED"
    assert not receipt["rewrite"]["certified"]
    assert runtime.core.rules["prediction"]
    assert runtime.growth_trial["expected_feedbacks"] == 2
    assert receipt["experience"] == runtime.core.all_events()[-2]["payload"]["experience"]


def test_trial_withdraws_structure_but_keeps_real_learning_and_receipts(monkeypatch):
    runtime = born()
    constant_prediction(monkeypatch, 1)
    old = runtime.core.state_dict()
    assert runtime.develop(trial_feedbacks=1)["status"] == "TRIAL_STARTED"
    command = runtime.tick()["command_id"]
    original = thaw_json(runtime.records[command]["original_context"])
    receipt = runtime.feedback("trial.score", command, -1, authority="owner")
    result = receipt["rewrite"]
    assert result["status"] == "TRIAL_REVERTED"
    assert Fraction(result["trial_loss"]) > Fraction(result["baseline_loss"])
    assert not result["certified"] and runtime.growth_trial is None
    assert "prediction" not in runtime.core.rules
    assert runtime.core.step_index == old["step_index"] + 1
    assert runtime.core.prediction_bias != old["prediction_bias"]
    assert runtime.records[command]["context_digest"] == sha256_json(original)
    assert runtime.evaluations["trial.score"]["command_id"] == command
    assert any(event["type"] == "evaluation" for event in runtime.core.all_events())
    assert runtime.core.ensure_experience()["updates"] > 0


def test_finite_loss_improvement_retains_trial_without_certification(monkeypatch):
    runtime = born()
    for channel in runtime.core.output_channels:
        runtime.core.prediction_bias[channel] = .5
    constant_prediction(monkeypatch, 0)
    runtime.develop(trial_feedbacks=1)
    command = runtime.tick()["command_id"]
    result = runtime.feedback("trial.score", command, 0, authority="owner")["rewrite"]
    assert result["status"] == "TRIAL_RETAINED" and result["accepted"]
    assert result["evidence_kind"] == "same-experience-prediction-loss"
    assert not result["certified"]
    assert Fraction(result["trial_loss"]) < Fraction(result["baseline_loss"])


def test_neutral_selection_trial_is_retained_without_claiming_improvement(monkeypatch):
    runtime = born()
    def offer(core, contract):
        core.search_cursor += 1
        return core.propose_rewrite([{"op": "rule", "name": "selection", "code": [
            ["const", 0, 0], ["emit", "action.act.motor", 0], ["halt"]]}],
            source="fixed_grammar")
    monkeypatch.setattr(SeedCore, "next_rewrite", offer)
    runtime.develop(trial_feedbacks=1)
    assert runtime.core.growth_state.get("attempts", 0) == 0
    command = runtime.tick()["command_id"]
    result = runtime.feedback("neutral", command, 0, authority="owner")["rewrite"]
    assert result["status"] == "TRIAL_RETAINED"
    assert result["neutral"] and not result["observed_improvement"] and not result["certified"]
    assert "selection" in runtime.core.rules
    assert runtime.core.growth_state["attempts"] == 1
    assert runtime.core.growth_state["accepted"] == 1
    assert runtime.core.growth_state["categories"]["selection"]["cost"] == float(Fraction(result["cost"]))


def selection_trial(runtime, monkeypatch, *, worse_prediction=False):
    runtime.core.rules["selection"] = [
        ["const", 0, -1], ["emit", "action.act.motor", 0], ["halt"]]
    # The real sensory result is independent of motor choice. Isolate the
    # selection defect: equal predictions must not hide opposite actions.
    for channel in runtime.core.output_channels:
        runtime.core.action_effects[channel]["act.motor"] = 0
        runtime.core.conditional_effects[channel]["act.motor"] = [0] * runtime.core.node_count
        runtime.core.prediction_bias[channel] = 0
        runtime.core.prediction_weights[channel] = [0] * runtime.core.node_count
    def offer(core, contract):
        core.search_cursor += 1
        operations = [{"op": "rule", "name": "selection", "code": [
            ["const", 0, 1], ["emit", "action.act.motor", 0], ["halt"]]}]
        if worse_prediction:
            operations.append({"op": "parameter", "field": "prediction_bias",
                               "key": "obs.signal", "value": 1})
        return core.propose_rewrite(operations, source="fixed_grammar")
    monkeypatch.setattr(SeedCore, "next_rewrite", offer)


@pytest.mark.parametrize("target,worse_prediction,retained", [
    (-1, False, False), (1, True, True), (0, False, True), (0, True, True),
])
def test_teacher_compares_actions_before_prediction_loss(monkeypatch, target, worse_prediction, retained):
    runtime = born()
    selection_trial(runtime, monkeypatch, worse_prediction=worse_prediction)
    runtime.develop(trial_feedbacks=1)
    command = runtime.tick()["command_id"]
    record = runtime.records[command]
    assert record["context"]["actions"]["act.motor"] == 1
    assert record["comparison_actions"]["act.motor"] == -1
    assert runtime.growth_trial["contexts"][command]["actions"]["act.motor"] == 1
    assert runtime.organ.step_index == 1  # The offline choice never executes.
    result = runtime.feedback("paired", command, target, comparison_value=-target,
                              authority="owner", search=False)["rewrite"]
    assert result["accepted"] is retained and not result["certified"]
    assert result["baseline_score"] == str(-target) and result["trial_score"] == str(target)
    assert result["comparison_feedbacks"] == 1
    assert result["neutral"] is (target == 0)
    assert result["observed_improvement"] is (target == 1)
    if worse_prediction:
        assert Fraction(result["trial_loss"]) > Fraction(result["baseline_loss"])
    else:
        assert result["trial_loss"] == result["baseline_loss"]
    assert runtime.core.step_index == 1
    assert runtime.core.ensure_experience()["updates"] > 0
    assert runtime.core.last_actions["act.motor"] == 1
    assert runtime.core.rules["selection"][0] == ["const", 0, 1 if retained else -1]
    evaluations = [event["payload"] for event in runtime.core.all_events() if event["type"] == "evaluation"]
    assert len(evaluations) == 1 and evaluations[0]["value"] == target
    assert evaluations[0]["comparison_value"] == -target
    assert runtime.core.growth_state["recent"][-1]["before"] == -target
    assert runtime.core.growth_state["recent"][-1]["after"] == target


def test_comparison_score_restores_and_cannot_be_replaced(tmp_path, monkeypatch):
    runtime = born(tmp_path)
    selection_trial(runtime, monkeypatch)
    runtime.save_checkpoint()
    runtime.develop(trial_feedbacks=2)
    command = runtime.tick()["command_id"]
    runtime.feedback("paired", command, -1, comparison_value=1, authority="owner", search=False)
    runtime.save_checkpoint()
    restored = born(tmp_path, authorize_goal=False)
    assert restored.restore_latest()
    assert restored.state_dict() == runtime.state_dict()
    before = restored.state_digest()
    for changed in (0, None):
        with pytest.raises(GateError, match="evaluation identity conflict"):
            restored.feedback("paired", command, -1, comparison_value=changed,
                              authority="owner", search=False)
    assert restored.state_digest() == before
    assert restored.feedback("paired", command, -1, comparison_value=1,
                             authority="owner", search=False)["status"] == "ALREADY_SETTLED"
    command = restored.tick()["command_id"]
    result = restored.feedback("next", command, -1, comparison_value=1,
                               authority="owner", search=False)["rewrite"]
    assert result["status"] == "TRIAL_REVERTED"
    assert result["baseline_score"] == "2" and result["trial_score"] == "-2"
    assert result["comparison_feedbacks"] == 2 and restored.organ.step_index == 2


@pytest.mark.parametrize("authorization", ["goal", "contract"])
def test_trial_new_feedback_channel_settles_and_survives_withdrawal(monkeypatch, authorization):
    runtime = born()
    original_nodes = runtime.core.node_count
    runtime.core.prediction_weights["obs.signal"] = [0.0] * original_nodes

    def offer(core, contract):
        core.search_cursor += 1
        return core.propose_rewrite([
            {"op": "add_node"},
            {"op": "parameter", "field": "prediction_bias", "key": "obs.signal", "value": 1},
        ], source="fixed_grammar")

    monkeypatch.setattr(SeedCore, "next_rewrite", offer)
    assert runtime.develop(trial_feedbacks=1)["status"] == "TRIAL_STARTED"
    assert runtime.core.node_count == original_nodes + 1
    goal = GoalSpec.feedback(feedback_channel="evaluation.changed")
    if authorization == "goal":
        runtime.set_goal(goal, authority="owner")
    else:
        runtime.authorize_contract(FiniteContract(
            [{"inputs": {}, "outputs": {goal.result_channel: 0}}],
            entry="prediction", goal=goal.state_dict()))

    command = runtime.tick()["command_id"]
    context = runtime.records[command]["context"]
    baseline = SeedCore.from_state_dict(runtime.growth_trial["baseline"])
    baseline_context = runtime.growth_trial["contexts"][command]
    assert goal.result_channel in baseline.result_channels
    assert len(baseline.prediction_weights[goal.result_channel]) == original_nodes
    assert len(runtime.core.prediction_weights[goal.result_channel]) == original_nodes + 1
    base_prediction = baseline._predict(baseline_context["actions"], baseline_context)[goal.result_channel]
    trial_prediction = runtime.core._predict(context["actions"], context)[goal.result_channel]
    score = 0
    # Include the actual sensory-result loss accumulated before this feedback.
    assert (float(Fraction(runtime.growth_trial["trial_loss"])) + trial_prediction ** 2
            > float(Fraction(runtime.growth_trial["baseline_loss"])) + base_prediction ** 2)
    receipt = runtime.feedback("changed.score", command, score, authority="owner", search=False)
    assert receipt["rewrite"]["status"] == "TRIAL_REVERTED"
    assert runtime.core.node_count == original_nodes and runtime.growth_trial is None
    assert goal.result_channel in runtime.core.result_channels
    assert runtime.core.prediction_bias[goal.result_channel] != baseline.prediction_bias[goal.result_channel]
    assert runtime.evaluations["changed.score"]["command_id"] == command
    assert runtime.core.ensure_experience()["updates"] > 0


@pytest.mark.parametrize("phase", ["think", "action"])
def test_trial_comparison_reads_the_same_real_event_prefix(monkeypatch, phase):
    runtime = born()
    constant_prediction(monkeypatch, 1)
    runtime.develop(trial_feedbacks=1)
    snapshots = []
    method = "compute" if phase == "think" else "experience_observe_action"
    original = getattr(SeedCore, method)
    def record_history(core, *args, **kwargs):
        snapshots.append(core.all_events())
        return original(core, *args, **kwargs)
    monkeypatch.setattr(SeedCore, method, record_history)
    if phase == "think":
        runtime.think()
    else:
        runtime.tick()
    assert len(snapshots) == 2
    assert snapshots[0] == snapshots[1]
    assert snapshots[0][-1]["type"] == ("clock" if phase == "think" else "action.result")


@pytest.mark.parametrize("code,fuel,status", [
    ([["invalid"]], 8, "Invalid"),
    ([["const", 0, 0]] + [["emit", f"many.{i}", 0] for i in range(257)], 300, "MemoryLimit"),
    ([["jump", 0]], 8, "Timeout"),
])
def test_internal_trial_failure_withdraws_but_timeout_keeps_continuation(monkeypatch, code, fuel, status):
    runtime = born()
    original = copy.deepcopy(runtime.core.nodes[0].program)
    def offer(core, contract):
        core.search_cursor += 1
        return core.propose_rewrite([{"op": "program", "node": 0, "code": code}],
                                    source="fixed_grammar")
    monkeypatch.setattr(SeedCore, "next_rewrite", offer)
    assert runtime.develop(trial_feedbacks=1)["status"] == "TRIAL_STARTED"
    before = runtime.remaining_budget
    receipt = runtime.think(fuel=fuel)
    unit = Fraction(str(runtime.core.config.tick_cost)) * (
        1 + Fraction(fuel, runtime.core.config.machine_fuel))
    assert before - runtime.remaining_budget == 2 * unit
    if status == "Timeout":
        assert receipt["status"] == "Timeout"
        assert runtime.growth_trial is not None and "trial_failure" not in receipt
        assert not runtime.core.nodes[0].machine_state["halted"]
        assert runtime.core.growth_state.get("attempts", 0) == 0
    else:
        assert receipt["trial_failure"]["failure"]["type"] == status
        assert receipt["trial_failure"]["status"] == "TRIAL_REVERTED"
        assert runtime.growth_trial is None and runtime.core.nodes[0].program == original
        assert runtime.core.growth_state["attempts"] == 1
        assert not runtime.core.growth_state["accepted"]
        assert [event["type"] for event in runtime.core.all_events()][-2:] == ["clock", "growth"]


@pytest.mark.parametrize("phase", ["receive", "action"])
def test_failed_experience_trial_keeps_acquired_data_and_can_change_body(monkeypatch, phase):
    runtime = born(organ=CharacterOrgan() if phase == "receive" else None)
    def offer(core, contract):
        core.search_cursor += 1
        return core.propose_rewrite([{"op": "experience_program", "code": [
            ["const", 0, -1], ["emit", "p.0", 0], ["halt"]]}], source="fixed_grammar")
    monkeypatch.setattr(SeedCore, "next_rewrite", offer)
    runtime.develop(trial_feedbacks=1)
    if phase == "receive":
        receipt = runtime.receive(payload=[97, 98, 99], authority="owner")
        assert receipt["trial_failure"]["status"] == "TRIAL_REVERTED"
        assert receipt["learned_symbols"] == 3
        assert runtime.core.all_events()[-1]["type"] == "input.accepted"
    else:
        command = runtime.tick()
        assert command["effects"] == {"obs.signal": 0.0}
        assert runtime.organ.step_index == 1 and runtime.pending_effect is None
        runtime.feedback("after.failure", command["command_id"], 0,
                         authority="owner", search=False)
    assert runtime.growth_trial is None
    assert runtime.core.ensure_experience().get("program") is None
    assert runtime.core.ensure_experience()["updates"] > 0
    runtime.develop(trial_feedbacks=1)
    runtime.attach_organ(ChoiceOrgan(), authority="owner")
    assert runtime.growth_trial is None
    assert runtime.tick()["effects"] == {"context": 0.0}


def test_trial_and_original_context_restore_at_actual_action_boundary(tmp_path, monkeypatch):
    runtime = born(tmp_path)
    constant_prediction(monkeypatch, 1)
    runtime.develop(trial_feedbacks=2)
    command = runtime.tick()["command_id"]
    runtime.save_checkpoint()
    restored = born(tmp_path, authorize_goal=False)
    assert restored.restore_latest()
    assert restored.state_dict() == runtime.state_dict()
    restored.feedback("one", command, -1, authority="owner")
    assert restored.growth_trial["feedbacks"] == 1
    assert restored.growth_trial["expected_feedbacks"] == 2


def test_feedback_settles_when_only_growth_budget_is_exhausted(monkeypatch):
    runtime = born()
    constant_prediction(monkeypatch, 1)
    command = runtime.tick()["command_id"]
    before = runtime.remaining_budget
    receipt = runtime.feedback("limited", command, -1, authority="owner", resource_limit="1/4")
    assert receipt["status"] == "SETTLED"
    assert receipt["rewrite"]["status"] == "INSUFFICIENT_BUDGET"
    assert runtime.remaining_budget == before - Fraction(1, 4)
    assert runtime.records[command]["evaluation"] == "limited"
    assert runtime.growth_trial is None


def test_life_opportunities_continue_same_core_and_respect_call_budget(monkeypatch):
    runtime = born()
    constant_prediction(monkeypatch, 1)
    before_step = runtime.core.step_index
    before = runtime.remaining_budget
    result = runtime.run_life(opportunities=8, resource_limit="2")
    assert 0 < result["opportunities"] < 8
    assert before - runtime.remaining_budget <= 2
    assert runtime.core.step_index == before_step
    assert any(event["type"] == "clock" for event in runtime.core.all_events())
    assert runtime.halted is None


def causal_state(runtime):
    point = [{"mass": "1", "answer": "seen"}]
    model = {"code": {"program": [], "fuel": 1, "capacity": 0},
             "default": {phase: point for phase in (
                 "schedule", "observe", "execute", "check", "settle", "query")},
             "member": {"kernel": "data-only-causal-port/1",
                        "capability": sha256_json(runtime.spec.state_dict())}}
    prior = PriorSpec(sha256_json(runtime.spec.state_dict()), model,
                      models=[model], weights=["1"])
    return {"prior": prior.state_dict(), "quantum": FutureQuantum(models=1).state_dict(),
            "authority": "owner", "anchor": 0, "anchor_digest": sha256_json([]),
            "journal": [{"prefix": 1, "request": {"kind": "observe"}, "answer": "seen"}]}


def test_strict_continuation_replaces_active_trial_but_keep_preserves_it(monkeypatch):
    runtime = born()
    constant_prediction(monkeypatch, 0)
    runtime.develop(trial_feedbacks=2)
    state = causal_state(runtime)
    state["quantum"] = FutureQuantum(models=1, instructions=1).state_dict()
    runtime._commit(advance=False, protected={"future": state})
    before = runtime.state_dict()
    proposal = runtime.core.propose_rewrite([{"op": "add_node"}], source="fixed_grammar")
    kept = future._start(runtime, proposal, False, future._Oracle([]))
    rewritten = future._start(runtime, proposal, True, future._Oracle([]))
    assert kept.growth_trial == runtime.growth_trial
    assert kept.core.state_dict() == runtime.core.state_dict()
    assert rewritten.growth_trial is None and "growth_trial" not in rewritten.state_dict()
    assert rewritten.core.node_count == runtime.core.node_count + 1
    assert runtime.state_dict() == before


def test_likelihood_append_reuses_old_factors_but_replaced_prefix_recomputes(monkeypatch):
    runtime = born()
    runtime.future = causal_state(runtime)
    calls = []
    def kernel(model, request, history):
        calls.append((len(history["events"]), len(history["causal"])))
        return [(Fraction(1), "seen")]
    monkeypatch.setattr(future, "_kernel", kernel)
    runtime._commit(advance=False)
    assert calls == [(1, 0)]
    staged = runtime.core.clone()
    runtime._event(staged, "clock", {}, "clock")
    runtime._commit(core=staged)
    assert calls == [(1, 0)]
    runtime._causal_pending = [{"prefix": len(runtime.core._history_view()),
                                "request": {"kind": "observe"}, "answer": "seen"}]
    runtime._commit(advance=False)
    assert len(calls) == 2
    staged = runtime.core.clone()
    first = thaw_json(staged.events[0])
    first["payload"]["changed"] = True
    staged.events[0] = first
    runtime._commit(core=staged, advance=False)
    assert len(calls) == 4
    assert runtime.future["likelihood"]["values"] == ["1"]


def test_growth_baseline_reuse_matches_cold_load_and_restart(tmp_path, monkeypatch):
    constant_prediction(monkeypatch, 1)
    warm = born(tmp_path / "warm", organ=CharacterOrgan())
    cold = born(tmp_path / "cold", organ=CharacterOrgan())
    for runtime in (warm, cold):
        runtime.develop(trial_feedbacks=2)
    assert warm.state_dict() == cold.state_dict()
    for index in range(2):
        for runtime in (warm, cold):
            if runtime is cold:
                runtime._growth_baseline_cache = None
            runtime.receive(payload=[65 + index], lesson_id=f"byte.{index}", authority="owner")
        assert warm.state_dict() == cold.state_dict()
        for runtime in (warm, cold):
            if runtime is cold:
                runtime._growth_baseline_cache = None
            command = runtime.tick()["command_id"]
            if runtime is cold:
                runtime._growth_baseline_cache = None
            runtime.feedback(f"score.{index}", command, -1, authority="owner", search=False)
        assert warm.state_dict() == cold.state_dict()
        if index == 0:
            warm.save_checkpoint()
            restored = born(tmp_path / "warm", organ=CharacterOrgan(), authorize_goal=False)
            assert restored.restore_latest()
            assert restored.state_dict() == warm.state_dict()
            warm = restored
    assert warm.growth_trial is None
    assert warm.rewrite_status["status"] == "TRIAL_REVERTED"


def test_failed_commit_does_not_install_staged_baseline(tmp_path, monkeypatch):
    constant_prediction(monkeypatch, 1)
    runtime = born(tmp_path, organ=CharacterOrgan())
    runtime.develop(trial_feedbacks=2)
    before = runtime.state_dict()
    def fail(*args, **kwargs):
        raise OSError("interrupted persistence")
    with monkeypatch.context() as patch:
        patch.setattr(runtime.checkpoints, "commit", fail)
        with pytest.raises(OSError, match="interrupted persistence"):
            runtime.receive(payload=[65], authority="owner")
    assert runtime.state_dict() == before
    trial, baseline = runtime._growth_baseline()
    expected = SeedCore.from_state_dict(trial["baseline"])
    runtime._copy_life(runtime.core, expected)
    assert baseline.state_dict() == expected.state_dict()
    runtime.receive(payload=[65], authority="owner")
    assert runtime.growth_trial["feedbacks"] == 0


def test_likelihood_prior_replacement_and_restart_do_not_trust_old_basis(tmp_path, monkeypatch):
    runtime = born(tmp_path)
    initial_future = causal_state(runtime)
    calls = []
    def kernel(model, request, history):
        calls.append(True)
        return [(Fraction(1), "seen")]
    monkeypatch.setattr(future, "_kernel", kernel)
    runtime._commit(advance=False, protected={"future": initial_future})
    replacement = thaw_json(runtime.future)
    replacement["prior"]["models"][0]["code"]["fuel"] = 2
    runtime._commit(advance=False, protected={"future": replacement})
    assert len(calls) == 2
    runtime.save_checkpoint()
    restored = born(tmp_path, authorize_goal=False)
    assert restored.restore_latest()
    assert len(calls) == 3
    restored._commit(advance=False)
    assert len(calls) == 3
