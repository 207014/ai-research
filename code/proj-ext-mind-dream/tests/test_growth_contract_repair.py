"""Cross-module live growth, real choice origins and pure rule reuse."""

from dataclasses import replace
from fractions import Fraction

import pytest

from mind_seed import BirthSpec, CoreConfig, GoalSpec, SeedCore, SeedRuntime, ToySignalOrgan
import mind_seed.core as core_module
from mind_seed.machine import ExecutionProof, ProofError, execute
from mind_seed.schema import canonical_bytes, thaw_json
from scripts.teach import selection_origin, stats


def core():
    return SeedCore(CoreConfig(initial_nodes=2, initial_edges=1, exploration=0))


def runtime(path=None, *, exploration=0, authorize=True):
    c = core()
    c.config = replace(c.config, exploration=exploration)
    organ = ToySignalOrgan(drift=0, action_gain=0)
    r = SeedRuntime(c, organ, budget=100, checkpoint_dir=path,
                    birth=BirthSpec.local(organ.describe(), c.config, budget=100))
    if authorize:
        r.set_goal(GoalSpec.feedback(), authority="owner")
    return r


def offer(monkeypatch, operations):
    def generate(c, contract):
        c.search_cursor += 1
        return c.propose_rewrite(operations, source="fixed_grammar")
    monkeypatch.setattr(SeedCore, "next_rewrite", generate)


def test_no_change_candidate_does_not_open_trial(monkeypatch):
    r = runtime()
    old_cursor, old_rewrites = r.core.search_cursor, r.core.rewrite_count
    old_budget = r.remaining_budget
    offer(monkeypatch, [{"op": "parameter", "field": "prediction_bias",
                         "key": "obs.signal", "value": r.core.prediction_bias["obs.signal"]}])
    result = r.develop()
    assert result["status"] == "NO_CHANGE" and not result["accepted"]
    assert not result["certified"] and r.growth_trial is None
    assert r.core.search_cursor == old_cursor + 1 and r.core.rewrite_count == old_rewrites
    assert old_budget - r.remaining_budget == Fraction(str(r.core.config.tick_cost))
    assert r.core.growth_state["recent"][-1]["reason"] == "NO_CHANGE"


def test_small_real_change_still_gets_trial(monkeypatch):
    r = runtime()
    offer(monkeypatch, [{"op": "parameter", "field": "prediction_bias",
                         "key": "obs.signal", "value": 1e-12}])
    assert r.develop()["status"] == "TRIAL_STARTED"
    assert r.core.prediction_bias["obs.signal"] == 1e-12


def test_same_values_reconnected_edge_is_not_no_change(monkeypatch):
    r = runtime()
    edge = r.core.edges[0]
    offer(monkeypatch, [{"op": "disconnect", "source": edge.source, "target": edge.target},
                         {"op": "connect", "source": edge.source, "target": edge.target,
                          "weight": edge.weight}])
    assert r.develop()["status"] == "TRIAL_STARTED"
    assert None in r.core.parameter_layout


def test_empty_selection_is_birth_control():
    c = core()
    c.rules["selection"] = [["input", 0, "step"], ["halt"]]
    c.tick({"obs.signal": 0})
    assert c.last_selection["policy"] == "birth"
    assert set(c.last_selection["channel_origins"].values()) == {"birth_neutral"}
    assert selection_origin(c.last_selection) == {"exploring": False, "origin_known": True, "forced": False}


def test_selection_override_removes_birth_sample_origin():
    c = core()
    c.config = replace(c.config, exploration=1)
    c.rules["selection"] = [["const", 0, .25], ["emit", "action.act.motor", 0], ["halt"]]
    c.tick({"obs.signal": 0})
    assert c.last_actions == {"act.motor": .25}
    assert c.last_selection["birth_sampled_channels"] == []
    assert c.last_selection["channel_origins"] == {"act.motor": "selection"}
    assert selection_origin(c.last_selection)["exploring"] is None


def test_wide_and_forced_origins_are_not_goal_choices():
    c = core()
    c.tick({"obs.signal": 0}, goals={"obs.signal": 1},
           action_values={"act.motor": tuple(i / 5000 for i in range(5001))})
    assert c.last_selection["channel_origins"] == {"act.motor": "birth_wide_sample"}
    assert selection_origin(c.last_selection)["exploring"] is True
    c.learn({"obs.signal": 0})
    c.tick({"obs.signal": 0}, forced_actions={"act.motor": -.25})
    assert c.last_selection["channel_origins"] == {"act.motor": "forced"}
    row = {"exploring": None, "origin_known": True, "forced": True,
           "exact": False, "correct_bits": 0, "output": None, "selection": c.last_selection}
    assert stats([row])["forced"]["count"] == 1
    assert stats([row])["core_controlled"]["count"] == 0


def test_trial_shared_samples_are_diagnostic_only(monkeypatch):
    r = runtime(exploration=1)
    offer(monkeypatch, [{"op": "parameter", "field": "prediction_bias", "key": "obs.signal", "value": .25}])
    r.develop(trial_feedbacks=1)
    command = r.tick()["command_id"]
    record = r.records[command]
    assert record["context"]["actions"] == record["comparison_actions"]
    result = r.feedback("paired", command, 0, comparison_value=0,
                        authority="owner", search=False)["rewrite"]
    assert result["status"] == "TRIAL_RETAINED" and result["neutral"]
    assert result["selection_comparison"]["shared_sample_only"] == 1
    assert result["selection_comparison"]["origin_unknown"] == 0
    assert result["feedbacks"] == 1 and not result["observed_improvement"]


def test_old_trial_does_not_invent_past_origins(monkeypatch):
    r = runtime(exploration=1)
    offer(monkeypatch, [{"op": "parameter", "field": "prediction_bias", "key": "obs.signal", "value": .25}])
    r.develop(trial_feedbacks=2)
    command = r.tick()["command_id"]
    r.feedback("one", command, 0, comparison_value=0, authority="owner", search=False)
    trial = thaw_json(r.growth_trial)
    trial.pop("selection_comparison")
    prior_samples = trial["samples"]
    r.growth_trial = trial
    command = r.tick()["command_id"]
    result = r.feedback("two", command, 0, comparison_value=0, authority="owner", search=False)["rewrite"]
    comparison = result["selection_comparison"]
    assert comparison["prior_samples_unknown"] == prior_samples
    assert comparison["compared_actions"] == comparison["shared_sample_only"] == 1


def test_new_trial_discards_prior_comparison_origin(monkeypatch):
    r = runtime(exploration=1)
    command = r.tick()["command_id"]
    # An unscored command can outlive a previous trial's comparison.
    r.records = thaw_json(r.records)
    r.records[command]["comparison_selection"] = thaw_json(r.records[command]["selection"])
    offer(monkeypatch, [{"op": "parameter", "field": "prediction_bias", "key": "obs.signal", "value": .25}])
    r.develop(trial_feedbacks=1)
    assert "comparison_selection" not in r.records[command]
    result = r.feedback("predates", command, 0, comparison_value=0,
                        authority="owner", search=False)["rewrite"]
    assert result["selection_comparison"]["origin_unknown"] == 1
    assert result["selection_comparison"]["shared_sample_only"] == 0


def count_rule_calls(monkeypatch):
    calls = []
    original = core_module.execute
    def counted(*args, **kwargs):
        calls.append(dict(args[1]))
        return original(*args, **kwargs)
    monkeypatch.setattr(core_module, "execute", counted)
    return calls


def test_rule_cache_only_reuses_equal_static_reads(monkeypatch):
    c = core()
    c.rules["prediction"] = [["input", 0, "state.7"], ["emit", "obs.signal", 0], ["halt"]]
    calls = count_rule_calls(monkeypatch)
    run = c._prepare_rule("prediction", {"state.7": .25})
    for i in range(512):
        result = run({"action.act.motor": i / 512})
        assert Fraction(result["obs.signal"]) == Fraction(1, 4)
        result["obs.signal"] = "999"
    assert len(calls) == 1
    c.rules["prediction"] = [["input", 0, "action.act.motor"], ["emit", "obs.signal", 0], ["halt"]]
    run = c._prepare_rule("prediction", {})
    for value in (-1, 1, -1, 1):
        assert Fraction(run({"action.act.motor": value})["obs.signal"]) == value
    assert len(calls) == 3


def test_dynamic_input_disables_rule_cache(monkeypatch):
    c = core()
    c.rules["prediction"] = [["const", 0, 1], ["input", 1, [0]], ["emit", "obs.signal", 1], ["halt"]]
    calls = count_rule_calls(monkeypatch)
    run = c._prepare_rule("prediction", {"1": .5})
    assert run({}) == run({})
    assert len(calls) == 2


def test_rule_cache_keeps_input_encoding_limit():
    c = core()
    c.rules["prediction"] = [["const", 0, 1], ["emit", "obs.signal", 0], ["halt"]]
    run = c._prepare_rule("prediction", {"base": 0})
    assert run({})["obs.signal"] == "1"
    with pytest.raises(ValueError, match="machine input encoding exceeds capacity"):
        run({"unread": "x" * 262144})


def test_rule_cache_keeps_context_and_extra_override(monkeypatch):
    c = core()
    c.rules["prediction"] = [["context_size", 0], ["emit", "obs.signal", 0], ["halt"]]
    first = c._prepare_rule("prediction", {})
    before = first({})
    c.memory["remembered"] = "a" * 100
    second = c._prepare_rule("prediction", {})
    assert first({}) == before
    assert int(second({})["obs.signal"]) > int(before["obs.signal"])
    c.rules["prediction"] = [["input", 0, "key"], ["emit", "obs.signal", 0], ["halt"]]
    run = c._prepare_rule("prediction", {"key": .25})
    assert Fraction(run({"key": .5})["obs.signal"]) == Fraction(1, 2)
    assert Fraction(run({})["obs.signal"]) == Fraction(1, 4)


def test_proof_execution_keeps_witnesses():
    c = core()
    c.rules["prediction"] = [["input", 0, "key"], ["emit", "obs.signal", 0], ["halt"]]
    with ExecutionProof() as producer:
        run = c._prepare_rule("prediction", {"key": 1})
        assert run({"extra": 0}) == run({"extra": 1})
    assert len(producer.witnesses) == 2
    with ExecutionProof(producer.witnesses):
        run = c._prepare_rule("prediction", {"key": 1})
        run({"extra": 0})
        run({"extra": 1})
    with pytest.raises(ProofError):
        with ExecutionProof(producer.witnesses):
            c._prepare_rule("prediction", {"key": 2})({"extra": 0})


def test_trial_restore_keeps_layout_and_one_feedback(tmp_path, monkeypatch):
    r = runtime(tmp_path)
    offer(monkeypatch, [{"op": "add_node"}])
    r.develop(trial_feedbacks=2)
    first = r.tick()["command_id"]
    r.feedback("one", first, 0, comparison_value=0, authority="owner", search=False)
    assert r.growth_trial["feedbacks"] == 1
    r.save_checkpoint()
    saved = canonical_bytes(r.state_dict())
    restored = runtime(tmp_path, authorize=False)
    assert restored.restore_latest()
    assert canonical_bytes(restored.state_dict()) == saved
    before_budget = restored.remaining_budget
    restored.feedback("one", first, 0, comparison_value=0, authority="owner", search=False)
    assert restored.remaining_budget == before_budget
    second = restored.tick()["command_id"]
    result = restored.feedback("two", second, 0, comparison_value=0, authority="owner", search=False)["rewrite"]
    assert result["feedbacks"] == 2 and restored.core.step_index == 2
    assert len(restored.evaluations) == 2 and restored.core.node_count == 3
    SeedCore.from_state_dict(restored.core.state_dict())


def test_running_learning_keeps_original_input_binding():
    c = core()
    c.add_result_channel("evaluation")
    c.learning_program = [["input", 0, "error.obs.signal"], ["emit", "learn.default", 0], ["halt"]]
    c.learning_inputs = {"error.obs.signal": 1, "saved": 9}
    c.learning_state = execute(c.learning_program, c.learning_inputs, fuel=1).state
    saved_inputs = dict(c.learning_inputs)
    context = {"states": [0] * c.node_count, "previous": [0] * c.node_count,
               "observations": {"obs.signal": 0}, "actions": {"act.motor": 0}}
    d = SeedCore.from_state_dict(c.state_dict())
    d.learn_result(context, {"evaluation": 1})
    assert d.learning_inputs == saved_inputs and d.learning_state["halted"]


def test_memory_scope_guard_preserves_explicit_zero():
    from mind_seed.core import _guard_program
    c = core()
    c.rules["memory"] = [["const", 0, 0], ["emit", "w.seed", 0], ["halt"]]
    assert c.memory_policy()["seed"] == 0
    c.rules["memory"] = _guard_program(c.rules["memory"], "call.retention")
    assert c.memory_policy()["seed"] == 1
    assert c.memory_decider()([(1, 0, 0)]) == [True]


def test_learning_target_guard_does_not_overwrite_feedback():
    from mind_seed.core import _guard_program
    c = core()
    c.add_result_channel("evaluation")
    slot = c.parameter_layout.index(["prediction_bias", "evaluation"])
    c.learning_program = _guard_program([
        ["const", 0, 0], ["emit", f"set.{slot}", 0], ["halt"]], "target.present.obs.signal")
    context = {"states": [0] * c.node_count, "previous": [0] * c.node_count,
               "observations": {"obs.signal": 0}, "actions": {"act.motor": 0}}
    c.learn_result(context, {"evaluation": 1})
    assert c.prediction_bias["evaluation"] > 0
    assert c.learning_inputs["target.present.evaluation"] == 1
    assert c.learning_inputs["target.present.obs.signal"] == 0
