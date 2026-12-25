"""Open growth uses one finite Core, its real feedback and executable programs."""

import json
import math
from itertools import product

import pytest

from mind_seed import CoreConfig, SeedCore
from mind_seed import experience
from mind_seed.core import GROWTH_RECENT
from mind_seed.machine import number
from mind_seed.schema import canonical_bytes, capacity_contract


def core(**kwargs):
    return SeedCore(CoreConfig(initial_nodes=2, initial_edges=2, exploration=0, **kwargs))


def test_experience_uses_exact_remaining_capacity_without_legacy_fraction():
    subject = core(memory_capacity=128)
    model = subject.ensure_experience()
    model["budget_share"] = "1/4"
    subject.memory["other"] = "a" * 200
    total = subject.config.memory_capacity * capacity_contract()["memory_bytes_per_unit"]
    overhead = len(canonical_bytes(subject.memory)) - len(canonical_bytes(model))
    assert subject.experience_budget_bytes() == total - overhead
    assert subject.experience_budget_bytes() > total * 3 / 4
    before = subject.experience_budget_bytes()
    subject.memory["other"] += "b" * 100
    assert subject.experience_budget_bytes() == before - 100
    restored = SeedCore.from_state_dict(subject.state_dict())
    assert restored.experience_budget_bytes() == subject.experience_budget_bytes()


@pytest.mark.parametrize("with_model", [False, True])
@pytest.mark.parametrize("memory_capacity", [128, 65536])
def test_experience_budget_matches_full_encoding(with_model, memory_capacity):
    subject = core(memory_capacity=memory_capacity)
    subject.memory["other"] = {"字节": ["汉字", "\"", 1.5, None]}
    if with_model:
        subject.ensure_experience()
    memory = {**subject.memory, "experience_model": subject.memory.get("experience_model")}
    state = subject.state_dict()
    state["memory"] = memory
    learner = len(canonical_bytes(memory["experience_model"]))
    expected = max(0, min(
        subject.config.memory_capacity * capacity_contract()["memory_bytes_per_unit"]
        - len(canonical_bytes(memory)) + learner,
        subject.config.encoding_capacity - len(canonical_bytes(state)) + learner))
    assert subject.experience_budget_bytes() == expected


def test_grammar_interleaves_categories_before_large_parameter_families(monkeypatch):
    subject = core()
    subject.ensure_experience()
    subject.rules["selection"] = [["halt"]]
    monkeypatch.setattr(subject, "propose_rewrite", lambda operations, **kwargs: operations)
    # 512 persistent cursor positions cover two rounds of every category;
    # parameter cardinality does not enter the category scheduling formula.
    operations = [op for index in range(4, 512, 8)
                  for op in subject._grammar_rewrite(index)]
    kinds = {op["op"] for op in operations}
    assert {"learning", "parameter", "connect", "disconnect", "add_node",
            "delete_node", "memory", "program", "learning_program", "rule",
            "experience", "experience_program"} <= kinds
    assert {"prediction", "selection", "proposal", "memory"} <= {
        op["name"] for op in operations if op["op"] == "rule"}
    assert any(op.get("code") and any(ins[0] == "emit" and str(ins[1]).startswith("explore.")
                                     for ins in op["code"])
               for op in operations if op["op"] == "rule")


def test_real_growth_feedback_is_bounded_persistent_and_shared_with_vm():
    subject = core()
    proposal = subject.propose_rewrite([{"op": "add_node"}])
    for index in range(GROWTH_RECENT + 3):
        subject.record_growth_result(proposal, accepted=index % 2 == 0,
                                     reason="TRIAL_RETAINED" if index % 2 == 0 else "TRIAL_REVERTED",
                                     before_score=-1, after_score=-0.5, cost=0.25)
    assert subject.growth_state["attempts"] == GROWTH_RECENT + 3
    assert len(subject.growth_state["recent"]) == GROWTH_RECENT
    assert subject.growth_state["categories"]["nodes"]["delta"] == 0.5 * (GROWTH_RECENT + 3)
    restored = SeedCore.from_state_dict(subject.state_dict())
    assert restored.state_dict() == subject.state_dict()
    restored.rules["selection"] = [["input", 0, "growth.last.delta"],
                                    ["emit", "action.act.motor", 0], ["halt"]]
    assert number(restored._rule("selection", {})["action.act.motor"]) == number("1/2")
    restored.tick({"obs.signal": 0})
    assert restored.last_actions["act.motor"] == 0.5
    assert restored.growth_inputs()["resource.memory_used"] == len(canonical_bytes(restored.memory))


def test_growth_feedback_changes_the_same_proposal_program():
    subject = core(machine_fuel=512)
    first = [{"op": "memory", "key": "scratch", "value": 0}]
    second = [{"op": "memory", "key": "scratch", "value": 1}]
    def emit(value):
        result = []
        for index, byte in enumerate(json.dumps(value, separators=(",", ":")).encode()):
            result += [["const", 1, byte], ["emit", f"rewrite.{index}", 1]]
        return result + [["halt"]]
    second_code, first_code = emit(second), emit(first)
    subject.rules["proposal"] = [["input", 0, "growth.last.accepted"],
                                  ["jz", 0, 2 + len(second_code)]] + second_code + first_code
    before = subject.next_rewrite(None)
    assert before.operations == first
    subject.record_growth_result(before, accepted=True, reason="TRIAL_RETAINED",
                                 before_score=-1, after_score=-0.25)
    subject.search_cursor = 0
    after = subject.next_rewrite(None)
    assert after.operations == second
    assert after.source == "proposal_rule"


def test_selection_sees_birth_exploration_and_owns_final_sampling():
    subject = core()
    from dataclasses import replace
    subject.config = replace(subject.config, exploration=1)
    subject.rules["selection"] = [["input", 0, "current.act.motor"],
                                  ["emit", "action.act.motor", 0], ["halt"]]
    limits = {"act.motor": (-1.0, 1.0)}
    samples = {"sample.unit": 0.25, "sample.act.motor": 1.0}
    assert subject._choose_actions({}, limits, samples=samples) == {"act.motor": 1.0}
    subject.rules["selection"] = [["const", 0, -1], ["emit", "action.act.motor", 0], ["halt"]]
    assert subject._choose_actions({}, limits, samples=samples) == {"act.motor": -1.0}
    subject.config = replace(subject.config, exploration=0)
    subject.rules["selection"] = [["input", 0, "explore.rate"],
                                  ["emit", "explore.act.motor", 0], ["halt"]]
    assert subject._choose_actions({}, limits, samples=samples) == {"act.motor": 1.0}
    assert subject.last_selection["program_sampled_channels"] == ["act.motor"]
    # Finite action sets are sampled as admitted values, never interval noise.
    actual = subject._action_samples(limits, {"act.motor": (-1, 1)})
    assert actual["sample.act.motor"] in (-1, 1)


def test_choice_reuses_default_dot_products_exactly_and_keeps_prediction_rules(monkeypatch):
    subject = SeedCore(CoreConfig(initial_nodes=2, initial_edges=2, exploration=0),
                       prediction_channels=("obs.a", "obs.b"),
                       action_channels=("act.a", "act.b"))
    subject.nodes[0].state = 0.25
    subject.nodes[1].state = -0.5
    subject.last_observations = {"obs.a": 1.0, "obs.b": -1.0}
    for channel in subject.output_channels:
        subject.prediction_bias[channel] = 1.0
        subject.prediction_weights[channel] = [4e-16, 0.0]
        subject.action_effects[channel] = {"act.a": 1e-16, "act.b": -1e-16}
        subject.conditional_effects[channel] = {
            "act.a": [4e-16, 0.0], "act.b": [-4e-16, 0.0]}
        subject.observation_effects[channel] = {"obs.a": -1.0, "obs.b": 0.0}
    limits = {"act.a": (-1.0, 1.0), "act.b": (-1.0, 1.0)}
    values = {key: (-1.0, 1.0) for key in limits}
    candidates = [dict(zip(limits, row)) for row in product(*values.values())]
    expected = [subject._predict(candidate) for candidate in candidates]

    class RecordingGoal:
        kind = "targets"

        def __init__(self):
            self.predictions = []

        def score(self, prediction):
            self.predictions.append(prediction)
            return 0  # Equal scores must keep the first declared combination.

    goal = RecordingGoal()
    chosen = subject._choose_actions({}, limits, goal, values)
    assert chosen == candidates[0]
    assert [{key: value.hex() for key, value in row.items()} for row in goal.predictions] == [
        {key: value.hex() for key, value in row.items()} for row in expected]

    subject.rules["prediction"] = ([["const", 0, 0], ["emit", "predict.default", 0],
                                    ["input", 0, "action.act.a"]]
                                   + [["emit", channel, 0] for channel in subject.output_channels]
                                   + [["halt"]])
    prediction_calls = []
    prepare = subject._prepare_rule

    def record_rule(name, inputs):
        run = prepare(name, inputs)
        if name != "prediction":
            return run
        def invoke(extra):
            prediction_calls.append(dict(extra))
            return run(extra)
        return invoke

    monkeypatch.setattr(subject, "_prepare_rule", record_rule)
    goal = RecordingGoal()
    chosen = subject._choose_actions({}, limits, goal, values)
    assert chosen == candidates[0]
    assert len(prediction_calls) == len(candidates)
    assert goal.predictions == [
        {channel: candidate["act.a"] for channel in subject.output_channels}
        for candidate in candidates]


def test_experience_program_rewrite_really_updates_private_memory_and_predicts():
    subject = core()
    code = [["load", 0, "n"], ["const", 1, 1], ["add", 0, 0, 1],
            ["store", "n", 0], ["const", 0, 1], ["emit", "p.0", 0], ["halt"]]
    candidate = subject.rewrite_candidate(subject.propose_rewrite([
        {"op": "experience_program", "code": code}]))
    model = candidate.ensure_experience()
    assert model["program_fuel"] == candidate.config.machine_fuel
    assert model["program_capacity"] == candidate.config.memory_capacity
    result = candidate.experience_observe_data(bytes([0, 0]), source="test")
    assert not any(entry.get("status") in ("MEMORY_BUDGET_EXCEEDED", "EXPERIENCE_PROGRAM_FAILED")
                   for entry in result)
    assert number(model["program_memory"]["n"]) == 2
    before_memory = dict(model["program_memory"])
    distribution = experience.predict(model, "data", {})
    assert distribution[0] == 1 and sum(distribution) == 1
    assert model["program_memory"] == before_memory
    restored = SeedCore.from_state_dict(candidate.state_dict())
    assert restored.ensure_experience()["program_memory"] == before_memory
    changed = candidate.rewrite_candidate(candidate.propose_rewrite([
        {"op": "experience_program", "code": [["halt"]]}]))
    assert changed.ensure_experience()["program_memory"] == before_memory


def test_prediction_and_learner_joint_candidate_has_real_gradient_path(monkeypatch):
    subject = core()
    monkeypatch.setattr(subject, "propose_rewrite", lambda operations, **kwargs: operations)
    group = next(operations for index in range(4, 256, 8)
                 if len(operations := subject._grammar_rewrite(index)) == 2)
    monkeypatch.undo()
    candidate = subject.rewrite_candidate(subject.propose_rewrite(group))
    candidate.tick({"obs.signal": 0}, forced_actions={"act.motor": 0})
    candidate.learn({"obs.signal": 0.5})
    assert candidate.prediction_bias["obs.signal"] == pytest.approx(candidate.config.learning_rate * 0.5)
    assert candidate._predict({"act.motor": 0})["obs.signal"] == pytest.approx(
        math.tanh(candidate.config.learning_rate * 0.5))


def test_learning_program_can_compose_birth_gradient_without_fake_vm_derivatives():
    subject = core()
    subject.rules.clear()
    subject.learning_program = [["const", 0, 1], ["emit", "learn.default", 0], ["halt"]]
    subject.tick({"obs.signal": 0}, forced_actions={"act.motor": 0})
    before = subject.prediction_bias["obs.signal"]
    subject.learn({"obs.signal": 0.5})
    assert subject.prediction_bias["obs.signal"] != before


@pytest.mark.parametrize("code,status", [
    ([["unknown"]], "Invalid"),
    ([["const", 0, 1], ["store", "first", 0], ["store", "second", 0], ["halt"]],
     "MemoryLimit"),
], ids=["invalid", "memory_limit"])
def test_learning_program_failure_is_explicit_without_default_gradient(code, status):
    subject = core(memory_capacity=1)
    subject = subject.rewrite_candidate(subject.propose_rewrite([
        {"op": "learning_program", "code": code}]))
    subject.tick({"obs.signal": 0}, forced_actions={"act.motor": 0})
    before = [container[key] for container, key in subject._parameters()]
    with pytest.raises(ValueError, match=f"learning computation returned {status}"):
        subject.learn({"obs.signal": 0.5})
    assert [container[key] for container, key in subject._parameters()] == before


def test_learning_timeout_continues_before_program_or_graph_replacement():
    subject = core(machine_fuel=2)
    code = [["const", 0, 1], ["const", 1, 0], ["emit", "set.0", 0], ["halt"]]
    subject = subject.rewrite_candidate(subject.propose_rewrite([
        {"op": "learning_program", "code": code}]))
    subject.tick({"obs.signal": 0}, forced_actions={"act.motor": 0})
    subject.learn({"obs.signal": 0})
    assert not subject.learning_state["halted"]
    replacement = {"op": "learning_program", "code": [["halt"]]}
    with pytest.raises(ValueError, match="unfinished learning computation"):
        subject.rewrite_candidate(subject.propose_rewrite([replacement]))
    with pytest.raises(ValueError, match="finish or migrate"):
        subject.rewrite_candidate(subject.propose_rewrite([{"op": "add_node"}]))
    subject.tick({"obs.signal": 0}, forced_actions={"act.motor": 0})
    subject.learn({"obs.signal": 0})
    assert subject.learning_state["halted"]
    assert subject.prediction_bias["obs.signal"] == 1
    changed = subject.rewrite_candidate(subject.propose_rewrite([replacement, {"op": "add_node"}]))
    assert changed.learning_program == [["halt"]]
    assert changed.node_count == subject.node_count + 1


def test_experience_configuration_rewrite_preserves_core_forgetting_veto(monkeypatch):
    subject = core()
    model = subject.ensure_experience()
    for value in range(4):
        experience.observe(model, "data", value, {"x": value},
                           policy={"singles": 1, "pairs": 0, "seed": 0})
    subject.rules["memory"] = ([["const", 0, -1]]
                               + [["emit", f"mem.{index}.keep", 0] for index in range(16)]
                               + [["halt"]])
    budget = experience.memory_bytes(model) - 1
    monkeypatch.setattr(SeedCore, "experience_budget_bytes", lambda self: budget)
    candidate = subject.rewrite_candidate(subject.propose_rewrite([
        {"op": "experience", "field": "alpha", "value": "3/4"}]))
    assert candidate.memory["experience_model"] == {**model, "alpha": 0.75}


def test_core_world_model_data_is_returned_without_replacing_validation():
    subject = core()
    data = [{"code": {"program": [["halt"]]}, "default": {}, "member": {}}]
    candidate = subject.rewrite_candidate(subject.propose_rewrite([
        {"op": "memory", "key": "world_models", "value": data}]))
    returned = candidate.causal_model_programs()
    assert returned == data
    returned[0]["code"]["program"].append(["halt"])
    assert candidate.memory["world_models"] == data
