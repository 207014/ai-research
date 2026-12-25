"""Finite forgetting and replaceable experience programs in the same learner."""

import copy

import pytest

from mind_seed import experience
from mind_seed.future import PriorSpec


def test_bounded_learning_can_forget_distinct_old_contexts():
    state = experience.new_state(max_views=1, max_programs=0, buffer_size=2)
    policy = {"singles": 1, "pairs": 0, "seed": 0}
    for value in range(16):
        experience.observe(state, "data", value, {"x": value}, policy=policy)
    budget = experience.memory_bytes(state)
    result = experience.observe_bounded(state, "data", 99, {"x": 99},
                                        budget_bytes=budget, policy=policy)
    assert result["status"] == "OBSERVED"
    assert state["updates"] == 17
    assert experience.memory_bytes(state) <= budget
    assert result["evicted"]["view_keys"] > 0
    assert state["lossy_forgetting"] > 0
    assert state["modes"]["data"]["submodels"]["x"]["unknown"]["counts"]["99"] == 1


def test_informative_context_forgetting_respects_core_veto():
    state = experience.new_state(max_views=1, max_programs=0)
    policy = {"singles": 1, "pairs": 0, "seed": 0}
    for value in range(4):
        experience.observe(state, "data", value, {"x": value}, policy=policy)
    before = copy.deepcopy(state)
    result = experience.observe_bounded(
        state, "data", 20, {"x": 20}, budget_bytes=experience.memory_bytes(state),
        policy={**policy, "_memory": lambda batch: [False] * len(batch)})
    assert result["status"] == "MEMORY_BUDGET_EXCEEDED"
    assert state == before


def test_key_limit_allows_honest_loss_instead_of_rejecting_new_statistics():
    state = experience.new_state(max_views=1, max_programs=0, max_keys=2)
    for value in range(3):
        experience.observe(state, "data", value, {"x": value},
                           policy={"singles": 1, "pairs": 0, "seed": 0})
    sub = state["modes"]["data"]["submodels"]["x"]
    assert len(sub["views"]["x"]["keys"]) == 2
    assert sub["unknown"]["counts"] == {"0": 1, "1": 1, "2": 1}
    assert state["updates"] == 3
    assert state["lossy_forgetting"] == 1


def _program_state():
    state = experience.new_state()
    state.update(program=[
        ["input", 0, "phase"], ["jz", 0, 7],
        ["load", 1, "seen"], ["const", 2, 1], ["add", 1, 1, 2],
        ["store", "seen", 1], ["halt"],
        ["load", 1, "seen"], ["const", 2, 1], ["add", 1, 1, 2],
        ["emit", "p.0", 1], ["emit", "p.1", 2], ["halt"],
    ], program_memory={}, program_fuel=128, program_capacity=8)
    return state


def test_program_observation_writes_own_memory_without_seed_statistics():
    state = _program_state()
    before = copy.deepcopy(state["program_memory"])
    first = experience.predict(state, "data", {"x": 4})
    assert first[:2] == [0.5, 0.5]
    assert state["program_memory"] == before
    result = experience.observe_bounded(state, "data", 0, {"x": 4}, budget_bytes=8192)
    assert result["status"] == "OBSERVED"
    assert state["program_memory"] == {"seen": "1"}
    assert state["modes"]["data"]["submodels"] == {}
    expected = experience.predict(state, "data", {"x": 4})
    assert expected[:2] == pytest.approx([2 / 3, 1 / 3])
    snap = experience.future_snapshot(state, "data")
    assert experience.snapshot_predict(snap, {"x": 4}) == expected


def test_invalid_program_never_falls_back_to_another_learner():
    state = _program_state()
    state["program"] = [["const", 0, -1], ["emit", "p.0", 0], ["halt"]]
    before = copy.deepcopy(state)
    result = experience.observe_bounded(state, "data", 0, {}, budget_bytes=8192)
    assert result["status"] == "EXPERIENCE_PROGRAM_FAILED"
    assert "negative" in result["reason"]
    assert state == before


def test_zero_probability_surprise_still_updates_program_and_serializes():
    state = _program_state()
    result = experience.observe_bounded(state, "data", 2, {}, budget_bytes=8192)
    assert result["status"] == "OBSERVED"
    assert result["probability"] == 0
    assert result["bits"] == "inf"
    assert state["recent_bits"] == ["inf"]
    assert state["program_memory"] == {"seen": "1"}
    assert experience.memory_bytes(state) <= 8192


def test_bounded_data_reports_program_failure_without_partial_memory():
    state = _program_state()
    state["program"] = [["jump", 0]]
    before = copy.deepcopy(state)
    results = experience.observe_data(state, b"abc", budget_bytes=8192)
    assert results[0]["status"] == "EXPERIENCE_PROGRAM_FAILED"
    assert "Timeout" in results[0]["reason"]
    assert state == before


def test_causal_candidates_include_features_after_old_lexicographic_cut():
    observations = [{**{f"a{i}": 0 for i in range(10)}, "read.present": value}
                    for value in [-1, 1]]
    result = experience.causal_hypotheses_from_history(
        observations, [{"write.present": 0}] * 2, [-1, 1],
        capability="a" * 64, max_hypotheses=1)
    paths = result["models"][0]["code"]["inputs"].values()
    assert any(binding["path"][-1] == "read.present" for binding in paths)


def test_core_produced_causal_program_remains_an_independent_member():
    initial = experience.causal_hypotheses_from_history(
        [{"x": 1}], [{"a": 0}], [1], capability="a" * 64)
    model = copy.deepcopy(initial["base"])
    model["code"]["program"][0] = ["const", 0, 7]
    result = experience.causal_hypotheses_from_history(
        [{"x": 1}], [{"a": 0}], [1], capability="a" * 64,
        model_programs=[model], max_hypotheses=2)
    prior = PriorSpec(**result)
    assert prior.models[0] == model
    assert prior.models[-1] != model


def test_character_action_result_reaches_the_same_experience_program():
    from mind_seed import CoreConfig, SeedCore, SeedRuntime
    from mind_seed.organ import CharacterOrgan

    core = SeedCore(CoreConfig(initial_nodes=2, initial_edges=2, exploration=0))
    code = [["input", 0, "phase"], ["jz", 0, 7],
            ["load", 1, "seen"], ["const", 2, 1], ["add", 1, 1, 2],
            ["store", "seen", 1], ["halt"], ["halt"]]
    core = core.rewrite_candidate(core.propose_rewrite([
        {"op": "experience_program", "code": code}]))
    port = CharacterOrgan()
    port.feed(b"A")
    runtime = SeedRuntime.local(core, port, goals={"read.present": 1.0})
    result = runtime.tick()
    model = runtime.core.memory["experience_model"]
    assert len(result["experience"]) == 9
    assert all(entry["status"] == "OBSERVED" for entry in result["experience"])
    assert model["program_memory"] == {"seen": "9"}
    assert model["modes"]["action.channel"]["alphabet"] == ["-1"]
    assert model["modes"]["action.channel"]["submodels"] == {}
