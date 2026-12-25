"""Real experience VM inputs, transactional vocabulary, and finite forgetting."""

import copy
import hashlib

import pytest

from mind_seed import experience
from mind_seed.schema import canonical_bytes


def program_state():
    state = experience.new_state()
    state.update(
        program=[["input", 0, "phase"], ["jz", 0, 7],
                 ["load", 1, "seen"], ["const", 2, 1], ["add", 1, 1, 2],
                 ["store", "seen", 1], ["halt"],
                 ["load", 1, "seen"], ["const", 2, 1], ["add", 1, 1, 2],
                 ["emit", "p.0", 1], ["emit", "p.1", 2], ["halt"]],
        program_memory={}, program_fuel=128, program_capacity=8)
    return state


def test_program_inputs_preserves_real_values_precedence_and_existing_modes():
    state = program_state()
    state["program"] = [["halt"]]
    experience.observe(state, "evaluation", "3/4", {})
    state["program_inputs"] = {"base": "7/2", "phase": 9, "shared": 1}
    before = canonical_bytes(state)
    inputs = experience.program_inputs(
        state, "evaluation", {"act.write.bit.2": -1000}, target=0, phase=1,
        policy={"_inputs": {"shared": "2", "phase": 5}})
    assert inputs == {
        "base": "7/2", "shared": "2", "phase": 1, "target": 0,
        "target.value": "3/4", "size": 1,
        "mode": int(hashlib.sha256(b"evaluation").hexdigest()[:8], 16),
        "mode.evaluation": 1, "feat.act.write.bit.2": "-1000",
        "alphabet.0": "3/4"}
    assert experience.program_inputs(state, "evaluation", {})["target.value"] == -1
    with pytest.raises(ValueError, match="mode has not been observed"):
        experience.program_inputs(state, "unseen", {})
    assert canonical_bytes(state) == before


def test_experience_input_names_match_actual_features_and_program_reads():
    state = program_state()
    state["program"] = [["input", 0, "feat.obs.sensor"], ["const", 1, 1],
                        ["emit", "p.0", 0], ["emit", "p.1", 1], ["halt"]]
    features = experience.channel_features({"sensor": 1}, {"motor": -1})
    result = experience.observe(state, "data", 0, features)
    assert result["distribution"][:2] == pytest.approx([1000 / 1001, 1 / 1001])
    names = experience.observed_program_input_names(state)
    assert names == sorted(experience.program_inputs(state, "data", features))
    assert {"feat.obs.sensor", "feat.act.motor"} <= set(names)
    assert "feat.sensor" not in names and "feat.motor" not in names
    assert state["modes"]["data"]["submodels"] == {}


def test_explicit_program_records_only_latest_observed_names_per_mode():
    state = program_state()
    experience.observe(state, "data", 0, {"old": 1})
    experience.observe(state, "data", 1, {"new": 2})
    features = experience.channel_features({"read.bit.2": 1}, {"write.bit.2": -1})
    state["program"] = [["halt"]]
    experience.observe(state, "evaluation", 1, features)
    assert state["program_feature_names"] == {
        "data": ["new"], "evaluation": sorted(features)}
    assert all(not mode["submodels"] for mode in state["modes"].values())
    names = experience.observed_program_input_names(state)
    assert "feat.act.write.bit.2" in names
    assert "feat.write.bit.2" not in names and "feat.old" not in names
    assert {"mode.data", "mode.evaluation", "alphabet.0"} <= set(names)


def test_data_observation_records_actual_offset_and_history_feature_names():
    state = program_state()
    results = experience.observe_data(state, b"a", shape=[1, 2], source="test")
    assert len(results) == 1 and state["updates"] == 1
    features = experience.data_features(state, {"width": 1, "source_code": 0})
    assert state["program_feature_names"]["data"] == sorted(features)
    names = experience.observed_program_input_names(state)
    assert {"feat.col", "feat.pos", "feat.prev.0", "feat.row.0"} <= set(names)
    assert names == sorted(experience.program_inputs(state, "data", features))


def test_observed_names_legacy_fallback_and_unobserved_features_are_not_invented():
    state = experience.new_state(max_programs=0)
    experience.observe(state, "data", 0, {"legacy": 3},
                       policy={"singles": 0, "pairs": 0, "seed": 0})
    del state["program_feature_names"]
    before = canonical_bytes(state)
    names = experience.observed_program_input_names(state)
    assert "feat.legacy" in names
    assert canonical_bytes(state) == before
    state["program_feature_names"] = {"data": ["new"], "unseen": ["fake"]}
    names = experience.observed_program_input_names(state)
    assert "feat.new" in names and "feat.legacy" not in names
    assert "feat.fake" not in names and "mode.unseen" not in names
    fresh = program_state()
    assert experience.observed_program_input_names(fresh) == []
    assert "program_feature_names" not in fresh and fresh["modes"] == {}
    experience.predict(fresh, "data", {"prediction_only": 1})
    assert experience.observed_program_input_names(fresh) == [
        "mode", "mode.data", "phase", "size", "target", "target.value"]


def test_prediction_and_frozen_snapshots_do_not_record_names_or_mutate_memory():
    state = program_state()
    experience.observe(state, "data", 0, {"observed": 1})
    state["program_inputs"] = {"growth.updates": "1"}
    before = canonical_bytes(state)
    expected = experience.predict(state, "data", {"prediction_only": 9})
    for snapshotter in (experience.snapshot, experience.future_snapshot):
        snap = snapshotter(state, "data")
        frozen = canonical_bytes(snap)
        for name in ("program", "program_memory", "program_fuel",
                     "program_capacity", "program_inputs"):
            assert snap[name] == state[name]
        assert "program_feature_names" not in snap
        assert experience.snapshot_predict(snap, {"prediction_only": 9}) == expected
        assert canonical_bytes(snap) == frozen
    assert canonical_bytes(state) == before
    assert state["program_feature_names"] == {"data": ["observed"]}


@pytest.mark.parametrize("bounded", [False, True])
@pytest.mark.parametrize("existing_names", [False, True])
def test_feature_names_observation_failure_rolls_back_with_state(bounded, existing_names):
    state = program_state()
    experience.observe(state, "data", 0, {"existing": 1})
    if not existing_names:
        del state["program_feature_names"]
    # Prediction succeeds; phase=1 fails only after _observe records its names.
    state["program"] = [["input", 0, "phase"], ["jz", 0, 5],
                        ["const", 1, -1], ["emit", "p.0", 1], ["halt"], ["halt"]]
    before = canonical_bytes(state)
    if bounded:
        result = experience.observe_bounded(state, "data", 1, {"failed": 2},
                                            budget_bytes=8192)
        assert result["status"] == "EXPERIENCE_PROGRAM_FAILED"
    else:
        with pytest.raises(experience.ExperienceProgramError, match="negative"):
            experience.observe(state, "data", 1, {"failed": 2})
    assert canonical_bytes(state) == before


@pytest.mark.parametrize("data_batch", [False, True])
def test_feature_names_budget_failure_restores_complete_transaction(data_batch):
    state = program_state()
    state["program"] = [["halt"]]
    experience.predict(state, "data", {})
    before = canonical_bytes(state)
    policy = {"_memory": lambda batch: [False] * len(batch)}
    if data_batch:
        results = experience.observe_data(state, b"abc", budget_bytes=len(before),
                                          policy=policy)
        assert all(item["status"] == "MEMORY_BUDGET_EXCEEDED" for item in results)
    else:
        result = experience.observe_bounded(state, "data", 0, {"long" * 100: 1},
                                            budget_bytes=len(before), policy=policy)
        assert result["status"] == "MEMORY_BUDGET_EXCEEDED"
    assert canonical_bytes(state) == before


def test_feature_names_compaction_uses_existing_policy_and_preserves_private_memory():
    state = program_state()
    experience.observe(state, "data", 0, {"long_feature" * 50: 1})
    before = copy.deepcopy(state)
    expected = copy.deepcopy(state)
    del expected["program_feature_names"]
    expected["context_dropped"] += 1
    budget = experience.memory_bytes(expected)
    seen = []

    def veto(batch):
        seen.extend(batch)
        return [False] * len(batch)

    refused = experience.compact_state(state, budget_bytes=budget,
                                       policy={"_memory": veto})
    assert seen == [(1, 1.0, 0.0)]
    assert not refused["met"] and refused["feature_names"] == 0
    assert state == before
    allowed = experience.compact_state(
        state, budget_bytes=budget, policy={"_memory": lambda batch: [True] * len(batch)})
    assert allowed["met"] and allowed["feature_names"] == 1
    assert state == expected
    assert state["program_memory"] == {"seen": "1"}
    assert state["updates"] == 1
    assert not any(name.startswith("feat.")
                   for name in experience.observed_program_input_names(state))


def test_feature_names_compaction_follows_stream_and_falls_back_to_submodel_names():
    state = experience.new_state(max_programs=0)
    experience.observe(state, "data", 0, {"legacy": 1},
                       policy={"singles": 0, "pairs": 0, "seed": 0})
    state["program_feature_names"]["data"] = ["auxiliary" * 100]
    state["stream"] = [{"symbol": 3, "width": 0}, {"symbol": 4, "width": 0}]
    expected = copy.deepcopy(state)
    del expected["program_feature_names"]
    expected["context_dropped"] += 1
    seen = []

    def keep_history(batch):
        seen.extend(batch)
        # Buffer, then stream, then the auxiliary vocabulary; retain real history.
        assert len(batch) == 3
        return [False, False, True]

    result = experience.compact_state(state, budget_bytes=experience.memory_bytes(expected),
                                      policy={"_memory": keep_history})
    assert seen == [(1, 1.0, 0.0), (1, 1.0, 0.0), (1, 1.0, 0.0)]
    assert result["met"] and result["feature_names"] == 1
    assert result["buffer"] == result["stream"] == 0
    assert state == expected
    assert "feat.legacy" in experience.observed_program_input_names(state)
    assert "feat." + "auxiliary" * 100 not in experience.observed_program_input_names(state)


def test_feature_names_compaction_decision_failure_cannot_delete_vocabulary():
    state = program_state()
    experience.observe(state, "data", 0, {"long_feature" * 50: 1})
    before = canonical_bytes(state)
    result = experience.compact_state(state, budget_bytes=1,
                                      policy={"_memory": lambda batch: None})
    assert not result["met"] and result["feature_names"] == 0
    assert canonical_bytes(state) == before
