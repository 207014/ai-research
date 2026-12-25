"""C2 slice 2: Core-side RawRef provider (protocol §8).

The O(scale) parameter.*/state.<i> input dump is replaced by two lazy read-only
roles (parameters/states); the 262144-byte input ceiling no longer caps growth.
Expectations are hardcoded literals or independent source-of-truth values, not
recomputed by the implementation under test. Controlled measurement only.
"""
import pytest

import mind_seed.core as core_module
from mind_seed.core import CoreConfig, SeedCore, GROWTH_CATEGORIES, POLICY_FEATURES
from mind_seed.gate import FiniteContract, certify_rewrite, verify_rewrite
from mind_seed.schema import sha256_json, freeze_json


def _core(nodes=1, **kw):
    return SeedCore(CoreConfig(initial_nodes=nodes, initial_edges=0, exploration=0, **kw))


# ---------------------------------------------------------------- gate 1
def test_no_ref_rule_gets_none_refs(monkeypatch):
    core = _core()
    core.rules["prediction"] = [["input", 0, "obs.signal"], ["emit", "obs.signal", 0], ["halt"]]
    assert core._program_refs(core.rules["prediction"], [0.0]) is None
    captured = {}
    original = core_module.execute
    def spy(program, inputs, **kwargs):
        captured["refs"] = kwargs.get("refs")
        return original(program, inputs, **kwargs)
    monkeypatch.setattr(core_module, "execute", spy)
    core._rule("prediction", {"obs.signal": 0.5})
    assert captured["refs"] is None


# ---------------------------------------------------------------- gate 2
def test_prediction_ref_reads_parameter_value_and_retired_slot_literals():
    core = SeedCore(CoreConfig(initial_nodes=2, initial_edges=1, exploration=0))
    core._ensure_parameter_layout()
    bslot = next(i for i, p in enumerate(core.parameter_layout)
                 if p is not None and p[0] == "prediction_bias")
    eslot = next(i for i, p in enumerate(core.parameter_layout)
                 if p is not None and p[0] == "edges")
    edge = core.edges[0]
    cand = core.rewrite_candidate(core.propose_rewrite(
        [{"op": "disconnect", "source": edge.source, "target": edge.target}]))
    assert cand._parameters_snapshot()[eslot] == []          # retired slot is empty
    container, key = cand._parameter_bindings()[bslot]
    container[key] = 0.375
    cand.rules["prediction"] = [
        ["ref_load", 0, "parameters", [bslot, 0]],
        ["ref_size", 1, "parameters", [eslot]],
        ["ref_size", 2, "parameters", [bslot]],
        ["emit", "obs.signal", 0], ["emit", "retired", 1], ["emit", "live", 2], ["halt"]]
    assert cand._rule("prediction", {}) == {"obs.signal": "3/8", "retired": "0", "live": "1"}


def test_selection_ref_reads_node_state_literal():
    core = _core(2)
    core.nodes[0].state = 0.25
    core.nodes[1].state = -0.5
    core.rules["selection"] = [["ref_load", 0, "states", [1]], ["emit", "action.act.motor", 0], ["halt"]]
    assert core._rule("selection", {}) == {"action.act.motor": "-1/2"}


# ---------------------------------------------------------------- gate 3
def test_rule_inputs_carry_no_parameter_or_node_state_dump(monkeypatch):
    core = _core(2)
    core.rules["prediction"] = [["ref_load", 0, "parameters", [0, 0]], ["emit", "obs.signal", 0], ["halt"]]
    captured = []
    original = core_module.execute
    def spy(program, inputs, **kwargs):
        captured.append(dict(inputs))
        return original(program, inputs, **kwargs)
    monkeypatch.setattr(core_module, "execute", spy)
    core._rule("prediction", {})
    assert captured
    for inputs in captured:
        assert not any(k.startswith("parameter.") for k in inputs)
        assert not any(k.startswith("state.") and k[6:].isdigit() for k in inputs)


# ---------------------------------------------------------------- gate 5
def _spanning_ref_learner():
    core = _core(machine_fuel=3, learning_rate=0.0)
    core.prediction_bias["obs.signal"] = 0.25
    learner = [["const", 0, 0], ["const", 1, 0], ["const", 2, 0],
               ["ref_load", 0, "parameters", [0, 0]], ["emit", "set.0", 0], ["halt"]]
    return core.rewrite_candidate(core.propose_rewrite([{"op": "learning_program", "code": learner}]))


def test_learning_resume_reads_start_snapshot_not_midway_change():
    core = _spanning_ref_learner()
    core.tick({"obs.signal": 0}, forced_actions={"act.motor": 0})
    core.learn({"obs.signal": 0})                       # first quantum -> Timeout
    assert not core.learning_state["halted"]
    assert core.learning_refs is not None
    core.prediction_bias["obs.signal"] = 0.9            # midway change must NOT be seen
    core.tick({"obs.signal": 0}, forced_actions={"act.motor": 0})
    core.learn({"obs.signal": 0})                       # resume -> Done, set.0 from frozen ref
    assert core.learning_state["halted"]
    assert core.prediction_bias["obs.signal"] == 0.25   # consistent read of start snapshot


def test_learning_resume_survives_state_roundtrip():
    core = _spanning_ref_learner()
    core.tick({"obs.signal": 0}, forced_actions={"act.motor": 0})
    core.learn({"obs.signal": 0})
    restored = SeedCore.from_state_dict(core.state_dict())
    assert restored.learning_refs == core.learning_refs
    restored.prediction_bias["obs.signal"] = 0.9
    restored.tick({"obs.signal": 0}, forced_actions={"act.motor": 0})
    restored.learn({"obs.signal": 0})
    assert restored.learning_state["halted"]
    assert restored.prediction_bias["obs.signal"] == 0.25


def test_learning_resume_rejects_tampered_refs():
    core = _spanning_ref_learner()
    core.tick({"obs.signal": 0}, forced_actions={"act.motor": 0})
    core.learn({"obs.signal": 0})
    core.learning_refs["parameters"][0][0] = 0.9        # tamper the frozen snapshot
    core.tick({"obs.signal": 0}, forced_actions={"act.motor": 0})
    with pytest.raises(ValueError, match="resumed machine program or input changed"):
        core.learn({"obs.signal": 0})


# ---------------------------------------------------------------- gate 6
def test_growth_policy_source_never_changes_ref_cids():
    core = _core()
    code = [["ref_load", 0, "parameters", [0, 0]], ["ref_load", 1, "states", [0]], ["halt"]]
    states = [n.state for n in core.nodes]
    before = sha256_json(freeze_json(core._program_refs(code, states)))
    core.growth_state["policy"] = {
        "uid": 0, "revision": 1,
        "h": [0.5] * len(GROWTH_CATEGORIES), "w": [0.1] * len(POLICY_FEATURES)}
    after = sha256_json(freeze_json(core._program_refs(code, states)))
    assert before == after


# ---------------------------------------------------------------- gate 7
def test_ref_bearing_learner_certifies_and_param_change_invalidates():
    core = SeedCore(CoreConfig(initial_nodes=1, initial_edges=0, learning_rate=0.0))
    contract = FiniteContract(
        [{"inputs": {"obs.signal": 0}, "outputs": {"obs.signal": "1/2"}} for _ in range(4)],
        sequential=True, entry="prediction")
    learner = [["input", 0, "error.obs.signal"], ["ref_load", 1, "parameters", [0, 0]],
               ["add", 0, 0, 1], ["emit", "set.0", 0], ["halt"]]
    proposal = core.propose_rewrite([{"op": "learning_program", "code": learner}])
    certificate = certify_rewrite(core, proposal, contract)
    assert certificate["strict_improvement"]
    assert verify_rewrite(core, proposal, contract, certificate)
    changed = core.clone()
    changed.prediction_bias["obs.signal"] += 0.1
    assert not verify_rewrite(changed, proposal, contract, certificate)


# ---------------------------------------------------------------- gate 8
def test_generator_learning_family_emits_ref_load_not_parameter_input():
    core = _core()
    core.add_result_channel("evaluation")
    proposal = core._structured_rewrite(21)               # predictor_and_learning family
    learning_op = next(o for o in proposal.operations if o["op"] == "learning_program")
    code = learning_op["code"]
    assert any(ins[0] == "ref_load" and ins[2] == "parameters" for ins in code)
    assert not any(ins[0] == "input" and isinstance(ins[2], str)
                   and ins[2].startswith("parameter.") for ins in code)


# ------------------------------------------- fail-closed legacy restore (§12:93)
def test_restore_rejects_rule_reading_removed_parameter_input():
    state = _core().state_dict()
    state["rules"] = {"prediction": [["input", 0, "parameter.0"],
                                     ["emit", "obs.signal", 0], ["halt"]]}
    with pytest.raises(ValueError, match=r"prediction rule instruction 0 .*'parameter\.0'"):
        SeedCore.from_state_dict(state)


def test_restore_rejects_learning_program_reading_removed_state_input():
    state = _core().state_dict()
    state["learning_program"] = [["const", 0, 0], ["input", 1, "state.3"],
                                 ["emit", "set.0", 1], ["halt"]]
    with pytest.raises(ValueError, match=r"learning program instruction 1 .*'state\.3'"):
        SeedCore.from_state_dict(state)


def test_restore_keeps_memory_rule_reading_word_statistics():
    state = _core().state_dict()
    memory = [["input", 0, "state.updates"], ["emit", "w.seed", 0], ["halt"]]
    state["rules"] = {"memory": memory}
    assert SeedCore.from_state_dict(state).rules["memory"] == memory


def test_restore_keeps_generated_ref_load_programs():
    core = _core()
    core.add_result_channel("evaluation")
    candidate = core.rewrite_candidate(core._structured_rewrite(21))
    assert candidate.learning_program is not None and "prediction" in candidate.rules
    restored = SeedCore.from_state_dict(candidate.state_dict())
    assert restored.learning_program == candidate.learning_program
    assert restored.rules == candidate.rules
    assert restored.state_digest() == candidate.state_digest()