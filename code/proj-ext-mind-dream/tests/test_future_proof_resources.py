"""Exact proof reuse and safe budget frontiers for the real continuation path."""
import copy
from fractions import Fraction

import pytest

from mind_seed import (CharacterOrgan, CoreConfig, FutureQuantum, GoalSpec, SeedCore,
                      SeedRuntime, certify_future, check_future, certify_history_goal)
from mind_seed import experience, future, machine
from mind_seed.machine import ExecutionFrontier, ExecutionProof, ProofError, execute
from scripts.teach import authorize_sequence_course, sequence_model
from test_future import born, authorize, model_for, action_rule


def proposal_for(runtime):
    return runtime.core.propose_rewrite([
        {"op": "learning", "field": "trace_decay", "value": 0.2}])


def test_pure_reuse_is_independent_bounded_and_all_inputs_bound(monkeypatch):
    program = {"code": [["input", 0, "feat.x"], ["emit", "value", 0], ["halt"]]}
    def calls():
        assert experience._program_pred(program, {"x": 1}, 3) == 1
        assert experience._program_pred(program, {"x": 1}, 3) == 1
        assert experience._program_pred(program, {"x": 2}, 3) == 2
        assert experience._program_pred(program, {"x": 2}, 2) == 0
    with ExecutionProof(step_limit=512, bounded_frontiers=True) as producer:
        calls()
    assert len(producer.witnesses) == 3 and producer.steps == 9
    # A checker cannot use the producer's memo or previously checked VM cache.
    monkeypatch.setattr(machine, "_checked_derivations", machine._DerivationCache())
    with ExecutionProof(producer.witnesses, step_limit=512, bounded_frontiers=True) as checker:
        calls()
    assert checker.steps == 9
    bad = copy.deepcopy(producer.witnesses)
    bad[0]["transitions"][0] = "0" * 64
    with pytest.raises(ProofError, match="derivation"):
        with ExecutionProof(bad, step_limit=512, bounded_frontiers=True):
            calls()
    with ExecutionProof(producer.witnesses[:-1], step_limit=512, bounded_frontiers=True):
        with pytest.raises(ProofError, match="missing"):
            calls()


def test_pre_call_frontier_is_cache_independent_and_has_no_partial_witness(monkeypatch):
    code = [["const", 0, 1], ["halt"]]
    with ExecutionProof(step_limit=4, bounded_frontiers=True) as producer:
        execute(code, {}, fuel=4)
        with pytest.raises(ExecutionFrontier) as failure:
            execute(code, {}, fuel=4)
        assert (failure.value.steps, failure.value.limit, failure.value.fuel) == (2, 4, 4)
    assert producer.steps == 2 and len(producer.witnesses) == 1
    monkeypatch.setattr(machine, "_checked_derivations", machine._DerivationCache())
    with ExecutionProof(producer.witnesses, step_limit=4, bounded_frontiers=True) as checker:
        execute(code, {}, fuel=4)
        with pytest.raises(ExecutionFrontier):
            execute(code, {}, fuel=4)
    assert checker.steps == 2


def test_goal_memo_binds_event_term_index_and_rechecks_first_witness():
    from mind_seed.gate import _event_value
    term = {"start": 0, "window": 8, "default": "0", "fuel": 8, "capacity": 0,
            "inputs": {}, "program": [["const", 0, 1], ["emit", "active", 0],
                                        ["input", 1, "index"], ["emit", "value", 1], ["halt"]]}
    event = {"type": "evaluation"}
    def calls():
        assert _event_value(term, event, 0) == (True, Fraction(0))
        assert _event_value(term, event, 0) == (True, Fraction(0))
        assert _event_value(term, event, 1) == (True, Fraction(1))
    with ExecutionProof(step_limit=64, bounded_frontiers=True) as producer:
        calls()
    assert producer.steps == 10 and len(producer.witnesses) == 2
    with ExecutionProof(producer.witnesses, step_limit=64, bounded_frontiers=True):
        calls()


def test_legacy_machine_accounting_keeps_each_call():
    program = {"code": [["const", 0, 1], ["emit", "value", 0], ["halt"]]}
    with ExecutionProof(step_limit=6) as tape:
        for _ in range(2):
            assert experience._program_pred(program, {}, 2) == 1
    assert tape.steps == 6 and len(tape.witnesses) == 2


def test_data_reuse_binds_vm_context_and_keeps_result_wiring_live():
    code = {"program": [["input", 0, "x"], ["emit", "value", 0], ["halt"]],
            "fuel": 8, "capacity": 0, "result": ["$out", "value", "integer"]}
    def calls():
        assert future._data(code, {"x": 3}, {"tag": 1}) == 3
        assert future._data(code, {"x": 3}, {"tag": 1}) == 3
        alternate = {**code, "result": ["$ref", ["tag"]]}
        assert future._data(alternate, {"x": 3}, {"tag": 1}) == 1
        assert future._data(alternate, {"x": 3}, {"tag": 2}) == 2
        assert future._data(code, {"x": 4}, {"tag": 2}) == 4
    with ExecutionProof(step_limit=64, bounded_frontiers=True) as producer:
        calls()
    assert producer.steps == 9 and len(producer.witnesses) == 3
    with ExecutionProof(producer.witnesses, step_limit=64, bounded_frontiers=True):
        calls()


def test_pure_memo_has_a_finite_encoding_budget():
    def calls(tape):
        for index in range(4):
            value = machine.proof_memo("bounded-test", index, lambda: {"value": "x" * 900})
            assert value == {"value": "x" * 900}
        assert tape._memo_bytes <= tape.byte_limit // 8
        assert len(tape._memo) == 1
    with ExecutionProof(byte_limit=8192, bounded_frontiers=True) as producer:
        calls(producer)
    with ExecutionProof(producer.witnesses, byte_limit=8192, bounded_frontiers=True) as checker:
        calls(checker)


def test_large_transient_input_does_not_occupy_memo_storage():
    with ExecutionProof(byte_limit=8192, bounded_frontiers=True) as tape:
        key = "x" * 262144
        assert machine.proof_memo("large-input", key, lambda: 1) == 1
        assert machine.proof_memo("large-input", key, lambda: pytest.fail("miss")) == 1
        assert tape._memo_bytes < 100
        assert len(tape._memo) == 1


@pytest.mark.parametrize("k,queued,pending,route", [
    (0, 0, 0, 0), (0, 1, 0, 1), (1, 0, 0, 3),
    (1, 1, 0, 1), (2, 0, 0, 1), (3, 0, 0, 1),
    (4, 0, 0, 2), (4, 0, 1, 4)])
def test_sequence_model_computes_score_only_for_feedback(k, queued, pending, route):
    runtime = SeedRuntime.local(SeedCore(), CharacterOrgan())
    code = sequence_model(runtime, (0, 1))["code"]["program"]
    inputs = {"step": 9, "queued": queued, "cursor": 0,
              "ungraded": k, "pending": pending, "present2": 1, "present3": 1}
    # Target 0 is recalled as 0, target 1 as 1: both positions are correct.
    for bit in range(8):
        inputs[f"rb0_{bit}"] = inputs[f"wb2_{bit}"] = -1
        inputs[f"rb1_{bit}"] = inputs[f"wb3_{bit}"] = 1 if bit == 0 else -1
    result = execute(code, inputs, fuel=512, capacity=0)
    assert result.status == "Done" and result.outputs["route"] == str(route)
    if route == 2:
        assert result.outputs["score"] == "1"
        assert result.outputs["c1"] == result.outputs["c2"] == "1"
        assert result.used == len(code)
    else:
        assert "score" not in result.outputs
        assert result.used == 41


def test_tiny_future_quantum_yields_checkable_conservative_frontier(monkeypatch):
    runtime = born()
    runtime.set_goal(GoalSpec(kind="history", history=certify_history_goal({
        "op": "cylinder", "program": [], "fuel": 1, "capacity": 0,
        "default": "0", "horizon": 999})), authority="owner")
    authorize(runtime, quantum=FutureQuantum(instructions=1, opportunities=3))
    proposal = proposal_for(runtime)
    before = runtime.state_digest()
    cert = certify_future(runtime, proposal)
    assert cert["keep_bounds"] == cert["rewrite_bounds"] == ["0", "1"]
    assert cert["proof_steps"] == 0 and not cert["strict_improvement"]
    assert all(c.get("instruction-frontier") for c in cert["frontiers"])
    monkeypatch.setattr(future, "certify_future", lambda *a: pytest.fail("checker called producer"))
    assert check_future(runtime, proposal, cert) == cert
    assert runtime.state_digest() == before
    bad = copy.deepcopy(cert); bad["rewrite_bounds"] = ["1", "1"]
    with pytest.raises(ProofError, match="does not follow"):
        check_future(runtime, proposal, bad)


def test_posterior_budget_exhaustion_is_unresolved_not_falsified():
    # With the incremental likelihood cache (B4), _posterior reuses precomputed
    # values from _commit and never hits the proof tape's instruction frontier for
    # already-cached journal entries.  To demonstrate that budget exhaustion still
    # yields UNRESOLVED (and not MODEL_CLASS_FALSIFIED), we strip the cache so
    # that _posterior must recompute within the tight 1-instruction budget.
    from mind_seed.schema import thaw_json
    runtime = born()
    runtime.set_goal(GoalSpec(kind="history", history=certify_history_goal({
        "op": "constant", "value": "1/2"})), authority="owner")
    authorize(runtime, quantum=FutureQuantum(instructions=1, opportunities=1))
    runtime.tick()
    # Strip the likelihood cache so _posterior must work from scratch.
    future_no_cache = thaw_json(runtime.future)
    future_no_cache.pop("likelihood", None)
    runtime.future = future_no_cache
    proposal = proposal_for(runtime)
    cert = certify_future(runtime, proposal)
    assert cert["support"]["status"] == "UNRESOLVED_SUPPORT"
    assert cert["keep_bounds"] == cert["rewrite_bounds"] == ["0", "1"]
    assert all(c.get("posterior-instruction-frontier") for c in cert["frontiers"])
    assert check_future(runtime, proposal, cert) == cert


def test_schedule_fork_preserves_real_two_character_expectation():
    runtime = SeedRuntime.local(SeedCore(CoreConfig(initial_nodes=1, initial_edges=0, exploration=0)),
                                CharacterOrgan(), budget=5000)
    # Test-only policy always emits byte 0; the teacher's targets are bytes 0/1.
    runtime.core.rules["selection"] = [["const", 0, -1], ["const", 1, 1]] + [
        ["emit", f"action.write.bit.{i}", 0] for i in range(8)] + [
        ["emit", "action.write.present", 1], ["halt"]]
    authorize_sequence_course(runtime, (0, 1), grant=0, count=1, window=16, opportunities=9)
    proposal = proposal_for(runtime)
    before = runtime.state_digest()
    cert = certify_future(runtime, proposal)
    # Two independent fair targets: each position scores 1 with probability 1/2.
    # Authorized G rescales -1/0/+1 to 0/1/2 divided by 2, so E[G] = 1/2.
    assert cert["keep_bounds"] == cert["rewrite_bounds"] == ["1/2", "1/2"]
    assert not cert["strict_improvement"]
    assert check_future(runtime, proposal, cert) == cert
    assert runtime.state_digest() == before


def test_stochastic_inner_port_replays_from_safe_boundary():
    runtime = born()
    runtime.core.rules["selection"] = action_rule(1)
    term = {"op": "event_average", "start": 2, "window": 4, "count": 1,
            "fuel": 8, "capacity": 0, "default": "0",
            "inputs": {"active": {"path": [0, "type"], "equals": "observation"},
                       "value": {"path": [0, "payload", "obs.signal"]}},
            "program": [["input", 0, "active"], ["emit", "active", 0],
                        ["input", 1, "value"], ["emit", "value", 1], ["halt"]]}
    runtime.set_goal(GoalSpec(kind="history", history=certify_history_goal(term)), authority="owner")
    model=model_for(runtime)
    # A scheduled stochastic branch followed by another choice *inside* tick
    # must replay the selected schedule, without consuming it as an observe.
    model["default"]["schedule"] = [
        {"mass": "1/2", "answer": {"method": "tick", "args": [],
                                       "kwargs": {"learn": learn}}}
        for learn in (False, True)]
    model["default"]["observe"] = [
        {"mass": "1/4", "answer": {"result": {"obs.signal": 1.0},
                                      "event": False, "state": runtime.organ.state_dict()}},
        {"mass": "3/4", "answer": {"result": {"obs.signal": 0.0},
                                      "event": False, "state": runtime.organ.state_dict()}}]
    authorize(runtime, model, quantum=FutureQuantum(instructions=32768, opportunities=2))
    proposal=proposal_for(runtime)
    cert=certify_future(runtime,proposal)
    assert cert["keep_bounds"] == cert["rewrite_bounds"] == ["1/4", "1/4"]
    assert check_future(runtime,proposal,cert)==cert
