"""Bounded future proof accounting and honest persisted rejection evidence."""
import copy
from fractions import Fraction
from types import SimpleNamespace

import pytest

from mind_seed import FutureQuantum, GoalSpec, certify_history_goal, certify_future, check_future
from mind_seed import future
from mind_seed.machine import ProofError
from mind_seed.schema import canonical_bytes, sha256_json
from test_future import born, authorize, positive_action_goal, action_rule


def constant_case(tmp_path=None, value="1/2", quantum=None):
    runtime = born(tmp_path)
    runtime.set_goal(GoalSpec(kind="history", history=certify_history_goal({
        "op": "constant", "value": value})), authority="owner")
    authorize(runtime, quantum=quantum)
    proposal = runtime.core.propose_rewrite([
        {"op": "learning", "field": "trace_decay", "value": 0.2}])
    return runtime, proposal


def test_deterministic_oracle_does_not_consume_stochastic_branch_budget(monkeypatch):
    monkeypatch.setattr(future, "_request", lambda *a, **k: {})
    monkeypatch.setattr(future, "_kernel", lambda *a, **k: [(Fraction(1), {"answer": 3})])
    oracle = future._Oracle([], {}, [0])
    oracle.runtime = SimpleNamespace(core=SimpleNamespace(_history_view=lambda: []),
                                     future={"journal": []}, _causal_pending=[])
    assert oracle.ask("schedule") == {"answer": 3}
    assert oracle.budget == [0]
    monkeypatch.setattr(future, "_kernel", lambda *a, **k: [
        (Fraction(1, 2), 0), (Fraction(1, 2), 1)])
    with pytest.raises(future._Choice):
        oracle.ask("schedule")


def test_one_stochastic_branch_budget_allows_deterministic_certificate():
    runtime = born()
    runtime.core.rules["selection"] = action_rule(-1)
    runtime.set_goal(positive_action_goal(5), authority="owner")
    authorize(runtime, quantum=FutureQuantum(branches=1, instructions=100000, opportunities=3))
    proposal = runtime.core.propose_rewrite([
        {"op": "rule", "name": "selection", "code": action_rule(1)}])
    before = runtime.state_digest()
    certificate = certify_future(runtime, proposal)
    assert certificate["keep_bounds"] == ["0", "0"]
    assert certificate["rewrite_bounds"] == ["1", "1"]
    assert certificate["strict_improvement"]
    assert check_future(runtime, proposal, certificate) == certificate
    assert runtime.state_digest() == before


def test_total_branches_remain_shared_without_implicit_refill(monkeypatch):
    runtime, proposal = constant_case(quantum=FutureQuantum(branches=3))
    seen = []
    def consume(runtime, proposal, rewrite, model, quantum, budget):
        seen.append((rewrite, budget[0]))
        budget[0] = 0
        return (Fraction(0), Fraction(1)), {"branch-frontier": 1}
    monkeypatch.setattr(future, "_tree", consume)
    claim = future._claim(runtime, proposal, FutureQuantum(branches=3))
    assert seen == [(False, 3), (True, 0)]
    assert claim["keep_bounds"] == claim["rewrite_bounds"] == ["0", "1"]
    assert not claim["strict_improvement"]


def test_future_inference_contract_invalidates_old_certificate_context(monkeypatch):
    runtime, proposal = constant_case()
    certificate = certify_future(runtime, proposal)
    before = runtime.state_digest()
    monkeypatch.setattr("mind_seed.runtime.future_value_contract", lambda: {
        "version": 1, "branches": "all-port-calls"})
    with pytest.raises(ProofError, match="another life context"):
        check_future(runtime, proposal, certificate)
    assert runtime.state_digest() == before


def test_overlap_generator_diagnostic_retains_frontiers_in_event_and_restore(tmp_path, monkeypatch):
    runtime, proposal = constant_case(tmp_path)
    generated = certify_future(runtime, proposal)
    generated.update(keep_bounds=["0", "1"], rewrite_bounds=["0", "1"],
                     strict_improvement=False, frontiers=[{"branch-frontier": 7}, {"branch-frontier": 1}])
    monkeypatch.setattr("mind_seed.runtime.certify_future", lambda *args: copy.deepcopy(generated))
    result = runtime.commit_rewrite(proposal)
    assert result["status"] == "NOT_IMPROVED"
    assert result["reason"] == "GENERATOR_BOUNDS_OVERLAP"
    assert result["evidence_kind"] == "generator_diagnostic" and not result["proof_checked"]
    assert result["certificate"] is None
    assert result["screening"]["frontiers"] == generated["frontiers"]
    assert result["screening"]["support"] == generated["support"]
    event = runtime.core.all_events()[-1]["payload"]
    assert event["reason"] == result["reason"]
    assert event["value_evidence"]["frontiers"] == generated["frontiers"]
    assert not event["proof_checked"]
    runtime.save_checkpoint()
    restored = born(tmp_path)
    restored.restore_latest()
    assert restored.state_dict() == runtime.state_dict()


def test_unchecked_equal_bounds_never_claim_proven_non_improvement():
    runtime, proposal = constant_case()
    result = runtime.commit_rewrite(proposal)
    assert result["reason"] == "GENERATOR_NON_IMPROVEMENT_BOUND"
    assert not result["proof_checked"]
    assert result["certificate"] is None


def test_checked_equal_bounds_can_prove_non_improvement():
    runtime, proposal = constant_case()
    certificate = certify_future(runtime, proposal)
    result = runtime.commit_rewrite(proposal, certificate)
    assert result["reason"] == "PROVEN_NON_IMPROVEMENT"
    assert result["proof_checked"] and not result["accepted"]
    assert result["evidence_kind"] == "checked_certificate"


def test_producer_failure_is_preserved_as_diagnostic_not_negative_proof(monkeypatch):
    runtime, proposal = constant_case()
    def exhausted(*args):
        raise ProofError("execution proof exceeds its instruction bound")
    monkeypatch.setattr("mind_seed.runtime.certify_future", exhausted)
    result = runtime.commit_rewrite(proposal)
    assert result["status"] == "INVALID_CERTIFICATE"
    assert result["reason"] == "PROOF_PRODUCTION_FAILED"
    assert result["failure"] == {"type": "ProofError", "message": "execution proof exceeds its instruction bound"}
    assert not result["proof_checked"] and result["certificate"] is None
    assert runtime.core.all_events()[-1]["payload"]["failure"] == result["failure"]


@pytest.mark.parametrize("checking", [False, True])
@pytest.mark.parametrize("cached", [False, True])
def test_proof_instruction_budget_exact_boundary_for_ordinary_paths(monkeypatch, checking, cached):
    import mind_seed.machine as machine
    code = [["const", 0, i] for i in range(11)] + [["halt"]]
    monkeypatch.setattr(machine, "_produced_derivations", machine._DerivationCache())
    monkeypatch.setattr(machine, "_checked_derivations", machine._DerivationCache())
    with machine.ExecutionProof(step_limit=12) as producer:
        expected = machine.execute(code, {}, fuel=12)
    with machine.ExecutionProof(producer.witnesses, step_limit=12) as verifier:
        assert machine.execute(code, {}, fuel=12).state == expected.state
    for limit in (12, 11):
        if not cached:
            cache_name = "_checked_derivations" if checking else "_produced_derivations"
            monkeypatch.setattr(machine, cache_name, machine._DerivationCache())
        tape = (machine.ExecutionProof(producer.witnesses, step_limit=limit) if checking
                else machine.ExecutionProof(step_limit=limit))
        if limit == 12:
            with tape:
                assert machine.execute(code, {}, fuel=12).state == expected.state
            assert tape.steps == 12
        else:
            with pytest.raises(ProofError, match="^execution proof exceeds its instruction bound$"):
                with tape:
                    machine.execute(code, {}, fuel=12)
            assert tape.steps <= limit


@pytest.mark.parametrize("checking", [False, True])
@pytest.mark.parametrize("cached", [False, True])
def test_proof_reference_budget_exact_boundary(monkeypatch, checking, cached):
    import mind_seed.machine as machine
    code = [["const", 0, i] for i in range(11)] + [["halt"]]
    monkeypatch.setattr(machine, "_produced_derivations", machine._DerivationCache())
    monkeypatch.setattr(machine, "_checked_derivations", machine._DerivationCache())
    with machine.ExecutionProof(step_limit=24) as producer:
        machine.execute(code, {}, fuel=12)
        machine.execute(code, {}, fuel=12)
    assert set(producer.witnesses[1]) == {"ref", "binding"}
    for limit in (24, 23):
        tape = (machine.ExecutionProof(producer.witnesses, step_limit=limit) if checking
                else machine.ExecutionProof(step_limit=limit))
        def calls():
            with tape:
                machine.execute(code, {}, fuel=12)
                if not cached:
                    cache_name = "_checked_derivations" if checking else "_produced_derivations"
                    monkeypatch.setattr(machine, cache_name, machine._DerivationCache())
                machine.execute(code, {}, fuel=12)
        if limit == 24:
            calls()
            assert tape.steps == 24
        else:
            with pytest.raises(ProofError, match="^execution proof exceeds its instruction bound$"):
                calls()
            assert tape.steps == 12


def test_proof_reference_wrong_ancestor_is_binding_failure(monkeypatch):
    import mind_seed.machine as machine
    monkeypatch.setattr(machine, "_produced_derivations", machine._DerivationCache())
    monkeypatch.setattr(machine, "_checked_derivations", machine._DerivationCache())
    code = [["input", 0, "x"], ["halt"]]
    with machine.ExecutionProof() as producer:
        for x in (1, 2, 2):
            machine.execute(code, {"x": x}, fuel=2)
    wrong = copy.deepcopy(producer.witnesses)
    wrong[2]["ref"] = 0
    with pytest.raises(ProofError, match="^execution derivation reference binding mismatch$"):
        with machine.ExecutionProof(wrong, step_limit=6):
            for x in (1, 2, 2):
                machine.execute(code, {"x": x}, fuel=2)
    # A full witness with a wrong binding is still rejected before any VM step.
    wrong = copy.deepcopy(producer.witnesses[:1])
    wrong[0]["binding"] = "0" * 64
    with pytest.raises(ProofError, match="binding"):
        with machine.ExecutionProof(wrong, step_limit=2):
            machine.execute(code, {"x": 1}, fuel=2)


def test_proof_budget_failure_receipt_survives_checkpoint(tmp_path, monkeypatch):
    import mind_seed.machine as machine
    runtime, proposal = constant_case(tmp_path)
    def exhausted(*args):
        with machine.ExecutionProof(step_limit=3):
            for _ in range(2):
                machine.execute([["const", 0, 0], ["halt"]], {}, fuel=2)
    monkeypatch.setattr("mind_seed.runtime.certify_future", exhausted)
    result = runtime.commit_rewrite(proposal)
    assert result["reason"] == "PROOF_PRODUCTION_FAILED"
    assert result["failure"]["message"] == "execution proof exceeds its instruction bound"
    assert not result["accepted"] and not result["proof_checked"]
    runtime.save_checkpoint()
    restored = born(tmp_path)
    restored.restore_latest()
    assert restored.state_dict() == runtime.state_dict()
    assert restored.rewrite_status["failure"] == result["failure"]


@pytest.mark.parametrize("source", ["adaptive_experience", None])
def test_reference_winner_preserves_exact_entry_across_comparisons(monkeypatch, source):
    runtime = born()
    runtime.core.rules["selection"] = action_rule(-1)
    runtime.set_goal(positive_action_goal(5), authority="owner")
    authorize(runtime)
    entries = []
    for decay in (0.1, 0.2, 0.3):
        # The proposal API unwraps joint envelopes. Selection must preserve the
        # visited envelope encoding instead of substituting proposal.operations.
        operations = {"operations": [
            {"op": "rule", "name": "selection", "code": action_rule(1)},
            {"op": "learning", "field": "trace_decay", "value": decay}],
            "certificate": {}}
        proposal = runtime.core.propose_rewrite(operations, source=source or "external")
        entry = {"operations": operations, "certificate": certify_future(runtime, proposal)}
        assert entry["certificate"]["keep_bounds"] == ["0", "0"]
        assert entry["certificate"]["rewrite_bounds"] == ["1", "1"]
        assert entry["certificate"]["strict_improvement"]
        if source is not None:
            entry["source"] = source
        entries.append(entry)
    entries.sort(key=canonical_bytes)
    original = copy.deepcopy(entries)
    winner = entries[0]
    for entry in entries[1:]:
        selected = future.select_future(runtime, [winner, entry])
        assert selected["status"] == "CERTIFIED"
        assert len(selected["claims"]) == 2
        winner = selected["entry"]
        assert canonical_bytes(winner) == canonical_bytes(entries[0])
        assert winner is not entries[0]
        proposal = runtime.core.propose_rewrite(
            winner["operations"], source=winner.get("source", "external"))
        assert check_future(runtime, proposal, winner["certificate"]) == winner["certificate"]
    # Inject only enumeration positions, avoiding an astronomical empty prefix.
    # Real decoding, canonical checks, certificate checking and selection run.
    # This controlled traversal tests winner retention, not domain coverage;
    # test_reference_distinguishes_entire_bit_domain_from_a_work_prefix covers that.
    positions = []
    for entry in entries:
        raw = canonical_bytes(entry)
        positions.append((1 << (8 * len(raw))) - 1 + int.from_bytes(raw, "big"))
    def sparse_positions(*args):
        # Replace only the reference solver's outer finite enumeration. The
        # checker also uses range(start, stop) for continuation opportunities.
        if args == (3,):
            return positions
        return range(*args)
    monkeypatch.setattr(future, "range", sparse_positions, raising=False)
    result = future.reference_solver(runtime, 8, work=3)
    assert result["status"] == "INCOMPLETE"
    assert canonical_bytes(result["best"]) == canonical_bytes(entries[0])
    assert ("source" in result["best"]) == (source is not None)
    proposal = runtime.core.propose_rewrite(
        result["best"]["operations"], source=result["best"].get("source", "external"))
    assert check_future(runtime, proposal, result["best"]["certificate"]) == result["best"]["certificate"]
    assert entries == original
