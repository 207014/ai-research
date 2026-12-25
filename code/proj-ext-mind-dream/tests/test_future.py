"""Whole future-value path: causal support, actual continuation and commit."""

import copy
import hashlib
from dataclasses import replace
from fractions import Fraction

import pytest

from mind_seed import (BirthSpec, CoreConfig, FutureQuantum, GateError, GoalSpec, PriorSpec,
                      SeedCore, SeedRuntime, ToySignalOrgan, certify_future,
                      certify_history_goal, check_future, posterior_bounds,
                      reference_solver, select_future, action_bounds, certified_action)
from mind_seed.checkpoint import CheckpointError
from mind_seed.machine import ProofError
from mind_seed.schema import canonical_bytes, freeze_json, sha256_json, thaw_json


def model_for(runtime, *, schedule=None, program=None):
    schedule = schedule or {"method": "tick", "args": [], "kwargs": {}}
    state = runtime.organ.state_dict()
    envelope = {"result": {"obs.signal": 0.0}, "event": False, "state": state}
    point = lambda answer: [{"mass": "1", "answer": answer}]
    return {"code": {"program": [] if program is None else program, "fuel": 8, "capacity": 16},
            "default": {"schedule": point(schedule), "observe": point(envelope),
                        "execute": point(envelope),
                        "check": point({"result": None, "event": False, "state": state}),
                        "settle": point({"result": state, "event": False, "state": state}),
                        "query": point({"result": {"status": "unknown"}, "event": False, "state": state})},
            "member": {"kernel": "data-only-causal-port/1", "capability": sha256_json(runtime.spec.state_dict())}}


def born(tmp_path=None, *, budget=805):
    core = SeedCore(CoreConfig(initial_nodes=1, initial_edges=0, exploration=0))
    organ = ToySignalOrgan()
    runtime = SeedRuntime(core, organ, birth=BirthSpec.local(organ.describe(), core.config, budget=budget),
                          checkpoint_dir=tmp_path, budget=budget)
    return runtime


def authorize(runtime, model=None, *, quantum=None, geometric=False):
    model = model or model_for(runtime)
    kwargs = {"enumerator": {"program": [["jump", 0]], "fuel": 1, "capacity": 0}} if geometric else {
        "models": [model], "weights": ["1"]}
    prior = PriorSpec(sha256_json(runtime.spec.state_dict()), model, **kwargs)
    runtime.authorize_future(prior, quantum or FutureQuantum(instructions=100000, opportunities=3), authority="owner")
    return prior


def positive_action_goal(horizon):
    # The teacher's authorized history objective reads the *actual action*
    # event. No desired answer or task branch is installed in the Core.
    pattern = b'"actions":{"act.motor":'
    code = [["context_size", 0], ["const", 1, 0], ["const", 2, 1]]
    loop = len(code)
    code += [["const", 3, len(pattern)], ["add", 3, 1, 3], ["lt", 4, 3, 0], ["jz", 4, 0]]
    end_jump = len(code) - 1
    jumps = []
    for offset, byte in enumerate(pattern):
        code += [["const", 3, offset], ["add", 3, 1, 3], ["recall", 4, 3],
                 ["const", 5, byte], ["eq", 4, 4, 5], ["jz", 4, 0]]
        jumps.append(len(code) - 1)
    code += [["const", 3, len(pattern)], ["add", 3, 1, 3], ["recall", 4, 3],
             ["const", 5, 45], ["eq", 4, 4, 5], ["sub", 4, 2, 4],
             ["emit", "value", 4], ["halt"]]
    next_byte = len(code)
    code += [["add", 1, 1, 2], ["jump", loop]]
    end = len(code)
    code += [["const", 4, 0], ["emit", "value", 4], ["halt"]]
    for jump in jumps:
        code[jump][-1] = next_byte
    code[end_jump][-1] = end
    # Separate finite cylinders inspect fixed 192-byte windows. Their max is
    # the same authorized predicate within this finite task's explicit prefix
    # range, while every VM invocation retains the existing 4096-step clock.
    terms = []
    for start in range(0, 1536, 192):
        item = copy.deepcopy(code)
        item[0] = ["const", 0, start + 192 + len(pattern)]
        item[1] = ["const", 1, start]
        # Out-of-context reads are specified to take the goal's default zero.
        terms.append({"op": "cylinder", "program": item, "fuel": 4096, "capacity": 16,
                      "default": "0", "horizon": horizon})
    return GoalSpec(kind="history", referent="Actual positive motor action", history=certify_history_goal({
        "op": "max", "terms": terms}))


def action_rule(value):
    return [["const", 0, value], ["emit", "action.act.motor", 0], ["halt"]]


def test_prior_normalization_tail_and_invalid_enumerator_preserve_mass():
    runtime = born()
    prior = authorize(runtime, geometric=True)
    entries, tail = prior.prefix(3)
    assert [mass for _, mass in entries] == [Fraction(1, 2), Fraction(1, 4), Fraction(1, 8)]
    assert all(model == prior.base for model, _ in entries)
    assert tail == Fraction(1, 8)
    with pytest.raises(ProofError, match="unit mass"):
        replace(prior, enumerator=None, models=[prior.base], weights=["1/2"])
    bad = copy.deepcopy(prior.base)
    bad["member"]["capability"] = "wrong"
    with pytest.raises(ProofError, match="membership"):
        replace(prior, base=bad)


def test_positive_support_unresolved_and_zero_support_are_distinct(tmp_path):
    runtime = born(tmp_path)
    prior = authorize(runtime, geometric=True)
    assert posterior_bounds(runtime, 0)["status"] == "UNRESOLVED_SUPPORT"
    assert posterior_bounds(runtime, 3) == {"lower": "7/8", "upper": "1", "model_tail": "1/8", "status": "VALID"}
    # This actually observed scheduling input is excluded by every enumerated
    # finite prefix, while the unvisited models can still assign it support.
    runtime.wait()
    assert posterior_bounds(runtime, 3)["status"] == "UNRESOLVED_SUPPORT"
    finite = PriorSpec(prior.capability, prior.base, models=[prior.base], weights=["1"])
    runtime.authorize_future(finite, FutureQuantum(), authority="owner")
    runtime.wait()
    assert posterior_bounds(runtime)["status"] == "MODEL_CLASS_FALSIFIED"


def test_real_port_journal_conditions_on_action_and_restores_atomically(tmp_path):
    runtime = born(tmp_path)
    runtime.set_goal(GoalSpec.feedback(), authority="owner")
    authorize(runtime)
    runtime.tick()
    phases = [item["request"]["kind"] for item in runtime.future["journal"]]
    assert phases == ["schedule", "observe", "check", "execute", "settle"]
    execution = runtime.future["journal"][3]
    assert execution["request"]["actions"] == runtime.core.last_actions
    assert "actions" not in execution["answer"]
    restored = born(tmp_path)
    assert restored.restore_latest()
    assert restored.state_digest() == runtime.state_digest()
    assert restored.future["journal"] == runtime.future["journal"]


def test_future_value_uses_actual_runtime_actions_and_atomic_migration(tmp_path, monkeypatch):
    runtime = born(tmp_path)
    runtime.core.rules["selection"] = action_rule(-1)
    # Current history has one goal event and then the explicit causal-prior
    # authorization. Three further events cover a real action in both paths.
    runtime.set_goal(positive_action_goal(5), authority="owner")
    authorize(runtime)
    proposal = runtime.core.propose_rewrite([{"op": "rule", "name": "selection", "code": action_rule(1)}])
    before = runtime.state_digest()
    certificate = certify_future(runtime, proposal)
    assert runtime.state_digest() == before
    assert certificate["support"]["status"] == "VALID"
    assert certificate["keep_bounds"] == ["0", "0"]
    assert certificate["rewrite_bounds"] == ["1", "1"]
    assert certificate["strict_improvement"]
    # A checker must work with the producer disabled.
    monkeypatch.setattr("mind_seed.future.certify_future", lambda *a, **k: pytest.fail("producer called by checker"))
    assert check_future(runtime, proposal, certificate) == certificate
    assert select_future(runtime, [{"operations": proposal.operations, "certificate": certificate}])["status"] == "CERTIFIED"
    result = runtime.commit_rewrite(proposal, certificate)
    assert result["accepted"]
    assert runtime.core.rewrite_count == 1
    assert runtime.core.rules["selection"] == action_rule(1)
    assert runtime.core.all_events()[-1]["type"] == "rewrite"
    assert runtime.remaining_budget == Fraction(805) - Fraction(certificate["deployment_cost"])
    assert len(runtime.rewrite_audit) == 1
    audit = runtime.rewrite_audit[0]
    assert audit["operations"] == proposal.operations
    assert audit["certificate"] is None
    assert audit["artifact"]["sha256"]
    artifact = tmp_path / "artifacts" / audit["artifact"]["name"]
    assert artifact.exists()
    restored = born(tmp_path)
    assert restored.restore_latest()
    assert restored.core.state_digest() == runtime.core.state_digest()
    assert restored.state_digest() == runtime.state_digest()
    assert restored.rewrite_audit == runtime.rewrite_audit
    artifact.write_text("{}", encoding="utf-8")
    with pytest.raises(CheckpointError, match="artifact"):
        born(tmp_path).restore_latest()


def test_tampered_future_claim_vm_proof_and_goal_epoch_are_rejected():
    runtime = born()
    goal = GoalSpec(kind="history", history=certify_history_goal({"op": "constant", "value": "1/2"}))
    runtime.set_goal(goal, authority="owner")
    authorize(runtime)
    proposal = runtime.core.propose_rewrite([{"op": "learning", "field": "exploration", "value": 0.2}])
    certificate = certify_future(runtime, proposal)
    assert not certificate["strict_improvement"]
    for field in ("goal_digest", "context_digest", "candidate_digest", "deployment_cost"):
        bad = copy.deepcopy(certificate)
        bad[field] = "0"
        with pytest.raises(ProofError):
            check_future(runtime, proposal, bad)
    bad = copy.deepcopy(certificate)
    bad["proof"]["machine"].append({})
    with pytest.raises(ProofError):
        check_future(runtime, proposal, bad)
    # Changing only the claimed proposal source must invalidate the certificate.
    assert certificate["proposal_source"] == proposal.source
    bad = copy.deepcopy(certificate)
    bad["proposal_source"] = "fixed_grammar"
    with pytest.raises(ProofError):
        check_future(runtime, proposal, bad)
    runtime.set_goal(goal, authority="owner")
    with pytest.raises(ProofError):
        check_future(runtime, proposal, certificate)


def _audit_entry(operations, certificate, *, source=None, artifact=None):
    """Build one rewrite-audit entry with a self-consistent digest binding."""
    entry = {
        "sequence": 1,
        "operations": copy.deepcopy(operations),
        "operations_digest": sha256_json(operations),
        "certificate_digest": sha256_json(certificate),
        "cost": "1",
        "migration_bytes": 10,
        "goal_digest": "0" * 64,
        "goal_epoch": {},
        "certificate": certificate,
        "artifact": artifact,
    }
    if source is not None:
        entry["source"] = source
    return entry


@pytest.mark.parametrize("storage", ["inline", "artifact"])
@pytest.mark.parametrize("case", ["match", "mismatch", "none_source", "missing_entry_source",
                                  "legacy_cert_with_entry_source", "legacy_cert_no_entry_source"])
def test_rewrite_audit_restore_binds_certificate_source(tmp_path, storage, case):
    """The restored audit must bind the certificate's proposal_source to the entry.

    The certificate body is read from the artifact payload when the certificate
    is stored externally, and from the entry when it is stored inline. Both
    paths must apply the same source rule:
    - a certificate carrying a valid source must match the entry's source;
    - a certificate carrying an invalid source (including null) is rejected;
    - a historical certificate without the field is restored as-is.
    """
    runtime = born(tmp_path)
    operations = [{"op": "learning", "field": "exploration", "value": 0.2}]

    # Build the certificate body for this case.
    if case in ("legacy_cert_with_entry_source", "legacy_cert_no_entry_source"):
        certificate = {"schema": 3, "proof_kind": "causal-future-prefix-intervals/1"}
        cert_source = None
    elif case == "none_source":
        certificate = {"schema": 3, "proposal_source": None}
        cert_source = None
    else:
        certificate = {"schema": 3, "proposal_source": "adaptive_experience"}
        cert_source = "adaptive_experience"

    entry_source = {
        "match": "adaptive_experience",
        "mismatch": "fixed_grammar",
        "none_source": "adaptive_experience",
        "missing_entry_source": None,
        "legacy_cert_with_entry_source": "adaptive_experience",
        "legacy_cert_no_entry_source": None,
    }[case]

    entry = _audit_entry(operations, certificate, source=entry_source)

    if storage == "artifact":
        # Write a digest-self-consistent artifact whose certificate carries the
        # source relation under test, then blank the inline certificate.
        payload = {key: entry[key] for key in (
            "sequence", "operations", "operations_digest", "certificate_digest",
            "cost", "migration_bytes", "goal_digest", "goal_epoch", "certificate")}
        if "source" in entry:
            payload["source"] = entry["source"]
        raw = canonical_bytes(freeze_json(payload))
        name = f"audit_{case}.json"
        artifact = runtime.checkpoints.write_artifact(name, raw)
        entry["artifact"] = artifact
        entry["certificate"] = None

    state = {"rewrite_audit": [entry]}
    if case in ("match", "legacy_cert_with_entry_source", "legacy_cert_no_entry_source"):
        restored = runtime._restore_rewrite_audit(state)
        assert len(restored) == 1
    else:
        with pytest.raises(ValueError):
            runtime._restore_rewrite_audit(state)


def test_rewrite_audit_restore_rejects_tampered_artifact_digest(tmp_path):
    """An artifact whose bytes changed must fail on the digest, not on source."""
    runtime = born(tmp_path)
    operations = [{"op": "learning", "field": "exploration", "value": 0.2}]
    certificate = {"schema": 3, "proposal_source": "adaptive_experience"}
    entry = _audit_entry(operations, certificate, source="adaptive_experience")
    payload = {key: entry[key] for key in (
        "sequence", "operations", "operations_digest", "certificate_digest",
        "cost", "migration_bytes", "goal_digest", "goal_epoch", "certificate", "source")}
    raw = canonical_bytes(freeze_json(payload))
    artifact = runtime.checkpoints.write_artifact("audit_tampered.json", raw)
    entry["artifact"] = artifact
    entry["certificate"] = None
    path = tmp_path / "artifacts" / artifact["name"]
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="artifact"):
        runtime._restore_rewrite_audit({"rewrite_audit": [entry]})


def test_whole_future_goal_is_not_replaced_by_a_historical_average():
    runtime = born()
    runtime.set_goal(GoalSpec.feedback(history=certify_history_goal({
        "op": "cylinder", "program": [], "fuel": 1, "capacity": 0,
        "default": "1", "horizon": 100000})), authority="owner")
    authorize(runtime, quantum=FutureQuantum(opportunities=1, branches=1, instructions=10000))
    proposal = runtime.core.propose_rewrite([{"op": "learning", "field": "learning_rate", "value": 0.2}])
    certificate = certify_future(runtime, proposal)
    assert certificate["keep_bounds"] == ["0", "1"]
    assert certificate["rewrite_bounds"] == ["0", "1"]
    assert not certificate["strict_improvement"]
    assert certificate["frontiers"][0]


def test_reference_distinguishes_entire_bit_domain_from_a_work_prefix():
    runtime = born()
    completed = reference_solver(runtime, 8)
    assert completed["status"] == "NO_CERT"
    assert completed["domain_size"] == "511" and completed["visited"] == 511
    assert completed["complete"] and completed["checked_class"] == "all-bit-encodings"
    partial = reference_solver(runtime, 8, work=10)
    assert partial["status"] == "INCOMPLETE" and not partial["complete"]
    assert partial["checked_class"] == "bit-encoding-prefix"


def test_future_search_is_an_explicit_proof_frontier_instead_of_a_false_no_cert(monkeypatch):
    import mind_seed.future as future

    runtime = born(budget=10000)
    runtime.set_goal(GoalSpec(kind="history", history=certify_history_goal({
        "op": "cylinder", "program": [], "fuel": 1, "capacity": 0,
        "default": "1", "horizon": 100000})), authority="owner")
    authorize(runtime, model_for(runtime, schedule={"method": "think", "args": [], "kwargs": {}}),
              quantum=FutureQuantum(opportunities=3, branches=32, instructions=10000))
    proposal = runtime.core.propose_rewrite([{"op": "learning", "field": "trace_decay", "value": 0.2}])
    before = runtime.state_dict()
    token = future._simulation.set(True)
    try:
        with pytest.raises(future._Cut):
            runtime.commit_rewrite(proposal)
    finally:
        future._simulation.reset(token)
    assert runtime.state_dict() == before

    # Model an explicit strict request at an allowed internal opportunity.
    # Ordinary tick growth now uses develop and does not attempt this proof.
    def strict_opportunity(subject):
        return subject.commit_rewrite(subject.core.propose_rewrite(proposal.operations))
    monkeypatch.setattr(SeedRuntime, "think", strict_opportunity)
    certificate = certify_future(runtime, proposal)
    assert certificate["keep_bounds"] == ["0", "1"]
    assert certificate["rewrite_bounds"] == ["0", "1"]
    assert any(frontier.get("proof-search-frontier") for frontier in certificate["frontiers"])
    assert check_future(runtime, proposal, certificate) == certificate


def test_failed_future_authorization_or_save_cannot_replace_the_live_subject(tmp_path, monkeypatch):
    runtime = born(tmp_path)
    prior = authorize(runtime)
    before = runtime.state_digest()
    with pytest.raises(GateError, match="authority"):
        runtime.authorize_future(prior, FutureQuantum(), authority="core")
    assert runtime.state_digest() == before
    monkeypatch.setattr(runtime.checkpoints, "commit", lambda *args, **kwargs: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError, match="disk full"):
        runtime.authorize_future(prior, FutureQuantum(), authority="owner")
    assert runtime.state_digest() == before


def test_negative_producer_result_has_no_rewrite_authority_and_needs_no_second_pass(monkeypatch):
    runtime = born()
    runtime.set_goal(GoalSpec(kind="history", history=certify_history_goal({
        "op": "constant", "value": "1/2"})), authority="owner")
    authorize(runtime)
    proposal = runtime.core.propose_rewrite([{"op": "learning", "field": "exploration", "value": 0.2}])
    monkeypatch.setattr("mind_seed.runtime.select_future", lambda *a, **k: pytest.fail("negative rechecked"))
    result = runtime.commit_rewrite(proposal)
    assert not result["accepted"] and not result["proof_checked"]
    assert result["certificate"] is None and result["screening"]["proof_checked"] is False
    assert runtime.core.rewrite_count == 0 and runtime.core.config.exploration == 0


def test_certargmax_action_bounds_and_forced_first_action():
    runtime = born()
    runtime.set_goal(positive_action_goal(5), authority="owner")
    authorize(runtime)
    actions = [{"act.motor": value} for value in (-1.0, 0.0, 1.0)]
    quantum = FutureQuantum(instructions=100000, opportunities=3, branches=24)
    bounds = [action_bounds(runtime, action, quantum) for action in actions]
    assert len(bounds) == 3
    assert all("lower" in bound and "upper" in bound for bound in bounds)
    chosen = certified_action(runtime, actions, quantum, epsilon="1")
    assert chosen["status"] in ("CERTIFIED", "INCOMPLETE")
    assert len(chosen["bounds"]) == 3
    forced = {"act.motor": 1.0}
    runtime._pending_forced = forced
    record = runtime.tick()
    assert record["actions"] == forced
    with pytest.raises(TypeError):
        runtime.tick(forced_actions=forced)


def _make_falsified_runtime(tmp_path=None):
    """Helper: runtime with a one-model prior falsified by one wait() call."""
    runtime = born(tmp_path)
    prior = authorize(runtime, geometric=True)
    finite = PriorSpec(prior.capability, prior.base, models=[prior.base], weights=["1"])
    runtime.authorize_future(finite, FutureQuantum(), authority="owner")
    runtime.wait()
    assert posterior_bounds(runtime)["status"] == "MODEL_CLASS_FALSIFIED"
    return runtime


def test_close_failed_future_rejects_valid_posterior():
    """close_failed_future must refuse unless posterior is MODEL_CLASS_FALSIFIED."""
    runtime = born()
    authorize(runtime)
    assert posterior_bounds(runtime)["status"] == "VALID"
    digest = runtime.state_digest()
    with pytest.raises(GateError, match="falsified"):
        runtime.close_failed_future(expected_state_digest=digest, reason="test", authority="owner")


def test_close_failed_future_rejects_bad_digest(tmp_path):
    """Wrong expected_state_digest must be rejected before any mutation."""
    runtime = _make_falsified_runtime(tmp_path)
    with pytest.raises(GateError, match="expected_state_digest"):
        runtime.close_failed_future(expected_state_digest="0" * 64, reason="test", authority="owner")
    # Live state must still be unchanged.
    assert runtime.future is not None
    assert posterior_bounds(runtime)["status"] == "MODEL_CLASS_FALSIFIED"


def test_close_failed_future_rejects_wrong_authority(tmp_path):
    """Non-owner authority must be rejected."""
    runtime = _make_falsified_runtime(tmp_path)
    digest = runtime.state_digest()
    with pytest.raises(GateError):
        runtime.close_failed_future(expected_state_digest=digest, reason="test", authority="core")


def test_close_failed_future_archives_evidence_and_drops_prior(tmp_path):
    """A MODEL_CLASS_FALSIFIED prior is archived to artifact and cleared from live state."""
    from mind_seed.future import posterior_bounds
    runtime = _make_falsified_runtime(tmp_path)
    old_future = copy.deepcopy(runtime.future)
    digest = runtime.state_digest()
    result = runtime.close_failed_future(
        expected_state_digest=digest,
        reason="test-close-falsified",
        authority="owner",
    )
    assert result["status"] == "CLOSED"
    assert result["support"]["status"] == "MODEL_CLASS_FALSIFIED"
    assert runtime.future is None
    # Artifact must exist and be readable.
    assert result["artifact"] is not None
    art_name = result["artifact"]["name"]
    assert art_name.startswith("closed_future_")
    payload = (tmp_path / "artifacts" / art_name).read_bytes()
    import json as _json
    archive = _json.loads(payload)
    assert archive["reason"] == "test-close-falsified"
    assert archive["support"]["status"] == "MODEL_CLASS_FALSIFIED"
    assert archive["future"]["prior"] == old_future["prior"]
    assert len(archive["future"]["journal"]) == len(old_future["journal"])
    # Core step, learning parameters, and budget are unchanged.
    assert runtime.core.step_index == 0  # born() starts at 0 then wait() → still 0

    # future.closed event is in the Core event history.
    events = runtime.core.all_events()
    closed = [e for e in events if e.get("type") == "future.closed"]
    assert len(closed) == 1
    assert closed[0]["payload"]["reason"] == "test-close-falsified"


def test_close_failed_future_survives_checkpoint_restore(tmp_path):
    """Closed state checkpointed and restored must have future=None and the event."""
    runtime = _make_falsified_runtime(tmp_path)
    digest = runtime.state_digest()
    runtime.close_failed_future(
        expected_state_digest=digest, reason="test-close-restore", authority="owner"
    )
    runtime.save_checkpoint()
    r2 = SeedRuntime(SeedCore(), ToySignalOrgan(),
                     birth=BirthSpec.local(ToySignalOrgan().describe(),
                                           SeedCore().config, budget=805),
                     checkpoint_dir=tmp_path, budget=805)
    assert r2.restore_latest()
    assert r2.future is None
    assert any(e.get("type") == "future.closed"
               for e in r2.core.all_events())


def test_close_failed_future_no_prior_raises():
    """Calling close when no prior is active must raise GateError."""
    runtime = born()
    assert runtime.future is None
    digest = runtime.state_digest()
    with pytest.raises(GateError, match="no authorized causal prior"):
        runtime.close_failed_future(expected_state_digest=digest, reason="x", authority="owner")


# --- New tests added for the tightened close_failed_future contract -----------

def test_close_failed_future_requires_checkpoint(tmp_path):
    """Course handoff (authorize_future) requires a checkpoint store.

    The falsified-runtime setup now needs a checkpoint store for the
    authorize_future handoff; without one the handoff raises before
    close_failed_future is ever reached.  This is the new contract: a live
    future cannot be replaced without a durable checkpoint store.
    """
    runtime = born()  # no checkpoint store
    prior = authorize(runtime, geometric=True)
    finite = PriorSpec(prior.capability, prior.base, models=[prior.base], weights=["1"])
    with pytest.raises(GateError, match="checkpoint store"):
        runtime.authorize_future(finite, FutureQuantum(), authority="owner")
    # First course is untouched.
    assert runtime.future is not None
    assert runtime.future["prior"] == prior.state_dict()


def test_close_failed_future_idempotent_after_new_prior(tmp_path):
    """Repeating a close request after a new prior is established must return
    ALREADY_CLOSED for the old digest without touching the new prior."""
    runtime = _make_falsified_runtime(tmp_path)
    old_digest = runtime.state_digest()
    close_result = runtime.close_failed_future(
        expected_state_digest=old_digest,
        reason="test-idempotent",
        authority="owner",
    )
    assert close_result["status"] == "CLOSED"
    # Establish a new prior.
    runtime.save_checkpoint()
    authorize(runtime)
    new_future = copy.deepcopy(runtime.future)
    new_digest = runtime.state_digest()
    assert new_digest != old_digest

    # Repeat the old close request: must return ALREADY_CLOSED, not touch new prior.
    result2 = runtime.close_failed_future(
        expected_state_digest=old_digest,
        reason="test-idempotent",
        authority="owner",
    )
    assert result2["status"] == "ALREADY_CLOSED"
    assert result2["artifact"] == close_result["artifact"]
    # New prior must be untouched.
    assert runtime.future == new_future
    assert runtime.state_digest() == new_digest


def test_close_failed_future_conflict_reason_raises(tmp_path):
    """A second request with a different reason must be rejected, not silently accepted."""
    runtime = _make_falsified_runtime(tmp_path)
    digest = runtime.state_digest()
    runtime.close_failed_future(
        expected_state_digest=digest, reason="original-reason", authority="owner")
    with pytest.raises(GateError, match="reason conflicts"):
        runtime.close_failed_future(
            expected_state_digest=digest, reason="different-reason", authority="owner")


def test_close_failed_future_conflict_authority_raises(tmp_path):
    """A second close request with a different authority must be rejected.

    The birth spec grants both ``owner`` and ``operator`` so both are
    authorised callers; the conflict arises from the *mismatch* between the
    stored authority in the first close record and the authority in the retry.
    """
    # Build a BirthSpec that accepts two authorities.
    core = SeedCore(CoreConfig(initial_nodes=1, initial_edges=0, exploration=0))
    organ = ToySignalOrgan()
    spec = organ.describe()
    birth = BirthSpec(
        "local.passive", spec.state_dict(),
        {"models": [{"*": "1"}], "weights": ["1"], "tail": "0"},
        ("owner", "operator"),                          # both accepted
        {key: max(lo, min(hi, 0.0)) for key, (lo, hi) in spec.action_limits.items()},
        {"budget": 805.0, **{name: getattr(core.config, name) for name in
                              ("max_nodes", "max_edges", "memory_capacity", "event_capacity")}},
    )
    runtime = SeedRuntime(core, organ, birth=birth,
                          checkpoint_dir=tmp_path, budget=805.0)
    # Build a falsified prior.
    prior = authorize(runtime, geometric=True)
    finite = PriorSpec(prior.capability, prior.base, models=[prior.base], weights=["1"])
    runtime.authorize_future(finite, FutureQuantum(), authority="owner")
    runtime.wait()
    assert posterior_bounds(runtime)["status"] == "MODEL_CLASS_FALSIFIED"

    digest = runtime.state_digest()
    # First close: owner.
    runtime.close_failed_future(
        expected_state_digest=digest, reason="test-auth-conflict", authority="owner")
    # Retry with operator (also authorised, but authority differs from the record).
    with pytest.raises(GateError, match="authority conflicts"):
        runtime.close_failed_future(
            expected_state_digest=digest, reason="test-auth-conflict", authority="operator")


def test_close_failed_future_restore_rejects_corrupt_artifact(tmp_path):
    """If a future.closed artifact is corrupted on disk, restore_latest must fail."""
    runtime = _make_falsified_runtime(tmp_path)
    digest = runtime.state_digest()
    close_result = runtime.close_failed_future(
        expected_state_digest=digest, reason="test-corrupt", authority="owner")
    runtime.save_checkpoint()
    # Corrupt the artifact by overwriting it with junk (bypassing write_artifact).
    artifact_path = tmp_path / "artifacts" / close_result["artifact"]["name"]
    artifact_path.write_bytes(b"corrupted-artifact-content")
    # A fresh runtime must fail to restore.
    r2 = SeedRuntime(SeedCore(), ToySignalOrgan(),
                     birth=BirthSpec.local(ToySignalOrgan().describe(),
                                           SeedCore().config, budget=805),
                     checkpoint_dir=tmp_path, budget=805)
    from mind_seed.checkpoint import CheckpointError as _CE
    with pytest.raises(_CE):
        r2.restore_latest()


def test_close_failed_future_state_invariant(tmp_path):
    """close_failed_future must not change learning parameters, step count,
    remaining budget, risk, or existing evaluations — only the future contract
    and the future.closed event change."""
    runtime = _make_falsified_runtime(tmp_path)
    state_before = runtime.state_dict()
    digest = runtime.state_digest()

    runtime.close_failed_future(
        expected_state_digest=digest, reason="test-invariant", authority="owner")

    state_after = runtime.state_dict()

    # All six learning weight tables must be unchanged.
    for key in ("input_weights", "prediction_weights", "prediction_bias",
                "observation_effects", "action_effects", "conditional_effects"):
        assert state_before["core"][key] == state_after["core"][key], \
            f"learning parameter {key!r} changed"
    # Node contents (bias, program, state) and edge table must be unchanged.
    assert state_before["core"]["nodes"] == state_after["core"]["nodes"]
    assert state_before["core"]["edges"] == state_after["core"]["edges"]
    # Step index must be unchanged.
    assert state_before["core"]["step_index"] == state_after["core"]["step_index"]
    # Budget, risk, organ state must be unchanged.
    assert state_before["remaining_budget"] == state_after["remaining_budget"]
    assert state_before["risk"] == state_after["risk"]
    assert state_before["organ"] == state_after["organ"]
    # Evaluations and records must be unchanged.
    assert state_before["evaluations"] == state_after["evaluations"]
    assert state_before["records"] == state_after["records"]
    # future must now be absent.
    assert state_after.get("future") is None
    # Exactly one new future.closed event in the history.
    closed_events = [e for e in runtime.core.all_events() if e.get("type") == "future.closed"]
    assert len(closed_events) == 1


# --- Additional targeted scenarios -----------------------------------------------

def test_close_failed_future_missing_artifact_blocks_retry(tmp_path):
    """If the artifact file is deleted after a close, a retry must refuse, not
    silently return ALREADY_CLOSED with a None artifact."""
    runtime = _make_falsified_runtime(tmp_path)
    digest = runtime.state_digest()
    result = runtime.close_failed_future(
        expected_state_digest=digest, reason="test-missing-art", authority="owner")
    assert result["status"] == "CLOSED"
    # Delete the artifact from disk.
    artifact_path = tmp_path / "artifacts" / result["artifact"]["name"]
    artifact_path.unlink()
    # Retry must fail, not return a success result.
    with pytest.raises(GateError, match="artifact"):
        runtime.close_failed_future(
            expected_state_digest=digest, reason="test-missing-art", authority="owner")


def test_close_failed_future_missing_artifact_blocks_restore(tmp_path):
    """A future.closed event that carries a None artifact reference must prevent
    restore_latest from succeeding.

    The checkpoint is re-saved through the storage layer so the outer integrity
    fields (payload_sha256 / payload_bytes) stay consistent with the tampered
    state; this isolates the *semantic* null-artifact check from any outer
    envelope mismatch that would fail first for an unrelated reason.
    """
    runtime = _make_falsified_runtime(tmp_path)
    digest = runtime.state_digest()
    runtime.close_failed_future(
        expected_state_digest=digest, reason="test-null-art", authority="owner")
    runtime.save_checkpoint()

    # Snapshot the live state *before* the failed restore attempt.
    # The restore attempt uses r2 (a separate runtime object pointing at the
    # same checkpoint directory); it must not change r2's state either.
    r2 = SeedRuntime(SeedCore(), ToySignalOrgan(),
                     birth=BirthSpec.local(ToySignalOrgan().describe(),
                                           SeedCore().config, budget=805),
                     checkpoint_dir=tmp_path, budget=805)
    r2_state_before = r2.state_dict()
    r2_digest_before = r2.state_digest()

    # Tamper via the storage layer so the outer envelope stays self-consistent.
    snap_paths = sorted(tmp_path.glob("checkpoint_*.json"))
    assert snap_paths
    import json as _json
    state = _json.loads(snap_paths[-1].read_text("utf-8"))["state"]
    closed = [e for e in state["core"]["events"] if e.get("type") == "future.closed"]
    assert len(closed) == 1
    closed[0]["payload"]["artifact"] = None
    runtime.checkpoints.save(state, state["sequence"])

    from mind_seed.checkpoint import CheckpointError as _CE
    with pytest.raises(_CE, match="no artifact reference"):
        r2.restore_latest()

    # The failed restore must not have changed r2's live state.
    assert r2.state_dict() == r2_state_before
    assert r2.state_digest() == r2_digest_before


def test_close_artifact_different_content_same_name_raises(tmp_path):
    """If write_artifact is called with the same name but different content,
    it must raise rather than silently overwrite the immutable archive."""
    runtime = _make_falsified_runtime(tmp_path)
    digest = runtime.state_digest()
    result = runtime.close_failed_future(
        expected_state_digest=digest, reason="test-collision", authority="owner")
    artifact_name = result["artifact"]["name"]
    # Try to write different content under the same name.
    with pytest.raises(ValueError, match="collision"):
        runtime.checkpoints.write_artifact(artifact_name, b"different-content")


def test_close_artifact_same_content_is_idempotent(tmp_path):
    """write_artifact with the same name and same content must succeed (idempotent)."""
    runtime = _make_falsified_runtime(tmp_path)
    digest = runtime.state_digest()
    result = runtime.close_failed_future(
        expected_state_digest=digest, reason="test-idem-write", authority="owner")
    artifact_name = result["artifact"]["name"]
    # Read the original bytes.
    original_bytes = (tmp_path / "artifacts" / artifact_name).read_bytes()
    # Re-writing identical content must not raise and must return the same digest.
    rec = runtime.checkpoints.write_artifact(artifact_name, original_bytes)
    assert rec["sha256"] == result["artifact"]["sha256"]
    assert rec["bytes"] == result["artifact"]["bytes"]


def test_rule_call_contract_fuel_change_invalidates_old_certificates(tmp_path, monkeypatch):
    """A certificate issued under one rule_call_contract must be rejected by
    check_future after the contract changes, with a ProofError naming the
    'another life context' branch.

    This covers the real certificate-invalidation path at future.py:1002, not
    just a context-dict inequality.
    """
    runtime = born(tmp_path)
    runtime.core.rules["selection"] = action_rule(-1)
    runtime.set_goal(positive_action_goal(5), authority="owner")
    authorize(runtime)
    proposal = runtime.core.propose_rewrite(
        [{"op": "rule", "name": "selection", "code": action_rule(1)}])
    before = runtime.state_digest()

    # 1. Generate a real certificate under the original contract.
    certificate = certify_future(runtime, proposal)
    assert runtime.state_digest() == before
    assert certificate["support"]["status"] == "VALID"

    # 2. The certificate passes check_future under the original contract.
    assert check_future(runtime, proposal, certificate) == certificate

    # 3. Patch rule_call_contract so only the selection fuel floor changes
    #    (256 -> 257), keeping the rest of the contract identical.  This must
    #    alter rewrite_certificate_context() and therefore context_digest.
    original_contract = runtime.core.rule_call_contract()
    tampered_contract = copy.deepcopy(original_contract)
    tampered_contract["fuel"]["selection"] = 257
    monkeypatch.setattr(runtime.core, "rule_call_contract", lambda: tampered_contract)

    # 4. The subject's underlying state is unchanged; only the contract moved.
    assert runtime.state_digest() == before

    # 5. The context must differ now.
    ctx_after = runtime.rewrite_certificate_context()
    assert ctx_after["rule_call_contract"]["fuel"]["selection"] == 257

    # 6. The original certificate must be rejected by check_future.
    with pytest.raises(ProofError, match="another life context"):
        check_future(runtime, proposal, certificate)

    # 7. The rejection must not have mutated the subject.
    assert runtime.state_digest() == before


def test_close_artifact_missing_future_field_rejected(tmp_path):
    """An artifact with correct hash/size and matching binding fields, but
    missing the ``future`` evidence field, must be rejected at restore."""
    runtime = _make_falsified_runtime(tmp_path)
    digest = runtime.state_digest()
    result = runtime.close_failed_future(
        expected_state_digest=digest, reason="test-missing-future", authority="owner")
    runtime.save_checkpoint()
    artifact_name = result["artifact"]["name"]
    artifact_path = tmp_path / "artifacts" / artifact_name

    # Read the archive, delete the ``future`` field, and rewrite the artifact
    # with the same name.  Because the content changed, write_artifact would
    # raise a collision, so write directly and then re-save the checkpoint
    # with the updated reference through the storage layer so the outer
    # envelope stays consistent.
    import json as _json
    archive = _json.loads(artifact_path.read_bytes())
    del archive["future"]
    new_payload = _json.dumps(archive).encode("utf-8")
    artifact_path.write_bytes(new_payload)
    new_sha = hashlib.sha256(new_payload).hexdigest()
    # Update the checkpoint state to point at the new hash/size.
    snap_paths = sorted(tmp_path.glob("checkpoint_*.json"))
    state = _json.loads(snap_paths[-1].read_text("utf-8"))["state"]
    for ev in state["core"]["events"]:
        if ev.get("type") == "future.closed":
            ev["payload"]["artifact"]["sha256"] = new_sha
            ev["payload"]["artifact"]["bytes"] = len(new_payload)
    runtime.checkpoints.save(state, state["sequence"])

    r2 = SeedRuntime(SeedCore(), ToySignalOrgan(),
                     birth=BirthSpec.local(ToySignalOrgan().describe(),
                                           SeedCore().config, budget=805),
                     checkpoint_dir=tmp_path, budget=805)
    from mind_seed.checkpoint import CheckpointError as _CE
    with pytest.raises(_CE, match="missing required field"):
        r2.restore_latest()


def test_close_artifact_binding_field_mismatch_rejected(tmp_path):
    """An artifact whose hash and size are self-consistent, but whose binding
    ``reason`` differs from the event, must be rejected."""
    runtime = _make_falsified_runtime(tmp_path)
    digest = runtime.state_digest()
    runtime.close_failed_future(
        expected_state_digest=digest, reason="original-reason", authority="owner")
    runtime.save_checkpoint()

    import json as _json
    snap_paths = sorted(tmp_path.glob("checkpoint_*.json"))
    state = _json.loads(snap_paths[-1].read_text("utf-8"))["state"]
    artifact_ref = None
    for ev in state["core"]["events"]:
        if ev.get("type") == "future.closed":
            artifact_ref = ev["payload"]["artifact"]
            # Change the event's reason to something the archive does not carry.
            ev["payload"]["reason"] = "tampered-reason"
    assert artifact_ref is not None
    runtime.checkpoints.save(state, state["sequence"])

    r2 = SeedRuntime(SeedCore(), ToySignalOrgan(),
                     birth=BirthSpec.local(ToySignalOrgan().describe(),
                                           SeedCore().config, budget=805),
                     checkpoint_dir=tmp_path, budget=805)
    from mind_seed.checkpoint import CheckpointError as _CE
    with pytest.raises(_CE, match="reason.*mismatch"):
        r2.restore_latest()


def test_close_failed_future_write_artifact_failure_invariant(tmp_path, monkeypatch):
    """If write_artifact raises OSError, close_failed_future must fail and leave
    the live future, event history, and all other state unchanged."""
    runtime = _make_falsified_runtime(tmp_path)
    digest = runtime.state_digest()
    state_before = runtime.state_dict()
    future_before = copy.deepcopy(runtime.future)
    events_before = len(runtime.core.all_events())

    # Inject an OSError into write_artifact.
    def fail_write(name, payload):
        raise OSError("simulated disk failure")
    monkeypatch.setattr(runtime.checkpoints, "write_artifact", fail_write)

    with pytest.raises(GateError, match="artifact write failed"):
        runtime.close_failed_future(
            expected_state_digest=digest, reason="test-write-fail", authority="owner")

    # Live state must be completely unchanged.
    assert runtime.state_dict() == state_before
    assert runtime.future == future_before
    assert len(runtime.core.all_events()) == events_before


def test_close_failed_future_commit_failure_invariant(tmp_path, monkeypatch):
    """If the journal commit fails after the artifact is written, the live
    state must be unchanged; the artifact may remain on disk (content-
    addressed).  After clearing the failure, a retry must succeed and produce
    exactly one close event, reusing the existing artifact."""
    runtime = _make_falsified_runtime(tmp_path)
    digest = runtime.state_digest()
    state_before = runtime.state_dict()
    future_before = copy.deepcopy(runtime.future)
    events_before = len(runtime.core.all_events())

    # Let write_artifact succeed, then break the commit path.  _commit calls
    # checkpoints.commit(); replace it so it raises after the artifact write.
    artifact_dir = tmp_path / "artifacts"
    original_commit = runtime.checkpoints.commit

    def fail_commit(*a, **k):
        raise OSError("simulated commit failure")
    monkeypatch.setattr(runtime.checkpoints, "commit", fail_commit)

    with pytest.raises(OSError, match="commit failure"):
        runtime.close_failed_future(
            expected_state_digest=digest, reason="test-commit-fail", authority="owner")

    # Live state must be unchanged.
    assert runtime.state_dict() == state_before
    assert runtime.future == future_before
    assert len(runtime.core.all_events()) == events_before

    # The content-addressed artifact may have been written; that is acceptable.
    # Now clear the failure and retry.
    monkeypatch.undo()
    result = runtime.close_failed_future(
        expected_state_digest=digest, reason="test-commit-fail", authority="owner")
    assert result["status"] == "CLOSED"
    # Exactly one future.closed event must exist after the retry.
    closed = [e for e in runtime.core.all_events() if e.get("type") == "future.closed"]
    assert len(closed) == 1
    assert runtime.future is None


# Search identity is optional only for internal searches. Explicit requests and
# persisted candidates are bound to one authorization and one generation turn.
def _search_course(tmp_path=None, *, budget=10000):
    runtime = born(tmp_path, budget=budget)
    model = model_for(runtime)
    prior = PriorSpec(sha256_json(runtime.spec.state_dict()), model,
                      models=[model], weights=["1"])
    receipt = runtime.authorize_future(
        prior, FutureQuantum(instructions=100, opportunities=1), authority="owner",
        request_id="authorization-a", expected_state_digest=runtime.state_digest(),
        goal=GoalSpec(kind="history", history=certify_history_goal({
            "op": "cylinder", "program": [], "fuel": 1, "capacity": 0,
            "default": "0", "horizon": 2})))
    request = {"request_id": "search-a", "authorization_request_id": receipt["request_id"],
               "authorization_request_digest": receipt["request_digest"],
               "expected_state_digest": runtime.state_digest()}
    return runtime, request


def _pending_search(runtime, request, monkeypatch):
    def interrupt(*args, **kwargs):
        raise OSError("interrupted after generation")
    with monkeypatch.context() as patch:
        patch.setattr(runtime, "commit_rewrite", interrupt)
        with pytest.raises(OSError, match="after generation"):
            runtime.search_once(search_request=request)
    assert runtime.rewrite_status["status"] == "CANDIDATE_PENDING"
    return thaw_json(runtime.rewrite_status)


def test_search_contract_unidentified_searches_advance_cursor():
    runtime, _ = _search_course()
    runtime.core.search_cursor = 1  # Empty byte candidate has no proposal.
    first = runtime.search_once()
    before = runtime.remaining_budget
    second = runtime.search_once()
    assert first["cursor_after_generation"] == 2
    assert second["cursor_after_generation"] == 3
    assert runtime.core.search_cursor == 3
    assert runtime.remaining_budget < before


def test_search_contract_explicit_replay_and_conflict():
    runtime, request = _search_course()
    result = runtime.search_once(search_request=request)
    before = runtime.state_dict()
    assert runtime.search_once(search_request=copy.deepcopy(request)) == result
    assert runtime.state_dict() == before
    changed = {**request, "expected_state_digest": "0" * 64}
    with pytest.raises(GateError, match="different content"):
        runtime.search_once(search_request=changed)
    assert runtime.state_dict() == before


@pytest.mark.parametrize("field", ["request_id", "authorization_request_id",
    "authorization_request_digest", "expected_state_digest"])
@pytest.mark.parametrize("value", [None, "", 7])
def test_search_contract_rejects_incomplete_request(field, value):
    runtime, request = _search_course()
    request[field] = value
    before = runtime.state_dict()
    with pytest.raises(GateError, match="search_request"):
        runtime.search_once(search_request=request)
    assert runtime.state_dict() == before


def test_search_contract_rejects_old_course_authorization(tmp_path):
    runtime, request = _search_course(tmp_path)
    runtime.authorize_future(
        PriorSpec(**runtime.future["prior"]), FutureQuantum(**runtime.future["quantum"]),
        authority="owner", request_id="authorization-b",
        expected_state_digest=runtime.state_digest())
    request["expected_state_digest"] = runtime.state_digest()
    before = runtime.state_dict()
    with pytest.raises(GateError, match="current course binding"):
        runtime.search_once(search_request=request)
    assert runtime.state_dict() == before


@pytest.mark.parametrize("field", ["search_request_digest", "candidate_digest", "anchor_digest",
    "authorization_request_digest", "source", "operations_digest"])
def test_search_contract_pending_tamper_is_rejected_without_changes(field, monkeypatch):
    runtime, request = _search_course()
    pending = _pending_search(runtime, request, monkeypatch)
    pending[field] = "0" * 64
    runtime.rewrite_status = freeze_json(pending)
    before = runtime.state_dict()
    with pytest.raises(GateError):
        runtime.search_once(search_request=request)
    assert runtime.state_dict() == before


def test_search_contract_pending_saved_request_is_complete(monkeypatch):
    runtime, request = _search_course()
    pending = _pending_search(runtime, request, monkeypatch)
    del pending["search_request"]["expected_state_digest"]
    runtime.rewrite_status = freeze_json(pending)
    before = runtime.state_dict()
    with pytest.raises(GateError, match="search_request"):
        runtime.search_once(search_request=request)
    assert runtime.state_dict() == before


@pytest.mark.parametrize("explicit", [True, False])
def test_search_contract_pending_pause_preserves_and_resumes_candidate(tmp_path, monkeypatch, explicit):
    runtime, request = _search_course(tmp_path)
    request = request if explicit else None
    pending = _pending_search(runtime, request, monkeypatch)
    budget = runtime.remaining_budget
    runtime._commit(budget=0, advance=False)
    runtime.save_checkpoint()
    restored = born(tmp_path, budget=10000)
    restored.restore_latest()
    before = restored.state_dict()
    pause = restored.search_once(search_request=request)
    assert pause["status"] == "INSUFFICIENT_RESERVE"
    assert pause["paused"] and pause["candidate_pending"]
    assert pause["candidate_digest"] == pending["candidate_digest"]
    assert pause["source"] == pending["source"]
    assert pause["operations_digest"] == pending["operations_digest"]
    assert pause["certification_cost"] == "0"
    assert restored.state_dict() == before
    # Fixture-only budget restoration uses the storage boundary. It isolates
    # candidate recovery from resource grants, which change causal history.
    restored._commit(budget=budget, advance=False)
    result = restored.search_once(search_request=request)
    assert result["candidate_digest"] == pending["candidate_digest"]
    assert result["cursor_after_generation"] == pending["cursor_after_generation"]
    assert result["generation_cost"] == pending["generation_cost"]
    assert restored.core.search_cursor == pending["cursor_after_generation"]


def test_search_contract_generation_budget_pause_is_stable():
    runtime, request = _search_course(budget=1)
    result = runtime.search_once(search_request=request)
    before = runtime.state_dict()
    assert result["status"] == "INSUFFICIENT_RESERVE"
    assert result["paused"] and not result["candidate_pending"]
    assert not result["candidate_generated"]
    assert result["generation_cost"] == result["certification_cost"] == "0"
    assert runtime.search_once(search_request=request) == result
    assert runtime.state_dict() == before


def test_search_contract_invalid_generated_candidate_retains_source(monkeypatch):
    runtime, request = _search_course()
    def invalid(core, contract):
        core.search_cursor += 1
        return core.propose_rewrite([{"op": "unsupported"}], source="proposal_rule")
    monkeypatch.setattr(SeedCore, "next_rewrite", invalid)
    result = runtime.search_once(search_request=request)
    assert result["status"] == "INVALID_CANDIDATE"
    assert result["source"] == "proposal_rule"
    assert result["operations_digest"] == sha256_json([{"op": "unsupported"}])
    assert result["candidate_generated"] and result["cursor_after_generation"] == 1
    assert result["generation_cost"] is not None and result["certification_cost"] == "0"
    assert result["candidate_digest"] is None  # Construction never succeeded.
    assert runtime.rewrite_status == result


def test_search_contract_final_builder_preserves_known_candidate(monkeypatch):
    runtime, request = _search_course()
    pending = _pending_search(runtime, request, monkeypatch)
    result = runtime._search_final_result(status="INVALID_CANDIDATE", search_context=pending)
    for key in ("source", "operations_digest", "candidate_digest", "candidate_generated",
                "cursor_after_generation", "generation_cost", "certification_cost"):
        assert result[key] == pending[key]


def test_search_contract_storage_value_error_does_not_become_candidate_failure(tmp_path, monkeypatch):
    runtime, request = _search_course(tmp_path)
    _pending_search(runtime, request, monkeypatch)
    before = runtime.state_dict()
    def broken_storage(*args, **kwargs):
        raise ValueError("storage failure")
    monkeypatch.setattr(runtime.checkpoints, "commit", broken_storage)
    with pytest.raises(ValueError, match="storage failure"):
        runtime.search_once(search_request=request)
    assert runtime.state_dict() == before


@pytest.mark.parametrize("field", ["request_id", "authorization_request_id",
    "authorization_request_digest", "expected_state_digest"])
def test_search_contract_missing_field_is_rejected(field):
    runtime, request = _search_course()
    del request[field]
    before = runtime.state_dict()
    with pytest.raises(GateError, match="exactly four"):
        runtime.search_once(search_request=request)
    assert runtime.state_dict() == before


def test_search_contract_additional_field_is_rejected():
    runtime, request = _search_course()
    request["extra"] = "ignored identity is forbidden"
    before = runtime.state_dict()
    with pytest.raises(GateError, match="exactly four"):
        runtime.search_once(search_request=request)
    assert runtime.state_dict() == before


def test_search_contract_terminal_missing_digest_cannot_replay():
    runtime, request = _search_course()
    runtime.search_once(search_request=request)
    saved = thaw_json(runtime.rewrite_status)
    del saved["search_request_digest"]
    runtime.rewrite_status = freeze_json(saved)
    before = runtime.state_dict()
    with pytest.raises(GateError, match="different content"):
        runtime.search_once(search_request=request)
    assert runtime.state_dict() == before


@pytest.mark.parametrize("explicit", [True, False])
def test_search_contract_existing_pending_record_keeps_original_identity(monkeypatch, explicit):
    runtime, request = _search_course()
    request = request if explicit else None
    pending = _pending_search(runtime, request, monkeypatch)
    for field in ("anchor", "anchor_digest", "source", "operations_digest", "candidate_generated",
                  "certification_cost", "authorization_request_id", "authorization_request_digest"):
        del pending[field]
    runtime.rewrite_status = freeze_json(pending)
    result = runtime.search_once(search_request=request)
    assert result["candidate_digest"] == pending["candidate_digest"]
    assert result["source"] == pending["proposal"]["source"]
    assert result["operations_digest"] == sha256_json(pending["proposal"]["operations"])
    assert result["search_request_id"] == (request["request_id"] if explicit else None)


def test_search_contract_tampered_pending_proposal_must_match_candidate_digest(monkeypatch):
    runtime, request = _search_course()
    pending = _pending_search(runtime, request, monkeypatch)
    pending["proposal"]["operations"] = [{"op": "learning", "field": "trace_decay", "value": 0.321}]
    pending["operations_digest"] = sha256_json(pending["proposal"]["operations"])
    runtime.rewrite_status = freeze_json(pending)
    before = runtime.state_dict()
    with pytest.raises(GateError, match="candidate_digest"):
        runtime.search_once(search_request=request)
    assert runtime.state_dict() == before


def test_search_contract_commit_construction_failure_retains_known_evidence(monkeypatch):
    runtime, request = _search_course()
    pending = _pending_search(runtime, request, monkeypatch)
    original = runtime.core.rewrite_candidate
    calls = 0
    def fail_second(proposal):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise ValueError("candidate construction failed")
        return original(proposal)
    monkeypatch.setattr(runtime.core, "rewrite_candidate", fail_second)
    result = runtime.search_once(search_request=request)
    assert result["status"] == "INVALID_CANDIDATE"
    for key in ("source", "operations_digest", "candidate_digest", "candidate_generated",
                "cursor_after_generation", "generation_cost", "certification_cost"):
        assert result[key] == pending[key]


@pytest.mark.parametrize("field", ["search_request_digest", "candidate_digest", "goal_digest",
    "goal_epoch", "prior_digest", "quantum_digest", "journal_digest", "cursor_after_generation"])
def test_search_contract_pending_missing_required_binding_rejected(field, monkeypatch):
    runtime, request = _search_course()
    pending = _pending_search(runtime, request, monkeypatch)
    del pending[field]
    runtime.rewrite_status = freeze_json(pending)
    before = runtime.state_dict()
    with pytest.raises(GateError):
        runtime.search_once(search_request=request)
    assert runtime.state_dict() == before


@pytest.mark.parametrize("search", [False, True])
def test_search_contract_feedback_receipt_survives_without_new_search(tmp_path, search):
    runtime = born(tmp_path, budget=10000)
    runtime.set_goal(GoalSpec.feedback(history=certify_history_goal({
        "op": "cylinder", "program": [], "fuel": 1, "capacity": 0,
        "default": "0", "horizon": 2})), authority="owner")
    authorize(runtime, quantum=FutureQuantum(instructions=100, opportunities=1), geometric=True)
    receipt = runtime.search_once()
    action = runtime.tick()
    assert runtime.rewrite_status == receipt
    cursor = runtime.core.search_cursor
    result = runtime.feedback(evaluation_id="feedback-search-contract",
                              command_id=action["command_id"], value=0,
                              authority="owner", search=search)
    assert result["status"] == "SETTLED"
    if search:
        assert runtime.core.search_cursor == cursor + 1
        assert runtime.rewrite_status != receipt
        assert result["rewrite"] == runtime.rewrite_status
    else:
        assert runtime.core.search_cursor == cursor
        assert runtime.rewrite_status == receipt
        assert result["rewrite"] is None
    runtime.save_checkpoint()
    restored = born(tmp_path, budget=10000)
    restored.restore_latest()
    assert restored.state_dict() == runtime.state_dict()
    assert restored.rewrite_status == runtime.rewrite_status
    # Switching course clears the receipt rather than carrying it into a new prior.
    authorize(restored, quantum=FutureQuantum(instructions=100, opportunities=1))
    assert restored.rewrite_status is None


# ---------------------------------------------------------------------------
# Incremental _posterior cache tests (Change B validation)
# ---------------------------------------------------------------------------

def _two_model_prior(runtime):
    """Two models: one that always predicts the same thing, one different."""
    m1 = model_for(runtime)
    m2 = copy.deepcopy(m1)
    # m2 uses a slightly different default schedule answer so its likelihood
    # will diverge after a few observations.
    m2["default"]["schedule"] = [{"mass": "1", "answer": {"method": "wait", "args": [], "kwargs": {}}}]
    prior = PriorSpec(
        sha256_json(runtime.spec.state_dict()), m1,
        models=[m1, m2], weights=["1/2", "1/2"],
    )
    runtime.authorize_future(
        prior, FutureQuantum(instructions=100000, opportunities=3), authority="owner",
    )
    return prior


def test_posterior_incremental_cache_populated_after_journal_entries():
    """After wait() calls, runtime.future['likelihood'] is fully populated."""
    runtime = born()
    _two_model_prior(runtime)
    assert runtime.future["likelihood"]["upto"] == 0  # freshly authorized, no journal yet

    runtime.wait()
    runtime.wait()
    runtime.wait()

    cache = runtime.future["likelihood"]
    journal = runtime.future["journal"]
    assert cache["upto"] == len(journal), "cache must be up to date with the journal"
    count = FutureQuantum(**runtime.future["quantum"]).models
    assert cache["count"] == count
    assert len(cache["values"]) == 2


def test_posterior_incremental_equals_full_recompute():
    """_posterior with cache gives same result as full recompute (no cache)."""
    runtime = born()
    _two_model_prior(runtime)
    runtime.wait()
    runtime.wait()
    runtime.wait()

    # Result with cache.
    bounds_cached = posterior_bounds(runtime)

    # Result without cache: strip it and recompute.
    future_nocache = dict(runtime.future)
    future_nocache.pop("likelihood", None)
    runtime.future = future_nocache
    bounds_nocache = posterior_bounds(runtime)

    assert bounds_cached["lower"] == bounds_nocache["lower"]
    assert bounds_cached["upper"] == bounds_nocache["upper"]
    assert bounds_cached["status"] == bounds_nocache["status"]


def test_posterior_incremental_partial_cache_equals_full_recompute():
    """_posterior works correctly when cache only covers a prefix of the journal."""
    from fractions import Fraction as Fr
    runtime = born()
    prior = _two_model_prior(runtime)

    # Add 3 journal entries (the cache auto-updates to upto=3).
    runtime.wait()
    runtime.wait()
    runtime.wait()

    # Truncate cache to cover only the first 1 entry (simulate partial cache).
    from mind_seed.future import _fold_likelihood, _posterior, PriorSpec, FutureQuantum
    history = runtime.core._history_view()
    entries, _ = prior.prefix(FutureQuantum(**runtime.future["quantum"]).models)
    partial_values = _fold_likelihood(
        entries, history, runtime.future["journal"][:1],
        [Fr(1)] * len(entries), 0,
    )
    future_partial = dict(runtime.future)
    future_partial["likelihood"] = {
        "count": FutureQuantum(**runtime.future["quantum"]).models,
        "upto": 1,
        "values": [str(v) for v in partial_values],
    }
    runtime.future = future_partial

    bounds_partial = posterior_bounds(runtime)

    future_nocache = dict(runtime.future)
    future_nocache.pop("likelihood", None)
    runtime.future = future_nocache
    bounds_nocache = posterior_bounds(runtime)

    assert bounds_partial["lower"] == bounds_nocache["lower"]
    assert bounds_partial["upper"] == bounds_nocache["upper"]


def test_likelihood_cache_round_trips_through_save_restore(tmp_path):
    """Saving and restoring a runtime with likelihood cache preserves it byte-for-byte."""
    runtime = born(tmp_path)
    _two_model_prior(runtime)
    runtime.wait()
    runtime.wait()

    cache_before = copy.deepcopy(runtime.future["likelihood"])
    runtime.save_checkpoint()

    restored = born(tmp_path)
    assert restored.restore_latest()
    assert restored.future["likelihood"] == cache_before


def test_tampered_likelihood_cache_is_discarded(tmp_path):
    """A tampered likelihood cache is silently discarded, not treated as evidence.

    The journal is the durable record; the cache is a performance optimisation.
    When check_future_state detects a mismatch it removes the stale cache so the
    next live commit rebuilds it, and the rest of the future state is accepted.
    """
    from mind_seed.future import check_future_state

    runtime = born(tmp_path)
    _two_model_prior(runtime)
    runtime.wait()
    runtime.wait()

    future = thaw_json(runtime.future)
    values = list(future["likelihood"]["values"])
    values[0] = "99999/1"
    future["likelihood"]["values"] = values

    check_future_state(future, runtime.core, runtime.spec, runtime.birth)
    # The stale cache must have been removed from the state dict.
    assert "likelihood" not in future


def test_old_future_without_likelihood_passes_check_future_state():
    """Legacy future states without 'likelihood' key are accepted unchanged."""
    from mind_seed.future import check_future_state

    runtime = born()
    _two_model_prior(runtime)
    runtime.wait()

    # Strip the likelihood cache to simulate a pre-B state.
    future = thaw_json(runtime.future)
    future.pop("likelihood", None)
    assert "likelihood" not in future

    # Must not raise.
    check_future_state(future, runtime.core, runtime.spec, runtime.birth)
