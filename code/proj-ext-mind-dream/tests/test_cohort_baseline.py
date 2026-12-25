"""B3 §6: concurrent-learning cohort baseline, rolling cohort state machine and
four-quadrant auxiliary judgment replacing the Tier-2 birth-snapshot rollback window.

These gates are pre-registered and falsifiable. They assert the NEW semantics:
the baseline is one persistent concurrent learner (never reset, private learning
preserved), REJECT returns to that same learned baseline (not a birth snapshot),
the cohort rolls members without a 2-step seal, and the local birth measurement
treats logits=None as UNAVAILABLE rather than a zero function-preserving claim.
"""

import copy
from fractions import Fraction

import pytest

from mind_seed import (BirthSpec, CoreConfig, GoalSpec, SeedCore, SeedRuntime,
                      ToySignalOrgan)
from mind_seed.checkpoint import CheckpointError
from mind_seed.gate import GateError
from mind_seed.organ import CharacterOrgan
from mind_seed.schema import canonical_bytes, thaw_json


def born(path=None, organ=None, *, authorize_goal=True, budget=100):
    core = SeedCore(CoreConfig(initial_nodes=2, initial_edges=1, exploration=0))
    organ = organ or ToySignalOrgan(drift=0, action_gain=0)
    runtime = SeedRuntime(core, organ, budget=budget, checkpoint_dir=path,
                          birth=BirthSpec.local(organ.describe(), core.config, budget=budget))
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


def add_node_offer(monkeypatch):
    def offer(core, contract):
        core.search_cursor += 1
        return core.propose_rewrite([{"op": "add_node"}], source="fixed_grammar")
    monkeypatch.setattr(SeedCore, "next_rewrite", offer)


# --- Gate 1: the baseline absorbs the same real experience and keeps learning;
#     its private parameters change with experience and _copy_life never
#     overwrites that private learning. ---

def test_baseline_is_persistent_and_never_reset_across_members(monkeypatch):
    runtime = born()
    add_node_offer(monkeypatch)
    assert runtime.cohort_baseline is None
    runtime.develop(trial_feedbacks=2)
    first = runtime.cohort_baseline
    assert first is not None
    # The baseline graph is the pre-first-member live shape; it never develops.
    base_nodes = len(first["nodes"])
    base_uid = first["next_uid"]
    # A second rolling member must NOT re-clone/reset the baseline from grown live.
    runtime.develop(trial_feedbacks=2)
    second = runtime.cohort_baseline
    assert second is not None
    assert len(second["nodes"]) == base_nodes  # not re-cloned from the grown live
    assert second["next_uid"] >= base_uid       # high-water mark persists, no reset
    assert len(runtime.core.nodes) > base_nodes  # live grew; baseline did not


def test_baseline_private_learning_survives_copy_life(monkeypatch):
    runtime = born()
    constant_prediction(monkeypatch, 1)
    runtime.develop(trial_feedbacks=2)
    bias_before = dict(runtime._concurrent_baseline().prediction_bias)
    command = runtime.tick()["command_id"]
    runtime.feedback("score", command, -1, authority="owner", search=False)
    trial, baseline = runtime._growth_baseline()
    # The baseline learned the real feedback on its own graph: its readout bias
    # moved away from the birth value, and _copy_life(live, baseline) must not
    # restore the live evidence over the baseline's private learning.
    base_evidence = copy.deepcopy(baseline.evidence)
    base_bias = copy.deepcopy(baseline.prediction_bias)
    runtime._copy_life(runtime.core, baseline)
    assert baseline.evidence == base_evidence  # private, not overwritten
    assert baseline.prediction_bias == base_bias
    assert base_bias != bias_before  # the real feedback was learned


# --- Gate 2: REJECT switches to the same concurrent-learning baseline (not a
#     birth snapshot); real experience and ordinary learning during the window
#     are kept; life/cost/UID are never refunded. ---

def test_reject_installs_concurrent_learned_baseline_not_birth_snapshot(monkeypatch):
    runtime = born()
    constant_prediction(monkeypatch, 1)
    birth_bias = dict(runtime.core.prediction_bias)
    runtime.develop(trial_feedbacks=1)
    command = runtime.tick()["command_id"]
    uid_before = runtime.core._next_uid
    receipt = runtime.feedback("reject", command, -1, authority="owner")
    result = receipt["rewrite"]
    assert result["status"] == "TRIAL_REVERTED"
    assert "prediction" not in runtime.core.rules
    # The installed baseline learned during the window: its bias is NOT the birth
    # snapshot value (it absorbed the same real feedback on its own graph).
    assert runtime.core.prediction_bias != birth_bias
    # UID is a high-water mark: never refunded/regressed on reject.
    assert runtime.core._next_uid >= uid_before
    assert runtime.core.ensure_experience()["updates"] > 0


# --- Gate 3: the cohort state machine transitions legally and rolls members
#     without a 2-step seal. ---

def test_cohort_state_machine_rolls_members_without_two_step_seal(monkeypatch):
    runtime = born()
    add_node_offer(monkeypatch)
    runtime.develop(trial_feedbacks=4)
    assert runtime.growth_trial["state"] == "ACTIVE"
    # A second member rolls into the SAME active cohort (no seal after 2).
    runtime.develop(trial_feedbacks=4)
    assert runtime.growth_trial["state"] == "ACTIVE"
    assert len(runtime.growth_trial["members"]) == 2


# --- Gate 4: multi-member local_score_delta is UNKNOWN (no per-member causal
#     claim borrowed from the group Δ). ---

def test_multi_member_local_score_delta_is_unknown(monkeypatch):
    runtime = born()
    add_node_offer(monkeypatch)
    runtime.develop(trial_feedbacks=4)
    runtime.develop(trial_feedbacks=4)
    assert len(runtime.growth_trial["members"]) == 2
    for member in runtime.growth_trial["members"]:
        assert member["local_score_delta"] == "UNKNOWN"


# --- Gate 5: logits=None is UNAVAILABLE, never a zero function-preserving claim. ---

def test_logit_none_is_unavailable_not_zero():
    from mind_seed.runtime import SeedRuntime as RT
    # A non-default prediction program returns logits=None. The local birth
    # measurement must report UNAVAILABLE, not coerce to {} and claim d==0.
    core = SeedCore(CoreConfig(initial_nodes=2, initial_edges=1, exploration=0))
    core.rules["prediction"] = [
        ["const", 0, 0], ["emit", "predict.default", 0], ["const", 0, 0]]
    core.rules["prediction"] += [["emit", ch, 0] for ch in core.output_channels]
    core.rules["prediction"] += [["halt"]]
    context = core.capture_context()
    actions = {ch: 0.0 for ch in core.action_channels}
    predictions, logits = core._prediction_evaluator(context)(actions)
    assert logits is None
    diff = RT._local_birth_logit_diff(core, core, context, actions)
    assert diff == "UNAVAILABLE"


# --- Gate 6: a baseline computation failure pauses the cohort; live never runs
#     alone while the baseline is paused. ---

def test_baseline_failure_pauses_cohort(tmp_path, monkeypatch):
    runtime = born(path=tmp_path)
    constant_prediction(monkeypatch, 1)
    runtime.develop(trial_feedbacks=2)
    # In think the baseline's whole-graph forward runs first, then live's (so a
    # baseline failure leaves live unstepped). Force the baseline (first) call to
    # fail; no speculative Clock may commit and live never steps.
    from mind_seed.runtime import SeedRuntime as RT
    original = RT._think_state_step
    calls = []
    def fake(core, drive, inputs, fuel):
        calls.append(core)
        if len(calls) == 1:
            return None, "Invalid"
        return original(core, drive, inputs, fuel)
    monkeypatch.setattr(RT, "_think_state_step", staticmethod(fake))
    digest = runtime.core.state_digest()
    neural, sequence = runtime.core.neural_clock, runtime.sequence
    with pytest.raises(GateError, match="cohort paused"):
        runtime.think()
    assert runtime.growth_trial["state"] == "PAUSED"
    assert "baseline computation failed" in runtime.halted
    assert runtime.core.state_digest() == digest
    assert (runtime.core.neural_clock, runtime.sequence) == (neural, sequence)
    # The persisted halt closes ordinary entries before another forward can run.
    with pytest.raises(RuntimeError, match="cohort paused"):
        runtime.think()
    assert len(calls) == 1
    restored = born(path=tmp_path, authorize_goal=False)
    assert restored.restore_latest() is True
    assert restored.growth_trial["state"] == "PAUSED"
    assert restored.core.state_digest() == digest
    with pytest.raises(RuntimeError, match="cohort paused"):
        restored.think()
    assert len(calls) == 1


# --- Gate 7: IDLE concurrent learning. After a cohort finishes, the persistent
#     baseline keeps learning every real action AND its teacher feedback on its
#     own native graph (§6). The private context is stored at action time and
#     consumed/popped at feedback; every commit keeps the single-writer organ
#     boundary (checkpoints on). This is the consumer of cohort_contexts. ---

def test_idle_baseline_learns_real_feedback_under_single_writer(tmp_path, monkeypatch):
    runtime = born(path=tmp_path)
    constant_prediction(monkeypatch, 1)
    runtime.develop(trial_feedbacks=1)
    command = runtime.tick()["command_id"]
    runtime.feedback("cohort.score", command, -1, authority="owner", search=False)
    # The cohort finished (expected=1); the ONE persistent baseline survives IDLE.
    assert runtime.growth_trial is None
    assert runtime.cohort_baseline is not None
    bias_before = dict(runtime._concurrent_baseline().prediction_bias)
    # An IDLE real action stores the baseline's private context for later feedback.
    idle_command = runtime.tick()["command_id"]
    assert idle_command in runtime.cohort_contexts
    runtime.feedback("idle.score", idle_command, -1, authority="owner", search=False)
    # The settled context is consumed exactly once (popped, no duplicate learning).
    assert idle_command not in runtime.cohort_contexts
    # The baseline learned the real IDLE teacher feedback on its own graph.
    bias_after = dict(runtime._concurrent_baseline().prediction_bias)
    assert bias_after != bias_before
    # A cold restore through the retained chain rebuilds the same IDLE baseline.
    core2 = SeedCore(CoreConfig(initial_nodes=2, initial_edges=1, exploration=0))
    organ2 = ToySignalOrgan(drift=0, action_gain=0)
    restored = SeedRuntime(core2, organ2, budget=100, checkpoint_dir=tmp_path,
                           birth=BirthSpec.local(organ2.describe(), core2.config, budget=100))
    assert restored.restore_latest() is True
    assert restored.cohort_baseline is not None
    assert restored.growth_trial is None


def test_idle_feedback_learns_command_issued_during_active_cohort(tmp_path, monkeypatch):
    runtime = born(path=tmp_path)
    constant_prediction(monkeypatch, 1)
    runtime.develop(trial_feedbacks=1)
    # Two real actions during the ACTIVE cohort; only the first is scored, so the
    # cohort finishes (expected=1) with the second still unscored. Its baseline
    # context must survive into IDLE and be learned when its feedback arrives.
    first = runtime.tick()["command_id"]
    second = runtime.tick()["command_id"]
    runtime.feedback("cohort.score", first, -1, authority="owner", search=False)
    assert runtime.growth_trial is None
    assert runtime.cohort_baseline is not None
    assert second in runtime.cohort_contexts  # migrated from the finished cohort
    bias_before = dict(runtime._concurrent_baseline().prediction_bias)
    runtime.feedback("idle.score", second, -1, authority="owner", search=False)
    assert second not in runtime.cohort_contexts
    assert dict(runtime._concurrent_baseline().prediction_bias) != bias_before


def test_next_cohort_inherits_baseline_contexts_not_live_contexts(tmp_path, monkeypatch):
    runtime = born(path=tmp_path)
    def grown_prediction(core, contract):
        core.search_cursor += 1
        code = [["const", 0, 0], ["emit", "predict.default", 0], ["const", 0, -1]]
        code += [["emit", channel, 0] for channel in core.output_channels]
        code += [["halt"]]
        return core.propose_rewrite([{"op": "add_node"},
                                     {"op": "rule", "name": "prediction", "code": code}],
                                    source="fixed_grammar")
    monkeypatch.setattr(SeedCore, "next_rewrite", grown_prediction)
    runtime.develop(trial_feedbacks=1)
    first = runtime.tick()["command_id"]
    second = runtime.tick()["command_id"]
    receipt = runtime.feedback("keep.first", first, 1, comparison_value=-1,
                               authority="owner", search=False)
    assert receipt["rewrite"]["status"] == "TRIAL_RETAINED"
    assert runtime.records[second]["evaluation"] is None
    baseline_context = copy.deepcopy(runtime.cohort_contexts[second])
    assert baseline_context != runtime.records[second]["context"]
    constant_prediction(monkeypatch, 0)
    runtime.develop(trial_feedbacks=1)
    # ACTIVE owns the unscored baseline contexts; IDLE no longer duplicates them.
    assert second not in runtime.cohort_contexts
    assert runtime.growth_trial["contexts"][second] == baseline_context
    runtime.feedback("settle.second", second, -1, authority="owner", search=False)
    assert runtime.records[second]["evaluation"] == "settle.second"
    assert second not in runtime.cohort_contexts


def test_idle_drain_hands_baseline_contexts_to_open_records(tmp_path, monkeypatch):
    runtime = born(path=tmp_path)
    def grown_prediction(core, contract):
        core.search_cursor += 1
        code = [["const", 0, 0], ["emit", "predict.default", 0], ["const", 0, -1]]
        code += [["emit", channel, 0] for channel in core.output_channels]
        code += [["halt"]]
        return core.propose_rewrite([{"op": "add_node"},
                                     {"op": "rule", "name": "prediction", "code": code}],
                                    source="fixed_grammar")
    monkeypatch.setattr(SeedCore, "next_rewrite", grown_prediction)
    runtime.develop(trial_feedbacks=1)
    first = runtime.tick()["command_id"]
    second = runtime.tick()["command_id"]
    receipt = runtime.feedback("keep.first", first, 1, comparison_value=-1,
                               authority="owner", search=False)
    assert receipt["rewrite"]["status"] == "TRIAL_RETAINED"
    base_nodes = runtime._concurrent_baseline().node_count
    live_context = copy.deepcopy(runtime.records[second]["context"])
    assert runtime.core.node_count == base_nodes + 1
    assert len(live_context["states"]) == base_nodes + 1
    original = SeedRuntime._think_state_step

    def live_fails(core, drive, inputs, fuel):
        if "prediction" in core.rules:
            return None, "Invalid"
        return original(core, drive, inputs, fuel)
    monkeypatch.setattr(SeedRuntime, "_think_state_step", staticmethod(live_fails))
    runtime.think()
    monkeypatch.setattr(SeedRuntime, "_think_state_step", staticmethod(original))
    # The failed live frame drained to the smaller baseline graph; the OPEN record
    # now carries the baseline's native context and keeps the real one as original.
    assert "prediction" not in runtime.core.rules and runtime.core.node_count == base_nodes
    assert runtime.records[second]["context"] == runtime.cohort_contexts[second]
    assert runtime.records[second]["original_context"] == live_context
    restored = born(path=tmp_path, authorize_goal=False)
    assert restored.restore_latest() is True
    runtime.feedback("settle.second", second, -1, authority="owner", search=False)
    assert runtime.records[second]["evaluation"] == "settle.second"
    assert second not in runtime.cohort_contexts
    # One Core after the drain: both sides learned the same feedback identically.
    assert runtime._concurrent_baseline().prediction_bias == runtime.core.prediction_bias


def test_prepare_failure_converges_baseline_before_action_feedback(tmp_path, monkeypatch):
    runtime = born(path=tmp_path)
    def invalid_offer(core, contract):
        core.search_cursor += 1
        return core.propose_rewrite([{"op": "program", "node": 0,
                                      "code": [["invalid"]]}], source="fixed_grammar")
    monkeypatch.setattr(SeedCore, "next_rewrite", invalid_offer)
    runtime.develop(trial_feedbacks=1)
    command = runtime.tick()["command_id"]
    # The failed candidate never issues an action: the real action and result
    # continue on the reverted persistent baseline, which is now the live Core.
    assert runtime.growth_trial is None
    assert command in runtime.cohort_contexts
    baseline = runtime._concurrent_baseline()
    assert baseline.prediction_bias == runtime.core.prediction_bias
    assert baseline.evidence == runtime.core.evidence
    runtime.feedback("after.prepare.failure", command, -1, authority="owner", search=False)
    assert command not in runtime.cohort_contexts
    assert runtime._concurrent_baseline().prediction_bias == runtime.core.prediction_bias


def test_failed_commit_cannot_publish_staged_baseline_later(tmp_path, monkeypatch):
    runtime = born(path=tmp_path, organ=CharacterOrgan())
    constant_prediction(monkeypatch, 1)
    runtime.develop(trial_feedbacks=1)
    command = runtime.tick()["command_id"]
    runtime.feedback("finish", command, -1, authority="owner", search=False)
    assert runtime.growth_trial is None and runtime.cohort_baseline is not None
    committed = copy.deepcopy(runtime.cohort_baseline)
    original = runtime.checkpoints.commit
    failed = []
    def fail_once(state, previous, sequence, *, interval):
        if not failed:
            failed.append(True)
            raise CheckpointError("injected commit failure")
        return original(state, previous, sequence, interval=interval)
    monkeypatch.setattr(runtime.checkpoints, "commit", fail_once)
    with pytest.raises(CheckpointError, match="injected"):
        runtime.receive(payload=[97], authority="owner")
    assert runtime.cohort_baseline == committed
    # A later unrelated commit must not publish the abandoned receive learning.
    runtime._commit(advance=False)
    assert runtime.cohort_baseline == committed


def test_certified_rewrite_hands_open_contexts_to_idle_baseline(tmp_path, monkeypatch):
    runtime = born(path=tmp_path)
    constant_prediction(monkeypatch, 1)
    runtime.develop(trial_feedbacks=2)
    first = runtime.tick()["command_id"]
    second = runtime.tick()["command_id"]
    runtime.feedback("before.strict", first, -1, authority="owner", search=False)
    assert runtime.growth_trial["state"] == "ACTIVE"
    proposal = runtime.core.propose_rewrite([
        {"op": "learning", "field": "trace_decay", "value": 0.2}],
        source="fixed_grammar")
    candidate = runtime.core.rewrite_candidate(proposal)
    claim = {"candidate_digest": candidate.state_digest(),
             "scope": "bounded-computation-only", "goal_digest": runtime.goal.digest,
             "migration_bytes": len(canonical_bytes(candidate.state_dict()))}
    monkeypatch.setattr("mind_seed.runtime.reference_select", lambda *args, **kwargs: {
        "status": "CERTIFIED", "claims": [claim], "proof_steps": 0})
    assert runtime.commit_rewrite(proposal, certificate=claim)["status"] == "ACCEPTED"
    assert runtime.growth_trial is None
    assert second in runtime.cohort_contexts
    runtime.feedback("after.strict", second, -1, authority="owner", search=False)
    assert second not in runtime.cohort_contexts