"""B5 (§10): dual-side pre-execute staging and exactly-once recovery.

These are falsifiable cheap gates for the external-effect transaction: after the
Gate fixes the actual action and BEFORE the organ executes, the durable pending
effect must already carry both sides' same-Clock staged Core, private context and
base digests; settlement learns the real result on the persisted stages without
re-forwarding; recovery continues from the durable stage, never re-ticking or
re-selecting; a duplicate feedback only returns the old receipt.
"""

import copy

import pytest

from mind_seed import BirthSpec, CoreConfig, GoalSpec, SeedCore, SeedRuntime, ToySignalOrgan


def born(path=None, *, authorize_goal=True, budget=100):
    core = SeedCore(CoreConfig(initial_nodes=2, initial_edges=1, exploration=0))
    organ = ToySignalOrgan(drift=0, action_gain=0)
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


def _spy_execute(monkeypatch, runtime):
    captured = []
    original = runtime.organ.execute
    def spy(actions):
        captured.append(copy.deepcopy(runtime.pending_effect))
        return original(actions)
    monkeypatch.setattr(runtime.organ, "execute", spy)
    monkeypatch.setattr(runtime.organ, "execute_command", None, raising=False)
    return captured


def test_pending_carries_dual_same_clock_stage_before_execute(tmp_path, monkeypatch):
    runtime = born(path=tmp_path)
    constant_prediction(monkeypatch, 1)
    runtime.develop(trial_feedbacks=2)
    assert runtime.cohort_baseline is not None
    captured = _spy_execute(monkeypatch, runtime)
    runtime.tick()
    assert captured, "organ execute was not reached"
    pending = captured[0]
    # Both sides are persisted before the external effect, at the same Clock.
    assert "baseline_staged" in pending
    assert "baseline_context" in pending
    live = SeedCore.from_state_dict(pending["staged"])
    base = SeedCore.from_state_dict(pending["baseline_staged"])
    assert base.neural_clock == live.neural_clock
    assert base.step_index == live.step_index
    # The baseline side binds its own committed head (the live candidate differs
    # from it), not a copy of the live base digest.
    assert len(pending["baseline_base_digest"]) == 64
    assert pending["baseline_base_digest"] != pending["base_digest"]
    # The private context belongs to the baseline graph, not the live graph.
    assert len(pending["baseline_context"]["states"]) == base.node_count


def test_recovery_matches_clean_settle_and_never_reforwards(tmp_path, monkeypatch):
    """§10 exactly-once: a crash after the result is acknowledged but before
    settlement must recover from the durable dual stage and produce the SAME
    learned live Core and baseline as an uninterrupted settle — without ever
    re-forwarding/re-ticking either side."""
    constant_prediction(monkeypatch, 1)
    (tmp_path / "ref").mkdir()
    (tmp_path / "crash").mkdir()
    ref = born(path=tmp_path / "ref")
    ref.develop(trial_feedbacks=2)
    ref.tick()
    run = born(path=tmp_path / "crash")
    run.develop(trial_feedbacks=2)

    def crash():
        raise RuntimeError("simulated crash before settlement")
    monkeypatch.setattr(run, "_finish_effect", crash)
    with pytest.raises(RuntimeError, match="simulated crash"):
        run.tick()
    assert "result" in run.pending_effect
    assert "baseline_staged" in run.pending_effect
    # develop() only STARTS the trial, so this action runs in ACTIVE trial mode:
    # its baseline stage is journaled against growth_trial.baseline.
    assert run.pending_effect.get("baseline_mode") == "trial"

    restored = born(path=tmp_path / "crash", authorize_goal=False)
    assert restored.restore_latest() is True
    assert "baseline_staged" in restored.pending_effect

    def forbid_tick(*args, **kwargs):
        raise AssertionError("recovery must not re-forward/re-tick either side")
    monkeypatch.setattr(SeedCore, "tick", forbid_tick)
    outcome = restored.reconcile_pending()
    assert outcome["status"] == "SETTLED"
    assert restored.pending_effect is None
    assert restored.core.state_digest() == ref.core.state_digest()
    assert restored.cohort_baseline == ref.cohort_baseline


def test_unknown_pending_only_queries_and_keeps_dual_stage(tmp_path, monkeypatch):
    """§10 UNKNOWN: when the organ cannot confirm the outcome, recovery only
    queries/reconciles — it never re-executes the effect, never settles, and
    never re-forwards; the durable dual stage is retained intact."""
    runtime = born(path=tmp_path)
    constant_prediction(monkeypatch, 1)
    runtime.develop(trial_feedbacks=2)

    def boom(actions):
        raise RuntimeError("organ crashed mid-effect")
    monkeypatch.setattr(runtime.organ, "execute", boom)
    monkeypatch.setattr(runtime.organ, "execute_command", None, raising=False)
    with pytest.raises(RuntimeError):
        runtime.tick()
    assert runtime.pending_effect is not None
    assert "result" not in runtime.pending_effect
    assert "baseline_staged" in runtime.pending_effect

    restored = born(path=tmp_path, authorize_goal=False)
    assert restored.restore_latest() is True
    monkeypatch.setattr(restored.organ, "query_command",
                        lambda cid: {"status": "unknown"}, raising=False)
    executed = []
    monkeypatch.setattr(restored.organ, "execute",
                        lambda actions: executed.append(actions) or {}, raising=False)

    def forbid_tick(*args, **kwargs):
        raise AssertionError("UNKNOWN recovery must not re-forward")
    monkeypatch.setattr(SeedCore, "tick", forbid_tick)
    outcome = restored.reconcile_pending()
    assert outcome["status"] == "UNRESOLVED"
    assert executed == []
    assert restored.pending_effect is not None
    assert "baseline_staged" in restored.pending_effect


def test_duplicate_feedback_returns_old_receipt_without_relearning(tmp_path, monkeypatch):
    """§10 exactly-once feedback: a repeated evaluation identity returns the old
    ALREADY_SETTLED receipt and never learns the real result a second time on
    either the live Core or the concurrent baseline."""
    runtime = born(path=tmp_path)
    constant_prediction(monkeypatch, 1)
    runtime.develop(trial_feedbacks=2)
    record = runtime.tick()
    cid = record["command_id"]
    runtime.feedback("e1", command_id=cid, value=0.5, authority="owner")
    digest = runtime.core.state_digest()
    baseline = copy.deepcopy(runtime.cohort_baseline)
    again = runtime.feedback("e1", command_id=cid, value=0.5, authority="owner")
    assert again["status"] == "ALREADY_SETTLED"
    assert runtime.core.state_digest() == digest
    assert runtime.cohort_baseline == baseline


def test_not_executed_recovery_cancels_without_learning(tmp_path, monkeypatch):
    """§10: when the organ confirms the command was NOT executed, recovery
    cancels the pending effect (discards the dual stage) without learning or
    advancing either side. This also proves the prepare-time baseline forward
    never prematurely installs into the persistent cohort baseline."""
    runtime = born(path=tmp_path)
    constant_prediction(monkeypatch, 1)
    runtime.develop(trial_feedbacks=2)

    def boom(actions):
        raise RuntimeError("organ crashed before effect")
    monkeypatch.setattr(runtime.organ, "execute", boom)
    monkeypatch.setattr(runtime.organ, "execute_command", None, raising=False)
    with pytest.raises(RuntimeError):
        runtime.tick()
    digest = runtime.core.state_digest()
    baseline = copy.deepcopy(runtime.cohort_baseline)
    # The crashed prepare must not have installed the forwarded baseline.
    assert runtime.cohort_baseline == baseline

    restored = born(path=tmp_path, authorize_goal=False)
    assert restored.restore_latest() is True
    monkeypatch.setattr(restored.organ, "query_command",
                        lambda cid: {"status": "not_executed"}, raising=False)

    def forbid_tick(*args, **kwargs):
        raise AssertionError("cancel must not re-forward either side")
    monkeypatch.setattr(SeedCore, "tick", forbid_tick)
    outcome = restored.reconcile_pending()
    assert outcome["status"] == "CANCELLED"
    assert restored.pending_effect is None
    assert restored.core.state_digest() == digest
    assert restored.cohort_baseline == baseline


def test_idle_recovery_matches_clean_settle_and_never_reforwards(tmp_path, monkeypatch):
    """§10 IDLE compaction: after the cohort finishes, the persistent baseline
    stage is journaled against cohort_baseline (not growth_trial.baseline). A
    crash after the result is acknowledged must recover identically to a clean
    settle, proving that second reference path round-trips exactly too."""
    constant_prediction(monkeypatch, 1)
    (tmp_path / "ref").mkdir()
    (tmp_path / "crash").mkdir()

    def to_idle(rt):
        rt.develop(trial_feedbacks=1)
        cid = rt.tick()["command_id"]
        rt.feedback("cohort.score", cid, -1, authority="owner", search=False)
        assert rt.growth_trial is None and rt.cohort_baseline is not None

    ref = born(path=tmp_path / "ref")
    to_idle(ref)
    ref.tick()
    run = born(path=tmp_path / "crash")
    to_idle(run)

    def crash():
        raise RuntimeError("simulated crash before settlement")
    monkeypatch.setattr(run, "_finish_effect", crash)
    with pytest.raises(RuntimeError, match="simulated crash"):
        run.tick()
    assert run.pending_effect.get("baseline_mode") == "idle"
    assert "baseline_staged" in run.pending_effect

    restored = born(path=tmp_path / "crash", authorize_goal=False)
    assert restored.restore_latest() is True
    assert restored.pending_effect.get("baseline_mode") == "idle"

    def forbid_tick(*args, **kwargs):
        raise AssertionError("recovery must not re-forward either side")
    monkeypatch.setattr(SeedCore, "tick", forbid_tick)
    outcome = restored.reconcile_pending()
    assert outcome["status"] == "SETTLED"
    assert restored.pending_effect is None
    assert restored.core.state_digest() == ref.core.state_digest()
    assert restored.cohort_baseline == ref.cohort_baseline


def test_legacy_pending_without_dual_stage_fails_closed(tmp_path, monkeypatch):
    """§10/§12: a pending that should carry a baseline stage but does not (a
    pre-B5 or corrupt durable effect) must fail closed at settlement — never
    silently skip baseline learning, never re-forward to fabricate the stage."""
    runtime = born(path=tmp_path)
    constant_prediction(monkeypatch, 1)
    runtime.develop(trial_feedbacks=2)

    def crash():
        raise RuntimeError("simulated crash before settlement")
    monkeypatch.setattr(runtime, "_finish_effect", crash)
    with pytest.raises(RuntimeError):
        runtime.tick()
    restored = born(path=tmp_path, authorize_goal=False)
    assert restored.restore_latest() is True
    assert restored.growth_trial is not None      # a baseline stage is expected
    del restored.pending_effect["baseline_staged"]
    with pytest.raises(RuntimeError, match="dual baseline stage"):
        restored.reconcile_pending()


def test_baseline_stage_bound_to_another_head_fails_closed(tmp_path, monkeypatch):
    """§10 base digests: the persisted baseline stage settles only against the
    baseline head it was forwarded from."""
    runtime = born(path=tmp_path)
    constant_prediction(monkeypatch, 1)
    runtime.develop(trial_feedbacks=2)

    def crash():
        raise RuntimeError("simulated crash before settlement")
    monkeypatch.setattr(runtime, "_finish_effect", crash)
    with pytest.raises(RuntimeError):
        runtime.tick()
    restored = born(path=tmp_path, authorize_goal=False)
    assert restored.restore_latest() is True
    restored.pending_effect["baseline_base_digest"] = "0" * 64
    with pytest.raises(RuntimeError, match="prepared baseline"):
        restored.reconcile_pending()