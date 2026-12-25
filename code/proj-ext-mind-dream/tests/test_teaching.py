"""Real teacher scheduling, atomic input and continuation of one saved subject."""

from fractions import Fraction
import base64
import json
import zlib

import pytest
import scripts.teach as teach_module

from mind_seed import (BirthSpec, CharacterOrgan, ChoiceOrgan, CoreConfig, DecisionSpec,
                      FutureQuantum, GateError,
                      GoalSpec, PriorSpec, SeedCore, SeedRuntime, certify_future,
                      check_future, posterior_bounds)
from mind_seed.machine import number
from mind_seed.schema import Event, canonical_bytes, sha256_json
from scripts.teach import (authorize_course, authorize_information, course_goal,
                           information_model, ready, run,
                           run_presence_curriculum,
                           sequence_score, sequence_next_call, sequence_model,
                           authorize_sequence_course, run_sequence,
                           build_sequence_auth_request, submit_sequence_auth_request,
                           build_pending_receipt, verify_settled_problem,
                           _decode_byte, _build_sequence_model_code,
                           _verify_model_journal_consistency)


def subject(path):
    runtime = SeedRuntime.local(SeedCore(CoreConfig(initial_nodes=1, initial_edges=0)),
                               CharacterOrgan(), checkpoint_dir=path, budget=10000)
    runtime.set_goal(GoalSpec.feedback(), authority="owner")
    return runtime


def test_input_and_lesson_commit_together_and_save_failure_never_accepts(tmp_path, monkeypatch):
    runtime = subject(tmp_path)
    before = runtime.state_digest()
    with pytest.raises(ValueError, match="full"):
        runtime.receive(payload=[65] * 4097, lesson_id="invalid", authority="owner")
    assert runtime.state_digest() == before
    monkeypatch.setattr(runtime.checkpoints, "commit", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError):
        runtime.receive(payload=[65], lesson_id="lesson.1", authority="owner")
    assert runtime.state_digest() == before
    assert runtime.organ.queue == [] and runtime.lesson_id is None


def test_explicit_history_projection_evaluates_after_large_prior_life():
    old = [Event(i, "world", "observation", "x" * 1000, "world").state_dict() for i in range(350)]
    channel = GoalSpec.feedback().result_channel
    goal = course_goal(len(old), channel, window=2, count=1)
    assert len(canonical_bytes(old)) > 262144
    assert goal.prefix_bounds(old) == (0, 1)
    future = [Event(350, "owner", "evaluation", {"value": 0.5}, "owner").state_dict(),
              Event(351, "clock", "clock", {}, "clock").state_dict()]
    assert goal.prefix_bounds(old + future) == (Fraction(3, 4), Fraction(3, 4))
    assert goal.result_channel == channel
    assert goal.digest != GoalSpec.feedback().digest


def test_teacher_law_covers_real_input_action_feedback_and_future_frontier(tmp_path):
    runtime = subject(tmp_path)
    authorize_course(runtime, b"AB", count=2, window=32, opportunities=1)
    runtime.search_once()  # the teacher now searches before the evaluated lesson
    assert runtime.core.search_cursor == 1
    runtime.receive(payload=[65], lesson_id="lesson.1", authority="owner")
    runtime.tick()
    record = next(iter(runtime.records.values()))
    from scripts.teach import actual_score
    score = actual_score(record["context"]["observations"], record["context"]["actions"])[3]
    runtime.feedback(evaluation_id="evaluation.1", lesson_id="lesson.1", value=score,
                     authority="owner", search=True, trial_feedbacks=2)
    assert runtime.core.search_cursor >= 2  # feedback with search=True triggers additional search
    assert posterior_bounds(runtime)["status"] == "VALID"
    proposal = runtime.core.propose_rewrite([{"op": "learning", "field": "learning_rate", "value": 0.03}])
    certificate = certify_future(runtime, proposal)
    assert certificate["support"]["status"] == "VALID"
    # One evaluation of a K=2 course narrows the exact interval width to 1/2;
    # it no longer stays at the trivial [0, 1].
    assert number(certificate["keep_bounds"][1]) - number(certificate["keep_bounds"][0]) == Fraction(1, 2)
    assert not certificate["strict_improvement"]
    assert any(sum(cut.values()) for cut in certificate["frontiers"])
    assert check_future(runtime, proposal, certificate) == certificate
    restored = SeedRuntime.local(SeedCore(), CharacterOrgan(), checkpoint_dir=tmp_path)
    assert restored.restore_latest()
    assert restored.state_digest() == runtime.state_digest()


def test_presence_curriculum_scores_saved_context_and_records_change_classes(tmp_path):
    runtime = subject(tmp_path)
    runtime.save_checkpoint()
    result = run_presence_curriculum(tmp_path, phase="C1", max_interactions=5,
                                     resource_limit=10000, run_id="presence-test")
    assert result["status"] == "completed"
    rows = result["rows"]
    assert [row["condition"] for row in rows] == ["input", "input", "empty", "empty", "input"]
    for row in rows:
        saved = row["saved_observations"]["read.present"]
        assert row["target"] == saved
        assert row["feedback"] == saved * row["saved_actions"]["write.present"]
        assert row["actual_action"] == row["saved_actions"]["write.present"]
    before, after = result["before"], result["after"]
    assert before["static"] != after["static"] or before["experience"] != after["experience"]
    assert set(before) >= {"static", "experience", "events", "organ"}
    assert set(after) >= {"static", "experience", "events", "organ"}
    assert run_presence_curriculum(tmp_path, phase="C1", max_interactions=5,
                                   resource_limit=10000, run_id="presence-test") == result


def test_presence_snapshot_counts_decoded_archived_events(tmp_path):
    runtime = subject(tmp_path)
    history = runtime.core.all_events()
    event_time = history[-1]["time"] + 1 if history else 0
    runtime.core.integrate_event(Event(event_time, "sensor", "observation", {"value": 1}, "sensor"))
    archived = runtime.core.all_events()
    runtime.core.event_archive = base64.b64encode(zlib.compress(canonical_bytes(archived))).decode("ascii")
    runtime.core.events = []

    decoded = runtime.core.all_events()
    snapshot = teach_module._presence_change_snapshot(runtime)

    assert decoded == archived
    assert snapshot["events"]["count"] == len(decoded)
    assert snapshot["events"]["digest"] == sha256_json(decoded)


@pytest.mark.parametrize("dependency", ["mind_seed/runtime.py", "mind_seed/core.py"])
def test_presence_rejects_changed_course_dependency_before_any_new_effect(
        tmp_path, monkeypatch, dependency):
    runtime = subject(tmp_path)
    runtime.save_checkpoint()
    run_presence_curriculum(tmp_path, phase="C0", max_interactions=1,
                             resource_limit=10000, run_id="source-bound")
    progress_path = tmp_path / "presence_curriculum_progress.json"
    progress_before = progress_path.read_bytes()
    before = SeedRuntime.local(SeedCore(), CharacterOrgan(), checkpoint_dir=tmp_path)
    assert before.restore_latest()
    before_digest = before.state_digest()
    before_events = before.core.all_events()
    before_evaluations = before.evaluations.copy()
    def persisted_files():
        return {path.relative_to(tmp_path).as_posix(): path.read_bytes()
                for path in tmp_path.rglob("*") if path.is_file()}

    files_before = persisted_files()

    original_manifest = teach_module._presence_source_manifest

    def changed_dependency_manifest():
        manifest = original_manifest()
        matches = [entry for entry in manifest if entry["path"] == dependency]
        assert len(matches) == 1
        matches[0]["sha256"] = sha256_json({"changed_source": matches[0]["sha256"]})
        return manifest

    monkeypatch.setattr(teach_module, "_presence_source_manifest", changed_dependency_manifest)
    original_restore = SeedRuntime.restore_latest
    restore_calls = []

    def watched_restore(self, *args, **kwargs):
        restore_calls.append(True)
        return original_restore(self, *args, **kwargs)

    monkeypatch.setattr(SeedRuntime, "restore_latest", watched_restore)
    with pytest.raises(RuntimeError, match="course contract does not match restored subject"):
        run_presence_curriculum(tmp_path, phase="C0", max_interactions=1,
                                resource_limit=10000, run_id="source-bound")
    assert restore_calls == []
    assert persisted_files() == files_before
    monkeypatch.setattr(SeedRuntime, "restore_latest", original_restore)

    after = SeedRuntime.local(SeedCore(), CharacterOrgan(), checkpoint_dir=tmp_path)
    assert after.restore_latest()
    assert after.state_digest() == before_digest
    assert after.core.all_events() == before_events
    assert after.core.step_index == before.core.step_index
    assert after.evaluations == before_evaluations
    assert progress_path.read_bytes() == progress_before


def test_presence_c0_uses_constant_silence_target_and_receive_is_idempotent(tmp_path):
    runtime = subject(tmp_path)
    runtime.save_checkpoint()
    result = run_presence_curriculum(tmp_path, phase="C0", max_interactions=2,
                                     resource_limit=10000, run_id="c0")
    assert [row["target"] for row in result["rows"]] == [-1.0, -1.0]
    assert all(row["saved_observations"]["read.present"] == 1.0 for row in result["rows"])
    restored = SeedRuntime.local(SeedCore(), CharacterOrgan(), checkpoint_dir=tmp_path)
    assert restored.restore_latest()
    accepted = [event for event in restored.core.all_events()
                if event["type"] == "input.accepted"
                and event["payload"].get("lesson_id", "").startswith("presence.c0")]
    assert len(accepted) == 2
    assert [event["payload"]["payload"] for event in accepted] == [[65], [65]]


def test_presence_resource_limit_stops_before_unfunded_tick(tmp_path):
    runtime = subject(tmp_path)
    runtime.save_checkpoint()
    result = run_presence_curriculum(tmp_path, phase="C0", max_interactions=1,
                                     resource_limit=0, run_id="no-budget")
    assert result["status"] == "paused"
    assert result["stop_reason"] == "resource_limit"
    restored = SeedRuntime.local(SeedCore(), CharacterOrgan(), checkpoint_dir=tmp_path)
    assert restored.restore_latest()
    assert not restored.records


def test_presence_feedback_commit_recovery_does_not_repeat_tick_or_feedback(tmp_path, monkeypatch):
    runtime = subject(tmp_path)
    runtime.save_checkpoint()
    original = SeedRuntime.feedback
    raised = []

    def interrupt_after_feedback(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        if self.checkpoints is not None and not raised:
            raised.append(True)
            raise KeyboardInterrupt("crash after durable feedback")
        return result

    monkeypatch.setattr(SeedRuntime, "feedback", interrupt_after_feedback)
    with pytest.raises(KeyboardInterrupt):
        run_presence_curriculum(tmp_path, phase="C0", max_interactions=1,
                                resource_limit=10000, run_id="recover-feedback")
    monkeypatch.setattr(SeedRuntime, "feedback", original)
    first = SeedRuntime.local(SeedCore(), CharacterOrgan(), checkpoint_dir=tmp_path)
    assert first.restore_latest()
    step_after_commit = first.core.step_index
    evaluation_count = len(first.evaluations)
    result = run_presence_curriculum(tmp_path, phase="C0", max_interactions=1,
                                     resource_limit=10000, run_id="recover-feedback")
    second = SeedRuntime.local(SeedCore(), CharacterOrgan(), checkpoint_dir=tmp_path)
    assert second.restore_latest()
    assert result["status"] == "completed" and len(result["rows"]) == 1
    assert second.core.step_index == step_after_commit
    assert len(second.evaluations) == evaluation_count == 1


def test_presence_rejects_unknown_authority_before_creating_sidecar(tmp_path):
    runtime = subject(tmp_path)
    runtime.save_checkpoint()
    with pytest.raises(GateError, match="unrecognized authority"):
        run_presence_curriculum(tmp_path, phase="C0", max_interactions=1,
                                run_id="bad-authority", authority="guest")
    assert not (tmp_path / "presence_curriculum_progress.json").exists()


@pytest.mark.parametrize("field,value", [
    ("decision", {}), ("contract", {}), ("rewrite_due", {"evaluation_id": "e",
                                                         "goal_digest": "0" * 64}),
])
def test_presence_rejects_pending_runtime_work_before_sidecar(tmp_path, monkeypatch, field, value):
    runtime = subject(tmp_path)
    runtime.save_checkpoint()
    original = SeedRuntime.restore_latest

    def restore_with_pending(self):
        restored = original(self)
        if restored:
            setattr(self, field, value)
        return restored

    monkeypatch.setattr(SeedRuntime, "restore_latest", restore_with_pending)
    with pytest.raises(RuntimeError, match="no pending decision, contract, or rewrite"):
        run_presence_curriculum(tmp_path, phase="C0", max_interactions=1,
                                run_id=f"pending-{field}")
    assert not (tmp_path / "presence_curriculum_progress.json").exists()


def test_presence_installs_finite_future_without_search_or_extra_tick_cost(tmp_path):
    runtime = subject(tmp_path)
    before_budget = runtime.remaining_budget
    runtime.save_checkpoint()
    result = run_presence_curriculum(tmp_path, phase="C0", max_interactions=1,
                                     resource_limit=10000, run_id="future-present")
    assert result["status"] == "completed"
    restored = SeedRuntime.local(SeedCore(), CharacterOrgan(), checkpoint_dir=tmp_path)
    assert restored.restore_latest()
    assert restored.future is not None
    assert restored.rewrite_due is None
    # Learning and actual lightweight migration are charged; no proof-tree reserve.
    assert before_budget - restored.remaining_budget == number(result["spent"])
    assert number(result["spent"]) < 10
    assert restored.growth_trial is not None
    assert posterior_bounds(restored)["status"] == "VALID"
    from mind_seed.future import _kernel
    journal = restored.future["journal"]
    for i, entry in enumerate(journal):
        outcomes = _kernel(restored.future["prior"]["base"], entry["request"],
            {"events": restored.core.all_events()[:entry["prefix"]], "causal": journal[:i]})
        assert sum(m for m, a in outcomes if canonical_bytes(a) == canonical_bytes(entry["answer"])) == 1


def test_presence_handoff_continues_active_growth_trial(tmp_path, monkeypatch):
    runtime = subject(tmp_path)
    runtime.save_checkpoint()
    first = run_presence_curriculum(tmp_path, phase="C0", max_interactions=2,
        resource_limit=10000, run_id="first-window", trial_feedbacks=4)
    from mind_seed.checkpoint import CheckpointStore
    before, _ = CheckpointStore(tmp_path).latest()
    trial = before["growth_trial"]
    assert first["status"] == "completed"
    assert trial["feedbacks"] == 1 and before["rewrite_due"] is None
    save = teach_module._save_presence_progress

    def stop_after_one(progress, root):
        save(progress, root)
        if progress["run_id"] == "second-window" and progress["next_index"] == 1:
            raise KeyboardInterrupt("next window settled")

    monkeypatch.setattr(teach_module, "_save_presence_progress", stop_after_one)
    with pytest.raises(KeyboardInterrupt, match="next window settled"):
        run_presence_curriculum(tmp_path, phase="C0", max_interactions=2,
            resource_limit=10000, run_id="second-window", trial_feedbacks=4)
    after, _ = CheckpointStore(tmp_path).latest()
    continued = teach_module._load_presence_progress(tmp_path, "second-window")
    assert after["core"]["step_index"] == before["core"]["step_index"] + 1
    assert len(after["evaluations"]) == len(before["evaluations"]) + 1
    assert after["growth_trial"]["feedbacks"] == trial["feedbacks"] + 1
    assert after["growth_trial"]["start_step"] == trial["start_step"]
    assert after["growth_trial"]["operations"] == trial["operations"]
    reference = continued["auth_receipt"]["handoff_artifact"]
    archive = json.loads(CheckpointStore(tmp_path).read_artifact(
        reference["name"], reference["sha256"]))
    assert archive["rewrite_due"] == before["rewrite_due"]
    assert teach_module._load_presence_progress(tmp_path, "first-window")["result"] == first


def test_presence_refuses_run_id_reuse_when_sidecar_is_missing(tmp_path):
    runtime = subject(tmp_path)
    runtime.save_checkpoint()
    run_presence_curriculum(tmp_path, phase="C0", max_interactions=1,
                             resource_limit=10000, run_id="reused")
    (tmp_path / "presence_curriculum_progress.json").unlink()
    with pytest.raises(RuntimeError, match="run_id already has durable course events"):
        run_presence_curriculum(tmp_path, phase="C0", max_interactions=1,
                                resource_limit=10000, run_id="reused")
    assert not (tmp_path / "presence_curriculum_progress.json").exists()


def test_presence_refuses_run_id_reuse_across_phases_when_sidecar_is_missing(tmp_path):
    runtime = subject(tmp_path)
    runtime.save_checkpoint()
    run_presence_curriculum(tmp_path, phase="C0", max_interactions=1,
                             resource_limit=10000, run_id="shared-id")
    (tmp_path / "presence_curriculum_progress.json").unlink()

    with pytest.raises(RuntimeError, match="run_id already has durable course events"):
        run_presence_curriculum(tmp_path, phase="C1", max_interactions=5,
                                resource_limit=10000, run_id="shared-id")
    assert not (tmp_path / "presence_curriculum_progress.json").exists()


def test_presence_rejects_multiple_actual_actions_for_current_lesson(tmp_path, monkeypatch):
    runtime = subject(tmp_path)
    runtime.save_checkpoint()
    original = SeedRuntime.lesson_command_ids

    def duplicate_commands(self, lesson_id=None):
        result = original(self, lesson_id)
        if lesson_id and lesson_id.startswith("presence.multi.") and result:
            return [*result, "forged-second-command"]
        return result

    monkeypatch.setattr(SeedRuntime, "lesson_command_ids", duplicate_commands)
    with pytest.raises(RuntimeError, match="multiple actual actions"):
        run_presence_curriculum(tmp_path, phase="C0", max_interactions=1,
                                resource_limit=10000, run_id="multi")
    restored = SeedRuntime.local(SeedCore(), CharacterOrgan(), checkpoint_dir=tmp_path)
    assert restored.restore_latest()
    assert restored.core.step_index == 1
    events = restored.core.all_events()
    assert sum(event["type"] == "action.result" for event in events) == 1
    assert not any(event["type"] == "evaluation" for event in events)


def test_presence_recovers_durable_tick_when_sidecar_still_says_tick(tmp_path, monkeypatch):
    runtime = subject(tmp_path)
    runtime.save_checkpoint()
    original_save = teach_module._save_presence_progress
    saves = []

    def interrupt_after_tick(progress, root):
        current = progress.get("current") or {}
        stage = current.get("stage")
        saves.append(stage)
        if stage == "feedback":
            raise KeyboardInterrupt("crash after durable tick before sidecar update")
        return original_save(progress, root)

    monkeypatch.setattr(teach_module, "_save_presence_progress", interrupt_after_tick)
    with pytest.raises(KeyboardInterrupt, match="durable tick"):
        run_presence_curriculum(tmp_path, phase="C0", max_interactions=1,
                                resource_limit=10000, run_id="tick-recovery")
    monkeypatch.setattr(teach_module, "_save_presence_progress", original_save)
    progress = teach_module._load_presence_progress(tmp_path, "tick-recovery")
    assert progress["current"]["stage"] == "tick"
    assert saves[-1] == "feedback"
    before_resume = SeedRuntime.local(SeedCore(), CharacterOrgan(), checkpoint_dir=tmp_path)
    assert before_resume.restore_latest()
    assert before_resume.core.step_index == 1
    assert sum(event["type"] == "action.result"
               for event in before_resume.core.all_events()) == 1
    result = run_presence_curriculum(tmp_path, phase="C0", max_interactions=1,
                                     resource_limit=10000, run_id="tick-recovery")
    restored = SeedRuntime.local(SeedCore(), CharacterOrgan(), checkpoint_dir=tmp_path)
    assert restored.restore_latest()
    assert result["status"] == "completed"
    assert restored.core.step_index == before_resume.core.step_index
    assert len(restored.evaluations) == 1


def test_presence_rejects_tampered_receive_event_on_resume(tmp_path, monkeypatch):
    runtime = subject(tmp_path)
    runtime.save_checkpoint()
    original_tick = SeedRuntime.tick

    def crash_before_tick(self, *args, **kwargs):
        raise KeyboardInterrupt("stop after durable receive")

    monkeypatch.setattr(SeedRuntime, "tick", crash_before_tick)
    with pytest.raises(KeyboardInterrupt):
        run_presence_curriculum(tmp_path, phase="C0", max_interactions=1,
                                resource_limit=10000, run_id="tampered")
    monkeypatch.setattr(SeedRuntime, "tick", original_tick)
    original_restore = SeedRuntime.restore_latest

    def restore_with_tampered_event(self):
        restored = original_restore(self)
        if restored:
            events = self.core.all_events()
            for event in events:
                if event["type"] == "input.accepted":
                    event["payload"]["payload"] = []
            self.core.events = events
        return restored

    monkeypatch.setattr(SeedRuntime, "restore_latest", restore_with_tampered_event)
    with pytest.raises(RuntimeError, match="input receipt mismatch"):
        run_presence_curriculum(tmp_path, phase="C0", max_interactions=1,
                                resource_limit=10000, run_id="tampered")


def test_presence_rejects_reversed_read_observation_before_evaluation(tmp_path, monkeypatch):
    runtime = subject(tmp_path)
    runtime.save_checkpoint()
    original_observe = CharacterOrgan.observe

    def reversed_read_presence(self):
        event = original_observe(self)
        payload = dict(event.payload)
        payload["read.present"] = -payload["read.present"]
        return Event(event.time, event.source, event.type, payload, event.provenance)

    monkeypatch.setattr(CharacterOrgan, "observe", reversed_read_presence)
    with pytest.raises(RuntimeError, match="saved observation differs from planned condition"):
        run_presence_curriculum(tmp_path, phase="C1", max_interactions=5,
                                resource_limit=10000, run_id="reversed-read")
    monkeypatch.setattr(CharacterOrgan, "observe", original_observe)

    restored = SeedRuntime.local(SeedCore(), CharacterOrgan(), checkpoint_dir=tmp_path)
    assert restored.restore_latest()
    lesson_id = "presence.reversed-read.C1.0"
    evaluation_id = "evaluation.presence.reversed-read.C1.0"
    assert evaluation_id not in restored.evaluations
    assert not any(event.get("type") == "evaluation"
                   and event.get("payload", {}).get("lesson_id") == lesson_id
                   for event in restored.core.all_events())
    with pytest.raises(RuntimeError, match="saved observation differs from planned condition"):
        run_presence_curriculum(tmp_path, phase="C1", max_interactions=5,
                                resource_limit=10000, run_id="reversed-read")
    assert evaluation_id not in restored.evaluations


def test_teacher_restart_recovers_missing_log_without_repeating_a_lesson(tmp_path):
    runtime = subject(tmp_path)
    identity = runtime.birth.epoch
    first = run(tmp_path, lessons=1)
    assert first["after"]["step"] == 1
    assert (tmp_path / first["after"]["checkpoint"]).is_file()
    assert first["after"]["journal"] == "journal"
    # Simulate a crash after durable feedback and before the teacher's log.
    (tmp_path / "training.jsonl").write_text("", encoding="utf-8")
    recovered = run(tmp_path, lessons=1)
    assert recovered["after"]["step"] == 1
    second = run(tmp_path, lessons=1)
    assert second["after"]["step"] == 2
    rows = [json.loads(line) for line in (tmp_path / "training.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["lesson"] for row in rows] == [1, 2]
    assert rows[0]["recovered_from_checkpoint"]
    restored = SeedRuntime.local(SeedCore(), CharacterOrgan(), checkpoint_dir=tmp_path)
    assert restored.restore_latest() and restored.birth.epoch == identity
    assert len(restored.evaluations) == 2


def test_byte_teacher_resumes_durable_effect_without_replaying_or_falsifying(tmp_path, monkeypatch):
    runtime = subject(tmp_path)
    finish = SeedRuntime._finish_effect
    interrupted = []
    def stop_once(self):
        if not interrupted:
            interrupted.append(True)
            raise KeyboardInterrupt('durable byte result')
        return finish(self)
    monkeypatch.setattr(SeedRuntime, '_finish_effect', stop_once)
    with pytest.raises(KeyboardInterrupt, match='durable byte result'):
        run(tmp_path, lessons=2, stage='AB', count=2, window=32, opportunities=1)
    restored = SeedRuntime.local(SeedCore(), CharacterOrgan(), checkpoint_dir=tmp_path)
    assert restored.restore_latest()
    identity = restored.pending_effect['id']
    assert 'result' in restored.pending_effect
    assert restored.organ.commands[identity]['status'] == 'done'
    assert posterior_bounds(restored)['status'] == 'VALID'
    result = run(tmp_path, lessons=2, stage='AB', count=2, window=32, opportunities=1)
    assert result['after']['step'] == 2 and result['statistics']['count'] == 2
    assert result['posterior'][-1]['status'] == 'VALID'
    assert restored.restore_latest()
    commands = [e['request']['command_id'] for e in restored.future['journal']
                if e['request']['kind'] == 'execute']
    assert len(commands) == len(set(commands)) == 2
    assert commands[0] == identity
    assert restored.organ.bytes_read == restored.organ.clock == 2
    assert any(e['answer'].get('method') == 'reconcile_pending' for e in restored.future['journal'])
    assert len(restored.evaluations) == 2 and restored.pending_effect is None


def test_promotion_counts_all_real_actions():
    rows = []
    for i in range(256):
        target = 65 if i % 2 == 0 else 66
        exploring = i % 4 < 2
        rows.append({"input": target, "output": None if exploring else target,
                     "correct_bits": 0 if exploring else 8,
                     "exact": not exploring, "exploring": exploring})
    assert not ready(rows, b"AB")
    for row in rows:
        row.update(output=row["input"], correct_bits=8, exact=True)
    assert ready(rows, b"AB")


def event(time, kind, value=None, source="owner"):
    payload = {} if value is None else {"value": value}
    return Event(time, source, kind, payload, source).state_dict()


def test_event_average_prefix_bounds_tighten_and_deadline_is_exact():
    channel = GoalSpec.feedback().result_channel
    goal = course_goal(0, channel, window=5, count=2)
    assert goal.prefix_bounds([]) == (0, 1)
    prefix = [event(0, "evaluation", 0.0)]              # x = 1/2, S = 1/2
    assert goal.prefix_bounds(prefix) == (Fraction(1, 4), Fraction(3, 4))
    prefix.append(event(1, "clock", source="clock"))
    assert goal.prefix_bounds(prefix) == (Fraction(1, 4), Fraction(3, 4))
    prefix.append(event(2, "evaluation", 1.0))          # x = 1, S = 3/2
    assert goal.prefix_bounds(prefix) == (Fraction(3, 4), Fraction(3, 4))

    # At the deadline, missing evaluations are fixed to zero, not left open.
    deadline = course_goal(0, channel, window=2, count=2)
    short = [event(0, "evaluation", 0.0), event(1, "clock", source="clock")]
    assert deadline.prefix_bounds(short) == (Fraction(1, 4), Fraction(1, 4))

    # K=1 becomes exact as soon as its only evaluation arrives.
    single = course_goal(0, channel, window=2, count=1)
    assert single.prefix_bounds([event(0, "evaluation", 0.0)]) == (Fraction(1, 2), Fraction(1, 2))
    assert single.horizon_for("1/2") == 2


def test_grammar_candidates_cover_scalars_and_graph():
    core = SeedCore(CoreConfig(initial_nodes=2, initial_edges=2))
    operations = []
    for index in range(0, 800, 4):
        proposal = core._grammar_rewrite(index)
        if proposal is not None:
            operations.extend(proposal.operations)
    kinds = {(op["op"], op.get("field")) for op in operations}
    assert ("learning", "exploration") in kinds
    assert ("learning", "learning_rate") in kinds
    assert ("parameter", "prediction_bias") in kinds
    assert ("parameter", "input_weights") in kinds
    assert any(op["op"] == "connect" for op in operations)
    assert any(op["op"] == "disconnect" for op in operations)
    assert any(op["op"] == "add_node" for op in operations)
    assert any(op["op"] == "delete_node" for op in operations)
    assert any(op["op"] == "memory" for op in operations)
    assert any(op["op"] == "learning" and op["field"] == "exploration"
               and op["value"] == 0.0 for op in operations)


def test_multi_lesson_course_keeps_one_epoch_and_uses_internal_trials(tmp_path):
    runtime = subject(tmp_path)
    runtime.save_checkpoint()
    before = runtime.goal_epoch["number"]
    result = run(tmp_path, lessons=4, count=2, budget=0)
    assert result["goal_epoch"]["number"] == before + 2
    restored = SeedRuntime.local(SeedCore(), CharacterOrgan(), checkpoint_dir=tmp_path)
    assert restored.restore_latest()
    generated = [event for event in restored.core.all_events() if event["type"] == "growth"
                 and event["payload"]["status"] not in ("TRIAL_RETAINED", "TRIAL_REVERTED")]
    assert result["after"]["search_cursor"] == len(generated)
    assert result["goal_count"] == 2
    assert result["segment_evaluations"] == 2
    assert result["statistics"]["count"] == 4


def test_byte_course_starts_after_presence_history(tmp_path):
    runtime = subject(tmp_path)
    runtime.save_checkpoint()
    run_presence_curriculum(tmp_path, phase="C1", max_interactions=5,
                            resource_limit=10000, run_id="before-copy")
    previous = SeedRuntime.local(SeedCore(), CharacterOrgan(), checkpoint_dir=tmp_path)
    assert previous.restore_latest()
    start = previous.core.step_index
    (tmp_path / "training.jsonl").write_text(json.dumps({
        "step": 0, "stage": "AB", "command_id": "historical",
        "input": 65, "output": 65, "exact": True, "correct_bits": 8,
        "exploring": False}) + "\n", encoding="utf-8")
    result = run(tmp_path, lessons=1, stage="AB", count=8, window=64, opportunities=1)
    assert result["before"]["step"] == start
    assert result["after"]["step"] == start + 1
    assert result["statistics"]["count"] == 1
    assert result["lessons"][0]["step"] == start + 1
    assert result["log_start_step"] == start
    resumed = run(tmp_path, lessons=1, stage="AB", count=8, window=64, opportunities=1)
    assert resumed["after"]["step"] == start + 2
    assert resumed["recent"]["count"] == 2
    assert resumed["log_start_step"] == start


def test_byte_teacher_compares_task_score_when_prediction_losses_tie(tmp_path, monkeypatch):
    runtime = subject(tmp_path)
    correct = [["const", 0, -1], ["const", 1, 1]]
    correct += [["emit", f"action.{channel}", 1 if channel in (
        "write.bit.0", "write.bit.6", "write.present") else 0]
        for channel in runtime.core.action_channels]
    runtime.core.rules["selection"] = correct + [["halt"]]
    runtime.core.rules["prediction"] = (
        [["const", 0, 0]] + [["emit", channel, 0] for channel in runtime.core.output_channels]
        + [["halt"]])
    runtime.save_checkpoint()
    def offer(core, contract):
        core.search_cursor += 1
        return core.propose_rewrite([{"op": "rule", "name": "selection", "code": [
            ["const", 0, -1], ["emit", "action.write.present", 0], ["halt"]]}],
            source="fixed_grammar")
    monkeypatch.setattr(SeedCore, "next_rewrite", offer)
    result = run(tmp_path, lessons=2, stage="AB", count=2, window=32, opportunities=1)
    comparison = result["rewrite_status"]
    assert comparison["baseline_loss"] == comparison["trial_loss"]
    assert comparison["baseline_score"] == "3/2" and comparison["trial_score"] == "-2"
    assert comparison["status"] == "TRIAL_REVERTED"
    assert comparison["evidence_kind"] == "same-input-teacher-score"
    assert result["posterior"][-1]["status"] == "VALID"
    assert result["after"]["step"] == 2


def test_multi_lesson_segment_survives_restart(tmp_path):
    runtime = subject(tmp_path)
    runtime.save_checkpoint()
    before = runtime.goal_epoch["number"]
    first = run(tmp_path, lessons=1, count=2, budget=0)
    assert first["goal_epoch"]["number"] == before + 1
    assert first["segment_evaluations"] == 1
    second = run(tmp_path, lessons=1, count=2, budget=0)
    assert second["goal_epoch"]["number"] == first["goal_epoch"]["number"]
    assert second["segment_evaluations"] == 2
    # The second lesson completes the original two-feedback trial.
    assert second["after"]["search_cursor"] == first["after"]["search_cursor"]
    assert second["rewrite_status"]["status"] in ("TRIAL_RETAINED", "TRIAL_REVERTED")


def test_information_task_certifies_exploration_and_uses_first_feedback():
    core = SeedCore(CoreConfig(initial_nodes=1, initial_edges=0, exploration=0))
    organ = ChoiceOrgan()
    runtime = SeedRuntime(core, organ,
                          birth=BirthSpec.local(organ.describe(), core.config, budget=10000),
                          budget=10000)
    quantum = authorize_information(runtime, opportunities=6, branches=256,
                                    instructions=131072)
    runtime.authorize_decision(DecisionSpec(
        goal_digest=runtime.goal.digest, goal_epoch=runtime.goal_epoch["number"],
        capability=sha256_json(runtime.spec.state_dict()),
        prior_digest=PriorSpec(**runtime.future["prior"]).digest,
        quantum=quantum, epsilon="0", limit=3,
        candidates=[{"choice": value} for value in (-1.0, 0.0, 1.0)],
        work=2048), authority="owner")
    runtime.receive(payload=-1, lesson_id="info.0", authority="owner")
    first = runtime.tick()
    assert first["decision"]["status"] == "CERTIFIED"
    a1 = first["actions"]["choice"]
    assert a1 in (-1.0, 1.0)
    runtime.feedback(evaluation_id=f"evaluation.{first['step']}", lesson_id="info.0",
                     value=a1, authority="owner", search=False)
    assert posterior_bounds(runtime)["status"] == "VALID"
    runtime.receive(payload=1, lesson_id=f"info.{runtime.core.step_index}", authority="owner")
    second = runtime.tick()
    assert second["decision"]["status"] == "CERTIFIED"
    assert second["actions"]["choice"] == -1.0


# ── sequence course helpers ──────────────────────────────────────────────────

def _obs(byte_val, present=True):
    """Build CharacterOrgan observation channels for a given byte."""
    ch = {f"read.bit.{i}": (1.0 if byte_val & (1 << i) else -1.0) for i in range(8)}
    ch["read.present"] = 1.0 if present else -1.0
    return ch


def _act(byte_val, present=True):
    """Build CharacterOrgan action channels for a given byte."""
    ch = {f"write.bit.{i}": (1.0 if byte_val & (1 << i) else -1.0) for i in range(8)}
    ch["write.present"] = 1.0 if present else -1.0
    return ch


def _record(cmd_id, obs_byte, obs_present, act_byte, act_present, step=1):
    """Build a minimal record dict for sequence_score."""
    return {
        "command_id": cmd_id,
        "step": step,
        "context": {
            "observations": _obs(obs_byte, obs_present),
            "actions": _act(act_byte, act_present),
            "states": [], "previous": [],
        },
        "evaluation": None,
        "lesson_id": "seq.1",
    }


# ── 1. scoring validation ────────────────────────────────────────────────────

def test_sequence_score_both_correct():
    """Target AB (65,66), both outputs match → score = +1."""
    records = [
        _record("c0", 65, True, 0, False, step=1),
        _record("c1", 66, True, 0, False, step=2),
        _record("c2", 0, False, 65, True, step=3),
        _record("c3", 0, False, 66, True, step=4),
    ]
    result = sequence_score(records)
    assert result["target_1"] == 65
    assert result["target_2"] == 66
    assert result["output_1"] == 65
    assert result["output_2"] == 66
    assert result["first_correct"] == 1
    assert result["second_correct"] == 1
    assert result["exact"] is True
    assert result["score"] == 1


def test_sequence_score_first_only():
    """First correct, second wrong → score = 0."""
    records = [
        _record("c0", 65, True, 0, False, step=1),
        _record("c1", 66, True, 0, False, step=2),
        _record("c2", 0, False, 65, True, step=3),
        _record("c3", 0, False, 67, True, step=4),
    ]
    result = sequence_score(records)
    assert result["first_correct"] == 1
    assert result["second_correct"] == 0
    assert result["score"] == 0
    assert result["exact"] is False


def test_sequence_score_second_only():
    """Second correct, first wrong → score = 0."""
    records = [
        _record("c0", 65, True, 0, False, step=1),
        _record("c1", 66, True, 0, False, step=2),
        _record("c2", 0, False, 66, True, step=3),
        _record("c3", 0, False, 66, True, step=4),
    ]
    result = sequence_score(records)
    assert result["first_correct"] == 0
    assert result["second_correct"] == 1
    assert result["score"] == 0


def test_sequence_score_both_wrong():
    """Both wrong → score = -1."""
    records = [
        _record("c0", 65, True, 0, False, step=1),
        _record("c1", 66, True, 0, False, step=2),
        _record("c2", 0, False, 66, True, step=3),
        _record("c3", 0, False, 65, True, step=4),
    ]
    result = sequence_score(records)
    assert result["first_correct"] == 0
    assert result["second_correct"] == 0
    assert result["score"] == -1


def test_sequence_score_output_absent():
    """Recall ticks with write.present <= 0 count as absent → score = -1."""
    records = [
        _record("c0", 65, True, 0, False, step=1),
        _record("c1", 66, True, 0, False, step=2),
        _record("c2", 0, False, 0, False, step=3),
        _record("c3", 0, False, 0, False, step=4),
    ]
    result = sequence_score(records)
    assert result["output_1"] is None
    assert result["output_2"] is None
    assert result["score"] == -1


def test_sequence_score_reversed_ab_is_minus1():
    """Target AB, output BA: neither position matches → score = -1."""
    records = [
        _record("c0", 65, True, 0, False, step=1),
        _record("c1", 66, True, 0, False, step=2),
        _record("c2", 0, False, 66, True, step=3),
        _record("c3", 0, False, 65, True, step=4),
    ]
    result = sequence_score(records)
    assert result["first_correct"] == 0
    assert result["second_correct"] == 0
    assert result["score"] == -1


def test_sequence_score_aa_is_plus1():
    """Target AA, output AA: both match → score = +1."""
    records = [
        _record("c0", 65, True, 0, False, step=1),
        _record("c1", 65, True, 0, False, step=2),
        _record("c2", 0, False, 65, True, step=3),
        _record("c3", 0, False, 65, True, step=4),
    ]
    result = sequence_score(records)
    assert result["score"] == 1


def test_sequence_score_wrong_count():
    with pytest.raises(ValueError, match="exactly 4"):
        sequence_score([_record("c0", 65, True, 0, False)])


def test_sequence_score_wrong_present_constraint():
    """Recall tick with read.present > 0 is a protocol violation."""
    records = [
        _record("c0", 65, True, 0, False, step=1),
        _record("c1", 66, True, 0, False, step=2),
        _record("c2", 65, True, 65, True, step=3),
        _record("c3", 0, False, 66, True, step=4),
    ]
    with pytest.raises(ValueError, match="read.present < 0"):
        sequence_score(records)


def test_sequence_score_duplicate_command_ids_rejected():
    """Duplicate command IDs must raise."""
    records = [
        _record("dup", 65, True, 0, False, step=1),
        _record("dup", 66, True, 0, False, step=2),   # duplicate
        _record("c2", 0, False, 65, True, step=3),
        _record("c3", 0, False, 66, True, step=4),
    ]
    with pytest.raises(ValueError, match="distinct command_ids"):
        sequence_score(records)


def test_sequence_score_mixed_lessons_rejected():
    """Records from different lessons must raise."""
    records = [
        _record("c0", 65, True, 0, False, step=1),
        _record("c1", 66, True, 0, False, step=2),
        _record("c2", 0, False, 65, True, step=3),
        _record("c3", 0, False, 66, True, step=4),
    ]
    records[2]["lesson_id"] = "seq.other"   # different lesson
    with pytest.raises(ValueError, match="same lesson"):
        sequence_score(records)


def test_sequence_score_none_lesson_rejected():
    """Records with None lesson_id must raise."""
    records = [
        _record("c0", 65, True, 0, False, step=1),
        _record("c1", 66, True, 0, False, step=2),
        _record("c2", 0, False, 65, True, step=3),
        _record("c3", 0, False, 66, True, step=4),
    ]
    for r in records:
        r["lesson_id"] = None
    with pytest.raises(ValueError, match="same lesson"):
        sequence_score(records)


def test_sequence_score_non_increasing_steps_rejected():
    """Steps that are not strictly increasing must raise."""
    records = [
        _record("c0", 65, True, 0, False, step=1),
        _record("c1", 66, True, 0, False, step=3),
        _record("c2", 0, False, 65, True, step=2),   # out of order
        _record("c3", 0, False, 66, True, step=4),
    ]
    with pytest.raises(ValueError, match="strictly increasing"):
        sequence_score(records)


# ── 2. state machine ─────────────────────────────────────────────────────────

class _FakeOrgan:
    def __init__(self, queue=(), cursor=0):
        self.queue = list(queue)
        self.cursor = cursor


class _FakeRuntime:
    """Minimal runtime duck-type for sequence_next_call."""
    def __init__(self, *, lesson_id, records, queue=(), cursor=0, pending_effect=None):
        self.lesson_id = lesson_id
        self.records = records
        self.organ = _FakeOrgan(queue, cursor)
        self.pending_effect = pending_effect


def _ungraded_record(lesson_id):
    return {"lesson_id": lesson_id, "evaluation": None}


def _graded_record(lesson_id):
    return {"lesson_id": lesson_id, "evaluation": "evaluation.1"}


def test_sequence_next_call_states():
    """Each valid (k, q) → correct action."""
    lid = "seq.1"
    cases = [
        (0, 0, "receive_x1"),
        (0, 1, "tick_read1"),
        (1, 0, "receive_x2"),
        (1, 1, "tick_read2"),
        (2, 0, "tick_recall1"),
        (3, 0, "tick_recall2"),
        (4, 0, "feedback"),
    ]
    for k, q, expected_action in cases:
        records = {f"cmd{i}": _ungraded_record(lid) for i in range(k)}
        fake = _FakeRuntime(lesson_id=lid if k > 0 else None, records=records,
                            queue=list(range(q)), cursor=0)
        result = sequence_next_call(fake)
        assert result["action"] == expected_action, \
            f"(k={k}, q={q}) expected {expected_action!r}, got {result['action']!r}"
        assert result["k"] == k
        assert result["q"] == q


def test_sequence_next_call_invalid_state():
    """(k=5, q=0) is not a valid protocol state."""
    lid = "seq.1"
    records = {f"cmd{i}": _ungraded_record(lid) for i in range(5)}
    fake = _FakeRuntime(lesson_id=lid, records=records)
    with pytest.raises(RuntimeError, match="unexpected state"):
        sequence_next_call(fake)


def test_sequence_next_call_pending_effect_raises():
    fake = _FakeRuntime(lesson_id=None, records={}, pending_effect={"id": "x"})
    with pytest.raises(RuntimeError, match="pending_effect"):
        sequence_next_call(fake)


# ── 3. full problem end-to-end (fresh subject) ───────────────────────────────

def seq_subject(path):
    """A minimal fresh subject with a CharacterOrgan and feedback goal."""
    runtime = SeedRuntime.local(SeedCore(CoreConfig(initial_nodes=1, initial_edges=0)),
                               CharacterOrgan(), checkpoint_dir=path, budget=10000)
    runtime.set_goal(GoalSpec.feedback(), authority="owner")
    runtime.save_checkpoint()
    return runtime


def test_sequence_full_problem_end_to_end(tmp_path):
    """One complete two-character problem on a fresh subject."""
    runtime = seq_subject(tmp_path)
    alphabet = (65, 66)
    authorize_sequence_course(runtime, alphabet, count=1, window=16, opportunities=9)

    x1, x2 = 65, 66
    lesson_id = f"seq.{runtime.core.step_index + 1}"

    assert sequence_next_call(runtime)["action"] == "receive_x1"
    runtime.receive(payload=[x1], lesson_id=lesson_id, authority="owner")

    assert sequence_next_call(runtime)["action"] == "tick_read1"
    t1 = runtime.tick()
    obs1 = runtime.records[t1["command_id"]]["context"]["observations"]
    assert obs1["read.present"] > 0

    assert sequence_next_call(runtime)["action"] == "receive_x2"
    runtime.receive(payload=[x2], lesson_id=lesson_id, authority="owner")

    assert sequence_next_call(runtime)["action"] == "tick_read2"
    t2 = runtime.tick()
    obs2 = runtime.records[t2["command_id"]]["context"]["observations"]
    assert obs2["read.present"] > 0

    assert sequence_next_call(runtime)["action"] == "tick_recall1"
    t3 = runtime.tick()
    obs3 = runtime.records[t3["command_id"]]["context"]["observations"]
    assert obs3["read.present"] < 0

    assert sequence_next_call(runtime)["action"] == "tick_recall2"
    t4 = runtime.tick()
    obs4 = runtime.records[t4["command_id"]]["context"]["observations"]
    assert obs4["read.present"] < 0

    assert sequence_next_call(runtime)["action"] == "feedback"
    cmd_ids = runtime.lesson_command_ids(lesson_id)
    assert len(cmd_ids) == 4
    lesson_recs = []
    for cid in cmd_ids:
        r = dict(runtime.records[cid])
        r["command_id"] = cid
        lesson_recs.append(r)
    lesson_recs.sort(key=lambda r: r.get("step", 0))
    scored = sequence_score(lesson_recs)
    assert scored["score"] in (-1, 0, 1)
    fb = runtime.feedback(evaluation_id=f"evaluation.{runtime.core.step_index}",
                          lesson_id=lesson_id, value=scored["score"],
                          authority="owner", search=False)
    assert fb["status"] == "SETTLED"
    nxt = sequence_next_call(runtime)
    assert nxt["action"] == "receive_x1"


# ── 4. teacher-model consistency ─────────────────────────────────────────────

def test_sequence_model_structure(tmp_path):
    """sequence_model() produces a valid PriorSpec-compatible model with 4 routes."""
    runtime = seq_subject(tmp_path)
    alphabet = (65, 66)
    model = sequence_model(runtime, alphabet)
    assert set(model) == {"code", "default", "member"}
    assert model["member"]["kernel"] == "data-only-causal-port/1"
    assert model["code"]["adapter"] == "CharacterOrgan"
    required_phases = {"observe", "check", "execute", "settle", "query", "receive", "schedule"}
    assert set(model["default"]) == required_phases
    assert isinstance(model["code"]["program"], list)
    assert len(model["code"]["program"]) <= 4096
    # result is a bare $case expression (not wrapped in a list)
    result = model["code"]["result"]
    assert isinstance(result, list) and result[0] == "$case"
    # The $case must have 4 routes: 0 (receive x1), 1 (tick), 2 (feedback), 3 (receive x2)
    case_dict = result[2]
    assert set(case_dict.keys()) >= {"0", "1", "2", "3"}
    # Routes 0 and 3 must each have 4 receive branches (uniform distribution)
    assert len(case_dict["0"]) == len(alphabet)
    assert len(case_dict["3"]) == len(alphabet)
    # Routes 1 and 2 are deterministic
    assert len(case_dict["1"]) == 1
    assert len(case_dict["2"]) == 1
    # Masses for receive routes sum to 1
    from fractions import Fraction
    from mind_seed.machine import number
    for route in ("0", "3"):
        total = sum(number(item["mass"]) for item in case_dict[route])
        assert total == Fraction(1), f"Route {route} masses do not sum to 1: {total}"
    prior = PriorSpec(sha256_json(runtime.spec.state_dict()), model,
                      models=[model], weights=["1"])
    assert prior.digest


def test_sequence_model_journal_consistency(tmp_path):
    """Every schedule entry in the causal journal matches the model distribution.

    The two receive entries must have matched_mass = 1/4 each.
    Tick and feedback entries must have matched_mass = 1.
    """
    import random
    seq_subject(tmp_path)
    random.seed(123)
    run_sequence(tmp_path, problems=1, budget=8192, count=1, window=16, opportunities=9)
    r = SeedRuntime.local(SeedCore(), CharacterOrgan(), checkpoint_dir=tmp_path)
    assert r.restore_latest()
    report = _verify_model_journal_consistency(r)
    assert report["status"] == "ok"
    assert report["schedule_checked"] == 7   # 2 receive + 4 tick + 1 feedback
    assert report["entries_checked"] >= 7    # all journal kinds included

    # Verify individual masses via _kernel directly
    from mind_seed.future import _kernel
    from mind_seed.schema import canonical_bytes as _cb
    from mind_seed import PriorSpec
    from fractions import Fraction
    from mind_seed.machine import number as _num
    prior = PriorSpec(**r.future["prior"])
    model = prior.base
    journal = r.future["journal"]
    history = r.core._history_view()

    receive_masses = []
    for i, entry in enumerate(journal):
        if entry["request"].get("kind") != "schedule":
            continue
        answer = entry["answer"]
        h = {"events": history[:entry["prefix"]], "causal": journal[:i]}
        dist = _kernel(model, entry["request"], h)
        mass = sum(m for m, a in dist if _cb(a) == _cb(answer))
        if answer["method"] == "receive":
            receive_masses.append(mass)
        else:
            assert mass == Fraction(1), \
                f"Non-receive entry {answer['method']} had mass {mass}"

    # Exactly 2 receive calls, each with mass 1/4
    assert len(receive_masses) == 2
    for m in receive_masses:
        assert m == Fraction(1, 4), f"Receive mass should be 1/4, got {m}"


def test_sequence_no_auto_resource(tmp_path):
    """authorize_sequence_course with grant=0 must not add any resource grant."""
    runtime = seq_subject(tmp_path)
    grants_before = dict(runtime.grants)
    budget_before = runtime.remaining_budget
    alphabet = (65, 66)
    authorize_sequence_course(runtime, alphabet, count=1, window=16, opportunities=9)
    # Grants must be unchanged (no implicit resource top-up)
    assert runtime.grants == grants_before, \
        f"Unexpected resource grant was added: {runtime.grants}"
    # Budget must not have increased
    assert runtime.remaining_budget <= budget_before


# ── 5. recovery tests ────────────────────────────────────────────────────────

def test_sequence_recovery_after_x2_receive(tmp_path):
    """Interrupt after receive x2 (k=1, q=1). Recovery resumes at tick_read2."""
    runtime = seq_subject(tmp_path)
    alphabet = (65, 66)
    authorize_sequence_course(runtime, alphabet, count=1, window=16, opportunities=9)
    x1, x2 = 65, 66
    lesson_id = f"seq.{runtime.core.step_index + 1}"

    runtime.receive(payload=[x1], lesson_id=lesson_id, authority="owner")
    runtime.tick()
    runtime.receive(payload=[x2], lesson_id=lesson_id, authority="owner")
    digest_at_interrupt = runtime.state_digest()

    r2 = SeedRuntime.local(SeedCore(), CharacterOrgan(), checkpoint_dir=tmp_path)
    assert r2.restore_latest()
    assert r2.state_digest() == digest_at_interrupt
    nxt = sequence_next_call(r2)
    assert nxt["action"] == "tick_read2"
    assert nxt["k"] == 1
    assert nxt["q"] == 1


def test_sequence_recovery_after_first_recall(tmp_path):
    """Interrupt after tick_recall1 (k=3, q=0). Recovery resumes at tick_recall2."""
    runtime = seq_subject(tmp_path)
    alphabet = (65, 66)
    authorize_sequence_course(runtime, alphabet, count=1, window=16, opportunities=9)
    x1, x2 = 65, 66
    lesson_id = f"seq.{runtime.core.step_index + 1}"

    runtime.receive(payload=[x1], lesson_id=lesson_id, authority="owner")
    runtime.tick()
    runtime.receive(payload=[x2], lesson_id=lesson_id, authority="owner")
    runtime.tick()
    runtime.tick()  # recall 1
    digest_at_interrupt = runtime.state_digest()

    r2 = SeedRuntime.local(SeedCore(), CharacterOrgan(), checkpoint_dir=tmp_path)
    assert r2.restore_latest()
    assert r2.state_digest() == digest_at_interrupt
    nxt = sequence_next_call(r2)
    assert nxt["action"] == "tick_recall2"
    assert nxt["k"] == 3


def test_sequence_recovery_after_four_ticks(tmp_path):
    """Interrupt after tick_recall2 (k=4, q=0). Recovery issues feedback."""
    runtime = seq_subject(tmp_path)
    alphabet = (65, 66)
    authorize_sequence_course(runtime, alphabet, count=1, window=16, opportunities=9)
    x1, x2 = 65, 66
    lesson_id = f"seq.{runtime.core.step_index + 1}"

    runtime.receive(payload=[x1], lesson_id=lesson_id, authority="owner")
    runtime.tick()
    runtime.receive(payload=[x2], lesson_id=lesson_id, authority="owner")
    runtime.tick()
    runtime.tick()
    runtime.tick()  # k=4
    digest_at_interrupt = runtime.state_digest()

    r2 = SeedRuntime.local(SeedCore(), CharacterOrgan(), checkpoint_dir=tmp_path)
    assert r2.restore_latest()
    assert r2.state_digest() == digest_at_interrupt
    nxt = sequence_next_call(r2)
    assert nxt["action"] == "feedback"
    assert nxt["k"] == 4


# ── 6. run_sequence integration ──────────────────────────────────────────────

def test_run_sequence_one_problem(tmp_path):
    """run_sequence executes one complete problem and returns a valid result dict."""
    seq_subject(tmp_path)
    result = run_sequence(tmp_path, problems=1, budget=8192, count=1,
                          window=16, opportunities=9)
    assert result["problems_completed"] == 1
    assert len(result["rows"]) == 1
    row = result["rows"][0]
    assert row["score"] in (-1, 0, 1)
    assert "target_1" in row and "target_2" in row
    assert "output_1" in row and "output_2" in row
    assert len(row["command_ids"]) == 4
    assert len(set(row["command_ids"])) == 4
    assert len(row["ticks"]) == 4
    assert row["ticks"][0]["kind"] == "read1"
    assert row["ticks"][1]["kind"] == "read2"
    assert row["ticks"][2]["kind"] == "recall1"
    assert row["ticks"][3]["kind"] == "recall2"
    assert result["stop_reason"] == "problem_limit"
    assert (tmp_path / "sequence_progress.json").exists()
    # Journal consistency: every schedule entry must match the model distribution.
    # Two receive entries must have mass=1/4; tick/feedback must have mass=1.
    rt2 = SeedRuntime.local(SeedCore(), CharacterOrgan(), checkpoint_dir=tmp_path)
    assert rt2.restore_latest()
    rt2._ready()
    check = _verify_model_journal_consistency(rt2)
    assert check["status"] == "ok", f"Journal consistency failed: {check}"
    assert check["entries_checked"] > 0


# ── 6b. run_sequence real recovery tests ─────────────────────────────────────

def test_run_sequence_recovery_after_receive_x2(tmp_path):
    """Real recovery via run_sequence: interrupt after receive_x2 (k=1, q=1).

    Re-enter run_sequence and verify the SAME problem completes:
    exactly 4 distinct commands, 1 settled row, goal unchanged.
    """
    import random as _random
    seq_subject(tmp_path)
    alphabet = (65, 66, 67, 68)
    run_id = "test-recovery-rx2"

    organ = CharacterOrgan()
    rt = SeedRuntime.local(SeedCore(), organ, checkpoint_dir=tmp_path)
    assert rt.restore_latest()
    rt._ready()

    x1 = _random.choice(alphabet)
    x2 = _random.choice(alphabet)
    lesson_id = f"seq.{rt.core.step_index + 1}"

    # Build + submit auth request (same as run_sequence would)
    auth_req = build_sequence_auth_request(
        rt, run_id=run_id, problem_index=0, alphabet=alphabet,
        budget=0, count=1, window=16, opportunities=9)
    auth_result = submit_sequence_auth_request(rt, auth_req)
    auth_receipt = {k: v for k, v in auth_result.items() if k != "status"}
    goal_digest = auth_receipt["goal_digest"]

    search_request = {
        "request_id": auth_req["request_id"] + "/search",
        "authorization_request_id": auth_req["request_id"],
        "authorization_request_digest": auth_receipt.get("request_digest"),
        "expected_state_digest": rt.state_digest(),
    }
    search_result = rt.search_once(search_request=search_request)

    # Write schema-2 teacher progress as run_sequence would before first receive
    before_snap = {"step": 0, "sequence": 1, "core_digest": "x",
                   "rewrite_count": 0, "remaining_budget": "10000"}
    teacher_data = {
        "schema": 2, "active_run_id": run_id,
        "runs": {run_id: {"request": {"run_id": run_id, "target_problems": 1,
                                       "budget": 0, "course_config": {
                                           "count": 1, "window": 16,
                                           "opportunities": 9}},
                           "before": before_snap, "status": "running",
                           "result": None}},
        "problems": [],
        "current": {
            "run_id": run_id, "problem_index": 0, "lesson_id": lesson_id,
            "x1": x1, "x2": x2,
            "auth_request": auth_req, "auth_receipt": auth_receipt,
            "search_request": search_request, "search_receipt": search_result,
            "pending_receipt": None,
        },
    }
    (tmp_path / "sequence_teacher_progress.json").write_text(
        json.dumps(teacher_data), encoding="utf-8")

    rt.receive(payload=[x1], lesson_id=lesson_id, authority="owner")
    rt.tick()
    rt.receive(payload=[x2], lesson_id=lesson_id, authority="owner")
    # State: k=1, q=1 — crash here (run_sequence is not called to completion).

    # -- Phase 2: Re-enter via run_sequence (no extra budget) --
    result = run_sequence(tmp_path, problems=1, count=1, window=16, opportunities=9)

    assert result["problems_completed"] == 1
    row = result["rows"][0]
    assert len(set(row["command_ids"])) == 4, "Must have 4 distinct command_ids"
    assert row["settled"] is True
    assert row["goal_digest"] == goal_digest, "goal must not change during completion"
    assert row["lesson_id"] == lesson_id


def test_run_sequence_recovery_after_recall1(tmp_path):
    """Real recovery via run_sequence: interrupt after tick_recall1 (k=3, q=0).

    Re-enter run_sequence and verify the SAME problem completes:
    exactly 4 distinct commands, 1 settled row, goal unchanged.
    """
    import random as _random
    seq_subject(tmp_path)
    alphabet = (65, 66, 67, 68)
    run_id = "test-recovery-recall1"

    organ = CharacterOrgan()
    rt = SeedRuntime.local(SeedCore(), organ, checkpoint_dir=tmp_path)
    assert rt.restore_latest()
    rt._ready()

    x1 = _random.choice(alphabet)
    x2 = _random.choice(alphabet)
    lesson_id = f"seq.{rt.core.step_index + 1}"

    auth_req = build_sequence_auth_request(
        rt, run_id=run_id, problem_index=0, alphabet=alphabet,
        budget=0, count=1, window=16, opportunities=9)
    auth_result = submit_sequence_auth_request(rt, auth_req)
    auth_receipt = {k: v for k, v in auth_result.items() if k != "status"}
    goal_digest = auth_receipt["goal_digest"]

    search_request = {
        "request_id": auth_req["request_id"] + "/search",
        "authorization_request_id": auth_req["request_id"],
        "authorization_request_digest": auth_receipt.get("request_digest"),
        "expected_state_digest": rt.state_digest(),
    }
    search_result = rt.search_once(search_request=search_request)

    before_snap = {"step": 0, "sequence": 1, "core_digest": "x",
                   "rewrite_count": 0, "remaining_budget": "10000"}
    teacher_data = {
        "schema": 2, "active_run_id": run_id,
        "runs": {run_id: {"request": {"run_id": run_id, "target_problems": 1,
                                       "budget": 0, "course_config": {
                                           "count": 1, "window": 16,
                                           "opportunities": 9}},
                           "before": before_snap, "status": "running",
                           "result": None}},
        "problems": [],
        "current": {
            "run_id": run_id, "problem_index": 0, "lesson_id": lesson_id,
            "x1": x1, "x2": x2,
            "auth_request": auth_req, "auth_receipt": auth_receipt,
            "search_request": search_request, "search_receipt": search_result,
            "pending_receipt": None,
        },
    }
    (tmp_path / "sequence_teacher_progress.json").write_text(
        json.dumps(teacher_data), encoding="utf-8")

    rt.receive(payload=[x1], lesson_id=lesson_id, authority="owner")
    rt.tick()
    rt.receive(payload=[x2], lesson_id=lesson_id, authority="owner")
    rt.tick()
    rt.tick()   # tick_recall1 — crash here
    nxt = sequence_next_call(rt)
    assert nxt["action"] == "tick_recall2", "sanity: interrupt at the right state"

    # -- Phase 2: Re-enter via run_sequence (no extra budget) --
    result = run_sequence(tmp_path, problems=1, count=1, window=16, opportunities=9)

    assert result["problems_completed"] == 1
    row = result["rows"][0]
    assert len(set(row["command_ids"])) == 4
    assert row["settled"] is True
    assert row["goal_digest"] == goal_digest
    assert row["lesson_id"] == lesson_id


def test_run_sequence_recovery_after_feedback_before_log(tmp_path, monkeypatch):
    """Real recovery via run_sequence: feedback committed but log not written.

    Simulates a crash after runtime.feedback commits but before the teacher
    progress file is cleared.  Re-entering run_sequence must detect the
    settled evaluation_id and write the log without re-submitting feedback.
    """
    import scripts.teach as _teach

    seq_subject(tmp_path)
    original_save = _teach._save_teacher_progress

    def patched_save(data, path):
        if (path.name == "sequence_teacher_progress.json"
                and data.get("problems") and data.get("current") is None):
            # Do NOT write current=None; leave disk with pending_receipt intact.
            raise RuntimeError("simulated crash after feedback, before log-write")
        original_save(data, path)

    monkeypatch.setattr(_teach, "_save_teacher_progress", patched_save)

    with pytest.raises(RuntimeError, match="simulated crash"):
        run_sequence(tmp_path, problems=1, budget=8192, count=1,
                     window=16, opportunities=9)

    # Verify the teacher progress file has pending_receipt
    tp = json.loads((tmp_path / "sequence_teacher_progress.json")
                    .read_text(encoding="utf-8"))
    assert tp["current"] is not None
    assert tp["current"].get("pending_receipt") is not None
    eval_id = tp["current"]["pending_receipt"]["evaluation_id"]

    # Verify the runtime has the evaluation committed (feedback committed before crash)
    rt2 = SeedRuntime.local(SeedCore(), CharacterOrgan(), checkpoint_dir=tmp_path)
    assert rt2.restore_latest()
    rt2._ready()
    assert eval_id in rt2.evaluations, \
        "Evaluation must be in runtime.evaluations before recovery"
    # Capture the runtime state immediately after feedback committed
    # (but before the crashed log-write).  After log-write recovery, the
    # Runtime state must be byte-identical: feedback() must not be replayed.
    from mind_seed.schema import canonical_bytes as _cb
    state_after_feedback = rt2.state_dict()

    # -- Recovery: remove patch and re-enter run_sequence --
    monkeypatch.undo()
    result = run_sequence(tmp_path, problems=1, budget=8192, count=1, window=16, opportunities=9)

    assert result["problems_completed"] == 1
    row = result["rows"][0]
    assert len(set(row["command_ids"])) == 4
    assert row["settled"] is True
    assert row["evaluation_id"] == eval_id, \
        "Recovery must reuse same evaluation_id, not submit a new one"
    # Verify that the recovery path wrote no new Core events (no feedback replay).
    # The complete Runtime state_dict must be byte-identical to the post-feedback
    # snapshot — step and rewrite_count are insufficient because feedback()
    # parameter learning does not increment them.
    rt3 = SeedRuntime.local(SeedCore(), CharacterOrgan(), checkpoint_dir=tmp_path)
    assert rt3.restore_latest()
    assert _cb(rt3.state_dict()) == _cb(state_after_feedback), \
        "Runtime state must be identical after pure log-write recovery; feedback was replayed"




# ── 7. strategy limit diagnostic ────────────────────────────────────────────

LIVE_SUBJECT = pytest.mark.skipif(
    not (__import__("pathlib").Path("D:/幻梦/work/character_subject")).exists(),
    reason="live subject checkpoint not available",
)


@LIVE_SUBJECT
@pytest.mark.skip(reason="S0.1 (contract v10) fail-closed rejects the v9 character_subject "
                         "parameter layout (no gate coordinates). Contract-accepted cost: old "
                         "checkpoints require rebirth; the historical subject is preserved "
                         "unchanged and the new seed is retrained from birth.")
def test_sequence_strategy_limit_16_combinations(tmp_path):
    """Diagnostic: controlled traversal of all 16 ABCD combinations on an isolated copy.

    This is a continuous learning trajectory — each problem's feedback updates
    the Core before the next problem runs.  It is NOT a fixed-point capability
    measurement; do not compare success rates across problems as if they share
    the same starting state.

    Each problem is authorized independently (count=1, window=16, opportunities=9)
    using seq.{step+1} lesson IDs that match the sequence_model contract.
    Records write.bit.0 and write.present for both recall ticks to document
    the lowest-bit limitation.  This test always passes; it documents the
    actual current-policy behavior.
    """
    import shutil
    import json as _json
    from pathlib import Path
    live_src = Path("D:/幻梦/work/character_subject")
    isolated = tmp_path / "isolated_subject"
    shutil.copytree(str(live_src), str(isolated))

    organ = CharacterOrgan()
    runtime = SeedRuntime.local(SeedCore(), organ, checkpoint_dir=isolated)
    assert runtime.restore_latest()
    runtime._ready()
    from mind_seed.future import posterior_bounds
    assert posterior_bounds(runtime)["status"] == "VALID"

    alphabet = (65, 66, 67, 68)
    combinations = [(x1, x2) for x1 in alphabet for x2 in alphabet]
    assert len(combinations) == 16

    results = []
    for combo_idx, (x1, x2) in enumerate(combinations):
        # Per-problem authorization matching run_sequence's contract
        authorize_sequence_course(runtime, alphabet, count=1, window=16, opportunities=9)
        runtime.search_once()

        lesson_id = f"seq.{runtime.core.step_index + 1}"
        runtime.receive(payload=[x1], lesson_id=lesson_id, authority="owner")
        t1 = runtime.tick()
        runtime.receive(payload=[x2], lesson_id=lesson_id, authority="owner")
        t2 = runtime.tick()
        t3 = runtime.tick()   # recall 1
        t4 = runtime.tick()   # recall 2

        obs3 = runtime.records[t3["command_id"]]["context"]["observations"]
        obs4 = runtime.records[t4["command_id"]]["context"]["observations"]
        act3 = runtime.records[t3["command_id"]]["context"]["actions"]
        act4 = runtime.records[t4["command_id"]]["context"]["actions"]
        assert obs3["read.present"] < 0, \
            f"combo {combo_idx} recall tick 1 had read.present >= 0"
        assert obs4["read.present"] < 0, \
            f"combo {combo_idx} recall tick 2 had read.present >= 0"

        out1 = _decode_byte(act3, "write")
        out2 = _decode_byte(act4, "write")
        first_correct = int(out1 is not None and out1 == x1)
        second_correct = int(out2 is not None and out2 == x2)
        score = first_correct + second_correct - 1

        eval_id = f"evaluation.{runtime.core.step_index}"
        runtime.feedback(evaluation_id=eval_id, lesson_id=lesson_id,
                         value=float(score), authority="owner", search=False)
        results.append({
            "combo_idx": combo_idx, "x1": x1, "x2": x2,
            "lesson_id": lesson_id,
            "out1": out1, "out2": out2,
            "first_correct": first_correct, "second_correct": second_correct,
            "score": score,
            "t3_write_present": act3.get("write.present", -1.0),
            "t4_write_present": act4.get("write.present", -1.0),
            "t3_write_bit0": act3.get("write.bit.0", -1.0),
            "t4_write_bit0": act4.get("write.bit.0", -1.0),
        })

    report_path = tmp_path / "strategy_limit_diagnostic.json"
    report_path.write_text(_json.dumps(results, indent=2), encoding="utf-8")

    recall_absent = sum(1 for r in results
                        if r["t3_write_present"] <= 0 and r["t4_write_present"] <= 0)
    exact = sum(1 for r in results if r["score"] == 1)
    first_correct_count = sum(1 for r in results if r["first_correct"])
    even_outputs = sum(
        1 for r in results
        for v in (r["out1"], r["out2"]) if v is not None and v % 2 == 0
    )
    all_outputs = sum(
        1 for r in results for v in (r["out1"], r["out2"]) if v is not None)
    print(f"\n[strategy_limit] continuous learning trajectory, 16 combinations in order")
    print(f"[strategy_limit] recall pairs with both absent: {recall_absent}/16")
    print(f"[strategy_limit] exact (both positions correct): {exact}/16")
    print(f"[strategy_limit] first position correct: {first_correct_count}/16")
    print(f"[strategy_limit] even output bytes: {even_outputs}/{all_outputs}")
    print(f"[strategy_limit] report: {report_path}")



# Recovery contracts: semantic fault injection, never save-call ordinal counts.
def _interrupted_sequence(root, monkeypatch, stage="feedback"):
    import scripts.teach as teach
    seq_subject(root)
    original_save, original_receive = teach._save_teacher_progress, SeedRuntime.receive
    if stage == "feedback":
        def save(data, path):
            if path.name == "sequence_teacher_progress.json" and data.get("problems"):
                raise OSError("test settlement storage failure")
            return original_save(data, path)
        monkeypatch.setattr(teach, "_save_teacher_progress", save)
    else:
        def receive(self, *args, **kwargs):
            result = original_receive(self, *args, **kwargs)
            if self.checkpoints is not None:
                raise KeyboardInterrupt("test after first receive")
            return result
        monkeypatch.setattr(SeedRuntime, "receive", receive)
    with pytest.raises((OSError, KeyboardInterrupt)):
        teach.run_sequence(root, problems=1, budget=8192, run_id="contract")
    monkeypatch.undo()
    path = root / "sequence_teacher_progress.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    runtime = SeedRuntime.local(SeedCore(), CharacterOrgan(), checkpoint_dir=root)
    assert runtime.restore_latest()
    return runtime, data, path


@pytest.mark.parametrize("change", ["saved_context", "context_missing", "live_digest_missing",
    "step", "epoch", "prior", "quantum", "anchor", "run", "index", "lesson", "target",
    "evaluation_digest", "duplicate_records", "record_order", "auth_receipt", "auth_request"])
def test_settled_receipt_rejects_tampering(tmp_path, monkeypatch, change):
    import copy
    runtime, data, path = _interrupted_sequence(tmp_path, monkeypatch)
    current = copy.deepcopy(data["current"])
    pending = current["pending_receipt"]
    if change == "saved_context":
        # Alter a recalled output without changing its correctness or score.
        rec = pending["records"][2]
        assert pending["first_correct"] == 0
        alternate = 1 if pending["output_1"] != 1 else 0
        rec["context"]["actions"]["write.present"] = 1.0
        for bit in range(8):
            rec["context"]["actions"][f"write.bit.{bit}"] = 1.0 if alternate & (1 << bit) else -1.0
        pending["output_1"] = alternate
        assert sequence_score(pending["records"])["score"] == pending["score"]
    elif change == "context_missing":
        pending["records"][0]["context_digest"] = None
    elif change == "live_digest_missing":
        rid = pending["command_ids"][0]
        runtime.records = copy.deepcopy(dict(runtime.records))
        from mind_seed.schema import thaw_json
        runtime.records[rid] = thaw_json(runtime.records[rid])
        runtime.records[rid]["context"] = None
        runtime.records[rid]["context_digest"] = None
    elif change == "step":
        pending["records"][0]["step"] += 100
    elif change == "epoch":
        pending["records"][0]["goal_epoch"]["number"] += 1
    elif change in ("prior", "quantum"):
        pending[change + "_digest"] = "0" * 64
    elif change == "anchor":
        pending["anchor_digest"] = "0" * 64
    elif change == "run":
        pending["run_id"] = "other"
    elif change == "index":
        pending["problem_index"] += 1
    elif change == "lesson":
        pending["lesson_id"] += ".other"
    elif change == "target":
        current["x1"] = 65 if current["x1"] != 65 else 66
    elif change == "evaluation_digest":
        from mind_seed.schema import thaw_json
        runtime.evaluations = thaw_json(runtime.evaluations)
        runtime.evaluations[pending["evaluation_id"]]["command_ids_digest"] = "0" * 64
    elif change == "duplicate_records":
        pending["records"][1] = copy.deepcopy(pending["records"][0])
    elif change == "record_order":
        pending["records"].reverse()
    elif change == "auth_receipt":
        current["auth_receipt"]["prior_digest"] = "0" * 64
    elif change == "auth_request":
        current["auth_request"]["quantum"]["instructions"] += 1
    with pytest.raises((RuntimeError, ValueError)):
        verify_settled_problem(runtime, current, pending)


def test_sequence_journal_valueerror_is_failed(tmp_path, monkeypatch):
    import scripts.teach as teach
    seq_subject(tmp_path)
    def fail(runtime):
        raise ValueError("journal zero support")
    monkeypatch.setattr(teach, "_verify_model_journal_consistency", fail)
    with pytest.raises(ValueError, match="journal zero support"):
        teach.run_sequence(tmp_path, problems=1, budget=8192, run_id="journal")
    data = json.loads((tmp_path / "sequence_teacher_progress.json").read_text())
    report = json.loads((tmp_path / "sequence_progress.json").read_text())
    assert data["runs"]["journal"]["status"] == report["status"] == "failed"
    assert data["problems"] == [] and data["current"]["pending_receipt"] is not None


def test_sequence_settlement_save_failure_never_marks_completed(tmp_path, monkeypatch):
    runtime, data, path = _interrupted_sequence(tmp_path, monkeypatch)
    assert data["runs"]["contract"]["status"] == "failed"
    assert data["runs"]["contract"]["result"]["problems_completed"] == 0
    assert data["problems"] == [] and data["current"]["pending_receipt"] is not None


@pytest.mark.parametrize("missing", ["search_request", "search_receipt", "auth_receipt"])
def test_started_sequence_missing_evidence_rejected_before_action(tmp_path, monkeypatch, missing):
    runtime, data, path = _interrupted_sequence(tmp_path, monkeypatch, "receive")
    data["current"][missing] = None
    path.write_text(json.dumps(data), encoding="utf-8")
    before = canonical_bytes(runtime.state_dict())
    with pytest.raises(RuntimeError):
        run_sequence(tmp_path, problems=1, budget=8192, run_id="contract")
    restored = SeedRuntime.local(SeedCore(), CharacterOrgan(), checkpoint_dir=tmp_path)
    assert restored.restore_latest()
    assert canonical_bytes(restored.state_dict()) == before


@pytest.mark.parametrize("candidate_pending", [False, True])
def test_sequence_all_insufficient_search_results_pause(tmp_path, monkeypatch, candidate_pending):
    seq_subject(tmp_path)
    monkeypatch.setattr(SeedRuntime, "search_once", lambda self, **kwargs: {
        "status": "INSUFFICIENT_RESERVE", "candidate_pending": candidate_pending,
        "accepted": False, "paused": True})
    result = run_sequence(tmp_path, problems=1, budget=8192, run_id="reserve")
    assert result["status"] == "paused" and result["problems_completed"] == 0
    runtime = SeedRuntime.local(SeedCore(), CharacterOrgan(), checkpoint_dir=tmp_path)
    assert runtime.restore_latest()
    assert runtime.organ.queue == [] and not runtime.records


def test_sequence_completed_batch_returns_original_and_latest_pointer(tmp_path):
    seq_subject(tmp_path)
    first = run_sequence(tmp_path, problems=1, budget=8192, run_id="z-first")
    assert run_sequence(tmp_path, problems=1, budget=8192, run_id="z-first") == first
    with pytest.raises(RuntimeError, match="different params"):
        run_sequence(tmp_path, problems=2, budget=8192, run_id="z-first")
    second = run_sequence(tmp_path, problems=1, budget=0, run_id="a-second")
    path = tmp_path / "sequence_teacher_progress.json"
    before = path.read_bytes()
    assert run_sequence(tmp_path, problems=1, budget=8192, run_id="z-first") == first
    assert path.read_bytes() == before
    assert run_sequence(tmp_path, problems=1) == second
    assert path.read_bytes() == before
    assert json.loads(before)["active_run_id"] == "a-second"


@pytest.mark.parametrize("change", [None, "exact_count", "score_mean", "removed_status"])
def test_sequence_legacy_result_exact_compatibility(tmp_path, monkeypatch, change):
    import scripts.teach as teach
    seq_subject(tmp_path)
    run_sequence(tmp_path, problems=1, budget=8192, run_id="legacy")
    path = tmp_path / "sequence_teacher_progress.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data["problems"]
    if change == "removed_status":
        del data["runs"]["legacy"]["result"]["status"]
    else:
        data["runs"]["legacy"]["result"] = {
            "run_id": "legacy", "problems_completed": len(rows),
            "exact_count": sum(1 for row in rows if row["exact"]),
            "score_mean": sum(row["score"] for row in rows) / len(rows),
        }
        if change is not None:
            data["runs"]["legacy"]["result"][change] += 1
    path.write_text(json.dumps(data), encoding="utf-8")
    before = path.read_bytes()
    report_before = (tmp_path / "sequence_progress.json").read_bytes()
    checkpoints_before = {p.name: p.read_bytes() for p in tmp_path.glob("checkpoint_*.json")}
    def reject_write(*args, **kwargs):
        raise AssertionError("completed legacy result lookup must be read-only")
    monkeypatch.setattr(teach, "_save_teacher_progress", reject_write)
    if change is None:
        expected = data["runs"]["legacy"]["result"]
        assert run_sequence(tmp_path, problems=1, budget=8192, run_id="legacy") == expected
        assert run_sequence(tmp_path, problems=1) == expected
    else:
        with pytest.raises(RuntimeError, match="legacy result"):
            run_sequence(tmp_path, problems=1, budget=8192, run_id="legacy")
    assert path.read_bytes() == before
    assert (tmp_path / "sequence_progress.json").read_bytes() == report_before
    assert {p.name: p.read_bytes() for p in tmp_path.glob("checkpoint_*.json")} == checkpoints_before


def test_sequence_unfinished_batch_identity_rules(tmp_path, monkeypatch):
    runtime, data, path = _interrupted_sequence(tmp_path, monkeypatch, "receive")
    before = path.read_bytes()
    with pytest.raises(RuntimeError, match="unfinished"):
        run_sequence(tmp_path, problems=1, run_id="other")
    with pytest.raises(RuntimeError, match="different params"):
        run_sequence(tmp_path, problems=2, budget=8192, run_id="contract")
    with pytest.raises(RuntimeError, match="different params"):
        run_sequence(tmp_path, problems=2, budget=8192)
    assert path.read_bytes() == before
    result = run_sequence(tmp_path, problems=1, budget=8192)
    assert result["run_id"] == "contract" and result["status"] == "completed"


@pytest.mark.parametrize("change", ["request_id", "current_index", "search_id", "run_request",
    "unknown_run", "row_index", "evaluation_id", "completed_count", "active_missing",
    "result_count", "schema1", "second_unfinished"])
def test_teacher_schema_rejects_invalid_saved_identity(tmp_path, monkeypatch, change):
    import copy
    import scripts.teach as teach
    runtime, data, path = _interrupted_sequence(tmp_path, monkeypatch)
    current = data["current"]
    if change == "request_id":
        current["auth_request"]["request_id"] = "wrong"
    elif change == "current_index":
        current["problem_index"] = 3
    elif change == "search_id":
        current["search_request"]["request_id"] = "wrong/search"
    elif change == "run_request":
        data["runs"]["contract"]["request"]["run_id"] = "wrong"
    elif change in ("unknown_run", "row_index", "evaluation_id"):
        row = verify_settled_problem(runtime, current, current["pending_receipt"])["verified_row"]
        data["problems"] = [row]
        if change == "unknown_run":
            row["run_id"] = "unknown"
        elif change == "row_index":
            row["problem_index"] = 1
        else:
            data["problems"].append(copy.deepcopy(row))
            data["problems"][1]["problem_index"] = 1
    elif change == "completed_count":
        data["runs"]["contract"]["status"] = "completed"
    elif change == "active_missing":
        data["active_run_id"] = None
    elif change == "result_count":
        data["runs"]["contract"]["result"]["problems_completed"] = 10
    elif change == "schema1":
        data["schema"] = 1
    elif change == "second_unfinished":
        data["runs"]["other"] = copy.deepcopy(data["runs"]["contract"])
        data["runs"]["other"]["request"]["run_id"] = "other"
    path.write_text(json.dumps(data), encoding="utf-8")
    before = path.read_bytes()
    with pytest.raises(RuntimeError):
        teach._build_teacher_progress(tmp_path)
    assert path.read_bytes() == before



def test_sequence_unresolved_first_prepared_action_pauses(tmp_path, monkeypatch):
    import scripts.teach as teach
    seq_subject(tmp_path)
    commit = SeedRuntime._commit
    def crash_after_prepare(self, *args, **kwargs):
        result = commit(self, *args, **kwargs)
        if (self.checkpoints is not None and self.pending_effect is not None
                and "result" not in self.pending_effect):
            raise KeyboardInterrupt("first action prepared")
        return result
    monkeypatch.setattr(SeedRuntime, "_commit", crash_after_prepare)
    with pytest.raises(KeyboardInterrupt):
        run_sequence(tmp_path, problems=1, budget=8192, run_id="pending")
    monkeypatch.undo()
    runtime = SeedRuntime.local(SeedCore(), CharacterOrgan(), checkpoint_dir=tmp_path)
    assert runtime.restore_latest()
    before_pending = canonical_bytes(runtime.pending_effect)
    before_core = runtime.core.state_digest()
    before_budget = runtime.remaining_budget
    assert not runtime.records
    result = run_sequence(tmp_path, problems=1, budget=8192, run_id="pending")
    assert result["status"] == "paused" and result["stop_reason"] == "unresolved_pending"
    assert result["problems_completed"] == 0
    restored = SeedRuntime.local(SeedCore(), CharacterOrgan(), checkpoint_dir=tmp_path)
    assert restored.restore_latest()
    assert canonical_bytes(restored.pending_effect) == before_pending
    assert restored.core.state_digest() == before_core
    assert restored.remaining_budget == before_budget and not restored.records
    data = json.loads((tmp_path / "sequence_teacher_progress.json").read_text())
    assert data["runs"]["pending"]["status"] == "paused"
    assert data["current"] is not None
    from mind_seed.schema import thaw_json
    for field, value in (("lesson_id", "wrong"), ("goal_digest", "0" * 64),
                         ("goal_epoch", {}), ("base_digest", "0" * 64)):
        runtime.pending_effect = thaw_json(restored.pending_effect)
        runtime.pending_effect[field] = value
        with pytest.raises(RuntimeError):
            teach._verify_pending_identity(runtime, data["current"])
