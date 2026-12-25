"""Explicit byte tables bind presence teaching, recovery and isolated traces."""
import copy
import json
import subprocess
import sys
from fractions import Fraction

import pytest
from mind_seed import CharacterOrgan, CoreConfig, Event, GoalSpec, SeedCore, SeedRuntime
from mind_seed.future import _kernel, _request
from mind_seed.schema import canonical_bytes
from scripts import teach


def subject(path):
    runtime = SeedRuntime.local(
        SeedCore(CoreConfig(initial_nodes=1, initial_edges=0)),
        CharacterOrgan(), checkpoint_dir=path, budget=10000)
    runtime.set_goal(GoalSpec.feedback(), authority="owner")
    runtime.save_checkpoint()
    return runtime


def load(path):
    runtime = SeedRuntime.local(SeedCore(), CharacterOrgan(), checkpoint_dir=path)
    assert runtime.restore_latest()
    return runtime


def run(path, payloads, run_id="bytes", *, trial_feedbacks=teach.DEFAULT_TRIAL_FEEDBACKS):
    return teach.run_presence_curriculum(path, phase="C0",
        max_interactions=len(payloads), resource_limit=10000,
        run_id=run_id, payloads=payloads, trial_feedbacks=trial_feedbacks)


@pytest.mark.parametrize("payloads", [
    [], [[]], [[True]], [[-1]], [[256]], [[1.0]], [[1, 2]],
    [(1,)], [[1], [2]], "A", [None],
])
def test_presence_rejects_invalid_training_table_before_writing(tmp_path, payloads):
    subject(tmp_path)
    before = {str(p.relative_to(tmp_path)): p.read_bytes()
              for p in tmp_path.rglob("*") if p.is_file()}
    with pytest.raises(ValueError):
        teach.run_presence_curriculum(tmp_path, phase="C0",
            max_interactions=1, resource_limit=1, run_id="invalid", payloads=payloads)
    assert {str(p.relative_to(tmp_path)): p.read_bytes()
            for p in tmp_path.rglob("*") if p.is_file()} == before


@pytest.mark.parametrize("phase,n", [("C0", 2), ("C1", 5)])
def test_presence_default_tables_retain_original_conditions(tmp_path, phase, n):
    runtime = subject(tmp_path)
    request = teach.build_presence_auth_request(runtime, run_id="default",
        phase=phase, max_interactions=n, resource_limit=10)
    assert request["payloads"] == [[65] if c else [] for c in request["conditions"]]


def test_presence_c1_mixed_order_binds_schedule_feedback_and_conditions(tmp_path):
    runtime = subject(tmp_path)
    table = [[], [], [0], [255], [65], []]
    request = teach.build_presence_auth_request(runtime, run_id="mixed",
        phase="C1", max_interactions=len(table), resource_limit=10000, payloads=table)
    assert request["conditions"] == [False, False, True, True, True, False]
    for i, payload in enumerate(table):
        query = _request(runtime, "schedule")
        query.update(step=request["start_step"] + i, ungraded=[],
            lesson_id=request["start_lesson_id"] if i == 0
                else teach._presence_lesson(request, i - 1))
        answer = _kernel(request["prior"]["base"], query, {"events": [], "causal": []})[0][1]
        assert answer["method"] == "receive"
        assert answer["kwargs"]["payload"] == payload
    damaged = copy.deepcopy(request)
    damaged["conditions"][0] = True
    before = runtime.state_digest()
    with pytest.raises(RuntimeError, match="presence conditions mismatch"):
        teach.submit_presence_auth_request(runtime, damaged)
    assert runtime.state_digest() == before
    result = teach.run_presence_curriculum(tmp_path, phase="C1", run_id="mixed",
        max_interactions=len(table), resource_limit=10000, payloads=table, trial_feedbacks=4)
    assert result["status"] == "completed"
    for row, payload in zip(result["rows"], table):
        target = 1 if payload else -1
        assert row["payload"] == payload
        assert row["saved_observations"]["read.present"] == target
        assert row["target"] == target
        assert row["feedback"] == target * row["actual_action"]
        if "comparison_feedback" in row:
            assert row["comparison_feedback"] == target * row["comparison_actions"]["write.present"]


def test_presence_c1_mixed_order_resume_keeps_table_and_settlements(tmp_path, monkeypatch):
    subject(tmp_path)
    table = [[], [128], [255], [], [], [0]]
    kwargs = dict(phase="C1", run_id="mixed-resume", max_interactions=len(table),
                  resource_limit=10000, payloads=table, trial_feedbacks=4)
    feedback = SeedRuntime.feedback
    def interrupted(self, *args, **kwargs):
        value = feedback(self, *args, **kwargs)
        if len(self.evaluations) == 3:
            raise KeyboardInterrupt("mixed feedback committed")
        return value
    monkeypatch.setattr(SeedRuntime, "feedback", interrupted)
    with pytest.raises(KeyboardInterrupt, match="mixed feedback committed"):
        teach.run_presence_curriculum(tmp_path, **kwargs)
    monkeypatch.setattr(SeedRuntime, "feedback", feedback)
    changed = copy.deepcopy(table)
    changed[0] = [65]
    with pytest.raises(RuntimeError, match="parameters differ"):
        teach.run_presence_curriculum(tmp_path, **{**kwargs, "payloads": changed})
    result = teach.run_presence_curriculum(tmp_path, **kwargs)
    runtime = load(tmp_path)
    assert result["status"] == "completed"
    assert [row["payload"] for row in result["rows"]] == table
    assert len(runtime.evaluations) == runtime.core.step_index == len(table)
    assert len({row["command_id"] for row in result["rows"]}) == len(table)


def test_presence_full_byte_table_is_copied_bound_and_scheduled(tmp_path):
    runtime = subject(tmp_path)
    payloads = [[b] for b in range(256)]
    request = teach.build_presence_auth_request(runtime, run_id="all-bytes",
        phase="C0", max_interactions=256, resource_limit="243.2", payloads=payloads)
    payloads[0][0] = 9
    assert request["payloads"] == [[b] for b in range(256)]
    model = request["prior"]["base"]
    assert len(model["code"]["program"]) <= 4096
    assert len(model["code"]["inputs"]) <= 1024
    assert len(canonical_bytes(model)) <= 262144
    for i in (0, 1, 5, 127, 128, 255):
        query = _request(runtime, "schedule")
        query.update(step=request["start_step"] + i, ungraded=[],
            lesson_id=request["start_lesson_id"] if i == 0
                else teach._presence_lesson(request, i - 1))
        answer = _kernel(model, query, {"events": [], "causal": []})[0][1]
        assert answer["method"] == "receive"
        assert answer["kwargs"]["payload"] == [i]
    damaged = copy.deepcopy(request)
    damaged["payloads"][0] = [1]
    before = runtime.state_digest()
    with pytest.raises(RuntimeError, match="goal or model definition mismatch"):
        teach.submit_presence_auth_request(runtime, damaged)
    assert runtime.state_digest() == before


def test_presence_variable_bytes_match_all_wires_and_causal_entries(tmp_path):
    subject(tmp_path)
    table = [[0], [128], [255]]
    result = run(tmp_path, table)
    assert result["status"] == "completed"
    assert Fraction(result["spent"]) < 10
    for row, payload in zip(result["rows"], table):
        assert row["payload"] == payload
        assert row["saved_observations"]["read.present"] == 1
        assert [row["saved_observations"][f"read.bit.{bit}"] for bit in range(8)] == [
            1 if payload[0] & (1 << bit) else -1 for bit in range(8)]
        assert row["feedback"] == -row["actual_action"]
    runtime = load(tmp_path)
    assert Fraction(result["spent"]) == 10000 - runtime.remaining_budget
    journal, events = runtime.future["journal"], runtime.core.all_events()
    for i, entry in enumerate(journal):
        distribution = _kernel(runtime.future["prior"]["base"], entry["request"],
            {"events": events[:entry["prefix"]], "causal": journal[:i]})
        assert sum(m for m, answer in distribution
            if canonical_bytes(answer) == canonical_bytes(entry["answer"])) == 1


@pytest.mark.parametrize("phase,read,target", [("C0", 1, -1), ("C1", -1, -1), ("C1", 1, 1)])
def test_presence_model_uses_same_target_for_actual_and_offline_actions(tmp_path, phase, read, target):
    runtime = subject(tmp_path)
    request = teach.build_presence_auth_request(runtime, run_id="paired", phase=phase,
        max_interactions=5, resource_limit=100)
    lesson = teach._presence_lesson(request, 0)
    query = _request(runtime, "schedule")
    query.update(step=request["start_step"] + 1, lesson_id=lesson, ungraded=[{
        "step": request["start_step"] + 1, "lesson_id": lesson,
        "context": {"observations": {"read.present": read}, "actions": {"write.present": .25}},
        "comparison_actions": {"write.present": -.75}}])
    call = _kernel(request["prior"]["base"], query, {"events": [], "causal": []})[0][1]
    assert call["method"] == "feedback"
    assert call["kwargs"]["value"] == target * .25
    assert call["kwargs"]["comparison_value"] == target * -.75


@pytest.mark.parametrize("boundary", ["action", "evaluation"])
def test_presence_teacher_scores_offline_choice_and_restores_same_feedback(tmp_path, monkeypatch, boundary):
    runtime = subject(tmp_path)
    runtime.core.rules["selection"] = [
        ["const", 0, -1], ["emit", "action.write.present", 0], ["halt"]]
    runtime.save_checkpoint()
    def offer(core, contract):
        core.search_cursor += 1
        return core.propose_rewrite([{"op": "rule", "name": "selection", "code": [
            ["const", 0, 1], ["emit", "action.write.present", 0], ["halt"]]}],
            source="fixed_grammar")
    monkeypatch.setattr(SeedCore, "next_rewrite", offer)
    commit = SeedRuntime._commit
    def stop_after_commit(self, *args, **kwargs):
        result = commit(self, *args, **kwargs)
        if self.checkpoints is not None and self.core.step_index == 2:
            if (boundary == "action" and len(self.evaluations) == 1
                    and any(r.get("comparison_actions") for r in self.records.values())):
                raise KeyboardInterrupt("offline choice committed")
            if boundary == "evaluation" and len(self.evaluations) == 2:
                raise KeyboardInterrupt("paired evaluation committed")
        return result
    monkeypatch.setattr(SeedRuntime, "_commit", stop_after_commit)
    with pytest.raises(KeyboardInterrupt, match="committed"):
        run(tmp_path, [[0], [255]], trial_feedbacks=1)
    monkeypatch.setattr(SeedRuntime, "_commit", commit)
    result = run(tmp_path, [[0], [255]], trial_feedbacks=1)
    assert result["status"] == "completed"
    runtime = load(tmp_path)
    first, second = result["rows"]
    assert "comparison_feedback" not in first
    assert second["actual_action"] == 1 and second["feedback"] == -1
    assert second["comparison_actions"]["write.present"] == -1
    assert second["comparison_feedback"] == 1
    assert len(runtime.evaluations) == runtime.core.step_index == 2
    assert runtime.rewrite_status["status"] == "TRIAL_REVERTED"
    assert runtime.rewrite_status["comparison_feedbacks"] == 1
    assert runtime.core.rules["selection"][0] == ["const", 0, -1]
    journal, events = runtime.future["journal"], runtime.core.all_events()
    for i, entry in enumerate(journal):
        distribution = _kernel(runtime.future["prior"]["base"], entry["request"],
            {"events": events[:entry["prefix"]], "causal": journal[:i]})
        assert sum(m for m, answer in distribution
                   if canonical_bytes(answer) == canonical_bytes(entry["answer"])) == 1
    calls = [entry["answer"] for entry in journal if entry["request"]["kind"] == "schedule"
             and entry["answer"]["method"] == "feedback"]
    assert len(calls) == 2
    assert "comparison_value" not in calls[0]["kwargs"]
    assert calls[1]["kwargs"]["comparison_value"] == 1


@pytest.mark.parametrize("boundary", ["feedback", "evaluation", "candidate"])
def test_presence_byte_table_resume_rejects_change_and_never_repeats_feedback(tmp_path, monkeypatch, boundary):
    subject(tmp_path)
    table = [[0], [128], [255]]
    feedback = SeedRuntime.feedback
    def interrupted(self, *args, **kwargs):
        result = feedback(self, *args, **kwargs)
        if self.checkpoints is not None:
            raise KeyboardInterrupt("feedback durably committed")
        return result
    commit = SeedRuntime._commit
    def interrupted_commit(self, *args, **kwargs):
        result = commit(self, *args, **kwargs)
        protected = kwargs.get("protected") or {}
        if self.checkpoints is not None and (
                boundary == "evaluation" and protected.get("rewrite_due") is not None
                or boundary == "candidate"
                and protected.get("growth_trial") is not None):
            raise KeyboardInterrupt("feedback search durably interrupted")
        return result
    if boundary == "feedback":
        monkeypatch.setattr(SeedRuntime, "feedback", interrupted)
    else:
        monkeypatch.setattr(SeedRuntime, "_commit", interrupted_commit)
    with pytest.raises(KeyboardInterrupt):
        run(tmp_path, table)
    before = load(tmp_path).state_digest()
    ledger_before = (tmp_path / "presence_curriculum_progress.json").read_bytes()
    with pytest.raises(RuntimeError, match="parameters differ from saved run"):
        run(tmp_path, [[1], [128], [255]])
    assert load(tmp_path).state_digest() == before
    assert (tmp_path / "presence_curriculum_progress.json").read_bytes() == ledger_before
    child = subprocess.run([sys.executable, "-B", "-c",
        "import sys; from scripts.teach import run_presence_curriculum; "
        "r=run_presence_curriculum(sys.argv[1],phase='C0',max_interactions=3,"
        "resource_limit=10000,run_id='bytes',payloads=[[0],[128],[255]]); "
        "assert r['status']=='completed'; print(r['next_index'])",
        str(tmp_path)], cwd=teach.PROJECT, text=True, capture_output=True)
    assert child.returncode == 0, child.stdout + child.stderr
    assert child.stdout.strip() == "3"
    runtime = load(tmp_path)
    assert runtime.core.step_index == 3
    assert len(runtime.records) == len(runtime.evaluations) == 3
    outcomes = [e["payload"] for e in runtime.core.all_events() if e["type"] == "growth"]
    generations = [p for p in outcomes if p["status"] not in ("TRIAL_RETAINED", "TRIAL_REVERTED")]
    assert runtime.core.search_cursor == len(generations)
    progress = teach._load_presence_progress(tmp_path, "bytes")
    assert Fraction(progress["result"]["spent"]) == 10000 - runtime.remaining_budget


@pytest.mark.parametrize("bit", range(8))
def test_presence_rejects_wrong_data_wire_before_feedback(tmp_path, monkeypatch, bit):
    subject(tmp_path)
    observe = CharacterOrgan.observe
    def wrong_wire(self):
        event = observe(self)
        payload = dict(event.payload)
        payload[f"read.bit.{bit}"] *= -1
        return Event(event.time, event.source, event.type, payload, event.provenance)
    monkeypatch.setattr(CharacterOrgan, "observe", wrong_wire)
    with pytest.raises(RuntimeError, match="saved observation differs from planned condition"):
        run(tmp_path, [[0]])
    monkeypatch.setattr(CharacterOrgan, "observe", observe)
    assert not load(tmp_path).evaluations


def test_presence_explicit_after_traces_use_same_endpoint_and_separate_contract(tmp_path, monkeypatch):
    root = tmp_path / "subject"
    subject(root)
    result = run(root, [[0], [255]])
    ledger = (root / "presence_curriculum_progress.json").read_bytes()
    def forbidden(*args, **kwargs):
        raise AssertionError("measurement must not submit feedback")
    monkeypatch.setattr(SeedRuntime, "feedback", forbidden)
    for name, table in (("a", [[65], [65]]), ("ascending", [[0], [255]]),
                        ("descending", [[255], [0]])):
        report = teach.measure_presence_curriculum(root, run_id="bytes",
            output_dir=tmp_path / name, payloads=table, endpoint="after")
        assert report["source_unchanged"]
        assert set(report["endpoints"]) == {"after"}
        assert report["mean_score_delta"] is None
        assert report["evaluation_contract"]["payloads"] == table
        assert report["contract_digest"] == result["contract_digest"]
        after = report["endpoints"]["after"]
        assert after["snapshot"] == result["training_end"]
        assert after["initial"]["static"] == after["final"]["static"]
        assert [r["payload"] for r in after["rows"]] == table
        assert len(after["calls"]) == 4
    assert (root / "presence_curriculum_progress.json").read_bytes() == ledger
    for name, kwargs in (("invalid-endpoint", {"endpoint": "unknown"}),
                         ("empty-table", {"payloads": []})):
        output = tmp_path / name
        with pytest.raises(ValueError):
            teach.measure_presence_curriculum(root, run_id="bytes", output_dir=output, **kwargs)
        assert not output.exists()
