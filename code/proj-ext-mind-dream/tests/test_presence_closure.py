"""Finite presence authorization, durable settlement and isolated measurements."""
import copy
import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest
from mind_seed import CharacterOrgan, CoreConfig, GateError, GoalSpec, SeedCore, SeedRuntime, posterior_bounds
from mind_seed.future import _kernel, _request
from mind_seed.schema import canonical_bytes, sha256_json
from scripts import teach


def subject(path, config=None):
    runtime = SeedRuntime.local(SeedCore(config or CoreConfig(initial_nodes=1, initial_edges=0)),
                               CharacterOrgan(), checkpoint_dir=path, budget=10000)
    runtime.set_goal(GoalSpec.feedback(), authority="owner")
    runtime.save_checkpoint()
    return runtime


def load(path):
    runtime = SeedRuntime.local(SeedCore(), CharacterOrgan(), checkpoint_dir=path)
    assert runtime.restore_latest()
    return runtime


def course(path, run_id="closure", phase="C0", n=2, limit=10000):
    return teach.run_presence_curriculum(path, phase=phase, max_interactions=n,
        run_id=run_id, resource_limit=limit)


def progress(path, run_id="closure"):
    return teach._load_presence_progress(path, run_id)


def write_progress(path, value):
    teach._save_presence_progress(value, path)


def journal_masses(runtime):
    journal, events = runtime.future["journal"], runtime.core.all_events()
    result = []
    for i, entry in enumerate(journal):
        distribution = _kernel(runtime.future["prior"]["base"], entry["request"],
                              {"events": events[:entry["prefix"]], "causal": journal[:i]})
        mass = sum(m for m, a in distribution if canonical_bytes(a) == canonical_bytes(entry["answer"]))
        assert mass == 1, (i, entry["request"]["kind"], entry["answer"], distribution)
        result.append({"index": i, "kind": entry["request"]["kind"], "matched_mass": str(mass)})
    assert posterior_bounds(runtime)["status"] == "VALID"
    return result


def test_presence_finite_model_all_entries_and_pending_recovery(tmp_path, monkeypatch):
    subject(tmp_path)
    finish = SeedRuntime._finish_effect
    interrupted = []
    def stop_once(self):
        if not interrupted:
            interrupted.append(True)
            raise KeyboardInterrupt("durable pending result")
        return finish(self)
    monkeypatch.setattr(SeedRuntime, "_finish_effect", stop_once)
    with pytest.raises(KeyboardInterrupt):
        course(tmp_path, phase="C1", n=5)
    pending = load(tmp_path).pending_effect
    assert pending is not None
    monkeypatch.setattr(SeedRuntime, "_finish_effect", finish)
    result = course(tmp_path, phase="C1", n=5)
    runtime = load(tmp_path)
    assert result["status"] == "completed" and len(runtime.records) == 5
    assert result["rows"][0]["command_id"] == pending["id"]
    masses = journal_masses(runtime)
    assert {r["kind"] for r in masses} == {"schedule", "receive", "observe", "check", "execute", "settle"}
    assert any(e["answer"].get("method") == "reconcile_pending" for e in runtime.future["journal"])
    assert [r["target"] for r in result["rows"]] == [1, 1, -1, -1, 1]
    goal = runtime.goal.history["definition"]
    events = runtime.core.all_events()[goal["start"]:]
    growth = sum(e["type"] == "growth" for e in events)
    assert len(events) == 4 * 5 + growth <= goal["window"] == 30
    assert goal["count"] == 5
    assert teach.presence_next_call(runtime, progress(tmp_path)["contract"])["method"] == "wait"


def test_presence_authorization_commit_crash_reuses_request_cross_process(tmp_path, monkeypatch):
    subject(tmp_path)
    original = teach.submit_presence_auth_request
    def interrupted(runtime, request):
        original(runtime, request)
        raise KeyboardInterrupt("after atomic authorization")
    monkeypatch.setattr(teach, "submit_presence_auth_request", interrupted)
    with pytest.raises(KeyboardInterrupt):
        course(tmp_path)
    request = progress(tmp_path)["contract"]
    assert progress(tmp_path)["status"] == "authorizing"
    command = [sys.executable, "-c",
        "import sys; from scripts.teach import run_presence_curriculum; "
        "r=run_presence_curriculum(sys.argv[1],phase='C0',max_interactions=2,run_id='closure',resource_limit=10000); "
        "assert r['status']=='completed'; print(r['auth_receipt']['request_digest'])", str(tmp_path)]
    result = subprocess.run(command, cwd=teach.PROJECT, text=True, capture_output=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip() == request["request_digest"]
    final = progress(tmp_path)
    assert final["contract"] == request
    assert final["authorization_result"]["status"] == "ALREADY_AUTHORIZED"
    runtime = load(tmp_path)
    assert len([e for e in runtime.core.all_events() if e["type"] == "prior"]) == 1
    journal_masses(runtime)


def test_presence_auth_submission_requires_saved_request_and_grant_is_explicit(tmp_path, monkeypatch):
    runtime = subject(tmp_path)
    request = teach.build_presence_auth_request(runtime, run_id="grant", phase="C0",
        max_interactions=1, resource_limit=10, grant=3)
    before = runtime.state_digest()
    original = runtime.checkpoints.write_artifact
    def failed(*args, **kwargs):
        raise OSError("artifact storage unavailable")
    monkeypatch.setattr(runtime.checkpoints, "write_artifact", failed)
    with pytest.raises(OSError):
        teach.submit_presence_auth_request(runtime, request)
    assert runtime.state_digest() == before
    monkeypatch.setattr(runtime.checkpoints, "write_artifact", original)
    receipt = teach.submit_presence_auth_request(runtime, request)
    budget = runtime.remaining_budget
    again = teach.submit_presence_auth_request(runtime, request)
    assert again["status"] == "ALREADY_AUTHORIZED"
    assert {k: v for k, v in again.items() if k != "status"} == {k: v for k, v in receipt.items() if k != "status"}
    assert budget == runtime.remaining_budget == 10003
    assert request["goal"]["history"]["definition"]["start"] == len(runtime.core.all_events())


def test_presence_preserves_first_authorization_return_after_receipt_crash(tmp_path, monkeypatch):
    subject(tmp_path)
    original = teach._save_presence_progress
    def interrupted(p, root):
        original(p, root)
        if p["status"] == "authorizing" and "auth_receipt" in p:
            raise KeyboardInterrupt("receipt saved but start not yet saved")
    monkeypatch.setattr(teach, "_save_presence_progress", interrupted)
    with pytest.raises(KeyboardInterrupt):
        course(tmp_path)
    first = progress(tmp_path)["authorization_result"]
    assert first["status"] == "AUTHORIZED"
    monkeypatch.setattr(teach, "_save_presence_progress", original)
    assert course(tmp_path)["status"] == "completed"
    assert progress(tmp_path)["authorization_result"] == first


def test_presence_handoff_retains_old_history_and_falsified_prior_refuses(tmp_path):
    good, bad = tmp_path / "good", tmp_path / "bad"
    runtime = subject(good)
    teach.authorize_course(runtime, b"A", count=1, window=16)
    runtime.save_checkpoint()
    result = course(good)
    assert result["auth_receipt"]["handoff_required"]
    assert result["auth_receipt"]["handoff_artifact"] is not None
    journal_masses(load(good))
    runtime = subject(bad)
    teach.authorize_course(runtime, b"A", count=1, window=16)
    runtime.receive(payload=[65], lesson_id="foreign", authority="owner")
    tick = runtime.tick()
    runtime.feedback(evaluation_id="foreign-score", command_id=tick["command_id"], value=0, authority="owner", search=False)
    runtime.save_checkpoint()
    before = runtime.state_digest()
    assert posterior_bounds(runtime)["status"] == "MODEL_CLASS_FALSIFIED"
    with pytest.raises(GateError, match="existing causal prior is falsified"):
        course(bad)
    assert load(bad).state_digest() == before


@pytest.mark.parametrize("damage", ["missing_row", "duplicate_id", "wrong_score", "wrong_context", "wrong_index", "premature_completed"])
def test_presence_completed_ledger_corruption_fails_without_sidecar_write(tmp_path, damage):
    subject(tmp_path)
    course(tmp_path)
    saved = progress(tmp_path)
    if damage == "missing_row":
        saved["rows"].pop()
    elif damage == "duplicate_id":
        saved["rows"][1]["evaluation_id"] = saved["rows"][0]["evaluation_id"]
    elif damage == "wrong_score":
        row = saved["rows"][0]
        row["target"] *= -1
        row["feedback"] *= -1
    elif damage == "wrong_context":
        saved["rows"][0]["saved_context"]["states"][0] += .1
    elif damage == "wrong_index":
        saved["next_index"] = True
    else:
        saved["current"] = {"index": 2, "stage": "receive"}
    write_progress(tmp_path, saved)
    path = tmp_path / "presence_curriculum_progress.json"
    before = path.read_bytes()
    with pytest.raises(RuntimeError):
        course(tmp_path)
    assert path.read_bytes() == before


def test_presence_last_row_saved_without_final_result_is_verified(tmp_path, monkeypatch):
    subject(tmp_path)
    original = teach._save_presence_progress
    def interrupted(p, root):
        original(p, root)
        if p["next_index"] == 2 and p["current"] is None and p["status"] != "completed":
            raise KeyboardInterrupt("last row committed")
    monkeypatch.setattr(teach, "_save_presence_progress", interrupted)
    with pytest.raises(KeyboardInterrupt):
        course(tmp_path)
    monkeypatch.setattr(teach, "_save_presence_progress", original)
    before = load(tmp_path).state_digest()
    result = course(tmp_path)
    assert result["status"] == "completed"
    assert load(tmp_path).state_digest() == before
    assert course(tmp_path) == result


def test_presence_resource_pause_twice_is_same_flat_receipt(tmp_path):
    subject(tmp_path)
    first = course(tmp_path, limit=0)
    second = course(tmp_path, limit=0)
    assert first == second and second["status"] == "paused"
    assert "result" not in second
    assert progress(tmp_path)["contract"]["resource_grant"] is None


def test_presence_unknown_pending_queries_without_replaying_actions(tmp_path, monkeypatch):
    subject(tmp_path)
    executions = []
    def interrupt(self, command_id, actions):
        executions.append(command_id)
        raise KeyboardInterrupt("outcome unknown")
    monkeypatch.setattr(CharacterOrgan, "execute_command", interrupt)
    with pytest.raises(KeyboardInterrupt):
        course(tmp_path)
    before = load(tmp_path).pending_effect
    result = course(tmp_path)
    runtime = load(tmp_path)
    assert result["status"] == "paused" and result["stop_reason"] == "unresolved_pending"
    assert runtime.pending_effect == before and len(executions) == 1
    assert any(e["request"]["kind"] == "query" for e in runtime.future["journal"])
    # Unknown execution is retained, not relabelled a successful completion.
    assert not runtime.evaluations and not runtime.records
    journal_masses(runtime)


@pytest.mark.parametrize("custom", [None, "prediction", "learning"])
def test_presence_probe_actual_endpoints_and_custom_scope(tmp_path, custom):
    runtime = subject(tmp_path)
    if custom == "prediction":
        runtime.core.rules["prediction"] = [["const", 0, 0],
            *[["emit", channel, 0] for channel in runtime.core.output_channels], ["halt"]]
    if custom == "learning":
        runtime.core.learning_program = [["halt"]]
    runtime.save_checkpoint()
    # One pure feedback endpoint: 2 * tick_cost + 9 * action_cost = 19/20.
    result = course(tmp_path, n=1, limit="19/20")
    assert result["status"] == "completed" and result["spent"] == "19/20"
    for row in result["rows"]:
        probe, measured = row["probe"], row["measurement"]
        assert probe["context_digest"] == sha256_json(row["saved_context"])
        assert measured["evaluation_id"] == row["evaluation_id"]
        assert measured["status"] == "measured"
        if custom is None:
            assert measured["actual_coordinates"] == probe["expected_coordinates"]
            assert measured["actual_delta_B"] == probe["expected_delta_B"]
        else:
            assert probe["formula"] == "custom-not-applicable"
            assert "expected_coordinates" not in probe


def test_presence_missing_historical_probe_is_not_synthesized(tmp_path, monkeypatch):
    subject(tmp_path)
    original = SeedRuntime.feedback
    def interrupted(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        if self.checkpoints is not None:
            raise KeyboardInterrupt("evaluation committed")
        return result
    monkeypatch.setattr(SeedRuntime, "feedback", interrupted)
    with pytest.raises(KeyboardInterrupt):
        course(tmp_path, n=1)
    monkeypatch.setattr(SeedRuntime, "feedback", original)
    saved = progress(tmp_path)
    saved["current"].pop("probe")
    saved["current"].pop("probe_artifact")
    write_progress(tmp_path, saved)
    before = load(tmp_path).state_digest()
    result = course(tmp_path, n=1)
    assert result["rows"][0]["measurement"]["status"] == "historical-pre-feedback-probe-missing"
    assert "probe" not in result["rows"][0]
    assert load(tmp_path).state_digest() == before


def test_presence_feedback_recovery_across_process_does_not_learn_twice(tmp_path, monkeypatch):
    subject(tmp_path)
    original = SeedRuntime.feedback
    def interrupted(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        if self.checkpoints is not None:
            raise KeyboardInterrupt("durable feedback")
        return result
    monkeypatch.setattr(SeedRuntime, "feedback", interrupted)
    with pytest.raises(KeyboardInterrupt):
        course(tmp_path, n=1, limit="19/20")
    before = load(tmp_path).state_digest()
    result = subprocess.run([sys.executable, "-c",
        "import sys; from scripts.teach import run_presence_curriculum; "
        "r=run_presence_curriculum(sys.argv[1],phase='C0',max_interactions=1,run_id='closure',resource_limit='19/20'); "
        "assert r['status']=='completed'; print(r['rows'][0]['measurement']['status'])", str(tmp_path)],
        cwd=teach.PROJECT, text=True, capture_output=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip() == "measured"
    assert load(tmp_path).state_digest() == before


def test_presence_probe_clipping_uses_real_feedback_endpoints(tmp_path, monkeypatch):
    runtime = subject(tmp_path, CoreConfig(initial_nodes=1, initial_edges=0, weight_limit=.2, learning_rate=1.0))
    # C0's score makes this coordinate decrease; start at the actual clip edge.
    runtime.core.action_effects[runtime.goal.result_channel]["write.present"] = -.2
    runtime.save_checkpoint()
    original = SeedRuntime.feedback
    actual = []
    def observe(self, *args, **kwargs):
        record = self.records[self.lesson_command_ids(kwargs["lesson_id"])[0]]
        if self.checkpoints is not None:
            actual.append((self.core._predict(record["context"]["actions"], record["context"])[self.goal.result_channel],
                           teach._presence_projection(self)))
        return original(self, *args, **kwargs)
    monkeypatch.setattr(SeedRuntime, "feedback", observe)
    result = course(tmp_path, n=1, limit="19/20")
    row = result["rows"][0]
    assert row["probe"]["y"] == actual[0][0]
    assert row["probe"]["before"] == actual[0][1]
    assert row["probe"]["clipped_coordinates"] > 0
    assert row["measurement"]["actual_coordinates"] == row["probe"]["expected_coordinates"]


def test_presence_limit_does_not_block_learning_on_optional_growth(tmp_path):
    runtime = subject(tmp_path)
    result = course(tmp_path, n=1, limit=1)  # 0.95 funds learning; optional growth cannot overspend.
    restored = load(tmp_path)
    assert result["status"] == "completed" and result["next_index"] == 1
    assert result["spent"] == "19/20"
    assert restored.core.step_index == 1 and len(restored.evaluations) == 1
    assert runtime.remaining_budget - restored.remaining_budget == Fraction(19, 20)


def test_presence_measurement_labels_a_rewrite_separately_from_gradient(tmp_path):
    subject(tmp_path)
    row = course(tmp_path, n=1)["rows"][0]
    runtime = load(tmp_path)
    proposal = runtime.core.propose_rewrite([{"op": "add_node"}])
    runtime.core = runtime.core.rewrite_candidate(proposal)
    measured = teach._presence_measure_update(runtime, row)
    assert measured["status"] == "structural-rewrite"
    assert measured["evaluation_digest"] == sha256_json(runtime.evaluations[row["evaluation_id"]])
    assert "actual_delta_B" not in measured


def test_presence_frozen_online_measurement_uses_exact_endpoints(tmp_path, monkeypatch):
    root = tmp_path / "subject"
    subject(root)
    course(root, phase="C1", n=5)
    def forbidden(*args, **kwargs):
        raise AssertionError("evaluation must not call learning feedback")
    monkeypatch.setattr(SeedRuntime, "feedback", forbidden)
    report = teach.measure_presence_curriculum(root, run_id="closure", output_dir=tmp_path / "measurement")
    assert report["source_unchanged"] and report["training_prior_applies_to_evaluation"] is False
    for endpoint in report["endpoints"].values():
        assert endpoint["initial"]["static"] == endpoint["final"]["static"]
        assert endpoint["initial"]["experience"] != endpoint["final"]["experience"]
        assert len(endpoint["calls"]) == 10
        assert endpoint["emitted_count"] + endpoint["silent_count"] == 5
        assert all(r["prediction_error"] == abs(r["score"] - r["prediction"]) for r in endpoint["rows"])
        assert all(call["projection_digest"] == sha256_json(endpoint["projection"]) for call in endpoint["calls"])


def test_presence_model_declared_bounds_and_invalid_states(tmp_path):
    runtime = subject(tmp_path)
    request = teach.build_presence_auth_request(runtime, run_id="x" * 128, phase="C1",
        max_interactions=256, resource_limit=100)
    model = request["prior"]["base"]
    assert len(model["code"]["program"]) == model["code"]["fuel"] <= 4096
    assert len(model["code"]["inputs"]) <= 1024
    assert len(canonical_bytes(model)) <= 262144
    assert request["quantum"]["opportunities"] == 256
    base = _request(runtime, "schedule")
    for changed in ({"ungraded": [{}, {}]}, {"step": -1}, {"step": 257},
                    {"lesson_id": "foreign"}, {"ungraded": [{"lesson_id": "foreign"}]}):
        answer = _kernel(model, {**base, **changed}, {"events": [], "causal": []})[0][1]
        assert answer["method"] == "invalid_presence_state"


def test_presence_parameter_projection_rejects_equal_length_different_structure(tmp_path):
    runtime = subject(tmp_path)
    before = teach._presence_change_snapshot(runtime)
    after = copy.deepcopy(before)
    after["static"]["node_programs_digest"] = "different"
    assert teach._presence_diff(before, after)["parameters"]["shape_changed"]
    runtime.core.learning_program = [["halt"]]
    after = teach._presence_change_snapshot(runtime)
    assert teach._presence_diff(before, after)["learning_program_changed"]
