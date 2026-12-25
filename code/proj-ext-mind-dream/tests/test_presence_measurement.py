"""Isolated evaluation derives provenance once and resumes committed work."""
import json
import shutil
from types import SimpleNamespace

import pytest

from mind_seed import CharacterOrgan, CoreConfig, GoalSpec, SeedCore, SeedRuntime
from mind_seed.checkpoint import CheckpointStore
from mind_seed.schema import canonical_bytes
from mind_seed import future
from scripts import teach


def subject(root):
    runtime = SeedRuntime.local(SeedCore(CoreConfig(initial_nodes=1, initial_edges=0)),
        CharacterOrgan(), checkpoint_dir=root, budget=10000)
    runtime.set_goal(GoalSpec.feedback(), authority="owner")
    runtime.save_checkpoint()
    teach.run_presence_curriculum(root, phase="C0", max_interactions=1,
        resource_limit=10000, run_id="measure", payloads=[[65]])
    return teach._load_presence_progress(root, "measure")


def load(root):
    runtime = SeedRuntime.local(SeedCore(), CharacterOrgan(), checkpoint_dir=root)
    assert runtime.restore_latest()
    return runtime


def measure(root, output, **kwargs):
    return teach.measure_presence_curriculum(root, run_id="measure", output_dir=output,
        payloads=[[0], [1], [2]], endpoint="after", **kwargs)


def files(root):
    return {p.relative_to(root).as_posix(): p.read_bytes()
            for p in root.rglob("*") if p.is_file()}


def test_exchange_without_future_does_not_materialize_request_or_encode_result(monkeypatch):
    runtime = SimpleNamespace(future=None)
    monkeypatch.setattr(future, "_request", lambda *a, **k: pytest.fail("unused causal request"))
    result = object()
    assert future.exchange(runtime, "observe", lambda: result) is result
    error = ValueError("original failure")
    def fail():
        raise error
    with pytest.raises(ValueError) as caught:
        future.exchange(runtime, "observe", fail)
    assert caught.value is error


def test_evaluator_preserves_source_and_derives_only_future(tmp_path):
    root, output = tmp_path / "source", tmp_path / "evaluation"
    subject(root)
    original = files(root)
    report = measure(root, output)
    assert files(root) == original
    runtime = load(output / "after")
    endpoint = report["endpoints"]["after"]
    manifest = json.loads((output / "after" / "measurement_manifest.json").read_text())
    source = teach._presence_read_artifact(runtime, manifest["source_state"])
    derived = teach._presence_read_artifact(runtime, manifest["derived_state"])
    assert "future" in source and "future" not in derived
    assert {key: value for key, value in source.items()
            if key not in ("future", "growth_trial")} == derived
    assert source["growth_trial"] is not None and "growth_trial" not in derived
    assert manifest["allowed_state_difference"] == ["future", "growth_trial"]
    assert teach._presence_read_artifact(runtime, manifest["source_future"]) == source["future"]
    assert runtime.future is None and runtime.growth_trial is None
    assert endpoint["initial"]["static"] == endpoint["final"]["static"]
    assert endpoint["initial"]["experience"] != endpoint["final"]["experience"]
    assert len(endpoint["rows"]) == 3
    assert all(row["prediction_source"] == "runtime.last_predictions" for row in endpoint["rows"])


@pytest.mark.parametrize("boundary", ["before_receive", "after_receive", "after_tick", "pending_result", "before_report"])
def test_evaluation_resume_never_repeats_committed_input_or_action(tmp_path, monkeypatch, boundary):
    root, output = tmp_path / "source", tmp_path / "evaluation"
    subject(root)
    method = ("_finish_effect" if boundary == "pending_result" else
              "tick" if boundary == "after_tick" else "receive")
    original = getattr(SeedRuntime, method)
    save = teach._save_teacher_progress
    fired = False
    def interrupted(self, *args, **kwargs):
        nonlocal fired
        if fired:
            return original(self, *args, **kwargs)
        fired = True
        if boundary not in ("before_receive", "pending_result"):
            original(self, *args, **kwargs)
        raise KeyboardInterrupt(boundary)
    def interrupted_report(data, path):
        if path.name == "measurement.json":
            raise KeyboardInterrupt(boundary)
        return save(data, path)
    if boundary == "before_report":
        monkeypatch.setattr(teach, "_save_teacher_progress", interrupted_report)
    else:
        monkeypatch.setattr(SeedRuntime, method, interrupted)
    with pytest.raises(KeyboardInterrupt):
        measure(root, output)
    monkeypatch.setattr(SeedRuntime, method, original)
    monkeypatch.setattr(teach, "_save_teacher_progress", save)
    report = measure(root, output)
    runtime = load(output / "after")
    events = [event for event in runtime.core.all_events()
        if event["type"] == "input.accepted"
        and str(event["payload"].get("lesson_id", "")).startswith("measure.measure.after.")]
    assert len(events) == 3
    assert len(report["endpoints"]["after"]["rows"]) == 3
    assert runtime.core.step_index == 4
    before = files(output)
    assert measure(root, output) == report
    assert files(output) == before


def test_evaluation_resume_rejects_changed_source_manifest_before_writing(tmp_path, monkeypatch):
    root, output = tmp_path / "source", tmp_path / "evaluation"
    subject(root)
    measure(root, output)
    before = files(output)
    actual = teach._presence_source_manifest()
    monkeypatch.setattr(teach, "_presence_source_manifest", lambda: [*actual,
        {"path": "changed.py", "sha256": "0" * 64}])
    with pytest.raises(RuntimeError, match="evaluation.*source|measurement.*contract"):
        measure(root, output)
    assert files(output) == before


def test_evaluation_binds_historical_training_source_separately(tmp_path, monkeypatch):
    root, output = tmp_path / "source", tmp_path / "evaluation"
    source_manifest = teach._presence_source_manifest
    historical = source_manifest()
    historical[0] = {**historical[0], "sha256": "1" * 64}
    monkeypatch.setattr(teach, "_presence_source_manifest", lambda: historical)
    progress = subject(root)
    monkeypatch.setattr(teach, "_presence_source_manifest", source_manifest)
    report = measure(root, output)
    assert report["training_source_digest"] == progress["contract"]["course_source_digest"]
    assert report["training_source_digest"] != report["evaluation_source_digest"]
    assert teach._load_presence_progress(root, "measure")["contract"] == progress["contract"]


def test_legacy_continuation_keeps_prefix_and_ticks_already_received_input(tmp_path, monkeypatch):
    root, legacy, output = tmp_path / "source", tmp_path / "legacy", tmp_path / "evaluation"
    progress = subject(root)
    state = json.loads((root / "artifacts" / progress["training_end"]["name"]).read_bytes())
    store = CheckpointStore(legacy)
    shutil.copytree(root / "artifacts", legacy / "artifacts", dirs_exist_ok=True)
    store.save(state, state["sequence"])
    runtime = load(legacy)
    runtime.receive(payload=[0], lesson_id="measure.measure.after.0", authority="owner")
    outcome = runtime.tick(learn=False)
    runtime.receive(payload=[1], lesson_id="measure.measure.after.1", authority="owner")
    receipt = {"run_id": "measure", "contract_digest": progress["contract_digest"],
        "training_end": progress["training_end"], "ascending256": {
            "state_sha256": runtime.state_digest(), "completed_actions": 1, "planned_actions": 3,
            "rows": [{"index": 0, "payload": [0], "command_id": outcome["command_id"],
                "action": outcome["actions"]["write.present"],
                "score": -outcome["actions"]["write.present"],
                "prediction_recomputed_from_frozen_parameters_and_saved_context":
                    outcome["predictions"][runtime.goal.result_channel]}]}}
    receipt_path = tmp_path / "failure.json"
    receipt_path.write_bytes(canonical_bytes(receipt))
    before = files(legacy)
    received = []
    original = SeedRuntime.receive
    def capture(self, **kwargs):
        received.append(kwargs["payload"])
        return original(self, **kwargs)
    monkeypatch.setattr(SeedRuntime, "receive", capture)
    report = measure(root, output, continue_from={"checkpoint_dir": legacy, "receipt": receipt_path})
    assert received == [[2]]
    assert files(legacy) == before
    rows = report["endpoints"]["after"]["rows"]
    assert rows[0]["command_id"] == outcome["command_id"]
    assert rows[0]["prediction_source"] == "legacy.receipt.recomputed"
    assert rows[1]["prediction_source"] == "runtime.last_predictions"
    assert load(output / "after").core.step_index == 4


@pytest.mark.parametrize("field,value", [("decision", {}), ("contract", {}),
    ("rewrite_due", {}), ("pending_effect", {}), ("halted", "stopped")])
def test_derivation_refuses_active_selection_search_or_pending_state(tmp_path, field, value):
    root = tmp_path / "source"
    progress = subject(root)
    state = json.loads((root / "artifacts" / progress["training_end"]["name"]).read_bytes())
    state[field] = value
    with pytest.raises(RuntimeError, match="evaluation derivation"):
        teach._presence_measurement_derivation(state)
