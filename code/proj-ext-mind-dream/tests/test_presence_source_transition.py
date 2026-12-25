"""Explicit source repair continuation keeps one course and its settled work."""
import json
import importlib.util
from pathlib import Path

import pytest

from mind_seed import CharacterOrgan, CoreConfig, GoalSpec, SeedCore, SeedRuntime
from mind_seed.checkpoint import CheckpointStore
from mind_seed.schema import sha256_json
from scripts import teach


def interrupted_course(tmp_path, monkeypatch):
    runtime = SeedRuntime.local(SeedCore(CoreConfig(initial_nodes=1, initial_edges=0)),
                               CharacterOrgan(), checkpoint_dir=tmp_path, budget=10000)
    runtime.set_goal(GoalSpec.feedback(), authority="owner")
    runtime.save_checkpoint()
    save = teach._save_presence_progress

    def stop(progress, root):
        save(progress, root)
        if progress["next_index"] == 1:
            raise KeyboardInterrupt("settled first lesson")

    monkeypatch.setattr(teach, "_save_presence_progress", stop)
    args = dict(phase="C0", max_interactions=2, resource_limit=10000,
                run_id="repair", grant=0)
    with pytest.raises(KeyboardInterrupt, match="settled first"):
        teach.run_presence_curriculum(tmp_path, **args)
    monkeypatch.setattr(teach, "_save_presence_progress", save)
    progress = teach._load_presence_progress(tmp_path, "repair")
    manifest = teach._presence_source_manifest()
    manifest[0]["sha256"] = "1" * 64
    monkeypatch.setattr(teach, "_presence_source_manifest", lambda: manifest)
    return args, progress


def test_explicit_source_transition_resumes_same_course_without_replay(tmp_path, monkeypatch):
    args, before = interrupted_course(tmp_path, monkeypatch)
    with pytest.raises(RuntimeError, match="course contract does not match"):
        teach.run_presence_curriculum(tmp_path, **args)
    transition = teach.build_presence_source_transition(tmp_path, "repair",
        reason="Repair confirmed persistence fault", authorization="Owner authorized repair and continuation")
    result = teach.run_presence_curriculum(tmp_path, **args, source_transition=transition)
    after = teach._load_presence_progress(tmp_path, "repair")
    state, _ = CheckpointStore(tmp_path).latest()
    assert result["next_index"] == 2
    assert after["contract"] == before["contract"]
    assert after["auth_receipt"] == before["auth_receipt"]
    assert after["starting_budget"] == before["starting_budget"]
    assert after["rows"][0] == before["rows"][0]
    assert len(state["evaluations"]) == 2
    assert state["core"]["step_index"] == before["contract"]["start_step"] + 2
    durable = sha256_json(state)
    assert teach.run_presence_curriculum(tmp_path, **args) == result
    assert sha256_json(CheckpointStore(tmp_path).latest()[0]) == durable
    chain = json.loads((tmp_path / "presence_source_transitions.json").read_bytes())
    assert len(chain["runs"]["repair"]) == 1


def test_source_transition_rejects_wrong_boundary_without_saving(tmp_path, monkeypatch):
    args, _ = interrupted_course(tmp_path, monkeypatch)
    transition = teach.build_presence_source_transition(tmp_path, "repair",
        reason="Repair confirmed persistence fault", authorization="Owner authorized continuation")
    transition["boundary"]["state_digest"] = "0" * 64
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()}
    with pytest.raises(RuntimeError, match="source transition boundary"):
        teach.run_presence_curriculum(tmp_path, **args, source_transition=transition)
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()} == before


def test_resume_wrapper_preserves_original_request_failure_and_results(tmp_path, monkeypatch):
    subject = tmp_path / "subject"
    subject.mkdir()
    args, _ = interrupted_course(subject, monkeypatch)
    transition = teach.build_presence_source_transition(subject, "repair",
        reason="Repair fault", authorization="Owner authorized continuation")
    batch = tmp_path / "batch"
    batch.mkdir()
    request = {"batch_id": "original-batch", "subject": str(subject), "plans": [args],
               "before": {"step": 0}, "total_interactions": 2, "total_resource_limit": "10000"}
    (batch / "request.json").write_text(json.dumps(request), encoding="utf-8")
    (batch / "failure.json").write_text('{"status":"failed"}', encoding="utf-8")
    (batch / "run_training.py").write_text("original source", encoding="utf-8")
    originals = {p.name: p.read_bytes() for p in batch.iterdir()}
    path = Path(teach.PROJECT) / "work/presence_learning/presence-c1-batch-002/resume_training.py"
    spec = importlib.util.spec_from_file_location("presence_resume", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    report = module.resume_batch(batch, source_transition=transition)
    assert report["completed"] == 2
    assert report["before"] == request["before"]
    assert {name: (batch / name).read_bytes() for name in originals} == originals
    first_attempt = next((batch / "resume_attempts").iterdir())
    first_result = (first_attempt / "result.json").read_bytes()
    assert module.resume_batch(batch)["completed"] == 2
    assert (first_attempt / "result.json").read_bytes() == first_result
