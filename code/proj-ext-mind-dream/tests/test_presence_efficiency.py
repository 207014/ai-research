"""Presence storage and prefix checks preserve evidence without replaying it."""

import base64
import copy
import hashlib
import json
import zlib
from pathlib import Path

import pytest

from mind_seed import CharacterOrgan, CoreConfig, GoalSpec, SeedCore, SeedRuntime
from mind_seed.checkpoint import CheckpointError, CheckpointStore
from mind_seed.schema import canonical_bytes, sha256_json, thaw_json
from scripts import teach


def _logical_progress(run_id="compact", count=3):
    rows = [{"index": i, "lesson_id": f"presence.{run_id}.C0.{i}",
             "saved_context": {"states": [i / 10], "observations": {"read.present": 1.0}},
             "probe": {"before": {"parameters": [j / 100 for j in range(2000)]}},
             "measurement": {"after": {"parameters": [j / 50 for j in range(2000)]}}}
            for i in range(count)]
    progress = {"schema": 1, "run_id": run_id, "phase": "C0", "status": "completed",
                "contract": {"source_manifest": [{"path": "historical.py", "sha256": "1" * 64}]},
                "contract_digest": "2" * 64, "before": {"parameters": [0.0] * 2000},
                "next_index": count, "rows": rows, "current": None}
    progress["result"] = {**copy.deepcopy(progress), "after": {"parameters": [1.0] * 2000}}
    return progress


def _subject(root):
    runtime = SeedRuntime.local(SeedCore(CoreConfig(initial_nodes=1, initial_edges=0)),
                               CharacterOrgan(), checkpoint_dir=root, budget=10000)
    runtime.set_goal(GoalSpec.feedback(), authority="owner")
    runtime.save_checkpoint()
    return runtime


def _restored(root):
    runtime = SeedRuntime.local(SeedCore(), CharacterOrgan(), checkpoint_dir=root)
    assert runtime.restore_latest()
    return runtime


def _course(root, count=3):
    return teach.run_presence_curriculum(root, phase="C0", max_interactions=count,
                                        resource_limit=10000, run_id="compact")


def test_presence_compact_storage_roundtrip_and_no_repeated_artifact_io(tmp_path, monkeypatch):
    original = _logical_progress()
    progress = teach._PresenceProgress(copy.deepcopy(original))
    teach._save_presence_progress(progress, tmp_path)
    path = tmp_path / "presence_curriculum_progress.json"
    head = json.loads(path.read_bytes())
    assert head["schema"] == 2
    assert len(head["runs"]["compact"]["rows"]) == len(original["rows"])
    assert all(set(ref) == {"name", "sha256", "bytes"} for ref in head["runs"]["compact"]["rows"])
    assert path.stat().st_size < len(canonical_bytes(original)) // 10
    loaded = teach._load_presence_progress(tmp_path, "compact")
    assert loaded == original
    loaded["rows"][0]["probe"]["before"]["parameters"][0] = 123
    assert loaded["result"]["rows"][0]["probe"]["before"]["parameters"][0] == 0
    assert len(list((tmp_path / "artifacts").glob("presence_probe_*"))) == 1
    assert len(list((tmp_path / "artifacts").glob("presence_measurement_*"))) == 1

    reads, writes = [], []
    original_read, original_write = Path.read_bytes, CheckpointStore.write_artifact

    def read(path):
        if path.parent.name == "artifacts":
            reads.append(path.name)
        return original_read(path)

    def write(store, name, payload):
        writes.append(name)
        return original_write(store, name, payload)

    monkeypatch.setattr(Path, "read_bytes", read)
    monkeypatch.setattr(CheckpointStore, "write_artifact", write)
    teach._save_presence_progress(progress, tmp_path)
    teach._save_presence_progress(progress, tmp_path)
    assert reads == writes == []


def test_presence_legacy_migration_preserves_original_bytes_and_other_runs(tmp_path):
    first, second = _logical_progress("first"), _logical_progress("second", 1)
    ledger = {"schema": 1, "runs": {"first": first, "second": second}, "active_run_id": "second"}
    raw = json.dumps(ledger, ensure_ascii=False, indent=2).encode("utf-8") + b"\n"
    path = tmp_path / "presence_curriculum_progress.json"
    path.write_bytes(raw)
    before_files = sorted(p.name for p in tmp_path.iterdir())
    assert teach._load_presence_progress(tmp_path, "first") == first
    assert sorted(p.name for p in tmp_path.iterdir()) == before_files
    assert path.read_bytes() == raw
    teach._save_presence_progress(teach._PresenceProgress(copy.deepcopy(second)), tmp_path)
    head = json.loads(path.read_bytes())
    archived = head["legacy_ledger"]
    assert archived["sha256"] == hashlib.sha256(raw).hexdigest()
    assert (tmp_path / "artifacts" / archived["name"]).read_bytes() == raw
    assert teach._load_presence_progress(tmp_path, "first") == first
    assert teach._load_presence_progress(tmp_path, "second") == second


def test_presence_interrupted_head_write_keeps_previous_readable_progress(tmp_path, monkeypatch):
    progress = teach._PresenceProgress(_logical_progress())
    teach._save_presence_progress(progress, tmp_path)
    path = tmp_path / "presence_curriculum_progress.json"
    original = path.read_bytes()
    expected = teach._load_presence_progress(tmp_path, "compact")
    progress["current"] = {"index": 3, "stage": "receive"}

    def stop(*args, **kwargs):
        raise OSError("head replace interrupted")

    monkeypatch.setattr(teach, "_save_teacher_progress", stop)
    with pytest.raises(OSError, match="head replace interrupted"):
        teach._save_presence_progress(progress, tmp_path)
    assert path.read_bytes() == original
    assert teach._load_presence_progress(tmp_path, "compact") == expected


def test_presence_loader_rejects_corrupt_referenced_row(tmp_path):
    teach._save_presence_progress(_logical_progress(), tmp_path)
    head = json.loads((tmp_path / "presence_curriculum_progress.json").read_bytes())
    reference = head["runs"]["compact"]["rows"][0]
    (tmp_path / "artifacts" / reference["name"]).write_bytes(b"{}")
    with pytest.raises(CheckpointError, match="digest mismatch"):
        teach._load_presence_progress(tmp_path, "compact")


def test_presence_projection_uses_owned_views_without_whole_state_copies(tmp_path, monkeypatch):
    runtime = _subject(tmp_path)
    state = runtime.state_dict()
    before_projection = teach._presence_projection(runtime)
    before_snapshot = teach._presence_change_snapshot(runtime)
    assert before_projection["config_digest"] == sha256_json(state["core"]["config"])
    assert "encoding_capacity" not in state["core"]["config"]
    assert before_snapshot["organ"]["digest"] == sha256_json(state["organ"])

    def forbidden(*args, **kwargs):
        raise AssertionError("whole state copied for a small projection")

    monkeypatch.setattr(SeedCore, "state_dict", forbidden)
    monkeypatch.setattr(SeedRuntime, "state_dict", forbidden)
    monkeypatch.setattr(SeedCore, "all_events", forbidden)
    assert teach._presence_projection(runtime) == before_projection
    assert teach._presence_change_snapshot(runtime) == before_snapshot


def test_presence_training_checks_new_rows_and_reads_old_artifacts_only_at_boundary(tmp_path, monkeypatch):
    _subject(tmp_path)
    validations, reads = [], []
    validate, read = teach._validate_presence_progress, teach._presence_read_artifact

    def counted(runtime, progress, *, prefix=None):
        first = len(prefix["rows"]) if prefix else 0
        validations.append((bool(prefix), progress["next_index"], first))
        return validate(runtime, progress, prefix=prefix)

    def artifact(runtime, reference):
        reads.append(reference["name"])
        return read(runtime, reference)

    monkeypatch.setattr(teach, "_validate_presence_progress", counted)
    monkeypatch.setattr(teach, "_presence_read_artifact", artifact)
    result = _course(tmp_path)
    assert result["status"] == "completed"
    assert [(count, first) for incremental, count, first in validations if not incremental] == [(0, 0), (3, 0)]
    assert all(count - first <= 1 for incremental, count, first in validations if incremental)
    assert sum(name.startswith("presence_probe_") for name in reads) == 3
    assert sum(name.startswith("presence_measurement_") for name in reads) == 3
    assert len({row["command_id"] for row in result["rows"]}) == 3
    # Persist the exact endpoint, including structural trials; gradient-only
    # coordinates have their own pure-feedback tests.
    assert teach._load_presence_progress(tmp_path, "compact")["rows"] == result["rows"]


def test_presence_incremental_prefix_binds_content_and_survives_archive_packing(tmp_path):
    _subject(tmp_path)
    _course(tmp_path, 1)
    runtime = _restored(tmp_path)
    progress = teach._load_presence_progress(tmp_path, "compact")
    prefix = {}
    teach._validate_presence_progress(runtime, progress, prefix=prefix)
    events = runtime.core.all_events()
    runtime.core.event_archive = base64.b64encode(zlib.compress(canonical_bytes(events))).decode("ascii")
    runtime.core.events = []
    assert teach._validate_presence_progress(runtime, progress, prefix=prefix) is None
    damaged = copy.deepcopy(events)
    next(e for e in damaged if e["type"] == "growth")["payload"]["cost"] = "0"
    runtime.core.event_archive = base64.b64encode(zlib.compress(canonical_bytes(damaged))).decode("ascii")
    with pytest.raises(RuntimeError, match="historical prefix changed"):
        teach._validate_presence_progress(runtime, progress, prefix=prefix)
    runtime.core.event_archive = base64.b64encode(zlib.compress(canonical_bytes(events))).decode("ascii")

    saved = progress["rows"][0]["actual_action"]
    progress["rows"][0]["actual_action"] = -saved
    with pytest.raises(RuntimeError, match="historical prefix changed"):
        teach._validate_presence_progress(runtime, progress, prefix=prefix)
    progress["rows"][0]["actual_action"] = saved

    command = progress["rows"][0]["command_id"]
    original_records = runtime.records
    runtime.records = thaw_json(original_records)
    runtime.records[command]["context_digest"] = "0" * 64
    with pytest.raises(RuntimeError, match="settled receipt changed"):
        teach._validate_presence_progress(runtime, progress, prefix=prefix)
    runtime.records = original_records

    evaluation = progress["rows"][0]["evaluation_id"]
    original_evaluations = runtime.evaluations
    runtime.evaluations = thaw_json(original_evaluations)
    runtime.evaluations[evaluation]["value"] *= -1
    with pytest.raises(RuntimeError, match="settled receipt changed"):
        teach._validate_presence_progress(runtime, progress, prefix=prefix)
    runtime.evaluations = original_evaluations

    next(e for e in events if e["type"] == "input.accepted")["payload"]["payload"] = [66]
    runtime.core.event_archive = base64.b64encode(zlib.compress(canonical_bytes(events))).decode("ascii")
    with pytest.raises(RuntimeError, match="historical prefix changed"):
        teach._validate_presence_progress(runtime, progress, prefix=prefix)
