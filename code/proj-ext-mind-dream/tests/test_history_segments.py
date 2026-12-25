"""BUILD_H H1 / SPEC §26: history packs into content-addressed, append-only
segments; the hot Core keeps only an O(1) descriptor."""

import base64
import json
import zlib

import pytest

import mind_seed.core as core_module
import mind_seed.runtime as runtime_module
from mind_seed import BirthSpec, CoreConfig, GoalSpec, SeedCore, SeedRuntime, ToySignalOrgan
from mind_seed.checkpoint import CheckpointError, CheckpointStore
from mind_seed.history import EMPTY_SEGMENTS, HistoryStore, segment_name
from mind_seed.schema import Event, canonical_bytes, sha256_bytes


def lived(capacity, steps):
    core = SeedCore(CoreConfig(initial_nodes=2, initial_edges=1, exploration=0,
                               event_capacity=capacity))
    for index in range(steps):
        SeedRuntime._event_space(core, 1)
        core.integrate_event(Event(index, "test", "obs", {"i": index}, "test"))
    return core


def born(path, capacity=8, *, goal=True):
    config = CoreConfig(initial_nodes=2, initial_edges=1, exploration=0, event_capacity=capacity)
    organ = ToySignalOrgan(drift=0, action_gain=0)
    runtime = SeedRuntime(SeedCore(config), organ, budget=1000, checkpoint_dir=path,
                          birth=BirthSpec.local(organ.describe(), config, budget=1000))
    if goal:
        runtime.set_goal(GoalSpec.feedback(), authority="owner")
    return runtime


def restored(path):
    return born(path, goal=False)


def live(runtime, rounds):
    for index in range(rounds):
        record = runtime.tick()
        runtime.feedback(f"e{index}", command_id=record["command_id"], value=0.5, authority="owner")


def fresh_store(monkeypatch, root):
    """A new process: nothing resident, only the durable root."""
    store = HistoryStore()
    store.register_durable(root)
    monkeypatch.setattr(core_module, "DEFAULT_HISTORY_STORE", store)
    monkeypatch.setattr(runtime_module, "DEFAULT_HISTORY_STORE", store)
    return store


def test_packed_history_is_semantically_identical_to_unpacked():
    packed, flat = lived(8, 61), lived(4096, 61)
    assert packed.event_segments["segments"] == 7 and len(packed.events) == 5
    assert flat.event_segments == EMPTY_SEGMENTS
    assert packed.history_length() == flat.history_length() == 61
    assert packed.all_events() == flat.all_events()
    assert list(packed.iter_history_reversed()) == list(reversed(flat._history_view()))
    assert canonical_bytes(packed._history_view()) == canonical_bytes(flat._history_view())
    restored = SeedCore.from_state_dict(json.loads(canonical_bytes(packed._state_view())))
    assert restored.state_digest() == packed.state_digest()
    assert restored.all_events() == flat.all_events()


def test_pack_cost_is_one_segment_and_never_reads_older_segments(monkeypatch):
    core = lived(8, 8 * 40)
    resolved = []
    original = core_module.DEFAULT_HISTORY_STORE.resolve
    monkeypatch.setattr(core_module.DEFAULT_HISTORY_STORE, "resolve",
                        lambda cid: resolved.append(cid) or original(cid))
    head_before = core.event_segments["head"]
    SeedRuntime._event_space(core, 1)
    head = core.event_segments["head"]
    assert head != head_before and core.event_segments["segments"] == 40
    assert set(resolved) <= {head, head_before}
    segments = [original(head)]
    while segments[-1]["prev"] is not None:
        segments.append(original(segments[-1]["prev"]))
    assert [len(segment["items"]) for segment in segments] == [8] * 40


def test_restore_rejects_tampered_or_missing_segments_and_invalid_predecessor(tmp_path, monkeypatch):
    runtime = born(tmp_path)
    live(runtime, 6)
    head = runtime.core.event_segments["head"]
    assert head is not None
    store = fresh_store(monkeypatch, runtime.checkpoints)
    back = restored(tmp_path)
    assert back.restore_latest() is True
    assert back.core.all_events() == runtime.core.all_events()
    path = runtime.checkpoints.artifacts / segment_name(head)
    original = path.read_bytes()
    path.write_bytes(original.replace(b'"seq":', b'"seq": ', 1))
    fresh_store(monkeypatch, runtime.checkpoints)
    with pytest.raises(CheckpointError, match="digest mismatch"):
        restored(tmp_path).restore_latest()
    path.unlink()
    fresh_store(monkeypatch, runtime.checkpoints)
    with pytest.raises(CheckpointError, match="unavailable"):
        restored(tmp_path).restore_latest()
    path.write_bytes(original)
    # Scheme A: a sha-consistent but semantically invalid segment is rejected on
    # its first decode, before any of its content is used.
    other = tmp_path / "other"
    root = CheckpointStore(other)
    bad = {"schema": 1, "kind": "events", "prev": None, "seq": 0, "count_before": 0,
           "bytes_before": 0, "items": [Event(5, "t", "o", {}, "t").state_dict(),
                                        Event(1, "t", "o", {}, "t").state_dict()]}
    bad_bytes = canonical_bytes(bad)
    bad_cid = sha256_bytes(bad_bytes)
    root.write_artifact(segment_name(bad_cid), bad_bytes)
    store = fresh_store(monkeypatch, root)
    with pytest.raises(ValueError, match="archived event order"):
        store.resolve(bad_cid)
    assert store.decodes == 1


def test_schema3_history_needs_explicit_migration_and_keeps_experience(tmp_path, monkeypatch):
    runtime = born(tmp_path / "live")
    live(runtime, 6)
    expected = runtime.core.all_events()
    state = json.loads(canonical_bytes(runtime._state_view()))
    # Rebuild the schema-3 representation: one packed archive per Core.
    for container, key in SeedRuntime._core_paths(state):
        core = container[key]
        archived = runtime_module.DEFAULT_HISTORY_STORE.events(core["event_segments"]["head"])
        packed = zlib.compress(canonical_bytes([dict(event) for event in archived]))
        core.pop("event_segments")
        core.update(schema=1, event_archive=base64.b64encode(packed).decode("ascii"))
    state["schema"] = 3
    legacy = tmp_path / "legacy"
    CheckpointStore(legacy).save(state, state["sequence"])
    fresh_store(monkeypatch, CheckpointStore(legacy))
    with pytest.raises(CheckpointError, match="explicit history migration"):
        restored(legacy).restore_latest()
    migrated = restored(legacy)
    assert migrated.restore_latest(migrate_history=True, authority="owner") is True
    history = migrated.core.all_events()
    assert history[:-1] == expected
    receipt = history[-1]
    assert receipt["type"] == "history.migrate"
    assert receipt["payload"]["before"] == receipt["payload"]["after"]
    assert receipt["payload"]["from_schema"] == 3 and receipt["payload"]["to_schema"] == 4
    assert migrated.checkpoints.latest()[0]["schema"] == 4
    again = restored(legacy)
    assert again.restore_latest() is True
    assert again.core.all_events() == history
