import ast
import hashlib
import json
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from multimodal_growth_registry import (
    MODALITIES,
    MultimodalGrowthRegistry,
    PersistenceError,
    SequenceError,
    SubjectMismatchError,
)
from unified_experience_event import UnifiedExperienceEvent, UnifiedExperienceEventError


ROOT = Path(__file__).resolve().parent


def make_event(subject="s1", modality="text", sequence=1, stream="stream-1", **kwargs):
    return UnifiedExperienceEvent(
        source=kwargs.pop("source", "input-device"), modality=modality,
        stream_id=stream, sequence=sequence, subject_id=subject,
        subject_revision=kwargs.pop("subject_revision", 0),
        episode_id=kwargs.pop("episode_id", "episode-1"),
        parent_event_ids=kwargs.pop("parent_event_ids", ()),
        payload_ref=kwargs.pop("payload_ref", None),
        payload_summary=kwargs.pop("payload_summary", {"kind": modality, "n": sequence}),
        learning_enabled=kwargs.pop("learning_enabled", modality == "text"),
        scope=kwargs.pop("scope", "subject"), **kwargs,
    )


def test_frozen_event_has_stable_hash_and_scope_parent_bridge():
    event = make_event(parent_event_ids=("parent-a",), payload_ref="blob://1", scope="episode")
    same = make_event(parent_event_ids=("parent-a",), payload_ref="blob://1", scope="episode")
    assert event.event_id == same.event_id
    assert event.content_hash == hashlib.sha256(
        json.dumps({"payload_ref": "blob://1", "payload_summary": {"kind": "text", "n": 1}},
                   sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
    assert event.to_subject_event()["metadata"]["scope"] == "episode"
    assert event.to_subject_event()["metadata"]["parent_event_ids"] == ["parent-a"]
    with pytest.raises(FrozenInstanceError):
        event.sequence = 2


def test_event_rejects_large_payload_and_non_json_values():
    with pytest.raises(UnifiedExperienceEventError):
        make_event(payload_summary=list(range(33)))
    with pytest.raises(UnifiedExperienceEventError):
        make_event(payload_summary={"bad": object()})


def test_all_modalities_register_but_only_text_updates_active_ledger():
    learned = []
    registry = MultimodalGrowthRegistry("s1", text_learner=learned.append)
    assert registry.modalities == MODALITIES
    assert registry.learning_enabled == {name: name == "text" for name in MODALITIES}
    for index, modality in enumerate(MODALITIES, 1):
        result = registry.submit(make_event(modality=modality, sequence=1))
        assert result.status == ("active" if modality == "text" else "disabled_audit")
    assert [event.modality for event in registry.active_events] == ["text"]
    assert [event.modality for event in registry.disabled_events] == [name for name in MODALITIES if name != "text"]
    assert [event.modality for event in learned] == ["text"]
    assert registry.cursors == {name: 1 for name in MODALITIES}


def test_disabled_event_never_calls_graph_ssm_or_memory():
    class Forbidden:
        subject_id = "s1"

        def __getattr__(self, name):
            raise AssertionError(f"disabled path touched {name}")

    registry = MultimodalGrowthRegistry("s1", graph=Forbidden(), ssm=Forbidden(), memory=Forbidden())
    registry.submit(make_event(modality="audio", sequence=1))
    assert registry.active_count == 0
    assert registry.disabled_count == 1


def test_sequence_gap_reverse_and_duplicate_are_strict_and_idempotent():
    registry = MultimodalGrowthRegistry("s1")
    first = make_event(sequence=1)
    assert registry.submit(first).status == "active"
    assert registry.submit(first).status == "duplicate"
    assert registry.revision == 1
    with pytest.raises(SequenceError, match="gap"):
        registry.submit(make_event(sequence=3))
    with pytest.raises(SequenceError, match="out-of-order"):
        registry.submit(make_event(sequence=1, payload_summary={"different": True}))
    with pytest.raises(SubjectMismatchError):
        registry.submit(make_event(subject="s2", sequence=1))
    with pytest.raises(SequenceError, match="stream"):
        registry.submit(make_event(sequence=2, stream="other"))


def test_event_cannot_toggle_registry_learning():
    registry = MultimodalGrowthRegistry("s1")
    registry.submit(make_event(modality="audio", sequence=1, learning_enabled=True))
    assert registry.disabled_count == 1
    registry.toggle_learning("audio", True)
    registry.submit(make_event(modality="audio", sequence=2, learning_enabled=False))
    assert registry.active_count == 1
    assert registry.learning_enabled["audio"] is True


def test_snapshot_hash_save_restore_and_corruption_without_mutating_original(tmp_path):
    registry = MultimodalGrowthRegistry("s1")
    registry.submit(make_event(sequence=1))
    registry.submit(make_event(modality="audio", sequence=1))
    before = registry.snapshot()
    path = tmp_path / "registry.json"
    registry.save(path)
    restored = MultimodalGrowthRegistry.restore(path)
    assert restored.snapshot() == before
    corrupted = json.loads(path.read_text(encoding="utf-8"))
    corrupted["cursors"]["text"] = 99
    path.write_text(json.dumps(corrupted), encoding="utf-8")
    with pytest.raises(PersistenceError):
        MultimodalGrowthRegistry.restore(path)
    assert registry.snapshot() == before


def test_two_subjects_are_isolated_and_snapshot_contains_required_metadata():
    one = MultimodalGrowthRegistry("one")
    two = MultimodalGrowthRegistry("two")
    one.submit(make_event(subject="one", sequence=1))
    assert two.active_count == 0
    snapshot = one.snapshot()
    assert snapshot["subject_id"] == "one"
    assert set(snapshot["cursors"]) == set(MODALITIES)
    assert "event_hashes" in snapshot and "learning_enabled" in snapshot
    assert snapshot["active_count"] == 1 and snapshot["disabled_count"] == 0


def test_forbidden_modules_are_not_imported():
    forbidden = {"conversation_handler", "knowledge_retriever", "language_engine", "tts", "visual", "audio", "lm"}
    for filename in ("unified_experience_event.py", "multimodal_growth_registry.py"):
        tree = ast.parse((ROOT / filename).read_text(encoding="utf-8"))
        imports = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.append(node.module)
        assert not any(any(part == banned or part.startswith(banned + ".")
                           for banned in forbidden for part in name.split(".")) for name in imports)
