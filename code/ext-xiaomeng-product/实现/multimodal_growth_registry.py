"""Subject-owned registry for one unified multimodal event stream.

Only text is enabled by default.  Other modalities are registered on day one but
remain audit-only until an explicit subject-controlled toggle enables them.  This
module intentionally has no imports from model, retriever, dialogue, TTS, visual,
audio, or language-engine modules.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import tempfile
import threading
from typing import Any, Callable, Mapping

from unified_experience_event import UnifiedExperienceEvent, UnifiedExperienceEventError

MODALITIES = ("text", "audio", "visual", "spatial", "action", "outcome", "voice_output")
DEFAULT_LEARNING_ENABLED = {name: name == "text" for name in MODALITIES}


class MultimodalRegistryError(ValueError):
    """Base error for registry contract violations."""


class SubjectMismatchError(MultimodalRegistryError):
    pass


class SequenceError(MultimodalRegistryError):
    pass


class PersistenceError(MultimodalRegistryError):
    pass


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    return value


def _canonical(value: Any) -> bytes:
    return json.dumps(_plain(value), ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def _validate_map(value: Mapping[str, Any]) -> dict[str, bool]:
    if not isinstance(value, Mapping):
        raise PersistenceError("learning_enabled must be a mapping")
    if set(value) != set(MODALITIES):
        raise PersistenceError("learning_enabled must contain exactly all modalities")
    if any(type(flag) is not bool for flag in value.values()):
        raise PersistenceError("learning_enabled values must be bool")
    return {name: value[name] for name in MODALITIES}


@dataclass(frozen=True)
class Submission:
    event_id: str
    modality: str
    status: str
    sequence: int


class MultimodalGrowthRegistry:
    """One subject's modality registry and contiguous event ledger.

    ``text_learner`` is an explicit future integration hook.  It is invoked only
    after a text event passes validation and only while the subject's text switch
    is enabled.  The registry itself never imports or discovers learning engines.
    """

    def __init__(self, subject_id: str, *, graph: Any = None, ssm: Any = None,
                 memory: Any = None, text_learner: Callable[[UnifiedExperienceEvent], Any] | None = None,
                 text_graph_updater: Callable[[UnifiedExperienceEvent], Any] | None = None,
                 text_ssm_updater: Callable[[UnifiedExperienceEvent], Any] | None = None,
                 text_memory_updater: Callable[[UnifiedExperienceEvent], Any] | None = None,
                 learning_enabled: Mapping[str, bool] | None = None) -> None:
        if not isinstance(subject_id, str) or not subject_id.strip():
            raise MultimodalRegistryError("subject_id must be a non-empty string")
        if graph is not None:
            graph_subject = getattr(graph, "subject_id", subject_id)
            if graph_subject != subject_id:
                raise SubjectMismatchError("graph subject_id does not match registry subject")
        self.subject_id = subject_id
        self.graph = graph
        self.ssm = ssm
        self.memory = memory
        self.text_learner = text_learner
        self.text_graph_updater = text_graph_updater
        self.text_ssm_updater = text_ssm_updater
        self.text_memory_updater = text_memory_updater
        self._learning_enabled = _validate_map(
            DEFAULT_LEARNING_ENABLED if learning_enabled is None else learning_enabled)
        self._cursors = {name: 0 for name in MODALITIES}
        self._event_hashes: dict[str, str] = {}
        self._events: dict[str, UnifiedExperienceEvent] = {}
        self._active: list[str] = []
        self._disabled_audit: list[str] = []
        self._streams: dict[str, str] = {}
        self._revision = 0
        self._lock = threading.RLock()

    @property
    def modalities(self) -> tuple[str, ...]:
        return MODALITIES

    @property
    def learning_enabled(self) -> dict[str, bool]:
        with self._lock:
            return dict(self._learning_enabled)

    @property
    def cursors(self) -> dict[str, int]:
        with self._lock:
            return dict(self._cursors)

    @property
    def revision(self) -> int:
        return self._revision

    @property
    def active_events(self) -> tuple[UnifiedExperienceEvent, ...]:
        with self._lock:
            return tuple(self._events[event_id] for event_id in self._active)

    @property
    def disabled_events(self) -> tuple[UnifiedExperienceEvent, ...]:
        with self._lock:
            return tuple(self._events[event_id] for event_id in self._disabled_audit)

    @property
    def disabled_count(self) -> int:
        return len(self._disabled_audit)

    @property
    def active_count(self) -> int:
        return len(self._active)

    def toggle_learning(self, modality: str, enabled: bool) -> None:
        """Explicit subject-side control; events can never change this map."""
        if modality not in MODALITIES:
            raise MultimodalRegistryError(f"unsupported modality: {modality}")
        if type(enabled) is not bool:
            raise MultimodalRegistryError("enabled must be bool")
        with self._lock:
            if self._learning_enabled[modality] != enabled:
                self._learning_enabled[modality] = enabled
                self._revision += 1

    def submit(self, event: UnifiedExperienceEvent) -> Submission:
        if not isinstance(event, UnifiedExperienceEvent):
            raise MultimodalRegistryError("submit requires UnifiedExperienceEvent")
        with self._lock:
            self._validate_event(event)
            known_hash = self._event_hashes.get(event.event_id)
            if known_hash is not None:
                if known_hash != event.content_hash:
                    raise SequenceError("event_id was reused with different content")
                return Submission(event.event_id, event.modality, "duplicate", event.sequence)
            expected = self._cursors[event.modality] + 1
            if event.sequence < expected:
                raise SequenceError("out-of-order sequence")
            if event.sequence > expected:
                raise SequenceError("sequence gap")
            # Run explicit text hooks before mutating this registry.  A hook
            # failure therefore leaves the registry state unchanged.
            is_active = self._learning_enabled[event.modality]
            if is_active and event.modality == "text":
                for hook in (self.text_learner, self.text_graph_updater,
                             self.text_ssm_updater, self.text_memory_updater):
                    if hook is not None:
                        hook(event)

            self._streams[event.modality] = event.stream_id
            self._events[event.event_id] = event
            self._event_hashes[event.event_id] = event.content_hash
            self._cursors[event.modality] = event.sequence
            if is_active:
                # Non-text modalities can be explicitly enabled for unified
                # active sequencing, but no non-text learner is implied here.
                self._active.append(event.event_id)
                status = "active"
            else:
                self._disabled_audit.append(event.event_id)
                status = "disabled_audit"
            self._revision += 1
            return Submission(event.event_id, event.modality, status, event.sequence)

    def _validate_event(self, event: UnifiedExperienceEvent) -> None:
        if event.subject_id != self.subject_id:
            raise SubjectMismatchError("event subject_id does not match registry subject")
        if event.modality not in MODALITIES:
            raise MultimodalRegistryError(f"unsupported modality: {event.modality}")
        if not event.stream_id.strip():
            raise SequenceError("stream_id is required")
        # A modality cursor is per stream; only a successful submit binds it.
        prior_stream = self._streams.get(event.modality)
        if prior_stream is not None and prior_stream != event.stream_id:
            raise SequenceError("one modality registry accepts one contiguous stream")
        if event.event_id in self._event_hashes and self._event_hashes[event.event_id] != event.content_hash:
            raise SequenceError("event_id was reused with different content")

    def metadata(self) -> dict[str, Any]:
        with self._lock:
            return {
                "subject_id": self.subject_id,
                "revision": self._revision,
                "modalities": list(MODALITIES),
                "learning_enabled": dict(self._learning_enabled),
                "cursors": dict(self._cursors),
                "active_count": len(self._active),
                "disabled_count": len(self._disabled_audit),
            }

    def to_subject_event(self, event: UnifiedExperienceEvent, *, role: str = "perception") -> dict[str, Any]:
        if event.subject_id != self.subject_id:
            raise SubjectMismatchError("event subject_id does not match registry subject")
        return event.to_subject_event(role=role)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            events = [self._events[event_id].to_dict() for event_id in self._event_hashes]
            body = {
                "schema": "multimodal-growth-registry-v1",
                "subject_id": self.subject_id,
                "modalities": list(MODALITIES),
                "streams": dict(getattr(self, "_streams", {})),
                "cursors": dict(self._cursors),
                "event_hashes": dict(self._event_hashes),
                "events": events,
                "active": list(self._active),
                "disabled_audit": list(self._disabled_audit),
                "learning_enabled": dict(self._learning_enabled),
                "revision": self._revision,
                "active_count": len(self._active),
                "disabled_count": len(self._disabled_audit),
            }
            return {**body, "snapshot_hash": _digest(body)}

    def save(self, path: str | os.PathLike[str]) -> None:
        snapshot = self.snapshot()
        _atomic_write(Path(path), _canonical(snapshot))

    @classmethod
    def restore(cls, path: str | os.PathLike[str], **kwargs: Any) -> "MultimodalGrowthRegistry":
        try:
            raw = Path(path).read_bytes()
            data = json.loads(raw.decode("utf-8"))
            restored = cls.from_snapshot(data, **kwargs)
        except (OSError, UnicodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
            raise PersistenceError("invalid or corrupted registry snapshot") from exc
        return restored

    @classmethod
    def from_snapshot(cls, snapshot: Mapping[str, Any], **kwargs: Any) -> "MultimodalGrowthRegistry":
        if not isinstance(snapshot, Mapping):
            raise PersistenceError("snapshot must be a mapping")
        data = dict(snapshot)
        supplied_hash = data.pop("snapshot_hash", None)
        if not isinstance(supplied_hash, str) or supplied_hash != _digest(data):
            raise PersistenceError("snapshot hash mismatch")
        if data.get("schema") != "multimodal-growth-registry-v1":
            raise PersistenceError("unsupported snapshot schema")
        subject_id = data.get("subject_id")
        registry = cls(subject_id, learning_enabled=_validate_map(data.get("learning_enabled", {})), **kwargs)
        if set(data.get("modalities", ())) != set(MODALITIES):
            raise PersistenceError("snapshot modalities mismatch")
        cursors = data.get("cursors")
        if not isinstance(cursors, Mapping) or set(cursors) != set(MODALITIES):
            raise PersistenceError("snapshot cursors mismatch")
        if any(type(value) is not int or value < 0 for value in cursors.values()):
            raise PersistenceError("invalid snapshot cursor")
        events_data = data.get("events")
        if not isinstance(events_data, list):
            raise PersistenceError("snapshot events must be a list")
        active = data.get("active")
        disabled = data.get("disabled_audit")
        if not isinstance(active, list) or not isinstance(disabled, list):
            raise PersistenceError("snapshot event indexes must be lists")
        if set(active) & set(disabled) or len(set(active + disabled)) != len(events_data):
            raise PersistenceError("snapshot event indexes must partition events")
        # Reconstruct off to the side without replaying any external learner.
        expected_cursors = {name: 0 for name in MODALITIES}
        events: dict[str, UnifiedExperienceEvent] = {}
        hashes: dict[str, str] = {}
        streams: dict[str, str] = {}
        for item in events_data:
            event = UnifiedExperienceEvent.from_dict(item)
            if event.subject_id != subject_id or event.modality not in MODALITIES:
                raise PersistenceError("snapshot event subject or modality mismatch")
            if event.event_id in events:
                raise PersistenceError("duplicate event_id in snapshot")
            prior_stream = streams.get(event.modality)
            if prior_stream is not None and prior_stream != event.stream_id:
                raise PersistenceError("snapshot stream mismatch")
            expected = expected_cursors[event.modality] + 1
            if event.sequence != expected:
                raise PersistenceError("snapshot sequences are not contiguous")
            streams[event.modality] = event.stream_id
            expected_cursors[event.modality] = event.sequence
            events[event.event_id] = event
            hashes[event.event_id] = event.content_hash
        if expected_cursors != dict(cursors):
            raise PersistenceError("snapshot cursor does not match events")
        if hashes != dict(data.get("event_hashes", {})):
            raise PersistenceError("snapshot event hash mismatch")
        if set(active) | set(disabled) != set(events):
            raise PersistenceError("snapshot indexes reference unknown events")
        revision = data.get("revision")
        if type(revision) is not int or revision < 0:
            raise PersistenceError("snapshot revision mismatch")
        if revision < len(events):
            raise PersistenceError("snapshot revision cannot precede event count")
        if len(active) != data.get("active_count") or len(disabled) != data.get("disabled_count"):
            raise PersistenceError("snapshot counts mismatch")
        if streams != dict(data.get("streams", {})):
            raise PersistenceError("snapshot streams mismatch")
        registry._events = events
        registry._event_hashes = hashes
        registry._cursors = dict(cursors)
        registry._streams = streams
        registry._active = list(active)
        registry._disabled_audit = list(disabled)
        registry._revision = revision
        # Hooks are installed only after the candidate snapshot is fully valid;
        # restore itself never replays historical learning. Only the explicit
        # text hook names are accepted; arbitrary kwargs must not mutate state.
        hook_names = {
            "text_learner", "text_graph_updater", "text_ssm_updater",
            "text_memory_updater",
        }
        for name in hook_names:
            if name in kwargs:
                setattr(registry, name, kwargs[name])
        return registry


__all__ = [
    "MODALITIES", "DEFAULT_LEARNING_ENABLED", "MultimodalGrowthRegistry",
    "MultimodalRegistryError", "SubjectMismatchError", "SequenceError",
    "PersistenceError", "Submission",
]
