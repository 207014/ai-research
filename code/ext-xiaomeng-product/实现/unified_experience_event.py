"""Unified, modality-neutral experience event contract.

This module deliberately contains no learning or media integration.  It provides a
stable JSON-safe identity that every modality can use from its first observation.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from types import MappingProxyType
from typing import Any, Mapping


_MAX_PAYLOAD_BYTES = 4096
_MAX_PAYLOAD_DEPTH = 8


class UnifiedExperienceEventError(ValueError):
    """Raised when an event violates the transport contract."""


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    return value


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, tuple):
        return tuple(_freeze(item) for item in value)
    return value


def _json_safe(value: Any, *, path: str = "payload", depth: int = 0) -> Any:
    if depth > _MAX_PAYLOAD_DEPTH:
        raise UnifiedExperienceEventError(f"{path} is too deeply nested")
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise UnifiedExperienceEventError(f"{path} contains a non-finite number")
        return value
    if isinstance(value, Mapping):
        result = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise UnifiedExperienceEventError(f"{path} keys must be strings")
            result[key] = _json_safe(item, path=f"{path}.{key}", depth=depth + 1)
        return result
    if isinstance(value, (list, tuple)):
        if len(value) > 32:
            raise UnifiedExperienceEventError(f"{path} must be a short summary, not a large array")
        return [_json_safe(item, path=f"{path}[{index}]", depth=depth + 1)
                for index, item in enumerate(value)]
    raise UnifiedExperienceEventError(f"{path} is not JSON-safe")


def _canonical(value: Any) -> bytes:
    return json.dumps(_plain(value), ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise UnifiedExperienceEventError(f"{name} must be a non-empty string")
    return value


def _non_negative_int(value: Any, name: str) -> int:
    if type(value) is not int or value < 0:
        raise UnifiedExperienceEventError(f"{name} must be a non-negative integer")
    return value


@dataclass(frozen=True, kw_only=True)
class UnifiedExperienceEvent:
    """Frozen identity shared by all modalities.

    ``source`` and ``modality`` are intentionally opaque strings.  This protocol
    does not assign semantic meaning to either field.
    """

    source: str
    modality: str
    stream_id: str
    sequence: int
    subject_id: str
    subject_revision: int
    episode_id: str
    parent_event_ids: tuple[str, ...] = ()
    payload_ref: str | None = None
    payload_summary: Any = None
    learning_enabled: bool = False
    scope: str = "subject"
    event_id: str = ""
    content_hash: str = ""

    def __post_init__(self) -> None:
        for name in ("source", "modality", "stream_id", "subject_id", "episode_id", "scope"):
            _text(getattr(self, name), name)
        if type(self.sequence) is not int or self.sequence < 1:
            raise UnifiedExperienceEventError("sequence must be a positive integer")
        _non_negative_int(self.subject_revision, "subject_revision")
        if self.payload_ref is not None:
            _text(self.payload_ref, "payload_ref")
        if type(self.learning_enabled) is not bool:
            raise UnifiedExperienceEventError("learning_enabled must be bool")
        if isinstance(self.parent_event_ids, (str, bytes)):
            raise UnifiedExperienceEventError("parent_event_ids must be a sequence")
        parents = tuple(_text(item, "parent_event_ids item") for item in self.parent_event_ids)
        object.__setattr__(self, "parent_event_ids", parents)

        safe_summary = _json_safe(self.payload_summary)
        if len(_canonical({"payload_ref": self.payload_ref, "payload_summary": safe_summary})) > _MAX_PAYLOAD_BYTES:
            raise UnifiedExperienceEventError("payload must be a short summary/ref")
        object.__setattr__(self, "payload_summary", _freeze(safe_summary))

        expected_content_hash = _digest({
            "payload_ref": self.payload_ref,
            "payload_summary": safe_summary,
        })
        if self.content_hash and self.content_hash != expected_content_hash:
            raise UnifiedExperienceEventError("content_hash does not match payload")
        object.__setattr__(self, "content_hash", expected_content_hash)

        identity = self._identity_dict(content_hash=expected_content_hash)
        expected_event_id = _digest(identity)
        if self.event_id and self.event_id != expected_event_id:
            raise UnifiedExperienceEventError("event_id must be sha256(canonical event content)")
        object.__setattr__(self, "event_id", expected_event_id)

    def _identity_dict(self, *, content_hash: str | None = None) -> dict[str, Any]:
        return {
            "content_hash": self.content_hash if content_hash is None else content_hash,
            "source": self.source,
            "modality": self.modality,
            "stream_id": self.stream_id,
            "sequence": self.sequence,
            "subject_id": self.subject_id,
            "subject_revision": self.subject_revision,
            "episode_id": self.episode_id,
            "parent_event_ids": list(self.parent_event_ids),
            "payload_ref": self.payload_ref,
            "payload_summary": _plain(self.payload_summary),
            "learning_enabled": self.learning_enabled,
            "scope": self.scope,
        }

    def to_dict(self) -> dict[str, Any]:
        return {"event_id": self.event_id, **self._identity_dict()}

    def metadata(self) -> dict[str, Any]:
        """Return a small subject bridge without importing the subject module."""
        return {
            "unified_event_id": self.event_id,
            "content_hash": self.content_hash,
            "modality": self.modality,
            "stream_id": self.stream_id,
            "sequence": self.sequence,
            "episode_id": self.episode_id,
            "parent_event_ids": list(self.parent_event_ids),
            "payload_ref": self.payload_ref,
            "payload_summary": _plain(self.payload_summary),
            "learning_enabled": self.learning_enabled,
            "scope": self.scope,
        }

    def to_subject_event(self, *, role: str = "perception") -> dict[str, Any]:
        """Return data suitable for a later ``IntegratedSubject`` bridge."""
        _text(role, "role")
        return {
            "subject_id": self.subject_id,
            "stream_id": self.stream_id,
            "sequence": self.sequence,
            "source": self.source,
            "role": role,
            "content": _plain(self.payload_summary),
            "metadata": self.metadata(),
            "event_id": self.event_id,
            "revision": self.subject_revision,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "UnifiedExperienceEvent":
        if not isinstance(value, Mapping):
            raise UnifiedExperienceEventError("event must be a mapping")
        try:
            return cls(**dict(value))
        except (TypeError, KeyError) as exc:
            raise UnifiedExperienceEventError("invalid unified event") from exc


__all__ = ["UnifiedExperienceEvent", "UnifiedExperienceEventError"]
