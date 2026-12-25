"""Canonical provenance-preserving multimodal event records."""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping


def _freeze_json(value: Any, path: str = "payload") -> Any:
    """Validate JSON-compatible values and detach them from the caller."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} must contain finite numbers")
        return value
    if isinstance(value, Mapping):
        copied: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"{path} keys must be strings")
            copied[key] = _freeze_json(item, f"{path}.{key}")
        return MappingProxyType(copied)
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_json(item, f"{path}[{index}]") for index, item in enumerate(value))
    raise TypeError(f"{path} contains non-JSON-compatible type: {type(value).__name__}")


def _thaw_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _thaw_json(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw_json(item) for item in value]
    return value


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        _thaw_json(value), ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")


class OrganStatus(str, Enum):
    AVAILABLE = "AVAILABLE"
    DEGRADED = "DEGRADED"
    UNAVAILABLE = "UNAVAILABLE"
    DISABLED = "DISABLED"


class Modality(str, Enum):
    VISION = "VISION"
    AUDIO = "AUDIO"
    TEXT = "TEXT"
    ACTION = "ACTION"
    VERIFICATION = "VERIFICATION"
    SYSTEM = "SYSTEM"


@dataclass(frozen=True)
class ArtifactRef:
    path: str
    sha256: str
    media_type: str
    size_bytes: int

    def __post_init__(self) -> None:
        if not isinstance(self.path, str) or not self.path:
            raise ValueError("artifact path cannot be empty")
        if not isinstance(self.sha256, str) or len(self.sha256) != 64:
            raise ValueError("artifact sha256 must be a SHA-256 hex string")
        try:
            int(self.sha256, 16)
        except ValueError as exc:
            raise ValueError("artifact sha256 must be a SHA-256 hex string") from exc
        if not isinstance(self.media_type, str) or not self.media_type:
            raise ValueError("artifact media_type cannot be empty")
        if type(self.size_bytes) is not int or self.size_bytes < 0:
            raise ValueError("artifact size_bytes must be a non-negative integer")

    @classmethod
    def from_file(cls, path: Path, media_type: str) -> "ArtifactRef":
        payload = path.read_bytes()
        return cls(str(path.resolve()), hashlib.sha256(payload).hexdigest(), media_type, len(payload))

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "ArtifactRef":
        required = {"path", "sha256", "media_type", "size_bytes"}
        if not isinstance(value, Mapping) or set(value) != required:
            raise ValueError("artifact fields are invalid")
        return cls(**dict(value))

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "sha256": self.sha256,
            "media_type": self.media_type,
            "size_bytes": self.size_bytes,
        }


@dataclass(frozen=True)
class CanonicalEvent:
    event_id: str
    session_id: str
    environment_id: str
    modality: Modality
    source: str
    monotonic_ns: int
    wall_time_ns: int
    health: OrganStatus
    artifact: ArtifactRef | None
    payload: Mapping[str, Any] = field(default_factory=dict)
    generation: str = "bootstrap"
    permission_scope: str = "local"

    def __post_init__(self) -> None:
        if not self.event_id or not self.session_id or not self.environment_id or not self.source:
            raise ValueError("event identity fields cannot be empty")
        if type(self.monotonic_ns) is not int or type(self.wall_time_ns) is not int:
            raise TypeError("event times must be integers")
        if self.monotonic_ns < 0 or self.wall_time_ns < 0:
            raise ValueError("event times cannot be negative")
        try:
            modality = self.modality if isinstance(self.modality, Modality) else Modality(str(self.modality))
            health = self.health if isinstance(self.health, OrganStatus) else OrganStatus(str(self.health))
        except ValueError as exc:
            raise ValueError("event modality or health is invalid") from exc
        if health in {OrganStatus.UNAVAILABLE, OrganStatus.DISABLED} and self.artifact:
            raise ValueError("disabled or unavailable organ cannot emit an artifact event")
        if self.artifact is not None and not isinstance(self.artifact, ArtifactRef):
            raise TypeError("artifact must be an ArtifactRef or None")
        if not isinstance(self.payload, Mapping):
            raise TypeError("event payload must be a mapping")
        if not isinstance(self.generation, str) or not self.generation:
            raise ValueError("event generation cannot be empty")
        if not isinstance(self.permission_scope, str) or not self.permission_scope:
            raise ValueError("event permission_scope cannot be empty")
        object.__setattr__(self, "modality", modality)
        object.__setattr__(self, "health", health)
        object.__setattr__(self, "payload", _freeze_json(self.payload))

    @property
    def content_hash(self) -> str:
        return hashlib.sha256(_canonical_json(self.to_dict())).hexdigest()

    def canonical_json(self) -> str:
        return _canonical_json(self.to_dict()).decode("utf-8")

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id, "session_id": self.session_id,
            "environment_id": self.environment_id, "modality": self.modality.value,
            "source": self.source, "monotonic_ns": self.monotonic_ns,
            "wall_time_ns": self.wall_time_ns, "health": self.health.value,
            "artifact": None if self.artifact is None else self.artifact.to_dict(),
            "payload": _thaw_json(self.payload), "generation": self.generation,
            "permission_scope": self.permission_scope,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "CanonicalEvent":
        """Restore one event after enforcing the exact canonical schema."""
        required = {
            "event_id", "session_id", "environment_id", "modality", "source",
            "monotonic_ns", "wall_time_ns", "health", "artifact", "payload",
            "generation", "permission_scope",
        }
        if not isinstance(value, Mapping) or set(value) != required:
            raise ValueError("canonical event fields are invalid")
        artifact = value["artifact"]
        if artifact is not None:
            artifact = ArtifactRef.from_dict(artifact)
        return cls(
            event_id=value["event_id"], session_id=value["session_id"],
            environment_id=value["environment_id"], modality=value["modality"],
            source=value["source"], monotonic_ns=value["monotonic_ns"],
            wall_time_ns=value["wall_time_ns"], health=value["health"],
            artifact=artifact, payload=value["payload"],
            generation=value["generation"], permission_scope=value["permission_scope"],
        )
