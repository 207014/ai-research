"""Bounded, environment-independent shared cognitive workspace.

The workspace is intentionally an in-memory data structure. It does not
perform I/O, invoke tools, or interpret the payloads it is given.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any, Optional, TypeAlias


JSONValue: TypeAlias = (
    None
    | bool
    | int
    | float
    | str
    | list["JSONValue"]
    | tuple["JSONValue", ...]
    | Mapping[str, "JSONValue"]
)


def _validate_non_empty_text(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{name} cannot be empty")
    return value


def _validate_optional_text(value: Any, name: str) -> Optional[str]:
    if value is None:
        return None
    return _validate_non_empty_text(value, name)


def _validate_non_negative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} cannot be negative, got {value}")
    return value


def _validate_finite_number(
    value: Any,
    name: str,
    *,
    minimum: float,
    maximum: Optional[float] = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be numeric, got {type(value).__name__}")
    normalized = float(value)
    if not math.isfinite(normalized):
        raise ValueError(f"{name} must be finite, got {value}")
    if normalized < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {value}")
    if maximum is not None and normalized > maximum:
        raise ValueError(f"{name} must be at most {maximum}, got {value}")
    return normalized


def _freeze_json(
    value: Any,
    path: str = "payload",
    active_ids: Optional[set[int]] = None,
) -> Any:
    """Return an independent immutable copy of a JSON-compatible value."""
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} must be finite, got {value}")
        return value

    if active_ids is None:
        active_ids = set()
    if isinstance(value, Mapping):
        value_id = id(value)
        if value_id in active_ids:
            raise ValueError(f"{path} cannot contain a cycle")
        active_ids.add(value_id)
        try:
            copied: dict[str, Any] = {}
            for key, item in value.items():
                if not isinstance(key, str):
                    raise TypeError(
                        f"{path} key must be a string, got {type(key).__name__}"
                    )
                copied[key] = _freeze_json(item, f"{path}.{key}", active_ids)
            return MappingProxyType(copied)
        finally:
            active_ids.remove(value_id)
    if isinstance(value, (list, tuple)):
        value_id = id(value)
        if value_id in active_ids:
            raise ValueError(f"{path} cannot contain a cycle")
        active_ids.add(value_id)
        try:
            return tuple(
                _freeze_json(item, f"{path}[{index}]", active_ids)
                for index, item in enumerate(value)
            )
        finally:
            active_ids.remove(value_id)
    raise TypeError(
        f"{path} contains non-JSON-compatible type: {type(value).__name__}"
    )


def _freeze_payload(value: Any) -> Mapping[str, JSONValue]:
    if not isinstance(value, Mapping):
        raise TypeError(f"payload must be a mapping, got {type(value).__name__}")
    return _freeze_json(value)


def _thaw_json(value: Any) -> Any:
    """Return a fresh ordinary JSON-shaped value."""
    if isinstance(value, Mapping):
        return {str(key): _thaw_json(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw_json(item) for item in value]
    return value


@dataclass(frozen=True)
class WorkspaceItem:
    """One immutable, auditable record held by :class:`CognitiveWorkspace`."""

    item_id: str
    kind: str
    payload: Mapping[str, JSONValue]
    activation: float
    confidence: float
    source_ref: Optional[str]
    created_mono_ns: int
    last_activated_mono_ns: int

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "item_id",
            _validate_non_empty_text(self.item_id, "item_id"),
        )
        object.__setattr__(self, "kind", _validate_non_empty_text(self.kind, "kind"))
        object.__setattr__(self, "payload", _freeze_payload(self.payload))
        object.__setattr__(
            self,
            "activation",
            _validate_finite_number(self.activation, "activation", minimum=0.0),
        )
        object.__setattr__(
            self,
            "confidence",
            _validate_finite_number(
                self.confidence,
                "confidence",
                minimum=0.0,
                maximum=1.0,
            ),
        )
        object.__setattr__(
            self,
            "source_ref",
            _validate_optional_text(self.source_ref, "source_ref"),
        )
        object.__setattr__(
            self,
            "created_mono_ns",
            _validate_non_negative_int(self.created_mono_ns, "created_mono_ns"),
        )
        object.__setattr__(
            self,
            "last_activated_mono_ns",
            _validate_non_negative_int(
                self.last_activated_mono_ns,
                "last_activated_mono_ns",
            ),
        )


class CognitiveWorkspace:
    """A bounded shared blackboard with deterministic retention decisions.

    ``put`` returns ``True`` when the supplied item is retained. An item with
    an existing ``item_id`` always replaces the previous item and returns
    ``True``. For a new item at capacity, it returns ``False`` only when the
    candidate ranks last under the deterministic retention ordering.
    """

    def __init__(self, capacity: int = 7, activation_decay: float = 0.95) -> None:
        self._capacity = self._validate_capacity(capacity)
        self._activation_decay = _validate_finite_number(
            activation_decay,
            "activation_decay",
            minimum=0.0,
            maximum=1.0,
        )
        self._items: dict[str, WorkspaceItem] = {}

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def activation_decay(self) -> float:
        return self._activation_decay

    @staticmethod
    def _validate_capacity(value: Any) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"capacity must be an int, got {type(value).__name__}")
        if value <= 0:
            raise ValueError(f"capacity must be positive, got {value}")
        return value

    @staticmethod
    def _validate_now_mono_ns(value: Any) -> int:
        return _validate_non_negative_int(value, "now_mono_ns")

    @staticmethod
    def _competition_scores(items: tuple[WorkspaceItem, ...]) -> dict[str, float]:
        """Score items by activation, confidence, and relative recency."""
        if not items:
            return {}
        timestamps = tuple(item.last_activated_mono_ns for item in items)
        earliest = min(timestamps)
        latest = max(timestamps)
        span = latest - earliest
        if span == 0:
            return {
                item.item_id: item.activation + item.confidence + 1.0
                for item in items
            }
        return {
            item.item_id: (
                item.activation
                + item.confidence
                + ((item.last_activated_mono_ns - earliest) / span)
            )
            for item in items
        }

    @classmethod
    def _retention_order(
        cls,
        items: tuple[WorkspaceItem, ...],
    ) -> tuple[WorkspaceItem, ...]:
        scores = cls._competition_scores(items)
        return tuple(sorted(items, key=lambda item: (-scores[item.item_id], item.item_id)))

    def put(self, item: WorkspaceItem) -> bool:
        """Retain ``item`` if it ranks within the workspace capacity.

        The caller must provide a :class:`WorkspaceItem`. Reusing an item ID
        replaces that record in place, so the workspace cardinality never grows
        for duplicate IDs.
        """
        if not isinstance(item, WorkspaceItem):
            raise TypeError("item must be a WorkspaceItem")
        if item.item_id in self._items:
            self._items[item.item_id] = item
            return True
        if len(self._items) < self._capacity:
            self._items[item.item_id] = item
            return True

        candidates = tuple(self._items.values()) + (item,)
        retained = self._retention_order(candidates)[: self._capacity]
        retained_ids = {candidate.item_id for candidate in retained}
        if item.item_id not in retained_ids:
            return False
        self._items = {candidate.item_id: candidate for candidate in retained}
        return True

    def activate(
        self,
        item_id: str,
        amount: float = 1.0,
        now_mono_ns: Optional[int] = None,
    ) -> bool:
        """Increase an item's activation and record its activation timestamp."""
        item_id = _validate_non_empty_text(item_id, "item_id")
        amount = _validate_finite_number(amount, "amount", minimum=0.0)
        if now_mono_ns is None:
            now_mono_ns = time.monotonic_ns()
        now_mono_ns = self._validate_now_mono_ns(now_mono_ns)
        item = self._items.get(item_id)
        if item is None:
            return False
        self._items[item_id] = replace(
            item,
            activation=item.activation + amount,
            last_activated_mono_ns=now_mono_ns,
        )
        return True

    def get(self, item_id: str) -> Optional[WorkspaceItem]:
        item_id = _validate_non_empty_text(item_id, "item_id")
        return self._items.get(item_id)

    def snapshot(self) -> tuple[WorkspaceItem, ...]:
        """Return all immutable records in a stable audit order by item ID."""
        return tuple(self._items[item_id] for item_id in sorted(self._items))

    def top(self, limit: Optional[int] = None) -> tuple[WorkspaceItem, ...]:
        """Return retained records from highest to lowest competition score."""
        if limit is not None:
            if isinstance(limit, bool) or not isinstance(limit, int):
                raise TypeError(
                    f"limit must be an int or None, got {type(limit).__name__}"
                )
            if limit < 0:
                raise ValueError(f"limit cannot be negative, got {limit}")
        ordered = self._retention_order(tuple(self._items.values()))
        return ordered if limit is None else ordered[:limit]

    def remove(self, item_id: str) -> bool:
        item_id = _validate_non_empty_text(item_id, "item_id")
        if item_id not in self._items:
            return False
        del self._items[item_id]
        return True

    def decay(self) -> None:
        """Apply the configured activation decay without changing timestamps."""
        self._items = {
            item_id: replace(item, activation=item.activation * self._activation_decay)
            for item_id, item in self._items.items()
        }

    def clear(self) -> None:
        self._items.clear()

    def to_dict(self) -> dict[str, Any]:
        """Return a fresh ordinary JSON-shaped audit snapshot."""
        return {
            "capacity": self._capacity,
            "activation_decay": self._activation_decay,
            "items": [
                {
                    "item_id": item.item_id,
                    "kind": item.kind,
                    "payload": _thaw_json(item.payload),
                    "activation": item.activation,
                    "confidence": item.confidence,
                    "source_ref": item.source_ref,
                    "created_mono_ns": item.created_mono_ns,
                    "last_activated_mono_ns": item.last_activated_mono_ns,
                }
                for item in self.snapshot()
            ],
        }

    def canonical_json(self) -> str:
        return json.dumps(
            self.to_dict(),
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        )


__all__ = ["JSONValue", "WorkspaceItem", "CognitiveWorkspace"]
