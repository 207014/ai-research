"""Finite numeric validation, serialization, and state digests."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Any


def capacity_contract():
    """One canonical byte-admission definition for execution and certificates."""
    return {
        "version": 1,
        "encoding": "canonical-json-utf8",
        "core_default_bytes": 8388608,
        "core_max_bytes": 1073741824,
        "memory_bytes_per_unit": 128,
        "runtime_core_multiplier": 4,
        "pending_bytes": 8388608,
        "pending_recovery_halt": "external outcome unresolved after recovery",
        "recovery_reserve": "max(0,canonical_halt_bytes-canonical_current_halted_bytes)"
                            " if pending_effect is not null and halted is falsey else 0",
        "comparison": "encoded_bytes<=bound",
        "checked_states": ["core", "core.memory", "pending_effect.staged",
                           "pending_effect.staged.memory", "pending_effect", "runtime"],
        "admission": ["commit_before_journal_and_live_install",
                      "pending_commit_before_external_execute", "explicit_snapshot",
                      "restore_before_live_install", "restore_normalized_before_snapshot"],
        "over_capacity": "reject_without_deleting_experience_or_increasing_grants",
    }


def canonical_bytes(value: Any) -> bytes:
    # Exact-type scalars skip json.dumps: its C encoder emits float.__repr__ /
    # int.__repr__ for these, so the bytes are identical.
    kind = type(value)
    if kind is float:
        if not math.isfinite(value):
            raise ValueError("Out of range float values are not JSON compliant")
        return float.__repr__(value).encode()
    if kind is int:
        return int.__repr__(value).encode()
    if kind is str:
        return _text_bytes(value)
    if value is None:
        return b"null"
    if value is True:
        return b"true"
    if value is False:
        return b"false"
    if isinstance(value, (FrozenDict, FrozenList)):
        return value.encoded()
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")


def _text_bytes(value: str) -> bytes:
    if len(value) <= 524288:
        return _cached_text_bytes(value)
    return json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")


@lru_cache(maxsize=128)
def _cached_text_bytes(value: str) -> bytes:
    return json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")


def _part(value):
    if isinstance(value, (FrozenDict, FrozenList)):
        return value
    return canonical_bytes(value)


class _FrozenJSON:
    """Owned immutable JSON; cache encoding and exact size, never a live object."""

    def _init_encoding(self, parts):
        # ``parts`` alternates joined literal runs and frozen children, so sizing
        # and encoding touch only the children, not every scalar and separator.
        self._parts = tuple(parts)
        self.byte_length = sum(len(p) if type(p) is bytes else p.byte_length for p in self._parts)
        self._encoded = None
        self._digest = None

    def encoded(self):
        if self._encoded is None:
            self._encoded = b"".join(p if type(p) is bytes else p.encoded() for p in self._parts)
        return self._encoded

    def digest(self):
        # Immutable content: the sha256 of the canonical encoding is stable, so
        # cache it once instead of re-hashing the whole snapshot on every binding.
        if self._digest is None:
            self._digest = hashlib.sha256(self.encoded()).hexdigest()
        return self._digest

    def __deepcopy__(self, memo):
        return self

    def _immutable(self, *args, **kwargs):
        raise TypeError("immutable serialized state")


class FrozenDict(_FrozenJSON, dict):
    def __init__(self, values):
        dict.__init__(self, values)
        parts, run = [], [b"{"]
        for index, key in enumerate(sorted(self)):
            if index:
                run.append(b",")
            run.append(_text_bytes(key) if isinstance(key, str) else canonical_bytes({key: 0})[1:-3])
            run.append(b":")
            part = _part(self[key])
            if type(part) is bytes:
                run.append(part)
            else:
                parts.append(b"".join(run))
                parts.append(part)
                run = []
        run.append(b"}")
        parts.append(b"".join(run))
        self._init_encoding(parts)

    __setitem__ = __delitem__ = clear = pop = popitem = setdefault = update = __ior__ = _FrozenJSON._immutable


class FrozenList(_FrozenJSON, list):
    def __init__(self, values):
        list.__init__(self, values)
        parts, run = [], [b"["]
        for index, value in enumerate(self):
            if index:
                run.append(b",")
            part = _part(value)
            if type(part) is bytes:
                run.append(part)
            else:
                parts.append(b"".join(run))
                parts.append(part)
                run = []
        run.append(b"]")
        parts.append(b"".join(run))
        self._init_encoding(parts)

    __setitem__ = __delitem__ = append = extend = insert = pop = remove = clear = reverse = sort = __iadd__ = __imul__ = _FrozenJSON._immutable


_LEAF_TYPES = frozenset((float, int, str, bool, type(None)))


def freeze_json(value):
    """Detach mutable data once; already owned branches are shared by identity."""
    if isinstance(value, (FrozenDict, FrozenList)):
        return value
    if isinstance(value, dict):
        cow_freeze = getattr(value, "freeze", None)
        if callable(cow_freeze):
            return cow_freeze()
        return FrozenDict({key: item if type(item) in _LEAF_TYPES else freeze_json(item)
                           for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        cow_freeze = getattr(value, "freeze", None)
        if callable(cow_freeze):
            return cow_freeze()
        return FrozenList([item if type(item) in _LEAF_TYPES else freeze_json(item)
                           for item in value])
    return value


def thaw_json(value):
    """Public snapshots and mutable executors always receive independent data."""
    if isinstance(value, dict):
        return {key: thaw_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [thaw_json(item) for item in value]
    return value


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_json(value: Any) -> str:
    if isinstance(value, (FrozenDict, FrozenList)):
        return value.digest()
    return sha256_bytes(canonical_bytes(value))


def finite_float(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("expected a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("non-finite float")
    return result


def nonnegative_int(value: int) -> int:
    if type(value) is not int or value < 0:
        raise ValueError("expected a nonnegative integer")
    return value


def bounded_float(value: float, lo: float = -1.0, hi: float = 1.0) -> float:
    result = finite_float(value)
    if not lo <= result <= hi:
        raise ValueError(f"number outside [{lo}, {hi}]")
    return result


@dataclass(frozen=True)
class Event:
    time: int
    source: str
    type: str
    payload: Any
    provenance: str

    def __post_init__(self):
        nonnegative_int(self.time)
        for value in (self.source, self.type, self.provenance):
            if not isinstance(value, str) or not value or len(value) > 256:
                raise ValueError("invalid event origin or type")
        if len(canonical_bytes(self.payload)) > 16384:
            raise ValueError("event payload exceeds capacity")

    def state_dict(self):
        return asdict(self)
