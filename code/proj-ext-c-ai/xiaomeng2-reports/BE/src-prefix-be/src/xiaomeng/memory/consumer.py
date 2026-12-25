"""DN-Growth ledger-bound memory consumer (CANDIDATE / INFRASTRUCTURE_ONLY slice).

THIS MODULE IS A CANDIDATE / INFRASTRUCTURE-ONLY SIMULATION-ONLY
MEMORY-CONSUMPTION SLICE. It is NOT production E2E, NOT a real body, NOT
digital life, NOT consciousness, NOT personality transfer, and NOT 通用智能
evidence. It is NOT a fact source: every fact is derived exclusively from
the already-committed, canonical P1 ``p1-ledger-v7`` journal (``entry``,
``outcome``, ``disposition``, ``effect``, ``metadata`` and the canonical
``payload_sha256``/``event_sha256`` digests are re-verified locally before
they are consumed). ``LedgerBoundMemoryConsumer`` only reads a
``PredictionLifecycleLedger`` instance through its atomic read-only snapshots
(``ledger.read_journal_snapshot()`` / ``ledger.read_durable_snapshot()``,
which return the ledger head and the journal under one lock acquisition) plus
``ledger.ledger_id``, and never writes to,
subscribes to, or dispatches the ledger; it holds no executor, no publish
gate, no credit, no resource lease, no wall clock and no randomness.

Scope of this batch: prove a FINITE, deterministic, ledger-bound candidate
chain -- committed sim-only P1 fact -> frozen derived memory episode ->
retrieval -> change of the next candidate action -> traceable receipt.
This slice deliberately does NOT claim P5 completion, open-world adaptation,
digital life, consciousness, personality transfer or 通用智能. It cannot
originate a model, generate a Goal/Condition acceptance, publish anything,
or execute a real action.

The consumer is replay deterministic: ids derive from ``consumer_id`` plus a
monotonic ``ordinal`` plus a canonical digest; ``to_dict``/``from_dict``
round-trip strictly; every successful write method raises ``revision`` by
exactly one under a single reentrant lock, and any raised exception leaves
the visible state and revision unchanged. ``synchronize`` validates the
retained journal as a complete chain from sequence 1 to the committed head,
verifies canonical payload/event digests and the previous-hash chain, rejects
any truncation / gap / reorder / identity or tail mismatch, and is idempotent
for an unchanged prefix (no new receipts/episodes/revision).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import threading
from dataclasses import dataclass, replace
from enum import Enum
from types import MappingProxyType
from typing import Any, Mapping, Optional

from xiaomeng.core.p1_ledger import (
    LedgerValidationError as _LedgerValidationError,
    PredictionLifecycleLedger as _PredictionLifecycleLedger,
)

# T28：治理记忆的耐久归档原语（`GovernedReceiptArchive` 只是既有
# `EvidenceArchive` 的薄封装：append-only + hash 链 + fsync + 按原 id 寻址）。
from .archive import (
    GovernedReceiptArchive as _GovernedReceiptArchive,
    MemoryArchiveError as _MemoryArchiveError,
    RECEIPT_STORE as _RECEIPT_STORE,
    default_receipt_archive_path as _default_receipt_archive_path,
)
# The public P1 ledger type is used only for isinstance checks plus read-only
# ledger.read_journal_snapshot()/ledger.read_durable_snapshot()/ledger.ledger_id
# access; private P1 functions and private WAL helpers are never used here.

SCHEMA_VERSION = "dn-memory-consumer-v1"
PRODUCER = "dn_memory_consumer"
_P1_SCHEMA_VERSION = "p1-ledger-v7"      # the only P1 schema/protocol read here
_P1_PRODUCER = "p1_ledger_core"          # the only producer trusted here

_MODULE_LIMIT_MSG = (
    "CANDIDATE/INFRASTRUCTURE_ONLY simulation-only memory-consumption slice: "
    "not production E2E, not a real body, not digital life, not consciousness, "
    "not personality transfer, not 通用智能 evidence; not a fact source, not a "
    "publish gate, not an executor, and never a claim of P1/P5 completion"
)

_MAX_ABS = 1_000_000.0          # vector component bound (matches P1 _MAX_ABS)
_MAX_PREDICT = 2_000_000.0      # derived prediction component bound
_MAX_SCORE = 1e15               # bounded decision score (finite, non-negative)
_MAX_EVENTS_HARD_LIMIT = 4096
_MAX_EPISODES_HARD_LIMIT = 1024

# Stable controlled decision reasons. ABSTAIN reasons are exactly this fixed
# set; DECIDED uses exactly the single decided reason. Never derived from wall
# clocks, random draws, rewards, credits, counts, or LLM probabilities.
DECISION_REASON_DECIDED = "memory_supported_decision"
ABSTAIN_REASON_MEMORY_DISABLED = "memory_disabled"
ABSTAIN_REASON_NO_ACTIVE_MEMORY = "no_active_memory"
ABSTAIN_REASON_ENVIRONMENT_MISMATCH = "environment_mismatch"
ABSTAIN_REASON_UNSUPPORTED_ACTION = "unsupported_action"
_ABSTAIN_REASONS = frozenset({
    ABSTAIN_REASON_MEMORY_DISABLED,
    ABSTAIN_REASON_NO_ACTIVE_MEMORY,
    ABSTAIN_REASON_ENVIRONMENT_MISMATCH,
    ABSTAIN_REASON_UNSUPPORTED_ACTION,
})


class MemoryConsumerError(ValueError):
    """Strict validation/consistency error raised for every invalid operation."""


# ---------------------------------------------------------------------------
# Validation helpers (independent canonical digest; no private P1 helpers)
# ---------------------------------------------------------------------------
def _text(x: Any, name: str, optional: bool = False) -> Optional[str]:
    if x is None and optional:
        return None
    if not isinstance(x, str) or not x.strip():
        raise MemoryConsumerError(f"{name} must be a non-empty string")
    return x


def _int(x: Any, name: str, minimum: int = 0) -> int:
    if type(x) is not int or x < minimum:
        raise MemoryConsumerError(f"{name} must be an integer >= {minimum}")
    return x


def _bool(x: Any, name: str) -> bool:
    if type(x) is not bool:
        raise MemoryConsumerError(f"{name} must be a bool")
    return x


def _sha(x: Any, name: str, optional: bool = True) -> Optional[str]:
    if x is None and optional:
        return None
    if not isinstance(x, str) or len(x) != 64:
        raise MemoryConsumerError(f"{name} must be a SHA-256 hex string")
    try:
        int(x, 16)
    except ValueError as exc:
        raise MemoryConsumerError(f"{name} must be a SHA-256 hex string") from exc
    return x


def _scalar(x: Any, name: str, maximum: float = _MAX_ABS) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise MemoryConsumerError(f"{name} must be a finite number")
    value = float(x)
    if not math.isfinite(value) or abs(value) > maximum:
        raise MemoryConsumerError(f"{name} must be bounded finite")
    return value


def _vec(x: Any, name: str, optional: bool = False,
         maximum: float = _MAX_ABS) -> Optional[tuple[float, ...]]:
    if x is None and optional:
        return None
    if isinstance(x, (str, bytes, bytearray)):
        raise MemoryConsumerError(f"{name} must be a numeric sequence")
    if x is None:
        raise MemoryConsumerError(f"{name} must be a numeric sequence")
    try:
        parts = tuple(x)
    except TypeError as exc:
        raise MemoryConsumerError(f"{name} must be a numeric sequence") from exc
    if not parts:
        raise MemoryConsumerError(f"{name} must not be empty")
    out: list[float] = []
    for part in parts:
        if isinstance(part, bool) or not isinstance(part, (int, float)):
            raise MemoryConsumerError(f"{name} must contain numeric values")
        value = float(part)
        if not math.isfinite(value) or abs(value) > maximum:
            raise MemoryConsumerError(f"{name} must contain bounded finite values")
        out.append(value)
    return tuple(out)


def _action_tuple(x: Any, name: str) -> tuple[int, ...]:
    if isinstance(x, (str, bytes, bytearray)):
        raise MemoryConsumerError(f"{name} must be a sequence of integers")
    try:
        parts = tuple(x)
    except TypeError as exc:
        raise MemoryConsumerError(f"{name} must be a sequence of integers") from exc
    if not parts:
        raise MemoryConsumerError(f"{name} must not be empty")
    out: list[int] = []
    for part in parts:
        action = _int(part, name)
        if action in out:
            raise MemoryConsumerError(f"{name} must not repeat an action")
        out.append(action)
    return tuple(out)


def _required_text(x: Any, name: str) -> str:
    """Return a mandatory non-empty text with the optionality narrowed away.

    Identical runtime behavior to ``_text(x, name)`` with ``optional=False``:
    a ``None`` input raises the same ``{name} must be a non-empty string``
    error, and the result is always a ``str`` for the type checker.
    """
    if x is None:
        raise MemoryConsumerError(f"{name} must be a non-empty string")
    result = _text(x, name)
    if result is None:
        raise MemoryConsumerError(f"{name} must be a non-empty string")
    return result


def _required_vec(x: Any, name: str, maximum: float = _MAX_ABS) -> tuple[float, ...]:
    """Return a mandatory vector with the optionality narrowed away.

    Identical runtime behavior to ``_vec(x, name, maximum=maximum)`` with
    ``optional=False``: a ``None`` input raises the same ``{name} must be a
    numeric sequence`` error, and the result is always a non-empty
    ``tuple[float, ...]`` for the type checker.
    """
    if x is None:
        raise MemoryConsumerError(f"{name} must be a numeric sequence")
    result = _vec(x, name, maximum=maximum)
    if result is None:
        raise MemoryConsumerError(f"{name} must be a numeric sequence")
    return result


def _required_sha(x: Any, name: str) -> str:
    """Return a mandatory SHA-256 hex string with the optionality narrowed away.

    Identical runtime behavior to ``_sha(x, name, optional=False)``: a ``None``
    input raises the same ``{name} must be a SHA-256 hex string`` error, and the
    result is always a ``str`` for the type checker.
    """
    if x is None:
        raise MemoryConsumerError(f"{name} must be a SHA-256 hex string")
    result = _sha(x, name, False)
    if result is None:
        raise MemoryConsumerError(f"{name} must be a SHA-256 hex string")
    return result


def _required_int(x: Any, name: str, minimum: int = 0) -> int:
    """Return a mandatory integer with the optionality narrowed away."""
    if x is None:
        raise MemoryConsumerError(f"{name} must be an integer >= {minimum}")
    return _int(x, name, minimum)


def _required_bool(x: Any, name: str) -> bool:
    """Return a mandatory bool with the optionality narrowed away."""
    if x is None:
        raise MemoryConsumerError(f"{name} must be a bool")
    return _bool(x, name)


def _json(x: Any) -> Any:
    if x is None or isinstance(x, (str, bool)):
        return x
    if type(x) is int:
        return x
    if isinstance(x, float):
        if not math.isfinite(x):
            raise MemoryConsumerError("protocol values must be finite")
        return x
    if isinstance(x, Enum):
        return _json(x.value)
    if isinstance(x, Mapping):
        if any(not isinstance(k, str) for k in x):
            raise MemoryConsumerError("protocol mapping keys must be strings")
        return {k: _json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json(v) for v in x]
    raise MemoryConsumerError(f"unsupported protocol value: {type(x).__name__}")


def _digest(x: Any) -> str:
    """Independent implementation of the P1 canonical SHA-256 commitment.

    JSON is serialized with ``ensure_ascii=False``, ``sort_keys=True``,
    ``separators=(",", ":")`` and ``allow_nan=False`` exactly like the P1
    ledger's canonical digest. Implemented locally (never imported from
    ``p1_ledger_wal`` or any private P1 helper) so the consumer re-verifies
    every ``payload_sha256``/``event_sha256`` itself instead of trusting the
    SHA pair carried in the journal event.
    """
    raw = json.dumps(_json(x), ensure_ascii=False, sort_keys=True,
                     separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _freeze(x: Any) -> Any:
    if isinstance(x, Mapping):
        return MappingProxyType({k: _freeze(v) for k, v in x.items()})
    if isinstance(x, (list, tuple)):
        return tuple(_freeze(v) for v in x)
    return x


def _enum(x: Any, enum_cls: type, name: str):
    if isinstance(x, enum_cls):
        return x
    try:
        return enum_cls(str(x))
    except (ValueError, TypeError) as exc:
        raise MemoryConsumerError(f"{name} is outside its value domain") from exc


def _actions_int_keys(x: Any, name: str) -> dict[int, Any]:
    """Normalize a mapping keyed by ints or canonical int strings to int keys."""
    if x is None or not isinstance(x, Mapping):
        raise MemoryConsumerError(f"{name} must be a mapping")
    out: dict[int, Any] = {}
    for key, value in x.items():
        if type(key) is int and key >= 0:
            action = key
        elif isinstance(key, str) and key.isdigit() and str(int(key)) == key:
            action = int(key)
        else:
            raise MemoryConsumerError(
                f"{name} keys must be non-negative integer actions")
        if action in out:
            raise MemoryConsumerError(f"{name} action keys must be unique")
        out[action] = value
    return out


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------
class MemoryEpisodeStatus(str, Enum):
    """Frozen derived-episode lifecycle; never a VERIFIED claim."""
    ACTIVE = "ACTIVE"
    REVOKED = "REVOKED"


class MemoryDecisionStatus(str, Enum):
    """Decision outcome: decided from ledger memory or a pure abstention."""
    DECIDED = "DECIDED"
    ABSTAIN = "ABSTAIN"


class MemoryActorKind(str, Enum):
    """Revocation authority classes; only USER/VERIFIER may revoke."""
    USER = "USER"
    AGENT = "AGENT"
    VERIFIER = "VERIFIER"


# ---------------------------------------------------------------------------
# LedgerEventReceipt
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class LedgerEventReceipt:
    """Frozen full receipt for exactly one canonical P1 ledger journal event.

    All digests are re-verified by the consumer against the ledger's journal
    before a receipt is built; the receipt itself is a derived projection and
    never a second fact source.
    """
    ledger_id: str
    event_id: str
    ledger_sequence: int
    event_sha256: str
    previous_event_sha256: Optional[str]
    event_type: str
    payload_sha256: str

    def __post_init__(self) -> None:
        ledger_id = _text(self.ledger_id, "ledger_id")
        event_id = _text(self.event_id, "event_id")
        ledger_sequence = _int(self.ledger_sequence, "ledger_sequence", 1)
        event_sha = _sha(self.event_sha256, "event_sha256", False)
        previous = _sha(self.previous_event_sha256, "previous_event_sha256", True)
        event_type = _text(self.event_type, "event_type")
        payload_sha = _sha(self.payload_sha256, "payload_sha256", False)
        for name, value in (("ledger_id", ledger_id), ("event_id", event_id),
                            ("ledger_sequence", ledger_sequence),
                            ("event_sha256", event_sha),
                            ("previous_event_sha256", previous),
                            ("event_type", event_type),
                            ("payload_sha256", payload_sha)):
            object.__setattr__(self, name, value)

    def to_dict(self) -> dict[str, Any]:
        return {"ledger_id": self.ledger_id, "event_id": self.event_id,
                "ledger_sequence": self.ledger_sequence,
                "event_sha256": self.event_sha256,
                "previous_event_sha256": self.previous_event_sha256,
                "event_type": self.event_type,
                "payload_sha256": self.payload_sha256}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "LedgerEventReceipt":
        keys = {"ledger_id", "event_id", "ledger_sequence", "event_sha256",
                "previous_event_sha256", "event_type", "payload_sha256"}
        if not isinstance(value, Mapping) or set(value) != keys:
            raise MemoryConsumerError("event receipt fields are invalid")
        return cls(**dict(value))


# ---------------------------------------------------------------------------
# LedgerMemoryEpisode
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class LedgerMemoryEpisode:
    """Frozen derived memory episode from one qualified ``outcome.settled`` event.

    ``delta`` is always ``outcome - observation`` (recomputed and re-validated
    on every deserialization) and is only ever derived from a P1 simulation
    settlement whose entry/outcome/disposition/effect carry the sim-only
    overlay-update semantics; the episode never claims VERIFIED status.
    """
    episode_id: str
    source_event_id: str
    source_ledger_sequence: int
    source_event_sha256: str
    prediction_id: str
    trace_id: str
    environment_id: str
    action: int
    observation: tuple[float, ...]
    prediction: tuple[float, ...]
    outcome: tuple[float, ...]
    delta: tuple[float, ...]
    status: MemoryEpisodeStatus

    def __post_init__(self) -> None:
        episode_id = _text(self.episode_id, "episode_id")
        source_event_id = _text(self.source_event_id, "source_event_id")
        source_ledger_sequence = _int(self.source_ledger_sequence,
                                      "source_ledger_sequence", 1)
        source_event_sha = _sha(self.source_event_sha256, "source_event_sha256", False)
        prediction_id = _text(self.prediction_id, "prediction_id")
        trace_id = _text(self.trace_id, "trace_id")
        environment_id = _text(self.environment_id, "environment_id")
        action = _int(self.action, "action")
        observation = _required_vec(self.observation, "observation")
        prediction = _required_vec(self.prediction, "prediction")
        outcome = _required_vec(self.outcome, "outcome")
        delta = _required_vec(self.delta, "delta", maximum=_MAX_ABS)
        if not (len(observation) == len(prediction) == len(outcome) == len(delta)):
            raise MemoryConsumerError("episode vector dimensions are inconsistent")
        expected = tuple(a - b for a, b in zip(outcome, observation))
        if delta != expected:
            raise MemoryConsumerError("episode delta must equal outcome - observation")
        status = _enum(self.status, MemoryEpisodeStatus, "status")
        for name, value in (("episode_id", episode_id),
                            ("source_event_id", source_event_id),
                            ("source_ledger_sequence", source_ledger_sequence),
                            ("source_event_sha256", source_event_sha),
                            ("prediction_id", prediction_id), ("trace_id", trace_id),
                            ("environment_id", environment_id), ("action", action),
                            ("observation", observation), ("prediction", prediction),
                            ("outcome", outcome), ("delta", delta), ("status", status)):
            object.__setattr__(self, name, value)

    def to_dict(self) -> dict[str, Any]:
        return {"episode_id": self.episode_id, "source_event_id": self.source_event_id,
                "source_ledger_sequence": self.source_ledger_sequence,
                "source_event_sha256": self.source_event_sha256,
                "prediction_id": self.prediction_id, "trace_id": self.trace_id,
                "environment_id": self.environment_id, "action": self.action,
                "observation": list(self.observation),
                "prediction": list(self.prediction), "outcome": list(self.outcome),
                "delta": list(self.delta), "status": self.status.value}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "LedgerMemoryEpisode":
        keys = {"episode_id", "source_event_id", "source_ledger_sequence",
                "source_event_sha256", "prediction_id", "trace_id",
                "environment_id", "action", "observation", "prediction",
                "outcome", "delta", "status"}
        if not isinstance(value, Mapping) or set(value) != keys:
            raise MemoryConsumerError("memory episode fields are invalid")
        return cls(**dict(value))


# ---------------------------------------------------------------------------
# MemoryDecisionRequest
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class MemoryDecisionRequest:
    """Frozen pure-read decision request; dims are values/target consistent."""
    request_id: str
    environment_id: str
    values: tuple[float, ...]
    target_values: tuple[float, ...]
    allowed_actions: tuple[int, ...]

    def __post_init__(self) -> None:
        request_id = _text(self.request_id, "request_id")
        environment_id = _text(self.environment_id, "environment_id")
        values = _required_vec(self.values, "values")
        target_values = _required_vec(self.target_values, "target_values")
        if len(values) != len(target_values):
            raise MemoryConsumerError(
                "values and target_values dimensions must match")
        allowed_actions = _action_tuple(self.allowed_actions, "allowed_actions")
        for name, value in (("request_id", request_id),
                            ("environment_id", environment_id),
                            ("values", values), ("target_values", target_values),
                            ("allowed_actions", allowed_actions)):
            object.__setattr__(self, name, value)

    def to_dict(self) -> dict[str, Any]:
        return {"request_id": self.request_id, "environment_id": self.environment_id,
                "values": list(self.values),
                "target_values": list(self.target_values),
                "allowed_actions": list(self.allowed_actions)}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "MemoryDecisionRequest":
        keys = {"request_id", "environment_id", "values", "target_values",
                "allowed_actions"}
        if not isinstance(value, Mapping) or set(value) != keys:
            raise MemoryConsumerError("decision request fields are invalid")
        return cls(value["request_id"], value["environment_id"], value["values"],
                   value["target_values"], value["allowed_actions"])


# ---------------------------------------------------------------------------
# MemoryUse
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class MemoryUse:
    """Frozen single-episode evidence use; always points to exactly one source."""
    episode_id: str
    source_event_id: str
    source_event_sha256: str
    action: int
    delta: tuple[float, ...]

    def __post_init__(self) -> None:
        episode_id = _text(self.episode_id, "episode_id")
        source_event_id = _text(self.source_event_id, "source_event_id")
        source_event_sha = _sha(self.source_event_sha256, "source_event_sha256", False)
        action = _int(self.action, "action")
        delta = _vec(self.delta, "delta", maximum=_MAX_ABS)
        for name, value in (("episode_id", episode_id),
                            ("source_event_id", source_event_id),
                            ("source_event_sha256", source_event_sha),
                            ("action", action), ("delta", delta)):
            object.__setattr__(self, name, value)

    def to_dict(self) -> dict[str, Any]:
        return {"episode_id": self.episode_id, "source_event_id": self.source_event_id,
                "source_event_sha256": self.source_event_sha256,
                "action": self.action, "delta": list(self.delta)}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "MemoryUse":
        keys = {"episode_id", "source_event_id", "source_event_sha256", "action", "delta"}
        if not isinstance(value, Mapping) or set(value) != keys:
            raise MemoryConsumerError("memory use fields are invalid")
        return cls(**dict(value))


# ---------------------------------------------------------------------------
# MemoryDecision
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class MemoryDecision:
    """Frozen pure-read decision; DECIDED only from supported in-environment memory."""
    decision_id: str
    request_id: str
    environment_id: str
    status: MemoryDecisionStatus
    chosen_action: Optional[int]
    predictions_by_action: Mapping[int, tuple[float, ...]]
    scores_by_action: Mapping[int, float]
    uses: tuple[MemoryUse, ...]
    reason: str

    def __post_init__(self) -> None:
        decision_id = _text(self.decision_id, "decision_id")
        request_id = _text(self.request_id, "request_id")
        environment_id = _text(self.environment_id, "environment_id")
        status = _enum(self.status, MemoryDecisionStatus, "status")
        reason = _text(self.reason, "reason")
        predictions_raw = _actions_int_keys(self.predictions_by_action,
                                            "predictions_by_action")
        scores_raw = _actions_int_keys(self.scores_by_action, "scores_by_action")
        predictions = MappingProxyType({
            action: _required_vec(vector, f"predictions_by_action.{action}",
                                  maximum=_MAX_PREDICT)
            for action, vector in predictions_raw.items()})
        scores = MappingProxyType({
            action: _scalar(value, f"scores_by_action.{action}",
                            maximum=_MAX_SCORE)
            for action, value in scores_raw.items()})
        chosen = None if self.chosen_action is None else _int(
            self.chosen_action, "chosen_action")
        uses = tuple(self.uses)
        if not all(isinstance(u, MemoryUse) for u in uses):
            raise MemoryConsumerError("uses must be MemoryUse objects")
        if status is MemoryDecisionStatus.DECIDED:
            if not predictions or set(predictions) != set(scores):
                raise MemoryConsumerError(
                    "DECIDED requires aligned non-empty prediction/score actions")
            dims = {len(v) for v in predictions.values()}
            if len(dims) != 1 or not next(iter(dims)):
                raise MemoryConsumerError(
                    "DECIDED prediction dimensions must be consistent")
            dim = next(iter(dims))
            if chosen is None or chosen not in predictions:
                raise MemoryConsumerError(
                    "DECIDED requires a chosen action in the supported set")
            if not uses:
                raise MemoryConsumerError("DECIDED requires non-empty uses")
            for use in uses:
                if use.action not in predictions:
                    raise MemoryConsumerError(
                        "memory use action is outside the supported set")
                if len(use.delta) != dim:
                    raise MemoryConsumerError(
                        "memory use delta dimension does not match predictions")
            if reason != DECISION_REASON_DECIDED:
                raise MemoryConsumerError("DECIDED reason is outside its value domain")
        else:
            if chosen is not None or predictions or scores or uses:
                raise MemoryConsumerError(
                    "ABSTAIN must carry no chosen action, predictions, scores or uses")
            if reason not in _ABSTAIN_REASONS:
                raise MemoryConsumerError("ABSTAIN reason is outside its value domain")
        for name, value in (("decision_id", decision_id), ("request_id", request_id),
                            ("environment_id", environment_id), ("status", status),
                            ("chosen_action", chosen), ("predictions_by_action", predictions),
                            ("scores_by_action", scores), ("uses", uses), ("reason", reason)):
            object.__setattr__(self, name, value)

    def to_dict(self) -> dict[str, Any]:
        return {"decision_id": self.decision_id, "request_id": self.request_id,
                "environment_id": self.environment_id, "status": self.status.value,
                "chosen_action": self.chosen_action,
                "predictions_by_action": {
                    str(action): list(vector)
                    for action, vector in sorted(self.predictions_by_action.items())},
                "scores_by_action": {
                    str(action): float(score)
                    for action, score in sorted(self.scores_by_action.items())},
                "uses": [use.to_dict() for use in self.uses],
                "reason": self.reason}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "MemoryDecision":
        keys = {"decision_id", "request_id", "environment_id", "status",
                "chosen_action", "predictions_by_action", "scores_by_action",
                "uses", "reason"}
        if not isinstance(value, Mapping) or set(value) != keys:
            raise MemoryConsumerError("memory decision fields are invalid")
        uses_value = value["uses"]
        if not isinstance(uses_value, (list, tuple)):
            raise MemoryConsumerError("memory decision uses must be a sequence")
        return cls(value["decision_id"], value["request_id"], value["environment_id"],
                   value["status"], value["chosen_action"],
                   value["predictions_by_action"], value["scores_by_action"],
                   tuple(MemoryUse.from_dict(item) for item in uses_value),
                   value["reason"])


# ---------------------------------------------------------------------------
# LedgerBoundMemoryConsumer
# ---------------------------------------------------------------------------
class LedgerBoundMemoryConsumer:
    """Bounded deterministic single-writer memory consumer over a P1 ledger.

    The consumer is a pure, module-level, wall-clock-free, random-free,
    callable-free, IO-free, subscribe-free, publish-free, credit-free,
    lease-free, ledger-read-only ``LedgerBoundMemoryConsumer``. Facts come
    only from a real ``PredictionLifecycleLedger`` instance's committed
    journal; arbitrary mappings are never ingested directly. Every
    ``payload_sha256``/``event_sha256`` is re-computed locally and every
    event must carry the configured ledger identity. Derived episodes are
    admitted only from qualified simulation ``outcome.settled`` events, and
    ``decide`` aggregates the arithmetic mean delta of the matching active
    in-environment episodes; with disabled memory, no matching active memory,
    a wrong environment, or an unsupported action the consumer returns a pure
    ABSTAIN and never falls back to a fixed default action. All internal
    mutable state is guarded by one reentrant lock; a successful write raises
    ``revision`` by exactly one and a raised exception leaves the visible
    state and revision unchanged.

    **Receipt retention (T28)**: receipts live in a bounded in-memory working
    set plus, when one is attached, a durable hash-chained archive. The only
    IO this class performs is on that archive, and only for receipts that have
    left the working set: ``attach_receipt_archive`` / ``read_receipt_anywhere``
    / ``_trim_receipts``. Everything else (ledger access, decisions, selection)
    remains pure and read-only.
    """

    SCHEMA = SCHEMA_VERSION

    def __init__(self, *, ledger_id: str, max_events: int = 2048,
                 max_episodes: int = 512, memory_enabled: bool = True,
                 consumer_id: str = "dn-memory-consumer-v1",
                 receipt_archive_path: Optional[str] = None,
                 receipt_working_set: Optional[int] = None) -> None:
        """Initialize an empty consumer bound to exactly one P1 ledger id.

        ``receipt_working_set`` bounds the in-memory receipt set (T28).  When a
        ``receipt_archive_path`` is attached, receipts that leave that working
        set are first appended to the durable hash-chained archive and only then
        dropped from memory, so no receipt is ever silently evicted and every
        receipt stays addressable by its original ledger sequence.  Without an
        archive the working set is ``max_events`` and the original refusal
        semantics are unchanged.
        """
        ledger_id = _required_text(ledger_id, "ledger_id")
        consumer_id = _required_text(consumer_id, "consumer_id")
        max_events = _int(max_events, "max_events", 1)
        if max_events > _MAX_EVENTS_HARD_LIMIT:
            raise MemoryConsumerError(
                f"max_events exceeds the hard limit {_MAX_EVENTS_HARD_LIMIT}")
        max_episodes = _int(max_episodes, "max_episodes", 1)
        if max_episodes > _MAX_EPISODES_HARD_LIMIT:
            raise MemoryConsumerError(
                f"max_episodes exceeds the hard limit {_MAX_EPISODES_HARD_LIMIT}")
        memory_enabled = _bool(memory_enabled, "memory_enabled")
        if receipt_working_set is not None:
            receipt_working_set = _int(receipt_working_set,
                                       "receipt_working_set", 1)
            if receipt_working_set > _MAX_EVENTS_HARD_LIMIT:
                raise MemoryConsumerError(
                    "receipt_working_set exceeds the hard limit "
                    f"{_MAX_EVENTS_HARD_LIMIT}")
        self.consumer_id = consumer_id
        self.ledger_id = ledger_id
        self.max_events = max_events
        self.max_episodes = max_episodes
        self._memory_enabled = memory_enabled
        self._revision = 0
        self._ordinal = 0
        self._ledger_head = 0
        self._receipts: dict[int, LedgerEventReceipt] = {}
        self._episodes: dict[str, LedgerMemoryEpisode] = {}
        # T28：有界 receipt 工作集 + 耐久归档（默认不启用归档，语义不变）。
        self._receipt_working_set = (
            max_events if receipt_working_set is None else receipt_working_set)
        self._receipt_archive: Optional[Any] = None
        self._receipt_archive_owned = False
        self._receipts_archived = 0
        self._receipt_archive_appends = 0
        self._receipt_archive_path: Optional[str] = (
            None if receipt_archive_path is None
            else os.fsdecode(os.fspath(receipt_archive_path)))
        self._lock = threading.RLock()

    # -- low-level helpers ---------------------------------------------------
    def _config_dict(self) -> dict[str, Any]:
        return {"consumer_id": self.consumer_id, "ledger_id": self.ledger_id,
                "max_events": self.max_events, "max_episodes": self.max_episodes,
                "memory_enabled": self._memory_enabled,
                # T28：内存工作集上界随快照走，否则 round-trip 会把策略丢掉。
                "receipt_working_set": self._receipt_working_set}

    # -- durable receipt archive (T28) ---------------------------------------
    @property
    def receipt_archive_path(self) -> Optional[str]:
        """Configured durable receipt archive path, or None (no archive)."""
        with self._lock:
            return self._receipt_archive_path

    @property
    def receipts_archived(self) -> int:
        """How many receipts have left the in-memory working set durably."""
        with self._lock:
            return self._receipts_archived

    @property
    def receipt_working_set(self) -> int:
        """Upper bound on the in-memory receipt set (a real memory budget)."""
        with self._lock:
            return self._receipt_working_set

    @property
    def receipt_memory_bound(self) -> int:
        """Real in-memory receipt bound for this consumer (a storage budget).

        ``receipt_working_set`` bounds the in-memory receipt set.  It is never
        silently enlarged: a receipt that leaves it is durable in the archive
        first, and an episode that binds to it resolves that binding from the
        archive by the same sequence.
        """
        with self._lock:
            return self._receipt_working_set

    def attach_receipt_archive(
            self, path: Optional[os.PathLike[str] | str] = None, *,
            expect_records: Optional[int] = None,
            expect_head_sha256: Optional[str] = None) -> "LedgerBoundMemoryConsumer":
        """Attach and verify the durable archive that receives evicted receipts.

        The chain is opened (and, when the caller declares a checkpoint head,
        checked against it) **before** any receipt is moved into it.  A failure
        raises ``MemoryConsumerError`` and leaves the consumer without an
        archive, so the next overflow refuses the write instead of dropping
        evidence.
        """
        with self._lock:
            target = path if path is not None else self._receipt_archive_path
            if target is None:
                raise MemoryConsumerError(
                    "attach_receipt_archive requires a path")
            target_str = os.fsdecode(os.fspath(target))
            try:
                archive = _GovernedReceiptArchive(
                    target_str, core_id=self.ledger_id, create=True,
                    expect_records=expect_records,
                    expect_head_sha256=expect_head_sha256)
            except _MemoryArchiveError as exc:
                raise MemoryConsumerError(str(exc)) from exc
            previous = self._receipt_archive
            previous_owned = self._receipt_archive_owned
            self._receipt_archive = archive
            self._receipt_archive_path = target_str
            self._receipt_archive_owned = True
            self._receipts_archived = archive.records
            if previous is not None and previous is not archive and previous_owned:
                try:
                    previous.close()
                except _MemoryArchiveError:
                    pass
        return self

    def close_receipt_archive(self) -> None:
        """Release the archive handle; the path and its chain are retained."""
        with self._lock:
            archive = self._receipt_archive
            self._receipt_archive = None
            if archive is not None and self._receipt_archive_owned:
                archive.close()
            self._receipt_archive_owned = False

    def _share_receipt_archive(self, archive: Any, path: str) -> None:
        """Attach an already-open archive handle owned by the caller.

        Used by the governed store after a snapshot restore: the store keeps
        the single writer handle (one owner per path) and the consumer only
        reads/writes through it.  The consumer must not close a shared handle.
        ``receipts_archived`` is re-derived from the handle for **this**
        consumer's ledger prefix (a watermarked view may hold fewer records).
        """
        with self._lock:
            previous = self._receipt_archive
            if previous is not None and previous is not archive and \
                    self._receipt_archive_owned:
                try:
                    previous.close()
                except _MemoryArchiveError:
                    pass
            self._receipt_archive = archive
            self._receipt_archive_path = path
            self._receipt_archive_owned = False
            self._receipts_archived = min(archive.records, self._ledger_head)

    def _archive_holds(self, sequence: int) -> bool:
        """Whether one sequence is already durable in the archive."""
        archive = self._receipt_archive
        if archive is None:
            return False
        return archive.has_receipt(sequence)

    def receipt_archive_status(self) -> dict[str, Any]:
        """Non-destructive receipt-retention diagnostics (never a full scan)."""
        with self._lock:
            archive = self._receipt_archive
            status: dict[str, Any] = {
                "enabled": archive is not None,
                "path": self._receipt_archive_path,
                "working_set_limit": self._receipt_working_set,
                "working_set": len(self._receipts),
                "archived": self._receipts_archived,
                "archive_appends": self._receipt_archive_appends,
                "window_start_sequence": (
                    None if not self._receipts else min(self._receipts)),
                "ledger_head": self._ledger_head,
            }
            if archive is not None:
                status.update({
                    "archive_records": archive.records,
                    "archive_size_bytes": archive.size_bytes,
                    "archive_last_record_sha256": archive.last_record_sha256,
                    "archive_torn_tail_recovered": archive.torn_tail_recovered,
                })
            return status

    def _archived_receipt(self, sequence: int) -> Optional[LedgerEventReceipt]:
        """Read one archived receipt by its original ledger sequence."""
        archive = self._receipt_archive
        if archive is None:
            return None
        entry = archive.read_receipt(sequence)
        if entry is None:
            return None
        try:
            receipt = LedgerEventReceipt.from_dict(entry)
        except MemoryConsumerError as exc:
            raise MemoryConsumerError(
                "archived receipt does not parse; refusing to serve it") from exc
        if receipt.ledger_sequence != sequence:
            raise MemoryConsumerError(
                "archived receipt sequence does not match its archive id")
        return receipt

    def _trim_receipts(self) -> int:
        """Move the oldest receipts into the archive, then drop them.

        Order is **archive first, drop second**: a receipt is only removed from
        memory once the archive provably holds it (either this call's fsync'd
        batch, or an earlier run's chain).  A failure here refuses the whole
        write and nothing is lost.  An episode that binds to an evicted receipt
        still binds through the archive by the same sequence, so the working
        set can stay bounded no matter how many episodes are retained.
        """
        archive = self._receipt_archive
        if archive is None or self._receipt_working_set <= 0:
            return 0
        excess = len(self._receipts) - self._receipt_working_set
        if excess <= 0:
            return 0
        stop = max(self._receipts) - self._receipt_working_set + 1
        ordered = sorted(sequence for sequence in self._receipts
                         if sequence < stop)
        if not ordered:
            return 0
        fresh = [sequence for sequence in ordered
                 if not self._archive_holds(sequence)]
        if fresh:
            batch = [(sequence, self._receipts[sequence].to_dict())
                     for sequence in fresh]
            try:
                receipt = archive.append_receipts(batch)
            except _MemoryArchiveError as exc:
                raise MemoryConsumerError(str(exc)) from exc
            if receipt.records != len(batch):
                raise MemoryConsumerError(
                    "receipt archive append did not confirm every record; "
                    "refusing to drop any in-memory receipt")
            self._receipt_archive_appends += 1
        # 丢弃之前逐条回读：每一条被丢弃的 receipt 都必须能**按它自己的序号**
        # 从归档里读回同样的 event_sha256，否则整次写入失败闭合（宁可拒绝，
        # 也不留下一段读不回来的证据）。读回走归档自己的 (store, id) 索引。
        for sequence in ordered:
            back = self._archived_receipt(sequence)
            if back is None or back.event_sha256 != \
                    self._receipts[sequence].event_sha256:
                raise MemoryConsumerError(
                    "a receipt could not be read back from the archive by its "
                    "own sequence; refusing to drop it from memory")
            del self._receipts[sequence]
        # 归档是按序号递增的连续前缀，因此"已归档条数"由归档自己的记录数决定
        # （每次累加批量大小会在重启重放时把已经归档的序号重复计入）。
        self._receipts_archived = max(self._receipts_archived,
                                      archive.records)
        if len(self._receipts) + self._receipts_archived != self._ledger_head:
            raise MemoryConsumerError(
                "receipt retention does not conserve the ledger prefix "
                f"(working_set={len(self._receipts)}, "
                f"archived={self._receipts_archived}, "
                f"ledger_head={self._ledger_head}); refusing a state that "
                "would hide evidence")
        return len(ordered)

    def _episode_id(self, ordinal: int, event: Mapping[str, Any]) -> str:
        return f"{self.consumer_id}:episode:{ordinal}:" + _digest({
            "consumer_id": self.consumer_id, "ordinal": ordinal,
            "source": {"event_id": event["event_id"],
                       "ledger_sequence": event["ledger_sequence"],
                       "event_sha256": event["event_sha256"]}})

    def _validate_journal_events(self, ledger_state: Any, journal: Any,
                                 *, require_hot_journal: bool = True) -> tuple[dict[str, Any], ...]:
        """Validate one complete event chain and return plain canonical events.

        The ordinary hot-journal path requires the ledger's retained window to
        begin at sequence 1. The explicit durable path supplies the ledger's
        complete read-only WAL view instead, so it may validate a truncated hot
        window while retaining every other chain, schema, identity, digest and
        tail requirement.
        """
        head = _int(ledger_state.ledger_sequence, "ledger_state.ledger_sequence")
        if head == 0:
            if journal or ledger_state.journal_hot_start_sequence != 0 or \
                    ledger_state.journal_tail_hash is not None:
                raise MemoryConsumerError(
                    "empty ledger requires an empty retained journal")
            return ()
        if not isinstance(journal, (tuple, list)) or len(journal) != head:
            raise MemoryConsumerError(
                "retained journal must be complete from sequence 1")
        if require_hot_journal and (ledger_state.journal_hot_start_sequence != 1 or \
                ledger_state.journal_hot_start_previous_hash is not None):
            raise MemoryConsumerError(
                "truncated hot journal is not admissible (sequence must start at 1)")
        expected_keys = frozenset({
            "schema", "protocol", "producer", "ledger_id", "event_id",
            "command_id", "operation_id", "event_type", "ledger_sequence",
            "clock_epoch", "previous_event_sha256", "payload", "payload_sha256",
            "event_sha256"})
        events: list[dict[str, Any]] = []
        seen_event_ids: set[str] = set()
        seen_event_shas: set[str] = set()
        expected_sequence = 1
        previous_sha: Optional[str] = None
        for raw in journal:
            if not isinstance(raw, Mapping):
                raise MemoryConsumerError("journal event must be a mapping")
            event = dict(raw)
            if set(event) != set(expected_keys):
                raise MemoryConsumerError("journal event fields are invalid")
            if event["schema"] != _P1_SCHEMA_VERSION or \
                    event["protocol"] != _P1_SCHEMA_VERSION or \
                    event["producer"] != _P1_PRODUCER:
                raise MemoryConsumerError("journal schema/protocol/producer is invalid")
            if event["ledger_id"] != self.ledger_id:
                raise MemoryConsumerError("journal ledger identity is invalid")
            event_id = _required_text(event["event_id"], "journal event_id")
            if event_id in seen_event_ids:
                raise MemoryConsumerError("journal event_id is reused")
            seen_event_ids.add(event_id)
            command_id = event["command_id"]
            operation_id = event["operation_id"]
            if command_id is not None:
                _text(command_id, "journal command_id")
            if operation_id is not None:
                _text(operation_id, "journal operation_id")
            event_type = _text(event["event_type"], "journal event_type")
            sequence = _int(event["ledger_sequence"], "journal ledger_sequence", 1)
            _int(event["clock_epoch"], "journal clock_epoch")
            if sequence != expected_sequence:
                raise MemoryConsumerError("journal sequences are not contiguous")
            previous = event["previous_event_sha256"]
            if sequence == 1:
                if previous is not None:
                    raise MemoryConsumerError(
                        "first journal event cannot carry a previous hash")
            else:
                _sha(previous, "journal previous_event_sha256", False)
                if previous != previous_sha:
                    raise MemoryConsumerError("journal previous hash chain is broken")
            payload = event["payload"]
            if not isinstance(payload, Mapping) or \
                    set(payload) != {"entry", "outcome", "disposition", "effect",
                                     "metadata"}:
                raise MemoryConsumerError("journal payload fields are invalid")
            payload_sha = _sha(event["payload_sha256"], "journal payload_sha256", False)
            if payload_sha != _digest(payload):
                raise MemoryConsumerError("journal payload hash mismatch")
            event_sha = _required_sha(event["event_sha256"], "journal event_sha256")
            if event_sha in seen_event_shas:
                raise MemoryConsumerError("journal event_sha256 is reused")
            seen_event_shas.add(event_sha)
            unsigned = dict(event)
            unsigned.pop("event_sha256", None)
            if event_sha != _digest(unsigned):
                raise MemoryConsumerError("journal event hash mismatch")
            events.append({"schema": event["schema"], "protocol": event["protocol"],
                           "producer": event["producer"], "ledger_id": event["ledger_id"],
                           "event_id": event_id, "command_id": command_id,
                           "operation_id": operation_id, "event_type": event_type,
                           "ledger_sequence": sequence, "clock_epoch": event["clock_epoch"],
                           "previous_event_sha256": previous, "payload": payload,
                           "payload_sha256": payload_sha, "event_sha256": event_sha})
            previous_sha = event_sha
            expected_sequence += 1
        if events[-1]["event_sha256"] != ledger_state.journal_tail_hash:
            raise MemoryConsumerError("journal tail hash does not match ledger state")
        return tuple(events)

    def _receipt_from_event(self, event: Mapping[str, Any]) -> LedgerEventReceipt:
        return LedgerEventReceipt(
            ledger_id=event["ledger_id"], event_id=event["event_id"],
            ledger_sequence=event["ledger_sequence"],
            event_sha256=event["event_sha256"],
            previous_event_sha256=event["previous_event_sha256"],
            event_type=event["event_type"], payload_sha256=event["payload_sha256"])

    @staticmethod
    def _safe_vec(x: Any, maximum: float = _MAX_ABS) -> Optional[tuple[float, ...]]:
        if x is None:
            return None
        try:
            return _vec(x, "payload vector", maximum=maximum)
        except MemoryConsumerError:
            return None

    def _episode_from_event(self, event: Mapping[str, Any],
                            ordinal: int) -> Optional[LedgerMemoryEpisode]:
        """Derive one episode from a qualified event, or ``None`` (receipt only).

        Admission requires the exact sim-only simulation overlay contract.
        Every other hash-verified event yields a receipt only.
        """
        if event["event_type"] != "outcome.settled":
            return None
        payload = event["payload"]
        entry = payload["entry"]
        outcome = payload["outcome"]
        disposition = payload["disposition"]
        effect = payload["effect"]
        if not isinstance(entry, Mapping) or not isinstance(outcome, Mapping):
            return None
        if not isinstance(disposition, Mapping) or not isinstance(effect, Mapping):
            return None
        simulation = (
            entry.get("source_scope") == "simulation"
            and entry.get("lifecycle_state") == "SETTLED_SIM"
            and outcome.get("source_scope") == "simulation"
            and outcome.get("sim_only") is True
            and outcome.get("raw_status") == "INCONCLUSIVE"
            and disposition.get("state_scope") == "sim_only"
            and disposition.get("effective_status") == "SETTLED_SIM"
            and disposition.get("kind") == "SIMULATION"
            and disposition.get("eligibility") == "ELIGIBLE"
            and effect.get("model_scope") == "simulation"
            and effect.get("effect_kind") == "SIMULATION_OVERLAY_UPDATE"
        )
        if not simulation:
            return None
        action = entry.get("action")
        if action is None:
            return None
        try:
            entry_action = _int(action, "episode action")
            effect_action = _int(effect.get("action"), "effect.action")
        except MemoryConsumerError:
            return None
        if effect_action != entry_action:
            return None
        observation = self._safe_vec(entry.get("observation"), _MAX_ABS)
        prediction = self._safe_vec(entry.get("prediction"), _MAX_ABS)
        outcome_values = self._safe_vec(outcome.get("values"), _MAX_ABS)
        overlay_delta = self._safe_vec(effect.get("overlay_delta"), _MAX_ABS)
        if observation is None or prediction is None or outcome_values is None:
            return None
        if not (len(observation) == len(prediction) == len(outcome_values)):
            return None
        delta = tuple(a - b for a, b in zip(outcome_values, observation))
        if overlay_delta is None or overlay_delta != delta:
            return None
        try:
            prediction_id = _required_text(entry.get("prediction_id"), "episode prediction_id")
            trace_id = _required_text(entry.get("trace_id"), "episode trace_id")
            environment_id = _required_text(entry.get("environment_id"),
                                            "episode environment_id")
        except MemoryConsumerError:
            return None
        return LedgerMemoryEpisode(
            episode_id=self._episode_id(ordinal, event),
            source_event_id=event["event_id"],
            source_ledger_sequence=event["ledger_sequence"],
            source_event_sha256=event["event_sha256"],
            prediction_id=prediction_id, trace_id=trace_id,
            environment_id=environment_id, action=entry_action,
            observation=observation, prediction=prediction,
            outcome=outcome_values, delta=delta,
            status=MemoryEpisodeStatus.ACTIVE)

    @staticmethod
    def _abstain(reason: str, consumer_id: str, request: "MemoryDecisionRequest",
                 ledger_head: int, revision: int) -> "MemoryDecision":
        return MemoryDecision(
            decision_id=consumer_id + ":decision:" + _digest({
                "consumer_id": consumer_id, "request_id": request.request_id,
                "environment_id": request.environment_id,
                "values": list(request.values),
                "target_values": list(request.target_values),
                "allowed_actions": list(request.allowed_actions),
                "ledger_head": ledger_head, "revision": revision,
                "status": MemoryDecisionStatus.ABSTAIN.value,
                "chosen_action": None, "reason": reason}),
            request_id=request.request_id,
            environment_id=request.environment_id,
            status=MemoryDecisionStatus.ABSTAIN, chosen_action=None,
            predictions_by_action=MappingProxyType({}), scores_by_action=MappingProxyType({}),
            uses=(), reason=reason)

    # -- public read-only state ---------------------------------------------
    @property
    def revision(self) -> int:
        with self._lock:
            return self._revision

    @property
    def ordinal(self) -> int:
        with self._lock:
            return self._ordinal

    @property
    def ledger_head(self) -> int:
        with self._lock:
            return self._ledger_head

    @property
    def memory_enabled(self) -> bool:
        with self._lock:
            return self._memory_enabled

    @property
    def receipt_count(self) -> int:
        with self._lock:
            return len(self._receipts)

    @property
    def episode_count(self) -> int:
        with self._lock:
            return len(self._episodes)

    @property
    def config(self) -> dict[str, Any]:
        with self._lock:
            return self._config_dict()

    @property
    def receipts(self) -> tuple[LedgerEventReceipt, ...]:
        with self._lock:
            return tuple(self._receipts[seq] for seq in sorted(self._receipts))

    @property
    def episodes(self) -> tuple[LedgerMemoryEpisode, ...]:
        with self._lock:
            ordered = sorted(self._episodes.values(),
                             key=lambda e: (e.source_ledger_sequence, e.episode_id))
            return tuple(ordered)

    # -- synchronization ----------------------------------------------------
    def _synchronize_events(self, events: tuple[dict[str, Any], ...],
                            ledger_head: Any) -> tuple[LedgerMemoryEpisode, ...]:
        """Commit one already-validated complete event chain atomically.

        T28：已经离开内存工作集的 receipt 从**耐久归档**里按原序号读回，
        因此"账本前缀从未改变"这一条仍然被**逐条**重新证明（不是靠计数），
        只是被证明的 receipt 可以在归档里而不在内存里。
        """
        head = _int(ledger_head, "ledger_state.ledger_sequence")
        if head < self._ledger_head:
            raise MemoryConsumerError("ledger head moved backwards; rejected")
        for seq in range(1, self._ledger_head + 1):
            event = events[seq - 1]
            existing = self._receipts.get(seq)
            if existing is None:
                # 已经离开工作集的 receipt 从归档里**按它自己的序号**读回；
                # 读不到就拒绝，绝不把"缺失"当成"没变"。
                if not self._archive_holds(seq):
                    raise MemoryConsumerError(
                        "retained receipt is missing from both the working set "
                        "and the durable archive")
                existing = self._archived_receipt(seq)
            if existing.event_id != event["event_id"] or \
                    existing.event_sha256 != event["event_sha256"]:
                raise MemoryConsumerError(
                    "ledger prefix changed; only strict suffixes are accepted")
        new_events = events[self._ledger_head:]
        if not new_events:
            return ()
        candidate_receipts = dict(self._receipts)
        candidate_episodes = dict(self._episodes)
        for event in new_events:
            candidate_receipts[event["ledger_sequence"]] = self._receipt_from_event(event)
        ordinal = self._ordinal
        new_episodes: list[LedgerMemoryEpisode] = []
        for event in new_events:
            episode = self._episode_from_event(event, ordinal + 1)
            if episode is None:
                continue
            if episode.episode_id in candidate_episodes:
                raise MemoryConsumerError(
                    "episode id collision; silent overwrite is refused")
            ordinal += 1
            candidate_episodes[episode.episode_id] = episode
            new_episodes.append(episode)
        if len(candidate_episodes) > self.max_episodes:
            raise MemoryConsumerError(
                f"episode capacity exceeded (max_episodes={self.max_episodes}); "
                "memory is never silently evicted")
        if len(candidate_receipts) > self.max_events and \
                self._receipt_archive is None:
            # Without a retention path the original refusal is unchanged: a
            # bounded working set that is full never silently evicts evidence.
            raise MemoryConsumerError(
                f"receipt capacity exceeded (max_events={self.max_events}); "
                "memory is never silently evicted")
        self._receipts = candidate_receipts
        self._episodes = candidate_episodes
        self._ordinal = ordinal
        self._ledger_head = head
        # T28：提交之后才把超出工作集的最旧 receipt 迁进归档。归档失败会在这里
        # 抛出，调用方（治理记忆存储）在替换任何状态之前就失败闭合；内存里的
        # receipt 一条都没丢。
        self._trim_receipts()
        self._revision += 1
        return tuple(new_episodes)

    def synchronize(self, ledger: Any) -> tuple[LedgerMemoryEpisode, ...]:
        """Synchronize memory from a real ``PredictionLifecycleLedger`` journal.

        Reads only ``ledger.read_journal_snapshot()`` and ``ledger.ledger_id``
        (never writes, subscribes to or dispatches the
        ledger). The retained journal must be the complete chain from sequence
        1 to the committed head; any empty-but-non-zero head, truncated hot
        journal, sequence gap/reorder, previous-hash break, schema/protocol or
        ledger-id mismatch, canonical payload/event digest mismatch, journal
        tail mismatch or duplicate sequence/event_id/event_sha is rejected with
        no state change. A re-synchronization over an unchanged event prefix is
        idempotent (no new receipts, episodes or revision); new events must be
        a strict suffix of an identical old prefix. Returns the newly admitted
        episodes of this call (empty for an idempotent re-sync).

        The ledger head and the hot journal are read as ONE atomic snapshot
        (``ledger.read_journal_snapshot()``). Two separate reads could observe
        a commit landing between them and then report a head/journal pair that
        never existed as an incomplete journal.
        """
        if not isinstance(ledger, _PredictionLifecycleLedger):
            raise MemoryConsumerError(
                "synchronize requires a PredictionLifecycleLedger instance")
        ledger_id = ledger.ledger_id
        if not isinstance(ledger_id, str) or ledger_id != self.ledger_id:
            raise MemoryConsumerError(
                "ledger identity does not match the configured ledger_id")
        ledger_state, journal = ledger.read_journal_snapshot()
        with self._lock:
            events = self._validate_journal_events(ledger_state, journal)
            return self._synchronize_events(events, ledger_state.ledger_sequence)

    def synchronize_durable(self, ledger: Any) -> tuple[LedgerMemoryEpisode, ...]:
        """Synchronize from the ledger's complete public read-only durable WAL.

        This explicit API never relaxes ``synchronize``: an ordinary truncated
        hot journal remains inadmissible there. The durable ledger itself owns
        and validates the WAL source; this consumer receives only its public
        complete canonical event view and independently revalidates that view
        before deriving any receipt or episode.

        The ledger head and the durable WAL are read as ONE atomic snapshot
        (``ledger.read_durable_snapshot()``), taken inside a single acquisition
        of the ledger's lock, which every commit also holds for its whole
        append-then-publish section. A commit therefore cannot land between the
        two views: the head/WAL pair this consumer validates always exists.
        Reading them with two separate calls could instead observe a commit in
        between, and the resulting one-event disagreement was reported as an
        incomplete journal even though the WAL was complete. Nothing about the
        validation itself is relaxed: a genuinely incomplete, gapped, reordered
        or tail-mismatched journal is still rejected.
        """
        if not isinstance(ledger, _PredictionLifecycleLedger):
            raise MemoryConsumerError(
                "synchronize_durable requires a PredictionLifecycleLedger instance")
        ledger_id = ledger.ledger_id
        if not isinstance(ledger_id, str) or ledger_id != self.ledger_id:
            raise MemoryConsumerError(
                "ledger identity does not match the configured ledger_id")
        try:
            ledger_state, durable_journal = ledger.read_durable_snapshot()
        except (_LedgerValidationError, OSError, ValueError) as exc:
            raise MemoryConsumerError(str(exc)) from exc
        with self._lock:
            events = self._validate_journal_events(
                ledger_state, durable_journal, require_hot_journal=False)
            return self._synchronize_events(events, ledger_state.ledger_sequence)

    # -- decision ------------------------------------------------------------
    def decide(self, request: MemoryDecisionRequest | Mapping[str, Any]) -> MemoryDecision:
        """Return one pure-read decision; never mutates consumer state.

        With disabled memory, no ACTIVE episode, a wrong environment, or an
        unsupported allowed action the consumer returns a pure ABSTAIN (no
        fixed default action). Otherwise each allowed action aggregates the
        arithmetic mean of the active same-environment episode deltas,
        ``prediction = request.values + mean_delta`` and
        ``score = sum(abs(prediction - request.target_values))``; the action
        with the minimum score (lowest action as tie-break) is chosen. ``uses``
        are ordered by ``(source_ledger_sequence, episode_id)``. This method is
        a pure read: it never bumps ``revision`` and never writes state.
        """
        if isinstance(request, MemoryDecisionRequest):
            req = request
        elif isinstance(request, Mapping):
            req = MemoryDecisionRequest.from_dict(request)
        else:
            raise MemoryConsumerError(
                "request must be a MemoryDecisionRequest or strict mapping")
        with self._lock:
            head = self._ledger_head
            rev = self._revision
            if not self._memory_enabled:
                return self._abstain(ABSTAIN_REASON_MEMORY_DISABLED,
                                     self.consumer_id, req, head, rev)
            active = tuple(e for e in self._episodes.values()
                           if e.status is MemoryEpisodeStatus.ACTIVE)
            if not active:
                return self._abstain(ABSTAIN_REASON_NO_ACTIVE_MEMORY,
                                     self.consumer_id, req, head, rev)
            in_environment = tuple(e for e in active
                                   if e.environment_id == req.environment_id)
            if not in_environment:
                return self._abstain(ABSTAIN_REASON_ENVIRONMENT_MISMATCH,
                                     self.consumer_id, req, head, rev)
            supports: dict[int, tuple[LedgerMemoryEpisode, ...]] = {}
            for action in req.allowed_actions:
                support = tuple(sorted(
                    (e for e in in_environment if e.action == action),
                    key=lambda e: (e.source_ledger_sequence, e.episode_id)))
                if not support:
                    return self._abstain(ABSTAIN_REASON_UNSUPPORTED_ACTION,
                                         self.consumer_id, req, head, rev)
                supports[action] = support
            predictions: dict[int, tuple[float, ...]] = {}
            scores: dict[int, float] = {}
            for action, group in supports.items():
                deltas = [e.delta for e in group]
                mean_delta = tuple(sum(d[i] for d in deltas) / len(deltas)
                                   for i in range(len(req.values)))
                prediction = tuple(value + mean
                                   for value, mean in zip(req.values, mean_delta))
                score = sum(abs(pred - target)
                            for pred, target in zip(prediction, req.target_values))
                predictions[action] = prediction
                scores[action] = float(score)
            chosen_action = min(supports, key=lambda action: (scores[action], action))
            used_episodes = tuple(sorted(
                (e for group in supports.values() for e in group),
                key=lambda e: (e.source_ledger_sequence, e.episode_id)))
            uses = tuple(MemoryUse(episode_id=e.episode_id,
                                   source_event_id=e.source_event_id,
                                   source_event_sha256=e.source_event_sha256,
                                   action=e.action, delta=e.delta)
                         for e in used_episodes)
            return MemoryDecision(
                decision_id=self.consumer_id + ":decision:" + _digest({
                    "consumer_id": self.consumer_id, "request_id": req.request_id,
                    "environment_id": req.environment_id,
                    "values": list(req.values),
                    "target_values": list(req.target_values),
                    "allowed_actions": list(req.allowed_actions),
                    "ledger_head": head, "revision": rev,
                    "status": MemoryDecisionStatus.DECIDED.value,
                    "chosen_action": chosen_action,
                    "predictions_by_action": {
                        str(action): list(vector)
                        for action, vector in sorted(predictions.items())},
                    "scores_by_action": {
                        str(action): float(score)
                        for action, score in sorted(scores.items())}}),
                request_id=req.request_id, environment_id=req.environment_id,
                status=MemoryDecisionStatus.DECIDED, chosen_action=chosen_action,
                predictions_by_action=MappingProxyType(
                    {action: tuple(vector) for action, vector in predictions.items()}),
                scores_by_action=MappingProxyType(
                    {action: float(score) for action, score in scores.items()}),
                uses=uses, reason=DECISION_REASON_DECIDED)

    # -- local writes --------------------------------------------------------
    def set_memory_enabled(self, value: bool) -> None:
        """Set the memory switch; strict bool, no implicit fallback.

        A successful write bumps ``revision`` by exactly one; an invalid type
        raises and leaves all visible state unchanged.
        """
        value = _bool(value, "value")
        with self._lock:
            self._memory_enabled = value
            self._revision += 1

    def revoke_episode(self, episode_id: str, actor: MemoryActorKind | str) -> LedgerMemoryEpisode:
        """Revoke one ACTIVE episode locally; only USER/VERIFIER may revoke.

        The ledger is never touched: ``status`` changes ACTIVE -> REVOKED only
        in this consumer's local episode store and ``revision`` raises by one.
        AGENT actors and repeat revocations are rejected with no state change.
        """
        episode_id = _required_text(episode_id, "episode_id")
        actor = _enum(actor, MemoryActorKind, "actor")
        if actor is MemoryActorKind.AGENT:
            raise MemoryConsumerError("AGENT cannot revoke a memory episode")
        with self._lock:
            episode = self._episodes.get(episode_id)
            if episode is None:
                raise MemoryConsumerError(f"unknown episode {episode_id}")
            if episode.status is not MemoryEpisodeStatus.ACTIVE:
                raise MemoryConsumerError("only ACTIVE episodes can be revoked")
            revoked = replace(episode, status=MemoryEpisodeStatus.REVOKED)
            self._episodes[episode_id] = revoked
            self._revision += 1
            return revoked

    # -- reads ---------------------------------------------------------------
    def read_receipt(self, ledger_sequence: int) -> Optional[LedgerEventReceipt]:
        """Return the receipt for one ledger sequence, or ``None`` when absent.

        Reads the in-memory working set only.  A receipt that left the working
        set is read through the durable archive with
        ``read_receipt_anywhere`` (the governed store exposes it as
        ``read_receipt``), so this method's contract is unchanged.
        """
        ledger_sequence = _int(ledger_sequence, "ledger_sequence", 1)
        with self._lock:
            return self._receipts.get(ledger_sequence)

    def read_receipt_anywhere(self, ledger_sequence: int
                              ) -> Optional[LedgerEventReceipt]:
        """Receipt for one ledger sequence: working set first, then archive.

        This is the T28 addressability guarantee: a receipt keeps its original
        id (the ledger sequence) after it leaves memory, so it is readable by
        that id for as long as the subject's data root exists.
        """
        ledger_sequence = _int(ledger_sequence, "ledger_sequence", 1)
        with self._lock:
            receipt = self._receipts.get(ledger_sequence)
            if receipt is not None:
                return receipt
            return self._archived_receipt(ledger_sequence)

    def read_episode(self, episode_id: str) -> Optional[LedgerMemoryEpisode]:
        """Return one episode by id, or ``None`` when absent."""
        episode_id = _required_text(episode_id, "episode_id")
        with self._lock:
            return self._episodes.get(episode_id)

    # -- serialization -------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        """Return a detached JSON snapshot of the consumer's bounded state.

        ``receipts`` is the in-memory working set and ``receipts_archived``
        counts the receipts already moved into the durable archive (T28); the
        two together always cover sequences ``1..ledger_head``.
        """
        with self._lock:
            return {
                "schema": self.SCHEMA, "version": 1,
                "consumer_id": self.consumer_id, "ledger_id": self.ledger_id,
                "config": self._config_dict(),
                "revision": self._revision, "ordinal": self._ordinal,
                "ledger_head": self._ledger_head,
                "receipts_archived": self._receipts_archived,
                "receipts": {str(seq): self._receipts[seq].to_dict()
                             for seq in sorted(self._receipts)},
                "episodes": {episode_id: self._episodes[episode_id].to_dict()
                             for episode_id in sorted(self._episodes)},
            }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any], *,
                  receipt_archive: Optional[Any] = None) -> "LedgerBoundMemoryConsumer":
        """Restore and strictly re-validate a snapshot; lock and state rebuilt.

        This is a syntactic/internal-consistency recovery of a trusted-source
        snapshot and does not re-prove where the snapshot came from; the real
        origin of any memory must still be validated through the next
        ``synchronize`` call over an actual ledger journal.

        ``receipt_archive`` (T28) supplies the durable archive handle when the
        snapshot's working set starts after an archived prefix; the boundary
        receipt is then read back by id and the chain link across the boundary
        is verified instead of being skipped.
        """
        if not isinstance(value, Mapping):
            raise MemoryConsumerError("consumer snapshot must be a mapping")
        expected_keys = frozenset({
            "schema", "version", "consumer_id", "ledger_id", "config",
            "revision", "ordinal", "ledger_head", "receipts", "episodes"})
        optional_keys = frozenset({"receipts_archived"})
        if set(value) - optional_keys != set(expected_keys):
            raise MemoryConsumerError("consumer snapshot fields are invalid")
        if value.get("schema") != cls.SCHEMA:
            raise MemoryConsumerError("consumer snapshot schema mismatch")
        if value.get("version") != 1:
            raise MemoryConsumerError("consumer snapshot version mismatch")
        consumer_id = _required_text(value.get("consumer_id"), "consumer_id")
        ledger_id = _required_text(value.get("ledger_id"), "ledger_id")
        config = value.get("config")
        if not isinstance(config, Mapping) or set(config) not in (
                {"consumer_id", "ledger_id", "max_events", "max_episodes",
                 "memory_enabled"},
                {"consumer_id", "ledger_id", "max_events", "max_episodes",
                 "memory_enabled", "receipt_working_set"}):
            raise MemoryConsumerError("consumer config fields are invalid")
        if config.get("consumer_id") != consumer_id or \
                config.get("ledger_id") != ledger_id:
            raise MemoryConsumerError("consumer config identity mismatch")
        revision = _int(value.get("revision"), "revision")
        ordinal = _int(value.get("ordinal"), "ordinal")
        ledger_head = _int(value.get("ledger_head"), "ledger_head")
        archived_count = _int(value.get("receipts_archived", 0),
                              "receipts_archived")
        if archived_count > ledger_head:
            raise MemoryConsumerError(
                "receipts_archived cannot exceed the synced ledger head")
        consumer = cls(ledger_id=ledger_id, consumer_id=consumer_id,
                       max_events=_required_int(config.get("max_events"),
                                                "max_events", 1),
                       max_episodes=_required_int(config.get("max_episodes"),
                                                  "max_episodes", 1),
                       memory_enabled=_required_bool(config.get("memory_enabled"),
                                                     "memory_enabled"),
                       receipt_working_set=(
                           _required_int(config.get("receipt_working_set"),
                                         "receipt_working_set", 1)
                           if "receipt_working_set" in config
                           else _required_int(config.get("max_events"),
                                              "max_events", 1)))
        consumer._revision = revision
        consumer._ordinal = ordinal
        consumer._ledger_head = ledger_head
        if receipt_archive is not None:
            consumer._share_receipt_archive(
                receipt_archive, consumer._receipt_archive_path or "")
        # The snapshot's own archived count is authoritative for this view: a
        # watermarked snapshot may cover fewer archived sequences than the
        # archive file holds.
        consumer._receipts_archived = archived_count
        if ledger_head == 0 and value.get("receipts"):
            raise MemoryConsumerError(
                "non-empty receipts require a non-zero ledger head")
        receipts_value = value.get("receipts")
        if not isinstance(receipts_value, Mapping):
            raise MemoryConsumerError("consumer receipts must be a mapping")
        receipts: dict[int, LedgerEventReceipt] = {}
        seen_event_ids: set[str] = set()
        seen_shas: set[str] = set()
        for key, item in receipts_value.items():
            receipt = LedgerEventReceipt.from_dict(item)
            if str(receipt.ledger_sequence) != key:
                raise MemoryConsumerError("receipt key does not match sequence")
            if receipt.ledger_sequence < 1 or receipt.ledger_sequence > ledger_head:
                raise MemoryConsumerError("receipt sequence is outside the synced head")
            if receipt.event_id in seen_event_ids or receipt.event_sha256 in seen_shas:
                raise MemoryConsumerError("receipt event identity is duplicated")
            seen_event_ids.add(receipt.event_id)
            seen_shas.add(receipt.event_sha256)
            receipts[receipt.ledger_sequence] = receipt
        if len(receipts) + archived_count != ledger_head:
            raise MemoryConsumerError(
                "receipts must number exactly ledger_head minus the archived "
                "count for the synced head")
        if receipts:
            sorted_seqs = sorted(receipts)
            expected_seqs = list(range(archived_count + 1, ledger_head + 1))
            if sorted_seqs != expected_seqs:
                raise MemoryConsumerError(
                    "receipts must cover the contiguous window after the "
                    "archived prefix")
            previous_sha: Optional[str] = None
            for seq in sorted_seqs:
                receipt = receipts[seq]
                if receipt.ledger_id != consumer.ledger_id:
                    raise MemoryConsumerError(
                        "receipt ledger identity does not match the consumer ledger_id")
                if seq == 1:
                    if receipt.previous_event_sha256 is not None:
                        raise MemoryConsumerError(
                            "first receipt cannot carry a previous event hash")
                elif previous_sha is None:
                    # T28：窗口从归档前缀之后开始（seq == archived_count + 1），
                    # 它要接的那条 receipt 在**归档**里，这里按 id 读回并校验链接，
                    # 而不是跳过——链条在任何窗口边界上都必须连续。
                    archived_previous = consumer._archived_receipt(seq - 1)
                    if archived_previous is None:
                        raise MemoryConsumerError(
                            "the receipt before the working-set window is not "
                            "readable from the durable archive")
                    if receipt.previous_event_sha256 != \
                            archived_previous.event_sha256:
                        raise MemoryConsumerError(
                            "receipt previous hash chain is broken at the "
                            "archive boundary")
                elif receipt.previous_event_sha256 != previous_sha:
                    raise MemoryConsumerError(
                        "receipt previous hash chain is broken")
                previous_sha = receipt.event_sha256
        if len(receipts) > consumer.receipt_working_set:
            # T28：内存工作集的上界是保留策略（真实内存预算），不是 max_events
            # ——max_events 只在上面的"无归档则拒绝"分支里作为原始封顶语义保留。
            raise MemoryConsumerError("receipts exceed the working set limit")
        episodes_value = value.get("episodes")
        if not isinstance(episodes_value, Mapping):
            raise MemoryConsumerError("consumer episodes must be a mapping")
        episodes: dict[str, LedgerMemoryEpisode] = {}
        for key, item in episodes_value.items():
            episode = LedgerMemoryEpisode.from_dict(item)
            if episode.episode_id != key:
                raise MemoryConsumerError("episode key does not match episode_id")
            receipt = receipts.get(episode.source_ledger_sequence)
            if receipt is None:
                # T28：该 receipt 可能已经迁进耐久归档；按原序号读回并逐字段
                # 校验绑定，而不是把"不在内存"当成"没有证据"。
                receipt = consumer._archived_receipt(
                    episode.source_ledger_sequence)
            if receipt is None or receipt.event_id != episode.source_event_id or \
                    receipt.event_sha256 != episode.source_event_sha256:
                raise MemoryConsumerError(
                    "episode does not bind to a retained ledger receipt")
            episodes[episode.episode_id] = episode
        if len(episodes) > consumer.max_episodes:
            raise MemoryConsumerError("episodes exceed max_episodes")
        if ordinal != len(episodes):
            raise MemoryConsumerError(
                "ordinal must equal the number of admitted episodes")
        consumer._receipts = receipts
        consumer._episodes = episodes
        return consumer


__all__ = [
    "SCHEMA_VERSION",
    "PRODUCER",
    "DECISION_REASON_DECIDED",
    "ABSTAIN_REASON_MEMORY_DISABLED",
    "ABSTAIN_REASON_NO_ACTIVE_MEMORY",
    "ABSTAIN_REASON_ENVIRONMENT_MISMATCH",
    "ABSTAIN_REASON_UNSUPPORTED_ACTION",
    "MemoryConsumerError",
    "MemoryEpisodeStatus",
    "MemoryDecisionStatus",
    "MemoryActorKind",
    "LedgerEventReceipt",
    "LedgerMemoryEpisode",
    "MemoryDecisionRequest",
    "MemoryUse",
    "MemoryDecision",
    "LedgerBoundMemoryConsumer",
]
