"""DN-Growth ledger-bound memory consumer (CANDIDATE / INFRASTRUCTURE_ONLY slice).

THIS MODULE IS A CANDIDATE / INFRASTRUCTURE-ONLY LEDGER-BOUND
MEMORY-CONSUMPTION SLICE. By itself it is NOT PRODUCTION E2E, NOT open-world
adaptation, NOT a general body, NOT
digital life, NOT consciousness, NOT personality transfer, and NOT 通用智能
evidence. It is NOT a fact source: every fact is derived exclusively from
the already-committed, canonical P1 ``p1-ledger-v8`` journal (``entry``,
``outcome``, ``disposition``, ``effect``, ``metadata`` and the canonical
``payload_sha256``/``event_sha256`` digests are re-verified locally before
they are consumed). ``LedgerBoundMemoryConsumer`` only reads a
``PredictionLifecycleLedger`` instance (``ledger.journal`` /
``ledger.ledger_state`` / ``ledger.ledger_id``) and never writes to,
subscribes to, or dispatches the ledger; it holds no executor, no publish
gate, no credit, no resource lease, no wall clock and no randomness.

Scope: provide a FINITE, deterministic, ledger-bound consumer for both the
original isolated simulation facts and v8 runtime VERIFIED facts. Runtime
admission requires a hash-bound BodyOutcome and independent verifier identity;
TaskAgent can persist, restore and use these episodes to gate/select the next
real file action through the main.py production-task mode.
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
import threading
from dataclasses import dataclass, replace
from enum import Enum
from types import MappingProxyType
from typing import Any, Mapping, Optional

from p1_ledger_core import (
    LedgerValidationError as _LedgerValidationError,
    PredictionLifecycleLedger as _PredictionLifecycleLedger,
)
# The public P1 ledger type is used only for isinstance checks plus read-only
# ledger.journal/ledger.ledger_state/ledger.ledger_id access; private P1
# functions and private WAL helpers are never used here.

SCHEMA_VERSION = "dn-memory-consumer-v1"
PRODUCER = "dn_memory_consumer"
_P1_SCHEMA_VERSION = "p1-ledger-v8"      # the only P1 schema/protocol read here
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
    on every deserialization). Runtime episodes additionally require a complete
    independently verified P1 evidence contract; simulation episodes retain the
    original sim-only overlay semantics and remain separate from runtime facts.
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
    source_scope: str = "simulation"
    verifier_id: Optional[str] = None
    verifier_version: Optional[str] = None
    evidence_sha256: Optional[str] = None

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
        source_scope = _text(self.source_scope, "source_scope")
        if source_scope not in {"simulation", "runtime"}:
            raise MemoryConsumerError("source_scope is unsupported")
        verifier_id = _text(self.verifier_id, "verifier_id", optional=True)
        verifier_version = _text(self.verifier_version, "verifier_version", optional=True)
        evidence_sha256 = _sha(self.evidence_sha256, "evidence_sha256", optional=True)
        if source_scope == "runtime" and (not verifier_id or not verifier_version or not evidence_sha256):
            raise MemoryConsumerError("runtime memory episode requires verifier evidence")
        if source_scope == "simulation" and any(value is not None for value in (verifier_id, verifier_version, evidence_sha256)):
            raise MemoryConsumerError("simulation episode cannot carry runtime verifier evidence")
        for name, value in (("episode_id", episode_id),
                            ("source_event_id", source_event_id),
                            ("source_ledger_sequence", source_ledger_sequence),
                            ("source_event_sha256", source_event_sha),
                            ("prediction_id", prediction_id), ("trace_id", trace_id),
                            ("environment_id", environment_id), ("action", action),
                            ("observation", observation), ("prediction", prediction),
                            ("outcome", outcome), ("delta", delta), ("status", status),
                            ("source_scope", source_scope), ("verifier_id", verifier_id),
                            ("verifier_version", verifier_version), ("evidence_sha256", evidence_sha256)):
            object.__setattr__(self, name, value)

    def to_dict(self) -> dict[str, Any]:
        result = {"episode_id": self.episode_id, "source_event_id": self.source_event_id,
                  "source_ledger_sequence": self.source_ledger_sequence,
                  "source_event_sha256": self.source_event_sha256,
                  "prediction_id": self.prediction_id, "trace_id": self.trace_id,
                  "environment_id": self.environment_id, "action": self.action,
                  "observation": list(self.observation),
                  "prediction": list(self.prediction), "outcome": list(self.outcome),
                  "delta": list(self.delta), "status": self.status.value}
        if self.source_scope == "runtime":
            result.update({"source_scope": self.source_scope, "verifier_id": self.verifier_id,
                           "verifier_version": self.verifier_version,
                           "evidence_sha256": self.evidence_sha256})
        return result

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "LedgerMemoryEpisode":
        base = {"episode_id", "source_event_id", "source_ledger_sequence",
                "source_event_sha256", "prediction_id", "trace_id",
                "environment_id", "action", "observation", "prediction",
                "outcome", "delta", "status"}
        runtime = base | {"source_scope", "verifier_id", "verifier_version", "evidence_sha256"}
        allowed_shapes = {frozenset(base), frozenset(runtime)}
        if not isinstance(value, Mapping) or frozenset(value) not in allowed_shapes:
            raise MemoryConsumerError("memory episode fields are invalid")
        data = dict(value)
        if set(value) == base:
            data["source_scope"] = "simulation"
        return cls(**data)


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
    """

    SCHEMA = SCHEMA_VERSION

    def __init__(self, *, ledger_id: str, max_events: int = 2048,
                 max_episodes: int = 512, memory_enabled: bool = True,
                 consumer_id: str = "dn-memory-consumer-v1") -> None:
        """Initialize an empty consumer bound to exactly one P1 ledger id."""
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
        self._lock = threading.RLock()

    # -- low-level helpers ---------------------------------------------------
    def _config_dict(self) -> dict[str, Any]:
        return {"consumer_id": self.consumer_id, "ledger_id": self.ledger_id,
                "max_events": self.max_events, "max_episodes": self.max_episodes,
                "memory_enabled": self._memory_enabled}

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

        Admission requires an ``outcome.settled`` event whose payload is a legal
        mapping whose entry/outcome/disposition/effect carry the exact sim-only
        simulation overlay semantics: entry/outcome ``source_scope="simulation"``,
        entry ``lifecycle_state=="SETTLED_SIM"``, ``outcome.sim_only is True``,
        ``outcome.raw_status=="INCONCLUSIVE"`` with non-empty values, a non-None
        action with non-empty observation/prediction, ``state_scope="sim_only"``
        with disposition ``effective_status=="SETTLED_SIM"``, ``kind=="SIMULATION"``
        and ``eligibility=="ELIGIBLE"``, model scope ``"simulation"``, effect kind
        ``"SIMULATION_OVERLAY_UPDATE"`` and the matching simulation effect:
        ``effect.action`` must be the same strict integer as ``entry.action`` and
        ``effect.overlay_delta`` must be a finite vector of the same dimension
        whose values are element-wise exactly equal to
        ``outcome.values - entry.observation`` (the same values as
        ``LedgerMemoryEpisode.delta``). Every other hash-verified event --
        including one whose disposition or entry lifecycle disagrees with the
        settled-simulation contract, or whose effect disagrees with the episode
        arithmetic -- yields a receipt only. Never raises: non-qualifying but
        hash-verified events are simply not admitted as episodes.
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
        entry_scope = entry.get("source_scope")
        outcome_scope = outcome.get("source_scope")
        if entry_scope == "runtime" and outcome_scope == "runtime":
            if entry.get("lifecycle_state") != "RUNTIME_VERIFIED" \
                    or outcome.get("raw_status") != "VERIFIED" \
                    or outcome.get("sim_only") is not False:
                return None
            if disposition.get("effective_status") != "RUNTIME_VERIFIED" \
                    or disposition.get("kind") != "RUNTIME_VERIFICATION" \
                    or disposition.get("state_scope") != "runtime" \
                    or disposition.get("eligibility") != "ELIGIBLE":
                return None
            evidence = outcome.get("evidence")
            if not isinstance(evidence, Mapping):
                return None
            required = {"task_id", "outcome_id", "reason", "action_id", "environment_id",
                        "environment_version", "parameter_hash", "prediction", "action_code",
                        "action_space_ref", "action_parameters", "verifier_id",
                        "verifier_version", "evidence_refs", "verified_status",
                        "body_outcome", "body_outcome_sha256", "evidence_sha256"}
            if set(evidence) != required or evidence.get("verified_status") != "VERIFIED":
                return None
            refs = evidence.get("evidence_refs")
            if not isinstance(refs, (list, tuple)) or not refs or len(set(refs)) != len(refs) \
                    or any(not isinstance(ref, str) or not ref for ref in refs):
                return None
            if evidence.get("action_id") != entry.get("refs", {}).get("action_id") \
                    or tuple(evidence.get("prediction", ()) or ()) != tuple(entry.get("prediction", ()) or ()) \
                    or evidence.get("action_code") != entry.get("action") \
                    or evidence.get("environment_id") != entry.get("environment_id") \
                    or evidence.get("environment_version") != entry.get("refs", {}).get("environment_version") \
                    or evidence.get("action_space_ref") is None \
                    or not isinstance(evidence.get("action_parameters"), Mapping):
                return None
            body = evidence.get("body_outcome")
            if not isinstance(body, Mapping) or evidence.get("body_outcome_sha256") != _digest(body):
                return None
            verification = body.get("verification_result")
            if (body.get("prediction_id") != entry.get("prediction_id")
                    or body.get("action_id") != evidence.get("action_id")
                    or body.get("execution_status") != "VERIFIED"
                    or body.get("parameter_hash") != evidence.get("parameter_hash")
                    or not isinstance(verification, Mapping)
                    or verification.get("status") != "VERIFIED"
                    or verification.get("verifier_id") != evidence.get("verifier_id")
                    or verification.get("verifier_version") != evidence.get("verifier_version")
                    or tuple(verification.get("evidence_refs", ())) != tuple(refs)
                    or tuple(body.get("resource_delta", {}).get("observation_values") or ())
                       != tuple(outcome.get("values", ()) or ())):
                return None
            evidence_unsigned = {key: value for key, value in evidence.items()
                                 if key != "evidence_sha256"}
            if evidence.get("evidence_sha256") != _digest(evidence_unsigned):
                return None
            verifier_id = _required_text(evidence.get("verifier_id"), "verifier_id")
            verifier_version = _required_text(evidence.get("verifier_version"), "verifier_version")
            evidence_sha = _required_sha(evidence.get("evidence_sha256"), "evidence_sha256")
            action = entry.get("action")
            observation = self._safe_vec(entry.get("observation"), _MAX_ABS)
            prediction = self._safe_vec(entry.get("prediction"), _MAX_ABS)
            outcome_values = self._safe_vec(outcome.get("values"), _MAX_ABS)
            if action is None or observation is None or prediction is None or outcome_values is None:
                return None
            if not (len(observation) == len(prediction) == len(outcome_values)):
                return None
            try:
                prediction_id = _required_text(entry.get("prediction_id"), "prediction_id")
                trace_id = _required_text(entry.get("trace_id"), "trace_id")
                environment_id = _required_text(entry.get("environment_id"), "environment_id")
                entry_action = _int(action, "episode action")
            except MemoryConsumerError:
                return None
            delta = tuple(a - b for a, b in zip(outcome_values, observation))
            return LedgerMemoryEpisode(
                episode_id=self._episode_id(ordinal, event),
                source_event_id=event["event_id"], source_ledger_sequence=event["ledger_sequence"],
                source_event_sha256=event["event_sha256"], prediction_id=prediction_id,
                trace_id=trace_id, environment_id=environment_id, action=entry_action,
                observation=observation, prediction=prediction, outcome=outcome_values,
                delta=delta, status=MemoryEpisodeStatus.ACTIVE, source_scope="runtime",
                verifier_id=verifier_id, verifier_version=verifier_version,
                evidence_sha256=evidence_sha)
        if entry_scope != "simulation":
            return None
        if entry.get("lifecycle_state") != "SETTLED_SIM":
            return None
        if outcome_scope != "simulation":
            return None
        if outcome.get("sim_only") is not True:
            return None
        if outcome.get("raw_status") != "INCONCLUSIVE":
            return None
        action = entry.get("action")
        if action is None:
            return None
        if disposition.get("state_scope") != "sim_only":
            return None
        if disposition.get("effective_status") != "SETTLED_SIM" or \
                disposition.get("kind") != "SIMULATION" or \
                disposition.get("eligibility") != "ELIGIBLE":
            return None
        if effect.get("model_scope") != "simulation":
            return None
        if effect.get("effect_kind") != "SIMULATION_OVERLAY_UPDATE":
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
        if observation is None or prediction is None or outcome_values is None \
                or overlay_delta is None:
            return None
        if not (len(observation) == len(prediction) == len(outcome_values)
                == len(overlay_delta)):
            return None
        delta = tuple(a - b for a, b in zip(outcome_values, observation))
        if overlay_delta != delta:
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
        """Commit one already-validated complete event chain atomically."""
        head = _int(ledger_head, "ledger_state.ledger_sequence")
        if head < self._ledger_head:
            raise MemoryConsumerError("ledger head moved backwards; rejected")
        for seq in range(1, self._ledger_head + 1):
            existing = self._receipts.get(seq)
            event = events[seq - 1]
            if existing is None or existing.event_id != event["event_id"] or \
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
        if len(candidate_receipts) > self.max_events:
            raise MemoryConsumerError(
                f"receipt capacity exceeded (max_events={self.max_events}); "
                "memory is never silently evicted")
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
        self._receipts = candidate_receipts
        self._episodes = candidate_episodes
        self._ordinal = ordinal
        self._ledger_head = head
        self._revision += 1
        return tuple(new_episodes)

    def synchronize(self, ledger: Any) -> tuple[LedgerMemoryEpisode, ...]:
        """Synchronize memory from a real ``PredictionLifecycleLedger`` journal.

        Reads only ``ledger.journal``, ``ledger.ledger_state`` and
        ``ledger.ledger_id`` (never writes, subscribes to or dispatches the
        ledger). The retained journal must be the complete chain from sequence
        1 to the committed head; any empty-but-non-zero head, truncated hot
        journal, sequence gap/reorder, previous-hash break, schema/protocol or
        ledger-id mismatch, canonical payload/event digest mismatch, journal
        tail mismatch or duplicate sequence/event_id/event_sha is rejected with
        no state change. A re-synchronization over an unchanged event prefix is
        idempotent (no new receipts, episodes or revision); new events must be
        a strict suffix of an identical old prefix. Returns the newly admitted
        episodes of this call (empty for an idempotent re-sync).
        """
        if not isinstance(ledger, _PredictionLifecycleLedger):
            raise MemoryConsumerError(
                "synchronize requires a PredictionLifecycleLedger instance")
        ledger_id = ledger.ledger_id
        if not isinstance(ledger_id, str) or ledger_id != self.ledger_id:
            raise MemoryConsumerError(
                "ledger identity does not match the configured ledger_id")
        ledger_state = ledger.ledger_state
        journal = ledger.journal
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
        """
        if not isinstance(ledger, _PredictionLifecycleLedger):
            raise MemoryConsumerError(
                "synchronize_durable requires a PredictionLifecycleLedger instance")
        ledger_id = ledger.ledger_id
        if not isinstance(ledger_id, str) or ledger_id != self.ledger_id:
            raise MemoryConsumerError(
                "ledger identity does not match the configured ledger_id")
        try:
            ledger_state = ledger.ledger_state
            durable_journal = ledger.read_durable_journal()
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
        """Return the receipt for one ledger sequence, or ``None`` when absent."""
        ledger_sequence = _int(ledger_sequence, "ledger_sequence", 1)
        with self._lock:
            return self._receipts.get(ledger_sequence)

    def read_episode(self, episode_id: str) -> Optional[LedgerMemoryEpisode]:
        """Return one episode by id, or ``None`` when absent."""
        episode_id = _required_text(episode_id, "episode_id")
        with self._lock:
            return self._episodes.get(episode_id)

    # -- serialization -------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        """Return a detached JSON snapshot of the consumer's bounded state."""
        with self._lock:
            return {
                "schema": self.SCHEMA, "version": 1,
                "consumer_id": self.consumer_id, "ledger_id": self.ledger_id,
                "config": self._config_dict(),
                "revision": self._revision, "ordinal": self._ordinal,
                "ledger_head": self._ledger_head,
                "receipts": {str(seq): self._receipts[seq].to_dict()
                             for seq in sorted(self._receipts)},
                "episodes": {episode_id: self._episodes[episode_id].to_dict()
                             for episode_id in sorted(self._episodes)},
            }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "LedgerBoundMemoryConsumer":
        """Restore and strictly re-validate a snapshot; lock and state rebuilt.

        This is a syntactic/internal-consistency recovery of a trusted-source
        snapshot and does not re-prove where the snapshot came from; the real
        origin of any memory must still be validated through the next
        ``synchronize`` call over an actual ledger journal.
        """
        if not isinstance(value, Mapping):
            raise MemoryConsumerError("consumer snapshot must be a mapping")
        expected_keys = frozenset({
            "schema", "version", "consumer_id", "ledger_id", "config",
            "revision", "ordinal", "ledger_head", "receipts", "episodes"})
        if set(value) != set(expected_keys):
            raise MemoryConsumerError("consumer snapshot fields are invalid")
        if value.get("schema") != cls.SCHEMA:
            raise MemoryConsumerError("consumer snapshot schema mismatch")
        if value.get("version") != 1:
            raise MemoryConsumerError("consumer snapshot version mismatch")
        consumer_id = _required_text(value.get("consumer_id"), "consumer_id")
        ledger_id = _required_text(value.get("ledger_id"), "ledger_id")
        config = value.get("config")
        if not isinstance(config, Mapping) or set(config) != {
                "consumer_id", "ledger_id", "max_events", "max_episodes",
                "memory_enabled"}:
            raise MemoryConsumerError("consumer config fields are invalid")
        if config.get("consumer_id") != consumer_id or \
                config.get("ledger_id") != ledger_id:
            raise MemoryConsumerError("consumer config identity mismatch")
        revision = _int(value.get("revision"), "revision")
        ordinal = _int(value.get("ordinal"), "ordinal")
        ledger_head = _int(value.get("ledger_head"), "ledger_head")
        consumer = cls(ledger_id=ledger_id, consumer_id=consumer_id,
                       max_events=_required_int(config.get("max_events"),
                                                "max_events", 1),
                       max_episodes=_required_int(config.get("max_episodes"),
                                                  "max_episodes", 1),
                       memory_enabled=_required_bool(config.get("memory_enabled"),
                                                     "memory_enabled"))
        consumer._revision = revision
        consumer._ordinal = ordinal
        consumer._ledger_head = ledger_head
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
        if len(receipts) != ledger_head:
            raise MemoryConsumerError(
                "receipts must number exactly ledger_head for the synced head")
        if receipts:
            sorted_seqs = sorted(receipts)
            if sorted_seqs != list(range(1, ledger_head + 1)):
                raise MemoryConsumerError(
                    "receipts must cover sequences 1..ledger_head contiguously")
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
                elif receipt.previous_event_sha256 != previous_sha:
                    raise MemoryConsumerError(
                        "receipt previous hash chain is broken")
                previous_sha = receipt.event_sha256
        if len(receipts) > consumer.max_events:
            raise MemoryConsumerError("receipts exceed max_events")
        episodes_value = value.get("episodes")
        if not isinstance(episodes_value, Mapping):
            raise MemoryConsumerError("consumer episodes must be a mapping")
        episodes: dict[str, LedgerMemoryEpisode] = {}
        for key, item in episodes_value.items():
            episode = LedgerMemoryEpisode.from_dict(item)
            if episode.episode_id != key:
                raise MemoryConsumerError("episode key does not match episode_id")
            receipt = receipts.get(episode.source_ledger_sequence)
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