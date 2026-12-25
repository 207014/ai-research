"""DN-Growth ledger-bound memory governance (CANDIDATE / INFRASTRUCTURE_ONLY slice).

THIS MODULE IS A CANDIDATE / INFRASTRUCTURE-ONLY SIMULATION-ONLY OFFLINE
MEMORY-GOVERNANCE SLICE. It is NOT production E2E, NOT a real body, NOT
digital life, NOT consciousness, NOT personality transfer, and NOT 通用智能
evidence. It is NOT a fact source: every governed fact is derived exclusively
from the already-committed canonical P1 ``p1-ledger-v7`` journal through the
public ledger-bound memory consumer surface (``LedgerBoundMemoryConsumer``
and its frozen public objects); this module never writes to, subscribes to,
or dispatches the ledger and it holds no executor, no publish gate, no
credit, no resource lease, no wall clock and no randomness.

Scope of this batch: prove a FINITE, deterministic, offline, local candidate
governance slice over real sim-only ledger memory -- per-record governance
status (``ACTIVE``/``QUARANTINED``/``REVOKED``/``EXPIRED``/``DELETED``/
``CONFLICT_OPEN``/``SUPERSEDED``), caller-supplied ``GovernanceClock`` and
``TTLPolicy`` with a ``NO_TTL`` default and fail-closed epoch/tick
discontinuity handling, ``USER``/``VERIFIER``-only revocation and local
deletion with minimal receipts that never claim ledger-fact deletion
(``source_ledger_fact_retained`` is always ``True``), an open-conflict rule
that marks exactly-opposite independent same-domain deltas ``CONFLICT_OPEN``
and refuses to average or vote them, and a fixed
``governed-experience-selection-v1`` funnel whose ``replay_hash`` and
decision/selection ids are byte-identical for identical inputs, clock and
holdout parameters (same release of records, same environment/permission
scope, TTL eligibility, holdout exclusion and per-action deterministic mean
delta with the lowest action id as tie-break). This slice deliberately does
NOT claim real-world adaptation, digital life, consciousness or 通用智能; it
cannot originate a model, publish anything, delete a ledger fact, or execute
a real action.

The store is replay deterministic and single-writer locked: ids derive only
from canonical SHA-256 digests (never randomness, wall clocks or ``hash()``);
every public dataclass is frozen with deeply frozen nested containers;
``to_dict``/``from_dict`` round-trip strictly (closed field sets, rejection
of NaN/Inf/unknown enums/dimension mistakes/duplicated identities/out-of-
bound numerics/forged sources); capacity overflow refuses the whole operation
instead of silently evicting; and any raised exception leaves ``revision``,
``records`` and ``receipts`` unchanged.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import threading
from dataclasses import dataclass, replace
from enum import Enum
from types import MappingProxyType
from typing import Any, Mapping, Optional

from xiaomeng.core.p1_ledger import PredictionLifecycleLedger as _PredictionLifecycleLedger
from .archive import (GovernedReceiptArchive,
                      GovernedReceiptArchive as _GovernedReceiptArchive,
                      MemoryArchiveError,
                      MemoryArchiveError as _MemoryArchiveError,
                      default_receipt_archive_path)
from .consumer import (LedgerBoundMemoryConsumer as _LedgerBoundMemoryConsumer,
                       LedgerEventReceipt, LedgerMemoryEpisode,
                       MemoryConsumerError as _MemoryConsumerError)
from .governance_journal import (
    GOVERNANCE_JOURNAL_MAGIC as _JOURNAL_FILE_MAGIC,
    GovernanceJournalError as _GovernanceJournalError,
    GovernanceJournalIOError as _GovernanceJournalIOError,
    GovernanceStateJournal as _GovernanceStateJournal,
    JOURNAL_PRODUCER as _JOURNAL_PRODUCER,
    JOURNAL_PROTOCOL as _JOURNAL_PROTOCOL,
    JOURNAL_SCHEMA as _JOURNAL_SCHEMA,
)
# The public P1 ledger type is used only for isinstance checks plus read-only
# ledger.journal/ledger.ledger_state/ledger.ledger_id access; private P1
# helpers and private WAL helpers are never used here. The consumer surface is
# the only derivation path used for governed records; private consumer helpers
# are never imported and the ledger fact source is never copied. The
# independent ``GovernanceStateJournal`` primitive (dn_memory_governance_journal)
# is the only durable governance journal; this module never writes to, or even
# imports, a P1 WAL module.

SCHEMA_VERSION = "dn-memory-governance-v1"
PRODUCER = "dn_memory_governance"
FUNNEL_VERSION = "governed-experience-selection-v1"
_DEFAULT_NO_TTL_POLICY_ID = "ttl:no_ttl"
_CONSUMER_ID = "dn-memory-consumer-v1"

# Durable governance journal defaults. The journal is an independent path/lock/
# schema append-only store; it is never the P1 WAL and never a P1 fact source.
_DEFAULT_JOURNAL_MAX_BYTES = 4 * 1024 * 1024
_DURABLE_STATE_SCHEMA = "dn-memory-governance-durable-state-v1"
_MAX_JOURNAL_FRAME_BODY_BYTES = 64 * 1024 * 1024

_MODULE_LIMIT_MSG = (
    "CANDIDATE/INFRASTRUCTURE_ONLY simulation-only offline memory-governance "
    "slice: not production E2E, not a real body, not digital life, not "
    "consciousness, not personality transfer, not 通用智能 evidence; not a fact "
    "source, not a publish gate, not an executor, and never a claim that the "
    "original ledger fact was deleted"
)

_MAX_ABS = 1_000_000.0          # vector component bound (matches P1 _MAX_ABS)
_MAX_PREDICT = 2_000_000.0      # derived prediction component bound
_MAX_SCORE = 1e15               # bounded decision score (finite, non-negative)
_MAX_EVENTS_HARD_LIMIT = 4096
_MAX_RECORDS_HARD_LIMIT = 1024
_MAX_SELECTION_AUDITS = _MAX_EVENTS_HARD_LIMIT

# Fixed controlled reasons for the governed funnel. ABSTAIN reasons are exactly
# this closed set; DECIDED uses exactly the single decided reason. Never derived
# from wall clocks, random draws, rewards, credits, counts, or LLM
# probabilities.
GOVERNED_REASON_DECIDED = "governed_memory_supported_decision"
ABSTAIN_REASON_MEMORY_DISABLED = "memory_disabled"
ABSTAIN_REASON_NO_ACTIVE_MEMORY = "no_active_memory"
ABSTAIN_REASON_ENVIRONMENT_MISMATCH = "environment_mismatch"
ABSTAIN_REASON_PERMISSION_SCOPE_MISMATCH = "permission_scope_mismatch"
ABSTAIN_REASON_UNSUPPORTED_ACTION = "unsupported_action"
ABSTAIN_REASON_HOLDOUT_BLOCKED = "holdout_blocked"
ABSTAIN_REASON_CONFLICT_OPEN = "conflict_open"
ABSTAIN_REASON_TTL_NOT_CONSUMABLE = "ttl_not_consumable"
_ABSTAIN_REASONS = frozenset({
    ABSTAIN_REASON_MEMORY_DISABLED,
    ABSTAIN_REASON_NO_ACTIVE_MEMORY,
    ABSTAIN_REASON_ENVIRONMENT_MISMATCH,
    ABSTAIN_REASON_PERMISSION_SCOPE_MISMATCH,
    ABSTAIN_REASON_UNSUPPORTED_ACTION,
    ABSTAIN_REASON_HOLDOUT_BLOCKED,
    ABSTAIN_REASON_CONFLICT_OPEN,
    ABSTAIN_REASON_TTL_NOT_CONSUMABLE,
})

# Only ``ACTIVE`` records are consumable; every other status isolates content
# from selection and from action/delta/content reads.
_CONSUMABLE_STATUSES = frozenset({"ACTIVE"})


class MemoryGovernanceError(ValueError):
    """Strict validation/consistency error raised for every invalid operation."""


# ---------------------------------------------------------------------------
# Validation helpers (independent canonical digest; no private P1/consumer
# helpers are imported and the ledger fact source is never copied)
# ---------------------------------------------------------------------------
def _text(x: Any, name: str, optional: bool = False) -> Optional[str]:
    if x is None and optional:
        return None
    if not isinstance(x, str) or not x.strip():
        raise MemoryGovernanceError(f"{name} must be a non-empty string")
    return x


def _int(x: Any, name: str, minimum: int = 0) -> int:
    if type(x) is not int or x < minimum:
        raise MemoryGovernanceError(f"{name} must be an integer >= {minimum}")
    return x


def _bool(x: Any, name: str) -> bool:
    if type(x) is not bool:
        raise MemoryGovernanceError(f"{name} must be a bool")
    return x


def _sha(x: Any, name: str, optional: bool = True) -> Optional[str]:
    if x is None and optional:
        return None
    if not isinstance(x, str) or len(x) != 64:
        raise MemoryGovernanceError(f"{name} must be a SHA-256 hex string")
    try:
        int(x, 16)
    except ValueError as exc:
        raise MemoryGovernanceError(f"{name} must be a SHA-256 hex string") from exc
    return x


def _scalar(x: Any, name: str, maximum: float = _MAX_ABS) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise MemoryGovernanceError(f"{name} must be a finite number")
    value = float(x)
    if not math.isfinite(value) or abs(value) > maximum:
        raise MemoryGovernanceError(f"{name} must be bounded finite")
    return value


def _vec(x: Any, name: str, optional: bool = False,
         maximum: float = _MAX_ABS) -> Optional[tuple[float, ...]]:
    if x is None and optional:
        return None
    if isinstance(x, (str, bytes, bytearray)):
        raise MemoryGovernanceError(f"{name} must be a numeric sequence")
    if x is None:
        raise MemoryGovernanceError(f"{name} must be a numeric sequence")
    try:
        parts = tuple(x)
    except TypeError as exc:
        raise MemoryGovernanceError(f"{name} must be a numeric sequence") from exc
    if not parts:
        raise MemoryGovernanceError(f"{name} must not be empty")
    out: list[float] = []
    for part in parts:
        if isinstance(part, bool) or not isinstance(part, (int, float)):
            raise MemoryGovernanceError(f"{name} must contain numeric values")
        value = float(part)
        if not math.isfinite(value) or abs(value) > maximum:
            raise MemoryGovernanceError(f"{name} must contain bounded finite values")
        out.append(value)
    return tuple(out)


def _action_tuple(x: Any, name: str) -> tuple[int, ...]:
    if isinstance(x, (str, bytes, bytearray)):
        raise MemoryGovernanceError(f"{name} must be a sequence of integers")
    try:
        parts = tuple(x)
    except TypeError as exc:
        raise MemoryGovernanceError(f"{name} must be a sequence of integers") from exc
    if not parts:
        raise MemoryGovernanceError(f"{name} must not be empty")
    out: list[int] = []
    for part in parts:
        action = _int(part, name)
        if action in out:
            raise MemoryGovernanceError(f"{name} must not repeat an action")
        out.append(action)
    return tuple(out)


def _str_tuple(x: Any, name: str) -> tuple[str, ...]:
    """Strict unique string sequence; empty is allowed for holdout sets."""
    if isinstance(x, (str, bytes, bytearray)):
        raise MemoryGovernanceError(f"{name} must be a sequence of strings")
    try:
        parts = tuple(x)
    except TypeError as exc:
        raise MemoryGovernanceError(f"{name} must be a sequence of strings") from exc
    out: list[str] = []
    for part in parts:
        out.append(_required_text(part, name))
    if len(set(out)) != len(out):
        raise MemoryGovernanceError(f"{name} must not repeat a value")
    return tuple(out)


def _required_text(x: Any, name: str) -> str:
    """Return a mandatory non-empty text with the optionality narrowed away."""
    if x is None:
        raise MemoryGovernanceError(f"{name} must be a non-empty string")
    result = _text(x, name)
    if result is None:
        raise MemoryGovernanceError(f"{name} must be a non-empty string")
    return result


def _required_vec(x: Any, name: str, maximum: float = _MAX_ABS) -> tuple[float, ...]:
    """Return a mandatory vector with the optionality narrowed away."""
    if x is None:
        raise MemoryGovernanceError(f"{name} must be a numeric sequence")
    result = _vec(x, name, maximum=maximum)
    if result is None:
        raise MemoryGovernanceError(f"{name} must be a numeric sequence")
    return result


def _required_sha(x: Any, name: str) -> str:
    """Return a mandatory SHA-256 hex string with the optionality narrowed away."""
    if x is None:
        raise MemoryGovernanceError(f"{name} must be a SHA-256 hex string")
    result = _sha(x, name, False)
    if result is None:
        raise MemoryGovernanceError(f"{name} must be a SHA-256 hex string")
    return result


def _required_int(x: Any, name: str, minimum: int = 0) -> int:
    """Return a mandatory integer with the optionality narrowed away."""
    if x is None:
        raise MemoryGovernanceError(f"{name} must be an integer >= {minimum}")
    return _int(x, name, minimum)


def _required_bool(x: Any, name: str) -> bool:
    """Return a mandatory bool with the optionality narrowed away."""
    if x is None:
        raise MemoryGovernanceError(f"{name} must be a bool")
    return _bool(x, name)


def _optional_text(x: Any, name: str) -> Optional[str]:
    if x is None:
        return None
    return _required_text(x, name)


def _optional_sha(x: Any, name: str) -> Optional[str]:
    if x is None:
        return None
    return _required_sha(x, name)


def _json(x: Any) -> Any:
    if x is None or isinstance(x, (str, bool)):
        return x
    if type(x) is int:
        return x
    if isinstance(x, float):
        if not math.isfinite(x):
            raise MemoryGovernanceError("protocol values must be finite")
        return x
    if isinstance(x, Enum):
        return _json(x.value)
    if isinstance(x, Mapping):
        if any(not isinstance(k, str) for k in x):
            raise MemoryGovernanceError("protocol mapping keys must be strings")
        return {k: _json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json(v) for v in x]
    raise MemoryGovernanceError(f"unsupported protocol value: {type(x).__name__}")


def _digest(x: Any) -> str:
    """Independent implementation of the P1 canonical SHA-256 commitment.

    JSON is serialized with ``ensure_ascii=False``, ``sort_keys=True``,
    ``separators=(",", ":")`` and ``allow_nan=False`` exactly like the P1
    ledger and the ledger-bound consumer's canonical digest. Implemented
    locally so every governed id and commitment is a canonical digest derived
    from facts (never randomness, wall clocks or ``hash()``).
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
        raise MemoryGovernanceError(f"{name} is outside its value domain") from exc


def _actions_int_keys(x: Any, name: str) -> dict[int, Any]:
    """Normalize a mapping keyed by ints or canonical int strings to int keys."""
    if x is None or not isinstance(x, Mapping):
        raise MemoryGovernanceError(f"{name} must be a mapping")
    out: dict[int, Any] = {}
    for key, value in x.items():
        if type(key) is int and key >= 0:
            action = key
        elif isinstance(key, str) and key.isdigit() and str(int(key)) == key:
            action = int(key)
        else:
            raise MemoryGovernanceError(
                f"{name} keys must be non-negative integer actions")
        if action in out:
            raise MemoryGovernanceError(f"{name} action keys must be unique")
        out[action] = value
    return out


def _opposite_delta(a: tuple[float, ...], b: tuple[float, ...]) -> bool:
    """Exactly-opposite independent deltas; two zero vectors are not a conflict."""
    if len(a) != len(b):
        return False
    if all(x == 0.0 for x in a):
        return False
    return all(x == -y for x, y in zip(a, b))


def _journal_head_config(path: str) -> dict[str, Any]:
    """Recover only ``store_id``/``ledger_id`` and the genesis ``store_config``.

    This is a bounded, non-sensitive peek at the first journal frame so an
    existing journal can be opened without guessing its identity. The strict
    full-frame validation (magic/header/CRC/SHA/canonical body/chain) is still
    performed by ``GovernanceStateJournal`` during ``open_durable``; this helper
    never reads the P1 WAL and never duplicates journal corruption recovery.
    """
    try:
        with open(path, "rb") as stream:
            data = stream.read()
    except OSError as exc:
        raise MemoryGovernanceError(f"cannot read the durable journal: {path}") from exc
    if len(data) < 16 or data[:8] != _JOURNAL_FILE_MAGIC:
        raise MemoryGovernanceError("durable journal file has an invalid header")
    body_length = struct.unpack(">8sQ", data[:16])[1]
    if body_length <= 0 or body_length > _MAX_JOURNAL_FRAME_BODY_BYTES:
        raise MemoryGovernanceError("durable journal first frame has an invalid body length")
    body_start = 16
    body_end = body_start + body_length
    if body_end > len(data):
        raise MemoryGovernanceError("durable journal first frame is torn")
    try:
        decoded = json.loads(data[body_start:body_end].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise MemoryGovernanceError("durable journal first frame is not canonical JSON") from exc
    if not isinstance(decoded, Mapping):
        raise MemoryGovernanceError("durable journal first frame must be a mapping")
    if decoded.get("event_type") != "genesis" or \
            decoded.get("revision_before") != 0 or decoded.get("revision_after") != 0:
        raise MemoryGovernanceError("durable journal is missing a valid genesis event")
    operations = decoded.get("operations")
    if not isinstance(operations, (list, tuple)) or len(operations) != 1 or \
            not isinstance(operations[0], Mapping) or \
            operations[0].get("op") != "store_config":
        raise MemoryGovernanceError(
            "durable journal genesis is missing the store_config operation")
    config = operations[0]
    return {
        "store_id": _required_text(config.get("store_id"), "genesis store_id"),
        "ledger_id": _required_text(config.get("ledger_id"), "genesis ledger_id"),
        "max_events": _int(config.get("max_events"), "genesis max_events", 1),
        "max_records": _int(config.get("max_records"), "genesis max_records", 1),
        "journal_max_bytes": _int(config.get("journal_max_bytes"),
                                  "genesis journal_max_bytes", 1),
        "permission_scope": _required_text(config.get("permission_scope"),
                                           "genesis permission_scope"),
        "memory_enabled": _bool(config.get("memory_enabled"), "genesis memory_enabled"),
    }


def _close_journal_quietly(journal: Any) -> None:
    try:
        journal.close()
    except BaseException:
        pass


def _close_archive_quietly(store: Any) -> None:
    """Release the receipt archive handle on a failed open (never raises)."""
    archive = getattr(store, "_receipt_archive", None)
    store._receipt_archive = None
    if archive is None:
        return
    try:
        archive.close()
    except BaseException:
        pass


def _restrict_consumer(full_consumer: Any, watermark: int,
                       memory_enabled: bool) -> Any:
    """Watermark a synced consumer snapshot to the journal-admitted prefix.

    Recovery restores only the journal-admitted source set: receipts/episodes
    are sliced to the admitted watermark so a newer ledger suffix cannot leak
    into the restored store until an explicit ``synchronize_durable``.

    T28: receipts that already left the in-memory working set live in the
    durable archive and are addressed by sequence, so the slice starts at the
    archived prefix (never at 1) and carries that prefix count forward.
    """
    if watermark < 0:
        raise MemoryGovernanceError("watermark must be non-negative")
    if watermark > full_consumer.ledger_head:
        raise MemoryGovernanceError(
            "durable admitted watermark exceeds the synced consumer head")
    snapshot = full_consumer.to_dict()
    receipts = snapshot["receipts"]
    archived = int(snapshot.get("receipts_archived", 0))
    # The receipt window always covers the **full synced ledger prefix**: it is
    # the evidence that the ledger prefix never changed, and (T28) the working
    # set it keeps in memory is bounded by retention rather than by the
    # admitted-record watermark.
    full_head = int(snapshot["ledger_head"])
    kept_archived = min(archived, full_head)
    restricted_receipts: dict[str, Any] = {}
    for sequence in range(kept_archived + 1, full_head + 1):
        key = str(sequence)
        item = receipts.get(key)
        if item is None:
            raise MemoryGovernanceError(
                f"durable watermark {watermark} exceeds the synced receipts")
        restricted_receipts[key] = item
    episodes = snapshot["episodes"]
    restricted_episodes = {
        episode_id: item for episode_id, item in episodes.items()
        if item["source_ledger_sequence"] <= watermark}
    config = dict(snapshot["config"])
    config["memory_enabled"] = memory_enabled
    restricted = dict(snapshot)
    restricted["config"] = config
    restricted["receipts"] = restricted_receipts
    restricted["receipts_archived"] = kept_archived
    restricted["episodes"] = restricted_episodes
    restricted["ledger_head"] = full_head
    restricted["ordinal"] = len(restricted_episodes)
    restricted["revision"] = 0
    try:
        return _LedgerBoundMemoryConsumer.from_dict(
            restricted,
            receipt_archive=getattr(full_consumer, "_receipt_archive", None))
    except _MemoryConsumerError as exc:
        raise MemoryGovernanceError(str(exc)) from exc


@dataclass
class _DurableState:
    """Deep-detached durable candidate state; never shares store containers.

    ``consumer`` is the bound consumer view for this candidate. All other
    fields are plain copies so an append failure can never half-mutate the
    store. ``admitted_sources`` maps a source ledger sequence to its admitted
    ``(source_event_id, source_event_sha256)`` pair.
    """

    consumer: Any
    records: dict[str, "GovernedMemoryRecord"]
    deletion_receipts: dict[str, "DeletionReceipt"]
    ttl_policies: dict[str, "TTLPolicy"]
    clock: Optional["GovernanceClock"]
    memory_enabled: bool
    selection_audits: dict[str, dict[str, Any]]
    admitted_sources: dict[int, tuple[str, str]]
    revision: int


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------
class GovernanceActor(str, Enum):
    """Revocation/deletion/oversight authority; only USER/VERIFIER may act."""
    USER = "USER"
    VERIFIER = "VERIFIER"
    AGENT = "AGENT"


class MemoryGovernanceStatus(str, Enum):
    """Frozen governed record lifecycle; never a VERIFIED or reality claim.

    Only ``ACTIVE`` is consumable. ``DELETED`` is realized by removing the
    record from the local store and keeping only a minimal ``DeletionReceipt``.
    """
    ACTIVE = "ACTIVE"
    QUARANTINED = "QUARANTINED"
    REVOKED = "REVOKED"
    EXPIRED = "EXPIRED"
    DELETED = "DELETED"
    CONFLICT_OPEN = "CONFLICT_OPEN"
    SUPERSEDED = "SUPERSEDED"


class TTLCategory(str, Enum):
    """TTL policy category; NO_TTL is the default and is time-independent."""
    NO_TTL = "NO_TTL"
    FINITE = "FINITE"


class SelectionStatus(str, Enum):
    """Selection funnel outcome: selected from governed memory or a pure abstention."""
    SELECTED = "SELECTED"
    ABSTAIN = "ABSTAIN"


class DecisionStatus(str, Enum):
    """Decision outcome: decided from governed memory or a pure abstention."""
    DECIDED = "DECIDED"
    ABSTAIN = "ABSTAIN"


# ---------------------------------------------------------------------------
# GovernanceClock
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class GovernanceClock:
    """Frozen caller-supplied clock; epoch is equality-only, ticks order within it.

    Never read from a system wall clock or randomness by this module: every TTL
    or epoch judgment accepts exactly the caller's ``GovernanceClock``.
    """
    clock_epoch: int
    mono_tick: int

    def __post_init__(self) -> None:
        clock_epoch = _int(self.clock_epoch, "clock_epoch")
        mono_tick = _int(self.mono_tick, "mono_tick")
        object.__setattr__(self, "clock_epoch", clock_epoch)
        object.__setattr__(self, "mono_tick", mono_tick)

    def to_dict(self) -> dict[str, Any]:
        return {"clock_epoch": self.clock_epoch, "mono_tick": self.mono_tick}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "GovernanceClock":
        keys = {"clock_epoch", "mono_tick"}
        if not isinstance(value, Mapping) or set(value) != keys:
            raise MemoryGovernanceError("governance clock fields are invalid")
        return cls(value["clock_epoch"], value["mono_tick"])


def _as_clock(x: Any) -> GovernanceClock:
    if isinstance(x, GovernanceClock):
        return x
    if isinstance(x, Mapping):
        return GovernanceClock.from_dict(x)
    raise MemoryGovernanceError("clock must be a GovernanceClock or strict mapping")


# ---------------------------------------------------------------------------
# TTLPolicy
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TTLPolicy:
    """Frozen TTL policy; NO_TTL is the default and never reads time.

    A finite TTL is admitted only with an explicit ``expires_at`` (a bounded
    monitor tick in one explicit ``clock_epoch``), an explicit
    ``policy_version``, and every low-value/reacquirable/no-commitment/
    no-relation/no-identity/no-privacy/no-safety constraint proven by the
    caller. This module never auto-reads time: expiry judgments accept only
    the caller's ``GovernanceClock``.
    """
    policy_id: str
    ttl_type: TTLCategory
    expires_at: Optional[int]
    clock_epoch: Optional[int]
    policy_version: str
    low_value: bool = False
    reacquirable: bool = False
    no_commitment: bool = False
    no_relation: bool = False
    no_identity: bool = False
    no_privacy: bool = False
    no_safety: bool = False

    def __post_init__(self) -> None:
        policy_id = _text(self.policy_id, "policy_id")
        ttl_type = _enum(self.ttl_type, TTLCategory, "ttl_type")
        policy_version = _text(self.policy_version, "policy_version")
        constraints = (self.low_value, self.reacquirable, self.no_commitment,
                       self.no_relation, self.no_identity, self.no_privacy,
                       self.no_safety)
        proven = tuple(_bool(value, f"ttl constraint[{i}]") for i, value in enumerate(constraints))
        expires_at: Optional[int] = None
        clock_epoch: Optional[int] = None
        if ttl_type is TTLCategory.NO_TTL:
            if self.expires_at is not None or self.clock_epoch is not None:
                raise MemoryGovernanceError(
                    "NO_TTL policy cannot carry expires_at or clock_epoch")
            if any(proven):
                raise MemoryGovernanceError(
                    "NO_TTL policy requires no risk-justification constraints")
        else:
            if self.expires_at is None or self.clock_epoch is None:
                raise MemoryGovernanceError(
                    "FINITE TTL policy requires explicit expires_at and clock_epoch")
            expires_at = _int(self.expires_at, "expires_at")
            clock_epoch = _int(self.clock_epoch, "clock_epoch")
            if not all(proven):
                raise MemoryGovernanceError(
                    "FINITE TTL policy requires the caller to prove every "
                    "low_value/reacquirable/no_commitment/no_relation/no_identity/"
                    "no_privacy/no_safety constraint")
        for name, value in (("policy_id", policy_id), ("ttl_type", ttl_type),
                            ("expires_at", expires_at), ("clock_epoch", clock_epoch),
                            ("policy_version", policy_version), ("low_value", proven[0]),
                            ("reacquirable", proven[1]), ("no_commitment", proven[2]),
                            ("no_relation", proven[3]), ("no_identity", proven[4]),
                            ("no_privacy", proven[5]), ("no_safety", proven[6])):
            object.__setattr__(self, name, value)

    @property
    def is_finite(self) -> bool:
        return self.ttl_type is TTLCategory.FINITE

    @property
    def constraints(self) -> tuple[bool, ...]:
        return (self.low_value, self.reacquirable, self.no_commitment,
                self.no_relation, self.no_identity, self.no_privacy, self.no_safety)

    @classmethod
    def default_no_ttl(cls) -> "TTLPolicy":
        """Return the canonical module default NO_TTL policy."""
        return cls(policy_id=_DEFAULT_NO_TTL_POLICY_ID, ttl_type=TTLCategory.NO_TTL,
                   expires_at=None, clock_epoch=None, policy_version="ttl-policy-v1")

    @classmethod
    def finite(cls, *, policy_id: str, expires_at: int, clock_epoch: int,
               policy_version: str = "ttl-policy-v1") -> "TTLPolicy":
        """Construct a finite TTL policy with every risk constraint proven."""
        return cls(policy_id=policy_id, ttl_type=TTLCategory.FINITE,
                   expires_at=expires_at, clock_epoch=clock_epoch,
                   policy_version=policy_version, low_value=True,
                   reacquirable=True, no_commitment=True, no_relation=True,
                   no_identity=True, no_privacy=True, no_safety=True)

    def to_dict(self) -> dict[str, Any]:
        return {"policy_id": self.policy_id, "ttl_type": self.ttl_type.value,
                "expires_at": self.expires_at, "clock_epoch": self.clock_epoch,
                "policy_version": self.policy_version, "low_value": self.low_value,
                "reacquirable": self.reacquirable, "no_commitment": self.no_commitment,
                "no_relation": self.no_relation, "no_identity": self.no_identity,
                "no_privacy": self.no_privacy, "no_safety": self.no_safety}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "TTLPolicy":
        keys = {"policy_id", "ttl_type", "expires_at", "clock_epoch",
                "policy_version", "low_value", "reacquirable", "no_commitment",
                "no_relation", "no_identity", "no_privacy", "no_safety"}
        if not isinstance(value, Mapping) or set(value) != keys:
            raise MemoryGovernanceError("ttl policy fields are invalid")
        return cls(**dict(value))


def _as_ttl_policy(x: Any) -> TTLPolicy:
    if isinstance(x, TTLPolicy):
        return x
    if isinstance(x, Mapping):
        return TTLPolicy.from_dict(x)
    raise MemoryGovernanceError("ttl policy must be a TTLPolicy or strict mapping")


# ---------------------------------------------------------------------------
# GovernedMemoryRecord
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class GovernedMemoryRecord:
    """Frozen governed record inheriting the episode's source/content fields.

    Only ever derived from a real, retained-journal-verified
    ``LedgerMemoryEpisode`` (``memory_id``, ``evidence_chain_ref`` and
    ``content_hash`` are re-derived canonical digests, and only the sim-only
    ``source_scope="simulation"`` / ``verification_status="INCONCLUSIVE"``
    settlement contract is admissible). ``delta`` is enforced to equal
    ``outcome - observation`` on every construction and deserialization.
    """
    memory_id: str
    ledger_id: str
    source_event_id: str
    source_ledger_sequence: int
    source_event_sha256: str
    trace_id: str
    prediction_id: str
    environment_id: str
    source_scope: str
    verification_status: str
    evidence_chain_ref: str
    permission_scope: str
    ttl_policy_ref: str
    action: int
    observation: tuple[float, ...]
    outcome: tuple[float, ...]
    delta: tuple[float, ...]
    content_hash: str
    status: MemoryGovernanceStatus
    selection_trace_ref: Optional[str] = None
    audit_ref: Optional[str] = None

    def __post_init__(self) -> None:
        memory_id = _text(self.memory_id, "memory_id")
        ledger_id = _text(self.ledger_id, "ledger_id")
        source_event_id = _text(self.source_event_id, "source_event_id")
        source_ledger_sequence = _int(self.source_ledger_sequence,
                                      "source_ledger_sequence", 1)
        source_event_sha = _sha(self.source_event_sha256, "source_event_sha256", False)
        trace_id = _text(self.trace_id, "trace_id")
        prediction_id = _text(self.prediction_id, "prediction_id")
        environment_id = _text(self.environment_id, "environment_id")
        source_scope = _text(self.source_scope, "source_scope")
        verification_status = _text(self.verification_status, "verification_status")
        if source_scope != "simulation":
            raise MemoryGovernanceError(
                "governed records admit only simulation-scoped sources")
        if verification_status != "INCONCLUSIVE":
            raise MemoryGovernanceError(
                "governed records admit only sim-only INCONCLUSIVE settlements")
        expected_evidence = _digest({
            "ledger_id": ledger_id, "source_event_id": source_event_id,
            "source_ledger_sequence": source_ledger_sequence,
            "source_event_sha256": source_event_sha})
        evidence_chain_ref = _sha(self.evidence_chain_ref, "evidence_chain_ref", False)
        if evidence_chain_ref != expected_evidence:
            raise MemoryGovernanceError("evidence_chain_ref is inconsistent")
        permission_scope = _text(self.permission_scope, "permission_scope")
        ttl_policy_ref = _text(self.ttl_policy_ref, "ttl_policy_ref")
        action = _int(self.action, "action")
        observation = _required_vec(self.observation, "observation")
        outcome = _required_vec(self.outcome, "outcome")
        delta = _required_vec(self.delta, "delta", maximum=_MAX_ABS)
        if not (len(observation) == len(outcome) == len(delta)):
            raise MemoryGovernanceError("record vector dimensions are inconsistent")
        expected_delta = tuple(a - b for a, b in zip(outcome, observation))
        if delta != expected_delta:
            raise MemoryGovernanceError("record delta must equal outcome - observation")
        content_hash = _sha(self.content_hash, "content_hash", False)
        expected_content = _digest({"action": action, "observation": list(observation),
                                    "outcome": list(outcome), "delta": list(delta)})
        if content_hash != expected_content:
            raise MemoryGovernanceError("record content_hash is inconsistent")
        status = _enum(self.status, MemoryGovernanceStatus, "status")
        selection_trace_ref = _optional_text(self.selection_trace_ref,
                                             "selection_trace_ref")
        audit_ref = _optional_sha(self.audit_ref, "audit_ref")
        for name, value in (("memory_id", memory_id), ("ledger_id", ledger_id),
                            ("source_event_id", source_event_id),
                            ("source_ledger_sequence", source_ledger_sequence),
                            ("source_event_sha256", source_event_sha),
                            ("trace_id", trace_id), ("prediction_id", prediction_id),
                            ("environment_id", environment_id),
                            ("source_scope", source_scope),
                            ("verification_status", verification_status),
                            ("evidence_chain_ref", evidence_chain_ref),
                            ("permission_scope", permission_scope),
                            ("ttl_policy_ref", ttl_policy_ref), ("action", action),
                            ("observation", observation), ("outcome", outcome),
                            ("delta", delta), ("content_hash", content_hash),
                            ("status", status),
                            ("selection_trace_ref", selection_trace_ref),
                            ("audit_ref", audit_ref)):
            object.__setattr__(self, name, value)

    @property
    def consumable(self) -> bool:
        """Only ACTIVE records can ever enter the selection funnel."""
        return self.status.value in _CONSUMABLE_STATUSES

    def to_dict(self) -> dict[str, Any]:
        return {"memory_id": self.memory_id, "ledger_id": self.ledger_id,
                "source_event_id": self.source_event_id,
                "source_ledger_sequence": self.source_ledger_sequence,
                "source_event_sha256": self.source_event_sha256,
                "trace_id": self.trace_id, "prediction_id": self.prediction_id,
                "environment_id": self.environment_id, "source_scope": self.source_scope,
                "verification_status": self.verification_status,
                "evidence_chain_ref": self.evidence_chain_ref,
                "permission_scope": self.permission_scope,
                "ttl_policy_ref": self.ttl_policy_ref, "action": self.action,
                "observation": list(self.observation), "outcome": list(self.outcome),
                "delta": list(self.delta), "content_hash": self.content_hash,
                "status": self.status.value,
                "selection_trace_ref": self.selection_trace_ref,
                "audit_ref": self.audit_ref}

    def as_safe_dict(self) -> dict[str, Any]:
        """Detached status-safe projection: non-consumable content is redacted.

        ``action``/``observation``/``outcome``/``delta`` are replaced with
        ``None`` for every non-``ACTIVE`` status so a status read never leaks
        decision content; the content hash (a digest, never the content) and all
        provenance/audit metadata are preserved.
        """
        data = self.to_dict()
        if self.status.value not in _CONSUMABLE_STATUSES:
            data["action"] = None
            data["observation"] = None
            data["outcome"] = None
            data["delta"] = None
        return data

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "GovernedMemoryRecord":
        keys = {"memory_id", "ledger_id", "source_event_id", "source_ledger_sequence",
                "source_event_sha256", "trace_id", "prediction_id", "environment_id",
                "source_scope", "verification_status", "evidence_chain_ref",
                "permission_scope", "ttl_policy_ref", "action", "observation",
                "outcome", "delta", "content_hash", "status",
                "selection_trace_ref", "audit_ref"}
        if not isinstance(value, Mapping) or set(value) != keys:
            raise MemoryGovernanceError("governed memory record fields are invalid")
        return cls(**dict(value))


def _use_from_record(record: GovernedMemoryRecord) -> "MemUse":
    return MemUse(memory_id=record.memory_id, source_event_id=record.source_event_id,
                  source_event_sha256=record.source_event_sha256,
                  action=record.action, delta=record.delta)


# ---------------------------------------------------------------------------
# MemUse
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class MemUse:
    """Frozen single-record evidence use; always points to exactly one source."""
    memory_id: str
    source_event_id: str
    source_event_sha256: str
    action: int
    delta: tuple[float, ...]

    def __post_init__(self) -> None:
        memory_id = _text(self.memory_id, "memory_id")
        source_event_id = _text(self.source_event_id, "source_event_id")
        source_event_sha = _sha(self.source_event_sha256, "source_event_sha256", False)
        action = _int(self.action, "action")
        delta = _vec(self.delta, "delta", maximum=_MAX_ABS)
        for name, value in (("memory_id", memory_id), ("source_event_id", source_event_id),
                            ("source_event_sha256", source_event_sha),
                            ("action", action), ("delta", delta)):
            object.__setattr__(self, name, value)

    def to_dict(self) -> dict[str, Any]:
        return {"memory_id": self.memory_id, "source_event_id": self.source_event_id,
                "source_event_sha256": self.source_event_sha256,
                "action": self.action, "delta": list(self.delta)}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "MemUse":
        keys = {"memory_id", "source_event_id", "source_event_sha256", "action", "delta"}
        if not isinstance(value, Mapping) or set(value) != keys:
            raise MemoryGovernanceError("memory use fields are invalid")
        return cls(**dict(value))


def _as_uses(x: Any, name: str) -> tuple[MemUse, ...]:
    if not isinstance(x, (list, tuple)):
        raise MemoryGovernanceError(f"{name} must be a sequence")
    uses = tuple(MemUse.from_dict(item) if isinstance(item, Mapping) else item
                 for item in x)
    if not all(isinstance(use, MemUse) for use in uses):
        raise MemoryGovernanceError(f"{name} must contain MemUse objects")
    return uses


@dataclass(frozen=True)
class ConflictSource:
    """Minimal provenance reference for an unresolved conflict.

    It intentionally contains no action, observation, outcome or delta. A
    conflict trace can identify its opposing ledger facts without exposing
    non-consumable decision content through a public selection result.
    """
    memory_id: str
    source_event_id: str
    source_event_sha256: str

    def __post_init__(self) -> None:
        memory_id = _text(self.memory_id, "memory_id")
        source_event_id = _text(self.source_event_id, "source_event_id")
        source_event_sha256 = _sha(self.source_event_sha256,
                                   "source_event_sha256", False)
        for name, value in (("memory_id", memory_id),
                            ("source_event_id", source_event_id),
                            ("source_event_sha256", source_event_sha256)):
            object.__setattr__(self, name, value)

    def to_dict(self) -> dict[str, Any]:
        return {"memory_id": self.memory_id,
                "source_event_id": self.source_event_id,
                "source_event_sha256": self.source_event_sha256}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "ConflictSource":
        keys = {"memory_id", "source_event_id", "source_event_sha256"}
        if not isinstance(value, Mapping) or set(value) != keys:
            raise MemoryGovernanceError("conflict source fields are invalid")
        return cls(**dict(value))


def _conflict_source_from_record(record: GovernedMemoryRecord) -> ConflictSource:
    return ConflictSource(memory_id=record.memory_id,
                          source_event_id=record.source_event_id,
                          source_event_sha256=record.source_event_sha256)


def _as_conflict_sources(x: Any, name: str) -> tuple[ConflictSource, ...]:
    if not isinstance(x, (list, tuple)):
        raise MemoryGovernanceError(f"{name} must be a sequence")
    sources = tuple(ConflictSource.from_dict(item) if isinstance(item, Mapping)
                    else item for item in x)
    if not all(isinstance(source, ConflictSource) for source in sources):
        raise MemoryGovernanceError(f"{name} must contain ConflictSource objects")
    return sources


# ---------------------------------------------------------------------------
# DeletionReceipt
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DeletionReceipt:
    """Frozen minimal local-deletion receipt.

    Explicitly a LOCAL candidate-derived-layer deletion: the original ledger
    fact is never deleted, so ``source_ledger_fact_retained`` is always
    ``True``. The receipt carries only identities and a content scope hash --
    never action/observation/outcome/delta -- so it cannot leak decision
    content.
    """
    receipt_id: str
    memory_id: str
    source_event_id: str
    source_ledger_sequence: int
    scope_hash: str
    deleted_layers: tuple[str, ...]
    source_ledger_fact_retained: bool
    reason: str
    actor: GovernanceActor
    evidence_ref: str

    def __post_init__(self) -> None:
        receipt_id = _text(self.receipt_id, "receipt_id")
        memory_id = _text(self.memory_id, "memory_id")
        source_event_id = _text(self.source_event_id, "source_event_id")
        source_ledger_sequence = _int(self.source_ledger_sequence,
                                      "source_ledger_sequence", 1)
        scope_hash = _sha(self.scope_hash, "scope_hash", False)
        deleted_layers = _str_tuple(self.deleted_layers, "deleted_layers")
        if not deleted_layers:
            raise MemoryGovernanceError("deleted_layers must not be empty")
        retained = _bool(self.source_ledger_fact_retained,
                         "source_ledger_fact_retained")
        if retained is not True:
            raise MemoryGovernanceError(
                "source_ledger_fact_retained must be True; the ledger fact is never deleted")
        reason = _text(self.reason, "reason")
        actor = _enum(self.actor, GovernanceActor, "actor")
        if actor is GovernanceActor.AGENT:
            raise MemoryGovernanceError("AGENT cannot delete a memory record")
        evidence_ref = _sha(self.evidence_ref, "evidence_ref", False)
        for name, value in (("receipt_id", receipt_id), ("memory_id", memory_id),
                            ("source_event_id", source_event_id),
                            ("source_ledger_sequence", source_ledger_sequence),
                            ("scope_hash", scope_hash), ("deleted_layers", deleted_layers),
                            ("source_ledger_fact_retained", retained), ("reason", reason),
                            ("actor", actor), ("evidence_ref", evidence_ref)):
            object.__setattr__(self, name, value)

    def to_dict(self) -> dict[str, Any]:
        return {"receipt_id": self.receipt_id, "memory_id": self.memory_id,
                "source_event_id": self.source_event_id,
                "source_ledger_sequence": self.source_ledger_sequence,
                "scope_hash": self.scope_hash, "deleted_layers": list(self.deleted_layers),
                "source_ledger_fact_retained": self.source_ledger_fact_retained,
                "reason": self.reason, "actor": self.actor.value,
                "evidence_ref": self.evidence_ref}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "DeletionReceipt":
        keys = {"receipt_id", "memory_id", "source_event_id",
                "source_ledger_sequence", "scope_hash", "deleted_layers",
                "source_ledger_fact_retained", "reason", "actor", "evidence_ref"}
        if not isinstance(value, Mapping) or set(value) != keys:
            raise MemoryGovernanceError("deletion receipt fields are invalid")
        return cls(**dict(value))


# ---------------------------------------------------------------------------
# SelectionRequest / SelectionTrace / GovernedDecision
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SelectionRequest:
    """Frozen pure-read governed funnel request; dims are values/target consistent."""
    request_id: str
    environment_id: str
    values: tuple[float, ...]
    target_values: tuple[float, ...]
    allowed_actions: tuple[int, ...]
    permission_scope: str
    holdout_event_ids: tuple[str, ...]
    clock: GovernanceClock

    def __post_init__(self) -> None:
        request_id = _text(self.request_id, "request_id")
        environment_id = _text(self.environment_id, "environment_id")
        values = _required_vec(self.values, "values")
        target_values = _required_vec(self.target_values, "target_values")
        if len(values) != len(target_values):
            raise MemoryGovernanceError(
                "values and target_values dimensions must match")
        allowed_actions = _action_tuple(self.allowed_actions, "allowed_actions")
        permission_scope = _text(self.permission_scope, "permission_scope")
        holdout_event_ids = _str_tuple(self.holdout_event_ids, "holdout_event_ids")
        if not isinstance(self.clock, GovernanceClock):
            raise MemoryGovernanceError("clock must be a GovernanceClock")
        for name, value in (("request_id", request_id), ("environment_id", environment_id),
                            ("values", values), ("target_values", target_values),
                            ("allowed_actions", allowed_actions),
                            ("permission_scope", permission_scope),
                            ("holdout_event_ids", holdout_event_ids)):
            object.__setattr__(self, name, value)

    def to_dict(self) -> dict[str, Any]:
        return {"request_id": self.request_id, "environment_id": self.environment_id,
                "values": list(self.values), "target_values": list(self.target_values),
                "allowed_actions": list(self.allowed_actions),
                "permission_scope": self.permission_scope,
                "holdout_event_ids": list(self.holdout_event_ids),
                "clock": self.clock.to_dict()}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "SelectionRequest":
        keys = {"request_id", "environment_id", "values", "target_values",
                "allowed_actions", "permission_scope", "holdout_event_ids", "clock"}
        if not isinstance(value, Mapping) or set(value) != keys:
            raise MemoryGovernanceError("selection request fields are invalid")
        return cls(value["request_id"], value["environment_id"], value["values"],
                   value["target_values"], value["allowed_actions"],
                   value["permission_scope"], value["holdout_event_ids"],
                   GovernanceClock.from_dict(value["clock"]))


@dataclass(frozen=True)
class SelectionTrace:
    """Frozen full audit trace of one governed selection attempt.

    ``SECRETED`` carries the chosen candidate action and per-record uses (each
    with source event id and SHA); ``ABSTAIN`` carries no chosen action,
    predictions, scores or uses (a fixed closed reason set explains it). For an
    open-conflict abstention the opposing sources are retained as
    ``conflict_sources`` in the trace (never averaged, never voted) and the
    whole trace is replay-stable: identical inputs, clock and holdout
    parameters produce a byte-identical ``replay_hash``.
    """
    selection_id: str
    request_id: str
    environment_id: str
    permission_scope: str
    clock: GovernanceClock
    funnel_version: str
    status: SelectionStatus
    chosen_action: Optional[int]
    uses: tuple[MemUse, ...]
    reason: str
    replay_hash: str
    holdout_event_ids: tuple[str, ...]
    conflict_sources: tuple[ConflictSource, ...]
    audit_ref: str

    def __post_init__(self) -> None:
        selection_id = _text(self.selection_id, "selection_id")
        request_id = _text(self.request_id, "request_id")
        environment_id = _text(self.environment_id, "environment_id")
        permission_scope = _text(self.permission_scope, "permission_scope")
        if not isinstance(self.clock, GovernanceClock):
            raise MemoryGovernanceError("clock must be a GovernanceClock")
        funnel_version = _text(self.funnel_version, "funnel_version")
        if funnel_version != FUNNEL_VERSION:
            raise MemoryGovernanceError("funnel_version is outside its value domain")
        status = _enum(self.status, SelectionStatus, "status")
        reason = _text(self.reason, "reason")
        replay_hash = _sha(self.replay_hash, "replay_hash", False)
        holdout_event_ids = _str_tuple(self.holdout_event_ids, "holdout_event_ids")
        chosen = None if self.chosen_action is None else _int(
            self.chosen_action, "chosen_action")
        uses = tuple(self.uses)
        conflict_sources = tuple(self.conflict_sources)
        if not all(isinstance(use, MemUse) for use in uses):
            raise MemoryGovernanceError("uses must be MemUse objects")
        if not all(isinstance(source, ConflictSource) for source in conflict_sources):
            raise MemoryGovernanceError(
                "conflict_sources must be ConflictSource objects")
        audit_ref = _sha(self.audit_ref, "audit_ref", False)
        if status is SelectionStatus.SELECTED:
            if chosen is None or not uses:
                raise MemoryGovernanceError(
                    "SELECTED requires a chosen action and non-empty uses")
            if conflict_sources:
                raise MemoryGovernanceError(
                    "SELECTED cannot carry open-conflict sources")
            if reason != GOVERNED_REASON_DECIDED:
                raise MemoryGovernanceError("SELECTED reason is outside its value domain")
            dims = {len(use.delta) for use in uses}
            if len(dims) != 1 or not next(iter(dims)):
                raise MemoryGovernanceError(
                    "SELECTED use delta dimensions must be consistent")
        else:
            if chosen is not None or uses:
                raise MemoryGovernanceError(
                    "ABSTAIN must carry no chosen action or uses")
            if reason not in _ABSTAIN_REASONS:
                raise MemoryGovernanceError("ABSTAIN reason is outside its value domain")
            if (reason == ABSTAIN_REASON_CONFLICT_OPEN) != bool(conflict_sources):
                raise MemoryGovernanceError(
                    "ABSTAIN conflict_sources must be present exactly for conflict_open")
        for name, value in (("selection_id", selection_id), ("request_id", request_id),
                            ("environment_id", environment_id),
                            ("permission_scope", permission_scope),
                            ("funnel_version", funnel_version), ("status", status),
                            ("chosen_action", chosen), ("uses", uses), ("reason", reason),
                            ("replay_hash", replay_hash),
                            ("holdout_event_ids", holdout_event_ids),
                            ("conflict_sources", conflict_sources),
                            ("audit_ref", audit_ref)):
            object.__setattr__(self, name, value)

    def to_dict(self) -> dict[str, Any]:
        return {"selection_id": self.selection_id, "request_id": self.request_id,
                "environment_id": self.environment_id,
                "permission_scope": self.permission_scope, "clock": self.clock.to_dict(),
                "funnel_version": self.funnel_version, "status": self.status.value,
                "chosen_action": self.chosen_action,
                "uses": [use.to_dict() for use in self.uses], "reason": self.reason,
                "replay_hash": self.replay_hash,
                "holdout_event_ids": list(self.holdout_event_ids),
                "conflict_sources": [source.to_dict() for source in self.conflict_sources],
                "audit_ref": self.audit_ref}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "SelectionTrace":
        keys = {"selection_id", "request_id", "environment_id", "permission_scope",
                "clock", "funnel_version", "status", "chosen_action", "uses",
                "reason", "replay_hash", "holdout_event_ids", "conflict_sources",
                "audit_ref"}
        if not isinstance(value, Mapping) or set(value) != keys:
            raise MemoryGovernanceError("selection trace fields are invalid")
        return cls(value["selection_id"], value["request_id"], value["environment_id"],
                   value["permission_scope"], GovernanceClock.from_dict(value["clock"]),
                   value["funnel_version"], value["status"], value["chosen_action"],
                   _as_uses(value["uses"], "uses"), value["reason"],
                   value["replay_hash"], value["holdout_event_ids"],
                   _as_conflict_sources(value["conflict_sources"],
                                        "conflict_sources"),
                   value["audit_ref"])


@dataclass(frozen=True)
class GovernedDecision:
    """Frozen pure-read governed decision; DECIDED only from governed memory.

    ``ABSTAIN`` never carries a chosen action, predictions, scores or uses;
    ``replay_hash`` and the decision id are byte-identical for identical
    funnel inputs/clock/holdout parameters and ``trace_ref`` links the decision
    to the corresponding selection trace.
    """
    decision_id: str
    request_id: str
    environment_id: str
    permission_scope: str
    status: DecisionStatus
    chosen_action: Optional[int]
    predictions_by_action: Mapping[int, tuple[float, ...]]
    scores_by_action: Mapping[int, float]
    uses: tuple[MemUse, ...]
    reason: str
    replay_hash: str
    trace_ref: str

    def __post_init__(self) -> None:
        decision_id = _text(self.decision_id, "decision_id")
        request_id = _text(self.request_id, "request_id")
        environment_id = _text(self.environment_id, "environment_id")
        permission_scope = _text(self.permission_scope, "permission_scope")
        status = _enum(self.status, DecisionStatus, "status")
        reason = _text(self.reason, "reason")
        replay_hash = _sha(self.replay_hash, "replay_hash", False)
        trace_ref = _text(self.trace_ref, "trace_ref")
        predictions_raw = _actions_int_keys(self.predictions_by_action,
                                            "predictions_by_action")
        scores_raw = _actions_int_keys(self.scores_by_action, "scores_by_action")
        predictions = MappingProxyType({
            action: _required_vec(vector, f"predictions_by_action.{action}",
                                  maximum=_MAX_PREDICT)
            for action, vector in predictions_raw.items()})
        scores = MappingProxyType({
            action: _scalar(value, f"scores_by_action.{action}", maximum=_MAX_SCORE)
            for action, value in scores_raw.items()})
        chosen = None if self.chosen_action is None else _int(
            self.chosen_action, "chosen_action")
        uses = tuple(self.uses)
        if not all(isinstance(use, MemUse) for use in uses):
            raise MemoryGovernanceError("uses must be MemUse objects")
        if status is DecisionStatus.DECIDED:
            if not predictions or set(predictions) != set(scores):
                raise MemoryGovernanceError(
                    "DECIDED requires aligned non-empty prediction/score actions")
            dims = {len(vector) for vector in predictions.values()}
            if len(dims) != 1 or not next(iter(dims)):
                raise MemoryGovernanceError(
                    "DECIDED prediction dimensions must be consistent")
            dim = next(iter(dims))
            if chosen is None or chosen not in predictions:
                raise MemoryGovernanceError(
                    "DECIDED requires a chosen action in the supported set")
            if not uses:
                raise MemoryGovernanceError("DECIDED requires non-empty uses")
            for use in uses:
                if use.action not in predictions:
                    raise MemoryGovernanceError(
                        "memory use action is outside the supported set")
                if len(use.delta) != dim:
                    raise MemoryGovernanceError(
                        "memory use delta dimension does not match predictions")
            if reason != GOVERNED_REASON_DECIDED:
                raise MemoryGovernanceError("DECIDED reason is outside its value domain")
        else:
            if chosen is not None or predictions or scores or uses:
                raise MemoryGovernanceError(
                    "ABSTAIN must carry no chosen action, predictions, scores or uses")
            if reason not in _ABSTAIN_REASONS:
                raise MemoryGovernanceError("ABSTAIN reason is outside its value domain")
        for name, value in (("decision_id", decision_id), ("request_id", request_id),
                            ("environment_id", environment_id),
                            ("permission_scope", permission_scope), ("status", status),
                            ("chosen_action", chosen),
                            ("predictions_by_action", predictions),
                            ("scores_by_action", scores), ("uses", uses), ("reason", reason),
                            ("replay_hash", replay_hash), ("trace_ref", trace_ref)):
            object.__setattr__(self, name, value)

    def to_dict(self) -> dict[str, Any]:
        return {"decision_id": self.decision_id, "request_id": self.request_id,
                "environment_id": self.environment_id,
                "permission_scope": self.permission_scope, "status": self.status.value,
                "chosen_action": self.chosen_action,
                "predictions_by_action": {
                    str(action): list(vector)
                    for action, vector in sorted(self.predictions_by_action.items())},
                "scores_by_action": {
                    str(action): float(score)
                    for action, score in sorted(self.scores_by_action.items())},
                "uses": [use.to_dict() for use in self.uses], "reason": self.reason,
                "replay_hash": self.replay_hash, "trace_ref": self.trace_ref}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "GovernedDecision":
        keys = {"decision_id", "request_id", "environment_id", "permission_scope",
                "status", "chosen_action", "predictions_by_action",
                "scores_by_action", "uses", "reason", "replay_hash", "trace_ref"}
        if not isinstance(value, Mapping) or set(value) != keys:
            raise MemoryGovernanceError("governed decision fields are invalid")
        uses_value = value["uses"]
        if not isinstance(uses_value, (list, tuple)):
            raise MemoryGovernanceError("governed decision uses must be a sequence")
        if not all(isinstance(item, Mapping) for item in uses_value):
            raise MemoryGovernanceError(
                "governed decision uses must contain mapping records")
        return cls(value["decision_id"], value["request_id"], value["environment_id"],
                   value["permission_scope"], value["status"], value["chosen_action"],
                   value["predictions_by_action"], value["scores_by_action"],
                   tuple(MemUse.from_dict(item) for item in uses_value),
                   value["reason"], value["replay_hash"], value["trace_ref"])


# ---------------------------------------------------------------------------
# Internal funnel result
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class _FunnelResult:
    status: SelectionStatus
    reason: str
    chosen_action: Optional[int]
    predictions: Mapping[int, tuple[float, ...]]
    scores: Mapping[int, float]
    uses: tuple[MemUse, ...]
    conflict_sources: tuple[ConflictSource, ...]
    replay_hash: str
    holdout_event_ids: tuple[str, ...]

    @classmethod
    def abstain(cls, reason: str, holdout_event_ids: tuple[str, ...],
                replay_hash: str,
                conflict_sources: tuple[ConflictSource, ...] = ()) -> "_FunnelResult":
        return cls(SelectionStatus.ABSTAIN, reason, None, MappingProxyType({}),
                   MappingProxyType({}), (), conflict_sources, replay_hash,
                   holdout_event_ids)


# ---------------------------------------------------------------------------
# GovernedMemoryStore
# ---------------------------------------------------------------------------
class GovernedMemoryStore:
    """Bounded deterministic single-writer governed memory store over a P1 ledger.

    In ordinary mode the store is a pure, module-level, wall-clock-free, random-
    free, callable-free, subscribe-free, publish-free, credit-free, lease-free,
    ledger-read-only governance slice with no disk side effects. Facts come only
    from a real ``PredictionLifecycleLedger`` instance through the public
    ``LedgerBoundMemoryConsumer`` full retained-journal validation; arbitrary
    mappings are never ingested. Every governed record is derived only from a
    legal sim-only ``LedgerMemoryEpisode``, source event id + sequence + SHA is
    bound to the retained ledger receipt, and records/receipts/revision are
    replaced only after the whole synchronization passes (a failure is rejected
    before any state replacement). The ledger is never written to, subscribed
    to or dispatched. All internal mutable state is guarded by one reentrant
    lock; a successful write raises ``revision`` by exactly one and a raised
    exception leaves the visible state and revision unchanged. Capacity
    overflow refuses the whole operation instead of silently evicting.

    ``create_durable`` / ``open_durable`` add an explicit durable mode over an
    independent ``GovernanceStateJournal`` path/lock/schema (never the P1 WAL):
    every durable mutator appends one redacted governance event (fsync inside
    the journal) before replacing state, ``unknown_commit``/``needs_reopen``
    fail closed until ``close_durable()`` + ``open_durable()``, and recovery
    replays only the journal-admitted source set. Ordinary to_dict/from_dict
    semantics are unchanged by durable mode.
    """

    SCHEMA = SCHEMA_VERSION

    def __init__(self, *, ledger_id: str, max_events: int = 2048,
                 max_records: int = 512, memory_enabled: bool = True,
                 store_id: str = "dn-memory-governance-v1",
                 permission_scope: str = "p1-sim-domain",
                 receipt_archive_path: Optional[str] = None,
                 receipt_working_set: Optional[int] = None) -> None:
        """Initialize an empty governed store bound to exactly one P1 ledger id.

        ``receipt_archive_path`` enables T28 retention: the consumer's receipt
        working set stays bounded and the oldest receipts move into a durable,
        hash-chained archive under the caller's data root.  The path is runtime
        configuration (like the journal path) and is deliberately **not** part
        of the durable genesis config block, so existing journals keep replaying
        unchanged.
        """
        store_id = _required_text(store_id, "store_id")
        ledger_id = _required_text(ledger_id, "ledger_id")
        permission_scope = _required_text(permission_scope, "permission_scope")
        max_events = _int(max_events, "max_events", 1)
        if max_events > _MAX_EVENTS_HARD_LIMIT:
            raise MemoryGovernanceError(
                f"max_events exceeds the hard limit {_MAX_EVENTS_HARD_LIMIT}")
        max_records = _int(max_records, "max_records", 1)
        if max_records > _MAX_RECORDS_HARD_LIMIT:
            raise MemoryGovernanceError(
                f"max_records exceeds the hard limit {_MAX_RECORDS_HARD_LIMIT}")
        memory_enabled = _bool(memory_enabled, "memory_enabled")
        self.store_id = store_id
        self.ledger_id = ledger_id
        self.max_events = max_events
        self.max_records = max_records
        self.permission_scope = permission_scope
        self._memory_enabled = memory_enabled
        self._revision = 0
        self._records: dict[str, GovernedMemoryRecord] = {}
        self._deletion_receipts: dict[str, DeletionReceipt] = {}
        self._ttl_policies: dict[str, TTLPolicy] = {
            _DEFAULT_NO_TTL_POLICY_ID: TTLPolicy.default_no_ttl()}
        self._clock: Optional[GovernanceClock] = None
        self._selection_audits: dict[str, dict[str, Any]] = {}
        self._admitted_sources: dict[int, tuple[str, str]] = {}
        self._durable = False
        self._journal: Optional[_GovernanceStateJournal] = None
        self._journal_path: Optional[str] = None
        self._journal_max_bytes = _DEFAULT_JOURNAL_MAX_BYTES
        self._durable_uncertain = False
        # T28：receipt 归档（路径随数据根；运行期配置，不入 genesis 配置块）。
        self._receipt_archive_path: Optional[str] = (
            None if receipt_archive_path is None
            else os.fsdecode(os.fspath(receipt_archive_path)))
        self._receipt_working_set: Optional[int] = (
            None if receipt_working_set is None
            else _int(receipt_working_set, "receipt_working_set", 1))
        self._receipt_archive: Optional[_GovernedReceiptArchive] = None
        self._last_archive_head_sha256: Optional[str] = None
        self._lock = threading.RLock()
        try:
            self._consumer = _LedgerBoundMemoryConsumer(
                ledger_id=ledger_id, max_events=max_events,
                max_episodes=max_records, memory_enabled=memory_enabled,
                consumer_id=_CONSUMER_ID,
                receipt_working_set=receipt_working_set)
        except _MemoryConsumerError as exc:
            raise MemoryGovernanceError(str(exc)) from exc

    # -- low-level helpers ---------------------------------------------------
    def _config_dict(self) -> dict[str, Any]:
        return {"store_id": self.store_id, "ledger_id": self.ledger_id,
                "max_events": self.max_events, "max_records": self.max_records,
                "memory_enabled": self._memory_enabled,
                "permission_scope": self.permission_scope}

    # -- durable journal helpers ---------------------------------------------
    def _durable_config_block(self) -> dict[str, Any]:
        """Stable durable-store identity/capacity metadata (never record body)."""
        return {"store_id": self.store_id, "ledger_id": self.ledger_id,
                "max_events": self.max_events, "max_records": self.max_records,
                "journal_max_bytes": self._journal_max_bytes,
                "permission_scope": self.permission_scope}

    def _current_durable_state(self) -> _DurableState:
        """Return a deep-detached durable candidate snapshot of the live state."""
        return _DurableState(
            consumer=self._consumer, records=dict(self._records),
            deletion_receipts=dict(self._deletion_receipts),
            ttl_policies=dict(self._ttl_policies), clock=self._clock,
            memory_enabled=self._memory_enabled,
            selection_audits=dict(self._selection_audits),
            admitted_sources=dict(self._admitted_sources),
            revision=self._revision)

    def _redacted_record_state(self, record: GovernedMemoryRecord) -> dict[str, Any]:
        """Non-sensitive record projection: identities/hashes/status, never body.

        ``action``/``observation``/``outcome``/``delta`` are deliberately absent;
        ``content_hash`` is a digest (never the content) so the post-state digest
        can anchor record content integrity without storing it.
        """
        return {
            "memory_id": record.memory_id, "source_event_id": record.source_event_id,
            "source_ledger_sequence": record.source_ledger_sequence,
            "source_event_sha256": record.source_event_sha256,
            "trace_id": record.trace_id, "prediction_id": record.prediction_id,
            "environment_id": record.environment_id,
            "evidence_chain_ref": record.evidence_chain_ref,
            "permission_scope": record.permission_scope,
            "ttl_policy_ref": record.ttl_policy_ref, "content_hash": record.content_hash,
            "status": record.status.value, "selection_trace_ref": record.selection_trace_ref,
            "audit_ref": record.audit_ref,
        }

    def _redacted_state_projection(self, state: _DurableState) -> dict[str, Any]:
        return {
            "schema": _DURABLE_STATE_SCHEMA,
            "durable_config": self._durable_config_block(),
            "revision": state.revision, "memory_enabled": state.memory_enabled,
            "clock": None if state.clock is None else state.clock.to_dict(),
            "ttl_policies": {policy_id: state.ttl_policies[policy_id].to_dict()
                             for policy_id in sorted(state.ttl_policies)},
            "records": {memory_id: self._redacted_record_state(state.records[memory_id])
                        for memory_id in sorted(state.records)},
            "deletion_receipts": {
                memory_id: state.deletion_receipts[memory_id].to_dict()
                for memory_id in sorted(state.deletion_receipts)},
            "selection_audits": {
                selection_id: dict(state.selection_audits[selection_id])
                for selection_id in sorted(state.selection_audits)},
            "admitted_sources": {
                str(sequence): {"source_event_id": event_id, "source_event_sha256": sha}
                for sequence, (event_id, sha) in sorted(state.admitted_sources.items())},
        }

    def _redacted_state_digest(self, state: _DurableState) -> str:
        return _digest(self._redacted_state_projection(state))

    def _source_tail_sha(self, consumer: Any) -> str:
        """Tail event SHA of a consumer view; deterministic sentinel when empty."""
        if consumer.ledger_head <= 0:
            return _digest({"ledger_id": self.ledger_id, "empty": True})
        receipt = consumer.read_receipt(consumer.ledger_head)
        if receipt is None:
            raise MemoryGovernanceError(
                "durable store has no tail receipt for its synced head")
        return receipt.event_sha256

    def _build_durable_event(self, *, event_type: str, operation_id: str,
                             source_sequence: int, ops: list[dict[str, Any]],
                             revision_before: int, revision_after: int,
                             state: _DurableState) -> dict[str, Any]:
        return {
            "schema": _JOURNAL_SCHEMA, "protocol": _JOURNAL_PROTOCOL,
            "producer": _JOURNAL_PRODUCER, "store_id": self.store_id,
            "ledger_id": self.ledger_id, "journal_sequence": 0,
            "previous_event_sha256": None, "operation_id": operation_id,
            "revision_before": revision_before, "revision_after": revision_after,
            "source_ledger_sequence": _int(source_sequence, "source_ledger_sequence"),
            "source_ledger_head": state.consumer.ledger_head,
            "source_ledger_tail_sha256": self._source_tail_sha(state.consumer),
            "operations": ops, "post_state_sha256": self._redacted_state_digest(state),
            "event_sha256": "", "event_type": event_type,
        }

    def _append_durable_event(self, state: _DurableState,
                              event: dict[str, Any]) -> Any:
        """Sign the event with the true sequence/previous hash and append it.

        The canonical ``event_sha256`` uses exactly the same canonical JSON
        serialization as the journal primitive, so the journal's own
        re-verification always passes. Returns the journal receipt.
        """
        journal = self._journal
        if journal is None or journal.closed:
            raise MemoryGovernanceError(
                "durable journal is closed; close_durable() then open_durable() "
                "are required before any durable write")
        event["journal_sequence"] = journal.last_sequence + 1
        event["previous_event_sha256"] = journal.last_event_sha256
        unsigned = {key: value for key, value in event.items()
                    if key != "event_sha256"}
        event["event_sha256"] = _digest(unsigned)
        return journal.append(event)

    def _commit_durable_state(self, state: _DurableState,
                              event: dict[str, Any]) -> None:
        """Append (fsync inside the journal), then replace state wholesale.

        A clean journal-side refusal (capacity/validation before any write) is
        re-raised without marking the store uncertain. Any append/fsync/state-
        replacement anomaly marks ``unknown_commit`` so every later durable write
        and decide/select fail closed until ``close_durable()`` + ``open_durable()``.
        """
        try:
            self._append_durable_event(state, event)
        except _GovernanceJournalIOError as exc:
            self._durable_uncertain = True
            raise MemoryGovernanceError(
                "durable journal append is uncertain; close_durable() then "
                "open_durable() are the only recovery path") from exc
        except _GovernanceJournalError as exc:
            raise MemoryGovernanceError(
                f"durable journal refused the operation: {exc}") from exc
        except MemoryGovernanceError:
            raise
        except BaseException as exc:
            self._durable_uncertain = True
            raise MemoryGovernanceError(
                "durable journal append is uncertain; close_durable() then "
                "open_durable() are the only recovery path") from exc
        try:
            self._consumer = state.consumer
            self._records = state.records
            self._deletion_receipts = state.deletion_receipts
            self._ttl_policies = state.ttl_policies
            self._clock = state.clock
            self._memory_enabled = state.memory_enabled
            self._selection_audits = state.selection_audits
            self._admitted_sources = state.admitted_sources
            self._revision = state.revision
        except BaseException as exc:
            self._durable_uncertain = True
            raise MemoryGovernanceError(
                "durable state replacement failed after a journal commit; "
                "close_durable() then open_durable() are required") from exc

    def _require_durable_writable(self) -> None:
        if not self._durable:
            return
        if self._durable_uncertain or \
                (self._journal is not None and self._journal.needs_reopen):
            raise MemoryGovernanceError(
                "durable store commit state is uncertain; no further durable "
                "writes are allowed until close_durable() then open_durable()")
        if self._journal is None or self._journal.closed:
            raise MemoryGovernanceError(
                "durable journal is closed; close_durable() then open_durable() "
                "are required before any durable write")

    def _require_durable_decision_consistent(self) -> None:
        """Block decide/select while the durable store cannot commit safely."""
        if not self._durable:
            return
        if self._durable_uncertain or \
                (self._journal is not None and self._journal.needs_reopen):
            raise MemoryGovernanceError(
                "durable store commit state is uncertain; no selection or "
                "decision is served until close_durable() then open_durable()")
        if self._journal is None or self._journal.closed:
            raise MemoryGovernanceError(
                "durable journal is closed; close_durable() then open_durable() "
                "are required before any selection or decision")

    def _durable_source_sequence(self, ops: list[dict[str, Any]]) -> int:
        """Most-relevant admitted source sequence for one durable event."""
        sequences = [int(op["source_ledger_sequence"])
                     for op in ops if op.get("op") == "admit_source"]
        return max(sequences) if sequences else 0

    def _memory_id(self, source_event_id: str) -> str:
        return f"{self.store_id}:memory:" + _digest({
            "store_id": self.store_id, "source_event_id": source_event_id})

    def _deletion_receipt_id(self, memory_id: str, source_event_id: str,
                             source_ledger_sequence: int, scope_hash: str,
                             deleted_layers: tuple[str, ...], reason: str,
                             actor: GovernanceActor, evidence_ref: str) -> str:
        return f"{self.store_id}:deletion:" + _digest({
            "store_id": self.store_id, "memory_id": memory_id,
            "source_event_id": source_event_id,
            "source_ledger_sequence": source_ledger_sequence,
            "scope_hash": scope_hash, "deleted_layers": list(deleted_layers),
            "reason": reason, "actor": actor.value, "evidence_ref": evidence_ref})

    def _selection_replay_hash(
            self, req: SelectionRequest,
            records: tuple[GovernedMemoryRecord, ...] = (),
            deleted_memory_ids: tuple[str, ...] = ()
    ) -> str:
        record_fingerprint = [
            {"memory_id": record.memory_id,
             "source_event_id": record.source_event_id,
             "source_event_sha256": record.source_event_sha256,
             "content_hash": record.content_hash,
             "status": record.status.value}
            for record in sorted(records,
                                 key=lambda item: (item.source_ledger_sequence,
                                                   item.memory_id))]
        return _digest({
            "funnel_version": FUNNEL_VERSION, "store_id": self.store_id,
            "request_id": req.request_id, "environment_id": req.environment_id,
            "permission_scope": req.permission_scope, "values": list(req.values),
            "target_values": list(req.target_values),
            "allowed_actions": list(req.allowed_actions),
            "holdout_event_ids": sorted(req.holdout_event_ids),
            "clock": {"clock_epoch": req.clock.clock_epoch,
                      "mono_tick": req.clock.mono_tick},
            "record_fingerprint": record_fingerprint,
            "deleted_memory_ids": sorted(deleted_memory_ids)})

    def _selection_id(self, replay_hash: str, status: SelectionStatus,
                      reason: str) -> str:
        return f"{self.store_id}:selection:" + _digest({
            "store_id": self.store_id, "replay_hash": replay_hash,
            "status": status.value, "reason": reason})

    def _decision_id(self, selection_id: str, status: SelectionStatus, reason: str,
                     chosen_action: Optional[int],
                     predictions: Mapping[int, tuple[float, ...]],
                     scores: Mapping[int, float], uses: tuple[MemUse, ...]) -> str:
        return f"{self.store_id}:decision:" + _digest({
            "store_id": self.store_id, "selection_id": selection_id,
            "status": status.value, "reason": reason, "chosen_action": chosen_action,
            "predictions_by_action": {
                str(action): list(vector)
                for action, vector in sorted(predictions.items())},
            "scores_by_action": {
                str(action): float(score) for action, score in sorted(scores.items())},
            "uses": [{"memory_id": use.memory_id, "source_event_id": use.source_event_id,
                      "source_event_sha256": use.source_event_sha256,
                      "action": use.action} for use in uses]})

    def _record_from_episode(self, episode: LedgerMemoryEpisode) -> GovernedMemoryRecord:
        evidence_chain_ref = _digest({
            "ledger_id": self.ledger_id, "source_event_id": episode.source_event_id,
            "source_ledger_sequence": episode.source_ledger_sequence,
            "source_event_sha256": episode.source_event_sha256})
        content_hash = _digest({"action": episode.action,
                                "observation": list(episode.observation),
                                "outcome": list(episode.outcome),
                                "delta": list(episode.delta)})
        return GovernedMemoryRecord(
            memory_id=self._memory_id(episode.source_event_id),
            ledger_id=self.ledger_id, source_event_id=episode.source_event_id,
            source_ledger_sequence=episode.source_ledger_sequence,
            source_event_sha256=episode.source_event_sha256,
            trace_id=episode.trace_id, prediction_id=episode.prediction_id,
            environment_id=episode.environment_id, source_scope="simulation",
            verification_status="INCONCLUSIVE", evidence_chain_ref=evidence_chain_ref,
            permission_scope=self.permission_scope,
            ttl_policy_ref=_DEFAULT_NO_TTL_POLICY_ID, action=episode.action,
            observation=episode.observation, outcome=episode.outcome,
            delta=episode.delta, content_hash=content_hash,
            status=MemoryGovernanceStatus.ACTIVE, selection_trace_ref=None,
            audit_ref=episode.source_event_sha256)

    def _detect_conflicts(
            self, records: dict[str, GovernedMemoryRecord]
    ) -> dict[str, GovernedMemoryRecord]:
        """Mark every live ACTIVE side of an exactly-opposite same-domain pair.

        Independent records in the same environment + permission scope + action
        whose deltas are exact negatives are an open conflict: both parties
        stay in the audit/trace but are never averaged or voted. DELETED sides
        are excluded (the local content layer is gone); every other status side
        is retained as counter-evidence, so a new ACTIVE record opposite to a
        retained REVOKED/QUARANTINED/EXPIRED/SUPERSEDED or CONFLICT_OPEN record
        is itself quarantined as conflicting rather than allowed to win alone.
        """
        out = dict(records)
        order = sorted(records)
        victims: set[str] = set()
        for index_a, memory_id_a in enumerate(order):
            record_a = out[memory_id_a]
            for memory_id_b in order[index_a + 1:]:
                record_b = out[memory_id_b]
                if record_a.environment_id != record_b.environment_id or \
                        record_a.permission_scope != record_b.permission_scope or \
                        record_a.action != record_b.action:
                    continue
                if not _opposite_delta(record_a.delta, record_b.delta):
                    continue
                if record_a.status is MemoryGovernanceStatus.DELETED or \
                        record_b.status is MemoryGovernanceStatus.DELETED:
                    continue
                if record_a.status is MemoryGovernanceStatus.ACTIVE:
                    victims.add(memory_id_a)
                if record_b.status is MemoryGovernanceStatus.ACTIVE:
                    victims.add(memory_id_b)
        for memory_id in victims:
            record = out[memory_id]
            out[memory_id] = replace(record, status=MemoryGovernanceStatus.CONFLICT_OPEN)
        return out

    def _sync_consumer(self, consumer: _LedgerBoundMemoryConsumer,
                       ledger: Any, *, durable: bool = False) -> tuple[LedgerMemoryEpisode, ...]:
        try:
            if durable:
                return consumer.synchronize_durable(ledger)
            return consumer.synchronize(ledger)
        except _MemoryConsumerError as exc:
            raise MemoryGovernanceError(str(exc)) from exc

    def _request(self, request: Any) -> SelectionRequest:
        if isinstance(request, SelectionRequest):
            return request
        if isinstance(request, Mapping):
            return SelectionRequest.from_dict(request)
        raise MemoryGovernanceError(
            "request must be a SelectionRequest or strict mapping")

    # -- public read-only state ---------------------------------------------
    @property
    def revision(self) -> int:
        with self._lock:
            return self._revision

    @property
    def ordinal(self) -> int:
        with self._lock:
            return self._consumer.ordinal

    @property
    def ledger_head(self) -> int:
        with self._lock:
            return self._consumer.ledger_head

    @property
    def memory_enabled(self) -> bool:
        with self._lock:
            return self._memory_enabled

    @property
    def config(self) -> dict[str, Any]:
        with self._lock:
            return self._config_dict()

    @property
    def durable(self) -> dict[str, Any]:
        """Read-only durable-journal status; never touches the P1 ledger."""
        with self._lock:
            journal = self._journal
            open_now = self._durable and journal is not None and not journal.closed
            return {
                "enabled": self._durable, "path": self._journal_path,
                "open": open_now,
                "needs_reopen": self._durable_uncertain or (
                    journal is not None and journal.needs_reopen),
                "last_sequence": journal.last_sequence if (open_now and journal is not None) else None,
                "last_event_sha256": journal.last_event_sha256 if (open_now and journal is not None) else None,
                "size_bytes": journal.size_bytes if (open_now and journal is not None) else None,
                "journal_max_bytes": self._journal_max_bytes,
                "admitted_watermark": max(self._admitted_sources)
                if self._admitted_sources else None,
                "admitted_source_count": len(self._admitted_sources),
            }

    @property
    def durable_path(self) -> Optional[str]:
        with self._lock:
            return self._journal_path

    # -- durable receipt archive (T28) ---------------------------------------
    @property
    def receipt_archive_path(self) -> Optional[str]:
        """Configured durable receipt archive path, or None (retention off)."""
        with self._lock:
            return self._receipt_archive_path

    @property
    def receipts_archived(self) -> int:
        """Receipts that left the in-memory working set durably."""
        with self._lock:
            return self._consumer.receipts_archived

    def attach_receipt_archive(
            self, path: Optional[Any] = None, *,
            expect_records: Optional[int] = None,
            expect_head_sha256: Optional[str] = None) -> "GovernedMemoryStore":
        """Open, verify and own the durable receipt archive for this store.

        The archive lives under the caller's data root (never a home or temp
        directory) and is opened — and, when the caller declares a checkpoint
        head, checked against it — before any receipt is moved into it.  The
        store keeps the single writer handle (one owner per path) and shares it
        with its consumer.  A failure raises ``MemoryGovernanceError`` and
        leaves retention off, so the next overflow refuses the write instead of
        dropping evidence.
        """
        with self._lock:
            target = path if path is not None else self._receipt_archive_path
            if target is None:
                raise MemoryGovernanceError(
                    "attach_receipt_archive requires a path")
            target_str = os.fsdecode(os.fspath(target))
            try:
                archive = _GovernedReceiptArchive(
                    target_str, core_id=self.ledger_id, create=True,
                    expect_records=expect_records,
                    expect_head_sha256=expect_head_sha256)
            except _MemoryArchiveError as exc:
                raise MemoryGovernanceError(str(exc)) from exc
            head = self._consumer.ledger_head
            if archive.records > head and head > 0:
                archive.close()
                raise MemoryGovernanceError(
                    "the durable receipt archive holds more records "
                    f"({archive.records}) than the ledger head ({head}); "
                    "refusing an archive that cannot belong to this ledger")
            self._receipt_archive = archive
            self._receipt_archive_path = target_str
            self._consumer._share_receipt_archive(archive, target_str)
        return self

    def receipt_retention_status(self) -> dict[str, Any]:
        """Non-destructive receipt-retention diagnostics (never a full scan)."""
        with self._lock:
            status = dict(self._consumer.receipt_archive_status())
            status["ledger_id"] = self.ledger_id
            status["store_id"] = self.store_id
            status["configured_path"] = self._receipt_archive_path
            status["working_set_configured"] = self._receipt_working_set
            return status

    def receipt_archive_declaration(self) -> dict[str, Any]:
        """Compact archive declaration for the subject checkpoint (T28).

        Records where this subject's governed-memory evidence archive lives and
        what its chain head is, so a restart can assert that the archive it
        re-opens is exactly the one the checkpoint declared.
        """
        with self._lock:
            archive = self._receipt_archive
            if archive is not None:
                # 归档还开着：链头就是当前链头，同时记下最后已知值。
                self._last_archive_head_sha256 = archive.last_record_sha256
                records = self._consumer.receipts_archived
                head_sha256 = archive.last_record_sha256
                enabled = True
            else:
                # 归档已关闭（收尾边界）：仍然声明**最后已知**的链头，否则
                # 检查点会把"已关闭"写成"没有归档"，重启时就失去可校验的锚点。
                records = self._consumer.receipts_archived
                head_sha256 = self._last_archive_head_sha256
                enabled = records > 0 or head_sha256 is not None
            return {
                "path": self._receipt_archive_path,
                "enabled": enabled,
                "records": records,
                "head_sha256": head_sha256,
                "working_set": self._consumer.receipt_working_set,
                "working_set_entries": self._consumer.receipt_count,
                "ledger_head": self._consumer.ledger_head,
            }

    def verify_receipt_archive(self) -> Optional[dict[str, Any]]:
        """Re-read and re-hash the complete receipt chain; None when disabled."""
        with self._lock:
            archive = self._receipt_archive
            if archive is None:
                return None
            try:
                return dict(archive.verify().to_dict())
            except _MemoryArchiveError as exc:
                raise MemoryGovernanceError(str(exc)) from exc

    @property
    def records(self) -> tuple[GovernedMemoryRecord, ...]:
        """Consumable ACTIVE records; non-active content is never exposed here."""
        with self._lock:
            return tuple(sorted(
                (record for record in self._records.values() if record.consumable),
                key=lambda r: (r.source_ledger_sequence, r.memory_id)))

    @property
    def safe_records(self) -> tuple[dict[str, Any], ...]:
        """Status-safe projections for all retained non-deleted records."""
        with self._lock:
            return tuple(record.as_safe_dict() for record in sorted(
                self._records.values(),
                key=lambda r: (r.source_ledger_sequence, r.memory_id)))

    @property
    def receipts(self) -> tuple[LedgerEventReceipt, ...]:
        """Retained ledger event receipts (delegated to the bound consumer)."""
        with self._lock:
            return self._consumer.receipts

    @property
    def deletion_receipts(self) -> tuple[DeletionReceipt, ...]:
        """Minimal local-deletion receipts (never re-contain deleted content)."""
        with self._lock:
            return tuple(self._deletion_receipts[memory_id]
                         for memory_id in sorted(self._deletion_receipts))

    @property
    def deleted_memory_ids(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(sorted(self._deletion_receipts))

    def read_record(self, memory_id: str) -> Optional[GovernedMemoryRecord]:
        """Return full content only for an ACTIVE consumable record."""
        memory_id = _required_text(memory_id, "memory_id")
        with self._lock:
            record = self._records.get(memory_id)
            if record is None or not record.consumable:
                return None
            return record

    def read_record_safe(self, memory_id: str) -> Optional[dict[str, Any]]:
        """Status-safe record read; non-consumable content is redacted."""
        memory_id = _required_text(memory_id, "memory_id")
        with self._lock:
            record = self._records.get(memory_id)
            if record is None:
                return None
            return record.as_safe_dict()

    def read_status(self, memory_id: str) -> Optional[str]:
        """Return only the current status value (never decision content)."""
        memory_id = _required_text(memory_id, "memory_id")
        with self._lock:
            if memory_id in self._deletion_receipts:
                return MemoryGovernanceStatus.DELETED.value
            record = self._records.get(memory_id)
            if record is None:
                return None
            return record.status.value

    def read_receipt(self, ledger_sequence: int) -> Optional[LedgerEventReceipt]:
        """Return the retained ledger receipt for one sequence, or ``None``.

        T28: a receipt that left the in-memory working set is read back from
        the durable archive by its original id (the ledger sequence), so
        addressability does not depend on the working-set bound.
        """
        ledger_sequence = _int(ledger_sequence, "ledger_sequence", 1)
        with self._lock:
            return self._consumer.read_receipt_anywhere(ledger_sequence)

    def read_deletion_receipt(self, memory_id: str) -> Optional[DeletionReceipt]:
        memory_id = _required_text(memory_id, "memory_id")
        with self._lock:
            return self._deletion_receipts.get(memory_id)

    # -- receipt retention helpers (T28) -------------------------------------
    def _clone_consumer(self) -> Any:
        """Detach a candidate consumer view (same clone law as before).

        The snapshot round-trip is preserved; the only difference is that a
        consumer with a trimmed receipt working set now round-trips through
        ``receipts_archived`` instead of requiring every receipt in memory.
        The store's single archive handle is shared with the candidate so it
        can read the archived prefix and move further receipts into it.
        """
        try:
            candidate = _LedgerBoundMemoryConsumer.from_dict(
                self._consumer.to_dict(),
                receipt_archive=self._receipt_archive)
        except _MemoryConsumerError as exc:
            raise MemoryGovernanceError(str(exc)) from exc
        if self._receipt_archive is not None:
            candidate._share_receipt_archive(self._receipt_archive,
                                             self._receipt_archive_path)
        return candidate

    def _validate_ledger_prefix(self, candidate_consumer: Any,
                                ledger: Any) -> None:
        """Prove the already-synced ledger prefix is unchanged, receipt by receipt.

        Every sequence in ``1..head_before`` is compared against the receipt the
        consumer already holds — from its working set when present, otherwise
        from the durable archive, whose hash chain and fsync make the archived
        value immutable.  A prefix that changed is rejected exactly as before;
        the check is never reduced to a count or a digest.

        Cost (如实登记): this reads the ledger's complete committed WAL view, so
        one synchronization performs one extra full WAL read on top of the
        consumer's own read.  The check is kept per-receipt because a weaker
        commitment (count or digest) would not be equivalent.
        """
        head_before = candidate_consumer.ledger_head
        if head_before == 0:
            return
        _state, events = ledger.read_durable_snapshot()
        if len(events) < head_before:
            raise MemoryGovernanceError(
                "ledger head moved backwards; rejected")
        for sequence in range(1, head_before + 1):
            receipt = candidate_consumer.read_receipt_anywhere(sequence)
            if receipt is None:
                raise MemoryGovernanceError(
                    "a retained receipt is missing from both the working set "
                    "and the durable archive; refusing to trust the prefix")
            event = events[sequence - 1]
            if receipt.ledger_sequence != sequence or \
                    receipt.event_id != event["event_id"] or \
                    receipt.event_sha256 != event["event_sha256"]:
                raise MemoryGovernanceError(
                    "ledger prefix changed; only strict suffixes are accepted")

    def _trim_candidate_receipts(self, candidate_consumer: Any) -> int:
        """Move the candidate's oldest receipts into the archive, then verify
        conservation: working set + archived == synced ledger head."""
        try:
            moved = candidate_consumer._trim_receipts()
        except _MemoryConsumerError as exc:
            raise MemoryGovernanceError(str(exc)) from exc
        if candidate_consumer.receipt_count + candidate_consumer.receipts_archived \
                != candidate_consumer.ledger_head:
            raise MemoryGovernanceError(
                "receipt retention does not conserve the ledger prefix; "
                "refusing a state that would hide evidence")
        return moved

    # -- synchronization ----------------------------------------------------
    def _synchronize(self, ledger: Any, *, durable: bool) -> tuple[GovernedMemoryRecord, ...]:
        if not isinstance(ledger, _PredictionLifecycleLedger):
            raise MemoryGovernanceError(
                "synchronize_durable requires a PredictionLifecycleLedger instance"
                if durable else "synchronize requires a PredictionLifecycleLedger instance")
        if ledger.ledger_id != self.ledger_id:
            raise MemoryGovernanceError(
                "ledger identity does not match the configured ledger_id")
        with self._lock:
            candidate_consumer = self._clone_consumer()
            self._validate_ledger_prefix(candidate_consumer, ledger)
            self._sync_consumer(candidate_consumer, ledger, durable=durable)
            self._trim_candidate_receipts(candidate_consumer)
            candidate_records = dict(self._records)
            deleted = self._deletion_receipts
            new_records: list[GovernedMemoryRecord] = []
            for episode in candidate_consumer.episodes:
                memory_id = self._memory_id(episode.source_event_id)
                if memory_id in candidate_records or memory_id in deleted:
                    continue
                record = self._record_from_episode(episode)
                candidate_records[memory_id] = record
                new_records.append(record)
            if len(candidate_records) + len(deleted) != candidate_consumer.ordinal:
                raise MemoryGovernanceError(
                    "governed record count does not match the consumer ordinal")
            if len(candidate_records) > self.max_records:
                raise MemoryGovernanceError(
                    f"record capacity exceeded (max_records={self.max_records}); "
                    "memory is never silently evicted")
            old_head = self._consumer.ledger_head
            candidate_records = self._detect_conflicts(candidate_records)
            self._consumer = candidate_consumer
            self._records = candidate_records
            if new_records or candidate_consumer.ledger_head != old_head:
                self._revision += 1
            new_ids = {record.memory_id for record in new_records}
            return tuple(candidate_records[memory_id] for memory_id in sorted(
                new_ids, key=lambda value: (candidate_records[value].source_ledger_sequence,
                                             value)))

    def synchronize(self, ledger: Any) -> tuple[GovernedMemoryRecord, ...]:
        """Synchronize from the complete retained hot journal only."""
        with self._lock:
            if self._durable:
                raise MemoryGovernanceError(
                    "a durable store must synchronize through synchronize_durable; "
                    "ordinary synchronize() over the hot journal is never relaxed")
        return self._synchronize(ledger, durable=False)

    def synchronize_durable(self, ledger: Any) -> tuple[GovernedMemoryRecord, ...]:
        """Synchronize from the ledger's explicit public complete durable WAL view.

        In durable mode this additionally commits every newly admitted source
        (event id/sequence/SHA only, plus any re-derived conflict status) as one
        redacted operation event in the independent governance journal before the
        state is replaced; already-admitted sources are never re-journaled.
        """
        with self._lock:
            if self._durable:
                return self._synchronize_durable_journal(ledger)
        return self._synchronize(ledger, durable=True)

    def _synchronize_durable_journal(
            self, ledger: Any) -> tuple[GovernedMemoryRecord, ...]:
        """Durable admission sync: journal-then-replace with fail-closed checks."""
        if not isinstance(ledger, _PredictionLifecycleLedger):
            raise MemoryGovernanceError(
                "synchronize_durable requires a PredictionLifecycleLedger instance")
        if ledger.ledger_id != self.ledger_id:
            raise MemoryGovernanceError(
                "ledger identity does not match the configured ledger_id")
        self._require_durable_writable()
        with self._lock:
            candidate_consumer = self._clone_consumer()
            self._validate_ledger_prefix(candidate_consumer, ledger)
            self._sync_consumer(candidate_consumer, ledger, durable=True)
            self._trim_candidate_receipts(candidate_consumer)
            import os as _os
            if _os.environ.get("T28_DEBUG"):
                print(f"[t28-sync] store_head_before={self._consumer.ledger_head} "
                      f"candidate_head={candidate_consumer.ledger_head} "
                      f"candidate_ws={candidate_consumer.receipt_count} "
                      f"candidate_arch={candidate_consumer.receipts_archived}",
                      flush=True)
            candidate_records = dict(self._records)
            deleted = self._deletion_receipts
            admitted = dict(self._admitted_sources)
            new_records: list[GovernedMemoryRecord] = []
            for episode in candidate_consumer.episodes:
                memory_id = self._memory_id(episode.source_event_id)
                if memory_id in candidate_records or memory_id in deleted:
                    continue
                if episode.source_ledger_sequence in admitted:
                    raise MemoryGovernanceError(
                        "durable source sequence was admitted twice")
                record = self._record_from_episode(episode)
                candidate_records[memory_id] = record
                admitted[episode.source_ledger_sequence] = (
                    episode.source_event_id, episode.source_event_sha256)
                new_records.append(record)
            if len(candidate_records) + len(deleted) != candidate_consumer.ordinal:
                raise MemoryGovernanceError(
                    "governed record count does not match the consumer ordinal")
            if len(candidate_records) > self.max_records:
                raise MemoryGovernanceError(
                    f"record capacity exceeded (max_records={self.max_records}); "
                    "memory is never silently evicted")
            conflicted = self._detect_conflicts(candidate_records)
            ops: list[dict[str, Any]] = []
            for record in new_records:
                ops.append({"op": "admit_source",
                            "source_event_id": record.source_event_id,
                            "source_ledger_sequence": record.source_ledger_sequence,
                            "source_event_sha256": record.source_event_sha256})
            for memory_id in sorted(conflicted):
                status = conflicted[memory_id].status
                previous = self._records.get(memory_id)
                pre_status = (previous.status if previous is not None
                              else MemoryGovernanceStatus.ACTIVE)
                if status is not pre_status:
                    ops.append({"op": "set_status", "memory_id": memory_id,
                                "status": status.value})
            if not ops:
                # 没有需要 journal 的准入操作时，**仍要把已经同步过的 receipt
                # 视图接上**（T28）：receipt 工作集与归档的推进本身就是耐久状态
                # （归档已 fsync），而它不进 journal。旧实现在这里直接返回，使
                # 存储的内存视图永远停在 head=0，归档虽然长起来却不可寻址。
                if candidate_consumer.ledger_head != self._consumer.ledger_head:
                    self._consumer = candidate_consumer
                return ()
            state = _DurableState(
                consumer=candidate_consumer, records=conflicted,
                deletion_receipts=deleted, ttl_policies=dict(self._ttl_policies),
                clock=self._clock, memory_enabled=self._memory_enabled,
                selection_audits=dict(self._selection_audits),
                admitted_sources=admitted, revision=self._revision + 1)
            event = self._build_durable_event(
                event_type="source_sync",
                operation_id=f"{self.store_id}:op:source_sync:{state.revision}",
                source_sequence=self._durable_source_sequence(ops), ops=ops,
                revision_before=self._revision, revision_after=state.revision,
                state=state)
            self._commit_durable_state(state, event)
            new_ids = {record.memory_id for record in new_records}
            return tuple(candidate_records[memory_id] for memory_id in sorted(
                new_ids, key=lambda value: (
                    candidate_records[value].source_ledger_sequence, value)))

    # -- governed selection funnel ------------------------------------------
    def _funnel(self, req: SelectionRequest) -> _FunnelResult:
        """One deterministic pure funnel pass over the current governed records."""
        replay_hash = self._selection_replay_hash(
            req, tuple(self._records.values()), tuple(self._deletion_receipts))
        if not self._memory_enabled:
            return _FunnelResult.abstain(ABSTAIN_REASON_MEMORY_DISABLED,
                                         req.holdout_event_ids, replay_hash)
        open_conflicts = [
            r for r in self._records.values()
            if r.status is MemoryGovernanceStatus.CONFLICT_OPEN
            and r.environment_id == req.environment_id
            and r.permission_scope == req.permission_scope]
        if open_conflicts:
            sources = tuple(_conflict_source_from_record(r) for r in sorted(
                open_conflicts, key=lambda r: (r.source_ledger_sequence, r.memory_id)))
            return _FunnelResult.abstain(ABSTAIN_REASON_CONFLICT_OPEN,
                                         req.holdout_event_ids, replay_hash,
                                         conflict_sources=sources)
        active = [r for r in self._records.values()
                  if r.status is MemoryGovernanceStatus.ACTIVE]
        if not active:
            return _FunnelResult.abstain(ABSTAIN_REASON_NO_ACTIVE_MEMORY,
                                         req.holdout_event_ids, replay_hash)
        in_environment = [r for r in active
                          if r.environment_id == req.environment_id]
        if not in_environment:
            return _FunnelResult.abstain(ABSTAIN_REASON_ENVIRONMENT_MISMATCH,
                                         req.holdout_event_ids, replay_hash)
        in_scope = [r for r in in_environment
                    if r.permission_scope == req.permission_scope]
        if not in_scope:
            return _FunnelResult.abstain(ABSTAIN_REASON_PERMISSION_SCOPE_MISMATCH,
                                         req.holdout_event_ids, replay_hash)
        consumable: list[GovernedMemoryRecord] = []
        ttl_blocked: list[GovernedMemoryRecord] = []
        for record in in_scope:
            policy = self._ttl_policies.get(record.ttl_policy_ref)
            if policy is None:
                ttl_blocked.append(record)
                continue
            if policy.ttl_type is TTLCategory.NO_TTL:
                consumable.append(record)
                continue
            expires_at = policy.expires_at
            if policy.clock_epoch != req.clock.clock_epoch or \
                    (expires_at is not None and req.clock.mono_tick >= expires_at):
                ttl_blocked.append(record)
                continue
            consumable.append(record)
        if not consumable:
            if ttl_blocked:
                return _FunnelResult.abstain(ABSTAIN_REASON_TTL_NOT_CONSUMABLE,
                                             req.holdout_event_ids, replay_hash)
            return _FunnelResult.abstain(ABSTAIN_REASON_NO_ACTIVE_MEMORY,
                                         req.holdout_event_ids, replay_hash)
        holdout_set = frozenset(req.holdout_event_ids)
        kept = [r for r in consumable if r.source_event_id not in holdout_set]
        if not kept:
            return _FunnelResult.abstain(ABSTAIN_REASON_HOLDOUT_BLOCKED,
                                         req.holdout_event_ids, replay_hash)
        supports: dict[int, tuple[GovernedMemoryRecord, ...]] = {}
        for action in req.allowed_actions:
            group = tuple(sorted(
                (r for r in kept if r.action == action),
                key=lambda r: (r.source_ledger_sequence, r.memory_id)))
            if not group:
                return _FunnelResult.abstain(ABSTAIN_REASON_UNSUPPORTED_ACTION,
                                             req.holdout_event_ids, replay_hash)
            supports[action] = group
        predictions: dict[int, tuple[float, ...]] = {}
        scores: dict[int, float] = {}
        for action, group in supports.items():
            deltas = [r.delta for r in group]
            mean_delta = tuple(sum(d[i] for d in deltas) / len(deltas)
                               for i in range(len(req.values)))
            prediction = tuple(value + mean
                               for value, mean in zip(req.values, mean_delta))
            score = sum(abs(pred - target)
                        for pred, target in zip(prediction, req.target_values))
            predictions[action] = prediction
            scores[action] = float(score)
        chosen_action = min(supports, key=lambda action: (scores[action], action))
        used_records = tuple(sorted(
            (r for group in supports.values() for r in group),
            key=lambda r: (r.source_ledger_sequence, r.memory_id)))
        uses = tuple(_use_from_record(r) for r in used_records)
        return _FunnelResult(SelectionStatus.SELECTED, GOVERNED_REASON_DECIDED,
                             chosen_action, MappingProxyType(predictions),
                             MappingProxyType(scores), uses, (), replay_hash,
                             req.holdout_event_ids)

    def select(self, request: Any) -> SelectionTrace:
        """Return one full governed selection trace (a recorded selection write).

        The funnel is pure and deterministic; when it selects, the consumed
        ``ACTIVE`` records are stamped with the stable, deterministic
        ``selection_trace_ref`` (idempotent: repeated identical selections stamp
        the same id and do not change revision). ``ABSTAIN`` never carries a
        chosen action, predictions, scores or uses.
        """
        req = self._request(request)
        with self._lock:
            if self._durable:
                self._require_durable_decision_consistent()
            dimensions = {len(record.delta) for record in self._records.values()
                          if record.status is MemoryGovernanceStatus.ACTIVE}
            if dimensions and (len(dimensions) != 1 or len(req.values) not in dimensions):
                raise MemoryGovernanceError(
                    "request vector dimension does not match governed memory records")
            funnel = self._funnel(req)
            trace = self._trace_from_funnel(req, funnel)
            if funnel.status is SelectionStatus.SELECTED:
                if self._durable:
                    return self._durable_select_commit(funnel, trace)
                changed = False
                for use in funnel.uses:
                    record = self._records.get(use.memory_id)
                    if record is None or record.status is not MemoryGovernanceStatus.ACTIVE:
                        raise MemoryGovernanceError(
                            "internal selection references a non-consumable record")
                    if record.selection_trace_ref != trace.selection_id:
                        self._records[use.memory_id] = replace(
                            record, selection_trace_ref=trace.selection_id)
                        changed = True
                if changed:
                    self._revision += 1
            return trace

    def _durable_select_commit(
            self, funnel: _FunnelResult,
            trace: "SelectionTrace") -> "SelectionTrace":
        """Persist one SELECTED decision: redacted audit + selection_trace_ref.

        ``ABSTAIN`` never reaches here and ``decide`` never writes the journal.
        The audit is minimal (no chosen action, predictions, scores, uses or
        delta) and it is the only durable artifact behind ``selection_trace_ref``.
        """
        state = self._current_durable_state()
        audit: dict[str, Any] = {
            "selection_id": trace.selection_id, "request_id": trace.request_id,
            "environment_id": trace.environment_id,
            "permission_scope": trace.permission_scope, "status": "SELECTED",
            "reason": funnel.reason, "replay_hash": funnel.replay_hash,
            "audit_ref": trace.audit_ref, "clock": trace.clock.to_dict(),
            "holdout_event_ids": sorted(trace.holdout_event_ids),
            "source_event_sha256s": [use.source_event_sha256 for use in funnel.uses],
            "source_memory_ids": sorted(use.memory_id for use in funnel.uses),
            "funnel_version": FUNNEL_VERSION,
        }
        ops: list[dict[str, Any]] = []
        changed = False
        if trace.selection_id not in state.selection_audits:
            if len(state.selection_audits) >= _MAX_SELECTION_AUDITS:
                raise MemoryGovernanceError(
                    f"selection audit capacity exceeded "
                    f"({_MAX_SELECTION_AUDITS}); the whole selection is refused")
            ops.append({"op": "selection_audit", **audit})
            state.selection_audits[trace.selection_id] = _freeze(audit)
            changed = True
        used_source_sequences = [0]
        for use in funnel.uses:
            record = state.records.get(use.memory_id)
            if record is None or record.status is not MemoryGovernanceStatus.ACTIVE:
                raise MemoryGovernanceError(
                    "internal selection references a non-consumable record")
            used_source_sequences.append(record.source_ledger_sequence)
            if record.selection_trace_ref != trace.selection_id:
                state.records[use.memory_id] = replace(
                    record, selection_trace_ref=trace.selection_id)
                ops.append({"op": "stamp_selection", "memory_id": use.memory_id,
                            "selection_trace_ref": trace.selection_id})
                changed = True
        if not changed:
            return trace
        if len(state.selection_audits) > _MAX_SELECTION_AUDITS:
            raise MemoryGovernanceError(
                f"selection audit capacity exceeded "
                f"({_MAX_SELECTION_AUDITS}); the whole selection is refused")
        state.revision += 1
        event = self._build_durable_event(
            event_type="selection",
            operation_id=f"{self.store_id}:op:selection:{state.revision}",
            source_sequence=max(used_source_sequences), ops=ops,
            revision_before=self._revision, revision_after=state.revision,
            state=state)
        self._commit_durable_state(state, event)
        return trace

    def decide(self, request: Any) -> GovernedDecision:
        """Return one governed decision from the same deterministic funnel.

        Pure read: never mutates state, never stamps records and never bumps
        ``revision``. ``ABSTAIN`` never carries a chosen action, predictions,
        scores or uses.
        """
        req = self._request(request)
        with self._lock:
            if self._durable:
                self._require_durable_decision_consistent()
            dimensions = {len(record.delta) for record in self._records.values()
                          if record.status is MemoryGovernanceStatus.ACTIVE}
            if dimensions and (len(dimensions) != 1 or len(req.values) not in dimensions):
                raise MemoryGovernanceError(
                    "request vector dimension does not match governed memory records")
            funnel = self._funnel(req)
            selection_id = self._selection_id(funnel.replay_hash, funnel.status,
                                              funnel.reason)
            return self._decision_from_funnel(req, funnel, selection_id)

    def _trace_from_funnel(self, req: SelectionRequest, funnel: _FunnelResult) -> SelectionTrace:
        selection_id = self._selection_id(funnel.replay_hash, funnel.status,
                                          funnel.reason)
        sources = tuple(use.source_event_sha256 for use in funnel.uses)
        if not sources:
            sources = tuple(source.source_event_sha256
                            for source in funnel.conflict_sources)
        audit_ref = _digest({"selection_id": selection_id, "reason": funnel.reason,
                            "sources": list(sources)})
        return SelectionTrace(
            selection_id=selection_id, request_id=req.request_id,
            environment_id=req.environment_id, permission_scope=req.permission_scope,
            clock=req.clock, funnel_version=FUNNEL_VERSION, status=funnel.status,
            chosen_action=funnel.chosen_action, uses=funnel.uses,
            reason=funnel.reason, replay_hash=funnel.replay_hash,
            holdout_event_ids=req.holdout_event_ids,
            conflict_sources=funnel.conflict_sources, audit_ref=audit_ref)

    def _decision_from_funnel(self, req: SelectionRequest, funnel: _FunnelResult,
                              selection_id: str) -> GovernedDecision:
        status = (DecisionStatus.DECIDED if funnel.status is SelectionStatus.SELECTED
                  else DecisionStatus.ABSTAIN)
        decision_id = self._decision_id(selection_id, funnel.status, funnel.reason,
                                        funnel.chosen_action, funnel.predictions,
                                        funnel.scores, funnel.uses)
        return GovernedDecision(
            decision_id=decision_id, request_id=req.request_id,
            environment_id=req.environment_id,
            permission_scope=req.permission_scope, status=status,
            chosen_action=funnel.chosen_action,
            predictions_by_action=funnel.predictions,
            scores_by_action=funnel.scores, uses=funnel.uses,
            reason=funnel.reason, replay_hash=funnel.replay_hash,
            trace_ref=selection_id)

    # -- permission-guarded governance writes -------------------------------
    def _guard_actor(self, actor: Any) -> GovernanceActor:
        actor = _enum(actor, GovernanceActor, "actor")
        if actor is GovernanceActor.AGENT:
            raise MemoryGovernanceError(
                "AGENT cannot perform a governed memory mutation")
        return actor

    def _check_scope(self, record: GovernedMemoryRecord, permission_scope: str,
                     environment_id: str, operation: str) -> None:
        if record.permission_scope != permission_scope:
            raise MemoryGovernanceError(
                f"{operation} permission scope does not match the request")
        if record.environment_id != environment_id:
            raise MemoryGovernanceError(
                f"{operation} environment does not match the request")

    def revoke(self, memory_id: str, actor: Any, permission_scope: str,
               environment_id: str, reason: str = "revoked") -> GovernedMemoryRecord:
        """Revoke one governed record locally; only USER/VERIFIER may revoke.

        The ledger is never touched. AGENT actors, unknown records, already-
        revoked records and permission/environment mismatches are rejected with
        no state change.
        """
        memory_id = _required_text(memory_id, "memory_id")
        actor = self._guard_actor(actor)
        permission_scope = _required_text(permission_scope, "permission_scope")
        environment_id = _required_text(environment_id, "environment_id")
        reason = _required_text(reason, "reason")
        with self._lock:
            record = self._records.get(memory_id)
            if record is None:
                if memory_id in self._deletion_receipts:
                    raise MemoryGovernanceError(
                        "memory record is already locally deleted")
                raise MemoryGovernanceError(f"unknown memory record {memory_id}")
            if record.status is MemoryGovernanceStatus.REVOKED:
                raise MemoryGovernanceError("memory record is already revoked")
            self._check_scope(record, permission_scope, environment_id, "revoke")
            revoked = replace(record, status=MemoryGovernanceStatus.REVOKED)
            if self._durable:
                self._require_durable_writable()
                state = self._current_durable_state()
                state.records[memory_id] = revoked
                state.revision += 1
                event = self._build_durable_event(
                    event_type="revoke",
                    operation_id=f"{self.store_id}:op:revoke:{state.revision}",
                    source_sequence=record.source_ledger_sequence,
                    ops=[{"op": "set_status", "memory_id": memory_id,
                          "status": MemoryGovernanceStatus.REVOKED.value}],
                    revision_before=self._revision, revision_after=state.revision,
                    state=state)
                self._commit_durable_state(state, event)
                return revoked
            self._records[memory_id] = revoked
            self._revision += 1
            return revoked

    def supersede(self, memory_id: str, actor: Any, permission_scope: str,
                  environment_id: str, reason: str = "superseded") -> GovernedMemoryRecord:
        """Mark one governed record superseded; only USER/VERIFIER may act.

        Guards mirror ``revoke``; the original ledger fact stays retained in
        the audit chain.
        """
        memory_id = _required_text(memory_id, "memory_id")
        actor = self._guard_actor(actor)
        permission_scope = _required_text(permission_scope, "permission_scope")
        environment_id = _required_text(environment_id, "environment_id")
        reason = _required_text(reason, "reason")
        with self._lock:
            record = self._records.get(memory_id)
            if record is None:
                if memory_id in self._deletion_receipts:
                    raise MemoryGovernanceError(
                        "memory record is already locally deleted")
                raise MemoryGovernanceError(f"unknown memory record {memory_id}")
            if record.status is MemoryGovernanceStatus.SUPERSEDED:
                raise MemoryGovernanceError("memory record is already superseded")
            self._check_scope(record, permission_scope, environment_id, "supersede")
            superseded = replace(record, status=MemoryGovernanceStatus.SUPERSEDED)
            if self._durable:
                self._require_durable_writable()
                state = self._current_durable_state()
                state.records[memory_id] = superseded
                state.revision += 1
                event = self._build_durable_event(
                    event_type="supersede",
                    operation_id=f"{self.store_id}:op:supersede:{state.revision}",
                    source_sequence=record.source_ledger_sequence,
                    ops=[{"op": "set_status", "memory_id": memory_id,
                          "status": MemoryGovernanceStatus.SUPERSEDED.value}],
                    revision_before=self._revision, revision_after=state.revision,
                    state=state)
                self._commit_durable_state(state, event)
                return superseded
            self._records[memory_id] = superseded
            self._revision += 1
            return superseded

    def apply_ttl_policy(self, memory_id: str, ttl_policy: Any, actor: Any,
                         permission_scope: str,
                         environment_id: str) -> GovernedMemoryRecord:
        """Attach a caller-proven TTL policy to one governed record.

        Only USER/VERIFIER may attach a TTL policy and the request must match
        the record's permission scope and environment. The policy is registered
        under its own id; re-using an existing id with different semantics is
        refused. TTL judgment itself never reads time: it only ever accepts the
        caller's ``GovernanceClock``.
        """
        memory_id = _required_text(memory_id, "memory_id")
        actor = self._guard_actor(actor)
        permission_scope = _required_text(permission_scope, "permission_scope")
        environment_id = _required_text(environment_id, "environment_id")
        policy = _as_ttl_policy(ttl_policy)
        with self._lock:
            record = self._records.get(memory_id)
            if record is None:
                if memory_id in self._deletion_receipts:
                    raise MemoryGovernanceError(
                        "memory record is already locally deleted")
                raise MemoryGovernanceError(f"unknown memory record {memory_id}")
            self._check_scope(record, permission_scope, environment_id, "apply_ttl_policy")
            existing = self._ttl_policies.get(policy.policy_id)
            if existing is not None and existing != policy:
                raise MemoryGovernanceError(
                    "TTL policy id reuse with different semantics is refused")
            if self._durable:
                self._require_durable_writable()
                state = self._current_durable_state()
                existing_state = state.ttl_policies.get(policy.policy_id)
                if existing_state is not None and existing_state != policy:
                    raise MemoryGovernanceError(
                        "TTL policy id reuse with different semantics is refused")
                if record.ttl_policy_ref == policy.policy_id and \
                        existing_state is not None:
                    return record
                state.ttl_policies[policy.policy_id] = policy
                replaced = replace(record, ttl_policy_ref=policy.policy_id)
                state.records[memory_id] = replaced
                state.revision += 1
                event = self._build_durable_event(
                    event_type="ttl_policy",
                    operation_id=f"{self.store_id}:op:ttl_policy:{state.revision}",
                    source_sequence=record.source_ledger_sequence,
                    ops=[{"op": "register_ttl_policy", "memory_id": memory_id,
                          "ttl_policy_ref": policy.policy_id,
                          "policy_id": policy.policy_id, "policy": policy.to_dict()}],
                    revision_before=self._revision, revision_after=state.revision,
                    state=state)
                self._commit_durable_state(state, event)
                return replaced
            if existing is None:
                self._ttl_policies[policy.policy_id] = policy
            if record.ttl_policy_ref == policy.policy_id:
                return record
            replaced = replace(record, ttl_policy_ref=policy.policy_id)
            self._records[memory_id] = replaced
            self._revision += 1
            return replaced

    # -- TTL clock state machine --------------------------------------------
    def advance_clock(self, clock: Any) -> None:
        """Advance the store's caller-supplied clock and evaluate finite TTL.

        Finite TTL expires only inside one epoch when ``mono_tick >= expires_at``.
        An epoch change or a same-epoch tick rollback never auto-expires: every
        finite-TTL ``ACTIVE`` record moves to ``QUARANTINED`` (fail-closed
        review) and no expiry is performed. The first clock establishment has no
        discontinuity to fail closed, so the caller's clock is authoritative and
        ordinary finite-TTL judgment applies. ``NO_TTL`` records are never
        affected by any clock. All TTL judgments accept exactly the caller's
        ``GovernanceClock``.
        """
        clock = _as_clock(clock)
        with self._lock:
            if self._durable:
                self._require_durable_writable()
                state = self._current_durable_state()
                previous = state.clock
                ops: list[dict[str, Any]] = []
                discontinuity = previous is not None and (
                    clock.clock_epoch != previous.clock_epoch or
                    (clock.clock_epoch == previous.clock_epoch and
                     clock.mono_tick < previous.mono_tick))
                if discontinuity:
                    for memory_id, record in list(state.records.items()):
                        policy = state.ttl_policies.get(record.ttl_policy_ref)
                        if policy is None or not policy.is_finite or \
                                record.status is not MemoryGovernanceStatus.ACTIVE:
                            continue
                        state.records[memory_id] = replace(
                            record, status=MemoryGovernanceStatus.QUARANTINED)
                        ops.append({"op": "set_status", "memory_id": memory_id,
                                    "status": MemoryGovernanceStatus.QUARANTINED.value})
                else:
                    for memory_id, record in list(state.records.items()):
                        policy = state.ttl_policies.get(record.ttl_policy_ref)
                        if policy is None or not policy.is_finite or \
                                record.status is not MemoryGovernanceStatus.ACTIVE:
                            continue
                        expires_at = policy.expires_at
                        if policy.clock_epoch != clock.clock_epoch:
                            state.records[memory_id] = replace(
                                record, status=MemoryGovernanceStatus.QUARANTINED)
                            ops.append({"op": "set_status", "memory_id": memory_id,
                                        "status": MemoryGovernanceStatus.QUARANTINED.value})
                        elif expires_at is not None and clock.mono_tick >= expires_at:
                            state.records[memory_id] = replace(
                                record, status=MemoryGovernanceStatus.EXPIRED)
                            ops.append({"op": "set_status", "memory_id": memory_id,
                                        "status": MemoryGovernanceStatus.EXPIRED.value})
                if clock != previous:
                    ops.append({"op": "set_clock", "clock": clock.to_dict()})
                state.clock = clock
                if not ops:
                    return
                state.revision += 1
                event = self._build_durable_event(
                    event_type="advance_clock",
                    operation_id=f"{self.store_id}:op:advance_clock:{state.revision}",
                    source_sequence=0, ops=ops,
                    revision_before=self._revision, revision_after=state.revision,
                    state=state)
                self._commit_durable_state(state, event)
                return
            previous = self._clock
            changed = False
            discontinuity = previous is not None and (
                clock.clock_epoch != previous.clock_epoch or
                (clock.clock_epoch == previous.clock_epoch and
                 clock.mono_tick < previous.mono_tick))
            if discontinuity:
                # Fail-closed: no auto-expiry; finite-TTL ACTIVE records move to
                # QUARANTINED review and the caller clock is recorded as-is.
                for memory_id, record in list(self._records.items()):
                    policy = self._ttl_policies.get(record.ttl_policy_ref)
                    if policy is None or not policy.is_finite or \
                            record.status is not MemoryGovernanceStatus.ACTIVE:
                        continue
                    self._records[memory_id] = replace(
                        record, status=MemoryGovernanceStatus.QUARANTINED)
                    changed = True
            else:
                # First clock establishment or a same-epoch monotone advance:
                # the caller's clock is authoritative, so finite TTL expiry is
                # judged directly (an epoch mismatch is fail-closed review).
                for memory_id, record in list(self._records.items()):
                    policy = self._ttl_policies.get(record.ttl_policy_ref)
                    if policy is None or not policy.is_finite or \
                            record.status is not MemoryGovernanceStatus.ACTIVE:
                        continue
                    expires_at = policy.expires_at
                    if policy.clock_epoch != clock.clock_epoch:
                        self._records[memory_id] = replace(
                            record, status=MemoryGovernanceStatus.QUARANTINED)
                        changed = True
                    elif expires_at is not None and clock.mono_tick >= expires_at:
                        self._records[memory_id] = replace(
                            record, status=MemoryGovernanceStatus.EXPIRED)
                        changed = True
            self._clock = clock
            if changed:
                self._revision += 1

    def expire_due(self, clock: Any) -> None:
        """Direct TTL sweep with the caller's clock (no continuity bookkeeping).

        Finite-TTL ``ACTIVE`` records expire only when the policy's bound epoch
        equals the caller's clock epoch and ``mono_tick >= expires_at``; an
        epoch mismatch is fail-closed into ``QUARANTINED`` review and never
        auto-expires.
        """
        clock = _as_clock(clock)
        with self._lock:
            if self._durable:
                self._require_durable_writable()
                state = self._current_durable_state()
                ops: list[dict[str, Any]] = []
                for memory_id, record in list(state.records.items()):
                    policy = state.ttl_policies.get(record.ttl_policy_ref)
                    if policy is None or not policy.is_finite or \
                            record.status is not MemoryGovernanceStatus.ACTIVE:
                        continue
                    expires_at = policy.expires_at
                    if policy.clock_epoch != clock.clock_epoch:
                        state.records[memory_id] = replace(
                            record, status=MemoryGovernanceStatus.QUARANTINED)
                        ops.append({"op": "set_status", "memory_id": memory_id,
                                    "status": MemoryGovernanceStatus.QUARANTINED.value})
                    elif expires_at is not None and clock.mono_tick >= expires_at:
                        state.records[memory_id] = replace(
                            record, status=MemoryGovernanceStatus.EXPIRED)
                        ops.append({"op": "set_status", "memory_id": memory_id,
                                    "status": MemoryGovernanceStatus.EXPIRED.value})
                if not ops:
                    return
                state.revision += 1
                event = self._build_durable_event(
                    event_type="expire_due",
                    operation_id=f"{self.store_id}:op:expire_due:{state.revision}",
                    source_sequence=0, ops=ops,
                    revision_before=self._revision, revision_after=state.revision,
                    state=state)
                self._commit_durable_state(state, event)
                return
            changed = False
            for memory_id, record in list(self._records.items()):
                policy = self._ttl_policies.get(record.ttl_policy_ref)
                if policy is None or not policy.is_finite or \
                        record.status is not MemoryGovernanceStatus.ACTIVE:
                    continue
                expires_at = policy.expires_at
                if policy.clock_epoch != clock.clock_epoch:
                    self._records[memory_id] = replace(
                        record, status=MemoryGovernanceStatus.QUARANTINED)
                    changed = True
                elif expires_at is not None and clock.mono_tick >= expires_at:
                    self._records[memory_id] = replace(
                        record, status=MemoryGovernanceStatus.EXPIRED)
                    changed = True
            if changed:
                self._revision += 1

    def review_epoch(self, clock: Any) -> tuple[GovernedMemoryRecord, ...]:
        """Review a fail-closed epoch discontinuity and un-quarantine records.

        Returns the records released back to ``ACTIVE``. The caller proves the
        trusted ``GovernanceClock``; after review, subsequent ``advance_clock``
        / ``expire_due`` sweeps resume ordinary finite-TTL judgment.
        """
        clock = _as_clock(clock)
        with self._lock:
            if self._durable:
                self._require_durable_writable()
                state = self._current_durable_state()
                released: list[GovernedMemoryRecord] = []
                ops: list[dict[str, Any]] = []
                for memory_id, record in list(state.records.items()):
                    if record.status is MemoryGovernanceStatus.QUARANTINED:
                        active = replace(record, status=MemoryGovernanceStatus.ACTIVE)
                        state.records[memory_id] = active
                        ops.append({"op": "set_status", "memory_id": memory_id,
                                    "status": MemoryGovernanceStatus.ACTIVE.value})
                        released.append(active)
                if clock != state.clock:
                    ops.append({"op": "set_clock", "clock": clock.to_dict()})
                state.clock = clock
                if not ops:
                    return ()
                state.revision += 1
                event = self._build_durable_event(
                    event_type="review_epoch",
                    operation_id=f"{self.store_id}:op:review_epoch:{state.revision}",
                    source_sequence=0, ops=ops,
                    revision_before=self._revision, revision_after=state.revision,
                    state=state)
                self._commit_durable_state(state, event)
                return tuple(sorted(released,
                                    key=lambda r: (r.source_ledger_sequence, r.memory_id)))
            released: list[GovernedMemoryRecord] = []
            for memory_id, record in list(self._records.items()):
                if record.status is MemoryGovernanceStatus.QUARANTINED:
                    active = replace(record, status=MemoryGovernanceStatus.ACTIVE)
                    self._records[memory_id] = active
                    released.append(active)
            self._clock = clock
            if released:
                self._revision += 1
            return tuple(sorted(released,
                                key=lambda r: (r.source_ledger_sequence, r.memory_id)))

    # -- leader local deletion ----------------------------------------------
    def delete_local(self, memory_id: str, actor: Any, permission_scope: str,
                     environment_id: str, reason: str = "deleted") -> DeletionReceipt:
        """Delete one governed record locally; only USER/VERIFIER may delete.

        Local record content is dropped first (so the record, its caches and
        its selections become unconsumable), then a minimal receipt is created
        whose ``source_ledger_fact_retained`` is always ``True``: this is a
        local candidate-derived-layer deletion and never a claim that the
        original ledger fact was deleted. The receipt carries only identities
        and the content scope hash -- never action/observation/outcome/delta.
        AGENT actors, permission/environment mismatches and unknown/already-
        deleted records are rejected with no state change.
        """
        memory_id = _required_text(memory_id, "memory_id")
        actor = self._guard_actor(actor)
        permission_scope = _required_text(permission_scope, "permission_scope")
        environment_id = _required_text(environment_id, "environment_id")
        reason = _required_text(reason, "reason")
        with self._lock:
            record = self._records.get(memory_id)
            if record is None:
                if memory_id in self._deletion_receipts:
                    raise MemoryGovernanceError(
                        "memory record is already locally deleted")
                raise MemoryGovernanceError(f"unknown memory record {memory_id}")
            self._check_scope(record, permission_scope, environment_id, "delete_local")
            scope_hash = record.content_hash
            deleted_layers = ("records", "caches", "selections")
            receipt = DeletionReceipt(
                receipt_id=self._deletion_receipt_id(
                    memory_id, record.source_event_id,
                    record.source_ledger_sequence, scope_hash, deleted_layers,
                    reason, actor, record.source_event_sha256),
                memory_id=memory_id, source_event_id=record.source_event_id,
                source_ledger_sequence=record.source_ledger_sequence,
                scope_hash=scope_hash, deleted_layers=deleted_layers,
                source_ledger_fact_retained=True,
                reason=reason, actor=actor, evidence_ref=record.source_event_sha256)
            if self._durable:
                self._require_durable_writable()
                state = self._current_durable_state()
                del state.records[memory_id]
                state.deletion_receipts[memory_id] = receipt
                state.revision += 1
                event = self._build_durable_event(
                    event_type="delete_local",
                    operation_id=f"{self.store_id}:op:delete_local:{state.revision}",
                    source_sequence=record.source_ledger_sequence,
                    ops=[{"op": "delete_local", "receipt": receipt.to_dict()}],
                    revision_before=self._revision, revision_after=state.revision,
                    state=state)
                self._commit_durable_state(state, event)
                return receipt
            del self._records[memory_id]
            self._deletion_receipts[memory_id] = receipt
            self._revision += 1
            return receipt

    # -- local writes -------------------------------------------------------
    def set_memory_enabled(self, value: bool) -> None:
        """Set the governed memory switch; strict bool, no implicit fallback."""
        value = _bool(value, "value")
        with self._lock:
            if self._durable:
                self._require_durable_writable()
                try:
                    candidate_consumer = _LedgerBoundMemoryConsumer.from_dict(
                        self._consumer.to_dict())
                except _MemoryConsumerError as exc:
                    raise MemoryGovernanceError(str(exc)) from exc
                candidate_consumer.set_memory_enabled(value)
                state = self._current_durable_state()
                state.consumer = candidate_consumer
                state.memory_enabled = value
                state.revision += 1
                event = self._build_durable_event(
                    event_type="set_memory_enabled",
                    operation_id=f"{self.store_id}:op:set_memory_enabled:{state.revision}",
                    source_sequence=0,
                    ops=[{"op": "set_memory_enabled", "value": value}],
                    revision_before=self._revision, revision_after=state.revision,
                    state=state)
                self._commit_durable_state(state, event)
                return
            self._memory_enabled = value
            self._consumer.set_memory_enabled(value)
            self._revision += 1

    # -- durable lifecycle ---------------------------------------------------
    @classmethod
    def create_durable(cls, path: Any, ledger: Any, *, max_events: int = 2048,
                       max_records: int = 512, memory_enabled: bool = True,
                       store_id: str = "dn-memory-governance-v1",
                       permission_scope: str = "p1-sim-domain",
                       journal_max_bytes: int = _DEFAULT_JOURNAL_MAX_BYTES,
                       archive_path: Optional[Any] = None,
                       receipt_working_set: Optional[int] = None
                       ) -> "GovernedMemoryStore":
        """Create a durable governed store over one independent journal path.

        Only a real ``PredictionLifecycleLedger`` is accepted. The current
        COMPLETE durable fact source is validated first through
        ``ledger.read_durable_journal()`` and
        ``LedgerBoundMemoryConsumer.synchronize_durable``; then an independent
        genesis journal is created at ``path`` and the current source set is
        admitted as one redacted operation event. The P1 ledger is never
        written to; the governance journal is a separate path/lock/schema.

        ``archive_path`` (T28) enables durable receipt retention: the archive
        must live under the caller's data root, is opened and verified before
        the journal is created, and receives the oldest receipts once the
        in-memory working set is full.  An unusable archive refuses creation
        instead of silently running without retention.
        """
        if not isinstance(ledger, _PredictionLifecycleLedger):
            raise MemoryGovernanceError(
                "create_durable requires a real PredictionLifecycleLedger instance")
        try:
            path_str = os.fspath(path)
        except TypeError as exc:
            raise MemoryGovernanceError(
                "durable journal path must be path-like") from exc
        journal_max_bytes = _int(journal_max_bytes, "journal_max_bytes", 1)
        if os.path.exists(path_str):
            raise MemoryGovernanceError(
                "durable journal path already exists; use open_durable or choose "
                "a fresh path")
        ledger_id = _required_text(ledger.ledger_id, "ledger.ledger_id")
        try:
            ledger.read_durable_journal()
        except (ValueError, OSError) as exc:
            raise MemoryGovernanceError(
                f"durable fact source validation failed: {exc}") from exc
        store = cls(ledger_id=ledger_id, max_events=max_events,
                    max_records=max_records, memory_enabled=memory_enabled,
                    store_id=store_id, permission_scope=permission_scope,
                    receipt_archive_path=None if archive_path is None
                    else os.fspath(archive_path),
                    receipt_working_set=receipt_working_set)
        if archive_path is not None:
            store.attach_receipt_archive()
        try:
            store._open_durable_journal_for_create(path_str, journal_max_bytes)
        except BaseException:
            store._rollback_durable_create()
            raise
        try:
            store.synchronize_durable(ledger)
        except BaseException:
            store._rollback_durable_create()
            raise
        return store

    def _open_durable_journal_for_create(self, path: str,
                                         journal_max_bytes: int) -> None:
        """Create the independent journal and append the genesis event."""
        self._journal_path = path
        self._journal_max_bytes = journal_max_bytes
        self._durable = True
        self._durable_uncertain = False
        self._journal = _GovernanceStateJournal(
            path, store_id=self.store_id, ledger_id=self.ledger_id,
            create=True, max_bytes=journal_max_bytes)
        state = _DurableState(
            consumer=self._consumer, records={}, deletion_receipts={},
            ttl_policies={_DEFAULT_NO_TTL_POLICY_ID: TTLPolicy.default_no_ttl()},
            clock=None, memory_enabled=self._memory_enabled,
            selection_audits={}, admitted_sources={}, revision=0)
        ops = [{"op": "store_config", "store_id": self.store_id,
                "ledger_id": self.ledger_id, "max_events": self.max_events,
                "max_records": self.max_records,
                "journal_max_bytes": journal_max_bytes,
                "permission_scope": self.permission_scope,
                "memory_enabled": self._memory_enabled}]
        event = self._build_durable_event(
            event_type="genesis",
            operation_id=f"{self.store_id}:genesis",
            source_sequence=0, ops=ops, revision_before=0, revision_after=0,
            state=state)
        self._durable_append_clean(state, event)

    def _durable_append_clean(self, state: _DurableState,
                              event: dict[str, Any]) -> None:
        """Append during create/recovery paths; IO anomalies stay fail-closed."""
        try:
            self._append_durable_event(state, event)
        except _GovernanceJournalIOError as exc:
            self._durable_uncertain = True
            raise MemoryGovernanceError(
                f"durable journal create/append failed: {exc}") from exc
        except _GovernanceJournalError as exc:
            raise MemoryGovernanceError(
                f"durable journal refused the operation: {exc}") from exc
        except MemoryGovernanceError:
            raise
        except BaseException as exc:
            self._durable_uncertain = True
            raise MemoryGovernanceError(
                f"durable journal create/append failed: {exc}") from exc

    def _rollback_durable_create(self) -> None:
        """Best-effort cleanup of a half-created durable journal (never silent)."""
        journal = self._journal
        self._journal = None
        self._durable = False
        self._durable_uncertain = False
        if journal is not None:
            try:
                journal.close()
            except BaseException:
                pass
        try:
            if self._journal_path is not None and \
                    os.path.exists(self._journal_path):
                os.remove(self._journal_path)
        except OSError:
            pass
        self._journal_path = None

    @classmethod
    def open_durable(cls, path: Any, ledger: Any, *,
                     archive_path: Optional[Any] = None,
                     receipt_working_set: Optional[int] = None,
                     expect_archive_records: Optional[int] = None,
                     expect_archive_head_sha256: Optional[str] = None
                     ) -> "GovernedMemoryStore":
        """Open and strictly replay one durable governance journal.

        Recovery order: validate the real ledger's COMPLETE durable fact source
        through ``ledger.read_durable_journal()``; scan the independent
        governance journal; synchronize a consumer over the current durable
        source; then replay every redacted operation in journal sequence and
        verify source admission binding, status transitions, deletion-receipt
        canonical ids/scope/source, TTL policy/clock consistency, selection
        audit hash consistency and every post-state digest. Only journal-admitted
        sources are restored (a newer ledger suffix requires an explicit
        ``synchronize_durable``). Recovery never auto-expires or auto-reviews.

        ``archive_path`` (T28) re-opens the durable receipt archive and verifies
        its complete hash chain before any state is restored; when the caller
        also declares the checkpoint's archive head, the chain must match it
        (``archived evidence is missing`` is a hard refusal, exactly as T17).
        """
        if not isinstance(ledger, _PredictionLifecycleLedger):
            raise MemoryGovernanceError(
                "open_durable requires a real PredictionLifecycleLedger instance")
        try:
            path_str = os.fspath(path)
        except TypeError as exc:
            raise MemoryGovernanceError(
                "durable journal path must be path-like") from exc
        if not os.path.exists(path_str):
            raise MemoryGovernanceError(
                "durable journal does not exist; create_durable first")
        try:
            ledger.read_durable_journal()
        except (ValueError, OSError) as exc:
            raise MemoryGovernanceError(
                f"durable fact source validation failed: {exc}") from exc
        head = _journal_head_config(path_str)
        if head["ledger_id"] != ledger.ledger_id:
            raise MemoryGovernanceError(
                "journal ledger identity does not match the supplied ledger")
        store = cls(ledger_id=head["ledger_id"], max_events=head["max_events"],
                    max_records=head["max_records"],
                    memory_enabled=head["memory_enabled"],
                    store_id=head["store_id"],
                    permission_scope=head["permission_scope"],
                    receipt_archive_path=None if archive_path is None
                    else os.fspath(archive_path),
                    receipt_working_set=receipt_working_set)
        if archive_path is not None:
            # 归档先于日志恢复打开并校验（含检查点声明的头哈希）：归档不可用
            # 就**拒绝启动**，绝不在"证据读不回来"的状态下继续。
            store.attach_receipt_archive(
                expect_records=expect_archive_records,
                expect_head_sha256=expect_archive_head_sha256)
        try:
            journal = _GovernanceStateJournal(
                path_str, store_id=head["store_id"], ledger_id=head["ledger_id"],
                create=False, max_bytes=head["journal_max_bytes"])
        except _GovernanceJournalError as exc:
            raise MemoryGovernanceError(
                f"cannot open the durable journal: {exc}") from exc
        except OSError as exc:
            raise MemoryGovernanceError(
                f"cannot open the durable journal: {exc}") from exc
        store._durable = True
        store._journal = journal
        store._journal_path = path_str
        store._journal_max_bytes = head["journal_max_bytes"]
        store._durable_uncertain = False
        try:
            full_consumer = _LedgerBoundMemoryConsumer(
                ledger_id=head["ledger_id"], max_events=head["max_events"],
                max_episodes=head["max_records"],
                memory_enabled=head["memory_enabled"], consumer_id=_CONSUMER_ID,
                receipt_working_set=receipt_working_set)
            if store._receipt_archive is not None:
                full_consumer._share_receipt_archive(
                    store._receipt_archive, store._receipt_archive_path)
            full_consumer.synchronize_durable(ledger)
            store._trim_candidate_receipts(full_consumer)
            start = _DurableState(
                consumer=store._consumer, records={}, deletion_receipts={},
                ttl_policies={_DEFAULT_NO_TTL_POLICY_ID: TTLPolicy.default_no_ttl()},
                clock=None, memory_enabled=head["memory_enabled"],
                selection_audits={}, admitted_sources={}, revision=0)
            replayed = store._replay_journal(full_consumer, start)
            store._restore_replayed_state(replayed, full_consumer)
        except MemoryGovernanceError:
            _close_journal_quietly(journal)
            _close_archive_quietly(store)
            store._durable = False
            store._journal = None
            raise
        except _GovernanceJournalError as exc:
            _close_journal_quietly(journal)
            _close_archive_quietly(store)
            store._durable = False
            store._journal = None
            raise MemoryGovernanceError(
                f"durable journal is corrupt or uncertain and refuses replay: {exc}"
            ) from exc
        except (ValueError, OSError) as exc:
            _close_journal_quietly(journal)
            _close_archive_quietly(store)
            store._durable = False
            store._journal = None
            raise MemoryGovernanceError(
                f"durable source validation failed during open: {exc}") from exc
        except BaseException:
            _close_journal_quietly(journal)
            _close_archive_quietly(store)
            store._durable = False
            store._journal = None
            raise
        return store

    def _replay_journal(self, full_consumer: Any,
                        start: _DurableState) -> _DurableState:
        """Replay the journal chain with full end-to-end verification."""
        journal = self._journal
        if journal is None:
            raise MemoryGovernanceError("durable journal is not open")
        records = journal.scan()
        if not records:
            raise MemoryGovernanceError("durable journal is empty")
        state = start
        genesis_seen = False
        for record in records:
            event = record.event
            sequence = event["journal_sequence"]
            if sequence == 1:
                if genesis_seen or event.get("event_type") != "genesis" or \
                        event["revision_before"] != 0 or event["revision_after"] != 0:
                    raise MemoryGovernanceError(
                        "durable journal is missing a valid genesis event")
                genesis_seen = True
                self._verify_genesis_config(event)
                if event["post_state_sha256"] != self._redacted_state_digest(state):
                    raise MemoryGovernanceError(
                        "durable genesis post-state digest mismatch")
                continue
            if event["revision_before"] != state.revision:
                raise MemoryGovernanceError(
                    "durable journal revision chain is broken")
            self._apply_durable_ops(event["operations"], state, full_consumer)
            self._verify_source_anchor(event, full_consumer)
            state.revision = event["revision_after"]
            if event["post_state_sha256"] != self._redacted_state_digest(state):
                raise MemoryGovernanceError(
                    "durable journal post-state digest mismatch")
        if not genesis_seen:
            raise MemoryGovernanceError("durable journal has no genesis event")
        return state

    def _verify_genesis_config(self, event: Mapping[str, Any]) -> None:
        operations = event["operations"]
        if len(operations) != 1 or not isinstance(operations[0], Mapping) or \
                operations[0].get("op") != "store_config":
            raise MemoryGovernanceError(
                "genesis event must carry exactly one store_config operation")
        config = operations[0]
        expected = self._durable_config_block()
        actual = {
            "store_id": _required_text(config.get("store_id"),
                                       "genesis store_id"),
            "ledger_id": _required_text(config.get("ledger_id"),
                                        "genesis ledger_id"),
            "max_events": _int(config.get("max_events"), "genesis max_events", 1),
            "max_records": _int(config.get("max_records"), "genesis max_records", 1),
            "journal_max_bytes": _int(config.get("journal_max_bytes"),
                                      "genesis journal_max_bytes", 1),
            "permission_scope": _required_text(config.get("permission_scope"),
                                               "genesis permission_scope"),
        }
        if actual != expected:
            raise MemoryGovernanceError(
                "genesis store_config does not match the store identity/config")

    def _verify_source_anchor(self, event: Mapping[str, Any],
                              full_consumer: Any) -> None:
        """Verify an event's recorded ledger head/tail against the durable source."""
        head = event["source_ledger_head"]
        tail = event["source_ledger_tail_sha256"]
        if head == 0:
            if tail != _digest({"ledger_id": self.ledger_id, "empty": True}):
                raise MemoryGovernanceError(
                    "durable empty-ledger anchor is inconsistent")
            return
        receipt = full_consumer.read_receipt_anywhere(head)
        if receipt is None or receipt.event_sha256 != tail:
            raise MemoryGovernanceError(
                "durable source ledger head/tail anchor is inconsistent")

    def _apply_durable_ops(self, ops: Any, state: _DurableState,
                           full_consumer: Any) -> None:
        if not isinstance(ops, (list, tuple)):
            raise MemoryGovernanceError("durable journal operations must be a sequence")
        for op in ops:
            if not isinstance(op, Mapping) or \
                    not isinstance(op.get("op"), str) or not op["op"]:
                raise MemoryGovernanceError("durable journal operation is malformed")
            kind = op["op"]
            if kind == "admit_source":
                self._replay_admit_source(op, state, full_consumer)
            elif kind == "set_status":
                self._replay_set_status(op, state)
            elif kind == "delete_local":
                self._replay_delete_local(op, state)
            elif kind == "register_ttl_policy":
                self._replay_register_ttl_policy(op, state)
            elif kind == "set_clock":
                clock_value = op.get("clock")
                if not isinstance(clock_value, Mapping):
                    raise MemoryGovernanceError(
                        "durable set_clock operation is malformed")
                state.clock = GovernanceClock.from_dict(clock_value)
            elif kind == "set_memory_enabled":
                value = op.get("value")
                if type(value) is not bool:
                    raise MemoryGovernanceError(
                        "durable set_memory_enabled operation is malformed")
                state.memory_enabled = value
            elif kind == "selection_audit":
                self._replay_selection_audit(op, state)
            elif kind == "stamp_selection":
                self._replay_stamp_selection(op, state)
            else:
                raise MemoryGovernanceError(
                    f"durable operation kind is unknown: {kind}")

    def _replay_admit_source(self, op: Mapping[str, Any], state: _DurableState,
                             full_consumer: Any) -> None:
        source_event_id = _required_text(op.get("source_event_id"),
                                         "admit source_event_id")
        sequence = _int(op.get("source_ledger_sequence", 0),
                        "admit source_ledger_sequence", 1)
        source_sha = _sha(op.get("source_event_sha256"),
                          "admit source_event_sha256", False)
        if sequence in state.admitted_sources:
            raise MemoryGovernanceError("durable source sequence was admitted twice")
        receipt = full_consumer.read_receipt_anywhere(sequence)
        if receipt is None or receipt.event_id != source_event_id or \
                receipt.event_sha256 != source_sha:
            raise MemoryGovernanceError(
                "durable admission does not bind to the ledger receipt")
        episode = next((e for e in full_consumer.episodes
                        if e.source_event_id == source_event_id), None)
        if episode is None or episode.source_ledger_sequence != sequence or \
                episode.source_event_sha256 != source_sha:
            raise MemoryGovernanceError(
                "durable admission has no matching ledger episode")
        record = self._record_from_episode(episode)
        memory_id = record.memory_id
        if memory_id in state.records or memory_id in state.deletion_receipts:
            raise MemoryGovernanceError("durable source was already admitted")
        if len(state.records) + len(state.deletion_receipts) + 1 > self.max_records:
            raise MemoryGovernanceError(
                f"durable record capacity exceeded (max_records={self.max_records})")
        state.records[memory_id] = record
        state.admitted_sources[sequence] = (source_event_id, source_sha)  # type: ignore[assignment]

    def _replay_set_status(self, op: Mapping[str, Any], state: _DurableState) -> None:
        memory_id = _required_text(op.get("memory_id"), "set_status memory_id")
        status = _enum(op.get("status"), MemoryGovernanceStatus, "set_status status")
        record = state.records.get(memory_id)
        if record is None or memory_id in state.deletion_receipts:
            raise MemoryGovernanceError(
                "durable status op targets an unknown or deleted record")
        if status is MemoryGovernanceStatus.DELETED:
            raise MemoryGovernanceError("durable journal cannot set DELETED status")
        if status is MemoryGovernanceStatus.ACTIVE:
            if record.status is not MemoryGovernanceStatus.QUARANTINED:
                raise MemoryGovernanceError(
                    "durable ACTIVE transition is not a legal review release")
        elif record.status is status:
            raise MemoryGovernanceError(
                "durable status op is not a real transition")
        state.records[memory_id] = replace(record, status=status)

    def _replay_delete_local(self, op: Mapping[str, Any], state: _DurableState
                             ) -> None:
        receipt_value = op.get("receipt")
        if not isinstance(receipt_value, Mapping):
            raise MemoryGovernanceError("durable delete_local operation is malformed")
        receipt = DeletionReceipt.from_dict(receipt_value)
        record = state.records.get(receipt.memory_id)
        if record is None:
            raise MemoryGovernanceError(
                "durable deletion targets an unknown record")
        if receipt.source_event_id != record.source_event_id or \
                receipt.source_ledger_sequence != record.source_ledger_sequence or \
                receipt.evidence_ref != record.source_event_sha256 or \
                receipt.scope_hash != record.content_hash:
            raise MemoryGovernanceError(
                "durable deletion receipt does not bind to the governed record")
        expected_id = self._deletion_receipt_id(
            receipt.memory_id, receipt.source_event_id,
            receipt.source_ledger_sequence, receipt.scope_hash,
            receipt.deleted_layers, receipt.reason, receipt.actor,
            receipt.evidence_ref)
        if receipt.receipt_id != expected_id:
            raise MemoryGovernanceError(
                "durable deletion receipt id is not canonical")
        del state.records[receipt.memory_id]
        state.deletion_receipts[receipt.memory_id] = receipt

    def _replay_register_ttl_policy(self, op: Mapping[str, Any],
                                    state: _DurableState) -> None:
        policy_id = _required_text(op.get("policy_id"), "ttl policy_id")
        policy_value = op.get("policy")
        if not isinstance(policy_value, Mapping):
            raise MemoryGovernanceError(
                "durable register_ttl_policy operation is malformed")
        policy = TTLPolicy.from_dict(policy_value)
        if policy.policy_id != policy_id:
            raise MemoryGovernanceError("durable ttl policy id mismatch")
        memory_id = _required_text(op.get("memory_id"), "ttl policy memory_id")
        ref = _required_text(op.get("ttl_policy_ref"), "ttl_policy_ref")
        if ref != policy.policy_id:
            raise MemoryGovernanceError("durable ttl_policy_ref is inconsistent")
        existing = state.ttl_policies.get(policy_id)
        if existing is not None and existing != policy:
            raise MemoryGovernanceError("durable ttl policy id reuse is refused")
        record = state.records.get(memory_id)
        if record is None or memory_id in state.deletion_receipts:
            raise MemoryGovernanceError(
                "durable ttl policy op targets an unknown record")
        state.ttl_policies[policy_id] = policy
        state.records[memory_id] = replace(record, ttl_policy_ref=ref)

    def _replay_selection_audit(self, op: Mapping[str, Any],
                                state: _DurableState) -> None:
        selection_id = _required_text(op.get("selection_id"),
                                      "selection audit selection_id")
        if selection_id in state.selection_audits:
            raise MemoryGovernanceError("durable selection audit id is reused")
        if len(state.selection_audits) >= _MAX_SELECTION_AUDITS:
            raise MemoryGovernanceError(
                "durable selection audit capacity exceeded at replay")
        reason = _required_text(op.get("reason"), "selection audit reason")
        if reason != GOVERNED_REASON_DECIDED:
            raise MemoryGovernanceError(
                "durable selection audit reason is outside its value domain")
        if op.get("status") != "SELECTED":
            raise MemoryGovernanceError(
                "durable selection audit must be SELECTED")
        replay_hash_raw = _sha(op.get("replay_hash"), "selection audit replay_hash",
                               False)
        if replay_hash_raw is None:
            raise MemoryGovernanceError("selection audit replay_hash is required")
        expected_id = self._selection_id(replay_hash_raw, SelectionStatus.SELECTED,
                                         reason)
        if selection_id != expected_id:
            raise MemoryGovernanceError(
                "durable selection audit selection_id is not canonical")
        audit_ref = _sha(op.get("audit_ref"), "selection audit audit_ref", False)
        sources = op.get("source_event_sha256s")
        if not isinstance(sources, (list, tuple)) or not sources or \
                any(not isinstance(item, str) or len(item) != 64
                    for item in sources):
            raise MemoryGovernanceError(
                "durable selection audit sources are invalid")
        try:
            for item in sources:
                int(item, 16)
        except ValueError as exc:
            raise MemoryGovernanceError(
                "durable selection audit sources are invalid") from exc
        if audit_ref is None or audit_ref != _digest({"selection_id": selection_id, "reason": reason,
                                 "sources": list(sources)}):
            raise MemoryGovernanceError(
                "durable selection audit audit_ref is not hash-consistent")
        clock_value = op.get("clock")
        if not isinstance(clock_value, Mapping):
            raise MemoryGovernanceError("durable selection audit clock is invalid")
        GovernanceClock.from_dict(clock_value)
        holdout = op.get("holdout_event_ids")
        if not isinstance(holdout, (list, tuple)) or \
                any(not isinstance(item, str) for item in holdout):
            raise MemoryGovernanceError(
                "durable selection audit holdout is invalid")
        memory_ids = op.get("source_memory_ids")
        if not isinstance(memory_ids, (list, tuple)) or \
                any(not isinstance(item, str) for item in memory_ids):
            raise MemoryGovernanceError(
                "durable selection audit memory ids are invalid")
        audit: dict[str, Any] = {
            "selection_id": selection_id,
            "request_id": _required_text(op.get("request_id"),
                                         "selection audit request_id"),
            "environment_id": _required_text(op.get("environment_id"),
                                             "selection audit environment_id"),
            "permission_scope": _required_text(op.get("permission_scope"),
                                               "selection audit permission_scope"),
            "status": "SELECTED", "reason": reason, "replay_hash": replay_hash_raw,
            "audit_ref": audit_ref, "clock": dict(clock_value),
            "holdout_event_ids": tuple(holdout),
            "source_event_sha256s": tuple(sources),
            "source_memory_ids": tuple(memory_ids),
            "funnel_version": _required_text(op.get("funnel_version"),
                                             "selection audit funnel_version"),
        }
        state.selection_audits[selection_id] = _freeze(audit)

    def _replay_stamp_selection(self, op: Mapping[str, Any],
                                state: _DurableState) -> None:
        memory_id = _required_text(op.get("memory_id"), "stamp memory_id")
        selection_ref = _required_text(op.get("selection_trace_ref"),
                                       "stamp selection_trace_ref")
        record = state.records.get(memory_id)
        if record is None or memory_id in state.deletion_receipts:
            raise MemoryGovernanceError(
                "durable stamp op targets an unknown record")
        audit = state.selection_audits.get(selection_ref)
        if audit is None or audit.get("selection_id") != selection_ref:
            raise MemoryGovernanceError(
                "durable stamp references an unknown selection audit")
        if record.source_event_sha256 not in audit.get("source_event_sha256s", ()):
            raise MemoryGovernanceError(
                "durable stamped record is absent from its selection audit")
        state.records[memory_id] = replace(record, selection_trace_ref=selection_ref)

    def _restore_replayed_state(self, state: _DurableState,
                                full_consumer: Any) -> None:
        """Build the watermarked consumer and attach the replayed store state."""
        watermark = max(state.admitted_sources) if state.admitted_sources else 0
        if watermark > full_consumer.ledger_head:
            raise MemoryGovernanceError(
                "durable admitted watermark exceeds the ledger head")
        consumer = _restrict_consumer(full_consumer, watermark,
                                      state.memory_enabled)
        if self._receipt_archive is not None:
            # 恢复出来的视图与存储共用**同一个**归档句柄（一条路径一个写者），
            # 否则它既读不到归档里的 receipt，也无法再迁出超窗的 receipt。
            # `_restrict_consumer` 已按快照重建了 `receipts_archived`，因此这里
            # 不再重算（重算会覆盖被水位裁剪后的计数）。
            consumer._receipt_archive = self._receipt_archive
            consumer._receipt_archive_path = self._receipt_archive_path
            consumer._receipt_archive_owned = False
            self._trim_candidate_receipts(consumer)
        if len(state.records) + len(state.deletion_receipts) != consumer.ordinal:
            raise MemoryGovernanceError(
                "restored governed record count does not match the consumer ordinal")
        if len(state.records) > self.max_records or \
                len(state.deletion_receipts) > self.max_records:
            raise MemoryGovernanceError(
                f"restored record capacity exceeded (max_records={self.max_records})")
        if len(state.selection_audits) > _MAX_SELECTION_AUDITS:
            raise MemoryGovernanceError(
                "restored selection audit capacity is exceeded")
        for memory_id, record in state.records.items():
            if record.selection_trace_ref is None:
                continue
            audit = state.selection_audits.get(record.selection_trace_ref)
            if audit is None or audit.get("selection_id") != record.selection_trace_ref:
                raise MemoryGovernanceError(
                    "restored selection_trace_ref does not bind to a hash-consistent audit")
            if record.source_event_sha256 not in audit.get("source_event_sha256s", ()):
                raise MemoryGovernanceError(
                    "restored selected record is absent from its selection audit")
        for sequence, (event_id, sha) in state.admitted_sources.items():
            if sequence > consumer.ledger_head:
                raise MemoryGovernanceError(
                    "restored admitted source exceeds the watermarked head")
            receipt = consumer.read_receipt_anywhere(sequence)
            if receipt is None or receipt.event_id != event_id or \
                    receipt.event_sha256 != sha:
                raise MemoryGovernanceError(
                    "restored admitted source does not bind to the ledger receipt")
        self._revision = state.revision
        self._consumer = consumer
        self._records = state.records
        self._deletion_receipts = state.deletion_receipts
        self._ttl_policies = state.ttl_policies
        self._clock = state.clock
        self._memory_enabled = state.memory_enabled
        self._selection_audits = state.selection_audits
        self._admitted_sources = state.admitted_sources

    def close_durable(self) -> None:
        """Close the independent governance journal (explicit recovery path).

        After a failed/uncertain commit the store is fail-closed: no further
        durable write, selection or decision is served; the caller must
        ``close_durable()`` and then recover with ``open_durable``. The P1
        ledger is never touched.  The durable receipt archive (T28) is closed
        with it: its path and chain are retained, so the next open re-verifies
        the same chain.
        """
        with self._lock:
            if not self._durable:
                raise MemoryGovernanceError("store is not durable")
            archive = self._receipt_archive
            self._receipt_archive = None
            if archive is not None:
                try:
                    archive.close()
                except _MemoryArchiveError as exc:
                    raise MemoryGovernanceError(str(exc)) from exc
                self._consumer.close_receipt_archive()
            journal = self._journal
            if journal is None:
                return
            try:
                journal.close()
            except (_GovernanceJournalError, OSError, ValueError) as exc:
                raise MemoryGovernanceError(
                    f"cannot close the durable journal: {exc}") from exc
            self._journal = None

    # -- serialization ------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        """Return a detached JSON snapshot when no isolated content remains.

        Revoked, expired, quarantined, superseded and conflict-open content is
        intentionally unavailable to snapshot export: this bounded v1 module
        has no separate redacted-tombstone serialization schema yet, so export
        fails closed rather than leaking decision content. Local deletion is
        different: it removes content first and preserves only a minimal
        provenance-bound ``DeletionReceipt``, which remains serializable.
        """
        with self._lock:
            if any(not record.consumable for record in self._records.values()):
                raise MemoryGovernanceError(
                    "snapshot export is blocked while non-active memory content is retained")
            return {
                "schema": self.SCHEMA, "version": 1,
                "store_id": self.store_id, "ledger_id": self.ledger_id,
                "config": self._config_dict(),
                "revision": self._revision,
                "clock": None if self._clock is None else self._clock.to_dict(),
                "ttl_policies": {policy_id: self._ttl_policies[policy_id].to_dict()
                                 for policy_id in sorted(self._ttl_policies)},
                "records": {memory_id: self._records[memory_id].to_dict()
                            for memory_id in sorted(self._records)},
                "deletion_receipts": {
                    memory_id: self._deletion_receipts[memory_id].to_dict()
                    for memory_id in sorted(self._deletion_receipts)},
                "consumer": self._consumer.to_dict(),
            }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "GovernedMemoryStore":
        """Restore and strictly re-validate a snapshot; lock and state rebuilt.

        This is a syntactic/internal-consistency recovery of a trusted-source
        snapshot (the real origin of any memory must still be validated through
        the next ``synchronize`` call over an actual ledger journal). Field
        closure, id/hash/enum/binding/capacity/identity checks are strict and
        any mismatch rejects the whole snapshot.
        """
        if not isinstance(value, Mapping):
            raise MemoryGovernanceError("store snapshot must be a mapping")
        expected_keys = frozenset({
            "schema", "version", "store_id", "ledger_id", "config", "revision",
            "clock", "ttl_policies", "records", "deletion_receipts", "consumer"})
        if set(value) != expected_keys:
            raise MemoryGovernanceError("store snapshot fields are invalid")
        if value.get("schema") != cls.SCHEMA:
            raise MemoryGovernanceError("store snapshot schema mismatch")
        if value.get("version") != 1:
            raise MemoryGovernanceError("store snapshot version mismatch")
        store_id = _required_text(value.get("store_id"), "store_id")
        ledger_id = _required_text(value.get("ledger_id"), "ledger_id")
        config = value.get("config")
        if not isinstance(config, Mapping) or set(config) != {
                "store_id", "ledger_id", "max_events", "max_records",
                "memory_enabled", "permission_scope"}:
            raise MemoryGovernanceError("store config fields are invalid")
        if config.get("store_id") != store_id or config.get("ledger_id") != ledger_id:
            raise MemoryGovernanceError("store config identity mismatch")
        max_events = _required_int(config.get("max_events"), "max_events", 1)
        max_records = _required_int(config.get("max_records"), "max_records", 1)
        memory_enabled = _required_bool(config.get("memory_enabled"), "memory_enabled")
        permission_scope = _required_text(config.get("permission_scope"),
                                          "permission_scope")
        if max_events > _MAX_EVENTS_HARD_LIMIT:
            raise MemoryGovernanceError("max_events exceeds the hard limit")
        if max_records > _MAX_RECORDS_HARD_LIMIT:
            raise MemoryGovernanceError("max_records exceeds the hard limit")
        revision = _int(value.get("revision"), "revision")
        clock_value = value.get("clock")
        clock: Optional[GovernanceClock] = None
        if clock_value is not None:
            clock = GovernanceClock.from_dict(clock_value)
        consumer_value = value.get("consumer")
        if not isinstance(consumer_value, Mapping):
            raise MemoryGovernanceError("store consumer snapshot must be a mapping")
        try:
            consumer = _LedgerBoundMemoryConsumer.from_dict(consumer_value)
        except _MemoryConsumerError as exc:
            raise MemoryGovernanceError(str(exc)) from exc
        consumer_config = consumer.config
        if consumer.ledger_id != ledger_id or \
                consumer_config.get("max_events") != max_events or \
                consumer_config.get("max_episodes") != max_records or \
                consumer_config.get("memory_enabled") != memory_enabled or \
                consumer_config.get("consumer_id") != _CONSUMER_ID:
            raise MemoryGovernanceError(
                "store config does not match the bound consumer snapshot")
        store = cls(ledger_id=ledger_id, max_events=max_events,
                    max_records=max_records, memory_enabled=memory_enabled,
                    store_id=store_id, permission_scope=permission_scope)
        store._revision = revision
        store._clock = clock
        policies_value = value.get("ttl_policies")
        if not isinstance(policies_value, Mapping):
            raise MemoryGovernanceError("store ttl policies must be a mapping")
        policies: dict[str, TTLPolicy] = {
            _DEFAULT_NO_TTL_POLICY_ID: TTLPolicy.default_no_ttl()}
        for policy_id, item in policies_value.items():
            policy = TTLPolicy.from_dict(item)
            if policy.policy_id != policy_id:
                raise MemoryGovernanceError("ttl policy key does not match policy_id")
            if policy_id == _DEFAULT_NO_TTL_POLICY_ID and \
                    policy != TTLPolicy.default_no_ttl():
                raise MemoryGovernanceError(
                    "default NO_TTL policy is tampered with")
            if policy_id in policies and policies[policy_id] != policy:
                raise MemoryGovernanceError("ttl policy id is reused")
            policies[policy_id] = policy
        receipts = {receipt.ledger_sequence: receipt for receipt in consumer.receipts}
        records_value = value.get("records")
        if not isinstance(records_value, Mapping):
            raise MemoryGovernanceError("store records must be a mapping")
        records: dict[str, GovernedMemoryRecord] = {}
        seen_event_ids: set[str] = set()
        seen_trace_ids: set[str] = set()
        for key, item in records_value.items():
            record = GovernedMemoryRecord.from_dict(item)
            if record.memory_id != key:
                raise MemoryGovernanceError(
                    "record key does not match memory_id")
            if record.ledger_id != ledger_id:
                raise MemoryGovernanceError(
                    "record ledger identity does not match the store ledger_id")
            if record.permission_scope != permission_scope:
                raise MemoryGovernanceError(
                    "record permission scope does not match the store config")
            if record.memory_id != store._memory_id(record.source_event_id):
                raise MemoryGovernanceError(
                    "record memory_id is not the canonical derivation")
            if record.status is not MemoryGovernanceStatus.ACTIVE:
                raise MemoryGovernanceError(
                    "snapshot records must be ACTIVE; isolated content cannot be restored")
            receipt = receipts.get(record.source_ledger_sequence)
            if receipt is None or receipt.event_id != record.source_event_id or \
                    receipt.event_sha256 != record.source_event_sha256:
                raise MemoryGovernanceError(
                    "record does not bind to a retained ledger receipt")
            source_episode = next(
                (episode for episode in consumer.episodes
                 if episode.source_event_id == record.source_event_id), None)
            if source_episode is None:
                raise MemoryGovernanceError(
                    "record source event has no retained memory episode")
            expected_record = store._record_from_episode(source_episode)
            immutable_fields = (
                "memory_id", "ledger_id", "source_event_id",
                "source_ledger_sequence", "source_event_sha256", "trace_id",
                "prediction_id", "environment_id", "source_scope",
                "verification_status", "evidence_chain_ref", "permission_scope",
                "action", "observation", "outcome", "delta", "content_hash",
                "audit_ref")
            if any(getattr(record, field) != getattr(expected_record, field)
                   for field in immutable_fields):
                raise MemoryGovernanceError(
                    "record content does not match its retained source episode")
            if record.ttl_policy_ref not in policies:
                raise MemoryGovernanceError(
                    "record references an unknown ttl policy")
            if record.source_event_id in seen_event_ids or \
                    record.trace_id in seen_trace_ids:
                raise MemoryGovernanceError("record source identity is duplicated")
            seen_event_ids.add(record.source_event_id)
            seen_trace_ids.add(record.trace_id)
            records[record.memory_id] = record
        if len(records) > max_records:
            raise MemoryGovernanceError("records exceed max_records")
        deletions_value = value.get("deletion_receipts")
        if not isinstance(deletions_value, Mapping):
            raise MemoryGovernanceError("store deletion receipts must be a mapping")
        deletion_receipts: dict[str, DeletionReceipt] = {}
        for key, item in deletions_value.items():
            receipt = DeletionReceipt.from_dict(item)
            if receipt.memory_id != key:
                raise MemoryGovernanceError(
                    "deletion receipt key does not match memory_id")
            if receipt.memory_id in records:
                raise MemoryGovernanceError(
                    "deletion receipt duplicates a retained record")
            if receipt.memory_id != store._memory_id(receipt.source_event_id):
                raise MemoryGovernanceError(
                    "deletion receipt memory_id is not the canonical derivation")
            source_receipt = receipts.get(receipt.source_ledger_sequence)
            if source_receipt is None or source_receipt.event_id != receipt.source_event_id or \
                    source_receipt.event_sha256 != receipt.evidence_ref:
                raise MemoryGovernanceError(
                    "deletion receipt does not bind to a retained ledger receipt")
            source_episode = next(
                (episode for episode in consumer.episodes
                 if episode.source_event_id == receipt.source_event_id), None)
            if source_episode is None:
                raise MemoryGovernanceError(
                    "deletion receipt source event has no retained memory episode")
            expected_content_hash = store._record_from_episode(source_episode).content_hash
            if receipt.scope_hash != expected_content_hash:
                raise MemoryGovernanceError(
                    "deletion receipt scope_hash does not match source content")
            expected_id = store._deletion_receipt_id(
                receipt.memory_id, receipt.source_event_id,
                receipt.source_ledger_sequence, receipt.scope_hash,
                receipt.deleted_layers, receipt.reason, receipt.actor,
                receipt.evidence_ref)
            if receipt.receipt_id != expected_id:
                raise MemoryGovernanceError(
                    "deletion receipt id is not the canonical derivation")
            deletion_receipts[receipt.memory_id] = receipt
        if len(deletion_receipts) > max_records:
            raise MemoryGovernanceError("deletion receipts exceed max_records")
        if len(records) + len(deletion_receipts) != consumer.ordinal:
            raise MemoryGovernanceError(
                "store record count does not match the consumer ordinal")
        store._consumer = consumer
        store._records = records
        store._deletion_receipts = deletion_receipts
        store._ttl_policies = policies
        return store


__all__ = [
    "SCHEMA_VERSION",
    "PRODUCER",
    "FUNNEL_VERSION",
    "GOVERNED_REASON_DECIDED",
    "ABSTAIN_REASON_MEMORY_DISABLED",
    "ABSTAIN_REASON_NO_ACTIVE_MEMORY",
    "ABSTAIN_REASON_ENVIRONMENT_MISMATCH",
    "ABSTAIN_REASON_PERMISSION_SCOPE_MISMATCH",
    "ABSTAIN_REASON_UNSUPPORTED_ACTION",
    "ABSTAIN_REASON_HOLDOUT_BLOCKED",
    "ABSTAIN_REASON_CONFLICT_OPEN",
    "ABSTAIN_REASON_TTL_NOT_CONSUMABLE",
    "MemoryGovernanceError",
    "GovernanceActor",
    "MemoryGovernanceStatus",
    "TTLCategory",
    "SelectionStatus",
    "DecisionStatus",
    "GovernanceClock",
    "TTLPolicy",
    "GovernedMemoryRecord",
    "MemUse",
    "ConflictSource",
    "DeletionReceipt",
    "SelectionRequest",
    "SelectionTrace",
    "GovernedDecision",
    "GovernedMemoryStore",
    "GovernedReceiptArchive",
    "MemoryArchiveError",
    "default_receipt_archive_path",
]
