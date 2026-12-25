"""P1 bounded deterministic prediction lifecycle ledger.

Entries and the append-only hot journal are the only lifecycle facts. Views,
FastState, StateBus, and statistics are derived or committed projections, and
every FastStateView and views digest carries the committed ledger head it was
derived from, so a discarded view can be rebuilt from entries + bounded hot
journal + journal_base replay anchor and compared instead of being treated as
a second source of truth. Command receipts (``CommandReceipt``) are committed
projections of command outcomes kept for same-instance and checkpoint-reload
idempotency only: on load and rebuild every receipt is cross-validated against
its retained journal event (or, when that event was evicted, against the
retained immutable entry facts it binds), so a receipt is never an independent
second truth source. Version v8 can admit a runtime VERIFIED fact only when a
bound ActionSpec, BodyOutcome payload, independent verifier identity, evidence
references and canonical hashes all agree; incomplete or forged claims remain
UNKNOWN/audit-only. This is not open adaptation, digital life, or 通用智能; it still
has no external cryptographic signature root and ``experience_store``'s WAL is
not reused here. Ledger command receipts alone are not cross-process real-world
side-effect idempotency; the production task owner supplies that request gate.

The optional durable layer (P1-v2 L3 single-writer, WAL urgent-path only)
can be attached per instance with ``durable_wal_path``: every commit
appends the canonical event to the framed ``DurableWAL`` (CRC/SHA-256,
O_APPEND, flush+fsync) *before* the in-memory state replacement, so a
returned commit is a durable fact and an interrupted append leaves the
instance fail-closed through ``_durable_needs_reopen``. ``load_checkpoint``
can join a checkpoint to the same ledger's WAL and replay the strictly
contiguous WAL tail (sequence > checkpoint head) through the exact same
``_commit`` candidate/apply/commit path with
``persist=False``/``dispatch=False``, verifying each reconstructed event
against the durable original by canonical JSON equality before applying it.

A trust anchor can be attached per instance with
``durable_trust_anchor_path`` (always together with ``durable_wal_path``
and an explicit non-ephemeral ``ledger_id``). The anchor is a separate,
independently locked monotonic ``TrustAnchorStore`` record that lives
outside the checkpoint/WAL directory (it is never the checkpoint itself and
never a WAL ``.lock`` file). Its genesis is a deterministic account-scoped
canonical digest of the ledger identity, the schema/protocol version and
the full bound configuration (never a wall clock and never randomness),
and every ``save_checkpoint`` advances the anchor one-way to the
checkpoint's head/journal tail hash *after* the durable checkpoint file
pass (flush + fsync + replace) and the WAL flush+fsync both completed.
Anchor update semantics: durable commits go WAL-append-first, then memory
state replacement, and the anchor is never advanced by ordinary command or
rejection side effects; only the explicit ``save_checkpoint`` boundary
advances it, so a checkpoint beyond the anchored head is reportable as
externally unanchored instead of silently accepted. The anchor is NOT a
cryptographic signature and NOT a second fact source: ``entries``, the hot
``journal`` and the WAL remain the only facts, a WAL tail above the anchor
head is still replayed at load without advancing the anchor, and the anchor
is only an independent authentication boundary. At load the anchored head
must be provable by the complete WAL, a checkpoint head above the anchor
head is rejected as not externally anchored. In every durable WAL mode,
every checkpoint entry is cross-checked against the WAL's committed facts,
so a fully re-signed checkpoint (entries, journal_base, views, watermarks
and outer snapshot hash) cannot contradict a retained durable fact.
This layer still implements no asymmetric signature, no hardware root, no
WAL rotation, and no cross-process command-id idempotency (the path locks
only serialize file appends), and is not 通用智能 evidence.

The four write commands accept an optional keyword-only ``expected_ledger_sequence``
that implements module-level single-writer head-CAS: when supplied, the command must
match the current ``ledger_sequence`` under the same command lock, otherwise exactly
one ``command.rejected`` HEAD_CAS_MISMATCH audit is written and the head advances
(retry with the fresh head). This is same-process/same-instance serializable
single-writer checking only; it is not cross-process or cross-restart idempotency
and this module does not implement a WAL. In this version the four write commands
additionally accept keyword-only ``command_id``/``operation_id``. Idempotency is
checked first inside the command lock, before the optional head-CAS check: a
committed receipt keyed by the same ``command_id`` and the same canonical command
fingerprint returns an equivalent detached result with no new entry/outcome/
event/rejection and no head or revision advance; reusing a ``command_id`` with a
different fingerprint or a different command type writes exactly one
COMMAND_ID_REUSE_CONFLICT rejection receipt and refuses to execute; with no
matching receipt the command proceeds and the optional head-CAS applies as
documented. ``command_fingerprint`` is a canonical digest of the normalized
command arguments and never includes the ``command_id`` itself, so changing
arguments while reusing a ``command_id`` is rejected.

Schema and protocol versioning: this module reads and writes exactly one
schema/protocol version, ``p1-ledger-v8`` (``SCHEMA_VERSION`` and
``PROTOCOL_VERSION`` are the same string). ``p1-ledger-v8`` is a breaking
successor to ``p1-ledger-v7``: it adds runtime VERIFIED lifecycle/evidence
semantics and binds runtime predictions to action identity, parameter hash,
environment version and decision provenance. It retains the v7 identity model:
every event and its payload metadata carry
the identity fields ``ledger_id``, ``event_id``, ``command_id``,
``operation_id`` and a bound ``command_fingerprint``; every ledger resolves a
stable ``ledger_id`` (explicit, or a deterministic ``p1-ephemeral-<digest(config)>``
simulation identity when none is supplied); ``LedgerState`` retains a full
``command_receipts`` commitment covered by the checkpoint snapshot hash and
cross-validated against journal/entries; and a default ``ledger_id`` must never
be presented as an external durable identity. A ``p1-ledger-v7`` checkpoint or
journal event is rejected strictly at load; there is no automatic v7->v8
migration path and no dual-version compatibility branch in this implementation.
Old snapshots must be explicitly migrated by their owner or
rejected before this implementation can read them; this implementation reads
only ``p1-ledger-v8``.

The hot journal is intentionally bounded. A checkpoint can therefore validate
every retained effect and its cross-field post-state commitments, while
per-entry lifecycle anchors cover history that was evicted: every truncated
base entry carries an anchor binding its committed base state and chain
digest to the entry's immutable issue fact, and a truncated PENDING base
digest is fully determined by that entry's issue chain, so re-signed
single-field lifecycle digest/state/anchor tampering is rejected. These
anchors do not turn the bounded journal into a complete crash-recovery log:
a hostile full rewrite of an entirely pruned terminal entry cannot be
authenticated without the retained chain, and a command receipt whose own
event was fully evicted can only be cross-validated against the retained
immutable entry facts it binds, never against its pruned event. Command
receipts prove idempotency only within one instance and across checkpoint
reloads of that same instance; without a durable WAL and a path lock there is
no cross-process idempotency and no claim of L12 recovery completion.
STALE remains a reserved future-only lifecycle state in this version: no
implicit wall-clock rule generates it, and terminal duplicates are rejected.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
import threading
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Literal, Mapping, NamedTuple, Optional, Sequence, overload

try:
    from p1_ledger_wal import (
        DurableWAL,
        TrustAnchorError,
        TrustAnchorStore,
        WALIOError,
        WALValidationError,
        canonical_digest,
        fsync_directory,
    )
except ImportError as exc:  # pragma: no cover - environment wiring only
    raise ImportError(
        "p1_ledger_core durable mode requires p1_ledger_wal "
        "(DurableWAL, TrustAnchorStore); place p1_ledger_wal.py next to "
        "p1_ledger_core.py"
    ) from exc

SCHEMA_VERSION = "p1-ledger-v8"
PROTOCOL_VERSION = SCHEMA_VERSION
PRODUCER = "p1_ledger_core"
_MAX_ABS = 1_000_000.0
_TERMINAL = frozenset({"ABSTAINED", "SETTLED_SIM", "RUNTIME_VERIFIED", "UNKNOWN", "FAILED",
                       "INCONCLUSIVE", "CANCELLED", "EXPIRED", "STALE"})
_RAW = frozenset({"VERIFIED", "FAILED", "INCONCLUSIVE", "CANCELLED", "EXPIRED", "UNKNOWN"})
_SCOPES = frozenset({"runtime", "sim_only", "audit_only"})
_SOURCES = frozenset({"external", "simulation", "runtime", "recovery"})
_PATCH = frozenset({"observation", "prediction", "error_field", "last_status", "state_scope"})
_VIEWS_METADATA_KEYS = frozenset({"entries_sha256", "pending_ids", "terminal_ids", "terminal_sequences",
                                  "fast_state_sha256", "ledger_sequence", "journal_tail_hash"})
_EFFECTS = frozenset({"NO_OP", "ISSUE_PROJECTION", "SIMULATION_OVERLAY_UPDATE",
                      "AUDIT_STATUS", "EXPLICIT_TERMINAL", "RECOVERY_INTERRUPTED",
                      "REJECTION_AUDIT", "STALE_AUDIT"})
_KINDS = frozenset({"ISSUE", "SIMULATION", "AUDIT", "UNSUPPORTED_VERIFICATION",
                    "RUNTIME_VERIFICATION", "EXPLICIT_TERMINAL", "RECOVERY_INTERRUPTED",
                    "REJECTION", "LATE_RESULT"})
_ANCHOR_GENESIS_TAG = "p1-ledger-trust-anchor-genesis"


def _genesis_commitment(*, ledger_id: str, state_dim: int, n_actions: int,
                        journal_limit: int, generation_id: str,
                        environment_id: str) -> str:
    """Return the deterministic account-scoped trust-anchor genesis digest.

    Standalone pure private helper shared by every constructor/load/save
    path so the anchor's genesis is always the same canonical commitment:
    the ledger identity, the schema/protocol version, the full bound
    configuration (``state_dim``/``n_actions``/``journal_limit``/
    ``generation_id``/``environment_id``) and a fixed genesis tag -- never
    a wall clock and never randomness. Implemented with the WAL module's
    ``canonical_digest`` (not the core ``_digest`` object) so the value is
    byte-identical to the WAL layer's canonical JSON commitment primitive
    and hence to the commitment ``TrustAnchorStore`` itself records.
    """
    return canonical_digest({
        "ledger_id": ledger_id,
        "schema": SCHEMA_VERSION,
        "protocol": PROTOCOL_VERSION,
        "state_dim": state_dim,
        "n_actions": n_actions,
        "journal_limit": journal_limit,
        "generation_id": generation_id,
        "environment_id": environment_id,
        "genesis": _ANCHOR_GENESIS_TAG,
    })


class LedgerValidationError(ValueError):
    """Raised when a protocol command, fact, projection, or checkpoint is invalid."""


class _HeadCASMismatch(LedgerValidationError):
    """Stable rejection carrying a stale optional expected head.

    Raised by the module-level single-writer head-CAS check when the supplied
    ``expected_ledger_sequence`` is a valid head different from the current one.
    The public command wrappers convert it into exactly one HEAD_CAS_MISMATCH
    ``command.rejected`` audit; the rejection audit commit itself never re-runs
    the head check. Not a public API type.
    """

    def __init__(self, command: str, expected: int, current: int) -> None:
        self.command, self.expected, self.current = command, expected, current
        super().__init__(f"head-CAS mismatch for {command}: expected head {expected}, current head {current}")


class _CommandKnownReplay(LedgerValidationError):
    """Internal marker: the command hit an already-recorded receipt outcome.

    Raised when an idempotent replay reaches a ``REJECTED`` command receipt
    (the original command already deterministically failed) or a
    COMMAND_ID_REUSE_CONFLICT rejection. The rejection fact was recorded by the
    receipt's original commit, so this exception must never be converted into a
    new rejection audit by the public wrappers. Not a public API type.
    """


class LifecycleState(str, Enum):
    """Lifecycle states stored on prediction entries."""
    PREDICTED = "PREDICTED"
    ABSTAINED = "ABSTAINED"
    PENDING = "PENDING"
    SETTLED_SIM = "SETTLED_SIM"
    RUNTIME_VERIFIED = "RUNTIME_VERIFIED"
    UNKNOWN = "UNKNOWN"
    FAILED = "FAILED"
    INCONCLUSIVE = "INCONCLUSIVE"
    CANCELLED = "CANCELLED"
    EXPIRED = "EXPIRED"
    STALE = "STALE"


class OutcomeStatus(str, Enum):
    """Strict raw outcome statuses accepted by P1."""
    VERIFIED = "VERIFIED"
    FAILED = "FAILED"
    INCONCLUSIVE = "INCONCLUSIVE"
    CANCELLED = "CANCELLED"
    EXPIRED = "EXPIRED"
    UNKNOWN = "UNKNOWN"


@overload
def _text(x: Any, name: str, optional: Literal[True]) -> Optional[str]: ...


@overload
def _text(x: Any, name: str, optional: Literal[False] = False) -> str: ...


def _text(x: Any, name: str, optional: bool = False) -> Optional[str]:
    if x is None and optional:
        return None
    if not isinstance(x, str) or not x.strip():
        raise LedgerValidationError(f"{name} must be a non-empty string")
    return x


@overload
def _vec(x: Any, name: str, optional: Literal[True]) -> Optional[tuple[float, ...]]: ...


@overload
def _vec(x: Any, name: str, optional: Literal[False] = False) -> tuple[float, ...]: ...


def _vec(x: Any, name: str, optional: bool = False) -> Optional[tuple[float, ...]]:
    if x is None:
        if optional:
            return None
        raise LedgerValidationError(f"{name} must be a numeric sequence")
    if isinstance(x, (str, bytes, bytearray)):
        raise LedgerValidationError(f"{name} must be a numeric sequence")
    try:
        parts = tuple(x)
    except TypeError as exc:
        raise LedgerValidationError(f"{name} must be a numeric sequence") from exc
    if not parts:
        raise LedgerValidationError(f"{name} must not be empty")
    out: list[float] = []
    for part in parts:
        if isinstance(part, bool) or not isinstance(part, (int, float)):
            raise LedgerValidationError(f"{name} must contain numeric values")
        value = float(part)
        if not math.isfinite(value) or abs(value) > _MAX_ABS:
            raise LedgerValidationError(f"{name} must contain bounded finite values")
        out.append(value)
    return tuple(out)


def _int(x: Any, name: str, minimum: int = 0) -> int:
    if type(x) is not int or x < minimum:
        raise LedgerValidationError(f"{name} must be an integer >= {minimum}")
    return x


def _json(x: Any) -> Any:
    if x is None or isinstance(x, (str, bool)):
        return x
    if type(x) is int:
        return x
    if isinstance(x, float):
        if not math.isfinite(x):
            raise LedgerValidationError("protocol values must be finite")
        return x
    if isinstance(x, Enum):
        return _json(x.value)
    if isinstance(x, Mapping):
        if any(not isinstance(k, str) for k in x):
            raise LedgerValidationError("protocol mapping keys must be strings")
        return {k: _json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json(v) for v in x]
    raise LedgerValidationError(f"unsupported protocol value: {type(x).__name__}")


def _freeze(x: Any) -> Any:
    if isinstance(x, Mapping):
        return MappingProxyType({k: _freeze(v) for k, v in x.items()})
    if isinstance(x, (list, tuple)):
        return tuple(_freeze(v) for v in x)
    return x


def _thaw(x: Any) -> Any:
    if isinstance(x, Mapping):
        return {k: _thaw(v) for k, v in x.items()}
    if isinstance(x, tuple):
        return [_thaw(v) for v in x]
    return x


def _map(x: Any, name: str) -> Mapping[str, Any]:
    if x is None:
        return MappingProxyType({})
    if not isinstance(x, Mapping):
        raise LedgerValidationError(f"{name} must be a mapping")
    return _freeze(_json(x))


def _overlay_shape(x: Any, name: str) -> Mapping[str, Any]:
    """Validate overlay records and their shared vector dimension."""
    value = _map(x, name)
    dimension: Optional[int] = None
    for action, model in value.items():
        if not isinstance(model, Mapping) or set(model) != {"count", "delta_mean"}:
            raise LedgerValidationError(f"{name} model fields are invalid")
        _int(model["count"], f"{name}.{action}.count")
        mean = _vec(model["delta_mean"], f"{name}.{action}.delta_mean")
        if dimension is None:
            dimension = len(mean)
        elif len(mean) != dimension:
            raise LedgerValidationError(f"{name} dimensions are inconsistent")
    return value


def _digest(x: Any) -> str:
    raw = json.dumps(_json(x), ensure_ascii=False, sort_keys=True,
                     separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


@overload
def _sha(x: Any, name: str, optional: Literal[True] = True) -> Optional[str]: ...


@overload
def _sha(x: Any, name: str, optional: Literal[False]) -> str: ...


def _sha(x: Any, name: str, optional: bool = True) -> Optional[str]:
    if x is None and optional:
        return None
    if not isinstance(x, str) or len(x) != 64:
        raise LedgerValidationError(f"{name} must be a SHA-256 hex string")
    try:
        int(x, 16)
    except ValueError as exc:
        raise LedgerValidationError(f"{name} must be a SHA-256 hex string") from exc
    return x


def _state(x: Any) -> LifecycleState:
    try:
        return x if isinstance(x, LifecycleState) else LifecycleState(str(x))
    except ValueError as exc:
        raise LedgerValidationError("unknown lifecycle_state") from exc


def _fp_raw(value: Any) -> Any:
    """Return a JSON-safe canonical fingerprint value that never raises.

    Real command arguments normalize through ``_vec``/``_int``/``_text``; this
    fallback keeps deterministic fingerprints for invalid or un-JSON-able
    arguments without ever raising during the idempotency check.
    """
    try:
        return _json(value)
    except LedgerValidationError:
        return {"unrepresentable": type(value).__name__}


def _fp_vector(value: Any) -> Any:
    """Canonical vector fingerprint (floats) without raising on invalid input."""
    if value is None:
        return None
    if isinstance(value, (str, bytes, bytearray)):
        return {"invalid": value}
    try:
        return [float(part) for part in value]
    except (TypeError, ValueError):
        try:
            return {"invalid": json.loads(json.dumps(
                list(value) if not isinstance(value, (str, bytes, bytearray)) else value,
                ensure_ascii=False, default=repr, allow_nan=True))}
        except Exception:
            return {"invalid": type(value).__name__}


def _fp_int(value: Any) -> Any:
    """Canonical integer fingerprint without raising on invalid input."""
    if value is None:
        return None
    if type(value) is int:
        return value
    try:
        return _int(value, "fingerprint.integer")
    except LedgerValidationError:
        return {"invalid": _fp_raw(value)}


def _fp_str(value: Any) -> Any:
    """Canonical text fingerprint without raising on invalid input."""
    if value is None:
        return None
    try:
        return _text(value, "fingerprint.text")
    except LedgerValidationError:
        return {"invalid": _fp_raw(value)}


def _fp_mapping(value: Mapping[Any, Any]) -> dict[str, Any]:
    """Robust deterministic mapping fingerprint for arbitrary keys/values."""
    out: dict[str, Any] = {}
    for key, item in value.items():
        out[key if isinstance(key, str) else repr(key)] = _fp_raw(item)
    return out


def _fp_outcome(value: Any) -> Any:
    """Canonical outcome fingerprint, matching the command's OutcomeFact form."""
    if isinstance(value, OutcomeFact):
        return value.to_dict()
    try:
        return OutcomeFact.from_any(value).to_dict()
    except LedgerValidationError:
        if isinstance(value, Mapping):
            try:
                return _json(value)
            except LedgerValidationError:
                return {"invalid": _fp_mapping(value)}
        return {"invalid": _fp_raw(value)}


def _fp_issue(observation: Any, action: Any, decision: Any, abstain_reason: Any,
              missing_conditions: Any, source_scope: Any, action_id: Any,
              action_parameters_hash: Any, environment_version: Any,
              provenance: Any) -> str:
    """Canonical ``issue_prediction`` command fingerprint (never the command_id)."""
    normalized_decision = _fp_str(decision)
    if isinstance(normalized_decision, str):
        normalized_decision = normalized_decision.upper()
    return _digest({
        "command": "issue_prediction",
        "observation": _fp_vector(observation),
        "action": _fp_int(action),
        "decision": normalized_decision,
        "abstain_reason": _fp_str(abstain_reason),
        "missing_conditions": _fp_vector(missing_conditions),
        "source_scope": _fp_str(source_scope),
        "action_id": _fp_str(action_id),
        "action_parameters_hash": _fp_str(action_parameters_hash),
        "environment_version": _fp_str(environment_version),
        "provenance": _fp_raw(provenance),
    })


def _fp_submit(outcome: Any, prediction_id: Any, trace_id: Any) -> str:
    """Canonical ``submit_outcome`` command fingerprint (never the command_id)."""
    return _digest({
        "command": "submit_outcome",
        "outcome": _fp_outcome(outcome),
        "prediction_id": _fp_str(prediction_id),
        "trace_id": _fp_str(trace_id),
    })


def _fp_terminal(command: str, prediction_id: Any, trace_id: Any, reason: Any) -> str:
    """Canonical cancel/expire command fingerprint (never the command_id)."""
    return _digest({
        "command": command,
        "prediction_id": _fp_str(prediction_id),
        "trace_id": _fp_str(trace_id),
        "reason": _fp_str(reason),
    })


class _CommandRequest(NamedTuple):
    """Resolved identity for one public write command attempt."""
    command: str
    command_id: str
    operation_id: str
    fingerprint: str


def _initial_lifecycle_digest(prediction_id: str, initial_fact_sha256: str) -> str:
    """Return the deterministic digest anchor before an issue transition."""
    return _digest({"prediction_id": prediction_id,
                    "initial_fact_sha256": initial_fact_sha256, "state": "ABSENT"})


def _next_lifecycle_digest(previous: str, event_type: str, path: Sequence[str],
                           initial_fact_sha256: str, post_state: str) -> str:
    """Advance one entry lifecycle digest without depending on wall-clock time."""
    return _digest({"previous": previous, "event_type": event_type,
                    "lifecycle_path": list(path),
                    "initial_fact_sha256": initial_fact_sha256,
                    "post_state": post_state})


def _entry_lifecycle_state_digest(prediction_id: str, initial_fact_sha256: str,
                                  lifecycle_state: str) -> str:
    """Bind an entry's immutable fact to its currently claimed lifecycle state."""
    return _digest({"prediction_id": prediction_id,
                    "initial_fact_sha256": initial_fact_sha256,
                    "lifecycle_state": lifecycle_state})


def _lifecycle_state_anchor(prediction_id: str, initial_fact_sha256: str,
                            lifecycle_state: str, lifecycle_digest: str) -> str:
    """Bind any truncated base state and its chain digest to the immutable entry fact.

    ``lifecycle_state`` is the committed state at base time and
    ``lifecycle_digest`` is the entry's lifecycle chain digest at that same
    base time. The commitment is a deterministic function of the immutable
    issue fact (prediction_id + initial_fact_sha256), so a checkpoint that
    changes only the digest, only the state, or only the stored anchor can
    never be re-signed into a passing snapshot: the recomputed anchor cannot
    match a stale stored one.
    """
    return _digest({"entry_lifecycle_state_sha256": _entry_lifecycle_state_digest(
                        prediction_id, initial_fact_sha256, lifecycle_state),
                    "lifecycle_digest": lifecycle_digest})


def _terminal_lifecycle_anchor(prediction_id: str, initial_fact_sha256: str,
                                lifecycle_state: str, lifecycle_digest: str) -> str:
    """Bind a truncated terminal state to its lifecycle chain digest."""
    return _lifecycle_state_anchor(prediction_id, initial_fact_sha256,
                                   lifecycle_state, lifecycle_digest)


def _pending_lifecycle_anchor_digest(prediction_id: str, initial_fact_sha256: str) -> str:
    """Return the only chain digest a truncated PENDING base anchor can hold.

    A PENDING entry is reachable through exactly one lifecycle transition
    (PREDICTED -> PENDING on ``prediction.issued``), and no later lifecycle
    event leaves the entry PENDING. Every journal_base entry whose committed
    base state is PENDING must therefore hold this deterministic post-issue
    digest, recomputed here from the immutable issue fact alone. Any other
    64-hex value is a forged re-signed digest and must be rejected.
    """
    initial = _initial_lifecycle_digest(prediction_id, initial_fact_sha256)
    return _next_lifecycle_digest(initial, "prediction.issued",
                                  ["PREDICTED", "PENDING"],
                                  initial_fact_sha256, "PENDING")


@dataclass(frozen=True)
class PredictionEntry:
    """Frozen prediction fact; ids are opaque and sequence is explicit."""
    prediction_id: str
    trace_id: str
    prediction_sequence: int
    observation: Optional[tuple[float, ...]]
    prediction: Optional[tuple[float, ...]]
    action: Optional[int]
    generation_id: str
    environment_id: str
    source_scope: str
    lifecycle_state: LifecycleState
    refs: Mapping[str, Any] = field(default_factory=dict)
    hashes: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        pid, tid = _text(self.prediction_id, "prediction_id"), _text(self.trace_id, "trace_id")
        seq = _int(self.prediction_sequence, "prediction_sequence", 1)
        obs, pred = _vec(self.observation, "observation", True), _vec(self.prediction, "prediction", True)
        act = None if self.action is None else _int(self.action, "action")
        gen, env, source = (_text(self.generation_id, "generation_id"),
                            _text(self.environment_id, "environment_id"),
                            _text(self.source_scope, "source_scope"))
        if source not in _SOURCES:
            raise LedgerValidationError("source_scope is unsupported")
        life = _state(self.lifecycle_state)
        if obs is not None and pred is not None and len(obs) != len(pred):
            raise LedgerValidationError("prediction dimension must match observation")
        if life is LifecycleState.ABSTAINED and (pred is not None or act is not None):
            raise LedgerValidationError("ABSTAINED entry cannot contain prediction or action")
        refs = _map(self.refs, "refs")
        fact = {"prediction_id": pid, "trace_id": tid, "prediction_sequence": seq,
                "observation": None if obs is None else list(obs),
                "prediction": None if pred is None else list(pred), "action": act,
                "generation_id": gen, "environment_id": env, "source_scope": source,
                "refs": _json(refs)}
        expected = _digest(fact)
        hashes = _map(self.hashes, "hashes")
        if hashes and set(hashes) != {"initial_fact_sha256"}:
            raise LedgerValidationError("hashes must contain initial_fact_sha256 only")
        if hashes and hashes.get("initial_fact_sha256") != expected:
            raise LedgerValidationError("prediction entry initial fact hash mismatch")
        for name, value in (("prediction_id", pid), ("trace_id", tid), ("prediction_sequence", seq),
                            ("observation", obs), ("prediction", pred), ("action", act),
                            ("generation_id", gen), ("environment_id", env), ("source_scope", source),
                            ("lifecycle_state", life), ("refs", refs),
                            ("hashes", MappingProxyType({"initial_fact_sha256": expected}))):
            object.__setattr__(self, name, value)

    def to_dict(self) -> dict[str, Any]:
        """Return a detached JSON-compatible entry."""
        return {"prediction_id": self.prediction_id, "trace_id": self.trace_id,
                "prediction_sequence": self.prediction_sequence,
                "observation": None if self.observation is None else list(self.observation),
                "prediction": None if self.prediction is None else list(self.prediction),
                "action": self.action, "generation_id": self.generation_id,
                "environment_id": self.environment_id, "source_scope": self.source_scope,
                "lifecycle_state": self.lifecycle_state.value, "refs": _json(self.refs),
                "hashes": _json(self.hashes)}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "PredictionEntry":
        """Restore and validate a frozen entry."""
        keys = {"prediction_id", "trace_id", "prediction_sequence", "observation", "prediction",
                "action", "generation_id", "environment_id", "source_scope", "lifecycle_state",
                "refs", "hashes"}
        if not isinstance(value, Mapping) or set(value) != keys:
            raise LedgerValidationError("entry fields are invalid")
        return cls(**dict(value))


@dataclass(frozen=True)
class OutcomeFact:
    """Frozen raw outcome fact, separate from effective disposition."""
    raw_status: str
    values: Optional[tuple[float, ...]] = None
    prediction_id: Optional[str] = None
    trace_id: Optional[str] = None
    source_scope: str = "external"
    sim_only: bool = False
    evidence: Any = None

    def __post_init__(self) -> None:
        raw = self.raw_status.value if isinstance(self.raw_status, OutcomeStatus) else self.raw_status
        raw = _text(raw, "raw_status").upper()
        if raw not in _RAW:
            raise LedgerValidationError("raw_status must be a strict OutcomeStatus value")
        values = _vec(self.values, "outcome.values", True)
        pid, tid = _text(self.prediction_id, "prediction_id", True), _text(self.trace_id, "trace_id", True)
        source = _text(self.source_scope, "source_scope")
        if source not in _SOURCES:
            raise LedgerValidationError("source_scope is unsupported")
        if type(self.sim_only) is not bool:
            raise LedgerValidationError("sim_only must be bool")
        evidence = _json(self.evidence)
        if source == "simulation" and (evidence is not None or raw in {"VERIFIED", "UNKNOWN"}):
            raise LedgerValidationError("simulation evidence cannot be VERIFIED, UNKNOWN, or carried")
        if self.sim_only and source != "simulation":
            raise LedgerValidationError("sim_only outcome must have source_scope=simulation")
        if self.sim_only and raw in {"VERIFIED", "UNKNOWN"}:
            raise LedgerValidationError("sim_only outcome cannot be VERIFIED or UNKNOWN")
        for name, value in (("raw_status", raw), ("values", values), ("prediction_id", pid),
                            ("trace_id", tid), ("source_scope", source), ("evidence", _freeze(evidence))):
            object.__setattr__(self, name, value)

    @property
    def status(self) -> str:
        """Return raw_status as a compatibility alias."""
        return self.raw_status

    @classmethod
    def from_any(cls, value: Any) -> "OutcomeFact":
        """Normalize an OutcomeFact or strict mapping."""
        if isinstance(value, cls):
            return value
        if not isinstance(value, Mapping):
            raise LedgerValidationError("outcome must be OutcomeFact or mapping")
        allowed = {"raw_status", "status", "values", "prediction_id", "trace_id",
                   "source_scope", "sim_only", "evidence"}
        if set(value) - allowed:
            raise LedgerValidationError("outcome contains unsupported fields")
        raw = value.get("raw_status", value.get("status"))
        alias = value.get("status")
        if isinstance(raw, OutcomeStatus):
            raw = raw.value
        if isinstance(alias, OutcomeStatus):
            alias = alias.value
        if "raw_status" in value and "status" in value and raw != alias:
            raise LedgerValidationError("outcome raw_status and status conflict")
        if "raw_status" not in value and "status" not in value:
            raise LedgerValidationError("outcome raw_status is required")
        return cls(raw, value.get("values"),
                   value.get("prediction_id"), value.get("trace_id"),
                   value.get("source_scope", "external"), value.get("sim_only", False),
                   value.get("evidence"))

    def to_dict(self) -> dict[str, Any]:
        """Return a detached JSON-compatible outcome."""
        return {"raw_status": self.raw_status, "values": None if self.values is None else list(self.values),
                "prediction_id": self.prediction_id, "trace_id": self.trace_id,
                "source_scope": self.source_scope, "sim_only": self.sim_only,
                "evidence": _json(self.evidence)}


@dataclass(frozen=True)
class Disposition:
    """Frozen interpretation with independent raw and effective statuses."""
    raw_status: str
    effective_status: str
    kind: str
    reason: str
    state_scope: str
    eligibility: str

    def __post_init__(self) -> None:
        raw, effective = _text(self.raw_status, "raw_status"), _text(self.effective_status, "effective_status")
        kind, reason = _text(self.kind, "kind"), _text(self.reason, "reason")
        scope, eligible = _text(self.state_scope, "state_scope"), _text(self.eligibility, "eligibility")
        if raw not in _RAW | {"PREDICT", "ABSTAIN", "RECOVERY", "REJECTED"}:
            raise LedgerValidationError("disposition raw_status is outside its value domain")
        if effective not in _TERMINAL | {"PENDING", "REJECTED"}:
            raise LedgerValidationError("disposition effective_status is outside its value domain")
        if kind not in _KINDS or scope not in _SCOPES or eligible not in {"PENDING", "ABSTAINED", "ELIGIBLE", "INELIGIBLE", "REJECTED"}:
            raise LedgerValidationError("disposition contains an unsupported value")
        for name, value in (("raw_status", raw), ("effective_status", effective), ("kind", kind),
                            ("reason", reason), ("state_scope", scope), ("eligibility", eligible)):
            object.__setattr__(self, name, value)

    def to_dict(self) -> dict[str, str]:
        """Return a detached disposition."""
        return {"raw_status": self.raw_status, "effective_status": self.effective_status,
                "kind": self.kind, "reason": self.reason, "state_scope": self.state_scope,
                "eligibility": self.eligibility}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "Disposition":
        """Restore and validate a disposition."""
        keys = {"raw_status", "effective_status", "kind", "reason", "state_scope", "eligibility"}
        if not isinstance(value, Mapping) or set(value) != keys:
            raise LedgerValidationError("disposition fields are invalid")
        return cls(**dict(value))


@dataclass(frozen=True)
class StateEffect:
    """Frozen effect; only effects can change FastState, overlay, or revision."""
    effect_kind: str = "NO_OP"
    error_field: Optional[str] = None
    residual_metric: Optional[float] = None
    model_scope: str = "none"
    action: Optional[int] = None
    overlay_delta: Optional[tuple[float, ...]] = None
    fast_state_patch: Mapping[str, Any] = field(default_factory=dict)
    revision_delta: int = 0
    credit: float = 0.0
    expected_information_gain: Optional[str] = None
    realized_information_gain: Optional[str] = None

    def __post_init__(self) -> None:
        kind, scope = _text(self.effect_kind, "effect_kind"), _text(self.model_scope, "model_scope")
        if kind not in _EFFECTS or scope not in {"none", "simulation"}:
            raise LedgerValidationError("effect kind or model scope is unsupported")
        error = None if self.error_field is None else _text(self.error_field, "error_field").lower()
        if error is not None and error not in {"residual", "error"}:
            raise LedgerValidationError("error_field must be residual or error")
        residual = self.residual_metric
        if residual is not None:
            if isinstance(residual, bool) or not isinstance(residual, (int, float)):
                raise LedgerValidationError("residual_metric must be a finite number")
            residual = float(residual)
            if not math.isfinite(residual) or residual < 0:
                raise LedgerValidationError("residual_metric must be non-negative and finite")
        action = None if self.action is None else _int(self.action, "effect.action")
        delta = _vec(self.overlay_delta, "overlay_delta", True)
        patch = _map(self.fast_state_patch, "fast_state_patch")
        if set(patch) - _PATCH:
            raise LedgerValidationError("fast_state_patch contains unsupported fields")
        for key in ("observation", "prediction"):
            if key in patch:
                _vec(patch[key], f"fast_state_patch.{key}", True)
        if "error_field" in patch and patch["error_field"] is not None:
            label = _text(patch["error_field"], "fast_state_patch.error_field").lower()
            if label not in {"residual", "error"}:
                raise LedgerValidationError("fast_state_patch.error_field must be residual or error")
        if "last_status" in patch:
            _text(patch["last_status"], "fast_state_patch.last_status")
        if "state_scope" in patch and patch["state_scope"] not in _SCOPES:
            raise LedgerValidationError("fast_state_patch.state_scope is invalid")
        if scope == "simulation" and (kind != "SIMULATION_OVERLAY_UPDATE" or action is None or delta is None):
            raise LedgerValidationError("simulation effect requires action and overlay_delta")
        if scope == "none" and (action is not None or delta is not None):
            raise LedgerValidationError("non-simulation effect cannot carry overlay update")
        if kind == "SIMULATION_OVERLAY_UPDATE" and scope != "simulation":
            raise LedgerValidationError("simulation effect requires simulation model scope")
        revision = _int(self.revision_delta, "revision_delta")
        if kind == "ISSUE_PROJECTION" and revision != 1:
            raise LedgerValidationError("issue projection must increment revision by one")
        if kind == "RECOVERY_INTERRUPTED":
            if revision != 1 or patch.get("last_status") != "INCONCLUSIVE" or patch.get("state_scope") != "audit_only":
                raise LedgerValidationError("recovery effect must synchronize FastState and revision")
        if kind in {"NO_OP", "AUDIT_STATUS", "EXPLICIT_TERMINAL", "REJECTION_AUDIT", "STALE_AUDIT"} and (patch or error is not None or residual is not None or revision):
            raise LedgerValidationError("audit-only effect cannot update hot state")
        if kind == "SIMULATION_OVERLAY_UPDATE" and revision != 1:
            raise LedgerValidationError("simulation effect must increment revision by one")
        if isinstance(self.credit, bool) or not isinstance(self.credit, (int, float)) or float(self.credit) != 0.0:
            raise LedgerValidationError("P1 credit is fixed at zero")
        if self.expected_information_gain not in (None, "UNAVAILABLE") or self.realized_information_gain not in (None, "UNAVAILABLE"):
            raise LedgerValidationError("information gain must be None or UNAVAILABLE")
        for name, value in (("effect_kind", kind), ("error_field", error), ("residual_metric", residual),
                            ("model_scope", scope), ("action", action), ("overlay_delta", delta),
                            ("fast_state_patch", patch), ("revision_delta", revision), ("credit", 0.0)):
            object.__setattr__(self, name, value)

    def to_dict(self) -> dict[str, Any]:
        """Return a detached JSON-compatible effect."""
        return {"effect_kind": self.effect_kind, "error_field": self.error_field,
                "residual_metric": self.residual_metric, "model_scope": self.model_scope, "action": self.action,
                "overlay_delta": None if self.overlay_delta is None else list(self.overlay_delta),
                "fast_state_patch": _json(self.fast_state_patch), "revision_delta": self.revision_delta,
                "credit": 0.0, "expected_information_gain": self.expected_information_gain,
                "realized_information_gain": self.realized_information_gain}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "StateEffect":
        """Restore and validate an effect."""
        keys = {"effect_kind", "error_field", "residual_metric", "model_scope", "action", "overlay_delta",
                "fast_state_patch", "revision_delta", "credit", "expected_information_gain", "realized_information_gain"}
        if not isinstance(value, Mapping) or set(value) != keys:
            raise LedgerValidationError("state effect fields are invalid")
        return cls(**dict(value))


@dataclass(frozen=True)
class FastStateView:
    """Frozen deep-read-only FastState projection bound to its ledger head.

    ``ledger_sequence`` is the committed ledger head this view was derived
    from. It is never caller-supplied: every view is built by the ledger from
    the committed ``LedgerState`` or from the bounded journal replay parts, so
    the view can always point back at the exact ledger head it was derived
    from. The view remains a derived projection: it can be discarded and
    rebuilt from the ledger and can never write state back into the ledger.
    """
    revision: int = 0
    observation: Optional[tuple[float, ...]] = None
    prediction: Optional[tuple[float, ...]] = None
    error_field: Optional[str] = None
    last_status: Optional[str] = None
    state_scope: str = "runtime"
    simulation_model_overlay: Mapping[str, Any] = field(default_factory=dict)
    ledger_sequence: int = 0

    def __post_init__(self) -> None:
        revision = _int(self.revision, "revision")
        head = _int(self.ledger_sequence, "fast_state.ledger_sequence")
        obs, pred = (_vec(self.observation, "fast_state.observation", True),
                     _vec(self.prediction, "fast_state.prediction", True))
        error = None if self.error_field is None else _text(self.error_field, "fast_state.error_field").lower()
        if error is not None and error not in {"residual", "error"}:
            raise LedgerValidationError("fast_state.error_field must be residual or error")
        if obs is not None and pred is not None and len(obs) != len(pred):
            raise LedgerValidationError("fast_state prediction dimension mismatch")
        status, scope = _text(self.last_status, "fast_state.last_status", True), _text(self.state_scope, "fast_state.state_scope")
        if scope not in _SCOPES:
            raise LedgerValidationError("fast_state.state_scope is invalid")
        for name, value in (("revision", revision), ("ledger_sequence", head), ("observation", obs),
                            ("prediction", pred), ("error_field", error), ("last_status", status),
                            ("state_scope", scope),
                            ("simulation_model_overlay", _overlay_shape(self.simulation_model_overlay, "simulation_model_overlay"))):
            object.__setattr__(self, name, value)

    def to_dict(self) -> dict[str, Any]:
        """Return a detached JSON-compatible FastState view bound to its head."""
        return {"revision": self.revision, "ledger_sequence": self.ledger_sequence,
                "observation": None if self.observation is None else list(self.observation),
                "prediction": None if self.prediction is None else list(self.prediction),
                "error_field": self.error_field,
                "last_status": self.last_status, "state_scope": self.state_scope,
                "simulation_model_overlay": _json(self.simulation_model_overlay)}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "FastStateView":
        """Restore and validate a frozen FastState view."""
        keys = {"revision", "ledger_sequence", "observation", "prediction", "error_field",
                "last_status", "state_scope", "simulation_model_overlay"}
        if not isinstance(value, Mapping) or set(value) != keys:
            raise LedgerValidationError("fast_state fields are invalid")
        return cls(**dict(value))


@dataclass(frozen=True)
class CommandReceipt:
    """Frozen committed outcome of one write command, keyed by ``command_id``.

    ``command`` is the public write-command name (``issue_prediction``,
    ``submit_outcome``, ``cancel_prediction`` or ``expire_prediction``),
    ``command_fingerprint`` is the canonical digest of the normalized command
    arguments (never containing the ``command_id``), ``operation_id`` marks one
    command intent, and ``status`` is exactly ``COMMITTED`` or ``REJECTED``.
    ``ledger_sequence``/``event_id``/``event_sha256`` bind the receipt to the
    exact event that committed the outcome, ``result_payload`` is the canonical
    public result (``PredictionView``/``SettlementView`` ``to_dict()`` form, or
    None for a rejection), and ``result_digest`` is its canonical JSON digest.
    ``reason`` carries the stable rejection message for REJECTED receipts only.
    A receipt is a committed projection for same-instance and checkpoint-reload
    idempotency; it is not a durable WAL receipt and not a cross-process fact.
    """
    command: str
    command_id: str
    command_fingerprint: str
    operation_id: str
    status: str
    ledger_sequence: int
    event_id: str
    event_sha256: str
    result_digest: str
    result_payload: Any = None
    reason: Optional[str] = None

    def __post_init__(self) -> None:
        command = _text(self.command, "receipt.command")
        cid = _text(self.command_id, "receipt.command_id")
        fingerprint = _sha(self.command_fingerprint, "receipt.command_fingerprint", False)
        operation = _text(self.operation_id, "receipt.operation_id")
        status = _text(self.status, "receipt.status")
        if status not in {"COMMITTED", "REJECTED"}:
            raise LedgerValidationError("receipt status must be COMMITTED or REJECTED")
        sequence = _int(self.ledger_sequence, "receipt.ledger_sequence")
        _text(self.event_id, "receipt.event_id")
        event_sha = _sha(self.event_sha256, "receipt.event_sha256", False)
        result = None if self.result_payload is None else _json(self.result_payload)
        result_digest = _sha(self.result_digest, "receipt.result_digest", False)
        if result_digest != _digest(result):
            raise LedgerValidationError("receipt result digest mismatch")
        reason = None if self.reason is None else _text(self.reason, "receipt.reason")
        for name, value in (("command", command), ("command_id", cid), ("command_fingerprint", fingerprint),
                            ("operation_id", operation), ("status", status), ("ledger_sequence", sequence),
                            ("event_id", self.event_id), ("event_sha256", event_sha),
                            ("result_digest", result_digest), ("result_payload", _freeze(result)),
                            ("reason", reason)):
            object.__setattr__(self, name, value)

    def to_dict(self) -> dict[str, Any]:
        """Return a detached JSON-compatible receipt."""
        return {"command": self.command, "command_id": self.command_id,
                "command_fingerprint": self.command_fingerprint, "operation_id": self.operation_id,
                "status": self.status, "ledger_sequence": self.ledger_sequence, "event_id": self.event_id,
                "event_sha256": self.event_sha256, "result_digest": self.result_digest,
                "result_payload": _thaw(self.result_payload), "reason": self.reason}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "CommandReceipt":
        """Restore and validate a frozen receipt."""
        keys = {"command", "command_id", "command_fingerprint", "operation_id", "status",
                "ledger_sequence", "event_id", "event_sha256", "result_digest", "result_payload", "reason"}
        if not isinstance(value, Mapping) or set(value) != keys:
            raise LedgerValidationError("command receipt fields are invalid")
        return cls(**dict(value))


@dataclass(frozen=True)
class LedgerState:
    """Immutable factual entries plus committed projections and hot journal."""
    entries: Mapping[str, PredictionEntry] = field(default_factory=dict)
    simulation_model_overlay: Mapping[str, Any] = field(default_factory=dict)
    fast_state_projection: Mapping[str, Any] = field(default_factory=dict)
    prediction_high_watermark: int = 0
    terminal_high_watermark: int = 0
    contiguous_terminal_frontier: int = 0
    ledger_sequence: int = 0
    state_bus_cursor: int = 0
    clock_epoch: int = 0
    revision: int = 0
    journal_hot_start_sequence: int = 0
    journal_hot_start_previous_hash: Optional[str] = None
    journal_tail_hash: Optional[str] = None
    journal: tuple[Mapping[str, Any], ...] = ()
    command_receipts: Mapping[str, CommandReceipt] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.entries, Mapping):
            raise LedgerValidationError("entries must be a mapping")
        entries: dict[str, PredictionEntry] = {}
        traces: set[str] = set(); sequences: set[int] = set()
        for key, entry in self.entries.items():
            if not isinstance(key, str) or not isinstance(entry, PredictionEntry) or key != entry.prediction_id:
                raise LedgerValidationError("entries must map prediction_id to PredictionEntry")
            if entry.trace_id in traces or entry.prediction_sequence in sequences:
                raise LedgerValidationError("entry trace_id or sequence is duplicated")
            entries[key] = entry; traces.add(entry.trace_id); sequences.add(entry.prediction_sequence)
        if not isinstance(self.command_receipts, Mapping):
            raise LedgerValidationError("command_receipts must be a mapping")
        receipts: dict[str, CommandReceipt] = {}
        for key, receipt in self.command_receipts.items():
            if not isinstance(receipt, CommandReceipt) or key != receipt.command_id:
                raise LedgerValidationError("command_receipts must map command_id to CommandReceipt")
            receipts[key] = receipt
        projection = _map(self.fast_state_projection, "fast_state_projection")
        if set(projection) - _PATCH:
            raise LedgerValidationError("fast_state_projection contains unsupported fields")
        if not isinstance(self.journal, (tuple, list)):
            raise LedgerValidationError("journal must be a sequence")
        journal = tuple(_freeze(_json(event)) for event in self.journal)
        for name in ("prediction_high_watermark", "terminal_high_watermark", "contiguous_terminal_frontier",
                     "ledger_sequence", "state_bus_cursor", "clock_epoch", "revision", "journal_hot_start_sequence"):
            object.__setattr__(self, name, _int(getattr(self, name), name))
        high = max(sequences, default=0)
        if self.prediction_high_watermark != high or sequences != set(range(1, high + 1)):
            raise LedgerValidationError("prediction sequence watermark is inconsistent")
        terminal_sequences = {e.prediction_sequence for e in entries.values() if e.lifecycle_state.value in _TERMINAL}
        terminal_high, frontier = max(terminal_sequences, default=0), 0
        while frontier + 1 in terminal_sequences:
            frontier += 1
        if (self.terminal_high_watermark, self.contiguous_terminal_frontier) != (terminal_high, frontier):
            raise LedgerValidationError("terminal watermark or frontier is inconsistent")
        if self.state_bus_cursor != self.ledger_sequence or self.journal_hot_start_sequence > self.ledger_sequence:
            raise LedgerValidationError("cursor or journal start is inconsistent")
        if bool(journal) != (self.ledger_sequence > 0) or bool(journal) != (self.journal_hot_start_sequence > 0):
            raise LedgerValidationError("journal and sequence anchors are inconsistent")
        if journal:
            first, last = journal[0], journal[-1]
            if (first["ledger_sequence"] != self.journal_hot_start_sequence or
                    self.journal_hot_start_sequence + len(journal) - 1 != self.ledger_sequence or
                    last["ledger_sequence"] != self.ledger_sequence or
                    last["event_sha256"] != self.journal_tail_hash or
                    first["previous_event_sha256"] != self.journal_hot_start_previous_hash):
                raise LedgerValidationError("journal hot window does not match ledger head")
        hot_previous = _sha(self.journal_hot_start_previous_hash, "journal_hot_start_previous_hash")
        tail = _sha(self.journal_tail_hash, "journal_tail_hash")
        if self.journal_hot_start_sequence == 1 and hot_previous is not None:
            raise LedgerValidationError("first journal event cannot have a hot predecessor")
        if self.journal_hot_start_sequence > 1 and hot_previous is None:
            raise LedgerValidationError("truncated journal requires a hot predecessor hash")
        if self.journal_hot_start_sequence == 0 and hot_previous is not None:
            raise LedgerValidationError("empty journal cannot have a hot predecessor hash")
        if self.ledger_sequence == 0 and tail is not None:
            raise LedgerValidationError("empty ledger cannot have a journal tail hash")
        if self.ledger_sequence > 0 and tail is None:
            raise LedgerValidationError("non-empty ledger requires a journal tail hash")
        for name, value in (("entries", MappingProxyType(entries)), ("simulation_model_overlay", _overlay_shape(self.simulation_model_overlay, "simulation_model_overlay")),
                            ("fast_state_projection", projection), ("journal", journal),
                            ("command_receipts", MappingProxyType(receipts))):
            object.__setattr__(self, name, value)

    def metadata_dict(self) -> dict[str, Any]:
        """Return checkpoint metadata excluding entries and journal payload."""
        return {"prediction_high_watermark": self.prediction_high_watermark, "terminal_high_watermark": self.terminal_high_watermark,
                "contiguous_terminal_frontier": self.contiguous_terminal_frontier, "ledger_sequence": self.ledger_sequence,
                "state_bus_cursor": self.state_bus_cursor, "clock_epoch": self.clock_epoch, "revision": self.revision,
                "journal_hot_start_sequence": self.journal_hot_start_sequence,
                "journal_hot_start_previous_hash": self.journal_hot_start_previous_hash,
                "journal_tail_hash": self.journal_tail_hash, "fast_state_projection": _json(self.fast_state_projection),
                "command_receipts": {command_id: receipt.to_dict() for command_id, receipt in self.command_receipts.items()}}

    def to_dict(self) -> dict[str, Any]:
        """Return a detached complete state representation."""
        return {**self.metadata_dict(), "entries": {k: v.to_dict() for k, v in self.entries.items()},
                "simulation_model_overlay": _json(self.simulation_model_overlay), "journal": _thaw(self.journal)}


@dataclass(frozen=True)
class RuntimeStats:
    """Frozen derived runtime statistics."""
    pending_count: int
    history_count: int
    terminal_count: int
    journal_count: int
    journal_limit: int
    delivery_error_count: int = 0
    credit: float = 0.0

    def __post_init__(self) -> None:
        for name in ("pending_count", "history_count", "terminal_count", "journal_count", "delivery_error_count"):
            _int(getattr(self, name), name)
        _int(self.journal_limit, "journal_limit", 1)
        if self.journal_count > self.journal_limit:
            raise LedgerValidationError("journal_count exceeds journal_limit")
        if isinstance(self.credit, bool) or not isinstance(self.credit, (int, float)) or float(self.credit) != 0.0:
            raise LedgerValidationError("P1 credit is fixed at zero")
        object.__setattr__(self, "credit", 0.0)

    def to_dict(self) -> dict[str, Any]:
        """Return detached JSON-compatible statistics."""
        return {"pending_count": self.pending_count, "history_count": self.history_count,
                "terminal_count": self.terminal_count, "journal_count": self.journal_count,
                "journal_limit": self.journal_limit, "delivery_error_count": self.delivery_error_count, "credit": 0.0}


@dataclass(frozen=True)
class PredictionView:
    """Frozen result of issuing one prediction or abstention."""
    entry: PredictionEntry
    state: FastStateView

    @property
    def prediction_id(self) -> str:
        """Return the opaque prediction id."""
        return self.entry.prediction_id

    @property
    def trace_id(self) -> str:
        """Return the linked trace id."""
        return self.entry.trace_id

    def to_dict(self) -> dict[str, Any]:
        """Return a detached issue view."""
        return {"entry": self.entry.to_dict(), "state": self.state.to_dict()}


@dataclass(frozen=True)
class SettlementView:
    """Frozen result of a successful terminal command."""
    entry: PredictionEntry
    outcome: OutcomeFact
    disposition: Disposition
    effect: StateEffect
    state: FastStateView
    ledger_sequence: int

    def to_dict(self) -> dict[str, Any]:
        """Return a detached settlement view."""
        return {"entry": self.entry.to_dict(), "outcome": self.outcome.to_dict(),
                "disposition": self.disposition.to_dict(), "effect": self.effect.to_dict(),
                "state": self.state.to_dict(), "ledger_sequence": self.ledger_sequence}


@dataclass(frozen=True)
class ProbePlan:
    """Unresolved reversible diagnostic candidate, never a competing hypothesis set."""
    probe_id: str
    hypotheses: tuple[str, ...]
    expected_observations: tuple[str, ...]
    risk: str = "sim_only"
    cost: str = "bounded"
    reversible: bool = True
    deadline: int = 1
    status: str = "UNRESOLVED"
    expected_information_gain: Optional[str] = None
    diagnostic: bool = True
    candidate: bool = True
    published: bool = False

    def __post_init__(self) -> None:
        _text(self.probe_id, "probe_id")
        hypotheses = tuple(_text(v, "hypothesis") for v in self.hypotheses)
        observations = tuple(_text(v, "expected_observation") for v in self.expected_observations)
        if len(hypotheses) < 2 or len(set(hypotheses)) != len(hypotheses) or not observations:
            raise LedgerValidationError("probe requires distinct hypotheses and observations")
        if self.risk != "sim_only" or self.cost != "bounded":
            raise LedgerValidationError("P1 probe risk and cost are fixed to sim_only/bounded")
        if self.status != "UNRESOLVED" or not self.diagnostic or not self.candidate or self.published:
            raise LedgerValidationError("P1 probe must remain unresolved and diagnostic")
        if type(self.reversible) is not bool or not self.reversible:
            raise LedgerValidationError("P1 probe must be reversible")
        _int(self.deadline, "deadline", 1)
        if self.expected_information_gain not in (None, "UNAVAILABLE"):
            raise LedgerValidationError("expected_information_gain must be None or UNAVAILABLE")
        object.__setattr__(self, "hypotheses", hypotheses); object.__setattr__(self, "expected_observations", observations)

    def to_dict(self) -> dict[str, Any]:
        """Return the detached diagnostic plan."""
        return {"probe_id": self.probe_id, "hypotheses": list(self.hypotheses),
                "expected_observations": list(self.expected_observations), "risk": self.risk, "cost": self.cost,
                "reversible": self.reversible, "deadline": self.deadline, "status": self.status,
                "expected_information_gain": self.expected_information_gain, "diagnostic": self.diagnostic,
                "candidate": self.candidate, "published": self.published}


def _copy_entry(e: PredictionEntry) -> PredictionEntry:
    return PredictionEntry.from_dict(e.to_dict())


def _with_state(e: PredictionEntry, state: LifecycleState) -> PredictionEntry:
    return replace(e, lifecycle_state=state)


class PredictionLifecycleLedger:
    """Single-writer ledger with explicit binding, atomic commits, and bounded notification."""

    def __init__(self, *, state_dim: int = 1, n_actions: int = 2, journal_limit: int = 256,
                 generation_id: str = "p1-baseline", environment_id: str = "p1-sim",
                 failure_injector: Optional[Callable[[str], None]] = None,
                 ledger_id: Optional[str] = None,
                 durable_wal_path: Optional[str | Path] = None,
                 durable_wal_lock_path: Optional[str | Path] = None,
                 durable_trust_anchor_path: Optional[str | Path] = None,
                 runtime_verifier: Optional[Callable[[Mapping[str, Any], Mapping[str, Any]], bool]] = None,
                 _durable_allow_nonempty: bool = False) -> None:
        """Initialize a finite deterministic ledger.

        ``ledger_id`` is the stable account identity. When omitted, the ledger
        derives a deterministic ``p1-ephemeral-<digest(config)>`` identity for
        in-memory simulation only; such an identity must never be presented as
        an external durable identity, and any future durable_path/WAL
        integration must require an explicit ``ledger_id``. The identity
        participates in prediction/trace ids, event ids, auto command ids and
        operation ids, so two ledgers with equal configuration share ephemeral
        identity and remain replay-deterministic while never colliding with a
        different-configuration ledger.

        failure_injector, when non-None, is an optional callback invoked with a
        stage name during candidate construction only. It exists solely for
        module-level L5 fault injection in tests and is not a durable WAL or part
        of the commit protocol: it runs strictly before any factual or auxiliary
        field is replaced, and any exception it raises propagates unchanged.
        The default None leaves normal behavior unchanged.

        ``durable_wal_path`` (keyword-only, default ``None``) attaches the
        framed ``DurableWAL`` single-writer persistence layer to this instance.
        With ``None`` behavior is exactly the current v7 in-memory-only ledger:
        no file is opened and no event/receipt semantics change. With a path,
        an explicit non-ephemeral ``ledger_id`` is mandatory (the deterministic
        ``p1-ephemeral-`` identity is simulation-only and must never be
        presented as durable), the WAL is opened under its path-scoped lock
        (parent directories are created by ``DurableWAL``), and startup on a
        WAL whose ``last_sequence`` is non-zero is rejected: a new ledger may
        only begin on an empty WAL, and any existing durable history must be
        recovered with ``load_checkpoint``. ``durable_wal_lock_path``
        optionally decouples the inter-process lock file from the WAL file.
        ``durable_trust_anchor_path`` (keyword-only, default ``None``) attaches
        a monotonic ``TrustAnchorStore`` record to this instance as the
        independent external authentication boundary for saved checkpoints. It
        may only be used together with ``durable_wal_path`` and an explicit
        non-ephemeral ``ledger_id`` (a ``p1-ephemeral-`` identity is
        simulation-only and must never be presented as durable). When removed
        (the default) behavior is exactly the current v7/durable-WAL behavior:
        no anchor file is opened, no anchor lock is taken, and no anchor is
        ever advanced. The anchor may live anywhere, including outside the
        WAL/checkpoint directory; it is never the checkpoint itself and never
        a WAL ``.lock`` file. The anchor is self-signed (not a cryptographic
        signature root) and is never advanced by ordinary commands or
        rejections -- only ``save_checkpoint`` advances it. Do not pass an
        anchor path unless the ledger was originally created with the same
        anchor; an unanchored checkpoint is rejected at load rather than
        silently accepted.
        ``_durable_allow_nonempty`` is an internal hook used by
        ``load_checkpoint`` to attach to a non-empty WAL after the checkpoint
        itself has been strictly validated; it is not a public API.
        """
        self.state_dim, self.n_actions, self.journal_limit = (_int(state_dim, "state_dim", 1),
            _int(n_actions, "n_actions", 1), _int(journal_limit, "journal_limit", 1))
        self.generation_id, self.environment_id = _text(generation_id, "generation_id"), _text(environment_id, "environment_id")
        if ledger_id is None:
            self.ledger_id = "p1-ephemeral-" + _digest({
                "state_dim": self.state_dim, "n_actions": self.n_actions,
                "journal_limit": self.journal_limit, "generation_id": self.generation_id,
                "environment_id": self.environment_id})
        else:
            self.ledger_id = _text(ledger_id, "ledger_id")
        self._failure_injector = failure_injector
        if runtime_verifier is not None and not callable(runtime_verifier):
            raise TypeError("runtime_verifier must be callable or None")
        self._runtime_verifier = runtime_verifier
        self._state = LedgerState(simulation_model_overlay=self._empty_overlay())
        self._journal_base_overlay: dict[str, dict[str, Any]] = self._empty_overlay()
        self._journal_base_projection: dict[str, Any] = {}
        self._journal_base_revision = 0
        self._journal_base_clock_epoch = 0
        self._journal_base_sequence = 0
        self._journal_base_lifecycle_states: dict[str, str] = {}
        self._journal_base_lifecycle_digests: dict[str, str] = {}
        self._lifecycle_digests: dict[str, str] = {}
        self._subscribers: list[Callable[[dict[str, Any]], None]] = []
        self._delivery_errors: list[dict[str, Any]] = []
        self._queue: list[Mapping[str, Any]] = []
        self._dispatching = False
        self._lock = threading.RLock()
        if durable_trust_anchor_path is not None:
            if durable_wal_path is None:
                raise LedgerValidationError(
                    "durable trust anchor requires durable_wal_path; the anchor is "
                    "an independent commitment over a WAL-backed ledger only")
            if ledger_id is None:
                raise LedgerValidationError(
                    "durable trust anchor requires an explicit non-ephemeral "
                    "ledger_id; the p1-ephemeral- identity is for in-memory "
                    "simulation only and must not be presented as a durable identity")
        if durable_wal_path is not None:
            if self.ledger_id.startswith("p1-ephemeral-"):
                raise LedgerValidationError(
                    "durable ledger requires an explicit non-ephemeral ledger_id; "
                    "the p1-ephemeral- identity is for in-memory simulation only and "
                    "must not be presented as a durable identity")
            self._durable_wal_path = os.fspath(durable_wal_path)
            self._durable_wal_lock_path = (None if durable_wal_lock_path is None
                                           else os.fspath(durable_wal_lock_path))
            self._durable_trust_anchor_path = (None if durable_trust_anchor_path is None
                                               else os.fspath(durable_trust_anchor_path))
            self._durable_wal = None
            self._durable_trust_anchor = None
            try:
                self._durable_wal = self._open_durable_wal(
                    self._durable_wal_path, self._durable_wal_lock_path,
                    require_empty=not _durable_allow_nonempty,
                    allow_torn_tail=_durable_allow_nonempty)

                if self._durable_trust_anchor_path is not None:
                    genesis = _genesis_commitment(
                        ledger_id=self.ledger_id, state_dim=self.state_dim,
                        n_actions=self.n_actions, journal_limit=self.journal_limit,
                        generation_id=self.generation_id, environment_id=self.environment_id)
                    store = TrustAnchorStore(
                        self._durable_trust_anchor_path,
                        ledger_id=self.ledger_id, schema_version=SCHEMA_VERSION,
                        create=not _durable_allow_nonempty, genesis_commitment=genesis)
                    self._durable_trust_anchor = store
                    stored = store.anchor
                    # Strict genesis validation: the stored anchor must bind the
                    # exact same ledger identity/schema/config commitment every
                    # constructor/load/save path derives; a leftover anchor from a
                    # different config or a re-created anchor must never be adopted.
                    if stored.genesis_commitment != genesis:
                        raise TrustAnchorError(
                            "trust anchor genesis commitment does not match ledger "
                            f"{self.ledger_id}; anchor provenance cannot be adopted")
                    if self._durable_wal.last_sequence == 0 and stored.latest_anchored_head_sequence > 0:
                        raise LedgerValidationError(
                            f"trust anchor is already anchored at sequence "
                            f"{stored.latest_anchored_head_sequence} but the durable "
                            "WAL is empty; refusing to start below an already "
                            "anchored head (no overwrite or rollback)")
            except BaseException:
                wal = self._durable_wal
                anchor = self._durable_trust_anchor
                self._durable_wal = None
                self._durable_trust_anchor = None
                if anchor is not None:
                    try:
                        anchor.close()
                    except BaseException:
                        pass
                if wal is not None:
                    try:
                        wal.close()
                    except BaseException:
                        pass
                raise
            self._durable_replay_mode = False
            self._durable_needs_reopen = False
            self._durable_closed = False
        else:
            self._durable_wal = None
            self._durable_wal_path = None
            self._durable_wal_lock_path = None
            self._durable_trust_anchor_path = None
            self._durable_trust_anchor = None
            self._durable_replay_mode = False
            self._durable_needs_reopen = False
            self._durable_closed = False

    def _open_durable_wal(self, path: str | os.PathLike[str] | None,
                          lock_path: str | os.PathLike[str] | None,
                          *, require_empty: bool, allow_torn_tail: bool = False) -> DurableWAL:
        """Open the durable framed WAL bound to this ledger's identity.

        ``DurableWAL`` creates missing parent directories, acquires the
        path-scoped inter-process lock, validates every retained frame with its
        own strict ledger_id/schema chain, and returns read-only
        ``last_sequence``/``last_event_sha256`` facts. A NEW ledger may only
        start on an empty WAL so the in-memory head 0 never conflicts with an
        existing durable head; ``load_checkpoint`` is the only caller permitted
        to attach to a non-empty WAL (``require_empty=False``) and it does so
        after the checkpoint itself has passed strict validation.
        """
        if path is None:
            raise LedgerValidationError("durable WAL path is required")
        ledger_id = _text(self.ledger_id, "ledger_id")
        wal = DurableWAL(path, ledger_id=ledger_id,
                         schema_version=SCHEMA_VERSION,
                         lock_path=lock_path,
                         failure_injector=self._failure_injector,
                         _allow_torn_tail=allow_torn_tail)
        try:
            if require_empty and wal.last_sequence > 0:
                raise LedgerValidationError(
                    f"durable WAL already has {wal.last_sequence} record(s); "
                    "start a new ledger on an empty WAL or recover this WAL with "
                    "PredictionLifecycleLedger.load_checkpoint(...)")
        except BaseException:
            try:
                wal.close()
            except BaseException:
                pass
            raise
        return wal

    @property
    def durable_wal_path(self) -> Optional[str]:
        """Return the durable WAL path bound to this instance, if any. Read-only."""
        return self._durable_wal_path

    @property
    def durable_wal_head(self) -> Optional[int]:
        """Return the durable WAL last committed sequence, or None without a WAL.

        Read-only: never advances the ledger and never writes to the WAL.
        """
        with self._lock:
            wal = self._durable_wal
            if wal is None:
                return None
            return wal.last_sequence

    def read_durable_journal(self) -> tuple[Mapping[str, Any], ...]:
        """Return the complete canonical event sequence from this instance's WAL.

        This is a read-only durable fact view. It never falls back to the
        bounded hot journal: the instance must still own an open, certain WAL,
        and the scanned WAL head/tail must match the committed ledger head.
        """
        with self._lock:
            if self._durable_wal_path is None:
                raise LedgerValidationError(
                    "durable WAL is not configured; read_durable_journal requires "
                    "an open durable WAL")
            if self._durable_closed:
                raise LedgerValidationError(
                    "durable ledger is closed; the durable journal is unavailable")
            if self._durable_needs_reopen:
                raise LedgerValidationError(
                    "durable WAL state is uncertain after an interrupted append; "
                    "the durable journal is unavailable until recovery")
            wal = self._durable_wal
            if wal is None:
                raise LedgerValidationError("durable WAL is not open")

            records = wal.scan()
            wal_sequence = wal.last_sequence
            wal_tail_hash = wal.last_event_sha256
            if len(records) != wal_sequence:
                raise LedgerValidationError(
                    "durable WAL scan does not cover the complete WAL head")
            if records:
                if (records[-1].sequence != wal_sequence or
                        records[-1].event["event_sha256"] != wal_tail_hash):
                    raise LedgerValidationError(
                        "durable WAL scan does not match the WAL head or tail")
            elif wal_sequence != 0 or wal_tail_hash is not None:
                raise LedgerValidationError(
                    "durable WAL scan is empty but the WAL reports committed facts")

            state_sequence = self._state.ledger_sequence
            if wal_sequence != state_sequence:
                raise LedgerValidationError(
                    "durable WAL head does not match the ledger head")
            if state_sequence == 0:
                if records:
                    raise LedgerValidationError(
                        "empty ledger requires an empty durable WAL")
            elif wal_tail_hash != self._state.journal_tail_hash:
                raise LedgerValidationError(
                    "durable WAL tail hash does not match the ledger journal tail")

            return tuple(_freeze(_json(record.event)) for record in records)

    @property
    def durable_trust_anchor_path(self) -> Optional[str]:
        """Return the durable trust anchor path bound to this instance, if any.

        Read-only; only an explicit ``durable_trust_anchor_path`` sets it.
        """
        return self._durable_trust_anchor_path

    @property
    def trust_anchor_head(self) -> Optional[int]:
        """Return the externally anchored head sequence, or None without an anchor.

        Read-only: the anchor only advances inside ``save_checkpoint`` after the
        durable checkpoint file pass and the WAL flush+fsync both completed;
        reading this property never writes to the anchor or the WAL.
        """
        with self._lock:
            anchor = self._durable_trust_anchor
            if anchor is None:
                return None
            return anchor.anchor.latest_anchored_head_sequence

    def _durable_writable(self) -> None:
        """Fail-closed guard for any write attempt in durable mode.

        After a deliberate ``close()`` or an interrupted append that left the
        durable WAL head ambiguous, ordinary write commands must refuse to
        advance from the in-memory head: appending on top of a possibly
        different WAL head would silently create a competing fact stream.
        Recovery in that state is only possible by closing the instance and
        using ``load_checkpoint`` with the same WAL.
        """
        if self._durable_wal_path is None:
            return
        if self._durable_closed:
            raise LedgerValidationError(
                "durable ledger is closed; start a new instance or recover the "
                "WAL with PredictionLifecycleLedger.load_checkpoint(...)")
        if self._durable_needs_reopen:
            raise LedgerValidationError(
                "durable WAL state is uncertain after an interrupted append; "
                "close() this instance and recover with "
                "PredictionLifecycleLedger.load_checkpoint(...) so the WAL head "
                "and the in-memory head cannot diverge")
        if self._durable_wal is None:
            raise LedgerValidationError("durable WAL is not open")
        if self._durable_trust_anchor_path is not None and self._durable_trust_anchor is None:
            raise LedgerValidationError(
                "durable trust anchor is not open; close() and recover via "
                "PredictionLifecycleLedger.load_checkpoint(...)")

    def close(self) -> None:
        """Release the durable WAL and trust anchor path locks.

        Both the WAL and the anchor store are closed, releasing their
        path-scoped inter-process locks so another process can take over.
        No-op when running without a durable WAL/anchor. In durable mode,
        subsequent writes and checkpoint saves fail closed; immutable public
        reads remain available for inspection. In-memory-only instances retain
        their existing no-op close behavior. Both resources are always closed
        even when the first close raises, and the (first) close error propagates
        instead of being swallowed.
        """
        with self._lock:
            wal = self._durable_wal
            anchor = self._durable_trust_anchor
            self._durable_wal = None
            self._durable_trust_anchor = None
            error: Optional[BaseException] = None
            if wal is not None:
                try:
                    wal.close()
                except BaseException as exc:
                    error = exc
            if anchor is not None:
                try:
                    anchor.close()
                except BaseException as exc:
                    if error is None:
                        error = exc
            if wal is not None or anchor is not None:
                self._durable_closed = True
            if error is not None:
                raise error

    def shutdown(self) -> None:
        """Alias for ``close``: release the durable WAL and trust anchor locks."""
        self.close()

    def _empty_overlay(self) -> dict[str, dict[str, Any]]:
        return {str(i): {"count": 0, "delta_mean": [0.0] * self.state_dim} for i in range(self.n_actions)}

    def _overlay(self, value: Any) -> dict[str, dict[str, Any]]:
        keys = {str(i) for i in range(self.n_actions)}
        if not isinstance(value, Mapping) or set(value) != keys:
            raise LedgerValidationError("simulation_model_overlay action keys are invalid")
        out: dict[str, dict[str, Any]] = {}
        for i in range(self.n_actions):
            model = value[str(i)]
            if not isinstance(model, Mapping) or set(model) != {"count", "delta_mean"}:
                raise LedgerValidationError("simulation model fields are invalid")
            count, mean = _int(model["count"], "simulation model count"), _vec(model["delta_mean"], "simulation model delta_mean")
            if len(mean) != self.state_dim:
                raise LedgerValidationError("simulation model dimension mismatch")
            out[str(i)] = {"count": count, "delta_mean": list(mean)}
        return out

    def _fast(self, state: Optional[LedgerState] = None) -> FastStateView:
        state = self._state if state is None else state
        p = state.fast_state_projection
        for key in ("observation", "prediction"):
            vector = _vec(p.get(key), f"fast_state.{key}", True)
            if vector is not None and len(vector) != self.state_dim:
                raise LedgerValidationError(f"fast_state.{key} dimension mismatch")
        overlay = self._overlay(state.simulation_model_overlay)
        return FastStateView(state.revision, p.get("observation"), p.get("prediction"), p.get("error_field"),
                             p.get("last_status"), p.get("state_scope", "runtime"), overlay,
                             ledger_sequence=state.ledger_sequence)

    @property
    def entries(self) -> Mapping[str, PredictionEntry]:
        """Return deep-frozen entries keyed by opaque prediction id."""
        with self._lock:
            return MappingProxyType({k: _copy_entry(v) for k, v in self._state.entries.items()})

    @property
    def journal(self) -> tuple[Mapping[str, Any], ...]:
        """Return the bounded deep-frozen lifecycle journal."""
        with self._lock:
            return tuple(_freeze(_json(e)) for e in self._state.journal)

    @property
    def ledger_state(self) -> LedgerState:
        """Return a detached immutable LedgerState snapshot."""
        with self._lock:
            s = self._state
            return LedgerState(entries={k: _copy_entry(v) for k, v in s.entries.items()},
                simulation_model_overlay=s.simulation_model_overlay, fast_state_projection=s.fast_state_projection,
                prediction_high_watermark=s.prediction_high_watermark, terminal_high_watermark=s.terminal_high_watermark,
                contiguous_terminal_frontier=s.contiguous_terminal_frontier, ledger_sequence=s.ledger_sequence,
                state_bus_cursor=s.state_bus_cursor, clock_epoch=s.clock_epoch, revision=s.revision,
                journal_hot_start_sequence=s.journal_hot_start_sequence,
                journal_hot_start_previous_hash=s.journal_hot_start_previous_hash,
                journal_tail_hash=s.journal_tail_hash, journal=s.journal,
                command_receipts=s.command_receipts)

    @property
    def state_bus(self) -> tuple[Mapping[str, Any], ...]:
        """Return the bounded post-commit notification view."""
        return self.journal

    def get_fast_state(self) -> FastStateView:
        """Return deep-frozen FastState."""
        with self._lock:
            return self._fast()

    def get_delivery_errors(self) -> tuple[Mapping[str, Any], ...]:
        """Return detached callback delivery errors."""
        with self._lock:
            return tuple(_freeze(_json(e)) for e in self._delivery_errors)

    def subscribe(self, callback: Callable[[dict[str, Any]], None]) -> None:
        """Register a post-commit callback; callback failures are recorded."""
        if not callable(callback):
            raise TypeError("callback must be callable")
        with self._lock:
            self._subscribers.append(callback)

    def _id(self, prefix: str, seq: int) -> str:
        return f"p1-{prefix}-{_digest({'ledger_id': self.ledger_id, 'generation_id': self.generation_id, 'environment_id': self.environment_id, 'sequence': seq})}"

    def _view(self, states: set[LifecycleState], limit: Optional[int] = None) -> tuple[PredictionEntry, ...]:
        if limit is not None:
            _int(limit, "limit")
        values = [e for e in sorted(self._state.entries.values(), key=lambda x: x.prediction_sequence) if e.lifecycle_state in states]
        if limit is not None:
            values = values[-limit:] if limit else []
        return tuple(_copy_entry(e) for e in values)

    def get_pending(self) -> tuple[PredictionEntry, ...]:
        """Return the derived PENDING view; ABSTAINED never enters it."""
        with self._lock:
            return self._view({LifecycleState.PENDING})

    def get_history(self, limit: Optional[int] = None) -> tuple[PredictionEntry, ...]:
        """Return derived terminal history, optionally newest-bounded."""
        with self._lock:
            return self._view({LifecycleState(v) for v in _TERMINAL}, limit)

    def get_terminal(self) -> tuple[PredictionEntry, ...]:
        """Return all derived terminal entries."""
        with self._lock:
            return self._view({LifecycleState(v) for v in _TERMINAL})

    def get_cancelled(self) -> tuple[PredictionEntry, ...]:
        """Return the derived CANCELLED view."""
        with self._lock:
            return self._view({LifecycleState.CANCELLED})

    def get_expired(self) -> tuple[PredictionEntry, ...]:
        """Return the derived EXPIRED view."""
        with self._lock:
            return self._view({LifecycleState.EXPIRED})

    def get_runtime_stats(self) -> RuntimeStats:
        """Return derived counts and callback delivery statistics."""
        with self._lock:
            pending = sum(e.lifecycle_state is LifecycleState.PENDING for e in self._state.entries.values())
            terminal = sum(e.lifecycle_state in {LifecycleState(v) for v in _TERMINAL} for e in self._state.entries.values())
            return RuntimeStats(pending, terminal, terminal, len(self._state.journal), self.journal_limit, len(self._delivery_errors))

    def get_probe_plan(self) -> ProbePlan:
        """Return an unresolved diagnostic candidate without issuing a prediction."""
        with self._lock:
            seq = self._state.prediction_high_watermark + 1
            return ProbePlan(self._id("probe", seq), ("action_transition_uncertain", "observation_transition_uncertain"),
                             ("next_observation", "outcome_status"), deadline=seq)

    def propose_probe(self) -> ProbePlan:
        """Return get_probe_plan's unresolved diagnostic candidate."""
        return self.get_probe_plan()

    @staticmethod
    def _frontier(entries: Mapping[str, PredictionEntry]) -> tuple[int, int]:
        seqs = {e.prediction_sequence for e in entries.values() if e.lifecycle_state.value in _TERMINAL}
        high, frontier = max(seqs, default=0), 0
        while frontier + 1 in seqs:
            frontier += 1
        return high, frontier

    def _fast_parts(self, overlay: Mapping[str, Any], projection: Mapping[str, Any], revision: int,
                    ledger_sequence: int = 0) -> FastStateView:
        """Build FastState from explicit replay parts, never from a claimed snapshot.

        The view head is the ledger head of the parts being assembled, passed
        by the caller from a committed ``LedgerState`` or from the journal
        event being replayed; it is never a separately maintained value.
        """
        return FastStateView(revision, projection.get("observation"), projection.get("prediction"),
                             projection.get("error_field"), projection.get("last_status"),
                             projection.get("state_scope", "runtime"), self._overlay(overlay),
                             ledger_sequence=ledger_sequence)

    def _apply_parts(self, overlay_value: Any, projection_value: Any, revision: int,
                     effect: StateEffect) -> tuple[dict[str, Any], dict[str, Any], int]:
        overlay, projection = self._overlay(overlay_value), _json(projection_value)
        if effect.model_scope == "simulation":
            if effect.action is None or effect.overlay_delta is None or effect.action >= self.n_actions or len(effect.overlay_delta) != self.state_dim:
                raise LedgerValidationError("simulation effect action or dimension is invalid")
            model = overlay[str(effect.action)]; count = model["count"] + 1; model["count"] = count
            model["delta_mean"] = [old + (sample - old) / count for old, sample in zip(model["delta_mean"], effect.overlay_delta)]
        for key, value in effect.fast_state_patch.items():
            if key in {"observation", "prediction"}:
                vec = _vec(value, f"fast_state_patch.{key}", True)
                if vec is not None and len(vec) != self.state_dim:
                    raise LedgerValidationError(f"fast_state_patch.{key} dimension mismatch")
            elif key == "error_field" and value is not None:
                label = _text(value, "fast_state_patch.error_field").lower()
                if label not in {"residual", "error"}:
                    raise LedgerValidationError("fast_state_patch.error_field must be residual or error")
            projection[key] = _json(value)
        return overlay, projection, revision + effect.revision_delta

    def _apply(self, state: LedgerState, effect: StateEffect) -> tuple[dict[str, Any], dict[str, Any], int]:
        return self._apply_parts(state.simulation_model_overlay, state.fast_state_projection,
                                 state.revision, effect)

    @staticmethod
    def _state_commitment(overlay: Mapping[str, Any], projection: Mapping[str, Any],
                          revision: int, fast: FastStateView) -> dict[str, Any]:
        """Commit independently derived post-state fields into every event."""
        return {"post_overlay_sha256": _digest(overlay),
                "post_projection_sha256": _digest(projection), "post_revision": revision,
                "post_fast_state_sha256": _digest(fast.to_dict())}

    def _journal_base_dict(self) -> dict[str, Any]:
        """Return the explicit replay anchor immediately before the hot window.

        Every truncated base entry carries a per-entry lifecycle anchor binding
        its committed base state and chain digest to the entry's immutable
        issue fact, and ``terminal_lifecycle_anchors`` is the terminal subset
        of the same single commitment map.
        """
        lifecycle_anchors = {
            prediction_id: _lifecycle_state_anchor(
                prediction_id, self._state.entries[prediction_id].hashes["initial_fact_sha256"],
                lifecycle_state, self._journal_base_lifecycle_digests[prediction_id])
            for prediction_id, lifecycle_state in self._journal_base_lifecycle_states.items()
        }
        terminal_anchors = {
            prediction_id: anchor for prediction_id, anchor in lifecycle_anchors.items()
            if self._journal_base_lifecycle_states[prediction_id] in _TERMINAL
        }
        return {"sequence": self._journal_base_sequence,
                "clock_epoch": self._journal_base_clock_epoch,
                "overlay": _json(self._journal_base_overlay),
                "projection": _json(self._journal_base_projection),
                "revision": self._journal_base_revision,
                "lifecycle_states": dict(self._journal_base_lifecycle_states),
                "lifecycle_digests": dict(self._journal_base_lifecycle_digests),
                "lifecycle_anchors": lifecycle_anchors,
                "terminal_lifecycle_anchors": terminal_anchors}

    def _checkpoint_journal_base(self, value: Any, state: LedgerState,
                                 entries: Mapping[str, PredictionEntry]) -> dict[str, Any]:
        """Validate the replay anchor required for a bounded hot journal.

        Every truncated base entry (PENDING or terminal) must carry an
        ``lifecycle_anchors[pid]`` commitment recomputable from its immutable
        issue fact, its committed base state and its base chain digest; a
        PENDING base entry must additionally hold the sole deterministic
        post-issue digest its lifecycle chain can reach. Any one-point
        re-signed tamper of digest, state, or anchor therefore fails here,
        before its snapshot SHA can be re-signed into a passing checkpoint.
        """
        keys = {"sequence", "clock_epoch", "overlay", "projection", "revision",
                "lifecycle_states", "lifecycle_digests", "lifecycle_anchors",
                "terminal_lifecycle_anchors"}
        if not isinstance(value, Mapping) or set(value) != keys:
            raise LedgerValidationError("checkpoint journal_base fields are invalid")
        expected_sequence = 0 if state.journal_hot_start_sequence == 0 else state.journal_hot_start_sequence - 1
        sequence = _int(value["sequence"], "journal_base sequence")
        epoch = _int(value["clock_epoch"], "journal_base clock_epoch")
        revision = _int(value["revision"], "journal_base revision")
        if sequence != expected_sequence or epoch > state.clock_epoch:
            raise LedgerValidationError("checkpoint journal_base anchor is inconsistent")
        overlay = self._overlay(value["overlay"])
        projection = _map(value["projection"], "journal_base projection")
        if set(projection) - _PATCH:
            raise LedgerValidationError("checkpoint journal_base projection is invalid")
        self._fast_parts(overlay, projection, revision)
        states, digests = value["lifecycle_states"], value["lifecycle_digests"]
        anchors, terminal_anchors = value["lifecycle_anchors"], value["terminal_lifecycle_anchors"]
        if (not isinstance(states, Mapping) or not isinstance(digests, Mapping) or
                not isinstance(anchors, Mapping) or not isinstance(terminal_anchors, Mapping) or
                set(states) != set(digests) or set(states) != set(anchors)):
            raise LedgerValidationError("checkpoint journal_base lifecycle anchors are invalid")
        anchored_states: dict[str, str] = {}; anchored_digests: dict[str, str] = {}
        anchored_anchors: dict[str, str] = {}
        for prediction_id, lifecycle_state in states.items():
            if not isinstance(prediction_id, str) or prediction_id not in entries:
                raise LedgerValidationError("checkpoint journal_base lifecycle entry is invalid")
            parsed = _state(lifecycle_state)
            if parsed is LifecycleState.PREDICTED:
                raise LedgerValidationError("checkpoint journal_base cannot anchor PREDICTED")
            anchored_states[prediction_id] = parsed.value
            anchored_digests[prediction_id] = _sha(digests[prediction_id], "journal_base lifecycle digest", False)  # type: ignore[assignment]
            supplied = _sha(anchors[prediction_id], "journal_base lifecycle anchor", False)
            expected = _lifecycle_state_anchor(prediction_id,
                entries[prediction_id].hashes["initial_fact_sha256"], anchored_states[prediction_id],
                anchored_digests[prediction_id])
            if supplied != expected:
                raise LedgerValidationError("checkpoint journal_base lifecycle anchor is invalid")
            anchored_anchors[prediction_id] = supplied
            if (parsed is LifecycleState.PENDING and
                    anchored_digests[prediction_id] != _pending_lifecycle_anchor_digest(
                        prediction_id, entries[prediction_id].hashes["initial_fact_sha256"])):
                raise LedgerValidationError("checkpoint PENDING lifecycle digest is invalid")
        anchored_terminal_ids = {prediction_id for prediction_id, lifecycle_state in anchored_states.items()
                                 if lifecycle_state in _TERMINAL}
        if set(terminal_anchors) != anchored_terminal_ids:
            raise LedgerValidationError("checkpoint terminal lifecycle anchors are incomplete")
        normalized_terminal_anchors: dict[str, str] = {}
        for prediction_id in anchored_terminal_ids:
            if entries[prediction_id].lifecycle_state.value != anchored_states[prediction_id]:
                raise LedgerValidationError("checkpoint terminal anchor does not match entry")
            supplied = _sha(terminal_anchors[prediction_id], "terminal lifecycle anchor", False)
            expected = _terminal_lifecycle_anchor(prediction_id,
                entries[prediction_id].hashes["initial_fact_sha256"], anchored_states[prediction_id],
                anchored_digests[prediction_id])
            if supplied != expected:
                raise LedgerValidationError("checkpoint terminal lifecycle anchor is invalid")
            normalized_terminal_anchors[prediction_id] = supplied
        if any(anchored_anchors[prediction_id] != normalized_terminal_anchors[prediction_id]
               for prediction_id in anchored_terminal_ids):
            raise LedgerValidationError("checkpoint terminal anchors disagree with lifecycle anchors")
        if sequence == 0:
            if (epoch != 0 or revision != 0 or overlay != self._empty_overlay() or projection or
                    anchored_states or anchored_digests or anchored_anchors or normalized_terminal_anchors):
                raise LedgerValidationError("genesis journal_base anchor is invalid")
        return {"sequence": sequence, "clock_epoch": epoch, "overlay": overlay,
                "projection": dict(projection), "revision": revision,
                "lifecycle_states": anchored_states, "lifecycle_digests": anchored_digests,
                "lifecycle_anchors": anchored_anchors,
                "terminal_lifecycle_anchors": normalized_terminal_anchors}

    def _advance_journal_base(self, base_overlay: Mapping[str, Any], base_projection: Mapping[str, Any],
                              base_revision: int, base_clock_epoch: int, base_sequence: int,
                              base_lifecycle_states: Mapping[str, str], base_lifecycle_digests: Mapping[str, str],
                              event: Mapping[str, Any]) -> tuple[dict[str, dict[str, Any]], dict[str, Any],
                                                                 int, int, int, dict[str, str], dict[str, str]]:
        """Return the complete next replay-anchor candidate when one hot event is evicted.

        Pure candidate construction: this never mutates self. It validates the
        evicted event's sequence, its pre/post state commitments, and its
        lifecycle commitment, then returns the full overlay/projection/revision/
        clock_epoch/sequence and lifecycle-state/digest tuple for the caller's
        contiguous commit section.
        """
        metadata = event["payload"]["metadata"]
        commitment = metadata["state_commitment"]
        effect = StateEffect.from_dict(event["payload"]["effect"])
        if event["ledger_sequence"] != base_sequence + 1:
            raise LedgerValidationError("evicted event does not follow replay anchor")
        if (commitment["pre_overlay_sha256"] != _digest(base_overlay) or
                commitment["pre_projection_sha256"] != _digest(base_projection) or
                commitment["pre_revision"] != base_revision):
            raise LedgerValidationError("evicted event pre-state commitment is invalid")
        overlay, projection, revision = self._apply_parts(base_overlay, base_projection,
                                                            base_revision, effect)
        fast = self._fast_parts(overlay, projection, revision, event["ledger_sequence"])
        if (commitment["post_overlay_sha256"] != _digest(overlay) or
                commitment["post_projection_sha256"] != _digest(projection) or
                commitment["post_revision"] != revision or
                commitment["post_fast_state_sha256"] != _digest(fast.to_dict())):
            raise LedgerValidationError("evicted event state commitment is invalid")
        next_states: dict[str, str] = dict(base_lifecycle_states)
        next_digests: dict[str, str] = dict(base_lifecycle_digests)
        lifecycle = metadata.get("lifecycle_commitment")
        if lifecycle is not None:
            pid = lifecycle["prediction_id"]
            next_states[pid] = lifecycle["post_state"]
            next_digests[pid] = lifecycle["post_digest"]
        return (overlay, projection, revision, event["clock_epoch"], event["ledger_sequence"],
                next_states, next_digests)

    def _event(self, event_type: str, seq: int, previous: Optional[str], entry: Optional[PredictionEntry],
               outcome: Optional[OutcomeFact], disposition: Disposition, effect: StateEffect, metadata: Mapping[str, Any], epoch: int,
               *, command_id: Optional[str] = None, operation_id: Optional[str] = None) -> dict[str, Any]:
        payload = {"entry": None if entry is None else entry.to_dict(), "outcome": None if outcome is None else outcome.to_dict(),
                   "disposition": disposition.to_dict(), "effect": effect.to_dict(), "metadata": _json(metadata)}
        # Account-scoped deterministic event identity: a digest over the ledger
        # identity, the canonical account sequence, the event type and the
        # operation id. It never uses a wall clock or a random UUID so replay
        # stays byte-deterministic; it is independent of ledger_sequence and is
        # never reused because sequence and operation_id never repeat.
        event_id = "p1-event-" + _digest({"ledger_id": self.ledger_id, "sequence": seq,
                                          "event_type": _text(event_type, "event_type"),
                                          "operation_id": operation_id})
        event = {"schema": SCHEMA_VERSION, "protocol": PROTOCOL_VERSION, "producer": PRODUCER,
                 "ledger_id": self.ledger_id, "event_id": event_id,
                 "command_id": command_id, "operation_id": operation_id,
                 "event_type": _text(event_type, "event_type"), "ledger_sequence": seq, "clock_epoch": epoch,
                 "previous_event_sha256": previous, "payload": payload, "payload_sha256": _digest(payload)}
        event["event_sha256"] = _digest(event)
        return event

    def _dispatch(self, event: Mapping[str, Any]) -> None:
        self._queue.append(_freeze(_json(event)))
        if self._dispatching:
            return
        self._dispatching = True
        try:
            while self._queue:
                current = self._queue.pop(0)
                for callback in tuple(self._subscribers):
                    notification = _thaw(current)
                    try:
                        callback(notification)
                    except BaseException as exc:
                        # Observer code is the sole BaseException containment boundary.
                        self._delivery_errors.append({"event_sha256": current["event_sha256"], "error_type": type(exc).__name__})
                        if len(self._delivery_errors) > self.journal_limit:
                            del self._delivery_errors[0]
        finally:
            self._dispatching = False

    def _inject_failure(self, stage: str) -> None:
        """Invoke the optional module-level L5 fault injector during the candidate phase.

        Only the candidate phase calls this helper, and every stage runs before
        the contiguous state/auxiliary commit. The injector exists strictly for
        module-level L5 fault injection in tests; it is not a durable WAL or part
        of the commit protocol. When an injector is configured it is called with
        the stage name, and any exception it raises is propagated unchanged —
        never swallowed, and never converted into an auto-generated rejection
        audit. With the default None injector the call is a no-op.
        """
        injector = self._failure_injector
        if injector is not None:
            injector(stage)

    def _check_expected_head(self, command: str, expected: Optional[int]) -> None:
        """Verify the optional expected head before any candidate construction.

        Module-level single-writer head-CAS. ``None`` keeps the legacy no-check
        call path. A non-None value is rejected unless it is strictly an
        ``int >= 0`` (same strict input semantics as every other P1 input).
        A valid value is compared under the command lock with the current
        ``ledger_sequence``; a mismatch raises ``_HeadCASMismatch`` so the
        public wrapper writes exactly one HEAD_CAS_MISMATCH rejection audit
        through the normal commit path (L5 atomicity). This is only
        same-process/same-instance serializable single-writer checking; it is
        not cross-process or cross-restart idempotency and does not implement
        command_id/WAL. Must be called with the command lock held; the
        rejection audit commit never calls this helper.
        """
        if expected is None:
            return
        if type(expected) is not int or expected < 0:
            raise LedgerValidationError("expected_ledger_sequence must be an integer >= 0")
        current = self._state.ledger_sequence
        if current != expected:
            raise _HeadCASMismatch(command, expected, current)

    def _commit(self, event_type: str, entries: Mapping[str, PredictionEntry], entry: Optional[PredictionEntry],
                outcome: Optional[OutcomeFact], disposition: Disposition, effect: StateEffect,
                metadata: Mapping[str, Any], prediction_high_watermark: Optional[int] = None,
                *, command: Optional[str] = None, command_id: Optional[str] = None,
                operation_id: Optional[str] = None, command_fingerprint: Optional[str] = None,
                record_receipt: bool = True, persist: bool = True, dispatch: bool = True,
                expected_event: Optional[Mapping[str, Any]] = None,
                clock_epoch: Optional[int] = None) -> LedgerState:
        if event_type == "recovery.interrupted" and not getattr(self, "_allow_recovery_events", False):
            raise LedgerValidationError("recovery events are load-generated only")
        if (self._durable_wal_path is not None and persist and not self._durable_replay_mode and
                (self._durable_needs_reopen or self._durable_closed or self._durable_wal is None)):
            raise LedgerValidationError(
                "durable WAL is not writable; close() this instance and recover via "
                "PredictionLifecycleLedger.load_checkpoint(...)")
        # Candidate phase: snapshot self's auxiliary fields into locals and build
        # every candidate locally. No self field is written before the commit.
        self._inject_failure("before_candidate")
        current = self._state
        base_overlay = self._journal_base_overlay
        base_projection = self._journal_base_projection
        base_revision = self._journal_base_revision
        base_clock_epoch = self._journal_base_clock_epoch
        base_sequence = self._journal_base_sequence
        base_lifecycle_states = self._journal_base_lifecycle_states
        base_lifecycle_digests = self._journal_base_lifecycle_digests
        next_lifecycle_digests = dict(self._lifecycle_digests)
        next_entries = dict(entries)
        overlay, projection, revision = self._apply(current, effect)
        terminal_high, frontier = self._frontier(next_entries)
        pred_high = max(current.prediction_high_watermark, max((e.prediction_sequence for e in next_entries.values()), default=0))
        if prediction_high_watermark is not None:
            pred_high = _int(prediction_high_watermark, "prediction_high_watermark")
        seq = current.ledger_sequence + 1; hot = [_thaw(e) for e in current.journal]
        start_seq = current.journal_hot_start_sequence if hot else seq
        start_prev = current.journal_hot_start_previous_hash if hot else current.journal_tail_hash
        hot.append(None)
        if len(hot) > self.journal_limit:
            evicted = hot.pop(0)
            base_overlay, base_projection, base_revision, base_clock_epoch, base_sequence, base_lifecycle_states, base_lifecycle_digests = self._advance_journal_base(
                base_overlay, base_projection, base_revision, base_clock_epoch, base_sequence,
                base_lifecycle_states, base_lifecycle_digests, evicted)
            start_seq, start_prev = evicted["ledger_sequence"] + 1, evicted["event_sha256"]
        if self._durable_wal is not None:
            # Durable events must always carry non-empty command/operation ids so
            # the WAL's strict identity validation accepts them; internal events
            # (load-generated recovery entries) derive stable account-scoped ids
            # from deterministic inputs only -- never a wall clock, never
            # randomness -- so a later WAL tail replay rebuilds the exact same id.
            if command_id is None:
                command_id = "p1-cmd-" + _digest({"ledger_id": self.ledger_id,
                                                  "event_type": event_type,
                                                  "entry": None if entry is None else entry.prediction_id,
                                                  "sequence": seq})
            if operation_id is None:
                operation_id = "p1-op-" + _digest({"ledger_id": self.ledger_id,
                                                   "command_id": command_id,
                                                   "sequence": seq})
            if command_fingerprint is None:
                command_fingerprint = _digest({"command": command or "internal",
                                               "event_type": event_type,
                                               "entry": None if entry is None else entry.prediction_id,
                                               "sequence": seq})
        meta = {**_json(metadata), "journal_anchor": {"hot_start_sequence": start_seq, "hot_start_previous_hash": start_prev},
                "journal_gap": None if start_seq == 1 else {"before_sequence": start_seq, "before_sha256": start_prev},
                "command_id": command_id, "operation_id": operation_id,
                "command_fingerprint": command_fingerprint}
        if event_type != "command.rejected" and entry is not None:
            path = meta.get("lifecycle_path")
            if not isinstance(path, list) or len(path) != 2:
                raise LedgerValidationError("lifecycle_path is required for lifecycle commit")
            initial = entry.hashes["initial_fact_sha256"]
            pre_state = "ABSENT" if event_type in {"prediction.issued", "prediction.abstained"} else current.entries[entry.prediction_id].lifecycle_state.value
            pre_digest = (_initial_lifecycle_digest(entry.prediction_id, initial) if pre_state == "ABSENT"
                          else next_lifecycle_digests[entry.prediction_id])
            post_state = path[-1]
            post_digest = _next_lifecycle_digest(pre_digest, event_type, path, initial, post_state)
            meta["lifecycle_commitment"] = {"prediction_id": entry.prediction_id,
                "initial_fact_sha256": initial, "pre_state": pre_state, "post_state": post_state,
                "pre_digest": pre_digest, "post_digest": post_digest}
            next_lifecycle_digests[entry.prediction_id] = post_digest
        fast = self._fast_parts(overlay, projection, revision, seq)
        meta["state_commitment"] = {"pre_overlay_sha256": _digest(current.simulation_model_overlay),
            "pre_projection_sha256": _digest(current.fast_state_projection), "pre_revision": current.revision,
            "post_entry_lifecycle_state_sha256": None if entry is None else _entry_lifecycle_state_digest(
                entry.prediction_id, entry.hashes["initial_fact_sha256"], entry.lifecycle_state.value),
            **self._state_commitment(overlay, projection, revision, fast)}
        self._inject_failure("before_event")
        event = self._event(event_type, seq, current.journal_tail_hash, entry, outcome, disposition, effect, meta,
                            current.clock_epoch if clock_epoch is None else clock_epoch,
                            command_id=command_id, operation_id=operation_id)
        if expected_event is not None:
            # WAL tail replay is a verification-and-apply of the durable fact,
            # never a re-guess: the reconstructed commit must be canonically
            # identical to the durable event before any state is touched.
            if _json(event) != _json(expected_event):
                raise LedgerValidationError(
                    "replayed event does not match the durable WAL event; refusing to apply")
        receipts = current.command_receipts
        if record_receipt and command_id is not None:
            # Build the deterministic public result payload from the same
            # event candidate and committed post-state, then commit the
            # receipt atomically with the event (no chicken-and-egg with the
            # commit-time head).
            result_payload = self._result_payload(event_type, entry, outcome, disposition, effect, fast)
            result_json = None if result_payload is None else _json(result_payload)
            receipt = CommandReceipt(
                command=command or "rejected", command_id=command_id,
                command_fingerprint=command_fingerprint if command_fingerprint is not None else _digest(None),
                operation_id=operation_id if operation_id is not None else _digest(None),
                status="COMMITTED" if event_type != "command.rejected" else "REJECTED",
                ledger_sequence=seq, event_id=event["event_id"], event_sha256=event["event_sha256"],
                result_digest=_digest(result_json), result_payload=result_json,
                reason=None if event_type != "command.rejected" else meta.get("reason"))
            receipts = {**current.command_receipts, command_id: receipt}
        hot[-1] = event
        next_state = LedgerState(entries=next_entries, simulation_model_overlay=overlay, fast_state_projection=projection,
            prediction_high_watermark=pred_high, terminal_high_watermark=terminal_high, contiguous_terminal_frontier=frontier,
            ledger_sequence=seq, state_bus_cursor=seq, clock_epoch=current.clock_epoch, revision=revision,
            journal_hot_start_sequence=start_seq, journal_hot_start_previous_hash=start_prev,
            journal_tail_hash=event["event_sha256"], journal=tuple(hot), command_receipts=receipts)
        # Durable append-before-state: append/fsync completes before the in-memory
        # head moves, so a returned commit is already a durable fact. Any append
        # exception propagates unchanged (never rewritten into a business
        # rejection audit) and marks the instance uncertain because a frame may
        # or may not be durable on disk.
        durable_appended = False
        if self._durable_wal is not None and persist and not self._durable_replay_mode:
            try:
                self._durable_wal.append(event)
                durable_appended = True
            except BaseException:
                self._durable_needs_reopen = True
                raise
        # Contiguous commit section: assignment only, then dispatch. If the L5
        # injector or any assignment raises after the append succeeded, the WAL
        # already holds a complete durable event the in-memory state does not
        # reflect, so the instance must fail closed.
        try:
            self._inject_failure("before_state_commit")
            self._journal_base_overlay = base_overlay
            self._journal_base_projection = base_projection
            self._journal_base_revision = base_revision
            self._journal_base_clock_epoch = base_clock_epoch
            self._journal_base_sequence = base_sequence
            self._journal_base_lifecycle_states = base_lifecycle_states
            self._journal_base_lifecycle_digests = base_lifecycle_digests
            self._lifecycle_digests = next_lifecycle_digests
            self._state = next_state
        except BaseException:
            if durable_appended:
                self._durable_needs_reopen = True
            raise
        if dispatch:
            self._dispatch(event)
        return next_state

    _REPLAY_COMMAND_NAMES = {
        "prediction.issued": "issue_prediction",
        "prediction.abstained": "issue_prediction",
        "outcome.settled": "submit_outcome",
        "prediction.cancelled": "cancel_prediction",
        "prediction.expired": "expire_prediction",
        "recovery.interrupted": "recovery",
    }

    def _commit_replayed_event(self, event: Mapping[str, Any]) -> None:
        """Rebuild one durable WAL tail event through the single commit path.

        Uses exactly the same candidate/apply/commit machinery as a normal
        commit (no second lifecycle state machine and never a ``StateBus``
        input), with ``persist=False``/``dispatch=False`` so replay neither
        appends to the WAL nor touches subscribers, tools, devices, or the
        ActionGate. The event's top-level command/operation ids, fingerprint
        and clock epoch are passed through unchanged, and canonical equality
        with the durable original is enforced inside ``_commit`` before any
        invalidation or state mutation.
        """
        if not isinstance(event, Mapping):
            raise LedgerValidationError("WAL event is invalid")
        payload = event.get("payload")
        if not isinstance(payload, Mapping) or set(payload) != {"entry", "outcome", "disposition", "effect", "metadata"}:
            raise LedgerValidationError("WAL event payload is invalid")
        typ = _text(event.get("event_type"), "WAL event_type")
        entry = None if payload["entry"] is None else PredictionEntry.from_dict(payload["entry"])
        outcome = None if payload["outcome"] is None else OutcomeFact.from_any(payload["outcome"])
        disposition = Disposition.from_dict(payload["disposition"])
        effect = StateEffect.from_dict(payload["effect"])
        metadata = _json(payload["metadata"])
        if typ in {"prediction.issued", "prediction.abstained"}:
            if entry is None:
                raise LedgerValidationError("WAL issue event must carry its entry")
            if entry.prediction_id in self._state.entries:
                raise LedgerValidationError("WAL replay duplicates an already-committed entry")
            next_entries = {**self._state.entries, entry.prediction_id: entry}
        elif typ == "command.rejected":
            # Rejections may carry the failed command's entry/outcome context
            # (``_reject`` passes the located entry and raw fact through) but
            # they never alter the entries commitment.
            next_entries = self._state.entries
        else:
            if entry is None:
                raise LedgerValidationError("WAL lifecycle event must carry its entry")
            current = self._state.entries.get(entry.prediction_id)
            if current is None or current.hashes["initial_fact_sha256"] != entry.hashes["initial_fact_sha256"]:
                raise LedgerValidationError("WAL lifecycle event does not bind an immutable entry fact")
            next_entries = {**self._state.entries, entry.prediction_id: entry}
        command = self._REPLAY_COMMAND_NAMES.get(typ)
        if command is None:
            command = metadata.get("command")
            if not isinstance(command, str) or not command:
                command = "rejected"
        command_id = event.get("command_id")
        operation_id = event.get("operation_id")
        _text(command_id, "WAL command_id")
        _text(operation_id, "WAL operation_id")
        command_fingerprint = metadata.get("command_fingerprint")
        # Mirror the original commit's receipt decision exactly: recovery events
        # never record receipts, and a HEAD_CAS_MISMATCH rejection audit was
        # committed with record_receipt=False so a stale-head retry stays
        # eligible after recovery instead of being blocked by a replay-created
        # receipt. ``head_cas`` in the rejection metadata is the faithful signal.
        record_receipt = (typ != "recovery.interrupted" and command_id is not None
                          and "head_cas" not in metadata)
        self._commit(typ, next_entries, entry, outcome, disposition, effect, metadata,
                     command=command, command_id=command_id, operation_id=operation_id,
                     command_fingerprint=command_fingerprint, record_receipt=record_receipt,
                     persist=False, dispatch=False, expected_event=event,
                     clock_epoch=_int(event.get("clock_epoch"), "WAL clock_epoch"))

    def _validate_trust_anchor_head(self, checkpoint_head: int,
                                    checkpoint_tail_hash: Optional[str]) -> None:
        """Verify the explicit trust anchor actually covers the checkpoint loaded.

        Called by ``load_checkpoint`` for explicit-anchor mode after the v7
        checkpoint passed strict validation and before ``_durable_load_wal``
        replays any WAL tail. An anchored head of 0 is the deterministic genesis
        commitment; an anchored head above 0 must exist in the complete WAL with
        exactly the anchored ``event_sha256``. The checkpoint head must never
        exceed the anchored head -- a checkpoint whose facts were never
        externally anchored is rejected here, which also covers the torn state
        left behind when an anchor update failed right after a checkpoint
        replace -- and when the checkpoint head equals a non-zero anchored head,
        the checkpoint's ``journal_tail_hash`` must equal the anchored hash.
        ``entries``/``journal``/WAL remain the only facts; this only certifies
        the checkpoint boundary against the independent anchor record, it never
        derives missing lifecycle events from the anchor.
        """
        anchor_store = self._durable_trust_anchor
        wal = self._durable_wal
        if anchor_store is None or wal is None:
            return
        genesis = _genesis_commitment(
            ledger_id=self.ledger_id, state_dim=self.state_dim,
            n_actions=self.n_actions, journal_limit=self.journal_limit,
            generation_id=self.generation_id, environment_id=self.environment_id)
        anchor = anchor_store.anchor
        if anchor.genesis_commitment != genesis:
            raise TrustAnchorError(
                "trust anchor genesis commitment does not match ledger "
                f"{self.ledger_id}; anchor provenance cannot be adopted")
        anchored = anchor.latest_anchored_head_sequence
        anchored_hash = anchor.latest_anchored_head_hash
        if anchored == 0:
            if anchored_hash != genesis:
                raise LedgerValidationError(
                    "trust anchor genesis head hash does not match the ledger genesis")
        else:
            records = wal.scan()
            by_seq = {record.sequence: record.event for record in records}
            anchored_event = by_seq.get(anchored)
            if anchored_event is None:
                raise LedgerValidationError(
                    f"trust anchor head sequence {anchored} is not present in the "
                    "complete durable WAL; the anchored checkpoint head cannot be proven")
            if anchored_event["event_sha256"] != anchored_hash:
                raise LedgerValidationError(
                    "trust anchor head hash does not match the durable WAL event at "
                    "that sequence")
        if checkpoint_head > anchored:
            raise LedgerValidationError(
                f"checkpoint head {checkpoint_head} is not covered by the trust "
                f"anchor head {anchored}; the checkpoint is not externally anchored")
        if checkpoint_head == anchored and anchored > 0:
            if checkpoint_tail_hash != anchored_hash:
                raise LedgerValidationError(
                    "checkpoint head matches the trust anchor head but the journal "
                    "tail hash does not; the anchored fact and the checkpoint disagree")

    def _validate_entries_against_wal(self, records: Sequence[Any], *,
                                      checkpoint_head: Optional[int] = None) -> None:
        """Cross-check entry facts against the complete WAL or a checkpoint prefix.

        ``checkpoint_head`` explicitly limits the durable facts a checkpoint
        must already contain before tail replay. With it omitted, the current
        in-memory state must match every committed fact in ``records``. This
        keeps checkpoint-prefix verification separate from post-replay final
        verification, rather than making the distinction depend on call order.
        Rejection audits may carry entry context but never commit lifecycle facts.
        """
        if checkpoint_head is not None:
            checkpoint_head = _int(checkpoint_head, "checkpoint_head")
        last_committed: dict[str, Mapping[str, Any]] = {}
        for record in records:
            if checkpoint_head is not None and record.sequence > checkpoint_head:
                continue
            entry = record.event["payload"]["entry"]
            if entry is None or record.event["event_type"] == "command.rejected":
                continue
            last_committed[entry["prediction_id"]] = entry
        checkpoint_ids = set(self._state.entries)
        missing = sorted(set(last_committed) - checkpoint_ids)
        if missing:
            raise LedgerValidationError(
                "checkpoint is missing prediction entries committed by the durable WAL")
        for prediction_id, entry in self._state.entries.items():
            committed = last_committed.get(prediction_id)
            if committed is None:
                if checkpoint_head is not None:
                    raise LedgerValidationError(
                        f"checkpoint contains prediction {prediction_id} without a committing "
                        "durable WAL fact at or below its head")
                raise LedgerValidationError(
                    f"durable WAL has no committing event for prediction {prediction_id}")
            if _json(committed) != _json(entry.to_dict()):
                raise LedgerValidationError(
                    f"checkpoint entry for prediction {prediction_id} does not match "
                    "the durable WAL committed fact; refusing a re-signed checkpoint")

    def _durable_load_wal(self) -> None:
        """Strictly join the durable WAL to an already-validated checkpoint.

        Called by ``load_checkpoint`` only after the checkpoint itself passed
        strict v7 validation and ``_state``/journal_base/lifecycle digests are
        installed. The WAL must be complete from genesis (this layer performs no
        rotation): every event at or below the checkpoint head must agree with
        the checkpoint's retained journal/commitments and base anchor, and a
        strictly contiguous tail above the head (if any) is replayed through
        ``_commit`` with ``persist=False``/``dispatch=False``. Never appends to
        the WAL and never dispatches notifications.
        """
        wal = self._durable_wal
        if wal is None:
            return
        records = wal.scan()
        state = self._state
        if records and records[-1].sequence < state.ledger_sequence:
            raise LedgerValidationError(
                f"durable WAL last_sequence {records[-1].sequence} is behind the "
                f"checkpoint head {state.ledger_sequence}; the checkpoint cannot be "
                "proven by durable facts")
        wal_by_seq = {record.sequence: record.event for record in records}
        hot_start = state.journal_hot_start_sequence
        for index, retained in enumerate(state.journal):
            sequence = hot_start + index
            wal_event = wal_by_seq.get(sequence)
            if wal_event is None:
                raise LedgerValidationError(
                    f"durable WAL is missing the checkpoint-retained event at "
                    f"sequence {sequence}; the WAL must be complete from genesis")
            if _json(wal_event) != _json(retained):
                raise LedgerValidationError(
                    f"durable WAL event at sequence {sequence} does not match the "
                    "checkpoint journal; the checkpoint is not provable by this WAL")
        if hot_start > 1:
            base_event = wal_by_seq.get(hot_start - 1)
            if base_event is None or base_event["event_sha256"] != state.journal_hot_start_previous_hash:
                raise LedgerValidationError(
                    "durable WAL base hash does not match the checkpoint journal anchor")
        # Before replay, a checkpoint may only claim facts already committed at
        # or below its own head. Tail records are validated separately below.
        self._validate_entries_against_wal(records, checkpoint_head=state.ledger_sequence)
        tail = [record.event for record in records if record.sequence > state.ledger_sequence]
        self._durable_replay_mode = True
        self._allow_recovery_events = True
        try:
            expected_previous = state.journal_tail_hash
            for event in tail:
                if event["previous_event_sha256"] != expected_previous:
                    raise LedgerValidationError(
                        "durable WAL tail does not link to the checkpoint journal tail")
                self._commit_replayed_event(event)
                expected_previous = event["event_sha256"]
        finally:
            self._durable_replay_mode = False
            self._allow_recovery_events = False
        max_epoch = self._state.clock_epoch
        for replay_event in self._state.journal:
            max_epoch = max(max_epoch, _int(replay_event["clock_epoch"], "journal clock_epoch"))
        if max_epoch != self._state.clock_epoch:
            self._state = replace(self._state, clock_epoch=max_epoch)
        if wal.last_sequence != self._state.ledger_sequence:
            raise LedgerValidationError("durable WAL head does not match the replayed ledger head")
        if wal.last_event_sha256 != self._state.journal_tail_hash:
            raise LedgerValidationError("durable WAL tail hash does not match the ledger journal tail")
        # After tail replay, the complete durable WAL is the fact source for
        # every final entry. A TrustAnchorStore remains an additional
        # authentication boundary; it is not required for this fact check.
        self._validate_entries_against_wal(records)

    def _result_payload(self, event_type: str, entry: Optional[PredictionEntry], outcome: Optional[OutcomeFact],
                        disposition: Disposition, effect: StateEffect, fast: FastStateView) -> Optional[dict[str, Any]]:
        """Return the canonical public result payload the command will return.

        Built deterministically from the same event candidate the receipt is
        committed with, so an idempotent replay rebuilds an object whose
        ``to_dict()`` equals the first result exactly, and load-time receipt
        cross-validation can re-derive the same digest from journal replay.
        """
        if event_type in {"prediction.issued", "prediction.abstained"}:
            if entry is None:
                raise LedgerValidationError("issue event requires an entry for its result payload")
            return {"entry": entry.to_dict(), "state": fast.to_dict()}
        if event_type in {"outcome.settled", "prediction.cancelled", "prediction.expired"}:
            if entry is None or outcome is None:
                raise LedgerValidationError("settlement event requires entry and outcome for its result payload")
            return {"entry": entry.to_dict(), "outcome": outcome.to_dict(), "disposition": disposition.to_dict(),
                    "effect": effect.to_dict(), "state": fast.to_dict(), "ledger_sequence": fast.ledger_sequence}
        return None

    def _identity(self, command: str, command_id: Optional[str], operation_id: Optional[str],
                  fingerprint: str) -> _CommandRequest:
        """Resolve one command attempt's deterministic identity.

        An explicit ``command_id``/``operation_id`` must be a non-empty string.
        ``None`` auto-ids are generated deterministically from the account
        identity, the command and the next ledger sequence (strictly unique per
        attempt because every committed attempt advances the head by one event,
        including rejection audits), so default calls always produce a new fact
        and never collapse into one shared command. ``event_id`` is derived only
        inside ``_event``; callers must never pass sequence/head/revision/event
        identifiers here.
        """
        cid = None if command_id is None else _text(command_id, "command_id")
        if cid is None:
            cid = "p1-cmd-" + _digest({"ledger_id": self.ledger_id, "command": command,
                                       "attempt_sequence": self._state.ledger_sequence + 1})
        operation = None if operation_id is None else _text(operation_id, "operation_id")
        if operation is None:
            operation = "p1-op-" + _digest({"command_id": cid,
                                            "attempt_sequence": self._state.ledger_sequence + 1})
        return _CommandRequest(command, cid, operation, fingerprint)

    def _replay_command(self, req: _CommandRequest) -> Optional[Any]:
        """Apply command-receipt idempotency; return None to proceed with the command.

        Called under the command lock before the head-CAS check. A matching
        COMMITTED receipt returns an equivalent detached result and writes
        nothing. A matching REJECTED receipt raises ``_CommandKnownReplay`` with
        the stored stable reason. A ``command_id`` reused with a different
        fingerprint or a different command type commits exactly one
        COMMAND_ID_REUSE_CONFLICT rejection receipt (replacing the prior receipt
        for that key) and raises the stable conflict message; identical
        conflicting replays then hit that rejection receipt and no audit grows.
        """
        receipt = self._state.command_receipts.get(req.command_id)
        if receipt is None:
            return None
        if receipt.command == req.command and receipt.command_fingerprint == req.fingerprint:
            if receipt.status == "COMMITTED":
                return self._restore_command_result(receipt)
            raise _CommandKnownReplay(receipt.reason or f"{req.command} command was rejected")
        message = (f"command_id reuse conflict: {req.command_id} was already used by "
                   f"{receipt.command} with a different command fingerprint")
        self._reject(message, metadata={"command": req.command,
                     "command_conflict": {"prior_command": receipt.command,
                                          "prior_fingerprint": receipt.command_fingerprint,
                                          "reason": "COMMAND_ID_REUSE_CONFLICT"}},
                     command=req.command, command_id=req.command_id, operation_id=req.operation_id,
                     command_fingerprint=req.fingerprint, record_receipt=True)
        raise _CommandKnownReplay(message)

    def _restore_command_result(self, receipt: CommandReceipt) -> Any:
        """Rebuild the exact detached result object the first commit returned."""
        payload = receipt.result_payload
        if not isinstance(payload, Mapping) or not isinstance(payload.get("entry"), Mapping):
            raise LedgerValidationError("committed receipt is missing its result payload")
        entry = PredictionEntry.from_dict(payload["entry"])
        if receipt.command == "issue_prediction":
            state = FastStateView.from_dict(payload["state"])
            return PredictionView(_copy_entry(entry), state)
        if receipt.command in {"submit_outcome", "cancel_prediction", "expire_prediction"}:
            outcome = OutcomeFact.from_any(payload["outcome"])
            disposition = Disposition.from_dict(payload["disposition"])
            effect = StateEffect.from_dict(payload["effect"])
            state = FastStateView.from_dict(payload["state"])
            return SettlementView(entry, outcome, disposition, effect, state,
                                  _int(payload["ledger_sequence"], "receipt result ledger_sequence"))
        raise LedgerValidationError(f"unknown receipt command {receipt.command}")

    def _reject(self, message: str, entry: Optional[PredictionEntry] = None, outcome: Optional[OutcomeFact] = None,
                metadata: Optional[Mapping[str, Any]] = None, *, command: str = "rejected",
                command_id: Optional[str] = None, operation_id: Optional[str] = None,
                command_fingerprint: Optional[str] = None, record_receipt: bool = True) -> None:
        state = None if entry is None else entry.lifecycle_state.value
        data = {"command": command, "reason": message, "from_state": state, "to_state": state,
                **({} if metadata is None else _json(metadata)),
                "command_id": command_id, "operation_id": operation_id,
                "command_fingerprint": command_fingerprint, "lifecycle_path": [state, state]}
        self._commit("command.rejected", self._state.entries, entry, outcome,
                     Disposition("REJECTED", "REJECTED", "REJECTION", message, "audit_only", "REJECTED"),
                     StateEffect("REJECTION_AUDIT"), data,
                     command=command, command_id=command_id, operation_id=operation_id,
                     command_fingerprint=command_fingerprint, record_receipt=record_receipt)

    def issue_prediction(self, observation: Optional[Sequence[float]], action: Optional[int] = None,
                         decision: str = "PREDICT", abstain_reason: Optional[str] = None,
                         missing_conditions: Sequence[str] = (),
                         *, source_scope: str = "simulation",
                         action_id: Optional[str] = None,
                         action_parameters_hash: Optional[str] = None,
                         environment_version: Optional[str] = None,
                         provenance: Optional[Mapping[str, Any]] = None,
                         expected_ledger_sequence: Optional[int] = None,
                         command_id: Optional[str] = None, operation_id: Optional[str] = None) -> PredictionView:
        """Issue PREDICT (possibly without action) or direct-terminal ABSTAIN.

        ``expected_ledger_sequence``, when not None, must be an ``int >= 0``
        equal to the current head at command time (module-level single-writer
        head-CAS; same process/instance only, not command_id/WAL idempotency).
        A stale value writes exactly one HEAD_CAS_MISMATCH rejection audit:
        entries, overlay, FastState projection and the pre-existing hot journal
        stay unchanged, and the rejection audit itself advances the head, so
        retry with the freshly observed ``ledger_state.ledger_sequence``.

        ``command_id`` and the optional ``operation_id`` key command-receipt
        idempotency, checked inside the command lock before the head-CAS check.
        A committed receipt for the same ``command_id`` and the same canonical
        fingerprint returns the original detached result with no new
        entry/event/rejection and no head advance; a reused ``command_id`` with
        different arguments (or a different command type) writes exactly one
        COMMAND_ID_REUSE_CONFLICT rejection receipt and is refused. ``None``
        ids are deterministic per-attempt auto ids, so default calls still
        always produce a new fact.
        """
        with self._lock:
            self._durable_writable()
            command = "issue_prediction"
            req = self._identity(command, command_id, operation_id,
                                 _fp_issue(observation, action, decision, abstain_reason,
                                           missing_conditions, source_scope, action_id,
                                           action_parameters_hash, environment_version, provenance))
            replayed = self._replay_command(req)
            if replayed is not None:
                return replayed
            try:
                self._check_expected_head(command, expected_ledger_sequence)
                return self._issue(observation, action, decision, abstain_reason,
                                    missing_conditions, source_scope, action_id,
                                    action_parameters_hash, environment_version, provenance, req)
            except LedgerValidationError as exc:
                metadata: dict[str, Any] = {"command": command}
                if isinstance(exc, _HeadCASMismatch):
                    metadata["head_cas"] = {"expected_head": exc.expected, "current_head": exc.current,
                                            "reason": "HEAD_CAS_MISMATCH"}
                self._reject(str(exc), metadata=metadata, command=command, command_id=req.command_id,
                             operation_id=req.operation_id, command_fingerprint=req.fingerprint,
                             record_receipt=not isinstance(exc, _HeadCASMismatch)); raise

    def _issue(self, observation: Optional[Sequence[float]], action: Optional[int], decision: str,
               abstain_reason: Optional[str], missing_conditions: Sequence[str],
               source_scope: str, action_id: Optional[str],
               action_parameters_hash: Optional[str], environment_version: Optional[str],
               provenance: Optional[Mapping[str, Any]], req: _CommandRequest) -> PredictionView:
        decision = _text(decision, "decision").upper()
        if decision not in {"PREDICT", "ABSTAIN"}:
            raise LedgerValidationError("decision must be PREDICT or ABSTAIN")
        source_scope = _text(source_scope, "source_scope")
        if source_scope not in {"runtime", "simulation", "audit_only"}:
            raise LedgerValidationError("source_scope is unsupported")
        if source_scope == "runtime":
            if not all(isinstance(value, str) and value for value in
                       (action_id, action_parameters_hash, environment_version)):
                raise LedgerValidationError("runtime prediction requires action binding")
            _sha(action_parameters_hash, "action_parameters_hash", False)
            _text(environment_version, "environment_version")
        elif any(value is not None for value in (action_id, action_parameters_hash, environment_version)):
            raise LedgerValidationError("action binding is runtime-only")
        if isinstance(missing_conditions, (str, bytes, bytearray)):
            raise LedgerValidationError("missing_conditions must be a sequence")
        try:
            conditions = tuple(_text(v, "missing_condition") for v in missing_conditions)
        except TypeError as exc:
            raise LedgerValidationError("missing_conditions must be a sequence") from exc
        obs = None if observation is None else _vec(observation, "observation")
        if obs is not None and len(obs) != self.state_dim:
            raise LedgerValidationError("observation dimension mismatch")
        if decision == "PREDICT":
            if obs is None:
                raise LedgerValidationError("PREDICT requires observation")
            if conditions:
                raise LedgerValidationError("missing conditions require explicit ABSTAIN")
            if abstain_reason is not None:
                raise LedgerValidationError("PREDICT cannot carry abstain_reason")
            if action is None:
                pred = tuple(obs)
            else:
                action = _int(action, "action")
                if action >= self.n_actions:
                    raise LedgerValidationError("action is outside configured range")
                mean = self._overlay(self._state.simulation_model_overlay)[str(action)]["delta_mean"]
                pred = tuple(value + delta for value, delta in zip(obs, mean))
            life, reason = LifecycleState.PENDING, "explicit_issue"
        else:
            if action is not None:
                raise LedgerValidationError("ABSTAIN cannot carry action")
            reason, pred, life = _text(abstain_reason, "abstain_reason"), None, LifecycleState.ABSTAINED
        seq = self._state.prediction_high_watermark + 1
        entry = PredictionEntry(self._id("prediction", seq), self._id("trace", seq), seq, obs, pred, action,
                                self.generation_id, self.environment_id, source_scope, life,
                                {"decision": decision,
                                 **({"action_id": action_id, "action_parameters_hash": action_parameters_hash,
                                     "environment_version": environment_version} if source_scope == "runtime" else {}),
                                 **({"provenance": _json(provenance)} if provenance is not None else {}),
                                 "abstain_reason": None if decision == "PREDICT" else reason,
                                 "missing_conditions": list(conditions)})
        effect = StateEffect("ISSUE_PROJECTION", fast_state_patch={"observation": obs, "prediction": pred,
            "error_field": None, "last_status": life.value, "state_scope": "runtime"}, revision_delta=1)
        disposition = Disposition(decision, life.value, "ISSUE", reason, "runtime", "PENDING" if life is LifecycleState.PENDING else "ABSTAINED")
        state = self._commit("prediction.issued" if life is LifecycleState.PENDING else "prediction.abstained",
                             {**self._state.entries, entry.prediction_id: entry}, entry, None, disposition, effect,
                             {"lifecycle_path": ["PREDICTED", life.value], "decision": decision}, seq,
                             command=req.command, command_id=req.command_id, operation_id=req.operation_id,
                             command_fingerprint=req.fingerprint, record_receipt=True)
        return PredictionView(_copy_entry(entry), self._fast(state))

    def _find(self, prediction_id: Optional[str], trace_id: Optional[str]) -> PredictionEntry:
        pid, tid = _text(prediction_id, "prediction_id", True), _text(trace_id, "trace_id", True)
        if pid is None and tid is None:
            raise LedgerValidationError("prediction_id or trace_id is required")
        by_id = self._state.entries.get(pid) if pid is not None else None
        matches = [e for e in self._state.entries.values() if e.trace_id == tid] if tid is not None else []
        if len(matches) > 1:
            raise LedgerValidationError("trace_id is ambiguous")
        by_trace = matches[0] if matches else None
        if pid is not None and by_id is None:
            raise LedgerValidationError("unknown prediction_id")
        if tid is not None and by_trace is None:
            raise LedgerValidationError("unknown trace_id")
        if by_id is not None and by_trace is not None and by_id.prediction_id != by_trace.prediction_id:
            raise LedgerValidationError("prediction_id and trace_id conflict")
        return by_id if by_id is not None else by_trace  # type: ignore[return-value]

    def _outcome_result(self, entry: PredictionEntry, outcome: OutcomeFact) -> tuple[LifecycleState, Disposition, StateEffect]:
        if entry.lifecycle_state is not LifecycleState.PENDING:
            raise LedgerValidationError(f"prediction is already {entry.lifecycle_state.value}")
        if outcome.values is not None and len(outcome.values) != self.state_dim:
            raise LedgerValidationError("outcome dimension mismatch")
        # STALE is reserved for a future explicit validity-window protocol.
        # Frontier position is not an implicit expiry signal; open outcomes settle normally.
        if outcome.raw_status == "VERIFIED":
            if outcome.source_scope != "runtime" or outcome.sim_only or not isinstance(outcome.evidence, Mapping):
                return LifecycleState.UNKNOWN, Disposition("VERIFIED", "UNKNOWN", "UNSUPPORTED_VERIFICATION", "P1_EXTERNAL_VERIFICATION_UNSUPPORTED", "audit_only", "INELIGIBLE"), StateEffect("AUDIT_STATUS")
            required = {"task_id", "outcome_id", "reason", "action_id", "environment_id",
                        "environment_version", "parameter_hash", "prediction", "action_code",
                        "action_space_ref", "action_parameters", "verifier_id",
                        "verifier_version", "evidence_refs", "verified_status",
                        "body_outcome", "body_outcome_sha256", "evidence_sha256"}
            if set(outcome.evidence) != required or outcome.evidence.get("verified_status") != "VERIFIED":
                return LifecycleState.UNKNOWN, Disposition("VERIFIED", "UNKNOWN", "UNSUPPORTED_VERIFICATION", "RUNTIME_VERIFICATION_EVIDENCE_INCOMPLETE", "audit_only", "INELIGIBLE"), StateEffect("AUDIT_STATUS")
            for key in ("body_outcome_sha256", "evidence_sha256", "parameter_hash"):
                value = outcome.evidence.get(key)
                if not isinstance(value, str) or len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
                    return LifecycleState.UNKNOWN, Disposition("VERIFIED", "UNKNOWN", "UNSUPPORTED_VERIFICATION", "RUNTIME_EVIDENCE_HASH_INVALID", "audit_only", "INELIGIBLE"), StateEffect("AUDIT_STATUS")
            if (not isinstance(outcome.evidence.get("body_outcome"), Mapping)
                    or outcome.evidence.get("body_outcome_sha256") != _digest(outcome.evidence["body_outcome"])):
                return LifecycleState.UNKNOWN, Disposition("VERIFIED", "UNKNOWN", "UNSUPPORTED_VERIFICATION", "RUNTIME_BODY_OUTCOME_HASH_MISMATCH", "audit_only", "INELIGIBLE"), StateEffect("AUDIT_STATUS")
            refs = outcome.evidence.get("evidence_refs")
            if not isinstance(refs, (list, tuple)) or not refs or len(set(refs)) != len(refs) \
                    or any(not isinstance(ref, str) or not ref for ref in refs):
                return LifecycleState.UNKNOWN, Disposition("VERIFIED", "UNKNOWN", "UNSUPPORTED_VERIFICATION", "RUNTIME_EVIDENCE_REFS_INVALID", "audit_only", "INELIGIBLE"), StateEffect("AUDIT_STATUS")
            body = outcome.evidence["body_outcome"]
            verification = body.get("verification_result")
            if (body.get("prediction_id") != entry.prediction_id
                    or body.get("action_id") != outcome.evidence.get("action_id")
                    or body.get("execution_status") != "VERIFIED"
                    or body.get("parameter_hash") != outcome.evidence.get("parameter_hash")
                    or not isinstance(verification, Mapping)
                    or verification.get("status") != "VERIFIED"
                    or verification.get("verifier_id") != outcome.evidence.get("verifier_id")
                    or verification.get("verifier_version") != outcome.evidence.get("verifier_version")
                    or tuple(verification.get("evidence_refs", ())) != tuple(refs)
                    or tuple(body.get("resource_delta", {}).get("observation_values") or ())
                       != (() if outcome.values is None else tuple(outcome.values))):
                return LifecycleState.UNKNOWN, Disposition("VERIFIED", "UNKNOWN", "UNSUPPORTED_VERIFICATION", "RUNTIME_BODY_OUTCOME_BINDING_MISMATCH", "audit_only", "INELIGIBLE"), StateEffect("AUDIT_STATUS")
            if any(not isinstance(outcome.evidence.get(key), str) or not outcome.evidence.get(key)
                   for key in ("verifier_id", "verifier_version", "action_id",
                               "environment_id", "environment_version")):
                return LifecycleState.UNKNOWN, Disposition("VERIFIED", "UNKNOWN", "UNSUPPORTED_VERIFICATION", "RUNTIME_VERIFIER_IDENTITY_INVALID", "audit_only", "INELIGIBLE"), StateEffect("AUDIT_STATUS")
            evidence_unsigned = {key: value for key, value in outcome.evidence.items() if key != "evidence_sha256"}
            if outcome.evidence.get("evidence_sha256") != _digest(evidence_unsigned):
                return LifecycleState.UNKNOWN, Disposition("VERIFIED", "UNKNOWN", "UNSUPPORTED_VERIFICATION", "RUNTIME_EVIDENCE_HASH_MISMATCH", "audit_only", "INELIGIBLE"), StateEffect("AUDIT_STATUS")
            if outcome.evidence.get("action_id") != entry.refs.get("action_id") or outcome.evidence.get("parameter_hash") != entry.refs.get("action_parameters_hash"):
                return LifecycleState.UNKNOWN, Disposition("VERIFIED", "UNKNOWN", "UNSUPPORTED_VERIFICATION", "RUNTIME_ACTION_BINDING_MISMATCH", "audit_only", "INELIGIBLE"), StateEffect("AUDIT_STATUS")
            if outcome.evidence.get("environment_id") != entry.environment_id or outcome.evidence.get("environment_version") != entry.refs.get("environment_version"):
                return LifecycleState.UNKNOWN, Disposition("VERIFIED", "UNKNOWN", "UNSUPPORTED_VERIFICATION", "RUNTIME_ENVIRONMENT_BINDING_MISMATCH", "audit_only", "INELIGIBLE"), StateEffect("AUDIT_STATUS")
            if (tuple(outcome.evidence.get("prediction", ()) or ())
                    != (tuple() if entry.prediction is None else tuple(entry.prediction))
                    or outcome.evidence.get("action_code") != entry.action
                    or outcome.evidence.get("action_space_ref") is None
                    or not isinstance(outcome.evidence.get("action_parameters"), Mapping)):
                return LifecycleState.UNKNOWN, Disposition("VERIFIED", "UNKNOWN", "UNSUPPORTED_VERIFICATION", "RUNTIME_ACTION_CONTRACT_INVALID", "audit_only", "INELIGIBLE"), StateEffect("AUDIT_STATUS")
            if self._runtime_verifier is None or not self._runtime_verifier(entry.to_dict(), dict(outcome.evidence)):
                return LifecycleState.UNKNOWN, Disposition("VERIFIED", "UNKNOWN", "UNSUPPORTED_VERIFICATION", "RUNTIME_VERIFIER_ATTESTATION_REJECTED", "audit_only", "INELIGIBLE"), StateEffect("AUDIT_STATUS")
            return LifecycleState.RUNTIME_VERIFIED, Disposition("VERIFIED", "RUNTIME_VERIFIED", "RUNTIME_VERIFICATION", "RUNTIME_VERIFIER_ACCEPTED", "runtime", "ELIGIBLE"), StateEffect("AUDIT_STATUS")
        outcome_values = outcome.values
        simulation = (outcome.source_scope == "simulation" and outcome.sim_only and
                      outcome.raw_status == "INCONCLUSIVE" and outcome_values is not None)
        if simulation:
            if entry.action is None:
                return LifecycleState.SETTLED_SIM, Disposition("INCONCLUSIVE", "SETTLED_SIM", "SIMULATION", "SIMULATION_NO_ACTION", "sim_only", "INELIGIBLE"), StateEffect("AUDIT_STATUS")
            if outcome_values is None or entry.observation is None or entry.prediction is None:
                raise LedgerValidationError("simulation settlement requires observation and prediction")
            error = tuple(a - p for a, p in zip(outcome_values, entry.prediction))
            delta = tuple(a - o for a, o in zip(outcome_values, entry.observation))
            return LifecycleState.SETTLED_SIM, Disposition("INCONCLUSIVE", "SETTLED_SIM", "SIMULATION", "SIMULATION_INCONCLUSIVE", "sim_only", "ELIGIBLE"), StateEffect(
                "SIMULATION_OVERLAY_UPDATE", "residual", sum(abs(v) for v in error), "simulation", entry.action, delta,
                {"observation": outcome_values, "prediction": entry.prediction, "error_field": "residual",
                 "last_status": "SETTLED_SIM", "state_scope": "sim_only"}, 1)
        life = LifecycleState.INCONCLUSIVE if outcome.raw_status == "INCONCLUSIVE" else LifecycleState(outcome.raw_status)
        reason = "NON_SIMULATION_INCONCLUSIVE" if life is LifecycleState.INCONCLUSIVE else outcome.raw_status
        return life, Disposition(outcome.raw_status, life.value, "AUDIT", reason, "audit_only", "INELIGIBLE"), StateEffect("AUDIT_STATUS")

    def submit_outcome(self, outcome: OutcomeFact | Mapping[str, Any] | Any,
                       prediction_id: Optional[str] = None, trace_id: Optional[str] = None,
                       *, expected_ledger_sequence: Optional[int] = None,
                       command_id: Optional[str] = None, operation_id: Optional[str] = None) -> SettlementView:
        """Submit an explicitly prediction-id or trace-id-bound outcome; sequences never bind.

        ``expected_ledger_sequence``, when not None, must be an ``int >= 0``
        equal to the current head at command time (module-level single-writer
        head-CAS; same process/instance only, not command_id/WAL idempotency).
        A stale value writes exactly one HEAD_CAS_MISMATCH rejection audit:
        entries, overlay, FastState projection and the pre-existing hot journal
        stay unchanged, and the rejection audit itself advances the head, so
        retry with the freshly observed ``ledger_state.ledger_sequence``.

        ``command_id`` and the optional ``operation_id`` key command-receipt
        idempotency, checked inside the command lock before the head-CAS check.
        A committed receipt for the same ``command_id`` and the same canonical
        fingerprint returns the original detached SettlementView; a reused
        ``command_id`` with different arguments (or a different command type)
        writes exactly one COMMAND_ID_REUSE_CONFLICT rejection receipt and is
        refused. ``None`` ids are deterministic per-attempt auto ids.
        """
        with self._lock:
            self._durable_writable()
            command = "submit_outcome"
            req = self._identity(command, command_id, operation_id,
                                 _fp_submit(outcome, prediction_id, trace_id))
            replayed = self._replay_command(req)
            if replayed is not None:
                return replayed
            entry: Optional[PredictionEntry] = None; fact: Optional[OutcomeFact] = None
            try:
                self._check_expected_head(command, expected_ledger_sequence)
                if isinstance(outcome, int) and not isinstance(outcome, bool):
                    raise LedgerValidationError("integer prediction sequence cannot be a binding key")
                fact = OutcomeFact.from_any(outcome)
                pid, tid = _text(prediction_id, "prediction_id", True), _text(trace_id, "trace_id", True)
                if fact.prediction_id is not None and pid is not None and fact.prediction_id != pid:
                    raise LedgerValidationError("mapping prediction_id conflicts with argument")
                if fact.trace_id is not None and tid is not None and fact.trace_id != tid:
                    raise LedgerValidationError("mapping trace_id conflicts with argument")
                entry = self._find(pid or fact.prediction_id, tid or fact.trace_id)
                bound = OutcomeFact(fact.raw_status, fact.values, entry.prediction_id, entry.trace_id, fact.source_scope, fact.sim_only, fact.evidence)
                if entry.lifecycle_state is not LifecycleState.PENDING:
                    raise LedgerValidationError(f"prediction is already {entry.lifecycle_state.value}")
                life, disposition, effect = self._outcome_result(entry, bound)
                final = _with_state(entry, life)
                state = self._commit("outcome.settled",
                    {**self._state.entries, entry.prediction_id: final}, final, bound, disposition, effect,
                    {"lifecycle_path": ["PENDING", life.value], "binding": {"prediction_id": entry.prediction_id, "trace_id": entry.trace_id}},
                    command=command, command_id=req.command_id, operation_id=req.operation_id,
                    command_fingerprint=req.fingerprint, record_receipt=True)
                return SettlementView(_copy_entry(final), bound, disposition, effect, self._fast(state), state.ledger_sequence)
            except LedgerValidationError as exc:
                metadata: dict[str, Any] = {"command": command}
                if isinstance(exc, _HeadCASMismatch):
                    metadata["head_cas"] = {"expected_head": exc.expected, "current_head": exc.current,
                                            "reason": "HEAD_CAS_MISMATCH"}
                self._reject(str(exc), entry, fact, metadata, command=command, command_id=req.command_id,
                             operation_id=req.operation_id, command_fingerprint=req.fingerprint,
                             record_receipt=not isinstance(exc, _HeadCASMismatch)); raise

    def _terminal(self, prediction_id: Optional[str], trace_id: Optional[str], reason: str,
                  command: str, status: str, expected_ledger_sequence: Optional[int], req: _CommandRequest) -> SettlementView:
        entry: Optional[PredictionEntry] = None
        try:
            self._check_expected_head(command, expected_ledger_sequence)
            reason = _text(reason, "reason")
            entry = self._find(prediction_id, trace_id)
            if entry.lifecycle_state is not LifecycleState.PENDING:
                raise LedgerValidationError(f"prediction is already {entry.lifecycle_state.value}")
            outcome = OutcomeFact(status, prediction_id=entry.prediction_id, trace_id=entry.trace_id,
                                  source_scope="runtime", evidence={"reason": reason})
            life = LifecycleState(status); disposition = Disposition(status, status, "EXPLICIT_TERMINAL", reason, "audit_only", "INELIGIBLE")
            final = _with_state(entry, life); effect = StateEffect("EXPLICIT_TERMINAL")
            state = self._commit("prediction.cancelled" if status == "CANCELLED" else "prediction.expired",
                {**self._state.entries, entry.prediction_id: final}, final, outcome, disposition, effect,
                {"lifecycle_path": ["PENDING", status], "reason": reason},
                command=command, command_id=req.command_id, operation_id=req.operation_id,
                command_fingerprint=req.fingerprint, record_receipt=True)
            return SettlementView(_copy_entry(final), outcome, disposition, effect, self._fast(state), state.ledger_sequence)
        except LedgerValidationError as exc:
            if isinstance(exc, _HeadCASMismatch):
                metadata: dict[str, Any] = {"command": command,
                    "head_cas": {"expected_head": exc.expected, "current_head": exc.current,
                                 "reason": "HEAD_CAS_MISMATCH"}}
            else:
                metadata = {"command": status}
            self._reject(str(exc), entry, metadata=metadata, command=command, command_id=req.command_id,
                         operation_id=req.operation_id, command_fingerprint=req.fingerprint,
                         record_receipt=not isinstance(exc, _HeadCASMismatch)); raise

    def cancel_prediction(self, prediction_id: Optional[str] = None, trace_id: Optional[str] = None,
                          reason: str = "user_cancelled", *, expected_ledger_sequence: Optional[int] = None,
                          command_id: Optional[str] = None, operation_id: Optional[str] = None) -> SettlementView:
        """Cancel one pending prediction by explicit id or trace id.

        ``expected_ledger_sequence``, when not None, must be an ``int >= 0``
        equal to the current head (module-level single-writer head-CAS; same
        process/instance only). A stale value writes exactly one
        HEAD_CAS_MISMATCH rejection audit and the rejection advances the head;
        retry with the freshly observed ``ledger_state.ledger_sequence``.

        ``command_id`` and the optional ``operation_id`` key command-receipt
        idempotency, checked inside the command lock before the head-CAS check:
        a committed receipt for the same ``command_id`` and fingerprint returns
        the original detached SettlementView; a reused ``command_id`` with
        different arguments writes a COMMAND_ID_REUSE_CONFLICT rejection receipt
        and is refused.
        """
        with self._lock:
            self._durable_writable()
            command = "cancel_prediction"
            req = self._identity(command, command_id, operation_id,
                                 _fp_terminal(command, prediction_id, trace_id, reason))
            replayed = self._replay_command(req)
            if replayed is not None:
                return replayed
            return self._terminal(prediction_id, trace_id, reason, command, "CANCELLED", expected_ledger_sequence, req)

    def expire_prediction(self, prediction_id: Optional[str] = None, trace_id: Optional[str] = None,
                          reason: str = "expired", *, expected_ledger_sequence: Optional[int] = None,
                          command_id: Optional[str] = None, operation_id: Optional[str] = None) -> SettlementView:
        """Expire one pending prediction by explicit id or trace id.

        ``expected_ledger_sequence``, when not None, must be an ``int >= 0``
        equal to the current head (module-level single-writer head-CAS; same
        process/instance only). A stale value writes exactly one
        HEAD_CAS_MISMATCH rejection audit and the rejection advances the head;
        retry with the freshly observed ``ledger_state.ledger_sequence``.

        ``command_id`` and the optional ``operation_id`` key command-receipt
        idempotency, checked inside the command lock before the head-CAS check:
        a committed receipt for the same ``command_id`` and fingerprint returns
        the original detached SettlementView; a reused ``command_id`` with
        different arguments writes a COMMAND_ID_REUSE_CONFLICT rejection receipt
        and is refused.
        """
        with self._lock:
            self._durable_writable()
            command = "expire_prediction"
            req = self._identity(command, command_id, operation_id,
                                 _fp_terminal(command, prediction_id, trace_id, reason))
            replayed = self._replay_command(req)
            if replayed is not None:
                return replayed
            return self._terminal(prediction_id, trace_id, reason, command, "EXPIRED", expected_ledger_sequence, req)

    def _views_metadata(self, state: Optional[LedgerState] = None) -> dict[str, Any]:
        """Return the derived views digest bound to the committed ledger head.

        Every field is recomputed from the committed ``LedgerState`` (entries,
        derived terminal/pending sets, FastState, head and journal tail), so
        it can never be a second source of truth: it must agree with a rebuild
        from the ledger and the bounded journal.
        """
        state = self._state if state is None else state
        ordered = sorted(state.entries.values(), key=lambda e: e.prediction_sequence)
        terminal = [e for e in ordered if e.lifecycle_state.value in _TERMINAL]
        fast = self._fast(state).to_dict()
        return {"entries_sha256": _digest([e.to_dict() for e in ordered]),
                "pending_ids": [e.prediction_id for e in ordered if e.lifecycle_state is LifecycleState.PENDING],
                "terminal_ids": [e.prediction_id for e in terminal], "terminal_sequences": [e.prediction_sequence for e in terminal],
                "fast_state_sha256": _digest(fast), "ledger_sequence": state.ledger_sequence,
                "journal_tail_hash": state.journal_tail_hash}

    def rebuild_views(self) -> Mapping[str, Any]:
        """Return a detached derived-view summary rebuilt from the committed ledger.

        Public L9 rebuild-evidence entry: the FastState view and views digest
        are re-derived from ``entries`` + the bounded hot journal + the
        ``journal_base`` replay anchor using exactly the same validation path
        as ``load_checkpoint`` (``_checkpoint_journal_base`` +
        ``_validate_journal`` + ``_validate_checkpoint_replay``), never from
        a claimed snapshot. As with ``load_checkpoint`` the base anchor is
        strictly checked — including every truncated entry's lifecycle
        state/digest anchor and the deterministic PENDING digest — but the
        implementation does not reproduce a second state machine. The method
        is read-only: it does not mutate ``self._state`` or any auxiliary
        summary, does not dispatch notifications, and deterministically
        returns a deep-frozen, JSON-compatible mapping whose
        ``ledger_sequence`` field equals ``ledger_state.ledger_sequence``.
        Rebuild stays O(entries log entries + journal_limit):
        ``_views_metadata`` sorts ``entries`` before summarizing, the hot
        journal pass is bounded by ``journal_limit``, and the final replay
        equality pass is linear in ``entries``.
        """
        with self._lock:
            state = self._state
            base = self._checkpoint_journal_base(self._journal_base_dict(), state, state.entries)
            journal = self._validate_journal(_thaw(state.journal), state, state.entries)
            self._validate_checkpoint_replay(journal, state, state.entries, base)
            return _freeze({"ledger_sequence": state.ledger_sequence, "revision": state.revision,
                            "fast_state": self._fast(state).to_dict(),
                            "views_metadata": self._views_metadata(state)})

    def save_checkpoint(self, path: str | Path) -> None:
        """Atomically save UTF-8 JSON with flush, fsync, and os.replace.

        In durable mode write commands are ``_durable_writable``-guarded, the
        WAL is flushed/fsynced first, and its head must equal the in-memory
        ledger head: a checkpoint that owed the in-memory state to an
        already-durable append can never pass the WAL head. In explicit
        trust-anchor mode the durable checkpoint file pass (temp write + flush +
        fsync + ``os.replace``) completes first, and only then is the
        ``TrustAnchorStore`` advanced one-way to the checkpoint's head and
        journal tail hash (the deterministic genesis commitment when the head is
        0). The anchor is therefore never advanced by ordinary commands,
        rejections, ``rebuild_views`` or WAL tail replay -- only this explicit
        save boundary advances it. An anchor update failure after the checkpoint
        replace raises ``TrustAnchorError`` and is never reported as success;
        the resulting unanchored checkpoint is rejected on the next load as not
        externally anchored rather than silently accepted. The WAL is never
        deleted or truncated. Without an explicit anchor path the anchor
        behavior is exactly unchanged, and no anchor file is ever created here.
        """
        with self._lock:
            if self._durable_wal_path is not None:
                self._durable_writable()
                wal = self._durable_wal
                if wal is None:
                    raise LedgerValidationError("durable WAL is not open")
                wal.flush_fsync()
                if wal.last_sequence != self._state.ledger_sequence:
                    raise LedgerValidationError(
                        "cannot save checkpoint: the durable WAL head "
                        f"({wal.last_sequence}) does not match the "
                        f"in-memory ledger head ({self._state.ledger_sequence}); "
                        "the checkpoint would not be provable by durable facts")
            target = Path(path); target.parent.mkdir(parents=True, exist_ok=True); state = self._state
            payload = {"schema": SCHEMA_VERSION, "protocol": PROTOCOL_VERSION,
                "config": {"state_dim": self.state_dim, "n_actions": self.n_actions, "journal_limit": self.journal_limit,
                           "generation_id": self.generation_id, "environment_id": self.environment_id,
                           "ledger_id": self.ledger_id},
                "ledger_state": state.metadata_dict(),
                "entries": [e.to_dict() for e in sorted(state.entries.values(), key=lambda e: e.prediction_sequence)],
                "journal_hot": _thaw(state.journal), "model_overlay": _json(state.simulation_model_overlay),
                "journal_base": self._journal_base_dict(),
                "fast_state": self._fast(state).to_dict(), "views_metadata": self._views_metadata(state)}
            payload["snapshot_sha256"] = _digest(payload)
            fd, temp = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent), text=True)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as stream:
                    json.dump(payload, stream, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
                    stream.flush(); os.fsync(stream.fileno())
                os.replace(temp, target)
                if not fsync_directory(target):
                    raise WALIOError("checkpoint directory fsync failed")
            except OSError:
                try:
                    os.unlink(temp)
                except FileNotFoundError:
                    pass
                raise
            if self._durable_trust_anchor is not None:
                # Advance the independent anchor one-way only after the durable
                # checkpoint file pass (flush + fsync + replace) and the WAL
                # flush+fsync both completed. On anchor failure the checkpoint
                # has already been replaced, so the TrustAnchorError propagates
                # (never faked as success) and the next load rejects the
                # checkpoint as not externally anchored.
                genesis = _genesis_commitment(
                    ledger_id=self.ledger_id, state_dim=self.state_dim,
                    n_actions=self.n_actions, journal_limit=self.journal_limit,
                    generation_id=self.generation_id, environment_id=self.environment_id)
                head_hash = (genesis if state.ledger_sequence == 0 else
                             _sha(state.journal_tail_hash, "journal_tail_hash", False))
                try:
                    self._durable_trust_anchor.update(head_sequence=state.ledger_sequence,
                                                      head_hash=head_hash)
                except TrustAnchorError:
                    self._durable_needs_reopen = True
                    raise

    def _validate_journal(self, journal: Any, state: LedgerState, entries: Mapping[str, PredictionEntry]) -> list[dict[str, Any]]:
        if not isinstance(journal, list) or len(journal) > self.journal_limit:
            raise LedgerValidationError("journal_hot must be a bounded list")
        if not journal:
            if state.ledger_sequence or state.journal_tail_hash is not None:
                raise LedgerValidationError("non-empty ledger requires retained journal")
            return []
        copied = [_json(event) for event in journal]; expected = state.journal_hot_start_sequence; previous = state.journal_hot_start_previous_hash
        required = {"schema", "protocol", "producer", "event_type", "ledger_sequence", "clock_epoch",
                    "previous_event_sha256", "payload", "payload_sha256", "event_sha256",
                    "ledger_id", "event_id", "command_id", "operation_id"}
        replay: dict[str, str] = {}
        seen_event_ids: set[str] = set()
        for event in copied:
            if not isinstance(event, Mapping) or set(event) != required:
                raise LedgerValidationError("journal event fields are invalid")
            if event["schema"] != SCHEMA_VERSION or event["protocol"] != PROTOCOL_VERSION or event["producer"] != PRODUCER:
                raise LedgerValidationError("journal protocol metadata is invalid")
            if event["ledger_id"] != self.ledger_id:
                raise LedgerValidationError("journal ledger identity is invalid")
            event_id = _text(event["event_id"], "journal event_id")
            if event_id in seen_event_ids:
                raise LedgerValidationError("journal event_id is reused")
            seen_event_ids.add(event_id)
            command_id = event["command_id"]
            operation_id = event["operation_id"]
            if command_id is not None:
                _text(command_id, "journal command_id")
            if operation_id is not None:
                _text(operation_id, "journal operation_id")
            if _int(event["ledger_sequence"], "journal ledger_sequence", 1) != expected:
                raise LedgerValidationError("journal sequences are not contiguous")
            if _int(event["clock_epoch"], "journal clock_epoch") > state.clock_epoch or event["previous_event_sha256"] != previous:
                raise LedgerValidationError("journal clock or previous hash is invalid")
            payload = event["payload"]
            if not isinstance(payload, Mapping) or set(payload) != {"entry", "outcome", "disposition", "effect", "metadata"}:
                raise LedgerValidationError("journal payload fields are invalid")
            if event["payload_sha256"] != _digest(payload):
                raise LedgerValidationError("journal payload hash mismatch")
            unsigned = dict(event); supplied = unsigned.pop("event_sha256")
            if _sha(supplied, "event_sha256", False) != _digest(unsigned):
                raise LedgerValidationError("journal event hash mismatch")
            metadata = payload["metadata"]
            if not isinstance(metadata, Mapping) or not isinstance(metadata.get("journal_anchor"), Mapping):
                raise LedgerValidationError("journal anchor metadata is invalid")
            if metadata.get("command_id") != command_id or metadata.get("operation_id") != operation_id:
                raise LedgerValidationError("journal command identity metadata is invalid")
            if command_id is not None:
                _sha(metadata.get("command_fingerprint"), "journal command fingerprint", False)
            elif metadata.get("command_fingerprint") is not None:
                raise LedgerValidationError("journal command identity metadata is invalid")
            anchor = metadata["journal_anchor"]
            if set(anchor) != {"hot_start_sequence", "hot_start_previous_hash"}:
                raise LedgerValidationError("journal anchor fields are invalid")
            anchor_seq = _int(anchor["hot_start_sequence"], "journal anchor sequence", 1)
            anchor_hash = _sha(anchor["hot_start_previous_hash"], "journal anchor hash", optional=anchor_seq == 1)
            if anchor_seq == 1 and anchor_hash is not None:
                raise LedgerValidationError("first journal anchor cannot have a predecessor hash")
            expected_gap = None if anchor_seq == 1 else {"before_sequence": anchor_seq, "before_sha256": anchor_hash}
            if metadata.get("journal_gap") != expected_gap or anchor_seq > event["ledger_sequence"]:
                raise LedgerValidationError("journal gap metadata is invalid")
            if event["ledger_sequence"] == state.ledger_sequence and anchor != {"hot_start_sequence": state.journal_hot_start_sequence, "hot_start_previous_hash": state.journal_hot_start_previous_hash}:
                raise LedgerValidationError("journal tail anchor does not match state")
            disposition, effect = Disposition.from_dict(payload["disposition"]), StateEffect.from_dict(payload["effect"])
            entry = None if payload["entry"] is None else PredictionEntry.from_dict(payload["entry"])
            outcome = None if payload["outcome"] is None else OutcomeFact.from_any(payload["outcome"])
            if entry is not None:
                current = entries.get(entry.prediction_id)
                if current is None or current.hashes["initial_fact_sha256"] != entry.hashes["initial_fact_sha256"]:
                    raise LedgerValidationError("journal entry does not link to immutable fact")
                if outcome is not None and ((outcome.prediction_id is not None and outcome.prediction_id != entry.prediction_id) or (outcome.trace_id is not None and outcome.trace_id != entry.trace_id)):
                    raise LedgerValidationError("journal outcome binding mismatch")
            elif event["event_type"] != "command.rejected":
                raise LedgerValidationError("lifecycle event must link an entry")
            path = metadata.get("lifecycle_path")
            if not isinstance(path, list) or len(path) != 2 or any(v is not None and not isinstance(v, str) for v in path):
                raise LedgerValidationError("journal lifecycle_path is invalid")
            typ = event["event_type"]
            if typ in {"prediction.issued", "prediction.abstained"}:
                end = "PENDING" if typ == "prediction.issued" else "ABSTAINED"
                if (entry is None or outcome is not None or path != ["PREDICTED", end] or
                        entry.lifecycle_state.value != end or disposition.kind != "ISSUE" or
                        disposition.effective_status != end or disposition.state_scope != "runtime" or
                        effect.effect_kind != "ISSUE_PROJECTION"):
                    raise LedgerValidationError("invalid issue lifecycle transition")
                patch = effect.fast_state_patch
                patch_obs = _vec(patch.get("observation"), "journal observation", True)
                patch_pred = _vec(patch.get("prediction"), "journal prediction", True)
                if (patch_obs != entry.observation or patch_pred != entry.prediction or
                        patch.get("error_field") is not None or patch.get("last_status") != end or
                        patch.get("state_scope") != "runtime" or effect.revision_delta != 1):
                    raise LedgerValidationError("issue projection does not match entry")
            elif typ in {"outcome.settled", "outcome.stale"}:
                if (entry is None or outcome is None or outcome.prediction_id != entry.prediction_id or
                        outcome.trace_id != entry.trace_id or path[0] != "PENDING" or
                        path[-1] not in _TERMINAL or entry.lifecycle_state.value != path[-1] or
                        disposition.effective_status != path[-1]):
                    raise LedgerValidationError("invalid outcome lifecycle transition")
                if typ == "outcome.stale" and (path[-1] != "STALE" or disposition.kind != "LATE_RESULT" or effect.effect_kind != "STALE_AUDIT"):
                    raise LedgerValidationError("invalid late-result semantics")
                if typ == "outcome.settled" and path[-1] == "STALE":
                    raise LedgerValidationError("stale result must use outcome.stale")
                if typ == "outcome.stale":
                    if effect.model_scope != "none":
                        raise LedgerValidationError("stale outcome cannot update a model")
                elif outcome.raw_status == "VERIFIED":
                    expected_life, expected_disposition, expected_effect = self._outcome_result(
                        _with_state(entry, LifecycleState.PENDING), outcome)
                    if (entry.lifecycle_state is not expected_life
                            or disposition != expected_disposition
                            or effect != expected_effect):
                        raise LedgerValidationError("VERIFIED outcome mapping is invalid")
                elif effect.model_scope == "simulation":
                    if not (outcome.raw_status == "INCONCLUSIVE" and outcome.source_scope == "simulation" and
                            outcome.sim_only and outcome.values is not None and entry.action is not None):
                        raise LedgerValidationError("simulation effect has invalid outcome basis")
                    error = tuple(a - p for a, p in zip(outcome.values, entry.prediction or ()))
                    delta = tuple(a - o for a, o in zip(outcome.values, entry.observation or ()))
                    if (effect.error_field != "residual" or effect.overlay_delta != delta or
                            effect.residual_metric != sum(abs(v) for v in error) or
                            disposition.kind != "SIMULATION" or disposition.state_scope != "sim_only"):
                        raise LedgerValidationError("simulation effect values do not recalculate")
                elif (outcome.raw_status in {"FAILED", "UNKNOWN", "INCONCLUSIVE"} and
                      disposition.kind == "AUDIT" and disposition.raw_status == outcome.raw_status and
                      effect.effect_kind == "AUDIT_STATUS" and effect.model_scope == "none" and
                      disposition.effective_status == path[-1]):
                    pass
                elif effect.effect_kind != "AUDIT_STATUS":
                    raise LedgerValidationError("outcome effect is invalid")
            elif typ in {"prediction.cancelled", "prediction.expired"}:
                end = "CANCELLED" if typ.endswith("cancelled") else "EXPIRED"
                if (entry is None or outcome is None or outcome.prediction_id != entry.prediction_id or
                        outcome.trace_id != entry.trace_id or path != ["PENDING", end] or
                        entry.lifecycle_state.value != end or disposition.kind != "EXPLICIT_TERMINAL" or
                        effect.effect_kind != "EXPLICIT_TERMINAL"):
                    raise LedgerValidationError("invalid explicit terminal transition")
            elif typ == "recovery.interrupted":
                if entry is None or outcome is not None or path != ["PENDING", "INCONCLUSIVE"] or entry.lifecycle_state is not LifecycleState.INCONCLUSIVE or disposition.kind != "RECOVERY_INTERRUPTED" or effect.effect_kind != "RECOVERY_INTERRUPTED":
                    raise LedgerValidationError("invalid recovery transition")
                if effect.fast_state_patch.get("last_status") != "INCONCLUSIVE" or effect.fast_state_patch.get("state_scope") != "audit_only":
                    raise LedgerValidationError("recovery must synchronize FastState")
            elif typ == "command.rejected":
                if disposition.kind != "REJECTION" or effect.effect_kind != "REJECTION_AUDIT" or path[0] != path[1] or metadata.get("from_state") != metadata.get("to_state"):
                    raise LedgerValidationError("invalid rejection audit")
            else:
                raise LedgerValidationError("unknown lifecycle event")
            if entry is not None and typ != "command.rejected":
                if entry.prediction_id in replay and replay[entry.prediction_id] != path[0]:
                    raise LedgerValidationError("journal lifecycle path is discontinuous")
                replay[entry.prediction_id] = path[-1]
            previous, expected = supplied, expected + 1
        if copied[-1]["ledger_sequence"] != state.ledger_sequence or previous != state.journal_tail_hash or state.journal_hot_start_sequence + len(copied) - 1 != state.ledger_sequence:
            raise LedgerValidationError("journal tail or hot window does not match state")
        for prediction_id, last_state in replay.items():
            if entries[prediction_id].lifecycle_state.value != last_state:
                raise LedgerValidationError("journal final lifecycle does not match entry")
        return copied

    def _validate_checkpoint_replay(self, journal: Sequence[Mapping[str, Any]], state: LedgerState,
                                    entries: Mapping[str, PredictionEntry], base: Mapping[str, Any]) -> tuple[dict[str, str], dict[str, str]]:
        """Replay retained effects from the explicit anchor and cross-check the snapshot."""
        overlay, projection, revision = (self._overlay(base["overlay"]),
                                         _json(base["projection"]), base["revision"])
        lifecycle_states = dict(base["lifecycle_states"])
        lifecycle_digests = dict(base["lifecycle_digests"])
        previous_epoch = base["clock_epoch"]
        expected_result_digests: dict[int, str] = {}
        commitment_keys = {"pre_overlay_sha256", "pre_projection_sha256", "pre_revision",
                           "post_overlay_sha256", "post_projection_sha256", "post_revision",
                           "post_fast_state_sha256", "post_entry_lifecycle_state_sha256"}
        lifecycle_keys = {"prediction_id", "initial_fact_sha256", "pre_state", "post_state",
                          "pre_digest", "post_digest"}
        for event in journal:
            epoch = _int(event["clock_epoch"], "journal clock_epoch")
            if epoch < previous_epoch:
                raise LedgerValidationError("journal clock epoch regresses from replay anchor")
            metadata = event["payload"]["metadata"]
            commitment = metadata.get("state_commitment")
            if not isinstance(commitment, Mapping) or set(commitment) != commitment_keys:
                raise LedgerValidationError("journal state commitment fields are invalid")
            for name in ("pre_overlay_sha256", "pre_projection_sha256", "post_overlay_sha256",
                         "post_projection_sha256", "post_fast_state_sha256"):
                _sha(commitment[name], f"state commitment {name}", False)
            if (_int(commitment["pre_revision"], "state commitment pre_revision") != revision or
                    commitment["pre_overlay_sha256"] != _digest(overlay) or
                    commitment["pre_projection_sha256"] != _digest(projection)):
                raise LedgerValidationError("journal state commitment pre-state is invalid")
            entry = None if event["payload"]["entry"] is None else PredictionEntry.from_dict(event["payload"]["entry"])
            expected_entry_digest = None if entry is None else _entry_lifecycle_state_digest(
                entry.prediction_id, entry.hashes["initial_fact_sha256"], entry.lifecycle_state.value)
            if commitment["post_entry_lifecycle_state_sha256"] != expected_entry_digest:
                raise LedgerValidationError("journal entry lifecycle state commitment is invalid")
            effect = StateEffect.from_dict(event["payload"]["effect"])
            overlay, projection, revision = self._apply_parts(overlay, projection, revision, effect)
            fast = self._fast_parts(overlay, projection, revision, event["ledger_sequence"])
            if (_int(commitment["post_revision"], "state commitment post_revision") != revision or
                    commitment["post_overlay_sha256"] != _digest(overlay) or
                    commitment["post_projection_sha256"] != _digest(projection) or
                    commitment["post_fast_state_sha256"] != _digest(fast.to_dict())):
                raise LedgerValidationError("journal state commitment post-state is invalid")
            typ, path = event["event_type"], metadata["lifecycle_path"]
            lifecycle = metadata.get("lifecycle_commitment")
            if typ not in {"command.rejected", "recovery.interrupted"}:
                # Recompute the deterministic public result payload the command
                # returned (from the same event candidate + replayed fast state)
                # so COMMITTED receipts can be cross-validated against facts.
                parsed_disposition = Disposition.from_dict(event["payload"]["disposition"])
                parsed_outcome = None if event["payload"]["outcome"] is None else OutcomeFact.from_any(event["payload"]["outcome"])
                expected_result_digests[event["ledger_sequence"]] = _digest(
                    self._result_payload(typ, entry, parsed_outcome, parsed_disposition, effect, fast))
            if typ == "command.rejected":
                if lifecycle is not None:
                    raise LedgerValidationError("rejection cannot alter lifecycle commitment")
                if entry is not None and lifecycle_states.get(entry.prediction_id) != entry.lifecycle_state.value:
                    raise LedgerValidationError("rejection entry lifecycle does not match replay")
            else:
                if entry is None or not isinstance(lifecycle, Mapping) or set(lifecycle) != lifecycle_keys:
                    raise LedgerValidationError("journal lifecycle commitment is invalid")
                prediction_id, initial = lifecycle["prediction_id"], lifecycle["initial_fact_sha256"]
                if prediction_id != entry.prediction_id or initial != entry.hashes["initial_fact_sha256"]:
                    raise LedgerValidationError("journal lifecycle commitment does not bind entry")
                _sha(initial, "lifecycle initial_fact_sha256", False)
                issued = typ in {"prediction.issued", "prediction.abstained"}
                expected_pre_state = "ABSENT" if issued else lifecycle_states.get(prediction_id)
                expected_pre_digest = (_initial_lifecycle_digest(prediction_id, initial) if issued
                                       else lifecycle_digests.get(prediction_id))
                if (expected_pre_state is None or expected_pre_digest is None or
                        lifecycle["pre_state"] != expected_pre_state or
                        lifecycle["post_state"] != path[-1] or
                        lifecycle["pre_digest"] != expected_pre_digest or
                        lifecycle["post_digest"] != _next_lifecycle_digest(
                            expected_pre_digest, typ, path, initial, path[-1]) or
                        entry.lifecycle_state.value != path[-1]):
                    raise LedgerValidationError("journal lifecycle replay commitment is invalid")
                if issued and prediction_id in lifecycle_states:
                    raise LedgerValidationError("journal issue duplicates a lifecycle anchor")
                if not issued and lifecycle["pre_state"] != path[0]:
                    raise LedgerValidationError("journal lifecycle pre-state does not match path")
                _sha(lifecycle["pre_digest"], "lifecycle pre_digest", False)
                _sha(lifecycle["post_digest"], "lifecycle post_digest", False)
                lifecycle_states[prediction_id] = path[-1]
                lifecycle_digests[prediction_id] = lifecycle["post_digest"]
            previous_epoch = epoch
        final_fast = self._fast_parts(overlay, projection, revision, state.ledger_sequence)
        if (_digest(overlay) != _digest(state.simulation_model_overlay) or
                _digest(projection) != _digest(state.fast_state_projection) or
                revision != state.revision or
                _digest(final_fast.to_dict()) != _digest(self._fast(state).to_dict())):
            raise LedgerValidationError("checkpoint state does not match journal effect replay")
        if set(lifecycle_states) != set(entries) or set(lifecycle_digests) != set(entries):
            raise LedgerValidationError("checkpoint entries lack lifecycle replay anchors")
        for prediction_id, entry in entries.items():
            if lifecycle_states[prediction_id] != entry.lifecycle_state.value:
                raise LedgerValidationError("checkpoint entry lifecycle does not match replay")
            _sha(lifecycle_digests[prediction_id], "final lifecycle digest", False)
        self._validate_receipts(journal, state, entries, expected_result_digests)
        return lifecycle_states, lifecycle_digests

    def _validate_pruned_receipt(self, receipt: CommandReceipt, entries: Mapping[str, PredictionEntry]) -> None:
        """Cross-validate a receipt whose event was fully evicted from the hot journal.

        With a bounded journal the pruned event itself cannot be retained, so the
        strongest remaining binding is the immutable entry fact: a COMMITTED
        receipt's result must name a retained prediction_id whose immutable
        ``initial_fact_sha256`` matches. This mirrors the documented
        bounded-journal boundary -- a fully pruned chain cannot be
        re-authenticated -- but keeps a tampered-only receipt from passing.
        """
        if receipt.status != "COMMITTED":
            return
        result = receipt.result_payload
        if not isinstance(result, Mapping) or not isinstance(result.get("entry"), Mapping):
            raise LedgerValidationError("pruned command receipt result is invalid")
        entry_payload = result["entry"]
        pid = entry_payload.get("prediction_id")
        hashes = entry_payload.get("hashes")
        entry = entries.get(pid) if isinstance(pid, str) else None
        if (entry is None or not isinstance(hashes, Mapping) or
                "initial_fact_sha256" not in hashes or
                entry.hashes["initial_fact_sha256"] != hashes["initial_fact_sha256"]):
            raise LedgerValidationError("pruned command receipt does not bind a retained entry fact")

    def _validate_receipts(self, journal: Sequence[Mapping[str, Any]], state: LedgerState,
                           entries: Mapping[str, PredictionEntry],
                           expected_result_digests: Mapping[int, str]) -> Mapping[str, CommandReceipt]:
        """Cross-validate every command receipt against retained journal/entries.

        Each receipt must key the exact event that committed it when that event
        is still retained (identity, fingerprint, status and the replayed result
        digest must all match), must bind a retained immutable entry fact when
        its event was evicted, and must occupy a unique in-range sequence. This
        makes a receipt tamper-evident without ever being a second truth source.
        """
        receipts = state.command_receipts
        by_seq = {event["ledger_sequence"]: event for event in journal}
        seen_sequences: set[int] = set()
        validated: dict[str, CommandReceipt] = {}
        for command_id in sorted(receipts):
            receipt = receipts[command_id]
            if command_id != receipt.command_id:
                raise LedgerValidationError("command receipt keys are invalid")
            sequence = receipt.ledger_sequence
            if sequence < 1 or sequence > state.ledger_sequence:
                raise LedgerValidationError("command receipt sequence is out of range")
            if sequence in seen_sequences:
                raise LedgerValidationError("command receipt sequence is duplicated")
            seen_sequences.add(sequence)
            event = by_seq.get(sequence)
            if event is not None:
                if (receipt.command_id != event["command_id"] or
                        receipt.operation_id != event["operation_id"] or
                        receipt.event_id != event["event_id"] or
                        receipt.event_sha256 != event["event_sha256"]):
                    raise LedgerValidationError("command receipt does not match its journal event")
                meta = event["payload"]["metadata"]
                if receipt.command_fingerprint != meta.get("command_fingerprint"):
                    raise LedgerValidationError("command receipt fingerprint does not match journal metadata")
                business = event["event_type"] not in {"command.rejected", "recovery.interrupted"}
                if (receipt.status == "COMMITTED") != business:
                    raise LedgerValidationError("command receipt status does not match journal event")
                if receipt.status == "COMMITTED":
                    expected = expected_result_digests.get(sequence)
                    if expected is None or receipt.result_digest != expected:
                        raise LedgerValidationError("command receipt result does not match journal replay")
                elif receipt.result_payload is not None:
                    raise LedgerValidationError("rejected command receipt cannot carry a result")
            else:
                self._validate_pruned_receipt(receipt, entries)
            validated[command_id] = receipt
        return MappingProxyType(validated)

    @classmethod
    def load_checkpoint(cls, path: str | Path, *, durable_wal_path: Optional[str | Path] = None,
                        durable_wal_lock_path: Optional[str | Path] = None,
                        durable_trust_anchor_path: Optional[str | Path] = None,
                        runtime_verifier: Optional[Callable[[Mapping[str, Any], Mapping[str, Any]], bool]] = None) -> "PredictionLifecycleLedger":
        """Strictly load JSON and recover pending entries as INCONCLUSIVE.

        The checkpoint is strictly validated in full (v7 schema, snapshot hash,
        entries, journal, journal_base, projections, receipts) before any WAL
        content is used. When ``durable_wal_path`` is given the ledger is
        constructed with the checkpoint's explicit ``ledger_id`` and the WAL is
        opened under its path lock; the WAL ledger_id/schema are enforced by the
        DurableWAL scan, a missing WAL cannot prove a non-empty checkpoint, and
        the WAL must agree with every checkpoint-retained event. A strictly
        contiguous WAL tail above the checkpoint head (if any) is then replayed
        through the single ``_commit`` path with ``persist=False``/
        ``dispatch=False``, and pending recovery is recomputed after replay so a
        prediction already made terminal by a durable tail event is never
        re-interrupted. When ``durable_trust_anchor_path`` is additionally
        given, the anchor store attached to the checkpoint's ledger identity must
        already exist (a checkpoint saved before any anchor existed is rejected,
        never silently retro-anchored), its identity/schema/genesis must match
        the checkpoint config (the deterministic genesis commitment covers the
        ledger identity, schema/protocol and the full bound configuration), the
        anchored head (as the genesis commitment when 0, or as a real WAL event
        hash otherwise) must be provable by the complete WAL, and a checkpoint
        head above the anchored head is rejected as not externally anchored. A
        WAL tail above the anchored head is allowed and replayed as durable
        facts the anchor does not yet cover; the anchor is never advanced by
        load -- only an explicit ``save_checkpoint`` advances it. In every
        durable WAL mode each checkpoint entry is cross-checked against the last
        committed non-rejection WAL event for that prediction, so a fully
        re-signed checkpoint cannot contradict retained durable facts. The
        anchor remains a self-signed
        independent commitment, not a cryptographic signature root. No
        subscriber, tool, device, or ActionGate is invoked during load. A
        durable-path load failure raises ``LedgerValidationError``/
        ``WALValidationError``/``WALIOError``/``TrustAnchorError`` and never
        returns a partial ledger.
        """
        target = Path(path)
        try:
            payload = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise LedgerValidationError(f"checkpoint unreadable: {target}") from exc
        required = {"schema", "protocol", "config", "ledger_state", "entries", "journal_hot", "model_overlay", "journal_base", "fast_state", "views_metadata", "snapshot_sha256"}
        if not isinstance(payload, Mapping) or set(payload) != required or payload["schema"] != SCHEMA_VERSION or payload["protocol"] != PROTOCOL_VERSION:
            raise LedgerValidationError("checkpoint schema or fields are invalid")
        supplied = _sha(payload["snapshot_sha256"], "snapshot_sha256", False); unsigned = dict(payload); unsigned.pop("snapshot_sha256")
        if supplied != _digest(unsigned):
            raise LedgerValidationError("checkpoint canonical snapshot hash mismatch")
        config = payload["config"]; config_keys = {"state_dim", "n_actions", "journal_limit", "generation_id", "environment_id", "ledger_id"}
        if not isinstance(config, Mapping) or set(config) != config_keys:
            raise LedgerValidationError("checkpoint config fields are invalid")
        ledger_id = config["ledger_id"]
        durable_path_value = None if durable_wal_path is None else os.fspath(durable_wal_path)
        durable_lock_value = None if durable_wal_lock_path is None else os.fspath(durable_wal_lock_path)
        durable_anchor_value = None if durable_trust_anchor_path is None else os.fspath(durable_trust_anchor_path)
        if durable_path_value is not None:
            # A durable WAL that does not yet exist cannot prove a non-empty
            # checkpoint; reject before the WAL file would be created.
            ledger_state_value = payload.get("ledger_state")
            head_claim: Optional[int] = None
            if isinstance(ledger_state_value, Mapping) and isinstance(ledger_state_value.get("ledger_sequence"), int):
                head_claim = ledger_state_value["ledger_sequence"]
            if head_claim is not None and head_claim > 0 and not os.path.exists(durable_path_value):
                raise LedgerValidationError(
                    f"durable WAL does not exist: {durable_path_value} (checkpoint head "
                    f"{head_claim} > 0); the checkpoint cannot be proven by durable facts")
        ledger: Optional["PredictionLifecycleLedger"] = None
        try:
            ledger = cls(state_dim=config["state_dim"], n_actions=config["n_actions"], journal_limit=config["journal_limit"],
                         generation_id=config["generation_id"], environment_id=config["environment_id"], ledger_id=ledger_id,
                         durable_wal_path=durable_path_value, durable_wal_lock_path=durable_lock_value,
                         durable_trust_anchor_path=durable_anchor_value,
                         runtime_verifier=runtime_verifier,
                         _durable_allow_nonempty=True)
            if not isinstance(payload["entries"], list):
                raise LedgerValidationError("checkpoint entries must be a list")
            entries: dict[str, PredictionEntry] = {}; traces: set[str] = set(); sequences: set[int] = set()
            for raw in payload["entries"]:
                entry = PredictionEntry.from_dict(raw)
                if (entry.observation is not None and len(entry.observation) != ledger.state_dim) or (entry.prediction is not None and len(entry.prediction) != ledger.state_dim):
                    raise LedgerValidationError("checkpoint entry dimension mismatch")
                if entry.action is not None and entry.action >= ledger.n_actions:
                    raise LedgerValidationError("checkpoint action is outside configured range")
                if entry.prediction_id in entries or entry.trace_id in traces or entry.prediction_sequence in sequences:
                    raise LedgerValidationError("checkpoint entry id, trace, or sequence is duplicated")
                if entry.lifecycle_state is LifecycleState.PREDICTED:
                    raise LedgerValidationError("checkpoint cannot contain transient PREDICTED entry")
                entries[entry.prediction_id] = entry; traces.add(entry.trace_id); sequences.add(entry.prediction_sequence)
            metadata = payload["ledger_state"]
            if not isinstance(metadata, Mapping) or set(metadata) != set(LedgerState().metadata_dict()):
                raise LedgerValidationError("checkpoint ledger_state fields are invalid")
            if metadata["prediction_high_watermark"] != max(sequences, default=0) or sequences != set(range(1, metadata["prediction_high_watermark"] + 1)):
                raise LedgerValidationError("checkpoint prediction sequence watermark is inconsistent")
            raw_receipts = metadata["command_receipts"]
            if not isinstance(raw_receipts, Mapping):
                raise LedgerValidationError("checkpoint command receipts must be a mapping")
            receipts: dict[str, CommandReceipt] = {}
            for key, raw in raw_receipts.items():
                receipt = CommandReceipt.from_dict(raw)
                if key != receipt.command_id:
                    raise LedgerValidationError("checkpoint command receipt keys are invalid")
                receipts[key] = receipt
            state = LedgerState(entries=entries, simulation_model_overlay=ledger._overlay(payload["model_overlay"]),
                fast_state_projection=metadata["fast_state_projection"], command_receipts=receipts,
                **{k: metadata[k] for k in metadata if k not in {"fast_state_projection", "command_receipts"}},
                journal=tuple(payload["journal_hot"]))
            high, frontier = ledger._frontier(entries)
            if (state.terminal_high_watermark, state.contiguous_terminal_frontier) != (high, frontier):
                raise LedgerValidationError("checkpoint terminal watermark or frontier is inconsistent")
            if payload["model_overlay"] != _json(state.simulation_model_overlay):
                raise LedgerValidationError("checkpoint model overlay does not match state")
            fast_state = payload["fast_state"]
            views_metadata = payload["views_metadata"]
            if not isinstance(fast_state, Mapping) or set(fast_state) != set(FastStateView().to_dict()):
                raise LedgerValidationError("checkpoint fast_state fields are invalid")
            if not isinstance(views_metadata, Mapping) or set(views_metadata) != _VIEWS_METADATA_KEYS:
                raise LedgerValidationError("checkpoint views_metadata fields are invalid")
            if (fast_state.get("ledger_sequence") != state.ledger_sequence or
                    views_metadata.get("ledger_sequence") != state.ledger_sequence):
                raise LedgerValidationError("checkpoint view head does not match ledger head")
            if views_metadata.get("journal_tail_hash") != state.journal_tail_hash:
                raise LedgerValidationError("checkpoint view tail does not match ledger tail")
            base = ledger._checkpoint_journal_base(payload["journal_base"], state, entries)
            journal = ledger._validate_journal(payload["journal_hot"], state, entries)
            lifecycle_states, lifecycle_digests = ledger._validate_checkpoint_replay(journal, state, entries, base)
            ledger._journal_base_sequence = base["sequence"]
            ledger._journal_base_clock_epoch = base["clock_epoch"]
            ledger._journal_base_overlay = base["overlay"]
            ledger._journal_base_projection = base["projection"]
            ledger._journal_base_revision = base["revision"]
            ledger._journal_base_lifecycle_states = base["lifecycle_states"]
            ledger._journal_base_lifecycle_digests = base["lifecycle_digests"]
            ledger._lifecycle_digests = lifecycle_digests
            ledger._state = replace(state, journal=tuple(journal))
            if payload["fast_state"] != ledger._fast().to_dict() or payload["views_metadata"] != ledger._views_metadata():
                raise LedgerValidationError("checkpoint projections do not recalculate")
            if durable_path_value is not None:
                # In explicit-anchor mode the anchored head must cover (be at
                # least) the checkpoint head and must be provable by the complete
                # WAL before any WAL tail replay; a checkpoint above the anchored
                # head is rejected as not externally anchored. This runs before
                # replay so a rejected checkpoint never mutates the instance.
                if ledger._durable_trust_anchor is not None:
                    ledger._validate_trust_anchor_head(ledger._state.ledger_sequence,
                                                       ledger._state.journal_tail_hash)
                # Strictly join the WAL and replay the durable tail now that the
                # checkpoint itself passed; a mismatch or tail replay failure
                # raises and never returns a partial ledger.
                ledger._durable_load_wal()
            # Pending recovery is recomputed after any WAL tail replay, so an
            # entry already made terminal or INCONCLUSIVE by a durable tail event
            # is never re-interrupted. Recovery appends+fsyncs in durable mode
            # and never dispatches subscribers.
            pending = [e for e in sorted(ledger._state.entries.values(), key=lambda x: x.prediction_sequence)
                       if e.lifecycle_state is LifecycleState.PENDING]
            if pending:
                ledger._state = replace(ledger._state, clock_epoch=ledger._state.clock_epoch + 1)
                ledger._allow_recovery_events = True
                try:
                    for entry in pending:
                        final = _with_state(entry, LifecycleState.INCONCLUSIVE)
                        disp = Disposition("RECOVERY", "INCONCLUSIVE", "RECOVERY_INTERRUPTED", "RECOVERY_INTERRUPTED", "audit_only", "INELIGIBLE")
                        ledger._commit("recovery.interrupted", {**ledger._state.entries, entry.prediction_id: final}, final, None, disp,
                                       StateEffect("RECOVERY_INTERRUPTED", fast_state_patch={
                                           "last_status": "INCONCLUSIVE", "state_scope": "audit_only"},
                                                   revision_delta=1),
                                       {"lifecycle_path": ["PENDING", "INCONCLUSIVE"], "recovery_epoch": ledger._state.clock_epoch},
                                       command="recovery", record_receipt=False, dispatch=False)
                finally:
                    ledger._allow_recovery_events = False
            if durable_path_value is not None:
                # The durable head must now equal the recovered in-memory head:
                # recovery already appended+fsynced in durable mode. The final
                # read-only rebuild cross-checks head/tail/entries/overlay/
                # projection/revision/receipts against the committed facts.
                wal = ledger._durable_wal
                if (wal is None or wal.last_sequence != ledger._state.ledger_sequence or
                        wal.last_event_sha256 != ledger._state.journal_tail_hash):
                    raise LedgerValidationError(
                        "durable WAL head or tail does not match the recovered ledger")
                # Recovery commits append durable facts after the pre-recovery
                # tail replay check. Re-scan so the entry/WAL cross-check covers
                # the exact state returned by load_checkpoint.
                recovered_records = wal.scan()
                ledger._validate_entries_against_wal(recovered_records)
                ledger.rebuild_views()
            return ledger
        except BaseException:
            if ledger is not None and durable_path_value is not None:
                try:
                    ledger.close()
                except BaseException:
                    pass
            raise


__all__ = ["PredictionLifecycleLedger", "PredictionEntry", "OutcomeFact", "OutcomeStatus", "Disposition", "StateEffect",
           "FastStateView", "LedgerState", "RuntimeStats", "PredictionView", "SettlementView", "ProbePlan", "LifecycleState", "LedgerValidationError",
           "CommandReceipt"]
