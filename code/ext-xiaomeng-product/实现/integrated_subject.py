"""Transactional owner for existing text organs.

Only orchestration and durable contracts live here. Concrete organs are
injected by the existing runtime; this module does not import a model,
retriever, dialogue handler, template, keyword map, or media subsystem.
"""
from __future__ import annotations

import copy
import hashlib
import inspect
import json
import os
import tempfile
import uuid
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Iterable, Mapping, Optional

INPUT_SOURCES = frozenset({"book", "user", "self"})
EVENT_ROLES = frozenset({"perception", "expression_feedback", "correction"})
OUTPUT_SOURCES = frozenset({"internal_expression", "abstain"})


class SubjectError(Exception):
    """Base exception for subject contract failures."""


class SequenceError(SubjectError):
    """A stream cursor is not contiguous or an id was reused."""


class PersistenceError(SubjectError):
    """A durable subject record is invalid or tampered with."""


def _json_copy(value: Any) -> Any:
    try:
        # Normalize immutable MappingProxy/tuple values before strict JSON validation.
        plain = _plain(value)
        return json.loads(json.dumps(plain, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":"), allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise TypeError("subject state must be JSON-safe") from exc


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({str(k): _freeze(v) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(v) for v in value)
    return value


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if hasattr(value, "to_dict") and callable(value.to_dict):
        return _plain(value.to_dict())
    return value


def _canonical(value: Any) -> bytes:
    return json.dumps(_plain(value), ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


@dataclass(frozen=True)
class SubjectEvent:
    """Immutable event in one subject stream."""
    subject_id: str
    stream_id: str
    sequence: int
    source: str
    role: str
    content: Any
    metadata: Mapping[str, Any] = field(default_factory=dict)
    event_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    transaction_id: Optional[str] = None
    revision: int = 0

    def __post_init__(self) -> None:
        if not self.subject_id or not self.stream_id:
            raise ValueError("subject and stream identity are required")
        if not isinstance(self.sequence, int) or isinstance(self.sequence, bool) or self.sequence < 1:
            raise ValueError("sequence must be a positive integer")
        if self.source not in INPUT_SOURCES:
            raise ValueError("event source must be book, user, or self")
        if self.role not in EVENT_ROLES:
            raise ValueError("unsupported event role")
        if self.source == "self" and self.role != "expression_feedback":
            raise ValueError("self events must be expression_feedback")
        if self.role == "correction" and self.source != "user":
            raise ValueError("correction events must come from user")
        if not isinstance(self.metadata, Mapping):
            raise TypeError("metadata must be a mapping")
        object.__setattr__(self, "metadata", _freeze(_json_copy(dict(self.metadata))))
        object.__setattr__(self, "content", _freeze(_json_copy(self.content)))
        if not self.event_id or not isinstance(self.event_id, str) or self.revision < 0:
            raise ValueError("invalid event identity")

    def to_dict(self) -> dict[str, Any]:
        return {"subject_id": self.subject_id, "stream_id": self.stream_id,
                "sequence": self.sequence, "source": self.source,
                "role": self.role, "content": _plain(self.content),
                "metadata": _plain(self.metadata), "event_id": self.event_id,
                "transaction_id": self.transaction_id, "revision": self.revision}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "SubjectEvent":
        try:
            return cls(**dict(value))
        except (TypeError, ValueError, KeyError) as exc:
            raise PersistenceError("invalid subject event") from exc

    def fingerprint(self) -> str:
        # Stream position plus payload defines replay identity; transport ids
        # and commit metadata must not make an otherwise identical retry new.
        value = self.to_dict()
        value.pop("event_id", None)
        value.pop("revision", None)
        value.pop("transaction_id", None)
        metadata = value.get("metadata")
        if isinstance(metadata, dict):
            for key in ("plan_id", "belief_digest", "memory_refs", "evidence_refs", "topology_hash",
                        "subject_id", "subject_revision"):
                metadata.pop(key, None)
        return _digest(value)


@dataclass(frozen=True)
class ActionIntent:
    """Immutable action request bound to one subject decision plan."""
    subject_id: str
    revision: int
    action: Any = None
    context: Mapping[str, Any] = field(default_factory=dict)
    reason: Optional[str] = None
    plan_id: str = ""
    subject_revision: Optional[int] = None
    goal_ref: Any = None
    belief_digest: str = ""
    memory_refs: tuple[Any, ...] = ()
    evidence_refs: tuple[Any, ...] = ()
    topology_hash: str = ""
    intuition_state_ref: Any = None
    expected_outcome: Any = None

    def __post_init__(self) -> None:
        if not self.subject_id or not isinstance(self.revision, int) or self.revision < 0:
            raise ValueError("invalid action identity")
        subject_revision = self.revision if self.subject_revision is None else self.subject_revision
        if subject_revision != self.revision or subject_revision < 0:
            raise ValueError("action subject revision mismatch")
        if self.plan_id and (not isinstance(self.plan_id, str) or len(self.plan_id) != 64):
            raise ValueError("invalid action plan id")
        object.__setattr__(self, "subject_revision", subject_revision)
        object.__setattr__(self, "action", _freeze(_json_copy(self.action)))
        object.__setattr__(self, "context", _freeze(_json_copy(dict(self.context))))
        object.__setattr__(self, "memory_refs", tuple(_freeze(_json_copy(self.memory_refs))))
        object.__setattr__(self, "evidence_refs", tuple(_freeze(_json_copy(self.evidence_refs))))
        object.__setattr__(self, "goal_ref", _freeze(_json_copy(self.goal_ref)))
        object.__setattr__(self, "intuition_state_ref", _freeze(_json_copy(self.intuition_state_ref)))
        object.__setattr__(self, "expected_outcome", _freeze(_json_copy(self.expected_outcome)))

    def to_dict(self) -> dict[str, Any]:
        return {"subject_id": self.subject_id, "revision": self.revision,
                "subject_revision": self.subject_revision, "plan_id": self.plan_id,
                "action": _plain(self.action), "context": _plain(self.context),
                "reason": self.reason, "goal_ref": _plain(self.goal_ref),
                "belief_digest": self.belief_digest, "memory_refs": _plain(self.memory_refs),
                "evidence_refs": _plain(self.evidence_refs), "topology_hash": self.topology_hash,
                "intuition_state_ref": _plain(self.intuition_state_ref),
                "expected_outcome": _plain(self.expected_outcome)}


@dataclass(frozen=True)
class ExpressionIntent:
    """Immutable expression request formed from one current decision plan.

    ``subject_id, revision, content, context, reason`` retain the historical
    positional constructor; the remaining fields are optional contract data.
    """
    subject_id: str
    revision: int
    content: Any
    context: Mapping[str, Any] = field(default_factory=dict)
    reason: Optional[str] = None
    plan_id: str = ""
    subject_revision: Optional[int] = None
    goal_ref: Any = None
    belief_digest: str = ""
    memory_refs: tuple[Any, ...] = ()
    evidence_refs: tuple[Any, ...] = ()
    topology_hash: str = ""
    intuition_state_ref: Any = None
    action_intent: Any = None
    expected_outcome: Any = None

    def __post_init__(self) -> None:
        if not self.subject_id or not isinstance(self.revision, int) or self.revision < 0:
            raise ValueError("invalid expression identity")
        subject_revision = self.revision if self.subject_revision is None else self.subject_revision
        if subject_revision != self.revision or subject_revision < 0:
            raise ValueError("expression subject revision mismatch")
        if self.plan_id and (not isinstance(self.plan_id, str) or len(self.plan_id) != 64):
            raise ValueError("invalid expression plan id")
        object.__setattr__(self, "subject_revision", subject_revision)
        object.__setattr__(self, "content", _freeze(_json_copy(self.content)))
        object.__setattr__(self, "context", _freeze(_json_copy(dict(self.context))))
        object.__setattr__(self, "goal_ref", _freeze(_json_copy(self.goal_ref)))
        object.__setattr__(self, "memory_refs", tuple(_freeze(_json_copy(self.memory_refs))))
        object.__setattr__(self, "evidence_refs", tuple(_freeze(_json_copy(self.evidence_refs))))
        object.__setattr__(self, "intuition_state_ref", _freeze(_json_copy(self.intuition_state_ref)))
        object.__setattr__(self, "action_intent", _freeze(_json_copy(self.action_intent)))
        object.__setattr__(self, "expected_outcome", _freeze(_json_copy(self.expected_outcome)))
        if self.reason is not None and not isinstance(self.reason, str):
            raise TypeError("intent reason must be text")

    def to_dict(self) -> dict[str, Any]:
        return {"subject_id": self.subject_id, "revision": self.revision,
                "subject_revision": self.subject_revision, "plan_id": self.plan_id,
                "content": _plain(self.content), "context": _plain(self.context),
                "reason": self.reason, "goal_ref": _plain(self.goal_ref),
                "belief_digest": self.belief_digest, "memory_refs": _plain(self.memory_refs),
                "evidence_refs": _plain(self.evidence_refs), "topology_hash": self.topology_hash,
                "intuition_state_ref": _plain(self.intuition_state_ref),
                "action_intent": _plain(self.action_intent),
                "expected_outcome": _plain(self.expected_outcome)}


@dataclass(frozen=True)
class DecisionPlan:
    """Canonical immutable owner record shared by action and expression."""
    subject_id: str
    subject_revision: int
    goal_ref: Any = None
    belief_digest: str = ""
    memory_refs: tuple[Any, ...] = ()
    evidence_refs: tuple[Any, ...] = ()
    topology_hash: str = ""
    intuition_state_ref: Any = None
    action_intent: Any = None
    expression_intent: Any = None
    expected_outcome: Any = None
    content: Any = None
    plan_id: str = ""

    def __post_init__(self) -> None:
        if not self.subject_id or not isinstance(self.subject_revision, int) or self.subject_revision < 0:
            raise ValueError("invalid decision plan identity")
        object.__setattr__(self, "goal_ref", _freeze(_json_copy(self.goal_ref)))
        object.__setattr__(self, "memory_refs", tuple(_freeze(_json_copy(self.memory_refs))))
        object.__setattr__(self, "evidence_refs", tuple(_freeze(_json_copy(self.evidence_refs))))
        object.__setattr__(self, "intuition_state_ref", _freeze(_json_copy(self.intuition_state_ref)))
        object.__setattr__(self, "action_intent", _freeze(_json_copy(self.action_intent)))
        object.__setattr__(self, "expression_intent", _freeze(_json_copy(self.expression_intent)))
        object.__setattr__(self, "expected_outcome", _freeze(_json_copy(self.expected_outcome)))
        object.__setattr__(self, "content", _freeze(_json_copy(self.content)))
        expected = _digest(self._canonical_payload())
        if self.plan_id and self.plan_id != expected:
            raise ValueError("decision plan hash mismatch")
        object.__setattr__(self, "plan_id", expected)

    def _canonical_payload(self) -> dict[str, Any]:
        def without_plan(value: Any) -> Any:
            value = _plain(value)
            if isinstance(value, dict):
                value.pop("plan_id", None)
            return value
        return {"subject_id": self.subject_id, "subject_revision": self.subject_revision,
                "goal_ref": _plain(self.goal_ref), "belief_digest": self.belief_digest,
                "memory_refs": _plain(self.memory_refs), "evidence_refs": _plain(self.evidence_refs),
                "topology_hash": self.topology_hash, "intuition_state_ref": _plain(self.intuition_state_ref),
                "action_intent": without_plan(self.action_intent),
                "expected_outcome": _plain(self.expected_outcome), "content": _plain(self.content)}

    def to_dict(self) -> dict[str, Any]:
        value = self._canonical_payload()
        value.update({"plan_id": self.plan_id, "action_intent": _plain(self.action_intent),
                      "expression_intent": _plain(self.expression_intent)})
        return value

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "DecisionPlan":
        try:
            return cls(**dict(value))
        except (TypeError, ValueError, KeyError) as exc:
            raise PersistenceError("invalid decision plan") from exc


@dataclass(frozen=True)
class ExpressionReceipt:
    source: str
    status: str
    content: Any = None
    event_id: Optional[str] = None
    error: Optional[str] = None

    def __post_init__(self) -> None:
        if self.source not in OUTPUT_SOURCES:
            raise ValueError("expression output source is not permitted")
        if self.status not in {"EXPRESSED", "ABSTAINED", "INCONCLUSIVE"}:
            raise ValueError("invalid expression status")
        object.__setattr__(self, "content", _freeze(_json_copy(self.content)))

    def to_dict(self) -> dict[str, Any]:
        return {"source": self.source, "status": self.status,
                "content": _plain(self.content), "event_id": self.event_id,
                "error": self.error}


@dataclass(frozen=True)
class SubjectSnapshot:
    subject_id: str
    revision: int
    cursors: Mapping[str, int]
    state: Mapping[str, Any]
    organ_states: Mapping[str, Any] = field(default_factory=dict)
    journal_hash: str = ""
    plan: Optional[Mapping[str, Any]] = None

    def __post_init__(self) -> None:
        if not self.subject_id or self.revision < 0:
            raise ValueError("invalid snapshot identity")
        object.__setattr__(self, "cursors", _freeze(_json_copy(dict(self.cursors))))
        object.__setattr__(self, "state", _freeze(_json_copy(dict(self.state))))
        object.__setattr__(self, "organ_states", _freeze(_json_copy(dict(self.organ_states))))
        if self.plan is not None:
            object.__setattr__(self, "plan", _freeze(_json_copy(dict(self.plan))))

    def to_dict(self) -> dict[str, Any]:
        return {"subject_id": self.subject_id, "revision": self.revision,
                "cursors": _plain(self.cursors), "state": _plain(self.state),
                "organ_states": _plain(self.organ_states),
                "journal_hash": self.journal_hash,
                "plan": _plain(self.plan)}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "SubjectSnapshot":
        try:
            return cls(**dict(value))
        except (TypeError, ValueError, KeyError) as exc:
            raise PersistenceError("invalid subject snapshot") from exc


@dataclass(frozen=True)
class TickReceipt:
    transaction_id: str
    subject_id: str
    status: str
    revision: int
    cursors: Mapping[str, int]
    events: tuple[SubjectEvent, ...] = ()
    expression: Optional[ExpressionReceipt] = None
    error: Optional[str] = None

    def __post_init__(self) -> None:
        if self.status not in {"COMMITTED", "INCONCLUSIVE"}:
            raise ValueError("invalid tick status")
        object.__setattr__(self, "cursors", _freeze(_json_copy(dict(self.cursors))))
        object.__setattr__(self, "events", tuple(self.events))

    def to_dict(self) -> dict[str, Any]:
        return {"transaction_id": self.transaction_id, "subject_id": self.subject_id,
                "status": self.status, "revision": self.revision,
                "cursors": _plain(self.cursors),
                "events": [event.to_dict() for event in self.events],
                "expression": self.expression.to_dict() if self.expression else None,
                "error": self.error}


class IntegratedSubject:
    """Thin owner making text perception and expression one transaction."""
    _ORDER = ("attention", "language_cortex", "belief", "affect", "memory", "goals", "metacognition",
              "intuition", "neural_graph", "language_growth", "multimodal_registry")
    _FORBIDDEN_NAMES = frozenset({"knowledgeretriever", "conversationhandler", "languageengine"})

    def __init__(self, subject_id: Optional[str] = None, organs: Optional[Mapping[str, Any]] = None):
        self._subject_id = subject_id or uuid.uuid4().hex
        if not isinstance(self._subject_id, str) or not self._subject_id:
            raise ValueError("subject_id is required")
        raw_organs = dict(organs or {})
        for name, adapter in raw_organs.items():
            if name not in self._ORDER:
                raise ValueError("unknown organ: " + str(name))
            if adapter is not None and adapter.__class__.__name__.lower() in self._FORBIDDEN_NAMES:
                raise TypeError("forbidden component cannot be an organ adapter")
        self.organs = MappingProxyType(raw_organs)
        self._revision = 0
        self._cursors: dict[str, int] = {}
        self._state: dict[str, Any] = {"organs": {}}
        self._plan: Optional[DecisionPlan] = None
        self._journal: list[SubjectEvent] = []
        self._receipts: dict[tuple[str, int], TickReceipt] = {}
        self._fingerprints: dict[tuple[str, int], str] = {}
        self._event_ids: dict[str, tuple[str, int]] = {}

    @property
    def subject_id(self) -> str:
        return self._subject_id

    @property
    def revision(self) -> int:
        return self._revision

    @property
    def cursors(self) -> Mapping[str, int]:
        return MappingProxyType(dict(self._cursors))

    @property
    def journal(self) -> tuple[SubjectEvent, ...]:
        return tuple(self._journal)

    @property
    def plan(self) -> Optional[DecisionPlan]:
        return self._plan

    def plan_snapshot(self) -> Optional[dict[str, Any]]:
        return self._plan.to_dict() if self._plan is not None else None

    def snapshot(self) -> SubjectSnapshot:
        return SubjectSnapshot(self._subject_id, self._revision, dict(self._cursors),
                               self._state, self._capture_organ_states(json_safe=True),
                               self._journal_digest(),
                               self._plan.to_dict() if self._plan is not None else None)

    def make_decision_plan(self, content: Any, goal_ref: Any = None,
                           action_intent: Any = None,
                           expected_outcome: Any = None,
                           _state: Optional[Mapping[str, Any]] = None) -> DecisionPlan:
        """Create the canonical plan; optional organs provide provenance only."""
        revision = self._revision + 1
        source_state = self._state if _state is None else _state
        organ_states = source_state.get("organs", {}) if isinstance(source_state, Mapping) else {}
        topology_summary: Any = None
        intuition_summary: Any = None
        if isinstance(organ_states, Mapping):
            # Multiple organs may expose the same subject-owned graph. Pick the
            # newest snapshot so a mutation performed by a later organ cannot
            # leave the DecisionPlan bound to a stale topology revision.
            graph_summaries = []
            for organ_name in ("neural_graph", "language_growth"):
                graph_state = organ_states.get(organ_name)
                if isinstance(graph_state, Mapping) and isinstance(graph_state.get("graph"), Mapping):
                    graph = graph_state["graph"]
                    revision_value = graph.get("revision")
                    if isinstance(revision_value, int) and revision_value >= 0:
                        graph_summaries.append({
                            "revision": revision_value,
                            "snapshot_hash": graph.get("snapshot_hash"),
                        })
            if graph_summaries:
                topology_summary = max(graph_summaries, key=lambda item: item["revision"])
            raw_intuition = organ_states.get("intuition")
            if isinstance(raw_intuition, Mapping):
                inner = raw_intuition.get("state", raw_intuition)
                if isinstance(inner, Mapping):
                    intuition_summary = {
                        "count": inner.get("count"), "last": inner.get("last"),
                    }
        payload = {
            "subject_id": self._subject_id, "subject_revision": revision,
            "goal_ref": goal_ref, "belief_digest": _digest(organ_states.get("belief") if isinstance(organ_states, Mapping) else None),
            "memory_refs": (), "evidence_refs": (),
            "topology_hash": _digest(topology_summary if topology_summary is not None else organ_states),
            "intuition_state_ref": intuition_summary, "action_intent": action_intent,
            "expression_intent": None, "expected_outcome": expected_outcome, "content": content,
        }
        return DecisionPlan(**payload)

    def make_event(self, source: str, content: Any, *, stream_id: Optional[str] = None,
                   sequence: Optional[int] = None, role: Optional[str] = None,
                   metadata: Optional[Mapping[str, Any]] = None) -> SubjectEvent:
        if source not in INPUT_SOURCES:
            raise ValueError("event source must be book, user, or self")
        stream = stream_id or source
        seq = self._cursors.get(stream, 0) + 1 if sequence is None else sequence
        actual_role = role or ("expression_feedback" if source == "self" else "perception")
        return SubjectEvent(self._subject_id, stream, seq, source, actual_role, content,
                            metadata or {})

    def tick(self, event: Optional[SubjectEvent] = None, *, events: Optional[Iterable[SubjectEvent]] = None,
             book: Any = None, user: Any = None, correction: Any = None,
             expression: bool = False) -> TickReceipt:
        """Process inputs and optionally express plus self-read back atomically."""
        txid = uuid.uuid4().hex
        try:
            incoming = list(events or ())
            if event is not None:
                incoming.insert(0, event)
            if book is not None:
                incoming.append(book if isinstance(book, SubjectEvent) else self.make_event("book", book))
            if user is not None:
                incoming.append(user if isinstance(user, SubjectEvent) else self.make_event("user", user))
            if correction is not None:
                incoming.append(correction if isinstance(correction, SubjectEvent) else
                               self.make_event("user", correction, role="correction"))
            if not incoming:
                raise ValueError("tick requires an event or book/user input")
        except Exception as exc:
            return TickReceipt(txid, self._subject_id, "INCONCLUSIVE", self._revision,
                               dict(self._cursors), error=f"{type(exc).__name__}: {exc}")
        return self._transaction(incoming, expression=expression)

    process = tick
    transact = tick
    submit = tick

    def _transaction(self, incoming: list[SubjectEvent], *, expression: bool) -> TickReceipt:
        txid = uuid.uuid4().hex
        base_revision = self._revision
        old_state = copy.deepcopy(self._state)
        old_revision = self._revision
        old_cursors = dict(self._cursors)
        old_journal = list(self._journal)
        old_receipts = dict(self._receipts)
        old_fingerprints = dict(self._fingerprints)
        old_event_ids = dict(self._event_ids)
        old_plan = self._plan
        try:
            organ_backups = self._capture_organ_states(json_safe=False)
        except Exception as exc:
            return TickReceipt(txid, self._subject_id, "INCONCLUSIVE", old_revision,
                               dict(old_cursors), error=f"{type(exc).__name__}: {exc}")
        try:
            pending: list[SubjectEvent] = []
            duplicate_receipts: list[TickReceipt] = []
            local_cursors = dict(self._cursors)
            for item in incoming:
                if not isinstance(item, SubjectEvent):
                    raise TypeError("transaction inputs must be SubjectEvent instances")
                if item.subject_id != self._subject_id:
                    raise ValueError("event belongs to another subject")
                key = (item.stream_id, item.sequence)
                if key in self._fingerprints:
                    if self._fingerprints[key] != item.fingerprint():
                        raise SequenceError("sequence already committed with different content")
                    duplicate_receipts.append(self._receipts[key])
                    continue
                expected = local_cursors.get(item.stream_id, 0) + 1
                if item.sequence != expected:
                    raise SequenceError("stream sequence must be contiguous")
                if item.event_id in self._event_ids:
                    raise SequenceError("event_id cannot be reused")
                local_cursors[item.stream_id] = item.sequence
                pending.append(item)
            if not pending:
                if duplicate_receipts and all(r.status == "COMMITTED" for r in duplicate_receipts):
                    return duplicate_receipts[0]
                raise SequenceError("empty or duplicate transaction")

            working = copy.deepcopy(self._state)
            working["subject_id"] = self._subject_id
            working["subject_revision"] = base_revision + 1
            working["transaction_id"] = txid
            for transaction_index, item in enumerate(pending):
                staged = SubjectEvent(
                    item.subject_id, item.stream_id, item.sequence, item.source, item.role,
                    item.content, {**dict(item.metadata), "transaction_id": txid,
                                    "transaction_index": transaction_index,
                                    "transaction_size": len(pending),
                                    "subject_id": self._subject_id,
                                    "subject_revision": base_revision + 1},
                    item.event_id, txid, base_revision + 1)
                self._run_perception(staged, working)

            # The owner forms the sole plan after perception and before expression.
            plan_content = self._extract_content(working)
            plan = self.make_decision_plan(plan_content, _state=working)
            working["plan"] = plan.to_dict()
            expression_receipt: Optional[ExpressionReceipt] = None
            self_event: Optional[SubjectEvent] = None
            if expression:
                intent = self._form_intent(working, base_revision + 1, pending[-1], plan)
                self._validate_intent(intent, plan)
                # Persist the exact expression request in the owner record.
                # DecisionPlan identity excludes this binding, so plan_id stays stable.
                plan = replace(plan, expression_intent=intent.to_dict())
                working["plan"] = plan.to_dict()
                if plan.content in (None, ""):
                    output = {"source": "abstain", "content": None}
                else:
                    output = self._call(self.organs.get("language_cortex"), ("express",), intent, working)
                expression_receipt, output_content = self._expression_result(output)
                if expression_receipt.status == "EXPRESSED":
                    self_event = SubjectEvent(
                        self._subject_id, "self", self._cursors.get("self", 0) + 1,
                        "self", "expression_feedback", output_content,
                        {"transaction_id": txid, "source": expression_receipt.source,
                         "plan_id": plan.plan_id, "subject_id": self._subject_id,
                         "subject_revision": base_revision + 1,
                         "belief_digest": plan.belief_digest, "memory_refs": plan.memory_refs,
                         "evidence_refs": plan.evidence_refs, "topology_hash": plan.topology_hash},
                        transaction_id=txid, revision=base_revision + 1)
                    self._run_perception(self_event, working)

            committed_revision = base_revision + 1
            event_metadata = {"transaction_id": txid, "plan_id": plan.plan_id,
                              "subject_id": self._subject_id, "subject_revision": committed_revision,
                              "belief_digest": plan.belief_digest, "memory_refs": plan.memory_refs,
                              "evidence_refs": plan.evidence_refs, "topology_hash": plan.topology_hash}
            committed_events = [SubjectEvent(
                item.subject_id, item.stream_id, item.sequence, item.source, item.role,
                item.content, {**dict(item.metadata), **event_metadata}, item.event_id, txid, committed_revision)
                for item in pending]
            if self_event is not None:
                committed_events.append(self_event)
                expression_receipt = ExpressionReceipt(expression_receipt.source, expression_receipt.status,
                                                       expression_receipt.content, self_event.event_id)
            self._state = _json_copy(working)
            self._plan = plan
            self._revision = committed_revision
            for item in committed_events:
                self._cursors[item.stream_id] = item.sequence
                self._journal.append(item)
                self._fingerprints[(item.stream_id, item.sequence)] = item.fingerprint()
                self._event_ids[item.event_id] = (item.stream_id, item.sequence)
            receipt = TickReceipt(txid, self._subject_id, "COMMITTED", self._revision,
                                  dict(self._cursors), tuple(committed_events), expression_receipt)
            for item in committed_events:
                self._receipts[(item.stream_id, item.sequence)] = receipt
            return receipt
        except Exception as exc:
            self._state = old_state
            self._plan = old_plan
            self._revision = old_revision
            self._cursors = old_cursors
            self._journal = old_journal
            self._receipts = old_receipts
            self._fingerprints = old_fingerprints
            self._event_ids = old_event_ids
            try:
                self._restore_organ_states(organ_backups)
            except Exception:
                pass
            return TickReceipt(txid, self._subject_id, "INCONCLUSIVE", old_revision,
                               dict(old_cursors), error=f"{type(exc).__name__}: {exc}")

    def _run_perception(self, event: SubjectEvent, state: dict[str, Any]) -> None:
        for name in self._ORDER:
            adapter = self.organs.get(name)
            if adapter is None:
                if name == "language_cortex":
                    raise SubjectError("language_cortex adapter is required")
                continue
            if name == "language_cortex":
                result = self._call(adapter, ("perceive",), event, state)
            else:
                result = self._call(adapter, ("process", "update", "apply", "run", "__call__"), event, state)
            if result is not None:
                state.setdefault("organs", {})[name] = _json_copy(result)

    @staticmethod
    def _extract_content(state: Mapping[str, Any]) -> Any:
        """Read only explicit continuous content; never turn goals into prose."""
        cortex = state.get("organs", {}).get("language_cortex", {}) if isinstance(state.get("organs"), Mapping) else {}
        if isinstance(cortex, Mapping):
            cortex = cortex.get("cortex", cortex)
            for key in ("text", "timeline_context", "candidate_text", "content"):
                value = cortex.get(key) if isinstance(cortex, Mapping) else None
                if isinstance(value, str) and value:
                    return value
        return None

    def _form_intent(self, state: dict[str, Any], revision: int, event: SubjectEvent,
                     plan: DecisionPlan) -> ExpressionIntent:
        candidate_result: Any = None
        for name in ("goals", "metacognition"):
            adapter = self.organs.get(name)
            if adapter is None:
                continue
            for method in ("form_expression_intent", "expression_intent", "make_expression_intent"):
                candidate = getattr(adapter, method, None)
                if callable(candidate):
                    candidate_result = self._call(candidate, ("__call__",), state, event)
                    break
            if candidate_result is not None:
                break
        if isinstance(candidate_result, ExpressionIntent):
            intent = candidate_result
            # Existing organ intents must already carry the staged identity;
            # only legacy intents without identity are enriched by the owner.
            if intent.plan_id:
                return intent
            if intent.subject_id != self._subject_id or intent.revision != revision:
                return intent
            return ExpressionIntent(self._subject_id, revision, intent.content, intent.context, intent.reason,
                                    plan.plan_id, revision, plan.goal_ref, plan.belief_digest,
                                    plan.memory_refs, plan.evidence_refs, plan.topology_hash,
                                    plan.intuition_state_ref, plan.action_intent, plan.expected_outcome)
        if isinstance(candidate_result, Mapping) and "content" in candidate_result:
            return ExpressionIntent(self._subject_id, revision, candidate_result["content"],
                                    candidate_result.get("context", {}), candidate_result.get("reason"),
                                    plan.plan_id, revision, plan.goal_ref, plan.belief_digest,
                                    plan.memory_refs, plan.evidence_refs, plan.topology_hash,
                                    plan.intuition_state_ref, plan.action_intent, plan.expected_outcome)
        return ExpressionIntent(self._subject_id, revision, plan.content, {"event_id": event.event_id},
                                plan_id=plan.plan_id, subject_revision=revision,
                                goal_ref=plan.goal_ref, belief_digest=plan.belief_digest,
                                memory_refs=plan.memory_refs, evidence_refs=plan.evidence_refs,
                                topology_hash=plan.topology_hash, intuition_state_ref=plan.intuition_state_ref,
                                action_intent=plan.action_intent, expected_outcome=plan.expected_outcome)

    @staticmethod
    def _validate_intent(intent: ExpressionIntent, plan: DecisionPlan) -> None:
        if (intent.subject_id != plan.subject_id or intent.revision != plan.subject_revision
                or intent.subject_revision != plan.subject_revision or intent.plan_id != plan.plan_id):
            raise SubjectError("expression intent is stale or belongs to another plan")
        if intent.action_intent != plan.action_intent:
            raise SubjectError("action and expression intents are from different plans")

    @staticmethod
    def _expression_result(output: Any) -> tuple[ExpressionReceipt, Any]:
        if output is None or output == "":
            return ExpressionReceipt("abstain", "ABSTAINED"), None
        if isinstance(output, ExpressionReceipt):
            if output.source == "abstain":
                return output, None
            if output.source != "internal_expression":
                raise ValueError("expression output source is not permitted")
            return output, output.content
        if isinstance(output, Mapping):
            source = output.get("source", "internal_expression")
            if source not in OUTPUT_SOURCES:
                raise ValueError("expression output source is not permitted")
            content = output.get("content", output.get("text"))
            if source == "abstain" or content in (None, ""):
                return ExpressionReceipt("abstain", "ABSTAINED"), None
            return ExpressionReceipt("internal_expression", "EXPRESSED", content), content
        return ExpressionReceipt("internal_expression", "EXPRESSED", output), output

    @staticmethod
    def _call(adapter: Any, names: tuple[str, ...], first: Any, second: Any) -> Any:
        if adapter is None:
            raise SubjectError("required organ adapter is missing")
        method: Optional[Callable[..., Any]] = None
        for name in names:
            candidate = adapter if name == "__call__" and callable(adapter) else getattr(adapter, name, None)
            if callable(candidate):
                method = candidate
                break
        if method is None:
            raise SubjectError("organ adapter has no supported operation")
        try:
            signature = inspect.signature(method)
        except (TypeError, ValueError):
            return method(first, second)
        for args in ((first, second), (first,), (second,), ()):
            try:
                signature.bind(*args)
            except TypeError:
                continue
            return method(*args)
        raise TypeError("organ adapter signature is unsupported")

    def _capture_organ_states(self, *, json_safe: bool) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for name, adapter in self.organs.items():
            if adapter is None:
                continue
            if callable(getattr(adapter, "snapshot", None)):
                value = adapter.snapshot()
            elif callable(getattr(adapter, "get_state", None)):
                value = adapter.get_state()
            else:
                value = copy.deepcopy(getattr(adapter, "__dict__", {}))
            value = copy.deepcopy(value)
            result[name] = _json_copy(value) if json_safe else value
        return result

    def _restore_organ_states(self, states: Mapping[str, Any]) -> None:
        for name, value in states.items():
            adapter = self.organs.get(name)
            if adapter is None:
                continue
            plain_value = _json_copy(value)
            if callable(getattr(adapter, "restore", None)):
                adapter.restore(plain_value)
            elif callable(getattr(adapter, "set_state", None)):
                adapter.set_state(plain_value)
            elif hasattr(adapter, "__dict__") and isinstance(plain_value, Mapping):
                adapter.__dict__.clear()
                adapter.__dict__.update(copy.deepcopy(dict(plain_value)))

    def _journal_digest(self) -> str:
        return _digest([event.to_dict() for event in self._journal])

    def save(self, path: str | os.PathLike[str]) -> None:
        target = Path(path)
        snapshot = self.snapshot()
        payload = {"schema": 1, "snapshot": snapshot.to_dict(),
                   "journal": [event.to_dict() for event in self._journal],
                   "plan": self._plan.to_dict() if self._plan is not None else None}
        envelope = dict(payload)
        envelope["sha256"] = _digest(payload)
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, temp_name = tempfile.mkstemp(prefix=target.name + ".", dir=str(target.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
                json.dump(envelope, stream, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp_name, target)
        finally:
            if os.path.exists(temp_name):
                os.unlink(temp_name)

    save_snapshot = save

    @classmethod
    def restore(cls, path: str | os.PathLike[str], organs: Optional[Mapping[str, Any]] = None) -> "IntegratedSubject":
        try:
            envelope = json.loads(Path(path).read_text(encoding="utf-8"))
            if not isinstance(envelope, Mapping) or envelope.get("schema") != 1:
                raise PersistenceError("unsupported subject snapshot schema")
            payload = {"schema": envelope.get("schema"), "snapshot": envelope.get("snapshot"),
                       "journal": envelope.get("journal"), "plan": envelope.get("plan")}
            if not isinstance(envelope.get("sha256"), str) or _digest(payload) != envelope["sha256"]:
                raise PersistenceError("subject snapshot hash mismatch")
            snapshot = SubjectSnapshot.from_dict(payload["snapshot"])
            if not isinstance(payload["journal"], list):
                raise PersistenceError("journal must be a list")
            journal = [SubjectEvent.from_dict(item) for item in payload["journal"]]
            obj = cls(snapshot.subject_id, organs)
            obj._validate_restored(snapshot, journal)
            obj._revision = snapshot.revision
            obj._cursors = dict(snapshot.cursors)
            obj._state = _json_copy(snapshot.state)
            obj._journal = list(journal)
            raw_plan = payload.get("plan") or snapshot.plan or snapshot.state.get("plan")
            if raw_plan is not None:
                obj._plan = DecisionPlan.from_dict(raw_plan)
                if obj._plan.subject_id != obj._subject_id or obj._plan.subject_revision != snapshot.revision:
                    raise PersistenceError("snapshot plan identity mismatch")
            obj._index_journal()
            obj._restore_organ_states(snapshot.organ_states)
            return obj
        except PersistenceError:
            raise
        except (OSError, json.JSONDecodeError, TypeError, ValueError, KeyError) as exc:
            raise PersistenceError("unable to restore subject") from exc

    load = restore
    from_file = restore

    def _validate_restored(self, snapshot: SubjectSnapshot, journal: list[SubjectEvent]) -> None:
        if snapshot.subject_id != self._subject_id:
            raise PersistenceError("snapshot identity mismatch")
        cursors: dict[str, int] = {}
        ids: set[str] = set()
        last_revision = 0
        for event in journal:
            if event.subject_id != snapshot.subject_id or event.event_id in ids:
                raise PersistenceError("journal identity is invalid")
            if event.revision < last_revision or event.revision > snapshot.revision:
                raise PersistenceError("journal revision is invalid")
            last_revision = max(last_revision, event.revision)
            expected = cursors.get(event.stream_id, 0) + 1
            if event.sequence != expected:
                raise PersistenceError("journal stream sequence is not contiguous")
            cursors[event.stream_id] = event.sequence
            ids.add(event.event_id)
        if snapshot.revision == 0 and journal:
            raise PersistenceError("revision zero cannot have a journal")
        if snapshot.revision != 0 and last_revision != snapshot.revision:
            raise PersistenceError("snapshot revision does not match journal")
        if dict(snapshot.cursors) != cursors:
            raise PersistenceError("snapshot cursors do not match journal")
        if snapshot.journal_hash != _digest([event.to_dict() for event in journal]):
            raise PersistenceError("snapshot journal hash mismatch")

    def _index_journal(self) -> None:
        self._receipts = {}
        self._fingerprints = {}
        self._event_ids = {}
        for event in self._journal:
            key = (event.stream_id, event.sequence)
            self._fingerprints[key] = event.fingerprint()
            self._event_ids[event.event_id] = key
        for event in self._journal:
            receipt = TickReceipt("restored-" + str(event.revision), self._subject_id,
                                  "COMMITTED", event.revision, dict(self._cursors), (event,))
            self._receipts[(event.stream_id, event.sequence)] = receipt


UnifiedSubject = IntegratedSubject
Subject = IntegratedSubject

__all__ = [
    "EVENT_ROLES", "INPUT_SOURCES", "OUTPUT_SOURCES", "ExpressionIntent",
    "ExpressionReceipt", "IntegratedSubject", "PersistenceError", "SequenceError",
    "Subject", "SubjectError", "SubjectEvent", "SubjectSnapshot", "TickReceipt",
    "UnifiedSubject",
]
