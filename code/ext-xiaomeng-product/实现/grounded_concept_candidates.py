"""Evidence-bound candidate concepts from explicit multimodal paths.

All supplied paths and references are opaque.  This module does not decode
text, assign semantic labels, inspect an environment, or infer rules.  A
candidate is strengthened only by verified screen-action outcomes from
independent episodes.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Any

import numpy as np

from cognitive_contracts import EvidenceStatus, LifecycleStatus, VerificationStatus
from evidence_lifecycle import EvidenceCandidate, EvidenceLifecycle, EvidenceRecord


def _ref(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    if not value.strip():
        raise ValueError(f"{name} cannot be empty")
    return value


def _refs(value: Any, name: str, *, required: bool = False) -> tuple[str, ...]:
    if value is None:
        if required:
            raise ValueError(f"{name} is required")
        return ()
    if isinstance(value, str):
        values = (value,)
    elif isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        values = tuple(value)
    else:
        raise TypeError(f"{name} must be a reference or sequence of references")
    if not values and required:
        raise ValueError(f"{name} cannot be empty")
    return tuple(_ref(item, f"{name}[{index}]") for index, item in enumerate(values))


def _path(value: Any, name: str) -> tuple[str, ...]:
    """Copy a path without splitting, parsing, or deduplicating its tokens."""
    return _refs(value, name, required=True)


def _unique(values: Sequence[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(values))


def _status(value: Any, name: str, default: str | None = None) -> str:
    if value is None:
        if default is None:
            raise ValueError(f"{name} is required")
        value = default
    raw = getattr(value, "value", value)
    if not isinstance(raw, str):
        raise TypeError(f"{name} must be a status string or enum")
    normalized = raw.strip().upper()
    if not normalized:
        raise ValueError(f"{name} cannot be empty")
    return normalized


def _freeze(value: Any, name: str = "context") -> Any:
    """Deep-copy JSON-like data into immutable tuples/mapping proxies."""
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{name} must contain finite numbers")
        return value
    if isinstance(value, np.generic):
        return _freeze(value.item(), name)
    if isinstance(value, np.ndarray):
        array = np.asarray(value)
        if not np.isfinite(array).all():
            raise ValueError(f"{name} must contain finite numbers")
        copied = np.array(array, copy=True, order="C")
        copied.setflags(write=False)
        return copied
    if isinstance(value, Mapping):
        copied: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"{name} keys must be strings")
            copied[key] = _freeze(item, f"{name}.{key}")
        return MappingProxyType(copied)
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item, f"{name}[{index}]") for index, item in enumerate(value))
    raise TypeError(f"{name} contains unsupported type {type(value).__name__}")


def _canonical(value: Any) -> Any:
    """Build deterministic JSON-shaped data for opaque identity hashing."""
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, np.ndarray):
        array = np.ascontiguousarray(value)
        return {
            "dtype": str(array.dtype),
            "shape": tuple(int(item) for item in array.shape),
            "sha256": hashlib.sha256(array.tobytes()).hexdigest(),
        }
    if isinstance(value, np.generic):
        return _canonical(value.item())
    if isinstance(value, Mapping):
        return {str(key): _canonical(value[key]) for key in sorted(value)}
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    return value


def _digest(value: Any) -> str:
    payload = json.dumps(
        _canonical(value),
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _visual(value: Any) -> np.ndarray:
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise TypeError("visual_signature must be numeric") from exc
    if array.ndim == 0 or array.size == 0:
        raise ValueError("visual_signature cannot be empty")
    if not np.isfinite(array).all():
        raise ValueError("visual_signature must contain finite values")
    copied = np.array(array, dtype=np.float64, copy=True, order="C")
    copied.setflags(write=False)
    return copied


def stable_candidate_id(
    written_symbol_path: Sequence[str] | str,
    acoustic_unit_path: Sequence[str] | str,
    visual_signature: Any,
    user_pointer_ref: str,
    action_refs: Sequence[str] | str | None = None,
    *,
    context: Mapping[str, Any] | None = None,
) -> str:
    """Return a stable ID from modality signatures and non-episode context.

    ``action_refs`` is accepted for call-site compatibility and validated as
    an opaque reference path, but intentionally does not enter identity:
    actions and outcomes are episode evidence, not concept identity.
    """
    identity = {
        "written_symbol_path": _path(written_symbol_path, "written_symbol_path"),
        "acoustic_unit_path": _path(acoustic_unit_path, "acoustic_unit_path"),
        "visual_signature": _visual(visual_signature),
        "user_pointer_ref": _ref(user_pointer_ref, "user_pointer_ref"),
        "context": _freeze(context or {}),
    }
    if action_refs is not None:
        _refs(action_refs, "action_refs", required=True)
    return f"grounded-candidate-{_digest(identity)[:32]}"


@dataclass(frozen=True)
class GroundedConceptEvidence:
    """Immutable evidence entry retaining polarity and episode provenance."""

    record: EvidenceRecord
    polarity: str
    frame_refs: tuple[str, ...]
    outcome_refs: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.record, EvidenceRecord):
            raise TypeError("record must be an EvidenceRecord")
        polarity = _ref(self.polarity, "polarity").upper()
        if polarity not in {"POSITIVE", "CONFLICT"}:
            raise ValueError("polarity must be POSITIVE or CONFLICT")
        object.__setattr__(self, "polarity", polarity)
        object.__setattr__(self, "frame_refs", _refs(self.frame_refs, "frame_refs"))
        object.__setattr__(self, "outcome_refs", _refs(self.outcome_refs, "outcome_refs"))

    @property
    def evidence_ref(self) -> str:
        return self.record.evidence_ref

    @property
    def episode_id(self) -> str:
        return self.record.episode_id


@dataclass(frozen=True)
class GroundedConceptCandidate:
    """Immutable snapshot of one candidate and its complete evidence history."""

    candidate_id: str
    written_symbol_path: tuple[str, ...]
    acoustic_unit_path: tuple[str, ...]
    visual_signature: np.ndarray
    frame_refs: tuple[str, ...]
    user_pointer_ref: str
    action_ref: str
    action_refs: tuple[str, ...]
    outcome_refs: tuple[str, ...]
    evidence: tuple[EvidenceRecord, ...]
    conflicting_evidence: tuple[EvidenceRecord, ...]
    status: LifecycleStatus
    context: Mapping[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(self, "candidate_id", _ref(self.candidate_id, "candidate_id"))
        object.__setattr__(self, "written_symbol_path", _path(self.written_symbol_path, "written_symbol_path"))
        object.__setattr__(self, "acoustic_unit_path", _path(self.acoustic_unit_path, "acoustic_unit_path"))
        object.__setattr__(self, "frame_refs", _refs(self.frame_refs, "frame_refs"))
        object.__setattr__(self, "user_pointer_ref", _ref(self.user_pointer_ref, "user_pointer_ref"))
        object.__setattr__(self, "action_ref", _ref(self.action_ref, "action_ref"))
        object.__setattr__(self, "action_refs", _refs(self.action_refs, "action_refs", required=True))
        object.__setattr__(self, "outcome_refs", _refs(self.outcome_refs, "outcome_refs", required=True))
        if not isinstance(self.evidence, tuple) or any(not isinstance(item, EvidenceRecord) for item in self.evidence):
            raise TypeError("evidence must be a tuple of EvidenceRecord instances")
        if not isinstance(self.conflicting_evidence, tuple) or any(
            not isinstance(item, EvidenceRecord) for item in self.conflicting_evidence
        ):
            raise TypeError("conflicting_evidence must be a tuple of EvidenceRecord instances")
        object.__setattr__(self, "status", LifecycleStatus.validate(self.status))
        if not isinstance(self.context, Mapping):
            raise TypeError("context must be a mapping")
        object.__setattr__(self, "context", _freeze(self.context))
        object.__setattr__(self, "visual_signature", _visual(self.visual_signature))

    @property
    def lifecycle(self) -> LifecycleStatus:
        return self.status

    @property
    def symbol_path(self) -> tuple[str, ...]:
        return self.written_symbol_path

    @property
    def unit_path(self) -> tuple[str, ...]:
        return self.acoustic_unit_path

    @property
    def positive_evidence(self) -> tuple[EvidenceRecord, ...]:
        return self.evidence

    @property
    def conflicts(self) -> tuple[EvidenceRecord, ...]:
        return self.conflicting_evidence

    @property
    def counterfactual_evidence(self) -> tuple[EvidenceRecord, ...]:
        return self.conflicting_evidence

    @property
    def frame_ref(self) -> str:
        return self.frame_refs[0]

    @property
    def episode_ids(self) -> tuple[str, ...]:
        return _unique(tuple(item.episode_id for item in self.evidence + self.conflicting_evidence))

    @property
    def is_verified(self) -> bool:
        return self.status is LifecycleStatus.VERIFIED

    def to_dict(self) -> dict[str, Any]:
        def record_to_dict(record: EvidenceRecord) -> dict[str, Any]:
            return {
                "evidence_ref": record.evidence_ref,
                "episode_id": record.episode_id,
                "action_id": record.action_id,
                "modality": record.modality,
                "mono_ns": record.mono_ns,
            }

        return {
            "candidate_id": self.candidate_id,
            "written_symbol_path": list(self.written_symbol_path),
            "acoustic_unit_path": list(self.acoustic_unit_path),
            "visual_signature": _canonical(self.visual_signature),
            "frame_refs": list(self.frame_refs),
            "user_pointer_ref": self.user_pointer_ref,
            "action_ref": self.action_ref,
            "action_refs": list(self.action_refs),
            "outcome_refs": list(self.outcome_refs),
            "evidence": [record_to_dict(item) for item in self.evidence],
            "conflicting_evidence": [record_to_dict(item) for item in self.conflicting_evidence],
            "status": self.status.value,
            "context": _canonical(self.context),
        }


@dataclass
class _CandidateState:
    written_symbol_path: tuple[str, ...]
    acoustic_unit_path: tuple[str, ...]
    visual_signature: np.ndarray
    user_pointer_ref: str
    action_ref: str
    action_refs: list[str]
    context: Mapping[str, Any]
    frame_refs: list[str]
    outcome_refs: list[str]
    evidence: list[GroundedConceptEvidence]
    conflicting_evidence: list[GroundedConceptEvidence]


class GroundedConceptCandidateGraph:
    """Accumulate explicit multimodal candidates behind an evidence gate."""

    def __init__(
        self,
        lifecycle: EvidenceLifecycle | None = None,
        *,
        shadow_evidence: int = 2,
        verified_evidence: int = 3,
    ) -> None:
        if lifecycle is not None and (shadow_evidence != 2 or verified_evidence != 3):
            raise ValueError("provide lifecycle or thresholds, not both")
        self._lifecycle = lifecycle or EvidenceLifecycle(
            shadow_evidence=shadow_evidence,
            verified_evidence=verified_evidence,
        )
        self._states: dict[str, _CandidateState] = {}

    @property
    def lifecycle(self) -> EvidenceLifecycle:
        return self._lifecycle

    @staticmethod
    def candidate_id_for(
        written_symbol_path: Sequence[str] | str,
        acoustic_unit_path: Sequence[str] | str,
        visual_signature: Any,
        user_pointer_ref: str,
        action_refs: Sequence[str] | str,
        *,
        context: Mapping[str, Any] | None = None,
    ) -> str:
        return stable_candidate_id(
            written_symbol_path,
            acoustic_unit_path,
            visual_signature,
            user_pointer_ref,
            action_refs,
            context=context,
        )

    def add_observation(
        self,
        written_symbol_path: Sequence[str] | str,
        acoustic_unit_path: Sequence[str] | str,
        visual_signature: Any,
        frame_ref: str,
        user_pointer_ref: str,
        action_ref: Sequence[str] | str | None = None,
        outcome_ref: Sequence[str] | str | None = None,
        episode_id: str | None = None,
        *,
        frame_refs: Sequence[str] | str | None = None,
        action_refs: Sequence[str] | str | None = None,
        outcome_refs: Sequence[str] | str | None = None,
        outcome: Any | None = None,
        outcome_status: str | VerificationStatus | None = None,
        evidence_status: str | EvidenceStatus | None = None,
        evidence_refs: Sequence[str] | str | None = None,
        context: Mapping[str, Any] | None = None,
        environment_id: str | None = None,
        mono_ns: int | None = None,
        screen_action_verified: bool | None = None,
        conflict: bool = False,
        conflicting: bool | None = None,
        counterfactual: bool | None = None,
    ) -> GroundedConceptCandidate | None:
        """Record an observation, returning ``None`` for rejected outcomes.

        Positive records require ``VERIFIED`` plus ``ACTION_VERIFIED``.  A
        ``FAILED`` outcome is retained as counterfactual evidence and places
        the candidate in terminal quarantine.  ``UNVERIFIED`` and
        ``INCONCLUSIVE`` outcomes never create a node.
        """
        symbols = _path(written_symbol_path, "written_symbol_path")
        units = _path(acoustic_unit_path, "acoustic_unit_path")
        visual = _visual(visual_signature)
        primary_frame = _ref(frame_ref, "frame_ref")
        frames = _refs(frame_refs, "frame_refs")
        frames = _unique((primary_frame,) + frames)
        pointer = _ref(user_pointer_ref, "user_pointer_ref")
        episode = _ref(episode_id, "episode_id") if episode_id is not None else None
        if conflicting is not None:
            conflict = bool(conflicting)
        if counterfactual is not None:
            conflict = bool(counterfactual)

        actions = _refs(action_ref, "action_ref")
        actions = actions + _refs(action_refs, "action_refs")
        actions = _unique(actions)
        outcomes = _refs(outcome_ref, "outcome_ref")
        outcomes = outcomes + _refs(outcome_refs, "outcome_refs")
        outcomes = _unique(outcomes)
        supplied_evidence_refs = _refs(evidence_refs, "evidence_refs")

        actual_environment = environment_id
        actual_action: str | None = None
        actual_outcome: str | None = None
        actual_mono_ns: int | None = None
        outcome_evidence_refs: tuple[str, ...] = ()
        if outcome is not None:
            actual_environment = getattr(outcome, "environment_id", actual_environment)
            actual_action = getattr(outcome, "action_id", None)
            actual_outcome = getattr(outcome, "outcome_id", None)
            outcome_status = getattr(outcome, "verification_status", outcome_status)
            evidence_status = getattr(outcome, "evidence_status", evidence_status)
            outcome_evidence_refs = _refs(getattr(outcome, "evidence_refs", None), "outcome.evidence_refs")
            observation_after = getattr(outcome, "observation_after", None)
            actual_mono_ns = getattr(observation_after, "mono_ns", None)
            if actual_environment is not None:
                actual_environment = _ref(actual_environment, "outcome.environment_id")
            if actual_action is not None:
                actual_action = _ref(actual_action, "outcome.action_id")
                if actions and actual_action not in actions:
                    raise ValueError("action_ref does not match outcome.action_id")
                actions = _unique((actual_action,) + actions)
            if actual_outcome is not None:
                actual_outcome = _ref(actual_outcome, "outcome.outcome_id")
                if outcomes and actual_outcome not in outcomes:
                    raise ValueError("outcome_ref does not match outcome.outcome_id")
                outcomes = _unique((actual_outcome,) + outcomes)

        if not actions:
            raise ValueError("action_ref or action_refs is required")
        if not outcomes:
            raise ValueError("outcome_ref or outcome_refs is required")
        if episode is None:
            raise ValueError("episode_id is required")
        if outcome is not None and (
            actual_environment is None or "screen" not in actual_environment.casefold()
        ):
            return None
        if actual_environment is not None and "screen" not in actual_environment.casefold():
            return None
        if screen_action_verified is False:
            return None
        # Ref-only submissions must explicitly attest to the screen-action
        # boundary, unless their explicit environment reference supplies it.
        if (
            outcome is None
            and screen_action_verified is not True
            and (actual_environment is None or "screen" not in actual_environment.casefold())
        ):
            return None

        verification = _status(outcome_status, "outcome_status", "UNVERIFIED")
        evidence_kind = _status(
            evidence_status,
            "evidence_status",
            "ACTION_VERIFIED" if verification == VerificationStatus.VERIFIED.value else "INCONCLUSIVE",
        )
        # The explicit status pair is the screen-action evidence boundary for
        # ref-only callers; an Outcome object is checked above for screen scope.
        positive = (
            verification == VerificationStatus.VERIFIED.value
            and evidence_kind == EvidenceStatus.ACTION_VERIFIED.value
            and not conflict
        )
        is_conflict = conflict or verification == VerificationStatus.FAILED.value
        if verification in {
            VerificationStatus.UNVERIFIED.value,
            VerificationStatus.INCONCLUSIVE.value,
        }:
            return None
        if not positive and not is_conflict:
            return None

        context_frozen = _freeze(context or {})
        candidate_id = stable_candidate_id(
            symbols,
            units,
            visual,
            pointer,
            actions,
            context=context_frozen,
        )
        state = self._states.get(candidate_id)
        if state is None:
            state = _CandidateState(
                written_symbol_path=symbols,
                acoustic_unit_path=units,
                visual_signature=visual,
                user_pointer_ref=pointer,
                action_ref=actions[0],
                action_refs=list(actions),
                context=context_frozen,
                frame_refs=[],
                outcome_refs=[],
                evidence=[],
                conflicting_evidence=[],
            )
            self._states[candidate_id] = state

        lifecycle_before = self._lifecycle.get(candidate_id)
        if positive and lifecycle_before is not None and lifecycle_before.status is LifecycleStatus.QUARANTINED:
            return self._snapshot(candidate_id)

        for frame in frames:
            if frame not in state.frame_refs:
                state.frame_refs.append(frame)
        for action in actions:
            if action not in state.action_refs:
                state.action_refs.append(action)
        for ref in outcomes:
            if ref not in state.outcome_refs:
                state.outcome_refs.append(ref)

        resolved_mono_ns = mono_ns if mono_ns is not None else actual_mono_ns
        if resolved_mono_ns is None:
            resolved_mono_ns = 0
        if isinstance(resolved_mono_ns, bool) or not isinstance(resolved_mono_ns, int) or resolved_mono_ns < 0:
            raise ValueError("mono_ns must be a non-negative integer")

        all_evidence_refs = _unique(supplied_evidence_refs + outcome_evidence_refs)
        payload = {
            "candidate_id": candidate_id,
            "episode_id": episode,
            "action_refs": actions,
            "outcome_refs": outcomes,
            "evidence_refs": all_evidence_refs,
            "frame_refs": frames,
            "visual_signature": visual,
            "polarity": "positive" if positive else "conflict",
        }
        evidence_ref = "grounded-" + ("positive-" if positive else "conflict-") + _digest(payload)[:40]
        record = EvidenceRecord(
            evidence_ref=evidence_ref,
            episode_id=episode,
            action_id=actions[0],
            modality="screen_action" if positive else "screen_action_conflict",
            mono_ns=resolved_mono_ns,
        )
        grounded = GroundedConceptEvidence(
            record=record,
            polarity="POSITIVE" if positive else "CONFLICT",
            frame_refs=frames,
            outcome_refs=outcomes,
        )

        if positive:
            # EvidenceLifecycle independently enforces one record per episode.
            if episode not in {item.record.episode_id for item in state.evidence}:
                self._lifecycle.record(candidate_id, record)
                state.evidence.append(grounded)
        else:
            if record.evidence_ref not in {item.record.evidence_ref for item in state.conflicting_evidence}:
                state.conflicting_evidence.append(grounded)
            self._lifecycle.quarantine(candidate_id)
        return self._snapshot(candidate_id)

    # Pipeline-friendly names all preserve the same fail-closed behavior.
    ingest = add_observation
    observe = add_observation
    record = add_observation
    record_observation = add_observation
    add_candidate = add_observation
    add = add_observation

    def _snapshot(self, candidate_id: str) -> GroundedConceptCandidate:
        state = self._states[candidate_id]
        lifecycle_candidate: EvidenceCandidate | None = self._lifecycle.get(candidate_id)
        status = lifecycle_candidate.status if lifecycle_candidate is not None else LifecycleStatus.CANDIDATE
        return GroundedConceptCandidate(
            candidate_id=candidate_id,
            written_symbol_path=state.written_symbol_path,
            acoustic_unit_path=state.acoustic_unit_path,
            visual_signature=state.visual_signature,
            frame_refs=tuple(state.frame_refs),
            user_pointer_ref=state.user_pointer_ref,
            action_ref=state.action_ref,
            action_refs=tuple(state.action_refs),
            outcome_refs=tuple(state.outcome_refs),
            evidence=tuple(item.record for item in state.evidence),
            conflicting_evidence=tuple(item.record for item in state.conflicting_evidence),
            status=status,
            context=state.context,
        )

    def get(self, candidate_id: str) -> GroundedConceptCandidate | None:
        candidate_id = _ref(candidate_id, "candidate_id")
        return self._snapshot(candidate_id) if candidate_id in self._states else None

    get_candidate = get

    def candidates(self) -> tuple[GroundedConceptCandidate, ...]:
        return tuple(self._snapshot(candidate_id) for candidate_id in sorted(self._states))

    all_candidates = candidates

    @property
    def nodes(self) -> tuple[GroundedConceptCandidate, ...]:
        return self.candidates()

    def __len__(self) -> int:
        return len(self._states)

    def to_dict(self) -> dict[str, Any]:
        return {"candidates": [candidate.to_dict() for candidate in self.candidates()]}


# Compatibility aliases keep the public concept names explicit without adding
# alternate implementations or mutable record types.
GroundedConceptGraph = GroundedConceptCandidateGraph
ConceptCandidateGraph = GroundedConceptCandidateGraph
GroundedCandidate = GroundedConceptCandidate
CandidateConcept = GroundedConceptCandidate
CandidateRecord = GroundedConceptCandidate


__all__ = [
    "CandidateConcept",
    "CandidateRecord",
    "ConceptCandidateGraph",
    "GroundedConceptCandidate",
    "GroundedConceptCandidateGraph",
    "GroundedConceptEvidence",
    "GroundedConceptGraph",
    "GroundedCandidate",
    "stable_candidate_id",
]
