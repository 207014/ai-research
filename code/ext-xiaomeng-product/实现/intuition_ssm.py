"""A small subject-owned state-space organ for trained fast reactions.

This organ is not a mind, planner, memory, or semantic interpreter. It only
maintains a continuous state and exposes prediction error to its subject. Its
parameters are trained in a shadow copy and can be promoted only by an
explicit subject-level evidence decision.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence


class SSMError(ValueError):
    """Base error for the state-space organ."""


class SSMSequenceError(SSMError):
    """A stream event is not contiguous or is a conflicting replay."""


class SSMBudgetError(SSMError):
    """The organ resource budget would be exceeded."""


class SSMPromotionError(SSMError):
    """A shadow promotion lacks valid subject evidence or CAS."""


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def _json_copy(value: Any) -> Any:
    try:
        return json.loads(json.dumps(_plain(value), sort_keys=True,
                                     ensure_ascii=False, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise SSMError("value is not JSON-safe") from exc


def _digest(value: Any) -> str:
    data = json.dumps(_plain(value), sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def _vector(value: Any, name: str, width: Optional[int] = None) -> tuple[float, ...]:
    if not isinstance(value, (list, tuple)):
        raise SSMError(f"{name} must be a numeric sequence")
    if width is not None and len(value) != width:
        raise SSMError(f"{name} width mismatch")
    result = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)) \
                or not math.isfinite(float(item)):
            raise SSMError(f"{name} contains a non-finite value")
        result.append(float(item))
    return tuple(result)


@dataclass(frozen=True, slots=True)
class SSMConfig:
    input_dim: int
    state_dim: int = 32
    decay: float = 0.95
    max_steps: int = 1_000_000
    max_params: int = 100_000
    max_state_values: int = 10_000_000

    def __post_init__(self) -> None:
        for name in ("input_dim", "state_dim", "max_steps", "max_params", "max_state_values"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise SSMError(f"{name} must be a positive integer")
        if not isinstance(self.decay, (int, float)) or not math.isfinite(float(self.decay)) \
                or not 0.0 < float(self.decay) < 1.0:
            raise SSMError("decay must be between 0 and 1")
        if self.input_dim * self.state_dim + self.state_dim * self.state_dim + self.state_dim > self.max_params:
            raise SSMBudgetError("parameter budget is too small")

    def to_dict(self) -> dict[str, Any]:
        return {"input_dim": self.input_dim, "state_dim": self.state_dim,
                "decay": self.decay, "max_steps": self.max_steps,
                "max_params": self.max_params, "max_state_values": self.max_state_values}


@dataclass(frozen=True, slots=True)
class SSMStep:
    source: str
    modality: str
    stream: str
    sequence: int
    subject_revision: int
    state: tuple[float, ...]
    prediction: tuple[float, ...]
    error: tuple[float, ...]
    replay: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {"source": self.source, "modality": self.modality, "stream": self.stream,
                "sequence": self.sequence, "subject_revision": self.subject_revision,
                "state": list(self.state), "prediction": list(self.prediction),
                "error": list(self.error), "replay": self.replay}


@dataclass(frozen=True, slots=True)
class SSMShadowEvaluation:
    """Hash-bound, candidate-specific shadow evidence awaiting promotion."""

    evaluation_id: str
    subject_id: str
    ssm_revision: int
    subject_revision: Optional[int]
    active_digest: str
    candidate_digest: str
    train_digest: str
    holdout_digest: str
    evidence_refs: tuple[str, ...]
    train_before: float
    train_after: float
    holdout_before: float
    holdout_after: float
    holdout_improved: bool
    consumed: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.subject_id, str) or not self.subject_id:
            raise SSMError("shadow evaluation subject_id is required")
        if isinstance(self.ssm_revision, bool) or not isinstance(self.ssm_revision, int) \
                or self.ssm_revision < 0:
            raise SSMError("shadow evaluation ssm_revision is invalid")
        if self.subject_revision is not None and (isinstance(self.subject_revision, bool)
                                                  or not isinstance(self.subject_revision, int)
                                                  or self.subject_revision < 0):
            raise SSMError("shadow evaluation subject_revision is invalid")
        for name in ("evaluation_id", "active_digest", "candidate_digest", "train_digest", "holdout_digest"):
            value = getattr(self, name)
            if not isinstance(value, str) or len(value) != 64 \
                    or any(char not in "0123456789abcdef" for char in value):
                raise SSMError(f"shadow evaluation {name} must be a sha256")
        refs = tuple(self.evidence_refs)
        if len(refs) < 2 or len(set(refs)) != len(refs) \
                or any(not isinstance(ref, str) or not ref for ref in refs):
            raise SSMError("shadow evaluation requires distinct evidence refs")
        object.__setattr__(self, "evidence_refs", refs)
        for name in ("train_before", "train_after", "holdout_before", "holdout_after"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) \
                    or not math.isfinite(float(value)) or float(value) < 0:
                raise SSMError(f"shadow evaluation {name} is invalid")
            object.__setattr__(self, name, float(value))
        if type(self.holdout_improved) is not bool or type(self.consumed) is not bool:
            raise SSMError("shadow evaluation flags must be bool")
        if self.evaluation_id != _digest(self.identity_content()):
            raise SSMError("shadow evaluation identity mismatch")

    def identity_content(self) -> dict[str, Any]:
        return {
            "subject_id": self.subject_id,
            "ssm_revision": self.ssm_revision,
            "subject_revision": self.subject_revision,
            "active_digest": self.active_digest,
            "candidate_digest": self.candidate_digest,
            "train_digest": self.train_digest,
            "holdout_digest": self.holdout_digest,
            "evidence_refs": list(self.evidence_refs),
            "train_before": self.train_before,
            "train_after": self.train_after,
            "holdout_before": self.holdout_before,
            "holdout_after": self.holdout_after,
            "holdout_improved": self.holdout_improved,
        }

    def to_dict(self) -> dict[str, Any]:
        return {"status": "SHADOW_CANDIDATE", "evaluation_id": self.evaluation_id,
                **self.identity_content(), "consumed": self.consumed}


@dataclass(frozen=True, slots=True)
class SSMSnapshot:
    schema: str
    subject_id: str
    config: Mapping[str, Any]
    active: Mapping[str, Any]
    shadow: Mapping[str, Any]
    hidden: tuple[float, ...]
    cursors: Mapping[str, int]
    event_fingerprints: Mapping[str, str]
    revision: int
    enabled: bool
    mode: str
    steps: int
    history: tuple[Mapping[str, Any], ...]
    evaluations: tuple[Mapping[str, Any], ...]
    pending_candidate: Optional[Mapping[str, Any]]
    promotion_history: tuple[Mapping[str, Any], ...]
    snapshot_hash: str

    def payload(self) -> dict[str, Any]:
        return {"schema": self.schema, "subject_id": self.subject_id,
                "config": _plain(self.config),
                "active": _plain(self.active), "shadow": _plain(self.shadow),
                "hidden": list(self.hidden), "cursors": _plain(self.cursors),
                "event_fingerprints": _plain(self.event_fingerprints),
                "revision": self.revision, "enabled": self.enabled, "mode": self.mode,
                "steps": self.steps, "history": _plain(self.history),
                "evaluations": _plain(self.evaluations),
                "pending_candidate": _plain(self.pending_candidate),
                "promotion_history": _plain(self.promotion_history)}

    def to_dict(self) -> dict[str, Any]:
        return {**self.payload(), "snapshot_hash": self.snapshot_hash}

    def verify(self) -> bool:
        return self.snapshot_hash == _digest(self.payload())


class IntuitionSSM:
    """Subject-owned fast-reaction state organ.

    ``observe`` is intentionally passive with respect to cognition: it returns
    a state/prediction/error observation and cannot choose a goal, action, or
    expression. The subject decides whether and how to use that observation.
    """

    SCHEMA = "intuition_ssm.v1"
    MODE = "fast_reaction_only"

    def __init__(self, config: SSMConfig, *, subject_id: str = "subject") -> None:
        if not isinstance(config, SSMConfig):
            raise TypeError("config must be SSMConfig")
        if not isinstance(subject_id, str) or not subject_id:
            raise SSMError("subject_id is required")
        self.config = config
        self.subject_id = subject_id
        self._active = self._initial_parameters()
        self._shadow = copy.deepcopy(self._active)
        self._hidden = [0.0] * config.state_dim
        self._cursors: dict[str, int] = {}
        self._fingerprints: dict[str, str] = {}
        self._revision = 0
        self._enabled = True
        self._steps = 0
        self._history: list[dict[str, Any]] = []
        self._evaluations: dict[str, SSMShadowEvaluation] = {}
        self._pending_candidate: Optional[dict[str, Any]] = None
        self._promotion_history: list[dict[str, Any]] = []

    def _initial_parameters(self) -> dict[str, Any]:
        # Deterministic small initialization; parameters are not semantic.
        scale = 1.0 / max(1, self.config.input_dim)
        return {
            "input_projection": [[scale if row == col % self.config.input_dim else 0.0
                                  for col in range(self.config.input_dim)]
                                 for row in range(self.config.state_dim)],
            "readout": [[1.0 if row == col else 0.0 for col in range(self.config.state_dim)]
                         for row in range(self.config.state_dim)],
            "decay": float(self.config.decay),
        }

    @property
    def revision(self) -> int:
        return self._revision

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def hidden(self) -> tuple[float, ...]:
        return tuple(self._hidden)

    def enable(self) -> None:
        self._enabled = True

    def disable(self) -> None:
        self._enabled = False

    def _event_parts(self, event: Any, vector: Any = None) -> tuple[tuple[float, ...], dict[str, Any]]:
        if isinstance(event, Mapping):
            metadata = dict(event.get("metadata", event))
            raw_vector = event.get("vector", event.get("values", vector))
        else:
            metadata = {}
            raw_vector = vector if vector is not None else event
        values = _vector(raw_vector, "input", self.config.input_dim)
        required = ("source", "modality", "stream", "sequence", "subject_revision")
        if any(key not in metadata for key in required):
            raise SSMError("event metadata is incomplete")
        if any(not isinstance(metadata[key], str) or not metadata[key] for key in required[:3]):
            raise SSMError("event source/modality/stream is invalid")
        for key in ("sequence", "subject_revision"):
            if isinstance(metadata[key], bool) or not isinstance(metadata[key], int) or metadata[key] < 0:
                raise SSMError(f"event {key} is invalid")
        return values, metadata

    def observe(self, event: Any, vector: Any = None) -> SSMStep:
        values, metadata = self._event_parts(event, vector)
        stream = metadata["stream"]
        sequence = metadata["sequence"]
        fingerprint = _digest({"vector": list(values), "metadata": metadata})
        key = f"{stream}:{sequence}"
        if key in self._fingerprints:
            if self._fingerprints[key] != fingerprint:
                raise SSMSequenceError("replayed sequence has different content")
            return SSMStep(metadata["source"], metadata["modality"], stream, sequence,
                           metadata["subject_revision"], tuple(self._hidden),
                           tuple(self._hidden), tuple(0.0 for _ in self._hidden), True)
        expected = self._cursors.get(stream, 0) + 1
        if sequence != expected:
            raise SSMSequenceError("stream sequence must be contiguous")
        if self._steps >= self.config.max_steps:
            raise SSMBudgetError("step budget exceeded")
        if not self._enabled:
            raise SSMError("intuition SSM is disabled")
        previous = tuple(self._hidden)
        next_hidden = self._transition(self._active, previous, values)
        prediction = self._predict(self._active, previous)
        error = tuple(next_hidden[i] - prediction[i] for i in range(self.config.state_dim))
        self._hidden = next_hidden
        self._cursors[stream] = sequence
        self._fingerprints[key] = fingerprint
        self._steps += 1
        self._revision += 1
        self._history.append({"revision": self._revision, "stream": stream,
                              "sequence": sequence, "error_norm": math.sqrt(sum(v * v for v in error))})
        if len(self._history) > 1024:
            self._history.pop(0)
        return SSMStep(metadata["source"], metadata["modality"], stream, sequence,
                       metadata["subject_revision"], tuple(next_hidden), tuple(prediction), error)

    def _transition(self, parameters: Mapping[str, Any], previous: Sequence[float],
                    values: Sequence[float]) -> tuple[float, ...]:
        return tuple(
            float(parameters["decay"]) * previous[row]
            + sum(parameters["input_projection"][row][col] * values[col]
                  for col in range(self.config.input_dim))
            for row in range(self.config.state_dim)
        )

    def _predict(self, parameters: Mapping[str, Any], previous: Sequence[float]) -> tuple[float, ...]:
        return tuple(
            sum(parameters["readout"][row][col] * previous[col]
                for col in range(self.config.state_dim))
            for row in range(self.config.state_dim)
        )

    def predict_next(self, vector: Sequence[float | int]) -> tuple[float, ...]:
        values = _vector(vector, "input", self.config.input_dim)
        return self._transition(self._active, self._hidden, values)

    def fit_shadow(self, sequence: Sequence[Any], holdout: Sequence[Any], *,
                   evidence_refs: Sequence[str], subject_revision: Optional[int] = None) -> SSMShadowEvaluation:
        """Fit one frozen-active candidate and retain it only after holdout gain."""
        if not self._enabled:
            raise SSMError("intuition SSM is disabled")
        if isinstance(sequence, (str, bytes)) or isinstance(holdout, (str, bytes)) \
                or not isinstance(sequence, Sequence) or not isinstance(holdout, Sequence) \
                or not sequence or not holdout:
            raise SSMError("independent train and holdout sequences are required")
        if isinstance(evidence_refs, (str, bytes)) or not isinstance(evidence_refs, Sequence):
            raise SSMError("independent evidence refs are required")
        refs = tuple(evidence_refs)
        if len(refs) < 2 or len(set(refs)) != len(refs) \
                or any(not isinstance(ref, str) or not ref for ref in refs):
            raise SSMError("independent evidence refs are required")
        if subject_revision is not None and (isinstance(subject_revision, bool)
                                             or not isinstance(subject_revision, int)
                                             or subject_revision < 0):
            raise SSMError("subject_revision is invalid")
        train, train_items = self._fit_sequence(sequence)
        test, holdout_items = self._fit_sequence(holdout)
        train_digest, holdout_digest = _digest(train_items), _digest(holdout_items)
        if train_digest == holdout_digest or set(_digest(item) for item in train_items) \
                & set(_digest(item) for item in holdout_items):
            raise SSMError("train and holdout evidence overlap")
        if self._pending_candidate is not None:
            raise SSMError("a holdout-improved shadow candidate is awaiting promotion")
        active = copy.deepcopy(self._active)
        candidate = copy.deepcopy(active)
        train_before = self._sequence_loss(active, train)
        self._fit_candidate(candidate, train)
        train_after = self._sequence_loss(candidate, train)
        holdout_before = self._sequence_loss(active, test)
        holdout_after = self._sequence_loss(candidate, test)
        active_digest, candidate_digest = _digest(active), _digest(candidate)
        improved = holdout_after < holdout_before and candidate_digest != active_digest
        identity = {
            "subject_id": self.subject_id, "ssm_revision": self._revision,
            "subject_revision": subject_revision, "active_digest": active_digest,
            "candidate_digest": candidate_digest, "train_digest": train_digest,
            "holdout_digest": holdout_digest, "evidence_refs": list(refs),
            "train_before": train_before, "train_after": train_after,
            "holdout_before": holdout_before, "holdout_after": holdout_after,
            "holdout_improved": improved,
        }
        evaluation = SSMShadowEvaluation(evaluation_id=_digest(identity), **identity)
        self._evaluations[evaluation.evaluation_id] = evaluation
        if improved:
            self._pending_candidate = {"evaluation_id": evaluation.evaluation_id,
                                       "parameters": candidate}
        return evaluation

    def _fit_sequence(self, sequence: Sequence[Any]) -> tuple[list[tuple[tuple[float, ...], tuple[float, ...]]], list[dict[str, Any]]]:
        items: list[tuple[tuple[float, ...], tuple[float, ...]]] = []
        canonical: list[dict[str, Any]] = []
        for item in sequence:
            values, target = self._fit_item(item)
            items.append((values, target))
            canonical.append({"vector": list(values), "target": list(target)})
        return items, canonical

    def _fit_item(self, item: Any) -> tuple[tuple[float, ...], tuple[float, ...]]:
        if not isinstance(item, Mapping):
            raise SSMError("fit item must be a mapping")
        if set(item) != {"vector", "target"}:
            raise SSMError("fit item contains unsupported fields")
        values = _vector(item.get("vector"), "vector", self.config.input_dim)
        target = _vector(item.get("target"), "target", self.config.state_dim)
        return values, target

    def _fit_candidate(self, candidate: dict[str, Any], train: Sequence[tuple[tuple[float, ...], tuple[float, ...]]]) -> None:
        rate = 0.05
        previous = tuple(0.0 for _ in range(self.config.state_dim))
        for values, target in train:
            prediction = self._predict(candidate, previous)
            for row in range(self.config.state_dim):
                residual = target[row] - prediction[row]
                for col in range(self.config.state_dim):
                    candidate["readout"][row][col] += rate * residual * previous[col]
            previous = self._transition(candidate, previous, values)

    def _sequence_loss(self, parameters: Mapping[str, Any],
                       items: Sequence[tuple[tuple[float, ...], tuple[float, ...]]]) -> float:
        """Mean squared online prediction error over one frozen parameter path."""
        previous = tuple(0.0 for _ in range(self.config.state_dim))
        total = 0.0
        count = 0
        for values, target in items:
            prediction = self._predict(parameters, previous)
            total += sum((prediction[row] - target[row]) ** 2
                         for row in range(self.config.state_dim))
            count += self.config.state_dim
            previous = self._transition(parameters, previous, values)
        return total / max(1, count)

    def promote_shadow(self, evaluation_id: str, *, ssm_revision: int) -> dict[str, Any]:
        """Promote exactly the unconsumed, holdout-improved shadow evidence record."""
        if not self._enabled:
            raise SSMPromotionError("intuition SSM is disabled")
        if not isinstance(evaluation_id, str) or len(evaluation_id) != 64:
            raise SSMPromotionError("evaluation_id must be a sha256")
        if isinstance(ssm_revision, bool) or not isinstance(ssm_revision, int) \
                or ssm_revision != self._revision:
            raise SSMPromotionError("SSM revision CAS mismatch")
        evaluation = self._evaluations.get(evaluation_id)
        if evaluation is None:
            raise SSMPromotionError("unknown shadow evaluation")
        if evaluation.consumed:
            for promotion in self._promotion_history:
                if promotion["evaluation_id"] == evaluation_id:
                    return _json_copy(promotion)
            raise SSMPromotionError("consumed evaluation has no promotion record")
        pending = self._pending_candidate
        if pending is None or pending.get("evaluation_id") != evaluation_id:
            raise SSMPromotionError("shadow candidate is not current")
        if evaluation.ssm_revision != self._revision or not evaluation.holdout_improved:
            raise SSMPromotionError("shadow evaluation is not eligible")
        candidate = pending.get("parameters")
        if not isinstance(candidate, Mapping) or _digest(candidate) != evaluation.candidate_digest:
            raise SSMPromotionError("shadow candidate evidence mismatch")
        before = _digest(self._active)
        if before != evaluation.active_digest:
            raise SSMPromotionError("active parameter evidence mismatch")
        self._active = copy.deepcopy(dict(candidate))
        self._shadow = copy.deepcopy(self._active)
        self._revision += 1
        consumed = replace(evaluation, consumed=True)
        self._evaluations[evaluation_id] = consumed
        self._pending_candidate = None
        promotion = {"status": "PROMOTED", "evaluation_id": evaluation_id,
                     "ssm_revision_before": evaluation.ssm_revision,
                     "revision": self._revision, "active_before": before,
                     "active_after": _digest(self._active),
                     "evidence_refs": list(evaluation.evidence_refs), "mode": self.MODE}
        self._promotion_history.append(promotion)
        return _json_copy(promotion)

    def rollback(self, snapshot: SSMSnapshot) -> None:
        restored = self.from_snapshot(snapshot)
        if restored.subject_id != self.subject_id or restored.config != self.config:
            raise SSMError("rollback snapshot identity mismatch")
        self._active = restored._active
        self._shadow = restored._shadow
        self._hidden = restored._hidden
        self._cursors = restored._cursors
        self._fingerprints = restored._fingerprints
        self._revision = restored._revision
        self._enabled = restored._enabled
        self._steps = restored._steps
        self._history = restored._history
        self._evaluations = restored._evaluations
        self._pending_candidate = restored._pending_candidate
        self._promotion_history = restored._promotion_history

    def snapshot(self) -> SSMSnapshot:
        payload = {"schema": self.SCHEMA, "subject_id": self.subject_id,
                   "config": self.config.to_dict(),
                   "active": copy.deepcopy(self._active),
                   "shadow": copy.deepcopy(self._shadow),
                   "hidden": list(self._hidden),
                   "cursors": dict(self._cursors),
                   "event_fingerprints": dict(self._fingerprints),
                   "revision": self._revision,
                   "enabled": self._enabled, "mode": self.MODE, "steps": self._steps,
                   "history": tuple(copy.deepcopy(self._history)),
                   "evaluations": tuple(item.to_dict() for _, item in sorted(self._evaluations.items())),
                   "pending_candidate": copy.deepcopy(self._pending_candidate),
                   "promotion_history": tuple(copy.deepcopy(self._promotion_history))}
        return SSMSnapshot(**payload, snapshot_hash=_digest(payload))

    @staticmethod
    def _validated_parameters(value: Any, config: SSMConfig, name: str) -> dict[str, Any]:
        if not isinstance(value, Mapping) or set(value) != {"input_projection", "readout", "decay"}:
            raise SSMError(f"{name} parameters are malformed")
        projection = value.get("input_projection")
        readout = value.get("readout")
        if not isinstance(projection, list) or not isinstance(readout, list) \
                or len(projection) != config.state_dim or len(readout) != config.state_dim:
            raise SSMError(f"{name} parameter dimensions are invalid")
        clean_projection = [_vector(row, f"{name}.input_projection", config.input_dim)
                            for row in projection]
        clean_readout = [_vector(row, f"{name}.readout", config.state_dim) for row in readout]
        decay = value.get("decay")
        if isinstance(decay, bool) or not isinstance(decay, (int, float)) \
                or not math.isfinite(float(decay)) or not 0.0 < float(decay) < 1.0:
            raise SSMError(f"{name} decay is invalid")
        return {"input_projection": [list(row) for row in clean_projection],
                "readout": [list(row) for row in clean_readout], "decay": float(decay)}

    @classmethod
    def from_snapshot(cls, snapshot: SSMSnapshot | Mapping[str, Any]) -> "IntuitionSSM":
        fields = {"schema", "subject_id", "config", "active", "shadow", "hidden", "cursors",
                  "event_fingerprints", "revision", "enabled", "mode", "steps", "history",
                  "evaluations", "pending_candidate", "promotion_history", "snapshot_hash"}
        if isinstance(snapshot, Mapping):
            if set(snapshot) != fields:
                raise SSMError("snapshot fields are invalid")
            try:
                snapshot = SSMSnapshot(
                    schema=snapshot["schema"], subject_id=snapshot["subject_id"], config=snapshot["config"],
                    active=snapshot["active"], shadow=snapshot["shadow"], hidden=tuple(snapshot["hidden"]),
                    cursors=snapshot["cursors"], event_fingerprints=snapshot["event_fingerprints"],
                    revision=snapshot["revision"], enabled=snapshot["enabled"], mode=snapshot["mode"],
                    steps=snapshot["steps"], history=tuple(snapshot["history"]),
                    evaluations=tuple(snapshot["evaluations"]), pending_candidate=snapshot["pending_candidate"],
                    promotion_history=tuple(snapshot["promotion_history"]), snapshot_hash=snapshot["snapshot_hash"])
            except (KeyError, TypeError) as exc:
                raise SSMError("snapshot is malformed") from exc
        if not isinstance(snapshot, SSMSnapshot) or not snapshot.verify():
            raise SSMError("snapshot hash mismatch")
        if snapshot.schema != cls.SCHEMA or snapshot.mode != cls.MODE:
            raise SSMError("unsupported SSM snapshot")
        if not isinstance(snapshot.subject_id, str) or not snapshot.subject_id:
            raise SSMError("snapshot subject identity is invalid")
        config = SSMConfig(**dict(snapshot.config))
        if isinstance(snapshot.revision, bool) or not isinstance(snapshot.revision, int) or snapshot.revision < 0 \
                or isinstance(snapshot.steps, bool) or not isinstance(snapshot.steps, int) \
                or snapshot.steps < 0 or snapshot.steps > config.max_steps or type(snapshot.enabled) is not bool:
            raise SSMError("snapshot counters are invalid")
        active = cls._validated_parameters(snapshot.active, config, "active")
        shadow = cls._validated_parameters(snapshot.shadow, config, "shadow")
        hidden = list(_vector(snapshot.hidden, "hidden", config.state_dim))
        if not isinstance(snapshot.cursors, Mapping) or not isinstance(snapshot.event_fingerprints, Mapping):
            raise SSMError("snapshot stream state is invalid")
        cursors: dict[str, int] = {}
        for key, value in snapshot.cursors.items():
            if not isinstance(key, str) or not key or isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise SSMError("snapshot cursor is invalid")
            cursors[key] = value
        fingerprints: dict[str, str] = {}
        for key, value in snapshot.event_fingerprints.items():
            if not isinstance(key, str) or not key or not isinstance(value, str) or len(value) != 64:
                raise SSMError("snapshot fingerprint is invalid")
            fingerprints[key] = value
        if len(hidden) + len(cursors) + len(fingerprints) > config.max_state_values:
            raise SSMBudgetError("snapshot state budget exceeded")
        if not isinstance(snapshot.history, tuple) or len(snapshot.history) > 1024 \
                or any(not isinstance(item, Mapping) for item in snapshot.history):
            raise SSMError("snapshot history is invalid")
        evaluations: dict[str, SSMShadowEvaluation] = {}
        if not isinstance(snapshot.evaluations, tuple):
            raise SSMError("snapshot evaluations are invalid")
        for raw in snapshot.evaluations:
            if not isinstance(raw, Mapping):
                raise SSMError("snapshot evaluation is invalid")
            payload = dict(raw)
            if payload.pop("status", None) != "SHADOW_CANDIDATE":
                raise SSMError("snapshot evaluation status is invalid")
            evaluation = SSMShadowEvaluation(**payload)
            if evaluation.subject_id != snapshot.subject_id or evaluation.evaluation_id in evaluations:
                raise SSMError("snapshot evaluation identity is invalid")
            evaluations[evaluation.evaluation_id] = evaluation
        pending = snapshot.pending_candidate
        if pending is not None:
            if not isinstance(pending, Mapping) or set(pending) != {"evaluation_id", "parameters"}:
                raise SSMError("snapshot pending candidate is invalid")
            pending_id = pending.get("evaluation_id")
            evaluation = evaluations.get(pending_id)
            parameters = cls._validated_parameters(pending.get("parameters"), config, "pending")
            if evaluation is None or evaluation.consumed or not evaluation.holdout_improved \
                    or _digest(parameters) != evaluation.candidate_digest:
                raise SSMError("snapshot pending candidate evidence is invalid")
            pending = {"evaluation_id": pending_id, "parameters": parameters}
        if not isinstance(snapshot.promotion_history, tuple) \
                or any(not isinstance(item, Mapping) for item in snapshot.promotion_history):
            raise SSMError("snapshot promotion history is invalid")
        promotions = [_json_copy(item) for item in snapshot.promotion_history]
        consumed_ids = {item.get("evaluation_id") for item in promotions}
        if any(not evaluation.consumed and evaluation.evaluation_id in consumed_ids
               for evaluation in evaluations.values()):
            raise SSMError("snapshot promotion history conflicts with evaluation")
        organ = cls(config, subject_id=snapshot.subject_id)
        organ._active, organ._shadow, organ._hidden = active, shadow, hidden
        organ._cursors, organ._fingerprints = cursors, fingerprints
        organ._revision, organ._enabled, organ._steps = snapshot.revision, snapshot.enabled, snapshot.steps
        organ._history, organ._evaluations = [_json_copy(item) for item in snapshot.history], evaluations
        organ._pending_candidate, organ._promotion_history = pending, promotions
        return organ

    def save(self, path: str | os.PathLike[str]) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        data = json.dumps(self.snapshot().to_dict(), sort_keys=True,
                          ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        fd, temporary = tempfile.mkstemp(prefix=f".{target.name}.", dir=str(target.parent))
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(data); stream.flush(); os.fsync(stream.fileno())
            os.replace(temporary, target)
        finally:
            if os.path.exists(temporary): os.unlink(temporary)

    @classmethod
    def restore(cls, path: str | os.PathLike[str], subject_id: str = "restored") -> "IntuitionSSM":
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            organ = cls.from_snapshot(data)
            if organ.subject_id != subject_id:
                raise SSMError("subject identity mismatch")
            return organ
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
            if isinstance(exc, SSMError): raise
            raise SSMError("cannot restore SSM snapshot") from exc


__all__ = ["IntuitionSSM", "SSMConfig", "SSMStep", "SSMSnapshot", "SSMShadowEvaluation",
           "SSMError", "SSMSequenceError", "SSMBudgetError", "SSMPromotionError"]
