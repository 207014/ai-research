"""Candidate-specific, read-only numeric ablation evidence for language growth.

This module never interprets opaque language units. It evaluates an explicitly
provided COMPOSE candidate only as a stable numeric intervention over caller-
provided numeric episodes. It does not mutate a subject, SSM, graph, or growth
engine.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from typing import Any, Mapping, Sequence


class AblationError(ValueError):
    """Ablation input or evidence is malformed."""


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    return value


def _digest(value: Any) -> str:
    try:
        encoded = json.dumps(_plain(value), ensure_ascii=False, sort_keys=True,
                             separators=(",", ":"), allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise AblationError("ablation value is not JSON-safe") from exc
    return hashlib.sha256(encoded).hexdigest()


def _sha256(value: Any, name: str) -> str:
    if not isinstance(value, str) or len(value) != 64 \
            or any(char not in "0123456789abcdef" for char in value):
        raise AblationError(f"{name} must be a lowercase sha256")
    return value


def _vector(value: Any, name: str) -> tuple[float, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or not value:
        raise AblationError(f"{name} must be a non-empty numeric sequence")
    result = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)) \
                or not math.isfinite(float(item)):
            raise AblationError(f"{name} contains a non-finite value")
        result.append(float(item))
    return tuple(result)


@dataclass(frozen=True, slots=True)
class AblationEpisode:
    """One frozen numeric episode; text remains outside this evidence object."""

    episode_id: str
    context_id: str
    content_sha256: str
    vector: tuple[float, ...]
    target: tuple[float, ...]

    def __post_init__(self) -> None:
        _sha256(self.episode_id, "episode_id")
        _sha256(self.context_id, "context_id")
        _sha256(self.content_sha256, "content_sha256")
        vector = _vector(self.vector, "vector")
        target = _vector(self.target, "target")
        if len(vector) != len(target):
            raise AblationError("vector and target widths must match")
        object.__setattr__(self, "vector", vector)
        object.__setattr__(self, "target", target)

    def content(self) -> dict[str, Any]:
        return {"episode_id": self.episode_id, "context_id": self.context_id,
                "content_sha256": self.content_sha256, "vector": list(self.vector),
                "target": list(self.target)}

    @property
    def fingerprint(self) -> str:
        return _digest(self.content())


@dataclass(frozen=True, slots=True)
class ComposeAblationRecord:
    """Hash-bound paired holdout evidence for exactly one COMPOSE candidate."""

    report_hash: str
    candidate_id: str
    candidate_digest: str
    model_digest: str
    graph_digest: str
    train_digest: str
    holdout_digest: str
    evidence_refs: tuple[str, ...]
    train_episode_ids: tuple[str, ...]
    holdout_episode_ids: tuple[str, ...]
    baseline_errors: tuple[float, ...]
    intervention_errors: tuple[float, ...]
    mean_baseline_error: float
    mean_intervention_error: float
    mean_prediction_improvement: float
    intervention_scale: float

    def __post_init__(self) -> None:
        for name in ("report_hash", "candidate_id", "candidate_digest", "model_digest", "graph_digest",
                     "train_digest", "holdout_digest"):
            _sha256(getattr(self, name), name)
        refs = tuple(self.evidence_refs)
        if len(refs) < 2 or len(set(refs)) != len(refs) \
                or any(not isinstance(ref, str) or not ref for ref in refs):
            raise AblationError("ablation evidence refs must be distinct")
        object.__setattr__(self, "evidence_refs", refs)
        for name in ("train_episode_ids", "holdout_episode_ids"):
            values = tuple(getattr(self, name))
            if not values or len(set(values)) != len(values):
                raise AblationError(f"{name} must be non-empty and unique")
            for value in values:
                _sha256(value, name)
            object.__setattr__(self, name, values)
        if set(self.train_episode_ids) & set(self.holdout_episode_ids):
            raise AblationError("train and holdout episode IDs overlap")
        baseline = tuple(float(value) for value in self.baseline_errors)
        intervention = tuple(float(value) for value in self.intervention_errors)
        if len(baseline) != len(self.holdout_episode_ids) or len(intervention) != len(baseline):
            raise AblationError("holdout error count mismatch")
        for value in (*baseline, *intervention, self.mean_baseline_error,
                      self.mean_intervention_error, self.mean_prediction_improvement,
                      self.intervention_scale):
            if not math.isfinite(float(value)):
                raise AblationError("ablation metric must be finite")
        if any(value < 0.0 for value in (*baseline, *intervention,
                                         self.mean_baseline_error, self.mean_intervention_error)):
            raise AblationError("ablation error must be non-negative")
        object.__setattr__(self, "baseline_errors", baseline)
        object.__setattr__(self, "intervention_errors", intervention)
        payload = self.identity_content()
        if self.report_hash != _digest(payload):
            raise AblationError("ablation report hash mismatch")

    def identity_content(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id, "candidate_digest": self.candidate_digest,
            "model_digest": self.model_digest, "graph_digest": self.graph_digest,
            "train_digest": self.train_digest, "holdout_digest": self.holdout_digest,
            "evidence_refs": list(self.evidence_refs),
            "train_episode_ids": list(self.train_episode_ids),
            "holdout_episode_ids": list(self.holdout_episode_ids),
            "baseline_errors": list(self.baseline_errors),
            "intervention_errors": list(self.intervention_errors),
            "mean_baseline_error": self.mean_baseline_error,
            "mean_intervention_error": self.mean_intervention_error,
            "mean_prediction_improvement": self.mean_prediction_improvement,
            "intervention_scale": self.intervention_scale,
        }

    def to_dict(self) -> dict[str, Any]:
        return {"report_hash": self.report_hash, **self.identity_content()}


class ComposeAblationEvaluator:
    """Fit a candidate-only numeric intervention and measure paired holdout loss."""

    def evaluate(self, *, candidate_id: str, source_unit_ids: Sequence[str],
                 train: Sequence[AblationEpisode], holdout: Sequence[AblationEpisode],
                 model_digest: str, graph_digest: str, evidence_refs: Sequence[str]) -> ComposeAblationRecord:
        _sha256(candidate_id, "candidate_id")
        if isinstance(source_unit_ids, (str, bytes)) or not isinstance(source_unit_ids, Sequence) \
                or len(source_unit_ids) < 2:
            raise AblationError("COMPOSE candidate requires at least two source unit IDs")
        source_ids = tuple(_sha256(value, "source_unit_id") for value in source_unit_ids)
        if len(set(source_ids)) != len(source_ids):
            raise AblationError("source unit IDs must be distinct")
        _sha256(model_digest, "model_digest")
        _sha256(graph_digest, "graph_digest")
        if isinstance(train, (str, bytes)) or isinstance(holdout, (str, bytes)) \
                or not isinstance(train, Sequence) or not isinstance(holdout, Sequence) \
                or not train or not holdout:
            raise AblationError("independent train and holdout episodes are required")
        train_items = tuple(train)
        holdout_items = tuple(holdout)
        if any(not isinstance(item, AblationEpisode) for item in (*train_items, *holdout_items)):
            raise AblationError("ablation inputs must be frozen episodes")
        width = len(train_items[0].vector)
        if any(len(item.vector) != width for item in (*train_items, *holdout_items)):
            raise AblationError("episode vector widths must agree")
        self._check_independence(train_items, holdout_items)
        refs = tuple(evidence_refs)
        if len(refs) < 2 or len(set(refs)) != len(refs) \
                or any(not isinstance(ref, str) or not ref for ref in refs):
            raise AblationError("ablation evidence refs must be distinct")
        candidate_digest = _digest({"candidate_id": candidate_id, "source_unit_ids": list(source_ids)})
        direction = self._direction(candidate_digest, width)
        scale = self._fit_scale(direction, train_items)
        baseline = tuple(self._squared_error(item.vector, item.target) for item in holdout_items)
        intervention = tuple(self._squared_error(
            tuple(value + scale * delta for value, delta in zip(item.vector, direction)), item.target
        ) for item in holdout_items)
        mean_baseline = sum(baseline) / len(baseline)
        mean_intervention = sum(intervention) / len(intervention)
        payload = {
            "candidate_id": candidate_id, "candidate_digest": candidate_digest,
            "model_digest": model_digest, "graph_digest": graph_digest,
            "train_digest": _digest([item.content() for item in train_items]),
            "holdout_digest": _digest([item.content() for item in holdout_items]),
            "evidence_refs": list(refs),
            "train_episode_ids": [item.episode_id for item in train_items],
            "holdout_episode_ids": [item.episode_id for item in holdout_items],
            "baseline_errors": list(baseline), "intervention_errors": list(intervention),
            "mean_baseline_error": mean_baseline, "mean_intervention_error": mean_intervention,
            "mean_prediction_improvement": mean_baseline - mean_intervention,
            "intervention_scale": scale,
        }
        return ComposeAblationRecord(report_hash=_digest(payload), **payload)

    @staticmethod
    def _check_independence(train: Sequence[AblationEpisode], holdout: Sequence[AblationEpisode]) -> None:
        train_ids = {item.episode_id for item in train}
        holdout_ids = {item.episode_id for item in holdout}
        if len(train_ids) != len(train) or len(holdout_ids) != len(holdout) \
                or train_ids & holdout_ids:
            raise AblationError("episode identities are not independent")
        train_content = {item.content_sha256 for item in train}
        holdout_content = {item.content_sha256 for item in holdout}
        if train_content & holdout_content:
            raise AblationError("train and holdout content overlap")
        train_contexts = {item.context_id for item in train}
        holdout_contexts = {item.context_id for item in holdout}
        if train_contexts & holdout_contexts:
            raise AblationError("train and holdout contexts overlap")

    @staticmethod
    def _direction(candidate_digest: str, width: int) -> tuple[float, ...]:
        raw = bytes.fromhex(candidate_digest)
        return tuple((raw[index % len(raw)] / 255.0) * 2.0 - 1.0 for index in range(width))

    @staticmethod
    def _fit_scale(direction: Sequence[float], train: Sequence[AblationEpisode]) -> float:
        numerator = denominator = 0.0
        for item in train:
            for baseline, target, delta in zip(item.vector, item.target, direction):
                numerator += (target - baseline) * delta
                denominator += delta * delta
        return numerator / denominator if denominator else 0.0

    @staticmethod
    def _squared_error(prediction: Sequence[float], target: Sequence[float]) -> float:
        return sum((actual - expected) ** 2 for actual, expected in zip(prediction, target)) / len(prediction)


__all__ = ["AblationError", "AblationEpisode", "ComposeAblationEvaluator", "ComposeAblationRecord"]
