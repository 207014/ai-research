"""Bounded, structure-only growth of opaque language-unit candidates.

The engine observes ordered activity units and records only bounded structural
statistics.  It does not assign meanings to strings and never mutates a
DigitalNeuronGraph until an evidence-gated proposal is explicitly submitted.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from types import MappingProxyType
from typing import Any, Mapping, Sequence

from digital_neuron_graph import DigitalNeuronGraph


OPERATIONS = frozenset({"COMPOSE", "SPLIT", "MERGE", "RETIRE"})
STATUSES = frozenset({"CANDIDATE", "SHADOW", "VERIFIED", "RETIRED", "QUARANTINED"})
_SCHEMA_VERSION = 2


class LanguageGrowthError(ValueError):
    """Base class for rejected growth requests."""


class GrowthValidationError(LanguageGrowthError):
    pass


class GrowthBudgetExceeded(LanguageGrowthError):
    pass


class GrowthRevisionConflict(LanguageGrowthError):
    pass


def _json_value(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise GrowthValidationError("non-finite value")
        return value
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise GrowthValidationError("mapping keys must be strings")
            result[key] = _json_value(item)
        return result
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    raise GrowthValidationError(f"value is not JSON-safe: {type(value).__name__}")


def _canonical(value: Any) -> str:
    return json.dumps(_json_value(value), ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _text(value: Any, name: str, *, maximum: int | None = None) -> str:
    if not isinstance(value, str) or not value:
        raise GrowthValidationError(f"{name} must be a non-empty string")
    if maximum is not None and len(value.encode("utf-8")) > maximum:
        raise GrowthValidationError(f"{name} exceeds bounded length")
    return value


def _number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise GrowthValidationError(f"{name} must be finite numeric")
    if float(value) < 0:
        raise GrowthValidationError(f"{name} must be non-negative")
    return float(value)


def _tuple_of_text(value: Any, name: str) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise GrowthValidationError(f"{name} must be a sequence")
    return tuple(_text(item, f"{name} item") for item in value)


def _unit_id(subject_id: str, opaque_unit: str) -> str:
    # Existing graph IDs can pass through, while arbitrary activity units get
    # subject-scoped stable IDs.  No interpretation is performed.
    if len(opaque_unit) == 64 and all(char in "0123456789abcdef" for char in opaque_unit):
        return opaque_unit
    return _digest({"subject_id": subject_id, "opaque_unit": opaque_unit})


def _bounded_payload(value: str, maximum_bytes: int) -> str:
    if len(value.encode("utf-8")) <= maximum_bytes:
        return value
    return "sha256:" + hashlib.sha256(value.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ActivityEpisode:
    subject_id: str
    episode_id: str
    stream_id: str
    ordered_units: tuple[str, ...]
    context_id: str
    prediction_error_before: float
    prediction_error_after: float
    encoding_cost_before: float
    encoding_cost_after: float
    evidence_ref: str

    def __post_init__(self) -> None:
        for name in ("subject_id", "episode_id", "stream_id", "context_id", "evidence_ref"):
            _text(getattr(self, name), name, maximum=256)
        units = _tuple_of_text(self.ordered_units, "ordered_units")
        if not units:
            raise GrowthValidationError("ordered_units must not be empty")
        object.__setattr__(self, "ordered_units", units)
        for name in (
            "prediction_error_before", "prediction_error_after",
            "encoding_cost_before", "encoding_cost_after",
        ):
            object.__setattr__(self, name, _number(getattr(self, name), name))

    def content(self) -> dict[str, Any]:
        return {
            "subject_id": self.subject_id,
            "episode_id": self.episode_id,
            "stream_id": self.stream_id,
            "ordered_units": list(self.ordered_units),
            "context_id": self.context_id,
            "prediction_error_before": self.prediction_error_before,
            "prediction_error_after": self.prediction_error_after,
            "encoding_cost_before": self.encoding_cost_before,
            "encoding_cost_after": self.encoding_cost_after,
            "evidence_ref": self.evidence_ref,
        }

    @property
    def fingerprint(self) -> str:
        return _digest(self.content())

    @property
    def independent_id(self) -> str:
        return _digest({
            "subject_id": self.subject_id,
            "episode_id": self.episode_id,
            "stream_id": self.stream_id,
        })


@dataclass(frozen=True)
class LanguageUnitCandidate:
    candidate_id: str
    subject_id: str
    operation: str
    source_unit_ids: tuple[str, ...]
    opaque_payload: tuple[str, ...]
    parent_ids: tuple[str, ...]
    child_ids: tuple[str, ...]
    posterior: float
    stability: float
    evidence_refs: tuple[str, ...]
    support: tuple[str, ...]
    counterexamples: tuple[str, ...]
    holdout: tuple[str, ...]
    status: str
    independent_episodes: int
    independent_contexts: int
    prediction_error_improvement: float
    encoding_cost_improvement: float

    def __post_init__(self) -> None:
        _text(self.subject_id, "subject_id")
        operation = _text(self.operation, "operation").upper()
        if operation not in OPERATIONS:
            raise GrowthValidationError("unsupported operation")
        object.__setattr__(self, "operation", operation)
        for name in (
            "source_unit_ids", "opaque_payload", "parent_ids", "child_ids",
            "evidence_refs", "support", "counterexamples", "holdout",
        ):
            object.__setattr__(self, name, _tuple_of_text(getattr(self, name), name))
        if self.status not in STATUSES:
            raise GrowthValidationError("unsupported status")
        for name in ("posterior", "stability"):
            number = _number(getattr(self, name), name)
            if number > 1.0:
                raise GrowthValidationError(f"{name} must be <= 1")
            object.__setattr__(self, name, number)
        if not isinstance(self.independent_episodes, int) or self.independent_episodes < 0:
            raise GrowthValidationError("independent_episodes must be non-negative integer")
        if not isinstance(self.independent_contexts, int) or self.independent_contexts < 0:
            raise GrowthValidationError("independent_contexts must be non-negative integer")
        for name in ("prediction_error_improvement", "encoding_cost_improvement"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise GrowthValidationError(f"{name} must be finite numeric")
        if self.candidate_id != _digest(self.identity_content()):
            raise GrowthValidationError("candidate_id does not match stable sha256 identity")

    def identity_content(self) -> dict[str, Any]:
        return {
            "subject_id": self.subject_id,
            "operation": self.operation,
            "source_unit_ids": list(self.source_unit_ids),
            "opaque_payload": list(self.opaque_payload),
            "parent_ids": list(self.parent_ids),
            "child_ids": list(self.child_ids),
        }

    def as_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id, **self.identity_content(),
            "posterior": self.posterior, "stability": self.stability,
            "evidence_refs": list(self.evidence_refs), "support": list(self.support),
            "counterexamples": list(self.counterexamples), "holdout": list(self.holdout),
            "status": self.status, "independent_episodes": self.independent_episodes,
            "independent_contexts": self.independent_contexts,
            "prediction_error_improvement": self.prediction_error_improvement,
            "encoding_cost_improvement": self.encoding_cost_improvement,
        }


@dataclass(frozen=True)
class GrowthProposal:
    proposal_id: str
    candidate_id: str
    subject_id: str
    operation: str
    source_unit_ids: tuple[str, ...]
    opaque_payload: tuple[str, ...]
    parent_ids: tuple[str, ...]
    child_ids: tuple[str, ...]
    posterior: float
    stability: float
    evidence_refs: tuple[str, ...]
    support: tuple[str, ...]
    counterexamples: tuple[str, ...]
    holdout: tuple[str, ...]
    status: str
    graph_parent_revision: int
    holdout_improvement: float

    def __post_init__(self) -> None:
        _text(self.candidate_id, "candidate_id")
        _text(self.subject_id, "subject_id")
        operation = _text(self.operation, "operation").upper()
        if operation not in OPERATIONS:
            raise GrowthValidationError("unsupported operation")
        object.__setattr__(self, "operation", operation)
        for name in (
            "source_unit_ids", "opaque_payload", "parent_ids", "child_ids",
            "evidence_refs", "support", "counterexamples", "holdout",
        ):
            object.__setattr__(self, name, _tuple_of_text(getattr(self, name), name))
        if self.status not in STATUSES:
            raise GrowthValidationError("unsupported status")
        if not isinstance(self.graph_parent_revision, int) or self.graph_parent_revision < 0:
            raise GrowthValidationError("graph_parent_revision must be non-negative integer")
        for name in ("posterior", "stability"):
            value = _number(getattr(self, name), name)
            if value > 1.0:
                raise GrowthValidationError(f"{name} must be <= 1")
            object.__setattr__(self, name, value)
        if not math.isfinite(float(self.holdout_improvement)):
            raise GrowthValidationError("holdout_improvement must be finite")
        if self.proposal_id != _digest(self.identity_content()):
            raise GrowthValidationError("proposal_id does not match stable sha256 identity")

    def identity_content(self) -> dict[str, Any]:
        # Status is deliberately excluded so lifecycle changes retain identity.
        return {
            "candidate_id": self.candidate_id, "subject_id": self.subject_id,
            "operation": self.operation, "source_unit_ids": list(self.source_unit_ids),
            "opaque_payload": list(self.opaque_payload), "parent_ids": list(self.parent_ids),
            "child_ids": list(self.child_ids), "posterior": self.posterior,
            "stability": self.stability, "evidence_refs": list(self.evidence_refs),
            "support": list(self.support), "counterexamples": list(self.counterexamples),
            "holdout": list(self.holdout), "graph_parent_revision": self.graph_parent_revision,
            "holdout_improvement": self.holdout_improvement,
        }

    def as_dict(self) -> dict[str, Any]:
        return {"proposal_id": self.proposal_id, **self.identity_content(), "status": self.status}


@dataclass
class _CandidateStats:
    operation: str
    source_unit_ids: tuple[str, ...]
    opaque_payload: tuple[str, ...]
    parent_ids: tuple[str, ...] = ()
    child_ids: tuple[str, ...] = ()
    episodes: set[str] = field(default_factory=set)
    contexts: set[str] = field(default_factory=set)
    evidence_refs: set[str] = field(default_factory=set)
    support: set[str] = field(default_factory=set)
    counterexamples: set[str] = field(default_factory=set)
    holdout: set[str] = field(default_factory=set)
    error_delta_sum: float = 0.0
    encoding_delta_sum: float = 0.0
    positive_count: int = 0
    status: str = "CANDIDATE"

    def identity(self, subject_id: str) -> dict[str, Any]:
        return {
            "subject_id": subject_id, "operation": self.operation,
            "source_unit_ids": list(self.source_unit_ids),
            "opaque_payload": list(self.opaque_payload),
            "parent_ids": list(self.parent_ids), "child_ids": list(self.child_ids),
        }

    def candidate_id(self, subject_id: str) -> str:
        return _digest(self.identity(subject_id))

    def as_dict(self) -> dict[str, Any]:
        return {
            "operation": self.operation, "source_unit_ids": list(self.source_unit_ids),
            "opaque_payload": list(self.opaque_payload), "parent_ids": list(self.parent_ids),
            "child_ids": list(self.child_ids), "episodes": sorted(self.episodes),
            "contexts": sorted(self.contexts), "evidence_refs": sorted(self.evidence_refs),
            "support": sorted(self.support), "counterexamples": sorted(self.counterexamples),
            "holdout": sorted(self.holdout), "error_delta_sum": self.error_delta_sum,
            "encoding_delta_sum": self.encoding_delta_sum, "positive_count": self.positive_count,
            "status": self.status,
        }


@dataclass(frozen=True)
class LanguageGrowthSnapshot:
    schema_version: int
    subject_id: str
    revision: int
    config: Mapping[str, Any]
    budgets: Mapping[str, int]
    episode_fingerprints: tuple[str, ...]
    episode_identities: Mapping[str, str]
    counts: Mapping[str, int]
    candidates: tuple[Mapping[str, Any], ...]
    proposals: tuple[Mapping[str, Any], ...]
    unit_statistics: Mapping[str, Any]
    submitted: Mapping[str, str]
    compose_ablations: Mapping[str, Mapping[str, Any]]
    snapshot_hash: str

    def __post_init__(self) -> None:
        if self.schema_version != _SCHEMA_VERSION:
            raise GrowthValidationError("unsupported snapshot schema")
        _text(self.subject_id, "subject_id")
        if not isinstance(self.revision, int) or self.revision < 0:
            raise GrowthValidationError("snapshot revision must be non-negative integer")
        object.__setattr__(self, "config", MappingProxyType(dict(self.config)))
        object.__setattr__(self, "budgets", MappingProxyType(dict(self.budgets)))
        object.__setattr__(self, "episode_fingerprints", tuple(self.episode_fingerprints))
        object.__setattr__(self, "episode_identities", MappingProxyType(dict(self.episode_identities)))
        object.__setattr__(self, "counts", MappingProxyType(dict(self.counts)))
        object.__setattr__(self, "candidates", tuple(MappingProxyType(dict(x)) for x in self.candidates))
        object.__setattr__(self, "proposals", tuple(MappingProxyType(dict(x)) for x in self.proposals))
        object.__setattr__(self, "unit_statistics", MappingProxyType(dict(self.unit_statistics)))
        object.__setattr__(self, "submitted", MappingProxyType(dict(self.submitted)))
        object.__setattr__(self, "compose_ablations", MappingProxyType({
            str(candidate_id): MappingProxyType(dict(record))
            for candidate_id, record in self.compose_ablations.items()
        }))
        _text(self.snapshot_hash, "snapshot_hash")

    def content(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version, "subject_id": self.subject_id,
            "revision": self.revision, "config": dict(self.config), "budgets": dict(self.budgets),
            "episode_fingerprints": list(self.episode_fingerprints),
            "episode_identities": dict(self.episode_identities), "counts": dict(self.counts),
            "candidates": [dict(item) for item in self.candidates],
            "proposals": [dict(item) for item in self.proposals],
            "unit_statistics": dict(self.unit_statistics), "submitted": dict(self.submitted),
            "compose_ablations": {key: dict(value) for key, value in self.compose_ablations.items()},
        }

    def as_dict(self) -> dict[str, Any]:
        return {**self.content(), "snapshot_hash": self.snapshot_hash}

    def verify(self) -> bool:
        return self.snapshot_hash == _digest(self.content())


class LanguageGrowthEngine:
    """Collect bounded structural evidence and emit graph-gated proposals."""

    schema_version = _SCHEMA_VERSION

    def __init__(
        self, *, subject_id: str, max_span: int = 4,
        min_independent_episodes: int = 3, min_stability: float = 0.6,
        min_holdout_improvement: float = 0.01, min_counterfactual_evidence: int = 1,
        min_replaceable_contexts: int = 2, max_episode_fingerprints: int = 10000,
        max_candidates: int = 2000, max_proposals: int = 1000,
        max_units_per_episode: int = 512, max_tracked_units: int = 4096,
        max_evidence_per_candidate: int = 64, max_opaque_unit_bytes: int = 96,
    ) -> None:
        self.subject_id = _text(subject_id, "subject_id", maximum=256)
        integer_config = {
            "max_span": max_span, "min_independent_episodes": min_independent_episodes,
            "min_counterfactual_evidence": min_counterfactual_evidence,
            "min_replaceable_contexts": min_replaceable_contexts,
        }
        if any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in integer_config.values()):
            raise GrowthValidationError("integer thresholds must be positive")
        if max_span < 2:
            raise GrowthValidationError("max_span must be at least 2")
        for name, value in (("min_stability", min_stability), ("min_holdout_improvement", min_holdout_improvement)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or float(value) < 0:
                raise GrowthValidationError(f"{name} must be finite and non-negative")
        if float(min_stability) > 1:
            raise GrowthValidationError("min_stability must be <= 1")
        self._config: dict[str, Any] = {
            **integer_config, "min_stability": float(min_stability),
            "min_holdout_improvement": float(min_holdout_improvement),
        }
        self._budgets = {
            "max_episode_fingerprints": max_episode_fingerprints,
            "max_candidates": max_candidates, "max_proposals": max_proposals,
            "max_units_per_episode": max_units_per_episode,
            "max_tracked_units": max_tracked_units,
            "max_evidence_per_candidate": max_evidence_per_candidate,
            "max_opaque_unit_bytes": max_opaque_unit_bytes,
        }
        if any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in self._budgets.values()):
            raise GrowthValidationError("budgets must be positive integers")
        self._revision = 0
        self._episode_fingerprints: set[str] = set()
        self._episode_identities: dict[str, str] = {}
        self._stats: dict[str, _CandidateStats] = {}
        self._proposals: dict[str, GrowthProposal] = {}
        self._submitted: dict[str, str] = {}
        self._compose_ablations: dict[str, dict[str, Any]] = {}
        # unit_id -> {payload, episodes, contexts: context_hash -> signature -> episode markers}
        self._unit_stats: dict[str, dict[str, Any]] = {}
        self._counts = {"accepted_episodes": 0, "duplicate_episodes": 0, "candidate_observations": 0}

    @property
    def revision(self) -> int:
        return self._revision

    @property
    def budgets(self) -> Mapping[str, int]:
        return MappingProxyType(dict(self._budgets))

    @property
    def counts(self) -> Mapping[str, int]:
        return MappingProxyType(dict(self._counts))

    @property
    def candidates(self) -> tuple[LanguageUnitCandidate, ...]:
        return tuple(self._materialize(stats) for _, stats in sorted(self._stats.items()))

    @property
    def proposals(self) -> tuple[GrowthProposal, ...]:
        return tuple(self._proposals[key] for key in sorted(self._proposals))

    def candidate(self, candidate_id: str) -> LanguageUnitCandidate | None:
        stats = self._stats.get(candidate_id)
        return None if stats is None else self._materialize(stats)

    def proposal(self, proposal_id: str) -> GrowthProposal | None:
        return self._proposals.get(proposal_id)

    def _materialize(self, stats: _CandidateStats) -> LanguageUnitCandidate:
        total = len(stats.episodes)
        candidate_id = stats.candidate_id(self.subject_id)
        if stats.operation == "COMPOSE":
            posterior = 1.0 if total else 0.0
            stability = min(1.0, total / self._config["min_independent_episodes"])
        else:
            posterior = stats.positive_count / total if total else 0.0
            stability = min(1.0, total / self._config["min_independent_episodes"]) * posterior
        status = stats.status
        if status == "CANDIDATE" and total >= self._config["min_independent_episodes"]:
            status = "SHADOW"
        return LanguageUnitCandidate(
            candidate_id=candidate_id, subject_id=self.subject_id,
            operation=stats.operation, source_unit_ids=stats.source_unit_ids,
            opaque_payload=stats.opaque_payload, parent_ids=stats.parent_ids,
            child_ids=stats.child_ids, posterior=posterior, stability=stability,
            evidence_refs=tuple(sorted(stats.evidence_refs)), support=tuple(sorted(stats.support)),
            counterexamples=tuple(sorted(stats.counterexamples)), holdout=tuple(sorted(stats.holdout)),
            status=status, independent_episodes=total, independent_contexts=len(stats.contexts),
            prediction_error_improvement=stats.error_delta_sum / total if total else 0.0,
            encoding_cost_improvement=stats.encoding_delta_sum / total if total else 0.0,
        )

    def add_episode(self, activity: ActivityEpisode) -> tuple[LanguageUnitCandidate, ...]:
        if not isinstance(activity, ActivityEpisode):
            raise GrowthValidationError("activity must be ActivityEpisode")
        if activity.subject_id != self.subject_id:
            raise GrowthValidationError("subject identity mismatch")
        if len(activity.ordered_units) > self._budgets["max_units_per_episode"]:
            raise GrowthBudgetExceeded("episode unit budget exceeded")
        identity, fingerprint = activity.independent_id, activity.fingerprint
        previous = self._episode_identities.get(identity)
        if previous is not None:
            if previous != fingerprint:
                raise GrowthValidationError("episode identity was reused with different content")
            return ()
        if len(self._episode_fingerprints) >= self._budgets["max_episode_fingerprints"]:
            raise GrowthBudgetExceeded("episode fingerprint budget exceeded")

        unit_ids = tuple(_unit_id(self.subject_id, item) for item in activity.ordered_units)
        payloads = tuple(_bounded_payload(item, self._budgets["max_opaque_unit_bytes"]) for item in activity.ordered_units)
        context_hash = _digest({"subject_id": self.subject_id, "context_id": activity.context_id})
        evidence = _bounded_payload(activity.evidence_ref, 256)
        error_delta = activity.prediction_error_before - activity.prediction_error_after
        encoding_delta = activity.encoding_cost_before - activity.encoding_cost_after
        combined_positive = (error_delta + encoding_delta) / 2.0 > 0

        # Build all new identities before mutation so capacity rejection is side-effect free.
        observations: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {}
        for width in range(2, min(self._config["max_span"], len(unit_ids)) + 1):
            for start in range(0, len(unit_ids) - width + 1):
                source_ids = unit_ids[start:start + width]
                opaque = payloads[start:start + width]
                identity_content = {
                    "subject_id": self.subject_id, "operation": "COMPOSE",
                    "source_unit_ids": list(source_ids), "opaque_payload": list(opaque),
                    "parent_ids": list(source_ids), "child_ids": [],
                }
                observations[_digest(identity_content)] = (source_ids, opaque)
        new_count = sum(1 for key in observations if key not in self._stats)
        if len(self._stats) + new_count > self._budgets["max_candidates"]:
            raise GrowthBudgetExceeded("candidate budget exceeded")
        if len(set(self._unit_stats) | set(unit_ids)) > self._budgets["max_tracked_units"]:
            raise GrowthBudgetExceeded("tracked unit budget exceeded")

        self._episode_fingerprints.add(fingerprint)
        self._episode_identities[identity] = fingerprint
        self._counts["accepted_episodes"] += 1
        self._revision += 1

        for index, unit_id in enumerate(unit_ids):
            left = unit_ids[index - 1] if index else "BOUNDARY"
            right = unit_ids[index + 1] if index + 1 < len(unit_ids) else "BOUNDARY"
            signature = _digest({"left": left, "right": right})
            record = self._unit_stats.setdefault(unit_id, {
                "payload": payloads[index], "episodes": set(), "contexts": {},
            })
            record["episodes"].add(identity)
            modes = record["contexts"].setdefault(context_hash, {})
            modes.setdefault(signature, set()).add(identity)

        observed_ids = set(observations)
        for candidate_id, stats in self._stats.items():
            if stats.operation != "COMPOSE" or candidate_id in observed_ids:
                continue
            # A counterfactual is structural: all source units occurred, but not
            # as this exact ordered adjacent span.
            if all(source in unit_ids for source in stats.source_unit_ids):
                marker = _digest({"candidate_id": candidate_id, "episode": identity, "kind": "non-adjacent"})
                self._bounded_add(stats.counterexamples, marker)

        changed: list[LanguageUnitCandidate] = []
        for candidate_id, (source_ids, opaque) in observations.items():
            stats = self._stats.get(candidate_id)
            if stats is None:
                stats = _CandidateStats("COMPOSE", source_ids, opaque, parent_ids=source_ids)
                for other_id, other in self._stats.items():
                    if (
                        other.operation == "COMPOSE"
                        and other.source_unit_ids != source_ids
                        and sorted(other.source_unit_ids) == sorted(source_ids)
                    ):
                        for prior_episode in other.episodes:
                            marker = _digest({
                                "candidate_id": candidate_id, "episode": prior_episode,
                                "kind": "alternative-order",
                            })
                            self._bounded_add(stats.counterexamples, marker)
                self._stats[candidate_id] = stats
            if identity in stats.episodes:
                continue
            stats.episodes.add(identity)
            stats.contexts.add(context_hash)
            self._bounded_add(stats.evidence_refs, evidence)
            self._bounded_add(stats.support, identity)
            self._bounded_add(stats.holdout, _digest({"candidate_id": candidate_id, "episode": identity, "kind": "holdout"}))
            stats.error_delta_sum += error_delta
            stats.encoding_delta_sum += encoding_delta
            stats.positive_count += int(combined_positive)
            self._counts["candidate_observations"] += 1
            changed.append(self._materialize(stats))
        return tuple(changed)

    def _bounded_add(self, target: set[str], value: str) -> None:
        if value in target:
            return
        if len(target) < self._budgets["max_evidence_per_candidate"]:
            target.add(value)

    def record_compose_ablation(self, record: Any) -> None:
        """Attach one candidate-specific, hash-bound paired holdout report."""
        try:
            from language_growth_ablation import ComposeAblationRecord
        except ImportError as exc:
            raise GrowthValidationError("compose ablation evidence is unavailable") from exc
        if not isinstance(record, ComposeAblationRecord):
            raise GrowthValidationError("compose ablation record is required")
        candidate = self.candidate(record.candidate_id)
        if candidate is None or candidate.operation != "COMPOSE":
            raise GrowthValidationError("compose ablation candidate is absent")
        expected_digest = _digest({
            "candidate_id": candidate.candidate_id,
            "source_unit_ids": list(candidate.source_unit_ids),
        })
        if record.candidate_digest != expected_digest:
            raise GrowthValidationError("compose ablation candidate identity mismatch")
        if record.report_hash in self._compose_ablations:
            if self._compose_ablations[record.report_hash] != record.to_dict():
                raise GrowthValidationError("compose ablation report identity conflict")
            return
        if record.mean_prediction_improvement <= 0.0:
            raise GrowthValidationError("compose ablation has no holdout improvement")
        if set(record.holdout_episode_ids) & set(record.train_episode_ids):
            raise GrowthValidationError("compose ablation train and holdout overlap")
        stats = self._stats[candidate.candidate_id]
        self._compose_ablations[record.report_hash] = record.to_dict()
        self._bounded_add(stats.evidence_refs, record.report_hash)
        self._bounded_add(stats.holdout, record.report_hash)
        self._revision += 1

    def _compose_ablation(self, candidate_id: str) -> Mapping[str, Any] | None:
        matches = [record for record in self._compose_ablations.values()
                   if record.get("candidate_id") == candidate_id]
        if len(matches) != 1:
            return None
        return matches[0]

    def _eligible(self, candidate: LanguageUnitCandidate) -> tuple[bool, float]:
        ablation = self._compose_ablation(candidate.candidate_id) if candidate.operation == "COMPOSE" else None
        holdout_improvement = (
            float(ablation["mean_prediction_improvement"]) if ablation is not None else
            (candidate.prediction_error_improvement + candidate.encoding_cost_improvement) / 2.0
        )
        eligible = (
            candidate.independent_episodes >= self._config["min_independent_episodes"]
            and candidate.stability >= self._config["min_stability"]
            and holdout_improvement >= self._config["min_holdout_improvement"]
            and len(candidate.counterexamples) >= self._config["min_counterfactual_evidence"]
            and len(candidate.evidence_refs) >= 2
            and bool(candidate.support) and bool(candidate.holdout)
            and candidate.status not in {"RETIRED", "QUARANTINED"}
            and (candidate.operation != "COMPOSE" or ablation is not None)
        )
        return eligible, holdout_improvement

    def propose(self, candidate_id: str, *, graph_parent_revision: int) -> GrowthProposal:
        candidate = self.candidate(candidate_id)
        if candidate is None:
            raise GrowthValidationError("unknown candidate")
        return self._create_proposal(candidate, graph_parent_revision)

    def propose_compose(self, candidate_id: str, *, graph_parent_revision: int) -> GrowthProposal:
        candidate = self.candidate(candidate_id)
        if candidate is None or candidate.operation != "COMPOSE":
            raise GrowthValidationError("compose candidate is required")
        return self._create_proposal(candidate, graph_parent_revision)

    def _create_proposal(self, candidate: LanguageUnitCandidate, graph_parent_revision: int) -> GrowthProposal:
        if not isinstance(graph_parent_revision, int) or isinstance(graph_parent_revision, bool) or graph_parent_revision < 0:
            raise GrowthValidationError("graph_parent_revision must be non-negative integer")
        eligible, improvement = self._eligible(candidate)
        if not eligible:
            raise GrowthValidationError("candidate does not satisfy explicit proposal thresholds")
        identity = {
            "candidate_id": candidate.candidate_id, "subject_id": self.subject_id,
            "operation": candidate.operation, "source_unit_ids": list(candidate.source_unit_ids),
            "opaque_payload": list(candidate.opaque_payload), "parent_ids": list(candidate.parent_ids),
            "child_ids": list(candidate.child_ids), "posterior": candidate.posterior,
            "stability": candidate.stability, "evidence_refs": list(candidate.evidence_refs),
            "support": list(candidate.support), "counterexamples": list(candidate.counterexamples),
            "holdout": list(candidate.holdout), "graph_parent_revision": graph_parent_revision,
            "holdout_improvement": improvement,
        }
        proposal = GrowthProposal(
            proposal_id=_digest(identity), candidate_id=candidate.candidate_id,
            subject_id=self.subject_id, operation=candidate.operation,
            source_unit_ids=candidate.source_unit_ids, opaque_payload=candidate.opaque_payload,
            parent_ids=candidate.parent_ids, child_ids=candidate.child_ids,
            posterior=candidate.posterior, stability=candidate.stability,
            evidence_refs=candidate.evidence_refs, support=candidate.support,
            counterexamples=candidate.counterexamples, holdout=candidate.holdout,
            status="VERIFIED", graph_parent_revision=graph_parent_revision,
            holdout_improvement=improvement,
        )
        existing = self._proposals.get(proposal.proposal_id)
        if existing is not None:
            return existing
        if len(self._proposals) >= self._budgets["max_proposals"]:
            raise GrowthBudgetExceeded("proposal budget exceeded")
        self._proposals[proposal.proposal_id] = proposal
        self._revision += 1
        return proposal

    def _unit_record(self, unit: str) -> tuple[str, dict[str, Any]]:
        unit_id = _unit_id(self.subject_id, unit)
        record = self._unit_stats.get(unit_id)
        if record is None:
            raise GrowthValidationError("opaque unit has no observations")
        return unit_id, record

    def propose_split(
        self, source_unit: str, *, graph_parent_revision: int,
        child_payloads: Sequence[str] | None = None,
    ) -> GrowthProposal:
        source_id, record = self._unit_record(source_unit)
        contexts = record["contexts"]
        episode_ids = set(record["episodes"])
        modes = [(context, signature) for context, signatures in contexts.items() for signature in signatures]
        distinct_signatures = {signature for _, signature in modes}
        if len(episode_ids) < self._config["min_independent_episodes"] or len(contexts) < 2 or len(distinct_signatures) < 2:
            raise GrowthValidationError("split requires multi-context multi-peak evidence")
        if child_payloads is None:
            opaque = tuple("mode:" + _digest({"context": c, "signature": s}) for c, s in sorted(modes)[:len(contexts)])
        else:
            opaque = tuple(_bounded_payload(_text(x, "child_payload"), self._budgets["max_opaque_unit_bytes"]) for x in child_payloads)
        if len(opaque) < 2:
            raise GrowthValidationError("split requires at least two children")
        children = tuple(_unit_id(self.subject_id, item) for item in opaque)
        stats = _CandidateStats(
            "SPLIT", (source_id,), opaque, parent_ids=(source_id,), child_ids=children,
            episodes=episode_ids, contexts=set(contexts),
            evidence_refs={_digest({"unit": source_id, "episode": item}) for item in episode_ids},
            support=set(episode_ids),
            counterexamples={_digest({"unit": source_id, "modes": sorted(modes), "kind": "distinct-modes"})},
            holdout={_digest({"unit": source_id, "context": item, "kind": "holdout"}) for item in contexts},
            error_delta_sum=float(len(episode_ids)), encoding_delta_sum=float(len(episode_ids)),
            positive_count=len(episode_ids), status="SHADOW",
        )
        return self._propose_structural(stats, graph_parent_revision)

    def _replacement_evidence(self, first: Mapping[str, Any], second: Mapping[str, Any]) -> set[str]:
        proof: set[str] = set()
        shared = set(first["contexts"]) & set(second["contexts"])
        for context in shared:
            signatures = set(first["contexts"][context]) & set(second["contexts"][context])
            for signature in signatures:
                proof.add(_digest({"context": context, "signature": signature, "kind": "replaceable"}))
        return proof

    def propose_merge(self, source_units: Sequence[str], *, graph_parent_revision: int) -> GrowthProposal:
        if isinstance(source_units, (str, bytes)) or len(tuple(source_units)) < 2:
            raise GrowthValidationError("merge requires at least two opaque units")
        records = [self._unit_record(item) for item in source_units]
        source_ids = tuple(item[0] for item in records)
        if len(set(source_ids)) != len(source_ids):
            raise GrowthValidationError("merge source units must be distinct")
        proofs = self._replacement_evidence(records[0][1], records[1][1])
        for _, record in records[2:]:
            proofs &= self._replacement_evidence(records[0][1], record)
        proof_contexts = {_digest({"proof": item}) for item in proofs}
        episodes = set().union(*(record["episodes"] for _, record in records))
        contexts = set.intersection(*(set(record["contexts"]) for _, record in records))
        if len(contexts) < self._config["min_replaceable_contexts"] or len(episodes) < self._config["min_independent_episodes"] or not proofs:
            raise GrowthValidationError("merge requires cross-context replacement evidence")
        opaque = tuple(record["payload"] for _, record in records)
        merged_payload = ("merge:" + _digest({"sources": source_ids}),)
        stats = _CandidateStats(
            "MERGE", source_ids, opaque + merged_payload, parent_ids=source_ids,
            child_ids=(_unit_id(self.subject_id, merged_payload[0]),), episodes=episodes,
            contexts=contexts, evidence_refs=set(list(sorted(episodes))[:self._budgets["max_evidence_per_candidate"]]),
            support=proofs, counterexamples=proof_contexts,
            holdout={_digest({"context": item, "kind": "holdout"}) for item in contexts},
            error_delta_sum=float(len(episodes)), encoding_delta_sum=float(len(episodes)),
            positive_count=len(episodes), status="SHADOW",
        )
        return self._propose_structural(stats, graph_parent_revision)

    def propose_retire(
        self, source_unit: str, *, replacement_unit: str,
        active_references: int, graph_parent_revision: int,
    ) -> GrowthProposal:
        if not isinstance(active_references, int) or isinstance(active_references, bool) or active_references < 0:
            raise GrowthValidationError("active_references must be non-negative integer")
        if active_references:
            raise GrowthValidationError("retire requires zero active references")
        source = self._unit_record(source_unit)
        replacement_record = self._unit_record(replacement_unit)
        if source[0] == replacement_record[0]:
            raise GrowthValidationError("replacement must be distinct")
        proofs = self._replacement_evidence(source[1], replacement_record[1])
        contexts = set(source[1]["contexts"]) & set(replacement_record[1]["contexts"])
        episodes = set(source[1]["episodes"]) | set(replacement_record[1]["episodes"])
        if len(contexts) < self._config["min_replaceable_contexts"] or not proofs:
            raise GrowthValidationError("retire requires replacement proof")
        stats = _CandidateStats(
            "RETIRE", (source[0],), (source[1]["payload"], replacement_record[1]["payload"]),
            parent_ids=(source[0],), child_ids=(replacement_record[0],), episodes=episodes,
            contexts=contexts, evidence_refs=set(list(sorted(episodes))[:self._budgets["max_evidence_per_candidate"]]),
            support=proofs,
            counterexamples={_digest({"source": source[0], "active_references": 0, "kind": "inactive"})},
            holdout={_digest({"context": item, "kind": "replacement-holdout"}) for item in contexts},
            error_delta_sum=float(len(episodes)), encoding_delta_sum=float(len(episodes)),
            positive_count=len(episodes), status="SHADOW",
        )
        return self._propose_structural(stats, graph_parent_revision)

    def _propose_structural(self, stats: _CandidateStats, graph_parent_revision: int) -> GrowthProposal:
        if not isinstance(graph_parent_revision, int) or isinstance(graph_parent_revision, bool) or graph_parent_revision < 0:
            raise GrowthValidationError("graph_parent_revision must be non-negative integer")
        candidate_id = stats.candidate_id(self.subject_id)
        existing_stats = self._stats.get(candidate_id)
        candidate = self._materialize(existing_stats if existing_stats is not None else stats)
        eligible, improvement = self._eligible(candidate)
        if not eligible:
            raise GrowthValidationError("candidate does not satisfy explicit proposal thresholds")
        identity = {
            "candidate_id": candidate.candidate_id, "subject_id": self.subject_id,
            "operation": candidate.operation, "source_unit_ids": list(candidate.source_unit_ids),
            "opaque_payload": list(candidate.opaque_payload), "parent_ids": list(candidate.parent_ids),
            "child_ids": list(candidate.child_ids), "posterior": candidate.posterior,
            "stability": candidate.stability, "evidence_refs": list(candidate.evidence_refs),
            "support": list(candidate.support), "counterexamples": list(candidate.counterexamples),
            "holdout": list(candidate.holdout), "graph_parent_revision": graph_parent_revision,
            "holdout_improvement": improvement,
        }
        proposal_id = _digest(identity)
        if proposal_id not in self._proposals and len(self._proposals) >= self._budgets["max_proposals"]:
            raise GrowthBudgetExceeded("proposal budget exceeded")
        if existing_stats is None and len(self._stats) >= self._budgets["max_candidates"]:
            raise GrowthBudgetExceeded("candidate budget exceeded")
        stored = self._store_structural_candidate(stats)
        return self._create_proposal(stored, graph_parent_revision)

    def _store_structural_candidate(self, stats: _CandidateStats) -> LanguageUnitCandidate:
        candidate_id = stats.candidate_id(self.subject_id)
        existing = self._stats.get(candidate_id)
        if existing is None:
            if len(self._stats) >= self._budgets["max_candidates"]:
                raise GrowthBudgetExceeded("candidate budget exceeded")
            self._stats[candidate_id] = stats
            self._revision += 1
        return self._materialize(self._stats[candidate_id])

    def submit_verified(self, proposal: GrowthProposal, graph: DigitalNeuronGraph) -> str:
        if not isinstance(proposal, GrowthProposal):
            raise GrowthValidationError("proposal must be GrowthProposal")
        stored = self._proposals.get(proposal.proposal_id)
        if stored != proposal:
            raise GrowthValidationError("proposal is not an exact engine proposal")
        if proposal.status != "VERIFIED":
            raise GrowthValidationError("only VERIFIED structural proposals may be submitted")
        if graph.subject_id != self.subject_id or proposal.subject_id != self.subject_id:
            raise GrowthValidationError("subject identity mismatch")
        submitted = self._submitted.get(proposal.proposal_id)
        if submitted is not None:
            return submitted
        if graph.revision != proposal.graph_parent_revision:
            raise GrowthRevisionConflict("graph parent revision mismatch")

        evidence = {
            "expected_revision": proposal.graph_parent_revision,
            "evidence_refs": proposal.evidence_refs,
            "support": proposal.support,
            "counterexamples": proposal.counterexamples,
            "holdout_markers": proposal.holdout,
            "lifecycle": "VERIFIED",
        }

        def resolve_unit(unit_id: str):
            direct = graph.node(unit_id)
            if direct is not None:
                return direct
            marker = "opaque_language_unit:" + unit_id
            matches = [node for node in graph.nodes if node.node_kind == marker]
            if len(matches) == 1:
                return matches[0]
            if not matches:
                raise GrowthValidationError("source unit is absent from graph")
            raise GrowthValidationError("source unit has ambiguous graph identity")

        if proposal.operation == "COMPOSE":
            nodes = [resolve_unit(item) for item in proposal.source_unit_ids]
            latent = self._mean_latent([node.latent_state for node in nodes])
            graph_source_ids = [node.node_id for node in nodes]
            mutation = graph.propose_compose(
                graph_source_ids, node_kind="opaque_language_unit",
                latent_state=latent, scope=self.subject_id, **evidence,
            )
            node_spec = dict(mutation.payload["node"])
            node_spec["lineage"] = {
                "parent": None, "children": graph_source_ids, "replaced_by": None,
            }
            mutation = replace(
                mutation,
                payload={"source_nodes": graph_source_ids, "node": node_spec},
                mutation_id="",
            )
        elif proposal.operation == "SPLIT":
            source = graph.node(proposal.source_unit_ids[0])
            if source is None:
                raise GrowthValidationError("split source unit is absent from graph")
            children = [
                {"node_kind": "opaque_language_unit:" + child[:16],
                 "latent_state": list(source.latent_state), "scope": self.subject_id}
                for child in proposal.child_ids
            ]
            mutation = graph.propose_split(source.node_id, children, **evidence)
        elif proposal.operation == "MERGE":
            nodes = [graph.node(item) for item in proposal.source_unit_ids]
            if any(node is None for node in nodes):
                raise GrowthValidationError("merge source unit is absent from graph")
            latent = self._mean_latent([node.latent_state for node in nodes if node is not None])
            mutation = graph.propose_merge(
                proposal.source_unit_ids, node_kind="opaque_language_unit",
                latent_state=latent, scope=self.subject_id, **evidence,
            )
            node_spec = dict(mutation.payload["node"])
            node_spec["lineage"] = {
                "parent": None, "children": list(proposal.source_unit_ids), "replaced_by": None,
            }
            mutation = replace(
                mutation,
                payload={"source_nodes": list(proposal.source_unit_ids), "node": node_spec},
                mutation_id="",
            )
        else:
            source_id = proposal.source_unit_ids[0]
            if graph.node(source_id) is None:
                raise GrowthValidationError("retire source unit is absent from graph")
            if any(edge.lifecycle == "VERIFIED" and source_id in (edge.source_node, edge.target_node) for edge in graph.edges):
                raise GrowthValidationError("retire source still has active references")
            if not proposal.child_ids or graph.node(proposal.child_ids[0]) is None:
                raise GrowthValidationError("retire replacement is absent from graph")
            mutation = graph.propose_retire(source_id, **evidence)

        digest = graph.commit_mutation(mutation)
        self._submitted[proposal.proposal_id] = digest
        stats = self._stats[proposal.candidate_id]
        stats.status = "RETIRED" if proposal.operation == "RETIRE" else "VERIFIED"
        self._revision += 1
        return digest

    @staticmethod
    def _mean_latent(vectors: Sequence[Sequence[float | int]]) -> tuple[float, ...]:
        if not vectors:
            raise GrowthValidationError("source latent state is absent")
        width = len(vectors[0])
        if any(len(vector) != width for vector in vectors):
            raise GrowthValidationError("source latent widths differ")
        return tuple(sum(float(vector[index]) for vector in vectors) / len(vectors) for index in range(width))

    def snapshot(self) -> LanguageGrowthSnapshot:
        unit_statistics: dict[str, Any] = {}
        for unit_id, record in sorted(self._unit_stats.items()):
            unit_statistics[unit_id] = {
                "payload": record["payload"], "episodes": sorted(record["episodes"]),
                "contexts": {
                    context: {signature: sorted(episodes) for signature, episodes in sorted(modes.items())}
                    for context, modes in sorted(record["contexts"].items())
                },
            }
        content = {
            "schema_version": self.schema_version, "subject_id": self.subject_id,
            "revision": self.revision, "config": dict(self._config), "budgets": dict(self._budgets),
            "episode_fingerprints": sorted(self._episode_fingerprints),
            "episode_identities": dict(sorted(self._episode_identities.items())),
            "counts": dict(self._counts),
            "candidates": [
                {"candidate_id": candidate_id, **stats.as_dict()}
                for candidate_id, stats in sorted(self._stats.items())
            ],
            "proposals": [proposal.as_dict() for proposal in self.proposals],
            "unit_statistics": unit_statistics, "submitted": dict(sorted(self._submitted.items())),
            "compose_ablations": dict(sorted(self._compose_ablations.items())),
        }
        return LanguageGrowthSnapshot(**content, snapshot_hash=_digest(content))

    @classmethod
    def from_snapshot(
        cls, snapshot: LanguageGrowthSnapshot | Mapping[str, Any], *,
        subject_id: str | None = None, expected_revision: int | None = None,
    ) -> "LanguageGrowthEngine":
        if isinstance(snapshot, Mapping):
            try:
                snapshot = LanguageGrowthSnapshot(
                    schema_version=snapshot["schema_version"], subject_id=snapshot["subject_id"],
                    revision=snapshot["revision"], config=snapshot["config"], budgets=snapshot["budgets"],
                    episode_fingerprints=tuple(snapshot["episode_fingerprints"]),
                    episode_identities=snapshot["episode_identities"], counts=snapshot["counts"],
                    candidates=tuple(snapshot["candidates"]), proposals=tuple(snapshot["proposals"]),
                    unit_statistics=snapshot["unit_statistics"], submitted=snapshot["submitted"],
                    compose_ablations=snapshot["compose_ablations"], snapshot_hash=snapshot["snapshot_hash"],
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise GrowthValidationError("malformed snapshot") from exc
        if not isinstance(snapshot, LanguageGrowthSnapshot) or not snapshot.verify():
            raise GrowthValidationError("snapshot hash mismatch")
        if subject_id is not None and snapshot.subject_id != subject_id:
            raise GrowthValidationError("snapshot subject identity mismatch")
        if expected_revision is not None:
            if not isinstance(expected_revision, int) or isinstance(expected_revision, bool) or expected_revision < 0:
                raise GrowthValidationError("expected_revision must be non-negative integer")
            if snapshot.revision != expected_revision:
                raise GrowthRevisionConflict("snapshot revision mismatch")
        try:
            engine = cls(subject_id=snapshot.subject_id, **dict(snapshot.config), **dict(snapshot.budgets))
        except (TypeError, ValueError) as exc:
            raise GrowthValidationError("invalid snapshot configuration") from exc
        if len(snapshot.episode_fingerprints) > engine._budgets["max_episode_fingerprints"]:
            raise GrowthValidationError("snapshot exceeds episode budget")
        if len(snapshot.candidates) > engine._budgets["max_candidates"] or len(snapshot.proposals) > engine._budgets["max_proposals"]:
            raise GrowthValidationError("snapshot exceeds structure budget")
        try:
            engine._revision = snapshot.revision
            engine._episode_fingerprints = set(snapshot.episode_fingerprints)
            engine._episode_identities = dict(snapshot.episode_identities)
            engine._counts = {key: int(value) for key, value in snapshot.counts.items()}
            engine._stats = {}
            for item_proxy in snapshot.candidates:
                item = dict(item_proxy)
                stats = _CandidateStats(
                    operation=item["operation"], source_unit_ids=tuple(item["source_unit_ids"]),
                    opaque_payload=tuple(item["opaque_payload"]), parent_ids=tuple(item["parent_ids"]),
                    child_ids=tuple(item["child_ids"]), episodes=set(item["episodes"]),
                    contexts=set(item["contexts"]), evidence_refs=set(item["evidence_refs"]),
                    support=set(item["support"]), counterexamples=set(item["counterexamples"]),
                    holdout=set(item["holdout"]), error_delta_sum=float(item["error_delta_sum"]),
                    encoding_delta_sum=float(item["encoding_delta_sum"]),
                    positive_count=int(item["positive_count"]), status=item["status"],
                )
                candidate = engine._materialize(stats)
                if item["candidate_id"] != candidate.candidate_id:
                    raise GrowthValidationError("candidate snapshot ID mismatch")
                if candidate.candidate_id in engine._stats or candidate.status not in STATUSES:
                    raise GrowthValidationError("invalid candidate snapshot")
                engine._stats[candidate.candidate_id] = stats
            engine._proposals = {}
            for item_proxy in snapshot.proposals:
                item = dict(item_proxy)
                proposal = GrowthProposal(
                    proposal_id=item["proposal_id"], candidate_id=item["candidate_id"],
                    subject_id=item["subject_id"], operation=item["operation"],
                    source_unit_ids=tuple(item["source_unit_ids"]), opaque_payload=tuple(item["opaque_payload"]),
                    parent_ids=tuple(item["parent_ids"]), child_ids=tuple(item["child_ids"]),
                    posterior=item["posterior"], stability=item["stability"],
                    evidence_refs=tuple(item["evidence_refs"]), support=tuple(item["support"]),
                    counterexamples=tuple(item["counterexamples"]), holdout=tuple(item["holdout"]),
                    status=item["status"], graph_parent_revision=item["graph_parent_revision"],
                    holdout_improvement=item["holdout_improvement"],
                )
                if proposal.subject_id != engine.subject_id or proposal.candidate_id not in engine._stats:
                    raise GrowthValidationError("proposal identity mismatch")
                engine._proposals[proposal.proposal_id] = proposal
            engine._unit_stats = {}
            for unit_id, raw in snapshot.unit_statistics.items():
                engine._unit_stats[unit_id] = {
                    "payload": raw["payload"], "episodes": set(raw["episodes"]),
                    "contexts": {
                        context: {signature: set(episodes) for signature, episodes in modes.items()}
                        for context, modes in raw["contexts"].items()
                    },
                }
            engine._submitted = dict(snapshot.submitted)
            engine._compose_ablations = {}
            for report_hash, raw in snapshot.compose_ablations.items():
                from language_growth_ablation import ComposeAblationRecord
                record = ComposeAblationRecord(**dict(raw))
                if record.report_hash != report_hash:
                    raise GrowthValidationError("compose ablation snapshot hash mismatch")
                engine.record_compose_ablation(record)
            engine._revision = snapshot.revision
        except (KeyError, TypeError, ValueError, GrowthValidationError) as exc:
            if isinstance(exc, GrowthValidationError):
                raise
            raise GrowthValidationError("malformed snapshot state") from exc
        if engine.snapshot().snapshot_hash != snapshot.snapshot_hash:
            raise GrowthValidationError("snapshot state failed strict round-trip validation")
        return engine

    def save(self, path: str | os.PathLike[str]) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = _canonical(self.snapshot().as_dict()).encode("utf-8")
        fd, temporary = tempfile.mkstemp(prefix=f".{destination.name}.", dir=str(destination.parent))
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, destination)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    @classmethod
    def restore(
        cls, path: str | os.PathLike[str], *, subject_id: str | None = None,
        expected_revision: int | None = None,
    ) -> "LanguageGrowthEngine":
        try:
            with open(path, "rb") as handle:
                data = json.load(handle)
        except (OSError, json.JSONDecodeError) as exc:
            raise GrowthValidationError("cannot read snapshot") from exc
        return cls.from_snapshot(
            data, subject_id=subject_id, expected_revision=expected_revision,
        )


__all__ = [
    "ActivityEpisode", "LanguageUnitCandidate", "GrowthProposal", "LanguageGrowthSnapshot",
    "LanguageGrowthEngine", "LanguageGrowthError", "GrowthValidationError",
    "GrowthBudgetExceeded", "GrowthRevisionConflict", "OPERATIONS", "STATUSES",
]
