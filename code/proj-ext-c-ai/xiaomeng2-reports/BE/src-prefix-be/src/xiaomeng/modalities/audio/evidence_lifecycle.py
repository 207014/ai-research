"""Immutable Candidate -> Shadow -> Verified evidence lifecycle policy."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from xiaomeng.core.contracts import LifecycleStatus


@dataclass(frozen=True)
class EvidenceRecord:
    """One independently reproducible piece of episode-bound evidence."""

    evidence_ref: str
    episode_id: str
    action_id: str
    modality: str
    mono_ns: int

    def __post_init__(self) -> None:
        if not all(isinstance(value, str) and value for value in (self.evidence_ref, self.episode_id, self.action_id, self.modality)):
            raise ValueError("evidence fields must be non-empty strings")
        if not isinstance(self.mono_ns, int) or isinstance(self.mono_ns, bool) or self.mono_ns < 0:
            raise ValueError("mono_ns must be a non-negative integer")

    @property
    def independence_key(self) -> str:
        """One episode is one independent observation, regardless of its refs."""
        return self.episode_id


@dataclass(frozen=True)
class EvidenceCandidate:
    candidate_id: str
    status: LifecycleStatus
    evidence: tuple[EvidenceRecord, ...]

    @property
    def evidence_refs(self) -> frozenset[str]:
        return frozenset(record.evidence_ref for record in self.evidence)


class EvidenceLifecycle:
    """Fail-closed promotion requiring independent episode/action provenance."""

    def __init__(self, shadow_evidence: int = 2, verified_evidence: int = 3):
        if shadow_evidence < 2 or verified_evidence <= shadow_evidence:
            raise ValueError("require 2 <= shadow_evidence < verified_evidence")
        self.shadow_evidence = shadow_evidence
        self.verified_evidence = verified_evidence
        self._candidates: dict[str, list[EvidenceRecord]] = {}
        self._quarantined: set[str] = set()

    def record(self, candidate_id: str, evidence: EvidenceRecord | str) -> EvidenceCandidate:
        if not isinstance(candidate_id, str) or not candidate_id:
            raise ValueError("candidate_id cannot be empty")
        if isinstance(evidence, str):
            # Compatibility API: a caller cannot obtain promotion from unbound refs.
            raise TypeError("evidence must be an episode-bound EvidenceRecord")
        if candidate_id in self._quarantined:
            return self.get(candidate_id)
        records = self._candidates.setdefault(candidate_id, [])
        if evidence.independence_key not in {record.independence_key for record in records}:
            records.append(evidence)
        return self.get(candidate_id)

    def quarantine(self, candidate_id: str) -> EvidenceCandidate:
        if not isinstance(candidate_id, str) or not candidate_id:
            raise ValueError("candidate_id cannot be empty")
        self._quarantined.add(candidate_id)
        self._candidates.setdefault(candidate_id, [])
        return self.get(candidate_id)

    def get(self, candidate_id: str) -> EvidenceCandidate | None:
        if candidate_id not in self._candidates:
            return None
        records = tuple(self._candidates[candidate_id])
        if candidate_id in self._quarantined:
            status = LifecycleStatus.QUARANTINED
        elif len(records) >= self.verified_evidence:
            status = LifecycleStatus.VERIFIED
        elif len(records) >= self.shadow_evidence:
            status = LifecycleStatus.SHADOW
        else:
            status = LifecycleStatus.CANDIDATE
        return EvidenceCandidate(candidate_id, status, records)

    def restore(self, candidate_id: str, records: Iterable[EvidenceRecord], *, quarantined: bool = False) -> EvidenceCandidate:
        if candidate_id in self._candidates:
            raise ValueError("candidate already restored")
        deduplicated: list[EvidenceRecord] = []
        seen_episodes: set[str] = set()
        for record in records:
            if not isinstance(record, EvidenceRecord):
                raise TypeError("restored evidence must contain EvidenceRecord values")
            if record.episode_id not in seen_episodes:
                deduplicated.append(record)
                seen_episodes.add(record.episode_id)
        self._candidates[candidate_id] = deduplicated
        if quarantined:
            self._quarantined.add(candidate_id)
        return self.get(candidate_id)
