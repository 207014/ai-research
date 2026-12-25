"""Scoped multimodal grounding candidates; no dictionary or keyword semantics."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class GroundingObservation:
    symbol_ref: str
    acoustic_unit_ref: str
    visual_state_ref: str
    action_ref: str
    outcome_ref: str
    episode_id: str
    session_id: str
    environment_id: str
    principal_id: str
    context_ref: str
    alignment_quality: float
    outcome_status: str

    def __post_init__(self) -> None:
        for name in ("symbol_ref", "acoustic_unit_ref", "visual_state_ref", "action_ref", "outcome_ref", "episode_id", "session_id", "environment_id", "principal_id", "context_ref"):
            if not getattr(self, name):
                raise ValueError(f"{name} cannot be empty")
        if not 0.0 <= self.alignment_quality <= 1.0:
            raise ValueError("alignment_quality must be within [0, 1]")
        if self.outcome_status not in {"VERIFIED", "FAILED", "INCONCLUSIVE"}:
            raise ValueError("invalid outcome status")


@dataclass(frozen=True)
class GroundingCandidate:
    candidate_id: str
    scope_key: str
    observations: tuple[GroundingObservation, ...]
    status: str


class GroundingCandidateStore:
    """Promotes only repeated verified evidence within one explicit scope."""

    def __init__(self, root: str | Path | None = None) -> None:
        self.root = Path(root) if root else None
        if self.root:
            self.root.mkdir(parents=True, exist_ok=True)
        self._records: dict[str, list[GroundingObservation]] = {}

    def admit(self, observation: GroundingObservation) -> GroundingCandidate:
        if observation.outcome_status != "VERIFIED":
            raise ValueError("only independently verified outcomes can enter positive grounding")
        scope = ":".join((observation.symbol_ref, observation.environment_id, observation.principal_id, observation.context_ref))
        records = self._records.setdefault(scope, [])
        if any(item.episode_id == observation.episode_id for item in records):
            return self._candidate(scope, records)
        records.append(observation)
        candidate = self._candidate(scope, records)
        if self.root:
            self._persist(candidate)
        return candidate

    def observe_negative(self, observation: GroundingObservation) -> GroundingCandidate:
        scope = ":".join((observation.symbol_ref, observation.environment_id, observation.principal_id, observation.context_ref))
        records = self._records.setdefault(scope, [])
        if observation.episode_id not in {item.episode_id for item in records}:
            records.append(observation)
        return self._candidate(scope, records)

    def get_candidate_status(self, symbol_ref: str, *, environment_id: str, principal_id: str, context_ref: str) -> str:
        scope = ":".join((symbol_ref, environment_id, principal_id, context_ref))
        return self._candidate(scope, self._records.get(scope, [])).status

    def reload(self) -> None:
        """Reload persisted observations; each file is independently validated."""
        if self.root is None:
            return
        self._records.clear()
        for path in sorted(self.root.glob("grounding_*.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            observations = []
            for raw in data.get("observations", []):
                observations.append(GroundingObservation(**raw))
            if observations:
                scope = data.get("scope_key")
                if not isinstance(scope, str) or not scope:
                    raise ValueError("grounding snapshot has invalid scope")
                self._records[scope] = observations

    def admit_verified(self, observation: GroundingObservation) -> GroundingCandidate:
        return self.admit(observation)

    def _candidate(self, scope: str, records: list[GroundingObservation]) -> GroundingCandidate:
        verified = [item for item in records if item.outcome_status == "VERIFIED"]
        episodes = {item.episode_id for item in verified}
        statuses = {item.outcome_status for item in records}
        if len(statuses) > 1:
            status = "CONFLICT_OPEN"
        elif len(episodes) >= 3 and len({item.visual_state_ref for item in verified}) >= 2:
            status = "CANDIDATE"
        elif len(episodes) >= 2:
            status = "SHADOW"
        else:
            status = "CANDIDATE"
        digest = hashlib.sha256(scope.encode()).hexdigest()[:24]
        return GroundingCandidate(f"grounding:{digest}", scope, tuple(records), status)

    def _persist(self, candidate: GroundingCandidate) -> None:
        assert self.root is not None
        path = self.root / f"{candidate.candidate_id.replace(':', '_')}-{len(candidate.observations):04d}.json"
        payload = {"candidate_id": candidate.candidate_id, "scope_key": candidate.scope_key, "status": candidate.status,
                   "observations": [item.__dict__ for item in candidate.observations]}
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
        if path.exists() and path.read_text(encoding="utf-8") != encoded:
            raise RuntimeError("grounding candidate is immutable")
        if not path.exists():
            path.write_text(encoded, encoding="utf-8")
