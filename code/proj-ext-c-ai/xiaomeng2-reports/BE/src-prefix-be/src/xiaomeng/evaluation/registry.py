"""Candidate generation registry with lineage, shadow evaluation, and rollback."""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from xiaomeng.evaluation.runner import EvaluationEvidenceError, load_verified_run


CandidateStatus = Literal[
    "PROPOSED",      # Generated but not evaluated
    "SHADOW",        # Shadow evaluation in progress
    "CANARY",        # Canary deployment active
    "PROMOTED",      # Promoted to production
    "ROLLED_BACK",   # Rolled back due to regression
    "REJECTED",      # Failed evaluation gates
    "ARCHIVED",      # Superseded by newer candidate
]


@dataclass(frozen=True)
class CandidateLineage:
    """Immutable lineage record for one candidate generation."""
    candidate_id: str
    generation_method: str  # transition_learner | grounding | adaptive_core | memory_governance
    source_episodes: tuple[str, ...]  # Episode IDs that generated this candidate
    parent_candidate: str | None  # Parent candidate if this is a refinement
    created_at: int  # wall_time_ns
    generation_params: dict[str, object]
    
    @property
    def content_hash(self) -> str:
        canonical = {
            "candidate_id": self.candidate_id,
            "generation_method": self.generation_method,
            "source_episodes": list(self.source_episodes),
            "parent_candidate": self.parent_candidate,
            "created_at": self.created_at,
            "generation_params": self.generation_params,
        }
        return hashlib.sha256(json.dumps(canonical, sort_keys=True).encode()).hexdigest()


@dataclass
class CandidateRecord:
    """Mutable candidate record tracking evaluation and deployment status."""
    candidate_id: str
    lineage: CandidateLineage
    status: CandidateStatus
    shadow_run_ids: list[str] = field(default_factory=list)
    canary_run_ids: list[str] = field(default_factory=list)
    promotion_run_id: str | None = None
    rollback_reason: str | None = None
    archived_at: int | None = None
    metadata: dict[str, object] = field(default_factory=dict)
    
    def to_dict(self) -> dict[str, object]:
        return {
            "candidate_id": self.candidate_id,
            "lineage": {
                "candidate_id": self.lineage.candidate_id,
                "generation_method": self.lineage.generation_method,
                "source_episodes": list(self.lineage.source_episodes),
                "parent_candidate": self.lineage.parent_candidate,
                "created_at": self.lineage.created_at,
                "generation_params": self.lineage.generation_params,
                "content_hash": self.lineage.content_hash,
            },
            "status": self.status,
            "shadow_run_ids": self.shadow_run_ids,
            "canary_run_ids": self.canary_run_ids,
            "promotion_run_id": self.promotion_run_id,
            "rollback_reason": self.rollback_reason,
            "archived_at": self.archived_at,
            "metadata": self.metadata,
        }
    
    @classmethod
    def from_dict(cls, data: dict[str, object]) -> CandidateRecord:
        lineage_data = data["lineage"]
        lineage = CandidateLineage(
            candidate_id=lineage_data["candidate_id"],
            generation_method=lineage_data["generation_method"],
            source_episodes=tuple(lineage_data["source_episodes"]),
            parent_candidate=lineage_data.get("parent_candidate"),
            created_at=lineage_data["created_at"],
            generation_params=lineage_data["generation_params"],
        )
        return cls(
            candidate_id=data["candidate_id"],
            lineage=lineage,
            status=data["status"],
            shadow_run_ids=data.get("shadow_run_ids", []),
            canary_run_ids=data.get("canary_run_ids", []),
            promotion_run_id=data.get("promotion_run_id"),
            rollback_reason=data.get("rollback_reason"),
            archived_at=data.get("archived_at"),
            metadata=data.get("metadata", {}),
        )


class CandidateRegistry:
    """Registry for candidate generation, evaluation, promotion, and rollback."""
    
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._current_production: str | None = None
    
    def register(
        self,
        candidate_id: str,
        generation_method: str,
        source_episodes: tuple[str, ...],
        parent_candidate: str | None = None,
        generation_params: dict[str, object] | None = None,
    ) -> CandidateRecord:
        """Register a new proposed candidate."""
        lineage = CandidateLineage(
            candidate_id=candidate_id,
            generation_method=generation_method,
            source_episodes=source_episodes,
            parent_candidate=parent_candidate,
            created_at=time.time_ns(),
            generation_params=generation_params or {},
        )
        record = CandidateRecord(
            candidate_id=candidate_id,
            lineage=lineage,
            status="PROPOSED",
        )
        self._save(record)
        return record
    
    def start_shadow(self, candidate_id: str, shadow_run_id: str) -> None:
        """Mark candidate as entering shadow evaluation."""
        record = self.load(candidate_id)
        if record.status != "PROPOSED":
            raise ValueError(f"candidate {candidate_id} is not in PROPOSED status")
        record.status = "SHADOW"
        record.shadow_run_ids.append(shadow_run_id)
        self._save(record)
    
    def start_canary(self, candidate_id: str, canary_run_id: str) -> None:
        """Mark candidate as entering canary deployment."""
        record = self.load(candidate_id)
        if record.status != "SHADOW":
            raise ValueError(f"candidate {candidate_id} must pass shadow before canary")
        record.status = "CANARY"
        record.canary_run_ids.append(canary_run_id)
        self._save(record)
    
    def promote(
        self,
        candidate_id: str,
        promotion_run_id: str | None = None,
        *,
        evaluation_path: Path | None = None,
        result_root: Path | None = None,
        expected_manifest_hash: str | None = None,
        expected_generation: str | None = None,
    ) -> str:
        """Promote a candidate only against verifiable evaluation evidence.

        Promotion requires a persisted ``EvaluationRun`` whose content hash
        verifies, whose manifest hash and generation match the candidate's own
        persisted ``generation_params`` binding, whose ``candidate_id`` binds
        the report to this candidate, whose acceptance verdict passed, and whose
        leakage state is explicitly ``False``.  ``expected_*`` arguments are
        consistency assertions only and can never supply or override a missing
        persisted binding.  A bare ``run_id`` is not evidence: if the caller
        names a run, it must match the verified file.  On any failure the
        candidate keeps its current status and promotion is refused.
        """
        record = self.load(candidate_id)
        if record.status not in ("CANARY", "SHADOW"):
            raise ValueError(f"candidate {candidate_id} must pass evaluation before promotion")

        path = Path(evaluation_path) if evaluation_path is not None else None
        if path is None:
            if result_root is None or not promotion_run_id:
                raise ValueError(
                    "promotion requires verifiable evaluation evidence "
                    "(pass evaluation_path, or result_root with the verified run id)")
            path = Path(result_root) / f"{promotion_run_id}.json"

        verified = load_verified_run(path)

        # The candidate's own persisted generation_params are the only source of
        # binding.  Caller-supplied expected_* values may only add a consistency
        # assertion; they can never supply or replace a missing binding.
        persisted_manifest_hash = record.lineage.generation_params.get("manifest_hash")
        if not isinstance(persisted_manifest_hash, str) or not persisted_manifest_hash:
            raise ValueError(
                "candidate has no persisted manifest_hash binding; cannot verify promotion evidence")
        if expected_manifest_hash is not None:
            if (not isinstance(expected_manifest_hash, str) or not expected_manifest_hash
                    or expected_manifest_hash != persisted_manifest_hash):
                raise EvaluationEvidenceError(
                    "expected manifest hash does not match the candidate's persisted binding")
        if verified.manifest_hash != persisted_manifest_hash:
            raise EvaluationEvidenceError(
                "evaluation manifest hash does not bind to this candidate generation")

        persisted_generation = record.lineage.generation_params.get("generation")
        if not isinstance(persisted_generation, str) or not persisted_generation:
            raise ValueError(
                "candidate has no persisted generation identity; cannot bind evaluation evidence")
        if expected_generation is not None:
            if (not isinstance(expected_generation, str) or not expected_generation
                    or expected_generation != persisted_generation):
                raise EvaluationEvidenceError(
                    "expected generation does not match the candidate's persisted binding")
        if verified.generation != persisted_generation:
            raise EvaluationEvidenceError(
                "evaluation generation does not bind to this candidate generation")

        # Candidate-level binding: without it two candidates that share a
        # generation could borrow each other's report, so an unbound or foreign
        # report is refused rather than attributed by generation alone.
        if not isinstance(verified.candidate_id, str) or not verified.candidate_id:
            raise EvaluationEvidenceError(
                "evaluation report has no candidate_id binding; cannot attribute it")
        if verified.candidate_id != candidate_id:
            raise EvaluationEvidenceError(
                "evaluation report candidate_id does not match the promoted candidate")

        if verified.acceptance_passed is not True:
            raise EvaluationEvidenceError(
                "evaluation run has no passing acceptance verdict from the task owner")
        if verified.leakage_detected is not False:
            raise EvaluationEvidenceError(
                "evaluation run has no explicit no-leakage verification")

        if promotion_run_id is not None and promotion_run_id != verified.run_id:
            raise EvaluationEvidenceError(
                "the named promotion run id is not the verified evaluation run id")

        if self._current_production:
            old_record = self.load(self._current_production)
            old_record.status = "ARCHIVED"
            old_record.archived_at = time.time_ns()
            self._save(old_record)

        record.status = "PROMOTED"
        record.promotion_run_id = verified.run_id
        record.metadata["promotion_evidence"] = {
            "evaluation_path": str(path),
            "run_id": verified.run_id,
            "run_content_hash": verified.content_hash,
            "candidate_id": verified.candidate_id,
            "manifest_hash": verified.manifest_hash,
            "generation": verified.generation,
            "acceptance_reason": verified.acceptance_reason,
            "leakage_method": verified.leakage_method,
        }
        self._save(record)
        self._current_production = candidate_id
        return verified.run_id
    
    def rollback(self, candidate_id: str, reason: str, restore_to: str | None = None) -> None:
        """Roll back a candidate and optionally restore a previous production."""
        record = self.load(candidate_id)
        record.status = "ROLLED_BACK"
        record.rollback_reason = reason
        self._save(record)
        
        if restore_to:
            restore_record = self.load(restore_to)
            if restore_record.status != "ARCHIVED":
                raise ValueError(f"cannot restore candidate {restore_to} with status {restore_record.status}")
            restore_record.status = "PROMOTED"
            self._save(restore_record)
            self._current_production = restore_to
    
    def reject(self, candidate_id: str, reason: str) -> None:
        """Reject a candidate that failed evaluation gates."""
        record = self.load(candidate_id)
        record.status = "REJECTED"
        record.metadata["rejection_reason"] = reason
        self._save(record)
    
    def load(self, candidate_id: str) -> CandidateRecord:
        """Load candidate record."""
        path = self.root / f"{candidate_id}.json"
        if not path.exists():
            raise FileNotFoundError(f"candidate {candidate_id} not found")
        data = json.loads(path.read_text(encoding="utf-8"))
        return CandidateRecord.from_dict(data)
    
    def list_candidates(
        self,
        status: CandidateStatus | None = None,
        generation_method: str | None = None,
    ) -> list[str]:
        """List candidate IDs with optional filters."""
        candidates = []
        for path in self.root.glob("*.json"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if status and data.get("status") != status:
                    continue
                if generation_method and data["lineage"]["generation_method"] != generation_method:
                    continue
                candidates.append(data["candidate_id"])
            except (json.JSONDecodeError, KeyError):
                continue
        return sorted(candidates)
    
    def get_current_production(self) -> str | None:
        """Get current production candidate ID."""
        promoted = self.list_candidates(status="PROMOTED")
        return promoted[0] if promoted else None
    
    def _save(self, record: CandidateRecord) -> None:
        """Persist candidate record."""
        path = self.root / f"{record.candidate_id}.json"
        encoded = json.dumps(record.to_dict(), ensure_ascii=False, sort_keys=True, indent=2) + "\n"
        path.write_text(encoded, encoding="utf-8")
