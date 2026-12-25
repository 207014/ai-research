"""Evaluation infrastructure: frozen manifests, protocol runner, and candidate registry."""
from xiaomeng.evaluation.manifests import EvaluationCase, EvaluationManifest, ManifestStore
from xiaomeng.evaluation.registry import CandidateLineage, CandidateRecord, CandidateRegistry, CandidateStatus
from xiaomeng.evaluation.runner import CaseResult, EvaluationRun, EvaluationRunner

__all__ = [
    "EvaluationCase",
    "EvaluationManifest",
    "ManifestStore",
    "CandidateLineage",
    "CandidateRecord",
    "CandidateRegistry",
    "CandidateStatus",
    "CaseResult",
    "EvaluationRun",
    "EvaluationRunner",
]
