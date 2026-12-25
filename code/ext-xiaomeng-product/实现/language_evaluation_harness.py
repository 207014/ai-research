"""Explicit, fail-closed language evaluation contracts.

This module is an evaluation boundary, not a language interpreter.  It accepts
only caller-supplied gold cases and verifier evidence; it never discovers data,
parses meaning with keywords, retrieves answers, or supplies templates.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Callable, Mapping, Optional, Sequence

from internal_language_cortex import _has_output_integrity


SCHEMA_VERSION = 1
SPLITS = frozenset({"train", "validation", "test"})
TASKS = frozenset({
    "unseen_rewrite", "entity_continuity", "timeline",
    "causal_restatement", "correction_persistence",
})
VERDICTS = frozenset({"PASS", "FAIL", "INCONCLUSIVE"})


class LanguageEvaluationError(ValueError):
    """Base error for malformed evaluation inputs or reports."""


class EvaluationPersistenceError(LanguageEvaluationError):
    """A report is malformed, corrupted, or cannot be safely restored."""


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    return value


def _canonical(value: Any) -> bytes:
    try:
        return json.dumps(_plain(value), ensure_ascii=False, sort_keys=True,
                          separators=(",", ":"), allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise LanguageEvaluationError("evaluation value is not JSON-safe") from exc


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise LanguageEvaluationError(f"{name} must be a non-empty string")
    return value


def _sha256_file(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    try:
        with open(path, "rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    except OSError as exc:
        raise LanguageEvaluationError(f"cannot hash evaluation artifact: {path}") from exc
    return digest.hexdigest()


def _non_negative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise LanguageEvaluationError(f"{name} must be a non-negative integer")
    return value


def _freeze_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _freeze_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return tuple(_freeze_json(item) for item in value)
    if isinstance(value, tuple):
        return tuple(_freeze_json(item) for item in value)
    return value


@dataclass(frozen=True, kw_only=True)
class LanguageEvalCase:
    """One explicit gold case; semantic meaning lives only in its verifier."""

    case_id: str
    split: str
    task: str
    input: Any
    gold: Mapping[str, Any]
    allowed_variants: tuple[Any, ...] = ()
    source_path: Optional[str] = None
    source_sha256: Optional[str] = None
    content_sha256: Optional[str] = None
    require_unseen: bool = False
    require_correction: bool = False
    require_restart: bool = False
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _text(self.case_id, "case_id")
        if self.split not in SPLITS:
            raise LanguageEvaluationError("split must be train, validation, or test")
        if self.task not in TASKS:
            raise LanguageEvaluationError("unsupported language evaluation task")
        if not isinstance(self.gold, Mapping):
            raise LanguageEvaluationError("gold must be a mapping")
        if not isinstance(self.allowed_variants, (tuple, list)):
            raise LanguageEvaluationError("allowed_variants must be a sequence")
        if self.source_path is not None:
            _text(self.source_path, "source_path")
            path = Path(self.source_path)
            if not path.is_file():
                raise LanguageEvaluationError("source_path must name a regular file")
            if self.source_sha256 is not None:
                actual = _sha256_file(path)
                if actual != self.source_sha256:
                    raise LanguageEvaluationError("source_path hash mismatch")
        for name in ("source_sha256", "content_sha256"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or len(value) != 64
                                      or any(char not in "0123456789abcdef" for char in value)):
                raise LanguageEvaluationError(f"{name} must be a lowercase sha256")
        for name in ("require_unseen", "require_correction", "require_restart"):
            if type(getattr(self, name)) is not bool:
                raise LanguageEvaluationError(f"{name} must be bool")
        object.__setattr__(self, "input", _freeze_json(self.input))
        object.__setattr__(self, "gold", _freeze_json(dict(self.gold)))
        object.__setattr__(self, "allowed_variants", tuple(_freeze_json(item) for item in self.allowed_variants))
        object.__setattr__(self, "metadata", _freeze_json(dict(self.metadata)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id, "split": self.split, "task": self.task,
            "input": _plain(self.input), "gold": _plain(self.gold),
            "allowed_variants": _plain(self.allowed_variants),
            "source_path": self.source_path, "source_sha256": self.source_sha256,
            "content_sha256": self.content_sha256,
            "require_unseen": self.require_unseen,
            "require_correction": self.require_correction,
            "require_restart": self.require_restart,
            "metadata": _plain(self.metadata),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "LanguageEvalCase":
        if not isinstance(value, Mapping):
            raise LanguageEvaluationError("evaluation case must be a mapping")
        allowed = {
            "case_id", "split", "task", "input", "gold", "allowed_variants",
            "source_path", "source_sha256", "content_sha256", "require_unseen",
            "require_correction", "require_restart", "metadata",
        }
        if set(value) - allowed:
            raise LanguageEvaluationError("evaluation case contains unsupported fields")
        try:
            return cls(**dict(value))
        except (TypeError, KeyError) as exc:
            raise LanguageEvaluationError("invalid evaluation case") from exc


@dataclass(frozen=True, kw_only=True)
class LanguageEvalManifest:
    """Strict explicit case collection with exact split-leakage protection."""

    cases: tuple[LanguageEvalCase, ...]
    schema: int = SCHEMA_VERSION
    manifest_hash: str = ""

    def __post_init__(self) -> None:
        if self.schema != SCHEMA_VERSION:
            raise LanguageEvaluationError("unsupported evaluation manifest schema")
        cases = tuple(self.cases)
        if not cases:
            raise LanguageEvaluationError("evaluation manifest must contain cases")
        if any(not isinstance(case, LanguageEvalCase) for case in cases):
            raise LanguageEvaluationError("manifest cases must be LanguageEvalCase instances")
        ids = [case.case_id for case in cases]
        if len(ids) != len(set(ids)):
            raise LanguageEvaluationError("evaluation case_id must be unique")
        by_content: dict[str, str] = {}
        for case in cases:
            if case.content_sha256 is None:
                continue
            prior = by_content.get(case.content_sha256)
            if prior is not None and prior != case.split:
                raise LanguageEvaluationError("content hash leaks across evaluation splits")
            by_content[case.content_sha256] = case.split
        object.__setattr__(self, "cases", cases)
        expected = _digest({"schema": self.schema, "cases": [case.to_dict() for case in cases]})
        if self.manifest_hash and self.manifest_hash != expected:
            raise LanguageEvaluationError("manifest hash mismatch")
        object.__setattr__(self, "manifest_hash", expected)

    @property
    def splits(self) -> dict[str, tuple[LanguageEvalCase, ...]]:
        return {split: tuple(case for case in self.cases if case.split == split) for split in sorted(SPLITS)}

    def to_dict(self) -> dict[str, Any]:
        return {"schema": self.schema, "cases": [case.to_dict() for case in self.cases],
                "manifest_hash": self.manifest_hash}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "LanguageEvalManifest":
        if not isinstance(value, Mapping):
            raise LanguageEvaluationError("evaluation manifest must be a mapping")
        if set(value) - {"schema", "cases", "manifest_hash"}:
            raise LanguageEvaluationError("evaluation manifest contains unsupported fields")
        raw_cases = value.get("cases")
        if not isinstance(raw_cases, list):
            raise LanguageEvaluationError("evaluation manifest cases must be a list")
        cases = tuple(LanguageEvalCase.from_dict(item) for item in raw_cases)
        return cls(cases=cases, schema=value.get("schema", SCHEMA_VERSION),
                   manifest_hash=value.get("manifest_hash", ""))

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> "LanguageEvalManifest":
        try:
            raw = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise LanguageEvaluationError("cannot strictly read evaluation manifest") from exc
        return cls.from_dict(raw)


@dataclass(frozen=True, kw_only=True)
class LanguageEvalResult:
    case_id: str
    split: str
    task: str
    verdict: str
    raw_output: Any = None
    evidence: Mapping[str, Any] = field(default_factory=dict)
    reason: str = ""
    subject_id: Optional[str] = None
    subject_revision: Optional[int] = None
    plan_id: Optional[str] = None
    topology_hash: Optional[str] = None
    model_identity: Optional[str] = None
    checkpoint_sha256: Optional[str] = None
    artifact_sha256: Optional[str] = None

    def __post_init__(self) -> None:
        _text(self.case_id, "case_id")
        if self.split not in SPLITS or self.task not in TASKS:
            raise LanguageEvaluationError("invalid result split or task")
        if self.verdict not in VERDICTS:
            raise LanguageEvaluationError("invalid evaluation verdict")
        if not isinstance(self.evidence, Mapping):
            raise LanguageEvaluationError("evidence must be a mapping")
        if self.subject_revision is not None:
            _non_negative_int(self.subject_revision, "subject_revision")
        for name in ("checkpoint_sha256", "artifact_sha256"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or len(value) != 64
                                      or any(char not in "0123456789abcdef" for char in value)):
                raise LanguageEvaluationError(f"{name} must be a lowercase sha256")
        object.__setattr__(self, "raw_output", _freeze_json(self.raw_output))
        object.__setattr__(self, "evidence", _freeze_json(dict(self.evidence)))

    def to_dict(self) -> dict[str, Any]:
        return {"case_id": self.case_id, "split": self.split, "task": self.task,
                "verdict": self.verdict, "raw_output": _plain(self.raw_output),
                "evidence": _plain(self.evidence), "reason": self.reason,
                "subject_id": self.subject_id, "subject_revision": self.subject_revision,
                "plan_id": self.plan_id, "topology_hash": self.topology_hash,
                "model_identity": self.model_identity,
                "checkpoint_sha256": self.checkpoint_sha256,
                "artifact_sha256": self.artifact_sha256}


@dataclass(frozen=True, kw_only=True)
class LanguageEvalReport:
    manifest_hash: str
    results: tuple[LanguageEvalResult, ...]
    config: Mapping[str, Any] = field(default_factory=dict)
    report_hash: str = ""

    def __post_init__(self) -> None:
        if (not isinstance(self.manifest_hash, str) or len(self.manifest_hash) != 64
                or any(char not in "0123456789abcdef" for char in self.manifest_hash)):
            raise LanguageEvaluationError("manifest_hash must be lowercase sha256")
        results = tuple(self.results)
        if any(not isinstance(item, LanguageEvalResult) for item in results):
            raise LanguageEvaluationError("report results are invalid")
        object.__setattr__(self, "results", results)
        object.__setattr__(self, "config", _freeze_json(dict(self.config)))
        payload = {"schema": SCHEMA_VERSION, "manifest_hash": self.manifest_hash,
                   "results": [item.to_dict() for item in results],
                   "config": _plain(self.config)}
        expected = _digest(payload)
        if self.report_hash and self.report_hash != expected:
            raise EvaluationPersistenceError("report hash mismatch")
        object.__setattr__(self, "report_hash", expected)

    @property
    def verdict(self) -> str:
        verdicts = {item.verdict for item in self.results}
        if "FAIL" in verdicts:
            return "FAIL"
        if not self.results or "INCONCLUSIVE" in verdicts:
            return "INCONCLUSIVE"
        return "PASS"

    def to_dict(self) -> dict[str, Any]:
        return {"schema": SCHEMA_VERSION, "manifest_hash": self.manifest_hash,
                "results": [item.to_dict() for item in self.results],
                "config": _plain(self.config), "verdict": self.verdict,
                "report_hash": self.report_hash}

    def save(self, path: str | os.PathLike[str]) -> None:
        target = Path(path)
        payload = self.to_dict()
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True,
                             separators=(",", ":")).encode("utf-8")
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp",
                                         dir=str(target.parent))
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(encoded)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, target)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "LanguageEvalReport":
        if not isinstance(value, Mapping):
            raise EvaluationPersistenceError("evaluation report must be a mapping")
        allowed = {"schema", "manifest_hash", "results", "config", "verdict", "report_hash"}
        if set(value) - allowed or value.get("schema") != SCHEMA_VERSION:
            raise EvaluationPersistenceError("unsupported evaluation report schema")
        raw_results = value.get("results")
        if not isinstance(raw_results, list):
            raise EvaluationPersistenceError("evaluation report results must be a list")
        results = []
        for item in raw_results:
            if not isinstance(item, Mapping):
                raise EvaluationPersistenceError("invalid evaluation result")
            try:
                results.append(LanguageEvalResult(**dict(item)))
            except (TypeError, KeyError, ValueError) as exc:
                raise EvaluationPersistenceError("invalid evaluation result") from exc
        report = cls(manifest_hash=value.get("manifest_hash", ""), results=tuple(results),
                     config=value.get("config", {}), report_hash=value.get("report_hash", ""))
        declared = value.get("verdict")
        if declared != report.verdict:
            raise EvaluationPersistenceError("report verdict mismatch")
        return report

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> "LanguageEvalReport":
        try:
            raw = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise EvaluationPersistenceError("cannot read evaluation report") from exc
        return cls.from_dict(raw)


Verifier = Callable[[LanguageEvalCase, Any], Optional[Mapping[str, Any]]]
Expression = Callable[[LanguageEvalCase], Any]


@dataclass(frozen=True, kw_only=True)
class LanguageObservation:
    """One open-ended exchange recorded for human review, not auto-scored."""

    turn_id: int
    input_text: Any
    raw_model_output: Any = None
    output_content: Any = None
    output_source: str = "abstain"
    output_status: str = "ABSTAINED"
    subject_id: Optional[str] = None
    subject_revision: Optional[int] = None
    plan_id: Optional[str] = None
    topology_hash: Optional[str] = None
    intuition_state_ref: Any = None
    input_events: tuple[Any, ...] = ()
    output_events: tuple[Any, ...] = ()
    structural_integrity: bool = False
    copied_context_ratio: Optional[float] = None
    human_review_status: str = "PENDING"
    semantic_understanding: bool = False
    reason: str = ""

    def __post_init__(self) -> None:
        _non_negative_int(self.turn_id, "turn_id")
        if self.output_source not in {"internal_expression", "abstain"}:
            raise LanguageEvaluationError("invalid observation output source")
        if self.output_status not in {"EXPRESSED", "ABSTAINED", "INCONCLUSIVE"}:
            raise LanguageEvaluationError("invalid observation output status")
        if self.human_review_status not in {"PENDING", "SUPPORTED", "NOT_SUPPORTED", "CONTRADICTED"}:
            raise LanguageEvaluationError("invalid human review status")
        if type(self.semantic_understanding) is not bool or type(self.structural_integrity) is not bool:
            raise LanguageEvaluationError("observation flags must be bool")
        if self.subject_revision is not None:
            _non_negative_int(self.subject_revision, "subject_revision")
        if self.copied_context_ratio is not None:
            if isinstance(self.copied_context_ratio, bool) or not isinstance(self.copied_context_ratio, (int, float)) \
                    or not math.isfinite(float(self.copied_context_ratio)) \
                    or not 0.0 <= float(self.copied_context_ratio) <= 1.0:
                raise LanguageEvaluationError("copied_context_ratio must be between 0 and 1")
        object.__setattr__(self, "input_text", _freeze_json(self.input_text))
        object.__setattr__(self, "raw_model_output", _freeze_json(self.raw_model_output))
        object.__setattr__(self, "output_content", _freeze_json(self.output_content))
        object.__setattr__(self, "intuition_state_ref", _freeze_json(self.intuition_state_ref))
        object.__setattr__(self, "input_events", tuple(_freeze_json(item) for item in self.input_events))
        object.__setattr__(self, "output_events", tuple(_freeze_json(item) for item in self.output_events))
        object.__setattr__(self, "semantic_understanding", False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_id": self.turn_id, "input_text": _plain(self.input_text),
            "raw_model_output": _plain(self.raw_model_output),
            "output_content": _plain(self.output_content),
            "output_source": self.output_source, "output_status": self.output_status,
            "subject_id": self.subject_id, "subject_revision": self.subject_revision,
            "plan_id": self.plan_id, "topology_hash": self.topology_hash,
            "intuition_state_ref": _plain(self.intuition_state_ref),
            "input_events": _plain(self.input_events), "output_events": _plain(self.output_events),
            "structural_integrity": self.structural_integrity,
            "copied_context_ratio": self.copied_context_ratio,
            "human_review_status": self.human_review_status,
            "semantic_understanding": False, "reason": self.reason,
        }


@dataclass(frozen=True, kw_only=True)
class LanguageObservationReport:
    """Hash-bound transcript of real outputs awaiting human review."""

    subject_id: str
    observations: tuple[LanguageObservation, ...] = ()
    config: Mapping[str, Any] = field(default_factory=dict)
    report_hash: str = ""

    def __post_init__(self) -> None:
        _text(self.subject_id, "subject_id")
        observations = tuple(self.observations)
        if any(not isinstance(item, LanguageObservation) for item in observations):
            raise LanguageEvaluationError("invalid language observation")
        turns = [item.turn_id for item in observations]
        if len(turns) != len(set(turns)):
            raise LanguageEvaluationError("observation turn_id must be unique")
        object.__setattr__(self, "observations", observations)
        object.__setattr__(self, "config", _freeze_json(dict(self.config)))
        payload = {"schema": SCHEMA_VERSION, "subject_id": self.subject_id,
                   "observations": [item.to_dict() for item in observations],
                   "config": _plain(self.config)}
        expected = _digest(payload)
        if self.report_hash and self.report_hash != expected:
            raise EvaluationPersistenceError("observation report hash mismatch")
        object.__setattr__(self, "report_hash", expected)

    def to_dict(self) -> dict[str, Any]:
        return {"schema": SCHEMA_VERSION, "subject_id": self.subject_id,
                "observations": [item.to_dict() for item in self.observations],
                "config": _plain(self.config), "human_review_status": "PENDING",
                "semantic_understanding": False, "report_hash": self.report_hash}

    def append(self, observation: LanguageObservation) -> "LanguageObservationReport":
        if observation.subject_id != self.subject_id:
            raise LanguageEvaluationError("observation subject identity mismatch")
        return LanguageObservationReport(subject_id=self.subject_id,
                                          observations=self.observations + (observation,),
                                          config=self.config)

    def save(self, path: str | os.PathLike[str]) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        encoded = json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True,
                             separators=(",", ":")).encode("utf-8")
        fd, temporary = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp",
                                         dir=str(target.parent))
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(encoded)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, target)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "LanguageObservationReport":
        if not isinstance(value, Mapping) or value.get("schema") != SCHEMA_VERSION:
            raise EvaluationPersistenceError("unsupported observation report schema")
        allowed = {"schema", "subject_id", "observations", "config",
                   "human_review_status", "semantic_understanding", "report_hash"}
        if set(value) - allowed or value.get("human_review_status") != "PENDING" \
                or value.get("semantic_understanding") is not False:
            raise EvaluationPersistenceError("observation report contains unsupported state")
        raw = value.get("observations")
        if not isinstance(raw, list):
            raise EvaluationPersistenceError("observation report observations must be a list")
        observations = []
        for item in raw:
            if not isinstance(item, Mapping):
                raise EvaluationPersistenceError("invalid observation record")
            try:
                observations.append(LanguageObservation(**dict(item)))
            except (TypeError, KeyError, ValueError) as exc:
                raise EvaluationPersistenceError("invalid observation record") from exc
        return cls(subject_id=value.get("subject_id", ""), observations=tuple(observations),
                   config=value.get("config", {}), report_hash=value.get("report_hash", ""))

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> "LanguageObservationReport":
        try:
            raw = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise EvaluationPersistenceError("cannot read observation report") from exc
        return cls.from_dict(raw)


def context_copy_ratio(output: Any, context: Any) -> Optional[float]:
    """Return a bounded lexical overlap diagnostic; it is never a semantic score."""
    if not isinstance(output, str) or not output or not isinstance(context, str) or not context:
        return None
    visible = [char for char in output if not char.isspace()]
    if not visible:
        return 0.0
    return min(1.0, sum(char in context for char in visible) / len(visible))


class LanguageEvaluationRunner:
    """Run explicit cases without interpreting their gold structures."""

    def __init__(self, manifest: LanguageEvalManifest, *, subject: Any = None,
                 expression: Optional[Expression] = None,
                 verifiers: Optional[Mapping[str, Verifier]] = None,
                 model_identity: Optional[str] = None,
                 checkpoint_sha256: Optional[str] = None,
                 artifact_sha256: Optional[str] = None) -> None:
        if not isinstance(manifest, LanguageEvalManifest):
            raise TypeError("manifest must be LanguageEvalManifest")
        if subject is None and expression is None:
            raise LanguageEvaluationError("an explicit subject or expression is required")
        self.manifest = manifest
        self.subject = subject
        self.expression = expression
        self.verifiers = dict(verifiers or {})
        self.model_identity = model_identity
        self.checkpoint_sha256 = checkpoint_sha256
        self.artifact_sha256 = artifact_sha256

    def _obtain_output(self, case: LanguageEvalCase) -> tuple[Any, dict[str, Any]]:
        if self.expression is not None:
            return self.expression(case), {}
        receipt = self.subject.tick(user=_plain(case.input), expression=True)
        expression = getattr(receipt, "expression", None)
        output = getattr(expression, "content", None) if expression is not None else None
        plan = getattr(self.subject, "plan_snapshot", lambda: None)() or {}
        return output, {
            "subject_id": getattr(self.subject, "subject_id", None),
            "subject_revision": getattr(self.subject, "revision", None),
            "plan_id": plan.get("plan_id") if isinstance(plan, Mapping) else None,
            "topology_hash": plan.get("topology_hash") if isinstance(plan, Mapping) else None,
            "receipt_status": getattr(receipt, "status", None),
        }

    def evaluate_case(self, case: LanguageEvalCase) -> LanguageEvalResult:
        if not isinstance(case, LanguageEvalCase):
            raise TypeError("case must be LanguageEvalCase")
        try:
            raw, provenance = self._obtain_output(case)
        except Exception as exc:
            return LanguageEvalResult(
                case_id=case.case_id, split=case.split, task=case.task,
                verdict="INCONCLUSIVE", reason=f"execution error: {type(exc).__name__}: {exc}",
            )
        if isinstance(raw, str) and not _has_output_integrity(raw):
            return LanguageEvalResult(
                case_id=case.case_id, split=case.split, task=case.task,
                verdict="FAIL", raw_output=raw, evidence=provenance,
                reason="output failed structural integrity gate",
                subject_id=provenance.get("subject_id"),
                subject_revision=provenance.get("subject_revision"),
                plan_id=provenance.get("plan_id"), topology_hash=provenance.get("topology_hash"),
                model_identity=self.model_identity, checkpoint_sha256=self.checkpoint_sha256,
                artifact_sha256=self.artifact_sha256,
            )
        verifier = self.verifiers.get(case.task)
        if verifier is None:
            verdict, reason, evidence = "INCONCLUSIVE", "no explicit semantic verifier", {}
        else:
            try:
                evidence_value = verifier(case, raw)
                if not isinstance(evidence_value, Mapping) or type(evidence_value.get("verified")) is not bool:
                    verdict, reason, evidence = "INCONCLUSIVE", "verifier returned no boolean evidence", {}
                else:
                    evidence = dict(evidence_value)
                    verdict = "PASS" if evidence["verified"] else "FAIL"
                    reason = "verifier evidence accepted" if verdict == "PASS" else "verifier rejected output"
            except Exception as exc:
                verdict, reason, evidence = "INCONCLUSIVE", f"verifier error: {type(exc).__name__}: {exc}", {}
        merged = {**provenance, **evidence}
        return LanguageEvalResult(
            case_id=case.case_id, split=case.split, task=case.task,
            verdict=verdict, raw_output=raw, evidence=merged, reason=reason,
            subject_id=provenance.get("subject_id"),
            subject_revision=provenance.get("subject_revision"),
            plan_id=provenance.get("plan_id"), topology_hash=provenance.get("topology_hash"),
            model_identity=self.model_identity, checkpoint_sha256=self.checkpoint_sha256,
            artifact_sha256=self.artifact_sha256,
        )

    def run(self, *, config: Optional[Mapping[str, Any]] = None) -> LanguageEvalReport:
        results = tuple(self.evaluate_case(case) for case in self.manifest.cases)
        return LanguageEvalReport(manifest_hash=self.manifest.manifest_hash,
                                  results=results, config=config or {})


class LanguageObservationRunner:
    """Record open-ended subject exchanges without gold-answer scoring."""

    def __init__(self, subject: Any, *, subject_id: Optional[str] = None,
                 report: Optional[LanguageObservationReport] = None) -> None:
        if subject is None or not callable(getattr(subject, "tick", None)):
            raise LanguageEvaluationError("an IntegratedSubject-like subject is required")
        self.subject = subject
        self.subject_id = subject_id or getattr(subject, "subject_id", None)
        _text(self.subject_id, "subject_id")
        if report is not None and report.subject_id != self.subject_id:
            raise LanguageEvaluationError("observation report subject identity mismatch")
        self._report = report or LanguageObservationReport(subject_id=self.subject_id)
        self._last_receipt = None
        self._next_turn = (self._report.observations[-1].turn_id + 1
                            if self._report.observations else 1)

    @property
    def report(self) -> LanguageObservationReport:
        return self._report

    @property
    def last_receipt(self) -> Any:
        return self._last_receipt

    def observe(self, input_text: Any) -> LanguageObservation:
        before = len(getattr(self.subject, "journal", ()))
        receipt = self.subject.tick(user=input_text, expression=True)
        self._last_receipt = receipt
        expression = getattr(receipt, "expression", None)
        output_content = getattr(expression, "content", None) if expression is not None else None
        output_source = getattr(expression, "source", "abstain") if expression is not None else "abstain"
        output_status = getattr(expression, "status", "ABSTAINED") if expression is not None else "ABSTAINED"
        raw_trace = None
        cortex = getattr(self.subject, "organs", {}).get("language_cortex") \
            if isinstance(getattr(self.subject, "organs", None), Mapping) else None
        if cortex is not None:
            raw_trace = getattr(cortex, "last_output_trace", None)
            if not isinstance(raw_trace, Mapping):
                model = getattr(cortex, "_model", None)
                raw_value = getattr(model, "last_raw_output", None)
                if raw_value is not None:
                    raw_trace = {
                        "raw_model_output": raw_value,
                        "structural_integrity": output_content not in (None, ""),
                        "output_source": output_source,
                        "output_status": output_status,
                    }
        if not isinstance(raw_trace, Mapping):
            raw_trace = {}
        plan = getattr(self.subject, "plan_snapshot", lambda: None)() or {}
        events = tuple(getattr(receipt, "events", ()))
        observation = LanguageObservation(
            turn_id=self._next_turn, input_text=input_text,
            raw_model_output=raw_trace.get("raw_model_output"), output_content=output_content,
            output_source=output_source, output_status=output_status,
            subject_id=self.subject_id, subject_revision=getattr(receipt, "revision", None),
            plan_id=plan.get("plan_id") if isinstance(plan, Mapping) else None,
            topology_hash=plan.get("topology_hash") if isinstance(plan, Mapping) else None,
            intuition_state_ref=plan.get("intuition_state_ref") if isinstance(plan, Mapping) else None,
            input_events=tuple(event.to_dict() if callable(getattr(event, "to_dict", None)) else event
                               for event in events if getattr(event, "source", None) != "self"),
            output_events=tuple(event.to_dict() if callable(getattr(event, "to_dict", None)) else event
                                for event in events if getattr(event, "source", None) == "self"),
            structural_integrity=bool(raw_trace.get("structural_integrity", output_status == "EXPRESSED")),
            copied_context_ratio=raw_trace.get("copied_context_ratio"),
            reason=raw_trace.get("reason") or getattr(receipt, "error", None) or "",
        )
        self._report = self._report.append(observation)
        self._next_turn += 1
        return observation


__all__ = [
    "EvaluationPersistenceError", "LanguageEvalCase", "LanguageEvalManifest",
    "LanguageEvalResult", "LanguageEvalReport", "LanguageEvaluationError",
    "LanguageEvaluationRunner", "LanguageObservation", "LanguageObservationReport",
    "LanguageObservationRunner", "context_copy_ratio", "SCHEMA_VERSION", "SPLITS",
    "TASKS", "VERDICTS",
]
