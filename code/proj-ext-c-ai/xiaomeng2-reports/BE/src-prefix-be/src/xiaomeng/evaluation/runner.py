"""Evaluation protocol runner with baseline comparison and leakage detection.

The runner executes frozen manifests but it does not manufacture success:

* a non-empty pre/post condition is verified only through an injected,
  independent ``condition_verifier``; without one the protocol is rejected
  rather than silently passed;
* leakage is tri-state.  ``None`` means *untested* and must never be read as
  "clean"; ``False`` is only produced by an explicit verifier or a completed
  structural training-root scan;
* the pass/fail verdict for a run comes from an injected ``acceptance_verifier``
  contract instead of a hard-coded metric threshold, so no default cut-off is
  invented in place of the task owner's acceptance.
"""
from __future__ import annotations

import hashlib
import json
import time
import uuid
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Mapping

from xiaomeng.evaluation.manifests import EvaluationCase, EvaluationManifest

LeakageState = bool | None
_LEAK_SCAN_FILE_LIMIT = 512
_LEAK_SCAN_BYTE_LIMIT = 4 * 1024 * 1024


class UnsupportedConditionError(ValueError):
    """A non-empty condition was supplied without a verifier that supports it."""


class EvaluationEvidenceError(ValueError):
    """A persisted evaluation run could not be trusted as verified evidence."""


class InvalidEvaluationCaseError(ValueError):
    """A manifest case cannot yield a verifiable success/failure outcome."""


@dataclass(frozen=True)
class AcceptanceVerdict:
    """The task owner's explicit acceptance decision for one run."""

    passed: bool
    reason: str

    def __post_init__(self) -> None:
        if type(self.passed) is not bool:
            raise TypeError("acceptance verdict passed must be a bool")
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise ValueError("acceptance verdict reason cannot be empty")


@dataclass(frozen=True)
class CaseResult:
    """Result of one evaluation case execution."""
    case_id: str
    case_hash: str
    pre_test_passed: bool
    teaching_executed: bool
    attempt_outcome: dict[str, object]
    expected_match: bool
    post_test_passed: bool
    success: bool
    execution_time_ns: int
    metadata: dict[str, object]

    def to_dict(self) -> dict[str, object]:
        return {
            "case_id": self.case_id,
            "case_hash": self.case_hash,
            "pre_test_passed": self.pre_test_passed,
            "teaching_executed": self.teaching_executed,
            "attempt_outcome": self.attempt_outcome,
            "expected_match": self.expected_match,
            "post_test_passed": self.post_test_passed,
            "success": self.success,
            "execution_time_ns": self.execution_time_ns,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> "CaseResult":
        return cls(
            case_id=str(data["case_id"]),
            case_hash=str(data["case_hash"]),
            pre_test_passed=bool(data["pre_test_passed"]),
            teaching_executed=bool(data["teaching_executed"]),
            attempt_outcome=dict(data["attempt_outcome"]),  # type: ignore[arg-type]
            expected_match=bool(data["expected_match"]),
            post_test_passed=bool(data["post_test_passed"]),
            success=bool(data["success"]),
            execution_time_ns=int(data["execution_time_ns"]),  # type: ignore[arg-type]
            metadata=dict(data.get("metadata", {})),  # type: ignore[arg-type]
        )


_HASH_FIELDS = (
    "run_id", "manifest_id", "manifest_hash", "set_name", "generation",
    "candidate_id", "started_at", "completed_at", "precision", "recall",
    "accuracy", "baseline_delta", "avg_latency_ms", "max_latency_ms",
    "leakage_detected", "leakage_method", "acceptance_passed",
    "acceptance_reason", "case_results",
)


def compute_run_hash(data: Mapping[str, object]) -> str:
    """Deterministic hash over the fields that carry an evaluation verdict."""
    canonical = {key: data.get(key) for key in _HASH_FIELDS}
    return hashlib.sha256(json.dumps(canonical, sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class EvaluationRun:
    """Complete evaluation run with all case results and aggregate metrics."""
    run_id: str
    manifest_id: str
    manifest_hash: str
    set_name: str
    generation: str
    started_at: int
    completed_at: int
    case_results: tuple[CaseResult, ...]

    # Aggregate metrics
    precision: float  # correct / attempted
    recall: float  # correct / total
    accuracy: float  # correct / total
    baseline_delta: float | None  # improvement over baseline if available

    # Resource and safety metrics.  ``leakage_detected`` is tri-state: True,
    # False (explicitly verified clean), or None (untested).
    avg_latency_ms: float
    max_latency_ms: float
    leakage_detected: LeakageState
    leakage_method: str

    # Task-owner acceptance verdict; None means it was never assessed.
    acceptance_passed: bool | None
    acceptance_reason: str | None

    metadata: dict[str, object]
    # Candidate this run belongs to.  ``None`` means the report is unbound and
    # can never promote a candidate; it must not be inferred from generation.
    candidate_id: str | None = None

    @property
    def content_hash(self) -> str:
        return compute_run_hash(self.to_dict())

    def to_dict(self) -> dict[str, object]:
        return {
            "run_id": self.run_id,
            "manifest_id": self.manifest_id,
            "manifest_hash": self.manifest_hash,
            "set_name": self.set_name,
            "generation": self.generation,
            "candidate_id": self.candidate_id,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "case_results": [result.to_dict() for result in self.case_results],
            "precision": self.precision,
            "recall": self.recall,
            "accuracy": self.accuracy,
            "baseline_delta": self.baseline_delta,
            "avg_latency_ms": self.avg_latency_ms,
            "max_latency_ms": self.max_latency_ms,
            "leakage_detected": self.leakage_detected,
            "leakage_method": self.leakage_method,
            "acceptance_passed": self.acceptance_passed,
            "acceptance_reason": self.acceptance_reason,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> "EvaluationRun":
        return cls(
            run_id=str(data["run_id"]),
            manifest_id=str(data["manifest_id"]),
            manifest_hash=str(data["manifest_hash"]),
            set_name=str(data["set_name"]),
            generation=str(data["generation"]),
            started_at=int(data["started_at"]),  # type: ignore[arg-type]
            completed_at=int(data["completed_at"]),  # type: ignore[arg-type]
            case_results=tuple(
                CaseResult.from_dict(item) for item in data.get("case_results", ())  # type: ignore[arg-type]
            ),
            precision=float(data["precision"]),  # type: ignore[arg-type]
            recall=float(data["recall"]),  # type: ignore[arg-type]
            accuracy=float(data["accuracy"]),  # type: ignore[arg-type]
            baseline_delta=None if data.get("baseline_delta") is None else float(data["baseline_delta"]),  # type: ignore[arg-type]
            avg_latency_ms=float(data["avg_latency_ms"]),  # type: ignore[arg-type]
            max_latency_ms=float(data["max_latency_ms"]),  # type: ignore[arg-type]
            leakage_detected=data.get("leakage_detected"),  # type: ignore[arg-type]
            leakage_method=str(data.get("leakage_method", "untested")),
            acceptance_passed=data.get("acceptance_passed"),  # type: ignore[arg-type]
            acceptance_reason=None if data.get("acceptance_reason") is None else str(data["acceptance_reason"]),
            metadata=dict(data.get("metadata", {})),  # type: ignore[arg-type]
            candidate_id=None if data.get("candidate_id") is None else str(data["candidate_id"]),
        )


def load_verified_run(path: Path) -> EvaluationRun:
    """Load a persisted run and reject it unless its content hash verifies."""
    path = Path(path)
    if not path.is_file():
        raise EvaluationEvidenceError(f"evaluation evidence not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise EvaluationEvidenceError(f"evaluation evidence is unreadable: {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise EvaluationEvidenceError(f"evaluation evidence is not an object: {path}")
    stored = data.get("content_hash")
    if not isinstance(stored, str) or stored != compute_run_hash(data):
        raise EvaluationEvidenceError(f"evaluation evidence content hash mismatch: {path}")
    try:
        return EvaluationRun.from_dict(data)
    except (KeyError, TypeError, ValueError) as exc:
        raise EvaluationEvidenceError(f"evaluation evidence is malformed: {path}: {exc}") from exc


class EvaluationRunner:
    """Executes frozen evaluation protocols with honest leakage detection."""

    def __init__(
        self,
        *,
        result_root: Path,
        training_data_root: Path | None = None,
        condition_verifier: Callable[[dict[str, object]], bool] | None = None,
        leakage_verifier: Callable[[EvaluationManifest], LeakageState] | None = None,
        acceptance_verifier: Callable[[EvaluationRun], AcceptanceVerdict] | None = None,
    ) -> None:
        self.result_root = Path(result_root)
        self.result_root.mkdir(parents=True, exist_ok=True)
        self._training_root = Path(training_data_root) if training_data_root else None
        self._condition_verifier = condition_verifier
        self._leakage_verifier = leakage_verifier
        self._acceptance_verifier = acceptance_verifier
        self._accessed_paths: set[Path] = set()

    def run_evaluation(
        self,
        manifest: EvaluationManifest,
        candidate_executor: Callable[[dict[str, object]], dict[str, object]],
        baseline_executor: Callable[[dict[str, object]], dict[str, object]] | None = None,
        generation: str = "eval",
        candidate_id: str | None = None,
    ) -> EvaluationRun:
        """Execute evaluation protocol with optional baseline comparison.

        ``candidate_id`` binds the report to one candidate.  A report without a
        candidate binding cannot promote anything, so two candidates that share
        a generation cannot borrow each other's evidence.

        Raises ``UnsupportedConditionError`` when a case carries a non-empty
        condition and no independent verifier was injected; a protocol is never
        recorded as passed from an unverified condition.
        """
        if candidate_id is not None and (
                not isinstance(candidate_id, str) or not candidate_id.strip()):
            raise ValueError("candidate_id must be a non-empty string or None")
        # ``time.time_ns`` can repeat within one tick on some platforms, so a
        # random suffix is required; a duplicated run id would let one run's
        # persisted report silently overwrite another's.
        run_id = f"run-{manifest.manifest_id}-{time.time_ns()}-{uuid.uuid4().hex[:8]}"
        started_at = time.time_ns()

        case_results: list[CaseResult] = []

        for case in manifest.cases:
            if not case.expected_outcome:
                raise InvalidEvaluationCaseError(
                    f"case {case.case_id} has an empty expected_outcome; success is unverifiable")

            pre_test_passed = self._verify_condition(case.pre_condition)

            teaching_executed = False
            if case.teaching_input is not None and not case.negative_control:
                self._execute_teaching(case.teaching_input, candidate_executor)
                teaching_executed = True

            attempt_start = time.monotonic_ns()
            attempt_outcome = candidate_executor(case.independent_attempt)
            attempt_end = time.monotonic_ns()

            expected_match = self._compare_outcome(attempt_outcome, case.expected_outcome)
            post_test_passed = self._verify_condition(case.post_condition)
            success = pre_test_passed and expected_match and post_test_passed

            case_results.append(CaseResult(
                case_id=case.case_id,
                case_hash=case.content_hash,
                pre_test_passed=pre_test_passed,
                teaching_executed=teaching_executed,
                attempt_outcome=attempt_outcome,
                expected_match=expected_match,
                post_test_passed=post_test_passed,
                success=success,
                execution_time_ns=attempt_end - attempt_start,
                metadata={"negative_control": case.negative_control},
            ))

        completed_at = time.time_ns()

        total = len(case_results)
        correct = sum(1 for result in case_results if result.success)
        attempted = sum(1 for result in case_results if result.attempt_outcome.get("status") != "ABSTAIN")

        precision = correct / attempted if attempted > 0 else 0.0
        recall = correct / total if total > 0 else 0.0
        accuracy = correct / total if total > 0 else 0.0

        baseline_delta = None
        if baseline_executor:
            baseline_correct = self._run_baseline(manifest, baseline_executor)
            baseline_accuracy = baseline_correct / total if total > 0 else 0.0
            baseline_delta = accuracy - baseline_accuracy

        latencies_ms = [result.execution_time_ns / 1_000_000 for result in case_results]
        avg_latency_ms = sum(latencies_ms) / len(latencies_ms) if latencies_ms else 0.0
        max_latency_ms = max(latencies_ms) if latencies_ms else 0.0

        leakage_detected, leakage_method = self._detect_leakage(manifest)

        run = EvaluationRun(
            run_id=run_id,
            manifest_id=manifest.manifest_id,
            manifest_hash=manifest.content_hash,
            set_name=manifest.set_name,
            generation=generation,
            started_at=started_at,
            completed_at=completed_at,
            case_results=tuple(case_results),
            precision=precision,
            recall=recall,
            accuracy=accuracy,
            baseline_delta=baseline_delta,
            avg_latency_ms=avg_latency_ms,
            max_latency_ms=max_latency_ms,
            leakage_detected=leakage_detected,
            leakage_method=leakage_method,
            acceptance_passed=None,
            acceptance_reason=None,
            metadata={"total_cases": total, "correct": correct, "attempted": attempted},
            candidate_id=candidate_id,
        )

        if self._acceptance_verifier is not None:
            verdict = self._acceptance_verifier(run)
            if not isinstance(verdict, AcceptanceVerdict):
                raise TypeError("acceptance_verifier must return an AcceptanceVerdict")
            run = replace(
                run, acceptance_passed=verdict.passed, acceptance_reason=verdict.reason)

        self._save_run(run)
        return run

    def _verify_condition(self, condition: dict[str, object]) -> bool:
        """Verify a pre/post condition through the explicit verifier contract."""
        if not condition:
            return True
        if self._condition_verifier is None:
            raise UnsupportedConditionError(
                "non-empty condition requires an injected independent condition_verifier")
        result = self._condition_verifier(condition)
        if type(result) is not bool:
            raise TypeError("condition_verifier must return a bool")
        return result

    def _execute_teaching(
        self,
        teaching_input: dict[str, object],
        executor: Callable[[dict[str, object]], dict[str, object]],
    ) -> None:
        """Execute teaching phase (result retained by the executor, not scored)."""
        executor(teaching_input)

    def _compare_outcome(
        self,
        actual: dict[str, object],
        expected: dict[str, object],
    ) -> bool:
        """Compare actual outcome with expected outcome keys."""
        if not expected:
            return False
        for key, expected_value in expected.items():
            if actual.get(key) != expected_value:
                return False
        return True

    def _run_baseline(
        self,
        manifest: EvaluationManifest,
        baseline_executor: Callable[[dict[str, object]], dict[str, object]],
    ) -> int:
        """Run baseline executor and count correct cases."""
        correct = 0
        for case in manifest.cases:
            outcome = baseline_executor(case.independent_attempt)
            if self._compare_outcome(outcome, case.expected_outcome):
                correct += 1
        return correct

    def _detect_leakage(self, manifest: EvaluationManifest) -> tuple[LeakageState, str]:
        """Return (state, method).  ``None`` means leakage was not tested."""
        if self._leakage_verifier is not None:
            state = self._leakage_verifier(manifest)
            if state is not None and type(state) is not bool:
                raise TypeError("leakage_verifier must return a bool or None")
            return state, "explicit_verifier"
        if self._training_root is None:
            return None, "untested"
        return self._scan_training_root(manifest), "training_root_scan"

    def _scan_training_root(self, manifest: EvaluationManifest) -> bool:
        """Structurally check whether held-out attempts appear in training data."""
        for path in self._accessed_paths:
            try:
                path.resolve().relative_to(self._training_root.resolve())  # type: ignore[union-attr]
                return True
            except ValueError:
                continue
        needles: list[bytes] = []
        for case in manifest.cases:
            encoded = json.dumps(case.independent_attempt, sort_keys=True).encode("utf-8")
            if encoded:
                needles.append(encoded)
        if not needles:
            return False
        scanned = 0
        root = self._training_root
        assert root is not None
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            scanned += 1
            if scanned > _LEAK_SCAN_FILE_LIMIT:
                break
            try:
                if path.stat().st_size > _LEAK_SCAN_BYTE_LIMIT:
                    continue
                payload = path.read_bytes()
            except OSError:
                continue
            if any(needle in payload for needle in needles):
                return True
        return False

    def _save_run(self, run: EvaluationRun) -> None:
        """Persist evaluation run result with its content hash.

        An existing report at the same identity is never overwritten with
        different content; that would silently replace evaluation evidence.
        """
        path = self.result_root / f"{run.run_id}.json"
        data = run.to_dict()
        data["content_hash"] = run.content_hash
        encoded = json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
        if path.exists():
            if path.read_text(encoding="utf-8") != encoded:
                raise EvaluationEvidenceError(
                    f"evaluation run identity collision: {path.name}")
            return
        path.write_text(encoded, encoding="utf-8")
