"""Fail-closed filesystem environment adapter.

The adapter is the only place where file-operation action codes and parameter
shapes are interpreted.  ``FileExecutor`` performs mutations, while
``RealFileVerifier`` independently probes the resulting filesystem state.
Execution receipts are deliberately not exposed as verification evidence.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping

from cognitive_contracts import (
    Action,
    EvidenceStatus,
    Observation,
    Outcome,
    VerificationStatus,
)
from environment_adapter import AdapterState, EnvironmentAdapter
from file_executor import FileExecutor
from real_verifiers import RealDirSafety, RealFileVerifier


class FileEnvironmentAdapter:
    """A bounded, real filesystem implementation of ``EnvironmentAdapter``.

    Action parameter conventions are intentionally local to this class:

    * code ``0``: read, ``{"path": "..."}``
    * code ``1``: write, ``{"path": "...", "content": "..."}``
    * code ``2``: delete, ``{"path": "..."}``
    * code ``3``: list, ``{"path": "..."}`` (empty path means the root)

    The executor's result is an execution receipt only.  A successful execute
    call therefore always returns ``UNVERIFIED`` with ``OBSERVED`` evidence;
    only ``verify`` can create a verified outcome.
    """

    READ = 0
    WRITE = 1
    DELETE = 2
    LIST = 3
    ACTION_SPACE_REF = "file-actions"
    DEFAULT_ACTION_SPACE = (READ, WRITE, DELETE, LIST)

    def __init__(
        self,
        environment_id: str = "file-environment",
        environment_version: str = "1.0.0",
        workdir: str | os.PathLike[str] | None = None,
        *,
        allow_delete: bool = False,
        action_space: tuple[int, ...] = DEFAULT_ACTION_SPACE,
        action_space_ref: str = ACTION_SPACE_REF,
    ) -> None:
        self._environment_id = self._validate_text(environment_id, "environment_id")
        self._environment_version = self._validate_text(
            environment_version, "environment_version"
        )
        self._action_space = self._validate_action_space(action_space)
        self._action_space_ref = self._validate_text(
            action_space_ref, "action_space_ref"
        )
        if not isinstance(allow_delete, bool):
            raise TypeError("allow_delete must be bool")
        self._allow_delete = allow_delete

        # FileExecutor owns directory creation and all mutations.  The adapter
        # retains the resolved root solely to enforce the same boundary before
        # dispatch and before independent verification.
        self._executor = FileExecutor(
            workdir=os.fspath(workdir) if workdir is not None else "C:/AI/xiaomeng成品/实现/task_workdir"
        )
        self._workdir = Path(self._executor.workdir).resolve(strict=False)
        self._verifier = RealFileVerifier()
        self._interrupted = False
        self._sequence = 0
        self._issued: dict[str, tuple[str, int, str, str | None]] = {}
        self._execution_receipts: dict[str, Any] = {}
        self._last_execution_receipt: Any = None

    @staticmethod
    def _validate_text(value: Any, name: str) -> str:
        if not isinstance(value, str):
            raise TypeError(f"{name} must be a string")
        if not value.strip():
            raise ValueError(f"{name} cannot be empty")
        return value

    @classmethod
    def _validate_action_space(cls, value: Any) -> tuple[int, ...]:
        if not isinstance(value, tuple):
            raise TypeError("action_space must be a tuple")
        if not value:
            raise ValueError("action_space cannot be empty")
        normalized: list[int] = []
        for index, code in enumerate(value):
            if isinstance(code, bool) or not isinstance(code, int):
                raise TypeError(f"action_space[{index}] must be an int")
            if code < 0:
                raise ValueError(f"action_space[{index}] must be non-negative")
            normalized.append(code)
        if len(set(normalized)) != len(normalized):
            raise ValueError("action_space cannot contain duplicate action codes")
        return tuple(normalized)

    @property
    def environment_id(self) -> str:
        return self._environment_id

    @property
    def environment_version(self) -> str:
        return self._environment_version

    @property
    def action_space(self) -> tuple[int, ...]:
        return self._action_space

    @property
    def action_space_ref(self) -> str:
        return self._action_space_ref

    @property
    def workdir(self) -> Path:
        return self._workdir

    @property
    def allow_delete(self) -> bool:
        return self._allow_delete

    @property
    def interrupted(self) -> bool:
        return self._interrupted

    @property
    def last_execution_receipt(self) -> Any:
        return self._last_execution_receipt

    def execution_receipt_for(self, action_id: str) -> Any:
        return self._execution_receipts.get(action_id)

    @property
    def verifier_identity(self) -> tuple[str, str]:
        return self._verifier.verifier_id, self._verifier.verifier_version

    def validate_runtime_evidence(self, entry: Mapping[str, Any], evidence: Mapping[str, Any]) -> bool:
        """Revalidate a persisted runtime claim against this real filesystem."""
        if not isinstance(entry, Mapping) or not isinstance(evidence, Mapping):
            return False
        if evidence.get("verifier_id") != self._verifier.verifier_id \
                or evidence.get("verifier_version") != self._verifier.verifier_version:
            return False
        if evidence.get("environment_id") != self.environment_id \
                or evidence.get("environment_version") != self.environment_version:
            return False
        action_code = evidence.get("action_code")
        parameters = evidence.get("action_parameters")
        if isinstance(action_code, bool) or not isinstance(action_code, int) \
                or not isinstance(parameters, Mapping):
            return False
        if entry.get("action") != action_code or entry.get("refs", {}).get("action_id") != evidence.get("action_id"):
            return False
        try:
            from action_gate import ActionSpec, PermissionLevel, RiskLevel
            spec = ActionSpec(
                action_id=evidence["action_id"], action_type=f"file_action:{action_code}",
                parameters=dict(parameters), expected_effect={"environment_id": self.environment_id},
                target_entity=self.environment_id, reversible=action_code != self.DELETE,
                risk_level=RiskLevel.LOW if action_code != self.DELETE else RiskLevel.HIGH,
                permission_level=PermissionLevel.P1 if action_code != self.DELETE else PermissionLevel.P2,
            )
            if spec.compute_parameter_hash() != evidence.get("parameter_hash") \
                    or spec.compute_parameter_hash() != entry.get("refs", {}).get("action_parameters_hash"):
                return False
            path = self._resolve_path(parameters.get("path"), allow_root=action_code == self.LIST)
            if path is None:
                return False
            if action_code == self.WRITE:
                result = self._verifier.verify_write(path, parameters.get("content"))
            elif action_code == self.READ:
                result = self._verifier.verify_read(path)
            elif action_code == self.DELETE:
                result = self._verifier.verify_delete(path)
            elif action_code == self.LIST:
                result = self._verifier.verify_list(path)
            else:
                return False
            return result.status == "VERIFIED"
        except (KeyError, TypeError, ValueError, OSError):
            return False

    @property
    def adapter_state(self) -> AdapterState:
        return AdapterState.INTERRUPTED if self._interrupted else AdapterState.READY

    def _resolve_path(self, path: Any, *, allow_root: bool = False) -> str | None:
        if not isinstance(path, str):
            return None
        if not path and not allow_root:
            return None
        return RealDirSafety.resolve_within(path, str(self._workdir))

    def _parameters(
        self, action: Action, *, require_content: bool = False
    ) -> tuple[str, str | None] | None:
        parameters = action.parameters
        if not isinstance(parameters, Mapping):
            return None
        path = parameters.get("path")
        resolved = self._resolve_path(path, allow_root=action.action_code == self.LIST)
        if resolved is None:
            return None
        if require_content:
            content = parameters.get("content", "")
            if not isinstance(content, str):
                return None
            return resolved, content
        return resolved, None

    def _observation_snapshot(self) -> tuple[int, int, int, int, str]:
        file_count = 0
        directory_count = 0
        other_count = 0
        total_size = 0
        stack = [self._workdir]
        while stack:
            directory = stack.pop()
            try:
                entries = sorted(os.scandir(directory), key=lambda item: item.name)
            except OSError:
                # An observation cannot safely describe a partially unreadable
                # tree.  Preserve a conservative, stable snapshot instead.
                other_count += 1
                continue
            for entry in entries:
                try:
                    if entry.is_dir(follow_symlinks=False):
                        directory_count += 1
                        stack.append(Path(entry.path))
                    elif entry.is_file(follow_symlinks=False):
                        file_count += 1
                        total_size += entry.stat(follow_symlinks=False).st_size
                    else:
                        other_count += 1
                except OSError:
                    other_count += 1
        canonical = json.dumps(
            {
                "directories": directory_count,
                "files": file_count,
                "other": other_count,
                "size_bytes": total_size,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        digest = hashlib.sha256(canonical.encode("ascii")).hexdigest()
        return file_count, directory_count, other_count, total_size, digest

    def _observation(self) -> Observation:
        file_count, directory_count, other_count, total_size, digest = (
            self._observation_snapshot()
        )
        return Observation(
            observation_id=f"file-observation-{digest[:16]}",
            environment_id=self.environment_id,
            environment_version=self.environment_version,
            values=(
                float(file_count),
                float(directory_count),
                float(other_count),
                float(total_size),
            ),
            metadata={
                "workdir": str(self._workdir),
                "file_count": file_count,
                "directory_count": directory_count,
                "other_count": other_count,
                "total_size_bytes": total_size,
                "state_digest": digest,
                "action_space_ref": self.action_space_ref,
            },
            evidence_status=EvidenceStatus.OBSERVED,
        )

    def _failure_outcome(
        self,
        action_id: str,
        reason: str,
        *,
        inconclusive: bool = False,
        include_observation: bool = False,
        terminal: bool = False,
    ) -> Outcome:
        status = (
            VerificationStatus.INCONCLUSIVE
            if inconclusive
            else VerificationStatus.FAILED
        )
        return Outcome(
            outcome_id=f"file-outcome-{status.value.lower()}-{reason}-{action_id}",
            environment_id=self.environment_id,
            action_id=action_id,
            observation_after=self._observation() if include_observation else None,
            verification_status=status,
            evidence_status=EvidenceStatus.INCONCLUSIVE,
            terminal=terminal,
            reason=reason,
            evidence_refs=(),
        )

    def reset(self) -> Observation:
        """Reset only the adapter protocol boundary, not user files."""
        self._interrupted = False
        self._sequence = 0
        self._issued.clear()
        self._execution_receipts.clear()
        self._last_execution_receipt = None
        return self._observation()

    def observe(self) -> Observation:
        return self._observation()

    def execute(self, action: Action) -> Outcome:
        if not isinstance(action, Action):
            raise TypeError("action must be an Action")
        if self._interrupted:
            return self._failure_outcome(
                action.action_id, "interrupted", inconclusive=True
            )
        if action.environment_id != self.environment_id:
            return self._failure_outcome(action.action_id, "environment_mismatch")
        if action.action_space_ref != self.action_space_ref:
            return self._failure_outcome(action.action_id, "action_space_mismatch")
        if action.action_code not in self.action_space:
            return self._failure_outcome(action.action_id, "action_not_allowed")

        if action.action_code == self.WRITE:
            parsed = self._parameters(action, require_content=True)
        else:
            parsed = self._parameters(action)
        if parsed is None:
            return self._failure_outcome(action.action_id, "invalid_parameters")
        path, content = parsed

        # The only calls that can mutate or read file contents for execution are
        # the corresponding FileExecutor methods.  Receipt data is discarded.
        if action.action_code == self.WRITE:
            receipt = self._executor.execute_write(path, content or "")
        elif action.action_code == self.READ:
            receipt = self._executor.execute_read(path)
        elif action.action_code == self.DELETE:
            receipt = self._executor.execute_delete(path, allow_delete=self.allow_delete)
        elif action.action_code == self.LIST:
            receipt = self._executor.execute_list(path)
        else:
            return self._failure_outcome(action.action_id, "unsupported_action")

        self._last_execution_receipt = receipt
        self._execution_receipts[action.action_id] = receipt
        if receipt.executor_status != "executed":
            # Rejection/error is a known execution failure.  It is never
            # promoted to verification and remains fail-closed.
            reason = receipt.executor_message or "executor_failed"
            return self._failure_outcome(
                action.action_id,
                reason,
                include_observation=True,
            )

        self._sequence += 1
        observation = self._observation()
        outcome_id = f"file-outcome-{self._sequence}-{action.action_id}"
        self._issued[action.action_id] = (
            outcome_id,
            action.action_code,
            path,
            content,
        )
        return Outcome(
            outcome_id=outcome_id,
            environment_id=self.environment_id,
            action_id=action.action_id,
            observation_after=observation,
            verification_status=VerificationStatus.UNVERIFIED,
            evidence_status=EvidenceStatus.OBSERVED,
            terminal=False,
            reason="executed",
            evidence_refs=(),
        )

    def verify(self, action: Action, outcome: Outcome) -> Outcome:
        """Verify current filesystem state with an independent state probe."""
        if not isinstance(action, Action):
            return self._failure_outcome("invalid-action", "invalid_action", inconclusive=True)
        if self._interrupted:
            return self._failure_outcome(
                action.action_id, "interrupted", inconclusive=True
            )
        if not isinstance(outcome, Outcome):
            return self._failure_outcome(
                action.action_id, "invalid_outcome", inconclusive=True
            )

        reason: str | None = None
        observation_reason: str | None = None
        if action.environment_id != self.environment_id:
            reason = "environment_mismatch"
        elif action.action_space_ref != self.action_space_ref:
            reason = "action_space_mismatch"
        elif action.action_code not in self.action_space:
            reason = "action_not_allowed"
        elif outcome.action_id != action.action_id:
            reason = "action_id_mismatch"
        elif outcome.environment_id != self.environment_id:
            reason = "outcome_environment_mismatch"
        elif outcome.verification_status is not VerificationStatus.UNVERIFIED:
            reason = "execution_status_mismatch"
        elif outcome.evidence_status is not EvidenceStatus.OBSERVED:
            reason = "execution_evidence_mismatch"
        elif outcome.observation_after is None:
            reason = "missing_observation_after"
        else:
            after = outcome.observation_after
            if after.environment_id != self.environment_id:
                reason = "observation_environment_mismatch"
            elif after.environment_version != self.environment_version:
                reason = "observation_version_mismatch"
            elif after.evidence_status is not EvidenceStatus.OBSERVED:
                reason = "observation_evidence_mismatch"
            elif after.metadata.get("action_space_ref") != self.action_space_ref:
                reason = "observation_action_space_mismatch"
            elif after != self._observation():
                # Keep this check separate from the real state probe below:
                # execution observations are claims, not verification evidence.
                observation_reason = "observation_not_current"

        issued = self._issued.get(action.action_id)
        if reason is None and issued is None:
            reason = "unknown_outcome"
        if reason is None and issued is not None:
            expected_id, code, path, content = issued
            if outcome.outcome_id != expected_id:
                reason = "outcome_id_mismatch"
            elif code != action.action_code:
                reason = "action_code_mismatch"
            else:
                parsed = self._parameters(action, require_content=action.action_code == self.WRITE)
                if parsed is None:
                    reason = "invalid_parameters"
                elif parsed != (path, content):
                    reason = "action_parameters_mismatch"

        if reason is not None:
            return self._failure_outcome(
                action.action_id,
                reason,
                inconclusive=reason == "unknown_outcome",
                terminal=reason != "unknown_outcome",
            )

        assert issued is not None
        _, _, path, content = issued
        try:
            if action.action_code == self.WRITE:
                result = self._verifier.verify_write(path, content)
            elif action.action_code == self.READ:
                result = self._verifier.verify_read(path)
            elif action.action_code == self.DELETE:
                result = self._verifier.verify_delete(path)
            elif action.action_code == self.LIST:
                result = self._verifier.verify_list(path)
            else:
                return self._failure_outcome(action.action_id, "unsupported_action")
        except Exception:
            # Verifier exceptions are never converted into success.
            return self._failure_outcome(
                action.action_id, "verifier_error", inconclusive=True
            )

        verified_observation = self._observation()
        evidence_ref = (
            f"{result.verifier_id}:{result.verifier_version}:"
            f"{action.action_id}:{result.status}"
        )
        if observation_reason is not None:
            return self._failure_outcome(
                action.action_id,
                observation_reason,
                terminal=True,
            )
        if result.status == "VERIFIED":
            return Outcome(
                outcome_id=f"verified-{outcome.outcome_id}",
                environment_id=self.environment_id,
                action_id=action.action_id,
                observation_after=verified_observation,
                verification_status=VerificationStatus.VERIFIED,
                evidence_status=EvidenceStatus.ACTION_VERIFIED,
                terminal=True,
                reason="real_file_state_verified",
                evidence_refs=(evidence_ref,),
            )
        if result.status == "FAILED":
            return Outcome(
                outcome_id=f"failed-{outcome.outcome_id}",
                environment_id=self.environment_id,
                action_id=action.action_id,
                observation_after=verified_observation,
                verification_status=VerificationStatus.FAILED,
                evidence_status=EvidenceStatus.INCONCLUSIVE,
                terminal=True,
                reason="real_file_state_failed",
                evidence_refs=(evidence_ref,),
            )
        return Outcome(
            outcome_id=f"inconclusive-{outcome.outcome_id}",
            environment_id=self.environment_id,
            action_id=action.action_id,
            observation_after=verified_observation,
            verification_status=VerificationStatus.INCONCLUSIVE,
            evidence_status=EvidenceStatus.INCONCLUSIVE,
            terminal=False,
            reason="real_file_state_inconclusive",
            evidence_refs=(evidence_ref,),
        )

    def interrupt(self) -> None:
        self._interrupted = True

    def resume(self) -> None:
        self._interrupted = False


__all__ = ["FileEnvironmentAdapter"]
