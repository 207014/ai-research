"""Independent filesystem verifiers for real file actions."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Optional

from body_outcome import TerminalReason, VerificationResult


class RealDirSafety:
    """Resolve paths while keeping them inside a designated root directory."""

    @staticmethod
    def resolve_within(path: str, root: str) -> str | None:
        """Return a normalized absolute path when it is inside ``root``."""
        try:
            root_path = Path(root).resolve(strict=False)
            input_path = Path(path)
            candidate = (
                input_path.resolve(strict=False)
                if input_path.is_absolute()
                else (root_path / input_path).resolve(strict=False)
            )
            normalized_root = os.path.normcase(str(root_path))
            normalized_candidate = os.path.normcase(str(candidate))
            if os.path.commonpath(
                (normalized_root, normalized_candidate)
            ) != normalized_root:
                return None
            return str(candidate)
        except (OSError, RuntimeError, TypeError, ValueError):
            # Invalid paths, symlink loops, and mixed drives are unsafe.
            return None


class RealFileVerifier:
    """Verify filesystem state using direct state probes."""

    verifier_id: str = "real_file_verifier_v1"
    verifier_version: str = "1.0.0"

    @staticmethod
    def _path_string(path: str) -> str:
        return os.fspath(path)

    def _result(
        self,
        *,
        status: str,
        path: str,
        action: str,
        confidence: float,
        reason: TerminalReason,
        evidence_summary: Optional[dict[str, Any]] = None,
        details: str = "",
    ) -> VerificationResult:
        summary = {"path": path, "action": action}
        if evidence_summary:
            summary.update(evidence_summary)
        return VerificationResult(
            status=status,
            verifier_id=self.verifier_id,
            verifier_version=self.verifier_version,
            verified_at_mono_ns=time.monotonic_ns(),
            confidence=confidence,
            evidence_type="state_probe",
            evidence_summary=summary,
            reason=reason,
            details=details,
        )

    def verify_write(
        self, path: str, expected_content: Optional[str] = None
    ) -> VerificationResult:
        """Verify existence, readability, and optional exact UTF-8 content."""
        path_value = self._path_string(path)
        try:
            file_path = Path(path_value)
            if not file_path.is_file():
                if not file_path.exists():
                    return self._result(
                        status="FAILED",
                        path=path_value,
                        action="write",
                        confidence=1.0,
                        reason=TerminalReason.FAILED_EXECUTOR_ERROR,
                        evidence_summary={"file_not_found": True},
                        details="File does not exist",
                    )
                return self._result(
                    status="FAILED",
                    path=path_value,
                    action="write",
                    confidence=1.0,
                    reason=TerminalReason.FAILED_EXECUTOR_ERROR,
                    evidence_summary={
                        "file_not_found": False,
                        "not_a_file": True,
                    },
                    details="Path is not a regular file",
                )

            actual_size = file_path.stat().st_size
            if expected_content is None:
                with file_path.open("rb") as file_handle:
                    file_handle.read()
                return self._result(
                    status="VERIFIED",
                    path=path_value,
                    action="write",
                    confidence=1.0,
                    reason=TerminalReason.VERIFIED_BY_STATE,
                    evidence_summary={
                        "file_exists": True,
                        "readable": True,
                        "actual_size": actual_size,
                    },
                    details="File exists and is readable",
                )

            expected_bytes = expected_content.encode("utf-8")
            expected_size = len(expected_bytes)
            # Compare encoded bytes so malformed UTF-8 is a normal mismatch,
            # while line endings and every other byte remain exact.
            with file_path.open("rb") as file_handle:
                actual_bytes = file_handle.read()
            content_match = actual_bytes == expected_bytes
            evidence = {
                "file_exists": True,
                "readable": True,
                "expected_size": expected_size,
                "actual_size": actual_size,
                "content_match": content_match,
            }
            if content_match:
                return self._result(
                    status="VERIFIED",
                    path=path_value,
                    action="write",
                    confidence=1.0,
                    reason=TerminalReason.VERIFIED_BY_STATE,
                    evidence_summary=evidence,
                    details="File content matches expected content",
                )
            return self._result(
                status="FAILED",
                path=path_value,
                action="write",
                confidence=1.0,
                reason=TerminalReason.FAILED_VERIFICATION_MISMATCH,
                evidence_summary=evidence,
                details="File content does not match expected content",
            )
        except (OSError, UnicodeError, TypeError, ValueError) as exc:
            return self._result(
                status="FAILED",
                path=path_value,
                action="write",
                confidence=1.0,
                reason=TerminalReason.FAILED_EXECUTOR_ERROR,
                evidence_summary={"error": str(exc)},
                details="Unable to read file for verification",
            )

    def verify_read(self, path: str) -> VerificationResult:
        """Verify that a path exists and can be opened for reading."""
        path_value = self._path_string(path)
        try:
            file_path = Path(path_value)
            if not file_path.exists():
                return self._result(
                    status="FAILED",
                    path=path_value,
                    action="read",
                    confidence=1.0,
                    reason=TerminalReason.FAILED_EXECUTOR_ERROR,
                    evidence_summary={"file_not_found": True},
                    details="File does not exist",
                )
            with file_path.open("rb") as file_handle:
                file_handle.read(1)
            return self._result(
                status="VERIFIED",
                path=path_value,
                action="read",
                confidence=1.0,
                reason=TerminalReason.VERIFIED_BY_STATE,
                evidence_summary={
                    "file_exists": True,
                    "readable": True,
                    "actual_size": file_path.stat().st_size,
                },
                details="File exists and can be opened",
            )
        except (OSError, TypeError, ValueError) as exc:
            return self._result(
                status="FAILED",
                path=path_value,
                action="read",
                confidence=1.0,
                reason=TerminalReason.FAILED_EXECUTOR_ERROR,
                evidence_summary={"error": str(exc)},
                details="Unable to open file",
            )

    def verify_delete(self, path: str) -> VerificationResult:
        """Verify that a path no longer exists."""
        path_value = self._path_string(path)
        try:
            file_path = Path(path_value)
            if not os.path.lexists(path_value):
                return self._result(
                    status="VERIFIED",
                    path=path_value,
                    action="delete",
                    confidence=1.0,
                    reason=TerminalReason.VERIFIED_BY_STATE,
                    evidence_summary={"exists": False},
                    details="Path is absent",
                )
            return self._result(
                status="FAILED",
                path=path_value,
                action="delete",
                confidence=1.0,
                reason=TerminalReason.FAILED_VERIFICATION_MISMATCH,
                evidence_summary={"exists": True, "is_file": file_path.is_file()},
                details="Path still exists",
            )
        except (OSError, TypeError, ValueError) as exc:
            return self._result(
                status="FAILED",
                path=path_value,
                action="delete",
                confidence=1.0,
                reason=TerminalReason.FAILED_EXECUTOR_ERROR,
                evidence_summary={"error": str(exc)},
                details="Unable to inspect path",
            )

    def verify_list(self, path: str) -> VerificationResult:
        """Verify that a directory exists and can be enumerated."""
        path_value = self._path_string(path)
        try:
            directory = Path(path_value)
            if not directory.is_dir():
                return self._result(
                    status="FAILED",
                    path=path_value,
                    action="list",
                    confidence=1.0,
                    reason=TerminalReason.FAILED_EXECUTOR_ERROR,
                    evidence_summary={
                        "directory_exists": directory.exists(),
                        "not_a_directory": True,
                    },
                    details="Directory does not exist",
                )
            with os.scandir(path_value) as entries_iterator:
                entries = sorted(entry.name for entry in entries_iterator)
            return self._result(
                status="VERIFIED",
                path=path_value,
                action="list",
                confidence=1.0,
                reason=TerminalReason.VERIFIED_BY_STATE,
                evidence_summary={
                    "directory_exists": True,
                    "enumerable": True,
                    "entries": entries,
                    "entry_count": len(entries),
                },
                details="Directory can be enumerated",
            )
        except (OSError, TypeError, ValueError) as exc:
            return self._result(
                status="FAILED",
                path=path_value,
                action="list",
                confidence=1.0,
                reason=TerminalReason.FAILED_EXECUTOR_ERROR,
                evidence_summary={"error": str(exc)},
                details="Unable to enumerate directory",
            )
