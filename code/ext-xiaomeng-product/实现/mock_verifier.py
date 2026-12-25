"""P2 Mock Verifiers: Simulated verifiers for testing and development.

These verifiers simulate independent verification for common action types.
They are used for testing the P2 framework before connecting real sensors
and state probes.

Mock verifiers included:
  - FileSystemVerifier: Verify file read/write/delete operations
  - HTTPRequestVerifier: Verify HTTP request results
  - StateProbeVerifier: Verify generic state changes
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Optional

from body_outcome import TerminalReason
from verifier_interface import ActionSpec, BaseVerifier, Observation, VerificationResult


class FileSystemVerifier(BaseVerifier):
    """Verifier for file system operations.
    
    Verifies:
      - file_write: File exists with expected content
      - file_read: File was read successfully
      - file_delete: File no longer exists
      - file_exists: File existence check
    """
    
    def __init__(self):
        super().__init__("mock_fs_verifier", "0.1.0")
        self._supported = {"file_write", "file_read", "file_delete", "file_exists"}
    
    @property
    def supported_action_types(self) -> set[str]:
        return self._supported
    
    def can_verify(self, action_spec: ActionSpec) -> bool:
        return action_spec.action_type in self._supported
    
    def verify_outcome(
        self,
        action_spec: ActionSpec,
        observation: Observation,
        *,
        state_before: Optional[dict[str, Any]] = None,
        state_after: Optional[dict[str, Any]] = None,
    ) -> VerificationResult:
        """Verify file system action outcome."""
        
        # Check observation type
        if observation.observation_type != "filesystem":
            return self._make_result(
                "INCONCLUSIVE",
                0.0,
                "state_probe",
                TerminalReason.INCONCLUSIVE_NO_EVIDENCE,
                f"Expected filesystem observation, got {observation.observation_type}",
                evidence_summary={"observation_type_mismatch": True},
            )
        
        # Extract observation data
        obs_data, error = self._extract_observation_data(
            observation,
            {"path", "exists", "operation_result"},
        )
        if obs_data is None:
            return self._make_result(
                "INCONCLUSIVE",
                0.0,
                "state_probe",
                TerminalReason.INCONCLUSIVE_NO_EVIDENCE,
                error,
            )
        
        path = obs_data["path"]
        exists = obs_data["exists"]
        op_result = obs_data["operation_result"]
        
        # Verify based on action type
        if action_spec.action_type == "file_write":
            return self._verify_file_write(action_spec, path, exists, obs_data)
        elif action_spec.action_type == "file_read":
            return self._verify_file_read(action_spec, path, exists, obs_data)
        elif action_spec.action_type == "file_delete":
            return self._verify_file_delete(action_spec, path, exists, obs_data)
        elif action_spec.action_type == "file_exists":
            return self._verify_file_exists(action_spec, path, exists, obs_data)
        else:
            return self._make_result(
                "INCONCLUSIVE",
                0.0,
                "state_probe",
                TerminalReason.INCONCLUSIVE_NO_EVIDENCE,
                f"Unsupported action type: {action_spec.action_type}",
            )
    
    def _verify_file_write(
        self,
        action_spec: ActionSpec,
        path: str,
        exists: bool,
        obs_data: dict[str, Any],
    ) -> VerificationResult:
        """Verify file write operation."""
        expected_path = action_spec.expected_effect.get("path")
        expected_content = action_spec.expected_effect.get("content")
        
        # Check path matches
        if expected_path and path != expected_path:
            return self._make_result(
                "FAILED",
                0.9,
                "state_probe",
                TerminalReason.FAILED_VERIFICATION_MISMATCH,
                f"Path mismatch: expected {expected_path}, observed {path}",
                evidence_summary={"expected_path": expected_path, "actual_path": path},
            )
        
        # Check file exists
        if not exists:
            return self._make_result(
                "FAILED",
                0.95,
                "state_probe",
                TerminalReason.FAILED_VERIFICATION_MISMATCH,
                "File does not exist after write",
                evidence_summary={"path": path, "exists": False},
            )
        
        # Check content if available
        if expected_content and "content_hash" in obs_data:
            expected_hash = hashlib.sha256(expected_content.encode("utf-8")).hexdigest()
            actual_hash = obs_data["content_hash"]
            
            if expected_hash != actual_hash:
                return self._make_result(
                    "FAILED",
                    0.9,
                    "state_probe",
                    TerminalReason.FAILED_VERIFICATION_MISMATCH,
                    "Content hash mismatch",
                    evidence_summary={
                        "expected_hash": expected_hash,
                        "actual_hash": actual_hash,
                    },
                )
        
        # Success
        return self._make_result(
            "VERIFIED",
            0.95,
            "state_probe",
            TerminalReason.VERIFIED_BY_STATE,
            "File write verified",
            evidence_summary={"path": path, "exists": True, "verified": "write"},
        )
    
    def _verify_file_read(
        self,
        action_spec: ActionSpec,
        path: str,
        exists: bool,
        obs_data: dict[str, Any],
    ) -> VerificationResult:
        """Verify file read operation."""
        if not exists:
            return self._make_result(
                "FAILED",
                0.95,
                "state_probe",
                TerminalReason.FAILED_VERIFICATION_MISMATCH,
                "Cannot read non-existent file",
                evidence_summary={"path": path, "exists": False},
            )
        
        # Check if read returned data
        if "read_success" in obs_data and obs_data["read_success"]:
            return self._make_result(
                "VERIFIED",
                0.9,
                "state_probe",
                TerminalReason.VERIFIED_BY_STATE,
                "File read successful",
                evidence_summary={"path": path, "read_success": True},
            )
        
        return self._make_result(
            "INCONCLUSIVE",
            0.0,
            "state_probe",
            TerminalReason.INCONCLUSIVE_NO_EVIDENCE,
            "Cannot confirm read success",
            evidence_summary={"path": path},
        )
    
    def _verify_file_delete(
        self,
        action_spec: ActionSpec,
        path: str,
        exists: bool,
        obs_data: dict[str, Any],
    ) -> VerificationResult:
        """Verify file delete operation."""
        if exists:
            return self._make_result(
                "FAILED",
                0.95,
                "state_probe",
                TerminalReason.FAILED_VERIFICATION_MISMATCH,
                "File still exists after delete",
                evidence_summary={"path": path, "exists": True},
            )
        
        return self._make_result(
            "VERIFIED",
            0.95,
            "state_probe",
            TerminalReason.VERIFIED_BY_STATE,
            "File delete verified",
            evidence_summary={"path": path, "exists": False, "verified": "delete"},
        )
    
    def _verify_file_exists(
        self,
        action_spec: ActionSpec,
        path: str,
        exists: bool,
        obs_data: dict[str, Any],
    ) -> VerificationResult:
        """Verify file existence check."""
        expected_exists = action_spec.expected_effect.get("exists", True)
        
        if exists == expected_exists:
            return self._make_result(
                "VERIFIED",
                0.95,
                "state_probe",
                TerminalReason.VERIFIED_BY_STATE,
                f"File existence confirmed: {exists}",
                evidence_summary={"path": path, "exists": exists},
            )
        
        return self._make_result(
            "FAILED",
            0.9,
            "state_probe",
            TerminalReason.FAILED_VERIFICATION_MISMATCH,
            f"Expected exists={expected_exists}, got exists={exists}",
            evidence_summary={"path": path, "expected": expected_exists, "actual": exists},
        )


class HTTPRequestVerifier(BaseVerifier):
    """Verifier for HTTP request operations.
    
    Verifies:
      - http_get: GET request completed with expected status
      - http_post: POST request completed with expected status
      - http_put: PUT request completed
      - http_delete: DELETE request completed
    """
    
    def __init__(self):
        super().__init__("mock_http_verifier", "0.1.0")
        self._supported = {"http_get", "http_post", "http_put", "http_delete"}
    
    @property
    def supported_action_types(self) -> set[str]:
        return self._supported
    
    def can_verify(self, action_spec: ActionSpec) -> bool:
        return action_spec.action_type in self._supported
    
    def verify_outcome(
        self,
        action_spec: ActionSpec,
        observation: Observation,
        *,
        state_before: Optional[dict[str, Any]] = None,
        state_after: Optional[dict[str, Any]] = None,
    ) -> VerificationResult:
        """Verify HTTP request outcome."""
        
        # Check observation type
        if observation.observation_type != "http_result":
            return self._make_result(
                "INCONCLUSIVE",
                0.0,
                "tool_result",
                TerminalReason.INCONCLUSIVE_NO_EVIDENCE,
                f"Expected http_result observation, got {observation.observation_type}",
            )
        
        # Extract observation data
        obs_data, error = self._extract_observation_data(
            observation,
            {"url", "status_code", "request_sent"},
        )
        if obs_data is None:
            return self._make_result(
                "INCONCLUSIVE",
                0.0,
                "tool_result",
                TerminalReason.INCONCLUSIVE_NO_EVIDENCE,
                error,
            )
        
        url = obs_data["url"]
        status_code = obs_data["status_code"]
        request_sent = obs_data["request_sent"]
        
        # Check if request was sent
        if not request_sent:
            return self._make_result(
                "FAILED",
                0.9,
                "tool_result",
                TerminalReason.FAILED_EXECUTOR_ERROR,
                "Request was not sent",
                evidence_summary={"url": url, "request_sent": False},
            )
        
        # Check expected status code
        expected_status = action_spec.expected_effect.get("status_code")
        expected_status_range = action_spec.expected_effect.get("status_range")
        
        if expected_status is not None:
            if status_code != expected_status:
                return self._make_result(
                    "FAILED",
                    0.85,
                    "tool_result",
                    TerminalReason.FAILED_VERIFICATION_MISMATCH,
                    f"Status code mismatch: expected {expected_status}, got {status_code}",
                    evidence_summary={
                        "url": url,
                        "expected_status": expected_status,
                        "actual_status": status_code,
                    },
                )
        elif expected_status_range is not None:
            min_status, max_status = expected_status_range
            if not (min_status <= status_code < max_status):
                return self._make_result(
                    "FAILED",
                    0.85,
                    "tool_result",
                    TerminalReason.FAILED_VERIFICATION_MISMATCH,
                    f"Status code {status_code} not in range [{min_status}, {max_status})",
                    evidence_summary={
                        "url": url,
                        "expected_range": expected_status_range,
                        "actual_status": status_code,
                    },
                )
        
        # Check response body if expected
        if "expected_body_contains" in action_spec.expected_effect:
            expected_substr = action_spec.expected_effect["expected_body_contains"]
            actual_body = obs_data.get("response_body", "")
            
            if expected_substr not in actual_body:
                return self._make_result(
                    "FAILED",
                    0.8,
                    "tool_result",
                    TerminalReason.FAILED_VERIFICATION_MISMATCH,
                    f"Response body does not contain expected substring",
                    evidence_summary={
                        "url": url,
                        "expected_substring": expected_substr,
                        "body_length": len(actual_body),
                    },
                )
        
        # Success
        return self._make_result(
            "VERIFIED",
            0.9,
            "tool_result",
            TerminalReason.VERIFIED_BY_TOOL_RESULT,
            f"HTTP request verified: {status_code}",
            evidence_summary={
                "url": url,
                "status_code": status_code,
                "method": action_spec.action_type.replace("http_", "").upper(),
            },
        )


class StateProbeVerifier(BaseVerifier):
    """Generic state probe verifier.
    
    Verifies state transitions by comparing before/after states against
    expected changes. Useful for actions that modify application state.
    """
    
    def __init__(self, action_types: Optional[set[str]] = None):
        super().__init__("mock_state_probe_verifier", "0.1.0")
        self._supported = action_types or {"state_change", "toggle", "set_value"}
    
    @property
    def supported_action_types(self) -> set[str]:
        return self._supported
    
    def can_verify(self, action_spec: ActionSpec) -> bool:
        return action_spec.action_type in self._supported
    
    def verify_outcome(
        self,
        action_spec: ActionSpec,
        observation: Observation,
        *,
        state_before: Optional[dict[str, Any]] = None,
        state_after: Optional[dict[str, Any]] = None,
    ) -> VerificationResult:
        """Verify state transition."""
        
        # Need both before and after states
        if state_before is None or state_after is None:
            return self._make_result(
                "INCONCLUSIVE",
                0.0,
                "state_probe",
                TerminalReason.INCONCLUSIVE_NO_EVIDENCE,
                "Missing before/after state for comparison",
                evidence_summary={"has_before": state_before is not None, "has_after": state_after is not None},
            )
        
        # Check observation type
        if observation.observation_type != "state_snapshot":
            return self._make_result(
                "INCONCLUSIVE",
                0.0,
                "state_probe",
                TerminalReason.INCONCLUSIVE_NO_EVIDENCE,
                f"Expected state_snapshot observation, got {observation.observation_type}",
            )
        
        # Extract expected changes
        expected_changes = action_spec.expected_effect.get("state_changes", {})
        if not expected_changes:
            return self._make_result(
                "INCONCLUSIVE",
                0.0,
                "state_probe",
                TerminalReason.INCONCLUSIVE_NO_EVIDENCE,
                "No expected state changes specified",
            )
        
        # Verify each expected change
        mismatches = []
        for key, expected_value in expected_changes.items():
            before_value = state_before.get(key)
            after_value = state_after.get(key)
            
            if after_value != expected_value:
                mismatches.append({
                    "key": key,
                    "expected": expected_value,
                    "actual": after_value,
                    "before": before_value,
                })
        
        if mismatches:
            return self._make_result(
                "FAILED",
                0.85,
                "state_probe",
                TerminalReason.FAILED_VERIFICATION_MISMATCH,
                f"State changes not as expected: {len(mismatches)} mismatches",
                evidence_summary={"mismatches": mismatches},
            )
        
        # Success - all expected changes verified
        return self._make_result(
            "VERIFIED",
            0.9,
            "state_probe",
            TerminalReason.VERIFIED_BY_STATE,
            f"State changes verified: {len(expected_changes)} changes",
            evidence_summary={
                "verified_changes": list(expected_changes.keys()),
                "state_before_hash": hashlib.sha256(json.dumps(state_before, sort_keys=True).encode()).hexdigest()[:8],
                "state_after_hash": hashlib.sha256(json.dumps(state_after, sort_keys=True).encode()).hexdigest()[:8],
            },
        )
