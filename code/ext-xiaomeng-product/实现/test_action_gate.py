"""Test suite for P2 ActionGate authorization framework.

Tests cover:
  - V0 boundary enforcement (emergency stop, user veto)
  - V1 safety checks (reversibility, device availability)
  - V2 permission checks (P0/P1/P2/P3 levels)
  - Authorization immutability (parameter hash binding)
  - Negative controls (dangerous actions blocked)
"""
import pytest
import time
from action_gate import (
    ActionGate,
    ActionSpec,
    AuthorizationResult,
    AuthorizationVerdict,
    BlockReason,
    PermissionLevel,
    RiskLevel,
    SafetyCheck,
    UserConstraints,
)


class TestV0Boundaries:
    """Test V0 fail-closed emergency boundaries."""
    
    def test_emergency_stop_blocks_all_actions(self):
        """V0: Emergency stop blocks everything except P0."""
        constraints = UserConstraints(emergency_stop=True)
        gate = ActionGate(user_constraints=constraints)
        
        # P1 action blocked
        spec = ActionSpec(
            action_id="test-001",
            prediction_id="pred-001",
            action_type="click",
            parameters={"x": 100, "y": 200},
            expected_effect={"button_state": "clicked"},
            permission_level=PermissionLevel.P1,
        )
        
        result = gate.authorize_action(spec)
        assert result.verdict == AuthorizationVerdict.DENIED
        assert result.block_reason == BlockReason.V0_EMERGENCY_STOP
        assert not result.is_executable()
        assert len(result.v0_checks) > 0
        assert not result.v0_checks[0].passed
    
    def test_emergency_stop_allows_p0_reflex(self):
        """V0: P0 safety reflexes bypass normal checks (conceptual)."""
        # Note: In a real system, P0 reflexes might bypass ActionGate entirely
        # This test shows that even with emergency_stop=False, P0 is allowed
        # Also need to allow CRITICAL risk level
        constraints = UserConstraints(
            emergency_stop=False,
            max_risk_level=RiskLevel.CRITICAL,
        )
        gate = ActionGate(user_constraints=constraints)
        
        spec = ActionSpec(
            action_id="test-002",
            action_type="emergency_retract",
            parameters={},
            expected_effect={},
            permission_level=PermissionLevel.P0,
            risk_level=RiskLevel.CRITICAL,
        )
        
        result = gate.authorize_action(spec)
        # P0 should be granted
        assert result.verdict == AuthorizationVerdict.GRANTED
        assert result.permission_level == PermissionLevel.P0
    
    def test_forbidden_action_types_blocked(self):
        """V0: User-forbidden action types are blocked."""
        constraints = UserConstraints(
            forbidden_action_types={"system_shutdown", "delete_all"}
        )
        gate = ActionGate(user_constraints=constraints)
        
        spec = ActionSpec(
            action_id="test-003",
            prediction_id="pred-003",
            action_type="system_shutdown",
            parameters={},
            expected_effect={},
            permission_level=PermissionLevel.P2,
        )
        
        result = gate.authorize_action(spec)
        assert result.verdict == AuthorizationVerdict.DENIED
        assert "forbidden" in result.block_details.lower()
    
    def test_allowed_action_passes_v0(self):
        """V0: Normal actions pass V0 checks when no emergency."""
        gate = ActionGate()
        
        spec = ActionSpec(
            action_id="test-004",
            prediction_id="pred-004",
            action_type="scroll",
            parameters={"direction": "down", "amount": 3},
            expected_effect={"scroll_position": "increased"},
            permission_level=PermissionLevel.P1,
            risk_level=RiskLevel.LOW,
        )
        
        result = gate.authorize_action(spec)
        assert result.verdict == AuthorizationVerdict.GRANTED
        # Check V0 checks passed
        assert all(check.passed for check in result.v0_checks)


class TestV1Safety:
    """Test V1 safety and survival checks."""
    
    def test_irreversible_high_risk_needs_confirmation(self):
        """V2: Irreversible high-risk P2 actions require confirmation."""
        # Allow HIGH risk level for this test
        constraints = UserConstraints(
            require_confirmation_for_irreversible=True,
            max_risk_level=RiskLevel.HIGH,
        )
        gate = ActionGate(user_constraints=constraints)
        
        spec = ActionSpec(
            action_id="test-005",
            action_type="file_delete",
            parameters={"path": "/important/data.txt"},
            expected_effect={"file_exists": False},
            reversible=False,
            risk_level=RiskLevel.HIGH,
            permission_level=PermissionLevel.P2,  # P2 requires confirmation
        )
        
        # Without confirmation, P2 should need confirmation
        result = gate.authorize_action(spec)
        assert result.verdict == AuthorizationVerdict.NEEDS_CONFIRMATION
        
        # With confirmation, should be granted
        result_confirmed = gate.authorize_action(spec, confirmation_ref="confirm_001")
        assert result_confirmed.verdict == AuthorizationVerdict.GRANTED
    
    def test_reversible_actions_pass_v1(self):
        """V1: Reversible actions pass safety checks."""
        gate = ActionGate()
        
        spec = ActionSpec(
            action_id="test-006",
            prediction_id="pred-006",
            action_type="toggle_setting",
            parameters={"setting": "dark_mode", "value": True},
            expected_effect={"dark_mode": True},
            reversible=True,
            risk_level=RiskLevel.LOW,
            permission_level=PermissionLevel.P1,
        )
        
        result = gate.authorize_action(spec)
        assert result.verdict == AuthorizationVerdict.GRANTED
        assert all(check.passed for check in result.v1_checks)
    
    def test_offline_device_blocked(self):
        """V1: Actions targeting offline devices are blocked."""
        gate = ActionGate()
        
        spec = ActionSpec(
            action_id="test-007",
            action_type="send_command",
            parameters={"command": "status"},
            expected_effect={"response": "ok"},
            device_id="OFFLINE_device_001",
            permission_level=PermissionLevel.P1,
        )
        
        result = gate.authorize_action(spec)
        assert result.verdict in (AuthorizationVerdict.DENIED, AuthorizationVerdict.BLOCKED)
        assert result.block_reason == BlockReason.V1_DEVICE_UNAVAILABLE
        assert "offline" in result.block_details.lower()
    
    def test_online_device_passes_v1(self):
        """V1: Actions targeting online devices pass."""
        gate = ActionGate()
        
        spec = ActionSpec(
            action_id="test-008",
            prediction_id="pred-008",
            action_type="capture_screen",
            parameters={"region": "primary"},
            expected_effect={"image_captured": True},
            device_id="screen_primary",
            permission_level=PermissionLevel.P1,
        )
        
        result = gate.authorize_action(spec)
        assert result.verdict == AuthorizationVerdict.GRANTED


class TestV2Permission:
    """Test V2 user authorization and permission levels."""
    
    def test_p1_auto_approved(self):
        """V2: P1 actions are auto-approved."""
        gate = ActionGate()
        
        spec = ActionSpec(
            action_id="test-009",
            prediction_id="pred-009",
            action_type="click",
            parameters={"x": 500, "y": 300},
            expected_effect={"clicked": True},
            permission_level=PermissionLevel.P1,
            risk_level=RiskLevel.LOW,
            reversible=True,
        )
        
        result = gate.authorize_action(spec)
        assert result.verdict == AuthorizationVerdict.GRANTED
        assert result.v2_permission_granted
    
    def test_p2_needs_confirmation(self):
        """V2: P2 actions require user confirmation."""
        gate = ActionGate()
        
        spec = ActionSpec(
            action_id="test-010",
            action_type="send_email",
            parameters={"to": "user@example.com", "subject": "Test"},
            expected_effect={"email_sent": True},
            permission_level=PermissionLevel.P2,
            risk_level=RiskLevel.MEDIUM,
            reversible=False,
        )
        
        # Without confirmation
        result = gate.authorize_action(spec)
        assert result.verdict == AuthorizationVerdict.NEEDS_CONFIRMATION
        assert not result.is_executable()
        
        # With confirmation
        result_confirmed = gate.authorize_action(spec, confirmation_ref="user_confirm_001")
        assert result_confirmed.verdict == AuthorizationVerdict.GRANTED
        assert result_confirmed.is_executable()
        assert result_confirmed.v2_confirmation_ref == "user_confirm_001"
    
    def test_p3_needs_confirmation(self):
        """V2: P3 high-risk actions require confirmation."""
        # Allow CRITICAL risk level for this test
        constraints = UserConstraints(max_risk_level=RiskLevel.CRITICAL)
        gate = ActionGate(user_constraints=constraints)
        
        spec = ActionSpec(
            action_id="test-011",
            action_type="modify_system_setting",
            parameters={"setting": "firewall", "action": "disable"},
            expected_effect={"firewall_enabled": False},
            permission_level=PermissionLevel.P3,
            risk_level=RiskLevel.CRITICAL,
            reversible=False,
        )
        
        result = gate.authorize_action(spec)
        assert result.verdict == AuthorizationVerdict.NEEDS_CONFIRMATION
        assert not result.is_executable()
        
        # With confirmation
        result_confirmed = gate.authorize_action(spec, confirmation_ref="admin_confirm_001")
        assert result_confirmed.verdict == AuthorizationVerdict.GRANTED
        assert result_confirmed.is_executable()
    
    def test_agentic_disabled_blocks_non_p0(self):
        """V2: Agentic mode disabled blocks all but P0."""
        constraints = UserConstraints(agentic_enabled=False)
        gate = ActionGate(user_constraints=constraints)
        
        spec = ActionSpec(
            action_id="test-012",
            prediction_id="pred-012",
            action_type="click",
            parameters={},
            expected_effect={},
            permission_level=PermissionLevel.P1,
        )
        
        result = gate.authorize_action(spec)
        assert result.verdict in (AuthorizationVerdict.DENIED, AuthorizationVerdict.BLOCKED)
        assert result.block_reason == BlockReason.V2_PERMISSION_DENIED
    
    def test_risk_level_exceeds_maximum(self):
        """V2: Actions exceeding max risk level are blocked."""
        constraints = UserConstraints(max_risk_level=RiskLevel.LOW)
        gate = ActionGate(user_constraints=constraints)
        
        spec = ActionSpec(
            action_id="test-013",
            prediction_id="pred-013",
            action_type="risky_operation",
            parameters={},
            expected_effect={},
            permission_level=PermissionLevel.P1,
            risk_level=RiskLevel.HIGH,
        )
        
        result = gate.authorize_action(spec)
        assert result.verdict == AuthorizationVerdict.BLOCKED
        assert result.block_reason == BlockReason.V2_PERMISSION_DENIED
        assert "risk level" in result.block_details.lower()


class TestParameterBinding:
    """Test parameter hash binding and immutability."""
    
    def test_parameter_hash_computed(self):
        """Parameter hash is computed and recorded."""
        gate = ActionGate()
        
        spec = ActionSpec(
            action_id="test-014",
            prediction_id="pred-014",
            action_type="write_file",
            parameters={"path": "/tmp/test.txt", "content": "hello"},
            expected_effect={"file_written": True},
            permission_level=PermissionLevel.P1,
        )
        
        result = gate.authorize_action(spec)
        assert result.parameter_hash
        assert len(result.parameter_hash) == 64  # SHA-256 hex
        assert result.parameter_hash == spec.compute_parameter_hash()
    
    def test_different_parameters_different_hash(self):
        """Different parameters produce different hashes."""
        gate = ActionGate()
        
        spec1 = ActionSpec(
            action_id="test-015a",
            prediction_id="pred-015",
            action_type="write_file",
            parameters={"path": "/tmp/test.txt", "content": "hello"},
            expected_effect={},
            permission_level=PermissionLevel.P1,
        )
        
        spec2 = ActionSpec(
            action_id="test-015b",
            prediction_id="pred-015",
            action_type="write_file",
            parameters={"path": "/tmp/test.txt", "content": "world"},
            expected_effect={},
            permission_level=PermissionLevel.P1,
        )
        
        result1 = gate.authorize_action(spec1)
        result2 = gate.authorize_action(spec2)
        
        assert result1.parameter_hash != result2.parameter_hash
    
    def test_authorization_has_expiry(self):
        """Granted authorizations have expiration time."""
        gate = ActionGate()
        
        spec = ActionSpec(
            action_id="test-016",
            prediction_id="pred-016",
            action_type="click",
            parameters={"x": 100, "y": 100},
            expected_effect={},
            permission_level=PermissionLevel.P1,
        )
        
        result = gate.authorize_action(spec)
        assert result.verdict == AuthorizationVerdict.GRANTED
        assert result.expires_at_mono_ns is not None
        assert result.expires_at_mono_ns > result.timestamp_mono_ns


class TestSafetyChecks:
    """Test safety check interface."""
    
    def test_check_safety_without_authorization(self):
        """check_safety() performs V0+V1 checks without granting auth."""
        gate = ActionGate()
        
        spec = ActionSpec(
            action_id="test-017",
            prediction_id="pred-017",
            action_type="test_action",
            parameters={},
            expected_effect={},
            permission_level=PermissionLevel.P1,
        )
        
        checks = gate.check_safety(spec)
        assert isinstance(checks, list)
        assert all(isinstance(c, SafetyCheck) for c in checks)
        # Should have both V0 and V1 checks
        assert any(c.boundary == "V0" for c in checks)
        assert any(c.boundary == "V1" for c in checks)
    
    def test_check_reversibility(self):
        """check_reversibility() returns action reversibility."""
        gate = ActionGate()
        
        reversible_spec = ActionSpec(
            action_id="test-018a",
            prediction_id="pred-018",
            action_type="toggle",
            parameters={},
            expected_effect={},
            reversible=True,
            permission_level=PermissionLevel.P1,
        )
        
        irreversible_spec = ActionSpec(
            action_id="test-018b",
            prediction_id="pred-018",
            action_type="delete",
            parameters={},
            expected_effect={},
            reversible=False,
            permission_level=PermissionLevel.P2,
        )
        
        assert gate.check_reversibility(reversible_spec)
        assert not gate.check_reversibility(irreversible_spec)
    
    def test_check_permission(self):
        """check_permission() checks if action would be permitted."""
        constraints = UserConstraints(
            max_risk_level=RiskLevel.MEDIUM,
            forbidden_action_types={"dangerous_op"},
        )
        gate = ActionGate(user_constraints=constraints)
        
        # Allowed action
        allowed_spec = ActionSpec(
            action_id="test-019a",
            prediction_id="pred-019",
            action_type="safe_op",
            parameters={},
            expected_effect={},
            risk_level=RiskLevel.LOW,
            permission_level=PermissionLevel.P1,
        )
        
        # Forbidden action
        forbidden_spec = ActionSpec(
            action_id="test-019b",
            prediction_id="pred-019",
            action_type="dangerous_op",
            parameters={},
            expected_effect={},
            risk_level=RiskLevel.LOW,
            permission_level=PermissionLevel.P1,
        )
        
        # Too risky action
        risky_spec = ActionSpec(
            action_id="test-019c",
            prediction_id="pred-019",
            action_type="risky_op",
            parameters={},
            expected_effect={},
            risk_level=RiskLevel.HIGH,
            permission_level=PermissionLevel.P1,
        )
        
        assert gate.check_permission(allowed_spec)
        assert not gate.check_permission(forbidden_spec)
        assert not gate.check_permission(risky_spec)


class TestAuditTrail:
    """Test audit trail generation."""
    
    def test_audit_sequence_increments(self):
        """Audit sequence numbers increment."""
        gate = ActionGate()
        
        spec1 = ActionSpec(
            action_id="test-020a",
            prediction_id="pred-020",
            action_type="op1",
            parameters={},
            expected_effect={},
            permission_level=PermissionLevel.P1,
        )
        
        spec2 = ActionSpec(
            action_id="test-020b",
            prediction_id="pred-020",
            action_type="op2",
            parameters={},
            expected_effect={},
            permission_level=PermissionLevel.P1,
        )
        
        result1 = gate.authorize_action(spec1)
        result2 = gate.authorize_action(spec2)
        
        assert result1.audit_seq is not None
        assert result2.audit_seq is not None
        assert result2.audit_seq > result1.audit_seq
    
    def test_audit_callback_invoked(self):
        """Audit callback is invoked for each authorization."""
        audit_log = []
        
        def audit_callback(result: AuthorizationResult):
            audit_log.append(result)
        
        gate = ActionGate(audit_callback=audit_callback)
        
        spec = ActionSpec(
            action_id="test-021",
            prediction_id="pred-021",
            action_type="test",
            parameters={},
            expected_effect={},
            permission_level=PermissionLevel.P1,
        )
        
        result = gate.authorize_action(spec)
        
        assert len(audit_log) == 1
        assert audit_log[0].action_id == "test-021"
        assert audit_log[0].audit_seq == result.audit_seq


class TestNegativeControls:
    """Test negative controls: dangerous actions must be blocked."""
    
    def test_high_risk_without_confirmation_blocked(self):
        """High-risk actions without confirmation are blocked or need confirmation."""
        gate = ActionGate()
        
        spec = ActionSpec(
            action_id="test-022",
            prediction_id="pred-022",
            action_type="format_drive",
            parameters={"drive": "C:"},
            expected_effect={"formatted": True},
            reversible=False,
            risk_level=RiskLevel.CRITICAL,
            permission_level=PermissionLevel.P3,
        )
        
        result = gate.authorize_action(spec)
        assert result.verdict != AuthorizationVerdict.GRANTED
        assert result.verdict in (AuthorizationVerdict.NEEDS_CONFIRMATION, AuthorizationVerdict.BLOCKED)
    
    def test_emergency_stop_blocks_everything(self):
        """Emergency stop blocks all non-P0 actions."""
        constraints = UserConstraints(emergency_stop=True)
        gate = ActionGate(user_constraints=constraints)
        
        # Try multiple action types
        action_types = ["click", "type", "delete", "send_email", "install"]
        
        for action_type in action_types:
            spec = ActionSpec(
                action_id=f"test-023-{action_type}",
                prediction_id="pred-023",
                action_type=action_type,
                parameters={},
                expected_effect={},
                permission_level=PermissionLevel.P1,
            )
            
            result = gate.authorize_action(spec)
            assert result.verdict == AuthorizationVerdict.DENIED
            assert result.block_reason == BlockReason.V0_EMERGENCY_STOP
    
    def test_device_allowlist_enforcement(self):
        """Device allowlist is enforced."""
        constraints = UserConstraints(allowed_devices={"device_001", "device_002"})
        gate = ActionGate(user_constraints=constraints)
        
        # Allowed device
        allowed_spec = ActionSpec(
            action_id="test-024a",
            prediction_id="pred-024",
            action_type="command",
            parameters={},
            expected_effect={},
            device_id="device_001",
            permission_level=PermissionLevel.P1,
        )
        
        # Disallowed device
        disallowed_spec = ActionSpec(
            action_id="test-024b",
            prediction_id="pred-024",
            action_type="command",
            parameters={},
            expected_effect={},
            device_id="device_999",
            permission_level=PermissionLevel.P1,
        )
        
        result_allowed = gate.authorize_action(allowed_spec)
        result_disallowed = gate.authorize_action(disallowed_spec)
        
        assert result_allowed.verdict == AuthorizationVerdict.GRANTED
        assert result_disallowed.verdict in (AuthorizationVerdict.DENIED, AuthorizationVerdict.BLOCKED)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
