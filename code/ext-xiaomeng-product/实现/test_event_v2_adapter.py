"""Comprehensive test suite for Event v2 adapter.

Tests cover:
- Forward conversion (P1 -> Event v2)
- Reverse conversion (Event v2 -> P1)
- Round-trip consistency
- Edge cases (NaN/Inf rejection, missing fields)
- Hash preservation
- Multiple event types
- Trust level mapping
- Validation

Status: CANDIDATE test suite for CANDIDATE adapter
"""
import math
import pytest
from typing import Any, Mapping

import p1_ledger_core
import event_v2_adapter


class TestForwardConversion:
    """Test P1-v2 to Event v2 conversion."""
    
    def test_basic_prediction_issued(self):
        """Test converting a prediction.issued event."""
        # Create a ledger and issue a prediction
        ledger = p1_ledger_core.PredictionLifecycleLedger(
            state_dim=2, n_actions=3, journal_limit=50)
        ledger.issue_prediction(observation=[0.1, 0.2], action=1, decision='PREDICT')
        
        p1_event = ledger.journal[0]
        event_v2 = event_v2_adapter.p1_event_to_event_v2(p1_event)
        
        # Verify core fields
        assert event_v2["schema_version"] == "event-v2"
        assert event_v2["event_type"] == "prediction"
        assert event_v2["source"] == "model"  # sim_only defaults to model
        assert event_v2["event_id"] == p1_event["event_id"]
        
        # Verify payload
        payload = event_v2["payload_ref"]["content"]
        assert "prediction_id" in payload
        assert payload["observation"] == [0.1, 0.2]
        assert payload["predicted_state"] == [0.1, 0.2]
        assert payload["action_candidate"] == 1
        
        # Verify trust
        assert event_v2["trust"]["evidence_level"] == "sim_only"
        
        # Verify metadata preservation
        meta = event_v2["metadata"]
        assert meta["p1_event_type"] == "prediction.issued"
        assert meta["p1_ledger_sequence"] == 1
        assert meta["p1_event_sha256"] == p1_event["event_sha256"]
    
    def test_outcome_settled(self):
        """Test converting an outcome.settled event."""
        ledger = p1_ledger_core.PredictionLifecycleLedger(
            state_dim=2, n_actions=3, journal_limit=50)
        
        pred = ledger.issue_prediction(observation=[0.1, 0.2], action=1, decision='PREDICT')
        
        outcome = p1_ledger_core.OutcomeFact(
            raw_status='INCONCLUSIVE',
            values=[0.15, 0.25],
            trace_id=pred.trace_id,
            source_scope='simulation',
            sim_only=True
        )
        ledger.submit_outcome(outcome)
        
        p1_event = ledger.journal[1]
        event_v2 = event_v2_adapter.p1_event_to_event_v2(p1_event)
        
        # Verify event type mapping
        assert event_v2["event_type"] == "prediction_error"
        assert event_v2["source"] == "model"
        
        # Verify payload
        payload = event_v2["payload_ref"]["content"]
        assert payload["verification_status"] == "INCONCLUSIVE"
        assert payload["actual_outcome"] == [0.15, 0.25]
        assert payload["predicted_state"] == [0.1, 0.2]
        
        # Verify error calculation
        expected_error = math.sqrt((0.1 - 0.15)**2 + (0.2 - 0.25)**2)
        assert abs(payload["error_magnitude"] - expected_error) < 1e-9
        
        # Verify trust level for sim_only
        assert event_v2["trust"]["evidence_level"] == "sim_only"
        assert event_v2["trust"]["score"] == 0.3
    
    def test_prediction_cancelled(self):
        """Test converting a prediction.cancelled event."""
        ledger = p1_ledger_core.PredictionLifecycleLedger(
            state_dim=2, n_actions=3, journal_limit=50)
        
        pred = ledger.issue_prediction(observation=[0.3, 0.4], action=2, decision='PREDICT')
        ledger.cancel_prediction(trace_id=pred.trace_id, reason='test_cancellation')
        
        p1_event = ledger.journal[1]
        event_v2 = event_v2_adapter.p1_event_to_event_v2(p1_event)
        
        # Verify event type
        assert event_v2["event_type"] == "correction"
        
        # Verify payload
        payload = event_v2["payload_ref"]["content"]
        assert payload["correction_type"] == "cancellation"
        assert payload["reason"] == "test_cancellation"
        assert payload["lifecycle_state"] == "CANCELLED"
        
        # Cancellation is user_confirmed
        assert event_v2["trust"]["evidence_level"] == "user_confirmed"
    
    def test_hash_preservation(self):
        """Test that P1 hashes are preserved in Event v2 metadata."""
        ledger = p1_ledger_core.PredictionLifecycleLedger(
            state_dim=2, n_actions=3, journal_limit=50)
        ledger.issue_prediction(observation=[0.5, 0.6], action=0, decision='PREDICT')
        
        p1_event = ledger.journal[0]
        event_v2 = event_v2_adapter.p1_event_to_event_v2(p1_event)
        
        # Verify all P1 hashes are preserved
        assert event_v2["metadata"]["p1_event_sha256"] == p1_event["event_sha256"]
        assert event_v2["payload_ref"]["sha256"] == p1_event["payload_sha256"]
        
        # Verify Event v2 hash exists
        assert "hash" in event_v2
        assert event_v2["hash"].startswith("sha256:")
    
    def test_sequence_preservation(self):
        """Test that P1 ledger sequences are preserved."""
        ledger = p1_ledger_core.PredictionLifecycleLedger(
            state_dim=3, n_actions=4, journal_limit=50)
        
        # Create multiple events
        for i in range(3):
            ledger.issue_prediction(
                observation=[0.1 * i, 0.2 * i, 0.3 * i],
                action=i % 4,
                decision='PREDICT'
            )
        
        # Convert all events
        events_v2 = event_v2_adapter.batch_convert_p1_to_event_v2(ledger.journal)
        
        # Verify sequences are preserved
        for i, event_v2 in enumerate(events_v2):
            assert event_v2["metadata"]["p1_ledger_sequence"] == i + 1
    
    def test_command_and_operation_ids(self):
        """Test that command_id and operation_id are preserved."""
        ledger = p1_ledger_core.PredictionLifecycleLedger(
            state_dim=2, n_actions=2, journal_limit=50)
        
        ledger.issue_prediction(
            observation=[0.7, 0.8],
            action=1,
            decision='PREDICT',
            command_id='test-cmd-001',
            operation_id='test-op-001'
        )
        
        p1_event = ledger.journal[0]
        event_v2 = event_v2_adapter.p1_event_to_event_v2(p1_event)
        
        # Verify IDs are preserved in metadata
        assert event_v2["metadata"]["p1_command_id"] == 'test-cmd-001'
        assert event_v2["metadata"]["p1_operation_id"] == 'test-op-001'


class TestReverseConversion:
    """Test Event v2 to P1-v2 conversion (partial reconstruction)."""
    
    def test_reverse_prediction(self):
        """Test reversing a prediction event."""
        # Create original P1 event
        ledger = p1_ledger_core.PredictionLifecycleLedger(
            state_dim=2, n_actions=3, journal_limit=50)
        ledger.issue_prediction(observation=[0.1, 0.2], action=1, decision='PREDICT')
        
        p1_event = ledger.journal[0]
        event_v2 = event_v2_adapter.p1_event_to_event_v2(p1_event)
        
        # Reverse conversion
        p1_reconstructed = event_v2_adapter.event_v2_to_p1_event(event_v2)
        
        # Verify core fields are reconstructed
        assert p1_reconstructed["schema"] == "p1-ledger-v8"
        assert p1_reconstructed["event_id"] == p1_event["event_id"]
        assert p1_reconstructed["event_type"] == p1_event["event_type"]
        assert p1_reconstructed["ledger_sequence"] == p1_event["ledger_sequence"]
    
    def test_reverse_without_p1_metadata(self):
        """Test reverse conversion of Event v2 without P1 metadata."""
        # Create a minimal Event v2 event
        event_v2 = {
            "event_id": "evt_test_001",
            "schema_version": "event-v2",
            "event_type": "prediction",
            "source": "model",
            "session_id": "session_001",
            "episode_id": "episode_001",
            "parent_event_ids": [],
            "wall_time": "2026-09-03T00:00:00Z",
            "mono_ns": 0,
            "producer": "test_producer",
            "environment_id": "test_env",
            "model_generation": "gen_001",
            "payload_ref": {
                "kind": "inline",
                "sha256": "abc123",
                "content": {
                    "prediction_id": "pred_001",
                    "trace_id": "trace_001",
                    "observation": [0.1, 0.2],
                    "predicted_state": [0.3, 0.4],
                    "action_candidate": 0
                }
            },
            "trust": {"evidence_level": "sim_only", "score": 0.3},
            "hash": "sha256:test",
            "metadata": {}
        }
        
        # Should not raise
        p1_event = event_v2_adapter.event_v2_to_p1_event(event_v2)
        
        # Verify basic structure
        assert p1_event["schema"] == "p1-ledger-v8"
        assert p1_event["event_id"] == "evt_test_001"
        assert p1_event["event_type"] == "prediction.issued"


class TestRoundTripConsistency:
    """Test round-trip conversion consistency."""
    
    def test_roundtrip_prediction(self):
        """Test P1 -> Event v2 -> P1 preserves key fields."""
        ledger = p1_ledger_core.PredictionLifecycleLedger(
            state_dim=2, n_actions=3, journal_limit=50)
        ledger.issue_prediction(observation=[0.1, 0.2], action=1, decision='PREDICT')
        
        original_p1 = ledger.journal[0]
        event_v2 = event_v2_adapter.p1_event_to_event_v2(original_p1)
        reconstructed_p1 = event_v2_adapter.event_v2_to_p1_event(event_v2)
        
        # Verify key fields are preserved
        assert reconstructed_p1["event_id"] == original_p1["event_id"]
        assert reconstructed_p1["event_type"] == original_p1["event_type"]
        assert reconstructed_p1["ledger_sequence"] == original_p1["ledger_sequence"]
        assert reconstructed_p1["event_sha256"] == original_p1["event_sha256"]
    
    def test_roundtrip_outcome(self):
        """Test round-trip for outcome events."""
        ledger = p1_ledger_core.PredictionLifecycleLedger(
            state_dim=2, n_actions=3, journal_limit=50)
        
        pred = ledger.issue_prediction(observation=[0.1, 0.2], action=1, decision='PREDICT')
        outcome = p1_ledger_core.OutcomeFact(
            raw_status='INCONCLUSIVE',
            values=[0.15, 0.25],
            trace_id=pred.trace_id,
            source_scope='simulation',
            sim_only=True
        )
        ledger.submit_outcome(outcome)
        
        original_p1 = ledger.journal[1]
        event_v2 = event_v2_adapter.p1_event_to_event_v2(original_p1)
        reconstructed_p1 = event_v2_adapter.event_v2_to_p1_event(event_v2)
        
        # Verify preservation
        assert reconstructed_p1["event_id"] == original_p1["event_id"]
        assert reconstructed_p1["event_type"] == original_p1["event_type"]
    
    def test_batch_roundtrip(self):
        """Test batch round-trip conversion."""
        ledger = p1_ledger_core.PredictionLifecycleLedger(
            state_dim=2, n_actions=3, journal_limit=50)
        
        # Create multiple events
        ledger.issue_prediction(observation=[0.1, 0.2], action=1, decision='PREDICT')
        ledger.issue_prediction(observation=[0.3, 0.4], action=2, decision='PREDICT')
        
        # Batch convert forward
        events_v2 = event_v2_adapter.batch_convert_p1_to_event_v2(ledger.journal)
        
        # Convert back
        reconstructed = [event_v2_adapter.event_v2_to_p1_event(e) for e in events_v2]
        
        # Verify counts match
        assert len(reconstructed) == len(ledger.journal)
        
        # Verify event IDs match
        for orig, recon in zip(ledger.journal, reconstructed):
            assert recon["event_id"] == orig["event_id"]


class TestEdgeCases:
    """Test edge cases and error handling."""
    
    def test_nan_rejection(self):
        """Test that NaN values are rejected."""
        ledger = p1_ledger_core.PredictionLifecycleLedger(
            state_dim=2, n_actions=3, journal_limit=50)
        ledger.issue_prediction(observation=[0.1, 0.2], action=1, decision='PREDICT')
        
        p1_event = dict(ledger.journal[0])
        
        # Inject NaN into payload
        payload = dict(p1_event["payload"])
        entry = dict(payload["entry"])
        entry["observation"] = (float('nan'), 0.2)
        payload["entry"] = entry
        p1_event["payload"] = payload
        
        # Should raise
        with pytest.raises(event_v2_adapter.EventV2AdapterError) as exc_info:
            event_v2_adapter.p1_event_to_event_v2(p1_event)
        
        assert "non-finite" in str(exc_info.value).lower()
    
    def test_inf_rejection(self):
        """Test that Inf values are rejected."""
        ledger = p1_ledger_core.PredictionLifecycleLedger(
            state_dim=2, n_actions=3, journal_limit=50)
        
        pred = ledger.issue_prediction(observation=[0.1, 0.2], action=1, decision='PREDICT')
        outcome = p1_ledger_core.OutcomeFact(
            raw_status='INCONCLUSIVE',
            values=[0.15, 0.25],
            trace_id=pred.trace_id,
            source_scope='simulation',
            sim_only=True
        )
        ledger.submit_outcome(outcome)
        
        p1_event = dict(ledger.journal[1])
        
        # Inject Inf into outcome
        payload = dict(p1_event["payload"])
        outcome_dict = dict(payload["outcome"])
        outcome_dict["values"] = (float('inf'), 0.25)
        payload["outcome"] = outcome_dict
        p1_event["payload"] = payload
        
        # Should raise
        with pytest.raises(event_v2_adapter.EventV2AdapterError):
            event_v2_adapter.p1_event_to_event_v2(p1_event)
    
    def test_wrong_schema_rejection(self):
        """Test that wrong P1 schema is rejected."""
        p1_event = {
            "schema": "p1-ledger-v6",  # Wrong version
            "event_id": "test",
            "event_type": "prediction.issued",
            "payload": {}
        }
        
        with pytest.raises(event_v2_adapter.EventV2AdapterError) as exc_info:
            event_v2_adapter.p1_event_to_event_v2(p1_event)
        
        assert "schema" in str(exc_info.value).lower()
    
    def test_missing_event_id(self):
        """Test that missing event_id is rejected."""
        p1_event = {
            "schema": "p1-ledger-v8",
            "event_type": "prediction.issued",
            "payload": {}
        }
        
        with pytest.raises(event_v2_adapter.EventV2AdapterError) as exc_info:
            event_v2_adapter.p1_event_to_event_v2(p1_event)
        
        assert "event_id" in str(exc_info.value).lower()
    
    def test_empty_journal(self):
        """Test batch conversion of empty journal."""
        result = event_v2_adapter.batch_convert_p1_to_event_v2([])
        assert result == []
    
    def test_none_values_handled(self):
        """Test that None values in optional fields are handled."""
        ledger = p1_ledger_core.PredictionLifecycleLedger(
            state_dim=2, n_actions=3, journal_limit=50)
        ledger.issue_prediction(observation=[0.1, 0.2], action=1, decision='PREDICT')
        
        p1_event = ledger.journal[0]
        event_v2 = event_v2_adapter.p1_event_to_event_v2(p1_event)
        
        # Should not raise, None values are acceptable
        event_v2_adapter.validate_event_v2(event_v2)


class TestValidation:
    """Test Event v2 validation."""
    
    def test_valid_event_passes(self):
        """Test that a valid Event v2 passes validation."""
        ledger = p1_ledger_core.PredictionLifecycleLedger(
            state_dim=2, n_actions=3, journal_limit=50)
        ledger.issue_prediction(observation=[0.1, 0.2], action=1, decision='PREDICT')
        
        event_v2 = event_v2_adapter.p1_event_to_event_v2(ledger.journal[0])
        
        # Should not raise
        event_v2_adapter.validate_event_v2(event_v2)
    
    def test_missing_required_field(self):
        """Test that missing required fields fail validation."""
        invalid_event = {
            "event_id": "test",
            "schema_version": "event-v2",
            # Missing other required fields
        }
        
        with pytest.raises(event_v2_adapter.EventV2AdapterError) as exc_info:
            event_v2_adapter.validate_event_v2(invalid_event)
        
        assert "missing required field" in str(exc_info.value).lower()
    
    def test_invalid_schema_version(self):
        """Test that invalid schema version fails validation."""
        event = {
            "event_id": "test",
            "schema_version": "event-v1",  # Wrong version
            "event_type": "prediction",
            "source": "model",
            "session_id": "s1",
            "episode_id": "e1",
            "producer": "p1",
            "environment_id": "env1",
            "model_generation": "gen1",
            "payload_ref": {},
            "trust": {"evidence_level": "observed"},
            "hash": "sha256:test"
        }
        
        with pytest.raises(event_v2_adapter.EventV2AdapterError):
            event_v2_adapter.validate_event_v2(event)
    
    def test_invalid_event_type(self):
        """Test that invalid event type fails validation."""
        event = {
            "event_id": "test",
            "schema_version": "event-v2",
            "event_type": "invalid_type",
            "source": "model",
            "session_id": "s1",
            "episode_id": "e1",
            "producer": "p1",
            "environment_id": "env1",
            "model_generation": "gen1",
            "payload_ref": {},
            "trust": {"evidence_level": "observed"},
            "hash": "sha256:test"
        }
        
        with pytest.raises(event_v2_adapter.EventV2AdapterError):
            event_v2_adapter.validate_event_v2(event)
    
    def test_invalid_evidence_level(self):
        """Test that invalid evidence level fails validation."""
        event = {
            "event_id": "test",
            "schema_version": "event-v2",
            "event_type": "prediction",
            "source": "model",
            "session_id": "s1",
            "episode_id": "e1",
            "producer": "p1",
            "environment_id": "env1",
            "model_generation": "gen1",
            "payload_ref": {},
            "trust": {"evidence_level": "super_verified"},  # Invalid
            "hash": "sha256:test"
        }
        
        with pytest.raises(event_v2_adapter.EventV2AdapterError):
            event_v2_adapter.validate_event_v2(event)


class TestTrustMapping:
    """Test trust level mapping from P1 to Event v2."""
    
    def test_sim_only_trust_level(self):
        """Test that sim_only maps to correct trust level."""
        ledger = p1_ledger_core.PredictionLifecycleLedger(
            state_dim=2, n_actions=3, journal_limit=50)
        
        pred = ledger.issue_prediction(observation=[0.1, 0.2], action=1, decision='PREDICT')
        outcome = p1_ledger_core.OutcomeFact(
            raw_status='INCONCLUSIVE',
            values=[0.15, 0.25],
            trace_id=pred.trace_id,
            source_scope='simulation',
            sim_only=True
        )
        ledger.submit_outcome(outcome)
        
        event_v2 = event_v2_adapter.p1_event_to_event_v2(ledger.journal[1])
        
        assert event_v2["trust"]["evidence_level"] == "sim_only"
        assert event_v2["trust"]["score"] == 0.3
    
    def test_cancelled_trust_level(self):
        """Test that cancelled predictions have user_confirmed trust."""
        ledger = p1_ledger_core.PredictionLifecycleLedger(
            state_dim=2, n_actions=3, journal_limit=50)
        
        pred = ledger.issue_prediction(observation=[0.1, 0.2], action=1, decision='PREDICT')
        ledger.cancel_prediction(trace_id=pred.trace_id, reason='user_cancel')
        
        event_v2 = event_v2_adapter.p1_event_to_event_v2(ledger.journal[1])
        
        assert event_v2["trust"]["evidence_level"] == "user_confirmed"
        assert event_v2["trust"]["score"] == 1.0


class TestBatchConversion:
    """Test batch conversion scenarios."""
    
    def test_batch_multiple_types(self):
        """Test batch conversion with multiple event types."""
        ledger = p1_ledger_core.PredictionLifecycleLedger(
            state_dim=2, n_actions=3, journal_limit=50)
        
        # Create diverse events
        pred1 = ledger.issue_prediction(observation=[0.1, 0.2], action=1, decision='PREDICT')
        
        outcome1 = p1_ledger_core.OutcomeFact(
            raw_status='INCONCLUSIVE',
            values=[0.15, 0.25],
            trace_id=pred1.trace_id,
            source_scope='simulation',
            sim_only=True
        )
        ledger.submit_outcome(outcome1)
        
        pred2 = ledger.issue_prediction(observation=[0.3, 0.4], action=2, decision='PREDICT')
        ledger.cancel_prediction(trace_id=pred2.trace_id, reason='test')
        
        # Batch convert
        events_v2 = event_v2_adapter.batch_convert_p1_to_event_v2(ledger.journal)
        
        assert len(events_v2) == 4
        assert events_v2[0]["event_type"] == "prediction"
        assert events_v2[1]["event_type"] == "prediction_error"
        assert events_v2[2]["event_type"] == "prediction"
        assert events_v2[3]["event_type"] == "correction"
    
    def test_batch_error_propagation(self):
        """Test that batch conversion propagates errors with context."""
        ledger = p1_ledger_core.PredictionLifecycleLedger(
            state_dim=2, n_actions=3, journal_limit=50)
        ledger.issue_prediction(observation=[0.1, 0.2], action=1, decision='PREDICT')
        
        # Create a corrupted event
        journal = list(ledger.journal)
        bad_event = dict(journal[0])
        bad_event["schema"] = "wrong-schema"
        journal.append(bad_event)
        
        # Should raise with event index
        with pytest.raises(event_v2_adapter.EventV2AdapterError) as exc_info:
            event_v2_adapter.batch_convert_p1_to_event_v2(journal)
        
        assert "event 1" in str(exc_info.value).lower()


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
