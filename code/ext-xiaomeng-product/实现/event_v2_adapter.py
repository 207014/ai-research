"""Event v2 Adapter for P1-v2 Ledger.

This adapter converts between P1-v2 ledger events (p1-ledger-v8 schema) and
Event v2 format (event-v2 schema) as specified in 02_事件状态与模块契约.md.

Design principles:
- Preserves all hashes, sequences, and timestamps from source events
- Maintains bidirectional conversion where possible
- Follows fail-closed validation for unknown/invalid data
- Maps P1-v2 event types to Event v2 event types
- Preserves trust and evidence levels according to Event v2 spec

Status: CANDIDATE/INFRASTRUCTURE_ONLY
Not for production use until Event v2 consumer integration is verified.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Any, Mapping, Optional, Sequence

__version__ = "0.1.0"
__schema_version__ = "event-v2"
__p1_schema_version__ = "p1-ledger-v8"


class EventV2AdapterError(ValueError):
    """Raised when event conversion fails validation."""


def _canonical_json(obj: Any) -> str:
    """Canonical JSON serialization for hash stability."""
    return json.dumps(obj, ensure_ascii=False, sort_keys=True,
                     separators=(",", ":"), allow_nan=False)


def _sha256(data: str) -> str:
    """Compute SHA-256 hex digest."""
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _validate_finite(values: Sequence[float], name: str) -> None:
    """Validate that all values are finite (no NaN/Inf)."""
    import math
    for v in values:
        if not math.isfinite(v):
            raise EventV2AdapterError(
                f"{name} contains non-finite values (NaN/Inf); Event v2 rejects these")


def _map_p1_to_event_v2_type(p1_event_type: str) -> str:
    """Map P1-v2 event_type to Event v2 event_type."""
    mapping = {
        "prediction.issued": "prediction",
        "outcome.settled": "prediction_error",  # Settlement includes error calculation
        "prediction.cancelled": "correction",
        "prediction.expired": "correction",
        "command.rejected": "error",
    }
    return mapping.get(p1_event_type, "error")


def _map_p1_source_to_event_v2(source_scope: str, sim_only: bool) -> str:
    """Map P1-v2 source_scope to Event v2 source."""
    if sim_only or source_scope == "simulation":
        return "model"  # sim_only is model-generated
    elif source_scope == "external":
        return "sensor"
    elif source_scope == "runtime":
        return "system"
    else:
        return "system"


def _determine_trust_level(p1_event: Mapping[str, Any]) -> dict[str, Any]:
    """Determine Event v2 trust level from P1-v2 event."""
    payload = p1_event.get("payload", {})
    disposition = payload.get("disposition", {})
    outcome = payload.get("outcome")
    entry = payload.get("entry", {})
    
    # Default to observed
    evidence_level = "observed"
    score = 0.5
    
    # Check entry source_scope first for predictions
    entry_source = entry.get("source_scope", "")
    if entry_source == "simulation":
        evidence_level = "sim_only"
        score = 0.3
    
    # Check disposition state_scope
    state_scope = disposition.get("state_scope", "")
    if state_scope == "sim_only":
        evidence_level = "sim_only"
        score = 0.3
    elif state_scope == "audit_only":
        # audit_only often means cancellation/expiration - check outcome
        if outcome and outcome.get("raw_status") == "CANCELLED":
            evidence_level = "user_confirmed"
            score = 1.0
        else:
            evidence_level = "observed"
            score = 0.6
    
    # Outcome takes precedence if present
    if outcome:
        raw_status = outcome.get("raw_status", "")
        sim_only = outcome.get("sim_only", False)
        
        if raw_status == "VERIFIED" and not sim_only:
            evidence_level = "action_verified"
            score = 0.95
        elif raw_status == "FAILED":
            evidence_level = "action_verified"  # Failure is also verified
            score = 0.9
        elif raw_status == "INCONCLUSIVE" and sim_only:
            evidence_level = "sim_only"
            score = 0.3
        elif raw_status == "CANCELLED":
            evidence_level = "user_confirmed"
            score = 1.0
    
    return {"evidence_level": evidence_level, "score": score}


def p1_event_to_event_v2(p1_event: Mapping[str, Any]) -> dict[str, Any]:
    """Convert P1-v2 ledger event to Event v2 format.
    
    Args:
        p1_event: P1-v2 event from PredictionLifecycleLedger.journal
        
    Returns:
        Event v2 formatted event dictionary
        
    Raises:
        EventV2AdapterError: If conversion fails validation
    """
    # Validate P1 schema
    if p1_event.get("schema") != __p1_schema_version__:
        raise EventV2AdapterError(
            f"Expected P1 schema {__p1_schema_version__}, got {p1_event.get('schema')}")
    
    # Extract core fields
    event_id = p1_event.get("event_id")
    if not event_id:
        raise EventV2AdapterError("P1 event missing event_id")
    
    payload = p1_event.get("payload", {})
    entry = payload.get("entry", {})
    outcome = payload.get("outcome")
    disposition = payload.get("disposition", {})
    metadata = payload.get("metadata", {})
    
    # Map event type
    p1_event_type = p1_event.get("event_type", "")
    event_type = _map_p1_to_event_v2_type(p1_event_type)
    
    # Determine source
    source_scope = entry.get("source_scope", "simulation")
    sim_only = False
    if outcome:
        sim_only = outcome.get("sim_only", False)
    source = _map_p1_source_to_event_v2(source_scope, sim_only)
    
    # Build Event v2 structure
    event_v2 = {
        "event_id": event_id,  # Preserve original P1 event_id
        "schema_version": __schema_version__,
        "event_type": event_type,
        "source": source,
        "session_id": p1_event.get("ledger_id", "unknown_session"),
        "episode_id": entry.get("trace_id", "unknown_episode"),
        "parent_event_ids": [],
        "wall_time": datetime.now(timezone.utc).isoformat(),  # P1 doesn't store wall_time
        "mono_ns": 0,  # P1 doesn't expose mono_ns in events
        "producer": f"event_v2_adapter@{__version__}",
        "environment_id": entry.get("environment_id", "unknown_env"),
        "model_generation": entry.get("generation_id", "unknown_generation"),
        "payload_ref": {
            "kind": "inline",
            "sha256": p1_event.get("payload_sha256", ""),
            "content": _build_event_v2_payload(p1_event_type, payload)
        },
        "trust": _determine_trust_level(p1_event),
        "metadata": {
            "p1_ledger_sequence": p1_event.get("ledger_sequence"),
            "p1_event_type": p1_event_type,
            "p1_event_sha256": p1_event.get("event_sha256"),
            "p1_previous_event_sha256": p1_event.get("previous_event_sha256"),
            "p1_command_id": p1_event.get("command_id"),
            "p1_operation_id": p1_event.get("operation_id"),
        }
    }
    
    # Compute Event v2 hash (without hash field itself)
    event_v2_without_hash = {k: v for k, v in event_v2.items()}
    event_v2["hash"] = f"sha256:{_sha256(_canonical_json(event_v2_without_hash))}"
    
    return event_v2


def _build_event_v2_payload(p1_event_type: str, p1_payload: Mapping[str, Any]) -> dict[str, Any]:
    """Build Event v2 payload content from P1 payload."""
    entry = p1_payload.get("entry", {})
    outcome = p1_payload.get("outcome")
    disposition = p1_payload.get("disposition", {})
    effect = p1_payload.get("effect", {})
    
    payload: dict[str, Any] = {}
    
    if p1_event_type == "prediction.issued":
        # Map to prediction payload
        prediction_id = entry.get("prediction_id")
        observation = entry.get("observation")
        prediction = entry.get("prediction")
        action = entry.get("action")
        
        # Validate no NaN/Inf
        if observation:
            _validate_finite(observation, "observation")
        if prediction:
            _validate_finite(prediction, "prediction")
        
        payload = {
            "prediction_id": prediction_id,
            "trace_id": entry.get("trace_id"),
            "observation": list(observation) if observation else None,
            "predicted_state": list(prediction) if prediction else None,
            "action_candidate": action,
            "uncertainty": None,  # P1 doesn't expose uncertainty in events
            "prediction_window": None,
            "state_version": p1_payload.get("metadata", {}).get("state_commitment", {}).get("pre_revision", 0),
            "decision": entry.get("refs", {}).get("decision"),
        }
    
    elif p1_event_type == "outcome.settled":
        # Map to prediction_error payload
        prediction_id = entry.get("prediction_id")
        observation = entry.get("observation")
        prediction = entry.get("prediction")
        
        if observation:
            _validate_finite(observation, "observation")
        if prediction:
            _validate_finite(prediction, "prediction")
        
        outcome_values = None
        if outcome:
            values = outcome.get("values")
            if values:
                _validate_finite(values, "outcome values")
                outcome_values = list(values)
        
        # Calculate error if both prediction and outcome available
        error_value = None
        if prediction and outcome_values and len(prediction) == len(outcome_values):
            error_value = sum((p - o) ** 2 for p, o in zip(prediction, outcome_values)) ** 0.5
        
        payload = {
            "prediction_id": prediction_id,
            "trace_id": entry.get("trace_id"),
            "predicted_state": list(prediction) if prediction else None,
            "actual_outcome": outcome_values,
            "error_magnitude": error_value,
            "verification_status": outcome.get("raw_status") if outcome else "UNKNOWN",
            "verifiable": disposition.get("eligibility") == "ELIGIBLE",
            "attribution_candidates": [],
        }
    
    elif p1_event_type in ("prediction.cancelled", "prediction.expired"):
        # Map to correction payload
        payload = {
            "correction_type": "cancellation" if p1_event_type == "prediction.cancelled" else "expiration",
            "target_id": entry.get("prediction_id"),
            "reason": p1_payload.get("metadata", {}).get("reason", "unknown"),
            "lifecycle_state": entry.get("lifecycle_state"),
        }
    
    else:
        # Generic error payload
        payload = {
            "error_type": p1_event_type,
            "message": f"Unmapped P1 event type: {p1_event_type}",
        }
    
    return payload


def event_v2_to_p1_event(event_v2: Mapping[str, Any]) -> dict[str, Any]:
    """Convert Event v2 back to P1-v2 format (reverse conversion).
    
    Note: This is a best-effort reconstruction. Full P1 internal state
    (like lifecycle_commitment, state_commitment) cannot be reconstructed
    from Event v2 alone. This is primarily for testing round-trip consistency
    of the core event identity and payload.
    
    Args:
        event_v2: Event v2 formatted event
        
    Returns:
        P1-v2 style event (partial reconstruction)
        
    Raises:
        EventV2AdapterError: If conversion fails validation
    """
    # Validate Event v2 schema
    if event_v2.get("schema_version") != __schema_version__:
        raise EventV2AdapterError(
            f"Expected Event v2 schema {__schema_version__}, got {event_v2.get('schema_version')}")
    
    metadata = event_v2.get("metadata", {})
    
    # If this was originally from P1, extract preserved fields
    if "p1_event_sha256" in metadata:
        # This is a round-trip case - use preserved P1 fields
        p1_event_type = metadata.get("p1_event_type", "")
        ledger_sequence = metadata.get("p1_ledger_sequence", 0)
        command_id = metadata.get("p1_command_id", "")
        operation_id = metadata.get("p1_operation_id", "")
        previous_sha = metadata.get("p1_previous_event_sha256")
    else:
        # Fresh Event v2 -> construct minimal P1 structure
        event_type_map = {
            "prediction": "prediction.issued",
            "prediction_error": "outcome.settled",
            "correction": "prediction.cancelled",
            "error": "command.rejected",
        }
        p1_event_type = event_type_map.get(event_v2.get("event_type", ""), "unknown")
        ledger_sequence = 0  # Unknown
        command_id = f"p1-cmd-reconstructed-{event_v2.get('event_id', 'unknown')}"
        operation_id = f"p1-op-reconstructed-{event_v2.get('event_id', 'unknown')}"
        previous_sha = None
    
    # Build minimal P1 event structure
    p1_event = {
        "schema": __p1_schema_version__,
        "protocol": __p1_schema_version__,
        "producer": "event_v2_adapter_reverse",
        "ledger_id": event_v2.get("session_id", "unknown"),
        "event_id": event_v2.get("event_id", "unknown"),
        "command_id": command_id,
        "operation_id": operation_id,
        "event_type": p1_event_type,
        "ledger_sequence": ledger_sequence,
        "clock_epoch": 0,
        "previous_event_sha256": previous_sha,
        "payload": _reconstruct_p1_payload(event_v2),
        "payload_sha256": event_v2.get("payload_ref", {}).get("sha256", ""),
        "event_sha256": metadata.get("p1_event_sha256", ""),
    }
    
    return p1_event


def _reconstruct_p1_payload(event_v2: Mapping[str, Any]) -> dict[str, Any]:
    """Reconstruct P1 payload from Event v2 (partial, best-effort)."""
    payload_ref = event_v2.get("payload_ref", {})
    content = payload_ref.get("content", {})
    event_type = event_v2.get("event_type", "")
    
    # Build minimal entry
    entry = {
        "prediction_id": content.get("prediction_id", ""),
        "trace_id": content.get("trace_id", event_v2.get("episode_id", "")),
        "generation_id": event_v2.get("model_generation", "unknown"),
        "environment_id": event_v2.get("environment_id", "unknown"),
        "source_scope": "simulation" if event_v2.get("source") == "model" else "external",
        "lifecycle_state": "PENDING",
    }
    
    if event_type == "prediction":
        obs = content.get("observation")
        pred = content.get("predicted_state")
        entry["observation"] = tuple(obs) if obs else None
        entry["prediction"] = tuple(pred) if pred else None
        entry["action"] = content.get("action_candidate")
    
    # Build minimal disposition
    disposition = {
        "raw_status": "PREDICT",
        "effective_status": "PENDING",
        "kind": "ISSUE",
        "reason": "reconstructed",
        "state_scope": "runtime",
        "eligibility": "PENDING",
    }
    
    # Build minimal effect
    effect = {
        "effect_kind": "ISSUE_PROJECTION",
        "credit": 0.0,
        "revision_delta": 0,
    }
    
    return {
        "entry": entry,
        "outcome": None,
        "disposition": disposition,
        "effect": effect,
        "metadata": {},
    }


def validate_event_v2(event: Mapping[str, Any]) -> None:
    """Validate an Event v2 event structure.
    
    Raises:
        EventV2AdapterError: If validation fails
    """
    required_fields = [
        "event_id", "schema_version", "event_type", "source",
        "session_id", "episode_id", "producer", "environment_id",
        "model_generation", "payload_ref", "trust", "hash"
    ]
    
    for field in required_fields:
        if field not in event:
            raise EventV2AdapterError(f"Event v2 missing required field: {field}")
    
    # Validate schema version
    if event["schema_version"] != __schema_version__:
        raise EventV2AdapterError(
            f"Invalid schema_version: {event['schema_version']}, expected {__schema_version__}")
    
    # Validate event_type
    valid_types = {"observation", "prediction", "action", "body_outcome", 
                   "prediction_error", "probe", "credit", "repair", "skill",
                   "goal", "correction", "reflection", "checkpoint", "growth", "error"}
    if event["event_type"] not in valid_types:
        raise EventV2AdapterError(f"Invalid event_type: {event['event_type']}")
    
    # Validate source
    valid_sources = {"user", "sensor", "tool", "body", "system", "self", "model"}
    if event["source"] not in valid_sources:
        raise EventV2AdapterError(f"Invalid source: {event['source']}")
    
    # Validate trust
    trust = event.get("trust", {})
    if "evidence_level" not in trust:
        raise EventV2AdapterError("Trust missing evidence_level")
    
    valid_evidence = {"observed", "user_confirmed", "tool_verified", 
                     "action_verified", "inferred", "model_proposed", 
                     "sim_only", "quarantined"}
    if trust["evidence_level"] not in valid_evidence:
        raise EventV2AdapterError(f"Invalid evidence_level: {trust['evidence_level']}")


def batch_convert_p1_to_event_v2(p1_events: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Convert a batch of P1 events to Event v2 format.
    
    Args:
        p1_events: Sequence of P1-v2 events (e.g., from ledger.journal)
        
    Returns:
        List of Event v2 events
        
    Raises:
        EventV2AdapterError: If any conversion fails
    """
    result = []
    for i, p1_event in enumerate(p1_events):
        try:
            event_v2 = p1_event_to_event_v2(p1_event)
            validate_event_v2(event_v2)
            result.append(event_v2)
        except EventV2AdapterError as e:
            raise EventV2AdapterError(f"Failed to convert event {i}: {e}") from e
    
    return result
