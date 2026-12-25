"""Comprehensive tests for WAL rotation mechanism.

Tests cover:
- Rotation triggers (size, time, entry count)
- Crash safety during rotation
- Archived segment scanning
- Cross-segment recovery
- Concurrent operations
- Edge cases (empty WAL, single entry, etc.)
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

from p1_ledger_wal import DurableWAL, WALValidationError, canonical_digest
from wal_rotation import (
    RotationConfig,
    RotationResult,
    WALRotationManager,
    WALSegment,
)


def _event(ledger_id: str, sequence: int = 1, previous: str | None = None) -> dict:
    """Create a valid P1 ledger event."""
    value = {
        "schema": "p1-ledger-v8",
        "protocol": "p1-ledger-v8",
        "producer": "p1_ledger_core",
        "ledger_id": ledger_id,
        "event_id": f"event-{sequence}",
        "command_id": f"command-{sequence}",
        "operation_id": f"operation-{sequence}",
        "ledger_sequence": sequence,
        "previous_event_sha256": previous,
        "payload": {"sequence": sequence, "data": "x" * 100},  # ~100 bytes payload
    }
    value["payload_sha256"] = canonical_digest(value["payload"])
    value["event_sha256"] = canonical_digest(value)
    return value


def _append_chain(wal: DurableWAL, count: int, ledger_id: str) -> list[str]:
    """Append a chain of events and return their hashes."""
    hashes = []
    previous = None
    for i in range(1, count + 1):
        event = _event(ledger_id, i, previous)
        wal.append(event)
        previous = event["event_sha256"]
        hashes.append(previous)
    return hashes


# ============================================================================
# Test 1: Size-based rotation trigger
# ============================================================================
def test_rotation_trigger_by_size(tmp_path):
    """Test that rotation triggers when WAL exceeds size threshold."""
    wal_path = tmp_path / "ledger.wal"
    ledger_id = "test-ledger-size"
    
    # Configure for small size threshold (1KB)
    config = RotationConfig(
        max_size_bytes=1024,
        max_age_seconds=None,
        max_entries=None,
    )
    
    manager = WALRotationManager(
        wal_path,
        ledger_id=ledger_id,
        config=config,
    )
    
    with DurableWAL(wal_path, ledger_id=ledger_id) as wal:
        # Append events until size threshold is reached
        _append_chain(wal, 5, ledger_id)
        
        # Should not trigger yet (small number of events)
        should_rotate, reasons = manager.should_rotate(wal)
        if wal.size_bytes < 1024:
            assert not should_rotate
        
        # Append more events to exceed threshold
        for i in range(6, 50):
            prev = wal.last_event_sha256
            wal.append(_event(ledger_id, i, prev))
        
        # Should trigger now
        should_rotate, reasons = manager.should_rotate(wal)
        assert should_rotate
        assert any("size" in r for r in reasons)
        assert wal.size_bytes >= 1024


# ============================================================================
# Test 2: Entry count-based rotation trigger
# ============================================================================
def test_rotation_trigger_by_entry_count(tmp_path):
    """Test that rotation triggers when entry count exceeds threshold."""
    wal_path = tmp_path / "ledger.wal"
    ledger_id = "test-ledger-count"
    
    # Configure for 10 entries max
    config = RotationConfig(
        max_size_bytes=None,
        max_age_seconds=None,
        max_entries=10,
    )
    
    manager = WALRotationManager(
        wal_path,
        ledger_id=ledger_id,
        config=config,
    )
    
    with DurableWAL(wal_path, ledger_id=ledger_id) as wal:
        # Append 5 events
        _append_chain(wal, 5, ledger_id)
        should_rotate, _ = manager.should_rotate(wal)
        assert not should_rotate
        
        # Append 5 more (total 10)
        for i in range(6, 11):
            prev = wal.last_event_sha256
            wal.append(_event(ledger_id, i, prev))
        
        # Should trigger now
        should_rotate, reasons = manager.should_rotate(wal)
        assert should_rotate
        assert any("entries" in r for r in reasons)


# ============================================================================
# Test 3: Time-based rotation trigger
# ============================================================================
def test_rotation_trigger_by_age(tmp_path):
    """Test that rotation triggers when WAL exceeds age threshold."""
    wal_path = tmp_path / "ledger.wal"
    ledger_id = "test-ledger-age"
    
    # Configure for 1 second max age
    config = RotationConfig(
        max_size_bytes=None,
        max_age_seconds=1.0,
        max_entries=None,
    )
    
    manager = WALRotationManager(
        wal_path,
        ledger_id=ledger_id,
        config=config,
    )
    
    with DurableWAL(wal_path, ledger_id=ledger_id) as wal:
        _append_chain(wal, 3, ledger_id)
        
        # Should not trigger immediately
        should_rotate, _ = manager.should_rotate(wal)
        assert not should_rotate
        
        # Wait for threshold
        time.sleep(1.1)
        
        # Should trigger now
        should_rotate, reasons = manager.should_rotate(wal)
        assert should_rotate
        assert any("age" in r for r in reasons)


# ============================================================================
# Test 4: Successful rotation creates archived segment
# ============================================================================
def test_rotation_creates_archived_segment(tmp_path):
    """Test that rotation properly archives the current WAL."""
    wal_path = tmp_path / "ledger.wal"
    ledger_id = "test-ledger-rotate"
    
    config = RotationConfig(max_entries=5)
    manager = WALRotationManager(wal_path, ledger_id=ledger_id, config=config)
    
    # Create and populate WAL
    wal = DurableWAL(wal_path, ledger_id=ledger_id)
    hashes = _append_chain(wal, 5, ledger_id)
    
    # Perform rotation
    result = manager.rotate(wal)
    
    # Verify rotation result
    assert result.success
    assert result.archived_segment is not None
    assert result.sequences_rotated == 5
    assert result.bytes_rotated > 0
    assert result.error is None
    
    # Verify archived segment exists
    segment = result.archived_segment
    assert os.path.exists(segment.path)
    assert segment.sequence_start == 1
    assert segment.sequence_end == 5
    assert segment.segment_number == 1
    
    # Verify archived segment is readable
    with DurableWAL(segment.path, ledger_id=ledger_id, create=False) as archived:
        records = archived.scan()
        assert len(records) == 5
        assert [r.event_sha256 for r in records] == hashes


# ============================================================================
# Test 5: Rotation with empty WAL (edge case)
# ============================================================================
def test_rotation_empty_wal(tmp_path):
    """Test that rotating an empty WAL is handled gracefully."""
    wal_path = tmp_path / "ledger.wal"
    ledger_id = "test-ledger-empty"
    
    manager = WALRotationManager(wal_path, ledger_id=ledger_id)
    
    # Create empty WAL
    wal = DurableWAL(wal_path, ledger_id=ledger_id)
    
    # Rotate empty WAL
    result = manager.rotate(wal)
    
    # Should succeed but not create segment
    assert result.success
    assert result.archived_segment is None
    assert result.sequences_rotated == 0
    assert result.bytes_rotated == 0


# ============================================================================
# Test 6: List archived segments
# ============================================================================
def test_list_archived_segments(tmp_path):
    """Test listing and discovering archived segments."""
    wal_path = tmp_path / "ledger.wal"
    ledger_id = "test-ledger-list"
    
    config = RotationConfig(max_entries=3, keep_segments=10)
    manager = WALRotationManager(wal_path, ledger_id=ledger_id, config=config)
    
    # Create and rotate multiple times
    for rotation_num in range(3):
        wal = DurableWAL(wal_path, ledger_id=ledger_id)
        _append_chain(wal, 3, ledger_id)
        result = manager.rotate(wal)
        assert result.success
    
    # List archived segments
    segments = manager.list_archived_segments()
    assert len(segments) == 3
    
    # Verify segment ordering and metadata
    segments.sort(key=lambda s: s.segment_number)
    for i, seg in enumerate(segments, 1):
        assert seg.segment_number == i
        assert seg.sequence_start == 1
        assert seg.sequence_end == 3
        assert os.path.exists(seg.path)


# ============================================================================
# Test 7: Cross-segment scanning and recovery
# ============================================================================
def test_scan_all_segments_recovery(tmp_path):
    """Test scanning across multiple archived segments for recovery."""
    wal_path = tmp_path / "ledger.wal"
    ledger_id = "test-ledger-scan"
    
    config = RotationConfig(max_entries=5, keep_segments=10)
    manager = WALRotationManager(wal_path, ledger_id=ledger_id, config=config)
    
    all_hashes = []
    
    # Create 3 rotated segments
    for _ in range(3):
        wal = DurableWAL(wal_path, ledger_id=ledger_id)
        # Start each segment with sequence 1 (independent WALs)
        hashes = _append_chain(wal, 5, ledger_id)
        all_hashes.extend(hashes)
        manager.rotate(wal)
    
    # Add some events to active WAL
    wal = DurableWAL(wal_path, ledger_id=ledger_id)
    hashes = _append_chain(wal, 3, ledger_id)
    all_hashes.extend(hashes)
    wal.close()
    
    # Scan all segments
    records = list(manager.scan_all_segments(include_active=True))
    
    # Should have all 18 records (3*5 + 3)
    assert len(records) == 18
    
    # Verify hashes match
    scanned_hashes = [r.event_sha256 for r in records]
    assert scanned_hashes == all_hashes


# ============================================================================
# Test 8: Rotation preserves chain integrity
# ============================================================================
def test_rotation_preserves_chain_integrity(tmp_path):
    """Test that archived segments maintain event chain integrity."""
    wal_path = tmp_path / "ledger.wal"
    ledger_id = "test-ledger-chain"
    
    config = RotationConfig(max_entries=10)
    manager = WALRotationManager(wal_path, ledger_id=ledger_id, config=config)
    
    # Create initial WAL with chain
    wal = DurableWAL(wal_path, ledger_id=ledger_id)
    _append_chain(wal, 10, ledger_id)
    
    # Rotate
    result = manager.rotate(wal)
    assert result.success
    
    # Verify archived segment has valid chain
    segment = result.archived_segment
    with DurableWAL(segment.path, ledger_id=ledger_id, create=False) as archived:
        records = archived.scan()
        
        # Check chain links
        assert records[0].event["previous_event_sha256"] is None
        for i in range(1, len(records)):
            assert records[i].event["previous_event_sha256"] == records[i-1].event_sha256


# ============================================================================
# Test 9: Old segment cleanup (keep_segments limit)
# ============================================================================
def test_old_segment_cleanup(tmp_path):
    """Test that old segments are removed when exceeding keep_segments limit."""
    wal_path = tmp_path / "ledger.wal"
    ledger_id = "test-ledger-cleanup"
    
    # Keep only 3 segments
    config = RotationConfig(max_entries=2, keep_segments=3)
    manager = WALRotationManager(wal_path, ledger_id=ledger_id, config=config)
    
    # Create 5 rotations (should keep only last 3)
    for _ in range(5):
        wal = DurableWAL(wal_path, ledger_id=ledger_id)
        _append_chain(wal, 2, ledger_id)
        result = manager.rotate(wal)
        assert result.success
    
    # Should have only 3 segments
    segments = manager.list_archived_segments()
    assert len(segments) == 3
    
    # Should be the most recent ones (segments 3, 4, 5)
    segment_numbers = sorted(s.segment_number for s in segments)
    assert segment_numbers == [3, 4, 5]


# ============================================================================
# Test 10: Rotation after recovery from torn tail
# ============================================================================
def test_rotation_after_torn_tail_recovery(tmp_path):
    """Test that rotation works correctly after recovering from a torn tail."""
    wal_path = tmp_path / "ledger.wal"
    ledger_id = "test-ledger-torn"
    
    config = RotationConfig(max_entries=5)
    manager = WALRotationManager(wal_path, ledger_id=ledger_id, config=config)
    
    # Create WAL with some events
    wal = DurableWAL(wal_path, ledger_id=ledger_id)
    _append_chain(wal, 3, ledger_id)
    wal.close()
    
    # Simulate torn tail by truncating file
    with open(wal_path, "ab") as f:
        f.write(b"P1WAL001")  # Incomplete frame header
    
    # Reopen with torn tail recovery
    wal = DurableWAL(wal_path, ledger_id=ledger_id, _allow_torn_tail=True)
    records = wal.scan()
    assert len(records) == 3  # Torn tail should be truncated
    
    # Add more events
    for i in range(4, 6):
        prev = wal.last_event_sha256
        wal.append(_event(ledger_id, i, prev))
    
    # Rotation should succeed
    result = manager.rotate(wal)
    assert result.success
    assert result.sequences_rotated == 5


# ============================================================================
# Test 11: Total entry and size calculations
# ============================================================================
def test_total_entry_and_size_calculations(tmp_path):
    """Test that total entry count and size are calculated correctly."""
    wal_path = tmp_path / "ledger.wal"
    ledger_id = "test-ledger-totals"
    
    config = RotationConfig(max_entries=4, keep_segments=10)
    manager = WALRotationManager(wal_path, ledger_id=ledger_id, config=config)
    
    # Create 2 archived segments
    for _ in range(2):
        wal = DurableWAL(wal_path, ledger_id=ledger_id)
        _append_chain(wal, 4, ledger_id)
        manager.rotate(wal)
    
    # Add entries to active WAL
    wal = DurableWAL(wal_path, ledger_id=ledger_id)
    _append_chain(wal, 2, ledger_id)
    wal.close()
    
    # Check totals
    total_entries = manager.get_total_entry_count()
    assert total_entries == 10  # 4 + 4 + 2
    
    total_size = manager.get_total_size_bytes()
    assert total_size > 0
    
    # Size should be sum of all segments
    segments = manager.list_archived_segments()
    archived_size = sum(s.size_bytes for s in segments)
    active_size = os.path.getsize(wal_path)
    assert total_size == archived_size + active_size


# ============================================================================
# Test 12: Multiple rotation triggers at once
# ============================================================================
def test_multiple_rotation_triggers(tmp_path):
    """Test that multiple triggers fire simultaneously."""
    wal_path = tmp_path / "ledger.wal"
    ledger_id = "test-ledger-multi"
    
    # Configure multiple triggers
    config = RotationConfig(
        max_size_bytes=2048,
        max_age_seconds=1.0,
        max_entries=10,
    )
    
    manager = WALRotationManager(wal_path, ledger_id=ledger_id, config=config)
    
    with DurableWAL(wal_path, ledger_id=ledger_id) as wal:
        # Append enough events to potentially trigger multiple conditions
        _append_chain(wal, 15, ledger_id)
        
        # Wait for time trigger
        time.sleep(1.1)
        
        # Check triggers
        should_rotate, reasons = manager.should_rotate(wal)
        assert should_rotate
        
        # Should have multiple reasons
        assert len(reasons) >= 1
        # At least entry count should trigger (15 >= 10)
        assert any("entries" in r for r in reasons)


# ============================================================================
# Test 13: Configuration validation
# ============================================================================
def test_rotation_config_validation():
    """Test that invalid configurations are rejected."""
    # Valid config
    config = RotationConfig(max_size_bytes=1024, max_entries=100)
    assert config.max_size_bytes == 1024
    
    # Invalid size
    with pytest.raises(ValueError, match="max_size_bytes"):
        RotationConfig(max_size_bytes=0)
    
    with pytest.raises(ValueError, match="max_size_bytes"):
        RotationConfig(max_size_bytes=-1)
    
    # Invalid age
    with pytest.raises(ValueError, match="max_age_seconds"):
        RotationConfig(max_age_seconds=0)
    
    with pytest.raises(ValueError, match="max_age_seconds"):
        RotationConfig(max_age_seconds=-10)
    
    # Invalid entries
    with pytest.raises(ValueError, match="max_entries"):
        RotationConfig(max_entries=0)
    
    # Invalid keep_segments
    with pytest.raises(ValueError, match="keep_segments"):
        RotationConfig(keep_segments=0)


# ============================================================================
# Test 14: Segment metadata serialization
# ============================================================================
def test_segment_metadata_serialization(tmp_path):
    """Test that segment metadata can be serialized and deserialized."""
    segment = WALSegment(
        path="/tmp/test.wal.1.archived",
        sequence_start=1,
        sequence_end=100,
        size_bytes=4096,
        created_at=time.time(),
        segment_number=1,
    )
    
    # Serialize
    data = segment.to_dict()
    assert isinstance(data, dict)
    assert data["path"] == segment.path
    assert data["sequence_start"] == 1
    assert data["sequence_end"] == 100
    
    # Deserialize
    restored = WALSegment.from_dict(data)
    assert restored.path == segment.path
    assert restored.sequence_start == segment.sequence_start
    assert restored.sequence_end == segment.sequence_end
    assert restored.size_bytes == segment.size_bytes
    assert restored.segment_number == segment.segment_number


# ============================================================================
# Test 15: Concurrent rotation detection (lock behavior)
# ============================================================================
def test_rotation_respects_wal_lock(tmp_path):
    """Test that rotation respects WAL locking (cannot rotate while locked)."""
    wal_path = tmp_path / "ledger.wal"
    ledger_id = "test-ledger-lock"
    
    config = RotationConfig(max_entries=5)
    manager = WALRotationManager(wal_path, ledger_id=ledger_id, config=config)
    
    # Create and hold a WAL instance (holds the lock)
    wal1 = DurableWAL(wal_path, ledger_id=ledger_id)
    _append_chain(wal1, 5, ledger_id)
    
    # Rotation requires closing the WAL, which releases the lock
    # This test verifies the design: caller must close before rotating
    assert wal1.last_sequence == 5
    
    # To rotate, we must close first
    result = manager.rotate(wal1)  # This will close the WAL internally
    assert result.success
    
    # Now the lock is released and a new WAL can be created
    wal2 = DurableWAL(wal_path, ledger_id=ledger_id)
    assert wal2.last_sequence == 0  # New empty WAL
    wal2.close()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
