"""Integration example: Using WAL rotation with P1 ledger.

This module demonstrates how to integrate WAL rotation into the P1 ledger
workflow, including:
- Background rotation monitoring
- Graceful rotation during operations
- Recovery across archived segments
- Integration with checkpoint mechanisms
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Optional

from p1_ledger_wal import DurableWAL, WALIOError
from wal_rotation import RotationConfig, WALRotationManager


class ManagedWAL:
    """A DurableWAL wrapper with automatic rotation management.
    
    This class provides a higher-level interface that handles rotation
    transparently while maintaining the WAL contract.
    
    Usage:
        config = RotationConfig(max_size_bytes=100*1024*1024)  # 100MB
        with ManagedWAL(path, ledger_id="my-ledger", config=config) as wal:
            wal.append(event1)
            wal.append(event2)
            # Rotation happens automatically when thresholds are met
    """
    
    def __init__(
        self,
        path: str | Path,
        *,
        ledger_id: str,
        schema_version: str = "p1-ledger-v8",
        config: Optional[RotationConfig] = None,
        auto_rotate: bool = True,
    ) -> None:
        self.path = str(path)
        self.ledger_id = ledger_id
        self.schema_version = schema_version
        self.config = config or RotationConfig()
        self.auto_rotate = auto_rotate
        
        self._manager = WALRotationManager(
            self.path,
            ledger_id=ledger_id,
            schema_version=schema_version,
            config=self.config,
        )
        
        self._wal: Optional[DurableWAL] = None
        self._closed = False
        self._mutex = threading.RLock()
        self._rotation_count = 0
    
    def __enter__(self) -> "ManagedWAL":
        self.open()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
    
    def open(self) -> None:
        """Open or reopen the WAL."""
        with self._mutex:
            if self._wal is not None:
                return
            
            self._wal = DurableWAL(
                self.path,
                ledger_id=self.ledger_id,
                schema_version=self.schema_version,
                create=True,
            )
            self._closed = False
    
    def close(self) -> None:
        """Close the WAL."""
        with self._mutex:
            if self._wal is not None:
                self._wal.close()
                self._wal = None
            self._closed = True
    
    def append(self, event: dict):
        """Append an event, with automatic rotation if needed.
        
        Note: Each WAL segment maintains its own sequence starting from 1.
        The caller is responsible for maintaining global ledger sequence
        separately if needed.
        """
        with self._mutex:
            if self._wal is None:
                raise WALIOError("ManagedWAL is not open")
            
            # Check if rotation is needed
            if self.auto_rotate:
                should_rotate, reasons = self._manager.should_rotate(self._wal)
                if should_rotate:
                    self._perform_rotation(reasons)
            
            # Append to current WAL
            return self._wal.append(event)
    
    def _perform_rotation(self, reasons: list[str]) -> None:
        """Internal method to perform rotation."""
        print(f"[WAL Rotation] Triggering rotation: {', '.join(reasons)}")
        
        # Rotate (this closes the current WAL)
        result = self._manager.rotate(self._wal)
        
        if not result.success:
            print(f"[WAL Rotation] Failed: {result.error}")
            # Reopen the WAL to continue operations
            self._wal = DurableWAL(
                self.path,
                ledger_id=self.ledger_id,
                schema_version=self.schema_version,
                create=True,
            )
            return
        
        self._rotation_count += 1
        
        if result.archived_segment:
            print(f"[WAL Rotation] Archived segment {result.archived_segment.segment_number}: "
                  f"{result.sequences_rotated} entries, {result.bytes_rotated} bytes")
        
        # Reopen with fresh WAL
        self._wal = DurableWAL(
            self.path,
            ledger_id=self.ledger_id,
            schema_version=self.schema_version,
            create=True,
        )
    
    def scan(self):
        """Scan current WAL."""
        with self._mutex:
            if self._wal is None:
                raise WALIOError("ManagedWAL is not open")
            return self._wal.scan()
    
    def flush_fsync(self) -> None:
        """Flush and fsync current WAL."""
        with self._mutex:
            if self._wal is None:
                raise WALIOError("ManagedWAL is not open")
            self._wal.flush_fsync()
    
    @property
    def size_bytes(self) -> int:
        """Get current WAL size."""
        with self._mutex:
            if self._wal is None:
                raise WALIOError("ManagedWAL is not open")
            return self._wal.size_bytes
    
    @property
    def last_sequence(self) -> int:
        """Get last sequence number in current WAL."""
        with self._mutex:
            if self._wal is None:
                raise WALIOError("ManagedWAL is not open")
            return self._wal.last_sequence
    
    @property
    def last_event_sha256(self) -> Optional[str]:
        """Get last event hash in current WAL."""
        with self._mutex:
            if self._wal is None:
                raise WALIOError("ManagedWAL is not open")
            return self._wal.last_event_sha256
    
    @property
    def rotation_count(self) -> int:
        """Get number of rotations performed."""
        return self._rotation_count
    
    def get_manager(self) -> WALRotationManager:
        """Get the underlying rotation manager for advanced operations."""
        return self._manager
    
    def force_rotate(self) -> bool:
        """Force an immediate rotation regardless of thresholds."""
        with self._mutex:
            if self._wal is None:
                raise WALIOError("ManagedWAL is not open")
            
            result = self._manager.rotate(self._wal)
            
            if result.success:
                self._rotation_count += 1
                # Reopen
                self._wal = DurableWAL(
                    self.path,
                    ledger_id=self.ledger_id,
                    schema_version=self.schema_version,
                    create=True,
                )
            
            return result.success


def example_basic_usage():
    """Example: Basic usage with automatic rotation.
    
    Note: Each WAL segment has its own event chain starting from sequence 1.
    This is by design - WAL segments are independent units that can be
    archived and managed separately.
    """
    from p1_ledger_wal import canonical_digest
    import tempfile
    
    with tempfile.TemporaryDirectory() as tmpdir:
        wal_path = Path(tmpdir) / "ledger.wal"
        
        # Configure rotation: 10KB max size, keep 5 segments
        # Disable auto-rotate to have explicit control
        config = RotationConfig(
            max_size_bytes=10 * 1024,
            max_entries=100,
            keep_segments=5,
        )
        
        # Create managed WAL with manual rotation control
        total_appended = 0
        rotation_count = 0
        
        with ManagedWAL(wal_path, ledger_id="example-ledger", config=config, auto_rotate=False) as wal:
            # Append events in batches with explicit rotation
            # Each segment maintains its own chain
            
            for batch in range(5):  # 5 batches
                previous = None
                for i in range(1, 51):  # 50 events per batch
                    event = {
                        "schema": "p1-ledger-v8",
                        "protocol": "p1-ledger-v8",
                        "producer": "example",
                        "ledger_id": "example-ledger",
                        "event_id": f"event-batch{batch}-{i}",
                        "command_id": f"cmd-batch{batch}-{i}",
                        "operation_id": f"op-batch{batch}-{i}",
                        "ledger_sequence": i,
                        "previous_event_sha256": previous,
                        "payload": {"batch": batch, "seq": i, "data": "x" * 200},
                    }
                    event["payload_sha256"] = canonical_digest(event["payload"])
                    event["event_sha256"] = canonical_digest(event)
                    
                    wal.append(event)
                    previous = event["event_sha256"]
                    total_appended += 1
                
                # Force rotation between batches
                if batch < 4:
                    print(f"\n[Batch {batch}] Completed, rotating...")
                    wal.force_rotate()
            
            rotation_count = wal.rotation_count
            
            print(f"\nTotal events appended: {total_appended}")
            print(f"Total rotations performed: {rotation_count}")
        
        # Now analyze after closing the WAL (releasing the lock)
        manager = WALRotationManager(
            wal_path,
            ledger_id="example-ledger",
            config=config,
        )
        
        total_entries = manager.get_total_entry_count()
        total_size = manager.get_total_size_bytes()
        segments = manager.list_archived_segments()
        
        print(f"Total entries across all segments: {total_entries}")
        print(f"Total size: {total_size:,} bytes")
        print(f"Archived segments: {len(segments)}")


def example_recovery_from_segments():
    """Example: Recovering full history from archived segments.
    
    Note: Each segment has independent event chains. For a continuous
    global chain, you'd need higher-level ledger tracking.
    """
    from p1_ledger_wal import canonical_digest
    import tempfile
    
    with tempfile.TemporaryDirectory() as tmpdir:
        wal_path = Path(tmpdir) / "ledger.wal"
        
        # Small rotation threshold for demo
        config = RotationConfig(max_entries=20, keep_segments=100)
        
        # Populate with events - create 3 segments
        with ManagedWAL(wal_path, ledger_id="recovery-example", config=config) as wal:
            for segment_num in range(3):
                previous = None
                for i in range(1, 21):
                    event = {
                        "schema": "p1-ledger-v8",
                        "protocol": "p1-ledger-v8",
                        "producer": "example",
                        "ledger_id": "recovery-example",
                        "event_id": f"event-seg{segment_num}-{i}",
                        "command_id": f"cmd-seg{segment_num}-{i}",
                        "operation_id": f"op-seg{segment_num}-{i}",
                        "ledger_sequence": i,
                        "previous_event_sha256": previous,
                        "payload": {"segment": segment_num, "seq": i},
                    }
                    event["payload_sha256"] = canonical_digest(event["payload"])
                    event["event_sha256"] = canonical_digest(event)
                    
                    wal.append(event)
                    previous = event["event_sha256"]
                
                # Rotate after each segment
                if segment_num < 2:
                    wal.force_rotate()
        
        # Now recover: scan all segments
        manager = WALRotationManager(
            wal_path,
            ledger_id="recovery-example",
            config=config,
        )
        
        print("\n[Recovery] Scanning all segments...")
        all_records = list(manager.scan_all_segments(include_active=True))
        
        print(f"[Recovery] Found {len(all_records)} total records")
        
        # List segments
        segments = manager.list_archived_segments()
        print(f"[Recovery] Archived segments: {len(segments)}")
        for seg in sorted(segments, key=lambda s: s.segment_number):
            print(f"  Segment {seg.segment_number}: seq {seg.sequence_start}-{seg.sequence_end}")
        
        print("[Recovery] Recovery complete")


def example_integration_with_checkpoint():
    """Example: Coordinating WAL rotation with checkpoint operations.
    
    Demonstrates how rotation can work with checkpointing to enable
    safe cleanup of old segments.
    """
    from p1_ledger_wal import canonical_digest
    import tempfile
    
    with tempfile.TemporaryDirectory() as tmpdir:
        wal_path = Path(tmpdir) / "ledger.wal"
        checkpoint_seq = 0
        
        config = RotationConfig(max_entries=30, keep_segments=3)
        
        with ManagedWAL(wal_path, ledger_id="checkpoint-example", config=config, auto_rotate=False) as wal:
            
            for batch in range(5):  # 5 batches
                previous = None
                
                for i in range(1, 31):  # 30 events per batch
                    event = {
                        "schema": "p1-ledger-v8",
                        "protocol": "p1-ledger-v8",
                        "producer": "example",
                        "ledger_id": "checkpoint-example",
                        "event_id": f"event-batch{batch}-{i}",
                        "command_id": f"cmd-batch{batch}-{i}",
                        "operation_id": f"op-batch{batch}-{i}",
                        "ledger_sequence": i,
                        "previous_event_sha256": previous,
                        "payload": {"batch": batch, "seq": i},
                    }
                    event["payload_sha256"] = canonical_digest(event["payload"])
                    event["event_sha256"] = canonical_digest(event)
                    
                    wal.append(event)
                    previous = event["event_sha256"]
                
                # Simulate checkpoint after each batch
                checkpoint_seq = batch + 1
                print(f"\n[Checkpoint] Created checkpoint after batch {batch}")
                
                # After checkpoint, old segments are safe to clean up
                manager = wal.get_manager()
                segments = manager.list_archived_segments()
                
                if segments:
                    print(f"[Checkpoint] Current archived segments: {len(segments)}")
                    print(f"[Checkpoint] Cleanup policy keeps last {config.keep_segments} segments")
                
                # Force rotation to trigger cleanup
                if batch < 4:
                    wal.force_rotate()
        
        print(f"\n[Summary] Completed {batch + 1} batches with checkpointing")


if __name__ == "__main__":
    print("=" * 70)
    print("Example 1: Basic Usage with Automatic Rotation")
    print("=" * 70)
    example_basic_usage()
    
    print("\n" + "=" * 70)
    print("Example 2: Recovery from Archived Segments")
    print("=" * 70)
    example_recovery_from_segments()
    
    print("\n" + "=" * 70)
    print("Example 3: Integration with Checkpoint")
    print("=" * 70)
    example_integration_with_checkpoint()
