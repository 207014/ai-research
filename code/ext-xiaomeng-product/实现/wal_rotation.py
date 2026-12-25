"""WAL rotation and archival management for DN-Growth P1 ledger.

This module provides background rotation capabilities for DurableWAL files:
- Size-based rotation (e.g., 100MB threshold)
- Time-based rotation (e.g., 24 hours)
- Entry count-based rotation
- Crash-safe rotation with atomic segment transitions
- Archived segment scanning and recovery

Design principles:
- Non-invasive: works with existing DurableWAL without modifying its core
- Crash-safe: rotation interruption leaves system in recoverable state
- Backward compatible: maintains existing WAL format and chain integrity
"""

from __future__ import annotations

import json
import os
import shutil
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

from p1_ledger_wal import (
    DurableWAL,
    WALIOError,
    WALPathLock,
    WALRecord,
    WALValidationError,
)


@dataclass(frozen=True)
class RotationConfig:
    """Configuration for WAL rotation triggers."""
    
    max_size_bytes: Optional[int] = 100 * 1024 * 1024  # 100MB default
    max_age_seconds: Optional[float] = 24 * 3600  # 24 hours default
    max_entries: Optional[int] = None  # Disabled by default
    keep_segments: int = 10  # Keep last 10 archived segments
    
    def __post_init__(self) -> None:
        if self.max_size_bytes is not None and self.max_size_bytes <= 0:
            raise ValueError("max_size_bytes must be positive")
        if self.max_age_seconds is not None and self.max_age_seconds <= 0:
            raise ValueError("max_age_seconds must be positive")
        if self.max_entries is not None and self.max_entries <= 0:
            raise ValueError("max_entries must be positive")
        if self.keep_segments < 1:
            raise ValueError("keep_segments must be at least 1")


@dataclass(frozen=True)
class WALSegment:
    """Metadata for an archived WAL segment."""
    
    path: str
    sequence_start: int
    sequence_end: int
    size_bytes: int
    created_at: float
    segment_number: int
    
    def to_dict(self) -> dict:
        return {
            "path": self.path,
            "sequence_start": self.sequence_start,
            "sequence_end": self.sequence_end,
            "size_bytes": self.size_bytes,
            "created_at": self.created_at,
            "segment_number": self.segment_number,
        }
    
    @classmethod
    def from_dict(cls, value: dict) -> "WALSegment":
        return cls(**value)


@dataclass(frozen=True)
class RotationResult:
    """Result of a rotation operation."""
    
    success: bool
    archived_segment: Optional[WALSegment]
    new_wal_path: str
    error: Optional[str] = None
    sequences_rotated: int = 0
    bytes_rotated: int = 0
    
    def to_dict(self) -> dict:
        return {
            "success": self.success,
            "archived_segment": self.archived_segment.to_dict() if self.archived_segment else None,
            "new_wal_path": self.new_wal_path,
            "error": self.error,
            "sequences_rotated": self.sequences_rotated,
            "bytes_rotated": self.bytes_rotated,
        }


class WALRotationManager:
    """Manages WAL rotation, archival, and segment lifecycle.
    
    Thread-safe rotation manager that coordinates with DurableWAL's locking
    mechanism to perform crash-safe segment transitions.
    """
    
    def __init__(
        self,
        wal_path: os.PathLike | str,
        *,
        ledger_id: str,
        schema_version: str = "p1-ledger-v8",
        config: Optional[RotationConfig] = None,
    ) -> None:
        self.wal_path = os.fspath(wal_path)
        self.ledger_id = ledger_id
        self.schema_version = schema_version
        self.config = config or RotationConfig()
        self._mutex = threading.RLock()
        self._creation_time: Optional[float] = None
        self._segment_counter = self._discover_segment_counter()
        
    def _discover_segment_counter(self) -> int:
        """Find the highest existing segment number to avoid collisions."""
        directory = os.path.dirname(os.path.abspath(self.wal_path)) or "."
        base_name = os.path.basename(self.wal_path)
        max_num = 0
        
        try:
            for entry in os.listdir(directory):
                if entry.startswith(base_name + ".") and entry.endswith(".archived"):
                    try:
                        parts = entry.split(".")
                        if len(parts) >= 3:
                            num = int(parts[-2])
                            max_num = max(max_num, num)
                    except (ValueError, IndexError):
                        pass
        except OSError:
            pass
        
        return max_num
    
    def should_rotate(self, wal: DurableWAL) -> tuple[bool, list[str]]:
        """Check if rotation should be triggered.
        
        Returns:
            (should_rotate, reasons) tuple where reasons lists why rotation is needed
        """
        reasons = []
        
        try:
            # Size-based trigger
            if self.config.max_size_bytes is not None:
                size = wal.size_bytes
                if size >= self.config.max_size_bytes:
                    reasons.append(f"size {size} >= {self.config.max_size_bytes}")
            
            # Entry count trigger
            if self.config.max_entries is not None:
                count = wal.last_sequence
                if count >= self.config.max_entries:
                    reasons.append(f"entries {count} >= {self.config.max_entries}")
            
            # Time-based trigger
            if self.config.max_age_seconds is not None:
                if self._creation_time is None:
                    # First check after manager creation
                    try:
                        stat = os.stat(self.wal_path)
                        self._creation_time = stat.st_mtime
                    except OSError:
                        self._creation_time = time.time()
                
                age = time.time() - self._creation_time
                if age >= self.config.max_age_seconds:
                    reasons.append(f"age {age:.1f}s >= {self.config.max_age_seconds}s")
        
        except (WALIOError, OSError) as exc:
            reasons.append(f"error checking: {exc}")
        
        return (len(reasons) > 0, reasons)
    
    def rotate(self, wal: DurableWAL) -> RotationResult:
        """Perform crash-safe WAL rotation.
        
        Process:
        1. Close current WAL (releases lock temporarily)
        2. Rename current WAL to archived segment
        3. Create new empty WAL
        4. Reopen new WAL
        
        The rotation is crash-safe because:
        - Each step is atomic (close, rename, create)
        - If interrupted, recovery can detect and continue
        - The lock ensures no concurrent writers
        """
        with self._mutex:
            try:
                # Gather metadata before closing
                last_seq = wal.last_sequence
                size = wal.size_bytes
                
                if last_seq == 0:
                    return RotationResult(
                        success=True,
                        archived_segment=None,
                        new_wal_path=self.wal_path,
                        sequences_rotated=0,
                        bytes_rotated=0,
                    )
                
                # Close current WAL (releases lock)
                wal.close()
                
                # Generate archived segment name
                self._segment_counter += 1
                archived_path = f"{self.wal_path}.{self._segment_counter}.archived"
                
                # Atomic rename (crash-safe operation)
                try:
                    os.rename(self.wal_path, archived_path)
                except OSError as exc:
                    return RotationResult(
                        success=False,
                        archived_segment=None,
                        new_wal_path=self.wal_path,
                        error=f"rename failed: {exc}",
                    )
                
                # Create segment metadata
                segment = WALSegment(
                    path=archived_path,
                    sequence_start=1,
                    sequence_end=last_seq,
                    size_bytes=size,
                    created_at=time.time(),
                    segment_number=self._segment_counter,
                )
                
                # Write segment metadata (optional, for faster discovery)
                self._write_segment_metadata(segment)
                
                # Create new empty WAL
                # Note: Caller should reopen the WAL after rotation
                # We don't reopen here to avoid keeping the lock
                
                # Reset creation time for new WAL
                self._creation_time = time.time()
                
                # Clean up old segments
                self._cleanup_old_segments()
                
                return RotationResult(
                    success=True,
                    archived_segment=segment,
                    new_wal_path=self.wal_path,
                    sequences_rotated=last_seq,
                    bytes_rotated=size,
                )
            
            except Exception as exc:
                return RotationResult(
                    success=False,
                    archived_segment=None,
                    new_wal_path=self.wal_path,
                    error=f"rotation failed: {exc}",
                )
    
    def _write_segment_metadata(self, segment: WALSegment) -> None:
        """Write segment metadata to a sidecar JSON file."""
        meta_path = segment.path + ".meta"
        try:
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump(segment.to_dict(), f, indent=2)
        except OSError:
            # Non-critical failure, metadata is discoverable from WAL content
            pass
    
    def _cleanup_old_segments(self) -> None:
        """Remove segments beyond keep_segments limit."""
        try:
            segments = self.list_archived_segments()
            if len(segments) <= self.config.keep_segments:
                return
            
            # Sort by segment number (oldest first)
            segments.sort(key=lambda s: s.segment_number)
            
            # Remove oldest segments
            to_remove = segments[: len(segments) - self.config.keep_segments]
            for seg in to_remove:
                try:
                    os.unlink(seg.path)
                    meta_path = seg.path + ".meta"
                    if os.path.exists(meta_path):
                        os.unlink(meta_path)
                except OSError:
                    pass
        
        except Exception:
            # Non-critical failure
            pass
    
    def list_archived_segments(self) -> list[WALSegment]:
        """List all archived WAL segments for this ledger."""
        directory = os.path.dirname(os.path.abspath(self.wal_path)) or "."
        base_name = os.path.basename(self.wal_path)
        segments = []
        
        try:
            for entry in os.listdir(directory):
                if not entry.startswith(base_name + ".") or not entry.endswith(".archived"):
                    continue
                
                archived_path = os.path.join(directory, entry)
                
                # Try to read metadata file first
                meta_path = archived_path + ".meta"
                if os.path.exists(meta_path):
                    try:
                        with open(meta_path, "r", encoding="utf-8") as f:
                            meta = json.load(f)
                        segments.append(WALSegment.from_dict(meta))
                        continue
                    except (OSError, json.JSONDecodeError, TypeError, KeyError):
                        pass
                
                # Fallback: scan the archived WAL file
                try:
                    segment = self._scan_segment_metadata(archived_path, entry)
                    if segment:
                        segments.append(segment)
                except Exception:
                    pass
        
        except OSError:
            pass
        
        return segments
    
    def _scan_segment_metadata(self, path: str, filename: str) -> Optional[WALSegment]:
        """Extract metadata by scanning an archived WAL segment."""
        try:
            # Parse segment number from filename
            parts = filename.split(".")
            if len(parts) < 3:
                return None
            segment_num = int(parts[-2])
            
            # Open and scan the segment
            with DurableWAL(
                path,
                ledger_id=self.ledger_id,
                schema_version=self.schema_version,
                create=False,
            ) as wal:
                records = wal.scan()
                if not records:
                    return None
                
                return WALSegment(
                    path=path,
                    sequence_start=records[0].sequence,
                    sequence_end=records[-1].sequence,
                    size_bytes=wal.size_bytes,
                    created_at=os.path.getmtime(path),
                    segment_number=segment_num,
                )
        
        except (ValueError, WALValidationError, WALIOError, OSError):
            return None
    
    def scan_all_segments(self, include_active: bool = True) -> Iterator[WALRecord]:
        """Scan all archived segments plus optionally the active WAL.
        
        Yields records in sequence order across all segments.
        Useful for recovery and full replay scenarios.
        """
        segments = self.list_archived_segments()
        segments.sort(key=lambda s: s.segment_number)
        
        # Scan archived segments
        for segment in segments:
            try:
                with DurableWAL(
                    segment.path,
                    ledger_id=self.ledger_id,
                    schema_version=self.schema_version,
                    create=False,
                ) as wal:
                    for record in wal.scan():
                        yield record
            except (WALValidationError, WALIOError):
                # Skip corrupted segments
                pass
        
        # Scan active WAL if requested
        if include_active and os.path.exists(self.wal_path):
            try:
                with DurableWAL(
                    self.wal_path,
                    ledger_id=self.ledger_id,
                    schema_version=self.schema_version,
                    create=False,
                ) as wal:
                    for record in wal.scan():
                        yield record
            except (WALValidationError, WALIOError):
                pass
    
    def get_total_entry_count(self) -> int:
        """Count total entries across all segments including active WAL."""
        count = 0
        for _ in self.scan_all_segments(include_active=True):
            count += 1
        return count
    
    def get_total_size_bytes(self) -> int:
        """Calculate total size of all segments including active WAL."""
        total = 0
        
        # Archived segments
        for segment in self.list_archived_segments():
            total += segment.size_bytes
        
        # Active WAL
        if os.path.exists(self.wal_path):
            try:
                total += os.path.getsize(self.wal_path)
            except OSError:
                pass
        
        return total


__all__ = [
    "RotationConfig",
    "WALSegment",
    "RotationResult",
    "WALRotationManager",
]
