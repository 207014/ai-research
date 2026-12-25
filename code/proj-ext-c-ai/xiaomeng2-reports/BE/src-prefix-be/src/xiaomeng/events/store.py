"""Durable canonical event store used by the production runtime."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from threading import RLock
from typing import Iterable

from .models import CanonicalEvent


class EventStore:
    """Append-only event log with chained hashes and strict replay."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = RLock()
        self._events: list[CanonicalEvent] = []
        self._tail = "GENESIS"
        if self.path.exists():
            self._load()

    @property
    def events(self) -> tuple[CanonicalEvent, ...]:
        with self._lock:
            return tuple(self._events)

    def append(self, event: CanonicalEvent) -> str:
        with self._lock:
            if self._events and event.monotonic_ns < self._events[-1].monotonic_ns:
                raise ValueError("event time regressed")
            if any(existing.event_id == event.event_id for existing in self._events):
                existing = next(e for e in self._events if e.event_id == event.event_id)
                if existing.content_hash != event.content_hash:
                    raise ValueError("event id collision")
                return existing.content_hash
            content_hash = event.content_hash
            record = {"prev_hash": self._tail, "event": event.to_dict(), "content_hash": content_hash}
            encoded = json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
            with self.path.open("ab") as handle:
                handle.write(encoded.encode("utf-8"))
                handle.flush()
                os.fsync(handle.fileno())
            self._events.append(event)
            self._tail = content_hash
            return content_hash

    def append_many(self, events: Iterable[CanonicalEvent]) -> None:
        for event in events:
            self.append(event)

    def _load(self) -> None:
        previous = "GENESIS"
        for line_no, line in enumerate(self.path.read_text(encoding="utf-8").splitlines(), 1):
            try:
                record = json.loads(line)
                if record.get("prev_hash") != previous:
                    raise ValueError("event hash chain mismatch")
                event = CanonicalEvent.from_dict(record["event"])
                if record.get("content_hash") != event.content_hash:
                    raise ValueError("event content hash mismatch")
                self._events.append(event)
                previous = record["content_hash"]
            except Exception as exc:
                raise RuntimeError(f"event store corruption at line {line_no}: {exc}") from exc
        self._tail = previous
