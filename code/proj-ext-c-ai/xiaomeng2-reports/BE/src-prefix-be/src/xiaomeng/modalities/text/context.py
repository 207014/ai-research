"""Bounded ordered text context with explicit abstention."""
from __future__ import annotations

from dataclasses import dataclass
from collections import defaultdict

from xiaomeng.events.models import CanonicalEvent


@dataclass(frozen=True)
class ContextSnapshot:
    stream_id: str
    event_ids: tuple[str, ...]
    text: str
    next_sequence: int
    content_hashes: tuple[str, ...]


class BoundedTextContext:
    def __init__(self, max_events: int = 256) -> None:
        if max_events < 1:
            raise ValueError("max_events must be positive")
        self.max_events = max_events
        self._events: dict[str, list[CanonicalEvent]] = defaultdict(list)

    def ingest(self, event: CanonicalEvent) -> None:
        if event.modality.value != "TEXT":
            raise ValueError("text context accepts only TEXT events")
        stream_id = str(event.payload.get("stream_id", ""))
        sequence = event.payload.get("sequence")
        character = event.payload.get("character")
        if not stream_id or not isinstance(sequence, int) or not isinstance(character, str) or len(character) != 1:
            raise ValueError("text event lacks valid stream sequence")
        events = self._events[stream_id]
        if events and sequence != int(events[-1].payload["sequence"]) + 1:
            raise ValueError("text stream sequence is not contiguous")
        if not events and sequence != 0:
            raise ValueError("text stream must begin at sequence zero")
        events.append(event)
        del events[:-self.max_events]

    def snapshot(self, stream_id: str) -> ContextSnapshot:
        events = tuple(self._events.get(stream_id, ()))
        if not events:
            return ContextSnapshot(stream_id, (), "", 0, ())
        return ContextSnapshot(
            stream_id, tuple(event.event_id for event in events),
            "".join(str(event.payload["character"]) for event in events),
            int(events[-1].payload["sequence"]) + 1,
            tuple(str(event.payload["content_sha256"]) for event in events),
        )

    def abstain_reason(self, stream_id: str) -> str | None:
        return None if self._events.get(stream_id) else "no text evidence for stream"
