"""Explicit-file text sensing mapped to canonical events."""
from __future__ import annotations

import hashlib
import time
from pathlib import Path

from xiaomeng.events.models import ArtifactRef, CanonicalEvent, Modality, OrganStatus
from xiaomeng.modalities.text_sensing_legacy import TextDocument, TextEvent, read_document


class TextObservationAdapter:
    def __init__(self, *, session_id: str, environment_id: str, generation: str = "bootstrap") -> None:
        self.session_id = session_id
        self.environment_id = environment_id
        self.generation = generation

    def read(self, path: str | Path, *, source: str = "external", role: str = "input", stream_id: str | None = None) -> TextDocument:
        return read_document(path, source=source, role=role, stream_id=stream_id)

    def event(self, document: TextDocument, item: TextEvent, *, monotonic_ns: int | None = None) -> CanonicalEvent:
        raw = item.to_json().encode("utf-8")
        event_id = "text-event-" + hashlib.sha256(b"text-observation-v1\0" + raw).hexdigest()[:24]
        artifact_path = Path(document.path)
        artifact = ArtifactRef.from_file(artifact_path, "text/plain")
        return CanonicalEvent(
            event_id=event_id, session_id=self.session_id, environment_id=self.environment_id,
            modality=Modality.TEXT, source=f"text_sense:{item.source}",
            monotonic_ns=monotonic_ns if monotonic_ns is not None else time.monotonic_ns(),
            wall_time_ns=time.time_ns(), health=OrganStatus.AVAILABLE, artifact=artifact,
            generation=self.generation, permission_scope="local",
            payload={"schema": "text-sense.v1", "document_id": item.document_id,
                     "content_sha256": item.content_sha256, "stream_id": item.stream_id,
                     "role": item.role, "sequence": item.sequence, "character": item.character,
                     "char_start": item.char_start, "char_end": item.char_end,
                     "document_boundary": item.document_boundary.to_dict(),
                     "paragraph_boundary": item.paragraph_boundary.to_dict(),
                     "sentence_boundary": item.sentence_boundary.to_dict()},
        )
