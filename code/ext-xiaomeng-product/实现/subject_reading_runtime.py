"""Small, fail-closed runtime that drives one local book through a subject.

This module is deliberately an adapter, not a reader/learner. ``text_sense``
owns decoding and structural character events; ``IntegratedSubject`` owns
state, transactions, and idempotency. The runtime only connects the two.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

from integrated_subject import IntegratedSubject, SubjectEvent, TickReceipt
from text_sense import TextCursor, TextDocument, TextEvent, read_document


class ReadingRuntimeError(ValueError):
    """Base class for invalid reading runtime requests or checkpoints."""


class CheckpointError(ReadingRuntimeError):
    """A checkpoint is invalid or does not match the supplied subject/file."""


@dataclass(frozen=True)
class ReadingResult:
    """Outcome of a reading attempt."""

    status: str
    cursor: TextCursor
    subject_id: str
    subject_revision: int
    document_id: str
    content_sha256: str
    events: tuple[SubjectEvent, ...] = ()
    error: Optional[str] = None
    document: Optional[TextDocument] = None

    @property
    def success(self) -> bool:
        return self.status == "COMPLETED"

    @property
    def completed(self) -> bool:
        return self.success

    @property
    def failed(self) -> bool:
        return self.status == "FAILED"


class SubjectReadingRuntime:
    """Drive strict book character events into one ``IntegratedSubject``.

    A runtime never discovers files: callers must pass exactly one path to
    :meth:`read`. TextSense always produces one event per character. When a
    chunk size greater than one is selected, the contiguous events are sent in
    one subject transaction; IntegratedSubject still visits every event in
    order inside that transaction.
    """

    SCHEMA = 1

    def __init__(self, subject: IntegratedSubject, *, chunk_size: Optional[int] = None):
        if not isinstance(subject, IntegratedSubject):
            raise TypeError("subject must be an IntegratedSubject")
        self.subject = subject
        self.chunk_size = self._validate_chunk_size(chunk_size)
        self._document: Optional[TextDocument] = None
        self._cursor: Optional[TextCursor] = None
        self._checkpoint_identity: Optional[dict[str, Any]] = None

    @staticmethod
    def _validate_chunk_size(value: Optional[int]) -> Optional[int]:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError("chunk_size must be a positive integer")
        return value

    @property
    def document(self) -> Optional[TextDocument]:
        return self._document

    @property
    def cursor(self) -> Optional[TextCursor]:
        return self._cursor

    @property
    def exact_cursor(self) -> Optional[TextCursor]:
        return self._cursor

    def read_file(self, path: str | Path, *, chunk_size: Optional[int] = None,
                  stream_id: Optional[str] = None) -> ReadingResult:
        return self.read(path, chunk_size=chunk_size, stream_id=stream_id)

    def read_document(self, path: str | Path, *, chunk_size: Optional[int] = None,
                      stream_id: Optional[str] = None) -> ReadingResult:
        return self.read(path, chunk_size=chunk_size, stream_id=stream_id)

    def read(self, path: str | Path, *, chunk_size: Optional[int] = None,
             stream_id: Optional[str] = None) -> ReadingResult:
        selected_chunk = self.chunk_size if chunk_size is None else self._validate_chunk_size(chunk_size)
        if stream_id is not None and (not isinstance(stream_id, str) or not stream_id):
            raise ValueError("stream_id must be a non-empty string")
        try:
            # This is the sole file read. No directory traversal or network
            # operation is performed here or by this adapter.
            document = read_document(path, source="book", role="input", stream_id=stream_id)
            self._validate_document_against_checkpoint(document)
            start = self._initial_cursor(document)
        except Exception as exc:
            return self._failure_from_metadata(exc, document=self._document)

        self._document = document
        self._cursor = document.cursor_at(start)
        self._set_checkpoint_state(document)
        committed: list[SubjectEvent] = []
        batches: Iterable[TextEvent | tuple[TextEvent, ...]] = document.iter_events(
            self._cursor, chunk_size=selected_chunk
        )
        for item in batches:
            events = item if isinstance(item, tuple) else (item,)
            try:
                receipt = self._commit_text_events(
                    document,
                    events,
                    batched=selected_chunk is not None and selected_chunk > 1,
                )
            except Exception as exc:
                return self._failure(exc, committed)
            # The receipt contains every character committed by this chunk,
            # all carrying the same transaction id and revision.
            committed.extend(receipt.events)
        return ReadingResult(
            "COMPLETED", self._cursor, self.subject.subject_id, self.subject.revision,
            document.document_id, document.content_sha256, tuple(committed), document=document,
        )

    def _commit_text_events(
        self,
        document: TextDocument,
        text_events: Iterable[TextEvent],
        *,
        batched: bool,
    ) -> TickReceipt:
        """Commit one contiguous TextSense chunk and advance once on success."""
        text_events = tuple(text_events)
        if not text_events:
            raise ReadingRuntimeError("text event chunk cannot be empty")
        subject_events = tuple(self._subject_event(event) for event in text_events)
        if batched:
            receipt = self.subject.tick(events=subject_events)
        else:
            receipt = self.subject.tick(subject_events[0])
        if not isinstance(receipt, TickReceipt) or receipt.status != "COMMITTED":
            error = getattr(receipt, "error", None) or "subject tick was inconclusive"
            raise ReadingRuntimeError(error)
        if len(receipt.events) != len(subject_events):
            raise ReadingRuntimeError("subject receipt did not contain the full text chunk")
        # Subject cursor is the last committed event sequence; TextCursor is
        # the next TextSense sequence. Both therefore equal the next position.
        self._cursor = document.cursor_after(text_events[-1])
        self._set_checkpoint_state(document)
        return receipt

    def _initial_cursor(self, document: TextDocument) -> int:
        if self._checkpoint_identity is not None:
            if self.subject.subject_id != self._checkpoint_identity["subject_id"]:
                raise CheckpointError("subject identity mismatch")
            if self.subject.revision != self._checkpoint_identity["subject_revision"]:
                raise CheckpointError("subject revision mismatch")
            cursor = TextCursor.from_mapping(self._checkpoint_identity["cursor"])
            return document._validate_cursor(cursor)
        if self._cursor is not None:
            return document._validate_cursor(self._cursor)
        return 0

    def _validate_document_against_checkpoint(self, document: TextDocument) -> None:
        expected = self._checkpoint_identity
        if expected is None:
            return
        if document.path != expected["path"]:
            raise CheckpointError("document path mismatch")
        if document.document_id != expected["document_id"]:
            raise CheckpointError("document identity mismatch")
        if document.content_sha256 != expected["content_sha256"]:
            raise CheckpointError("document content hash mismatch")
        if document.stream_id != expected["stream_id"]:
            raise CheckpointError("document stream mismatch")

    @staticmethod
    def _identity(document: TextDocument) -> dict[str, Any]:
        return {
            "path": document.path,
            "document_id": document.document_id,
            "content_sha256": document.content_sha256,
            "stream_id": document.stream_id,
        }

    def _set_checkpoint_state(self, document: TextDocument) -> None:
        cursor = self._cursor
        if cursor is None:
            raise CheckpointError("cursor is required for checkpoint state")
        self._checkpoint_identity = {
            **self._identity(document),
            "subject_id": self.subject.subject_id,
            "subject_revision": self.subject.revision,
            "cursor": cursor.to_dict(),
        }

    def _subject_event(self, event: TextEvent) -> SubjectEvent:
        # Stable identity is important: retrying this exact TextSense event
        # reaches IntegratedSubject's duplicate path instead of a new revision.
        event_id = hashlib.sha256(
            ("subject-reading-v1\0" + event.to_json()).encode("utf-8")
        ).hexdigest()
        text_event = event.to_dict()
        # Keep the complete strict TextSense payload both under its explicit
        # namespace and at the metadata top level for transparent consumers.
        metadata = dict(text_event)
        metadata["text_event"] = dict(text_event)
        return SubjectEvent(
            subject_id=self.subject.subject_id,
            stream_id=event.stream_id,
            sequence=event.sequence + 1,
            source="book",
            role="perception",
            content=event.character,
            metadata=metadata,
            event_id=event_id,
        )

    def _failure_from_metadata(self, exc: Exception, *, document: Optional[TextDocument]) -> ReadingResult:
        if document is not None:
            cursor = self._cursor or document.cursor_at(0)
            return ReadingResult("FAILED", cursor, self.subject.subject_id, self.subject.revision,
                                 document.document_id, document.content_sha256, error=f"{type(exc).__name__}: {exc}")
        empty_cursor = TextCursor("unavailable", "unavailable", "unavailable", "book", "input", 0, 0)
        return ReadingResult("FAILED", empty_cursor, self.subject.subject_id, self.subject.revision,
                             "", "", error=f"{type(exc).__name__}: {exc}")

    def _failure(self, exc: Exception, committed: list[SubjectEvent]) -> ReadingResult:
        document = self._document
        assert document is not None
        return ReadingResult("FAILED", self._cursor or document.cursor_at(0), self.subject.subject_id,
                             self.subject.revision, document.document_id, document.content_sha256,
                             tuple(committed), f"{type(exc).__name__}: {exc}")

    def checkpoint(self) -> dict[str, Any]:
        if self._document is None or self._cursor is None:
            raise CheckpointError("no document has been opened")
        identity = self._identity(self._document)
        return {
            "schema": self.SCHEMA,
            **identity,
            "subject_id": self.subject.subject_id,
            "subject_revision": self.subject.revision,
            "cursor": self._cursor.to_dict(),
        }

    def save(self, path: str | Path) -> None:
        payload = self.checkpoint()
        unsigned = {"schema": self.SCHEMA, "checkpoint": payload}
        envelope = dict(unsigned)
        envelope["sha256"] = hashlib.sha256(
            json.dumps(unsigned, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        encoded = json.dumps(envelope, ensure_ascii=False, sort_keys=True,
                             separators=(",", ":")).encode("utf-8")
        fd, temporary = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp",
                                         dir=str(target.parent))
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(encoded)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, target)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    save_checkpoint = save
    save_state = save

    @classmethod
    def restore(cls, path: str | Path, subject: IntegratedSubject, *, chunk_size: Optional[int] = None) -> "SubjectReadingRuntime":
        try:
            envelope = json.loads(Path(path).read_text(encoding="utf-8"))
            if not isinstance(envelope, Mapping) or envelope.get("schema") != cls.SCHEMA:
                raise CheckpointError("unsupported checkpoint schema")
            unsigned = {"schema": envelope.get("schema"), "checkpoint": envelope.get("checkpoint")}
            expected_hash = hashlib.sha256(
                json.dumps(unsigned, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            if envelope.get("sha256") != expected_hash or not isinstance(envelope.get("checkpoint"), Mapping):
                raise CheckpointError("checkpoint hash mismatch")
            checkpoint = dict(envelope["checkpoint"])
            required = {"schema", "path", "document_id", "content_sha256", "stream_id",
                        "subject_id", "subject_revision", "cursor"}
            if set(checkpoint) != required or checkpoint["schema"] != cls.SCHEMA:
                raise CheckpointError("checkpoint fields are incomplete or unexpected")
            cursor = TextCursor.from_mapping(checkpoint["cursor"])
            if (cursor.document_id != checkpoint["document_id"]
                    or cursor.content_sha256 != checkpoint["content_sha256"]
                    or cursor.stream_id != checkpoint["stream_id"]):
                raise CheckpointError("checkpoint cursor identity mismatch")
            runtime = cls(subject, chunk_size=chunk_size)
            if subject.subject_id != checkpoint["subject_id"]:
                raise CheckpointError("subject identity mismatch")
            if subject.revision != checkpoint["subject_revision"]:
                raise CheckpointError("subject revision mismatch")
            if subject.cursors.get(cursor.stream_id, 0) != cursor.next_sequence:
                raise CheckpointError("subject cursor mismatch")
            runtime._checkpoint_identity = checkpoint
            runtime._cursor = cursor
            return runtime
        except CheckpointError:
            raise
        except (OSError, TypeError, ValueError, KeyError, json.JSONDecodeError) as exc:
            raise CheckpointError("unable to restore checkpoint") from exc

    load = restore
    from_checkpoint = restore

    def _refresh_subject_checkpoint(self, receipt: TickReceipt) -> TickReceipt:
        # User/self traffic shares the subject but not the book stream. Keep a
        # live runtime checkpoint's subject revision current when that traffic
        # commits, without inventing any interpretation of its content.
        if receipt.status == "COMMITTED" and self._document is not None and self._cursor is not None:
            self._set_checkpoint_state(self._document)
        return receipt

    # User interaction deliberately remains on the same subject. These are
    # thin transport methods; semantic interpretation belongs to its organs.
    def submit_user_text(self, text: Any) -> TickReceipt:
        return self._refresh_subject_checkpoint(self.subject.tick(user=text))

    def submit_correction(self, correction: Any) -> TickReceipt:
        return self._refresh_subject_checkpoint(self.subject.tick(correction=correction))

    def express_and_readback(self, text: Any = None) -> TickReceipt:
        # IntegratedSubject requires an input transaction for expression;
        # an empty transport payload keeps this method semantic-free while
        # allowing organs to form their own expression intent.
        return self._refresh_subject_checkpoint(
            self.subject.tick(user="" if text is None else text, expression=True)
        )


# Short alias for callers that use the generic runtime terminology.
ReadingRuntime = SubjectReadingRuntime

__all__ = [
    "CheckpointError", "ReadingResult", "ReadingRuntimeError", "ReadingRuntime",
    "SubjectReadingRuntime",
]
