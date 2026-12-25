"""Strict, continuous character sensing for explicitly selected local files.

This module intentionally stops at observation. It does not tokenize, infer,
retrieve, learn, or generate text. ``source`` and ``role`` let an owning
learning loop put external/book/user input and self-expression readback on the
same event contract and, when desired, the same ``stream_id``.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional, Union


class TextSenseError(ValueError):
    """Base class for fail-closed text sensing errors."""


class TextDecodeError(TextSenseError):
    """The selected file is empty, undecodable, or evidently corrupted."""


class CursorError(TextSenseError):
    """A cursor does not belong to the document or is not internally valid."""


PathLike = Union[str, Path]
_SOURCES = frozenset({"external", "book", "user", "self_expression"})
_INPUT_SOURCES = frozenset({"external", "book", "user"})
_SENTENCE_ENDS = frozenset(".!?。！？")


@dataclass(frozen=True, slots=True)
class Boundary:
    """An inclusive-exclusive character range in the decoded document."""

    start: int
    end: int

    def __post_init__(self) -> None:
        if self.start < 0 or self.end < self.start:
            raise ValueError("invalid boundary")

    def to_dict(self) -> dict[str, int]:
        return {"start": self.start, "end": self.end}


@dataclass(frozen=True, slots=True)
class TextEvent:
    """One immutable character observation, in source order."""

    document_id: str
    content_sha256: str
    stream_id: str
    source: str
    role: str
    sequence: int
    character: str
    char_start: int
    char_end: int
    document_boundary: Boundary
    paragraph_boundary: Boundary
    sentence_boundary: Boundary

    def __post_init__(self) -> None:
        if len(self.character) != 1:
            raise ValueError("a TextEvent must contain exactly one character")
        if self.char_end != self.char_start + 1:
            raise ValueError("character range must span exactly one character")
        if self.sequence < 0 or self.char_start < 0:
            raise ValueError("negative event position")
        if self.char_start != self.sequence:
            raise ValueError("sequence must equal char_start")
        if self.source not in _SOURCES:
            raise ValueError("invalid source")
        if self.source in _INPUT_SOURCES and self.role != "input":
            raise ValueError("input source requires role='input'")
        if self.source == "self_expression" and self.role not in {"self_expression", "readback"}:
            raise ValueError("self_expression source requires a self-expression role")

    @property
    def event_type(self) -> str:
        return "character"

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible representation without custom encoders."""
        return {
            "event_type": self.event_type,
            "document_id": self.document_id,
            "content_sha256": self.content_sha256,
            "stream_id": self.stream_id,
            "source": self.source,
            "role": self.role,
            "sequence": self.sequence,
            "character": self.character,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "document_boundary": self.document_boundary.to_dict(),
            "paragraph_boundary": self.paragraph_boundary.to_dict(),
            "sentence_boundary": self.sentence_boundary.to_dict(),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True)


@dataclass(frozen=True, slots=True)
class TextCursor:
    """Persistent position of the exact next character to emit."""

    document_id: str
    content_sha256: str
    stream_id: str
    source: str
    role: str
    next_sequence: int
    next_char_start: int

    def __post_init__(self) -> None:
        if not all(isinstance(value, str) and value for value in (
            self.document_id, self.content_sha256, self.stream_id, self.source, self.role,
        )):
            raise ValueError("cursor identity fields must be non-empty strings")
        if self.source not in _SOURCES:
            raise ValueError("invalid source")
        if self.source in _INPUT_SOURCES and self.role != "input":
            raise ValueError("input source requires role='input'")
        if self.source == "self_expression" and self.role not in {"self_expression", "readback"}:
            raise ValueError("self_expression source requires a self-expression role")
        if (isinstance(self.next_sequence, bool) or not isinstance(self.next_sequence, int)
                or isinstance(self.next_char_start, bool) or not isinstance(self.next_char_start, int)
                or self.next_sequence < 0 or self.next_char_start < 0):
            raise ValueError("cursor positions must be non-negative integers")

    def to_dict(self) -> dict[str, Any]:
        return {
            "document_id": self.document_id,
            "content_sha256": self.content_sha256,
            "stream_id": self.stream_id,
            "source": self.source,
            "role": self.role,
            "next_sequence": self.next_sequence,
            "next_char_start": self.next_char_start,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True)

    @classmethod
    def from_json(cls, value: str) -> "TextCursor":
        try:
            decoded = json.loads(value)
        except (TypeError, json.JSONDecodeError) as exc:
            raise CursorError("cursor is not valid JSON") from exc
        if not isinstance(decoded, dict):
            raise CursorError("cursor JSON must be an object")
        return cls.from_mapping(decoded)

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "TextCursor":
        required = {
            "document_id", "content_sha256", "stream_id", "source", "role",
            "next_sequence", "next_char_start",
        }
        if set(value) != required:
            raise CursorError("cursor fields are incomplete or unexpected")
        try:
            cursor = cls(**dict(value))
        except (TypeError, ValueError) as exc:
            raise CursorError("cursor fields have invalid types") from exc
        if (not isinstance(cursor.document_id, str)
                or not isinstance(cursor.content_sha256, str)
                or not isinstance(cursor.stream_id, str)
                or not isinstance(cursor.source, str)
                or not isinstance(cursor.role, str)
                or isinstance(cursor.next_sequence, bool)
                or isinstance(cursor.next_char_start, bool)
                or not isinstance(cursor.next_sequence, int)
                or not isinstance(cursor.next_char_start, int)):
            raise CursorError("cursor fields have invalid types")
        if cursor.next_sequence < 0 or cursor.next_char_start < 0:
            raise CursorError("cursor position cannot be negative")
        return cursor


@dataclass(frozen=True, slots=True)
class TextDocument:
    """Decoded document and structural boundaries used by character events."""

    path: str
    text: str
    encoding: str
    document_id: str
    content_sha256: str
    stream_id: str
    source: str
    role: str
    document_boundary: Boundary
    paragraph_boundaries: tuple[Boundary, ...]
    sentence_boundaries: tuple[Boundary, ...]

    def __post_init__(self) -> None:
        if not self.text:
            raise TextDecodeError("empty document")
        if self.document_boundary != Boundary(0, len(self.text)):
            raise ValueError("document boundary does not cover document")

    def iter_events(
        self,
        cursor: Optional[Union[TextCursor, Mapping[str, Any], str]] = None,
        *,
        chunk_size: Optional[int] = None,
    ) -> Iterator[TextEvent] | Iterator[tuple[TextEvent, ...]]:
        """Yield events, or ordered tuples when ``chunk_size`` is supplied."""
        start = self._validate_cursor(cursor)
        if chunk_size is None:
            for index in range(start, len(self.text)):
                yield self._event_at(index)
            return
        if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer")
        for offset in range(start, len(self.text), chunk_size):
            yield tuple(self._event_at(i) for i in range(offset, min(offset + chunk_size, len(self.text))))

    def cursor_at(self, next_sequence: int) -> TextCursor:
        """Create a cursor for the exact next sequence in this document."""
        if isinstance(next_sequence, bool) or not isinstance(next_sequence, int):
            raise CursorError("sequence must be an integer")
        if next_sequence < 0 or next_sequence > len(self.text):
            raise CursorError("sequence is outside this document")
        return TextCursor(
            self.document_id, self.content_sha256, self.stream_id, self.source,
            self.role, next_sequence, next_sequence,
        )

    def cursor_after(self, event: TextEvent) -> TextCursor:
        if not isinstance(event, TextEvent):
            raise CursorError("cursor_after requires a TextEvent")
        self._validate_event(event)
        return self.cursor_at(event.sequence + 1)

    def _validate_cursor(self, cursor: Optional[Union[TextCursor, Mapping[str, Any], str]]) -> int:
        if cursor is None:
            return 0
        if isinstance(cursor, str):
            cursor = TextCursor.from_json(cursor)
        elif isinstance(cursor, Mapping):
            cursor = TextCursor.from_mapping(cursor)
        if not isinstance(cursor, TextCursor):
            raise CursorError("unsupported cursor")
        if (cursor.document_id != self.document_id
                or cursor.content_sha256 != self.content_sha256
                or cursor.stream_id != self.stream_id
                or cursor.source != self.source
                or cursor.role != self.role):
            raise CursorError("cursor does not belong to this document stream")
        if cursor.next_sequence > len(self.text) or cursor.next_char_start != cursor.next_sequence:
            raise CursorError("cursor position is not an exact character boundary")
        return cursor.next_sequence

    def _event_at(self, index: int) -> TextEvent:
        paragraph = next(b for b in self.paragraph_boundaries if b.start <= index < b.end)
        sentence = next(b for b in self.sentence_boundaries if b.start <= index < b.end)
        return TextEvent(
            self.document_id, self.content_sha256, self.stream_id, self.source, self.role,
            index, self.text[index], index, index + 1, self.document_boundary, paragraph, sentence,
        )

    def _validate_event(self, event: TextEvent) -> None:
        if (event.document_id != self.document_id or event.content_sha256 != self.content_sha256
                or event.stream_id != self.stream_id or event.source != self.source
                or event.role != self.role or event.sequence >= len(self.text)
                or event.char_start != event.sequence or event.character != self.text[event.sequence]):
            raise CursorError("event does not belong to this document stream")


def _validate_metadata(source: str, role: Optional[str]) -> tuple[str, str]:
    if source not in _SOURCES:
        raise ValueError("source must be external, book, user, or self_expression")
    resolved_role = role or ("self_expression" if source == "self_expression" else "input")
    if source in _INPUT_SOURCES and resolved_role != "input":
        raise ValueError("external, book, and user sources require role='input'")
    if source == "self_expression" and resolved_role not in {"self_expression", "readback"}:
        raise ValueError("self_expression source requires a self-expression role")
    return source, resolved_role


def _looks_mojibake(text: str) -> bool:
    if "\ufffd" in text or "\ufeff" in text:
        return True
    # These are multi-character signatures of common UTF-8/GBK mis-decoding;
    # ordinary Chinese characters must remain valid input.
    return bool(re.search(
        r"(?:Ã.|Â.|â(?:€¦|€”|€“)|ðŸ.|æ–‡|锟斤拷|烫烫烫|鈥.)"
        r"|(?:浣犲|鍙嶅|鐨勩|鏄|绛夊|锛屻)",
        text,
    ))


def _decode_strict(raw: bytes) -> tuple[str, str]:
    if not raw:
        raise TextDecodeError("empty file")
    if raw.startswith(b"\xef\xbb\xbf"):
        try:
            text = raw[3:].decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise TextDecodeError("invalid UTF-8 BOM document") from exc
        encoding = "utf-8-sig"
    else:
        try:
            text = raw.decode("utf-8", errors="strict")
            encoding = "utf-8"
        except UnicodeDecodeError:
            try:
                text = raw.decode("gb18030", errors="strict")
                encoding = "gb18030"
            except UnicodeDecodeError as exc:
                raise TextDecodeError("file is neither valid UTF-8 nor GB18030") from exc
    if not text or _looks_mojibake(text):
        raise TextDecodeError("empty or evidently corrupted text")
    if any((ord(ch) < 32 and ch not in "\t\n\r") or ord(ch) == 127 or 0x80 <= ord(ch) <= 0x9F for ch in text):
        raise TextDecodeError("abnormal control character in text")
    return text, encoding


def _paragraphs(text: str) -> tuple[Boundary, ...]:
    result = []
    start = 0
    for index, char in enumerate(text):
        if char == "\n":
            result.append(Boundary(start, index + 1))
            start = index + 1
    if start < len(text):
        result.append(Boundary(start, len(text)))
    return tuple(result)


def _sentences(text: str) -> tuple[Boundary, ...]:
    result = []
    start = 0
    for index, char in enumerate(text):
        if char in _SENTENCE_ENDS or char == "\n":
            result.append(Boundary(start, index + 1))
            start = index + 1
    if start < len(text):
        result.append(Boundary(start, len(text)))
    return tuple(result)


def read_document(
    path: PathLike,
    *,
    source: str = "external",
    role: Optional[str] = None,
    stream_id: Optional[str] = None,
) -> TextDocument:
    """Read exactly one explicitly selected local file with strict decoding."""
    source, role = _validate_metadata(source, role)
    selected = Path(path)
    if not selected.exists() or not selected.is_file():
        raise TextDecodeError("path must name an existing regular file")
    try:
        raw = selected.read_bytes()
    except OSError as exc:
        raise TextDecodeError("cannot read selected file") from exc
    text, encoding = _decode_strict(raw)
    canonical = text.encode("utf-8")
    content_sha256 = hashlib.sha256(canonical).hexdigest()
    resolved_path = str(selected.resolve())
    document_id = hashlib.sha256(
        b"text-sense-document-v1\0" + resolved_path.encode("utf-8") + b"\0" + canonical
    ).hexdigest()
    resolved_stream = stream_id or document_id
    if not isinstance(resolved_stream, str) or not resolved_stream:
        raise ValueError("stream_id must be a non-empty string")
    return TextDocument(
        resolved_path, text, encoding, document_id, content_sha256, resolved_stream, source, role,
        Boundary(0, len(text)), _paragraphs(text), _sentences(text),
    )


def serialize_cursor(cursor: TextCursor) -> str:
    if not isinstance(cursor, TextCursor):
        raise CursorError("serialize_cursor requires a TextCursor")
    return cursor.to_json()


def deserialize_cursor(value: str) -> TextCursor:
    return TextCursor.from_json(value)


__all__ = [
    "Boundary", "CursorError", "TextCursor", "TextDecodeError", "TextDocument",
    "TextEvent", "TextSenseError", "deserialize_cursor", "read_document", "serialize_cursor",
]
