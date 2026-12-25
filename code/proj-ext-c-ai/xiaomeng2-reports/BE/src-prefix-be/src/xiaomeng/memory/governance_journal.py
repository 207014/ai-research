"""Independent candidate offline journal for governance-state transitions.

CANDIDATE / INFRASTRUCTURE_ONLY.  This module is offline-only, not production
end-to-end validated, not evidence of digital life, consciousness, or 通用智能, and
not a fact source.  It deliberately does not read, import, or write a P1 WAL.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import struct
import threading
import zlib
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Callable, Mapping, Optional

CANDIDATE = True
INFRASTRUCTURE_ONLY = True
OFFLINE = True
OFFLINE_ONLY = True
NOT_PRODUCTION_E2E = True
PRODUCTION_E2E_VALIDATED = False
NOT_DIGITAL_LIFE_CONSCIOUSNESS_通用智能_EVIDENCE = True
DIGITAL_LIFE_EVIDENCE = False
CONSCIOUSNESS_EVIDENCE = False
通用智能_EVIDENCE = False
NOT_FACT_SOURCE = True
FACT_SOURCE = False

GOVERNANCE_JOURNAL_MAGIC = b"DNGOVJ01"
GOVERNANCE_JOURNAL_SCHEMA = "dn-memory-governance-journal-v1"
GOVERNANCE_JOURNAL_PROTOCOL = "dn-memory-governance-state-v1"
GOVERNANCE_JOURNAL_PRODUCER = "dn-memory-governance"

# Short aliases are useful to callers while retaining one independent source of
# truth for the protocol identifiers.
JOURNAL_SCHEMA = GOVERNANCE_JOURNAL_SCHEMA
JOURNAL_PROTOCOL = GOVERNANCE_JOURNAL_PROTOCOL
JOURNAL_PRODUCER = GOVERNANCE_JOURNAL_PRODUCER

__all__ = (
    "CANDIDATE",
    "INFRASTRUCTURE_ONLY",
    "OFFLINE",
    "OFFLINE_ONLY",
    "NOT_PRODUCTION_E2E",
    "PRODUCTION_E2E_VALIDATED",
    "NOT_DIGITAL_LIFE_CONSCIOUSNESS_通用智能_EVIDENCE",
    "DIGITAL_LIFE_EVIDENCE",
    "CONSCIOUSNESS_EVIDENCE",
    "通用智能_EVIDENCE",
    "NOT_FACT_SOURCE",
    "FACT_SOURCE",
    "GOVERNANCE_JOURNAL_MAGIC",
    "GOVERNANCE_JOURNAL_SCHEMA",
    "GOVERNANCE_JOURNAL_PROTOCOL",
    "GOVERNANCE_JOURNAL_PRODUCER",
    "JOURNAL_SCHEMA",
    "JOURNAL_PROTOCOL",
    "JOURNAL_PRODUCER",
    "GovernanceJournalError",
    "GovernanceJournalIOError",
    "GovernanceJournalLockError",
    "JournalRecord",
    "JournalReceipt",
    "GovernanceStateJournal",
)

_FRAME_MAGIC = GOVERNANCE_JOURNAL_MAGIC
_FRAME_HEADER = struct.Struct(">8sQ")
_FRAME_TRAILER = struct.Struct(">I32s")
_FRAME_OVERHEAD = _FRAME_HEADER.size + _FRAME_TRAILER.size
_MAX_BODY_BYTES = 64 * 1024 * 1024
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_BANNED_KEYS = frozenset(
    {
        "action",
        "observation",
        "outcome",
        "delta",
        "record",
        "records",
        "full_record",
        "complete_record",
        "journal_record",
    }
)
_REQUIRED_EVENT_FIELDS = frozenset(
    {
        "schema",
        "protocol",
        "producer",
        "store_id",
        "ledger_id",
        "journal_sequence",
        "previous_event_sha256",
        "operation_id",
        "revision_before",
        "revision_after",
        "source_ledger_sequence",
        "source_ledger_head",
        "source_ledger_tail_sha256",
        "operations",
        "post_state_sha256",
        "event_sha256",
    }
)
_ALLOWED_EVENT_FIELDS = _REQUIRED_EVENT_FIELDS | {"event_type"}


class GovernanceJournalError(Exception):
    """The journal or an event violates the independent journal protocol."""


class GovernanceJournalIOError(GovernanceJournalError):
    """A journal file operation, flush, or durability step failed."""


class GovernanceJournalLockError(GovernanceJournalIOError):
    """A path-scoped inter-process journal lock could not be used."""


class _TornTailError(GovernanceJournalError):
    """Only an incomplete final frame was found."""

    def __init__(self, offset: int, message: str) -> None:
        super().__init__(message)
        self.offset = offset


class _CorruptionError(GovernanceJournalError):
    """A complete frame or the chain contains invalid data."""


def _strict_text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise GovernanceJournalError(f"{name} must be a non-empty string")
    return value


def _strict_int(value: Any, name: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise GovernanceJournalError(f"{name} must be an integer >= {minimum}")
    return value


def _strict_sha(value: Any, name: str, *, allow_none: bool = False) -> Optional[str]:
    if value is None and allow_none:
        return None
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise GovernanceJournalError(f"{name} must be a lowercase SHA-256 hex string")
    return value


def _strict_json_value(value: Any, *, path: str) -> Any:
    """Copy only finite, ordinary JSON values and inspect nested map keys."""
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise GovernanceJournalError(f"{path} must contain finite JSON numbers")
        return value
    if type(value) is list:
        return [_strict_json_value(item, path=f"{path}[]") for item in value]
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise GovernanceJournalError(f"{path} mapping keys must be strings")
            if key.lower() in _BANNED_KEYS:
                raise GovernanceJournalError(f"{path} contains sensitive field {key!r}")
            result[key] = _strict_json_value(item, path=f"{path}.{key}")
        return result
    raise GovernanceJournalError(f"{path} is not strict canonical JSON data")


def _canonical_json(value: Any) -> bytes:
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError, UnicodeError) as exc:
        raise GovernanceJournalError("value is not canonical JSON serializable") from exc


def _canonical_digest(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value)).hexdigest()


def _freeze_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze_json(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze_json(item) for item in value)
    return value


def _validate_event(
    event: Mapping[str, Any],
    *,
    store_id: str,
    ledger_id: str,
    expected_sequence: Optional[int] = None,
    expected_previous: Optional[str] = None,
    first_event: bool = False,
) -> dict[str, Any]:
    if not isinstance(event, Mapping):
        raise GovernanceJournalError("event must be a mapping")
    if any(not isinstance(key, str) for key in event):
        raise GovernanceJournalError("event keys must be strings")
    keys = set(event)
    missing = _REQUIRED_EVENT_FIELDS - keys
    unknown = keys - _ALLOWED_EVENT_FIELDS
    if missing:
        raise GovernanceJournalError(f"event fields are missing: {sorted(missing)}")
    if unknown:
        raise GovernanceJournalError(f"event fields are invalid: {sorted(unknown)}")

    normalized: dict[str, Any] = {}
    normalized["schema"] = _strict_text(event["schema"], "event schema")
    normalized["protocol"] = _strict_text(event["protocol"], "event protocol")
    normalized["producer"] = _strict_text(event["producer"], "event producer")
    if normalized["schema"] != GOVERNANCE_JOURNAL_SCHEMA:
        raise GovernanceJournalError("event schema is invalid")
    if normalized["protocol"] != GOVERNANCE_JOURNAL_PROTOCOL:
        raise GovernanceJournalError("event protocol is invalid")
    if normalized["producer"] != GOVERNANCE_JOURNAL_PRODUCER:
        raise GovernanceJournalError("event producer is invalid")

    normalized["store_id"] = _strict_text(event["store_id"], "event store_id")
    normalized["ledger_id"] = _strict_text(event["ledger_id"], "event ledger_id")
    if normalized["store_id"] != store_id:
        raise GovernanceJournalError("event store_id does not match journal identity")
    if normalized["ledger_id"] != ledger_id:
        raise GovernanceJournalError("event ledger_id does not match journal identity")

    sequence = _strict_int(event["journal_sequence"], "event journal_sequence", 1)
    previous = _strict_sha(
        event["previous_event_sha256"],
        "event previous_event_sha256",
        allow_none=True,
    )
    operation_id = _strict_text(event["operation_id"], "event operation_id")
    revision_before = _strict_int(event["revision_before"], "event revision_before")
    revision_after = _strict_int(event["revision_after"], "event revision_after")
    source_sequence = _strict_int(
        event["source_ledger_sequence"], "event source_ledger_sequence"
    )
    source_head = _strict_int(event["source_ledger_head"], "event source_ledger_head")
    source_tail = _strict_sha(
        event["source_ledger_tail_sha256"], "event source_ledger_tail_sha256"
    )
    post_state = _strict_sha(event["post_state_sha256"], "event post_state_sha256")

    if "event_type" in event:
        event_type = _strict_text(event["event_type"], "event event_type")
        normalized["event_type"] = event_type
    else:
        event_type = None

    operations = _strict_json_value(event["operations"], path="event.operations")
    if type(operations) is not list:
        raise GovernanceJournalError("event operations must be a canonical JSON list")

    if expected_sequence is not None and sequence != expected_sequence:
        raise GovernanceJournalError("event journal_sequence is not contiguous")
    if expected_previous is not None and previous != expected_previous:
        raise GovernanceJournalError("event previous_event_sha256 does not link to journal tail")
    if expected_previous is None and sequence == 1 and previous is not None:
        raise GovernanceJournalError("first journal event must have no previous hash")
    if sequence != 1 and previous is None:
        raise GovernanceJournalError("non-first journal event must link to a previous hash")

    is_genesis = (
        first_event
        and sequence == 1
        and event_type == "genesis"
        and revision_before == 0
        and revision_after == 0
    )
    if is_genesis:
        pass
    elif revision_after != revision_before + 1:
        raise GovernanceJournalError(
            "event revision_after must equal revision_before + 1, except genesis 0 -> 0"
        )

    normalized["journal_sequence"] = sequence
    normalized["previous_event_sha256"] = previous
    normalized["operation_id"] = operation_id
    normalized["revision_before"] = revision_before
    normalized["revision_after"] = revision_after
    normalized["source_ledger_sequence"] = source_sequence
    normalized["source_ledger_head"] = source_head
    normalized["source_ledger_tail_sha256"] = source_tail
    normalized["operations"] = operations
    normalized["post_state_sha256"] = post_state

    event_sha = _strict_sha(event["event_sha256"], "event event_sha256")
    unsigned = dict(normalized)
    unsigned.pop("event_sha256", None)
    if _canonical_digest(unsigned) != event_sha:
        raise GovernanceJournalError("event event_sha256 does not match canonical unsigned event")
    normalized["event_sha256"] = event_sha
    return normalized


@dataclass(frozen=True)
class JournalRecord:
    """One validated event and its byte offsets in the journal."""

    event: Mapping[str, Any]
    offset_start: int
    offset_end: int

    def __post_init__(self) -> None:
        if not isinstance(self.event, Mapping):
            raise GovernanceJournalError("record event must be a mapping")
        start = _strict_int(self.offset_start, "record offset_start")
        end = _strict_int(self.offset_end, "record offset_end")
        if end <= start:
            raise GovernanceJournalError("record offsets are invalid")
        object.__setattr__(self, "event", _freeze_json(dict(self.event)))


@dataclass(frozen=True)
class JournalReceipt:
    """Durable receipt for one event; event_id is the operation_id commitment."""

    sequence: int
    event_id: str
    event_sha256: str
    offset_start: int
    offset_end: int
    bytes_written: int
    durable: bool = True

    def __post_init__(self) -> None:
        _strict_int(self.sequence, "receipt sequence", 1)
        _strict_text(self.event_id, "receipt event_id")
        _strict_sha(self.event_sha256, "receipt event_sha256")
        start = _strict_int(self.offset_start, "receipt offset_start")
        end = _strict_int(self.offset_end, "receipt offset_end")
        written = _strict_int(self.bytes_written, "receipt bytes_written", 1)
        if end <= start or end - start != written:
            raise GovernanceJournalError("receipt offsets are invalid")
        if self.durable is not True:
            raise GovernanceJournalError("receipt durable must be true")


class _JournalPathLock:
    """Independent non-blocking Windows/Linux lock for one journal path."""

    def __init__(self, path: str) -> None:
        self.path = path
        self._handle: Optional[Any] = None
        self._depth = 0
        self._mutex = threading.RLock()

    def acquire(self) -> None:
        with self._mutex:
            if self._depth:
                self._depth += 1
                return
            handle: Optional[Any] = None
            try:
                parent = os.path.dirname(os.path.abspath(self.path))
                os.makedirs(parent, exist_ok=True)
                handle = open(self.path, "a+b")
                handle.seek(0)
                if os.fstat(handle.fileno()).st_size == 0:
                    handle.write(b"\0")
                    handle.flush()
                    os.fsync(handle.fileno())
                handle.seek(0)
                if os.name == "nt":
                    import msvcrt

                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except (OSError, ValueError) as exc:
                if handle is not None:
                    try:
                        handle.close()
                    except (OSError, ValueError):
                        pass
                raise GovernanceJournalLockError(
                    f"cannot acquire governance journal lock: {self.path}"
                ) from exc
            self._handle = handle
            self._depth = 1

    def release(self) -> None:
        with self._mutex:
            if self._depth == 0:
                return
            self._depth -= 1
            if self._depth:
                return
            handle = self._handle
            self._handle = None
            if handle is None:
                return
            error: Optional[BaseException] = None
            try:
                handle.seek(0)
                if os.name == "nt":
                    import msvcrt

                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            except (OSError, ValueError) as exc:
                error = GovernanceJournalLockError(
                    f"cannot release governance journal lock: {self.path}"
                )
                error.__cause__ = exc
            finally:
                try:
                    handle.close()
                except (OSError, ValueError) as exc:
                    if error is None:
                        error = GovernanceJournalLockError(
                            f"cannot close governance journal lock: {self.path}"
                        )
                        error.__cause__ = exc
            if error is not None:
                raise error


class GovernanceStateJournal:
    """Strict append-only journal for independently supplied governance events."""

    def __init__(
        self,
        path: os.PathLike[str] | str,
        *,
        store_id: str,
        ledger_id: str,
        create: bool = True,
        max_bytes: int = 4 * 1024 * 1024,
        failure_injector: Optional[Callable[[str], None]] = None,
        lock_path: Optional[os.PathLike[str] | str] = None,
    ) -> None:
        try:
            self.path = os.fspath(path)
        except TypeError as exc:
            raise GovernanceJournalIOError("path must be path-like") from exc
        if not isinstance(self.path, str):
            raise GovernanceJournalIOError("path must resolve to a text path")
        self.store_id = _strict_text(store_id, "store_id")
        self.ledger_id = _strict_text(ledger_id, "ledger_id")
        if type(max_bytes) is not int or max_bytes < 0:
            raise GovernanceJournalError("max_bytes must be an integer >= 0")
        self.max_bytes = max_bytes
        if failure_injector is not None and not callable(failure_injector):
            raise GovernanceJournalError("failure_injector must be callable")
        self._failure_injector = failure_injector
        self._mutex = threading.RLock()
        self._closed = False
        self._needs_reopen = False
        self._last_torn_tail_offset: Optional[int] = None
        self._handle: Optional[Any] = None
        try:
            lock_name = os.fspath(lock_path) if lock_path is not None else f"{self.path}.lock"
        except TypeError as exc:
            raise GovernanceJournalIOError("lock_path must be path-like") from exc
        if not isinstance(lock_name, str):
            raise GovernanceJournalIOError("lock_path must resolve to a text path")
        self._lock = _JournalPathLock(lock_name)

        if not os.path.exists(self.path):
            if not create:
                raise GovernanceJournalIOError(f"journal file does not exist: {self.path}")
            parent = os.path.dirname(os.path.abspath(self.path))
            try:
                os.makedirs(parent, exist_ok=True)
                with open(self.path, "xb"):
                    pass
            except FileExistsError:
                pass
            except OSError as exc:
                raise GovernanceJournalIOError(f"cannot create journal file: {self.path}") from exc

        try:
            self._lock.acquire()
            # Opening never truncates a torn final frame.  It may retain a
            # prefix in memory so the caller can explicitly recover it.
            records = self._scan_file(allow_torn_tail=True)
            try:
                handle = open(self.path, "a+b", buffering=0)
                handle.seek(0, os.SEEK_END)
            except OSError as exc:
                raise GovernanceJournalIOError(
                    f"cannot open governance journal: {self.path}") from exc
            self._handle = handle
            self._records = tuple(records)
            self._needs_reopen = self._last_torn_tail_offset is not None
        except Exception:
            try:
                self._lock.release()
            except BaseException:
                pass
            raise

    def _inject(self, stage: str) -> None:
        injector = self._failure_injector
        if injector is not None:
            injector(stage)

    def _ensure_open(self) -> Any:
        if self._closed or self._handle is None:
            raise GovernanceJournalIOError("journal is closed")
        return self._handle

    def _ensure_appendable(self) -> Any:
        handle = self._ensure_open()
        if self._needs_reopen:
            raise GovernanceJournalIOError(
                "journal append state is uncertain; scan or reopen before writing"
            )
        return handle

    def _scan_file(self, *, allow_torn_tail: bool = False) -> tuple[JournalRecord, ...]:
        try:
            with open(self.path, "rb") as stream:
                data = stream.read()
        except OSError as exc:
            raise GovernanceJournalIOError(f"cannot scan journal: {self.path}") from exc
        if len(data) > self.max_bytes:
            raise GovernanceJournalError("journal exceeds max_bytes")

        records: list[JournalRecord] = []
        offset = 0
        expected_sequence = 1
        previous: Optional[str] = None
        data_length = len(data)
        self._last_torn_tail_offset = None
        while offset < data_length:
            remaining = data_length - offset
            if remaining < _FRAME_HEADER.size:
                if allow_torn_tail:
                    self._last_torn_tail_offset = offset
                    return tuple(records)
                raise _TornTailError(offset, "journal has a truncated final frame header")
            magic, body_length = _FRAME_HEADER.unpack_from(data, offset)
            if magic != _FRAME_MAGIC:
                raise _CorruptionError("journal frame magic is invalid")
            if body_length <= 0 or body_length > _MAX_BODY_BYTES:
                raise _CorruptionError("journal frame body length is invalid")
            frame_end = offset + _FRAME_HEADER.size + body_length + _FRAME_TRAILER.size
            if frame_end > data_length:
                if allow_torn_tail:
                    self._last_torn_tail_offset = offset
                    return tuple(records)
                raise _TornTailError(offset, "journal has a truncated final frame")
            body_start = offset + _FRAME_HEADER.size
            body_end = body_start + body_length
            body = data[body_start:body_end]
            trailer = data[body_end:frame_end]
            crc, body_sha = _FRAME_TRAILER.unpack(trailer)
            if zlib.crc32(body) & 0xFFFFFFFF != crc:
                raise _CorruptionError("journal frame CRC is invalid")
            if hashlib.sha256(body).digest() != body_sha:
                raise _CorruptionError("journal frame SHA-256 is invalid")
            try:
                decoded = json.loads(body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise _CorruptionError("journal event JSON is invalid") from exc
            if not isinstance(decoded, Mapping):
                raise _CorruptionError("journal event must be a mapping")
            try:
                normalized = _validate_event(
                    decoded,
                    store_id=self.store_id,
                    ledger_id=self.ledger_id,
                    expected_sequence=expected_sequence,
                    expected_previous=previous,
                    first_event=not records,
                )
                canonical_body = _canonical_json(normalized)
            except GovernanceJournalError as exc:
                raise _CorruptionError(str(exc)) from exc
            if canonical_body != body:
                raise _CorruptionError("journal body is not canonical JSON")
            records.append(JournalRecord(normalized, offset, frame_end))
            previous = normalized["event_sha256"]
            expected_sequence += 1
            offset = frame_end
        return tuple(records)

    def scan(self) -> tuple[JournalRecord, ...]:
        with self._mutex:
            self._ensure_open()
            try:
                records = self._scan_file()
            except BaseException:
                self._needs_reopen = True
                raise
            self._records = records
            self._needs_reopen = False
            return tuple(records)

    def append(self, event: Mapping[str, Any]) -> JournalReceipt:
        with self._mutex:
            handle = self._ensure_appendable()
            try:
                disk_records = self._scan_file()
            except BaseException:
                self._needs_reopen = True
                raise
            if disk_records != self._records:
                self._needs_reopen = True
                raise GovernanceJournalIOError(
                    "journal contents changed outside this journal instance")
            expected_sequence = self._records[-1].event["journal_sequence"] + 1 if self._records else 1
            expected_previous = self._records[-1].event["event_sha256"] if self._records else None
            normalized = _validate_event(
                event,
                store_id=self.store_id,
                ledger_id=self.ledger_id,
                expected_sequence=expected_sequence,
                expected_previous=expected_previous,
                first_event=not self._records,
            )
            body = _canonical_json(normalized)
            if len(body) > _MAX_BODY_BYTES:
                raise GovernanceJournalError("journal event body is too large")
            trailer = _FRAME_TRAILER.pack(
                zlib.crc32(body) & 0xFFFFFFFF,
                hashlib.sha256(body).digest(),
            )
            frame = _FRAME_HEADER.pack(_FRAME_MAGIC, len(body)) + body + trailer
            try:
                actual_size = os.fstat(handle.fileno()).st_size
            except OSError as exc:
                self._needs_reopen = True
                raise GovernanceJournalIOError("cannot stat journal before append") from exc
            expected_size = self._records[-1].offset_end if self._records else 0
            if actual_size != expected_size:
                self._needs_reopen = True
                raise GovernanceJournalIOError("journal file changed outside this journal instance")
            if actual_size + len(frame) > self.max_bytes:
                raise GovernanceJournalError("journal append exceeds max_bytes")
            offset_start = actual_size
            try:
                self._inject("before_frame_write")
                written = handle.write(frame)
                if written != len(frame):
                    raise GovernanceJournalIOError("journal frame write was incomplete")
                self._inject("after_frame_write_before_flush")
                handle.flush()
                self._inject("after_flush_before_fsync")
                os.fsync(handle.fileno())
                self._inject("after_fsync_before_return")
                self._inject("before_state_commit")
            except GovernanceJournalIOError:
                self._needs_reopen = True
                raise
            except OSError as exc:
                self._needs_reopen = True
                raise GovernanceJournalIOError("journal append, flush, or fsync failed") from exc
            except BaseException:
                self._needs_reopen = True
                raise

            offset_end = offset_start + len(frame)
            record = JournalRecord(normalized, offset_start, offset_end)
            self._records = (*self._records, record)
            return JournalReceipt(
                sequence=normalized["journal_sequence"],
                event_id=normalized["operation_id"],
                event_sha256=normalized["event_sha256"],
                offset_start=offset_start,
                offset_end=offset_end,
                bytes_written=len(frame),
                durable=True,
            )

    def recover_torn_tail(self) -> tuple[JournalRecord, ...]:
        """Explicitly remove only an incomplete final frame, never corruption."""
        with self._mutex:
            handle = self._ensure_open()
            try:
                records = self._scan_file()
            except _TornTailError as exc:
                try:
                    handle.seek(exc.offset)
                    handle.truncate()
                    handle.flush()
                    os.fsync(handle.fileno())
                    handle.seek(0, os.SEEK_END)
                except OSError as io_exc:
                    self._needs_reopen = True
                    raise GovernanceJournalIOError("cannot recover journal torn tail") from io_exc
                records = self._scan_file()
            self._records = records
            self._needs_reopen = False
            return tuple(records)

    @property
    def last_sequence(self) -> int:
        with self._mutex:
            self._ensure_open()
            return self._records[-1].event["journal_sequence"] if self._records else 0

    @property
    def last_event_sha256(self) -> Optional[str]:
        with self._mutex:
            self._ensure_open()
            return self._records[-1].event["event_sha256"] if self._records else None

    @property
    def size_bytes(self) -> int:
        with self._mutex:
            handle = self._ensure_open()
            try:
                return os.fstat(handle.fileno()).st_size
            except OSError as exc:
                raise GovernanceJournalIOError("cannot stat journal") from exc

    @property
    def needs_reopen(self) -> bool:
        with self._mutex:
            return self._needs_reopen

    @property
    def closed(self) -> bool:
        with self._mutex:
            return self._closed

    def close(self) -> None:
        with self._mutex:
            if self._closed:
                return
            handle = self._handle
            self._handle = None
            self._closed = True
            error: Optional[BaseException] = None
            if handle is not None:
                try:
                    handle.flush()
                    os.fsync(handle.fileno())
                except OSError as exc:
                    error = GovernanceJournalIOError("journal close fsync failed")
                    error.__cause__ = exc
                finally:
                    try:
                        handle.close()
                    except (OSError, ValueError) as exc:
                        if error is None:
                            error = GovernanceJournalIOError("journal close failed")
                            error.__cause__ = exc
            try:
                self._lock.release()
            except BaseException as exc:
                if error is None:
                    error = exc
            if error is not None:
                raise error

    def __enter__(self) -> "GovernanceStateJournal":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
