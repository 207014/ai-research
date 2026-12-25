"""Durable storage primitives for the P1 ledger v7 boundary.

This module deliberately does not implement lifecycle state transitions,
command idempotency, checkpoint rotation, or external cryptographic signing.
It provides strict framed append/scan, a path-scoped inter-process lock, and a
separately placed monotonic trust-anchor record for the next ledger layer.
"""

from __future__ import annotations

import ctypes
import errno
import hashlib
import json
import os
import struct
import sys
import tempfile
import threading
import time
import zlib
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Iterator, Mapping, Optional

WAL_SCHEMA_VERSION = "p1-ledger-wal-v1"
DEFAULT_LEDGER_SCHEMA_VERSION = "p1-ledger-v7"
_FRAME_MAGIC = b"P1WAL001"
_FRAME_HEADER = struct.Struct(">8sQ")
_FRAME_TRAILER = struct.Struct(">I32s")
_MAX_FRAME_BYTES = 16 * 1024 * 1024
_SHA256_HEX_LENGTH = 64


class WALValidationError(ValueError):
    """The WAL or an event violates its durable schema or chain."""


class WALIOError(OSError):
    """A WAL file operation or flush failed."""


class WALLockError(OSError):
    """A path-scoped inter-process lock could not be acquired or released."""


class TrustAnchorError(ValueError):
    """A trust-anchor record is malformed or violates monotonicity."""


# 信任锚原子替换的**有界**共享冲突缓解（与 subject_state / p1_ledger 检查点同一
# 契约，但本模块自包含，不反向 import 上层，避免任何 core/runtime 循环依赖）。
# Windows 上 `os.replace`（MoveFileEx）只要目标此刻被句柄以「不含
# FILE_SHARE_DELETE」方式打开，就返回 ERROR_ACCESS_DENIED(5) 或
# ERROR_SHARING_VIOLATION(32)。实测这类失败是瞬时的，因此只对这两个 Windows
# 错误做**有界**重试并如实计数；其它 errno / 非 Windows 错误立即抛出。这只是
# 缓解：耗尽即原样抛出，旧锚字节保持完整、单调性不前进（update 不更新内存锚）。
ANCHOR_REPLACE_SCHEMA = "p1-ledger-anchor-replace-v1"
ERROR_ACCESS_DENIED = 5
ERROR_SHARING_VIOLATION = 32
REPLACE_MAX_ATTEMPTS = 4
REPLACE_RETRY_BASE_SECONDS = 0.01
# 唯一可被测试替换的替换入口；生产语义与 `os.replace` 完全一致。
_os_replace = os.replace


@dataclass
class _ReplaceStats:
    """锚原子替换的尝试/重试/失败账目（可审计，绝不静默）。"""

    max_attempts: int = REPLACE_MAX_ATTEMPTS
    attempts: int = 0
    retries: int = 0
    failures: int = 0
    last_error: Optional[str] = None
    last_path: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": ANCHOR_REPLACE_SCHEMA,
            "max_attempts": int(self.max_attempts),
            "attempts": int(self.attempts),
            "retries": int(self.retries),
            "failures": int(self.failures),
            "last_error": self.last_error,
            "last_path": self.last_path,
        }


def _is_transient_replace_error(exc: BaseException) -> bool:
    """仅 Windows 的 5/32 视为**可重试的瞬时**共享冲突。

    非 Windows 上 ``winerror`` 不存在（返回 None），因此任何 errno 都直接抛出，
    绝不猜测、绝不把权限/路径错误当成瞬时抖动。
    """
    if not isinstance(exc, OSError):
        return False
    return getattr(exc, "winerror", None) in (ERROR_ACCESS_DENIED,
                                              ERROR_SHARING_VIOLATION)


def _replace_with_bounded_retry(src: str, dst: str,
                                stats: "_ReplaceStats | None") -> None:
    """`os.replace` 的**有界**重试：只缓解 5/32，耗尽后原样抛出。

    失败闭合语义不变：耗尽时 ``dst`` 未被触碰（旧锚字节完整），异常向上传播，
    ``TrustAnchorStore.update`` 照旧置 ``_closed`` 并要求重新打开/恢复。
    """
    delay = REPLACE_RETRY_BASE_SECONDS
    for attempt in range(1, REPLACE_MAX_ATTEMPTS + 1):
        if stats is not None:
            stats.attempts += 1
        try:
            _os_replace(src, dst)
            return
        except OSError as exc:
            if stats is not None:
                stats.last_path = str(dst)
                stats.last_error = f"{type(exc).__name__}: {exc}"
            transient = _is_transient_replace_error(exc)
            if not transient or attempt >= REPLACE_MAX_ATTEMPTS:
                if stats is not None:
                    stats.failures += 1
                raise
            if stats is not None:
                stats.retries += 1
            time.sleep(delay)
            delay *= 2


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
        raise WALValidationError("value is not canonical JSON serializable") from exc


def canonical_digest(value: Any) -> str:
    """Return the P1 canonical SHA-256 digest used by event commitments."""
    return hashlib.sha256(_canonical_json(value)).hexdigest()


def _strict_text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise WALValidationError(f"{name} must be a non-empty string")
    return value


def _strict_sha(value: Any, name: str, *, allow_none: bool = False) -> Optional[str]:
    if value is None and allow_none:
        return None
    if not isinstance(value, str) or len(value) != _SHA256_HEX_LENGTH:
        raise WALValidationError(f"{name} must be a SHA-256 hex string")
    try:
        int(value, 16)
    except ValueError as exc:
        raise WALValidationError(f"{name} must be a SHA-256 hex string") from exc
    return value


def _strict_sequence(value: Any, name: str, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise WALValidationError(f"{name} must be an integer >= {minimum}")
    return value


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({str(k): _freeze(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(v) for v in value)
    if isinstance(value, tuple):
        return tuple(_freeze(v) for v in value)
    return value


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def _strict_event(event: Mapping[str, Any], *, ledger_id: str,
                  schema_version: str, expected_sequence: Optional[int] = None,
                  expected_previous: Optional[str] = None) -> dict[str, Any]:
    if not isinstance(event, Mapping):
        raise WALValidationError("event must be a mapping")
    value = _plain(event)
    required = {
        "schema", "protocol", "producer", "ledger_id", "event_id",
        "command_id", "operation_id", "ledger_sequence",
        "previous_event_sha256", "event_sha256",
    }
    missing = required - set(value)
    if missing:
        raise WALValidationError(f"event fields are missing: {sorted(missing)}")
    allowed = required | {"event_type", "clock_epoch", "payload", "payload_sha256"}
    if set(value) - allowed:
        raise WALValidationError("event fields are invalid")
    if value["schema"] != schema_version or value["protocol"] != schema_version:
        raise WALValidationError("event schema version is invalid")
    if not isinstance(value["producer"], str) or not value["producer"]:
        raise WALValidationError("event producer is invalid")
    if value["ledger_id"] != ledger_id:
        raise WALValidationError("event ledger_id is invalid")
    for name in ("event_id", "command_id", "operation_id"):
        _strict_text(value[name], f"event {name}")
    sequence = _strict_sequence(value["ledger_sequence"], "event ledger_sequence", minimum=1)
    previous = _strict_sha(value["previous_event_sha256"], "event previous_event_sha256", allow_none=True)
    event_sha = _strict_sha(value["event_sha256"], "event event_sha256", allow_none=False)
    if expected_sequence is not None and sequence != expected_sequence:
        raise WALValidationError("event ledger_sequence is not contiguous")
    if expected_sequence == 1 and previous is not None:
        raise WALValidationError("first WAL event must have no previous hash")
    if expected_previous is not None and previous != expected_previous:
        raise WALValidationError("event previous_event_sha256 does not link to the WAL tail")
    payload = value.get("payload")
    if "payload_sha256" in value:
        _strict_sha(value["payload_sha256"], "event payload_sha256", allow_none=False)
        if canonical_digest(payload) != value["payload_sha256"]:
            raise WALValidationError("event payload_sha256 is invalid")
    unsigned = dict(value)
    unsigned.pop("event_sha256", None)
    if canonical_digest(unsigned) != event_sha:
        raise WALValidationError("event event_sha256 is invalid")
    return value


@dataclass(frozen=True)
class WALReceipt:
    sequence: int
    event_id: str
    command_id: str
    operation_id: str
    event_sha256: str
    offset_start: int
    offset_end: int
    bytes_written: int
    durable: bool = True

    def __post_init__(self) -> None:
        _strict_sequence(self.sequence, "receipt sequence", minimum=1)
        for name in ("event_id", "command_id", "operation_id"):
            _strict_text(getattr(self, name), f"receipt {name}")
        _strict_sha(self.event_sha256, "receipt event_sha256", allow_none=False)
        _strict_sequence(self.offset_start, "receipt offset_start")
        _strict_sequence(self.offset_end, "receipt offset_end")
        _strict_sequence(self.bytes_written, "receipt bytes_written", minimum=1)
        if self.offset_end <= self.offset_start:
            raise WALValidationError("receipt offsets are invalid")
        if self.offset_end - self.offset_start != self.bytes_written:
            raise WALValidationError("receipt byte count is inconsistent")
        if self.durable is not True:
            raise WALValidationError("receipt durable must be true")

    def to_dict(self) -> dict[str, Any]:
        return {
            "sequence": self.sequence,
            "event_id": self.event_id,
            "command_id": self.command_id,
            "operation_id": self.operation_id,
            "event_sha256": self.event_sha256,
            "offset_start": self.offset_start,
            "offset_end": self.offset_end,
            "bytes_written": self.bytes_written,
            "durable": self.durable,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "WALReceipt":
        keys = {"sequence", "event_id", "command_id", "operation_id", "event_sha256",
                "offset_start", "offset_end", "bytes_written", "durable"}
        if not isinstance(value, Mapping) or set(value) != keys:
            raise WALValidationError("WALReceipt fields are invalid")
        return cls(**dict(value))


@dataclass(frozen=True)
class WALRecord:
    event: Mapping[str, Any]
    offset_start: int
    offset_end: int

    def __post_init__(self) -> None:
        if not isinstance(self.event, Mapping):
            raise WALValidationError("WALRecord event is invalid")
        _strict_sequence(self.offset_start, "record offset_start")
        _strict_sequence(self.offset_end, "record offset_end")
        if self.offset_end <= self.offset_start:
            raise WALValidationError("record offsets are invalid")
        object.__setattr__(self, "event", _freeze(_plain(self.event)))

    @property
    def sequence(self) -> int:
        return self.event["ledger_sequence"]

    @property
    def event_id(self) -> str:
        return self.event["event_id"]

    @property
    def command_id(self) -> str:
        return self.event["command_id"]

    @property
    def operation_id(self) -> str:
        return self.event["operation_id"]

    @property
    def event_sha256(self) -> str:
        return self.event["event_sha256"]

    def to_dict(self) -> dict[str, Any]:
        return {"event": _plain(self.event), "offset_start": self.offset_start,
                "offset_end": self.offset_end}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "WALRecord":
        keys = {"event", "offset_start", "offset_end"}
        if not isinstance(value, Mapping) or set(value) != keys:
            raise WALValidationError("WALRecord fields are invalid")
        return cls(value["event"], value["offset_start"], value["offset_end"])


@dataclass(frozen=True)
class TrustAnchor:
    ledger_id: str
    schema_version: str
    genesis_commitment: str
    latest_anchored_head_sequence: int
    latest_anchored_head_hash: str
    anchor_generation: int
    anchor_sha256: str

    def __post_init__(self) -> None:
        _strict_text(self.ledger_id, "anchor ledger_id")
        _strict_text(self.schema_version, "anchor schema_version")
        _strict_sha(self.genesis_commitment, "anchor genesis_commitment", allow_none=False)
        _strict_sequence(self.latest_anchored_head_sequence, "anchor latest_anchored_head_sequence")
        _strict_sha(self.latest_anchored_head_hash, "anchor latest_anchored_head_hash", allow_none=False)
        _strict_sequence(self.anchor_generation, "anchor anchor_generation")
        _strict_sha(self.anchor_sha256, "anchor anchor_sha256", allow_none=False)
        unsigned = {
            "ledger_id": self.ledger_id,
            "schema_version": self.schema_version,
            "genesis_commitment": self.genesis_commitment,
            "latest_anchored_head_sequence": self.latest_anchored_head_sequence,
            "latest_anchored_head_hash": self.latest_anchored_head_hash,
            "anchor_generation": self.anchor_generation,
        }
        if canonical_digest(unsigned) != self.anchor_sha256:
            raise TrustAnchorError("anchor_sha256 is invalid")

    def to_dict(self) -> dict[str, Any]:
        return {
            "ledger_id": self.ledger_id,
            "schema_version": self.schema_version,
            "genesis_commitment": self.genesis_commitment,
            "latest_anchored_head_sequence": self.latest_anchored_head_sequence,
            "latest_anchored_head_hash": self.latest_anchored_head_hash,
            "anchor_generation": self.anchor_generation,
            "anchor_sha256": self.anchor_sha256,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "TrustAnchor":
        keys = {"ledger_id", "schema_version", "genesis_commitment",
                "latest_anchored_head_sequence", "latest_anchored_head_hash",
                "anchor_generation", "anchor_sha256"}
        if not isinstance(value, Mapping) or set(value) != keys:
            raise TrustAnchorError("trust anchor fields are invalid")
        try:
            return cls(**dict(value))
        except WALValidationError as exc:
            raise TrustAnchorError(str(exc)) from exc


class WALPathLock:
    """A non-blocking path-level inter-process lock."""

    def __init__(self, path: os.PathLike[str] | str) -> None:
        self.path = os.fspath(path)
        self._handle: Optional[Any] = None
        self._depth = 0
        self._mutex = threading.RLock()

    def acquire(self) -> "WALPathLock":
        with self._mutex:
            if self._depth:
                self._depth += 1
                return self
            parent = os.path.dirname(os.path.abspath(self.path))
            os.makedirs(parent, exist_ok=True)
            handle: Optional[Any] = None
            try:
                handle = open(self.path, "a+b")
                handle.seek(0)
                if os.path.getsize(self.path) == 0:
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
            except (OSError, IOError, ValueError) as exc:
                if handle is not None:
                    try:
                        handle.close()
                    except Exception:
                        pass
                raise WALLockError(f"cannot acquire WAL path lock: {self.path}") from exc
            self._handle = handle
            self._depth = 1
            return self

    def release(self) -> None:
        with self._mutex:
            if not self._depth:
                return
            self._depth -= 1
            if self._depth:
                return
            handle = self._handle
            self._handle = None
            if handle is None:
                return
            try:
                handle.seek(0)
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            except (OSError, IOError, ValueError) as exc:
                raise WALLockError(f"cannot release WAL path lock: {self.path}") from exc
            finally:
                handle.close()

    @contextmanager
    def locked(self) -> Iterator["WALPathLock"]:
        self.acquire()
        try:
            yield self
        finally:
            self.release()


class DurableWAL:
    """Strict append-only framed WAL; it does not apply lifecycle events."""

    def __init__(self, path: os.PathLike[str] | str, *, ledger_id: str,
                 schema_version: str = DEFAULT_LEDGER_SCHEMA_VERSION,
                 create: bool = True, lock_path: Optional[os.PathLike[str] | str] = None,
                 failure_injector: Optional[Callable[[str], None]] = None,
                 _allow_torn_tail: bool = False) -> None:
        self.path = os.fspath(path)
        self.ledger_id = _strict_text(ledger_id, "ledger_id")
        self.schema_version = _strict_text(schema_version, "schema_version")
        self._failure_injector = failure_injector
        self._mutex = threading.RLock()
        self._closed = False
        self._needs_rescan = False
        self._handle: Optional[Any] = None
        self._lock = WALPathLock(lock_path or (self.path + ".lock"))
        if not os.path.exists(self.path):
            if not create:
                raise WALIOError(f"WAL file does not exist: {self.path}")
            parent = os.path.dirname(os.path.abspath(self.path))
            os.makedirs(parent, exist_ok=True)
            try:
                with open(self.path, "xb"):
                    pass
            except FileExistsError:
                pass
            except OSError as exc:
                raise WALIOError(f"cannot create WAL file: {self.path}") from exc
        self._lock.acquire()
        try:
            try:
                self._records = self._scan_file()
            except WALValidationError as exc:
                if not _allow_torn_tail or not self._is_torn_tail_error(exc):
                    raise
                self._truncate_to_last_complete_frame()
                self._records = self._scan_file()
            self._handle = open(self.path, "a+b", buffering=0)
            self._handle.seek(0, os.SEEK_END)
        except Exception:
            self._lock.release()
            raise

    def _inject(self, stage: str) -> None:
        if self._failure_injector is not None:
            self._failure_injector(stage)

    def _ensure_open(self) -> Any:
        if self._closed or self._handle is None:
            raise WALIOError("WAL is closed")
        if self._needs_rescan:
            raise WALIOError("WAL append state is uncertain; scan or reopen before writing")
        return self._handle

    @staticmethod
    def _is_torn_tail_error(error: WALValidationError) -> bool:
        return str(error) in {
            "WAL has a truncated frame header",
            "WAL has a truncated frame",
        }

    def _truncate_to_last_complete_frame(self) -> int:
        """Drop only an incomplete final frame after validating its prefix."""
        try:
            data = Path(self.path).read_bytes()
            offset = 0
            while offset < len(data):
                if len(data) - offset < _FRAME_HEADER.size:
                    break
                magic, body_length = _FRAME_HEADER.unpack_from(data, offset)
                if magic != _FRAME_MAGIC or body_length <= 0 or body_length > _MAX_FRAME_BYTES:
                    raise WALValidationError("WAL corruption is not a torn tail")
                frame_end = offset + _FRAME_HEADER.size + body_length + _FRAME_TRAILER.size
                if frame_end > len(data):
                    break
                offset = frame_end
            if offset == len(data):
                return offset
            handle = self._handle
            if handle is not None:
                handle.seek(offset)
                handle.truncate()
                handle.flush()
                os.fsync(handle.fileno())
                handle.seek(0, os.SEEK_END)
            else:
                temp = f"{self.path}.recover-{os.getpid()}"
                with open(temp, "wb") as stream:
                    stream.write(data[:offset])
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temp, self.path)
            return offset
        except WALValidationError:
            raise
        except (OSError, IOError) as exc:
            raise WALIOError("cannot recover torn WAL tail") from exc

    def recover_torn_tail(self) -> tuple[WALRecord, ...]:
        """Explicitly truncate an incomplete final frame and return valid records."""
        with self._mutex:
            if self._closed or self._handle is None:
                raise WALIOError("WAL is closed")
            try:
                self._records = self._scan_file()
            except WALValidationError as exc:
                if not self._is_torn_tail_error(exc):
                    raise
                self._truncate_to_last_complete_frame()
                self._records = self._scan_file()
            self._needs_rescan = False
            return tuple(self._records)

    def _scan_file(self) -> tuple[WALRecord, ...]:
        records: list[WALRecord] = []
        try:
            with open(self.path, "rb") as stream:
                offset = 0
                previous: Optional[str] = None
                expected_sequence = 1
                while True:
                    header = stream.read(_FRAME_HEADER.size)
                    if not header:
                        break
                    if len(header) != _FRAME_HEADER.size:
                        raise WALValidationError("WAL has a truncated frame header")
                    magic, body_length = _FRAME_HEADER.unpack(header)
                    if magic != _FRAME_MAGIC:
                        raise WALValidationError("WAL frame magic is invalid")
                    if body_length <= 0 or body_length > _MAX_FRAME_BYTES:
                        raise WALValidationError("WAL frame length is invalid")
                    body = stream.read(body_length)
                    trailer = stream.read(_FRAME_TRAILER.size)
                    if len(body) != body_length or len(trailer) != _FRAME_TRAILER.size:
                        raise WALValidationError("WAL has a truncated frame")
                    crc, body_sha = _FRAME_TRAILER.unpack(trailer)
                    if zlib.crc32(body) & 0xFFFFFFFF != crc:
                        raise WALValidationError("WAL frame CRC is invalid")
                    if hashlib.sha256(body).digest() != body_sha:
                        raise WALValidationError("WAL frame SHA-256 is invalid")
                    try:
                        event = json.loads(body.decode("utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                        raise WALValidationError("WAL event JSON is invalid") from exc
                    normalized = _strict_event(
                        event,
                        ledger_id=self.ledger_id,
                        schema_version=self.schema_version,
                        expected_sequence=expected_sequence,
                        expected_previous=previous,
                    )
                    end = offset + _FRAME_HEADER.size + body_length + _FRAME_TRAILER.size
                    records.append(WALRecord(normalized, offset, end))
                    previous = normalized["event_sha256"]
                    expected_sequence += 1
                    offset = end
        except WALValidationError:
            raise
        except (OSError, IOError) as exc:
            raise WALIOError(f"cannot scan WAL: {self.path}") from exc
        return tuple(records)

    def scan(self) -> tuple[WALRecord, ...]:
        with self._mutex:
            if self._closed or self._handle is None:
                raise WALIOError("WAL is closed")
            self._records = self._scan_file()
            self._needs_rescan = False
            return tuple(self._records)

    def append(self, event: Mapping[str, Any]) -> WALReceipt:
        with self._mutex:
            handle = self._ensure_open()
            expected_sequence = (self._records[-1].sequence + 1) if self._records else 1
            expected_previous = self._records[-1].event_sha256 if self._records else None
            normalized = _strict_event(
                event,
                ledger_id=self.ledger_id,
                schema_version=self.schema_version,
                expected_sequence=expected_sequence,
                expected_previous=expected_previous,
            )
            body = _canonical_json(normalized)
            if len(body) > _MAX_FRAME_BYTES:
                raise WALValidationError("WAL event exceeds maximum frame size")
            trailer = _FRAME_TRAILER.pack(
                zlib.crc32(body) & 0xFFFFFFFF,
                hashlib.sha256(body).digest(),
            )
            frame = _FRAME_HEADER.pack(_FRAME_MAGIC, len(body)) + body + trailer
            offset_start = os.fstat(handle.fileno()).st_size
            try:
                self._inject("before_frame_write")
                written = handle.write(frame)
                if written != len(frame):
                    raise WALIOError("WAL frame write was incomplete")
                self._inject("after_frame_write_before_flush")
                handle.flush()
                self._inject("after_flush_before_fsync")
                os.fsync(handle.fileno())
                self._inject("after_fsync_before_return")
            except WALIOError:
                self._needs_rescan = True
                try:
                    self._records = self._scan_file()
                except WALValidationError:
                    pass
                raise
            except OSError as exc:
                self._needs_rescan = True
                try:
                    self._records = self._scan_file()
                except WALValidationError:
                    pass
                raise WALIOError("WAL append or fsync failed") from exc
            except BaseException:
                self._needs_rescan = True
                try:
                    self._records = self._scan_file()
                except WALValidationError:
                    pass
                raise
            offset_end = offset_start + len(frame)
            record = WALRecord(normalized, offset_start, offset_end)
            self._records = (*self._records, record)
            return WALReceipt(
                sequence=normalized["ledger_sequence"],
                event_id=normalized["event_id"],
                command_id=normalized["command_id"],
                operation_id=normalized["operation_id"],
                event_sha256=normalized["event_sha256"],
                offset_start=offset_start,
                offset_end=offset_end,
                bytes_written=len(frame),
            )

    def flush_fsync(self) -> None:
        with self._mutex:
            handle = self._ensure_open()
            try:
                handle.flush()
                os.fsync(handle.fileno())
            except OSError as exc:
                raise WALIOError("WAL flush/fsync failed") from exc

    @property
    def size_bytes(self) -> int:
        with self._mutex:
            self._ensure_open()
            try:
                return os.fstat(self._handle.fileno()).st_size  # type: ignore[union-attr]
            except OSError as exc:
                raise WALIOError("cannot stat WAL") from exc

    @property
    def last_sequence(self) -> int:
        with self._mutex:
            self._ensure_open()
            return self._records[-1].sequence if self._records else 0

    @property
    def last_event_sha256(self) -> Optional[str]:
        with self._mutex:
            self._ensure_open()
            return self._records[-1].event_sha256 if self._records else None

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
                    error = WALIOError("WAL close fsync failed")
                finally:
                    handle.close()
            try:
                self._lock.release()
            except BaseException as exc:
                error = error or exc
            if error is not None:
                raise error

    def __enter__(self) -> "DurableWAL":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def fsync_directory(path: os.PathLike[str] | str) -> bool:
    """Flush the containing directory; return False when unsupported or failed."""
    directory = os.path.dirname(os.path.abspath(os.fspath(path))) or os.curdir
    if os.name != "nt":
        try:
            fd = os.open(directory, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
            return True
        except OSError:
            return False
    # Windows directory handles require FILE_FLAG_BACKUP_SEMANTICS. Failure is
    # reported to the caller as unsupported rather than treated as durable.
    try:
        kernel32 = ctypes.windll.kernel32
        create_file = kernel32.CreateFileW
        create_file.argtypes = [ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32,
                                ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
                                ctypes.c_void_p]
        create_file.restype = ctypes.c_void_p
        flush_buffers = kernel32.FlushFileBuffers
        flush_buffers.argtypes = [ctypes.c_void_p]
        flush_buffers.restype = ctypes.c_int
        close_handle = kernel32.CloseHandle
        close_handle.argtypes = [ctypes.c_void_p]
        close_handle.restype = ctypes.c_int
        handle = create_file(
            directory, 0x40000000, 0x00000007, None, 3,
            0x02000000, None,
        )
        invalid = ctypes.c_void_p(-1).value
        handle_value = getattr(handle, "value", handle)
        if handle_value is None or handle_value == invalid:
            return False
        try:
            return bool(flush_buffers(handle))
        finally:
            close_handle(handle)
    except (AttributeError, OSError):
        return False


class TrustAnchorStore:
    """Monotonic independent anchor file, not a cryptographic signature root."""

    def __init__(self, path: os.PathLike[str] | str, *, ledger_id: str,
                 schema_version: str = DEFAULT_LEDGER_SCHEMA_VERSION,
                 create: bool = True, genesis_commitment: Optional[str] = None) -> None:
        self.path = os.fspath(path)
        self.ledger_id = _strict_text(ledger_id, "ledger_id")
        self.schema_version = _strict_text(schema_version, "schema_version")
        self._mutex = threading.RLock()
        self._closed = False
        self._lock = WALPathLock(self.path + ".lock")
        # 锚 `update` 原子替换的实际尝试/重试/失败账目（可审计，绝不静默）。
        self._replace_stats = _ReplaceStats()
        self._lock.acquire()
        try:
            if os.path.exists(self.path):
                self._anchor = self._read()
                self._validate_identity(self._anchor)
            elif not create:
                raise TrustAnchorError(f"trust anchor does not exist: {self.path}")
            else:
                genesis = genesis_commitment or canonical_digest({
                    "ledger_id": self.ledger_id,
                    "schema_version": self.schema_version,
                    "genesis": "p1-ledger-genesis",
                })
                _strict_sha(genesis, "genesis_commitment", allow_none=False)
                self._anchor = self._build_anchor(genesis, 0, genesis, 0)
                self._write_exclusive(self._anchor)
        except BaseException:
            self._closed = True
            self._lock.release()
            raise

    def _validate_identity(self, anchor: TrustAnchor) -> None:
        if anchor.ledger_id != self.ledger_id or anchor.schema_version != self.schema_version:
            raise TrustAnchorError("trust anchor identity does not match")

    def _build_anchor(self, genesis: str, sequence: int, head_hash: str,
                      generation: int) -> TrustAnchor:
        unsigned = {
            "ledger_id": self.ledger_id,
            "schema_version": self.schema_version,
            "genesis_commitment": genesis,
            "latest_anchored_head_sequence": sequence,
            "latest_anchored_head_hash": head_hash,
            "anchor_generation": generation,
        }
        return TrustAnchor(**unsigned, anchor_sha256=canonical_digest(unsigned))

    def _new_anchor(self, sequence: int, head_hash: str, generation: int) -> TrustAnchor:
        unsigned = {
            "ledger_id": self.ledger_id,
            "schema_version": self.schema_version,
            "genesis_commitment": self._anchor.genesis_commitment,
            "latest_anchored_head_sequence": sequence,
            "latest_anchored_head_hash": head_hash,
            "anchor_generation": generation,
        }
        return TrustAnchor(**unsigned, anchor_sha256=canonical_digest(unsigned))

    def _read(self) -> TrustAnchor:
        try:
            with open(self.path, "r", encoding="utf-8") as stream:
                value = json.load(stream)
            return TrustAnchor.from_dict(value)
        except TrustAnchorError:
            raise
        except (OSError, IOError, UnicodeError, json.JSONDecodeError, TypeError) as exc:
            raise TrustAnchorError(f"trust anchor is unreadable: {self.path}") from exc

    def _atomic_write(self, path: str, value: Mapping[str, Any]) -> None:
        """Atomically replace the anchor, with the bounded WinError 5/32 retry.

        The final ``os.replace`` is retried (bounded, counted) only for the
        transient Windows share conflicts; every other error and any exhausted
        retry still raises ``TrustAnchorError`` unchanged, so the old anchor
        bytes remain authoritative and ``update`` still refuses to advance the
        in-memory anchor (monotonicity + fail-closed preserved).
        """
        parent = os.path.dirname(os.path.abspath(path))
        os.makedirs(parent, exist_ok=True)
        temp: Optional[str] = None
        try:
            fd, temp = tempfile.mkstemp(
                prefix=f".{os.path.basename(path)}.", suffix=".tmp", dir=parent, text=True
            )
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
                json.dump(value, stream, ensure_ascii=False, sort_keys=True,
                          separators=(",", ":"), allow_nan=False)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            _replace_with_bounded_retry(temp, path, self._replace_stats)
            if not fsync_directory(path):
                raise OSError("trust anchor directory fsync failed")
        except (OSError, IOError, TypeError, ValueError) as exc:
            if temp is not None:
                try:
                    os.unlink(temp)
                except OSError:
                    pass
            raise TrustAnchorError("trust anchor atomic write failed") from exc

    def atomic_replace_report(self) -> dict[str, Any]:
        """锚 ``update`` 原子替换的尝试/重试/失败账目（只读，不触发写入）。"""
        with self._mutex:
            return self._replace_stats.to_dict()

    def _write_exclusive(self, anchor: TrustAnchor) -> None:
        parent = os.path.dirname(os.path.abspath(self.path))
        os.makedirs(parent, exist_ok=True)
        try:
            fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
                json.dump(anchor.to_dict(), stream, ensure_ascii=False, sort_keys=True,
                          separators=(",", ":"), allow_nan=False)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            if not fsync_directory(self.path):
                raise OSError("trust anchor directory fsync failed")
        except FileExistsError:
            self._anchor = self._read()
            self._validate_identity(self._anchor)
        except (OSError, IOError, TypeError, ValueError) as exc:
            raise TrustAnchorError("trust anchor creation failed") from exc

    def close(self) -> None:
        with self._mutex:
            if self._closed:
                return
            self._closed = True
            self._lock.release()

    def __enter__(self) -> "TrustAnchorStore":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    @property
    def anchor(self) -> TrustAnchor:
        with self._mutex:
            if self._closed:
                raise TrustAnchorError("trust anchor is closed")
            return TrustAnchor.from_dict(self._anchor.to_dict())

    @property
    def directory_fsync_supported(self) -> bool:
        return fsync_directory(self.path)

    def reload(self) -> TrustAnchor:
        with self._mutex:
            if self._closed:
                raise TrustAnchorError("trust anchor is closed")
            self._anchor = self._read()
            self._validate_identity(self._anchor)
            return self.anchor

    def update(self, *, head_sequence: int, head_hash: str) -> TrustAnchor:
        with self._mutex:
            if self._closed:
                raise TrustAnchorError("trust anchor is closed")
            sequence = _strict_sequence(head_sequence, "head_sequence")
            _strict_sha(head_hash, "head_hash", allow_none=False)
            current = self._anchor
            if sequence < current.latest_anchored_head_sequence:
                raise TrustAnchorError("trust anchor sequence cannot move backward")
            if (sequence == current.latest_anchored_head_sequence and
                    head_hash != current.latest_anchored_head_hash):
                raise TrustAnchorError("trust anchor cannot replace a head hash")
            if sequence == current.latest_anchored_head_sequence:
                return self.anchor
            candidate = self._new_anchor(sequence, head_hash, current.anchor_generation + 1)
            try:
                self._atomic_write(self.path, candidate.to_dict())
            except TrustAnchorError:
                # A failure after replace leaves the file boundary indeterminate
                # for this instance. Do not continue from the stale in-memory
                # anchor; release the lock and require a fresh open/recovery.
                self._closed = True
                self._lock.release()
                raise
            self._anchor = candidate
            return self.anchor


__all__ = [
    "ANCHOR_REPLACE_SCHEMA",
    "DEFAULT_LEDGER_SCHEMA_VERSION",
    "DurableWAL",
    "ERROR_ACCESS_DENIED",
    "ERROR_SHARING_VIOLATION",
    "REPLACE_MAX_ATTEMPTS",
    "TrustAnchor",
    "TrustAnchorError",
    "TrustAnchorStore",
    "WALIOError",
    "WALPathLock",
    "WALReceipt",
    "WALRecord",
    "WALValidationError",
    "WAL_SCHEMA_VERSION",
    "WALLockError",
    "canonical_digest",
    "fsync_directory",
]
