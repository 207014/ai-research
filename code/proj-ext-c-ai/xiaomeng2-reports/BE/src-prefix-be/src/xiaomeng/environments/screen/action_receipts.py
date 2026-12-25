"""Durable execution receipts for the screen body's own input.

This module is **not** a second subject.  It is a private bookkeeping layer the
screen body uses to answer one question before it may inject real input:

    Has this causal ``action_id`` already been reserved, and with exactly which
    canonical ``(action_type, parameters)`` intent against which physical
    target?

The screen body needs that answer for three separate reasons:

* **No replay.**  Once a causal id has produced real input it must never inject
  again, even across a process restart.
* **Unknown is not permission.**  A reservation that was written but never
  settled (crash between reservation and execution, or between execution and
  the receipt write) has an *unknown* physical outcome.  It is refused, never
  retried, because retrying could double-inject.
* **Identity is not just a name.**  Two intents may share an ``action_id`` only
  when their full canonical document (action type + parameters) *and* the
  physical target are byte-for-byte equal.  The same id with different
  parameters or a different target is a conflict and is refused, not merged.

Two backends implement the same contract:

* :class:`SqliteActionReceiptStore` -- the production path.  Uses the Python
  standard-library ``sqlite3`` module with WAL journaling and ``synchronous=
  FULL`` so a reservation is durable *before* any input is sent.  It has no
  fixed id capacity; growth is bounded by disk, not by a 4096-entry wall.
* :class:`MemoryActionReceiptStore` -- the explicit, documented fallback used
  only when no ``data_root`` is supplied.  It keeps an explicit bounded
  capacity and fails closed once full.  It never writes to a user home
  directory or a hidden temporary directory.

**What is promised, and what is not.**  The durable store makes the *decision*
at-most-once per ``(action_id, full intent, target)``: after a reservation is
durably recorded, the same id is refused on every later process.  It does
**not** promise physical exactly-once.  A crash can leave a reservation whose
injection may or may not have reached the device; that state is recorded as
``RESERVED``/unknown and refused, which yields at-most-once, not exactly-once.
Power loss that discards a committed WAL frame has the same honest "unknown"
character.  Nothing here talks to the real input driver; the body does that
only after a reservation is accepted.

The stored rows contain the canonical action type and the verbatim parameter
values needed for idempotency.  They contain no key-name-to-meaning mapping, no
task/game/domain rule and no policy/strategy: semantics live in the body's
declared contract, not in this state.
"""
from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

__all__ = [
    "MEMORY_RECEIPT_CAPACITY",
    "RECEIPT_SCHEMA",
    "STATUS_DECLINED",
    "STATUS_DISPATCHED",
    "STATUS_RESERVED",
    "ActionReceiptRecord",
    "ActionReceiptStore",
    "MemoryActionReceiptStore",
    "ReceiptStoreError",
    "Reservation",
    "SqliteActionReceiptStore",
    "default_receipt_path",
    "open_action_receipt_store",
]

RECEIPT_SCHEMA = "xiaomeng.action-receipt.v1"

# A reservation is durable but not yet settled: the physical outcome is unknown
# (the process may have crashed before or after the device call).  It is never
# replayed.
STATUS_RESERVED = "RESERVED"
# The executor accepted the injection.  A physical action was attempted; the
# effect is still unverified and only the body's pixel verifier may comment.
STATUS_DISPATCHED = "DISPATCHED"
# The executor declined the injection (refused before touching the device).
# Nothing physical happened, but the causal id stays consumed for safety.
STATUS_DECLINED = "DECLINED"

_TERMINAL_STATUSES = frozenset({STATUS_DISPATCHED, STATUS_DECLINED})

# Explicit memory-mode capacity.  Only used when no durable root is supplied;
# it is a documented contract, not a silent temporary-directory fallback.
MEMORY_RECEIPT_CAPACITY = 4096


class ReceiptStoreError(RuntimeError):
    """The receipt store could not be opened, read or written."""


@dataclass(frozen=True)
class Reservation:
    """The decision made before the body is allowed to touch real input."""

    accepted: bool
    duplicate: bool
    reason: str
    action_id: str
    prior_status: str | None = None


@dataclass(frozen=True)
class ActionReceiptRecord:
    """One durable row: the bound intent plus its current outcome status."""

    action_id: str
    canonical_action: str
    action_document: str
    parameter_digest: str
    target_key: str
    status: str
    receipt_reason: str | None
    receipt_mono_ns: int | None
    reserved_mono_ns: int

    @property
    def settled(self) -> bool:
        return self.status in _TERMINAL_STATUSES

    @property
    def unknown(self) -> bool:
        """A reserved-but-unsettled row has an unknown physical outcome."""
        return self.status == STATUS_RESERVED


def default_receipt_path(data_root: Any, namespace: str) -> Path:
    """The one durable receipt path for a namespace under an explicit root.

    The path is created lazily on first use; a capture-only body never touches
    it.  ``data_root`` is used exactly as given -- there is no fallback to a
    user home directory, ``%APPDATA%`` or a hidden temp directory.
    """
    if data_root is None:
        raise ReceiptStoreError("a data_root is required for a durable receipt store")
    if not isinstance(namespace, str) or not namespace.strip():
        raise ReceiptStoreError("receipt namespace must be a non-empty string")
    root = Path(os.fspath(data_root))
    return root / "action_receipts" / f"{namespace}.sqlite3"


def _decide(
    existing: ActionReceiptRecord | None,
    *,
    action_id: str,
    action_document: str,
    target_key: str,
) -> Reservation | None:
    """Return a refusal for an existing row, or ``None`` when insertion is ok.

    Equal full canonical content (document *and* target) is required for the id
    to be treated as an idempotent repeat; anything else is a conflict.  The
    digest is only an index -- equality is decided on the complete document.
    """
    if existing is None:
        return None
    same_binding = (
        existing.action_document == action_document
        and existing.target_key == target_key
    )
    if same_binding:
        if existing.status == STATUS_RESERVED:
            return Reservation(
                accepted=False,
                duplicate=False,
                reason=(
                    f"action_id outcome unknown (reserved, not settled); "
                    f"replaying it is refused: {action_id}"),
                action_id=action_id,
                prior_status=existing.status,
            )
        return Reservation(
            accepted=False,
            duplicate=True,
            reason=f"action_id already consumed: {action_id}",
            action_id=action_id,
            prior_status=existing.status,
        )
    return Reservation(
        accepted=False,
        duplicate=False,
        reason=(
            f"action_id already bound to a different intent "
            f"(parameters/target mismatch): {action_id}"),
        action_id=action_id,
        prior_status=existing.status,
    )


class ActionReceiptStore:
    """Shared contract for a receipt backend (durable or memory-bounded)."""

    durable: bool = False

    @property
    def capacity_exhausted(self) -> bool:
        raise NotImplementedError

    def reserve(
        self,
        *,
        action_id: str,
        canonical_action: str,
        action_document: str,
        parameter_digest: str,
        target_key: str,
    ) -> Reservation:
        raise NotImplementedError

    def settle(
        self,
        action_id: str,
        *,
        status: str,
        reason: str,
        mono_ns: int,
    ) -> None:
        raise NotImplementedError

    def lookup(self, action_id: str) -> ActionReceiptRecord | None:
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError

    def __enter__(self) -> "ActionReceiptStore":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


class MemoryActionReceiptStore(ActionReceiptStore):
    """Explicit bounded in-memory fallback used only without a durable root.

    It has the same reserve/refuse semantics as the durable store but keeps at
    most ``capacity`` ids and fails closed once full.  It never evicts an old id
    (eviction would reopen a replay window) and never writes anywhere.
    """

    durable = False

    def __init__(self, *, capacity: int = MEMORY_RECEIPT_CAPACITY) -> None:
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity <= 0:
            raise ReceiptStoreError("memory receipt capacity must be a positive int")
        self._capacity = capacity
        self._rows: dict[str, ActionReceiptRecord] = {}
        self._lock = threading.RLock()

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def capacity_exhausted(self) -> bool:
        with self._lock:
            return len(self._rows) >= self._capacity

    def reserve(
        self,
        *,
        action_id: str,
        canonical_action: str,
        action_document: str,
        parameter_digest: str,
        target_key: str,
    ) -> Reservation:
        with self._lock:
            existing = self._rows.get(action_id)
            decision = _decide(
                existing, action_id=action_id,
                action_document=action_document, target_key=target_key)
            if decision is not None:
                return decision
            if len(self._rows) >= self._capacity:
                return Reservation(
                    accepted=False,
                    duplicate=False,
                    reason=(
                        "action id capacity exhausted; new input refused until a "
                        "durable receipt root is configured"),
                    action_id=action_id,
                )
            self._rows[action_id] = ActionReceiptRecord(
                action_id=action_id,
                canonical_action=canonical_action,
                action_document=action_document,
                parameter_digest=parameter_digest,
                target_key=target_key,
                status=STATUS_RESERVED,
                receipt_reason=None,
                receipt_mono_ns=None,
                reserved_mono_ns=time.monotonic_ns(),
            )
            return Reservation(
                accepted=True, duplicate=False, reason="reserved", action_id=action_id)

    def settle(
        self,
        action_id: str,
        *,
        status: str,
        reason: str,
        mono_ns: int,
    ) -> None:
        if status not in _TERMINAL_STATUSES:
            raise ReceiptStoreError(f"invalid settlement status: {status!r}")
        with self._lock:
            existing = self._rows.get(action_id)
            if existing is None or existing.status != STATUS_RESERVED:
                raise ReceiptStoreError(
                    f"cannot settle action_id {action_id!r}: no open reservation")
            self._rows[action_id] = ActionReceiptRecord(
                action_id=existing.action_id,
                canonical_action=existing.canonical_action,
                action_document=existing.action_document,
                parameter_digest=existing.parameter_digest,
                target_key=existing.target_key,
                status=status,
                receipt_reason=str(reason),
                receipt_mono_ns=int(mono_ns),
                reserved_mono_ns=existing.reserved_mono_ns,
            )

    def lookup(self, action_id: str) -> ActionReceiptRecord | None:
        with self._lock:
            return self._rows.get(action_id)

    def close(self) -> None:
        with self._lock:
            self._rows.clear()


class SqliteActionReceiptStore(ActionReceiptStore):
    """Durable receipt store on the Python standard-library ``sqlite3`` module.

    The database file is opened lazily on first use, so a capture-only body
    never creates it.  ``journal_mode=WAL`` plus ``synchronous=FULL`` makes an
    accepted reservation durable before ``reserve`` returns, which is the point
    at which the body may send real input.
    """

    durable = True

    _COLUMNS = (
        "action_id", "canonical_action", "action_document", "parameter_digest",
        "target_key", "status", "receipt_reason", "receipt_mono_ns",
        "reserved_mono_ns",
    )

    def __init__(
        self,
        path: Any,
        *,
        namespace: str,
        create: bool = True,
        failure_injector: Callable[[str], None] | None = None,
    ) -> None:
        if path is None:
            raise ReceiptStoreError("sqlite receipt store requires an explicit path")
        if not isinstance(namespace, str) or not namespace.strip():
            raise ReceiptStoreError("receipt namespace must be a non-empty string")
        self.path = Path(os.fspath(path))
        self.namespace = namespace
        self._create = bool(create)
        self._failure_injector = failure_injector
        self._lock = threading.RLock()
        self._connection: sqlite3.Connection | None = None
        self._closed = False

    # -- lifecycle ---------------------------------------------------------
    def _inject(self, stage: str) -> None:
        if self._failure_injector is not None:
            self._failure_injector(stage)

    def _ensure_open(self) -> sqlite3.Connection:
        if self._closed:
            raise ReceiptStoreError("receipt store is closed")
        if self._connection is not None:
            return self._connection
        parent = self.path.parent
        try:
            if self._create:
                parent.mkdir(parents=True, exist_ok=True)
            elif not self.path.exists():
                raise ReceiptStoreError(f"receipt store does not exist: {self.path}")
            connection = sqlite3.connect(
                os.fspath(self.path), timeout=30.0, check_same_thread=False)
        except ReceiptStoreError:
            raise
        except (OSError, sqlite3.Error) as exc:
            raise ReceiptStoreError(
                f"cannot open receipt store {self.path}: {type(exc).__name__}: {exc}"
            ) from exc
        try:
            connection.isolation_level = None  # explicit BEGIN/COMMIT only
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("PRAGMA synchronous=FULL")
            connection.execute("PRAGMA busy_timeout=30000")
            connection.execute(
                "CREATE TABLE IF NOT EXISTS action_receipts ("
                "action_id TEXT PRIMARY KEY,"
                "canonical_action TEXT NOT NULL,"
                "action_document TEXT NOT NULL,"
                "parameter_digest TEXT NOT NULL,"
                "target_key TEXT NOT NULL,"
                "status TEXT NOT NULL,"
                "receipt_reason TEXT,"
                "receipt_mono_ns INTEGER,"
                "reserved_mono_ns INTEGER NOT NULL"
                ")")
            connection.execute(
                "CREATE TABLE IF NOT EXISTS action_receipts_meta ("
                "key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            connection.execute(
                "INSERT OR IGNORE INTO action_receipts_meta(key, value) VALUES('schema', ?)",
                (RECEIPT_SCHEMA,))
            connection.execute(
                "INSERT OR IGNORE INTO action_receipts_meta(key, value) VALUES('namespace', ?)",
                (self.namespace,))
        except sqlite3.Error as exc:
            connection.close()
            raise ReceiptStoreError(
                f"cannot initialise receipt store {self.path}: {exc}") from exc
        stored = dict(connection.execute(
            "SELECT key, value FROM action_receipts_meta").fetchall())
        if stored.get("schema") != RECEIPT_SCHEMA:
            connection.close()
            raise ReceiptStoreError(
                "receipt store schema mismatch; refusing to reuse a foreign store")
        if stored.get("namespace") != self.namespace:
            connection.close()
            raise ReceiptStoreError(
                "receipt store namespace mismatch; refusing to reuse a foreign store")
        self._connection = connection
        return connection

    # -- shared read/write helpers ----------------------------------------
    @staticmethod
    def _row_to_record(row: tuple[Any, ...]) -> ActionReceiptRecord:
        return ActionReceiptRecord(
            action_id=str(row[0]),
            canonical_action=str(row[1]),
            action_document=str(row[2]),
            parameter_digest=str(row[3]),
            target_key=str(row[4]),
            status=str(row[5]),
            receipt_reason=None if row[6] is None else str(row[6]),
            receipt_mono_ns=None if row[7] is None else int(row[7]),
            reserved_mono_ns=int(row[8]),
        )

    def _lookup_locked(self, connection: sqlite3.Connection,
                       action_id: str) -> ActionReceiptRecord | None:
        row = connection.execute(
            "SELECT " + ",".join(self._COLUMNS)
            + " FROM action_receipts WHERE action_id=?",
            (action_id,)).fetchone()
        return None if row is None else self._row_to_record(row)

    @property
    def capacity_exhausted(self) -> bool:
        # A durable store has no fixed id wall; growth is bounded by disk.
        return False

    # -- contract ----------------------------------------------------------
    def reserve(
        self,
        *,
        action_id: str,
        canonical_action: str,
        action_document: str,
        parameter_digest: str,
        target_key: str,
    ) -> Reservation:
        with self._lock:
            connection = self._ensure_open()
            try:
                self._inject("before_begin")
                connection.execute("BEGIN IMMEDIATE")
                existing = self._lookup_locked(connection, action_id)
                decision = _decide(
                    existing, action_id=action_id,
                    action_document=action_document, target_key=target_key)
                if decision is not None:
                    connection.execute("COMMIT")
                    return decision
                self._inject("before_reserve_write")
                connection.execute(
                    "INSERT INTO action_receipts(" + ",".join(self._COLUMNS)
                    + ") VALUES(?,?,?,?,?,?,?,?,?)",
                    (action_id, canonical_action, action_document, parameter_digest,
                     target_key, STATUS_RESERVED, None, None, time.monotonic_ns()))
                self._inject("after_reserve_write_before_commit")
                connection.execute("COMMIT")
                self._inject("after_reserve_commit")
                return Reservation(
                    accepted=True, duplicate=False, reason="reserved",
                    action_id=action_id)
            except ReceiptStoreError:
                self._safe_rollback(connection)
                raise
            except sqlite3.Error as exc:
                self._safe_rollback(connection)
                raise ReceiptStoreError(
                    f"cannot reserve action_id {action_id!r}: {exc}") from exc
            except BaseException:
                self._safe_rollback(connection)
                raise

    @staticmethod
    def _safe_rollback(connection: sqlite3.Connection) -> None:
        try:
            connection.execute("ROLLBACK")
        except sqlite3.Error:
            pass

    def settle(
        self,
        action_id: str,
        *,
        status: str,
        reason: str,
        mono_ns: int,
    ) -> None:
        if status not in _TERMINAL_STATUSES:
            raise ReceiptStoreError(f"invalid settlement status: {status!r}")
        with self._lock:
            connection = self._ensure_open()
            try:
                connection.execute("BEGIN IMMEDIATE")
                cursor = connection.execute(
                    "UPDATE action_receipts SET status=?, receipt_reason=?, receipt_mono_ns=? "
                    "WHERE action_id=? AND status=?",
                    (status, str(reason), int(mono_ns), action_id, STATUS_RESERVED))
                if cursor.rowcount != 1:
                    self._safe_rollback(connection)
                    raise ReceiptStoreError(
                        f"cannot settle action_id {action_id!r}: no open reservation")
                connection.execute("COMMIT")
            except ReceiptStoreError:
                raise
            except sqlite3.Error as exc:
                self._safe_rollback(connection)
                raise ReceiptStoreError(
                    f"cannot settle action_id {action_id!r}: {exc}") from exc

    def lookup(self, action_id: str) -> ActionReceiptRecord | None:
        with self._lock:
            connection = self._ensure_open()
            return self._lookup_locked(connection, action_id)

    def count(self) -> int:
        with self._lock:
            connection = self._ensure_open()
            return int(connection.execute(
                "SELECT COUNT(*) FROM action_receipts").fetchone()[0])

    def close(self) -> None:
        with self._lock:
            self._closed = True
            connection = self._connection
            self._connection = None
            if connection is not None:
                try:
                    connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                except sqlite3.Error:
                    pass
                connection.close()


def open_action_receipt_store(
    *,
    path: Any = None,
    namespace: str,
    memory_capacity: int = MEMORY_RECEIPT_CAPACITY,
    failure_injector: Callable[[str], None] | None = None,
) -> ActionReceiptStore:
    """Open the durable store when a path is given, else the memory fallback.

    ``path=None`` is the explicit memory-limited contract: the caller did not
    supply a ``data_root`` and this function must not invent one.
    """
    if path is None:
        return MemoryActionReceiptStore(capacity=memory_capacity)
    return SqliteActionReceiptStore(
        path, namespace=namespace, failure_injector=failure_injector)
