"""Durable state for the one continuously operating subject.

The active checkpoint is replaceable, while the best verified checkpoint is
monotonic and independently recoverable.  The envelope also carries the
subject's organ, permission, clock, and episode-index metadata so a restart
restores one identity rather than only a model fragment.

Retention (T3): when the checkpoint declares a durable evidence archive, the
recovery path verifies that archive's hash chain before the checkpoint is
accepted, so a restart restores both the bounded working set and addressability
of every archived record.  A checkpoint whose archived evidence is missing,
truncated or tampered is rejected instead of silently accepted.

Read-only validation: the recovery path is a *write* path (it may create the
declared archive directory/file and truncate an incomplete final record), and
``load`` blends "active missing" and "active corrupt" into one reason when it
falls back to best.  ``SubjectStateStore(read_only=True).validate_readonly()``
reports each slot and each declared archive separately without a single write,
so an acceptance verifier can tell a genuinely valid active checkpoint from a
rejected one that a fallback would otherwise mask.  Validity is a statement
about the bytes on disk only: a loadable checkpoint is not evidence that
restart behavior or retention was preserved.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from threading import RLock
from typing import Any, Callable, Mapping

from xiaomeng.learning.adaptive_core import (
    AdaptiveArchiveError, AdaptiveArchiveTornTailError, AdaptiveCore,
    AdaptiveValidationError, CANONICAL_CHUNK_BYTES, EvidenceArchive,
    canonical_chunks, canonical_item_bytes,
)


SCHEMA = "xiaomeng-subject-state-v2"
LEGACY_SCHEMA = "xiaomeng-subject-state-v1"
SIDECAR_SCHEMA = "xiaomeng-subject-state-sidecar-v1"
# T27：分片索引（**派生**索引，不是第二份事实）。检查点文件本身与 T26 格式
# **逐字节相同**，因此所有既有读者（`lifecycle.py`、测试、其它工具）不受影响；
# 索引只让"重启首次读回"不再需要一次 19 MB 的 `json.loads`。
INDEX_SCHEMA = "xiaomeng-subject-state-index-v1"
SHARD_MAX_BYTES = 2 * 1024 * 1024
# 只读核验（验收器专用）：分别核验 active/best 两个槽位与各自**声明**的耐久
# 归档，全程不写盘——不建目录、不写侧车/索引、不修复归档、不替换任何文件。
# 有效性只描述磁盘上的字节；可加载不等于重启行为或 retention 被保留。
READONLY_SCHEMA = "xiaomeng-subject-state-readonly-validation-v1"
READONLY_SCOPE = (
    "static read-only validation of the durable checkpoint slots (envelope, "
    "core snapshot and each checkpoint's declared durable archive). It does "
    "not perform a restart, does not retain or restore behavior, and a "
    "load-compatible checkpoint is not evidence that restart behavior or "
    "retention was preserved.")
# T38a/T39：原子替换的**有界**共享冲突缓解。Windows 上 `os.replace`（MoveFileEx）
# 只要目标文件此刻被任何句柄以「不含 FILE_SHARE_DELETE」的方式打开，就会返回
# ERROR_ACCESS_DENIED(5) / ERROR_SHARING_VIOLATION(32)。读方（只读核验、审计、
# 检查点读回）确实会在**读取期间**持有目标文件；真机实测（`data/live-pilot-13`）
# 中持有时长超过旧预算（4 次 / 基准 10 ms，合计约 70 ms）后耗尽失败，于是只对
# 这两个 Windows 错误做**有界指数退避**（7 次 / 基准 50 ms / ×2 / 单次上限 2 s，
# 合计约 3.15 s）并如实计数；其它 errno / 非 Windows 错误立即抛出。这只是缓解，
# 不改变"耗尽即失败闭合、旧权威保持完整、绝不当成写过了"的语义。
REPLACE_SCHEMA = "xiaomeng-subject-state-replace-v1"
ERROR_ACCESS_DENIED = 5
ERROR_SHARING_VIOLATION = 32
REPLACE_MAX_ATTEMPTS = 7
REPLACE_RETRY_BASE_SECONDS = 0.05
REPLACE_RETRY_FACTOR = 2.0
REPLACE_RETRY_MAX_SECONDS = 2.0
# 唯一可被测试替换的替换入口；生产语义与 `os.replace` 完全一致。
_os_replace = os.replace


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _sha(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


@dataclass
class _ReplaceStats:
    """原子替换的尝试/重试/失败账目（可审计，绝不静默）。

    累计计数（`attempts`/`retries`/`failures`）跨多次替换操作累加；每次替换操作
    还会**替换式**记录这一次尝试的细目（`last_attempt_seconds`/`waited_seconds`/
    `first_error`），因此"最后失败"的现场可以逐条复原：目标路径、原始异常、
    尝试次数、每次尝试耗时、总退避时长。
    """

    max_attempts: int = REPLACE_MAX_ATTEMPTS
    attempts: int = 0
    retries: int = 0
    failures: int = 0
    last_error: str | None = None
    last_path: str | None = None
    # 最近一次替换操作的原始异常（第一次尝试的失败）、最近一次的错误码与耗时。
    first_error: str | None = None
    last_error_winerror: int | None = None
    last_attempt_seconds: list[float] = field(default_factory=list)
    waited_seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": REPLACE_SCHEMA,
            "max_attempts": int(self.max_attempts),
            "attempts": int(self.attempts),
            "retries": int(self.retries),
            "failures": int(self.failures),
            "last_error": self.last_error,
            "last_path": self.last_path,
            "first_error": self.first_error,
            "last_error_winerror": self.last_error_winerror,
            "last_attempt_seconds": [float(value)
                                     for value in self.last_attempt_seconds],
            "waited_seconds": float(self.waited_seconds),
        }


def _is_transient_replace_error(exc: BaseException) -> bool:
    """仅 Windows 的 5/32 视为**可重试的瞬时**共享冲突。

    非 Windows 上 `winerror` 不存在（返回 None），因此任何 errno 都直接抛出，
    绝不猜测、绝不把权限/路径错误当成瞬时抖动。
    """
    if not isinstance(exc, OSError):
        return False
    return getattr(exc, "winerror", None) in (ERROR_ACCESS_DENIED,
                                              ERROR_SHARING_VIOLATION)


def _replace_with_bounded_retry(src: str, dst: str,
                                stats: "_ReplaceStats | None") -> None:
    """`os.replace` 的**有界指数退避**：只缓解 5/32，耗尽后原样抛出。

    失败闭合语义不变：耗尽时 `dst` 未被触碰（旧权威完整），异常向上传播，
    检查点 worker 的粘性错误行为不变；每次尝试的耗时、总退避时长与最后错误都
    记进 `stats`（绝不静默）。退避是**有界**的：最多
    ``REPLACE_MAX_ATTEMPTS`` 次尝试、单次等待不超过
    ``REPLACE_RETRY_MAX_SECONDS``，合计约 3.15 s。
    """
    delay = REPLACE_RETRY_BASE_SECONDS
    if stats is not None:
        stats.last_attempt_seconds = []
        stats.waited_seconds = 0.0
        stats.first_error = None
        stats.last_path = str(dst)
    for attempt in range(1, REPLACE_MAX_ATTEMPTS + 1):
        if stats is not None:
            stats.attempts += 1
        started = time.perf_counter()
        try:
            _os_replace(src, dst)
        except OSError as exc:
            if stats is not None:
                stats.last_attempt_seconds.append(time.perf_counter() - started)
                stats.last_error = f"{type(exc).__name__}: {exc}"
                stats.last_error_winerror = getattr(exc, "winerror", None)
                if stats.first_error is None:
                    stats.first_error = stats.last_error
            transient = _is_transient_replace_error(exc)
            if not transient or attempt >= REPLACE_MAX_ATTEMPTS:
                if stats is not None:
                    stats.failures += 1
                raise
            if stats is not None:
                stats.retries += 1
            sleep_seconds = min(delay, REPLACE_RETRY_MAX_SECONDS)
            time.sleep(sleep_seconds)
            if stats is not None:
                stats.waited_seconds += sleep_seconds
            delay *= REPLACE_RETRY_FACTOR
        else:
            if stats is not None:
                stats.last_attempt_seconds.append(time.perf_counter() - started)
            return


@dataclass(frozen=True)
class SubjectStateLoad:
    core: AdaptiveCore | None
    generation: int
    revision: int
    restored_from: str
    reason: str
    metadata: Mapping[str, Any] = field(default_factory=dict)
    archive: Mapping[str, Any] = field(default_factory=dict)
    # T27：本次恢复是否走**分片索引**（False = 回退到完整读回/旧格式）。
    index_used: bool = False


class ReadOnlySubjectStateError(RuntimeError):
    """A read-only store refused a mutating operation (fail closed).

    Read-only stores exist for inspection and acceptance: they never create
    directories, sidecars, indexes or repairs, and they refuse the recovery
    ``load`` path because it may create or truncate a declared archive.
    """


@dataclass(frozen=True)
class _CheckpointRead:
    """Internal result of one strict checkpoint read (the single algorithm)."""

    payload: Mapping[str, Any] | None
    status: str            # "valid" | "missing" | "invalid"
    reason: str
    via_index: bool = False
    core: AdaptiveCore | None = None


@dataclass(frozen=True)
class _ArchiveRead:
    """Internal result of one read-only archive verification."""

    status: str            # none|valid|absent|repairable|invalid|unstable
    error: str | None
    verification: Mapping[str, Any] | None
    declared_records: int | None
    declared_head_sha256: str | None
    path: str | None
    checked: bool
    stamp_before: tuple[int, int, int] | None = None
    stamp_after: tuple[int, int, int] | None = None
    verified_records: int | None = None
    verified_head_sha256: str | None = None


@dataclass(frozen=True)
class CheckpointValidation:
    """Read-only verdict for one durable slot (active or best).

    ``valid`` is the **strict** verdict: the envelope, the core snapshot and
    the declared archive were all verified and recovery would need no repair.
    ``repairable`` never counts as strictly valid: it means only that the
    current writer path would accept the slot after a lossless repair write
    (truncating an incomplete final archive record), which this read-only pass
    refuses to perform.  ``restore_predicted`` is a prediction of the current
    ``load`` decision, not a real recovery.
    """

    slot: str
    path: str
    exists: bool
    status: str            # valid|repairable|invalid|missing|unstable
    valid: bool
    restore_predicted: bool
    repair_required: bool
    creation_required: bool
    reason: str
    loaded_via_index: bool
    generation: int | None
    revision: int | None
    metadata: Mapping[str, Any]
    stable: bool
    stamp_before: tuple[int, int, int] | None
    stamp_after: tuple[int, int, int] | None
    archive_status: str    # unchecked|none|valid|absent|repairable|invalid|unstable
    archive_checked: bool
    archive_path: str | None
    archive_declared_records: int | None
    archive_declared_head_sha256: str | None
    archive_verified_records: int | None
    archive_verified_head_sha256: str | None
    archive_valid: bool | None
    archive_repairable: bool
    archive_error: str | None
    archive_verification: Mapping[str, Any] | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot": self.slot,
            "path": self.path,
            "exists": self.exists,
            "status": self.status,
            "valid": self.valid,
            "restore_predicted": self.restore_predicted,
            "repair_required": self.repair_required,
            "creation_required": self.creation_required,
            "reason": self.reason,
            "loaded_via_index": self.loaded_via_index,
            "generation": self.generation,
            "revision": self.revision,
            "metadata": dict(self.metadata),
            "stable": self.stable,
            "stamp_before": (None if self.stamp_before is None
                             else list(self.stamp_before)),
            "stamp_after": (None if self.stamp_after is None
                            else list(self.stamp_after)),
            "archive": {
                "status": self.archive_status,
                "checked": self.archive_checked,
                "path": self.archive_path,
                "declared_records": self.archive_declared_records,
                "declared_head_sha256": self.archive_declared_head_sha256,
                "verified_records": self.archive_verified_records,
                "verified_head_sha256": self.archive_verified_head_sha256,
                "valid": self.archive_valid,
                "repairable": self.archive_repairable,
                "error": self.archive_error,
                "verification": (None if self.archive_verification is None
                                 else dict(self.archive_verification)),
            },
        }


@dataclass(frozen=True)
class SubjectStateValidation:
    """Read-only validation of both durable slots; see ``READONLY_SCOPE``.

    ``load_would_restore`` predicts which slot the current writer path would
    accept ("active"/"best"/"none").  A corrupt active is never presented as a
    successful active recovery: it stays ``active.status == "invalid"`` with
    ``active_rejected`` set while ``fallback_to_best`` records the masking the
    recovery path would apply.
    """

    schema: str
    active: CheckpointValidation
    best: CheckpointValidation
    load_would_restore: str
    fallback_to_best: bool
    active_rejected: bool
    repair_required_on_restore: bool
    creation_required_on_restore: bool
    unstable: bool
    read_only: bool
    scope: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "read_only": self.read_only,
            "active": self.active.to_dict(),
            "best": self.best.to_dict(),
            "load_would_restore": self.load_would_restore,
            "fallback_to_best": self.fallback_to_best,
            "active_rejected": self.active_rejected,
            "repair_required_on_restore": self.repair_required_on_restore,
            "creation_required_on_restore": self.creation_required_on_restore,
            "unstable": self.unstable,
            "scope": self.scope,
        }


class SubjectStateStore:
    """Atomic active/best subject checkpoints with strict recovery rules.

    ``read_only=True`` builds an inspection-only store: the constructor creates
    no directory and every mutating entry point (the four ``save_*`` methods and
    the recovery ``load``, which may create or truncate a declared archive) is
    refused with :class:`ReadOnlySubjectStateError`.  The read-only
    ``read_active_metadata`` / ``read_governed_memory_declaration`` /
    ``validate_readonly`` entries stay available.  The default (``False``)
    keeps the historical writable behavior unchanged.  ``read_only`` must be a
    real bool: 0/1/None/strings are refused instead of being coerced, so a
    misconfigured caller can never silently get a writable store.
    """

    def __init__(self, active_path: Path, best_path: Path, *,
                 read_only: bool = False,
                 phase_observer: Callable[[str, float], None] | None = None) -> None:
        if type(read_only) is not bool:
            raise ValueError(
                "read_only must be a bool; 0/1/None/strings are refused so a "
                "misconfigured caller cannot silently get a writable store")
        self.active_path = Path(active_path)
        self.best_path = Path(best_path)
        self._read_only = read_only
        # 只读分相计时（工作包 2026-09-22 §C）：可选的 `(phase, seconds)` 回调，
        # 用来把"序列化"与"落盘"两段的实测耗时交给调用方记账。缺省 `None` =
        # 逐位等于旧行为（不回调、不观测、不改任何写入语义）；回调自身的异常
        # 一律吞掉——观测绝不允许改变检查点写入的成败。
        self._phase_observer = phase_observer
        if not self._read_only:
            self.active_path.parent.mkdir(parents=True, exist_ok=True)
            self.best_path.parent.mkdir(parents=True, exist_ok=True)
        # The runtime, lifecycle, and control plane may checkpoint from
        # different threads.  Atomic replace protects readers from torn JSON,
        # while this lock prevents a read/merge/write race from dropping a
        # sibling metadata section.
        self._lock = RLock()
        # T27：分片索引的可审计账目（写失败不静默、读取命中/回退全部计数）。
        self._index_writes = 0
        self._index_write_failures = 0
        self._index_last_error: str | None = None
        self._index_reads = 0
        self._index_misses = 0
        self._index_rejections = 0
        self._index_last_shards = 0
        self._index_last_max_shard_bytes = 0
        self._last_read_used_index = False
        # T38a：权威检查点与派生侧车/索引分开记账，避免"派生写失败"被误当成
        # "权威写失败"（反之亦然）。
        self._replace_stats = _ReplaceStats()
        self._sidecar_replace_stats = _ReplaceStats()

    @property
    def read_only(self) -> bool:
        """True when this store performs no filesystem writes at all."""
        return self._read_only

    def _ensure_writable(self, operation: str) -> None:
        """Fail closed: a read-only store never writes (and never repairs)."""
        if self._read_only:
            raise ReadOnlySubjectStateError(
                f"read-only SubjectStateStore refuses to {operation}; a "
                "read-only store creates no directory, sidecar, index or "
                "repair. Use validate_readonly() to inspect the durable slots, "
                "or a normal store to recover.")

    def index_report(self) -> dict[str, Any]:
        """分片索引的实际使用情况（命中/回退/失败都如实列出）。"""
        return {
            "schema": INDEX_SCHEMA,
            "shard_max_bytes": SHARD_MAX_BYTES,
            "writes": self._index_writes,
            "write_failures": self._index_write_failures,
            "last_error": self._index_last_error,
            "reads_via_index": self._index_reads,
            "index_missing_fallbacks": self._index_misses,
            "index_rejected_fallbacks": self._index_rejections,
            "last_shards": self._index_last_shards,
            "last_max_shard_bytes": self._index_last_max_shard_bytes,
            # T38a：原子替换的实际尝试/重试/失败（权威 vs 派生分开）。
            "atomic_replace": self._replace_stats.to_dict(),
            "sidecar_replace": self._sidecar_replace_stats.to_dict(),
        }

    def atomic_replace_report(self) -> dict[str, Any]:
        """**权威**检查点原子替换的尝试/重试/最后错误。"""
        return self._replace_stats.to_dict()

    def sidecar_replace_report(self) -> dict[str, Any]:
        """**派生**侧车/索引原子替换的尝试/重试/最后错误。"""
        return self._sidecar_replace_stats.to_dict()

    def _observe_phase(self, name: str, seconds: float) -> None:
        """只读分相计时回调（缺省无观察者；回调异常绝不影响写入）。"""
        observer = self._phase_observer
        if observer is None:
            return
        try:
            observer(str(name), float(seconds))
        except BaseException:  # noqa: BLE001 - 观测绝不允许改变写入成败
            return

    def save_active(self, core: AdaptiveCore, *, generation: int = 0,
                    metadata: Mapping[str, Any] | None = None) -> Path:
        self._ensure_writable("save the active checkpoint")
        with self._lock:
            _serialize_started = time.perf_counter()
            chunks, info, index = self._envelope_indexed(
                core.to_dict(), core.revision, generation, "active",
                metadata=metadata)
            self._observe_phase("checkpoint.serialize",
                                time.perf_counter() - _serialize_started)
            _write_started = time.perf_counter()
            self._atomic_write_chunks(self.active_path, chunks,
                                      stats=self._replace_stats)
            self._refresh_metadata_sidecar(info["metadata"])
            self._write_index(self.active_path, index)
            self._observe_phase("checkpoint.disk_write",
                                time.perf_counter() - _write_started)
        return self.active_path

    def save_active_snapshot(self, snapshot: Mapping[str, Any], revision: int, *,
                             generation: int = 0,
                             metadata: Mapping[str, Any] | None = None) -> Path:
        """Write an already-detached core snapshot.

        T26 实测记录（保留该入口供将来"在无转移在飞时取快照"的调度使用）：
        把它放到**主线程**上取快照会让主循环按核心锁的等待时长整段停住
        （400 步 364.3 s / 711.8 s CPU），放**后台线程**里取只要 304.7 s /
        529.2 s CPU，因此生产路径采用后台线程直接 `save_active(core, ...)`。
        """
        self._ensure_writable("save an active checkpoint snapshot")
        with self._lock:
            chunks, info, index = self._envelope_indexed(
                snapshot, revision, generation, "active", metadata=metadata)
            self._atomic_write_chunks(self.active_path, chunks,
                                      stats=self._replace_stats)
            self._refresh_metadata_sidecar(info["metadata"])
            self._write_index(self.active_path, index)
        return self.active_path

    def save_best_verified(self, core: AdaptiveCore, *, generation: int = 0,
                           metadata: Mapping[str, Any] | None = None) -> bool:
        """Retain only a newer verified revision; never silently regress best.

        T26：单调性判定改为读**小侧车**（`best.progress.json`，记录 best 文件的
        `(inode, size, mtime_ns)` 与它声明的 revision/generation），不再为了拿
        两个整数读回 19 MB 的 best 文件。侧车缺失、不可解析、或 best 文件被
        外部替换（戳不一致）时**回退到完整读回**，因此结论与旧实现完全一致。
        """
        self._ensure_writable("save the best verified checkpoint")
        with self._lock:
            revision = core.revision
            current = self._read_best_progress()
            if current is not None:
                current_revision, current_generation = current
                # Revision is the primary progress marker.  A production
                # environment may keep the shared AdaptiveCore unchanged while
                # adding independently verified episodes to its learner; its
                # subject generation then advances and must refresh best metadata.
                if current_revision > revision or (
                    current_revision == revision and current_generation >= generation
                ):
                    return False
            _serialize_started = time.perf_counter()
            chunks, _, index = self._envelope_indexed(
                core.to_dict(), revision, generation, "best", metadata=metadata)
            self._observe_phase("checkpoint.serialize_best",
                                time.perf_counter() - _serialize_started)
            _write_started = time.perf_counter()
            self._atomic_write_chunks(self.best_path, chunks,
                                      stats=self._replace_stats)
            self._refresh_best_progress_sidecar(revision, generation)
            self._write_index(self.best_path, index)
            self._observe_phase("checkpoint.disk_write_best",
                                time.perf_counter() - _write_started)
            return True

    def save_best_verified_snapshot(self, snapshot: Mapping[str, Any], revision: int, *,
                                    generation: int = 0,
                                    metadata: Mapping[str, Any] | None = None) -> bool:
        """`save_best_verified` for an already-detached snapshot (见 `save_active_snapshot`)."""
        self._ensure_writable("save a best verified checkpoint snapshot")
        with self._lock:
            current = self._read_best_progress()
            if current is not None:
                current_revision, current_generation = current
                if current_revision > revision or (
                    current_revision == revision and current_generation >= generation
                ):
                    return False
            chunks, _, index = self._envelope_indexed(
                snapshot, revision, generation, "best", metadata=metadata)
            self._atomic_write_chunks(self.best_path, chunks,
                                      stats=self._replace_stats)
            self._refresh_best_progress_sidecar(revision, generation)
            self._write_index(self.best_path, index)
            return True

    def load(self) -> SubjectStateLoad:
        # The recovery path may write: it opens a declared archive with
        # create=True and truncates an incomplete final record.  A read-only
        # store therefore refuses it and points at validate_readonly().
        self._ensure_writable("run the recovery load of the active/best checkpoints")
        with self._lock:
            # Metadata merges happen on the hot checkpoint path.  The core was
            # already validated by the writer; avoid reconstructing the full
            # AdaptiveCore merely to read a sibling metadata section.
            active = self._read_valid(self.active_path, expected_kind="active", validate_core=False)
            active_via_index = self._last_read_used_index
            if active is not None:
                try:
                    core = AdaptiveCore.from_dict(active["core"])
                    archive = self._archive_report(core)
                    return SubjectStateLoad(core, int(active["generation"]),
                                            core.revision, "active", "active checkpoint restored",
                                            dict(active.get("metadata", {})), archive,
                                            index_used=active_via_index)
                except (AdaptiveValidationError, ValueError, TypeError, KeyError) as exc:
                    active_reason = f"active checkpoint rejected: {type(exc).__name__}"
            else:
                active_reason = "active checkpoint missing or invalid"

            best = self._read_valid(self.best_path, expected_kind="best")
            best_via_index = self._last_read_used_index
            if best is not None:
                try:
                    core = AdaptiveCore.from_dict(best["core"])
                    archive = self._archive_report(core)
                    return SubjectStateLoad(core, int(best["generation"]),
                                            core.revision, "best", active_reason,
                                            dict(best.get("metadata", {})), archive,
                                            index_used=best_via_index)
                except (AdaptiveValidationError, ValueError, TypeError, KeyError) as exc:
                    return SubjectStateLoad(None, 0, 0, "none",
                                            f"best checkpoint rejected: {type(exc).__name__}", {})
            return SubjectStateLoad(None, 0, 0, "none", active_reason, {})

    @staticmethod
    def _archive_report(core: AdaptiveCore) -> dict[str, Any]:
        """Verify the core's durable archive; {} when retention has no archive.

        Raises ``AdaptiveArchiveError`` (an ``AdaptiveValidationError``) when
        the archive is missing, truncated or tampered, so the caller rejects
        the checkpoint instead of restoring a subject whose archived evidence
        is unreachable.
        """
        verification = core.verify_archive()
        if verification is None:
            return {}
        return dict(verification.to_dict())

    def read_active_metadata(self) -> dict[str, Any]:
        """Return only the active checkpoint's metadata, skipping core rebuild.

        Writers that update one metadata section (for example the organ
        registry) must not silently drop sibling sections written by another
        authority (for example the continuous runtime's durable clock).

        T26 根因修复：旧实现唯一的读取方式是把整份检查点读进来、校验、解析，
        再返回 4 KB 的 ``metadata``（19 MB 工作集实测 1.39 s / 单次 JSON 解析
        168 ms）。现在先读**小侧车**（`active.json.metadata.json`），它记录了
        检查点文件的 `(inode, size, mtime_ns)` 戳；戳一致才采信，否则回退到
        完整读回。因此"读回 19 MB 取 4 KB 元数据"不再发生在稳态路径上。
        """
        sidecar = self._read_metadata_sidecar()
        if sidecar is not None:
            return sidecar
        # T27：侧车缺失（例如另一个进程刚写过、或侧车被删）时，先用**分片索引
        # 的清单**（约 4 KB）给出同样的元数据，仍然不必读回 19 MB。
        from_index = self._metadata_from_index(self.active_path)
        if from_index is not None:
            return from_index
        with self._lock:
            active = self._read_valid(self.active_path, expected_kind="active")
            if active is None:
                return {}
            return dict(active.get("metadata", {}))

    def read_governed_memory_declaration(self) -> dict[str, Any]:
        """Return the checkpoint's declared governed-memory archive block (T28).

        The subject checkpoint declares where its governed-memory receipt
        archive lives and what its chain head is.  The runtime reads that
        declaration before opening the archive, so a restart can prove it
        re-opened exactly the archive the checkpoint acknowledged (a missing
        or shortened chain is a hard refusal, exactly as T17 does for the
        subject evidence archive).  ``{}`` means the checkpoint predates T28 or
        declares no archive, in which case no expectation is imposed.
        """
        metadata = self.read_active_metadata()
        block = metadata.get("governed_memory_retention")
        if not isinstance(block, Mapping):
            return {}
        records = block.get("records")
        head_sha = block.get("head_sha256")
        if type(records) is not int or records < 0:
            return {}
        if head_sha is not None and (not isinstance(head_sha, str)
                                     or len(head_sha) != 64):
            return {}
        if records == 0 or head_sha is None:
            return {}
        return {"records": records, "head_sha256": head_sha}

    # ------------------------------------------------------------ 只读核验（验收）

    def validate_readonly(self) -> SubjectStateValidation:
        """Validate both durable slots and their declared archives read-only.

        A single report per slot separates three facts the recovery path blends
        together: whether the active checkpoint is valid by itself, whether the
        best checkpoint is valid by itself, and whether each checkpoint's
        declared durable archive is intact.  A corrupt active is reported as
        ``active.status == "invalid"`` with ``active_rejected`` set and
        ``fallback_to_best``/``load_would_restore`` describing what the current
        writer path would do, so a fallback can never make it read as a
        successful active recovery.

        Guarantees and limits:

        * no write of any kind -- no directory, sidecar, index, archive or
          repair is created, truncated or replaced; the recovery ``load`` path
          is never called, because it may create or truncate a declared
          archive;
        * ``valid`` is strict: envelope, core snapshot and declared archive
          verified.  ``repairable`` (only an incomplete final archive record)
          is never counted as strictly valid; it records that recovery needs a
          repair write this pass refuses to perform;
        * a slot whose file changes during the read is reported ``unstable``
          and never accepted;
        * ``load_would_restore`` is a prediction of the current writer path, not
          a real restart, and a load-compatible checkpoint is not evidence that
          restart behavior or retention was preserved (``scope``).
        """
        with self._lock:
            active = self._validate_slot("active", self.active_path)
            best = self._validate_slot("best", self.best_path)
        if active.restore_predicted:
            restore = "active"
            chosen: CheckpointValidation | None = active
        elif best.restore_predicted:
            restore = "best"
            chosen = best
        else:
            restore = "none"
            chosen = None
        return SubjectStateValidation(
            schema=READONLY_SCHEMA,
            active=active,
            best=best,
            load_would_restore=restore,
            fallback_to_best=restore == "best",
            active_rejected=not active.restore_predicted,
            repair_required_on_restore=bool(chosen is not None
                                            and chosen.repair_required),
            creation_required_on_restore=bool(chosen is not None
                                              and chosen.creation_required),
            unstable=any(slot.status == "unstable" or not slot.stable
                         for slot in (active, best)),
            read_only=True,
            scope=READONLY_SCOPE)

    def _validate_slot(self, slot: str, path: Path) -> CheckpointValidation:
        """Verify one slot exactly as its reader would, but without any write.

        ``stamp_before``/``stamp_after`` cover the **complete** slot validation,
        the archive scan included: a checkpoint replaced while its declared
        archive is being verified must not be accepted, and a slot whose file
        changes during a failed read is ``unstable`` rather than quietly
        "missing" or "invalid".
        """
        stamp_before = self._file_stamp(path)
        read = self._checkpoint_read(path, expected_kind=slot, validate_core=True)
        read_stamp = self._file_stamp(path)
        read_stable = stamp_before == read_stamp
        if read.payload is None:
            status = read.status if read_stable else "unstable"
            reason = read.reason if read_stable else (
                "checkpoint file changed during the read-only validation; "
                "the read is not accepted")
            return CheckpointValidation(
                slot=slot, path=str(path), exists=stamp_before is not None,
                status=status, valid=False, restore_predicted=False,
                repair_required=False, creation_required=False,
                reason=reason, loaded_via_index=False,
                generation=None, revision=None, metadata={},
                stable=read_stable, stamp_before=stamp_before,
                stamp_after=read_stamp,
                archive_status="unchecked", archive_checked=False,
                archive_path=None, archive_declared_records=None,
                archive_declared_head_sha256=None, archive_verified_records=None,
                archive_verified_head_sha256=None, archive_valid=None,
                archive_repairable=False, archive_error=None,
                archive_verification=None)
        core = read.core
        if core is None:  # index path: the core was validated inside the read
            core = AdaptiveCore.from_dict(read.payload["core"])
        archive = self._archive_readonly(core)
        # Sample the stamp only after the archive verification, so the
        # comparison covers the whole slot and not just the envelope read.
        stamp_after = self._file_stamp(path)
        stable = stamp_before == stamp_after
        status = "valid"
        reason = read.reason
        if not stable:
            status = "unstable"
            reason = ("checkpoint file changed during the read-only validation; "
                      "the read is not accepted")
        elif archive.status == "invalid":
            status = "invalid"
            reason = f"declared durable archive rejected: {archive.error}"
        elif archive.status == "unstable":
            status = "unstable"
            reason = archive.error or "declared durable archive changed during validation"
        elif archive.status == "repairable":
            status = "repairable"
            reason = ("declared durable archive has an incomplete final record; "
                      "recovery requires a repair write this read-only pass "
                      f"refuses to perform ({archive.error})")
        return CheckpointValidation(
            slot=slot, path=str(path), exists=True, status=status,
            valid=status == "valid", restore_predicted=status in {"valid", "repairable"},
            repair_required=status == "repairable",
            creation_required=status == "valid" and archive.status == "absent",
            reason=reason, loaded_via_index=read.via_index,
            generation=int(read.payload["generation"]),
            revision=int(read.payload["revision"]),
            metadata=dict(read.payload.get("metadata", {})),
            stable=stable, stamp_before=stamp_before, stamp_after=stamp_after,
            archive_status=archive.status, archive_checked=archive.checked,
            archive_path=archive.path,
            archive_declared_records=archive.declared_records,
            archive_declared_head_sha256=archive.declared_head_sha256,
            archive_verified_records=archive.verified_records,
            archive_verified_head_sha256=archive.verified_head_sha256,
            archive_valid=(None if archive.status in {"none", "absent"}
                           else archive.status == "valid"),
            archive_repairable=archive.status == "repairable",
            archive_error=archive.error,
            archive_verification=archive.verification)

    def _archive_readonly(self, core: AdaptiveCore) -> _ArchiveRead:
        """Verify a checkpoint's declared durable archive without writing.

        ``AdaptiveCore.verify_archive`` is the runtime recovery path: it opens
        the archive with ``create=True, auto_recover_torn_tail=True``, which may
        create the archive directory/file and truncate an incomplete final
        record.  Read-only validation reuses the same primitive
        (``EvidenceArchive``) in its true ``read_only=True`` mode: the file is
        opened with an ``rb`` handle, no directory or file is ever created, no
        torn tail is truncated and every write entry point refuses.  The chain,
        the declared record count and the declared head are therefore checked
        exactly as the runtime checks them, with no reliance on a pre-check that
        another process could race.

        The only path check left is a classification after a rejected open: a
        declared count of zero with no archive file means the checkpoint has not
        written any durable record yet (``absent``, nothing was lost), while a
        declared count above zero with no file is lost evidence (``invalid``).
        """
        state = core.archive_status()
        raw_path = state.get("archive_path")
        if raw_path is None:
            return _ArchiveRead("none", None, None, None, None, None, False)
        declared_records = int(state.get("archived_records") or 0)
        declared_head = state.get("archived_head_sha256")
        archive_path = Path(str(raw_path))
        stamp_before = self._file_stamp(archive_path)
        archive = None
        try:
            archive = EvidenceArchive(
                str(archive_path), core_id=core.core_id, create=False,
                expect_records=declared_records,
                expect_head_sha256=declared_head,
                auto_recover_torn_tail=False, read_only=True)
            verification = archive.verify()
            status = "valid"
            error = None
        except AdaptiveArchiveTornTailError as exc:
            status = "repairable"
            error = (f"{type(exc).__name__}: {exc}; the runtime recovery path "
                     "would truncate the incomplete final record")
            verification = None
        except AdaptiveArchiveError as exc:
            verification = None
            if not archive_path.exists():
                if declared_records == 0:
                    return _ArchiveRead("absent", None, None, 0, None,
                                        str(archive_path), True, stamp_before,
                                        self._file_stamp(archive_path))
                status = "invalid"
                error = (f"declared durable archive is missing ({archive_path}); "
                         f"the checkpoint declares {declared_records} record(s)")
            else:
                status = "invalid"
                error = f"{type(exc).__name__}: {exc}"
        except (OSError, ValueError, TypeError) as exc:
            status = "invalid"
            error = f"{type(exc).__name__}: {exc}"
            verification = None
        finally:
            if archive is not None:
                try:
                    archive.close()
                except (OSError, ValueError, TypeError):
                    pass
        stamp_after = self._file_stamp(archive_path)
        if status in {"valid", "repairable"} and stamp_before != stamp_after:
            status = "unstable"
            error = ("declared durable archive changed during the read-only "
                     "validation; the verification is not accepted")
            verification = None
        return _ArchiveRead(
            status, error,
            None if verification is None else dict(verification.to_dict()),
            declared_records, declared_head, str(archive_path), True,
            stamp_before, stamp_after,
            None if verification is None else int(verification.records),
            None if verification is None else verification.last_record_sha256)

    # ------------------------------------------------------------ 侧车（小索引）

    def _metadata_sidecar_path(self) -> Path:
        return self.active_path.with_name(self.active_path.name + ".metadata.json")

    def _best_progress_sidecar_path(self) -> Path:
        return self.best_path.with_name(self.best_path.name + ".progress.json")

    @staticmethod
    def _file_stamp(path: Path) -> tuple[int, int, int] | None:
        try:
            stat = path.stat()
        except OSError:
            return None
        return (int(getattr(stat, "st_ino", 0)), int(stat.st_size),
                int(stat.st_mtime_ns))

    @staticmethod
    def _read_sidecar(path: Path, stamp: tuple[int, int, int]) -> Mapping[str, Any] | None:
        try:
            payload = json.loads(path.read_bytes())
        except (OSError, json.JSONDecodeError, ValueError, TypeError):
            return None
        if not isinstance(payload, Mapping) or payload.get("schema") != SIDECAR_SCHEMA:
            return None
        raw_stamp = payload.get("stamp")
        if not isinstance(raw_stamp, (list, tuple)) or tuple(
                int(value) for value in raw_stamp) != stamp:
            return None
        return payload

    def _read_metadata_sidecar(self) -> dict[str, Any] | None:
        """Return the sidecar metadata only when it provably matches the file.

        读取顺序是"先取检查点戳、再读侧车"：写者总是**先**原子替换检查点、
        **后**替换侧车，因此戳一致时侧车必然描述的是本次读到的这份检查点；
        任何外部替换都会让戳不一致，于是这里返回 None，调用方回退到完整读回
        （失败闭合，绝不返回可能过期的值）。

        T38a：读侧车期间检查点仍可能被替换（侧车是小文件、读取很快但非原子）。
        因此读完后再校验一次当前文件的戳；不一致说明这份侧车已不再描述当前
        文件，同样回退。这样"侧车写失败留下的旧侧车"或"读途中被替换"都不可能
        冒充新权威。
        """
        stamp = self._file_stamp(self.active_path)
        if stamp is None:
            return None
        payload = self._read_sidecar(self._metadata_sidecar_path(), stamp)
        if payload is None:
            return None
        if self._file_stamp(self.active_path) != stamp:
            return None
        metadata = payload.get("metadata")
        if not isinstance(metadata, Mapping):
            return None
        return dict(metadata)

    def _read_best_progress(self) -> tuple[int, int] | None:
        """Return ``(revision, generation)`` declared by the best checkpoint."""
        stamp = self._file_stamp(self.best_path)
        if stamp is None:
            return None
        payload = self._read_sidecar(self._best_progress_sidecar_path(), stamp)
        if payload is not None and self._file_stamp(self.best_path) != stamp:
            # 读侧车期间 best 被替换：这份侧车已过期，回退到索引/完整读回。
            payload = None
        if payload is not None:
            revision, generation = payload.get("revision"), payload.get("generation")
            if type(revision) is int and type(generation) is int:
                return (revision, generation)
        from_index = self._progress_from_index(self.best_path)
        if from_index is not None:
            return from_index
        current = self._read_valid(self.best_path, expected_kind="best")
        if current is None:
            return None
        return (int(current["revision"]), int(current["generation"]))

    def _refresh_metadata_sidecar(self, metadata: Mapping[str, Any]) -> None:
        """刷新派生侧车；失败**计数但不冒泡**（T38a 失败隔离）。

        权威检查点此刻已经原子落盘。侧车只是索引：写失败只会让下一次
        `read_active_metadata` 因戳不一致回退到完整读回（结论相同），因此不得
        把派生写失败升级为权威写失败、更不能毒化检查点 worker。这里只吞
        `OSError`（文件写入域）；其它异常（例如元数据不可序列化）照旧向上抛，
        不掩盖程序错误。
        """
        stamp = self._file_stamp(self.active_path)
        if stamp is None:
            return
        try:
            self._write_sidecar(self._metadata_sidecar_path(),
                                {"schema": SIDECAR_SCHEMA, "stamp": list(stamp),
                                 "metadata": dict(metadata)},
                                stats=self._sidecar_replace_stats)
        except OSError:
            pass

    def _refresh_best_progress_sidecar(self, revision: int, generation: int) -> None:
        """刷新 best 进度侧车；同样是派生索引，失败计数但不冒泡（T38a）。"""
        stamp = self._file_stamp(self.best_path)
        if stamp is None:
            return
        try:
            self._write_sidecar(self._best_progress_sidecar_path(),
                                {"schema": SIDECAR_SCHEMA, "stamp": list(stamp),
                                 "revision": int(revision),
                                 "generation": int(generation)},
                                stats=self._sidecar_replace_stats)
        except OSError:
            pass

    def _write_sidecar(self, path: Path, payload: Mapping[str, Any], *,
                       stats: _ReplaceStats | None = None) -> None:
        """Atomically replace a small index file.

        不 fsync：侧车只是**索引**，丢失或损坏只会让下一次读取回退到完整读回
        （更慢但结论相同），因此不需要为它付出落盘代价。检查点本身仍然
        flush + fsync + 原子替换。T38a：替换走与权威检查点一致的有界重试，
        但调用方（派生写）对耗尽后的异常做失败隔离。
        """
        self._ensure_writable("write a derived sidecar/index")
        data = _canonical(payload) + b"\n"
        fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp",
                                         dir=str(path.parent))
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
                handle.flush()
            _replace_with_bounded_retry(temp_name, str(path), stats)
        finally:
            try:
                os.unlink(temp_name)
            except FileNotFoundError:
                pass

    def _envelope(self, core: AdaptiveCore, generation: int, kind: str,
                  *, metadata: Mapping[str, Any] | None = None) -> dict[str, Any]:
        if type(generation) is not int or generation < 0:
            raise ValueError("generation must be a non-negative integer")
        snapshot = core.to_dict()
        metadata = {} if metadata is None else dict(metadata)
        # Validate metadata at the persistence boundary so a bad plugin or
        # UI value cannot make a checkpoint unrecoverable.
        _canonical(metadata)
        body = {"schema": SCHEMA, "kind": kind, "generation": generation,
                "revision": core.revision, "core": snapshot,
                "core_sha256": _sha(snapshot), "metadata": metadata}
        return {**body, "snapshot_sha256": _sha(body)}

    def _envelope_chunks(self, snapshot: Mapping[str, Any], revision: int,
                         generation: int, kind: str,
                         *, metadata: Mapping[str, Any] | None = None,
                         chunk_bytes: int = CANONICAL_CHUNK_BYTES,
                         ) -> tuple[list[bytes], dict[str, Any]]:
        """Build the exact checkpoint bytes without any single long C call.

        Returns ``(chunks, info)`` where ``b"".join(chunks)`` is **byte-for-byte
        identical** to what `_envelope` + `_atomic_write` used to produce
        (including the trailing newline), and ``info`` carries the digests and
        the metadata for the sidecar.

        为什么这样拼装是精确的：规范化 JSON 在每个层级按键排序、用同一套分隔符，
        因此"整个信封的规范化字节"= 各部分规范化字节的**直接拼接**。核心快照
        只序列化一次，`core_sha256` 与 `snapshot_sha256` 都由这些字节增量算出，
        不再为了算哈希而把 19 MB 再序列化两遍。
        """
        if type(generation) is not int or generation < 0:
            raise ValueError("generation must be a non-negative integer")
        if type(revision) is not int or revision < 0:
            raise ValueError("revision must be a non-negative integer")
        metadata = {} if metadata is None else dict(metadata)
        _canonical(metadata)
        core_chunks = list(canonical_chunks(snapshot, chunk_bytes=chunk_bytes))
        core_digest = hashlib.sha256()
        for chunk in core_chunks:
            core_digest.update(chunk)
        core_sha256 = core_digest.hexdigest()
        metadata_bytes = _canonical(metadata)
        prefix = b'{"core":'
        middle = (b',"core_sha256":' + _canonical(core_sha256)
                  + b',"generation":' + _canonical(generation)
                  + b',"kind":' + _canonical(kind) + b',"metadata":')
        suffix = (b',"revision":' + _canonical(revision)
                  + b',"schema":' + _canonical(SCHEMA) + b'}')
        snapshot_digest = hashlib.sha256()
        for piece in (prefix, *core_chunks, middle, metadata_bytes, suffix):
            snapshot_digest.update(piece)
        snapshot_sha256 = snapshot_digest.hexdigest()
        tail = (b',"snapshot_sha256":' + _canonical(snapshot_sha256) + b'}\n')
        # 文件 = 信封正文（去掉闭合花括号）+ snapshot_sha256 + 闭合花括号 + 换行；
        # 正文本身（含闭合花括号）正是 snapshot_sha256 所覆盖的规范化字节。
        chunks = [prefix, *core_chunks, middle, metadata_bytes, suffix[:-1], tail]
        info = {"schema": SCHEMA, "kind": kind, "generation": generation,
                "revision": revision, "core_sha256": core_sha256,
                "snapshot_sha256": snapshot_sha256, "metadata": metadata}
        return chunks, info

    def _envelope_indexed(self, snapshot: Mapping[str, Any], revision: int,
                          generation: int, kind: str,
                          *, metadata: Mapping[str, Any] | None = None,
                          chunk_bytes: int = CANONICAL_CHUNK_BYTES,
                          shard_max_bytes: int = SHARD_MAX_BYTES,
                          ) -> tuple[list[bytes], dict[str, Any], dict[str, Any]]:
        """Build the exact checkpoint bytes **and** a verifiable shard map.

        Returns ``(chunks, info, manifest)``:

        * ``b"".join(chunks)`` 与 T26 的 `_envelope_chunks` **逐字节相同**
          （`tests/integration/test_t27_sharded_state.py` 在真实 19 MB 检查点上断言）；
        * ``manifest`` 记录每一段在文件里的**字节区间**与 sha256，以及信封的
          `core_sha256` / `snapshot_sha256`。

        **物理上仍是一份单文件**（与旧格式逐字节相同 → 归档链、旧读者、迁移策略
        全部不变），**逻辑上分片**：清单把核心切成若干 ≤ ``shard_max_bytes`` 的
        连续片段，读取时按片段 `pread` + `json.loads`，因此**不再有任何一次
        19 MB 的解析或重序列化**。清单缺失/损坏/戳不一致/摘要不符时一律回退到
        完整读回，结论与旧实现完全相同。
        """
        if type(generation) is not int or generation < 0:
            raise ValueError("generation must be a non-negative integer")
        if type(revision) is not int or revision < 0:
            raise ValueError("revision must be a non-negative integer")
        if not isinstance(snapshot, Mapping):
            raise ValueError("core snapshot must be a mapping")
        if not isinstance(shard_max_bytes, int) or shard_max_bytes <= 0:
            raise ValueError("shard_max_bytes must be a positive integer")
        metadata = {} if metadata is None else dict(metadata)
        _canonical(metadata)

        prefix = b'{"core":'
        metadata_bytes = _canonical(metadata)
        suffix = (b',"revision":' + _canonical(revision)
                  + b',"schema":' + _canonical(SCHEMA) + b'}')

        file_chunks: list[bytes] = [prefix]
        buffer: list[bytes] = []
        # offset 从 prefix 之后开始计（prefix 直接进了 file_chunks，不过 emit）。
        state = {"buffered": 0, "offset": len(prefix), "core_bytes": 0,
                 "max_item_bytes": 0}
        core_digest = hashlib.sha256()
        body_digest = hashlib.sha256()
        body_digest.update(prefix)
        sections: list[dict[str, Any]] = []

        def emit(blob: bytes) -> None:
            state["offset"] += len(blob)
            body_digest.update(blob)
            buffer.append(blob)
            state["buffered"] += len(blob)
            if state["buffered"] >= chunk_bytes:
                file_chunks.append(b"".join(buffer))
                buffer.clear()
                state["buffered"] = 0

        def add_core(blob: bytes) -> None:
            core_digest.update(blob)
            state["core_bytes"] += len(blob)
            emit(blob)

        def add_section(key: str, kind_name: str, payload: bytes) -> None:
            sections.append({"key": key, "kind": kind_name,
                             "offset": state["offset"], "bytes": len(payload),
                             "sha256": hashlib.sha256(payload).hexdigest()})
            add_core(payload)

        add_core(b"{")
        first_key = True
        for key in sorted(snapshot):
            if not isinstance(key, str):
                raise AdaptiveValidationError(
                    "canonical serialization requires string mapping keys")
            if not first_key:
                add_core(b",")
            first_key = False
            add_core(_canonical(key) + b":")
            value = snapshot[key]
            if isinstance(value, (list, tuple)) and len(value) > 0:
                add_core(b"[")
                pending: list[bytes] = []
                pending_bytes = 0
                for item in value:
                    item_bytes = canonical_item_bytes(item, chunk_bytes=chunk_bytes)
                    if len(item_bytes) > state["max_item_bytes"]:
                        state["max_item_bytes"] = len(item_bytes)
                    extra = len(item_bytes) + (1 if pending else 0)
                    if pending and pending_bytes + extra > shard_max_bytes:
                        add_section(key, "list", b",".join(pending))
                        pending = []
                        pending_bytes = 0
                        add_core(b",")
                    pending.append(item_bytes)
                    pending_bytes += extra
                if pending:
                    add_section(key, "list", b",".join(pending))
                add_core(b"]")
            else:
                value_bytes = canonical_item_bytes(value, chunk_bytes=chunk_bytes)
                if len(value_bytes) > state["max_item_bytes"]:
                    state["max_item_bytes"] = len(value_bytes)
                add_section(key, "value", value_bytes)
        add_core(b"}")
        if buffer:
            file_chunks.append(b"".join(buffer))

        core_sha256 = core_digest.hexdigest()
        middle = (b',"core_sha256":' + _canonical(core_sha256)
                  + b',"generation":' + _canonical(generation)
                  + b',"kind":' + _canonical(kind) + b',"metadata":')
        body_digest.update(middle)
        body_digest.update(metadata_bytes)
        body_digest.update(suffix)
        snapshot_sha256 = body_digest.hexdigest()
        tail = (b',"snapshot_sha256":' + _canonical(snapshot_sha256) + b'}\n')
        chunks = [*file_chunks, middle, metadata_bytes, suffix[:-1], tail]
        info = {"schema": SCHEMA, "kind": kind, "generation": generation,
                "revision": revision, "core_sha256": core_sha256,
                "snapshot_sha256": snapshot_sha256, "metadata": metadata}
        manifest = {
            "schema": INDEX_SCHEMA,
            "checkpoint_schema": SCHEMA,
            "kind": kind,
            "generation": generation,
            "revision": revision,
            "metadata": metadata,
            "metadata_offset": len(prefix) + state["core_bytes"] + len(middle),
            "metadata_bytes": len(metadata_bytes),
            "core_offset": len(prefix),
            "core_bytes": state["core_bytes"],
            "body_bytes": (len(prefix) + state["core_bytes"] + len(middle)
                           + len(metadata_bytes) + len(suffix)),
            "core_sha256": core_sha256,
            "snapshot_sha256": snapshot_sha256,
            "core_keys": sorted(snapshot),
            "shard_max_bytes": shard_max_bytes,
            "max_shard_bytes": max((int(item["bytes"]) for item in sections),
                                   default=0),
            "max_item_bytes": state["max_item_bytes"],
            "sections": sections,
        }
        return chunks, info, manifest

    # ------------------------------------------------------------ 分片索引（派生）

    def _index_path(self, path: Path) -> Path:
        return path.with_name(path.name + ".index.json")

    def _load_index_manifest(self, path: Path) -> Mapping[str, Any] | None:
        """Return the manifest only when it provably describes this exact file."""
        stamp = self._file_stamp(path)
        if stamp is None:
            return None
        try:
            payload = json.loads(self._index_path(path).read_bytes())
        except (OSError, json.JSONDecodeError, ValueError, TypeError):
            return None
        if not isinstance(payload, Mapping) or payload.get("schema") != INDEX_SCHEMA:
            return None
        raw_stamp = payload.get("stamp")
        if not isinstance(raw_stamp, (list, tuple)) or tuple(
                int(value) for value in raw_stamp) != stamp:
            return None
        return payload

    def _metadata_from_index(self, path: Path) -> dict[str, Any] | None:
        manifest = self._load_index_manifest(path)
        if manifest is None:
            return None
        metadata = manifest.get("metadata")
        if not isinstance(metadata, Mapping):
            return None
        return dict(metadata)

    def _progress_from_index(self, path: Path) -> tuple[int, int] | None:
        manifest = self._load_index_manifest(path)
        if manifest is None:
            return None
        revision, generation = manifest.get("revision"), manifest.get("generation")
        if type(revision) is int and type(generation) is int:
            return (revision, generation)
        return None

    def _write_index(self, path: Path, manifest: Mapping[str, Any]) -> None:
        """Write the derived shard map after the checkpoint is durable.

        失败**不会**影响检查点本身（它已经 flush + fsync + 原子替换），但会**计数**
        并保留最后一条错误（`index_report()`），因此不是"静默丢弃"。清单不 fsync：
        它只是索引，损坏/缺失只会让下一次读取回退到完整读回（更慢、结论相同）。
        """
        try:
            stamp = self._file_stamp(path)
            if stamp is None:
                return
            body = dict(manifest)
            body["stamp"] = list(stamp)
            self._write_sidecar(self._index_path(path), body,
                                stats=self._sidecar_replace_stats)
            self._index_writes += 1
            self._index_last_shards = len(manifest.get("sections") or ())
            self._index_last_max_shard_bytes = int(manifest.get("max_shard_bytes", 0))
        except Exception as exc:  # 派生索引不得让持久化失败；但必须如实计数
            self._index_write_failures += 1
            self._index_last_error = f"{type(exc).__name__}: {exc}"

    def _read_via_index(self, path: Path, *, expected_kind: str,
                        validate_core: bool = True) -> Mapping[str, Any] | None:
        """Rebuild the checkpoint through the shard index, or ``None`` to fall back.

        验证链（任一不满足即回退到完整读回，绝不返回可能过期的值）：

        1. 清单的 `(inode, size, mtime_ns)` 戳必须等于当前文件；
        2. 每一段的文件字节区间 sha256 必须等于清单声明的 sha256；
        3. 用这些字节**增量**重算 `core_sha256`（= 旧实现 `_sha(payload["core"])`
           的逐字节等价）与 `snapshot_sha256`（= 旧实现 `_sha(body)` 的逐字节等价），
           必须与清单一致；
        4. 文件尾部的 `snapshot_sha256` 必须与清单一致（清单不能自说自话）；
        5. 元数据字节区间必须等于 `_canonical(清单里的 metadata)`。
        """
        manifest = self._load_index_manifest(path)
        if manifest is None:
            self._index_misses += 1
            return None
        try:
            payload = self._assemble_from_index(path, manifest,
                                                expected_kind=expected_kind)
            if payload is None:
                self._index_rejections += 1
                return None
            if validate_core:
                core = AdaptiveCore.from_dict(payload["core"])
                if core.revision != payload["revision"]:
                    self._index_rejections += 1
                    return None
            self._index_reads += 1
            return payload
        except (OSError, json.JSONDecodeError, AdaptiveValidationError, ValueError,
                TypeError, KeyError, OverflowError):
            self._index_rejections += 1
            return None

    def _assemble_from_index(self, path: Path, manifest: Mapping[str, Any], *,
                             expected_kind: str) -> Mapping[str, Any] | None:
        if manifest.get("checkpoint_schema") != SCHEMA:
            return None
        kind = manifest.get("kind")
        generation = manifest.get("generation")
        revision = manifest.get("revision")
        if kind != expected_kind:
            return None
        if type(generation) is not int or generation < 0:
            return None
        if type(revision) is not int or revision < 0:
            return None
        metadata = manifest.get("metadata")
        if not isinstance(metadata, Mapping):
            return None
        metadata_bytes = _canonical(metadata)
        if int(manifest.get("metadata_bytes", -1)) != len(metadata_bytes):
            return None
        sections = manifest.get("sections")
        core_keys = manifest.get("core_keys")
        if not isinstance(sections, list) or not isinstance(core_keys, list):
            return None
        grouped: dict[str, list[Mapping[str, Any]]] = {}
        for entry in sections:
            if not isinstance(entry, Mapping):
                return None
            grouped.setdefault(str(entry.get("key")), []).append(entry)
        if list(grouped) != list(core_keys):
            return None

        prefix = b'{"core":'
        middle = (b',"core_sha256":' + _canonical(manifest["core_sha256"])
                  + b',"generation":' + _canonical(generation)
                  + b',"kind":' + _canonical(kind) + b',"metadata":')
        suffix = (b',"revision":' + _canonical(revision)
                  + b',"schema":' + _canonical(SCHEMA) + b'}')
        core_digest = hashlib.sha256()
        body_digest = hashlib.sha256()
        body_digest.update(prefix)
        core: dict[str, Any] = {}
        core_total = 0

        def update_core(blob: bytes) -> None:
            nonlocal core_total
            core_digest.update(blob)
            body_digest.update(blob)
            core_total += len(blob)

        def take(handle, entry: Mapping[str, Any]) -> bytes | None:
            offset = int(entry.get("offset", -1))
            size = int(entry.get("bytes", -1))
            if offset < 0 or size < 0:
                return None
            handle.seek(offset)
            blob = handle.read(size)
            if len(blob) != size:
                return None
            if hashlib.sha256(blob).hexdigest() != entry.get("sha256"):
                return None
            return blob

        tail = (b',"snapshot_sha256":' + _canonical(str(manifest.get("snapshot_sha256")))
                + b'}\n')
        # T39：**只读句柄只在纯 I/O 期间保持打开**，解析一律在文件关闭之后做。
        # 旧实现把逐段 `json.loads`（17.8 MB 检查点实测数百毫秒）留在
        # `with open(...)` 内部，读方在整个解析期间持有检查点文件；Windows 上这
        # 会让写入方的 `os.replace` 直接 Access Denied（真机 `data/live-pilot-13`
        # 实测重试耗尽）。判定顺序、接受条件与回退结论与旧实现逐条相同。
        plan: list[tuple[str, str, list[bytes]]] = []
        with open(path, "rb") as handle:
            for key in core_keys:
                entries = grouped[key]
                kind_name = entries[0].get("kind")
                if kind_name not in ("value", "list"):
                    return None
                blobs: list[bytes] = []
                for entry in entries:
                    blob = take(handle, entry)
                    if blob is None:
                        return None
                    blobs.append(blob)
                plan.append((str(key), kind_name, blobs))
            handle.seek(int(manifest.get("metadata_offset", -1)))
            file_metadata = handle.read(len(metadata_bytes))
            handle.seek(int(manifest.get("body_bytes", -1)) - 1)
            file_tail = handle.read(len(tail))

        # 无句柄阶段：按旧实现的顺序重建摘要、解析并逐条校验。
        update_core(b"{")
        first = True
        for key, kind_name, blobs in plan:
            if not first:
                update_core(b",")
            first = False
            update_core(_canonical(key) + b":")
            if kind_name == "list":
                update_core(b"[")
            assembled: list[Any] = []
            single: Any = None
            for position, blob in enumerate(blobs):
                if position:
                    update_core(b",")
                update_core(blob)
                if kind_name == "list":
                    part = json.loads(b"[" + blob + b"]")
                    if not isinstance(part, list):
                        return None
                    assembled.extend(part)
                else:
                    single = json.loads(blob)
            if kind_name == "list":
                update_core(b"]")
                core[key] = assembled
            else:
                core[key] = single
        update_core(b"}")
        if core_total != int(manifest.get("core_bytes", -1)):
            return None
        if core_digest.hexdigest() != manifest.get("core_sha256"):
            return None
        if file_metadata != metadata_bytes:
            return None
        body_digest.update(middle)
        body_digest.update(metadata_bytes)
        body_digest.update(suffix)
        snapshot_sha256 = manifest.get("snapshot_sha256")
        if body_digest.hexdigest() != snapshot_sha256:
            return None
        size = os.path.getsize(path)
        # 文件 = 正文（去掉闭合花括号）+ 尾部（snapshot_sha256 + 闭合花括号 + 换行）
        if size != int(manifest.get("body_bytes", -1)) - 1 + len(tail):
            return None
        if file_tail != tail:
            return None
        return {"schema": SCHEMA, "kind": kind, "generation": generation,
                "revision": revision, "core": core,
                "core_sha256": manifest["core_sha256"],
                "snapshot_sha256": manifest["snapshot_sha256"],
                "metadata": dict(metadata)}

    def _read_valid(self, path: Path, *, expected_kind: str, validate_core: bool = True) -> Mapping[str, Any] | None:
        """Strictly read one slot; ``None`` when it is missing or rejected.

        Historical wrapper around :meth:`_checkpoint_read` so every existing
        caller keeps the exact behavior.  The reason-carrying variant is what
        the read-only validation reports, and both go through one algorithm:
        the parsing and validation rules are never duplicated.
        """
        return self._checkpoint_read(path, expected_kind=expected_kind,
                                     validate_core=validate_core).payload

    def _checkpoint_read(self, path: Path, *, expected_kind: str,
                         validate_core: bool = True) -> _CheckpointRead:
        """Read, parse and validate one checkpoint, carrying the reject reason.

        Order and acceptance are the historical ones: the derived shard index is
        tried first (a miss, a rejection or any doubt falls back), then the
        complete file is parsed and validated -- schema/kind/field set, digests,
        metadata canonicality and, when ``validate_core`` is set, the core
        snapshot itself including its declared revision.
        """
        self._last_read_used_index = False
        indexed = self._read_via_index(path, expected_kind=expected_kind,
                                       validate_core=validate_core)
        if indexed is not None:
            self._last_read_used_index = True
            return _CheckpointRead(indexed, "valid",
                                   "checkpoint verified through the shard index",
                                   via_index=True)
        if not path.exists():
            return _CheckpointRead(None, "missing",
                                   "checkpoint file does not exist")
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, ValueError, TypeError) as exc:
            return _CheckpointRead(
                None, "invalid",
                f"checkpoint is unreadable ({type(exc).__name__}: {exc})")
        try:
            required = {"schema", "kind", "generation", "revision", "core",
                        "core_sha256", "snapshot_sha256", "metadata"}
            legacy_required = required - {"metadata"}
            if not isinstance(payload, Mapping) or (
                set(payload) != required and set(payload) != legacy_required
            ):
                return _CheckpointRead(None, "invalid",
                                       "checkpoint fields do not match the schema")
            schema = payload["schema"]
            if schema not in {SCHEMA, LEGACY_SCHEMA} or payload["kind"] != expected_kind:
                return _CheckpointRead(
                    None, "invalid",
                    f"checkpoint schema/kind does not match the {expected_kind!r} slot")
            if schema == SCHEMA and set(payload) != required:
                return _CheckpointRead(None, "invalid",
                                       "checkpoint fields do not match the schema")
            if schema == LEGACY_SCHEMA and set(payload) != legacy_required:
                return _CheckpointRead(None, "invalid",
                                       "checkpoint fields do not match the schema")
            body = {key: payload[key] for key in payload if key != "snapshot_sha256"}
            if type(payload["generation"]) is not int or payload["generation"] < 0:
                return _CheckpointRead(None, "invalid",
                                       "checkpoint generation is invalid")
            if type(payload["revision"]) is not int or payload["revision"] < 0:
                return _CheckpointRead(None, "invalid",
                                       "checkpoint revision is invalid")
            if payload["core_sha256"] != _sha(payload["core"]):
                return _CheckpointRead(None, "invalid",
                                       "core digest does not match the snapshot")
            metadata = payload.get("metadata", {})
            if not isinstance(metadata, Mapping):
                return _CheckpointRead(None, "invalid",
                                       "checkpoint metadata is not an object")
            _canonical(metadata)
            if payload["snapshot_sha256"] != _sha(body):
                return _CheckpointRead(
                    None, "invalid",
                    "snapshot digest does not match the checkpoint body")
            core = None
            if validate_core:
                core = AdaptiveCore.from_dict(payload["core"])
                if core.revision != payload["revision"]:
                    return _CheckpointRead(
                        None, "invalid",
                        "core revision does not match the checkpoint revision")
            return _CheckpointRead(payload, "valid",
                                   "checkpoint verified from the complete file",
                                   core=core)
        except AdaptiveValidationError as exc:
            return _CheckpointRead(
                None, "invalid",
                f"core snapshot rejected ({type(exc).__name__}: {exc})")
        except (OSError, json.JSONDecodeError, ValueError, TypeError, KeyError) as exc:
            return _CheckpointRead(
                None, "invalid",
                f"checkpoint rejected ({type(exc).__name__}: {exc})")

    @staticmethod
    def _atomic_write_chunks(path: Path, chunks: list[bytes], *,
                             stats: _ReplaceStats | None = None) -> None:
        """Atomically replace ``path`` with pre-serialized chunks.

        与 `_atomic_write` 的语义完全相同（临时文件 → flush → fsync → 原子替换），
        但以**大块二进制**写出，而不是让 `json.dump` 把 19 MB 拆成上千次小写：
        实测单次检查点写 18.9–37 s 墙钟（小写 + GIL 交接风暴）→ 19 次大块写 0.09 s。

        这里**不**显式 `sleep(0)`：块之间的 GIL 交还由解释器自己的切换量子
        完成（生产运行把它设为 0.5 ms），而每一块内部是纯 Python 循环 + 一个
        短 C 调用，因此单次持有 GIL 的量级是毫秒而不是百毫秒。

        T38a：最后的原子替换只对 Windows 5/32 共享冲突做**有界**重试（记账在
        `stats`）。耗尽即抛出，`path` 保持旧内容，失败闭合语义不变。
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp",
                                         dir=str(path.parent))
        try:
            with os.fdopen(fd, "wb") as handle:
                for chunk in chunks:
                    handle.write(chunk)
                handle.flush()
                os.fsync(handle.fileno())
            _replace_with_bounded_retry(temp_name, str(path), stats)
        finally:
            try:
                os.unlink(temp_name)
            except FileNotFoundError:
                pass

    @staticmethod
    def _atomic_write(path: Path, payload: Mapping[str, Any]) -> None:
        """Serialize ``payload`` canonically and replace ``path`` atomically."""
        SubjectStateStore._atomic_write_chunks(
            path, list(canonical_chunks(payload)) + [b"\n"])

    @staticmethod
    def _atomic_write_bytes(path: Path, data: bytes) -> None:
        """Atomically replace a **derived** index file (no fsync by design)."""
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp",
                                         dir=str(path.parent))
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
                handle.flush()
            _replace_with_bounded_retry(temp_name, str(path), None)
        finally:
            try:
                os.unlink(temp_name)
            except FileNotFoundError:
                pass


__all__ = ["SubjectStateStore", "SubjectStateLoad", "SCHEMA", "INDEX_SCHEMA",
           "SHARD_MAX_BYTES", "REPLACE_SCHEMA", "REPLACE_MAX_ATTEMPTS",
           "REPLACE_RETRY_BASE_SECONDS", "REPLACE_RETRY_FACTOR",
           "REPLACE_RETRY_MAX_SECONDS",
           "ERROR_ACCESS_DENIED", "ERROR_SHARING_VIOLATION",
           "READONLY_SCHEMA", "READONLY_SCOPE",
           "ReadOnlySubjectStateError", "CheckpointValidation",
           "SubjectStateValidation"]
