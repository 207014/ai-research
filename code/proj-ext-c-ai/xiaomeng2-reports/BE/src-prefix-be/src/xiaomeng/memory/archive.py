"""Durable archive for governed-memory receipts (T28).

治理记忆（governed memory）的**有界内存工作集 + 耐久归档**。

**为什么需要**

``LedgerBoundMemoryConsumer`` 把每一条已提交账本事件的 receipt 保存在内存里，
并且用 ``max_events`` 给这个集合封顶。生产运行到约 1024 次转移时 receipt 数达到
2048，``_synchronize_events`` 抛出 ``receipt capacity exceeded``；派生 flush
把它报成 ``durable snapshot worker failed``，运行**既不能收尾也不能重启**
（T25 实测，证据见 ``T25-尾延迟四项验收-20260909.md`` §3.4）。

这与 T17 修掉的 ``max_history=256`` 是同一类问题：一个固定数字封顶学习容量，
且封顶表现是**直接终止主体运行**。铁律第五节禁止这种上限，并规定"上限只能由
真实存储/算力预算决定，且必须可扩展"。

**正确形态（与 T17 完全一致）**

* 内存工作集**保持有界**（那是真实预算），但工作集满时**最旧**的 receipt 先被
  追加到耐久归档（write → flush → fsync），**成功之后**才从内存移除；
* 归档**只追加、永不重写**，因此一条 receipt **永远可以按它原来的 id（账本序号）
  寻址**；
* 归档是 **hash 链**（每条记录的 ``record_sha256`` 链到上一条），任何编辑、重排、
  删除或插入都会断链并被报为完整性错误；
* 归档**不可用时拒绝写入并明确终止**（失败闭合），**绝不**静默丢弃证据、也绝不
  降级成"无归档继续跑"；
* 归档路径**随数据根走**（``<data_root>/memory_archive/governance.archive.jsonl``），
  不写家目录、不写临时目录。

**复用既有接口，不另写一套**

本模块**不重新实现**归档：它直接使用 ``learning.adaptive_core.EvidenceArchive``
——项目里既有的、T3/T17 已验证的 append-only / hash 链 / fsync / 按原 id 寻址 /
``verify()`` 重新校验的归档原语。本模块只做三件薄薄的事：

1. 把 receipt 的 ``to_dict()`` 作为归档条目，用**账本序号**作为 ``record_id``；
2. 把 ``(store, record_id)`` 命名空间固定成 receipt 的命名空间；
3. 把 ``AdaptiveArchiveError`` 统一翻译成 ``MemoryConsumerError``，使失败闭合
   的语义在本模块内保持一致。
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping, Optional

from xiaomeng.learning.adaptive_core import (
    ArchiveReceipt as _ArchiveReceipt,
    ArchiveVerification as _ArchiveVerification,
    EvidenceArchive as _EvidenceArchive,
)

#: 归档目录/文件名：跟随数据根，与 T17 的 ``neural_archive/`` 同构。
ARCHIVE_DIRNAME = "memory_archive"
ARCHIVE_FILENAME = "governance.archive.jsonl"

#: receipt 在归档里的命名空间。归档原语按 ``(store, record_id)`` 建索引，
#: 治理记忆只有一种条目，因此命名空间固定。
RECEIPT_STORE = "governed_receipts"


class MemoryArchiveError(RuntimeError):
    """治理记忆归档不可用：拒绝写入并失败闭合（绝不静默丢弃证据）。"""


def default_receipt_archive_path(
        data_root: os.PathLike[str] | str) -> Path:
    """Return the canonical governed-memory archive path under one data root."""
    return Path(data_root) / ARCHIVE_DIRNAME / ARCHIVE_FILENAME


def _archive_error(exc: BaseException) -> "MemoryArchiveError":
    return MemoryArchiveError(
        f"governed-memory durable archive is unavailable ({type(exc).__name__}: "
        f"{exc}); the write is refused and no evidence was dropped")


class GovernedReceiptArchive:
    """Append-only, hash-chained, fsync'd archive of governed-memory receipts.

    One owner per path: the archive primitive keeps an in-memory index and a
    size watermark, so opening the same file twice would make one writer refuse
    ("archive changed outside this instance").  The store owns this object and
    hands it to the consumer; nothing else opens the file.
    """

    def __init__(self, path: os.PathLike[str] | str, *, core_id: str,
                 create: bool = True,
                 expect_records: Optional[int] = None,
                 expect_head_sha256: Optional[str] = None,
                 auto_recover_torn_tail: bool = True) -> None:
        try:
            self.path = os.fsdecode(os.fspath(path))
        except TypeError as exc:
            raise MemoryArchiveError(
                "governed-memory archive path must be path-like") from exc
        self.core_id = core_id
        try:
            self._archive = _EvidenceArchive(
                self.path, core_id=core_id, create=create,
                expect_records=expect_records,
                expect_head_sha256=expect_head_sha256,
                auto_recover_torn_tail=auto_recover_torn_tail)
        except BaseException as exc:
            raise _archive_error(exc) from exc

    # -- read-only state -----------------------------------------------------
    @property
    def records(self) -> int:
        return self._archive.count

    @property
    def last_record_sha256(self) -> Optional[str]:
        return self._archive.last_record_sha256

    @property
    def size_bytes(self) -> int:
        return self._archive.size_bytes

    @property
    def torn_tail_recovered(self) -> bool:
        return self._archive.torn_tail_recovered

    def status(self) -> dict[str, Any]:
        """Non-destructive archive diagnostics (no full chain scan)."""
        return {
            "path": self.path,
            "store": RECEIPT_STORE,
            "records": self._archive.count,
            "last_record_sha256": self._archive.last_record_sha256,
            "size_bytes": self._archive.size_bytes,
            "torn_tail_recovered": self._archive.torn_tail_recovered,
        }

    # -- append --------------------------------------------------------------
    def append_receipts(self, entries: Any) -> _ArchiveReceipt:
        """Append ``((sequence, receipt_dict), ...)`` as one fsync'd batch.

        The batch is durable (write → flush → fsync) before this returns, so a
        caller that removes its in-memory copy afterwards can never lose a
        receipt.  Any failure raises ``MemoryArchiveError`` and the caller must
        refuse the whole write.
        """
        batch = tuple(entries)
        if not batch:
            raise MemoryArchiveError("archive append requires at least one receipt")
        prepared: list[tuple[str, str, Mapping[str, Any]]] = []
        for sequence, entry in batch:
            if type(sequence) is not int or sequence < 1:
                raise MemoryArchiveError(
                    "archive receipt sequence must be a positive integer")
            if not isinstance(entry, Mapping):
                raise MemoryArchiveError("archive receipt entry must be a mapping")
            prepared.append((RECEIPT_STORE, str(sequence), dict(entry)))
        try:
            return self._archive.append(prepared)
        except BaseException as exc:
            raise _archive_error(exc) from exc

    # -- read ----------------------------------------------------------------
    def read_receipt(self, sequence: int) -> Optional[Mapping[str, Any]]:
        """Return one archived receipt by its original ledger sequence."""
        if type(sequence) is not int or sequence < 1:
            return None
        try:
            return self._archive.read(str(sequence), RECEIPT_STORE)
        except BaseException as exc:
            raise _archive_error(exc) from exc

    def has_receipt(self, sequence: int) -> bool:
        if type(sequence) is not int or sequence < 1:
            return False
        try:
            return self._archive.has(str(sequence), RECEIPT_STORE)
        except BaseException as exc:
            raise _archive_error(exc) from exc

    def replay(self) -> tuple[Mapping[str, Any], ...]:
        """Every archived record in chain order after a full re-verification."""
        try:
            return self._archive.replay()
        except BaseException as exc:
            raise _archive_error(exc) from exc

    def verify(self) -> _ArchiveVerification:
        """Re-read and re-hash the complete chain; raise on tamper or torn tail."""
        try:
            return self._archive.verify()
        except BaseException as exc:
            raise _archive_error(exc) from exc

    def close(self) -> None:
        try:
            self._archive.close()
        except BaseException as exc:
            raise _archive_error(exc) from exc


__all__ = [
    "ARCHIVE_DIRNAME",
    "ARCHIVE_FILENAME",
    "GovernedReceiptArchive",
    "MemoryArchiveError",
    "RECEIPT_STORE",
    "default_receipt_archive_path",
]
