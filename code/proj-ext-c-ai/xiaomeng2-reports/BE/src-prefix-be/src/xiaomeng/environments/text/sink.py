# -*- coding: utf-8 -*-
"""产出汇聚处：主体产出的符号**只追加**写入，已有内容一字不改。

**铁律**

- 追加模式（``open(path, "ab")``）是唯一写路径：本模块没有写覆盖、没有截断、
  没有改写既有字节的接口；
- 每次追加写一条规范记录（一行 JSON），记录自带的哈希链把"第几条、写了什么、
  上一条是什么"绑成可复算的身份：任何一方重读文件都能独立重算出同一条链，
  因此"主体到底产出了什么符号序列"不依赖内存里的说法；
- 打开时记录已有内容的**前缀事实**（字节数 + 前缀摘要）；`prefix_unchanged()`
  可以随时重算并核对"追加没有改动既有内容"；
- 记录不合法（缺字段、链断、哈希不符）时**失败闭合**：拒绝在该汇聚处继续追加，
  绝不"修一修继续写"。
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

__all__ = [
    "SINK_RECORD_SCHEMA",
    "SinkChainReport",
    "SinkRecord",
    "SymbolSink",
    "SymbolSinkError",
]

SINK_RECORD_SCHEMA = "text-symbol-append-v1"
GENESIS_DIGEST = "0" * 64


class SymbolSinkError(RuntimeError):
    """产出汇聚处无法诚实工作（路径不可写、既有内容损坏、链不成立）：拒绝。"""


def _canonical_bytes(document: dict[str, Any]) -> bytes:
    return json.dumps(document, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def record_digest(document: dict[str, Any]) -> str:
    """一条记录的内容摘要（**可复算**：任何人拿同一份字段都能重算出它）。"""
    return hashlib.sha256(_canonical_bytes(document)).hexdigest()


@dataclass(frozen=True)
class SinkRecord:
    """一条产出记录（读盘得到的事实，不是内存说法）。"""

    index: int
    action_id: str
    code_point: int
    previous_sha256: str
    record_sha256: str
    byte_offset: int
    byte_length: int

    @property
    def content_document(self) -> dict[str, Any]:
        """参与摘要计算的规范字段（读盘记录据此独立重算）。"""
        return {
            "schema": SINK_RECORD_SCHEMA,
            "index": self.index,
            "action_id": self.action_id,
            "code_point": self.code_point,
            "previous_sha256": self.previous_sha256,
        }

    def verify(self) -> bool:
        return record_digest(self.content_document) == self.record_sha256


@dataclass(frozen=True)
class SinkChainReport:
    """对整条追加链的只读核对结果（可复算的身份）。"""

    ok: bool
    records: int
    head_sha256: str
    bytes: int
    reason: str


class SymbolSink:
    """append-only 的符号汇聚处（同一条链只由一个对象追加）。"""

    def __init__(self, path: str | Path, *, code_point_validator: Any = None) -> None:
        if not isinstance(path, (str, Path)) or not str(path).strip():
            raise SymbolSinkError("sink path must be a non-empty path")
        resolved = Path(path)
        if resolved.exists() and resolved.is_dir():
            raise SymbolSinkError(
                f"sink path is a directory, not an appendable file: {resolved}")
        # 汇聚处是**本环境自己的**产出日志：它的目录按声明创建（创建目录不是
        # 修改已有内容；文件本身永远只在末尾追加）。
        try:
            resolved.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise SymbolSinkError(
                f"cannot create the sink directory {resolved.parent}: {exc}") from exc
        self.path = resolved
        self._validator = code_point_validator
        self._lock = threading.RLock()
        self._records: list[SinkRecord] = []
        self._open_prefix_bytes = 0
        self._open_prefix_sha256 = GENESIS_DIGEST
        self._inspect_existing()

    # -- 事实（只读） ---------------------------------------------------------
    @property
    def record_count(self) -> int:
        with self._lock:
            return len(self._records)

    @property
    def head_sha256(self) -> str:
        with self._lock:
            return (self._records[-1].record_sha256 if self._records
                    else GENESIS_DIGEST)

    @property
    def prefix_bytes_at_open(self) -> int:
        return self._open_prefix_bytes

    def records(self) -> tuple[SinkRecord, ...]:
        with self._lock:
            return tuple(self._records)

    def records_for(self, action_id: str) -> tuple[SinkRecord, ...]:
        with self._lock:
            return tuple(item for item in self._records
                         if item.action_id == action_id)

    def code_points_since(self, index: int) -> tuple[int, ...]:
        """从第 ``index`` 条记录（0 起）开始产出的码位序列（可复算）。"""
        if isinstance(index, bool) or not isinstance(index, int) or index < 0:
            raise SymbolSinkError("record index must be a non-negative integer")
        with self._lock:
            return tuple(item.code_point for item in self._records[index:])

    @property
    def produced_sequence_digest(self) -> str:
        """整条产出序列的确定性身份（按 (index, action_id, code_point) 复算）。"""
        with self._lock:
            return self._sequence_digest(self._records)

    @staticmethod
    def _sequence_digest(records: list[SinkRecord]) -> str:
        digest = hashlib.sha256()
        for item in records:
            digest.update(_canonical_bytes({
                "index": item.index,
                "action_id": item.action_id,
                "code_point": item.code_point,
            }))
            digest.update(b"\n")
        return digest.hexdigest()

    # -- 读盘核对 -------------------------------------------------------------
    def _inspect_existing(self) -> None:
        """读一遍既有文件，重建链；任何不合法都失败闭合。"""
        records: list[SinkRecord] = []
        prefix_digest = hashlib.sha256()
        bytes_read = 0
        if self.path.exists():
            with open(self.path, "rb") as stream:  # 只读
                previous = GENESIS_DIGEST
                index = 0
                offset = 0
                for line in stream:
                    raw = line.rstrip(b"\r\n")
                    length = len(line)
                    if not raw:
                        raise SymbolSinkError(
                            f"sink {self.path} contains an empty record line at "
                            f"byte offset {offset}")
                    try:
                        document = json.loads(raw.decode("utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                        raise SymbolSinkError(
                            f"sink {self.path} is not readable as append-only "
                            f"records at byte offset {offset}: {exc}") from exc
                    if not isinstance(document, dict) or document.get("schema") != SINK_RECORD_SCHEMA:
                        raise SymbolSinkError(
                            f"sink {self.path} carries a foreign record schema at "
                            f"byte offset {offset}: {document.get('schema')!r}")
                    if document.get("index") != index:
                        raise SymbolSinkError(
                            f"sink {self.path} record index is not contiguous at "
                            f"byte offset {offset}")
                    if document.get("previous_sha256") != previous:
                        raise SymbolSinkError(
                            f"sink {self.path} hash chain is broken at record "
                            f"{index}")
                    digest = document.get("record_sha256")
                    recomputed = record_digest({key: document.get(key) for key in (
                        "schema", "index", "action_id", "code_point",
                        "previous_sha256")})
                    if digest != recomputed:
                        raise SymbolSinkError(
                            f"sink {self.path} record {index} does not match its "
                            "own digest")
                    records.append(SinkRecord(
                        index=index,
                        action_id=str(document.get("action_id")),
                        code_point=int(document.get("code_point")),
                        previous_sha256=str(document.get("previous_sha256")),
                        record_sha256=str(digest),
                        byte_offset=offset,
                        byte_length=length,
                    ))
                    previous = str(digest)
                    offset += length
                    index += 1
                    prefix_digest.update(line)
                    bytes_read += length
        with self._lock:
            self._records = records
            self._open_prefix_bytes = bytes_read
            self._open_prefix_sha256 = prefix_digest.hexdigest()

    def prefix_unchanged(self) -> bool:
        """重算既有前缀，核对"追加没有改动已有内容"（只读）。"""
        with self._lock:
            expected_bytes = self._open_prefix_bytes
            expected_digest = self._open_prefix_sha256
        digest = hashlib.sha256()
        with open(self.path, "rb") as stream:
            remaining = expected_bytes
            while remaining > 0:
                chunk = stream.read(min(65536, remaining))
                if not chunk:
                    return False
                digest.update(chunk)
                remaining -= len(chunk)
        return digest.hexdigest() == expected_digest

    def read_record(self, index: int) -> SinkRecord:
        """按**字节偏移**从磁盘重读第 ``index`` 条记录（O(1)，逐字核对）。

        它证明"这条产出确实耐久地存在，且与内存里的说法逐字段一致"，而不是
        "我相信内存里的列表"。
        """
        if isinstance(index, bool) or not isinstance(index, int) or index < 0:
            raise SymbolSinkError("record index must be a non-negative integer")
        with self._lock:
            if index >= len(self._records):
                raise SymbolSinkError(
                    f"sink {self.path} has no record at index {index}")
            known = self._records[index]
        try:
            with open(self.path, "rb") as stream:
                stream.seek(known.byte_offset)
                line = stream.read(known.byte_length)
        except OSError as exc:
            raise SymbolSinkError(
                f"cannot read sink {self.path} at byte offset "
                f"{known.byte_offset}: {exc}") from exc
        raw = line.rstrip(b"\r\n")
        try:
            document = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise SymbolSinkError(
                f"sink record {index} is not readable: {exc}") from exc
        recomputed = record_digest({key: document.get(key) for key in (
            "schema", "index", "action_id", "code_point", "previous_sha256")})
        if document.get("record_sha256") != recomputed \
                or recomputed != known.record_sha256:
            raise SymbolSinkError(
                f"sink record {index} on disk does not match its digest")
        return known

    def verify_chain(self) -> SinkChainReport:
        """重读整份文件并独立重算哈希链（不信任内存里的记录表）。"""
        probe = SymbolSink(self.path)
        records = probe.records()
        head = records[-1].record_sha256 if records else GENESIS_DIGEST
        return SinkChainReport(
            ok=True, records=len(records), head_sha256=head,
            bytes=int(os.path.getsize(self.path)) if self.path.exists() else 0,
            reason="append-only hash chain recomputed from disk")

    # -- 追加（唯一写路径） ---------------------------------------------------
    def append(self, *, action_id: str, code_point: int,
               mono_ns: int = 0) -> SinkRecord:
        """追加一个产出的符号；返回对应该记录的耐久事实。

        写入是**只追加**的一行规范记录；既有字节不参与本次写。
        """
        if not isinstance(action_id, str) or not action_id.strip():
            raise SymbolSinkError("action_id must be a non-empty string")
        if isinstance(mono_ns, bool) or not isinstance(mono_ns, int) or mono_ns < 0:
            raise SymbolSinkError("mono_ns must be a non-negative integer")
        if self._validator is not None:
            code_point = self._validator(code_point)
        with self._lock:
            index = len(self._records)
            previous = self.head_sha256
            document = {
                "schema": SINK_RECORD_SCHEMA,
                "index": index,
                "action_id": str(action_id),
                "code_point": int(code_point),
                "previous_sha256": previous,
            }
            digest = record_digest(document)
            document["record_sha256"] = digest
            line = _canonical_bytes(document) + b"\n"
            offset = int(os.path.getsize(self.path)) if self.path.exists() else 0
            try:
                with open(self.path, "ab") as stream:  # 只追加
                    stream.write(line)
                    stream.flush()
                    os.fsync(stream.fileno())
            except OSError as exc:
                raise SymbolSinkError(
                    f"cannot append to sink {self.path}: {exc}") from exc
            record = SinkRecord(
                index=index, action_id=str(action_id),
                code_point=int(code_point), previous_sha256=previous,
                record_sha256=digest, byte_offset=offset,
                byte_length=len(line))
            self._records.append(record)
            return record
