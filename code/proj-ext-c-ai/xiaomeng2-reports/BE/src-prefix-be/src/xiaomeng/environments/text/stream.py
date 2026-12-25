# -*- coding: utf-8 -*-
"""只读文字流：按声明窗口从真实外部源顺序读出原始码位。

**铁律：只读、不改源**

- 源文件/管道**只以二进制只读方式**打开（``open(path, "rb")``）；本模块没有
  任何写接口，也从不 ``truncate``/``seek`` 写。
- 打开的瞬间记录源的身份事实（规范化路径、打开时看到的字节数与 mtime）；这些
  是**事实记录**，不是写操作。
- 字节 → 码位用声明的字符编码（默认 UTF-8）严格解码；遇到非法字节序列**失败
  闭合**（抛错、不产生帧），绝不用替换字符冒充真实符号。

**窗口语义（声明、可复算）**

- 一次观察 = 从当前位置起连续 ``window_codepoints`` 个码位（按流内顺序）；
- 每次读取后游标前进 ``advance_codepoints``（默认 = 窗口长度）；
- 尾部不足一窗时**不产生新窗口**（绝不填充、绝不重复播放）；流从此停在最后一个
  完整窗口上——"世界不再推进"是事实，而不是可以被伪造的新观察。
"""
from __future__ import annotations

import codecs
import hashlib
import json
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

__all__ = [
    "TextSourceUnavailable",
    "TextStreamDecodeError",
    "TextStreamError",
    "TextStreamReader",
    "TextStreamSpec",
    "TextWindow",
]


class TextStreamError(RuntimeError):
    """文字流无法诚实工作（缺源、非法字节、声明非法）：拒绝，绝不伪造观察。"""


class TextSourceUnavailable(TextStreamError):
    """源不存在/不是可读的流/读不满一窗：没有可用的观察。"""


class TextStreamDecodeError(TextStreamError):
    """源字节在声明的编码下不是合法文本：拒绝，绝不替换字符。"""


# 从源一次性读入的字节数（本模块自己的读取块大小；交接缓冲的上界由它推导）。
_READ_CHUNK_BYTES = 4096


@dataclass(frozen=True)
class TextStreamSpec:
    """一个文字源的**声明**（纯数据，操作者显式给出）。"""

    path: str
    window_codepoints: int = 16
    advance_codepoints: int | None = None
    encoding: str = "utf-8"
    # 已读码位的**有界**尾部（只读诊断/语义扫描用；长度有界，绝不无限增长）。
    tail_codepoints: int = 4096
    # **可选**的源分区声明：一份按码位位置铺满整条流的清单（段序 + 段标题 +
    # 段范围）。给了它，身体就把"读到哪"映射到那一段的声明身份；不给则完全维持
    # 既有路径（帧不带任何目标身份）。清单本身由 `segments.py` 校验，任何不自洽
    # 都在构造/启动时失败闭合。
    segments_path: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.path, str) or not self.path.strip():
            raise TextStreamError("stream path must be a non-empty string")
        for name in ("window_codepoints", "advance_codepoints", "tail_codepoints"):
            value = getattr(self, name)
            if value is None and name == "advance_codepoints":
                continue
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise TextStreamError(f"{name} must be a positive integer or None")
        try:
            codecs.lookup(self.encoding)
        except LookupError as exc:  # pragma: no cover - 取决于运行环境
            raise TextStreamError(
                f"unknown stream encoding {self.encoding!r}: {exc}") from exc
        if self.advance_codepoints is None:
            object.__setattr__(self, "advance_codepoints", self.window_codepoints)
        if self.segments_path is not None:
            if not isinstance(self.segments_path, str) \
                    or not self.segments_path.strip():
                raise TextStreamError(
                    "segments_path must be a non-empty string or None")
            object.__setattr__(
                self, "segments_path", str(Path(self.segments_path)))
        object.__setattr__(self, "path", str(Path(self.path)))

    @property
    def advance(self) -> int:
        return int(self.advance_codepoints or self.window_codepoints)

    def identity(self) -> str:
        """源身份的确定性摘要（规范化路径 + 窗口/步进 + 编码，不含内容）。

        它同时是帧因果流的命名空间：不同声明的源之间**不可比较**（正如不同采集
        后端的序列不可比较），绝不把两个源拼成一条序列。
        """
        document = {
            "path": os.path.normcase(os.path.abspath(self.path)),
            "window_codepoints": self.window_codepoints,
            "advance_codepoints": self.advance,
            "encoding": self.encoding,
        }
        payload = json.dumps(document, ensure_ascii=False, sort_keys=True,
                             separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class TextWindow:
    """一次完整的观察窗口（原始码位序列 + 它在源内的位置事实）。"""

    window_index: int
    cursor_start: int
    cursor_end: int
    code_points: tuple[int, ...]
    content_sha256: str
    source_bytes_read: int
    source_size_bytes: int
    source_mtime_ns: int

    @property
    def window_id(self) -> str:
        return f"text-window:{self.window_index:06d}:{self.content_sha256[:12]}"


class TextStreamReader:
    """顺序读出一个真实外部源的完整码位窗口（只读，绝不回放已读内容）。"""

    def __init__(self, spec: TextStreamSpec) -> None:
        if not isinstance(spec, TextStreamSpec):
            raise TextStreamError("reader requires a TextStreamSpec")
        self.spec = spec
        self._lock = threading.RLock()
        self._stream: Any = None
        self._decoder: Any = None
        self._pending: list[int] = []
        self._progress = 0  # 已从源解码出的码位总数
        self._cursor = 0
        self._window_index = 0
        self._bytes_read = 0
        self._exhausted = False
        self._tail: list[int] = []
        self._source_size_bytes = 0
        self._source_mtime_ns = 0
        self._source_identity = spec.identity()
        # 未消费码位的**交接缓冲**：语义扫描消费的正是它，因此"新段"由消费游标
        # 决定，而不是由有界尾部视图的起点决定。它按声明推导出的上界（见
        # ``_scan_bound``）有界；越界丢弃的码位被计数，绝不静默跳段。
        self._scan_pending: list[int] = []
        self._scan_base = 0
        self._scan_dropped = 0
        self._scan_dropped_total = 0
        self._scan_scanned = 0
        self._scan_segments = 0

    # -- 事实（只读） ---------------------------------------------------------
    @property
    def source_identity(self) -> str:
        return self._source_identity

    @property
    def cursor(self) -> int:
        return self._cursor

    @property
    def decoded_codepoints(self) -> int:
        """已从源解码出的码位总数（交接段的上界，只读事实）。"""
        with self._lock:
            return int(self._progress)

    @property
    def exhausted(self) -> bool:
        return self._exhausted

    @property
    def source_bytes_read(self) -> int:
        return self._bytes_read

    @property
    def opened(self) -> bool:
        return self._stream is not None

    @property
    def source_facts(self) -> dict[str, Any]:
        return {
            "path": self.spec.path,
            "source_identity": self._source_identity,
            "encoding": self.spec.encoding,
            "window_codepoints": self.spec.window_codepoints,
            "advance_codepoints": self.spec.advance,
            "source_size_bytes": self._source_size_bytes,
            "source_mtime_ns": self._source_mtime_ns,
            "bytes_read": self._bytes_read,
            "code_points_decoded": self._progress,
            "cursor": self._cursor,
            "exhausted": self._exhausted,
            "scan_segments": self._scan_segments,
            "scan_scanned_codepoints": self._scan_scanned,
            "scan_dropped_codepoints": self._scan_dropped_total,
            "scan_pending_codepoints": len(self._scan_pending),
        }

    # -- 打开 / 关闭 ---------------------------------------------------------
    def open(self) -> None:
        """只读打开源；文件名不存在、是目录、或不可读都失败闭合。"""
        with self._lock:
            if self._stream is not None:
                return
            path = self.spec.path
            if not os.path.exists(path):
                raise TextSourceUnavailable(
                    f"declared text source does not exist: {path!r}")
            if os.path.isdir(path):
                raise TextSourceUnavailable(
                    f"declared text source is a directory, not a stream: {path!r}")
            try:
                stat = os.stat(path)
            except OSError as exc:
                raise TextSourceUnavailable(
                    f"declared text source cannot be stat'ed: {path!r}: {exc}") from exc
            try:
                # 只读：二进制模式，绝不带写标志。
                self._stream = open(path, "rb")
            except OSError as exc:
                raise TextSourceUnavailable(
                    f"declared text source cannot be opened read-only: "
                    f"{path!r}: {exc}") from exc
            self._decoder = codecs.getincrementaldecoder(self.spec.encoding)("strict")
            self._source_size_bytes = int(stat.st_size)
            self._source_mtime_ns = int(getattr(stat, "st_mtime_ns", 0))
            self._bytes_read = 0
            self._pending = []
            self._progress = 0
            self._cursor = 0
            self._window_index = 0
            self._exhausted = False
            self._tail = []
            self._scan_pending = []
            self._scan_base = 0
            self._scan_dropped = 0
            self._scan_dropped_total = 0

    def close(self) -> None:
        with self._lock:
            stream = self._stream
            self._stream = None
            self._decoder = None
        if stream is not None:
            try:
                stream.close()
            except OSError:
                pass

    # -- 读取 ---------------------------------------------------------------
    def _read_more(self) -> bool:
        """从源再解码一批字节；返回"是否还有新码位"。只读，绝不改写源。"""
        if self._stream is None:
            raise TextStreamError("text stream is not open")
        if self._exhausted:
            return False
        chunk = self._stream.read(_READ_CHUNK_BYTES)
        if not chunk:
            try:
                tail = self._decoder.decode(b"", final=True)
            except UnicodeDecodeError as exc:
                self._exhausted = True
                raise TextStreamDecodeError(
                    f"text source {self.spec.path!r} ends with an incomplete "
                    f"{self.spec.encoding} sequence: {exc}") from exc
            self._exhausted = True
            if tail:
                self._remember_tail(tail)
                self._pending.extend(ord(char) for char in tail)
                self._progress += len(tail)
                return True
            return False
        self._bytes_read += len(chunk)
        try:
            decoded = self._decoder.decode(chunk, final=False)
        except UnicodeDecodeError as exc:
            self._exhausted = True
            raise TextStreamDecodeError(
                f"text source {self.spec.path!r} is not valid {self.spec.encoding} "
                f"at byte {self._bytes_read}: {exc}") from exc
        if decoded:
            self._remember_tail(decoded)
            self._pending.extend(ord(char) for char in decoded)
            self._progress += len(decoded)
            return True
        return self._read_more()

    def _remember_tail(self, decoded: str) -> None:
        self._tail.extend(ord(char) for char in decoded)
        surplus = len(self._tail) - self.spec.tail_codepoints
        if surplus > 0:
            del self._tail[:surplus]
        # 交接缓冲同样按声明有界；它的上界必须至少容得下"一次窗口读取"解码出的
        # 全部码位（否则一次合法的读取就会被自己的上界切掉），因此取
        # ``max(尾部声明, 窗口声明 + 一个解码块)``。越界的部分被计数。
        self._scan_pending.extend(ord(char) for char in decoded)
        overflow = len(self._scan_pending) - self._scan_bound
        if overflow > 0:
            del self._scan_pending[:overflow]
            self._scan_base += overflow
            self._scan_dropped += overflow
            self._scan_dropped_total += overflow

    @property
    def _scan_bound(self) -> int:
        """交接缓冲的上界（由**声明**推导：尾部 / 窗口 / 本读取块）。"""
        return max(int(self.spec.tail_codepoints),
                   int(self.spec.window_codepoints) + _READ_CHUNK_BYTES)

    @property
    def scan_dropped_codepoints(self) -> int:
        """除已交接段外，被有界缓冲丢弃的码位总数（只增，可诊断）。"""
        with self._lock:
            return int(self._scan_dropped_total)

    def _ensure_available(self, count: int) -> bool:
        while len(self._pending) < count:
            if not self._read_more():
                return False
        return True

    def has_window(self) -> bool:
        """是否还有下一个**完整**窗口（不足一窗即 False，绝不填充）。"""
        with self._lock:
            return self._ensure_available(self.spec.window_codepoints)

    def next_window(self) -> TextWindow | None:
        """读出下一个完整窗口；没有完整窗口时返回 None（不产生伪造观察）。"""
        with self._lock:
            if not self._ensure_available(self.spec.window_codepoints):
                return None
            window = self._pending[:self.spec.window_codepoints]
            self._pending = self._pending[self.spec.advance:]
            self._cursor += self.spec.advance
            index = self._window_index
            self._window_index += 1
            start = index * self.spec.advance
            digest = hashlib.sha256(
                b"".join(value.to_bytes(4, "little") for value in window)
            ).hexdigest()
            return TextWindow(
                window_index=index,
                cursor_start=start,
                cursor_end=start + len(window),
                code_points=tuple(window),
                content_sha256=digest,
                source_bytes_read=self._bytes_read,
                source_size_bytes=self._source_size_bytes,
                source_mtime_ns=self._source_mtime_ns,
            )

    def take_new_symbols(self) -> tuple[int, tuple[int, ...], int]:
        """``(absolute_start, codepoints, dropped_before)``：从上次取用以来的新段。

        这是语义扫描**唯一**该读的东西：``codepoints`` 是自上次取用以来新解码出
        的连续码位（一个完整的、未被截断的段），``absolute_start`` 是它在源内的
        绝对位置（因此调用方可以如实把位置写进语义证据），``dropped_before`` 是
        紧邻这段之前**被有界缓冲丢弃**的码位数——它使"跳过了多少"成为可诊断的
        数字，而不是一个被 ``max(0, ...)`` 抹平的静默缺口。

        取用即推进消费游标：同一段绝不会被给出两次（不是回放）。
        """
        with self._lock:
            start = self._scan_base
            segment = tuple(self._scan_pending)
            dropped = self._scan_dropped
            self._scan_pending = []
            self._scan_base = self._progress
            self._scan_dropped = 0
            self._scan_scanned += len(segment)
            self._scan_segments += 1
            return start, segment, dropped

    def take_new_symbols_until(
        self, limit_codepoint: int,
    ) -> tuple[int, tuple[int, ...], int]:
        """``(absolute_start, codepoints, dropped_before)``：只交到声明的上界为止。

        与 :meth:`take_new_symbols` 同形，但**按绝对位置截断**：只交出
        ``[已经交出的位置, limit_codepoint)`` 之间的码位（``limit_codepoint``
        不得超过已解码总数），其余**留在交接缓冲里**，下次再交。调用方给的上界
        因此就是它**自己读到哪了**（文字身体给的是当前窗口的 ``cursor_end``）：
        "语句何时可用"跟随阅读游标，而不是跟随读取器的解码块（一块 4096 码位里
        的语句不再一次性全部涌进队列）。

        失败闭合（绝不静默回退）：上界超出已解码范围、早于已交出的位置、或不是
        整数，一律抛 :class:`TextStreamError`。被有界缓冲丢弃的码位仍然如实计数
        （``dropped_before``，紧邻本段之前的那一段），与旧接口同一条账。
        """
        if isinstance(limit_codepoint, bool) or not isinstance(limit_codepoint, int):
            raise TextStreamError(
                "the scan upper bound must be an integer code-point position")
        with self._lock:
            start = self._scan_base
            decoded = self._progress
            if limit_codepoint > decoded \
                    or limit_codepoint > start + len(self._scan_pending):
                raise TextStreamError(
                    f"the scan upper bound {limit_codepoint} is beyond the decoded "
                    f"range [0, {decoded}]: a reader never hands over code points "
                    "it has not decoded")
            if limit_codepoint < start:
                raise TextStreamError(
                    f"the scan upper bound {limit_codepoint} is before the already "
                    f"handed-over position {start}: the reading cursor never moves "
                    "backwards")
            take = limit_codepoint - start
            segment = tuple(self._scan_pending[:take])
            del self._scan_pending[:take]
            self._scan_base = limit_codepoint
            dropped = 0
            if take:
                # 丢弃计数只在真的交出一段时随段交给调用方；空取用不消费它，
                # 下次交出非空段时它仍然在那里（绝不无声消失）。
                dropped = self._scan_dropped
                self._scan_dropped = 0
                self._scan_scanned += take
                self._scan_segments += 1
            return start, segment, dropped

    def tail_state(self) -> tuple[int, tuple[int, ...]]:
        """``(dropped, tail)``：已从尾部丢弃的码位数 + 当前有界尾部（只读）。

        调用方据此把"自上次扫描以来新读出的码位"精确算出来：
        ``tail[max(0, consumed - dropped):]`` 就是新段，且它在源内的绝对位置是
        ``dropped + 起点``。这是**源的原始符号**的一个有界视图，不是被主体解析
        过的结果：环境自己的规则读它；主体侧没有任何解析。
        """
        with self._lock:
            dropped = self._progress - len(self._tail)
            return dropped, tuple(self._tail)
