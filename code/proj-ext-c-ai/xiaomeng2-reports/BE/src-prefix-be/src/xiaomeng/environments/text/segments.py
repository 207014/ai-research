# -*- coding: utf-8 -*-
"""声明的源分区清单：只按**码位位置**把读取游标映射到段身份。

**它证明什么**

只读文字源此前没有任何"可判定的目标身份"：`target:undeclared` 恒出现在每个观察
帧与每条耐久证据里，修复链的跨目标证据（`environment_holdout`）因此永远不可能
成立。本模块给身体一个**可选**的声明：操作者给出一份分区清单（段序 / 段标题 /
段在流里的码位范围），身体据此把"读到哪"映射到
``source-segment:<index>:<sha256(标题)[:16]>``——一个稳定、可复算、不含任何传输
标签的身份。

**铁律：这是位置声明，不是内容解析**

- 身体**不读内容、不找关键词、不找标题行**；它只用读取器给出的码位位置在清单里
  二分查找所属的段。
- 清单里的 `stream_sha256` 必须与真实源**逐字节**一致，段的 `start/end` 必须
  **恰好铺满**整条流（首段从 0 起、段间无缝隙无重叠、末段止于真实码位总数）。
  任何一项对不上都**失败闭合**：抛错、拒绝启动，绝不用近似值、绝不截断到"最
  接近"的段。
- 缺少分区事实的声明（运行级只说"这是源分区域"而不说具体段）由
  `core.target_identity` 以稳定原因失败闭合；本模块只负责**已验证**的清单。

清单是纯声明（`segments[]` 每条含 `index`/`title`/`start_codepoint`/
`end_codepoint`，可选的 `codepoints`/`start_byte`/`end_byte`；顶层含
`stream_sha256`/`stream_codepoints`，可选的 `stream_bytes`/`schema`）。真实语料的
清单（例如 `k12_math_text/segments.json`）直接可用，无需改写。
"""
from __future__ import annotations

import codecs
import hashlib
import json
import os
from dataclasses import dataclass
from typing import Any

from xiaomeng.core.target_identity import (
    SOURCE_SEGMENT_SCOPE,
    TargetIdentityUndetermined,
    declared_target_identity,
)
from xiaomeng.environments.text.stream import TextStreamError

__all__ = [
    "DeclaredSegment",
    "SegmentManifest",
    "SegmentManifestError",
    "load_segment_manifest",
]

# 读取源/清单的分块大小（只读诊断计数用；不改变任何缓冲上界）。
_READ_CHUNK_BYTES = 1 << 20

_SHA256_PATTERN_LENGTH = 64
_HEX_DIGITS = frozenset("0123456789abcdef")


class SegmentManifestError(TextStreamError):
    """声明的分区清单不成立：拒绝启动，绝不猜一个能跑起来的边界。"""


@dataclass(frozen=True)
class DeclaredSegment:
    """清单里一个**已校验**的声明分区（纯数据，位置轴是左闭右开码位区间）。"""

    index: int
    title: str
    start_codepoint: int
    end_codepoint: int
    title_digest: str
    identity: str
    start_byte: int | None = None
    end_byte: int | None = None

    def contains(self, codepoint_index: int) -> bool:
        return self.start_codepoint <= codepoint_index < self.end_codepoint

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "title": self.title,
            "start_codepoint": self.start_codepoint,
            "end_codepoint": self.end_codepoint,
            "codepoints": self.end_codepoint - self.start_codepoint,
            "title_digest": self.title_digest,
            "identity": self.identity,
            "start_byte": self.start_byte,
            "end_byte": self.end_byte,
        }


@dataclass(frozen=True)
class SegmentManifest:
    """一份**已校验**的源分区声明（源摘要与铺满性都已对过真实源）。"""

    path: str
    stream_path: str
    stream_sha256: str
    stream_bytes: int
    stream_codepoints: int
    segments: tuple[DeclaredSegment, ...]
    declaration_sha256: str

    def segment_at(self, codepoint_index: int) -> DeclaredSegment:
        """位置 → 声明分区（二分查找；越界失败闭合，绝不给"最近的段"）。"""
        if isinstance(codepoint_index, bool) or not isinstance(codepoint_index, int) \
                or codepoint_index < 0:
            raise SegmentManifestError(
                "a code-point position must be a non-negative integer; the "
                "declared partitions are only addressable by position")
        low, high = 0, len(self.segments)
        while low < high:
            middle = (low + high) // 2
            segment = self.segments[middle]
            if codepoint_index < segment.start_codepoint:
                high = middle
            elif codepoint_index >= segment.end_codepoint:
                low = middle + 1
            else:
                return segment
        raise SegmentManifestError(
            f"code-point position {codepoint_index} lies outside the declared "
            f"partitions of {self.path!r} ([0, {self.stream_codepoints})); no "
            "partition identity can be derived and none is approximated")

    def identity_at(self, codepoint_index: int) -> str:
        return self.segment_at(codepoint_index).identity

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "stream_path": self.stream_path,
            "stream_sha256": self.stream_sha256,
            "stream_bytes": self.stream_bytes,
            "stream_codepoints": self.stream_codepoints,
            "declaration_sha256": self.declaration_sha256,
            "segment_count": len(self.segments),
        }


def _fail(detail: str) -> SegmentManifestError:
    return SegmentManifestError(f"declared source-segment manifest {detail}")


def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(_READ_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _count_codepoints(path: str, encoding: str, manifest_path: str) -> int:
    """严格解码整条流并数出码位总数（只读；失败闭合，绝不替换字符）。"""
    decoder = codecs.getincrementaldecoder(encoding)("strict")
    total = 0
    try:
        with open(path, "rb") as handle:
            while True:
                chunk = handle.read(_READ_CHUNK_BYTES)
                if not chunk:
                    break
                total += len(decoder.decode(chunk, final=False))
        total += len(decoder.decode(b"", final=True))
    except UnicodeDecodeError as exc:
        raise _fail(
            f"{manifest_path!r} declares encoding {encoding!r} for the source "
            f"{path!r}, but the source is not valid {encoding}: {exc}") from exc
    except OSError as exc:
        raise _fail(
            f"{manifest_path!r} cannot read the declared source {path!r}: "
            f"{exc}") from exc
    return total


def _require_hex_sha256(value: Any, *, field: str, manifest_path: str) -> str:
    if (not isinstance(value, str) or len(value) != _SHA256_PATTERN_LENGTH
            or any(character not in _HEX_DIGITS for character in value)):
        raise _fail(
            f"{manifest_path!r} declares {field} that is not 64 lowercase hex "
            "digits; the source verification cannot be approximated")
    return value


def _optional_byte_offset(value: Any, *, field: str, manifest_path: str) -> int | None:
    if value is None:
        return None
    if type(value) is not int or value < 0:
        raise _fail(
            f"{manifest_path!r} segment {field} must be a non-negative int")
    return value


def load_segment_manifest(
    *, path: str, stream_path: str, encoding: str = "utf-8",
) -> SegmentManifest:
    """读取并**校验**一份分区清单；任何不自洽都失败闭合（拒绝启动）。"""
    if not isinstance(path, str) or not path.strip():
        raise _fail("path must be a non-empty string")
    if not os.path.exists(path):
        raise _fail(f"does not exist: {path!r}")
    if os.path.isdir(path):
        raise _fail(f"is a directory, not a manifest file: {path!r}")
    try:
        with open(path, "r", encoding="utf-8") as handle:
            document = json.load(handle)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise _fail(
            f"cannot be read as one UTF-8 JSON document: {path!r}: "
            f"{type(exc).__name__}: {exc}") from exc
    if not isinstance(document, dict):
        raise _fail(f"must be a JSON mapping of declared facts: {path!r}")

    stream_sha256 = _require_hex_sha256(
        document.get("stream_sha256"), field="stream_sha256",
        manifest_path=path)
    stream_codepoints = document.get("stream_codepoints")
    if type(stream_codepoints) is not int or stream_codepoints < 1:
        raise _fail(
            f"{path!r} declares stream_codepoints that is not a positive int; "
            "the stream length axis is required and is never approximated")

    if not os.path.exists(stream_path):
        raise _fail(
            f"{path!r} declares partitions of the source {stream_path!r}, which "
            "does not exist")
    if os.path.isdir(stream_path):
        raise _fail(
            f"{path!r} declares partitions of {stream_path!r}, which is a "
            "directory, not a stream")

    actual_sha256 = _sha256_file(stream_path)
    if actual_sha256 != stream_sha256:
        raise _fail(
            f"{path!r} declares stream_sha256={stream_sha256!r} but the source "
            f"{stream_path!r} hashes to {actual_sha256!r}; the partition "
            "declaration is refused rather than applied to a different stream")
    actual_bytes = int(os.path.getsize(stream_path))
    declared_bytes = document.get("stream_bytes")
    if declared_bytes is not None:
        declared_bytes = _optional_byte_offset(
            declared_bytes, field="stream_bytes", manifest_path=path)
        if declared_bytes != actual_bytes:
            raise _fail(
                f"{path!r} declares stream_bytes={declared_bytes} but the source "
                f"{stream_path!r} is {actual_bytes} bytes; the partition "
                "declaration is internally inconsistent with the real stream")

    try:
        codecs.lookup(encoding)
    except LookupError as exc:
        raise _fail(f"declared source encoding {encoding!r} is unknown: {exc}") from exc
    actual_codepoints = _count_codepoints(stream_path, encoding, path)
    if actual_codepoints != stream_codepoints:
        raise _fail(
            f"{path!r} declares stream_codepoints={stream_codepoints} but the "
            f"source {stream_path!r} decodes to {actual_codepoints} code points; "
            "the partition declaration does not tile the real stream")

    raw_segments = document.get("segments")
    if not isinstance(raw_segments, list) or not raw_segments:
        raise _fail(
            f"{path!r} declares no non-empty 'segments' list; a partition "
            "declaration without partitions is refused")

    segments: list[DeclaredSegment] = []
    expected_start = 0
    expected_byte = 0
    byte_axis_declared = False
    for position, raw in enumerate(raw_segments):
        if not isinstance(raw, dict):
            raise _fail(f"{path!r} segments[{position}] must be a mapping")
        index = raw.get("index")
        if type(index) is not int or index != position:
            raise _fail(
                f"{path!r} segments[{position}].index must be {position} "
                "(declared partitions are 0-based and contiguous)")
        title = raw.get("title")
        if not isinstance(title, str) or not title.strip():
            raise _fail(
                f"{path!r} segments[{position}].title must be a non-empty string")
        start = raw.get("start_codepoint")
        end = raw.get("end_codepoint")
        if type(start) is not int or type(end) is not int:
            raise _fail(
                f"{path!r} segments[{position}] start_codepoint/end_codepoint "
                "must be integers")
        if start != expected_start:
            raise _fail(
                f"{path!r} segments[{position}] starts at code point {start} but "
                f"the previous partition ends at {expected_start}; the declared "
                "partitions must tile the stream with no gap or overlap")
        if end <= start:
            raise _fail(
                f"{path!r} segments[{position}] is empty "
                f"(end_codepoint {end} <= start_codepoint {start})")
        declared_count = raw.get("codepoints")
        if declared_count is not None:
            if type(declared_count) is not int or declared_count != end - start:
                raise _fail(
                    f"{path!r} segments[{position}].codepoints does not equal "
                    f"end_codepoint - start_codepoint ({end - start})")
        start_byte = _optional_byte_offset(
            raw.get("start_byte"), field="start_byte", manifest_path=path)
        end_byte = _optional_byte_offset(
            raw.get("end_byte"), field="end_byte", manifest_path=path)
        if (start_byte is None) != (end_byte is None):
            raise _fail(
                f"{path!r} segments[{position}] declares only one of "
                "start_byte/end_byte; the byte axis is either fully declared or "
                "not declared at all")
        if start_byte is not None and end_byte is not None:
            byte_axis_declared = True
            if start_byte != expected_byte:
                raise _fail(
                    f"{path!r} segments[{position}] starts at byte {start_byte} "
                    f"but the previous partition ends at byte {expected_byte}; "
                    "the declared byte axis must tile the stream exactly")
            if end_byte <= start_byte:
                raise _fail(
                    f"{path!r} segments[{position}] byte range is empty "
                    f"({start_byte}..{end_byte})")
            if end_byte > actual_bytes:
                raise _fail(
                    f"{path!r} segments[{position}] ends at byte {end_byte} "
                    f"beyond the source's {actual_bytes} bytes")
            expected_byte = end_byte
        title_digest = hashlib.sha256(title.encode("utf-8")).hexdigest()[:16]
        try:
            identity = declared_target_identity({
                "capture_scope": SOURCE_SEGMENT_SCOPE,
                "segment_index": index,
                "segment_title_digest": title_digest,
            })
        except TargetIdentityUndetermined as exc:  # pragma: no cover - 防御性
            raise _fail(
                f"{path!r} segments[{position}] cannot yield a declared "
                f"identity: {exc}") from exc
        segments.append(DeclaredSegment(
            index=index, title=title, start_codepoint=start, end_codepoint=end,
            title_digest=title_digest, identity=identity,
            start_byte=start_byte, end_byte=end_byte))
        expected_start = end
    if expected_start != stream_codepoints:
        raise _fail(
            f"{path!r} partitions end at code point {expected_start} but the "
            f"declared stream_codepoints is {stream_codepoints}; the partitions "
            "must cover the whole stream exactly")
    if byte_axis_declared and expected_byte != actual_bytes:
        raise _fail(
            f"{path!r} partitions end at byte {expected_byte} but the source is "
            f"{actual_bytes} bytes; the declared byte axis must cover the whole "
            "stream exactly")

    declaration_document = {
        "stream_sha256": stream_sha256,
        "stream_codepoints": stream_codepoints,
        "segments": [
            {"index": segment.index, "title": segment.title,
             "start_codepoint": segment.start_codepoint,
             "end_codepoint": segment.end_codepoint}
            for segment in segments
        ],
    }
    declaration_sha256 = hashlib.sha256(json.dumps(
        declaration_document, ensure_ascii=False, sort_keys=True,
        separators=(",", ":")).encode("utf-8")).hexdigest()
    return SegmentManifest(
        path=str(path), stream_path=str(stream_path),
        stream_sha256=stream_sha256, stream_bytes=actual_bytes,
        stream_codepoints=stream_codepoints, segments=tuple(segments),
        declaration_sha256=declaration_sha256)
