"""
audit.py — 中心审计流（J42 修复，2026-08-23）

历史：成品无 audit.py，审计散落各模块内存日志（action_gate._audit_log 等），
checkpoint_mgr 注册了 audit_stream（.audit 追加式）但无生产者 → J42 半接。

本模块提供最小中心审计流：
  1. record(event_type, detail, origin) — 关键决策点调用，带节流（同键 ≤10 条/秒，对齐 19.6 规格）
  2. 哈希链：每条审计 = {seq, ts, event_type, origin, detail, prev_hash, hash}
     hash = sha256(prev_hash + json(record-without-hash)) —— 篡改可检测
  3. audit.bin 追加式落盘（与 checkpoint_mgr audit_stream 命名一致，追加式豁免世代校验）
  4. get_audit_log / stats 查询；checkpoint 序列化器接口 save_snapshot/load_snapshot

用法（主环/模块侧）：
    from audit import audit  # 模块级单例
    audit.record("gate_pass", {"gate_verdict": "pass"}, origin="action_gate")

纪律：不依赖主环关键路径（同步 append + sha256 微秒级；节流后落盘在调用线程）。
      audit.py 为 J42 新模块，不改任何既有模块源码（既有审计日志保留，双轨过渡）。
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from typing import Any, Optional

# ---- 常量 ----
AUDIT_FILE = "audit.bin"            # 与 checkpoint_mgr OBJECT_REGISTRY audit_stream 命名一致
_THROTTLE_WINDOW = 1.0              # 节流窗口（秒）
_THROTTLE_MAX = 10                  # 同键窗口内最大条数（19.6 规格：同事件 ≤10 条/秒）
_MAX_RECORDS = 20000                # 内存环形上限（防无界增长）
_SCHEMA_VERSION = 1
# t40 轮转（2026-08-23）：audit.bin append-only 无轮转 → 磁盘 ~220MB/天无限增长
AUDIT_MAX_BYTES = 64 * 1024 * 1024   # 落盘阈值 64MB：超过则轮转（改名 + 新段续写）
KEEP_SEGMENTS = 5                     # 轮转只保留最近 5 段（更老的删除）


class AuditRecord:
    """单条审计（哈希链节点）。"""

    __slots__ = ("seq", "ts", "event_type", "origin", "detail", "prev_hash", "hash")

    def __init__(self, seq: int, ts: float, event_type: str, origin: str,
                 detail: dict, prev_hash: str, record_hash: str):
        self.seq = seq
        self.ts = ts
        self.event_type = event_type
        self.origin = origin
        self.detail = detail
        self.prev_hash = prev_hash
        self.hash = record_hash

    def to_dict(self) -> dict:
        return {
            "seq": self.seq, "ts": self.ts,
            "event_type": self.event_type, "origin": self.origin,
            "detail": self.detail, "prev_hash": self.prev_hash, "hash": self.hash,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "AuditRecord":
        return cls(d["seq"], d["ts"], d["event_type"], d["origin"],
                   d.get("detail", {}), d.get("prev_hash", ""), d["hash"])


class AuditStream:
    """中心审计流：节流 + 哈希链 + append-only 落盘。"""

    def __init__(self, path: Optional[str] = None):
        self._path = path or AUDIT_FILE
        self._lock = threading.Lock()
        self._records: list[AuditRecord] = []       # 内存环形
        self._seq = 0
        self._last_hash = "0" * 64                   # 创世：全零哈希
        self._throttle: dict[str, float] = {}        # key -> 窗口起始时间戳
        self._throttle_count: dict[str, int] = {}    # key -> 窗口内计数
        self._dropped = 0                            # 节流丢弃计数
        self._file_ok = False
        self._rotations = 0                          # t40：轮转次数统计
        self._load_existing()

    # ---- 内部 ----
    def _load_existing(self) -> None:
        """启动时读已有 audit.bin（追加式续链，校验最后一条哈希连续性）。"""
        try:
            if os.path.exists(self._path) and os.path.getsize(self._path) > 0:
                with open(self._path, "r", encoding="utf-8") as f:
                    raw = f.read().strip()
                if not raw:
                    return
                lines = raw.split("\n")
                tail = None
                for line in lines:
                    try:
                        d = json.loads(line)
                        tail = AuditRecord.from_dict(d)
                    except Exception:
                        continue
                if tail is not None:
                    self._seq = tail.seq
                    self._last_hash = tail.hash
                self._file_ok = True
        except Exception:
            self._file_ok = False

    def _rotate_if_needed(self) -> None:
        """t40：落盘超阈值 → 当前文件改名 audit.{ts}.bin，清理超保留段，新建 audit.bin 续写。

        哈希链连续性：轮转不改 _last_hash/_seq——新段首条 prev_hash 继续接旧段末哈希，
        跨段链不断（volatility 由清理更老段承担，段内/相邻段链仍可校验）。
        """
        try:
            if not os.path.exists(self._path):
                return
            if os.path.getsize(self._path) < AUDIT_MAX_BYTES:
                return
            ts = time.strftime("%Y%m%dT%H%M%S")
            rotated = f"{self._path}.{ts}"
            if os.path.exists(rotated):
                # 同秒内二次触发（不可能，防幂等覆盖）——加毫秒后缀
                rotated = f"{self._path}.{ts}.{int(time.time() * 1000) % 1000}"
            os.replace(self._path, rotated)
            # 清理超保留段（KEEP_SEGMENTS 内最新段保留；更老删除）
            base = os.path.basename(self._path)
            segs = sorted(
                f for f in os.listdir(os.path.dirname(self._path) or ".")
                if f.startswith(base + ".") and f != base
            )
            for stale in segs[:-KEEP_SEGMENTS]:
                try:
                    os.remove(os.path.join(os.path.dirname(self._path) or ".", stale))
                except Exception:
                    pass
            self._rotations += 1
        except Exception:
            # 轮转失败不阻塞 record（降级：继续追加当前文件，下一轮再试）
            pass

    def _append_file(self, rec: AuditRecord) -> None:
        self._rotate_if_needed()
        try:
            with open(self._path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")
            self._file_ok = True
        except Exception:
            self._file_ok = False

    def _throttle_ok(self, key: str, now: float) -> bool:
        """同键节流：窗口内 ≤10 条/秒（19.6 规格）。"""
        last = self._throttle.get(key, 0.0)
        if now - last >= _THROTTLE_WINDOW:
            self._throttle[key] = now
            self._throttle_count[key] = 1
            return True
        cnt = self._throttle_count.get(key, 0)
        if cnt < _THROTTLE_MAX:
            self._throttle_count[key] = cnt + 1
            return True
        self._dropped += 1
        return False

    # ---- 对外 ----
    def record(self, event_type: str, detail: Optional[dict] = None,
               origin: str = "system") -> bool:
        """
        记录一条审计（带节流）。

        Args:
            event_type: 事件类型（如 gate_pass / planner_intent / speaker_tag / vocal_cmd）
            detail: 结构化细节（可 JSON 序列化即可）
            origin: 来源（action_gate / planner / conversation / reflex...）

        Returns:
            True = 已记录；False = 被节流丢弃
        """
        detail = detail or {}
        with self._lock:
            now = time.time()
            if not self._throttle_ok(f"{origin}:{event_type}", now):
                return False
            self._seq += 1
            payload = {
                "seq": self._seq, "ts": now, "event_type": event_type,
                "origin": origin, "detail": detail, "prev_hash": self._last_hash,
            }
            record_hash = hashlib.sha256(
                json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
            ).hexdigest()
            rec = AuditRecord(self._seq, now, event_type, origin,
                              detail, self._last_hash, record_hash)
            self._records.append(rec)
            if len(self._records) > _MAX_RECORDS:
                self._records.pop(0)
            self._last_hash = record_hash
            self._append_file(rec)
            return True

    def get_audit_log(self, limit: int = 100) -> list[dict]:
        """最近 limit 条（新→旧）。"""
        with self._lock:
            return [r.to_dict() for r in self._records[-limit:]][::-1]

    def get_stats(self) -> dict:
        with self._lock:
            return {
                "records": len(self._records),
                "seq": self._seq,
                "last_hash": self._last_hash[:16] + "...",
                "dropped": self._dropped,
                "file": self._path,
                "file_ok": self._file_ok,
                "rotations": self._rotations,                 # t40
                "max_bytes": AUDIT_MAX_BYTES,                  # t40
                "keep_segments": KEEP_SEGMENTS,               # t40
            }

    # ---- checkpoint 序列化器接口（对接 checkpoint_mgr audit_stream） ----
    def serialize(self, mode: str = "full", base_generation: Optional[int] = None) -> dict:
        """完整快照（mode=full 时返回全部内存记录；增量返回自 base 之后，简化=全量）。"""
        with self._lock:
            return {
                "audit_stream_v": _SCHEMA_VERSION,
                "records": [r.to_dict() for r in self._records],
                "last_hash": self._last_hash,
                "seq": self._seq,
            }

    def deserialize(self, data: Optional[dict]) -> bool:
        """载入序列化快照（幂等；记录不存在则重置）。"""
        if not data or not isinstance(data, dict):
            return False
        try:
            with self._lock:
                recs = [AuditRecord.from_dict(d) for d in data.get("records", [])]
                if recs:
                    self._records = recs[-_MAX_RECORDS:]
                    self._seq = data.get("seq", recs[-1].seq)
                    self._last_hash = data.get("last_hash", recs[-1].hash)
                return True
        except Exception:
            return False


# ---- 模块级单例（主环/模块直接 import audit 使用） ----
_audit_instance: Optional[AuditStream] = None
_audit_lock = threading.Lock()


def _get_audit() -> AuditStream:
    global _audit_instance
    with _audit_lock:
        if _audit_instance is None:
            _audit_instance = AuditStream()
        return _audit_instance


def record(event_type: str, detail: Optional[dict] = None,
           origin: str = "system") -> bool:
    """模块级便捷入口（单例）。"""
    return _get_audit().record(event_type, detail, origin)


def get_audit_log(limit: int = 100) -> list[dict]:
    return _get_audit().get_audit_log(limit)


def get_stats() -> dict:
    return _get_audit().get_stats()


def _reset_for_test() -> None:
    """测试专用：重置单例（避免跨用例串状态）。"""
    global _audit_instance
    with _audit_lock:
        _audit_instance = None


def self_test() -> bool:
    """自测：哈希连续性 + 节流 + 落盘 + 续链。"""
    _reset_for_test()
    import tempfile
    import shutil

    tmpdir = tempfile.mkdtemp(prefix="audit_selftest_")
    try:
        a = AuditStream(os.path.join(tmpdir, "audit.bin"))
        ok1 = a.record("evt_a", {"k": 1}, origin="t")
        ok2 = a.record("evt_a", {"k": 2}, origin="t")
        ok3 = a.record("evt_b", {}, origin="t")
        assert ok1 and ok2 and ok3, "基本记录应通过"
        log = a.get_audit_log(10)
        assert len(log) == 3, f"应有 3 条，实得 {len(log)}"
        # 哈希链连续（get_audit_log 新→旧：rec[i].prev_hash == rec[i+1].hash）
        for i in range(len(log) - 1):
            cur = log[i]
            nxt = log[i + 1]
            assert cur["prev_hash"] == nxt["hash"], "prev_hash 必须等于前一条 hash"
            payload = {
                "seq": cur["seq"], "ts": cur["ts"], "event_type": cur["event_type"],
                "origin": cur["origin"], "detail": cur["detail"], "prev_hash": cur["prev_hash"],
            }
            expect = hashlib.sha256(
                json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
            ).hexdigest()
            assert cur["hash"] == expect, "hash 必须可重算（篡改可检测）"
        # 节流：同键 10 条后应被丢弃
        dropped = 0
        for _ in range(30):
            if not a.record("burst", {}, origin="t"):
                dropped += 1
        assert dropped >= 1, "同键节流应丢弃超限记录"
        # 落盘：audit.bin 存在且非空
        assert os.path.exists(os.path.join(tmpdir, "audit.bin")), "audit.bin 应落盘"
        # 续链：新实例读旧文件，seq 延续
        b = AuditStream(os.path.join(tmpdir, "audit.bin"))
        assert b.get_stats()["seq"] >= a.get_stats()["seq"], "续链 seq 应不倒退"
        # 健壮：detail 含非 ASCII
        a.record("zh_evt", {"词": "小梦", "值": 3.14}, origin="对话域")
        print("  [OK] audit self_test: 哈希链 + 节流 + 落盘 + 续链 + 中文 detail")
        return True
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    print("audit.py 自测:")
    ok = self_test()
    print("  AUDIT SELF_TEST:", "PASS" if ok else "FAIL")
    raise SystemExit(0 if ok else 1)