# -*- coding: utf-8 -*-
"""
trace_store.py — 决策轨迹存储（S8 可解释 J33 扩展，t22 队长施工 2026-08-23）

图纸《施工图纸_决策可解释性》：J33 每次决策写五要素轨迹（EFE MI 贡献/理由/因果边/图式/记忆），
轨迹 = 环形缓冲(4096) + 线程安全 + 定期由 J42 审计固化。

单写者纪律（图纸 §3+附录 H）：**只有决策侧（efe_core/planner）写本 store**；
解释生成器（metacognition J40）只读引用——结构上杜绝解释与决策漂移。
"""
import threading
import time
from collections import deque


class TraceStore:
    """决策轨迹环形缓冲（容量默认 4096，图纸 §1.2）。"""

    def __init__(self, capacity: int = 4096):
        self._buf: deque = deque(maxlen=capacity)
        self._lock = threading.Lock()
        self._seq = 0

    def append(self, trace: dict) -> int:
        """写一条轨迹（决策侧专用）。返回 seq 号。"""
        with self._lock:
            self._seq += 1
            rec = dict(trace)
            rec["_seq"] = self._seq
            rec["_ts"] = time.time()
            self._buf.append(rec)
            return self._seq

    def get(self, seq: int = None, limit: int = 20) -> list:
        """读轨迹（解释层只读）。seq=None → 最近 limit 条（新→旧）；否则精确取。"""
        with self._lock:
            if seq is not None:
                for rec in reversed(self._buf):
                    if rec.get("_seq") == seq:
                        return [rec]
                return []
            return list(self._buf)[-limit:][::-1]

    def by_intent_id(self, intent_id: str) -> dict:
        """按意图 id 取某条轨迹（面板深层视图用）。"""
        with self._lock:
            for rec in reversed(self._buf):
                if rec.get("intent_id") == intent_id:
                    return rec
        return {}

    def size(self) -> int:
        with self._lock:
            return len(self._buf)

    def snapshot(self, limit: int = 1000) -> list:
        """审计固化用：拷贝前 limit 条（旧→新）。"""
        with self._lock:
            return list(self._buf)[-limit:]


# 全局唯一实例（模块级单例，决策侧/解释侧共用）
TRACE_STORE = TraceStore()


def record_trace(intent_id: str, action: int, mi_contrib: dict,
                 reason: str = "", causal: list = None,
                 schema_ids: list = None, memory_ids: list = None,
                 mi_bits: float = None, confidence: float = None,
                 extra: dict = None) -> int:
    """J33 决策轨迹五要素写入（唯一写口，供 efe_core/planner 调用）。

    字段（图纸 §1.2）:
      ① mi_contrib: 各候选 MI 贡献 {candidate: nats}（决策时实际算的）
      ② reason:     选中路径理由（数值对比，如 "MI 最高 0.8 vs 0.5"）
      ③ causal:     依赖的因果边 [("x","y"), ...]（世界模型，可空）
      ④ schema:     图式 ids
      ⑤ memory:     记忆 ids
      mi_bits/confidence 由解释层/审计补充可空（t54/J40 已有）。
    """
    trace = {
        "intent_id": intent_id,
        "action": int(action),
        "mi_contrib": dict(mi_contrib or {}),
        "reason": reason or "",
        "causal": list(causal or []),
        "schema": list(schema_ids or []),
        "memory": list(memory_ids or []),
        "mi_bits": mi_bits,
        "confidence": confidence,
    }
    if extra:
        trace.update(extra)
    return TRACE_STORE.append(trace)


# =====================================================================
# 自测（红绿）
# =====================================================================

def _test():
    print("========================================")
    print("trace_store.py — 决策轨迹存储自测")
    print("========================================")
    s = TraceStore(capacity=4)             # 小容量测环形
    seq0 = s.append({"intent_id": "i0", "action": 0, "mi_contrib": {"a": 0.1}})
    assert seq0 == 1
    s.append({"intent_id": "i1", "action": 1, "mi_contrib": {"a": 0.2}})
    s.append({"intent_id": "i2", "action": 2, "mi_contrib": {"a": 0.3}})
    s.append({"intent_id": "i3", "action": 3, "mi_contrib": {"a": 0.4}})
    s.append({"intent_id": "i4", "action": 4, "mi_contrib": {"a": 0.5}})  # 溢出 i0
    assert s.size() == 4, f"环形容量: {s.size()}"
    assert s.by_intent_id("i0") == {}, "i0 应被挤出"
    assert s.by_intent_id("i4")["action"] == 4
    recs = s.get(limit=2)
    assert recs[0]["intent_id"] == "i4", "最近在前"
    print("  [PASS] 环形缓冲 + 挤出去重 + 最近在前")
    # 全局单例可写
    g = TRACE_STORE.append({"intent_id": "g0", "action": 0, "mi_contrib": {}})
    assert g >= 1
    print("  [PASS] 全局单例 TRACE_STORE")
    print("\n[ALL PASS] trace_store 自测通过")


if __name__ == "__main__":
    _test()