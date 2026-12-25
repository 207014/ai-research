# -*- coding: utf-8 -*-
"""
event_stream.py — Event v1 统一事件流总线（阶段 0-A，施工方案 v0.2 阶段0.1 / v0.1 仲裁1）

职责（三件套）：
  1. Event v1 schema 权威定义（单一真相——仲裁1"实施期禁止任何模块再定义私有事件格式"）
  2. validate_event(evt) -> (bool, errors)：必填字段 + 枚举合法性 + hash 可算
  3. EventStream 极简总线：发布/订阅/缓冲/审计钩子
     ——机制复刻 plugin_bus.EventBus（plugin_bus.py:495-543：subscribe/emit/unsubscribe，
        线程锁保护、单处理器异常容错），但**纯标准库独立实现**，不依赖 plugin_bus 可独立运行。

红线：本文件为**新增文件**，不 import / 不修改任何现有模块文件；main.py 不接线（阶段 0 只建文件）。

枚举演进（仲裁1 规则4）：新增枚举值/字段必须先扩本 schema 并过 validate_event；
  本版对 v0.1 仲裁1 的 sub_source 枚举新增 "audio_file"（真实音频文件读入场景，见 SUB_SOURCES）。

验收口径（D10）：validate 合法 5/5 过、非法 2/2 拒、hash 全部可算；
  真实音频事件样本落盘 09_临时\\evt_sample_audio.json（真实数据非模拟）。
"""

import hashlib
import json
import threading
import time
from typing import Any, Callable, Optional

__all__ = [
    "MODALITIES", "EVENT_TYPES", "SUB_SOURCES", "SOURCES",
    "SCHEMA", "REQUIRED_TOP_FIELDS",
    "compute_hash", "new_event", "validate_event", "EventStream",
]

# =====================================================================
# Event v1 枚举（仲裁1：modality 7 枚举收敛；其余枚举见 v0.1 §三仲裁1）
# =====================================================================

MODALITIES = ["audio", "visual", "text", "action", "self", "mixed", "system"]
EVENT_TYPES = [
    "observation", "correction", "pattern", "schema",
    "skill", "stats", "operation", "reflection",
]
SUB_SOURCES = [
    "mic", "loopback", "tts_tap", "screen", "video_file", "image_file",
    "on_response", "planner", "screen_ops", "panel", "ocr",
    "audio_file",          # v0.2 增补：真实音频文件读入场景（枚举演进，先扩 schema 再使用）
    "mic_asr",             # v0.2 增补：语音转写输入（t21 纠正监听：panel 打字 / mic_asr 语音）
    "screen_study",        # v0.2 增补：T12 自主驱动动作①
    "game_play",           # v0.2 增补：T12 自主驱动动作②
    "knowledge_gap",       # v0.2 增补：T12 自主驱动动作③
    "language_practice",   # v0.2 增补：T12 自主驱动动作④
    "experience_replay",   # v0.2 增补：T12 自主驱动动作⑤
]
SOURCES = ["user", "system", "external", "self"]

# =====================================================================
# Event v1 schema 权威定义（v0.1 仲裁1 JSON schema 的字段级权威）
# =====================================================================

SCHEMA: dict = {
    "event_id": {
        "type": str, "required": True,
        "doc": "事件唯一 ID（全局唯一，如 evt_8f3a2c1b）",
    },
    "ts": {
        "type": (int, float), "required": True, "kind": "number",
        "doc": "统一墙钟（time.time()，全链一钟；T2/T7 同决）",
    },
    "ts_mono": {
        "type": (int, float), "required": False, "kind": "number",
        "doc": "单调时钟（可选，需亚毫秒级对齐时使用）",
    },
    "modality": {
        "type": str, "required": True, "enum": MODALITIES,
        "doc": "模态：audio|visual|text|action|self|mixed|system（7 枚举收敛）",
    },
    "event_type": {
        "type": str, "required": True, "enum": EVENT_TYPES,
        "doc": "事件类型：observation|correction|pattern|schema|skill|stats|operation|reflection",
    },
    "sub_source": {
        "type": str, "required": False, "enum": SUB_SOURCES,
        "doc": "采集子来源（区分同模态不同来源；缺失时以 source 兜底）",
    },
    "source": {
        "type": str, "required": True, "enum": SOURCES,
        "doc": "来源：user|system|external|self（对应用途/信任分级）",
    },
    "source_ref": {
        "type": dict, "required": False,
        "doc": "来源指纹（去重/审计）：{path, sha256, seq}",
    },
    "features": {
        "type": dict, "required": False,
        "doc": "模态特征载荷（定长/量化优先；必须 JSON 可序列化）",
    },
    "content": {
        "type": dict, "required": False,
        "doc": "内容载荷：expected_text/asr_text/outcome/playback_text…",
    },
    "self_reference": {
        "type": dict, "required": False,
        "doc": "自我观察标记：{is_self(bool), matched_playback_text}——防自激关键字段",
    },
    "context": {
        "type": dict, "required": False,
        "doc": "上下文：scene/task/session/intent/emotion/surprise/related_event_ids…",
    },
    "meta": {
        "type": dict, "required": False,
        "doc": "元数据：confidence/alignment_status/duration_s/alignment_error_ms/processed_by/learned",
    },
    "hash": {
        "type": str, "required": False,
        "doc": "内容指纹 sha256（canonical JSON 计算；缺省时 validate 可自动补算）",
    },
}

REQUIRED_TOP_FIELDS: list = ["event_id", "ts", "modality", "event_type", "source"]

# 各字段的类型约束（用于 validate 快速检查）
_FIELD_TYPE = {k: v["type"] for k, v in SCHEMA.items()}
_FIELD_ENUM = {k: v.get("enum") for k, v in SCHEMA.items() if "enum" in v}


# =====================================================================
# hash 计算与事件构造
# =====================================================================

def compute_hash(evt: dict) -> str:
    """
    计算 Event v1 内容指纹：对剔除 hash 字段后的 canonical JSON（键排序、
    ensure_ascii=False）取 sha256。要求事件必须可被 json.dumps 序列化。
    若事件含不可序列化对象 → 抛 ValueError（校验器会将其视为非法）。
    """
    evt_c = dict(evt)
    evt_c.pop("hash", None)
    try:
        canonical = json.dumps(
            evt_c, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
        )
    except (TypeError, ValueError) as e:
        raise ValueError(f"事件不可 JSON 序列化，hash 无法计算: {e}")
    return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def new_event(
    event_id: str,
    modality: str,
    event_type: str,
    source: str = "system",
    ts: Optional[float] = None,
    ts_mono: Optional[float] = None,
    sub_source: Optional[str] = None,
    source_ref: Optional[dict] = None,
    features: Optional[dict] = None,
    content: Optional[dict] = None,
    self_reference: Optional[dict] = None,
    context: Optional[dict] = None,
    meta: Optional[dict] = None,
    compute_h: bool = True,
) -> dict:
    """便利构造：按 Event v1 schema 生成事件 dict，默认自动补 hash。"""
    evt: dict = {
        "event_id": event_id,
        "ts": time.time() if ts is None else ts,
        "modality": modality,
        "event_type": event_type,
        "source": source,
    }
    if ts_mono is not None:
        evt["ts_mono"] = ts_mono
    if sub_source is not None:
        evt["sub_source"] = sub_source
    if source_ref is not None:
        evt["source_ref"] = source_ref
    if features is not None:
        evt["features"] = features
    if content is not None:
        evt["content"] = content
    if self_reference is not None:
        evt["self_reference"] = self_reference
    if context is not None:
        evt["context"] = context
    if meta is not None:
        evt["meta"] = meta
    if compute_h:
        evt["hash"] = compute_hash(evt)
    return evt


# =====================================================================
# 校验器（仲裁1：私有格式禁令执行点——一切事件先过这里）
# =====================================================================

def validate_event(evt: Any) -> tuple:
    """
    校验 Event v1（最高权威入口）。

    Args:
        evt: 任意对象（期望 dict）

    Returns:
        (ok: bool, errors: list[str])——ok=False 时 errors 为错误列表（可读、可审计）。
    """
    errors: list = []

    if not isinstance(evt, dict):
        return False, [f"事件必须是 dict，实际为 {type(evt).__name__}"]

    # 1) 必填字段
    for f in REQUIRED_TOP_FIELDS:
        if f not in evt or evt[f] is None or evt[f] == "":
            errors.append(f"缺少必填字段: {f}")

    # 2) 字段类型与枚举
    for f, spec in SCHEMA.items():
        if f not in evt or evt[f] is None:
            continue
        expected = spec["type"]
        if not isinstance(evt[f], expected):
            errors.append(f"字段 {f} 类型错误: 期望 {expected.__name__}，实际 {type(evt[f]).__name__}")
            continue
        if spec.get("kind") == "number":
            val = evt[f]
            if isinstance(val, float) and (val != val or val in (float("inf"), float("-inf"))):
                errors.append(f"字段 {f} 为非法数值(NaN/Inf)")
        enum_values = spec.get("enum")
        if enum_values is not None and evt[f] not in enum_values:
            errors.append(f"字段 {f} 枚举非法: '{evt[f]}' 不在 {enum_values}")

    # 3) hash 可算（若缺 hash 自动补算；若已给则校验是否匹配）
    if not errors:
        try:
            computed = compute_hash(evt)
            if "hash" not in evt or not evt["hash"]:
                evt["hash"] = computed
            elif evt["hash"] != computed:
                errors.append("hash 与内容不匹配（内容被篡改或 hash 过期）")
        except ValueError as e:
            errors.append(str(e))

    return (len(errors) == 0, errors)


# =====================================================================
# EventStream 极简总线（机制复刻 plugin_bus.EventBus，纯标准库独立运行）
# =====================================================================

class EventStream:
    """
    Event v1 事件流总线。

    与 plugin_bus.EventBus（plugin_bus.py:495-543）同机制的极简实现：
      - subscribe/unsubscribe：线程安全（threading.Lock）
      - publish：多处理器容错（单处理器异常不影响其余）
    增强：
      - 订阅键支持 event_type / modality / "*"（全部）三种粒度，发布时按事件
        的 event_type 与 modality 双键分发；
      - 环形缓冲 history()（默认 1000 条，供审计/调试/断点回放）；
      - 审计钩子 on_audit：每条 publish 调用（含被拒事件）回调一次记录。
    纯标准库实现，不依赖 plugin_bus，可独立运行（Event v1 校验逻辑亦不依赖本类）。
    """

    def __init__(self, buffer_size: int = 1000,
                 on_audit: Optional[Callable[[dict], None]] = None,
                 auto_validate: bool = True):
        self._subscribers: dict = {}
        self._lock = threading.Lock()
        self._history: list = []            # 已发布事件（含 event_id）
        self._rejected: list = []           # 被拒事件摘要（审计）
        self._buffer_size = max(10, buffer_size)
        self.on_audit = on_audit
        self.auto_validate = auto_validate
        self._stats = {"published": 0, "rejected": 0, "subscribers": 0}

    # ------------------------------------------------------------------
    # 订阅
    # ------------------------------------------------------------------

    def subscribe(self, key: str, handler: Callable) -> bool:
        """订阅事件。key ∈ {event_type, modality, '*'（全部）}。"""
        with self._lock:
            if key not in self._subscribers:
                self._subscribers[key] = []
            if handler not in self._subscribers[key]:
                self._subscribers[key].append(handler)
                self._stats["subscribers"] = sum(len(v) for v in self._subscribers.values())
                return True
        return False

    def unsubscribe(self, key: str, handler: Callable) -> bool:
        """取消订阅。"""
        with self._lock:
            if key not in self._subscribers:
                return False
            try:
                self._subscribers[key].remove(handler)
                self._stats["subscribers"] = sum(len(v) for v in self._subscribers.values())
                return True
            except ValueError:
                return False

    def unsubscribe_all(self, handler: Callable) -> int:
        """注销某处理器的全部订阅。"""
        removed = 0
        with self._lock:
            for key in list(self._subscribers.keys()):
                while handler in self._subscribers[key]:
                    self._subscribers[key].remove(handler)
                    removed += 1
        self._stats["subscribers"] = sum(len(v) for v in self._subscribers.values())
        return removed

    # ------------------------------------------------------------------
    # 发布
    # ------------------------------------------------------------------

    def publish(self, evt: dict, event_type: Optional[str] = None) -> dict:
        """
        发布一个 Event v1 事件。

        Args:
            evt: Event v1 dict
            event_type: 可选显式分发键（缺省用 evt['event_type']）

        Returns:
            结果 dict：{ok, event_id, errors, delivered}
              ok=False → 事件被拒（校验失败），record 进审计与 rejected 列表。
        """
        ok, errors = validate_event(evt) if self.auto_validate else (True, [])
        record = {
            "ts": time.time(),
            "event_id": evt.get("event_id", "<missing>") if isinstance(evt, dict) else "<invalid>",
            "ok": ok,
            "errors": errors,
            "modality": evt.get("modality") if isinstance(evt, dict) else None,
            "event_type": evt.get("event_type") if isinstance(evt, dict) else None,
        }
        delivered = 0
        if ok and isinstance(evt, dict):
            etype = event_type or evt.get("event_type", "")
            modality = evt.get("modality", "")
            # 环形缓冲（仅成功发布入史；被拒进 rejected 审计）
            with self._lock:
                self._history.append(evt)
                if len(self._history) > self._buffer_size:
                    self._history = self._history[-self._buffer_size:]
            # 按 event_type / modality / "*" 三键分发（去重：同一处理器不重复调用）
            keys = [etype, modality, "*"]
            seen: set = set()
            for key in keys:
                if not key:
                    continue
                with self._lock:
                    handlers = list(self._subscribers.get(key, []))
                for h in handlers:
                    hid = id(h)
                    if hid in seen:
                        continue
                    seen.add(hid)
                    try:
                        h(evt)
                        delivered += 1
                    except Exception:
                        pass  # 容错：一个处理器异常不影响其他（EventBus 同则）
            self._stats["published"] += 1
        else:
            self._stats["rejected"] += 1
            with self._lock:
                self._rejected.append(record)
                if len(self._rejected) > self._buffer_size:
                    self._rejected = self._rejected[-self._buffer_size:]

        if self.on_audit is not None:
            try:
                self.on_audit(record)
            except Exception:
                pass  # 审计钩子异常不影响发布

        return {"ok": ok, "event_id": record["event_id"], "errors": errors,
                "delivered": delivered}

    # ------------------------------------------------------------------
    # 查询与审计
    # ------------------------------------------------------------------

    def history(self, event_type: Optional[str] = None,
                modality: Optional[str] = None, limit: int = 100) -> list:
        """按 event_type/modality 过滤已发布事件（最新在前）。"""
        items = list(reversed(self._history))
        if event_type:
            items = [e for e in items if e.get("event_type") == event_type]
        if modality:
            items = [e for e in items if e.get("modality") == modality]
        return items[:limit]

    def rejected(self, limit: int = 100) -> list:
        """最近被拒事件记录（审计）。"""
        return list(reversed(self._rejected))[:limit]

    def stats(self) -> dict:
        """总线统计。"""
        with self._lock:
            return {
                "published": self._stats["published"],
                "rejected": self._stats["rejected"],
                "subscribers": self._stats["subscribers"],
                "history_size": len(self._history),
                "rejected_size": len(self._rejected),
            }


# =====================================================================
# 辅助：组织真实音频事件的 simple 特征（阶段 0-A 验收样本用；独立可测）
# =====================================================================

def audio_simple_features(pcm: Any, sample_rate: int = 16000) -> dict:
    """
    从真实音频 PCM（float32 一维）计算简单可 JSON 序列化的声学特征。
    纯 numpy，无神经网络（对齐 sound_event_classifier 的"谱特征+统计"精神）。
    返回：{rms, peak_db, spectral_centroid_hz, spectral_bandwidth_hz,
           zero_crossing_rate, sample_rate, duration_s, n_samples}
    """
    import numpy as np

    x = np.asarray(pcm, dtype=np.float32)
    if x.ndim > 1:
        x = np.mean(x, axis=1)  # 立体声下混
    x = np.reshape(x, -1)
    if x.size == 0:
        raise ValueError("空音频")

    n = x.size
    rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))
    peak = float(np.max(np.abs(x)))

    fft = np.fft.rfft(x.astype(np.float64))
    mag = np.abs(fft)
    freqs = np.fft.rfftfreq(n, d=1.0 / sample_rate)
    if mag.sum() > 0:
        centroid = float(np.sum(freqs * mag) / np.sum(mag))
        variance = float(np.sum(mag * (freqs - centroid) ** 2) / np.sum(mag))
        bandwidth = float(np.sqrt(max(variance, 0.0)))
    else:
        centroid = 0.0
        bandwidth = 0.0

    sign = np.sign(x)
    zcr = float(np.mean(sign[1:] != sign[:-1])) if n > 1 else 0.0

    return {
        "rms": rms,
        "peak_db": 20.0 * float(np.log10(peak + 1e-12)),
        "spectral_centroid_hz": centroid,
        "spectral_bandwidth_hz": bandwidth,
        "zero_crossing_rate": zcr,
        "sample_rate": int(sample_rate),
        "duration_s": float(n / sample_rate),
        "n_samples": int(n),
    }


# =====================================================================
# 快速自测（python event_stream.py）
# =====================================================================

def _test() -> bool:
    """自测：5 合法 + 2 非法 + 总线三键分发 + 审计钩子。"""
    print("[TEST] event_stream.py — Event v1 校验器 + 总线 自测")

    # T1: 5 个合法事件（不同 modality）
    valid = [
        new_event("evt_a1", "audio", "observation", source="system",
                  sub_source="mic", features={"rms": 0.01},
                  content={"asr_text": "你好"}, meta={"confidence": 0.9}),
        new_event("evt_a2", "visual", "observation", source="self",
                  sub_source="screen", features={"roi_count": 3}),
        new_event("evt_a3", "action", "operation", source="system",
                  sub_source="screen_ops", features={"action_type": "click"}),
        new_event("evt_a4", "self", "reflection", source="self",
                  sub_source="experience_replay", self_reference={"is_self": True},
                  context={"session": "agentic_x"}),
        new_event("evt_a5", "mixed", "pattern", source="external",
                  sub_source="video_file", features={"signature_64": [0.0] * 64},
                  context={"scene": "game"}),
    ]
    for evt in valid:
        ok, errors = validate_event(evt)
        assert ok, f"合法事件被误拒: {evt['event_id']} {errors}"
        assert "hash" in evt and evt["hash"].startswith("sha256:"), "hash 缺失"
    print(f"  [PASS] T1: 合法 5/5 通过，hash 全部可算")

    # T2: 2 个非法事件（缺字段 / 枚举错）
    bad1 = {"ts": time.time(), "modality": "audio", "event_type": "observation",
            "source": "system"}                      # 缺 event_id
    bad2 = new_event("evt_b2", "bogus_modality", "observation", source="system")  # 枚举错
    r1 = validate_event(bad1)
    r2 = validate_event(bad2)
    assert not r1[0] and any("event_id" in e for e in r1[1]), f"缺字段未被拒: {r1}"
    assert not r2[0] and any("modality" in e for e in r2[1]), f"枚举错未被拒: {r2}"
    print(f"  [PASS] 非法 2/2 拒绝（缺 event_id / modality 枚举错）")
    print(f"        详: {r1[1]} ; {r2[1]}")

    # T3: 总线三键分发 + 审计
    bus = EventStream(on_audit=lambda rec: None)
    got = []

    def h_all(e): got.append(("all", e["event_id"]))
    def h_audio(e): got.append(("audio", e["event_id"]))
    def h_obs(e): got.append(("obs", e["event_id"]))

    assert bus.subscribe("*", h_all)
    assert bus.subscribe("audio", h_audio)
    assert bus.subscribe("observation", h_obs)
    res = bus.publish(valid[0])                      # audio+observation → 3 键命中 3 处理器
    assert res["ok"] and res["delivered"] == 3, f"总线分发异常: {res}"
    assert len([g for g in got if g[1] == "evt_a1"]) == 3
    res5 = bus.publish(valid[4])                     # mixed+pattern → 仅 '*' 订阅者命中（pattern/mixed 键无人订阅）
    assert res5["ok"] and res5["delivered"] == 1, f"pattern 分发异常: {res5}"
    assert len([g for g in got if g[1] == "evt_a5"]) == 1
    # 被拒事件入审计
    res_bad = bus.publish(bad2)
    assert not res_bad["ok"]
    assert len(bus.rejected()) == 1 and bus.rejected()[0]["event_id"] == "evt_b2"
    # history 过滤
    assert len(bus.history(modality="audio")) == 1 and len(bus.history(event_type="pattern")) == 1
    assert bus.stats()["published"] == 2 and bus.stats()["rejected"] == 1
    # 取消订阅
    assert bus.unsubscribe("audio", h_audio)
    print("  [PASS] 总线：三键分发 3/3、被拒审计、history 过滤、统计、退订")

    print(f"\n  [PASS] event_stream 自测通过")
    return True


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    _test()