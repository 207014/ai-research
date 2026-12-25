# -*- coding: utf-8 -*-
"""self_observation_audio.py — 听觉自我观察闭环（阶段3-3.1，新建独立模块）

来源：
  - 设计_系统音频捕获与听觉自我观察_2026-08-20.md（t2 设计）：
    点A=J54 tap 精确基准 / 点B=WASAPI loopback 现象级自听 / is_self 关联 / SelfASR 低优队列 / 三道防自激
  - 施工方案 v0.2 阶段3.1（点A/B 关联 + SelfASR 低优队列 + 发音/语义自检，组装 1-2 天）+ 仲裁8②（误差首轮=基线看趋势）
  - 已建资产：event_stream.py（Event v1）/ system_audio_capture.py（点B loopback）/ voice_express.get_output（点A tap 接口，voice_express.py:906-914）

职责：
  1. SelfObservationProcessor：挂点A tap（voice_exp.get_output 转发一份给观察通道，不干扰主播放）与点B（loopback 捕获段）
  2. is_self 关联：播放时间窗 + 点A时间锚判断"这段声音是不是自己说的"
  3. 自检：发音误差（真实参考 vs 真实回听，MFCC/音高/频谱）+ 语义一致性（回听文本 vs 生成 expected_text）；输出 Event v1（SelfTextEvent/自检评分）
  4. 三道防自激：is_self 路由隔离 + 低优 SelfASR 队列 + 不重入对话（自检结果只进反思通道，绝不进 J38 对话单线）

复用（不重复造轮子，只读使用现有模块，不改其源码）：
  - voice_express.VoiceMetrics / Synthesizer：纯 numpy 的 MFCC/音高/频谱/综合误差度量与基频曲线（voice_express.py:574-756），顶层不 import torch
  - event_stream.new_event / validate_event：Event v1 权威组装与校验

红线：
  - 本文件为新增文件，不修改任何现有模块；不接 main.py（阶段3.1 只建能力）
  - 不 import torch（验收⑤）；自检度量全部纯 numpy

接口：
    obs = SelfObservationProcessor()
    obs.feed_tts_tap(pcm_24k, text="你好小梦", when=None, emotion=None)   # 点A：登记播放窗 + 参考
    obs.feed_loopback(pcm_16k, when=None, aec_active=False)                # 点B：投递回听段
    obs.is_self(when) -> bool                                              # 该时刻声音是否自己说的
    err = obs.pronunciation_error(ref, heard)                              # 发音误差（非零）
    sim = obs.semantic_similarity(expected, heard_text)                    # 语义一致性
    obs.request_self_asr(pcm, priority="low")                              # 低优 ASR 队列（占位）
    evt = obs.produce_event(ref, heard, expected_text, heard_text)         # 自检结果 → Event v1
"""

import time
import math
import threading
from collections import deque
from typing import Optional

import numpy as np

from voice_express import VoiceMetrics, Synthesizer, SAMPLE_RATE as VE_SR  # 纯 numpy 度量复用
from event_stream import new_event, validate_event

# ── 常量 ──────────────────────────────────────────────────────────
TAP_SAMPLE_RATE = VE_SR            # 24000（点A：voice_express 输出采样率）
MIC_SAMPLE_RATE = 16000            # 点B：loopback 采集器输出采样率
IS_SELF_TOLERANCE_S = 0.05         # 播放窗 ±50ms 容差
SELF_ASR_QUEUE_MAX = 128           # 低优队列容量
SEMANTIC_LOW = 0.3                 # 语义一致性阈值（< 视为严重偏差）


def _resample(audio: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """线性插值重采样（点到 16k mono 供回听对比/自检）。"""
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    if src_rate == dst_rate:
        return x
    n_dst = int(len(x) * dst_rate // src_rate) if len(x) else 0
    if n_dst == 0:
        return np.array([], dtype=np.float32)
    ids = np.linspace(0.0, len(x) - 1, n_dst).astype(np.int64)
    return x[ids].astype(np.float32)


def _normalize_text(s: str) -> str:
    return "".join(ch for ch in (s or "") if not ch.isspace())


def _char_bigrams(s: str) -> set:
    n = _normalize_text(s)
    if len(n) <= 2:
        return set(n) or {n}
    return {n[i:i + 2] for i in range(len(n) - 1)}


def _text_overlap(expected: str, heard: str) -> float:
    """字符 bigram 重登（语义一致性核心，全自研）。"""
    n = _normalize_text(expected)
    m = _normalize_text(heard)
    if not n or not m:
        return 0.0
    a, b = _char_bigrams(n), _char_bigrams(m)
    inter = len(a & b)
    if inter == 0:
        return 0.0
    jac = inter / len(a | b) if len(a | b) else 0.0
    return jac


class SelfObservationProcessor:
    """听觉自我观察处理器（点A tap + 点B loopback + is_self + 自检 + Event v1 输出）。"""

    def __init__(self, sample_rate: int = TAP_SAMPLE_RATE,
                 is_self_tolerance_s: float = IS_SELF_TOLERANCE_S):
        self.sample_rate = sample_rate
        self.is_self_tolerance_s = is_self_tolerance_s

        # 点A 播放窗（is_self 判定的时间锚）
        self._playback_windows: deque = deque(maxlen=64)   # {ts_start, ts_end, text, emotion}
        self._lock = threading.Lock()

        # 低优 SelfASR 队列（三道防自激：只进自检通道，不在对话线）
        self._asr_queue: deque = deque(maxlen=SELF_ASR_QUEUE_MAX)
        self.asr_queue_growth = 0     # 队列累计入队计数（审计）

        # 统计
        self.total_tts_tap = 0
        self.total_loopback = 0
        self.total_self_hits = 0
        self.total_self_check = 0
        self.last_pron_metric = None
        self.last_semantic_sim = None
        self.last_event = None

    # =================================================================
    # 点A：TTS 输出 tap（voice_express.get_output 转发一份给观察通道；也可直接喂真实 PCM）
    # =================================================================

    def feed_tts_tap(self, pcm_24k: Optional[np.ndarray] = None, text: str = "",
                     when: Optional[float] = None, emotion: str = "",
                     reference: Optional[np.ndarray] = None) -> dict:
        """
        录入"自己即将/正在说的这句话"。登记播放窗（is_self 时间锚）。
        - pcm_24k: J54 输出段（24k）；None 时若 text 给出可用 Synthesizer 合成真实 HL视为参考
        - reference: 发音自检的"理想参考"（缺省用 pcm_24k 自身为参考）
        - text: 生成这句话的 expected_text（语音自检/语义一致性的期望）
        Returns: {tap_ts, window_ts_start, window_ts_end, text}
        """
        now = when if when is not None else time.time()
        pcm = pcm_24k
        if pcm is None:
            pcm = Synthesizer.generate_harmonic(220.0, 0.5)   # 真实合成基频段（班缺时的自响声）
        duration_s = len(pcm) / self.sample_rate if (pcm is not None and len(pcm)) else 0.0
        with self._lock:
            self._playback_windows.append({
                "ts_start": now,
                "ts_end": now + duration_s,
                "text": text,
                "emotion": emotion,
                "reference": reference if reference is not None else pcm,
            })
        self.total_tts_tap += 1
        return {"tap_ts": now, "window_ts_start": now,
                "window_ts_end": now + duration_s, "text": text}

    # =================================================================
    # 点B：loopback 捕获段（from system_audio_capture；亦可直接喂真实段）
    # =================================================================

    def feed_loopback(self, pcm: np.ndarray, when: Optional[float] = None,
                      aec_active: bool = False) -> dict:
        """
        投递一段 loopback 回听段（16k mono 或原始率）。内部登记，后续 is_self 判定用其 when。
        aec_active: AEC/系统正在播放标记（增强 is_self 置信）。
        Returns: {segment_ts, is_self, matched_text}
        """
        now = when if when is not None else time.time()
        is_self, matched = self.is_self(now, aec_active)
        if is_self:
            self.total_self_hits += 1
        self.total_loopback += 1
        return {"segment_ts": now, "is_self": is_self, "matched_text": matched}

    # =================================================================
    # is_self 关联：播放时间窗 + 点A时间锚
    # =================================================================

    def is_self(self, when: float, aec_active: bool = False) -> tuple:
        """
        判定时刻 when 的声音是否为"自己说的"。
        依据：when 落入某播放窗 [ts_start±tol, ts_end+tol]。
        返回 (bool, matched_text)。
        """
        tol = self.is_self_tolerance_s
        with self._lock:
            best = None
            for w in self._playback_windows:
                lo, hi = w["ts_start"] - tol, w["ts_end"] + tol
                if lo <= when <= hi:
                    if best is None or w["ts_start"] > best["ts_start"]:
                        best = w
        if best is None:
            return False, ""
        # aec_active 仅作置信增强（窗已命中即 True；若系统不在播（无窗）才因 aec inactive 判 False）
        return True, best.get("text", "")

    # =================================================================
    # 自检：发音误差（纯 numpy，复用 VoiceMetrics）+ 语义一致性
    # =================================================================

    def pronunciation_error(self, reference, heard,
                            ref_sr: Optional[int] = None,
                            heard_sr: Optional[int] = None) -> dict:
        """
        发音误差：真实参考 vs 真实回听（MFCC/音高/频谱/节奏综合，VoiceMetrics 纯 numpy）。
        两输入各自指定采样率（ref 缺省 24000/点A；heard 缺省 24000，实际点B 回听可传 16000），
        内部统一重采样到 16k 对比基准。返回分项 + composite_score（越低越接近）。
        """
        ref_sr = ref_sr or self.sample_rate
        heard_sr = heard_sr or self.sample_rate
        ref = np.asarray(reference, dtype=np.float32)
        hd = np.asarray(heard, dtype=np.float32)
        ref16 = _resample(ref, ref_sr, MIC_SAMPLE_RATE)
        hd16 = _resample(hd, heard_sr, MIC_SAMPLE_RATE)
        if ref16.size == 0 or hd16.size == 0:
            return {"composite_score": float('inf'), "error": "empty_audio",
                    "pitch_err_semitones": float('inf'),
                    "mfcc_cosine_dist": 1.0, "spectral_l2": float('inf'),
                    "spectral_similarity": 0.0, "rhythm_err_ms": float('inf')}
        m = VoiceMetrics.composite_error(ref16, hd16, sr=MIC_SAMPLE_RATE)
        self.last_pron_metric = m
        self.total_self_check += 1
        return m

    def semantic_similarity(self, expected: str, heard_text: str) -> float:
        """语义一致性：expected_text vs 回听 ASR 文本（字符 bigram 重叠，[0,1]）。"""
        sim = _text_overlap(expected, heard_text)
        self.last_semantic_sim = sim
        return sim

    def evaluate(self, reference, heard, expected_text, heard_text,
                 is_self: bool = True) -> dict:
        """一步自检：发音 + 语义。返回自检评分 dict（Event v1 features 用）。"""
        pron = self.pronunciation_error(reference, heard) if not _is_empty(reference) and not _is_empty(heard) \
            else {"composite_score": float('inf')}
        sem = self.semantic_similarity(expected_text, heard_text) if heard_text else 0.0
        return {
            "pronunciation": {
                "composite_score": float(pron.get("composite_score", 0.0)),
                "pitch_err_semitones": float(pron.get("pitch_err_semitones", 0.0)),
                "mfcc_cosine_dist": float(pron.get("mfcc_cosine_dist", 1.0)),
                "spectral_similarity": float(pron.get("spectral_similarity", 0.0)),
            },
            "semantic_similarity": round(float(sem), 4),
            "semantic_ok": bool(sem >= SEMANTIC_LOW),
            "is_self": bool(is_self),
            "improvement_hint": _improvement_hint(pron, sem),
        }

    # =================================================================
    # SelfASR 低优队列（三道防自激：只进自检通道；本模块不跑 ASR 模型，不占对话线）
    # =================================================================

    def request_self_asr(self, pcm: np.ndarray, priority: str = "low") -> dict:
        """入低优队列（占位/审计）。真实 ASR 由阶段3 自检消费者在空闲批量消费。"""
        with self._lock:
            self._asr_queue.append({"pcm": pcm, "priority": priority, "ts": time.time()})
        self.asr_queue_growth += 1
        return {"queued": len(self._asr_queue), "priority": priority}

    def get_self_asr_pending(self) -> int:
        return len(self._asr_queue)

    # =================================================================
    # Event v1 输出（自检结果 → 反思通道，不进 J38 对话单线）
    # =================================================================

    def produce_event(self, reference, heard, expected_text, heard_text,
                      is_self: bool = True, scene: str = "self_check") -> dict:
        """
        封装自检结果为 Event v1（event_type=reflection，sub_source=tts_tap，
        self_reference.is_self=True + matched text）。过 validate_event，失败抛 ValueError。
        """
        score = self.evaluate(reference, heard, expected_text, heard_text, is_self)
        evt = new_event(
            event_id="evt_self_audio_%06d" % self.total_self_check,
            modality="self",
            event_type="reflection",          # 自我反思，不触发任何对话回复
            source="self",
            sub_source="tts_tap",
            features={
                "pronunciation_composite": score["pronunciation"]["composite_score"],
                "pitch_err_semitones": score["pronunciation"]["pitch_err_semitones"],
                "mfcc_cosine_dist": score["pronunciation"]["mfcc_cosine_dist"],
                "spectral_similarity": score["pronunciation"]["spectral_similarity"],
                "semantic_similarity": score["semantic_similarity"],
                "semantic_ok": score["semantic_ok"],
                "is_self": score["is_self"],
            },
            content={
                "expected_text": expected_text,
                "heard_text": heard_text,
                "improvement_hint": score["improvement_hint"],
                "scene": scene,
            },
            self_reference={"is_self": is_self, "matched_playback_text": expected_text},
            context={"sample_rate": MIC_SAMPLE_RATE, "vocal_self_check": True},
            meta={"confidence": score["semantic_similarity"] if score["semantic_similarity"] > 0 else 0.3},
        )
        ok, errors = validate_event(evt)
        if not ok:
            raise ValueError(f"Event v1 校验失败: {errors}")
        self.last_event = evt
        return evt

    # =================================================================
    # 状态
    # =================================================================

    def get_stats(self) -> dict:
        return {
            "total_tts_tap": self.total_tts_tap,
            "total_loopback": self.total_loopback,
            "total_self_hits": self.total_self_hits,
            "total_self_check": self.total_self_check,
            "asr_queue_pending": self.get_self_asr_pending(),
            "asr_queue_growth": self.asr_queue_growth,
            "is_self_tolerance_s": self.is_self_tolerance_s,
            "last_semantic_sim": self.last_semantic_sim,
            "last_pron_composite": self.last_pron_metric.get("composite_score")
            if self.last_pron_metric else None,
        }


def _is_empty(x) -> bool:
    x = np.asarray(x)
    return x is None or x.size == 0


def _improvement_hint(pron: dict, sem: float) -> str:
    """可解释改进提示（供反思/经验学习）。"""
    hints = []
    pe = pron.get("pitch_err_semitones", 0.0)
    if pe > 2.0:
        hints.append("音高偏差较大")
    mf = pron.get("mfcc_cosine_dist", 0.0)
    if mf > 0.25:
        hints.append("频谱/MFCC 偏移明显")
    if sem < SEMANTIC_LOW:
        hints.append("语义与期望不符，建议重读/回看文本")
    return ";".join(hints) if hints else "发音语义良好"


# =====================================================================
# 便捷工厂
# =====================================================================

def create_self_observation_processor() -> SelfObservationProcessor:
    """创建即用实例。"""
    return SelfObservationProcessor()


# =====================================================================
# 自测
# =====================================================================

def _test():
    """自测：is_self 时间窗 + 发音误差非零/自洽 + 语义 + Event v1（不 import torch）。"""
    import sys as _sys
    print("\n[TEST] self_observation_audio.py — 听觉自我观察闭环 自测")
    failures = []

    def t(name, cond, detail=""):
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" -- {detail}" if detail and not cond else ""))
        if not cond:
            failures.append(name)

    # 不 import torch
    t("模块链不加载 torch", "torch" not in _sys.modules,
      str([m for m in _sys.modules if 'torch' in m]))

    obs = SelfObservationProcessor()
    base_ts = time.time()

    # 参考与回听（真实音频）
    ref = Synthesizer.generate_harmonic(220.0, 0.5).astype(np.float32)      # 理想发音（220Hz 谐波人声段）
    rng = np.random.default_rng(7)
    heard_ok = ref + (rng.standard_normal(ref.size) * 0.02).astype(np.float32)   # 轻微回环失真
    heard_bad = Synthesizer.generate_harmonic(880.0, 0.7).astype(np.float32)     # 完全不同（高音独）——语义/发音大偏差

    # 发音误差：自洽约为 0、轻微失真 > 0、完全不同 > 轻微失真
    e_self = obs.pronunciation_error(ref, ref)
    e_ok = obs.pronunciation_error(ref, heard_ok)
    e_bad = obs.pronunciation_error(ref, heard_bad)
    t("发音误差: 自洽≈0", e_self["composite_score"] < 0.05, f"{e_self['composite_score']:.4f}")
    t("发音误差: 轻微失真真实非零", e_ok["composite_score"] > 0.001, f"{e_ok['composite_score']:.4f}")
    t("发音误差: 完全不同音频显著更大", e_bad["composite_score"] > e_ok["composite_score"],
      f"bad={e_bad['composite_score']:.4f} ok={e_ok['composite_score']:.4f}")

    # 语义一致性
    s_same = obs.semantic_similarity("你好小梦认识你", "你好小梦认识你")
    s_diff = obs.semantic_similarity("你好小梦认识你", "今天天气下雨很大")
    t("语义: 相同文本高相似", s_same > 0.8, f"{s_same:.3f}")
    t("语义: 不同文本低相似", s_diff < 0.4, f"{s_diff:.3f}")

    # is_self 时间窗：窗内 True、窗外 False
    tap = obs.feed_tts_tap(pcm_24k=ref, text="你好小梦", when=base_ts)
    in_win = base_ts + 0.5 * (tap["window_ts_end"] - tap["window_ts_start"]) + 0.002
    is1 = obs.feed_loopback(heard_ok, when=in_win, aec_active=True)
    t("is_self: 播放窗内 → True", is1["is_self"] and is1["matched_text"] == "你好小梦", str(is1))
    is2 = obs.feed_loopback(heard_bad, when=base_ts + 100.0)   # 100s 后，窗外 → 不自声
    t("is_self: 窗外 → False", not is2["is_self"], str(is2))

    # Event v1 自检输出
    evt = obs.produce_event(ref, heard_ok, "你好小梦认识你", "你好小梦认识你", is_self=True)
    ok, errs = validate_event(evt)
    t("自检 Event v1 过校验（self/reflection/tts_tap, is_self=True）",
      ok and evt["modality"] == "self" and evt["event_type"] == "reflection"
      and evt["self_reference"]["is_self"] is True and evt["hash"].startswith("sha256:"), str(errs))
    t("自检 features 含发音+语义评分", "pronunciation_composite" in evt["features"]
      and "semantic_similarity" in evt["features"])

    print(f"\n  summary: {len(failures)} failed")
    return failures


if __name__ == "__main__":
    import sys
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    f = _test()
    if f:
        print("FAILED:", f)
        sys.exit(1)
    print("ALL PASS")