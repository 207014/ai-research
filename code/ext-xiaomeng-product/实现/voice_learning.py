# -*- coding: utf-8 -*-
"""
voice_learning — 发声学习模块（J55）

Step 15 发声学习：听自身发声 → 对比目标参考 → 误差度量 → 调参增量 → 写回参数基线。

接线:
  IN:  自身发声反馈（J54 返回，来自 voice_express.get_latest_output()）
       目标参考音频（参考库）
  OUT: J55 调参增量 → voice_express.adjust_params()（参数基线巩固）

误差度量（全系统数学化审计报告 §Step 15，全部纯数学）:
  - 音高误差: |f0_target - f0_synth|（半音）
  - 频谱距离: ‖log Mel_target - log Mel_synth‖₂（L2 谱距离）
  - 节奏误差: |duration_target - duration_synth|（ms）
  - MFCC 距离: ‖MFCC_target - MFCC_synth‖_cosine（余弦距离）
  - 综合得分: score = w_p·P_err + w_s·S_err + w_r·R_err

学习策略:
  - 单轮: 误差 → 参数增量（梯度下降式，符号由误差方向决定）
  - 长期: 增量 EMA 平滑 → 巩固期写回 voice_express 参数基线
  - 异步: 学习请求入队，后台线程消费，不阻塞主感知/主对话
  - 巩固: 每 N 轮或总调整量超过阈值时，一次性写回（防抖）
"""

import threading
import time
import math
from collections import deque
from typing import Optional, Dict, List, Tuple
from enum import Enum

import numpy as np

# 从 voice_express 复用合成器与度量（不重复实现数学）
from voice_express import Synthesizer, VoiceMetrics, SAMPLE_RATE


# =====================================================================
# 常量
# =====================================================================

# 学习速率（参数增量系数）
LEARNING_RATE = 0.05
# 误差反馈的缩放系数
ERROR_SCALE = 0.5
# EMA 平滑因子（增量）
DELTA_EMA_ALPHA = 0.3
# 巩固阈值：累计调整次数达到此值触发写回
CONSOLIDATION_THRESHOLD = 5
# 队列容量
LEARNING_QUEUE_MAX = 64
# 综合误差的权重（审计报告公式）
W_PITCH = 0.4
W_SPECTRAL = 0.4
W_RHYTHM = 0.2

# 参数映射：每个误差名称 → 对应要调整的 voice_express 参数
PARAM_MAP = {
    'pitch': [
        ('singing_vibrato_depth', 'minus'),   # 音高误差大 → 减小颤音深度
        ('speech_pitch_mod', 'plus'),         # 音高误差大 → 抬升言语音高调制
    ],
    'spectral': [
        ('singing_harmonic_ratio', 'minus'),  # 频谱误差大 → 降低谐波含量
        ('imitation_harmonic_mix', 'minus'),
    ],
    'rhythm': [
        ('speech_rate_mod', 'plus'),          # 节奏误差大 → 调整语速调制
    ],
    'emotional': [
        ('emotional_amplitude', 'minus'),     # 情绪声误差大 → 降低振幅
    ],
}


# =====================================================================
# 调参增量结构
# =====================================================================

class ParameterDelta:
    """
    调参增量（J55 输出）。
    由学习器产生，作用于 voice_express 参数基线。

    Fields:
        deltas: {param_name: delta_value} 增量字典
        error: 触发本增量的综合误差
        round: 学习轮次
        ts: 时间戳
    """

    def __init__(self, deltas: Dict[str, float],
                 error: float = 0.0,
                 round: int = 0,
                 ts: Optional[float] = None):
        self.deltas = deltas
        self.error = error
        self.round = round
        self.ts = ts if ts is not None else time.time()

    def to_dict(self) -> dict:
        return {
            'deltas': dict(self.deltas),
            'error': float(self.error),
            'round': self.round,
            'ts': float(self.ts),
        }


# =====================================================================
# VoiceLearning（发声学习者）
# =====================================================================

class VoiceLearning:
    """
    发声学习者（J55）。

    核心流程:
        1. compute_error(target, synth) → 综合误差（纯数学度量）
        2. learn_cycle(target, synth) → 单轮学习，产生调参增量
        3. request_learning(target, synth) → 异步学习（不阻塞）
        4. consolidate() → 巩固：累积增量写回 voice_express 参数基线

    线程模型:
        - 异步请求入队（请求线程：主感知/主对话不受阻塞）
        - 后台线程消费队列并计算增量
        - 巩固器定期把累积增量一次性写回（防抖）
    """

    def __init__(self, learning_rate: float = LEARNING_RATE,
                 error_scale: float = ERROR_SCALE,
                 consolidation_threshold: int = CONSOLIDATION_THRESHOLD,
                 sr: int = SAMPLE_RATE):
        """
        Args:
            learning_rate: 参数增量系数
            error_scale: 误差反馈缩放
            consolidation_threshold: 巩固阈值（轮次数）
            sr: 采样率
        """
        self.learning_rate = learning_rate
        self.error_scale = error_scale
        self.consolidation_threshold = consolidation_threshold
        self.sr = sr

        # 学习队列（异步）
        self._queue: deque = deque(maxlen=LEARNING_QUEUE_MAX)

        # 累积增量状态（巩固期写回）
        self._accumulated_deltas: Dict[str, float] = {}
        self._round_count = 0
        self._consolidate_count = 0

        # 历史记录
        self.history: deque = deque(maxlen=200)  # 每轮参数增量记录

        # 线程
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

        # 统计
        self.total_adjustments = 0
        self.total_errors = []
        self.last_error: Optional[dict] = None
        self._last_delta: Optional[ParameterDelta] = None

        # 巩固回调（由 voice_express.adjust_params 提供）
        self.on_consolidate: Optional[callable] = None

    # ── 启动/停止 ──────────────────────────────────────────────────

    def start(self):
        """启动学习线程（异步消费）"""
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._learning_loop,
                                        daemon=True,
                                        name="voice-learning")
        self._thread.start()

    def stop(self):
        """停止学习线程"""
        self._running = False
        if self._thread:
            self._thread.join(timeout=1.0)
            self._thread = None

    @property
    def is_running(self) -> bool:
        return self._running

    # ── 误差度量（纯数学，审计报告公式） ──────────────────────────

    def compute_error(self, target_audio: np.ndarray,
                      synth_audio: np.ndarray) -> dict:
        """
        计算综合误差（J55 误差度量）。

        Args:
            target_audio: 目标参考音频
            synth_audio: 自身发声输出

        Returns:
            {
                'pitch_err_semitones': float,
                'mfcc_cosine_dist': float,
                'spectral_l2': float,
                'rhythm_err_ms': float,
                'spectral_similarity': float,
                'composite_score': float
            }
        """
        return VoiceMetrics.composite_error(target_audio, synth_audio,
                                            sr=self.sr)

    # ── 增量计算（单轮） ─────────────────────────────────────────▁

    def _compute_deltas(self, error: dict) -> Dict[str, float]:
        """
        由误差计算参数增量（符号由误差方向决定）。

        Args:
            error: compute_error 返回的误差字典

        Returns:
            {param_name: delta_value}
        """
        deltas: Dict[str, float] = {}
        composite = error['composite_score']

        # 音高误差 → 调整颤音深度 + 言语音高调制
        pitch_err = error['pitch_err_semitones']
        if pitch_err > 0.5:  # 超过半音才调整
            delta = self.learning_rate * min(pitch_err / 12.0, 1.0)
            deltas['singing_vibrato_depth'] = -delta * self.error_scale
            deltas['speech_pitch_mod'] = delta * self.error_scale

        # 频谱误差 → 调整谐波含量（频谱越不匹配 → 谐波配比修正）
        spec_sim = error['spectral_similarity']
        if spec_sim < 0.8:
            delta = self.learning_rate * (1.0 - spec_sim)
            deltas['singing_harmonic_ratio'] = -delta * self.error_scale
            deltas['imitation_harmonic_mix'] = delta * self.error_scale

        # 节奏误差 → 语速调制
        rhythm_err = error['rhythm_err_ms']
        if rhythm_err > 30.0:
            delta = self.learning_rate * min(rhythm_err / 500.0, 1.0)
            # 目标比自身长 → 自身太短 → 加快语速；反之放慢
            if rhythm_err > 0:
                deltas['speech_rate_mod'] = delta * self.error_scale

        # 若误差极小（已收敛）→ 无增量
        if composite < 0.1:
            return {}

        return deltas

    # ── 学习周期（同步，单轮） ────────────────────────────────────

    def learn_cycle(self, target_audio: np.ndarray,
                    synth_audio: np.ndarray) -> ParameterDelta:
        """
        单轮学习：计算误差 → 生成增量 → 累积。

        Args:
            target_audio: 目标参考音频
            synth_audio: 自身发声

        Returns:
            ParameterDelta（可能为空的增量）
        """
        error = self.compute_error(target_audio, synth_audio)
        deltas = self._compute_deltas(error)

        # 累积（EMA 平滑）
        with self._lock:
            for key, val in deltas.items():
                prev = self._accumulated_deltas.get(key, 0.0)
                self._accumulated_deltas[key] = (
                    DELTA_EMA_ALPHA * val + (1 - DELTA_EMA_ALPHA) * prev
                )

            self._round_count += 1
            self.total_adjustments += 1
            self.total_errors.append(error['composite_score'])
            if len(self.total_errors) > 1000:
                self.total_errors.pop(0)

            delta = ParameterDelta(deltas, error=error['composite_score'],
                                   round=self._round_count)
            self._last_delta = delta
            self.history.append(delta.to_dict())
            self.last_error = error

        # 巩固检查
        self._maybe_consolidate()

        return delta

    # ── 异步学习（不阻塞主线程） ──────────────────────────────────

    def request_learning(self, target_audio: np.ndarray,
                         synth_audio: np.ndarray):
        """
        异步学习请求（J55 入口）。
        入队后立即返回，后台线程消费。不阻塞主感知/主对话。

        Args:
            target_audio: 目标参考音频
            synth_audio: 自身发声
        """
        with self._lock:
            self._queue.append((target_audio, synth_audio))

    def _learning_loop(self):
        """后台学习线程主循环"""
        while self._running:
            item = None
            with self._lock:
                if self._queue:
                    item = self._queue.popleft()

            if item is not None:
                try:
                    target, synth = item
                    self.learn_cycle(target, synth)
                except Exception:
                    pass  # 单轮失败不打断学习循环
            else:
                time.sleep(0.005)

    # ── 巩固 ──────────────────────────────────────────────────────

    def _maybe_consolidate(self):
        """
        巩固检查：累计调整轮次达到阈值 → 写回参数基线。
        """
        with self._lock:
            if self._round_count < self.consolidation_threshold:
                return
            # 提取当前累积增量（拷贝后清零）
            deltas = dict(self._accumulated_deltas)
            self._accumulated_deltas.clear()
            self._round_count = 0

        if not deltas:
            return

        if self.on_consolidate is not None:
            try:
                self.on_consolidate(deltas)
                self._consolidate_count += 1
            except Exception:
                pass

    def consolidate(self, target_express) -> ParameterDelta:
        """
        主动巩固（同步）：一次性把累积增量写回 voice_express 参数基线。

        Args:
            target_express: voice_express 实例（提供 adjust_params）

        Returns:
            本次写回的 ParameterDelta 摘要
        """
        with self._lock:
            deltas = dict(self._accumulated_deltas)
            self._accumulated_deltas.clear()
            self._round_count = 0

        if deltas and target_express is not None:
            target_express.adjust_params(deltas)
            self._consolidate_count += 1

        return ParameterDelta(deltas, error=0.0, round=self._round_count)

    # ── 参考库学习（听 10 句标准发音） ────────────────────────────

    def learn_from_reference_set(self, reference_set: List[np.ndarray],
                                 synth_fn,
                                 rounds_per_ref: int = 1) -> float:
        """
        对一组参考音频反复学习（如听 10 句标准发音）。

        Args:
            reference_set: 参考音频列表
            synth_fn: 合成函数 synth_fn(reference) → 自身发声
            rounds_per_ref: 每个参考的学习轮次

        Returns:
            最终平均综合误差（应随轮次下降 = 可测提升）
        """
        if not reference_set:
            return float('inf')

        errors = []
        for ref in reference_set:
            synth = synth_fn(ref) if synth_fn else None
            if synth is None or len(synth) == 0:
                continue
            err = self.compute_error(ref, synth)
            errors.append(err['composite_score'])
            # 学习轮次
            for _ in range(rounds_per_ref):
                self.learn_cycle(ref, synth)

        return float(np.mean(errors)) if errors else float('inf')

    # ── 统计 ──────────────────────────────────────────────────────

    def get_stats(self) -> dict:
        with self._lock:
            return {
                'total_adjustments': self.total_adjustments,
                'consolidation_count': self._consolidate_count,
                'pending_rounds': self._round_count,
                'queue_size': len(self._queue),
                'accumulated_deltas': dict(self._accumulated_deltas),
                'last_error': self.last_error,
            }

    def to_dict(self) -> dict:
        return {
            'total_adjustments': self.total_adjustments,
            'consolidation_count': self._consolidate_count,
            'last_error': self.last_error,
            'history_tail': list(self.history)[-5:],
        }


# =====================================================================
# 便捷工厂
# =====================================================================

def create_voice_learning(express=None) -> VoiceLearning:
    """
    创建并启动 VoiceLearning，接线到 voice_express。

    Args:
        express: voice_express 实例（用于巩固回写）

    Returns:
        VoiceLearning 实例
    """
    vl = VoiceLearning()
    if express is not None:
        vl.on_consolidate = express.adjust_params
    vl.start()
    return vl


# =====================================================================
# 自测（红-绿 TDD 纪律）
# =====================================================================

def _test():
    """自测入口"""
    total = 0
    passed = 0
    failed = []

    def test(name, cond, detail=""):
        nonlocal total, passed
        total += 1
        if cond:
            passed += 1
            print(f"  [PASS] {name}")
        else:
            msg = f"  [FAIL] {name}"
            if detail:
                msg += f"  -- {detail}"
            print(msg)
            failed.append(name)

    def section(title):
        print(f"\n{'=' * 60}")
        print(f"  {title}")
        print(f"{'=' * 60}")

    # ── T1: 误差度量 ──────────────────────────────────────────────
    section("T1: 误差度量（纯数学）")

    learner = VoiceLearning()
    ref = Synthesizer.generate_harmonic(330.0, 0.5)
    same = Synthesizer.generate_harmonic(330.0, 0.5)
    err_same = learner.compute_error(ref, same)
    test("相同音频综合误差低", err_same['composite_score'] < 0.3,
         f"got {err_same['composite_score']}")
    test("相同音频音高误差≈0", err_same['pitch_err_semitones'] < 1.0,
         f"got {err_same['pitch_err_semitones']}")

    # 不同音高 → 误差应更大
    diff = Synthesizer.generate_harmonic(660.0, 0.5)  # 高八度
    err_diff = learner.compute_error(ref, diff)
    test("不同音频综合误差更高",
         err_diff['composite_score'] > err_same['composite_score'],
         f"same={err_same['composite_score']}, diff={err_diff['composite_score']}")

    # ── T2: 单轮学习 ──────────────────────────────────────────────
    section("T2: 单轮学习")

    delta = learner.learn_cycle(ref, same)
    test("learn_cycle 返回 ParameterDelta",
         isinstance(delta, ParameterDelta))
    test("learn_cycle 增加调整计数",
         learner.get_stats()['total_adjustments'] >= 1)

    # ── T3: 异步学习（不阻塞） ────────────────────────────────────
    section("T3: 异步学习（不阻塞主线程）")

    learner2 = VoiceLearning()
    learner2.start()
    t0 = time.monotonic()
    learner2.request_learning(ref, same)
    elapsed_ms = (time.monotonic() - t0) * 1000
    test("request_learning < 5ms（异步）",
         elapsed_ms < 5.0, f"took {elapsed_ms:.2f}ms")
    time.sleep(0.1)
    test("后台消费了请求",
         learner2.get_stats()['total_adjustments'] > 0,
         f"got {learner2.get_stats()['total_adjustments']}")
    learner2.stop()

    # ── T4: 巩固写回 ──────────────────────────────────────────────
    section("T4: 巩固写回")

    from voice_express import VoiceExpress
    express = VoiceExpress()
    learner3 = VoiceLearning(consolidation_threshold=2)
    learner3.on_consolidate = express.adjust_params

    # 多次学习触发巩固
    for _ in range(5):
        learner3.learn_cycle(ref, diff)
    test("巩固写回了参数",
         learner3.get_stats()['consolidation_count'] >= 1,
         f"got {learner3.get_stats()['consolidation_count']}")
    p = express.get_params()
    test("voice_express 参数已被调整",
         abs(p['singing_vibrato_depth'] - 0.02) > 1e-9)

    # ── T5: 学习收敛（听—比—改 真实闭环，err_after<err_before） ────────────
    section("T5: 多轮学习收敛（err_after < err_before，防假绿）")

    # 目标参考：规范发声（0.5s 谐波）
    target = Synthesizer.generate_harmonic(330.0, 0.5, harmonic_ratio=0.5)

    # 自身发声："过慢"基线（speech_rate_mod=-0.5 → 时长 x2），误差主项=节奏误差，
    # 恰由 PARAM_MAP['rhythm'] 的 speech_rate_mod(plus) 修正。
    # 自测用放大学习率（0.8）与每轮巩固（consolidation_threshold=1）使 10 轮内收敛可见；
    # 生产默认 LEARNING_RATE=0.05 + 巩固阈值 5 保持不变（防振荡）。
    express4 = VoiceExpress()
    learner4 = VoiceLearning(learning_rate=0.8, consolidation_threshold=1)
    learner4.on_consolidate = express4.adjust_params
    express4.params['speech_rate_mod'] = -0.5

    def _synth4() -> np.ndarray:
        """按当前 express 参数发声：speech_rate_mod 驱动时长（rate>1 更快）"""
        base = Synthesizer.generate_harmonic(330.0, 0.5, harmonic_ratio=0.5)
        rate = max(0.2, min(2.0, 1.0 + express4.params['speech_rate_mod']))
        new_len = int(len(base) / rate)
        if new_len == len(base):
            return base.copy()
        return np.interp(np.linspace(0, len(base) - 1, new_len),
                         np.arange(len(base)), base).astype(np.float32)

    err_before = learner4.compute_error(target, _synth4())['composite_score']
    # 听 10 句：每句用当前参数发声 → 误差 → 增量 → 巩固写回 → 参数改善 → 再发声
    for _ in range(10):
        learner4.learn_cycle(target, _synth4())
    err_after = learner4.compute_error(target, _synth4())['composite_score']

    test("10 轮学习后累计调整 ≥ 10",
         learner4.get_stats()['total_adjustments'] >= 10,
         f"got {learner4.get_stats()['total_adjustments']}")
    test("学习历史留痕",
         len(learner4.history) >= 10)
    test("err_after < err_before（听 10 句后质量可测提升）",
         err_after < err_before,
         f"before={err_before:.4f} after={err_after:.4f}")

    # ── 汇总 ──────────────────────────────────────────────────────
    print(f"\n{'=' * 60}")
    print(f"  VoiceLearning 自测: {passed}/{total} passed"
          + ("" if not failed else f"  FAILED: {failed}"))
    print(f"{'=' * 60}")

    return failed


# =====================================================================
# 主入口
# =====================================================================

if __name__ == "__main__":
    _test()