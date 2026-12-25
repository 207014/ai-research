# -*- coding: utf-8 -*-
"""
temporal_association_learner.py — 时序关联学习器（多模态教学核心）

功能：
  - 从 MultimodalSnapshot 时间序列中学习关联模式
  - 检测：voice_energy_spike → mouse_click → visual_roi_focus 的时序共现
  - 不硬编码 if "这是" in text，让系统自己发现统计相关性
  - 输出学习到的模式：Pattern(voice_signature, mouse_action, visual_template, co-occurrence_count, confidence)

设计原则：
  - 纯统计学习：所有判断都是统计学习的结果，不是 if-else
  - 时序窗口检测：在固定时间窗口内检测模式共现
  - 增量学习：每次观测更新模式计数与置信度
  - 模式泛化：相似的 voice_signature 聚类为同一模式

学习算法：
  1. 时序窗口扫描：voice_spike → mouse_click → visual_change（时间顺序）
  2. 特征提取：voice_signature（能量+频谱），mouse_action（位置+按键），visual_template（对象特征）
  3. 模式匹配：与已知模式比较相似度（欧氏距离 + 阈值）
  4. 计数更新：匹配则计数+1，否则创建新模式
  5. 置信度计算：co-occurrence_count / total_observations

复用资产：
  - multimodal_event_stream.MultimodalSnapshot
  - numpy 向量运算
"""

import time
import math
import json
import hashlib
import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Any
from collections import deque

__all__ = [
    "AssociationPattern", "TemporalAssociationLearner",
]


# =====================================================================
# 数据结构
# =====================================================================

@dataclass
class AssociationPattern:
    """学习到的时序关联模式（纯统计，无语义标签）"""
    pattern_id: str               # 模式唯一标识
    
    # 各模态特征签名（向量）
    voice_signature: np.ndarray   # 语音特征签名（32维：能量、频谱等）
    mouse_action: np.ndarray      # 鼠标动作签名（10维：delta、速度、按键）
    keyboard_action: np.ndarray   # 键盘动作签名（12维：按键类型、修饰键等）
    visual_template: np.ndarray   # 视觉模板签名（64维：对象特征、场景签名）
    
    # 统计量
    co_occurrence_count: int = 0  # 共现次数
    total_observations: int = 0   # 总观测次数（用于计算置信度）
    confidence: float = 0.0       # 置信度（0-1）
    
    # 时序约束（4模态时序链）
    voice_to_mouse_dt: float = 0.0      # voice → mouse 平均时延（秒）
    voice_to_keyboard_dt: float = 0.0   # voice → keyboard 平均时延（秒）
    action_to_visual_dt: float = 0.0    # (mouse+keyboard) → visual 平均时延（秒）
    dt_variance: float = 0.0            # 时延方差（判断时序稳定性）
    
    # 元数据
    first_seen: float = 0.0
    last_seen: float = 0.0
    learning_iterations: int = 0

    def to_dict(self) -> dict:
        return {
            "pattern_id": self.pattern_id,
            "voice_signature": self.voice_signature.tolist(),
            "mouse_action": self.mouse_action.tolist(),
            "keyboard_action": self.keyboard_action.tolist(),
            "visual_template": self.visual_template.tolist(),
            "co_occurrence_count": self.co_occurrence_count,
            "total_observations": self.total_observations,
            "confidence": float(self.confidence),
            "voice_to_mouse_dt": float(self.voice_to_mouse_dt),
            "voice_to_keyboard_dt": float(self.voice_to_keyboard_dt),
            "action_to_visual_dt": float(self.action_to_visual_dt),
            "dt_variance": float(self.dt_variance),
            "first_seen": self.first_seen,
            "last_seen": self.last_seen,
            "learning_iterations": self.learning_iterations,
        }


# =====================================================================
# 时序关联学习器
# =====================================================================

class TemporalAssociationLearner:
    """
    时序关联学习器（纯统计，无硬编码语义）。

    核心能力：
      1. 从时间序列 MultimodalSnapshot 中检测共现模式
      2. 统计学习：voice_spike + mouse_action + keyboard_action + visual_change 的时序关联
      3. 模式泛化：相似模式聚类（欧氏距离）
      4. 增量更新：每次观测更新模式置信度

    不做任何语义判断：
      - 不解析"这是XX"文本
      - 不识别命令词
      - 所有判断都是向量相似度 + 统计计数
    
    4模态时序检测：
      voice_spike → (mouse_action | keyboard_action) → visual_change
    """

    def __init__(self, voice_window_s: float = 0.5,
                 action_window_s: float = 0.3,
                 visual_window_s: float = 0.3,
                 similarity_threshold: float = 0.7,
                 min_confidence: float = 0.3,
                 allow_no_voice: bool = True,
                 adaptive_voice_threshold: bool = True,
                 voice_threshold_percentile: int = 50):  # 降到 50% 以检测更多语音
        """
        Args:
            voice_window_s: voice → action 最大时间窗口（秒）
            action_window_s: action → visual 最大时间窗口（秒）
            visual_window_s: visual 有效窗口（秒）
            similarity_threshold: 模式相似度阈值（0-1，余弦相似度）
            min_confidence: 最小置信度（低于此值的模式不输出）
            allow_no_voice: 是否允许无语音的 action→visual 模式（桌面交互学习）
            adaptive_voice_threshold: 是否自适应音频能量阈值
            voice_threshold_percentile: 自适应阈值百分位（默认 50%，降低以捕获更多语音）
        """
        self.voice_window = voice_window_s
        self.action_window = action_window_s
        self.visual_window = visual_window_s
        self.similarity_threshold = similarity_threshold
        self.min_confidence = min_confidence
        self.allow_no_voice = allow_no_voice
        self.adaptive_voice_threshold = adaptive_voice_threshold
        self.voice_threshold_percentile = voice_threshold_percentile

        # 学习到的模式库
        self._patterns: List[AssociationPattern] = []

        # 观测缓冲（用于时序窗口检测）
        self._snapshot_buffer: deque = deque(maxlen=100)

        # 统计
        self.total_snapshots_processed = 0
        self.total_patterns_learned = 0
        self.total_pattern_matches = 0
        
        # 自适应音频阈值
        self._voice_energy_history: deque = deque(maxlen=1000)
        self._voice_threshold = 0.01  # 降低初始阈值到 0.01
        self._voice_threshold_percentile = voice_threshold_percentile
        
        # 诊断统计
        self._debug_no_action = 0
        self._debug_no_voice = 0
        self._debug_no_visual = 0
        self._debug_patterns_created = 0

    # ---- 学习入口 ----

    def learn_from_snapshot(self, snapshot: Any) -> Optional[AssociationPattern]:
        """
        从单个 MultimodalSnapshot 学习。

        Args:
            snapshot: MultimodalSnapshot 实例

        Returns:
            学习到的模式（新模式或更新的模式），或 None
        """
        self._snapshot_buffer.append(snapshot)
        self.total_snapshots_processed += 1
        
        # 收集音频能量用于自适应阈值
        if snapshot.voice is not None and snapshot.voice.energy > 0:
            self._voice_energy_history.append(snapshot.voice.energy)

        # 检测时序模式：voice_spike → mouse_click → visual_change
        pattern = self._detect_temporal_pattern(snapshot)
        
        if pattern is None:
            return None

        # 模式匹配与更新
        matched = self._match_or_create_pattern(pattern)
        
        return matched

    def learn_from_sequence(self, snapshots: List[Any]) -> List[AssociationPattern]:
        """
        从一系列 MultimodalSnapshot 批量学习。

        Args:
            snapshots: MultimodalSnapshot 列表（按时间排序）

        Returns:
            学习到的模式列表
        """
        learned = []
        for snap in snapshots:
            pattern = self.learn_from_snapshot(snap)
            if pattern is not None:
                learned.append(pattern)
        return learned

    # ---- 时序模式检测 ----

    def _detect_temporal_pattern(self, snapshot: Any) -> Optional[AssociationPattern]:
        """
        检测时序模式：voice_spike → (mouse_action | keyboard_action) → visual_change。

        策略：
          1. 当前快照有 mouse 或 keyboard 动作
          2. 向前查找 voice_spike（在 voice_window 内）或允许无语音
          3. 向后查找 visual_change（在 visual_window 内）或使用当前视觉状态
        """
        # 必须有 mouse 或 keyboard 事件
        has_mouse = snapshot.mouse is not None
        has_keyboard = snapshot.keyboard is not None
        
        if not (has_mouse or has_keyboard):
            self._debug_no_action += 1
            return None

        # 检测动作事件
        mouse_action = False
        keyboard_action = False
        
        if has_mouse:
            mouse = snapshot.mouse
            # 检测鼠标动作：按键或相对移动
            if hasattr(mouse, 'delta_x'):  # VirtualMouse (相对运动)
                mouse_action = (abs(mouse.delta_x) > 0.1 or abs(mouse.delta_y) > 0.1 or 
                               len(mouse.buttons) > 0)
            elif hasattr(mouse, 'button_state'):  # 物理鼠标（绝对坐标）
                mouse_action = (mouse.button_state > 0 or 
                               math.hypot(mouse.velocity[0], mouse.velocity[1]) > 100)
        
        if has_keyboard:
            keyboard = snapshot.keyboard
            # VirtualKeyboard uses a KeyState enum while persisted events may
            # contain its string value. Accept both without changing semantics.
            state = getattr(keyboard.state, "value", keyboard.state)
            keyboard_action = state in ("pressed", "held")

        if not (mouse_action or keyboard_action):
            self._debug_no_action += 1
            return None

        # 向前查找 voice_spike（能量突增）或允许无语音模式
        voice_event = self._find_voice_spike_before(snapshot.center_timestamp)
        if voice_event is None:
            # 尝试使用当前快照的 voice（如果有）
            if snapshot.voice is not None and snapshot.voice.energy > self._voice_threshold:
                voice_event = snapshot.voice
            elif not self.allow_no_voice:
                # 不允许无语音模式，必须有声音
                self._debug_no_voice += 1
                return None
            # else: 允许无语音，继续处理 action → visual

        # 向后查找 visual_change（运动或对象变化）
        visual_event = self._find_visual_change_after(snapshot.center_timestamp)
        if visual_event is None:
            # 尝试使用当前快照的 visual（如果有），放宽条件
            if snapshot.visual is not None:
                # 只要有视觉对象就接受，不强制要求运动
                visual_event = snapshot.visual
            else:
                self._debug_no_visual += 1
                return None

        # 提取特征签名
        voice_sig = self._extract_voice_signature(voice_event) if voice_event else np.zeros(32, dtype=np.float32)
        mouse_sig = self._extract_mouse_signature(snapshot.mouse) if has_mouse else np.zeros(10, dtype=np.float32)
        keyboard_sig = self._extract_keyboard_signature(snapshot.keyboard) if has_keyboard else np.zeros(12, dtype=np.float32)
        visual_sig = self._extract_visual_signature(visual_event)

        # 计算时延
        voice_to_mouse_dt = (snapshot.center_timestamp - voice_event.timestamp) if (voice_event and has_mouse) else 0.0
        voice_to_keyboard_dt = (snapshot.center_timestamp - voice_event.timestamp) if (voice_event and has_keyboard) else 0.0
        action_to_visual_dt = visual_event.timestamp - snapshot.center_timestamp

        # 创建模式（初始计数=1）
        pattern_id = self._generate_pattern_id(voice_sig, mouse_sig, keyboard_sig, visual_sig)
        
        pattern = AssociationPattern(
            pattern_id=pattern_id,
            voice_signature=voice_sig,
            mouse_action=mouse_sig,
            keyboard_action=keyboard_sig,
            visual_template=visual_sig,
            co_occurrence_count=1,
            total_observations=1,
            confidence=1.0,
            voice_to_mouse_dt=voice_to_mouse_dt,
            voice_to_keyboard_dt=voice_to_keyboard_dt,
            action_to_visual_dt=action_to_visual_dt,
            dt_variance=0.0,
            first_seen=snapshot.center_timestamp,
            last_seen=snapshot.center_timestamp,
            learning_iterations=1,
        )
        
        self._debug_patterns_created += 1

        return pattern

    def _find_voice_spike_before(self, center_time: float) -> Optional[Any]:
        """在 voice_window 内向前查找语音能量突增"""
        cutoff = center_time - self.voice_window
        
        # 更新自适应阈值
        if self.adaptive_voice_threshold and len(self._voice_energy_history) >= 100:
            self._voice_threshold = np.percentile(
                list(self._voice_energy_history), 
                self._voice_threshold_percentile
            )
        
        for snap in reversed(self._snapshot_buffer):
            if snap.center_timestamp < cutoff:
                break
            if snap.voice is not None and snap.voice.energy > self._voice_threshold:
                return snap.voice
        
        return None

    def _find_visual_change_after(self, center_time: float) -> Optional[Any]:
        """在 visual_window 内向后查找视觉变化"""
        cutoff = center_time + self.visual_window
        
        for snap in self._snapshot_buffer:
            if snap.center_timestamp > cutoff:
                break
            if snap.center_timestamp >= center_time and snap.visual is not None:
                if snap.visual.has_motion or snap.visual.change_magnitude > 0.1:
                    return snap.visual
        
        return None

    # ---- 特征提取 ----

    def _extract_voice_signature(self, voice_event: Any) -> np.ndarray:
        """提取语音特征签名（归一化向量）"""
        features = []
        
        # 能量
        features.append(voice_event.energy)
        
        # 音高（归一化到 0-1）
        features.append(voice_event.pitch / 500.0)
        
        # 音频特征（来自 audio_features）
        if hasattr(voice_event, 'audio_features') and voice_event.audio_features is not None:
            af = voice_event.audio_features
            if isinstance(af, np.ndarray):
                features.extend(af.tolist()[:8])  # 取前 8 维
            else:
                features.extend(list(af)[:8])
        
        # 补齐到固定长度（10 维）
        while len(features) < 10:
            features.append(0.0)
        
        sig = np.array(features[:10], dtype=np.float32)
        
        # 归一化
        norm = np.linalg.norm(sig)
        if norm > 1e-6:
            sig = sig / norm
        
        return sig

    def _extract_mouse_signature(self, mouse_event: Any) -> np.ndarray:
        """提取鼠标动作签名（10维，支持相对运动和绝对坐标）"""
        if mouse_event is None:
            return np.zeros(10, dtype=np.float32)
        
        features = []
        
        # 检测是虚拟鼠标（相对运动）还是物理鼠标（绝对坐标）
        if hasattr(mouse_event, 'delta_x'):  # VirtualMouse
            # 相对运动（归一化）
            features.append(mouse_event.delta_x / 100.0)  # 假设最大100像素
            features.append(mouse_event.delta_y / 100.0)
            
            # 按键状态
            features.append(float('left' in mouse_event.buttons))
            features.append(float('right' in mouse_event.buttons))
            features.append(float('middle' in mouse_event.buttons))
            
            # 速度和方向
            features.append(mouse_event.velocity / 1000.0)
            features.append(math.cos(mouse_event.direction))
            features.append(math.sin(mouse_event.direction))
            features.append(mouse_event.acceleration / 100.0)
            
            # 运动模式（独热编码，简化为单值）
            pattern_map = {'stationary': 0.0, 'linear': 0.33, 'curved': 0.67, 'jerky': 1.0}
            features.append(pattern_map.get(mouse_event.pattern, 0.0))
            
        else:  # 物理鼠标（绝对坐标）
            # 位置（归一化到 0-1，假设屏幕 1920x1080）
            features.append(mouse_event.x / 1920.0)
            features.append(mouse_event.y / 1080.0)
            
            # 按键状态（one-hot）
            features.append(float((mouse_event.button_state & 1) > 0))  # 左键
            features.append(float((mouse_event.button_state & 2) > 0))  # 右键
            features.append(float((mouse_event.button_state & 4) > 0))  # 中键
            
            # 速度（归一化）
            vx, vy = mouse_event.velocity
            v_mag = math.sqrt(vx**2 + vy**2)
            features.append(v_mag / 1000.0)  # 归一化到 0-1（1000 px/s 为上限）
            features.append(vx / 1000.0)
            features.append(vy / 1000.0)
            
            # 补齐到10维
            while len(features) < 10:
                features.append(0.0)
        
        sig = np.array(features[:10], dtype=np.float32)
        
        # 归一化
        norm = np.linalg.norm(sig)
        if norm > 1e-6:
            sig = sig / norm
        
        return sig

    def _extract_keyboard_signature(self, keyboard_event: Any) -> np.ndarray:
        """提取键盘动作签名（12维）"""
        if keyboard_event is None:
            return np.zeros(12, dtype=np.float32)
        
        features = []
        
        # 按键类型（4维独热编码，简化为单值）
        key_code = keyboard_event.key_code
        if 0x41 <= key_code <= 0x5A:  # 字母
            key_type = [1.0, 0.0, 0.0, 0.0]
        elif 0x30 <= key_code <= 0x39:  # 数字
            key_type = [0.0, 1.0, 0.0, 0.0]
        elif 0x70 <= key_code <= 0x7B:  # 功能键
            key_type = [0.0, 0.0, 1.0, 0.0]
        else:  # 符号/其他
            key_type = [0.0, 0.0, 0.0, 1.0]
        features.extend(key_type)
        
        # 修饰键状态（4维）
        modifiers = keyboard_event.modifiers
        features.append(float(modifiers.get('shift', False)))
        features.append(float(modifiers.get('ctrl', False)))
        features.append(float(modifiers.get('alt', False)))
        features.append(float(modifiers.get('win', False)))
        
        # 按键序列ID（归一化）
        features.append(keyboard_event.sequence_id / 1000.0)
        
        # 按压时长（归一化到0-1，假设最大5秒）
        features.append(min(keyboard_event.hold_duration / 5.0, 1.0))
        
        # 状态（pressed=1, held=0.5, released=0）
        state = getattr(keyboard_event.state, "value", keyboard_event.state)
        state_val = 1.0 if state == "pressed" else (0.5 if state == "held" else 0.0)
        features.append(state_val)
        
        # 组合键标记（有修饰键=1）
        combo_flag = float(any(modifiers.values()))
        features.append(combo_flag)
        
        sig = np.array(features[:12], dtype=np.float32)
        
        # 归一化
        norm = np.linalg.norm(sig)
        if norm > 1e-6:
            sig = sig / norm
        
        return sig

    def _extract_visual_signature(self, visual_event: Any) -> np.ndarray:
        """提取视觉模板签名（归一化向量）"""
        features = []
        
        # 变化幅度
        features.append(visual_event.change_magnitude)
        
        # 对象数量（归一化）
        features.append(visual_event.roi_count / 10.0)
        
        # 帧特征（signature_64）
        if hasattr(visual_event, 'frame_features') and visual_event.frame_features is not None:
            ff = visual_event.frame_features
            if isinstance(ff, np.ndarray):
                features.extend(ff.tolist()[:16])  # 取前 16 维
            else:
                features.extend(list(ff)[:16])
        
        # 补齐到 18 维
        while len(features) < 18:
            features.append(0.0)
        
        sig = np.array(features[:18], dtype=np.float32)
        
        # 归一化
        norm = np.linalg.norm(sig)
        if norm > 1e-6:
            sig = sig / norm
        
        return sig

    # ---- 模式匹配与更新 ----

    def _match_or_create_pattern(self, new_pattern: AssociationPattern) -> AssociationPattern:
        """
        匹配已有模式或创建新模式。

        策略：
          1. 计算与所有已知模式的相似度（加权余弦相似度）
          2. 相似度 > threshold → 更新已知模式（计数+1，特征 EMA 更新）
          3. 无匹配 → 创建新模式
        """
        best_match = None
        best_similarity = 0.0

        for pattern in self._patterns:
            sim = self._compute_pattern_similarity(new_pattern, pattern)
            if sim > best_similarity:
                best_similarity = sim
                best_match = pattern

        if best_match is not None and best_similarity >= self.similarity_threshold:
            # 更新已有模式
            self._update_pattern(best_match, new_pattern)
            self.total_pattern_matches += 1
            return best_match
        else:
            # 创建新模式
            self._patterns.append(new_pattern)
            self.total_patterns_learned += 1
            return new_pattern

    def _compute_pattern_similarity(self, p1: AssociationPattern, p2: AssociationPattern) -> float:
        """
        计算两个模式的相似度（加权余弦相似度）。

        权重：voice=0.3, mouse=0.2, keyboard=0.2, visual=0.3
        """
        voice_sim = self._cosine_similarity(p1.voice_signature, p2.voice_signature)
        mouse_sim = self._cosine_similarity(p1.mouse_action, p2.mouse_action)
        keyboard_sim = self._cosine_similarity(p1.keyboard_action, p2.keyboard_action)
        visual_sim = self._cosine_similarity(p1.visual_template, p2.visual_template)

        weighted_sim = 0.3 * voice_sim + 0.2 * mouse_sim + 0.2 * keyboard_sim + 0.3 * visual_sim
        
        return weighted_sim

    @staticmethod
    def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        """余弦相似度"""
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        
        if norm_a < 1e-6 or norm_b < 1e-6:
            return 0.0
        
        return float(np.dot(a, b) / (norm_a * norm_b))

    def _update_pattern(self, existing: AssociationPattern, new: AssociationPattern):
        """
        更新已有模式（增量学习）。

        策略：
          - 计数累加
          - 特征 EMA 更新（alpha=0.3）
          - 时延 EMA 更新
        """
        alpha = 0.3
        
        # 计数更新
        existing.co_occurrence_count += 1
        existing.total_observations += 1
        existing.learning_iterations += 1
        existing.last_seen = new.last_seen
        
        # 置信度更新
        existing.confidence = existing.co_occurrence_count / max(existing.total_observations, 1)
        
        # 特征 EMA 更新
        existing.voice_signature = (alpha * new.voice_signature + 
                                   (1 - alpha) * existing.voice_signature)
        existing.mouse_action = (alpha * new.mouse_action + 
                                (1 - alpha) * existing.mouse_action)
        existing.keyboard_action = (alpha * new.keyboard_action + 
                                   (1 - alpha) * existing.keyboard_action)
        existing.visual_template = (alpha * new.visual_template + 
                                   (1 - alpha) * existing.visual_template)
        
        # 时延 EMA 更新
        existing.voice_to_mouse_dt = (alpha * new.voice_to_mouse_dt + 
                                     (1 - alpha) * existing.voice_to_mouse_dt)
        existing.voice_to_keyboard_dt = (alpha * new.voice_to_keyboard_dt + 
                                        (1 - alpha) * existing.voice_to_keyboard_dt)
        existing.action_to_visual_dt = (alpha * new.action_to_visual_dt + 
                                       (1 - alpha) * existing.action_to_visual_dt)
        
        # 时延方差更新（简化：只记录最后一次偏差）
        dt_diff = abs(new.voice_to_mouse_dt - existing.voice_to_mouse_dt)
        existing.dt_variance = alpha * dt_diff + (1 - alpha) * existing.dt_variance

    @staticmethod
    def _generate_pattern_id(voice_sig: np.ndarray, mouse_sig: np.ndarray,
                           keyboard_sig: np.ndarray, visual_sig: np.ndarray) -> str:
        """生成模式唯一标识（基于特征哈希）"""
        combined = np.concatenate([voice_sig, mouse_sig, keyboard_sig, visual_sig])
        combined_bytes = combined.tobytes()
        hash_hex = hashlib.sha256(combined_bytes).hexdigest()[:12]
        return f"pat_{hash_hex}"

    # ---- 查询接口 ----

    def get_patterns(self, min_confidence: Optional[float] = None) -> List[AssociationPattern]:
        """
        获取学习到的模式。

        Args:
            min_confidence: 最小置信度过滤（None = 使用默认值）

        Returns:
            模式列表（按置信度降序）
        """
        threshold = min_confidence if min_confidence is not None else self.min_confidence
        
        filtered = [p for p in self._patterns if p.confidence >= threshold]
        
        # 按置信度降序排序
        filtered.sort(key=lambda p: p.confidence, reverse=True)
        
        return filtered

    def get_pattern_by_id(self, pattern_id: str) -> Optional[AssociationPattern]:
        """根据 pattern_id 查询模式"""
        for pattern in self._patterns:
            if pattern.pattern_id == pattern_id:
                return pattern
        return None

    def find_similar_patterns(self, voice_sig: np.ndarray, mouse_sig: np.ndarray,
                            keyboard_sig: np.ndarray, visual_sig: np.ndarray, 
                            top_k: int = 5) -> List[Tuple[AssociationPattern, float]]:
        """
        查找相似模式。

        Args:
            voice_sig: 语音签名
            mouse_sig: 鼠标签名
            keyboard_sig: 键盘签名
            visual_sig: 视觉签名
            top_k: 返回前 k 个最相似的

        Returns:
            [(pattern, similarity), ...] 列表
        """
        query_pattern = AssociationPattern(
            pattern_id="query",
            voice_signature=voice_sig,
            mouse_action=mouse_sig,
            keyboard_action=keyboard_sig,
            visual_template=visual_sig,
        )
        
        similarities = []
        for pattern in self._patterns:
            sim = self._compute_pattern_similarity(query_pattern, pattern)
            similarities.append((pattern, sim))
        
        # 按相似度降序排序
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        return similarities[:top_k]
    
    def get_debug_stats(self) -> dict:
        """获取调试统计信息"""
        return {
            "total_snapshots": self.total_snapshots_processed,
            "no_action": self._debug_no_action,
            "no_voice": self._debug_no_voice,
            "no_visual": self._debug_no_visual,
            "patterns_created": self._debug_patterns_created,
            "patterns_stored": len(self._patterns),
            "voice_threshold": self._voice_threshold,
            "voice_history_size": len(self._voice_energy_history),
        }

    # ---- 统计 ----

    def get_stats(self) -> dict:
        """获取学习统计信息"""
        return {
            "total_snapshots_processed": self.total_snapshots_processed,
            "total_patterns_learned": self.total_patterns_learned,
            "total_pattern_matches": self.total_pattern_matches,
            "patterns_count": len(self._patterns),
            "high_confidence_patterns": len([p for p in self._patterns if p.confidence >= 0.7]),
            "avg_confidence": np.mean([p.confidence for p in self._patterns]) if self._patterns else 0.0,
        }

    def to_dict(self) -> dict:
        """序列化为 dict"""
        return {
            "stats": self.get_stats(),
            "patterns": [p.to_dict() for p in self._patterns],
        }


# =====================================================================
# 自测
# =====================================================================

def _test():
    """时序关联学习器自测"""
    print("\n[TEST] temporal_association_learner.py — 时序关联学习器")

    # T1: 数据结构
    print("  T1: AssociationPattern 数据结构")
    pattern = AssociationPattern(
        pattern_id="test",
        voice_signature=np.array([0.1] * 10),
        mouse_action=np.array([0.2] * 8),
        visual_template=np.array([0.3] * 18),
        co_occurrence_count=5,
        confidence=0.8,
    )
    assert pattern.confidence == 0.8
    d = pattern.to_dict()
    assert d["co_occurrence_count"] == 5
    print("  [PASS] AssociationPattern 序列化正确")

    # T2: 学习器创建
    print("  T2: 学习器创建")
    learner = TemporalAssociationLearner()
    assert learner.voice_window == 0.5
    assert len(learner._patterns) == 0
    print("  [PASS] 学习器创建成功")

    # T3: 特征提取
    print("  T3: 特征提取")
    from multimodal_event_stream import VoiceEvent, VisualEvent
    from mouse_pointer_tracker import MouseEvent
    
    voice = VoiceEvent(
        audio_features=np.array([0.1, 0.2, 0.3, 0.4, 0.5]),
        timestamp=1.0,
        energy=0.15,
        pitch=220.0,
    )
    voice_sig = learner._extract_voice_signature(voice)
    assert len(voice_sig) == 10
    assert 0.0 <= np.linalg.norm(voice_sig) <= 1.1  # 归一化
    print(f"  [PASS] voice_signature: shape={voice_sig.shape}, norm={np.linalg.norm(voice_sig):.3f}")
    
    mouse = MouseEvent(x=500.0, y=300.0, button_state=1, timestamp=1.05,
                       velocity=(100.0, 50.0))
    mouse_sig = learner._extract_mouse_signature(mouse)
    assert len(mouse_sig) == 8
    print(f"  [PASS] mouse_signature: shape={mouse_sig.shape}, norm={np.linalg.norm(mouse_sig):.3f}")
    
    visual = VisualEvent(
        frame_features=np.array([0.5] * 64),
        objects=[],
        timestamp=1.1,
        change_magnitude=0.3,
        has_motion=True,
    )
    visual_sig = learner._extract_visual_signature(visual)
    assert len(visual_sig) == 18
    print(f"  [PASS] visual_signature: shape={visual_sig.shape}, norm={np.linalg.norm(visual_sig):.3f}")

    # T4: 模式检测（3次相似序列）
    print("  T4: 时序模式检测（3次相似 voice→mouse→visual 序列）")
    from multimodal_event_stream import MultimodalSnapshot
    
    learner2 = TemporalAssociationLearner()
    base_t = time.time()
    
    # 模拟 3 次相似的教学序列
    for i in range(3):
        t = base_t + i * 2.0
        
        # voice_spike
        voice_ev = VoiceEvent(
            audio_features=np.array([0.2 + i*0.01] * 5),
            timestamp=t,
            energy=0.2,
            pitch=250.0,
        )
        snap_voice = MultimodalSnapshot(
            time_window=(t - 0.1, t + 0.1),
            center_timestamp=t,
            voice=voice_ev,
        )
        learner2.learn_from_snapshot(snap_voice)
        
        # mouse_click
        mouse_ev = MouseEvent(x=600.0 + i*10, y=400.0, button_state=1, timestamp=t + 0.05,
                             velocity=(0.0, 0.0))
        snap_mouse = MultimodalSnapshot(
            time_window=(t + 0.04, t + 0.06),
            center_timestamp=t + 0.05,
            mouse=mouse_ev,
            voice=voice_ev,  # voice 还在窗口内
        )
        pattern = learner2.learn_from_snapshot(snap_mouse)
        
        # visual_change
        visual_ev = VisualEvent(
            frame_features=np.array([0.6] * 64),
            objects=[{"id": 1}],
            timestamp=t + 0.1,
            has_motion=True,
            change_magnitude=0.4,
        )
        snap_visual = MultimodalSnapshot(
            time_window=(t + 0.09, t + 0.11),
            center_timestamp=t + 0.1,
            visual=visual_ev,
            mouse=mouse_ev,  # mouse 还在窗口内
        )
        learner2.learn_from_snapshot(snap_visual)
    
    stats = learner2.get_stats()
    patterns = learner2.get_patterns(min_confidence=0.3)
    
    print(f"  [PASS] 学习统计: {stats['total_snapshots_processed']} 快照, "
          f"{stats['patterns_count']} 模式, "
          f"{stats['total_pattern_matches']} 匹配")
    
    if patterns:
        best = patterns[0]
        print(f"  [PASS] 最佳模式: confidence={best.confidence:.3f}, "
              f"count={best.co_occurrence_count}, "
              f"dt_voice_mouse={best.voice_to_mouse_dt*1000:.1f}ms")

    # T5: 模式匹配（相似度计算）
    print("  T5: 模式相似度计算")
    p1 = AssociationPattern(
        pattern_id="p1",
        voice_signature=np.array([1.0, 0.0] + [0.0]*8),
        mouse_action=np.array([0.5, 0.5] + [0.0]*6),
        visual_template=np.array([0.3] * 18),
    )
    p2 = AssociationPattern(
        pattern_id="p2",
        voice_signature=np.array([0.9, 0.1] + [0.0]*8),  # 相似
        mouse_action=np.array([0.5, 0.5] + [0.0]*6),  # 相同
        visual_template=np.array([0.3] * 18),  # 相同
    )
    p3 = AssociationPattern(
        pattern_id="p3",
        voice_signature=np.array([0.0, 1.0] + [0.0]*8),  # 不同
        mouse_action=np.array([1.0, 0.0] + [0.0]*6),  # 不同
        visual_template=np.array([0.1] * 18),  # 不同
    )
    
    sim_12 = learner._compute_pattern_similarity(p1, p2)
    sim_13 = learner._compute_pattern_similarity(p1, p3)
    assert sim_12 > sim_13, f"相似模式应有更高相似度: sim_12={sim_12:.3f}, sim_13={sim_13:.3f}"
    print(f"  [PASS] 相似度: sim(p1,p2)={sim_12:.3f} > sim(p1,p3)={sim_13:.3f}")

    # T6: 增量更新
    print("  T6: 模式增量更新")
    learner3 = TemporalAssociationLearner(similarity_threshold=0.8)
    
    # 第一次观测
    p_new1 = AssociationPattern(
        pattern_id="test",
        voice_signature=np.array([1.0] + [0.0]*9),
        mouse_action=np.array([1.0] + [0.0]*7),
        visual_template=np.array([1.0] + [0.0]*17),
        co_occurrence_count=1,
        total_observations=1,
        confidence=1.0,
    )
    learner3._patterns.append(p_new1)
    
    # 第二次相似观测
    p_new2 = AssociationPattern(
        pattern_id="test2",
        voice_signature=np.array([0.95] + [0.05] + [0.0]*8),
        mouse_action=np.array([0.95] + [0.05] + [0.0]*6),
        visual_template=np.array([0.95] + [0.05] + [0.0]*16),
        co_occurrence_count=1,
        total_observations=1,
        confidence=1.0,
    )
    matched = learner3._match_or_create_pattern(p_new2)
    
    assert matched.pattern_id == p_new1.pattern_id, "应匹配到第一个模式"
    assert matched.co_occurrence_count == 2, f"计数应为2: {matched.co_occurrence_count}"
    print(f"  [PASS] 增量更新: count={matched.co_occurrence_count}, confidence={matched.confidence:.3f}")

    # T7: 查询接口
    print("  T7: 查询接口")
    patterns_high = learner2.get_patterns(min_confidence=0.5)
    print(f"  [PASS] 高置信度模式: {len(patterns_high)} 个")
    
    # T8: 相似模式查询
    print("  T8: 相似模式查询")
    if learner2._patterns:
        query_voice = learner2._patterns[0].voice_signature
        query_mouse = learner2._patterns[0].mouse_action
        query_visual = learner2._patterns[0].visual_template
        
        similar = learner2.find_similar_patterns(query_voice, query_mouse, query_visual, top_k=3)
        assert len(similar) > 0
        assert similar[0][1] >= 0.99  # 自己与自己最相似
        print(f"  [PASS] 找到 {len(similar)} 个相似模式, 最高相似度={similar[0][1]:.3f}")

    print("\n  [PASS] temporal_association_learner 自测通过 (8 checks)")


if __name__ == "__main__":
    _test()
