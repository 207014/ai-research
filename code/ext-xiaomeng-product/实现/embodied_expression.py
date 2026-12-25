# -*- coding: utf-8 -*-
"""
embodied_expression.py - 具身表达：让情绪自然涌现为声音

核心哲学：
  - 不用硬阈值判断"该不该笑"
  - 用概率场采样，让表达自然涌现
  - mood/surprise是连续信号，不是离散开关
  - 表达有自然抑制（习惯化），不是硬编码冷却

数学机制（与系统其他部分一致）：
  1. 温度调制（同 efe_core.py）
  2. Softmax 概率分布（同策略选择）
  3. 指数衰减习惯化（同 intrinsic_drives.py）
  4. 累积激活场（同 boredom_drive.py）
"""

import time
import numpy as np
from typing import Optional, Dict, Any, Tuple
from enum import Enum


# =====================================================================
# 情绪声音类型
# =====================================================================

class EmotionalSoundType(Enum):
    """情绪声音类型（与voice_express.py保持一致）"""
    LAUGH = "laugh"
    SIGH = "sigh"
    SURPRISE = "surprise"
    CRY = "cry"


# =====================================================================
# 表达激活场
# =====================================================================

class ExpressionActivation:
    """
    单一情绪声音的激活场。
    
    核心思想：
      - 激活度由mood/surprise连续驱动（不是if判断）
      - 每次表达后自然抑制（习惯化）
      - 抑制指数衰减恢复（不是硬冷却）
    """
    
    def __init__(
        self,
        emotion_type: EmotionalSoundType,
        base_sensitivity: float = 1.0,
        habituation_rate: float = 0.95,  # 习惯化衰减率（同cognitive_workspace）
        recovery_rate: float = 0.02,     # 恢复速率（每秒）
    ):
        """
        Args:
            emotion_type: 情绪类型
            base_sensitivity: 基础敏感度
            habituation_rate: 习惯化衰减率（0-1，越小衰减越快）
            recovery_rate: 恢复速率（每秒恢复多少）
        """
        self.emotion_type = emotion_type
        self.base_sensitivity = base_sensitivity
        self.habituation_rate = habituation_rate
        self.recovery_rate = recovery_rate
        
        # 当前抑制水平（0=无抑制，1=完全抑制）
        self.inhibition = 0.0
        
        # 上次表达时间
        self.last_expression_time = 0.0
        
        # 累积表达次数（用于长期习惯化）
        self.expression_count = 0
        
        # 长期习惯化因子（双曲线衰减，同intrinsic_drives）
        self.long_term_habituation = 1.0
    
    def compute_activation(
        self,
        drive_signal: float,
        current_time: float
    ) -> float:
        """
        计算当前激活度。
        
        激活度 = 驱动信号 × 敏感度 × (1 - 抑制) × 长期习惯化
        
        Args:
            drive_signal: 驱动信号强度（0-1）
            current_time: 当前时间戳
            
        Returns:
            激活度（0-1）
        """
        # 自然恢复（指数衰减的逆过程）
        elapsed = current_time - self.last_expression_time
        recovery = self.recovery_rate * elapsed
        self.inhibition = max(0.0, self.inhibition - recovery)
        
        # 激活度计算（连续信号，无硬阈值）
        activation = (
            drive_signal *
            self.base_sensitivity *
            (1.0 - self.inhibition) *
            self.long_term_habituation
        )
        
        return np.clip(activation, 0.0, 1.0)
    
    def express(self, current_time: float):
        """
        标记一次表达。
        
        效果：
          - 抑制立即增强（习惯化）
          - 长期习惯化因子累积衰减
        """
        # 短期抑制（指数增长，但有上界）
        self.inhibition = min(1.0, self.inhibition + (1.0 - self.inhibition) * 0.8)
        
        # 更新时间戳
        self.last_expression_time = current_time
        
        # 累积计数
        self.expression_count += 1
        
        # 长期习惯化（双曲线衰减，同intrinsic_drives）
        # 重复越多，长期敏感度越低
        self.long_term_habituation = 1.0 / (1.0 + self.expression_count * 0.05)
    
    def reset_habituation(self):
        """
        重置长期习惯化（用于新情境/显著事件）
        """
        self.expression_count = 0
        self.long_term_habituation = 1.0


# =====================================================================
# 情绪表达决策器
# =====================================================================

class EmotionalExpressionDecider:
    """
    自然涌现的情绪表达决策。
    
    核心机制：
      1. mood/surprise → 各情绪激活场
      2. Softmax采样（温度调制）→ 自然概率分布
      3. 习惯化抑制 → 重复表达自然降低
      4. 无硬阈值、无硬冷却
    """
    
    def __init__(
        self,
        base_temperature: float = 0.5,  # 基础温度（同efe_core）
        mood_temperature_scale: float = 0.5,  # mood对温度的影响
    ):
        """
        Args:
            base_temperature: 基础温度（越小越确定性）
            mood_temperature_scale: mood对温度的缩放
        """
        self.base_temperature = base_temperature
        self.mood_temperature_scale = mood_temperature_scale
        
        # 各情绪的激活场
        self.activations: Dict[EmotionalSoundType, ExpressionActivation] = {
            EmotionalSoundType.LAUGH: ExpressionActivation(
                EmotionalSoundType.LAUGH,
                base_sensitivity=1.2,  # 笑容易触发
            ),
            EmotionalSoundType.SIGH: ExpressionActivation(
                EmotionalSoundType.SIGH,
                base_sensitivity=0.8,  # 叹气不太容易
            ),
            EmotionalSoundType.SURPRISE: ExpressionActivation(
                EmotionalSoundType.SURPRISE,
                base_sensitivity=1.0,
                habituation_rate=0.9,  # 惊讶习惯化快
            ),
            EmotionalSoundType.CRY: ExpressionActivation(
                EmotionalSoundType.CRY,
                base_sensitivity=0.6,  # 哭最难触发
                recovery_rate=0.01,    # 恢复慢
            ),
        }
        
        # 最后决策时间
        self.last_decision_time = 0.0
    
    def compute_drive_signals(
        self,
        mood: float,
        mood_delta: float,
        surprise: float
    ) -> Dict[EmotionalSoundType, float]:
        """
        将mood/surprise映射为各情绪的驱动信号。
        
        核心思想：
          - 用连续函数（Sigmoid/ReLU）而非硬阈值
          - mood正负驱动不同情绪
          - surprise增强所有情绪
          
        Args:
            mood: 当前心境（-1到1）
            mood_delta: mood变化量
            surprise: 惊讶信号（0+）
            
        Returns:
            各情绪的驱动信号强度（0-1）
        """
        drives = {}
        
        # LAUGH: mood高 + surprise中等
        # 用Sigmoid保证平滑过渡
        mood_positive = 1.0 / (1.0 + np.exp(-5.0 * (mood - 0.3)))
        surprise_moderate = np.clip(surprise / 3.0, 0.0, 1.0)
        drives[EmotionalSoundType.LAUGH] = mood_positive * (0.7 + 0.3 * surprise_moderate)
        
        # CRY: mood极低 + surprise低
        mood_negative = 1.0 / (1.0 + np.exp(5.0 * (mood + 0.5)))
        surprise_low = np.clip(1.0 - surprise / 2.0, 0.0, 1.0)
        drives[EmotionalSoundType.CRY] = mood_negative * surprise_low
        
        # SIGH: mood中低 + 无surprise
        mood_mild_negative = 1.0 / (1.0 + np.exp(5.0 * (mood + 0.2)))
        surprise_none = np.clip(1.0 - surprise / 1.0, 0.0, 1.0)
        drives[EmotionalSoundType.SIGH] = mood_mild_negative * surprise_none * 0.6
        
        # SURPRISE: surprise高 + mood突变
        surprise_high = np.clip(surprise / 2.0, 0.0, 1.0)
        mood_change = np.clip(abs(mood_delta) * 3.0, 0.0, 1.0)
        drives[EmotionalSoundType.SURPRISE] = surprise_high * (0.5 + 0.5 * mood_change)
        
        return drives
    
    def decide(
        self,
        mood: float,
        mood_delta: float,
        surprise: float,
        current_time: float,
        min_interval: float = 5.0  # 最小决策间隔（避免过于频繁）
    ) -> Optional[Tuple[EmotionalSoundType, float]]:
        """
        决策是否表达情绪，以及表达哪种情绪。
        
        机制：
          1. 计算各情绪的激活度
          2. 用Softmax构造概率分布（温度调制）
          3. 概率采样（自然涌现）
          4. 激活度超过随机阈值才表达（稀疏性）
          
        Args:
            mood: 当前心境
            mood_delta: mood变化量
            surprise: 惊讶信号
            current_time: 当前时间戳
            min_interval: 最小决策间隔（秒）
            
        Returns:
            (情绪类型, 激活强度) 或 None（不表达）
        """
        # 最小间隔保护（避免帧级过采样）
        if current_time - self.last_decision_time < min_interval:
            return None
        
        self.last_decision_time = current_time
        
        # 1. 计算驱动信号
        drives = self.compute_drive_signals(mood, mood_delta, surprise)
        
        # 2. 计算各情绪激活度
        activations = {}
        for etype, activation_field in self.activations.items():
            drive = drives[etype]
            act = activation_field.compute_activation(drive, current_time)
            activations[etype] = act
        
        # 3. 温度调制（mood影响探索/利用，同efe_core）
        # 低mood → 高温度 → 更随机（探索）
        # 高mood → 低温度 → 更确定（利用）
        temperature = self.base_temperature - mood * self.mood_temperature_scale
        temperature = np.clip(temperature, 0.1, 2.0)
        
        # 4. Softmax概率分布
        emotion_types = list(activations.keys())
        logits = np.array([activations[e] for e in emotion_types])
        
        # 加入"不表达"选项（baseline激活度）
        baseline_activation = 0.3
        logits = np.append(logits, baseline_activation)
        emotion_types_with_none = emotion_types + [None]
        
        # Softmax采样
        probs = self._softmax(logits / temperature)
        chosen_idx = np.random.choice(len(probs), p=probs)
        chosen_emotion = emotion_types_with_none[chosen_idx]
        
        # 5. 如果选中了表达，标记习惯化
        if chosen_emotion is not None:
            chosen_activation = activations[chosen_emotion]
            self.activations[chosen_emotion].express(current_time)
            return (chosen_emotion, chosen_activation)
        
        return None
    
    @staticmethod
    def _softmax(x: np.ndarray) -> np.ndarray:
        """Softmax函数（数值稳定版本）"""
        exp_x = np.exp(x - np.max(x))
        return exp_x / np.sum(exp_x)
    
    def get_state(self) -> Dict[str, Any]:
        """
        获取当前状态（用于日志/调试）
        """
        state = {}
        for etype, act_field in self.activations.items():
            state[etype.value] = {
                "inhibition": act_field.inhibition,
                "expression_count": act_field.expression_count,
                "long_term_habituation": act_field.long_term_habituation,
                "time_since_last": time.time() - act_field.last_expression_time,
            }
        return state


# =====================================================================
# 工厂函数
# =====================================================================

def create_expression_decider() -> EmotionalExpressionDecider:
    """创建默认的表达决策器"""
    return EmotionalExpressionDecider(
        base_temperature=0.5,
        mood_temperature_scale=0.5,
    )


# =====================================================================
# 单元测试
# =====================================================================

if __name__ == "__main__":
    print("="*60)
    print("具身表达模块 - 自然涌现机制测试")
    print("="*60)
    
    decider = create_expression_decider()
    
    # 模拟场景1：mood逐渐上升
    print("\n场景1：mood逐渐上升（0.0 → 0.8）")
    print("-" * 60)
    for i in range(10):
        mood = i * 0.1
        mood_delta = 0.1
        surprise = 0.5
        current_time = time.time() + i * 6.0  # 每6秒一次
        
        result = decider.decide(mood, mood_delta, surprise, current_time, min_interval=5.0)
        if result:
            etype, strength = result
            print(f"t={i*6}s mood={mood:.1f} → {etype.value} (强度={strength:.2f})")
        else:
            print(f"t={i*6}s mood={mood:.1f} → 无表达")
    
    # 模拟场景2：mood突然下降
    print("\n场景2：mood突然下降（0.5 → -0.8）")
    print("-" * 60)
    decider = create_expression_decider()  # 重置
    for i in range(10):
        mood = 0.5 - i * 0.15
        mood_delta = -0.15
        surprise = 0.3
        current_time = time.time() + i * 6.0
        
        result = decider.decide(mood, mood_delta, surprise, current_time, min_interval=5.0)
        if result:
            etype, strength = result
            print(f"t={i*6}s mood={mood:.2f} → {etype.value} (强度={strength:.2f})")
        else:
            print(f"t={i*6}s mood={mood:.2f} → 无表达")
    
    # 模拟场景3：surprise突发
    print("\n场景3：surprise突发事件")
    print("-" * 60)
    decider = create_expression_decider()
    for i in range(5):
        mood = 0.2
        mood_delta = 0.0 if i < 2 else 0.4  # 第3次突变
        surprise = 0.5 if i < 2 else 3.5   # 第3次surprise爆发
        current_time = time.time() + i * 6.0
        
        result = decider.decide(mood, mood_delta, surprise, current_time, min_interval=5.0)
        if result:
            etype, strength = result
            print(f"t={i*6}s surprise={surprise:.1f} → {etype.value} (强度={strength:.2f})")
        else:
            print(f"t={i*6}s surprise={surprise:.1f} → 无表达")
    
    # 测试习惯化
    print("\n场景4：重复刺激导致习惯化")
    print("-" * 60)
    decider = create_expression_decider()
    for i in range(15):
        mood = 0.8  # 持续高mood
        mood_delta = 0.0
        surprise = 1.0
        current_time = time.time() + i * 6.0
        
        result = decider.decide(mood, mood_delta, surprise, current_time, min_interval=5.0)
        if result:
            etype, strength = result
            state = decider.get_state()[etype.value]
            print(f"第{i+1}次 → {etype.value} (强度={strength:.2f}, "
                  f"抑制={state['inhibition']:.2f}, "
                  f"长期习惯化={state['long_term_habituation']:.2f})")
        else:
            print(f"第{i+1}次 → 无表达（抑制中）")
    
    print("\n" + "="*60)
    print("测试完成")
    print("="*60)
