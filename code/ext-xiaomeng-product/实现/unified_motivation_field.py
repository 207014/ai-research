"""
DN-Growth 通用智能 — Unified Motivation Field (统一动机场)

三维动机空间的势能场：不是"三个独立驱动相加"，而是"统一场的自然涌现"

Phase E3 核心突破
"""

from dataclasses import dataclass
from typing import Dict, Tuple, List
import math


@dataclass
class MotivationGradient:
    """动机梯度（合力方向）"""
    exploration_component: float    # 探索分量 [0, 1]
    exploitation_component: float   # 利用分量 [0, 1]
    expansion_component: float      # 扩张分量 [0, 1]
    magnitude: float                # 总强度
    dominant_dimension: str         # 主导维度


class UnifiedMotivationField:
    """
    统一动机场：三维动机空间的势能场
    
    核心理念：
    - 不是"三个独立的驱动"
    - 而是"一个统一的动机场"
    - 在状态空间的每个点上都有一个"势能梯度"
    - 系统被自然地"吸引"到某个方向
    
    三个维度：
    - Exploration（探索）：未知的吸引力
    - Exploitation（利用）：已知最优的吸引力
    - Expansion（扩张）：边界的吸引力
    """
    
    def __init__(self):
        # 场参数（可调）
        self._exploration_strength = 1.0
        self._exploitation_strength = 1.0
        self._expansion_strength = 1.0
        
        # 衰减参数
        self._novelty_decay = 0.1
        self._mastery_threshold = 0.8
        self._boundary_sensitivity = 0.5
    
    def compute_gradient(
        self,
        state: Dict,
    ) -> MotivationGradient:
        """
        计算动机梯度（合力）
        
        参数：
        - state: 当前状态（包含观察、能力、历史等）
        
        返回：
        - MotivationGradient：三维合力
        """
        # 计算三个维度的势能梯度
        exploration = self._compute_exploration_potential(state)
        exploitation = self._compute_exploitation_potential(state)
        expansion = self._compute_expansion_potential(state)
        
        # 归一化
        total = exploration + exploitation + expansion
        if total > 1e-6:  # 使用小的epsilon而不是0
            exploration /= total
            exploitation /= total
            expansion /= total
        else:
            # 默认平衡（当所有势能都接近0时）
            exploration = exploitation = expansion = 1/3
        
        # 计算总强度
        magnitude = math.sqrt(exploration**2 + exploitation**2 + expansion**2)
        
        # 确定主导维度
        components = {
            "exploration": exploration,
            "exploitation": exploitation,
            "expansion": expansion,
        }
        dominant = max(components.items(), key=lambda x: x[1])[0]
        
        return MotivationGradient(
            exploration_component=exploration,
            exploitation_component=exploitation,
            expansion_component=expansion,
            magnitude=magnitude,
            dominant_dimension=dominant,
        )
    
    def _compute_exploration_potential(self, state: Dict) -> float:
        """
        计算探索势能
        
        高预测误差 + 新奇度 → 高探索势能
        """
        prediction_error = state.get("recent_prediction_error", 0.0)
        novelty = state.get("novelty", 1.0)
        
        # 探索势能 = 误差 × 新奇度 × 场强度
        potential = prediction_error * novelty * self._exploration_strength
        
        # 应用衰减（已知区域探索势能降低）
        familiarity = 1.0 - novelty
        potential *= (1.0 - familiarity * self._novelty_decay)
        
        return max(0.0, potential)
    
    def _compute_exploitation_potential(self, state: Dict) -> float:
        """
        计算利用势能
        
        高能力 + 高成功率 → 高利用势能（想做得更好）
        """
        capability = state.get("capability_level", 0.5)
        success_rate = state.get("recent_success_rate", 0.5)
        
        # 只有能力接近掌握（>0.6）但还没完全掌握（<0.9）时，利用势能最高
        if capability < 0.6:
            potential = 0.0  # 能力太低，先不利用
        elif capability > 0.9:
            potential = 0.2  # 已经掌握，利用势能降低
        else:
            # 中间区域，利用势能最高（抛物线）
            # 在 0.75 附近达到峰值
            normalized_cap = (capability - 0.6) / 0.3  # [0, 1] in [0.6, 0.9]
            parabola = 4 * normalized_cap * (1 - normalized_cap)  # 在 0.5 处峰值为 1
            potential = parabola * success_rate * self._exploitation_strength
        
        return max(0.0, potential)
    
    def _compute_expansion_potential(self, state: Dict) -> float:
        """
        计算扩张势能
        
        接近能力边界 + 成长欲望 → 高扩张势能
        """
        capability = state.get("capability_level", 0.5)
        growth_rate = state.get("recent_growth_rate", 0.0)
        
        # 扩张势能在能力边界（0.7-0.9）最高
        if 0.7 <= capability < 0.9:
            boundary_pull = 1.0  # 在边界，扩张欲望最强
        elif capability >= 0.9:
            boundary_pull = 0.5  # 已超越，继续探索新边界
        elif capability >= 0.5:
            boundary_pull = 0.6  # 接近边界
        else:
            boundary_pull = 0.1  # 远离边界，先提升能力（降低基础值）
        
        # 成长率越高，扩张欲望越强
        growth_factor = 1.0 + max(0.0, growth_rate) * 2.0
        
        potential = (
            boundary_pull * 
            growth_factor * 
            self._boundary_sensitivity * 
            self._expansion_strength
        )
        
        return max(0.0, potential)
    
    def compute_state_attractiveness(
        self,
        state: Dict,
        gradient: MotivationGradient
    ) -> float:
        """
        计算状态的吸引力
        
        这是动机场的"势能值"
        """
        # 吸引力 = 梯度强度 × 主导维度的权重
        base_attractiveness = gradient.magnitude
        
        # 根据主导维度调整
        if gradient.dominant_dimension == "exploration":
            # 探索主导：新奇的状态更有吸引力
            novelty = state.get("novelty", 0.5)
            base_attractiveness *= (0.5 + 0.5 * novelty)
        elif gradient.dominant_dimension == "exploitation":
            # 利用主导：高成功率的状态更有吸引力
            success_rate = state.get("recent_success_rate", 0.5)
            base_attractiveness *= (0.5 + 0.5 * success_rate)
        elif gradient.dominant_dimension == "expansion":
            # 扩张主导：接近边界的状态更有吸引力
            capability = state.get("capability_level", 0.5)
            if 0.7 <= capability < 0.9:
                base_attractiveness *= 1.5
        
        return base_attractiveness
    
    def adjust_field_parameters(self, adjustments: Dict[str, float]):
        """
        调整场参数
        
        这是认知重构的一种形式
        """
        if "exploration_strength" in adjustments:
            self._exploration_strength = max(0.0, adjustments["exploration_strength"])
        if "exploitation_strength" in adjustments:
            self._exploitation_strength = max(0.0, adjustments["exploitation_strength"])
        if "expansion_strength" in adjustments:
            self._expansion_strength = max(0.0, adjustments["expansion_strength"])
        if "novelty_decay" in adjustments:
            self._novelty_decay = max(0.0, min(1.0, adjustments["novelty_decay"]))
        if "boundary_sensitivity" in adjustments:
            self._boundary_sensitivity = max(0.0, adjustments["boundary_sensitivity"])
    
    def get_field_parameters(self) -> Dict[str, float]:
        """获取当前场参数"""
        return {
            "exploration_strength": self._exploration_strength,
            "exploitation_strength": self._exploitation_strength,
            "expansion_strength": self._expansion_strength,
            "novelty_decay": self._novelty_decay,
            "boundary_sensitivity": self._boundary_sensitivity,
        }
    
    def visualize_gradient(self, gradient: MotivationGradient) -> str:
        """
        可视化动机梯度（文本形式）
        
        用于调试和理解
        """
        def bar(value: float, width: int = 20) -> str:
            filled = int(value * width)
            return "█" * filled + "░" * (width - filled)
        
        lines = [
            "动机梯度可视化:",
            f"  探索 {bar(gradient.exploration_component)} {gradient.exploration_component:.2f}",
            f"  利用 {bar(gradient.exploitation_component)} {gradient.exploitation_component:.2f}",
            f"  扩张 {bar(gradient.expansion_component)} {gradient.expansion_component:.2f}",
            f"  强度: {gradient.magnitude:.2f}",
            f"  主导: {gradient.dominant_dimension}",
        ]
        return "\n".join(lines)
    
    def compute_trajectory(
        self,
        initial_state: Dict,
        time_steps: int = 10,
        step_size: float = 0.1
    ) -> List[Tuple[Dict, MotivationGradient]]:
        """
        计算动机场中的轨迹
        
        模拟系统在动机场中的"运动"
        """
        trajectory = []
        current_state = initial_state.copy()
        
        for _ in range(time_steps):
            gradient = self.compute_gradient(current_state)
            trajectory.append((current_state.copy(), gradient))
            
            # 根据梯度更新状态（简化版）
            # 实际系统中，这会是真实的行动结果
            current_state["capability_level"] = min(
                1.0,
                current_state.get("capability_level", 0.5) + 
                gradient.exploitation_component * step_size
            )
            current_state["novelty"] = max(
                0.0,
                current_state.get("novelty", 1.0) - 
                gradient.exploration_component * step_size * 0.5
            )
        
        return trajectory
